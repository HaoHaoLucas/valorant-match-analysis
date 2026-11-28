"""Explicit experimental loader for the consolidated identity bundle.

This module does not train, promote weak labels, or imply evaluation readiness.
Native crops are immutable RGB squares. The sole standardization operation is
one explicit Pillow bilinear resize; tensor conversion only scales RGB to [0, 1].
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


PREPROCESSING_CONTRACT = {
    'version': 'compact-square-rgb128-v1',
    'output_size': [128, 128],
    'source_mode': 'RGB',
    'output_mode': 'RGB',
    'interpolation': 'PIL.Image.Resampling.BILINEAR',
    'resize_count': 1,
    'aspect_policy': 'require_square',
    'grayscale': False,
    'added_letterboxing': False,
}
POOLS = frozenset(('strong_train', 'weak_train', 'development', 'readability',
                   'negative', 'review', 'excluded'))
IGNORE_IDENTITY = -100


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pixel_sha256(image):
    """Match the existing native-square pixel hash, including image dimensions."""
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def compact_square_rgb128_v1(image):
    """Resize an RGB square exactly once, without crop, padding, or augmentation."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            return compact_square_rgb128_v1(opened)
    if image.mode != 'RGB' or image.width != image.height or image.width < 1:
        raise ValueError('compact-square-rgb128-v1 requires a nonempty RGB square')
    return image.resize((128, 128), resample=Image.Resampling.BILINEAR)


def _expected_targets(row, classes):
    """Derive supervision from semantic fields; never reinterpret unknown as negative."""
    identity, readability = IGNORE_IDENTITY, -1.0
    player, readable = row.get('is_player'), row.get('readability')
    agent = row.get('agent')
    if row.get('trust') in ('public_weak', 'assistant_weak'):
        # A source candidate label is weak identity supervision only. In
        # particular, it does not assert human-confirmed readability/playerhood.
        candidate = row.get('candidate_agent', agent)
        if candidate != agent:
            raise ValueError('Candidate label differs from preserved public agent')
        if row['pool'] == 'weak_train' and candidate in classes and candidate != 'non_player':
            identity = classes.index(candidate)
        return identity, readability
    if player is False:
        if agent not in (None, 'non_player'):
            raise ValueError('Non-player carries a player identity')
        identity = classes.index('non_player')
    elif player is True:
        if readable in ('readable', 'unreadable'):
            readability = float(readable == 'readable')
        if agent == 'non_player':
            raise ValueError('Unknown/player label cannot become non_player')
        if readable == 'readable' and agent in classes and row.get('identity_eligible', True):
            identity = classes.index(agent)
    return identity, readability


class AgentIdentityBundleDataset(Dataset):
    """Verified RGB tensors and masked targets, selected from one immutable bundle.

    ``split='train'`` selects only explicitly eligible records. Weak public
    training records additionally require ``allow_weak=True``. Development is a
    separate explicit split; review and excluded records cannot be loaded for
    training. All weights default to 1; callers may explicitly choose a weak
    weight without rewriting provenance or the bundle.
    """

    def __init__(self, manifest_path, *, split='train', allow_weak=False,
                 weak_weight=1.0, allow_assistant_weak=False, assistant_weak_weight=.25):
        if split not in ('train', 'development'):
            raise ValueError('split must be train or development')
        if not isinstance(allow_weak, bool):
            raise ValueError('allow_weak must be an explicit bool')
        if not np.isfinite(weak_weight) or weak_weight <= 0:
            raise ValueError('weak_weight must be positive and finite')
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent
        self.manifest = json.loads(self.manifest_path.read_text(encoding='utf-8-sig'))
        self.classes = tuple(self.manifest['experimental_classes'])
        if (not self.classes or len(set(self.classes)) != len(self.classes)
                or self.classes[-1] != 'non_player'
                or 'miks' in self.classes):
            raise ValueError('Invalid experimental class metadata')
        targets = self.manifest['target_agents']
        if (len(targets) != 28 + ('hush' in targets) or len(set(targets)) != len(targets)
                or {'miks', 'non_player'} & set(targets)):
            raise ValueError('Expected 28 legacy target agents with optional Hush')
        if not set(self.classes[:-1]) <= set(targets):
            raise ValueError('Experimental class outside target agents')
        if self.manifest.get('preprocessing_contract') != PREPROCESSING_CONTRACT:
            raise ValueError('Unsupported preprocessing contract')
        if self.manifest.get('records'):
            records = [json.loads(line) for line in self._path(self.manifest['records']).read_text(encoding='utf-8').splitlines() if line.strip()]
            if records != self.manifest['samples']:
                raise ValueError('Manifest and records.jsonl differ')
        if not isinstance(allow_assistant_weak, bool) or not np.isfinite(assistant_weak_weight) or assistant_weak_weight <= 0:
            raise ValueError('Explicit assistant weak flag and positive weight required')
        self.assistant_weak_weight = float(assistant_weak_weight)
        self.weak_weight = float(weak_weight)
        self.rows = []
        self._validate_records(self.manifest['samples'])
        for row in self.manifest['samples']:
            if row['split'] != split:
                continue
            if split == 'train':
                if row['pool'] in ('development', 'review', 'excluded'):
                    raise ValueError('Non-training pool assigned train split')
                if not row['training_eligible'] or not row['geometry_eligible']:
                    raise ValueError('Ineligible record assigned train split')
                if row['trust'] == 'public_weak' and not allow_weak:
                    continue
            if row['trust'] == 'assistant_weak' and not allow_assistant_weak:
                continue
            self._verify_pixels(row)
            self.rows.append(row)

    def _path(self, value):
        path = Path(value)
        if path.is_absolute():
            raise ValueError('Bundle crop paths must be relative')
        path = (self.root / path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Crop escapes bundle directory')
        return path

    def _validate_records(self, rows):
        ids, hashes, standard_hashes, series = set(), {}, {}, {}
        for row in rows:
            sid = row['sample_id']
            if not isinstance(sid, str) or sid in ids:
                raise ValueError('Duplicate or invalid sample_id')
            ids.add(sid)
            if row['split'] not in ('train', 'development', None) or row['pool'] not in POOLS:
                raise ValueError('Unsupported split or pool')
            if not isinstance(row['training_eligible'], bool) or not isinstance(row['geometry_eligible'], bool):
                raise ValueError('Eligibility flags must be explicit bools')
            if row['split'] == 'train' and (row['pool'] in ('development', 'review', 'excluded')
                    or not row['training_eligible'] or not row['geometry_eligible']):
                raise ValueError('Ineligible or held-out record assigned train split')
            if row['trust'] not in ('human', 'public_weak', 'assistant_weak') and row['pool'] not in ('review', 'excluded'):
                raise ValueError('Unsupported trust level')
            if row.get('label_trust', row['trust']) != row['trust']:
                raise ValueError('Conflicting trust metadata')
            if row['trust'] in ('public_weak', 'assistant_weak') and row['split'] == 'development':
                raise ValueError('Public weak rows are training-only, not development evidence')
            if row['pool'] == 'strong_train' and row['trust'] != 'human':
                raise ValueError('Weak label promoted to strong training')
            if row['pool'] == 'weak_train' and row['trust'] not in ('public_weak', 'assistant_weak'):
                raise ValueError('Weak pool trust mismatch')
            if row['pool'] == 'development' and row['split'] != 'development':
                raise ValueError('Development record moved to training')
            if row['trust'] == 'human' and row.get('origin_split') in ('development', 'validation', 'independent_test', 'test') and row['split'] == 'train':
                raise ValueError('Held-out origin moved to training')
            # Keep observed Hush labels in pools that do not supply identity training.
            agent = row.get('agent')
            inactive_hush = agent == 'hush' and row['pool'] not in ('strong_train', 'weak_train')
            if agent not in (None, 'unknown', 'non_player', *self.manifest['target_agents']) and not inactive_hush:
                if row['pool'] != 'excluded' or row.get('identity_mask'):
                    raise ValueError('Unsupported agent label')
            if row['split'] is not None:
                for field, table in (('native_pixel_sha256', hashes), ('pixel_sha256', standard_hashes), ('group_id', series)):
                    value = row.get(field)
                    if value and value in table and table[value] != row['split']:
                        raise ValueError('Duplicate pixels or source group cross splits')
                    if value:
                        table[value] = row['split']
            identity, readable = _expected_targets(row, self.classes)
            if not row.get('geometry_eligible') or row['pool'] in ('review', 'excluded'):
                identity, readable = IGNORE_IDENTITY, -1.0
            if (type(row['identity_target']) is not int
                    or type(row['identity_mask']) is not bool
                    or type(row['readability_mask']) is not bool
                    or isinstance(row['readability_target'], bool)):
                raise ValueError('Targets and masks have invalid types')
            if (row['identity_target'] != identity or row['readability_target'] != readable
                    or row['identity_mask'] != (identity != IGNORE_IDENTITY)
                    or row['readability_mask'] != (readable >= 0)):
                raise ValueError(f'{sid}: semantic labels and supervision masks disagree')

    def _verify_pixels(self, row):
        native_path, standard_path = self._path(row['native_crop_path']), self._path(row['crop_path'])
        if file_sha256(native_path) != row['native_crop_sha256'] or file_sha256(standard_path) != row['crop_sha256']:
            raise ValueError('Crop byte hash mismatch')
        with Image.open(native_path) as native, Image.open(standard_path) as standard:
            if standard.mode != 'RGB' or standard.size != (128, 128):
                raise ValueError('Standard crop is not RGB128')
            if (pixel_sha256(native) != row['native_pixel_sha256']
                    or pixel_sha256(standard) != row['pixel_sha256']):
                raise ValueError('Crop pixel hash mismatch')
            rendered = compact_square_rgb128_v1(native)
            if rendered.tobytes() != standard.tobytes():
                raise ValueError('Standard crop differs from declared preprocessing')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch
        row = self.rows[index]
        # Detect post-construction tampering as well as a stale manifest.
        self._verify_pixels(row)
        with Image.open(self._path(row['crop_path'])) as image:
            pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
        return {
            'image': torch.from_numpy(pixels),
            'identity_target': row['identity_target'],
            'identity_mask': bool(row['identity_mask']),
            'readability_target': float(row['readability_target']),
            'readability_mask': bool(row['readability_mask']),
            'sample_weight': self.weak_weight if row['trust'] == 'public_weak' else self.assistant_weak_weight if row['trust'] == 'assistant_weak' else 1.0,
            'sample_id': row['sample_id'],
            'label_trust': row['trust'],
            'pool': row['pool'],
        }
