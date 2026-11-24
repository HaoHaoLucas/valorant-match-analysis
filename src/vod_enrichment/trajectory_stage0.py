"""Local stage-0 preparation and review gates; never trains or publishes a model.

Run ``python -m src.vod_enrichment.trajectory_stage0 --help``.
Legacy indices are retrieval hints only. Draft inputs cannot pass the readiness gate.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import os
import random
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from .media_digest import media_sha256
from .agent_names import agent_key
from . import store
from .trajectory_schema import (
    RosterConfirmation, TrajectoryBundle, VideoInput, assert_time_ready, classify_round_time,
    formal_verdict_allowed, migrate_video_input,
)

VERSION = 'trajectory-stage0-5'
LEGACY_VERSION = 'trajectory-stage0-1'
FORMAL_SAMPLING_STATUS = 'formal_boundaries_confirmed'
DEFAULT_ROOT = store.ROOT / 'trajectory' / 'stage0'
V7_CANDIDATE = store.ROOT / 'yolo' / 'player-icons-public' / 'v7' / 'candidate-model.json'
MAPS = {'270-m1': ('train', 'split'), '274-m2': ('dev', 'haven')}
# Downloaded review VODs. Fixture batches use other ids and stay unlabeled.
REAL_VLR_SOURCES = {
    '270-m1': {'source_video_id': 'lp-IlWP2raQ', 'asset_id': '6705de0b0495de7dcd058bd9'},
    '274-m2': {'source_video_id': 'wxLBIUFxLTg', 'asset_id': '6d7c03d85e570dc1805f411c'},
}
VLR_PREFILL_NOTE = (
    '姓名、特工和稳定队伍复制自已保存的 VLR 名单，仍待人工对照录像看一眼。'
    '预填不是核验，只有勾选阵容核对才算 roster_verified。'
    '不含 RIB 位置，不含 HUD 生命、血量或护甲。'
)
BLIND_OMITTED_FIELDS = (
    'predictions', 'proposals', 'rib_cues', 'hud_cues', 'vlr_cues', 'identity_hints',
    'roster_hints', 'model_boxes',
)
SKILL_MISSING = [
    'minimap observation and the conditions of that observation',
    'shape or object category',
    'geometry',
    'ability type',
    'caster',
    'visible, active, and disappear boundaries',
]
CHALLENGE_WINDOW_FIELDS = frozenset({
    'round_num', 'start_ms', 'end_ms', 'selection_source', 'selection_evidence',
})
CHALLENGE_ROUND_NUMS = frozenset({2, 13, 17})
ABSENCE_PHRASES = (
    'not seen in these six rounds', 'not_in_sample_rounds', 'absent from stage0 rounds',
    '未在这六回合出现', '这六个回合没出现',
)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def contained(root, relative):
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('Artifact path escapes its root')
    return path


def local_url(path, directory):
    try:
        return quote(Path(os.path.relpath(path, directory)).as_posix(), safe='/.-')
    except ValueError:  # Windows media/artifacts may be on different drives.
        return Path(path).resolve().as_uri()


def immutable_json(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f'Frozen artifact changed: {path.name}; create a new batch')
    else:
        store.atomic_json(path, payload)


def code_fingerprint():
    names = ['trajectory_stage0.py', 'trajectory_schema.py', 'trajectory_review.js',
             'trajectory_setup.html', 'smoke_body_review.html', 'trajectory_successor.py']
    return store.digest({n: sha256(Path(__file__).with_name(n)) for n in names})


def acceptance_config():
    """Frozen thresholds. Changing them requires a new protocol and a new batch."""
    return {'version': VERSION, 'protocol': VERSION, 'frames_per_source': 50,
            'blind_frames_per_source': 10, 'assisted_frames_per_source': 40,
            'clips_per_source': 10, 'blind_clips_per_source': 2, 'assisted_clips_per_source': 8,
            'clip_review_required': False,
            'rounds_per_source': 3, 'landmark_frames_per_source': 9, 'landmarks_per_frame': 6,
            'shared_landmark_ids_per_source': 6, 'difficult_clips_per_source': 10,
            'difficult_scenarios': ['crowded', 'combat', 'invalid_view', 'occlusion'],
            'time_rules': {'interval': 'half_open', 'endpoint_tolerance_ms': 1e-6,
                           'kinds': ['live', 'pause', 'replay', 'missing'],
                           'unclassified_ms_when_ready': 0, 'missing_spans_cover_holes': True,
                           'layout_and_registration_are_not_video_time': True},
            'sources_required': ['train', 'dev'], 'reference_gate': 'human_review_required',
            'reference_sufficiency': {
                'status': 'approved',
                'thresholds': {
                    'min_scorable_centers_per_source': 150,
                    'min_named_identities_per_source': 100,
                    'min_life_state_decisions_per_source': 100,
                },
                'required_nonempty': [
                    'scorable_centers', 'named_identities', 'life_state_decisions',
                ],
            },
            'model_thresholds': None}


def archive_read(root):
    """Read a batch manifest without writing quality.json, snapshots, or reviews."""
    root = Path(root)
    manifest = read(root / 'run-manifest.json')
    current = manifest.get('version') == VERSION and manifest.get('code_sha256') == code_fingerprint()
    return {'batch_id': root.name, 'version': manifest.get('version'),
            'protocol': manifest.get('protocol', manifest.get('version')),
            'archive_only': not current, 'formal_acceptance': False,
            'parent_batch_id': manifest.get('parent_batch_id'),
            'code_sha256': manifest.get('code_sha256')}


def assert_writable_batch(manifest):
    if manifest.get('version') != VERSION or not formal_verdict_allowed(manifest.get('version')):
        raise ValueError('Legacy batch is archive-read only')
    if manifest.get('code_sha256') != code_fingerprint():
        raise ValueError('Preparation code changed; regenerate a new batch')


def load_acceptance_config(root, manifest=None):
    manifest = manifest or read(Path(root) / 'run-manifest.json')
    config = read(Path(root) / 'acceptance-config.json')
    if config.get('version') != VERSION or config.get('model_thresholds') is not None:
        raise ValueError('Acceptance config protocol mismatch')
    if config.get('clip_review_required') is not False:
        raise ValueError('Current protocol keeps detailed clip review optional')
    sufficiency = config.get('reference_sufficiency')
    if not isinstance(sufficiency, dict):
        raise ValueError('Acceptance config needs reference sufficiency policy')
    status = sufficiency.get('status')
    thresholds = sufficiency.get('thresholds')
    if status == 'fixture_only':
        raise ValueError('fixture_only is not a formal acceptance status')
    if status not in ('pending_protocol_decision', 'approved', 'synthetic_validation_only'):
        raise ValueError('Invalid reference sufficiency status')
    if status == 'pending_protocol_decision' and thresholds is not None:
        raise ValueError('Pending reference sufficiency thresholds must be null')
    if status in ('approved', 'synthetic_validation_only'):
        required = {
            'min_scorable_centers_per_source', 'min_named_identities_per_source',
            'min_life_state_decisions_per_source',
        }
        if not isinstance(thresholds, dict) or set(thresholds) != required or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in thresholds.values()):
            raise ValueError('Reference sufficiency thresholds are incomplete')
    if store.digest(config) != manifest.get('acceptance_config_sha256'):
        raise ValueError('Acceptance config no longer matches the frozen batch')
    return config


def source_plan(base=store.ROOT):
    """Read discovery metadata, not replay positions or held-out predictions."""
    assets = read(base / 'assets.json')
    sources = []
    for mid, (split, map_name) in MAPS.items():
        config = read(base / 'configs' / f'{mid}.json')
        aid = config['video']['asset_id']
        asset = assets[aid]
        rounds = []
        for n in (2, 13, 17):
            r = next(x for x in config['rounds'] if x['round_num'] == n)
            rounds.append({'round_num': n, 'start_ms': r['anchor_video_ms'],
                           'end_ms': r['anchor_video_ms'] + r['action_end_ms'],
                           'selection_reason': 'Original-video inspection: movement, grouped players and combat; exact boundaries await review',
                           'scenario_status': 'unverified'})
        sources.append({'map_id': mid, 'map_name': map_name, 'split': split,
                        'series_id': mid.split('-')[0], 'asset_id': aid,
                        'source_video_id': config['video']['video_id'],
                        'media_path': str(contained(base / 'media', asset['rel_path'])),
                        'roi_px': config['minimap']['rect'],
                        'registration_candidate': config['minimap'],
                        'legacy_index_sha256': sha256(base / 'configs' / f'{mid}.json'),
                        'candidate_window_source': 'legacy_index_hint_not_independent_video_input',
                        'prediction_exposed': True, 'rounds': rounds})
    metadata = []
    for relative in ('validation/holdout-manifest.json', 'yolo/dataset-audit.json', 'yolo/player-icons-rib/selection.json'):
        path = base / relative
        if not path.exists():
            metadata.append({'path': relative, 'status': 'missing'}); continue
        value = read(path)
        keys = ('version', 'map_id', 'series_id', 'status', 'final_detection_permitted',
                'reference_submission_count', 'prediction_exposed', 'final_holdout', 'test_series')
        metadata.append({'path': relative, 'sha256': sha256(path), 'metadata': {k: value[k] for k in keys if k in value}})
    return {'version': VERSION, 'seed': 42, 'sources': sources,
            'holdout_audit': {'map_id': '272-m1', 'status': 'eligibility_unverified',
                              'predictions_read': False, 'metadata_checked': metadata,
                              'reason': 'Allowlisted metadata only; absent exposure flags do not prove clean holdout. Excluded from this batch.'}}


def audit_sources(sources, *, hash_media=True):
    result, groups = [], {k: {} for k in ('map_id', 'series_id', 'source_video_id', 'media_sha256')}
    for raw in sources:
        row = dict(raw)
        if row['split'] not in ('train', 'dev') or row['series_id'] == '272':
            raise ValueError('Only development sources admitted; holdout excluded')
        path = Path(row['media_path']).resolve()
        if not path.is_file():
            raise ValueError(f'Missing local media: {path}')
        stat = path.stat()
        row.update(media_path=str(path), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if hash_media:
            row['media_sha256'] = media_sha256(path)
        if not row.get('media_sha256'):
            raise ValueError('Source content hash required')
        for key in groups:
            group = str(row[key])
            if not group:
                raise ValueError('Empty source grouping key')
            if group in groups[key] and groups[key][group] != row['split']:
                raise ValueError(f'Cross-split overlap: {key}')
            groups[key][group] = row['split']
        rounds = row['rounds']
        if len(rounds) < 3 or len({r['round_num'] for r in rounds}) != len(rounds):
            raise ValueError('At least three unique complete candidate rounds per source')
        if any(r['start_ms'] < 0 or r['end_ms'] <= r['start_ms'] for r in rounds):
            raise ValueError('Invalid candidate round window')
        if any(a['end_ms'] > b['start_ms'] for a, b in zip(rounds, rounds[1:])):
            raise ValueError('Candidate rounds overlap or reverse')
        result.append(row)
    if {s['split'] for s in result} != {'train', 'dev'}:
        raise ValueError('Both train and dev sources required')
    return result


def assignment(kind, index, split):
    """Seed order is fixed before any proposal step. Blind groups never enter training."""
    if kind == 'landmark':
        group = 'blind_landmark'
    elif kind == 'frame':
        group = 'blind' if index < 10 else 'assisted'
    else:
        group = 'blind' if index < 2 else 'assisted'
    if group != 'assisted':
        use = 'permanently_excluded'
    elif split == 'dev':
        use = 'development_only'
    else:
        use = 'train_candidate'
    return {'review_group': group, 'training_use': use, 'pilot': group == 'blind'}


def sample_requests(source, seed=42):
    """Uniform-in-duration samples from the full frozen window, including layout-invalid time."""
    rng = random.Random(f'{seed}:{source["source_video_id"]}:{source["map_id"]}')
    rounds = source['rounds']
    lengths = [r['end_ms'] - r['start_ms'] for r in rounds]
    split = source['split']
    requests = []
    attempts = 0
    while len(requests) < 50:
        attempts += 1
        if attempts > 10000:
            raise ValueError('Insufficient distinct source times for 50 samples')
        offset = rng.random() * sum(lengths)
        for r, length in zip(rounds, lengths):
            if offset < length:
                target = r['start_ms'] + offset
                # Sample without replacement at video-frame resolution; avoid two
                # independent requests rounding to the same native PTS.
                if any(abs(target - previous['requested_ms']) < 40 for previous in requests):
                    break
                requests.append({'kind': 'frame', 'round_num': r['round_num'], 'requested_ms': target,
                                 **assignment('frame', len(requests), split)})
                break
            offset -= length
    # Uniform temporal coverage for challenge candidates, never event/model-triggered.
    # A reviewer must classify actual difficulty; this is not yet a verified challenge set.
    for i in range(10):
        r = rounds[i % len(rounds)]
        fraction = (i // len(rounds) + 1) / (4 if i % len(rounds) else 5)
        t = r['start_ms'] + fraction * (r['end_ms'] - r['start_ms'])
        requests.append({'kind': 'clip', 'round_num': r['round_num'], 'requested_ms': t,
                         'start_ms': max(r['start_ms'], t - 2500),
                         'end_ms': min(r['end_ms'], t + 2500), **assignment('clip', i, split)})
    if source.get('challenge_windows') is not None:
        if len(source['challenge_windows']) != 10:
            raise ValueError('Supply exactly ten video-selected challenge windows per source')
        requests = [r for r in requests if r['kind'] != 'clip']
        for i, clip in enumerate(source['challenge_windows']):
            r = next(r for r in rounds if r['round_num'] == clip['round_num'])
            if not r['start_ms'] <= clip['start_ms'] < clip['end_ms'] <= r['end_ms']:
                raise ValueError('Challenge window outside round')
            if not clip.get('selection_evidence') or clip.get('selection_source') != 'original_video':
                raise ValueError('Hard clips require selection_source original_video and selection_evidence')
            requests.append({'kind': 'clip', 'round_num': r['round_num'],
                             'requested_ms': (clip['start_ms'] + clip['end_ms']) / 2,
                             'start_ms': clip['start_ms'], 'end_ms': clip['end_ms'],
                             **assignment('clip', i, split)})
    for r in rounds:
        for phase, fraction in [('start', .05), ('middle', .5), ('end', .95)]:
            requests.append({'kind': 'landmark', 'round_num': r['round_num'],
                             'requested_ms': r['start_ms'] + fraction * (r['end_ms'] - r['start_ms']),
                             'phase': phase, **assignment('landmark', 0, split)})
    return requests


def decode_image(path, target_ms, end_ms):
    from .media import frames
    try:
        return next(frames(path, target_ms, end_ms, 1))
    except StopIteration as exc:
        raise ValueError(f'No decodable source PTS after {target_ms}') from exc


def export_clip(path, start_ms, end_ms, destination):
    """Small full-frame preview. Preserve original PTS separately from encoded time."""
    import av
    import cv2
    from fractions import Fraction
    from .media import frames
    container = av.open(str(destination), 'w')
    stream = container.add_stream('libx264', rate=Fraction(60000, 1001))
    stream.width, stream.height, stream.pix_fmt = 960, 540, 'yuv420p'
    stream.time_base = Fraction(1, 60000)
    stream.codec_context.time_base = Fraction(1, 60000)
    stream.codec_context.max_b_frames = 0
    stream.options = {'crf': '25', 'preset': 'veryfast'}
    pts_list = []
    try:
        for pts, frame in frames(path, start_ms, end_ms, None):
            item = av.VideoFrame.from_ndarray(cv2.resize(frame, (960, 540)), format='bgr24')
            if not pts_list:
                origin = pts
            item.pts = round((pts - origin) * 60)
            item.time_base = Fraction(1, 60000)
            pts_list.append(pts)
            for packet in stream.encode(item):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    if not pts_list:
        raise ValueError('Empty clip')
    return {'source_pts_ms': pts_list, 'source_start_s': pts_list[0] / 1000,
            'frame_times': [(t - pts_list[0]) / 1000 for t in pts_list],
            'preview_reencoded': True}


def _append_missing(missing, key):
    if key not in missing:
        missing.append(key)


def load_vlr_prefill(map_id, cache=None):
    """Read the stored VLR snapshot only. Positions and HUD life are not part of this record."""
    from .hud_assisted import SOURCES, parse_vlr
    settings = read(SOURCES)
    if map_id not in settings.get('maps', {}):
        raise ValueError(f'No stored VLR source for {map_id}')
    spec = settings['maps'][map_id]
    cache = Path(cache or (store.ROOT / 'trajectory' / 'assisted' / 'vlr-cache'))
    index = read(cache / (spec['vlr_url'].split('/')[3] + '.json'))
    if index.get('url') != spec['vlr_url']:
        raise ValueError('Cached VLR URL does not match hud_sources.json')
    html_path = contained(cache, index['html_path'])
    if sha256(html_path) != index['sha256']:
        raise ValueError('Cached VLR HTML does not match its digest')
    parsed = parse_vlr(html_path.read_text(encoding='utf-8'), spec['map_number'], spec['map_name'])
    roster, missing, teams = [], [], list(parsed.get('teams') or [])
    for i, row in enumerate(parsed.get('roster') or []):
        name, agent, team_name = row.get('name') or None, row.get('agent') or None, row.get('team_name') or None
        if not name:
            _append_missing(missing, f'roster[{i}].name')
        if not agent:
            _append_missing(missing, f'roster[{i}].agent')
        if not team_name:
            _append_missing(missing, f'roster[{i}].team_name')
        elif i // 5 < len(teams) and team_name != teams[i // 5]:
            _append_missing(missing, f'roster[{i}].team_name')
        roster.append({'name': name, 'agent': agent, 'team_name': team_name})
    if len(roster) != 10:
        _append_missing(missing, 'roster.length')
    if len(teams) != 2:
        _append_missing(missing, 'teams')
    if not parsed.get('map_name'):
        _append_missing(missing, 'map_name')
    return {'source': 'vlr', 'status': 'awaiting_video_glance', 'vlr_url': spec['vlr_url'],
            'snapshot_sha256': index['sha256'], 'map_name': parsed.get('map_name') or None,
            'teams': teams, 'roster': roster, 'missing_fields': missing, 'note': VLR_PREFILL_NOTE}


def _maybe_vlr_prefill(source):
    expected = REAL_VLR_SOURCES.get(source.get('map_id'))
    if not expected or source.get('source_video_id') != expected['source_video_id'] or source.get('asset_id') != expected['asset_id']:
        return None
    return load_vlr_prefill(source['map_id'])


def apply_vlr_prefill(draft, prefill):
    """Copy names, agents, map and stable team labels. Leave verification flags false."""
    if prefill.get('source') != 'vlr' or prefill.get('status') != 'awaiting_video_glance':
        raise ValueError('Roster prefill must be an unverified VLR glance list')
    note = prefill.get('note') or VLR_PREFILL_NOTE
    if 'VLR' not in note:
        raise ValueError('Roster prefill provenance must name VLR')
    rows, teams, missing = list(prefill.get('roster') or []), list(prefill.get('teams') or []), []
    draft['map_name'] = prefill.get('map_name') or None
    if not draft['map_name']:
        _append_missing(missing, 'map_name')
    if len(draft['roster']) != 10:
        raise ValueError('Video roster needs ten stable players')
    for i, player in enumerate(draft['roster']):
        row = rows[i] if i < len(rows) else None
        if not row:
            player['name'] = player['agent'] = None
            _append_missing(missing, f'roster[{i}]')
            continue
        player['name'] = row.get('name') or None
        player['agent'] = row.get('agent') or None
        if not player['name']:
            _append_missing(missing, f'roster[{i}].name')
        if not player['agent']:
            _append_missing(missing, f'roster[{i}].agent')
        team_name = row.get('team_name') or None
        if not team_name:
            _append_missing(missing, f'roster[{i}].team_name')
        elif i // 5 < len(teams) and team_name != teams[i // 5]:
            _append_missing(missing, f'roster[{i}].team_name')
    if len(rows) != 10:
        _append_missing(missing, 'roster.length')
    if len(teams) != 2:
        _append_missing(missing, 'teams')
    draft['roster_verified'] = False
    draft['roster_reviewer'] = None
    draft['roster_evidence'] = []
    for rnd in draft['rounds']:
        rnd['verified'] = False
        rnd['reviewer'] = None
        rnd['reviewer_type'] = None
        rnd['evidence'] = []
    draft['roster_prefill'] = {'source': 'vlr', 'status': 'awaiting_video_glance', 'vlr_url': prefill['vlr_url'],
                               'snapshot_sha256': prefill.get('snapshot_sha256'), 'map_name': draft['map_name'],
                               'teams': teams, 'missing_fields': missing, 'note': note}
    VideoInput.model_validate(draft)
    return draft


def draft_input(source, prefill=None):
    uid = f'video-{source["source_video_id"]}-{source["map_name"]}'
    doc = VideoInput(schema_version='trajectory-input-3', asset_id=source['asset_id'], map_uid=uid,
        roster=[{'player_uid': f'{uid}-p{i+1:02}', 'team_uid': f'{uid}-team{1 if i < 5 else 2}'} for i in range(10)],
        rounds=[{'round_uid': f'{uid}-r{r["round_num"]:03}', 'round_num': r['round_num'],
                 'video_start_ms': r['start_ms'], 'video_end_ms': r['end_ms'],
                 'invalid_views': [], 'registration_interruptions': [],
                 'spans': [{'video_start_ms': r['start_ms'], 'video_end_ms': r['end_ms'],
                            'kind': 'live', 'source': 'manual_video'}]} for r in source['rounds']]).model_dump()
    if prefill is None:
        prefill = _maybe_vlr_prefill(source)
    if prefill:
        apply_vlr_prefill(doc, prefill)
    return doc


def apply_conversation_roster_confirmation(review_path, confirmation_path, output, *, map_ids=None):
    """Bind an existing human chat statement without creating frame evidence."""
    review_path = Path(review_path).resolve()
    confirmation_path = Path(confirmation_path).resolve()
    review = read(review_path)
    sidecar = read(confirmation_path)
    if review.get('reviewer_type') != 'human' or not str(review.get('reviewer', '')).strip():
        raise ValueError('Conversation roster source review requires a named human reviewer')
    review_sha256 = sha256(review_path)
    confirmation_sha256 = sha256(confirmation_path)
    if sidecar.get('source_review_sha256') != review_sha256:
        raise ValueError('Conversation roster confirmation is bound to another source review')
    if sidecar.get('source') != 'user_message_in_current_conversation' or sidecar.get('status') != 'human_roster_confirmation_received':
        raise ValueError('Conversation roster confirmation is not human conversation provenance')
    if not str(sidecar.get('statement') or '').strip():
        raise ValueError('Conversation roster confirmation needs a non-empty statement')
    if sidecar.get('video_frame_evidence_added') is not False:
        raise ValueError('Conversation roster confirmation must not add frame evidence')
    enriched = {
        **sidecar,
        'reviewer_type': 'human',
        'source_review_path': str(review_path),
        'source_review_sha256': review_sha256,
        'confirmation_path': str(confirmation_path),
        'confirmation_sha256': confirmation_sha256,
    }
    confirmation = RosterConfirmation.model_validate(enriched)
    eligible_maps = list(map_ids or confirmation.applies_to)
    if not eligible_maps:
        raise ValueError('Conversation roster confirmation has no map scope')
    if any(map_id not in confirmation.applies_to for map_id in eligible_maps):
        raise ValueError('Conversation roster confirmation map scope does not match')
    inputs = review.get('inputs') or {}
    outputs = {}
    for map_id in eligible_maps:
        if map_id not in inputs:
            raise ValueError(f'Conversation roster review has no input for {map_id}')
        raw = copy.deepcopy(inputs[map_id])
        if raw.get('schema_version') != 'trajectory-input-3':
            raw = migrate_video_input(VideoInput.model_validate(raw))
        raw['roster_confirmation'] = confirmation.model_dump()
        raw['roster_verified'] = False
        raw['roster_reviewer'] = None
        raw['roster_evidence'] = []
        outputs[map_id] = VideoInput.model_validate(raw).model_dump()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for map_id, payload in outputs.items():
        store.atomic_json(output / f'{map_id}.json', payload)
    return {
        'output': str(output.resolve()),
        'maps': sorted(outputs),
        'source_review_sha256': review_sha256,
        'confirmation_sha256': confirmation_sha256,
        'roster_verified': False,
        'roster_evidence': [],
        'video_frame_evidence_added': False,
    }


def skill_inventory(sources):
    # Inventory is an explicit auxiliary artifact, NEVER an input to video_only.
    from .replay import load_replay
    rows = []
    for s in sources:
        _, replay = load_replay(s['map_id'])
        pairs = {(replay['agents'].get(str(e.get('actorId'))), e.get('ability'))
                 for r in replay['rounds'] for e in r['events'] if e['type'] == 'ability'}
        for agent in sorted(set(replay['agents'].values())):
            abilities = sorted(a for g, a in pairs if g == agent and a)
            for ability in abilities or [None]:
                rows.append({'id': f'{s["map_id"]}:{agent}:{ability or "unknown"}',
                             'map_id': s['map_id'], 'agent': agent, 'ability_id': ability,
                             'inventory_source': 'rib_roster_and_cast_identifiers_only',
                             'scope': 'observed_ids_not_exhaustive_kit', 'status': 'unverified',
                             'visual_category': None, 'object_category': None, 'geometry_kind': None,
                             'display_conditions': [], 'minimap_observed': None,
                             'minimap_observation_conditions': [], 'ability_type': None, 'caster': None,
                             'shape_identifiable': None, 'ability_identifiable': None,
                             'owner_identifiable': None, 'active_identifiable': None,
                             'visible_boundary': None, 'active_boundary': None, 'disappear_boundary': None,
                             'missing_evidence': list(SKILL_MISSING), 'evidence': []})
    return {'version': VERSION, 'input_for_video_only': False, 'rows': rows,
            'note': 'RIB identifiers enumerate candidates only. Not seeing an ability in these six rounds is not evidence of no minimap effect. Insufficient evidence stays unverified and lists what is missing.'}


def _rounds_confirmed(plan, sources):
    confirmation = plan.get('boundary_confirmation') or {}
    reviewer = confirmation.get('reviewer')
    if confirmation.get('reviewer_type') != 'human' or not isinstance(reviewer, str) or not reviewer.strip():
        return False
    try:
        when = datetime.fromisoformat(str(confirmation.get('reviewed_at', '')).replace('Z', '+00:00'))
    except ValueError:
        return False
    if when.tzinfo is None:
        return False
    confirmed = confirmation.get('sources') or {}
    for source in sources:
        rows = {r.get('round_num'): r for r in (confirmed.get(source['map_id']) or {}).get('rounds') or []}
        for rnd in source['rounds']:
            row = rows.get(rnd['round_num'])
            if not row or row.get('confirmed') is not True or row.get('selection_source') != 'original_video':
                return False
            evidence = row.get('selection_evidence')
            if not isinstance(evidence, str) or not evidence.strip():
                return False
            if row.get('start_ms') != rnd['start_ms'] or row.get('end_ms') != rnd['end_ms']:
                return False
    return True


def validate_formal_sampling(plan, sources):
    """Refuse before creating a batch directory. Hard clips need original-video evidence."""
    if not _rounds_confirmed(plan, sources):
        raise ValueError('Formal sampling refuses unconfirmed round boundaries')
    for source in sources:
        windows = source.get('challenge_windows')
        if not isinstance(windows, list) or len(windows) != 10:
            raise ValueError('Supply exactly ten video-selected challenge windows per source')
        rounds = {r['round_num']: r for r in source['rounds']}
        for clip in windows:
            if not isinstance(clip, dict) or set(clip) != CHALLENGE_WINDOW_FIELDS:
                raise ValueError('Challenge window must contain exactly the five selector v2 fields')
            round_num = clip.get('round_num')
            if type(round_num) is not int or round_num not in CHALLENGE_ROUND_NUMS:
                raise ValueError('Challenge window round_num must be one of 2, 13, 17')
            rnd = rounds.get(round_num)
            if not rnd:
                raise ValueError('Challenge window round is not an accepted source round')
            start_ms, end_ms = clip.get('start_ms'), clip.get('end_ms')
            if type(start_ms) is not int or type(end_ms) is not int:
                raise ValueError('Challenge window start_ms and end_ms must be integer milliseconds')
            if not (rnd['start_ms'] <= start_ms < end_ms <= rnd['end_ms']):
                raise ValueError('Challenge window is outside its accepted round')
            if clip.get('selection_source') != 'original_video':
                raise ValueError('Challenge window selection_source must be original_video')
            evidence = clip.get('selection_evidence')
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError('Challenge window needs non-empty string selection_evidence')


def _source_binding(source):
    return {
        'map_id': source.get('map_id'),
        'map_name': source.get('map_name'),
        'split': source.get('split'),
        'series_id': source.get('series_id'),
        'asset_id': source.get('asset_id'),
        'source_video_id': source.get('source_video_id'),
        'media_path': str(Path(source.get('media_path', '')).resolve()),
        'roi_px': list(source.get('roi_px') or []),
        'rounds': [
            {'round_num': row.get('round_num'), 'start_ms': row.get('start_ms'), 'end_ms': row.get('end_ms')}
            for row in source.get('rounds') or []
        ],
        'challenge_windows': source.get('challenge_windows'),
    }


def validate_formal_batch(root, manifest):
    """Require a current, plan-backed formal sample before report/check/freeze."""
    errors = []
    if manifest.get('formal_sampling') is not True:
        errors.append('manifest formal_sampling must be true')
    if manifest.get('sampling_status') != FORMAL_SAMPLING_STATUS:
        errors.append(f'manifest sampling_status must be {FORMAL_SAMPLING_STATUS}')
    plan_path = Path(root) / 'source-plan.json'
    if not plan_path.exists():
        raise ValueError('Formal sampling gate failed: source-plan.json is missing')
    plan = read(plan_path)
    if plan.get('version') != VERSION:
        errors.append('source plan protocol does not match the current batch protocol')
    source_plan_sha256 = manifest.get('source_plan_sha256')
    if source_plan_sha256 != store.digest(plan):
        errors.append('manifest source_plan_sha256 does not match the frozen source plan')
    plan_sources = plan.get('sources') or []
    batch_sources = manifest.get('sources') or []
    plan_by_map = {row.get('map_id'): row for row in plan_sources}
    batch_by_map = {row.get('map_id'): row for row in batch_sources}
    if len(plan_by_map) != len(plan_sources) or len(batch_by_map) != len(batch_sources):
        errors.append('duplicate map_id in formal source binding')
    if set(plan_by_map) != set(batch_by_map):
        errors.append('source plan and manifest map membership differ')
    else:
        for map_id in plan_by_map:
            if _source_binding(plan_by_map[map_id]) != _source_binding(batch_by_map[map_id]):
                errors.append(f'{map_id}: source plan and manifest binding differ')
    try:
        validate_formal_sampling(plan, batch_sources)
    except (KeyError, StopIteration, ValueError) as exc:
        errors.append(str(exc))
    if errors:
        raise ValueError('Formal sampling gate failed: ' + '; '.join(errors))
    return plan


def _parent_match(parent_rows, parent_manifest, source, request):
    if not parent_manifest:
        return None
    parent_source = next((s for s in parent_manifest['sources'] if s['map_id'] == source['map_id']), None)
    if not parent_source or parent_source.get('media_sha256') != source['media_sha256']:
        return None
    if list(parent_source.get('roi_px')) != list(source['roi_px']):
        return None
    for row in parent_rows:
        if row['map_id'] != source['map_id'] or row['kind'] != request['kind']:
            continue
        if list(row.get('roi_px')) != list(source['roi_px']):
            continue
        if request['kind'] == 'clip':
            if abs(row.get('start_ms', 0) - request['start_ms']) > 1e-6 or abs(row.get('end_ms', 0) - request['end_ms']) > 1e-6:
                continue
            return row
        if abs(row['requested_ms'] - request['requested_ms']) > 1e-6:
            continue
        return row
    return None


def prepare(plan, base=store.ROOT, output=DEFAULT_ROOT, *, inventory=True, formal=False):
    import cv2
    sources = audit_sources(plan['sources'])
    formal = formal or bool(plan.get('formal_sampling'))
    if formal:
        validate_formal_sampling(plan, sources)
    config = acceptance_config()
    parent_root = Path(plan['parent_batch']) if plan.get('parent_batch') else None
    parent_manifest = read(parent_root / 'run-manifest.json') if parent_root else None
    parent_rows = read(parent_root / 'selection.json')['rows'] if parent_root else []
    manifest = {'version': VERSION, 'protocol': VERSION, 'seed': plan.get('seed', 42), 'sources': sources,
                'code_sha256': code_fingerprint(), 'holdout_audit': plan.get('holdout_audit'),
                'reference_predictions_loaded': False,
                'formal_sampling': formal,
                'source_plan_sha256': store.digest(plan),
                'acceptance_config_sha256': store.digest(config),
                'sampling_status': FORMAL_SAMPLING_STATUS if formal else 'candidate_boundaries_pending_video_review',
                'asset_summary': [{'map_id': s['map_id'], 'asset_id': s['asset_id'], 'split': s['split'],
                                   'media_sha256': s['media_sha256'], 'roi_px': s['roi_px'],
                                   'rounds': [{'round_num': r['round_num'], 'start_ms': r['start_ms'], 'end_ms': r['end_ms']} for r in s['rounds']]}
                                  for s in sources]}
    if parent_root:
        manifest.update(parent_batch_id=parent_root.name, parent_protocol=parent_manifest.get('version'),
                        parent_code_sha256=parent_manifest.get('code_sha256'))
    batch_id = store.digest(manifest)[:20]
    root = output / batch_id
    root.mkdir(parents=True, exist_ok=True)
    with store.locked(root / '.prepare-lock'):
        immutable_json(root / 'run-manifest.json', manifest)
        immutable_json(root / 'source-plan.json', plan)
        immutable_json(root / 'acceptance-config.json', config)
        rows = []
        seen_pixels, seen_pts = {}, set()
        for source in sources:
            mid = source['map_id']
            path = Path(source['media_path'])
            immutable_json(root / 'inputs' / f'{mid}.draft.json', draft_input(source))
            for i, request in enumerate(sample_requests(source, manifest['seed'])):
                rid = f'{mid}-{request["kind"]}-{i:03}'
                cache = root / 'items' / f'{rid}.json'
                if cache.exists():
                    row = read(cache)
                    for key, hash_key in [('image_path', 'image_sha256'), ('full_image_path', 'full_image_sha256'), ('clip_path', 'clip_sha256')]:
                        if row.get(key) and sha256(contained(root, row[key])) != row[hash_key]:
                            raise ValueError('Cached pixels/video changed')
                else:
                    matched = _parent_match(parent_rows, parent_manifest, source, request)
                    x, y, w, h = source['roi_px']
                    if matched:
                        dest = root / 'images' / f'{rid}.png'
                        full = root / 'images' / f'{rid}-full.jpg'
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(parent_root / matched['image_path'], dest)
                        shutil.copyfile(parent_root / matched['full_image_path'], full)
                        pts = matched['video_ms']
                        row = dict(request, id=rid, map_id=mid, split=source['split'], asset_id=source['asset_id'],
                                   source_video_id=source['source_video_id'], video_ms=pts,
                                   image_path=dest.relative_to(root).as_posix(), image_sha256=sha256(dest),
                                   full_image_path=full.relative_to(root).as_posix(), full_image_sha256=sha256(full),
                                   width=w, height=h, roi_px=source['roi_px'], annotations=[],
                                   prediction_exposed=source['prediction_exposed'], reference_predictions_loaded=False,
                                   clip_path=None, clip_sha256=None, reused_from_parent=matched['id'])
                        if request['kind'] == 'clip':
                            clip = root / 'clips' / f'{rid}.mp4'
                            clip.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(parent_root / matched['clip_path'], clip)
                            meta = dict(matched['clip'])
                            row.update(clip_path=clip.relative_to(root).as_posix(), clip_sha256=sha256(clip), clip=meta)
                    else:
                        rnd = next(r for r in source['rounds'] if r['round_num'] == request['round_num'])
                        pts, frame = decode_image(path, request['requested_ms'], rnd['end_ms'])
                        cropped = frame[y:y+h, x:x+w]
                        if cropped.shape[:2] != (h, w):
                            raise ValueError('ROI outside source frame')
                        dest = root / 'images' / f'{rid}.png'; dest.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(dest), cropped):
                            raise OSError('Could not save source image')
                        full = root / 'images' / f'{rid}-full.jpg'
                        cv2.imwrite(str(full), frame)
                        row = dict(request, id=rid, map_id=mid, split=source['split'], asset_id=source['asset_id'],
                                   source_video_id=source['source_video_id'], video_ms=pts,
                                   image_path=dest.relative_to(root).as_posix(), image_sha256=sha256(dest),
                                   full_image_path=full.relative_to(root).as_posix(), full_image_sha256=sha256(full),
                                   width=w, height=h, roi_px=source['roi_px'], annotations=[],
                                   prediction_exposed=source['prediction_exposed'], reference_predictions_loaded=False,
                                   clip_path=None, clip_sha256=None, reused_from_parent=None)
                        if request['kind'] == 'clip':
                            clip = root / 'clips' / f'{rid}.mp4'; clip.parent.mkdir(parents=True, exist_ok=True)
                            meta = export_clip(path, request['start_ms'], request['end_ms'], clip)
                            meta['anchor_s'] = (pts / 1000) - meta['source_start_s']
                            row.update(clip_path=clip.relative_to(root).as_posix(), clip_sha256=sha256(clip), clip=meta)
                    immutable_json(cache, row)
                key = (row['asset_id'], row['video_ms'], row['kind'])
                if key in seen_pts:
                    raise ValueError('Sampling mapped two items to the same PTS; adjust source plan')
                seen_pts.add(key)
                digest = row['image_sha256']
                if digest in seen_pixels and seen_pixels[digest] != row['split']:
                    raise ValueError('Cross-split duplicate source pixels')
                seen_pixels[digest] = row['split']
                rows.append(row)
            print(json.dumps({'prepared_source': mid, 'items': sum(r['map_id'] == mid for r in rows)}), flush=True)
        immutable_json(root / 'selection.json', {'version': VERSION, 'batch_id': batch_id, 'rows': rows,
                                                 'reused_items': [row['id'] for row in rows if row.get('reused_from_parent')],
                                                 'resampled_items': [row['id'] for row in rows if not row.get('reused_from_parent')],
                                                 'groups_assigned_before_proposals': True})
        if inventory:
            immutable_json(root / 'skill-inventory.json', skill_inventory(sources))
        else:
            immutable_json(root / 'skill-inventory.json', {'version': VERSION, 'input_for_video_only': False, 'rows': []})
        export_pages(root)
        _report(root, enforce_formal=formal)
    return root


def verify_batch(root, *, media=False):
    manifest = read(root / 'run-manifest.json')
    assert_writable_batch(manifest)
    if root.name != store.digest(manifest)[:20]:
        raise ValueError('Batch manifest digest mismatch')
    load_acceptance_config(root, manifest)
    for s in manifest['sources']:
        path = Path(s['media_path']); stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (s['size_bytes'], s['mtime_ns']):
            raise ValueError('Source media changed')
        if media and media_sha256(path) != s['media_sha256']:
            raise ValueError('Source media digest changed')
    selection = read(root / 'selection.json')
    expected = {(s['map_id'], f'{s["map_id"]}-{r["kind"]}-{i:03}'): r for s in manifest['sources']
                for i, r in enumerate(sample_requests(s, manifest['seed']))}
    if selection.get('batch_id') != root.name or len(selection['rows']) != len(expected):
        raise ValueError('Frozen selection membership changed')
    seen = set()
    for row in selection['rows']:
        key = (row['map_id'], row['id'])
        if key in seen or key not in expected or any(row.get(k) != v for k, v in expected[key].items()):
            raise ValueError('Frozen selection request changed')
        seen.add(key)
        if read(root / 'items' / f'{row["id"]}.json') != row:
            raise ValueError('Frozen selection differs from decoded item')
        for key, hash_key in [('image_path', 'image_sha256'), ('full_image_path', 'full_image_sha256'), ('clip_path', 'clip_sha256')]:
            if row.get(key) and sha256(contained(root, row[key])) != row[hash_key]:
                raise ValueError('Frozen source pixels or clip changed')
    return manifest, selection


def check_batch(root, *, media=True):
    """Validate a formal batch, including its source-plan evidence."""
    manifest, selection = verify_batch(root, media=media)
    validate_formal_batch(root, manifest)
    load_acceptance_config(root, manifest)
    return manifest, selection


def render_setup_html(payload):
    template = Path(__file__).with_name('trajectory_setup.html').read_text(encoding='utf-8')
    return template.replace('__DATA__', json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c'))


def export_pages(root):
    manifest, selection = verify_batch(root)
    template = Path(__file__).with_name('smoke_body_review.html').read_text(encoding='utf-8')
    extension = Path(__file__).with_name('trajectory_review.js').read_text(encoding='utf-8')
    template = template.replace('\nload(0);', '\n' + extension + '\nload(0);')
    prior = read(root / 'reviews.json') if (root / 'reviews.json').exists() else {'rows': {}}

    def blind_imported(map_id):
        needed = [r for r in selection['rows'] if r['map_id'] == map_id
                  and r['kind'] == 'frame' and r.get('review_group') == 'blind']
        return bool(needed) and all(r['id'] in prior['rows'] for r in needed)

    pages = []
    for source in manifest['sources']:
        mid = source['map_id']
        assisted_ready = blind_imported(mid)
        for kind in ('frame', 'clip', 'landmark'):
            eligible = [r for r in selection['rows'] if r['map_id'] == mid and r['kind'] == kind]
            for group in ('blind', 'assisted', 'blind_landmark'):
                batch = [r for r in eligible if r.get('review_group') == group]
                if not batch or (group == 'assisted' and not assisted_ready):
                    continue
                assisted = group == 'assisted'
                packet = {'version': VERSION, 'review_mode': 'trajectory_reference', 'batch_id': root.name,
                          'selection_sha256': sha256(root / 'selection.json'), 'kind': kind,
                          'review_group': group, 'images': []}
                for original in batch:
                    row = {k: v for k, v in original.items() if k not in BLIND_OMITTED_FIELDS}
                    old = prior['rows'].get(row['id'])
                    row.update(initial_review=old, base_revision=store.digest(old) if old else None)
                    if assisted:
                        row.update(proposals=load_item_proposals(root, row['id']), rib_cues=[], hud_cues=[],
                                   vlr_cues=[], identity_hints=[], cue_role='clue_not_reference')
                    packet['images'].append(row)
                packet_id = store.digest(packet); packet['packet_id'] = packet_id
                directory = root / 'review-packets' / packet_id
                immutable_json(directory / 'packet.json', packet)
                display = json.loads(json.dumps(packet))
                for r in display['images']:
                    def url(path):
                        return local_url(path, directory)
                    r['image_url'] = url(root / r['image_path'])
                    r['full_image_url'] = url(root / r['full_image_path'])
                    overview = Path(__file__).resolve().parents[2] / 'web' / 'public' / 'minimaps' / f'{source["map_name"]}.png'
                    r['overview_url'] = url(overview) if overview.exists() else None
                    r['source_url'] = url(Path(source['media_path']))
                    r['clip_url'] = url(root / r['clip_path']) if r['clip_path'] else r['source_url']
                    if not r.get('clip'):
                        r['clip'] = {'source_start_s': 0, 'anchor_s': r['video_ms'] / 1000}
                    if assisted:
                        r['review_hint'] = '辅助页：模型候选、RIB、HUD 与 VLR 只作为线索，不能自动核验。修改已确认内容后须重新确认。'
                    else:
                        r['review_hint'] = '无提示参考：数据包不包含预测、RIB、HUD 或身份提示。可保留未知。'
                scope = f'{mid} / {source["split"]} / {kind} / {group}'
                if kind == 'clip':
                    scope += ' / 可选回放与补充参考（阶段 0 不要求额外标注）'
                text = template.replace('__REVIEW_SCOPE__', html.escape(scope)).replace('__PACKET_JSON__', json.dumps(display, ensure_ascii=False).replace('<', '\\u003c'))
                (directory / 'review.html').write_text(text, encoding='utf-8')
                accepted_count = sum(1 for row in batch
                                     if (prior['rows'].get(row['id']) or {}).get('status') in ('confirmed', 'negative'))
                priority = ('primary' if kind == 'frame' and group == 'assisted'
                            else 'secondary' if kind == 'landmark'
                            else 'optional' if kind == 'clip'
                            else 'audit')
                pages.append({'scope': scope, 'path': (directory / 'review.html').relative_to(root).as_posix(),
                              'items': len(batch), 'map_id': mid, 'kind': kind,
                              'review_group': group, 'priority': priority,
                              'status': 'reviewed' if accepted_count == len(batch) else 'ready'})
    setup = {'version': VERSION, 'batch_id': root.name, 'mode': 'video_input',
             'sources': [{k: s[k] for k in ('map_id', 'split', 'asset_id', 'media_path')} for s in manifest['sources']],
             'inputs': {s['map_id']: read(root / 'inputs' / f'{s["map_id"]}.draft.json') for s in manifest['sources']},
             'skills': {'rows': []}}
    if (root / 'setup-reviewed.json').exists():
        old_setup = read(root / 'setup-reviewed.json')
        setup['inputs'] = old_setup['inputs']
    for s in setup['sources']:
        s['video_url'] = local_url(s['media_path'], root)
    (root / 'setup.html').write_text(render_setup_html(setup), encoding='utf-8')
    skills_setup = {**setup, 'mode': 'skills', 'inputs': {}, 'skills': read(root / 'skill-inventory.json')}
    if (root / 'skills-reviewed.json').exists():
        skills_setup['skills']['rows'] = read(root / 'skills-reviewed.json')['skills']
    (root / 'skills.html').write_text(render_setup_html(skills_setup), encoding='utf-8')
    def accepted_count(kind, group):
        return sum(1 for row in selection['rows']
                   if row['kind'] == kind and row.get('review_group') == group
                   and (prior['rows'].get(row['id']) or {}).get('status') in ('confirmed', 'negative'))

    blind_done = accepted_count('frame', 'blind')
    assisted_done = accepted_count('frame', 'assisted')
    landmark_done = accepted_count('landmark', 'blind_landmark')
    blind_total = sum(1 for row in selection['rows'] if row['kind'] == 'frame' and row.get('review_group') == 'blind')
    assisted_total = sum(1 for row in selection['rows'] if row['kind'] == 'frame' and row.get('review_group') == 'assisted')
    landmark_total = sum(1 for row in selection['rows'] if row['kind'] == 'landmark')
    pages.sort(key=lambda page: ({'primary': 0, 'secondary': 1, 'optional': 2, 'audit': 3}.get(page['priority'], 9),
                                 page['map_id'], page['scope']))

    def page_label(page):
        mid = page['map_id']
        if page['kind'] == 'frame' and page['review_group'] == 'assisted':
            return f'辅助帧 · {mid}（{page["items"]} 张，建议每图十张导出）'
        if page['kind'] == 'landmark':
            return f'独立地标 · {mid}（{page["items"]} 张，每帧至少 6 点）'
        if page['kind'] == 'clip':
            return f'可选片段 · {mid}（{page["items"]} 项，不要求标注）'
        return f'无提示审计 · {mid}（{page["items"]} 张，已迁移记录仅供核对）'

    def page_list(rows):
        if not rows:
            return '<p class="muted">当前没有可打开的页面。</p>'
        return '<ul>' + ''.join(
            f'<li><a href="{p["path"]}">{html.escape(page_label(p))}</a> · {p["items"]} 项</li>'
            for p in rows) + '</ul>'

    primary = [p for p in pages if p['priority'] == 'primary']
    secondary = [p for p in pages if p['priority'] == 'secondary']
    optional = [p for p in pages if p['priority'] == 'optional']
    audit = [p for p in pages if p['priority'] == 'audit']
    assisted_note = ('<p>先继续辅助帧：每图可先做十张，导出后由本地命令导入并反馈剩余量；片段标注不是前置条件。</p>'
                     if primary else '<p>两个来源各十张无提示帧全部导入后，辅助帧页面会自动开放。</p>')
    (root / 'review.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>轨迹阶段 0 · 独立参考</title><style>body{font:17px/1.8 system-ui;max-width:980px;margin:auto;padding:24px;background:#101923;color:#e7eef7}a{color:#79dcca}li{margin:12px}</style>'
        '<h1>轨迹阶段 0 · 独立参考核验</h1>'
        f'<p><strong>已迁移 {blind_done}/{blind_total} 无提示帧</strong> · 辅助帧 {assisted_done}/{assisted_total} · 地标 {landmark_done}/{landmark_total}。'
        '无提示数据包不包含预测、RIB、HUD 或身份提示。历史开发预测暴露仍保留在清单上。地标只用于独立误差，不写入拟合。</p>'
        + assisted_note +
        '<p>已选困难窗口保留供回放；片段详细标注为可选项，不阻塞阶段 0。连续轨迹指标仍须有相应参考才能测量。</p>'
        '<p><a href="setup.html">先核对独立视频输入与完整回合边界</a> · <a href="skills.html">单独核验辅助技能清单</a> · <a href="quality.md">当前验收报告</a></p>'
        '<h2>辅助帧（优先）</h2>' + page_list(primary) +
        '<h2>独立地标</h2>' + page_list(secondary) +
        '<h2>可选片段（阶段 0 不要求）</h2>' + page_list(optional) +
        '<h2>无提示帧（迁移审计）</h2>' + page_list(audit) +
        '<p>地标页每帧至少标 6 个分散地标；通过同一 landmark_id 关联开始/中段/结束，独立于拟合。'
        '所有未核验结果保持待核验；不训练模型。</p></html>', encoding='utf-8')
    store.atomic_json(root / 'pages.json', pages)
    return pages


def validate_review(record, item, config):
    if record.get('status') == 'proposal' or record.get('origin') == 'model':
        raise ValueError('Proposals cannot be imported as human references')
    if record.get('reviewer_type') != 'human' or not str(record.get('reviewer', '')).strip():
        raise ValueError('Reference requires an explicitly named human reviewer')
    when = datetime.fromisoformat(record['reviewed_at'].replace('Z', '+00:00'))
    if when.tzinfo is None:
        raise ValueError('Review timestamp needs timezone')
    if record.get('image_sha256') != item['image_sha256']:
        raise ValueError('Review pixels mismatch')
    status = record.get('status')
    if status not in ('confirmed', 'negative', 'uncertain'):
        raise ValueError('Drafts cannot be imported as references')
    if status == 'uncertain':
        if not str(record.get('note', '')).strip():
            raise ValueError('Uncertain reference needs reason')
    elif record.get('fully_checked') is not True:
        raise ValueError('Entire source must be reviewed')
    if record.get('view_status') not in ('valid', 'invalid', 'unknown'):
        raise ValueError('Explicit layout status required')
    if status != 'uncertain' and item['kind'] != 'clip' and record['view_status'] != 'valid':
        raise ValueError('Invalid or unknown layout cannot be a confirmed/negative reference frame')
    annotations = record.get('annotations', [])
    if status == 'negative' and annotations:
        raise ValueError('Negative frame has annotations')
    if status == 'confirmed' and item['kind'] != 'clip' and not annotations:
        raise ValueError('Confirmed frame needs annotations')
    from math import isfinite
    identities = set()
    for a in annotations:
        if a.get('class_name') != ('landmark' if item['kind'] == 'landmark' else 'player_icon'):
            raise ValueError('Invalid reference class')
        if type(a.get('center_readable')) is not bool:
            raise ValueError('Center visibility must be explicit')
        box = a.get('box', [])
        if len(box) != 4 or not all(isinstance(v, (int, float)) and isfinite(v) for v in box) or not (0 <= box[0] < box[2] <= item['width'] and 0 <= box[1] < box[3] <= item['height']):
            raise ValueError('Invalid reference box')
        if a.get('occlusion') not in ('none', 'partial', 'severe', 'unknown'):
            raise ValueError('Invalid occlusion')
        if status != 'uncertain' and a['occlusion'] == 'unknown':
            raise ValueError('Confirmed target needs reviewed occlusion')
        if a.get('center_readable'):
            center = a.get('center_px')
            if not center or len(center) != 2 or not all(isfinite(x) for x in center) or not (0 <= center[0] <= item['width'] and 0 <= center[1] <= item['height']):
                raise ValueError('Readable center needs explicit native coordinates')
        elif a.get('center_px') is not None:
            raise ValueError('Unreadable center must remain unknown')
        if a.get('player_slot'):
            if a['player_slot'] not in range(1, 11) or a['player_slot'] in identities:
                raise ValueError('Invalid or duplicate player slot')
            identities.add(a['player_slot'])
        if item['kind'] == 'landmark' and status == 'confirmed':
            p = a.get('map_point')
            if not a.get('instance_id') or not a.get('center_readable') or not p or len(p) != 2 or not all(isfinite(x) and 0 <= x <= 100 for x in p):
                raise ValueError('Landmark needs stable ID, native point and plot-percent reference')
    if item['kind'] == 'landmark' and record.get('fit_points'):
        raise ValueError('Scoring landmarks cannot be stored as fit points')
    if item['kind'] == 'landmark' and status == 'confirmed':
        minimum = config['landmarks_per_frame']
        if len(annotations) < minimum or len({a['instance_id'] for a in annotations}) != len(annotations) or record.get('independent_landmarks') is not True:
            raise ValueError('At least six unique independent landmarks required')
        xs = [a['center_px'][0] for a in annotations]; ys = [a['center_px'][1] for a in annotations]
        if max(xs) - min(xs) < item['width'] * .4 or max(ys) - min(ys) < item['height'] * .4:
            raise ValueError('Landmarks must be spatially distributed')
    lives = record.get('life_states', [])
    if len(lives) != 10 or any(v not in ('alive', 'dead', 'unknown') for v in lives):
        raise ValueError('Ten explicit life-state entries required')
    if any(a.get('player_slot') and lives[a['player_slot'] - 1] == 'dead' for a in annotations):
        raise ValueError('Visible player icon conflicts with dead reference')
    seconds = record.get('review_seconds', 0)
    if not isinstance(seconds, (int, float)) or not isfinite(seconds) or seconds < 0:
        raise ValueError('Invalid annotation time')
    if item['kind'] == 'clip':
        if record.get('clip_fully_watched') is not True:
            raise ValueError('Clip reference requires watching the complete interval')
        if record.get('scenario') not in ('ordinary', 'crowded', 'combat', 'invalid_view', 'occlusion', 'unknown'):
            raise ValueError('Clip scenario required')
        boundaries = record.get('boundaries') or []
        none_found = record.get('boundaries_checked_none_found')
        if status != 'uncertain':
            if none_found is True and boundaries:
                raise ValueError('Checked-none-found cannot include boundaries')
            if none_found is not True and not boundaries:
                raise ValueError('Clip needs an explicit checked-none-found choice or noted boundaries')
        for boundary in boundaries:
            if boundary.get('kind') not in ('life_change', 'occlusion', 'identity', 'invalid_view'):
                raise ValueError('Invalid boundary type')
            lo, hi = boundary['earliest_ms'], boundary['latest_ms']
            if not all(isfinite(v) for v in (lo, hi)) or not item['start_ms'] <= lo <= hi <= item['end_ms']:
                raise ValueError('Boundary window outside clip')
            if not boundary.get('note'):
                raise ValueError('Boundary requires interpretation/evidence note')
    return when


def import_reviews(root, incoming):
    manifest, _ = verify_batch(root)
    config = load_acceptance_config(root, manifest)
    data = read(incoming)
    pid = data.get('packet_id', '')
    if len(pid) != 64 or any(c not in '0123456789abcdef' for c in pid) or data.get('version') != VERSION:
        raise ValueError('Invalid review packet identity')
    packet = read(root / 'review-packets' / pid / 'packet.json')
    if store.digest({k: v for k, v in packet.items() if k != 'packet_id'}) != pid or packet['selection_sha256'] != sha256(root / 'selection.json'):
        raise ValueError('Changed packet or selection')
    sources = {r['id']: r for r in packet['images']}
    records = data.get('reviews', [])
    if not records or len({r['id'] for r in records}) != len(records):
        raise ValueError('Empty or duplicate review records')
    with store.locked(root / '.review-lock'):
        path = root / 'reviews.json'
        state = read(path) if path.exists() else {'version': VERSION, 'rows': {}}
        for record in records:
            source = sources.get(record['id'])
            if not source:
                raise ValueError('Review item outside packet')
            when = validate_review(record, source, config)
            clean = {k: v for k, v in record.items() if k not in ('packet_id', 'prediction_exposed', 'reference_predictions_loaded')}
            clean.update(packet_id=pid, prediction_exposed=source['prediction_exposed'], reference_predictions_loaded=False)
            old = state['rows'].get(record['id'])
            if old == clean:
                continue
            if old and when <= datetime.fromisoformat(old['reviewed_at'].replace('Z', '+00:00')):
                raise ValueError('Stale review cannot overwrite correction')
            if old and old['packet_id'] != pid and source.get('base_revision') != store.digest(old):
                raise ValueError('Conflicting revision; export fresh packet')
            state['rows'][record['id']] = clean
        immutable_json(root / 'review-history' / f'{store.digest(data)}.json', data)
        store.atomic_json(path, state)
    export_pages(root)
    return _report(root, enforce_formal=False)


def import_setup(root, path):
    manifest, selection = verify_batch(root)
    data = read(path)
    if data.get('version') != VERSION or data.get('batch_id') != root.name:
        raise ValueError('Setup belongs to another batch')
    if data.get('reviewer_type') != 'human' or not data.get('reviewer'):
        raise ValueError('Setup requires human reviewer')
    when = datetime.fromisoformat(data['reviewed_at'].replace('Z', '+00:00'))
    if when.tzinfo is None:
        raise ValueError('Setup timestamp requires timezone')
    sources = {s['map_id']: s for s in manifest['sources']}
    if set(data['inputs']) != set(sources):
        raise ValueError('Setup must include both sources')
    for mid, payload in data['inputs'].items():
        inp = VideoInput.model_validate(payload)
        if not formal_verdict_allowed(inp.schema_version):
            raise ValueError('v1 input cannot receive a v2 formal acceptance import')
        expected = draft_input(sources[mid])
        if inp.asset_id != sources[mid]['asset_id'] or inp.map_uid != expected['map_uid'] or [p.player_uid for p in inp.roster] != [p['player_uid'] for p in expected['roster']]:
            raise ValueError('Stable source/roster identity changed')
        if [r.round_num for r in inp.rounds] != [r['round_num'] for r in sources[mid]['rounds']]:
            raise ValueError('Rounds changed; prepare a new source plan')
        for rnd, original in zip(inp.rounds, expected['rounds']):
            if rnd.round_uid != original['round_uid']:
                raise ValueError('Round UID changed')
            # Sampling must remain from the same frozen temporal population.
            declared_start = rnd.video_start_ms if rnd.video_start_ms is not None else rnd.spans[0].video_start_ms
            declared_end = rnd.video_end_ms if rnd.video_end_ms is not None else rnd.spans[-1].video_end_ms
            if (rnd.spans[0].video_start_ms != original['spans'][0]['video_start_ms']
                    or rnd.spans[-1].video_end_ms != original['spans'][-1]['video_end_ms']
                    or declared_start != original['video_start_ms'] or declared_end != original['video_end_ms']):
                raise ValueError('Corrected outer boundaries require a new source plan and batch')
            if rnd.verified:
                assert_time_ready(rnd)
    if data.get('skills'):
        raise ValueError('Auxiliary skill review must be imported separately from pure video inputs')
    with store.locked(root / '.review-lock'):
        destination = root / 'setup-reviewed.json'
        if destination.exists():
            old = read(destination)
            if data == old:
                return _report(root, enforce_formal=False)
            if when <= datetime.fromisoformat(old['reviewed_at'].replace('Z', '+00:00')):
                raise ValueError('Stale setup revision')
        immutable_json(root / 'setup-history' / f'{store.digest(data)}.json', data)
        store.atomic_json(destination, data)
        for mid, payload in data['inputs'].items():
            store.atomic_json(root / 'inputs' / f'{mid}.json', payload)
    return _report(root, enforce_formal=False)


def import_skills(root, path):
    manifest, _ = verify_batch(root)
    data = read(path)
    if data.get('version') != VERSION or data.get('batch_id') != root.name or data.get('mode') != 'skills':
        raise ValueError('Skill review belongs to another batch or mode')
    if data.get('reviewer_type') != 'human' or not data.get('reviewer'):
        raise ValueError('Skill review requires human provenance')
    when = datetime.fromisoformat(data['reviewed_at'].replace('Z', '+00:00'))
    if when.tzinfo is None:
        raise ValueError('Review timestamp needs timezone')
    inventory = {r['id']: r for r in read(root / 'skill-inventory.json')['rows']}
    rows = data.get('skills', [])
    if len(rows) != len(inventory) or {s['id'] for s in rows} != set(inventory):
        raise ValueError('Skill inventory rows changed')
    assets = {s['map_id']: s['asset_id'] for s in manifest['sources']}
    for s in rows:
        original = inventory[s['id']]
        if any(s[k] != original[k] for k in ('map_id', 'agent', 'ability_id')):
            raise ValueError('Skill identity changed')
        if s['status'] not in ('unverified', 'reviewed'):
            raise ValueError('Invalid skill review status')
        for k in ('shape_identifiable', 'ability_identifiable', 'owner_identifiable', 'active_identifiable', 'minimap_observed'):
            if s.get(k) is not None and type(s[k]) is not bool:
                raise ValueError('Skill judgements must be true/false/unknown')
        claims_absence = s.get('minimap_observed') is False or s.get('visual_category') == 'no_observed_minimap_effect'
        conditions = ' '.join(s.get('minimap_observation_conditions') or []).lower()
        if claims_absence:
            if not s.get('minimap_observation_conditions'):
                raise ValueError('A claim of no minimap effect needs observation conditions')
            if any(phrase in conditions for phrase in ABSENCE_PHRASES):
                raise ValueError('Not seeing an ability in these six rounds is not a minimap-effect conclusion')
            if s['status'] != 'reviewed' or not s.get('evidence'):
                raise ValueError('No-minimap-effect claims need video evidence; otherwise stay unverified')
        if s['status'] == 'unverified' and not s.get('missing_evidence'):
            raise ValueError('Unverified skill rows must say what evidence is missing')
        if s['status'] == 'reviewed':
            if not s.get('evidence') or not s.get('display_conditions'):
                raise ValueError('Reviewed skill requires video evidence and display conditions')
            from .schema import Evidence
            for e in s['evidence']:
                if Evidence.model_validate(e).asset_id != assets[s['map_id']]:
                    raise ValueError('Skill evidence belongs to another source')
    with store.locked(root / '.review-lock'):
        destination = root / 'skills-reviewed.json'
        if destination.exists():
            old = read(destination)
            if old == data:
                return _report(root, enforce_formal=False)
            if when <= datetime.fromisoformat(old['reviewed_at'].replace('Z', '+00:00')):
                raise ValueError('Stale skill revision')
        immutable_json(root / 'skill-history' / f'{store.digest(data)}.json', data)
        store.atomic_json(destination, data)
    return _report(root, enforce_formal=False)


def aggregate_time(inp):
    total = {'round_video_ms': 0.0, 'video_ms_by_kind': {kind: 0.0 for kind in ('live', 'pause', 'replay', 'missing')},
             'unclassified_ms': 0.0, 'layout_invalid_union_ms': 0.0, 'layout_invalid_end_unknown': False,
             'registration_interruption_union_ms': 0.0, 'registration_end_unknown': False,
             'unmapped_action_ms': 0.0, 'rounds': []}
    for rnd in inp.rounds:
        status = classify_round_time(rnd)
        total['rounds'].append({'round_uid': rnd.round_uid, 'round_num': rnd.round_num, **status})
        for key in ('round_video_ms', 'unclassified_ms', 'layout_invalid_union_ms',
                    'registration_interruption_union_ms', 'unmapped_action_ms'):
            total[key] += status[key]
        total['layout_invalid_end_unknown'] = total['layout_invalid_end_unknown'] or status['layout_invalid_end_unknown']
        total['registration_end_unknown'] = total['registration_end_unknown'] or status['registration_end_unknown']
        for kind, amount in status['video_ms_by_kind'].items():
            total['video_ms_by_kind'][kind] = total['video_ms_by_kind'].get(kind, 0.0) + amount
    return total


def load_item_proposals(root, item_id):
    path = Path(root) / 'proposals' / f'{item_id}.json'
    if not path.exists():
        return []
    data = read(path)
    if data.get('status') != 'proposal':
        raise ValueError('Proposal artifact has a non-proposal status')
    return data.get('candidates', [])


def _report(root, *, enforce_formal):
    manifest, selection = verify_batch(root)
    if enforce_formal:
        validate_formal_batch(root, manifest)
    config = load_acceptance_config(root, manifest)
    records = read(root / 'reviews.json')['rows'] if (root / 'reviews.json').exists() else {}
    item_lookup = {r['id']: r for r in selection['rows']}
    for key, record in records.items():
        if key not in item_lookup or record.get('id') != key:
            raise ValueError('Saved reference outside frozen selection')
        validate_review(record, item_lookup[key], config)
    setup = read(root / 'setup-reviewed.json') if (root / 'setup-reviewed.json').exists() else None
    sources, errors, repairs = [], [], []
    software_ok = formal_verdict_allowed(manifest.get('version'))
    if not software_ok:
        errors.append('legacy protocol cannot receive a current formal acceptance verdict')
    for s in manifest['sources']:
        items = [r for r in selection['rows'] if r['map_id'] == s['map_id']]

        def accepted(item, *statuses):
            rec = records.get(item['id'])
            return bool(rec and rec.get('status') in statuses)

        counts = {k: sum(i['kind'] == k and accepted(i, 'confirmed', 'negative') for i in items) for k in ('frame', 'clip', 'landmark')}
        group_counts = {
            'blind_frame': sum(i['kind'] == 'frame' and i.get('review_group') == 'blind' and accepted(i, 'confirmed', 'negative') for i in items),
            'assisted_frame': sum(i['kind'] == 'frame' and i.get('review_group') == 'assisted' and accepted(i, 'confirmed', 'negative') for i in items),
            'blind_clip': sum(i['kind'] == 'clip' and i.get('review_group') == 'blind' and accepted(i, 'confirmed', 'negative') for i in items),
            'assisted_clip': sum(i['kind'] == 'clip' and i.get('review_group') == 'assisted' and accepted(i, 'confirmed', 'negative') for i in items),
        }
        annotation_counts = {
            'reviewed_items': sum(accepted(i, 'confirmed', 'negative') for i in items),
            'reviewed_frames': counts['frame'],
            'scorable_centers': 0,
            'named_identities': 0,
            'life_state_entries': 0,
            'life_state_decisions': 0,
            'negative_items': 0,
            'uncertain_items': 0,
            'unresolvable_centers': 0,
        }
        for item in items:
            rec = records.get(item['id'])
            if not rec or rec.get('status') not in ('confirmed', 'negative', 'uncertain'):
                continue
            annotation_counts['negative_items'] += rec.get('status') == 'negative'
            annotation_counts['uncertain_items'] += rec.get('status') == 'uncertain'
            if rec.get('status') != 'confirmed':
                continue
            life_states = rec.get('life_states') or []
            annotation_counts['life_state_entries'] += len(life_states)
            annotation_counts['life_state_decisions'] += sum(value in ('alive', 'dead') for value in life_states)
            if item['kind'] == 'frame':
                for annotation in rec.get('annotations') or []:
                    if annotation.get('center_readable'):
                        annotation_counts['scorable_centers'] += 1
                    else:
                        annotation_counts['unresolvable_centers'] += 1
                    if annotation.get('player_slot'):
                        annotation_counts['named_identities'] += 1
        scenarios = Counter(records[i['id']].get('scenario') for i in items if i['kind'] == 'clip' and accepted(i, 'confirmed', 'negative', 'uncertain'))
        ready = False
        time_coverage = None
        if setup:
            try:
                inp = VideoInput.model_validate(setup['inputs'][s['map_id']])
                if not formal_verdict_allowed(inp.schema_version):
                    software_ok = False
                    errors.append(f'{s["map_id"]}: legacy input cannot receive a current formal acceptance verdict')
                time_coverage = aggregate_time(inp)
                verified = [rnd for rnd in inp.rounds if rnd.verified]
                if len(verified) == len(inp.rounds):
                    inp.require_ready()
                    ready = time_coverage['unclassified_ms'] == 0
                for rnd_status in time_coverage['rounds']:
                    if any(rnd.verified and rnd.round_uid == rnd_status['round_uid'] and not rnd_status['ready'] for rnd in inp.rounds):
                        software_ok = False
                        ready = False
                        errors.append(f'{s["map_id"]} {rnd_status["round_uid"]}: unclassified_ms={rnd_status["unclassified_ms"]}')
                for item in items:
                    if item['kind'] != 'frame':
                        continue
                    rnd = next(r for r in inp.rounds if r.round_num == item['round_num'])
                    if not any(span.kind == 'live' and span.video_start_ms <= item['video_ms'] < span.video_end_ms for span in rnd.spans):
                        ready = False
                        errors.append(f'{item["id"]}: sampling population includes non-live/unknown interval; regenerate')
            except ValueError as exc:
                ready = False
                software_ok = False
                errors.append(f'{s["map_id"]}: {exc}')
        landmark_errors, landmark_rounds, landmark_frames, landmark_ids = [], {}, 0, []
        import numpy as np
        matrix = np.asarray(s['registration_candidate']['homography'], dtype=float)
        for item in items:
            rec = records.get(item['id'])
            if item['kind'] != 'landmark' or not rec or rec['status'] != 'confirmed':
                continue
            if rec.get('fit_points'):
                software_ok = False
                errors.append(f'{item["id"]}: scoring landmarks cannot be stored as fit points')
            landmark_frames += 1
            landmark_ids.append({a['instance_id'] for a in rec['annotations']})
            for a in rec['annotations']:
                expected = np.linalg.inv(matrix) @ np.array([*a['map_point'], 1.0])
                expected = expected[:2] / expected[2] - np.array(item['roi_px'][:2])
                landmark_errors.append(float(np.linalg.norm(expected - np.array(a['center_px']))))
                landmark_rounds[str(item['round_num'])] = landmark_rounds.get(str(item['round_num']), 0) + 1
        if landmark_errors:
            repairs.append({'map_id': s['map_id'], 'kind': 'landmark_error', 'blocking': False,
                            'sample_size': len(landmark_errors), 'by_round': landmark_rounds,
                            'p95_px': float(np.percentile(landmark_errors, 95)),
                            'note': 'Landmark error is reported for later repair and is not an acceptance threshold'})
        skills = [r for r in (read(root / 'skills-reviewed.json')['skills'] if (root / 'skills-reviewed.json').exists()
                             else read(root / 'skill-inventory.json')['rows']) if r['map_id'] == s['map_id']]
        for row in skills:
            if row.get('status') not in ('unverified', 'reviewed') or (row.get('status') == 'unverified' and not row.get('missing_evidence')):
                errors.append(f'{row["id"]}: skill row needs a check status and, when unverified, what evidence is missing')
        scenarios_needed = config['difficult_scenarios']
        difficult = sum(i['kind'] == 'clip' and accepted(i, 'confirmed') and records[i['id']].get('scenario') in scenarios_needed for i in items)
        required = {'frame': config['frames_per_source'], 'clip': 0,
                    'landmark': config['landmark_frames_per_source'], **{
                        'blind_frame': config['blind_frames_per_source'],
                        'assisted_frame': config['assisted_frames_per_source'],
                        'blind_clip': 0, 'assisted_clip': 0}}
        uncertain = sum(records[i['id']]['status'] == 'uncertain' for i in items if i['id'] in records)
        negative = sum(records[i['id']]['status'] == 'negative' for i in items if i['id'] in records)
        sufficiency_config = config['reference_sufficiency']
        thresholds = sufficiency_config.get('thresholds')
        required_nonempty = sufficiency_config.get('required_nonempty') or []
        nonempty_ok = all(annotation_counts.get(field, 0) > 0 for field in required_nonempty)
        threshold_ok = bool(thresholds) and all(
            annotation_counts[field.removeprefix('min_').removesuffix('_per_source')] >= value
            for field, value in thresholds.items()
        )
        sufficiency_ready = nonempty_ok and threshold_ok
        sources.append({'map_id': s['map_id'], 'split': s['split'], 'input_ready': ready, 'time_coverage': time_coverage,
                        'reviewed': counts, 'group_reviewed': group_counts, 'required': required,
                        'annotation_counts': annotation_counts, 'uncertain': uncertain, 'negative': negative,
                        'reference_sufficiency': {
                            'status': sufficiency_config.get('status'),
                            'thresholds': thresholds,
                            'nonempty_ok': nonempty_ok,
                            'threshold_ok': threshold_ok,
                            'ready': sufficiency_ready,
                        },
                        'scenarios': dict(scenarios), 'not_covered': [k for k in ('ordinary', 'combat', 'crowded', 'invalid_view') if not scenarios[k]],
                        'difficult_clips_reviewed': difficult,
                        'challenge_windows_selected': len(s.get('challenge_windows', [])),
                        'clip_review_required': config['clip_review_required'],
                        'clip_review_status': 'optional_reference_available' if counts['clip'] else 'deferred',
                        'independent_landmarks_scored': len(landmark_errors),
                        'landmark_frames_scored': landmark_frames,
                        'stable_landmark_ids': len(set.intersection(*landmark_ids)) if landmark_ids else 0,
                        'landmark_error_px_p95': float(np.percentile(landmark_errors, 95)) if landmark_errors else None,
                        'landmark_error_sample_size': len(landmark_errors),
                        'landmark_error_by_round': landmark_rounds,
                        'skills_reviewed': sum(r['status'] == 'reviewed' for r in skills), 'skills_total': len(skills),
                        'skills_check_status': all(r.get('status') in ('unverified', 'reviewed') and (r['status'] != 'unverified' or r.get('missing_evidence')) for r in skills),
                        'review_minutes': sum(float(records[i['id']].get('review_seconds', 0)) / 60 for i in items if i['id'] in records)})
    reference_ok = bool(sources) and all(
        s['input_ready'] and all(s['reviewed'][k] >= s['required'][k] for k in ('frame', 'clip', 'landmark'))
        and all(s['group_reviewed'][k] >= s['required'][k] for k in s['group_reviewed'])
        and s['landmark_frames_scored'] >= config['landmark_frames_per_source']
        and s['stable_landmark_ids'] >= config['shared_landmark_ids_per_source']
        and s['skills_check_status'] and s['reference_sufficiency']['ready']
        for s in sources) and not any('regenerate' in e or 'skill row' in e or '评估材料不足' in e for e in errors)
    if config['reference_sufficiency']['status'] == 'pending_protocol_decision':
        errors.append('参考充分性门槛未冻结：acceptance-config.reference_sufficiency.thresholds 为 null')
    if not reference_ok:
        errors.append('评估材料不足')
    material_complete = software_ok and reference_ok and not any(
        'unclassified_ms' in e or 'cannot receive' in e for e in errors
    )
    synthetic_validation = config['reference_sufficiency']['status'] == 'synthetic_validation_only'
    stage0_complete = material_complete and not synthetic_validation
    status = (
        'synthetic_validation_only' if material_complete and synthetic_validation
        else 'ready_for_stage1' if material_complete
        else 'reference_pending'
    )
    value = {'version': VERSION, 'protocol': VERSION, 'batch_id': root.name,
             'status': status,
             'tools_status': 'available_validation_report_separate',
             'software_checks_passed': software_ok and not any('unclassified_ms' in e or 'cannot receive' in e or 'fit points' in e for e in errors),
             'reference_complete': reference_ok, 'stage0_complete': stage0_complete,
             'evaluation_material_note': (
                 '合成验证配置；不得冻结为阶段 0 正式结论' if material_complete and synthetic_validation
                 else None if reference_ok else '评估材料不足'
             ),
             'validation_origin': 'synthetic_unit_test' if synthetic_validation else 'production',
             'sources': sources, 'errors': errors, 'follow_up_repairs': repairs,
             'model_metrics': {}, 'model_thresholds': None, 'acceptance_config': config,
             'continuous_trajectory_evaluation': {
                 'status': 'not_evaluated',
                 'required_for_stage0': False,
                 'metrics': {'identity_switches': None, 'identity_recovery_time_ms': None,
                             'gap_position_error_px': None},
                 'reason': 'Selected windows and optional clip reviews do not establish measured trajectory metrics',
             },
             'reference_sufficiency': config['reference_sufficiency'],
             'skill_inventory_scope': 'actual_roster_cast_ids; unverified entries remain explicit and list missing evidence',
             'holdout_audit': manifest.get('holdout_audit'),
             'reference_predictions_loaded': False, 'history_prediction_exposed': True}
    store.atomic_json(root / 'quality.json', value)
    lines = ['# 轨迹阶段 0 验收', '',
             f'软件检查：{value["software_checks_passed"]}。人工参考完整：{value["reference_complete"]}。阶段完成：{value["stage0_complete"]}。',
             f'状态：{value["status"]}。预标、草稿和助手观看都不计入人工完成数。', '']
    if value['evaluation_material_note']:
        lines.append(value['evaluation_material_note'])
        lines.append('')
    lines += ['困难窗口已选取与片段已标注分开记录；片段详细标注可选，不阻塞阶段 0。连续轨迹指标未测量，不视为通过。', '',
              '| 来源 | 输入 | 帧 | 已选窗口 / 可选已标片段 | 地标帧 | 可评分中心 | 具名身份 | 生命判定 | 负样本 | 不确定 | 不可读中心 |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
    for s in sources:
        req = s['required']
        counts = s['annotation_counts']
        lines.append(f'| {s["map_id"]} | {s["input_ready"]} | {s["reviewed"]["frame"]} / {req["frame"]} | {s["challenge_windows_selected"]} / {s["reviewed"]["clip"]}（可选） | {s["reviewed"]["landmark"]} / {req["landmark"]} | {counts["scorable_centers"]} | {counts["named_identities"]} | {counts["life_state_decisions"]} | {counts["negative_items"]} | {counts["uncertain_items"]} | {counts["unresolvable_centers"]} |')
        if s['time_coverage']:
            cov = s['time_coverage']
            lines.append(f'|  | 时长 {cov["round_video_ms"]} | 未分类 {cov["unclassified_ms"]} | 行动时钟未映射 {cov["unmapped_action_ms"]} | 布局失效并集 {cov["layout_invalid_union_ms"]} | 配准中断并集 {cov["registration_interruption_union_ms"]} |  |  |  |  |  |')
    lines += ['', '模型准确率、覆盖率与性能尚未测量；model_thresholds 保持 null。高地标误差进入后续修复清单，不作为未测量的准确率门槛。',
              '不可判样本单独计数，不计入正确负样本。无提示页在辅助页之前导入。旧批次只归档，不覆盖。',
              '技能清单保留未核对项，并写明缺什么；未在这六个回合出现不是“没有小地图表现”。']
    if errors:
        lines += ['', *errors]
    (root / 'quality.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return value


def report(root):
    """Produce the formal report after the shared formal-sampling gate."""
    return _report(root, enforce_formal=True)


def freeze(root):
    manifest, _ = verify_batch(root, media=True)
    validate_formal_batch(root, manifest)
    if not formal_verdict_allowed(manifest.get('version')):
        raise ValueError('Legacy batch cannot be frozen as a current formal acceptance verdict')
    config = load_acceptance_config(root, manifest)
    if config['reference_sufficiency']['status'] == 'synthetic_validation_only':
        raise ValueError('Synthetic validation references cannot be frozen')
    quality = report(root)
    if not quality['software_checks_passed'] or not quality['reference_complete'] or not quality['stage0_complete']:
        raise ValueError('Stage 0 references or inputs are incomplete; see quality.md')
    if quality.get('status') != 'ready_for_stage1':
        raise ValueError('Stage 0 references or inputs are incomplete; see quality.md')
    payload = {'version': VERSION, 'protocol': VERSION, 'manifest_sha256': sha256(root / 'run-manifest.json'),
               'selection_sha256': sha256(root / 'selection.json'), 'code_sha256': manifest.get('code_sha256'),
               'acceptance_config': config, 'reviews': read(root / 'reviews.json'),
               'setup': read(root / 'setup-reviewed.json'), 'quality': quality,
               'skills': read(root / 'skills-reviewed.json') if (root / 'skills-reviewed.json').exists() else read(root / 'skill-inventory.json')}
    target = root / 'snapshots' / store.digest(payload)
    immutable_json(target / 'reference.json', payload)
    return {'snapshot': str(target), 'stage0_complete': True, 'status': 'ready_for_stage1'}


def proposal_times(stamps):
    """5 fps candidates, deduped by source PTS. Sampling never invents a timestamp."""
    chosen, last = [], None
    for stamp in stamps:
        if any(abs(stamp - previous) <= 1e-6 for previous in chosen):
            continue
        if last is None or stamp - last >= 200 - 1e-6:
            chosen.append(stamp)
            last = stamp
    return chosen


def normalize_candidate(raw):
    side, agent = str(raw['raw_class']).split('_', 1)
    return {'class_name': 'player_icon', 'raw_class': raw['raw_class'],
            'agent_hint': agent_key(agent.lower().replace('brimstione', 'brimstone')), 'side_hint': side.lower(),
            'box': [float(v) for v in raw['box']], 'score': float(raw['score']), 'hint_only': True,
            'source_pts_ms': raw.get('source_pts_ms')}


def rows_from_ultralytics(result, names):
    boxes = result.boxes
    rows = []
    for box, score, cid in zip(boxes.xyxy, boxes.conf, boxes.cls):
        rows.append({'box': box.tolist(), 'raw_class': names[int(cid)], 'score': float(score)})
    return rows


def predict_v7(image, *, model, config):
    """Locked to the existing public-icon probe path. Does not train or change eligibility."""
    if config.get('production_eligible') is not False:
        raise ValueError('Production eligibility must stay false')
    if sha256(Path(config['weights'])) != config['model_sha256']:
        raise ValueError('Model hash changed')
    result = model.predict(image, imgsz=640, conf=0.20, iou=0.5, device=0, verbose=False)[0]
    names = getattr(result, 'names', None) or model.names
    return rows_from_ultralytics(result, names)


def _clip_proposal_frames(item, manifest):
    from .media import frames
    source = next(s for s in manifest['sources'] if s['map_id'] == item['map_id'])
    return list(frames(Path(source['media_path']), item['start_ms'], item['end_ms'], 5))


def propose(root, *, predict=None, frames_for=None, candidate_path=None, frames_only=False):
    """Write assisted proposals only. Blind items and human reviews are left untouched."""
    manifest, selection = verify_batch(root)
    config = read(Path(candidate_path or V7_CANDIDATE))
    if config.get('production_eligible') is not False:
        raise ValueError('Production eligibility must stay false')
    if predict is None:
        from ultralytics import YOLO
        model = YOLO(config['weights'])
        def predict(image, **kwargs):
            if kwargs != {'imgsz': 640, 'conf': 0.20, 'iou': 0.5, 'device': 0, 'verbose': False}:
                raise ValueError('Inference parameters are locked')
            return predict_v7(image, model=model, config=config)
    reviews_path = root / 'reviews.json'
    before = reviews_path.read_bytes() if reviews_path.exists() else None
    written = []
    locked = {'imgsz': 640, 'conf': 0.20, 'iou': 0.5, 'device': 0, 'verbose': False}
    for item in selection['rows']:
        if item.get('review_group') != 'assisted':
            continue
        if frames_only and item['kind'] != 'frame':
            continue
        if item['kind'] == 'frame':
            samples = [(item['video_ms'], str(contained(root, item['image_path'])))]
        else:
            raw_samples = frames_for(item) if frames_for else _clip_proposal_frames(item, manifest)
            kept = set(proposal_times([stamp for stamp, _ in raw_samples]))
            samples, seen = [], set()
            for stamp, image in raw_samples:
                if stamp in kept and stamp not in seen:
                    samples.append((stamp, image))
                    seen.add(stamp)
        candidates = []
        for stamp, image in samples:
            for raw in predict(image, **locked):
                candidates.append(normalize_candidate({**raw, 'source_pts_ms': stamp}))
        payload = {'version': VERSION, 'status': 'proposal', 'item_id': item['id'],
                   'model': {'role': config.get('role'), 'weights': config.get('weights'),
                             'model_sha256': config.get('model_sha256'), 'production_eligible': False},
                   'parameters': {'imgsz': 640, 'conf': 0.20, 'iou': 0.5, 'device': 0},
                   'source': {'asset_id': item['asset_id'], 'map_id': item['map_id'], 'video_ms': item['video_ms'],
                              'image_sha256': item['image_sha256']},
                   'candidates': candidates, 'history': []}
        dest = root / 'proposals' / f'{item["id"]}.json'
        if dest.exists():
            old = read(dest)
            if old.get('candidates') != candidates:
                payload['history'] = [*old.get('history', []), {'candidates': old.get('candidates'), 'parameters': old.get('parameters')}]
        store.atomic_json(dest, payload)
        written.append(item['id'])
    store.atomic_json(root / 'proposals' / 'index.json', {'version': VERSION, 'status': 'proposal', 'items': written, 'auto_verified': False})
    after = reviews_path.read_bytes() if reviews_path.exists() else None
    if after != before:
        raise ValueError('Proposals cannot auto-verify or rewrite reviews')
    return {'status': 'proposal', 'items': written, 'auto_verified': False}


def write_draft_setup(base=store.ROOT, output=None, *, visual_boundaries=False):
    """Working page for the two review VODs. Not a formal acceptance batch and not prepare()."""
    output = Path(output or (DEFAULT_ROOT / 'draft-setup'))
    archive = (DEFAULT_ROOT / '9a0743834e8c36624b2c').resolve()
    resolved = output.resolve()
    if resolved == archive or archive in resolved.parents:
        raise ValueError('Draft setup cannot be written into the archived batch')
    if (output / 'run-manifest.json').exists() or (output / 'quality.json').exists() or (output / 'selection.json').exists():
        raise ValueError('Draft setup refuses to overwrite a batch directory')
    plan = source_plan(base)
    output.mkdir(parents=True, exist_ok=True)
    boundary_proposals = None
    if visual_boundaries:
        from .minimap_boundaries import build_proposals
        boundary_proposals = build_proposals(plan, output / 'boundary-proposals')
    inputs, sources = {}, []
    for source in plan['sources']:
        media = Path(source['media_path'])
        if not media.is_file():
            raise ValueError(f'Missing local media: {media}')
        doc = draft_input(source)
        checked = VideoInput.model_validate(doc)
        if checked.roster_verified or any(rnd.verified for rnd in checked.rounds):
            raise ValueError('Prefill must not mark verification')
        inputs[source['map_id']] = doc
        sources.append({'map_id': source['map_id'], 'split': source['split'], 'asset_id': source['asset_id'],
                        'media_path': source['media_path'], 'video_url': local_url(media, output),
                        'roi_px': source['roi_px']})
    payload = {'version': VERSION, 'batch_id': 'draft-setup', 'mode': 'video_input', 'draft_only': True,
               'formal_acceptance': False, 'stage0_complete': False,
               'note': '草稿工作页，不是正式验收批次。VLR 预填只供对照录像，不算核验。归档批次保持只读。',
               'sources': sources, 'inputs': inputs, 'skills': {'rows': []},
               'boundary_proposals': boundary_proposals}
    (output / 'setup.html').write_text(render_setup_html(payload), encoding='utf-8')
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['init', 'audit', 'prepare', 'export', 'import', 'import-setup', 'import-skills', 'freeze', 'check', 'report', 'propose', 'archive', 'draft-setup'])
    p.add_argument('path', type=Path, nargs='?')
    p.add_argument('--batch', type=Path)
    p.add_argument('--base', type=Path, default=store.ROOT)
    p.add_argument('--output', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--visual-boundaries', action='store_true', help='Scan minimap changes for draft boundary proposals')
    p.add_argument('--frames-only', action='store_true', help='For propose, skip assisted clip candidates')
    a = p.parse_args()
    if a.command == 'init':
        target = a.path or a.output / 'source-plan.json'
        immutable_json(target, source_plan(a.base)); result = {'source_plan': str(target)}
    elif a.command == 'audit':
        plan = read(a.path) if a.path else source_plan(a.base)
        result = {'sources': audit_sources(plan['sources']), 'holdout': plan.get('holdout_audit')}
    elif a.command == 'prepare':
        plan = read(a.path) if a.path else source_plan(a.base)
        result = {'batch': str(prepare(plan, a.base, a.output, formal=True).resolve())}
    elif a.command == 'draft-setup':
        root = write_draft_setup(a.base, a.path or (DEFAULT_ROOT / 'draft-setup'), visual_boundaries=a.visual_boundaries)
        result = {'setup_html': str((root / 'setup.html').resolve()), 'formal_acceptance': False, 'stage0_complete': False}
    elif a.command == 'archive':
        if not a.batch and not a.path:
            p.error('--batch is required')
        result = archive_read(a.batch or a.path)
    elif a.command == 'check' and a.path:
        value = read(a.path)
        schema = value.get('schema_version')
        if schema in ('trajectory-input-1', 'trajectory-input-2', 'trajectory-input-3'):
            VideoInput.model_validate(value)
        elif schema in ('trajectory-1', 'trajectory-2'):
            TrajectoryBundle.model_validate(value)
        else:
            raise ValueError('Unknown trajectory schema')
        # A structural check has neither the batch's frozen selection nor human
        # references. Schema eligibility must never be reported as acceptance.
        result = {'contract_valid': True, 'schema': schema,
                  'formal_schema_eligible': formal_verdict_allowed(schema),
                  'formal_acceptance': False}
    else:
        if not a.batch:
            p.error('--batch is required')
        funcs = {'export': export_pages, 'freeze': freeze, 'report': report,
                 'check': lambda root: check_batch(root, media=True)[0]}
        if a.command in ('import', 'import-setup', 'import-skills'):
            if not a.path:
                p.error('Review JSON path is required')
            result = {'import': import_reviews, 'import-setup': import_setup, 'import-skills': import_skills}[a.command](a.batch, a.path)
        elif a.command == 'propose':
            result = propose(a.batch, frames_only=a.frames_only)
        else:
            result = funcs[a.command](a.batch)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
