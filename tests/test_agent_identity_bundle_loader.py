"""Bundle integration fixtures exercise real pixels, masks and Torch batching."""
import copy
import json

import numpy as np
from PIL import Image
import pytest
from torch.utils.data import DataLoader

from src.vod_enrichment.agent_identity_bundle_loader import (
    AgentIdentityBundleDataset, PREPROCESSING_CONTRACT,
    compact_square_rgb128_v1, file_sha256, pixel_sha256,
)


TARGETS = ['astra', 'breach', 'brimstone', 'chamber', 'clove', 'cypher', 'deadlock',
           'fade', 'gekko', 'harbor', 'iso', 'jett', 'kayo', 'killjoy', 'neon',
           'omen', 'phoenix', 'raze', 'reyna', 'sage', 'skye', 'sova', 'tejo',
           'viper', 'vyse', 'waylay', 'yoru', 'veto']


@pytest.fixture
def bundle(tmp_path):
    classes = TARGETS[:-1] + ['non_player']
    rows = []
    definitions = [
        ('human', 'strong_train', 'train', True, 'readable', 'omen', True),
        ('public_weak', 'weak_train', 'train', None, None, 'jett', True),
        ('human', 'negative', 'train', False, 'unknown', 'non_player', True),
        ('human', 'readability', 'train', True, 'unreadable', None, True),
        ('human', 'readability', 'train', True, 'readable', None, True),
        ('human', 'development', 'development', True, 'readable', 'omen', True),
        ('public_weak', 'review', None, True, 'readable', 'jett', False),
    ]
    for i, (trust, pool, split, player, readable, agent, geometry) in enumerate(definitions):
        # A genuinely colored 8-pixel source with fine structure, no fake 128px source.
        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        pixels[:, :, 0] = 10 + i
        pixels[::2, ::2, 1] = 217
        pixels[:, :, 2] = 91
        native = Image.fromarray(pixels)
        native.save(tmp_path / f'native{i}.png')
        standard = compact_square_rgb128_v1(native)
        standard.save(tmp_path / f'standard{i}.png')
        identity = classes.index(agent) if geometry and (player is False or trust == 'public_weak' or readable == 'readable' and agent in classes) else -100
        readability = float(readable == 'readable') if geometry and player is True and readable in ('readable', 'unreadable') else -1.
        rows.append(dict(sample_id=str(i), native_crop_path=f'native{i}.png',
                         native_crop_sha256=file_sha256(tmp_path / f'native{i}.png'),
                         native_pixel_sha256=pixel_sha256(native), crop_path=f'standard{i}.png',
                         crop_sha256=file_sha256(tmp_path / f'standard{i}.png'),
                         pixel_sha256=pixel_sha256(standard), split=split, pool=pool,
                         trust=trust, is_player=player, readability=readable, agent=agent,
                         identity_target=identity, identity_mask=identity != -100,
                         readability_target=readability, readability_mask=readability >= 0,
                         training_eligible=split == 'train', geometry_eligible=geometry,
                         group_id=f'group{i}'))
    manifest = dict(target_agents=TARGETS, experimental_classes=classes,
                    preprocessing_contract=copy.deepcopy(PREPROCESSING_CONTRACT), samples=rows)
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest), encoding='utf-8')
    return path, manifest


def write(bundle):
    path, manifest = bundle
    path.write_text(json.dumps(manifest), encoding='utf-8')
    return path


def test_real_native_pixels_to_torch_batches_with_explicit_weak_opt_in(bundle):
    path, _ = bundle
    strong = AgentIdentityBundleDataset(path)
    assert [r['sample_id'] for r in strong.rows] == ['0', '2', '3', '4']
    assert strong[0]['image'].shape == (3, 128, 128)
    assert strong[0]['image'][1].max() > strong[0]['image'][0].max()
    experimental = AgentIdentityBundleDataset(path, allow_weak=True)
    assert len(experimental) == 5
    batch = next(iter(DataLoader(experimental, batch_size=5)))
    assert batch['image'].shape == (5, 3, 128, 128)
    assert batch['label_trust'] == ['human', 'public_weak', 'human', 'human', 'human']
    assert batch['identity_target'].tolist() == [15, 11, 27, -100, -100]
    assert batch['readability_target'].tolist() == [1., -1., -1., 0., 1.]
    assert batch['sample_weight'].tolist() == [1.] * 5
    assert len(AgentIdentityBundleDataset(path, split='development')) == 1
    assert 'veto' not in experimental.classes


def test_native_retained_and_resize_matches_explicit_pillow_bilinear(bundle):
    path, _ = bundle
    before = file_sha256(path.parent / 'native0.png')
    dataset = AgentIdentityBundleDataset(path)
    with Image.open(path.parent / 'native0.png') as image:
        expected = np.asarray(image.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32) / 255.
    np.testing.assert_array_equal(dataset[0]['image'].numpy().transpose(1, 2, 0), expected)
    assert file_sha256(path.parent / 'native0.png') == before
    with pytest.raises(ValueError, match='RGB square'):
        compact_square_rgb128_v1(Image.new('L', (8, 8)))
    with pytest.raises(ValueError, match='RGB square'):
        compact_square_rgb128_v1(Image.new('RGB', (8, 7)))


@pytest.mark.parametrize('change,message', [
    (dict(agent='hush'), 'Unsupported agent'),
    (dict(agent='non_player'), 'cannot become non_player'),
    (dict(identity_target=27), 'semantic labels'),
    (dict(geometry_eligible=False), 'Ineligible'),
    (dict(origin_split='development'), 'Held-out origin'),
    (dict(split='validation'), 'Unsupported split'),
    (dict(trust='public_weak'), 'promoted'),
])
def test_refuse_inconsistent_labels_geometry_trust_and_splits(bundle, change, message):
    bundle[1]['samples'][0].update(change)
    with pytest.raises(ValueError, match=message):
        AgentIdentityBundleDataset(write(bundle), allow_weak=True)


def test_reject_tampered_pixels_and_post_load_tampering(bundle):
    dataset = AgentIdentityBundleDataset(bundle[0])
    Image.new('RGB', (128, 128)).save(bundle[0].parent / 'standard0.png')
    with pytest.raises(ValueError, match='byte hash'):
        dataset[0]
    with pytest.raises(ValueError, match='byte hash'):
        AgentIdentityBundleDataset(bundle[0])


def test_refuse_duplicate_source_group_across_development_and_train(bundle):
    bundle[1]['samples'][5]['group_id'] = 'group0'
    with pytest.raises(ValueError, match='cross splits'):
        AgentIdentityBundleDataset(write(bundle))


def test_preprocessing_contract_and_render_are_enforced(bundle):
    bundle[1]['preprocessing_contract']['interpolation'] = 'NEAREST'
    with pytest.raises(ValueError, match='contract'):
        AgentIdentityBundleDataset(write(bundle))
    bundle[1]['preprocessing_contract'] = copy.deepcopy(PREPROCESSING_CONTRACT)
    image = Image.new('RGB', (128, 128), 'blue')
    image.save(bundle[0].parent / 'standard0.png')
    row = bundle[1]['samples'][0]
    row.update(crop_sha256=file_sha256(bundle[0].parent / 'standard0.png'), pixel_sha256=pixel_sha256(image))
    with pytest.raises(ValueError, match='differs from declared preprocessing'):
        AgentIdentityBundleDataset(write(bundle))


def test_source_public_split_is_provenance_not_a_new_independent_evaluation(bundle):
    bundle[1]['samples'][1]['origin_split'] = 'validation'
    assert len(AgentIdentityBundleDataset(write(bundle), allow_weak=True)) == 5


def test_weak_geometry_review_cannot_enter_training_even_opted_in(bundle):
    row = bundle[1]['samples'][1]
    row.update(pool='review', split=None, training_eligible=False, geometry_eligible=False,
               identity_mask=False, identity_target=-100)
    dataset = AgentIdentityBundleDataset(write(bundle), allow_weak=True)
    assert '1' not in [r['sample_id'] for r in dataset.rows]


def test_preserved_candidate_label_and_records_cannot_disagree(bundle):
    bundle[1]['samples'][1]['candidate_agent'] = 'omen'
    with pytest.raises(ValueError, match='Candidate label differs'):
        AgentIdentityBundleDataset(write(bundle), allow_weak=True)
    bundle[1]['samples'][1]['candidate_agent'] = 'jett'
    bundle[1]['records'] = 'records.jsonl'
    (bundle[0].parent / 'records.jsonl').write_text('{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='records.jsonl differ'):
        AgentIdentityBundleDataset(write(bundle))


def test_unknown_series_public_cannot_become_development_evidence(bundle):
    row = bundle[1]['samples'][1]
    row.update(pool='development', split='development', training_eligible=False,
               identity_target=-100, identity_mask=False)
    with pytest.raises(ValueError, match='training-only'):
        AgentIdentityBundleDataset(write(bundle), split='development')
