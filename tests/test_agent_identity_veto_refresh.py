import copy
import torch
from src.vod_enrichment.agent_identity_bundle_train import BundleIdentityModel, warm_start_by_class, FORMAT, NORMALIZATION
from src.vod_enrichment.agent_identity_bundle_loader import PREPROCESSING_CONTRACT
from src.vod_enrichment.agent_identity_veto_refresh import protect_new_rows, embargoed


def test_warm_start_copies_names_including_shifted_nonplayer(tmp_path):
    old = BundleIdentityModel(['viper', 'yoru', 'non_player'])
    with torch.no_grad():
        for i in range(3):
            old.identity_head.weight[i].fill_(i+1)
            old.identity_head.bias[i].fill_(i+1)
    checkpoint = tmp_path/'parent.pt'
    torch.save(dict(metadata=dict(class_order=list(old.classes), format=FORMAT, normalization=NORMALIZATION, preprocessing_contract=PREPROCESSING_CONTRACT), model_state=old.state_dict()), checkpoint)
    new = BundleIdentityModel(['veto', 'viper', 'yoru', 'non_player'])
    veto = new.identity_head.weight[0].detach().clone()
    report = warm_start_by_class(new, checkpoint)
    assert report['new_classes'] == ['veto']
    assert torch.equal(new.identity_head.weight[0], veto)
    for i, name in enumerate(old.classes):
        j = new.classes.index(name)
        assert torch.equal(new.identity_head.weight[j], old.identity_head.weight[i])
        assert torch.equal(new.identity_head.bias[j], old.identity_head.bias[i])


def row(**kw):
    return dict(trust='assistant_weak', agent='veto', series_id='190', group_id='190',
                native_pixel_sha256='a', pixel_sha256='b', split='train', pool='weak_train',
                training_eligible=True, allocation_reasons=[], **kw)


def test_embargo_and_human_exception_cannot_be_overridden():
    human = row(); human.update(trust='human', split=None, pool='review', agent='sage')
    weak = row()
    hold = row(); hold.update(series_id='vlr-698913', native_pixel_sha256='x', pixel_sha256='y')
    protect_new_rows([], [human, weak, hold])
    assert weak['split'] is None and not weak['training_eligible']
    assert 'duplicate_pixel_label_conflict' in weak['allocation_reasons']
    assert hold['split'] is None and 'heldout_series_embargo' in hold['allocation_reasons']
    assert embargoed(dict(rib_map_id='288-m1'))


def test_group_and_standard_pixel_split_leaks_rejected():
    old = row(); old.update(split='development', pool='development', trust='human')
    added = row(); added.update(native_pixel_sha256='different')
    original = copy.deepcopy(old)
    protect_new_rows([old], [added])
    assert old == original
    assert added['split'] is None
    assert 'source_series_cross_split' in added['allocation_reasons']

# Reuse real RGB native/standard integration fixture rather than synthetic tensors.
from test_agent_identity_bundle_loader import bundle
import json
import pytest
from PIL import Image
from src.vod_enrichment.agent_identity_bundle_loader import AgentIdentityBundleDataset, file_sha256
from src.vod_enrichment.agent_identity_veto_refresh import build


def test_assistant_requires_separate_opt_in_and_identity_only(bundle):
    path, manifest = bundle
    weak = manifest['samples'][1]
    weak.update(trust='assistant_weak')
    path.write_text(json.dumps(manifest))
    assert len(AgentIdentityBundleDataset(path, allow_weak=True)) == 4
    ds = AgentIdentityBundleDataset(path, allow_assistant_weak=True, assistant_weak_weight=.25)
    item = next(ds[i] for i,r in enumerate(ds.rows) if r['trust']=='assistant_weak')
    assert item['sample_weight'] == .25 and item['identity_mask'] and not item['readability_mask']


def test_build_preserves_missing_excluded_and_readable_unknown(bundle, tmp_path):
    path, manifest = bundle
    missing = dict(manifest['samples'][6])
    for key in ('native_crop_path', 'crop_path'):
        missing.pop(key)
    missing.update(sample_id='missing-excluded',pool='excluded')
    manifest['samples'].append(missing)
    path.write_text(json.dumps(manifest))
    native = tmp_path/'new.png'; Image.new('RGB',(20,20),(99,77,55)).save(native)
    raw = dict(sample_id='human-unknown', native_path=str(native), geometry_eligible=True,
        identity_eligible=False, reviewed=True, split='train_candidate',series_id='190',
        provenance=dict(native_sha256=file_sha256(native)),
        label=dict(agent=None,is_player=True,agent_readable=True))
    human = tmp_path/'human.json'; human.write_text(json.dumps(dict(samples=[raw])))
    result = build(path,human,[],tmp_path/'out')
    assert any(r['sample_id']=='missing-excluded' for r in result['samples'])
    known = next(r for r in result['samples'] if r['sample_id']=='0')
    assert result['experimental_classes'][known['identity_target']]=='omen'
    negative = next(r for r in result['samples'] if r['sample_id']=='2')
    assert result['experimental_classes'][negative['identity_target']]=='non_player'
    unknown = result['samples'][-1]
    assert unknown['readability_mask'] and not unknown['identity_mask'] and unknown['split']=='train'
    assert 'veto' in result['missing_agents'] and 'veto' not in result['available_agents']
    assert result['readiness']['missing_target_agents'] == result['missing_agents']
    assert result['experimental_classes'][-1]=='non_player' and 'veto' in result['experimental_classes']
    raw['provenance']['native_sha256']='invalid'
    human.write_text(json.dumps(dict(samples=[raw])))
    with pytest.raises(ValueError,match='Native source changed'):
        build(path,human,[],tmp_path/'bad')
    assert not (tmp_path / 'bad').exists()


@pytest.mark.parametrize('series',['vlr-698913','rib-288','272','912','274','288-m1','1866','270'])
def test_all_heldout_aliases(series):
    assert embargoed(dict(series_id=series))

@pytest.mark.parametrize('value',['../escape.png','D:/external.png'])
def test_old_crop_escape_rejected_before_copy(bundle,tmp_path,value):
    path, manifest = bundle
    manifest['samples'][0]['native_crop_path']=value
    path.write_text(json.dumps(manifest))
    human=tmp_path/'human-empty.json';human.write_text('{"samples": []}')
    with pytest.raises(ValueError,match='Old crop path escapes'):
        build(path,human,[],tmp_path/'out-escape')
    assert not (tmp_path/'out-escape'/'images').exists()


def test_different_vlr_alias_same_rib_cannot_cross_split():
    held = row(); held.update(series_id='rib-999', rib_series_id=999, trust='human',
        split='development', pool='development')
    candidate = row(); candidate.update(series_id='vlr-123456', rib_series_id=999,
        native_pixel_sha256='other', pixel_sha256='other')
    protect_new_rows([held], [candidate])
    assert candidate['split'] is None and 'source_series_cross_split' in candidate['allocation_reasons']


def test_resume_preserves_warmstart_lineage():
    from src.vod_enrichment.agent_identity_bundle_train import resume_metadata
    saved = dict(manifest_sha256='manifest',class_order=['veto','non_player'],config={'epochs':20},
        snapshot_sha256='snapshot',warm_start={'checkpoint_sha256':'parent'},
        pretrained_initialization='parent_checkpoint_by_class_name')
    fresh = {key: saved[key] for key in ('manifest_sha256','class_order','config','snapshot_sha256')}
    result = resume_metadata(saved,fresh)
    assert result['warm_start']['checkpoint_sha256']=='parent'
    assert result['pretrained_initialization']=='parent_checkpoint_by_class_name'


def test_warmstart_rejects_wrong_contract(tmp_path):
    model = BundleIdentityModel(['veto','non_player'])
    path = tmp_path/'wrong.pt'
    torch.save(dict(metadata=dict(class_order=list(model.classes),format='wrong'),
                    model_state=model.state_dict()),path)
    with pytest.raises(ValueError,match='warm-start package contract'):
        warm_start_by_class(model,path)


def test_review_alias_bridge_still_propagates_heldout_group():
    held = row(); held.update(series_id='rib-999',trust='human',split='development',pool='development')
    bridge = row(); bridge.update(series_id='vlr-123456',rib_series_id=999,native_pixel_sha256='bridge',pixel_sha256='bridge')
    tail = row(); tail.update(series_id='vlr-123456',native_pixel_sha256='tail',pixel_sha256='tail')
    protect_new_rows([held],[bridge,tail])
    assert bridge['split'] is None and tail['split'] is None


@pytest.mark.parametrize(('origin', 'excluded', 'expected'), [
    ('test_candidate', False, 'development'),
    ('independent_test_candidate', False, 'development'),
    ('unallocated', False, None),
    (None, False, None),
    ('train_candidate', True, None),
])
def test_refresh_cannot_promote_unallocated_excluded_or_holdout(bundle, tmp_path, origin, excluded, expected):
    path, _ = bundle
    native = tmp_path / 'extra.png'
    Image.new('RGB', (18, 18), (66, 77, 88)).save(native)
    sample = dict(sample_id='extra', split=origin, series_id='new-series', reviewed=True,
                  geometry_eligible=True, native_path=str(native),
                  provenance=dict(native_sha256=file_sha256(native)),
                  label=dict(agent='veto', is_player=True, agent_readable=True))
    packet = {'samples': []} if excluded else {'samples': [sample]}
    if excluded:
        packet['excluded'] = [sample]
    human = tmp_path / 'human.json'
    human.write_text(json.dumps(packet))
    record = build(path, human, [], tmp_path / 'out')['samples'][-1]
    assert record['split'] == expected
    assert record['training_eligible'] is False


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('human', [False, True])
def test_conflicting_weak_pixels_require_human_authority(reverse, human):
    first, bridge, last = (row(sample_id=sid) for sid in ('first', 'bridge', 'last'))
    first.update(agent='sage', pixel_sha256='different-standard')
    bridge.update(agent='omen')
    last.update(agent='omen', native_pixel_sha256='different-native')
    group = [first, bridge, last]
    if human:
        first.update(trust='human', pool='strong_train')
    protect_new_rows([], group[::-1] if reverse else group)
    assert [item['sample_id'] for item in group if item['training_eligible']] == (['first'] if human else [])
    assert all(item['split'] is None and 'duplicate_pixel_label_conflict' in item['allocation_reasons']
               for item in (group[1:] if human else group))
