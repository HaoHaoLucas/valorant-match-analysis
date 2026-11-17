import copy

import pytest

from src.vod_enrichment.trajectory_adaptive_repair import repair_reconstruction
from src.vod_enrichment.trajectory_reconstruction_schema import validate_complete_reconstruction, validate_reconstruction


def fixture(times=(0.,100.,200.,300.)):
    roster = [dict(player_uid='p'+str(i), team_uid='team', agent='agent'+str(i)) for i in range(10)]
    frames = []
    for t in times:
        players = [dict(player_uid=p['player_uid'], life_state='unknown', life_segment_id='life',
            identity_status='unassigned', position=[50.,50.], position_source='prior_only', conditional_alive=True,
            observation_ids=[], provenance=dict(method='nearest_observation_prior',
                gap_recovery=dict(reason='no_same_segment_anchor', anchor_pts_ms=[])),
            uncertainty=dict(regions=[],radius_percent=100.,basis='no_same_segment_anchor',confidence=None)) for p in roster]
        frames.append(dict(frame_id='f'+str(t),round_uid='r',video_ms=t,view_valid=True,players=players))
    bundle = dict(schema_version='trajectory-reconstruction-3',mode='video_only',run_id='run',map_uid='m',
        asset_id='asset',coordinate_space='plot_percent',roster=roster,frames=frames,observations=[],
        groups=[],revisions=[],provenance={})
    windows = [dict(map_uid='m',round_uid='r',start_video_ms=0,end_video_ms=max(times)+1,target_uids=['p0'])]
    return validate_reconstruction(bundle), windows


def record(t, point=(10.,20.), digest=None, uid='p0'):
    did = 'd'+str(t)+uid
    return dict(round_uid='r',video_ms=t,observation=dict(round_uid='r',video_ms=t,view_valid=True,
        detections=[dict(detection_id=did,center_px=[40,80],center_plot=list(point),detector_score=.95)]),
        classifications={did:dict(video_ms=t,native_pixel_sha256=digest or str(t),geometry_eligible=True,
            identity_probabilities={'agent'+uid[1:]:.99,'unknown':.01},readability_probability=.99)},
        bindings={did:dict(player_uid=uid)})


def test_exact_evidence_short_gap_unknown_life_and_record_completeness():
    baseline, windows = fixture()
    old = copy.deepcopy(baseline)
    out,audit = repair_reconstruction(baseline,windows,[record(0),record(200,(12,20))])
    assert baseline == old
    assert out['frames'][0]['players'][0]['position_source'] == 'observed'
    p = out['frames'][1]['players'][0]
    assert p['position_source'] == 'interpolated'
    assert p['position'] == [11,20] and p['conditional_alive']
    assert len(p['provenance']['adaptive_repair']['evidence_ids']) == 2
    assert out['frames'][3]['players'][0]['position'] is None
    assert audit['record_complete'] and not audit['coordinate_complete']
    with pytest.raises(ValueError,match='Incomplete'):
        validate_complete_reconstruction(out)


@pytest.mark.parametrize('kind',['duplicate_pixels','one_bin','uid_collision','wrong_pts','wrong_binding'])
def test_false_independence_and_scope_claims_cannot_anchor(kind):
    baseline,windows = fixture()
    records = [record(0),record(200)]
    if kind == 'duplicate_pixels':
        for r in records:
            next(iter(r['classifications'].values()))['native_pixel_sha256']='same'
    if kind == 'one_bin': records=[record(0),record(100)]
    if kind == 'uid_collision':
        for r in records:
            det=copy.deepcopy(r['observation']['detections'][0]); old=det['detection_id']; det['detection_id']+='second'
            r['observation']['detections'].append(det)
            r['classifications'][det['detection_id']]=copy.deepcopy(r['classifications'][old])
            r['bindings'][det['detection_id']]=dict(player_uid='p0')
    if kind == 'wrong_pts':
        for r in records: next(iter(r['classifications'].values()))['video_ms']+=1
    if kind == 'wrong_binding':
        for r in records: next(iter(r['bindings'].values()))['player_uid']='p1'
    out,audit=repair_reconstruction(baseline,windows,records)
    assert audit['reliable_anchor_count']==0
    assert all(f['players'][0]['position'] is None for f in out['frames'])


@pytest.mark.parametrize('barrier',['cut','dead','new_life'])
def test_cuts_death_revival_and_life_changes_block_support(barrier):
    baseline,windows=fixture()
    if barrier=='cut': baseline['frames'][1]['validity']={'cut':True}
    if barrier=='dead':
        baseline['frames'][1]['players'][0].update(life_state='dead',position=None,position_source=None,conditional_alive=False)
    if barrier=='new_life':
        for f in baseline['frames'][1:]: f['players'][0]['life_segment_id']='next'
    out,audit=repair_reconstruction(baseline,windows,[record(0),record(200)])
    assert audit['reliable_anchor_count']==0
    assert out['frames'][2]['players'][0]['position'] is None


def test_distant_identity_does_not_locate_hidden_path_and_bounded_prior_survives():
    baseline,windows=fixture((0,100,5000))
    p=baseline['frames'][1]['players'][0]
    p['uncertainty']['radius_percent']=20
    p['provenance']['gap_recovery']=dict(reason='beyond_supported_gap_horizon',anchor_pts_ms=[0,5000])
    old=copy.deepcopy(p)
    out,audit=repair_reconstruction(baseline,windows,[record(0),record(5000)])
    assert out['frames'][1]['players'][0]==old
    assert audit['reliable_anchor_count']==0


def test_strong_unrelated_baseline_preserved_and_null_method_is_honest():
    baseline,windows=fixture()
    p=baseline['frames'][1]['players'][1]
    p.update(position=[10,10],position_source='observed',observation_ids=['original'])
    baseline['observations']=[dict(obs_id='original')]
    old=copy.deepcopy(p)
    out,_=repair_reconstruction(baseline,windows,[])
    assert out['frames'][1]['players'][1]==old
    missing=out['frames'][1]['players'][0]
    assert missing['provenance']['method']=='unresolved_no_anchor'
    assert not missing['conditional_alive'] and missing['group_id'] is None


def test_original_and_dense_same_image_deduplicated_and_nested_hash_accepted():
    baseline,windows=fixture()
    originals=[record(0),record(200)]
    dense=copy.deepcopy(originals)
    for r in dense:
        old=next(iter(r['classifications']));new=old+'dense'
        raw=r['classifications'].pop(old)
        raw['geometry']={'native_pixel_sha256':raw.pop('native_pixel_sha256')}
        raw['source_pixel_hash_contract']='native_minimap_bgr_bytes'
        r['classifications'][new]=raw;r['bindings'][new]=r['bindings'].pop(old)
        r['observation']['detections'][0]['detection_id']=new
    out,audit=repair_reconstruction(baseline,windows,dense,original_records=originals)
    assert audit['reliable_anchor_count']==2
    assert out['frames'][1]['players'][0]['position_source']=='interpolated'


def test_conflicting_centers_in_separate_records_same_uid_pts_rejected():
    baseline,windows=fixture()
    extra=record(0,(90,90),digest='different')
    did=next(iter(extra['classifications']));new=did+'different'
    extra['classifications'][new]=extra['classifications'].pop(did)
    extra['bindings'][new]=extra['bindings'].pop(did)
    extra['observation']['detections'][0]['detection_id']=new
    out,audit=repair_reconstruction(baseline,windows,[record(0),record(200),extra])
    assert audit['reliable_anchor_count']==0


def test_one_pixel_resource_cannot_supply_two_player_uids():
    baseline,windows=fixture()
    records=[record(t,uid=uid,digest='pixels'+str(t)) for t in (0,200) for uid in ('p0','p1')]
    out,audit=repair_reconstruction(baseline,windows,records)
    assert audit['reliable_anchor_count']==0
    assert out['frames'][1]['players'][0]['position'] is None


def test_success_method_and_compact_display_keep_repair_semantics():
    from src.vod_enrichment.trajectory_occlusion_recovery import display_occlusion_reconstruction
    baseline,windows=fixture()
    baseline['frames'][1]['players'][0]['identity_candidates']=['p0','p1']
    out,_=repair_reconstruction(baseline,windows,[record(0),record(200)])
    display=display_occlusion_reconstruction(out)
    p=display['frames'][1]['players'][0]
    assert p['provenance']['method']=='adaptive_native_visual_repair'
    assert p['identity_status']=='assigned' and p['identity_candidates']==[]
    provenance=p['provenance']['adaptive_repair']
    assert provenance['reason']=='short_same_scope_visual_bracket'
    assert provenance['anchor_pts_ms']==[0,200]
    assert provenance['canonical_evidence_file']=='reconstruction.json'
    assert provenance['evidence_count']==2 and 'evidence_ids' not in provenance


def test_initial_identity_initialization_does_not_block_earlier_unknown_life_pixels():
    baseline,windows=fixture()
    baseline['frames'][0]['players'][0]['life_segment_id']=None
    out,audit=repair_reconstruction(baseline,windows,[record(0),record(200)])
    assert audit['reliable_anchor_count']==2
    assert out['frames'][0]['players'][0]['position_source']=='observed'
    assert out['frames'][0]['players'][0]['conditional_alive']


def test_action_end_is_exclusive_even_when_exact_direct_pixels_exist():
    baseline,windows=fixture()
    windows[0]['end_video_ms']=200
    out,_=repair_reconstruction(baseline,windows,[record(0),record(200)])
    assert out['frames'][1]['players'][0]['position_source']=='interpolated'
    assert out['frames'][2]['players'][0]['position'] is None
