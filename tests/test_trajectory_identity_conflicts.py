import copy

import pytest

from src.vod_enrichment.trajectory_identity_conflicts import resolve_raw_collisions
from src.vod_enrichment.trajectory_occlusion_recovery import _identity_scope_lookup


ROSTER=[dict(player_uid='p',team_uid='team',agent='agent0'),dict(player_uid='q',team_uid='team',agent='agent1')]


def observation(t,did,position,*,detector=.95,uid='p',collision=False,frame=None,crop=None,rid='r'):
    px=[v*4 for v in position]
    raw=dict(detection_id=did,video_ms=t,identity_probabilities={'agent0' if uid=='p' else 'agent1':.99,'unknown':.01},
        readability_probability=.99,native_pixel_sha256=crop or 'crop:'+did,source_frame_sha256=frame or 'frame:'+str(t),
        source_pixel_hash_contract='native_minimap_bgr_bytes',geometry_eligible=True,center_px=px,
        geometry=dict(geometry_eligible=True,center_px=px))
    return dict(round_uid=rid,video_ms=t,observation=dict(round_uid=rid,video_ms=t,view_valid=True,
        detections=[dict(detection_id=did,center_plot=list(position),center_px=px,detector_score=detector)]),
        classifications={did:raw},bindings={did:dict(player_uid=None if collision else uid,
            reason='same_frame_uid_collision' if collision else 'compact_machine_roster_candidate')})


def data(*,near=False,roots=(0,200,600,800),target=400,aliases=False):
    records=[observation(t,'root'+str(t),(30+t*.001,40)) for t in roots]
    expected=30+target*.001
    records += [observation(target,'candidate-a',(expected+.8 if near else expected,40),detector=.94,collision=True),
        observation(target,'candidate-b',(expected-.9 if near else expected+.1 if aliases else 75,40 if near or aliases else 75),
            detector=.36 if not aliases else .85,collision=True)]
    frames=[dict(round_uid='r',video_ms=t,view_valid=True,players=[dict(player_uid=u,life_state='alive',life_segment_id='life')
        for u in ('p','q')]) for t in sorted(set(roots)|{target})]
    return records,frames


def run(records,frames):
    return resolve_raw_collisions(records,ROSTER,scope=_identity_scope_lookup(frames,{}),identity_policy={'time_bin_ms':200})


def test_joint_reliability_and_real_bidirectional_geometry_restore_collision_binding():
    records,frames=data();before=copy.deepcopy(records)
    out=run(records,frames);decision=out['audit'][0]
    assert records==before and decision['resolved']
    assert decision['winner_detection_id']=='candidate-a'
    assert out['bindings']['candidate-a']['player_uid']=='p'
    assert out['bindings']['candidate-b']['player_uid'] is None
    assert decision['before_root_id']=='root200' and decision['after_root_id']=='root600'
    assert not decision['candidates'][1]['detector_eligible']
    assert decision['resolution_mode']=='single_detector_eligible_with_bidirectional_support'
    assert decision['score_margin']>=.15 and not decision['scores_calibrated']
    assert 'candidate-a' not in out['independent_root_ids']


def test_nearby_evidence_retains_all_candidates_even_when_detector_scores_differ():
    records,frames=data(near=True);out=run(records,frames);decision=out['audit'][0]
    assert not decision['resolved'] and decision['winner_detection_id'] is None
    assert set(out['bindings'])=={'candidate-a','candidate-b'}
    assert all(v['player_uid'] is None for v in out['bindings'].values())
    assert len(decision['candidates'])==2


def test_no_roots_never_selects_by_detector_or_identity_score_alone():
    records,frames=data(roots=());out=run(records,frames)
    assert not out['audit'][0]['resolved']
    assert out['audit'][0]['reason']=='no_independent_bidirectional_roots'


@pytest.mark.parametrize('barrier',['cut','invalid','death','new_life','round'])
def test_true_scope_boundaries_prevent_forward_backward_support(barrier):
    records,frames=data()
    middle=copy.deepcopy(frames[2]);middle['video_ms']=500
    if barrier=='cut':middle['validity']={'cut':True}
    if barrier=='invalid':middle['view_valid']=False
    if barrier=='death':middle['players'][0]['life_state']='dead'
    if barrier=='new_life':
        middle['players'][0]['life_segment_id']='next'
        for f in frames:
            if f['video_ms']>500:f['players'][0]['life_segment_id']='next'
    if barrier=='round':
        for r in records:
            if r['video_ms']>500:r['round_uid']=r['observation']['round_uid']='r2'
        for f in frames:
            if f['video_ms']>500:f['round_uid']='r2'
    frames.append(middle);frames.sort(key=lambda f:(f['round_uid'],f['video_ms']))
    assert not run(records,frames)['audit'][0]['resolved']


def test_single_physical_collision_can_restore_one_representative_with_two_roots():
    records,frames=data(aliases=True);out=run(records,frames);decision=out['audit'][0]
    assert decision['resolved'] and decision['physical_alias_only']
    assert decision['score_margin'] is None and len(decision['candidates'])==1
    assert sum(v['player_uid']=='p' for v in out['bindings'].values())==1
    assert out['diagnostics']['physical_aliases_collapsed']==1
    records,frames=data(aliases=True,roots=())
    assert not run(records,frames)['audit'][0]['resolved']


def test_nearest_same_bin_or_same_frame_roots_do_not_hide_a_valid_outer_bracket():
    records,frames=data(roots=(0,200,449,451,600,800),target=450)
    for r in records:
        if r['video_ms'] in (449,451):
            next(iter(r['classifications'].values()))['source_frame_sha256']='same-near-frame'
    out=run(records,frames);decision=out['audit'][0]
    assert decision['resolved']
    assert (decision['before_root_id'],decision['after_root_id'])==('root449','root600')


def test_same_source_pixels_at_different_times_cannot_supply_independent_roots():
    records,frames=data()
    for r in records:
        for raw in r['classifications'].values():raw['source_frame_sha256']='repeated-native-image'
    out=run(records,frames)
    assert not out['independent_root_ids'] and not out['audit'][0]['resolved']


def test_complete_link_alias_clustering_does_not_merge_a_transitive_bridge():
    records,frames=data(aliases=True)
    records[-1]=observation(400,'candidate-b',(30.775,40),detector=.93,collision=True)
    records.append(observation(400,'candidate-c',(31.15,40),detector=.92,collision=True))
    out=run(records,frames)
    assert len(out['audit'][0]['candidates'])==2
    assert out['diagnostics']['physical_aliases_collapsed']==1


def test_winners_never_become_roots_for_later_decisions():
    records,frames=data()
    records.extend([observation(450,'later-a',(30.45,40),collision=True),observation(450,'later-b',(80,80),collision=True)])
    f=copy.deepcopy(frames[2]);f['video_ms']=450;frames.append(f);frames.sort(key=lambda f:f['video_ms'])
    out=run(records,frames)
    assert len(out['audit'])==2 and all(d['resolved'] for d in out['audit'])
    assert all(d['before_root_id']=='root200' and d['after_root_id']=='root600' for d in out['audit'])
    assert 'candidate-a' not in out['independent_root_ids']


@pytest.mark.parametrize('mutation',['wrong_binding','wrong_id','wrong_pts','wrong_geometry','invalid_view'])
def test_rebinding_does_not_bypass_other_raw_contract_rejections(mutation):
    records,frames=data();r=records[-2];raw=r['classifications']['candidate-a']
    if mutation=='wrong_binding':r['bindings']['candidate-a']=dict(player_uid='q',reason='wrong_binding')
    if mutation=='wrong_id':raw['detection_id']='other'
    if mutation=='wrong_pts':raw['video_ms']+=1
    if mutation=='wrong_geometry':raw['geometry']['center_px']=[0,0]
    if mutation=='invalid_view':r['observation']['view_valid']=False
    out=run(records,frames)
    assert out['bindings'].get('candidate-a',{}).get('player_uid') is None


def test_order_invariance_and_duplicate_physical_evidence_do_not_inflate_roots():
    records,frames=data()
    alias=copy.deepcopy(records[1]);old='root200';new='sparse-alias'
    alias['observation']['detections'][0]['detection_id']=new
    alias['classifications'][new]=alias['classifications'].pop(old);alias['classifications'][new]['detection_id']=new
    alias['bindings'][new]=alias['bindings'].pop(old);records.append(alias)
    expected=run(records,frames)
    for order in (list(reversed(records)),records[2:]+records[:2]):
        assert run(order,frames)==expected
    assert len(expected['independent_root_ids'])==4
    assert expected['diagnostics']['physical_aliases_collapsed']==1


def test_clock_translation_and_uid_rename_preserve_the_decision():
    records,frames=data();original=run(records,frames)['audit'][0]
    for r in records:
        r['video_ms']+=137;r['observation']['video_ms']+=137
        for raw in r['classifications'].values():raw['video_ms']+=137
    for f in frames:f['video_ms']+=137
    shifted=run(records,frames)['audit'][0]
    assert shifted['winner_detection_id']==original['winner_detection_id']
    assert shifted['score_margin']==pytest.approx(original['score_margin'])
    renamed_roster=copy.deepcopy(ROSTER)
    names={'p':'renamed-player','q':'another-player'}
    for player in renamed_roster:player['player_uid']=names[player['player_uid']]
    for f in frames:
        for p in f['players']:p['player_uid']=names[p['player_uid']]
    for r in records:
        for b in r['bindings'].values():
            if b.get('player_uid') in names:b['player_uid']=names[b['player_uid']]
    renamed=resolve_raw_collisions(records,renamed_roster,scope=_identity_scope_lookup(frames,{}),
        identity_policy={'time_bin_ms':200})['audit'][0]
    assert renamed['winner_detection_id']==original['winner_detection_id']
    assert renamed['player_uid']=='renamed-player'
    assert renamed['score_margin']==pytest.approx(original['score_margin'])


def test_one_source_pixel_resource_cannot_claim_two_identities_without_audit():
    records,frames=data(roots=())
    records[-1]=observation(400,'candidate-q',(30.4,40),uid='q',collision=True)
    out=run(records,frames)
    assert not any(b.get('player_uid') for b in out['bindings'].values())
    resource=out['physical_resource_identity_conflicts'][0]
    assert resource['candidate_uids']==['p','q']
    assert resource['candidate_ids']==['candidate-a','candidate-q']
