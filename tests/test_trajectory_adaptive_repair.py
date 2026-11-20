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


def tracking_sample(t,point=(11,20.5),*,roots=('d0p0','d200p0'),path='path'):
    return dict(candidate_id='track'+str(t),path_id=path,round_uid='r',player_uid='p0',video_ms=t,
        position=list(point),center_px=[45,85],visible=True,usable_for_position=True,root_evidence_ids=list(roots),
        provenance=dict(independent_direction_agreement=True,independent_seed_paths=True,
            identity_machine_evidence_ids=list(roots),observation_status='model_estimate',
            round_trip_root_consistency=True,root_source='frozen_native_compact_visual'))


def test_tracking_resamples_geometry_without_creating_identity_anchors():
    baseline,windows=fixture((0,50,100,150,200,300))
    samples=[tracking_sample(50,(10.5,20.5)),tracking_sample(150,(11.5,20.5))]
    baseline['frames'][2]['players'][0]['provenance']['anchor_verified']=True
    out,audit=repair_reconstruction(baseline,windows,[record(0),record(200,(12,20))],native_samples=samples)
    p=out['frames'][2]['players'][0]
    assert p['position_source']=='tracked' and p['position']==[11,20.5]
    assert p['provenance']['adaptive_repair']['position_is_model_estimate']
    assert p['provenance']['adaptive_repair']['evidence_ids']==['d0p0','d200p0']
    assert p['provenance']['adaptive_repair']['anchor_pts_ms']==[0,200]
    assert p['provenance']['adaptive_repair']['tracking_sample_pts_ms']==[50,150]
    assert audit['reliable_anchor_count']==2
    from src.vod_enrichment.trajectory_gap_recovery import _anchor
    assert not _anchor(p)
    assert out['frames'][-1]['players'][0]['position'] is None


@pytest.mark.parametrize('bad',['fake_root','different_path','invisible','wrong_direction'])
def test_tracking_needs_real_two_roots_and_consistent_visible_path(bad):
    baseline,windows=fixture((0,50,100,150,200))
    samples=[tracking_sample(50,(10.5,20.5)),tracking_sample(150,(11.5,20.5))]
    if bad=='fake_root':
        for s in samples:s['root_evidence_ids']=['fake-a','fake-b']
    if bad=='different_path':samples[1]['path_id']='different'
    if bad=='invisible':samples[0]['visible']=False
    if bad=='wrong_direction':samples[0]['provenance']['independent_direction_agreement']=False
    out,_=repair_reconstruction(baseline,windows,[record(0),record(200,(12,20))],native_samples=samples)
    assert out['frames'][2]['players'][0]['position_source']=='interpolated'
    assert out['frames'][2]['players'][0]['position']==[11,20]


def test_supported_prior_uses_real_same_scope_anchor_and_broadens_region():
    baseline,windows=fixture((0,200,300,3000))
    for f in baseline['frames']:
        for p in f['players']:p.update(position=None,position_source=None,conditional_alive=False)
    out,audit=repair_reconstruction(baseline,windows,[record(0),record(200)],allow_supported_priors=True,run_id='adaptive-test')
    assert out['frames'][2]['players'][0]['position_source']=='extrapolated'
    p=out['frames'][3]['players'][0]
    assert p['position_source']=='prior_only' and p['position']==[10,20]
    assert p['uncertainty']['radius_percent']>50
    assert p['provenance']['adaptive_repair']['identity_provider']=='same_scope_supported_prior'
    assert audit['reliable_anchor_count']==2
    assert out['run_id']=='adaptive-test' and out['revision']==2
    assert out['provenance']['parent_run_id']=='run'


def roster_completion_inputs():
    from src.vod_enrichment.trajectory_roster_completion import complete
    baseline,windows=fixture((0,50,100,150,200,250,300))
    windows[0]['target_uids']=['p9']
    records=[]
    for t in (0,100,200,300):
        parts=[]
        for i in range(10):
            px=[20+i%5*60,20+i//5*100]
            r=record(t,[x/4 for x in px],digest='pixels'+str(t)+'-'+str(i),uid='p'+str(i))
            r['observation']['detections'][0]['center_px']=px
            pred=next(iter(r['classifications'].values()))
            pred['source_frame_sha256']='frame'+str(t)
            pred['source_pixel_hash_contract']='native_minimap_bgr_bytes'
            pred['detection_id']=r['observation']['detections'][0]['detection_id']
            pred['geometry']=dict(geometry_eligible=True,center_px=px)
            if i==9:
                pred['identity_probabilities']={'agent9':.8,'unknown':.2}
                next(iter(r['bindings'].values()))['player_uid']=None
            pred['identity_probabilities']['non_player']=0.
            parts.append(r)
        r=copy.deepcopy(parts[0]);r['observation']['detections']=[p['observation']['detections'][0] for p in parts]
        r['classifications']={k:v for p in parts for k,v in p['classifications'].items()}
        r['bindings']={k:v for p in parts for k,v in p['bindings'].items()}
        records.append(r)
    provider=complete(records,baseline['roster'],baseline['frames'],avatar_diameter_px=18,
        identity_policy=dict(time_bin_ms=200,min_support_bins=2,min_distinct_crop_hashes=2))
    assert len(provider['candidates'])==4
    return baseline,windows,records,provider


def test_roster_completion_revalidates_real_geometry_and_labels_identity_provider():
    baseline,windows,records,provider=roster_completion_inputs()
    out,_=repair_reconstruction(baseline,windows,records,roster_completions=provider)
    p=out['frames'][0]['players'][9]
    assert p['position_source']=='observed' and p['position']==[65,30]
    provenance=p['provenance']['adaptive_repair']
    assert provenance['identity_source']=='machine_roster_deduction'
    assert not provenance['human_confirmed'] and provenance['root_sources']==['roster_completion']
    provider['candidates'][0]['position']=[50,50]
    with pytest.raises(ValueError,match='evidence mismatch'):
        repair_reconstruction(baseline,windows,records,roster_completions=provider)


def test_roster_rooted_tracking_remains_distinct_from_raw_classifier_roots():
    baseline,windows,records,provider=roster_completion_inputs()
    ids=[provider['candidates'][i]['evidence_id'] for i in (0,2)]
    sample=tracking_sample(50,(65,30.5),roots=ids)
    sample['player_uid']='p9'
    sample['provenance']['root_source']='validated_roster_completion'
    out,audit=repair_reconstruction(baseline,windows,records,roster_completions=provider,native_samples=[sample])
    p=out['frames'][1]['players'][9]
    assert p['position_source']=='tracked'
    assert p['provenance']['adaptive_repair']['identity_source']=='machine_roster_rooted_tracking'
    sample['provenance']['root_source']='frozen_native_compact_visual'
    out,audit=repair_reconstruction(baseline,windows,records,roster_completions=provider,native_samples=[sample])
    assert audit['diagnostics']['rejected_native_tracking_support']==1
    assert out['frames'][1]['players'][9]['position_source']=='interpolated'


@pytest.mark.parametrize('position,expected', [((65,30),'duplicate'),((90,90),'conflict')])
def test_roster_source_does_not_duplicate_or_replace_reliable_raw_anchor(position,expected):
    baseline,windows,records,provider=roster_completion_inputs()
    originals=[record(t,position,digest='original'+str(t),uid='p9') for t in (0,200)]
    for r in originals:
        did=next(iter(r['classifications']));new='original:'+did
        r['classifications'][new]=r['classifications'].pop(did)
        r['bindings'][new]=r['bindings'].pop(did)
        r['observation']['detections'][0]['detection_id']=new
    out,audit=repair_reconstruction(baseline,windows,records,original_records=originals,roster_completions=provider)
    assert out['frames'][0]['players'][9]['position']==list(position)
    if expected=='duplicate':
        assert audit['diagnostics']['roster_completion_duplicate_raw_visual']==2
        assert audit['diagnostics']['validated_roster_completion_anchor']==2
    else:
        assert audit['diagnostics']['roster_completion_conflicts_with_raw_visual']==4
        assert not audit['diagnostics'].get('validated_roster_completion_anchor')


def test_model_uid_collision_preserves_baseline_even_between_native_tracking_samples():
    baseline,windows=fixture((0,50,100,150,200))
    windows[0]['target_uids']=['p0','p1']
    records=[record(0,(49,50),uid='p0'),record(200,(51,50),uid='p0'),
        record(0,(51,50),digest='p1-first',uid='p1'),record(200,(49,50),digest='p1-second',uid='p1')]
    samples=[]
    for uid,points in [('p0',[(49.5,50),(50.5,50)]),('p1',[(50.5,50),(49.5,50)])]:
        for t,point in zip((50,150),points):
            s=tracking_sample(t,point,roots=('d0'+uid,'d200'+uid),path=uid)
            s['player_uid']=uid;s['candidate_id']+=uid;samples.append(s)
    before=copy.deepcopy(baseline['frames'][2]['players'][:2])
    out,audit=repair_reconstruction(baseline,windows,records,native_samples=samples,allow_supported_priors=True)
    assert out['frames'][2]['players'][:2]==before
    assert audit['diagnostics']['tracking_uid_collision']==2
    assert out['frames'][1]['players'][0]['position_source']=='tracked'


def test_roster_point_cannot_reuse_another_trusted_visual_uids_center(monkeypatch):
    import src.vod_enrichment.trajectory_adaptive_repair as module
    baseline,windows,records,provider=roster_completion_inputs()
    collect=module.collect_reliable_visual_anchors
    def trusted_other_source(*args,**kwargs):
        anchors,evidence,counts=collect(*args,**kwargs)
        # Exercise the provider boundary with a competing trusted visual
        # source, independently of the roster provider's own dense inputs.
        for key,rows in anchors.items():
            if key[1]=='p0':
                for row in rows:row['position']=[65,30]
        return anchors,evidence,counts
    monkeypatch.setattr(module,'collect_reliable_visual_anchors',trusted_other_source)
    out,audit=module.repair_reconstruction(baseline,windows,records,roster_completions=provider)
    assert audit['diagnostics']['roster_completion_conflicts_with_raw_visual']==4
    assert out['frames'][0]['players'][9]['position'] is None


def collision_records_for_repair():
    baseline,windows=fixture((0,200,400,450,600,800))
    records=[record(t,(30+t*.001,40)) for t in (0,200,600,800)]
    good=record(400,(30.4,40));bad=record(400,(75,75),digest='bad-crop')
    old=next(iter(bad['classifications']));new='bad-candidate'
    bad['classifications'][new]=bad['classifications'].pop(old)
    bad['bindings'][new]=bad['bindings'].pop(old);bad['observation']['detections'][0]['detection_id']=new
    bad['observation']['detections'][0]['detector_score']=.36
    for r in (good,bad):
        next(iter(r['bindings'].values())).update(player_uid=None,reason='same_frame_uid_collision')
    records.extend((good,bad))
    for r in records:
        for d in r['observation']['detections']:
            raw=r['classifications'][d['detection_id']]
            raw.update(detection_id=d['detection_id'],center_px=d['center_px'],
                geometry=dict(geometry_eligible=True,center_px=d['center_px']),
                source_frame_sha256='source-frame'+str(r['video_ms']),source_pixel_hash_contract='native_minimap_bgr_bytes')
    return baseline,windows,records


def test_optin_collision_rebinding_shrinks_bracket_and_keeps_native_raw_provenance():
    baseline,windows,records=collision_records_for_repair();old=copy.deepcopy(records)
    out,audit=repair_reconstruction(baseline,windows,records,resolve_identity_collisions=True)
    observed=out['frames'][2]['players'][0]
    assert observed['position_source']=='observed' and observed['position']==[30.4,40]
    assert observed['provenance']['adaptive_repair']['root_sources']==['native_compact_visual']
    assert observed['provenance']['adaptive_repair']['identity_source']=='machine_native_compact_visual'
    interpolated=out['frames'][3]['players'][0]
    assert interpolated['provenance']['adaptive_repair']['anchor_pts_ms']==[400,600]
    assert audit['identity_conflicts']['audit'][0]['resolved'] and records==old
    assert next(o for o in out['observations'] if o.get('evidence_id')=='d400p0')['identity_collision_audit_id']


def test_new_collision_winner_cannot_reinterpret_previously_frozen_tracking_roots():
    baseline,windows,records=collision_records_for_repair()
    sample=tracking_sample(450,(30.45,40),roots=('d400p0','d600p0'))
    out,audit=repair_reconstruction(baseline,windows,records,native_samples=[sample],resolve_identity_collisions=True)
    assert audit['diagnostics']['rejected_native_tracking_support']==1
    assert out['frames'][3]['players'][0]['position_source']=='interpolated'


def test_accepted_collision_is_a_generic_trigger_outside_the_old_schedule():
    baseline, _, records = collision_records_for_repair()
    original = copy.deepcopy(baseline)
    out, audit = repair_reconstruction(baseline, [], records, resolve_identity_collisions=True)
    assert baseline == original
    assert out['frames'][2]['players'][0]['position_source'] == 'observed'
    assert out['frames'][3]['players'][0]['provenance']['adaptive_repair']['anchor_pts_ms'] == [400, 600]
    intervals = audit['collision_target_intervals']
    assert len(intervals) == 1
    assert (intervals[0]['start_video_ms'], intervals[0]['end_video_ms']) == (200, 600)
    assert intervals[0]['end_exclusive']
    assert intervals[0]['root_ids'] == ['d200p0', 'd600p0']
    assert audit['diagnostics']['accepted_collision_trigger_brackets'] == 1


def test_unresolved_collision_does_not_expand_the_repair_schedule():
    baseline, _, records = collision_records_for_repair()
    records = [r for r in records if r['video_ms'] == 400]
    _, audit = repair_reconstruction(baseline, [], records, resolve_identity_collisions=True)
    assert audit['collision_target_intervals'] == []
    assert audit['diagnostics']['accepted_collision_trigger_brackets'] == 0


@pytest.mark.parametrize('source', ['observed', 'tracked'])
def test_collision_winner_cannot_occupy_another_protected_players_current_center(source):
    baseline, windows, records = collision_records_for_repair()
    owner = baseline['frames'][2]['players'][1]
    owner.update(position=[30.4, 40], position_source=source, identity_status='assigned',
        observation_ids=['original-owner'], provenance=dict(anchor_verified=True, evidence_ids=['original-owner']))
    old = copy.deepcopy(owner)
    out, audit = repair_reconstruction(baseline, windows, records, resolve_identity_collisions=True)
    assert out['frames'][2]['players'][1] == old
    assert out['frames'][2]['players'][0]['position_source'] != 'observed'
    resolution = audit['identity_conflicts']
    assert any(c['detection_id'] == 'd400p0' and c['owners'][0]['player_uid'] == 'p1'
               for c in resolution['protected_center_conflicts'])
    assert 'd400p0' not in resolution['independent_root_ids']
    assert all(d.get('winner_detection_id') != 'd400p0' for d in resolution['audit'])


def test_shared_estimate_is_not_an_exclusive_owner_of_a_raw_center():
    baseline, windows, records = collision_records_for_repair()
    baseline['frames'][2]['players'][1].update(position=[30.4, 40], position_source='interpolated')
    out, audit = repair_reconstruction(baseline, windows, records, resolve_identity_collisions=True)
    assert out['frames'][2]['players'][0]['position_source'] == 'observed'
    assert audit['identity_conflicts']['protected_center_conflicts'] == []


def test_offline_compact_uses_shared_optin_resolver_but_single_frame_abstains():
    from src.vod_enrichment.trajectory_compact_video import reject_duplicate_uids
    baseline,windows,records=collision_records_for_repair()
    by_time={}
    for r in records:
        obs=by_time.setdefault(r['video_ms'],dict(round_uid='r',video_ms=r['video_ms'],view_valid=True,detections=[]))
        obs['detections'].extend(r['observation']['detections'])
    observations=[by_time[t] for t in sorted(by_time)]
    classes={k:v for r in records for k,v in r['classifications'].items()}
    bindings={k:dict(v,player_uid='p0') for r in records for k,v in r['bindings'].items()}
    default=reject_duplicate_uids(observations,bindings)
    assert default['d400p0']['player_uid'] is None
    audit={}
    resolved=reject_duplicate_uids(observations,bindings,classifications=classes,roster=baseline['roster'],
        source_bundle=dict(states=baseline['frames'],observations=observations),identity_policy={'time_bin_ms':200},collision_audit=audit)
    assert resolved['d400p0']['player_uid']=='p0' and resolved['bad-candidate']['player_uid'] is None
    single=reject_duplicate_uids([by_time[400]],bindings,classifications=classes,roster=baseline['roster'],
        source_bundle=dict(states=baseline['frames'],observations=[by_time[400]]),identity_policy={'time_bin_ms':200})
    assert single['d400p0']['player_uid'] is None
