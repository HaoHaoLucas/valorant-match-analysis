import itertools
import math

import pytest

from src.vod_enrichment import trajectory_route_appearance as visual
from src.vod_enrichment import trajectory_route_benchmark as benchmark
from src.vod_enrichment import trajectory_route_continuity as continuity
from src.vod_enrichment import trajectory_route_export as export
from src.vod_enrichment import trajectory_route_fragments as fragments
from src.vod_enrichment import trajectory_route_portrait_bank as donors
from src.vod_enrichment import trajectory_route_roster as groups
from src.vod_enrichment import trajectory_routes as routes


def bundle(n=8):
    roster = [dict(player_uid=str(i), name=f'player{i}', agent=f'agent{i}', team_uid=str(i//5))
              for i in range(10)]
    frames = []
    for i in range(n):
        players = [dict(player_uid=p['player_uid'], position=None, position_source=None,
                        life_state='alive', identity_status='unassigned', observation_ids=[]) for p in roster]
        frames.append(dict(round_uid='r002', frame_id=i, video_ms=i*100., view_valid=True, players=players))
    return dict(map_uid='test', asset_id='asset', mode='video_only', coordinate_space='plot_percent',
                roster=roster, frames=frames)


def assign(b, i, uid=0, x=10.):
    b['frames'][i]['players'][uid].update(position=[x,10.], position_source='observed',
                                         identity_status='assigned', observation_ids=[f'obs{i}-{uid}'])


def recover(b, matches=(), events=()):
    return routes.recover(b, {'frames': list(matches)}, events=events)


def player(b, i, uid=0):
    return b['frames'][i]['players'][uid]


@pytest.mark.parametrize('barrier', [None, 'cut', 'death', 'new_life', 'break', 'same_id', 'jump', 'singleton', 'shared'])
def test_repeated_native_centers_can_initialize_an_empty_route(barrier):
    b = bundle()
    rows = {(100.*i, '0'): dict(video_ms=100.*i, player_uid='0', position=[10.+i*.1, 20.],
                                detection_id=f'center-{i}', witness_ids=['portrait-a', 'portrait-b'],
                                similarity=.94) for i in (2, 4)}
    if barrier == 'cut':
        b['frames'][3]['view_valid'] = False
    elif barrier == 'death':
        player(b, 3)['life_state'] = 'dead'
    elif barrier == 'new_life':
        for i in range(8):
            player(b, i)['life_segment_id'] = str(i >= 3)
    elif barrier == 'break':
        player(b, 3)['break_before'] = True
    elif barrier == 'same_id':
        rows[400., '0']['detection_id'] = 'center-2'
    elif barrier == 'jump':
        rows[400., '0']['position'] = [90., 90.]
    elif barrier == 'singleton':
        del rows[400., '0']
    elif barrier == 'shared':
        player(b, 3).update(position=[11., 20.], position_source='group_shared', identity_status='ambiguous',
                            group_id='pair', identity_candidates=['0','1'])
    result = routes.recover(b, {'frames': []}, native_centers=rows)
    if barrier:
        assert all(player(result, i)['position_source'] != 'observed' for i in range(8))
        return
    assert player(result, 2)['observation_ids'] == ['center-2']
    assert player(result, 4)['support'][0]['observation_ids'] == ['portrait-a','portrait-b']
    assert player(result, 3)['position_source'] == 'interpolated'
    assert player(result, 0)['identity_status'] == 'ambiguous'
    assert all(player(result, i, 1)['position'] is None for i in range(8))


def test_native_initialization_keeps_long_unsupported_edges_missing():
    b = bundle(60)
    rows = {(100.*i, '0'): dict(video_ms=100.*i, position=[10., 20.], detection_id=str(i),
                                witness_ids=['a','b'], similarity=.94) for i in (25, 27)}
    o = routes.recover(b, {'frames': []}, native_centers=rows)
    assert player(o, 4)['position'] is None and player(o, 48)['position'] is None
    assert all(player(o, i)['identity_status'] == 'ambiguous' for i in (5, 47))
    assert all(player(o, i)['position_source'] == 'observed' for i in (25, 27))


def test_rejects_an_outlier_without_hiding_numerical_displacement():
    b = bundle()
    for i in range(8):
        assign(b, i, x=80 if i == 3 else 10+i)
    o = recover(b)
    p = player(o, 3)
    assert p['position'] == [13., 10.]
    assert p['prior_to_motion_review']['position'] == [80, 10.]
    assert p['prior_to_motion_review']['observation_ids'] == ['obs3-0']
    assert p['position_source'] == 'interpolated' and not p['observation_ids']
    assert export.measure(b)['steps_above_3'] == 2
    assert export.measure(o)['above_motion_envelope'] == 0
    assert all(len(f['players']) == 10 for f in o['frames'])


def test_native_weighted_path_agrees_with_exhaustive_solution():
    t = [50., 63., 102., 140., 320., 345., 810.]
    xy = [(0,0),(.2,0),(4,1),(1,0),(3,0),(1,1),(10,0)]
    w = [.1,1,4,2,1,2,1]
    allowed = lambda a,b: math.dist(xy[a],xy[b]) <= .018*(t[b]-t[a])+1e-8
    expected = max(sum(w[i] for i in path) for n in range(1,len(t)+1)
                   for path in itertools.combinations(range(len(t)),n) if all(allowed(a,b) for a,b in zip(path,path[1:])))
    path = continuity.consistent_knots(t, xy, w, .018)
    assert sum(w[i] for i in path) == pytest.approx(expected)


@pytest.mark.parametrize('barrier', ['invalid', 'cut', 'dead', 'gap', 'revive'])
def test_no_inference_across_time_view_or_life_boundaries(barrier):
    b = bundle()
    assign(b, 0)
    if barrier == 'invalid':
        b['frames'][2]['view_valid'] = False
        assign(b, 2)
    elif barrier == 'cut':
        b['frames'][2]['validity'] = {'cut': True}
    elif barrier == 'dead':
        player(b, 2)['life_state'] = 'dead'
        for i in range(3,8):
            player(b,i)['life_state'] = 'unknown'
        assign(b, 4)
    elif barrier == 'gap':
        for f in b['frames'][2:]:
            f['video_ms'] += 400
    else:
        player(b,0)['life_segment_id'] = 'first'
        player(b,2)['life_segment_id'] = 'second'
    o = recover(b)
    assert player(o,1)['position'] == [10.,10.]
    assert all(player(o,i)['position'] is None for i in range(2,8))


def test_repeated_appearance_cannot_take_over_teammate():
    b = bundle()
    for i in range(8):
        assign(b,i,uid=1)
    matches = [dict(video_ms=i*100., matches={'0': dict(position=[10.,10.], exemplar=1)}) for i in range(8)]
    assert all(player(recover(b,matches),i)['position'] is None for i in range(8))
    for m in matches:
        m['matches']['0'].update(position=[20.,10.], fragment=True)
    assert player(recover(b,matches),4)['method'] == 'reacquired_portrait_fragment'
    assert player(recover(b,matches[:2]),1)['position'] is None


def test_no_identity_from_a_fully_hidden_member_or_changing_group():
    b = bundle()
    for i in range(8):
        for j,x in enumerate((10.,13.,40.,60.),1):
            assign(b,i,uid=j,x=x)
    first = {str(j):[player(b,i,j) for i in range(8)] for j in range(10)}
    eligible = {str(j):[True]*8 for j in range(10)}
    ds = [dict(position=[x,10.],center_px=[x*4,40],id=str(j),color='red')
          for j,x in enumerate((10.,13.,40.,60.),1)]
    ev = dict(team_colors={'red':'0'},frames=[dict(video_ms=0.,detections=ds)],avatar_diameter_px=18)
    record = groups.propose(b, ev, first, eligible)['0'][0]
    assert record['membership_prior'] and record['radius'] == 100
    assert set(record['candidates']) == {'0','1','2'}
    points={i:{**record,'candidates':[str(i)]} for i in range(4)}
    assert list(routes._accept_tracklets([0,100,200,300],points,0,4)) == []


def test_only_scoped_verified_video_can_authorize_a_displacement():
    b = bundle()
    for i in range(8):
        assign(b, i, x=10 if i < 4 else 60)
    e = dict(verified=True,kind='map_teleporter',portal='A to B',source='reviewed_video',human_confirmed=True,
             asset_id='asset',round_uid='r002',player_uid='0',previous_video_ms=300.,video_ms=400.,evidence_id='clip')
    o = recover(b,events=[e])
    assert export.measure(o)['steps_above_3'] == export.measure(o)['verified_displacements_above_envelope'] == 1
    assert player(o,4)['verified_displacement'] == e and player(o,4)['break_before']
    for invalid in [dict(verified=False), dict(previous_video_ms=0), dict(asset_id='other'), dict(source='replay'),
                    dict(portal=None), dict(human_confirmed=False)]:
        with pytest.raises(ValueError):
            recover(b,events=[{**e, **invalid}])
    b['frames'][3]['view_valid'] = False
    with pytest.raises(ValueError):
        recover(b,events=[e])


def test_donor_must_use_same_roster_and_distinct_video_interval():
    b = bundle()
    p = bundle()
    p['frames'][0]['round_uid'] = 'other'
    with pytest.raises(ValueError, match='distinct round'):
        donors.extend(b, {}, {'exemplars':[]}, [p])
    assert donors.extend(b, {}, {'exemplars':[]}, []) == {'exemplars':[]}


def test_manual_paired_metrics_keep_missing_denominator_and_do_not_interpolate_death():
    assert benchmark.metrics([None,1.,2.,12.])['scored'] == 3
    assert benchmark.metrics([None,1.,2.,12.])['total'] == 4
    snap = [(0,450,[0.,0.]),(1000,1500,[2.,0.])]
    assert benchmark.interpolated(snap,[0,1000],500) is None
    assert benchmark.interpolated(snap,[0,1000],1000) == [2.,0.]
    snap[0] = (0,1000,[0.,0.])
    assert benchmark.interpolated(snap,[0,1000],500) == [1.,0.]


def test_visual_registration_and_no_double_use_of_a_seed():
    reg = dict(rect=[0,0,100,100], homography=[[1,0,0],[0,1,0],[0,0,1]])
    b = bundle()
    assign(b,0,uid=0,x=20)
    assign(b,0,uid=1,x=50)
    player(b,0,1)['observation_ids'] = ['obs0-0']
    assert not visual.seed_centers(b['frames'],reg,8)


def test_fragment_search_requires_the_correct_face_to_beat_a_rival():
    import numpy as np
    rng = np.random.default_rng(21)
    roi = rng.integers(0,255,(65,65,3),dtype=np.uint8)
    patches = [roi[y-8:y+9,22:39].copy() for y in (18,45)]
    samples = {str(i):[(p,str(i),'red')] for i,p in enumerate(patches)}
    evidence = dict(exemplars=[dict(seed_observation=str(i),uid=str(i)) for i in range(2)])
    bank,masks = fragments._templates(evidence,samples,8)
    import cv2
    roi[18:27,22:39] = 0
    gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    m = fragments._match(roi,gray,'0',[(30,18)],bank,masks,8)
    assert m and math.dist(m['center_px'],[30,18]) <= 1
    assert fragments._match(roi,gray,'1',[(30,18)],bank,masks,8) is None


def test_a_rejected_appearance_cannot_pull_its_interpolated_descendants():
    b = bundle(101)
    for i in [0, 1, 2, 98, 99, 100]:
        assign(b, i)
    matches = [dict(video_ms=i*100., matches={'0':dict(position=[90.,10.], exemplar=5)}) for i in [95,96,97]]
    result = recover(b, matches)
    assert max(math.dist(player(result,i)['position'], [10.,10.]) for i in range(101)) < .01
    assert player(result,96)['prior_to_motion_review']['method'] == 'reacquired_portrait'


def test_registered_surface_rejects_background_and_routes_around_a_wall():
    import numpy as np
    from src.vod_enrichment.trajectory_route_surface import Surface, constrain_matches
    alpha = np.zeros((201,201), dtype=np.uint8)
    alpha[40:125,35:145] = 255
    alpha[40:100,78:100] = 0
    surface = Surface(alpha)
    ev = dict(frames=[dict(video_ms=0, matches={'0':dict(position=[2,2]), '1':dict(position=[30,40])})])
    assert set(constrain_matches(ev,surface)['frames'][0]['matches']) == {'1'}
    path, arc = surface.bridge([30,40],[61,40],5000,.018)
    assert arc[-1] > 31 and max(surface.distance_at(xy) for xy in path) <= .55
    assert surface.bridge([30,40],[61,40],1000,.018) is None


def test_routes_command_atomic_publication_and_cache_binding(tmp_path, monkeypatch):
    import json
    from src.vod_enrichment import trajectory_reconstruction as cli
    b = bundle()
    media = tmp_path / 'local.mp4'
    media.write_bytes(b'fixture-video-digest')
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'sources': {'test': {'media_path': str(media), 'registration': {}}}}))
    original = tmp_path / 'input.json'
    original.write_text(json.dumps(b))
    out = tmp_path / 'round'
    args = ['routes', '--config', str(config), '--reconstruction', str(original), '--output', str(out)]
    monkeypatch.setattr(export.trajectory_route_killfeed, 'scan', lambda *_: {'events': []})
    monkeypatch.setattr(visual,'search',lambda *args: {'exemplars': [], 'frames': []})
    viewer = export.write_viewer
    def fail(*args):
        raise ValueError('bad template')
    monkeypatch.setattr(export, 'write_viewer', fail)
    with pytest.raises(ValueError,match='bad template'):
        cli.main(args)
    assert not out.exists() and not list(tmp_path.glob('.route-*'))
    monkeypatch.setattr(export,'write_viewer',viewer)
    cli.main(args)
    receipt = json.loads((out/'receipt.json').read_bytes())
    assert receipt['after']['player_frames'] == 80 and receipt['after']['steps_above_3'] == 0
    assert (out/'routes.html').exists()
    with pytest.raises(FileExistsError):
        cli.main(args)
    args[-1] = str(tmp_path/'new')
    cache = ['--appearance',str(out/'appearance-cache.json'),'--appearance-sha256',receipt['appearance_cache_sha256']]
    cli.main(args + cache)
    media.write_bytes(b'different')
    args[-1] = str(tmp_path/'other')
    with pytest.raises(ValueError,match='does not match'):
        cli.main(args + cache)


def test_optical_flow_keeps_ambiguity_and_rejects_equally_supported_alternatives():
    from src.vod_enrichment.trajectory_route_flow import _fuse
    one = dict(position=[10.,10.],root='a',seed_pts=0.,features=10)
    other = dict(position=[10.8,10.],root='b',seed_pts=1000.,features=10)
    assert _fuse(500.,one,other)['position'] == [10.4,10.]
    assert _fuse(500.,one,{**other,'position':[20.,10.]}) is None
    assert _fuse(1300.,one,None) is None
    b = bundle()
    flow = [dict(video_ms=i*100., matches={'0':dict(position=[10.,10.],seed_pts_ms=[0],
                                                     bidirectional=False,observation_ids=['seed'])}) for i in range(3)]
    o = routes.recover(b, {'frames':[]}, flow=flow)
    assert player(o,1)['method'] == 'one_sided_native_flow'
    assert player(o,1)['identity_status'] == 'ambiguous' and not player(o,1)['observation_ids']


def test_map_command_exports_each_round_without_cross_round_continuity(tmp_path, monkeypatch):
    import json
    b = bundle(2)
    other = bundle(2)
    for f in other['frames']:
        f.update(round_uid='r003',video_ms=f['video_ms']+300)
    b['frames'] += other['frames']
    media = tmp_path/'m.mp4'
    media.write_bytes(b'media')
    cfg, original = tmp_path/'config.json', tmp_path/'input.json'
    cfg.write_text(json.dumps({'sources':{'test':{'media_path':str(media),'registration':{}}}}))
    original.write_text(json.dumps(b))
    monkeypatch.setattr(export.trajectory_route_killfeed, 'scan', lambda *_: {'events': []})
    monkeypatch.setattr(visual,'search',lambda *args: {'exemplars': [], 'frames': []})
    out = tmp_path/'all'
    result = export.run(original,cfg,out)
    assert [r['round_uid'] for r in result['rounds']] == ['r002','r003']
    assert (out/'index.html').exists()
    receipt=json.loads((out/'round-002/receipt.json').read_bytes())
    assert receipt['inputs']['round_uid'] == 'r003' and receipt['after']['frames'] == 2
    result = export.run(original,cfg,tmp_path/'one',round_uid='r003')
    assert result['routes_sha256'] == receipt['routes_sha256']
    native_report = tmp_path/'one'/'native-observations.json'
    assert json.loads(native_report.read_text())['status'] == 'native_geometry_unavailable'
    assert result['provenance']['supplementary']['native_observations_sha256'] == export.sha(native_report)
    code = result['provenance']['code_sha256']
    assert code['trajectory_route_export.py'] == export.sha(export.Path(export.__file__))
    for module in (export.trajectory_route_deaths, export.trajectory_route_deaths.transitions):
        path = export.Path(module.__file__)
        assert code[path.name] == export.sha(path)
    native_code = result['provenance']['supplementary']['native_position_code_sha256']
    assert len(native_code) == 3 and native_code.items() <= code.items()
    compatibility = export.run(original,cfg,tmp_path/'baseline',round_uid='r003',native_positions=False)
    assert 'native_observations_sha256' not in compatibility['provenance']['supplementary']
    with pytest.raises(ValueError,match='missing'):
        export.run(original,cfg,tmp_path/'invalid',round_uid='r099')


def test_two_roster_members_sharing_a_detector_id_cannot_both_be_observed():
    b=bundle(2)
    assign(b,0,uid=0,x=10.0)
    assign(b,0,uid=1,x=10.5)
    player(b,0,1)['observation_ids']=['obs0-0']
    o=recover(b)
    for j in (0,1):
        p=player(o,0,j)
        assert p['position_source']=='group_shared' and p['identity_status']=='ambiguous'
        assert p['position']==[10.25,10.] and p['identity_candidates']==['0','1']
        assert p['group_evidence_ids']==['obs0-0'] and not p['observation_ids']
    assert player(b,0,0)['position_source']=='observed'


def test_rendezvous_requires_named_chamber_and_repeated_charge_consumption():
    from src.vod_enrichment.trajectory_route_displacements import _rendezvous
    roster = [dict(name='example',agent='chamber',player_uid='p')]
    def reading(i, charge, name='exam ple', agent='chamber'):
        raw = dict(name={'value':name,'score':.98},agent={'value':agent,'score':.94,'margin':.3},
                   abilities={'ability_3':{'charges':charge}})
        return dict(video_ms=i*200,layout={'coordinate_transform_valid':True},
                    hud_life={'slots':[dict(raw=raw,slot_index=4,player_uid=None)]})
    samples=[reading(i,n) for i,n in enumerate([1,1,0,0])]
    assert list(_rendezvous(samples,roster)) == [('p',[0,200,400,600],4,'rendezvous')]
    assert not list(_rendezvous(samples[:3],roster))
    assert not list(_rendezvous(samples,roster+[dict(name='exam ple',agent='chamber',player_uid='q')]))
    assert not list(_rendezvous([reading(i,n,agent='omen') for i,n in enumerate([1,1,0,0])],roster))


def test_only_repeated_native_matches_can_resolve_a_short_valid_island():
    b=bundle(5)
    for i,f in enumerate(b['frames']):
        f['video_ms']=i*16.
        f['view_valid']=i in (1,2)
    assert list(fragments._short_islands(b['frames']))==[[16.,32.]]
    hit=dict(position=[10.,20.],exemplar=0,short_native_island=True)
    matches=[dict(video_ms=i*16.,matches={'0':hit}) for i in (1,2)]
    o=recover(b,matches)
    assert player(o,1)['position']==player(o,2)['position']==[10.,20.]
    assert player(o,0)['position'] is None and player(o,3)['position'] is None
    assert player(recover(b,matches[:1]),1)['position'] is None


@pytest.mark.parametrize('case', ['forward','reverse','changed_portrait','cut','shared','other_map'])
def test_portal_requires_a_directed_same_portrait_native_switch(monkeypatch, case):
    import numpy as np
    from src.vod_enrichment import trajectory_route_displacements as displacements
    b = bundle(7)
    _, entry, exit_xy = displacements.BIND_PORTALS[1]
    if case == 'reverse':
        entry, exit_xy = exit_xy, entry
    reg = dict(rect=[0,0,400,400], homography=[[.25,0,0],[0,.25,0],[0,0,1]],
               overview_sha256=displacements.BIND_OVERVIEW if case != 'other_map' else 'unknown')
    src = dict(registration=reg, avatar_diameter_px=18, media_path='video')
    rng = np.random.default_rng(42)
    face = rng.integers(0,255,(17,17,3),dtype='uint8')
    other = rng.integers(0,255,(17,17,3),dtype='uint8')
    images = {}
    for i,f in enumerate(b['frames']):
        xy = entry if i < 3 else exit_xy
        assign(b,i)
        player(b,i)['position'] = list(xy)
        if i == 3 and case == 'shared':
            assign(b,i,uid=1)
            player(b,i,1)['position'] = list(xy)
        if i == 3 and case == 'cut':
            f['validity'] = {'cut':True}
        roi = np.zeros((400,400,3),dtype='uint8')
        x,y = (round(v*4) for v in xy)
        roi[y-8:y+9,x-8:x+9] = other if case=='changed_portrait' and i>=3 else face
        images[f['video_ms']] = roi
    monkeypatch.setattr(visual,'_crops_at',lambda path,rect,times: ((t,images[t]) for t in times))
    result = displacements.find(b,src,[])
    if case != 'forward':
        assert not result
    else:
        assert [(e['kind'],e['portal'],e['video_ms']) for e in result] == [('map_teleporter','A Short → B Short',300.)]
        assert result[0]['native_evidence']['same_portrait_score'] > .99
        assert player(recover(b,events=result),3)['verified_displacement'] == result[0]


@pytest.mark.parametrize('case', ['return', 'late_badge', 'no_badge', 'one_read', 'other_agent', 'cut', 'shared', 'wrong_face', 'ordinary_walk'])
def test_phoenix_return_requires_named_badge_and_simultaneous_native_switch(monkeypatch, case):
    import numpy as np
    from src.vod_enrichment import trajectory_route_displacements as displacements

    b = bundle(8)
    b['roster'][0]['agent'] = 'omen' if case == 'other_agent' else 'phoenix'
    for i in (0, 1, 6, 7):
        assign(b, i, x=10 if i < 4 else 18)
    if case == 'shared':
        assign(b, 6, uid=1, x=18)
    if case == 'cut':
        b['frames'][3]['view_valid'] = False
    reg = dict(rect=[0,0,160,160], homography=[[.25,0,0],[0,.25,0],[0,0,1]])
    source = dict(registration=reg, avatar_diameter_px=18, media_path='video')
    rng = np.random.default_rng(5)
    face, other = rng.integers(0,255,(2,17,17,3),dtype='uint8')
    images = {}
    for i, frame in enumerate(b['frames']):
        roi = np.zeros((160,160,3), dtype='uint8')
        x = (40 if i < 4 else 72) if case != 'ordinary_walk' else round(40+32*min(1,max(0,(i-1)/5)))
        y = round(player(b, 0)['position'][1]*4)
        roi[y-8:y+9,x-8:x+9] = other if i >= 4 and case == 'wrong_face' else face
        images[frame['video_ms']] = roi
    monkeypatch.setattr(visual, '_crops_at', lambda path, rect, times: ((t, images[t]) for t in times))
    reads = [dict(player_uid='0', video_ms=t, victim_status_badge=case != 'no_badge') for t in (0., 200.)]
    banner = dict(player_uid='0', video_ms=0., last_seen_ms=700., readings=reads[:1] if case == 'one_read' else reads)
    if case == 'late_badge':
        reads = [dict(player_uid='0', video_ms=t, color='red', victim_status_badge=t >= 400) for t in (0, 200, 400, 600)]
        banner, = export.trajectory_route_killfeed._events(reads)
    result = displacements.find(b, source, [], special_banners=[banner])
    if case not in ('return', 'late_badge'):
        assert not result
    else:
        event, = result
        assert event['ability'] == 'run-it-back' and event['video_ms'] == 400.
        rebuilt = recover(b, events=result)
        assert player(rebuilt, 4)['break_before']
        assert player(rebuilt, 4)['verified_displacement'] == event


@pytest.mark.parametrize('case', ['confirmed', 'opposing_color', 'wrong_victim_color', 'weak_face', 'both_endpoints', 'missing_read'])
def test_crowded_return_requires_four_unambiguous_semantic_readings(monkeypatch, case):
    from src.vod_enrichment import trajectory_route_displacements as displacements

    frames = bundle(6)['frames']
    centers = [[20, 20], [60, 45]]
    pixels = dict(old_center_px=centers[0], new_center_px=centers[1])
    monkeypatch.setattr(displacements, '_native_change', lambda *args: (3, pixels))
    monkeypatch.setattr(visual, '_crops_at', lambda path, rect, times: ((t, t) for t in times))

    class Reader:
        def read(self, t, diameter):
            side = int(t >= 300)
            face = dict(agent='phoenix', score=1., color_score=1., center=centers[side],
                        color='red' if case != 'opposing_color' or not side else 'teal')
            if t == 100 and case == 'weak_face':
                face['score'] = .6
            if t == 500 and case == 'missing_read':
                return []
            if t == 0 and case == 'both_endpoints':
                return [face, dict(face, center=centers[1])]
            return [face]

    source = dict(media_path='video', registration=dict(rect=[0,0,100,100]), avatar_diameter_px=18)
    victim_color = 'teal' if case == 'wrong_victim_color' else 'red'
    result = displacements._semantic_return(source, frames, 0, 5, centers, victim_color, Reader)
    if case == 'confirmed':
        assert [p['video_ms'] for p in result[1]['endpoint_portraits']] == [0, 100, 400, 500]
    else:
        assert result is None


def test_overlap_prior_borrows_only_named_teammate_motion_and_preserves_anchors():
    b = bundle(24)
    for i in range(24):
        assign(b,i,uid=1,x=10+i*.13)
    for i in (0,23):
        assign(b,i,uid=0,x=11.)
    result = recover(b)
    points = [player(result,i) for i in range(24)]
    assert points[0]['position']==points[-1]['position']==[11.,10.]
    refined = [p for p in points if p.get('overlap_prior')]
    assert refined
    for p in refined:
        assert p['identity_status']=='ambiguous' and not p['observation_ids']
        assert p['overlap_prior']['previous_position'] == [11.,10.]
        assert {v['player_uid'] for v in p['overlap_prior']['named_neighbors']} == {'1'}
    assert max(math.dist(a['position'],z['position']) for a,z in zip(points,points[1:])) <= 1.8+1e-8
    b['roster'][1]['team_uid']='opponent'
    other = recover(b)
    assert not any(player(other,i).get('overlap_prior') for i in (2,8,18))


@pytest.mark.parametrize('case', ['crossing','different_team','already_at_exit','dead','stationary_pixels'])
def test_overlapping_portal_uses_named_gallery_both_sides_and_native_change(case,monkeypatch):
    from src.vod_enrichment import trajectory_route_displacements as disp
    b = bundle(18)
    for i,f in enumerate(b['frames']):
        f['video_ms'] = i*34.
    portal,entrance,exit_xy = disp.BIND_PORTALS[1]
    def hit(pos):
        return dict(position=pos,score=.85,margin=.25,observation_ids=['gallery-a','gallery-b'])
    gallery = [(i,[{'0':hit(entrance)} if i<8 else {},
                   {'0':hit(exit_xy)} if i>=8 or case=='already_at_exit' and i==6 else {}]) for i in range(18)]
    assign(b,3)
    player(b,3)['position'] = list(entrance)
    first = dict(portal=portal,video_ms=34.,player_uid='6' if case=='different_team' else '1',evidence_id='other-player')
    if case=='dead':
        player(b,8)['life_state']='dead'
    def pixels(*args):
        return None if case=='stationary_pixels' else (8,{'simultaneous_change_strength':[25.,32.]})
    monkeypatch.setattr(disp,'_pixel_step',pixels)
    es = list(disp._group_portals(b,{}, {'0':[(3,player(b,3))]},[first],{portal:gallery}))
    if case!='crossing':
        assert not es
        return
    assert len(es)==1 and es[0]['video_ms']==272.
    out = recover(b,events=es)
    assert player(out,7)['position']==list(entrance) and player(out,8)['position']==list(exit_xy)
    assert player(out,8)['method']=='portal_portrait_support' and player(out,8)['identity_status']=='ambiguous'
    assert not player(out,8)['observation_ids'] and player(out,8)['break_before']


def test_local_portal_gallery_requires_two_named_templates_and_separates_faces():
    import numpy as np
    from src.vod_enrichment import trajectory_route_portal_gallery as gallery
    rng = np.random.default_rng(203)
    radius = 8
    y,x = np.ogrid[-radius:radius+1,-radius:radius+1]
    disk = x*x+y*y < (.84*radius)**2
    masks = [disk,disk & (y<=2),disk & (x<=2),disk & (x>=-2),disk & (y>=-2)]
    faces = [rng.integers(20,231,(17,17,3),dtype='uint8') for _ in range(3)]
    samples = [f for f in faces for _ in range(2)]
    vectors = [np.stack([visual._unit_vector(f,m) for f in samples]) for m in masks]
    bank = vectors,np.array(['a','a','b','b','c','c']),list('123456')
    roi = np.full((110,110,3),40,dtype='uint8')
    roi[40:57,40:57] = faces[0]
    roi[40:57,62:79] = faces[1]
    hits = gallery._site_scores(roi,(59,47),14,radius,masks,bank)
    assert set(hits)=={'a','b'} and hits['a']['center_px']==[48,48]
    assert set(hits['b']['observation_ids'])=={'3','4'}
    assert gallery._site_scores(roi,(5,5),12,radius,masks,bank)=={}


def test_killfeed_requires_unique_repeated_name_and_preserves_returning_player():
    from src.vod_enrichment import trajectory_route_killfeed as feed

    b = bundle(37)
    b['roster'][0]['agent'] = 'clove'
    assert feed._victim('G2 PLAYER0', b['roster']) == '0'
    assert feed._victim('G2 PLAYER0', b['roster'] + [dict(name='Player0', player_uid='other')]) is None
    for i in range(37):
        assign(b, i)
        player(b, i)['life_state'] = 'unknown' if 5 <= i < 24 else 'alive'
    reading = dict(player_uid='0', video_ms=500, row=1, text='G2 player0', color='red')
    assert not feed._events([reading, reading])
    events = feed._events([reading, dict(reading, video_ms=750, row=0)])
    result = recover(b)
    evidence = dict(asset_id=b['asset_id'], round_uid='r002', events=events)
    with pytest.raises(ValueError, match='different video'):
        feed.apply(result, dict(evidence, round_uid='r003'))
    feed.apply(result, evidence)
    assert player(result, 4)['position'] is not None
    assert all(player(result, i)['life_source'] == 'named_opponent_killfeed' and
               player(result, i)['position'] is None for i in range(5, 24))
    assert player(result, 24)['break_before'] and player(result, 24)['position'] is not None
    assert player(b, 12)['position'] is not None


def test_killfeed_victim_badge_protects_ability_body_and_matches_hud_alias():
    import cv2
    import numpy as np
    from src.vod_enrichment import trajectory_route_killfeed as feed

    strip = np.zeros((240, 450, 3), np.uint8)
    strip[46:77, 200:360] = (83, 70, 182)
    assert not feed._ability_badge(strip, 62, 200)
    cv2.circle(strip, (222, 62), 20, (252, 252, 252), 3)
    assert feed._ability_badge(strip, 62, 200)
    one = dict(player_uid='p', video_ms=1000, row=0)
    evidence = feed._events([one, dict(one, video_ms=1250, victim_status_badge=True)])
    assert evidence[0]['victim_status_badge'] and evidence[0]['badge_reading']['video_ms'] == 1250
    assert feed._victim('100T Cryo', [dict(player_uid='p', name='Cryocells')]) == 'p'


def test_raw_replay_comparison_keeps_snapshots_after_a_reported_death(monkeypatch):
    monkeypatch.setattr(benchmark, 'rib_to_plot', lambda x, y, *_: [x, y])
    def sample(t, x):
        return dict(type='snapshot', actorId='p', pos=dict(x=x, y=5), t=t)
    replay = dict(map='test', bounds={}, rounds=[dict(roundNum=1, durationMs=6000, freezetimeEndT=1000,
        events=[sample(2000, 10), dict(type='kill', t=2200), sample(3000, 12), sample(4000, 5),
                sample(4000, 9), sample(5000, 8)])])
    points = benchmark.raw_snapshots(replay, 1)['p']
    times = [p[0] for p in points]
    assert benchmark.interpolated(points, times, 1500) == [11, 5]
    for t in (2500, 3000, 3500):
        assert benchmark.interpolated(points, times, t) is None



def test_occluded_route_requires_repeated_readings_and_respects_cuts_and_observations():
    from src.vod_enrichment import trajectory_route_occluded_portrait as partial

    b = bundle(35)
    for i in range(35):
        player(b, i).update(position=[20., 20.], position_source='prior_only', identity_status='ambiguous',
                            method='inferred_prior_path', uncertainty={'radius_percent': 5})
    player(b, 17)['break_before'] = True
    assign(b, 29)
    def hit(i):
        return dict(video_ms=i*100., player_uid='0', position=[21., 20.], similarity=.7)
    partial.apply(b, [hit(i) for i in (8, 10, 16, 18, 29)], None)
    assert player(b, 8)['method'] == 'occluded_portrait' and player(b, 8)['identity_status'] == 'ambiguous'
    assert player(b, 9)['method'] == 'interpolated_occluded_portraits'
    assert player(b, 9)['occluded_portrait_pts'] == [800., 1000.]
    assert player(b, 18)['position'] == [20., 20.]
    assert player(b, 29)['position_source'] == 'observed'
    assert player(b, 8)['before_occluded_portrait']['position'] == [20., 20.]


def test_partial_portrait_scores_identities_on_the_same_exposed_pixels():
    import numpy as np
    import cv2
    from src.vod_enrichment import trajectory_route_occluded_portrait as partial

    rng = np.random.default_rng(27)
    r = 9
    yy, xx = np.mgrid[-r:r+1, -r:r+1]
    disk = (yy*yy+xx*xx <= (.86*r)**2).astype(np.float32)
    patches = rng.integers(20, 220, (2, 19, 19, 3), dtype=np.uint8)
    bank = {}
    for uid, p in zip(('back', 'front'), patches):
        tpl = p.astype(np.float32)*disk[:, :, None]
        bank[uid] = [(uid+'-seed', tpl, cv2.split(tpl), (tpl**2).sum(2))]
    image = np.full((65, 65, 3), 35, np.uint8)
    background = image.copy()
    for x, p in zip((31, 38), patches):
        region = image[23:42, x-r:x+r+1]
        region[disk>0] = p[disk>0]
    hit = partial._match(image, [34, 30], [('front', [38, 32])], bank, 'back', disk, background)
    assert hit['center_px'] == [31, 32] and 0 < hit['visible_fraction'] < .75
    assert hit['occluding_candidates'] == ['front']
    assert partial._match(image, [34, 30], [('front', [38, 32])],
                          dict(bank, front=bank['back']), 'back', disk, background) is None
    assert partial._match(image, [34, 30], [('front', [38, 32])], bank, 'back', disk, image) is None



def test_crowd_hint_preserves_a_group_prior_and_its_possible_identities():
    from src.vod_enrichment import trajectory_route_occluded_portrait as partial

    b = bundle(20)
    for i in range(20):
        player(b, i).update(position=[25., 30.], position_source='prior_only',
                            identity_status='ambiguous', method='inferred_prior_path')
    points = [dict(video_ms=100.*i, player_uid='0', position=[25.75, 30.], similarity=.78,
                   kind='crowd_hint', nearby_teammates=['1','2']) for i in (5, 7, 9)]
    partial.apply(b, points, None)
    assert all(player(b, i)['method'] == 'inferred_prior_path' for i in range(20))
    assign(b, 1, 0, 25.)
    assign(b, 1, 1, 26.)
    player(b, 1)['position'][1] = player(b, 1, 1)['position'][1] = 30.
    partial.apply(b, points, None)
    for i in (5, 6, 7, 8, 9):
        p = player(b, i)
        assert p['position_source'] == 'prior_only' and p['method'] == 'crowded_teammate_position_prior'
        assert p['identity_status'] == 'ambiguous' and p['identity_candidates'] == ['0','1','2']
        assert p['observation_ids'] == [] and p['position'] == [25.75, 30.]
        assert p['crowd_named_contacts'] == [dict(teammate_uid='1', video_ms=100.)]


@pytest.mark.parametrize('barrier', ['view', 'death', 'revive', 'portal', 'gap', 'round', 'timeout'])
def test_crowd_contact_cannot_cross_life_view_or_motion_boundary(barrier):
    from src.vod_enrichment import trajectory_route_occluded_portrait as partial

    b = bundle(4)
    assign(b, 0)
    assign(b, 0, 1, 11.)
    f = b['frames'][1]
    if barrier == 'view':
        f['validity'] = dict(cut=True)
    elif barrier == 'death':
        player(b, 1, 1)['life_state'] = 'dead'
    elif barrier == 'revive':
        for i in range(1, 4):
            player(b, i)['life_segment_id'] = 'new-life'
    elif barrier == 'portal':
        player(b, 1, 1)['break_before'] = True
    elif barrier == 'gap':
        for i in range(1, 4):
            b['frames'][i]['video_ms'] += 400
    elif barrier == 'round':
        for frame in b['frames'][1:]:
            frame['round_uid'] = 'next'
    elif barrier == 'timeout':
        b = bundle(125)
        assign(b, 0)
        assign(b, 0, 1, 11.)
    hints = {'0': {len(b['frames'])-1: dict(kind='crowd_hint', nearby_teammates=['1'])}}
    assert partial._contact_anchors(b['frames'], hints) == {}


@pytest.mark.parametrize('reviewed', [True, False])
def test_reviewed_tracked_center_survives_solver_and_native_fusion(reviewed):
    from src.vod_enrichment import trajectory_route_native_fusion as fusion

    source = bundle(7)
    for i in (0, 3, 6):
        assign(source, i)
    player(source, 3).update(position_source='tracked', provenance={'human_confirmed': reviewed})
    solved = recover(source)
    measurement = dict(video_ms=300., detection_id='other-center', position=[10.2, 10.],
                       similarity=.99, witness_ids=['left', 'right'])
    fusion.apply(solved, {(300., '0'): measurement}, {})
    target = player(solved, 3)
    assert target['position'] == ([10., 10.] if reviewed else measurement['position'])
    assert target['observation_ids'] == (['obs3-0'] if reviewed else ['other-center'])
    assert target.get('provenance', {}).get('human_confirmed', False) is reviewed
    assert not player(solved, 2).get('provenance', {}).get('human_confirmed')


def test_duplicate_detector_resource_does_not_confirm_a_derived_shared_center():
    source = bundle(1)
    for uid in (0, 1):
        assign(source, 0, uid=uid)
        player(source, 0, uid).update(observation_ids=['shared'], provenance={'human_confirmed': True})
    solved = recover(source)
    for uid in (0, 1):
        state = player(solved, 0, uid)
        assert state['position_source'] == 'group_shared'
        assert not state.get('provenance', {}).get('human_confirmed')


@pytest.mark.parametrize('interruption', ['invalid_view', 'pts_gap'])
def test_killfeed_needs_positive_life_evidence_after_a_gap(interruption):
    from src.vod_enrichment import trajectory_route_killfeed as feed

    b = bundle(41)
    b['roster'][0]['agent'] = 'clove'
    for i, frame in enumerate(b['frames']):
        assign(b, i)
        player(b, i)['life_state'] = 'alive' if i >= 30 else 'unknown'
        if interruption == 'invalid_view' and 7 <= i < 23:
            frame['view_valid'] = False
        elif interruption == 'pts_gap' and i >= 7:
            frame['video_ms'] += 1500
    evidence = dict(asset_id=b['asset_id'], round_uid='r002',
                    events=[dict(player_uid='0', video_ms=500, last_seen_ms=750)])
    feed.apply(b, evidence)
    assert all(player(b, i)['life_state'] == 'dead' and player(b, i)['position'] is None
               for i in range(5, 30))
    assert player(b, 30)['life_state'] == 'alive' and player(b, 30)['break_before']


def test_killfeed_excludes_future_dead_anchors_in_route_export(tmp_path, monkeypatch):
    import json
    from src.vod_enrichment.trajectory_reconstruction import read
    b = bundle(8)
    assign(b, 0, x=10.)
    assign(b, 6, x=18.)
    event = dict(player_uid='0', video_ms=500., last_seen_ms=700., source='named_opponent_killfeed', readings=[])
    evidence = dict(events=[event], asset_id='asset', round_uid='r002')
    monkeypatch.setattr(export.trajectory_route_killfeed, 'scan', lambda *_: evidence)
    monkeypatch.setattr(export.trajectory_route_flow, 'search', lambda *_: [])
    monkeypatch.setattr(visual, 'search', lambda *_: dict(exemplars=[], frames=[]))
    media = tmp_path / 'source.mp4'
    media.write_bytes(b'video')
    cfg, inp = tmp_path / 'config.json', tmp_path / 'input.json'
    cfg.write_text(json.dumps({'sources': {'test': {'media_path': str(media), 'registration': {}}}}))
    inp.write_text(json.dumps(b))
    export.run(inp, cfg, tmp_path / 'routes')
    out = read(tmp_path / 'routes/routes.json')
    assert player(out, 4)['position'] == [10., 10.]
    assert all(s['video_ms'] < 500 for s in player(out, 4)['support'])
    assert player(out, 5)['life_before_feed'] == 'alive'
    assert player(out, 6)['life_source'] == 'named_opponent_killfeed'
    assert player(read(inp), 6)['position'] == [18., 10.]


def test_bind_ability_and_portal_search_keep_separate_pixel_evidence(monkeypatch):
    from src.vod_enrichment import trajectory_route_displacements as d
    b = bundle(4)
    b['roster'][0]['agent'] = 'chamber'
    for i in range(4):
        assign(b, i, x=10 if i < 2 else 30)
    monkeypatch.setattr(d, '_rendezvous', lambda *_: [('0', [0, 100, 200, 300], 2, 'rendezvous')])
    monkeypatch.setattr(d, '_native_change', lambda *_: (2, {'switch_score': .99}))
    events = d.find(b, {'registration': {'overview_sha256': d.BIND_OVERVIEW}}, [], {'exemplars': [], 'frames': []})
    assert [(e['ability'], e['native_evidence']) for e in events] == [('rendezvous', {'switch_score': .99})]


@pytest.mark.parametrize('cut,colors,expected', [
    (True, ['red', 'red'], 0), (False, ['red', 'teal'], 0), (False, ['red', 'red'], 1)])
def test_killfeed_scan_combines_only_uninterrupted_same_color_readings(monkeypatch, cut, colors, expected):
    import sys
    from types import SimpleNamespace
    from src.vod_enrichment import trajectory_route_killfeed as feed, trajectory_reconstruction
    from importlib import metadata
    b = bundle(15)
    if cut:
        b['frames'][11]['validity'] = {'cut': True}
    reads = [dict(player_uid='0', video_ms=t, color=c, row=0) for t, c in zip((1000, 1250), colors)]
    monkeypatch.setitem(sys.modules, 'rapidocr_onnxruntime', SimpleNamespace(RapidOCR=lambda **kwargs: object()))
    monkeypatch.setattr(feed, 'find_spec', lambda *_: SimpleNamespace(origin='ocr.py'))
    monkeypatch.setattr(metadata, 'version', lambda *_: 'test')
    monkeypatch.setattr(trajectory_reconstruction, 'sha', lambda *_: 'test')
    monkeypatch.setattr(feed, '_scan_readings', lambda *_: reads)
    assert len(feed.scan(b, {'media_path': 'test'})['events']) == expected


def test_disconnected_background_keeps_separate_endpoint_hypotheses():
    import numpy as np
    from src.vod_enrichment.trajectory_route_camera_gap import _curve
    from src.vod_enrichment.trajectory_route_surface import Surface
    alpha = np.zeros((201, 201), dtype=np.uint8)
    alpha[:, :88] = alpha[:, 100:] = 255
    surface = Surface(alpha)
    b = bundle(11)
    assign(b, 0, x=42.)
    assign(b, 10, x=51.)
    out = routes.recover(b, {'frames': []}, surface=surface)
    states = [player(out, i) for i in range(11)]
    assert all(surface.distance_at(p['position']) <= .75 for p in states)
    assert all(p['position_source'] == 'prior_only' and p['identity_status']=='ambiguous' for p in states[1:-1])
    assert any(p.get('break_before') for p in states[1:])
    assert _curve(dict(video_ms=0, position=[42., 10.]), dict(video_ms=1000, position=[51., 10.]), surface) is None


def test_competing_teammates_leave_the_same_residual_under_feasible_assignment():
    b = bundle(1)
    assign(b, 0, 0, x=1.)
    assign(b, 0, 1, x=1.6)
    states = {str(i): [player(b, 0, i)] for i in range(10)}
    eligible = {uid: [uid in ('0', '1', '2')] for uid in states}
    ds = [dict(id=str(j), color='red', position=[x, 10.], center_px=[x, 10.])
          for j, x in enumerate((1.1, 2.8, 20.))]
    evidence = dict(frames=[dict(video_ms=0., detections=ds)], team_colors={'red': '0'}, avatar_diameter_px=18)
    proposals = groups.propose(b, evidence, states, eligible)
    assert proposals['2'][0]['ids'] == ['2'] and proposals['2'][0]['position'] == [20., 10.]
    ds.append(dict(id='extra', color='red', position=[2.7, 10.], center_px=[2.7, 10.]))
    assert not groups.propose(b, evidence, states, eligible)['2']


def test_reference_without_rib_points_leaves_other_players_benchmark_intact(monkeypatch):
    from src.vod_enrichment.alignment import Segment
    b = bundle(3)
    assign(b, 1, x=20)
    assign(b, 1, uid=1)
    roster = [dict(name=p['name'], agent=p['agent'], player_id=p['player_uid'], team=p['team_uid']) for p in b['roster']]
    ctx = dict(players=roster, geometry={'bounds': {}}, map_name='test',
               positions=[dict(player_id='0', x=10, y=10, action_ms=100, valid_until_ms=1100)])
    ref = dict(round_uid='r002', visible=True, position_evaluable=True, player_uid='1', video_ms=100, position=[10., 10.])
    monkeypatch.setattr(benchmark, 'rib_to_plot', lambda x, y, *_: [x,y])
    metrics = benchmark.compare(b, b, ctx, [Segment(0, 200, 0, 200, 0)], [ref])
    assert metrics['human_cells'][0]['rib_linear'] is None
    assert metrics['native_cells'][0]['after'] == 10.


@pytest.mark.parametrize('condition', ['consistent_group', 'opposing_color', 'split_group', 'unconfirmed_death'])
def test_terminal_region_uses_current_teammates_and_keeps_identity_uncertain(condition):
    times = [0., 200., 400., 600., 800.]
    roster = [dict(player_uid=u, team_uid='A') for u in ('hidden', 'a', 'b')]
    victim = [dict(player_uid='hidden', position=[10., 10.], method='inferred_prior_path',
                   identity_status='ambiguous', position_source='prior_only', support=[dict(video_ms=0.)]) for _ in times]
    victim[0].update(method='possible_hidden_teammate', identity_candidates=['hidden', 'a', 'b'])
    victim[-1] = dict(player_uid='hidden', position=None, life_state='dead',
                      life_source='named_opponent_killfeed' if condition != 'unconfirmed_death' else 'unknown')
    tracks = {'hidden': victim}
    for offset, u in enumerate(('a', 'b')):
        tracks[u] = [dict(position=[10.+i+offset, 10.], identity_status='assigned',
                          position_source='observed') for i in range(len(times))]
    samples = []
    for i in (1, 2):
        ds = [dict(id=f'{u}{i}', position=tracks[u][i]['position'],
                   center_px=[10.*i + (50 if condition=='split_group' else 4)*n, 30],
                   color='teal' if condition=='opposing_color' else 'red') for n,u in enumerate(('a','b'))]
        samples.append(dict(video_ms=times[i], detections=ds))
    centers = dict(frames=samples, team_colors={'red':'A', 'teal':'B'}, avatar_diameter_px=18)
    groups.follow_terminal_groups(tracks, {'hidden': [(0,4)]}, times, centers, roster, None, routes.SPEED)
    if condition == 'consistent_group':
        assert victim[2]['position'] == victim[3]['position'] == [12.5, 10.]
        assert victim[2]['method'] == 'terminal_team_region' and victim[2]['identity_status'] == 'ambiguous'
        assert {s['video_ms'] for s in victim[2]['support']} == {400.}
    else:
        assert all(p['position'] == [10., 10.] for p in victim[:-1])
    assert victim[-1]['position'] is None


def test_precomputed_track_seed_must_belong_to_the_same_life():
    import copy
    from src.vod_enrichment import trajectory_route_killfeed as feed
    b = bundle(8)
    assign(b, 0)
    for i, seed in ((2, 0.), (3, 600.)):
        assign(b, i, x=16)
        player(b, i).update(position_source='tracked', provenance={'anchor': {'video_ms': seed, 'player_uid': '0'}})
    original = copy.deepcopy(b)
    life = dict(asset_id='asset', round_uid='r002', events=[dict(player_uid='0', video_ms=500., last_seen_ms=700.)])
    out = feed.condition_on_killfeed(b, life)
    assert player(out, 2)['position_source'] == 'tracked'
    assert player(out, 3)['position'] is None and player(out, 3)['provenance']['method'] == 'rejected_cross_life_anchor'
    assert b == original


@pytest.mark.parametrize('second_contact', ['touching', 'absent', 'opponent'])
def test_terminal_group_bridges_brief_loss_of_one_named_peer_only_with_visible_contact(second_contact):
    times = [float(200 * i) for i in range(10)]
    roster = [dict(player_uid=u, team_uid='A') for u in ('hidden', 'a', 'b')]
    victim = [dict(position=[10., 10.], method='inferred_prior_path', support=[dict(video_ms=0.)]) for _ in times]
    victim[0].update(method='possible_hidden_teammate', identity_candidates=['hidden', 'a', 'b'])
    victim[-1] = dict(position=None, life_source='named_opponent_killfeed')
    tracks = {'hidden': victim}
    for n, uid in enumerate(('a', 'b')):
        tracks[uid] = [dict(position=[10. + i + n, 10.], position_source='observed',
                            identity_status='assigned' if n == 0 or i in (1, 2, 8) else 'ambiguous')
                       for i in range(len(times))]
    frames = []
    for i in range(1, 9):
        ds = [dict(id=uid+str(i), position=tracks[uid][i]['position'], center_px=[4.*i+4*n, 12.],
                   color='teal' if n and second_contact == 'opponent' and 2 < i < 8 else 'red')
              for n, uid in enumerate(('a', 'b')) if not (n and second_contact == 'absent' and 2 < i < 8)]
        frames.append(dict(video_ms=times[i], detections=ds))
    centers = dict(frames=frames, team_colors={'red':'A'}, avatar_diameter_px=18)
    groups.follow_terminal_groups(tracks, {'hidden': [(0,9)]}, times, centers, roster, None, routes.SPEED)
    end = victim[8]
    assert end['position'] == ([18.5, 10.] if second_contact == 'touching' else [12.5, 10.])
    assert end['identity_status'] == 'ambiguous' and victim[-1]['position'] is None
