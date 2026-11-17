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
