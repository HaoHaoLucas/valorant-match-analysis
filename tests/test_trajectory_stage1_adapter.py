import builtins
import copy
import json

import pytest

from src.vod_enrichment import trajectory_stage1_adapter as adapter


def fixture():
    inp = dict(asset_id='asset', map_uid='map', map_name='ascent',
        roster=[dict(player_uid=str(i), team_uid='A' if i < 5 else 'B', name=f'p{i}', agent='sage') for i in range(10)],
        rounds=[dict(round_uid='r', round_num=2, spans=[dict(video_start_ms=100, video_end_ms=1100,
            kind='live', source='manual_video')])])
    evidence = dict(asset_id='asset', round_uid='r', observations=[], evidence=[], tracklets=[])
    for i, life in enumerate(['alive', 'dead', 'unknown', 'alive']):
        pts = 100+i*200
        did = f'd{i}'
        evidence['observations'].append(dict(obs_id=f'o{i}', asset_id='asset', round_uid='r', video_ms=pts,
            roi_px=[0,0,100,100], view_valid=True, registration_version='v',
            detections=[dict(detection_id=did, center_px=[20,30], center_plot=[20,30])]))
        evidence['evidence'].append(dict(video_ms=pts, hud_life=dict(slots=[dict(player_uid='0',
            identity_status='assigned', life_state=life)])))
        evidence['tracklets'].append(dict(identity_status='assigned', player_uid='0',
            samples=[dict(video_ms=pts, detection_id=did)]))
    return inp, evidence


def test_video_independent_death_resurrection_and_stable_roster(monkeypatch):
    inp, evidence = fixture()
    original = copy.deepcopy(evidence)
    monkeypatch.setattr(builtins, 'open', lambda *a, **k: pytest.fail('video disk read'))
    bundle = adapter.video_bundle(inp, evidence)
    assert evidence == original
    assert bundle.schema_version == 'trajectory-2'
    assert all(len(s.players) == 10 for s in bundle.states)
    p = [s.players[0] for s in bundle.states]
    assert p[0].position == (20,30)
    assert p[1].position is None and p[1].obs_status is None
    assert p[2].obs_status == 'unknown'
    assert p[3].life_segment_id != p[0].life_segment_id
    assert all(x.obs_status != 'predicted' for s in bundle.states for x in s.players)


def test_ambiguous_and_unregistered_abstain():
    inp, evidence = fixture()
    evidence['tracklets'].append(dict(identity_status='assigned', player_uid='1',
        samples=[dict(video_ms=100, detection_id='d0')]))
    evidence['observations'][3]['detections'][0]['center_plot'] = None
    bundle = adapter.video_bundle(inp, evidence)
    assert bundle.states[0].players[0].position is None
    assert bundle.states[3].players[0].position is None


def test_diagnostic_overlap_separate_exact_pts():
    inp, evidence = fixture()
    evidence['diagnostics'] = [dict(observation=evidence['observations'][0], evidence=evidence['evidence'][0])]*2
    assert len(adapter.video_bundle(inp, evidence).observations) == 4
    diagnostics = adapter.diagnostics_bundle(inp, evidence)
    assert len(diagnostics) == 2
    assert all(len(b.states) == 1 and b.states[0].video_ms == 100 for b in diagnostics)


def test_diagnostic_independent_agent_scores_are_rechecked():
    inp,evidence=fixture()
    inp['roster'][0]['agent']='omen'
    evidence['agent_identity']=dict(method='template',threshold=.6,margin=.1)
    detail=copy.deepcopy(evidence['evidence'][0])
    detail['detections']=[dict(detection_id='d0',identity=dict(player_uid='0',
        agent_candidates=[dict(agent='omen',score=.8),dict(agent='viper',score=.4)],
        team_colour=dict(label='red'),team_bindings=dict(red=['A']))) ]
    evidence['diagnostics']=[dict(observation=evidence['observations'][0],evidence=detail)]
    evidence['tracklets']=[]
    assert adapter.diagnostics_bundle(inp,evidence)[0].states[0].players[0].identity_status=='assigned'
    detail['detections'][0]['identity']['agent_candidates'][0]['score']=.5
    assert adapter.diagnostics_bundle(inp,evidence)[0].states[0].players[0].identity_status=='unassigned'


def test_assisted_alignment_radius_and_no_position_fill(tmp_path, monkeypatch):
    from src.vod_enrichment import replay
    from src.team_analysis import minimap
    inp, evidence = fixture()
    evidence['tracklets'] = []
    monkeypatch.setattr(adapter, 'CONFIG_ROOT', tmp_path)
    (tmp_path/'test.json').write_text(json.dumps(dict(rounds=[dict(round_num=2, segments=[dict(
        video_start_ms=100, video_end_ms=1100, action_start_ms=5000, action_end_ms=6000,
        error_ms=50)])])), encoding='utf-8')
    monkeypatch.setattr(minimap, 'rib_to_plot', lambda x,y,*args:(x,y))
    monkeypatch.setattr(replay, 'context', lambda mid,rnd: dict(players=[dict(player_id='rib',name='p0',agent='sage')],
        life_states=[dict(player_id='rib', action_ms=0, alive=True)], map_name='ascent',
        geometry=dict(bounds={}), positions=[dict(player_id='rib', action_ms=5000, valid_until_ms=6000,x=21,y=30)]))
    source = dict(map_id='test')
    bundle = adapter.assisted_bundle(inp, evidence, source)
    assert bundle.states[0].action_ms == 5000
    assert bundle.states[0].players[0].position == (20,30)
    evidence['observations'][0]['detections'][0]['center_plot'] = [90,90]
    assert adapter.assisted_bundle(inp,evidence,source).states[0].players[0].position is None
    provenance = adapter.assisted_provenance(inp,evidence,source)
    assert provenance[0]['fields']['position'] == 'video.detection.center_plot'
    assert provenance[0]['time_error_ms'] == 50


def test_duplicate_pts_rejected():
    inp, evidence = fixture()
    evidence['observations'].append(evidence['observations'][0])
    with pytest.raises(ValueError, match='Duplicate'):
        adapter.video_bundle(inp, evidence)


def test_unknown_life_retains_identity_detection_without_position():
    inp, evidence = fixture()
    p = adapter.video_bundle(inp, evidence).states[2].players[0]
    assert p.life_state == 'unknown' and p.identity_status == 'assigned'
    assert p.detection_ids == ['d2'] and p.position is None
    evidence['observations'][2]['view_valid'] = False
    evidence['observations'][2]['detections'][0]['center_plot'] = None
    p = adapter.video_bundle(inp, evidence).states[2].players[0]
    assert p.detection_ids == []


def test_diagnostic_identity_from_window_and_fixed_video_details():
    inp, evidence = fixture()
    raw, detail = copy.deepcopy(evidence['observations'][2]), copy.deepcopy(evidence['evidence'][2])
    detail['detections'] = [dict(detection_id='d2', identity=dict(player_uid='0',
        reason='fixed_video_prototype_match', scores=[dict(player_uid='0', similarity=.95,
        evidence=dict(source='video', video_ms=100))]))]
    evidence['diagnostics'] = [dict(observation=raw, evidence=detail)]
    p = adapter.diagnostics_bundle(inp, evidence)[0].states[0].players[0]
    assert p.identity_status == 'assigned' and p.detection_ids == ['d2']
    assert p.position is None
    detail['detections'][0]['identity']['scores'].append(dict(player_uid='1', similarity=.94, evidence={'source':'video'}))
    assert adapter.diagnostics_bundle(inp,evidence)[0].states[0].players[0].identity_status == 'unassigned'
    evidence['diagnostic_tracklets'] = [evidence['tracklets'][2]]
    assert adapter.diagnostics_bundle(inp,evidence)[0].states[0].players[0].identity_status == 'assigned'
    assert adapter.video_provenance(inp,evidence)['diagnostic_continuous_id_switches']['status'] == 'unassessed'


def test_pause_excluded_no_states_and_no_decoded_round():
    inp, evidence = fixture()
    inp['rounds'][0]['spans'] = [dict(video_start_ms=a, video_end_ms=b, kind=k,source='manual_video')
        for a,b,k in [(100,400,'live'),(400,600,'pause'),(600,1100,'live')]]
    bundle = adapter.video_bundle(inp,evidence)
    assert [s.video_ms for s in bundle.states] == [100,300,700]
    assert any(l.reason == 'pause' and l.start_video_ms == 400 and l.end_video_ms == 600 for l in bundle.ledger)
    evidence['observations'] = []
    bundle = adapter.video_bundle(inp,evidence)
    assert not bundle.states
    assert sum(l.end_video_ms-l.start_video_ms for l in bundle.ledger if l.reason == 'missing_video') == 800


def test_invalid_registration_gap_and_life_events():
    inp, evidence = fixture()
    evidence['observations'][1]['view_valid'] = False
    evidence['observations'][1]['detections'][0]['center_plot'] = None
    evidence['observations'][2]['registration_version'] = 'new'
    evidence['evidence'][1]['hud_life']['slots'][0]['temporal_evidence'] = dict(
        support_pts_ms=[150,200,300], value='dead')
    bundle = adapter.video_bundle(inp,evidence)
    assert any(l.reason == 'invalid_view' for l in bundle.ledger)
    assert bundle.rounds['r'].invalid_views and bundle.rounds['r'].registration_interruptions
    kinds = {e.kind for e in bundle.events}
    assert {'view_invalid_start','view_invalid_end','registration_reset','gap_start','gap_end','life_state_change'} <= kinds
    changes = [e for e in bundle.events if e.kind == 'life_state_change']
    assert [(e.video_start_ms,e.video_end_ms) for e in changes] == [(100,300),(300,700)]
    assert [e.video_ms for e in changes[0].evidence] == [100,150,200,300]
    assert bundle.states[-1].players[0].life_segment_id != bundle.states[0].players[0].life_segment_id


def test_decode_gap_bracket_and_no_invented_tail_recovery(monkeypatch):
    from pathlib import Path
    from src.vod_enrichment import replay
    from src.vod_enrichment.trajectory_stage1_outputs import check
    inp, evidence = fixture()
    evidence['observations'] = [evidence['observations'][0], evidence['observations'][3]]
    monkeypatch.setattr(Path, 'read_text', lambda *a, **k: pytest.fail('video file read'))
    monkeypatch.setattr(replay, 'context', lambda *a, **k: pytest.fail('video replay read'))
    bundle = adapter.video_bundle(inp,evidence)
    missing = [(l.start_video_ms,l.end_video_ms) for l in bundle.ledger if l.reason == 'missing_video']
    assert missing == [(350,700),(950,1100)]
    assert any(e.kind == 'gap_end' and e.video_end_ms == 700 for e in bundle.events)
    assert not any(e.kind == 'gap_end' and e.video_end_ms == 1100 for e in bundle.events)
    assert check({'test':bundle.model_dump(mode='json')})['status'] == 'passed'


def test_named_roster_observations_and_charge_readings_survive_standard_reconstruction(tmp_path):
    from src.vod_enrichment.trajectory_reconstruction import run
    inp, evidence = fixture()
    evidence['evidence'][0]['hud_life']['slots'][0]['raw'] = {'abilities': {'ability_3': {'charges': 1}}}
    bundle = adapter.video_bundle(inp, evidence).model_dump(mode='json')
    path = tmp_path / 'predictions.json'
    path.write_text(json.dumps({'map:r:video_only': bundle}))
    result = run(path, tmp_path / 'run', sampling='source')
    with open(result['bundles'][0]['file'], encoding='utf8') as file:
        output = json.load(file)
    assert output['observations'] == bundle['observations']
    assert output['roster'] == inp['roster']
    assert output['route_hud'][0]['hud_life']['slots'][0]['raw']['abilities']['ability_3']['charges'] == 1
