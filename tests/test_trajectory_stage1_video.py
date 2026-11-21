import json
import numpy as np
import pytest
from src.vod_enrichment import trajectory_stage1_video as video
from src.vod_enrichment import media, smoke_layout


@pytest.fixture
def run_inputs(tmp_path, monkeypatch):
    source = {'asset_id': 'asset', 'map_uid': 'map', 'map_name': 'ascent',
              'rounds': [{'round_uid': 'r2', 'round_num': 2,
                          'spans': [{'video_start_ms': 0, 'video_end_ms': 3000,
                                     'kind': 'live', 'source': 'manual_video'}]}]}
    frames = [(t, np.zeros((50, 50, 3), np.uint8)) for t in (0., 200., 400., 2200.)]
    monkeypatch.setattr(media, 'frames', lambda *a, **kw: iter(frames))
    monkeypatch.setattr(media, 'nearest_frame', lambda *a: (200., frames[0][1]))
    monkeypatch.setattr(smoke_layout, 'template', lambda *a: {})
    monkeypatch.setattr(smoke_layout, 'check', lambda *a: {
        'coordinate_transform_valid': True, 'reason': 'outline_visible'})
    monkeypatch.setattr(video, '_load_detector', lambda *a: object())
    monkeypatch.setattr(video, '_detect', lambda *a: [{'box': [2, 2, 6, 6], 'score': .8}])
    class Reader:
        def read(self, frame, pts):
            return {'video_ms': pts, 'layout': 'active', 'slots': [], 'killfeed': []}
    return dict(source=source, media_path=tmp_path/'video.mp4',
                model_candidate={'weights': 'existing.pt', 'model_sha256': 'pinned'},
                output=tmp_path, registration={'rect': [0,0,50,50],
                'homography': [[2,0,0],[0,2,0],[0,0,1]]}, hud_reader=Reader())


def test_baseline_pts_diagnostics_and_real_scores(run_inputs):
    result = video.run_round(**run_inputs, diagnostic_pts=[200])
    assert [r['video_ms'] for r in result['observations']] == [0,200,400,2200]
    assert [r['video_ms'] for r in result['registration_checks']] == [0,2200]
    assert result['diagnostics'][0]['actual_video_ms'] == 200
    assert result['diagnostics'][0]['delta_ms'] == 0
    assert len(result['tracklets']) == 2
    detection = result['observations'][0]['detections'][0]
    assert detection['center_plot'] == [8,8]
    assert detection['detector_score'] == .8
    assert detection['center_conf'] is None
    assert json.loads(open(result['evidence_path']).read())['observations'] == result['observations']


def test_invalid_layout_abstains_but_preserves_hud(run_inputs, monkeypatch):
    monkeypatch.setattr(smoke_layout, 'check', lambda *a: {
        'coordinate_transform_valid': False, 'reason': 'hidden'})
    result = video.run_round(**run_inputs)
    assert not result['tracklets']
    assert all(r['detections'] and r['detections'][0]['center_plot'] is None for r in result['observations'])
    assert result['evidence'][0]['missing_reasons'] == ['hidden']
    assert result['evidence'][0]['hud_life']['source'] == 'video_hud'


def test_no_frame_diagnostic(run_inputs, monkeypatch):
    monkeypatch.setattr(media, 'nearest_frame', lambda *a: None)
    result = video.run_round(**run_inputs, diagnostic_pts=[10])
    assert result['diagnostics'][0]['missing_reason'] == 'exact_frame_unavailable'


def test_video_input_rejects_rib_clock_before_model(run_inputs):
    run_inputs['source']['rounds'][0]['spans'][0]['source'] = 'rib_assisted'
    with pytest.raises(ValueError, match='RIB clock'):
        video.run_round(**run_inputs)


def test_fixed_prototypes_require_video_evidence():
    with pytest.raises(ValueError, match='video evidence'):
        video.FixedPrototypes([{'player_uid': 'a', 'source': 'rib'}])


def test_fixed_prototypes_abstain_on_ambiguous_crops():
    image = np.arange(24*24*3, dtype=np.uint8).reshape(24,24,3)
    entries = [{'player_uid': uid, 'image': image, 'source': 'video', 'evidence': {'video_ms': 0}}
               for uid in ('a','b')]
    fixed = video.FixedPrototypes(entries)
    assert fixed.match(image)['player_uid'] is None
    unique = video.FixedPrototypes(entries[:1])
    image[:] = 0
    assert unique.entries[0][1].any()


def test_temporal_hud_life_independent_of_minimap(run_inputs, monkeypatch):
    run_inputs['source']['roster'] = [{'player_uid': 'p', 'team_uid': 't', 'name': 'Player', 'agent': 'omen'}]
    def read(frame, pts):
        return {'video_ms': pts, 'layout': 'active', 'slots': [{
            'name': {'value': 'Player'}, 'agent': {'value': 'omen'},
            'health': {'value': 100}, 'health_bar_evidence': {'active_candidate': True}}]}
    run_inputs['hud_reader'].read = read
    monkeypatch.setattr(smoke_layout, 'check', lambda *a: {
        'coordinate_transform_valid': False, 'reason': 'hidden'})
    result = video.run_round(**run_inputs)
    assert result['evidence'][2]['hud_life']['slots'][0]['life_state'] == 'alive'
    assert result['evidence'][0]['hud_life']['slots'][0]['life_state'] == 'unknown'

def test_hud_initializes_once_with_confirmed_video_identity(tmp_path):
    from types import SimpleNamespace
    image = np.arange(24*24*3, dtype=np.uint8).reshape(24,24,3)
    class Cropper:
        def crop_player_info(self, frame):
            return [{'agent_icon': image}]
    reader = SimpleNamespace(cropper=Cropper())
    inp = SimpleNamespace(roster_verified=True, roster_confirmation=None, asset_id='asset',
                          roster=[SimpleNamespace(player_uid='p', name='Player', agent='omen')])
    reading = {'video_ms': 200, 'layout': 'active', 'slots': [
        {'name': {'value': 'Player'}, 'agent': {'value': 'omen'}}]}
    entries = video._hud_prototypes(reader, reading, image, inp, [], tmp_path)
    assert len(entries) == 1
    assert entries[0]['evidence']['video_ms'] == 200
    assert video._hud_prototypes(reader, reading, image, inp, entries, tmp_path) == []
    inp.roster_verified = False
    assert video._hud_prototypes(reader, reading, image, inp, [], tmp_path) == []


def test_hud_failure_preserves_actual_detections(run_inputs):
    def fail(*args):
        raise ValueError('template format')
    run_inputs['hud_reader'].read = fail
    result = video.run_round(**run_inputs)
    assert len(result['observations'][0]['detections']) == 1
    assert result['evidence'][0]['missing_reasons'] == ['hud_reader_error']
    assert result['evidence'][0]['hud_reading']['error']['message'] == 'template format'


def test_visual_policy_retains_slot_through_ocr_loss(run_inputs):
    run_inputs['source']['roster'] = [{'player_uid': 'p', 'team_uid': 't', 'name': 'Player', 'agent': 'omen'}]
    def reading(frame, pts):
        return {'video_ms': pts, 'layout': 'active', 'slots': [{
            'name': {'value': 'Player' if pts == 0 else None},
            'agent': {'value': 'omen' if pts == 0 else None},
            'health': {'value': 1}, 'health_bar_evidence': {'active_candidate': True}}], 'killfeed': []}
    run_inputs['hud_reader'].read = reading
    result = video.run_round(**run_inputs, recognition_policy='visual')
    slots = [item['hud_life']['slots'][0] for item in result['evidence']]
    assert all(s['player_uid'] == 'p' for s in slots)
    assert slots[2]['life_state'] == 'alive'


def test_weight_hash_is_checked_before_ultralytics_import(tmp_path):
    weights = tmp_path/'weights.pt'
    weights.write_bytes(b'not a model')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        video._load_detector({'weights': weights, 'model_sha256': 'wrong'})


def test_killfeed_supplies_unique_victim_evidence(run_inputs, monkeypatch):
    from src.vod_enrichment.hud_full_state import LifeTracker
    run_inputs['source']['roster'] = [{'player_uid': 'p', 'team_uid': 't', 'name': 'Player', 'agent': 'omen'}]
    calls = []
    original = LifeTracker.observe
    def observe(self, *args, **kw):
        calls.append(kw.get('kill_evidence'))
        return original(self, *args, **kw)
    monkeypatch.setattr(LifeTracker, 'observe', observe)
    run_inputs['hud_reader'].read = lambda frame, pts: {
        'video_ms': pts, 'layout': 'active', 'slots': [{
            'name': {'value': 'Player'}, 'agent': {'value': 'omen'},
            'health': {'value': 0}, 'death_card': True,
            'health_bar_evidence': {'active_candidate': False}}],
        'killfeed': [{'victim_agent': 'omen', 'score': .9}]}
    result = video.run_round(**run_inputs)
    assert all(calls)
    assert result['evidence'][2]['hud_life']['slots'][0]['life_state'] == 'dead'

def test_model_load_restores_native_opencv_reader(tmp_path, monkeypatch):
    import cv2
    import hashlib
    import sys
    from types import SimpleNamespace
    weights = tmp_path/'weights.pt'
    weights.write_bytes(b'existing weights')
    native = cv2.imread
    def load(path):
        cv2.imread = lambda *args: None
        return 'loaded'
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=load))
    assert video._load_detector({'weights': weights,
        'model_sha256': hashlib.sha256(weights.read_bytes()).hexdigest()}) == 'loaded'
    assert cv2.imread is native

def test_round_runtime_and_counts(run_inputs):
    result = video.run_round(**run_inputs, diagnostic_pts=[200])
    summary = result['summary']
    assert summary['decoded_count'] == 4
    assert summary['detection_count'] == 4
    assert summary['layout_reasons'] == {'outline_visible': 4}
    assert summary['registration_recheck_count'] == 2
    assert summary['diagnostic_failure_count'] == 0
    assert summary['diagnostic_decoded_count'] == 1
    runtime = result['runtime']
    assert runtime['seconds'] >= runtime['baseline_seconds'] >= 0
    assert runtime['dependency_versions']['av']
    assert runtime['device']['resolved'] is None


def test_diagnostic_float_boundary(monkeypatch, tmp_path):
    calls = []
    def nearest(*args):
        calls.append(args[-1])
        return 100.-1e-10, np.zeros((2,2,3), np.uint8)
    monkeypatch.setattr(media, 'nearest_frame', nearest)
    assert video._diagnostic_frame(tmp_path/'video.mp4',100,0,200,0)[0] < 100
    assert calls == [.001]


def test_exact_diagnostic_failure_count(run_inputs, monkeypatch):
    monkeypatch.setattr(media, 'nearest_frame', lambda *a: None)
    result = video.run_round(**run_inputs, diagnostic_pts=[100,200])
    assert result['summary']['diagnostic_failure_count'] == 2
    assert result['summary']['diagnostic_decoded_count'] == 0

def test_remote_portrait_payload_without_cropper(tmp_path):
    import base64
    import cv2
    from types import SimpleNamespace
    image = np.arange(24*24*3, dtype=np.uint8).reshape(24,24,3)
    ok, encoded = cv2.imencode('.png', image)
    assert ok
    inp = SimpleNamespace(roster_verified=True, roster_confirmation=None, asset_id='asset',
                          roster=[SimpleNamespace(player_uid='p', name='Player', agent='omen')])
    reading = {'video_ms': 200, 'layout': 'active', 'slots': [
        {'name': {'value': 'Player'}, 'agent': {'value': 'omen'}}],
        'prototype_portraits': [{'slot_index': 0, 'png_base64': base64.b64encode(encoded).decode()}]}
    entries = video._hud_prototypes(SimpleNamespace(), reading, image, inp, [], tmp_path)
    assert len(entries) == 1
    assert np.array_equal(entries[0]['image'], image)
    assert entries[0]['evidence']['slot_index'] == 0


def test_diagnostics_replay_life_and_do_not_use_future_prototypes(run_inputs, monkeypatch):
    run_inputs['source']['roster'] = [{'player_uid': 'p', 'team_uid': 't', 'name': 'Player', 'agent': 'omen'}]
    run_inputs['hud_reader'].read = lambda frame, pts: {
        'video_ms': pts, 'layout': 'active', 'slots': [{
            'name': {'value': 'Player'}, 'agent': {'value': 'omen'},
            'health': {'value': 100}, 'health_bar_evidence': {'active_candidate': True}}]}
    monkeypatch.setattr(media, 'nearest_frame', lambda *a: (a[1], np.zeros((50,50,3),np.uint8)))
    monkeypatch.setattr(video.FixedPrototypes, 'match', lambda self, image: {
        'player_uid': self.entries[0][0] if self.entries else None,
        'reason': 'test_similarity', 'scores': []})
    prototype = {'player_uid': 'p', 'source': 'video', 'evidence': {'video_ms': 400},
                 'image': np.arange(24*24*3,dtype=np.uint8).reshape(24,24,3)}
    result = video.run_round(**run_inputs, diagnostic_pts=[200,400], prototypes=[prototype])
    before, at = result['diagnostics']
    assert before['assignments'][0]['player_uid'] is None
    assert at['assignments'][0]['player_uid'] == 'p'
    assert at['evidence']['hud_life']['slots'][0]['life_state'] == 'alive'
    assert at['evidence']['hud_life']['slots'][0]['identity_status'] == 'assigned'
    assert len(at['temporal_evidence']) == 3


def test_diagnostic_rejects_nearby_substitute(run_inputs, monkeypatch):
    monkeypatch.setattr(media, 'nearest_frame', lambda *a: (201., np.zeros((50,50,3),np.uint8)))
    result = video.run_round(**run_inputs, diagnostic_pts=[200])
    assert result['diagnostics'][0]['missing_reason'] == 'exact_frame_unavailable'
    assert result['summary']['diagnostic_failure_count'] == 1

def test_red_teal_colour_evidence_and_unknown():
    red = np.full((24,24,3), (0,0,255), np.uint8)
    teal = np.full((24,24,3), (255,255,0), np.uint8)
    assert video._colour_evidence(red,ring=True)['label'] == 'red'
    assert video._colour_evidence(teal,ring=True)['label'] == 'teal'
    assert video._colour_evidence(np.zeros_like(red),ring=True)['label'] is None
    mixed=red.copy(); mixed[:12]=teal[:12]
    assert video._colour_evidence(mixed,ring=True)['label'] is None


def test_team_filter_keeps_scores_and_appearance_gates():
    scores = [{'player_uid':'red','similarity':.95}, {'player_uid':'teal','similarity':.90}]
    entries = [(uid,None,{'team_uid':team,'team_colour_observations':[{'label':colour,'video_ms':100}]})
               for uid,team,colour in [('red','teamA','red'),('teal','teamB','teal')]]
    raw = {'player_uid':None,'scores':scores,'reason':'identity_ambiguous','confidence':None}
    for label,uid in [('red','red'),('teal','teal')]:
        result = video._filter_colour_match(raw,entries,{'label':label},video_ms=200,threshold=.85,margin=.10)
        assert result['player_uid'] == uid
        assert result['scores'] == scores
        assert result['team_filter_applied']
    low = {**raw,'scores':[{'player_uid':'red','similarity':.55}]}
    assert video._filter_colour_match(low,entries,{'label':'red'},video_ms=200,threshold=.85,margin=.10)['player_uid'] is None
    assert not video._filter_colour_match(raw,entries,{'label':None},video_ms=200,threshold=.85,margin=.10)['team_filter_applied']
    assert not video._filter_colour_match(raw,entries,{'label':'red'},video_ms=50,threshold=.85,margin=.10)['team_filter_applied']


def test_hud_colour_binds_visual_identity_to_stable_team(tmp_path):
    import base64,cv2
    from types import SimpleNamespace
    image=np.arange(24*24*3,dtype=np.uint8).reshape(24,24,3)
    _,encoded=cv2.imencode('.png',image)
    frame=np.zeros((90,320,3),np.uint8); frame[37:44,60:310]=(0,0,255)
    inp=SimpleNamespace(roster_verified=True,roster_confirmation=None,asset_id='asset',
                        roster=[SimpleNamespace(player_uid='p',team_uid='stableTeam',name='Name',agent='omen')])
    reading={'video_ms':200,'layout':'active','slots':[{'name':{'value':'Name'},'agent':{'value':'omen'},
             'card_rect_px':[0,0,320,90],'screen_side':'left','health_bar_evidence':{'active_candidate':True}}],
             'prototype_portraits':[{'slot_index':0,'png_base64':base64.b64encode(encoded).decode()}]}
    entries=video._hud_prototypes(SimpleNamespace(),reading,frame,inp,[],tmp_path)
    evidence=entries[0]['evidence']
    assert evidence['team_uid']=='stableTeam'
    assert evidence['team_colour']['label']=='red'
    assert evidence['team_colour_observations'][0]['video_ms']==200
    assert evidence['team_colour']['red_pixels']==1750
def test_tracklets_break_on_incompatible_appearance_and_gaps():
    from src.vod_enrichment.trajectory_stage1_video import build_tracklets
    observations=[dict(asset_id='a',round_uid='r',roi_px=[0,0,100,100],
        registration_version='v',video_ms=t,view_valid=True,
        detections=[dict(detection_id=str(i),center_px=[20,20])]) for i,t in enumerate((0,200,400,1000))]
    appearances={'0':[1.,0.],'1':[1.,0.],'2':[-1.,0.],'3':[-1.,0.]}
    tracks=build_tracklets(observations,appearance=appearances)
    assert [len(t['samples']) for t in tracks]==[2,1,1]
    assert all(s['video_ms'] in (0,200,400,1000) for t in tracks for s in t['samples'])



def test_duplicate_named_hud_slots_wait_for_a_unique_portrait(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from src.vod_enrichment.trajectory_stage1_video import _hud_prototypes
    face = np.arange(75, dtype='uint8').reshape(5, 5, 3)
    slot = dict(name={'value': 'name'}, agent={'value': 'sage'})
    reading = dict(layout='active', video_ms=100, slots=[slot, slot])
    reader = NS(cropper=NS(crop_player_info=lambda frame: [{'agent_icon': face}]*2))
    inp = NS(roster_verified=True, roster=[NS(player_uid='p', name='name', agent='sage')], asset_id='a')
    monkeypatch.setattr(video, '_hud_colour', lambda *_: {'label': 'red'})
    assert not _hud_prototypes(reader, reading, face, inp, [], tmp_path)
    reading['slots'] = [slot]
    assert len(_hud_prototypes(reader, reading, face, inp, [], tmp_path)) == 1
