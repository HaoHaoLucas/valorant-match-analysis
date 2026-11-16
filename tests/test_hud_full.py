from copy import deepcopy
import json
from pathlib import Path

import pytest

from src.vod_enrichment.hud_full_state import LifeTracker, KillTracker, phases, fit_clock, select_life
from src.vod_enrichment.hud_full_merge import reviewed_correction, validate_v2
from src.vod_enrichment.hud_full_scan import _work, intervals
from src.vod_enrichment import hud_assisted, store
from src.vod_enrichment.trajectory_stage0 import sha256


def raw(hp=100, bar=True, dead=False):
    return {'health': {'value': hp}, 'health_bar_evidence': {'active_candidate': bar}, 'death_card': dead}


def test_life_needs_distinct_pts_span_and_identity():
    t = LifeTracker()
    for pts in (0, 100, 200, 200, 300):
        assert t.observe('p', 'omen', pts, raw(), True)['value'] == 'unknown'
    assert t.observe('p', 'omen', 600, raw(), True)['value'] == 'alive'
    assert t.observe('p', 'omen', 800, raw(), False)['value'] == 'unknown'
    assert t.observe('p', 'omen', 1000, raw(), True, identity_ok=False)['value'] == 'unknown'


def test_bar_absence_never_alone_means_death():
    t = LifeTracker()
    for pts in range(0, 2000, 200):
        assert t.observe('p', 'omen', pts, raw(None, False), True)['value'] == 'unknown'
        assert t.observe('q', 'omen', pts, raw(None, False, True), True)['value'] == 'unknown'
        assert t.observe('visible_bar', 'omen', pts, raw(None, True, True), True, kill_evidence=True)['value'] == 'unknown'


def test_death_transition_and_resurrection_new_life():
    t = LifeTracker()
    for pts in (0, 200, 400):
        alive = t.observe('p', 'sage', pts, raw(1), True)
    for pts in range(600, 1800, 200):
        dead = t.observe('p', 'sage', pts, raw(None, False, True), True)
    assert dead['value'] == 'dead'
    for pts in (1800, 2000, 2200):
        back = t.observe('p', 'sage', pts, raw(), True)
    assert back['value'] == 'alive' and back['life_segment_id'] != alive['life_segment_id']
    assert back['transition'] == 'return_to_alive_unclassified'


def test_phoenix_card_requires_special_state_caution():
    t = LifeTracker()
    for pts in (0, 200, 400):
        t.observe('p', 'phoenix', pts, raw(), True)
    for pts in range(600, 2200, 200):
        result = t.observe('p', 'phoenix', pts, raw(None, False, True), True)
    assert result['value'] == 'unknown'


ROSTER = [{'player_uid': 'a', 'agent': 'omen', 'rib_team': 'A'},
          {'player_uid': 'b', 'agent': 'omen', 'rib_team': 'B'}]
KILL = {'entry_index': 0, 'killer_agent': 'omen', 'killer_side': 'attack',
        'victim_agent': 'omen', 'victim_side': 'defense', 'score': .95}


def test_kill_scroll_duplicate_pts_and_reappearance():
    t = KillTracker()
    t.observe(0, [], ROSTER, 'A', True)
    t.observe(200, [KILL, {**KILL, 'entry_index': 1}], ROSTER, 'A', True)
    t.observe(200, [KILL], ROSTER, 'A', True)
    t.observe(400, [{**KILL, 'entry_index': 2}], ROSTER, 'A', True)
    assert len(t.events) == 1 and t.events[0]['observations'] == 2
    assert t.events[0]['display_onset_interval_ms'] == [0, 200]
    assert t.events[0]['killer_uid'] == 'a' and t.events[0]['victim_uid'] == 'b'
    t.observe(1800, [], ROSTER, 'A', True)
    t.observe(2000, [KILL], ROSTER, 'A', True)
    assert len(t.events) == 2
    t.observe(2200, [KILL], ROSTER, 'A', False)
    assert len(t.events) == 2


def test_ambiguous_kill_not_assigned():
    t = KillTracker()
    t.observe(0, [KILL, {**KILL, 'victim_agent': 'sage', 'score': .93}], ROSTER, 'A', True)
    assert not t.events
    t.observe(200, [KILL], ROSTER + [{'player_uid': 'c', 'agent': 'omen', 'rib_team': 'A'}], 'A', True)
    assert t.events[0]['killer_uid'] is None


def row(t, clock, number=2, layout='active', spike=False):
    return {'video_ms': t, 'layout': layout, 'header': {'clock': {'value': clock},
            'round_candidate': number, 'spike': {'value': spike}}}


def test_phase_mismatch_pause_and_post_round():
    frames = [row(t, 90) for t in range(0, 3200, 200)]
    states = phases(frames, 2)
    assert states[0]['phase'] == 'unknown' and states[2]['phase'] == 'pause'
    assert states[-1]['phase'] == 'pause'
    assert phases(frames[:4]+[row(800, 90, 3)], 2)[-1]['phase'] == 'post_round'
    assert phases([row(0, 90, 9)], 2)[0]['phase'] == 'replay_or_unknown'
    assert phases([row(0, None, layout='unverified')], 2)[0]['phase'] == 'missing'
    resumed = phases(frames + [row(3200, 89), row(3400, 89)], 2)
    assert resumed[-1]['phase'] == 'live'


def test_clock_fit_retains_latency_and_separate_cut_intervals():
    rows = [row(t, 100-t//1000) for t in range(0, 20000, 50)]
    spans = [{'start_ms': 0, 'end_ms': 8000, 'phase': 'live'},
             {'start_ms': 8000, 'end_ms': 12000, 'phase': 'missing'},
             {'start_ms': 12000, 'end_ms': 20000, 'phase': 'live'}]
    nominal = [{'video_start_ms': 0, 'video_end_ms': 20000, 'action_start_ms': 0, 'action_end_ms': 20000, 'error_ms': 1500}]
    result = fit_clock(rows, spans, nominal)
    assert len(result['interval_fits']) == 2
    assert result['independent_event_accuracy'] is None and result['latency_uncertainty_ms'] is None
    assert all(s['error_ms'] >= 1500 for s in result['segments'])
    assert not any(s['video_start_ms'] < 12000 and s['video_end_ms'] > 8000 for s in result['segments'])
    assert all(r['fit_tick_count'] >= 2 and r['check_tick_count'] >= 2 for r in result['interval_fits'])


def test_exact_manual_correction_and_no_scope_expansion():
    corrections = hud_assisted.read(hud_assisted.CORRECTIONS)
    c = corrections['corrections'][0]
    r = {k: c[k] for k in ('map_id', 'asset_id', 'video_ms', 'frame_sha256')}
    r['round_hint'] = c['round_num']
    assert reviewed_correction(corrections, r, c['player_uid'])['id'] == c['id']
    assert reviewed_correction(corrections, {**r, 'video_ms': r['video_ms']+1}, c['player_uid']) is None
    assert reviewed_correction(corrections, r, 'other') is None
    with pytest.raises(ValueError, match='unchanged'):
        reviewed_correction(corrections, {**r, 'frame_sha256': 'changed'}, c['player_uid'])
    assert select_life({'value': 'dead'}, {'value': 'dead'}, c)['source'] == 'user_reviewed_video'


def test_checkpoint_resume_rejects_changed_artifact(tmp_path):
    job = {'root': str(tmp_path), 'key': 'map-r001'}
    folder = tmp_path / 'rounds/map-r001'
    folder.mkdir(parents=True)
    p = folder / 'base.jsonl'; p.write_text('{}\n')
    record = {'job_hash': store.digest(job), 'files': {'base.jsonl': sha256(p)}}
    (folder / 'complete.json').write_text(json.dumps(record))
    assert _work(job)['restored'] is True
    p.write_text('{"changed":true}\n')
    with pytest.raises(ValueError, match='changed'):
        _work(job)


def test_v2_rejects_reference_promotion_and_duplicate_round():
    doc = {'version': 'post-match-assisted-input-2', 'mode': 'multi_source_assisted',
           'independent_reference': False, 'rounds': [{'map_id': 'm', 'round_num': 1}]}
    validate_v2(doc)
    with pytest.raises(ValueError):
        validate_v2({**doc, 'independent_reference': True})
    with pytest.raises(ValueError, match='Duplicate round'):
        validate_v2({**doc, 'rounds': doc['rounds']*2})


def test_refinement_windows_are_deterministic_and_merged():
    assert intervals([(300, 500), (0, 200), (100, 400), (900, 800)]) == [[0, 500]]


def test_trajectory_adapter_retains_unknown_time_and_never_creates_positions():
    from src.vod_enrichment.trajectory_hud_adapter import state_frames
    states = [{'player_uid': f'rib:{i}', 'life': {'value': 'alive'}} for i in range(10)]
    rows = [{'video_ms': 0, 'action_window': None, 'player_states': deepcopy(states)},
            {'video_ms': 1000, 'action_window': {'action_ms': 200}, 'player_states': deepcopy(states)},
            {'video_ms': 2000, 'action_window': None, 'player_states': deepcopy(states)}]
    rows[1]['player_states'][0]['life']['value'] = 'dead'
    result = list(state_frames({'map_id': 'm', 'round_num': 1, 'timeline': rows}))
    assert result[0].action_ms is None and result[1].action_ms == 200
    assert all(f.mode == 'rib_assisted' and not f.view_valid for f in result)
    assert all(p.position is None for f in result for p in f.players)
    assert result[1].players[0].obs_status is None
    assert result[2].players[0].life_segment_id != result[0].players[0].life_segment_id


def test_sub_400ms_cannot_auto_adopt():
    tracker = LifeTracker()
    for t in (0, 200, 399.5):
        result = tracker.observe('p', 'omen', t, raw(), True)
    assert result['value'] == 'unknown'


def test_pinned_timer_decimal_and_long_countdown(tmp_path, monkeypatch):
    from src.vod_enrichment.valoscribe_backend import DEFAULT_CACHE, lock_data, load
    from src.vod_enrichment.hud_candidates import CONFIG
    dependency = DEFAULT_CACHE/lock_data()['commit']
    if not dependency.exists():
        pytest.skip('Pinned optional dependency not fetched')
    cropper, *_ = load(dependency, CONFIG)
    from valoscribe.detectors.template_timer_detector import TemplateTimerDetector
    import numpy as np
    timer = TemplateTimerDetector(cropper)
    monkeypatch.setattr(timer, '_preprocess_crop', lambda x: x)
    monkeypatch.setattr(timer, '_filter_overlapping_matches', lambda x: x)
    for text, expected in [('140',100),('159',119),('0987',9.87)]:
        monkeypatch.setattr(timer, '_find_all_digit_matches', lambda x, value=text: [
            {'digit': d, 'confidence': .95, 'x': i*10, 'y': 0} for i,d in enumerate(value)])
        assert timer._match_timer_region(np.ones((10,50),dtype=np.uint8))[0] == expected


def test_variable_rate_decode_uses_actual_pts(monkeypatch):
    import sys
    from fractions import Fraction
    from types import SimpleNamespace
    from src.vod_enrichment.media import frames
    class Frame:
        def __init__(self, pts): self.pts = pts
        def to_ndarray(self, format): return self.pts
    class Container:
        streams = SimpleNamespace(video=[SimpleNamespace(time_base=Fraction(1, 1000))])
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def seek(self, *args, **kwargs): pass
        def decode(self, stream): return iter(Frame(p) for p in [None, 0, 100, 210, 210, 450, 800])
    monkeypatch.setitem(sys.modules, 'av', SimpleNamespace(open=lambda _: Container()))
    assert list(frames(Path('unused'), 0, 700, fps=5)) == [(0., 0), (210., 210), (450., 450)]


def test_truncated_round_without_ticks_stays_coarse_and_unknown_accuracy():
    result = fit_clock([row(100, 99.4)], [{'start_ms': 0, 'end_ms': 300, 'phase': 'live'}], [])
    assert result['status'] == 'coarse_index_only' and result['segments'] == []
    assert result['independent_event_accuracy'] is None


def test_start_boundary_keeps_full_time_tolerance_and_pre_action_state():
    from src.vod_enrichment.hud_full_merge import window_for
    record = {'status': 'video_clock_candidate', 'segments': [{'video_start_ms': 1000, 'video_end_ms': 5000,
        'action_start_ms': -500, 'action_end_ms': 3500, 'error_ms': 1500}]}
    window = window_for(record, 1000)
    assert window == {'action_ms': -500, 'error_ms': 1500, 'start_ms': -2000, 'end_ms': 1000,
                      'alignment_status': 'video_clock_candidate'}
    rnd = {'freezetimeEndT': 28000, 'playerStates': {'p': [{'t': 0, 'alive': True}]}, 'events': []}
    assert hud_assisted.life_at_window(rnd, 'p', window)['value'] == 'alive'
    rnd['events'] = [{'type': 'kill', 'targetId': 'p', 't': 28500}]
    assert hud_assisted.life_at_window(rnd, 'p', window)['value'] == 'unknown'


def test_interval_ledger_covers_decode_gaps_and_truncated_tail():
    from src.vod_enrichment.hud_full_state import phase_intervals
    states = [{'video_ms': t, 'phase': 'live', 'reason': None} for t in [100, 300, 2000]]
    spans = phase_intervals(states, 3000, 0)
    assert [(s['start_ms'],s['end_ms']) for s in spans if s['phase']=='missing'] == [(0,100),(500,2000),(2200,3000)]
    assert sum(s['duration_ms'] for s in spans) == 3000
    assert phase_intervals([], 1000, 0)[0]['duration_ms'] == 1000


def test_kill_source_matching_separates_agreement_time_conflict_and_single_source():
    from src.vod_enrichment.hud_full_merge import match_rib_kills
    record = {'status': 'coarse_index_only', 'segments': [{'video_start_ms': 0, 'video_end_ms': 3000,
        'action_start_ms': 0, 'action_end_ms': 3000, 'error_ms': 1500}]}
    event = {'first_seen_ms': 1000, 'killer_uid': 'rib:1', 'victim_uid': 'rib:2', 'observations': 3, 'identity_status': 'bound'}
    rnd = {'freezetimeEndT': 0, 'events': [{'type': 'kill', 't': 800, 'actorId': '1', 'targetId': '2'}]}
    matched = match_rib_kills([deepcopy(event)], rnd, record, 'map:r1')
    assert len(matched) == 1 and matched[0]['association'] == 'pair_and_time_candidate'
    assert matched[0]['rib_event']['event_uid'].startswith('map:r1:')
    assert matched[0]['association_policy']['is_measured_display_latency'] is False
    rnd['events'][0]['t'] = 10000
    conflict = match_rib_kills([deepcopy(event)], rnd, record, 'map:r2')
    assert conflict[0]['association'] == 'time_conflict_candidate' and conflict[1]['type'] == 'rib_only_kill'
    only = match_rib_kills([deepcopy(event)], {'freezetimeEndT': 0, 'events': []}, record, 'map:r3')
    assert only[0]['association'] == 'video_only_candidate'


def test_rib_numeric_comparison_abstains_when_value_changes_within_tolerance():
    from src.vod_enrichment.hud_full_state import RibResources
    reader = RibResources({'freezetimeEndT': 1000, 'playerStates': {'p': [
        {'t': 0, 'health': 100, 'armor': 25, 'money': 500, 'abilities': [{'id': 'dark-cover', 'charges': 1}]},
        {'t': 1500, 'health': 80}, {'t': 2000, 'money': 200}]}})
    result = reader.at('p', {'start_ms': -500, 'end_ms': 800})
    assert result['health']['value'] is None and result['health']['reason'] == 'resource_transition_in_alignment_window'
    assert result['armor']['value'] == 25 and result['credits']['value'] == 500
    assert result['ability_charges']['value'][0]['id'] == 'dark-cover'
    result = reader.at('p', {'start_ms': 1100, 'end_ms': 1800})
    assert result['health']['value'] == 80 and result['credits']['value'] == 200
    assert all(r['value'] is None for r in reader.at('p', None).values())
    assert all(r['value'] is None for r in reader.at('missing', {'start_ms': 0, 'end_ms': 100}).values())
