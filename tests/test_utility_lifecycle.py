import json

import pytest

from src.vod_enrichment import utility_lifecycle as lifecycle
from src.vod_enrichment.store import digest


ALIGNMENT = [{"kind": "live", "video_start_ms": 1000, "video_end_ms": 10000,
              "action_start_ms": 0, "action_end_ms": 9000, "error_ms": 20}]


def evidence(video_ms):
    return {"asset_id": "native", "video_ms": video_ms, "frame_ms": 20}


def utility():
    return {"id": "smoke-1", "category": "smoke", "ability_id": "dark-cover",
            "active_intervals": [], "evidence": [evidence(2000)],
            "quality": {"status": "candidate", "method": "observed", "score": .8},
            "lifecycle_events": [{"id": "loss", "kind": "occluded",
                "window": {"earliest_ms": 2100, "latest_ms": None},
                "evidence": [evidence(3100)], "quality": {"status": "candidate", "method": "observed"}}]}


def boundary(identifier, kind, before, after):
    return {"id": identifier, "kind": kind, "before": evidence(before), "after": evidence(after),
            "before_obstruction": kind == "activation_end", "after_obstruction": kind == "activation_start",
            "reference_id": identifier, "note": "Actual obstruction visible on original video", "method": "manual"}


def span(start, end, state="obstructing"):
    return {"video_start_ms": start, "video_end_ms": end, "state": state,
            "continuous": state != "unreadable", "evidence": [evidence(start), evidence(end)],
            "reference_id": f"span-{start}", "note": "Original footage reviewed", "method": "manual"}


def review(**updates):
    value = {"map_id": "270-m1", "round_num": 1, "record_id": "smoke-1",
             "alignment_version": digest(ALIGNMENT), "source_asset_id": "native", "reviewer": "fixture",
             "reviewer_type": "human", "note": "Manual fixture for compiler, not a real annotation",
             "boundaries": [boundary("open", "activation_start", 1980, 2000),
                            boundary("close", "activation_end", 4000, 4020)],
             "observed_spans": [span(2000, 4000)]}
    value.update(updates)
    return value


def test_explicit_boundaries_and_continuous_obstruction_create_conservative_interval():
    before = utility()
    result = lifecycle.compile_lifecycle(before, ALIGNMENT, review())
    assert before["active_intervals"] == []
    assert result["record"]["active_intervals"] == [{"start_ms": 1030, "end_ms": 2970}]
    assert result["record"]["possible_active_intervals"] == [{"start_ms": 1000, "end_ms": 3000}]
    assert result["record"]["lifecycle_quality"]["time_error_ms"] == pytest.approx(40)
    assert result["record"]["lifecycle_quality"]["status"] == "candidate"
    assert result["record"]["quality"]["status"] == "candidate"
    assert result["diagnostics"]["research_precision"] == "NOT_INDEPENDENTLY_VALIDATED"


def test_occluded_gap_splits_observation_without_inventing_end_or_reopening():
    packet = review(observed_spans=[span(2000, 2700), span(2700, 3000, "unreadable"), span(3000, 4000)])
    result = lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)
    assert result["record"]["active_intervals"] == [
        {"start_ms": 1030, "end_ms": 1670}, {"start_ms": 2030, "end_ms": 2970}]
    ends = [e for e in result["record"]["lifecycle_events"] if e["kind"] == "activation_end"]
    assert len(ends) == 1
    assert ends[0]["video_window_ms"]["earliest_ms"] == 4000
    assert any(e["kind"] == "occluded" for e in result["record"]["lifecycle_events"])


def test_multiple_observed_toggles_keep_separate_intervals():
    packet = review(boundaries=[boundary("a", "activation_start", 1980, 2000),
                                boundary("b", "activation_end", 3000, 3020),
                                boundary("c", "activation_start", 3980, 4000),
                                boundary("d", "activation_end", 5000, 5020)],
                    observed_spans=[span(2000, 3000), span(3020, 3980, "clear"), span(4000, 5000)])
    result = lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)
    assert result["record"]["active_intervals"] == [
        {"start_ms": 1030, "end_ms": 1970}, {"start_ms": 3030, "end_ms": 3970}]


def test_observed_interior_span_survives_missing_lifecycle_boundaries():
    for packet in [review(boundaries=[]), review(boundaries=[boundary("a", "activation_start", 1980, 2000)])]:
        result = lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)
        assert result["record"]["active_intervals"] == [{"start_ms": 1030, "end_ms": 2970}]
        assert result["diagnostics"]["paired_lifecycle_boundaries"] == 0
        assert not any(e["kind"] == "activation_end" for e in result["record"]["lifecycle_events"])


def test_unpaired_boundary_without_actual_obstructing_span_stays_unknown():
    result = lifecycle.compile_lifecycle(utility(), ALIGNMENT,
        review(boundaries=[boundary("a", "activation_start", 1980, 2000)], observed_spans=[]))
    assert result["record"]["active_intervals"] == []


def test_coarse_alignment_preserves_long_interior_observation():
    alignment = [{**ALIGNMENT[0], "error_ms": 1500}]
    result = lifecycle.compile_lifecycle(utility(), alignment,
        review(alignment_version=digest(alignment), boundaries=[], observed_spans=[span(2000, 8000)]))
    assert result["record"]["active_intervals"] == [{"start_ms": 2510, "end_ms": 5490}]
    assert result["record"]["quality"]["status"] != "confirmed"


def test_short_source_span_survives_when_alignment_consumes_definite_interval():
    alignment = [{**ALIGNMENT[0], "error_ms": 1500}]
    result = lifecycle.compile_lifecycle(utility(), alignment,
        review(alignment_version=digest(alignment), boundaries=[]))
    record = result["record"]
    assert record["active_intervals"] == []
    assert record["source_active_spans"][0]["video_start_ms"] == 2000
    assert record["source_active_spans"][0]["video_end_ms"] == 4000
    assert record["source_active_spans"][0]["alignment_error_ms"] == 1500
    assert record["source_active_spans"][0]["reviewer_type"] == "human"
    assert not any(e["kind"] in {"activation_start", "activation_end"} for e in record["lifecycle_events"])


def test_pair_without_continuous_readable_obstruction_does_not_fill_gap():
    result = lifecycle.compile_lifecycle(utility(), ALIGNMENT, review(observed_spans=[]))
    assert result["record"]["active_intervals"] == []
    assert result["diagnostics"]["missing_continuous_observation"] == 1


def test_intervening_clear_footage_requires_real_toggle_boundaries():
    result = lifecycle.compile_lifecycle(utility(), ALIGNMENT,
                                         review(observed_spans=[span(2000, 4000), span(2700, 2900, "clear")]))
    assert result["record"]["active_intervals"] == []
    assert result["diagnostics"]["rejected_pairs"]


def test_time_error_contains_alignment_bracket_and_native_frame_uncertainty():
    alignment = [{**ALIGNMENT[0], "error_ms": 1500}]
    result = lifecycle.compile_lifecycle(utility(), alignment, review(alignment_version=digest(alignment)))
    assert result["diagnostics"]["max_time_error_ms"] == 1520
    assert not result["diagnostics"]["within_research_time_bound"]
    assert result["record"]["lifecycle_quality"]["status"] != "confirmed"


def test_boundary_cannot_cross_pause_or_replay():
    alignment = [
        {"kind": "live", "video_start_ms": 1000, "video_end_ms": 1990,
         "action_start_ms": 0, "action_end_ms": 990, "error_ms": 20},
        {"kind": "pause", "video_start_ms": 1990, "video_end_ms": 2010,
         "action_start_ms": 990, "action_end_ms": 990, "error_ms": 20},
        {"kind": "live", "video_start_ms": 2010, "video_end_ms": 10000,
         "action_start_ms": 990, "action_end_ms": 8980, "error_ms": 20}]
    with pytest.raises(ValueError, match="crosses"):
        lifecycle.compile_lifecycle(utility(), alignment, review(alignment_version=digest(alignment)))


def test_calibrated_mode_requires_source_ability_and_validated_reference():
    packet = review()
    packet["boundaries"][0]["method"] = "calibrated"
    with pytest.raises(ValueError, match="validated"):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)
    calibration = {"version": "cal-1", "appearance_version": "native-1", "ability_id": "dark-cover",
                   "source_asset_ids": ["native"], "status": "validated", "semantics": "actual_obstruction",
                   "error_ms": 10, "reference_ids": ["open"], "evidence": [evidence(2000)]}
    packet["calibration"] = calibration
    result = lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)
    assert result["diagnostics"]["max_time_error_ms"] == pytest.approx(50)
    for patch in [{"status": "unvalidated"}, {"ability_id": "cove"}, {"source_asset_ids": ["other"]}]:
        packet["calibration"] = {**calibration, **patch}
        with pytest.raises(ValueError, match="validated"):
            lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)


def test_source_or_alignment_mismatch_is_rejected():
    with pytest.raises(ValueError, match="stale alignment"):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, review(alignment_version="old"))
    with pytest.raises(ValueError, match="different source"):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, review(source_asset_id="other"))


def test_review_cannot_reuse_another_source_even_if_packet_is_internally_consistent():
    packet = review(source_asset_id="other")
    for item in packet["boundaries"]:
        item["before"]["asset_id"] = item["after"]["asset_id"] = "other"
    for item in packet["observed_spans"]:
        for ev in item["evidence"]:
            ev["asset_id"] = "other"
    with pytest.raises(ValueError, match="utility evidence"):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)


def test_calibration_evidence_must_actually_support_reviewed_source():
    packet = review(calibration={"version": "cal-1", "appearance_version": "native-1", "ability_id": "dark-cover",
        "source_asset_ids": ["native"], "status": "validated", "semantics": "actual_obstruction", "error_ms": 10,
        "reference_ids": ["open"], "evidence": [{**evidence(2000), "asset_id": "other"}]})
    packet["boundaries"][0]["method"] = "calibrated"
    with pytest.raises(ValueError, match="Calibration evidence"):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)


def test_cli_writes_reviewable_correction_without_publishing(monkeypatch, tmp_path):
    source = review()
    packet = tmp_path / "review.json"
    packet.write_text(json.dumps(source))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/270-m1.json").write_text(json.dumps({"video": {"asset_id": "native"}}))
    monkeypatch.setattr(lifecycle, "load", lambda *_: ({"generation": "g1", "alignment": ALIGNMENT,
                                                       "utility_instances": [utility()]}, []))
    output = tmp_path / "proposal.json"
    monkeypatch.setattr("sys.argv", ["utility_lifecycle", "--map", "270-m1", "--round", "1", "--record-id",
                                    "smoke-1", "--reviews", str(packet), "--output", str(output), "--root", str(tmp_path)])
    lifecycle.main()
    result = json.loads(output.read_text())
    assert result["published"] is False
    assert result["correction"]["generation"] == "g1"
    assert result["correction"]["record"]["active_intervals"]
    assert result["submit_to"].endswith("/enrichment/corrections")
    assert not (tmp_path / "maps").exists()


def test_invalid_boundary_does_not_accept_appearance_as_obstruction():
    packet = review()
    packet["boundaries"][0]["kind"] = "first_seen"
    with pytest.raises(ValueError):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)


def test_continuous_observation_can_cross_adjacent_live_calibration_segments():
    alignment = [
        {**ALIGNMENT[0], "video_end_ms": 3000, "action_end_ms": 2000},
        {**ALIGNMENT[0], "video_start_ms": 3000, "action_start_ms": 2000},
    ]
    result = lifecycle.compile_lifecycle(utility(), alignment, review(alignment_version=digest(alignment)))
    assert result["record"]["active_intervals"] == [{"start_ms": 1030, "end_ms": 2970}]
    assert result["record"]["possible_active_intervals"] == [{"start_ms": 1000, "end_ms": 3000}]


def test_boundary_bracket_can_cross_a_live_seam_and_uses_worst_piecewise_error():
    alignment = [
        {**ALIGNMENT[0], "video_end_ms": 1990, "action_end_ms": 990},
        {**ALIGNMENT[0], "video_start_ms": 1990, "action_start_ms": 990, "error_ms": 60},
    ]
    result = lifecycle.compile_lifecycle(utility(), alignment, review(alignment_version=digest(alignment)))
    start = next(e for e in result['record']['lifecycle_events'] if e['kind'] == 'activation_start')
    assert start['alignment_error_ms'] == 60
    assert start['quality']['time_error_ms'] == pytest.approx(80)
    assert result['record']['active_intervals'] == [{'start_ms': 1070, 'end_ms': 2930}]


@pytest.mark.parametrize('kind', ['pause', 'replay', 'missing', 'gap', 'action_jump'])
def test_observation_cannot_bridge_non_live_or_discontinuous_segments(kind):
    alignment = [
        {**ALIGNMENT[0], 'video_end_ms': 2700, 'action_end_ms': 1700},
        {**ALIGNMENT[0], 'video_start_ms': 3000, 'action_start_ms': 2000},
    ]
    if kind in {'pause', 'replay', 'missing'}:
        alignment.insert(1, {'kind': kind, 'video_start_ms': 2700, 'video_end_ms': 3000,
                             'action_start_ms': 1700, 'action_end_ms': 2000, 'error_ms': 20})
    if kind == 'action_jump':
        alignment[1]['video_start_ms'] = 2700
    with pytest.raises(ValueError, match='crosses'):
        lifecycle.compile_lifecycle(utility(), alignment, review(alignment_version=digest(alignment)))


def test_observed_span_evidence_must_be_at_its_claimed_endpoints():
    packet = review()
    packet["observed_spans"][0]["evidence"] = [evidence(1500), evidence(5000)]
    with pytest.raises(ValueError, match="endpoint"):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)


def test_one_native_frame_endpoint_tolerance_is_included_in_the_error_budget():
    packet = review()
    packet['observed_spans'][0]['evidence'] = [evidence(1980), evidence(4020)]
    result = lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)
    assert result['record']['active_intervals'] == [{'start_ms': 1050, 'end_ms': 2950}]
    assert result['record']['lifecycle_quality']['time_error_ms'] == pytest.approx(50)
    packet['observed_spans'][0]['evidence'] = [evidence(1979), evidence(4020)]
    with pytest.raises(ValueError, match='endpoint'):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)


def test_emitted_correction_retains_span_evidence_that_limits_the_active_interval():
    packet = review(observed_spans=[span(2200, 3800)])
    result = lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)
    assert result['record']['active_intervals'] == [{'start_ms': 1230, 'end_ms': 2770}]
    record = result['record']
    retained_pts = {ev['video_ms'] for ev in record['evidence']}
    retained_pts.update(ev['video_ms'] for event in record['lifecycle_events'] for ev in event['evidence'])
    assert {2200, 3800} <= retained_pts


def test_cli_retains_possible_only_review_when_alignment_prevents_definite_interval(monkeypatch, tmp_path):
    alignment = [{**ALIGNMENT[0], "error_ms": 1500}]
    packet = tmp_path / "review.json"
    packet.write_text(json.dumps(review(alignment_version=digest(alignment))))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/270-m1.json").write_text(json.dumps({"video": {"asset_id": "native"}}))
    monkeypatch.setattr(lifecycle, "load", lambda *_: ({"generation": "g1", "alignment": alignment,
                                                       "utility_instances": [utility()]}, []))
    output = tmp_path / "proposal.json"
    monkeypatch.setattr("sys.argv", ["utility_lifecycle", "--map", "270-m1", "--round", "1", "--record-id",
                                    "smoke-1", "--reviews", str(packet), "--output", str(output), "--root", str(tmp_path)])
    lifecycle.main()
    result = json.loads(output.read_text())
    assert result["record"]["active_intervals"] == []
    assert result["record"]["possible_active_intervals"]
    assert result["correction"] is not None
    assert result["correction"]["record"]["active_intervals"] == []
    assert result["correction"]["record"]["lifecycle_quality"]["status"] != "confirmed"
    assert result['diagnostics']['disposition'] == 'possible_only_review_patch_available'
    assert result['record']['activation_state'] == 'unknown'
    assert (result['map_id'], result['round_num'], result['record_id']) == ('270-m1', 1, 'smoke-1')


def test_cli_generated_body_saves_through_real_corrections_api_and_can_undo(monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api import enrichment
    from src.vod_enrichment import store

    store.write_automatic({"map_id": "270-m1", "round_num": 1, "generation": "g1", "alignment": ALIGNMENT,
                           "utility_instances": [utility()]}, tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/270-m1.json").write_text(json.dumps({"video": {"asset_id": "native"}}))
    packet = tmp_path / "review.json"
    packet.write_text(json.dumps(review()))
    output = tmp_path / "proposal.json"
    monkeypatch.setattr("sys.argv", ["utility_lifecycle", "--map", "270-m1", "--round", "1", "--record-id",
                                    "smoke-1", "--reviews", str(packet), "--output", str(output), "--root", str(tmp_path)])
    lifecycle.main()
    proposal = json.loads(output.read_text())
    before, history = store.load("270-m1", 1, tmp_path)
    assert history == [] and before["utility_instances"][0]["active_intervals"] == []

    real_load, real_append = store.load, store.append_correction
    monkeypatch.setattr(store, "load", lambda mid, rn: real_load(mid, rn, tmp_path))
    monkeypatch.setattr(store, "append_correction", lambda mid, rn, change: real_append(mid, rn, change, tmp_path))
    monkeypatch.setattr(store, "asset_path", lambda _: tmp_path / "native.mp4")
    monkeypatch.setattr(enrichment, "context", lambda *_: {"players": [], "casts": []})
    app = FastAPI()
    app.include_router(enrichment.router)
    client = TestClient(app)
    saved = client.post(proposal["submit_to"], json=proposal["correction"])
    assert saved.status_code == 200, saved.text
    assert saved.json()["utility_instances"][0]["active_intervals"] == proposal["record"]["active_intervals"]
    assert saved.json()["revision"] == 1
    stale = client.post(proposal["submit_to"], json=proposal["correction"])
    assert stale.status_code == 409
    undo = {"expected_revision": 1, "generation": saved.json()["generation"], "operation": "revert",
            "revert_revision": 1, "note": "Undo synthetic lifecycle integration fixture"}
    reverted = client.post(proposal["submit_to"], json=undo)
    assert reverted.status_code == 200, reverted.text
    assert reverted.json()["utility_instances"][0]["active_intervals"] == []
    assert reverted.json()["revision"] == 2


def spatial_review(packet=None):
    packet = review() if packet is None else packet
    packet['spatial_binding'] = {'target_digest': lifecycle.spatial_target_digest(utility()),
        'references': [{'reference_id': item['reference_id'], 'status': 'matched',
            'evidence': [item['before']] if 'before' in item else [item['evidence'][0]],
            'note': 'Synthetic same-footprint reference'}
            for item in [*packet['boundaries'], *packet['observed_spans']]]}
    return packet


def test_cli_apply_is_idempotent_and_does_not_reapply_a_reverted_review(monkeypatch, tmp_path):
    from src.vod_enrichment import store
    from src.vod_enrichment.schema import Correction
    store.write_automatic({'map_id': '270-m1', 'round_num': 1, 'generation': 'g1',
                           'alignment': ALIGNMENT, 'utility_instances': [utility()]}, tmp_path)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/270-m1.json').write_text(json.dumps({'video': {'asset_id': 'native'}}))
    packet = tmp_path / 'review.json'; packet.write_text(json.dumps(spatial_review()))
    output = tmp_path / 'result.json'
    monkeypatch.setattr('sys.argv', ['utility_lifecycle', '--map', '270-m1', '--round', '1', '--record-id',
        'smoke-1', '--reviews', str(packet), '--output', str(output), '--root', str(tmp_path), '--apply'])
    lifecycle.main(); lifecycle.main()
    assert json.loads(output.read_text())['already_recorded_revision'] == 1
    data, changes = store.load('270-m1', 1, tmp_path)
    assert len(changes) == 1 and data['utility_instances'][0]['source_active_spans']
    store.append_correction('270-m1', 1, Correction(expected_revision=1, generation=data['generation'],
        operation='revert', revert_revision=1, note='Explicit undo'), tmp_path)
    lifecycle.main()
    data, changes = store.load('270-m1', 1, tmp_path)
    assert len(changes) == 2 and data['utility_instances'][0]['active_intervals'] == []
    assert json.loads(output.read_text())['published'] is False


def test_source_span_does_not_claim_continuity_across_unreadable_review():
    packet = review(observed_spans=[span(2000, 4000), span(2500, 3000, state='unreadable')])
    result = lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)['record']
    assert result['source_active_spans'] == []
    assert all(s['end_ms'] <= 1470 or s['start_ms'] >= 2030 for s in result['active_intervals'])


def test_lone_end_boundary_can_be_published_without_inventing_activity(monkeypatch, tmp_path):
    from src.vod_enrichment import store
    store.write_automatic({'map_id': '270-m1', 'round_num': 1, 'generation': 'g1',
                           'alignment': ALIGNMENT, 'utility_instances': [utility()]}, tmp_path)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/270-m1.json').write_text(json.dumps({'video': {'asset_id': 'native'}}))
    packet = tmp_path / 'review.json'
    packet.write_text(json.dumps(spatial_review(review(boundaries=[boundary('close', 'activation_end', 4000, 4200)],
                                        observed_spans=[]))))
    output = tmp_path / 'result.json'
    monkeypatch.setattr('sys.argv', ['utility_lifecycle', '--map', '270-m1', '--round', '1', '--record-id',
        'smoke-1', '--reviews', str(packet), '--output', str(output), '--root', str(tmp_path), '--apply'])
    lifecycle.main()
    result = json.loads(output.read_text())
    assert result['published'] is True
    assert result['diagnostics']['disposition'] == 'boundary_only_review_patch_available'
    data, changes = store.load('270-m1', 1, tmp_path)
    u = data['utility_instances'][0]
    assert len(changes) == 1
    assert u['active_intervals'] == u['possible_active_intervals'] == u['source_active_spans'] == []
    assert u['activation_state'] == 'unknown'
    assert u['lifecycle_quality']['status'] == 'candidate'
    assert [e['kind'] for e in u['lifecycle_events'] if e['kind'].startswith('activation_')] == ['activation_end']


@pytest.mark.parametrize('status', ['ambiguous', 'mismatch'])
def test_wrong_or_unresolved_world_smoke_cannot_publish_lifecycle(status):
    packet = spatial_review()
    packet['spatial_binding']['references'][0]['status'] = status
    with pytest.raises(ValueError, match='Unresolved or mismatched'):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)


def test_spatial_binding_must_cover_each_cutaway_reference():
    packet = spatial_review()
    packet['spatial_binding']['references'].pop()
    with pytest.raises(ValueError, match='Unresolved or mismatched'):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)


def test_geometry_or_identity_change_requires_new_spatial_review():
    changed = utility() | {'player_id': 'new-owner'}
    with pytest.raises(ValueError, match='stale geometry or identity'):
        lifecycle.compile_lifecycle(changed, ALIGNMENT, spatial_review())


def test_spatial_frame_from_another_camera_time_cannot_support_span():
    packet = spatial_review()
    packet['spatial_binding']['references'][-1]['evidence'] = [evidence(6000)]
    with pytest.raises(ValueError, match='reviewed video interval'):
        lifecycle.compile_lifecycle(utility(), ALIGNMENT, packet)


def test_legacy_packet_token_stays_stable_after_spatial_contract_extension():
    parsed = lifecycle.LifecycleReview.model_validate(review())
    legacy = parsed.model_dump(mode='json'); legacy.pop('spatial_binding')
    assert lifecycle.review_token(parsed) == 'lifecycle-review:' + digest(legacy)
    with pytest.raises(ValueError, match='requires same-instance'):
        lifecycle.validate_spatial_binding(utility(), parsed)
