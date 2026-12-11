import pytest

from experiments.trajectory_endpoints.study import (
    alternatives,
    bridge,
    match,
    risk,
    score,
    timeline,
)


def test_global_matching_and_missing():
    # Greedy nearest for a would take b's only candidate.
    refs = {"a": [0, 0], "b": [1.5, 0], "c": [20, 0]}
    boxes = {"x": [0.5, 0], "y": [-1.4, 0]}
    mapping = match(refs, boxes, 1.5)
    assert mapping == {"a": "y", "b": "x"}
    row = alternatives("a", "x", boxes["x"], refs, boxes, mapping)
    assert row["identity"] == boxes["y"]
    assert row["center"] == refs["b"]
    assert row["joint"] == refs["a"]
    row = alternatives("c", "x", boxes["x"], refs, boxes, mapping)
    assert row["joint"] == row["identity"] == boxes["x"]
    assert row["perfect"] == refs["c"] and row["missing"]


def test_contested_detection_is_not_an_absent_center():
    from experiments.trajectory_endpoints.study import evidence
    from experiments.trajectory_endpoints.review import reason

    refs = {"a": [1, 0], "b": [0, 0]}
    boxes = {"d": [0, 0]}
    assert match(refs, boxes, 2.5) == {"b": "d"}
    reading = evidence(
        dict(visual_identity_scores={"a": 0.9}), None, "a", refs, boxes, "a", 2.5
    )
    assert reading["original"]["strong"] and not reading["isolated"]
    assert (
        reason(dict(identity=dict(residual=14), ends=[dict(reading, missing=True)]))
        == "contested"
    )


def test_review_preserves_unpaired_group_and_excludes_it_from_controls(tmp_path):
    import json
    import gzip
    from experiments.trajectory_endpoints.review import build

    controls = tmp_path / "c"
    controls.mkdir()
    row = dict(
        group=json.dumps(["k", "a", ["id"]]),
        key="k",
        pid="a",
        name="a",
        pts=120,
        probes=[],
        exclude=["no_reference"],
        baseline=dict(residual=20),
    )
    for name, records in (("all", [row]), ("paired", [])):
        with gzip.open(controls / (name + ".jsonl.gz"), "wt") as stream:
            for record in records:
                print(json.dumps(record), file=stream)
    build(controls, tmp_path, tmp_path / "review")
    result = json.loads((tmp_path / "review/audit.json").read_bytes())
    assert result["groups"] == 1 and result["paired_groups"] == 0


def test_fixed_time_interpolation_and_severity():
    assert bridge([(0,)], 900, [[1, 4]]) == [1, 4]
    xy = bridge([(0,), (1000,)], 250, [[0, 0], [8, 8]])
    assert xy == [2, 2]
    assert score(xy, dict(before=[2, 0], ref=[2, 20], after=[2, 21])) == dict(
        error=18, residual=0
    )
    with pytest.raises(ValueError):
        bridge([(0,), (100,)], 120, [[0, 0], [8, 8]])


def test_no_crossing_death_or_long_reference_gap(monkeypatch):
    monkeypatch.setattr(
        "experiments.trajectory_endpoints.study.rib_to_broadcast_plot",
        lambda x, y, *_: [x, y],
    )
    snapshots = [
        dict(actorId="a", type="snapshot", pos=dict(x=t, y=0), t=t)
        for t in (0, 1000, 2000, 4200)
    ]
    rnd = dict(
        events=snapshots + [dict(type="kill", targetId="a", t=1700)],
        playerStates={"a": [dict(t=0, alive=True)]},
        freezetimeEndT=0,
    )
    ref = timeline(dict(map="m", bounds={}), rnd, dict(offset=10, first=0, last=5000))
    assert ref(510) == {"a": [500, 0]}
    assert ref(1510) == ref(3000) == ref(-1) == {}


def test_bilateral_requires_independent_readings_without_cut():
    frames, obs = [], []
    for i in range(5):
        t = i * 200
        frames.append(
            dict(
                video_ms=t,
                view_valid=True,
                round_uid="r",
                players=[dict(player_uid="a", life_state="alive")],
            )
        )
        d = dict(
            detection_id=str(i),
            visual_identity_scores={"a": 0.98},
            center_plot=[50 if i == 2 else 10, 10],
        )
        obs.append(dict(video_ms=t, view_valid=True, detections=[d]))
    raw = dict(
        frames=frames,
        observations=obs,
        roster=[dict(player_uid="a", team_uid="A")],
        coordinate_space="plot_percent",
    )
    assert risk(raw)(400, "a", "2")["bilateral"]
    frames[1]["view_valid"] = False
    result = risk(raw)(400, "a", "2")
    assert result["unilateral"] and not result["bilateral"]
