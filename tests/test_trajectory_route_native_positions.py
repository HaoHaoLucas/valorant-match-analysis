from copy import deepcopy

import numpy as np

from src.vod_enrichment import trajectory_route_native_fusion as fusion
from src.vod_enrichment import trajectory_route_native_motion as motion
from src.vod_enrichment.trajectory_route_native_observations import Gallery, Sample


def test_gallery_requires_two_remote_witnesses_and_rejects_a_competing_center():
    f = np.array([1.0, 0.0])
    g = np.array([0.0, 1.0])
    gallery = Gallery(
        {
            u: [Sample(t, u + str(t), (4, 4), v) for t in (0, 600, 1200)]
            for u, v in (("a", f), ("b", g))
        }
    )
    first = Sample(2300, "current", (4, 4), f)
    match = gallery.classify([first], 2300)["a"]
    assert match["detection_id"] == "current" and len(set(match["witness_ids"])) == 2
    assert not gallery.classify([first], 600)
    assert not gallery.classify([first, Sample(2300, "twin", (8, 4), f)], 2300)


def test_two_native_templates_localize_translation_and_reject_repeated_portraits():
    rng = np.random.default_rng(17)
    ref = rng.integers(0, 256, (9, 9, 3), dtype=np.uint8)
    frame = np.zeros((41, 41, 3), dtype=np.uint8)
    frame[16:25, 18:27] = ref
    xy, score = motion._peak(frame, (20, 20), (ref, ref), 7)
    assert np.linalg.norm(np.array(xy) - [22, 20]) < 0.2 and score > 0.99
    frame[16:25, 9:18] = ref
    assert motion._peak(frame, (18, 20), (ref, ref), 9) is None


def routes():
    states = [
        dict(
            player_uid="u",
            life_state="alive",
            life_segment_id="life",
            identity_status="assigned",
            position=[20.0, 20.0],
            position_source="observed" if i in (0, 6) else "interpolated",
            observation_ids=[str(i)] if i in (0, 6) else [],
        )
        for i in range(7)
    ]
    return dict(
        roster=[dict(player_uid="u")],
        frames=[
            dict(round_uid="r", video_ms=100 * i, view_valid=True, players=[state])
            for i, state in enumerate(states)
        ],
    )


def at(doc, i):
    return doc["frames"][i]["players"][0]


def observation():
    return dict(
        video_ms=300,
        player_uid="u",
        position=[20.6, 20.2],
        center_px=[20.6, 20.2],
        detection_id="center",
        similarity=0.99,
        witness_ids=["seed1", "seed2"],
    )


def test_fusion_preserves_observed_roots_binds_measured_center_and_labels_its_bridge():
    doc = routes()
    before = deepcopy(doc)
    counts = fusion.apply(doc, {(300, "u"): observation()}, {})
    assert (at(doc, 0), at(doc, 6)) == (at(before, 0), at(before, 6))
    assert at(doc, 3)["position"] == observation()["position"]
    assert at(doc, 3)["observation_ids"] == ["center"]
    assert at(doc, 3)["support"][0]["observation_ids"] == ["seed1", "seed2"]
    assert counts["native_portrait_detection"] == 1
    assert at(doc, 2)["position_source"] == "interpolated"


def test_missing_cells_require_reachable_neighbors_in_the_same_life():
    doc = routes()
    at(doc, 3).update(position=None, position_source=None)
    for mutate in ("dead", "cut", "shared", "unreachable", None):
        case = deepcopy(doc)
        if mutate == "dead":
            at(case, 3)["life_state"] = "dead"
        if mutate == "cut":
            at(case, 4)["break_before"] = True
        if mutate == "shared":
            at(case, 3)["group_id"] = "shared"
        if mutate == "unreachable":
            at(case, 4)["position"] = [50.0, 50.0]
        fusion.apply(case, {(300, "u"): observation()}, {})
        assert (at(case, 3)["position"] is not None) == (mutate is None)


def test_two_identities_cannot_claim_the_same_native_center():
    doc = routes()
    doc["frames"][3]["players"].append(
        dict(at(doc, 3), player_uid="v", position_source="tracked")
    )
    source = dict(
        avatar_diameter_px=18,
        registration=dict(
            rect=[0, 0, 100, 100], homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        ),
    )
    assert not motion.distinct_centers(doc, source, {(300, "u"): observation()})


def test_input_slot_order_does_not_transfer_a_measurement_to_another_uid():
    doc = routes()
    doc["roster"].append(dict(player_uid="v"))
    for i, frame in enumerate(doc["frames"]):
        frame["players"].append(dict(at(doc, i), player_uid="v", position=[60.0, 60.0]))
        if i % 2:
            frame["players"].reverse()
    fusion.apply(doc, {(300, "u"): observation()}, {})
    by_uid = {p["player_uid"]: p for p in doc["frames"][3]["players"]}
    assert by_uid["u"]["position"] == observation()["position"]
    assert by_uid["v"]["position"] == [60.0, 60.0]
