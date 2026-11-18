import math
from types import SimpleNamespace

from src.vod_enrichment import trajectory_route_camera_benchmark as benchmark
from src.vod_enrichment import trajectory_route_camera_gap as gap


def test_camera_motion_needs_consistent_samples_on_the_observed_side():
    a = dict(video_ms=1000, position=[11, 30])
    votes = [(800, [10, 30]), (900, [10.5, 30]), (1000, [11, 30]), (1100, [75, 11])]
    fit = gap._edge_motion(votes, a, True, None)
    assert fit and fit["support_ms"] == [1000, 900, 800]
    at, r = gap._estimate(1000, a, None, None, fit)
    assert at == a["position"] and r == 2
    p, r = gap._estimate(1950, a, None, None, fit)
    assert 11 < p[0] < 15.75 and math.isclose(p[1], 30)
    assert r >= 2 + 950 * gap.SPEED + math.dist(p, a["position"]) - 1.0e-10
    assert gap._edge_motion(votes + [(900, [30, 30])], a, True, None) is None
    assert gap._edge_motion([(900, [10, 30])] * 20, a, True, None) is None
    wall = SimpleNamespace(distance_at=lambda xy: 1.5 if xy[0] > 12 else 0)
    assert gap._edge_motion(votes, a, True, wall) is None
    b = dict(video_ms=800, position=[10, 30])
    fit = gap._edge_motion(votes[:3], b, False, None)
    assert gap._estimate(250, None, b, None, fit)[0][0] < 10
    assert gap._estimate(850, None, b, None, fit) is None


def test_benchmark_never_reads_target_or_opposite_side_for_past_only():
    def bundle(outlier):
        frames = []
        for t in (0, 125, 250, 400, 1000, 1600, 1750, 1875, 2000):
            frames.append(
                dict(
                    round_uid="r",
                    view_valid=True,
                    video_ms=t,
                    players=[
                        dict(
                            player_uid="u",
                            life_state="alive",
                            identity_status="assigned",
                            position_source="observed",
                            position=[20 + t * 0.004 if t < 1000 else outlier, 20],
                            observation_ids=["native"],
                        )
                    ],
                )
            )
        return dict(frames=frames)

    refs = [
        dict(
            round_uid="r",
            video_ms=1000,
            player_uid="u",
            visible=True,
            position_evaluable=True,
            position=[24, 20],
        )
    ]
    a = benchmark.evaluate(bundle(50), refs, [500], None)
    b = benchmark.evaluate(bundle(90), refs, [500], None)
    assert a["summary"]["500"]["requested"] == 2
    past = next(r for r in a["cases"] if r["side"] == "past")
    assert past == next(r for r in b["cases"] if r["side"] == "past")
    assert past["estimate"] < past["hold"] and max(past["motion"]["support_ms"]) < 500
