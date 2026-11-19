import numpy as np
import pytest
from src.vod_enrichment import trajectory_route_clock_prefix as prefix


def token(seconds, number=None, **kwargs):
    return dict(
        dict(seconds=seconds, round_ocr=number, x=0.50, y=0.03, height=0.015), **kwargs
    )


def test_number_can_fade_in_after_the_clock():
    anchor = (1000.0, 4, 98)
    rows = [
        (600.0, token(0)),
        (700.0, token(99)),
        (800.0, token(98)),
        (900.0, token(98)),
        (1000.0, token(98, 4)),
    ]
    result = prefix.coherent_prefix(rows, anchor)
    assert [r["video_ms"] for r in result] == [700, 800, 900]
    assert all(r["round_ocr"] is None for r in result)


@pytest.mark.parametrize(
    "barrier",
    [
        None,
        token(99, 3),
        token(96),
        token(101),
        token(99, x=0.52),
        token(99, height=0.032),
    ],
)
def test_round_phase_geometry_and_unreadable_samples_bound_the_suffix(barrier):
    rows = [
        (700.0, token(99)),
        (800.0, barrier),
        (900.0, token(98)),
        (1000.0, token(98, 4)),
    ]
    assert prefix.coherent_prefix(rows, (1000, 4, 98)) == []


def test_extra_timer_or_ambiguous_round_labels_cannot_certify_prefix():
    frame = np.zeros((360, 640, 3), np.uint8)
    box = [[20, 1], [60, 1], [60, 14], [20, 14]]

    def parse(*readings):
        return prefix.read_face(
            lambda _: ([(box, t, 0.99) for t in readings], None), frame
        )

    assert parse("ROUND 2", "1:40")["seconds"] == 100
    assert parse("1:40")["round_ocr"] is None
    assert parse("00:00", "MATCH STARTS") is None
    assert parse("1:40", "0:06") is None
    assert parse("ROUND 1", "ROUND 2", "1:40") is None
    assert parse("ROUND ?", "1:40") is None
