import copy

import pytest

from src.vod_enrichment.trajectory_reconstruction_validity import build_native_frame_validity


def at(t, **kw):
    return {'round_uid': 'r', 'video_ms': t, **kw}


def span(**kw):
    return {'round_uid': 'r', 'start_ms': 0, 'end_ms': 1000, 'verified': True,
            'layout_valid': True, 'registration_valid': True, 'evidence_id': 'reviewed-span', **kw}


def test_missing_5fps_observation_is_unknown_never_false_or_held():
    states = [at(0, view_valid=True), at(200, view_valid=True)]
    before = copy.deepcopy(states)
    result = build_native_frame_validity([at(t) for t in [0, 16.683, 200, 9000]], states=states)
    assert [r['view_valid'] for r in result] == [True, None, True, None]
    assert all(r['validity']['observation_available'] is False for r in result)
    assert states == before


def test_verified_span_requires_native_scan_and_never_crosses_cut():
    scan = [at(t, cut=t == 50, evidence_id=f'scan:{t}') for t in [10, 50, 60, 100]]
    result = build_native_frame_validity([at(t) for t in [10, 20, 50, 60, 100]],
        verified_spans=[span(), span(start_ms=100)], native_scan=scan)
    assert [r['view_valid'] for r in result] == [True, None, False, None, True]


def test_invalid_evidence_stops_span_even_between_requested_pts():
    result = build_native_frame_validity([at(60)], observations=[at(50, view_valid=False)],
        native_scan=[at(60, cut=False)], verified_spans=[span()])
    assert result[0]['view_valid'] is None


def test_round_and_half_open_end_boundaries_are_preserved():
    timeline = [at(999), at(1000), {'round_uid': 'next', 'video_ms': 1100}]
    scans = [{**t, 'cut': False} for t in timeline]
    result = build_native_frame_validity(timeline, verified_spans=[span()], native_scan=scans)
    assert [r['view_valid'] for r in result] == [True, None, None]


def test_exact_observation_does_not_override_invalid_scan():
    result = build_native_frame_validity([at(0)], observations=[at(0, view_valid=True, detections=[])],
        native_scan=[at(0, layout_valid=False, cut=False)])
    assert result[0]['view_valid'] is False
    assert result[0]['validity']['observation_available'] is True


def test_scan_without_registration_never_certifies_view():
    result = build_native_frame_validity([at(0)], native_scan=[at(0, cut=False, layout_valid=True)])
    assert result[0]['view_valid'] is None


@pytest.mark.parametrize('bad', [span(verified=False), span(evidence_id=''), span(start_ms=1000)])
def test_unverified_or_bad_spans_rejected(bad):
    with pytest.raises(ValueError):
        build_native_frame_validity([at(0)], verified_spans=[bad])


def test_duplicate_pts_rejected():
    with pytest.raises(ValueError, match='Duplicate'):
        build_native_frame_validity([at(0), at(0)])


def test_short_invalid_interval_between_5fps_states_blocks_native_span():
    timeline = [at(t) for t in [10, 49, 50, 51, 52, 80]]
    rows = build_native_frame_validity(timeline, verified_spans=[span(), span(start_ms=80)],
        native_scan=[{**t, 'cut': False} for t in timeline],
        invalid_spans=[{'round_uid': 'r', 'start_video_ms': 49, 'end_video_ms': 52, 'evidence_id': 'manual-cut'}])
    assert [r['view_valid'] for r in rows] == [True, False, False, False, None, True]


def test_cheap_scan_keeps_native_pts_and_does_not_certify_layout(monkeypatch):
    from fractions import Fraction
    from types import SimpleNamespace
    import av
    import numpy as np
    from src.vod_enrichment.trajectory_reconstruction_validity import scan_native_validity

    class Frame:
        def __init__(self, pts, shade):
            self.pts, self.shade = pts, shade

        def to_ndarray(self, format):
            return np.full((8, 8), self.shade, dtype=np.uint8)

    class Container:
        streams = SimpleNamespace(video=[SimpleNamespace(time_base=Fraction(1, 1000))])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def seek(self, *args, **kw):
            pass

        def decode(self, stream):
            return iter([Frame(0, 20), Frame(17, 20), Frame(34, 250), Frame(51, 0), Frame(68, 20)])

    monkeypatch.setattr(av, 'open', lambda _: Container())
    rows = scan_native_validity('fake', round_uid='r', start_ms=0, end_ms=68, roi_px=[0, 0, 8, 8])
    assert [r['video_ms'] for r in rows] == [0, 17, 34, 51]
    assert [r['cut'] for r in rows] == [None, False, True, True]
    assert [r['layout_valid'] for r in rows] == [None, None, None, False]
    assert all(r['registration_valid'] is None for r in rows)

    invalid = scan_native_validity('fake', round_uid='r', start_ms=0, end_ms=17, roi_px=[7, 7, 8, 8])
    assert invalid[0]['layout_valid'] is False
    assert invalid[0]['diagnostics']['roi_fits'] is False

    from src.vod_enrichment import smoke_layout
    calls = []

    def checked(image, reference):
        calls.append(reference)
        return {'coordinate_transform_valid': True, 'version': 'test-layout'}

    monkeypatch.setattr(smoke_layout, 'check', checked)
    checked_rows = scan_native_validity('fake', round_uid='r', start_ms=0, end_ms=34,
                                       roi_px=[0, 0, 8, 8], layout_reference={'sha_bound': True})
    assert len(calls) == 2
    assert all(r['layout_valid'] is True and r['registration_valid'] is True for r in checked_rows)
    assert all(r['diagnostics']['registration_human_confirmed'] is False for r in checked_rows)
    layered = build_native_frame_validity([at(t) for t in [0, 17]], native_scan=checked_rows)
    assert all(r['view_valid'] is True for r in layered)
