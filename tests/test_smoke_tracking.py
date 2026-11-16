import copy

import cv2
import numpy as np

from src.vod_enrichment.smoke_centers import detect
from src.vod_enrichment.smoke_tracking import BodyTracker, retain_aliases
from src.vod_enrichment.omen_positions import appearance_from_transition
from src.vod_enrichment.alignment import Segment


def disc():
    roi = np.full((100, 100, 3), 120, np.uint8)
    cv2.circle(roi, (50, 50), 13, (75, 75, 75), -1)
    return cv2.GaussianBlur(roi, (3, 3), .7)


def test_hough_dropout_requires_positive_current_pixels():
    roi = disc()
    tracker = BodyTracker()
    first = tracker.update(roi, 0, True, detect(roi), [])
    recovered = tracker.update(roi, 200, True, [], [])
    assert len(first) == len(recovered) == 1
    assert recovered[0]['proposal_basis'] == 'previous_body_pixels'
    assert (recovered[0]['x'], recovered[0]['y']) == (first[0]['x'], first[0]['y'])
    # A disappearance is not silently extended to an expected expiry time.
    assert not tracker.update(np.full_like(roi, 120), 400, True, [], [])
    # Identity proposals survive a short occlusion, but recovery still needs pixels.
    assert tracker.update(roi, 600, True, [], [])


def test_recovery_expires_after_two_seconds_without_pixels():
    roi = disc(); tracker = BodyTracker()
    tracker.update(roi, 0, True, detect(roi), [])
    for pts in range(200, 2201, 200):
        assert not tracker.update(np.full_like(roi, 120), pts, True, [], [])
    assert not tracker.update(roi, 2400, True, [], [])


def test_temporal_pixels_do_not_resurrect_disappeared_smoke():
    from src.vod_enrichment.smoke_centers import temporal_measure
    roi = disc()
    assert temporal_measure([roi, roi, roi], {'x': 50, 'y': 50})
    assert not temporal_measure([roi, roi, np.full_like(roi, 120)], {'x': 50, 'y': 50})
    assert not temporal_measure([roi, roi, roi], {'x': 50, 'y': 50}, np.ones((100, 100), dtype=bool))


def test_portrait_occlusion_recovers_without_inventing_hidden_frames():
    roi = disc(); tracker = BodyTracker()
    tracker.update(roi, 0, True, detect(roi), [])
    covered = cv2.circle(roi.copy(), (50, 50), 9, (30, 220, 80), -1)
    for pts in (200, 400, 600, 800):
        assert not tracker.update(covered, pts, True, [], [])
    recovered = tracker.update(roi, 1000, True, [], [])
    assert len(recovered) == 1 and abs(recovered[0]['x']-50) < 2


def test_moving_portrait_can_supply_joint_arcs_without_full_single_frame():
    from src.vod_enrichment.smoke_centers import measure, temporal_measure
    images = [cv2.circle(disc(), (x, 50), 6, (30, 220, 80), -1) for x in (44, 56, 44, 56, 44, 56)]
    assert all(not measure(im, [(50, 50, r) for r in range(9, 18)]) for im in images)
    assert temporal_measure(images, {'x': 50, 'y': 50})


def test_unreadable_frame_gap_and_colored_portrait_break_track():
    roi = disc()
    for pts, live, frame in [(200, False, roi), (400, True, roi),
                              (200, True, cv2.circle(roi.copy(), (50, 50), 9, (30, 220, 80), -1))]:
        tracker = BodyTracker()
        tracker.update(roi, 0, True, detect(roi), [])
        assert not tracker.update(frame, pts, live, [], [])


def test_marker_transition_recovers_early_body_but_new_cast_splits_it():
    roi = disc()
    marker = {'x': 50, 'y': 50, 'colour': 'teal'}
    tracker = BodyTracker()
    assert not tracker.update(roi, 0, True, detect(roi), [marker])
    body = tracker.update(roi, 200, True, [], [])
    assert len(body) == 1
    assert body[0]['marker_transition']['last_marker_video_ms'] == 0
    # A new ring at the same position interrupts the existing gray body.
    assert not tracker.update(roi, 400, True, detect(roi), [marker])
    later = tracker.update(roi, 600, True, [], [])
    assert later[0]['marker_transition']['last_marker_video_ms'] == 400


def test_static_map_edges_cannot_resurrect_a_body():
    roi = disc()
    tracker = BodyTracker()
    tracker.update(roi, 0, True, detect(roi), [])
    assert not tracker.update(roi, 200, True, [], [], np.ones((100, 100), dtype=bool))


def position(identifier, start, end, point=(20, 30)):
    return {'id': identifier, 'position_basis': 'smoke_body', 'alignment_version': 'v',
            'samples': [{'video_ms': t, 'point': point} for t in (start, end)]}


def test_aliases_preserve_verified_fragments_without_merging_later_casts():
    rows = [position('continuous', 100, 1000), position('new-cast', 2000, 3000)]
    old = [position('part1', 200, 400), position('part2', 600, 900), position('later', 2100, 2400)]
    retain_aliases(rows, old)
    assert rows[0]['legacy_ids'] == ['part1', 'part2']
    assert rows[1]['legacy_ids'] == ['later']
    ambiguous = [position('one', 0, 1000), position('two', 0, 1000)]
    assert all(not r.get('legacy_ids') for r in retain_aliases(ambiguous, old))
    shifted = copy.deepcopy(rows)
    shifted[0]['alignment_version'] = 'changed'
    shifted[0]['legacy_ids'] = []
    assert retain_aliases(shifted, old)[0]['legacy_ids'] == []


def test_appearance_native_refinement_keeps_alignment_and_clock_rate_error():
    transition={'last_marker_video_ms':1200,'first_body_video_ms':1400}
    native=[{'video_ms':t,'live':True,'marker_present':t<=1280,
             'centers':[[50,50]] if t>=1300 else []} for t in range(1200,1401,20)]
    seg=Segment(1000,3000,0,1000,1500)
    result=appearance_from_transition(transition,native,seg,'source',[0,0,100,100],20)
    assert result['video_window_ms']=={'earliest_ms':1280,'latest_ms':1300}
    assert result['action_window_ms']=={'earliest_ms':-1370,'latest_ms':1660}
    assert 'active_intervals' not in result and 'activation_end' not in result
    native[3]['live']=False
    assert appearance_from_transition(transition,native,seg,'source',[0,0,100,100],20) is None
