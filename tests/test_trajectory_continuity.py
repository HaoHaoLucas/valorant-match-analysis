"""Cross-frame metrics require independent, adjacent, named reviews."""
import pytest

from src.vod_enrichment.trajectory_continuity import identity_continuity, input_quality


def frame(t, life='alive', segment=None, **flags):
    return dict(video_ms=t, view_valid=True, validity=flags,
                players=[dict(player_uid='a', life_state=life, life_segment_id=segment)])


def review(t, assigned, exit_at=False):
    status = 'missing' if assigned is None else 'correct' if assigned == 'a' else 'wrong'
    sample = dict(video_ms=t, uid='a', assigned_uid=assigned, status=status, after_occlusion=exit_at)
    return dict(video_ms=t, named_reviews=[sample])


def test_reviewed_switches_and_censored_recovery():
    rows = [review(i*100, uid, i in (3, 6)) for i, uid in enumerate(['a', 'b', 'b', None, 'a', 'a', None])]
    report = identity_continuity(rows[::-1], [frame(r['video_ms']) for r in rows])
    assert report['switches'] == report['fragments'] == 1
    assert report['assigned_transitions'] == 3
    assert report['longest_wrong_ms'] == report['longest_correct_ms'] == 100
    assert report['recovery_ms'] == [300]
    assert report['post_occlusion_ms'] == [100]
    assert report['unresolved_losses'] == report['unresolved_occlusions'] == 1


@pytest.mark.parametrize('boundary', [frame(50, cut=True), frame(50, broadcast_replay=True),
                                      frame(50, 'dead'), frame(50, segment='revived')])
def test_native_boundary_between_reviews_breaks_continuity(boundary):
    result = identity_continuity([review(0, 'a'), review(100, 'b')],
                                 [frame(0, segment='old'), boundary, frame(100)])
    assert result['assigned_transitions'] == result['switches'] == 0


def test_dead_review_does_not_start_a_new_sequence_or_occlusion():
    rows = [review(0, 'a'), review(50, None, exit_at=True), review(100, 'b')]
    report = identity_continuity(rows, [frame(0), frame(50, 'dead'), frame(100)])
    assert report['excluded_nonlive'] == 1
    assert report['samples'] == len(report['sequences']) == 2
    assert report['switches'] == report['unresolved_occlusions'] == 0
    assert rows[1]['named_reviews'][0]['after_occlusion']


def test_no_interpolation_through_unreviewed_or_unreadable_spans():
    rows = [review(0, 'a'), dict(video_ms=50, named_reviews=[]), review(100, 'b'), review(500, 'a')]
    report = identity_continuity(rows, [frame(r['video_ms']) for r in rows])
    assert len(report['sequences']) == 3
    assert report['switches'] == report['fragments'] == 0
    assert identity_continuity([], [frame(0)])['longest_wrong_ms'] is None


def test_invalid_registration_bad_hud_and_empty_detection_run():
    raw = dict(frames=[frame(i*50, 'unknown', registration_valid=i != 3) for i in range(6)],
               observations=[dict(video_ms=i*50, view_valid=True, detections=[{}] if i == 5 else [])
                             for i in range(6)])
    quality = input_quality(raw)
    assert quality['registration_frames'] == {'valid': 5, 'invalid': 1}
    assert quality['life_counts'] == {'unknown': 5}
    assert quality['valid_detection_samples'] == 5
    assert quality['empty_detection_samples'] == 4
    assert quality['empty_runs'][0] == dict(start_ms=0, end_ms=100, span_ms=100, count=3)
    assert quality['warnings'] == ['no_confirmed_alive', 'consecutive_empty_detections']
    raw['frames'] = [frame(0, registration_valid=False)]
    assert input_quality(raw)['warnings'] == ['no_valid_view', 'registration_failed', 'no_valid_detection_samples']
