import pytest
from src.vod_enrichment.trajectory_adaptive_vision import sampled_pts, resume_valid, digest, atomic_write
from src.vod_enrichment.trajectory_point_tracking import file_sha256


def test_sampling_forbids_synthetic_or_duplicate_pts():
    window={'native_pts':[0.0,33.366667,66.733334], 'detection_native_pts':[0.0,66.733334]}
    assert sampled_pts(window)==[0.0,66.733334]
    for selected in ([0.0,66.7], [0.0,0.0], [66.733334,0.0], []):
        with pytest.raises(ValueError):
            sampled_pts(dict(window,detection_native_pts=selected))


def test_resume_requires_identical_input_and_untampered_output(tmp_path):
    path=tmp_path/'rows.json'; receipt=tmp_path/'receipt.json'
    assert not resume_valid(path,receipt,'input-a')
    atomic_write(path,[{'video_ms':33.366667}])
    atomic_write(receipt,dict(input_signature='input-a',output_sha256=file_sha256(path)))
    assert resume_valid(path,receipt,'input-a')
    with pytest.raises(ValueError,match='inputs changed'):
        resume_valid(path,receipt,'input-b')
    atomic_write(path,[])
    with pytest.raises(ValueError,match='output changed'):
        resume_valid(path,receipt,'input-a')


def test_signature_changes_for_policy_or_schedule_changes():
    assert digest({'a':1,'b':2})==digest({'b':2,'a':1})
    assert digest({'policy':'old','pts':[1]})!=digest({'policy':'new','pts':[1]})
