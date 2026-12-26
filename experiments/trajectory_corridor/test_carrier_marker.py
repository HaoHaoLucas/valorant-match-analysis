"""Pixel, media binding and native timestamp tests for the optional Spike reader."""

import cv2
import numpy as np
import pytest

from . import carrier_marker as reader


def registration():
    return dict(
        rect=[10, 10, 100, 100],
        native_size=[1280, 720],
        homography=[[1, 0, -10], [0, 1, -10], [0, 0, 1]],
    )


def triangle(roi, x, y):
    polygon = np.asarray([[x - 4, y - 3], [x + 4, y - 3], [x, y + 4]], np.int32)
    cv2.polylines(roi, [polygon], True, (12, 230, 245), 2, lineType=cv2.LINE_AA)


def test_unique_triangle_projects_portrait_center_and_rejects_ties():
    roi = np.full((100, 100, 3), 35, np.uint8)
    reg = registration()
    assert reader.marker(roi, reg) is None
    triangle(roi, 37, 50)
    assert reader.marker(roi, reg) == pytest.approx([42, 46], abs=1)
    triangle(roi, 70, 50)
    assert reader.marker(roi, reg) is None


def test_reject_bright_yellow_disk_bar_and_blank():
    roi = np.full((100, 100, 3), 45, np.uint8)
    cv2.circle(roi, (25, 40), 4, (0, 200, 230), -1)
    cv2.rectangle(roi, (58, 50), (80, 53), (0, 200, 230), -1)
    assert reader.marker(roi, registration()) is None


def test_capture_binds_native_decoded_time_and_video(tmp_path):
    av = pytest.importorskip("av")
    video = tmp_path / "blank.mkv"
    with av.open(str(video), "w") as output:
        stream = output.add_stream("ffv1", rate=25)
        stream.width, stream.height = 1280, 720
        stream.pix_fmt = "yuv420p"
        for i in range(4):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((720, 1280, 3), np.uint8), format="bgr24"
            )
            frame.pts = i
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    media = reader.digest(video)
    raw = dict(
        provenance=dict(media_sha256=media, matched_replay_positions_used=False),
        frames=[dict(round_uid="r")],
        asset_id=media[:24],
        observations=[dict(video_ms=i * 40, view_valid=True) for i in range(4)],
    )
    source = dict(
        registration=registration(), media_sha256=media, hud_card_profile="name_over_hp"
    )
    proof = reader.capture(video, raw, source)
    assert proof.media_sha256 == media and proof.round_uid == "r"
    assert proof.readings == ((0, None, None), (120, None, None))
    with pytest.raises(ValueError, match="layout"):
        reader.capture(video, raw, dict(source, hud_card_profile="other"))
    with pytest.raises(ValueError, match="source"):
        reader.capture(video, raw, dict(source, media_sha256="wrong"))
    raw["observations"][-1]["video_ms"] = 119
    with pytest.raises(ValueError, match="native"):
        reader.capture(video, raw, source)
    raw["observations"][-1]["video_ms"] = 160
    with pytest.raises(ValueError, match="Incomplete"):
        reader.capture(video, raw, source)
