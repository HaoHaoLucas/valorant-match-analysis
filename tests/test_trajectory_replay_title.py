import cv2
import numpy as np
import pytest

from src.vod_enrichment.trajectory_replay_title import ReplayTitle


@pytest.mark.parametrize("rect,color", [
    ((.437, .010, .563, .066), (250, 250, 250)),
    ((.815, .90, .98, .98), (38, 185, 229)),
])
def test_replay_word_must_be_read_and_expires_on_live_cut(monkeypatch, rect, color):
    detector = ReplayTitle()
    seen = []
    canvas = np.zeros((1080, 1920, 3), np.uint8)
    left, top, right, bottom = [round(k*n) for k, n in zip(rect, (1920, 1080, 1920, 1080))]
    roi = canvas[top:bottom, left:right]
    title = np.zeros((42, 160, 3), np.uint8)
    cv2.putText(title, "REPLAY", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    roi[:] = cv2.resize(title, (roi.shape[1], roi.shape[0]))
    monkeypatch.setattr(detector, "_read", lambda crop: seen.append(True) or True)
    assert detector.visible(canvas) and detector.visible(canvas)
    assert seen == [True]
    assert not detector.visible(np.zeros_like(canvas))
    monkeypatch.setattr(detector, "_read", lambda crop: False)
    assert not detector.visible(canvas)


def test_stable_right_panel_can_require_ocr_without_separate_glyphs(monkeypatch):
    detector = ReplayTitle()
    canvas = np.zeros((1080, 1920, 3), np.uint8)
    bounds = [round(k * n) for k, n in zip((.815, .90, .98, .98), (1920, 1080, 1920, 1080))]
    left, top, right, bottom = bounds
    roi = canvas[top:bottom, left:right]
    panel = np.zeros((42, 160, 3), np.uint8)
    panel[27:] = (30, 95, 208)
    panel[12:28, 20:142] = (35, 181, 234)
    roi[:] = cv2.resize(panel, (roi.shape[1], roi.shape[0]))
    seen = []
    monkeypatch.setattr(detector, "_read", lambda crop: seen.append(crop.shape) or False)
    assert not detector.visible(canvas)
    assert seen == [(42, 160, 3)]
    detector.cache.clear()
    monkeypatch.setattr(detector, "_read", lambda crop: True)
    assert detector.visible(canvas)
