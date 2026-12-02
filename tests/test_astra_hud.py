import json

import numpy as np

from src.vod_enrichment import astra_hud as hud


def test_video_entry_point_emits_one_edge_and_preserves_unknown(tmp_path, monkeypatch):
    video = tmp_path / 'broadcast.mp4'
    video.touch()
    out = tmp_path / 'evidence'
    frame = np.zeros((1080, 1920, 3), np.uint8)
    card = frame[:90, :320]
    # Change the left-side row index to ensure it is not tied to a sample player.
    class Reader:
        def __init__(self, *args):
            pass

        def read(self, image):
            return {'slots': [{'agent': {'value': 'astra'}, 'screen_slot': 2,
                               'screen_side': 'left', 'card_rect_px': [0, 0, 320, 90],
                               'card_status': 'active_bar_candidate' if image[0, 0, 0] else 'unreadable_or_inactive'}]}

    def samples(*args, **kwargs):
        sequence = [(240, 180, True)]*2 + [(160, 180, True)]*4
        # Whole-card dimming and bright -> missing -> dim must abstain.
        sequence += [(240, 200, True)]*2 + [(160, 120, True)]*2
        sequence += [(240, 136, True)]*2 + [(180, 102, True)]*2
        sequence += [(240, 180, True)]*2 + [(0, 0, False)] + [(160, 180, True)]*3
        for i, (peak, control, active) in enumerate(sequence):
            card[0, 0] = active
            for x, v in ((79, control), (121, control), (163, peak)):
                card[52:66, x-6:x+7] = v
            yield i*500., frame

    monkeypatch.setattr(hud, 'HudReader', Reader)
    monkeypatch.setattr(hud.media, 'frames', samples)
    monkeypatch.setattr(hud.media, 'probe', lambda _: dict(width=1920, height=1080, duration_ms=10000))
    hud.run(video, None, out, 0, 10)
    event, = json.loads((out/'candidates.json').read_text())['events']
    assert (event['screen_slot'], event['video_interval_ms'], event['cast_count']) == (2, [500, 1000], None)
    assert all((out / f['card_path']).is_file() for f in event['evidence_frames'])
