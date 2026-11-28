from src.vod_enrichment import trajectory_replay_intervals as replay


def test_replay_requires_a_gameplay_title_and_does_not_bridge_a_live_return():
    cue = replay.Cue
    observed = [
        cue(0, bumper=True),
        cue(100, bumper=True),
        cue(200, registered=True),
        cue(300, registered=True),
        cue(400, registered=True),
        cue(500, registered=True),
        cue(600, registered=True),
        cue(700, registered=True),
        cue(800, registered=True),
        cue(900, title=True),
        cue(1000, title=True),
        cue(1100),
    ]
    assert replay.bracket(observed) == [(900, 1000, None)]
    assert replay.bracket(observed[:4]) == []


def test_replay_brackets_short_title_obstruction_and_handles_unconfirmed_tail():
    cue = replay.Cue
    observed = [
        cue(0, bumper=True),
        cue(100),
        cue(200, title=True),
        cue(300, registered=True),
        cue(400, title=True),
        cue(500, bumper=True),
        cue(600),
    ]
    assert replay.bracket(observed) == [(0, 500, None)]
    assert replay.bracket([cue(0, bumper=True), cue(500, title=True)]) == []
    missing = [cue(t) for t in range(100, 3000, 100)]
    assert replay.bracket([cue(0, bumper=True), *missing, cue(3000, title=True)]) == []


def test_registered_replay_opening_can_wait_for_its_wordmark():
    cue = replay.Cue
    observed = [
        cue(0, bumper=True),
        cue(100, registered=True),
        cue(200, registered=True),
        cue(300, registered=True),
        cue(400, title=True),
        cue(500, title=True),
    ]
    assert replay.bracket(observed) == [(0, 500, None)]


def test_opening_ribbon_keeps_a_registered_intro_pending_until_the_wordmark():
    cue = replay.Cue
    observed = [
        cue(0, bumper=True),
        *(cue(t, registered=True, opening_ribbon=True) for t in range(100, 800, 100)),
        cue(800, registered=True),
        cue(900, title=True),
        cue(1000, title=True),
    ]
    assert replay.bracket(observed) == [(0, 1000, None)]
    assert replay.bracket(observed[:-2]) == []


def test_scan_refines_first_native_live_frame_and_can_confirm_past_window(monkeypatch):
    class Title:
        cache = {}

        def visible(self, image):
            return image == "title"

        def teal_panel(self, image):
            return image == "plain"

        def _read(self, image):
            raise AssertionError("Mocked bumper recognition should not call OCR")

    def video(path, start, end, fps, *, decode_threads):
        if fps is None:
            source = [(500, "bumper"), (515, "bumper"), (532, "live"), (549, "live")]
        else:
            source = [(100, "bumper"), (200, "plain"), (300, "plain"),
                      (400, "title"), (450, "title"),
                      (500, "bumper"), (600, "live"), (700, "live")]
        return ((t, frame) for t, frame in source if start - .001 <= t < end)

    monkeypatch.setattr(replay, "frames", video)
    monkeypatch.setattr(replay, "_bumper_visible", lambda frame, read: frame == "bumper")
    monkeypatch.setattr(replay, "_orange_opening_ribbon", lambda frame: False)
    assert replay.scan("video", 200, 250, Title(),
                       lambda frame: frame in ("bumper", "plain", "live")) == [(100, 532)]
