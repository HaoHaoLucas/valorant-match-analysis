from fixtures import make_round
from lightgbm.sample import sample_times, service_frame
import pandas as pd


def test_round_train_weights_sum_to_one():
    rnd, replay = make_round()
    rows = sample_times(rnd, replay)
    main = [r for r in rows if r["is_main_eval"] and r["sample_kind"] != "event"]
    assert main
    total = sum(r["train_weight"] for r in main)
    assert abs(total - 1.0) < 1e-9
    for row in rows:
        if row["is_main_eval"] and row["sample_kind"] != "event":
            assert abs(row["train_weight"] - 1.0 / len(main)) < 1e-9
        else:
            assert row["train_weight"] == 0.0


def test_service_frame_keeps_terminal_drops_after():
    rnd, replay = make_round(winType="timeExpired", winner="B")
    freeze = float(rnd["freezetimeEndT"])
    rnd["events"].append(
        {
            "type": "snapshot",
            "t": freeze + 150_000,
            "actorId": "0",
            "pos": {"x": 0, "y": 0},
            "viewVector": {"x": 1, "y": 0},
        }
    )
    rows = sample_times(rnd, replay)
    frame = pd.DataFrame(rows)
    frame["y"] = 0
    frame["action_ms"] = frame["t"] - freeze
    served = service_frame(frame)
    assert served["is_main_eval"].all() or served["is_terminal"].any()
    assert not ((served["t"] > freeze + 100_000 + 1) & (~served["is_terminal"])).any()
    # Grid points after the attack clock must not be served unless they are the terminal tick.
    after = frame[frame["t"] > freeze + 100_000 + 1]
    if len(after):
        assert after.index.isin(served.index).sum() == 0
