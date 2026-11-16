"""Inner early-stop protocol: last 20% of outer-train dates; outer val once."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lightgbm.splits import calendar_day
from nn.train import GpuRequiredError, cuda_available, plan_fold, run_inner_early_stop, train_sequence


def _dated_rows(n_days: int = 20) -> pd.DataFrame:
    rows = []
    for i in range(n_days):
        day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
        rows.append(
            {
                "series_id": i + 1,
                "start_date": str(day.date()),
                "tier": "VCT",
                "validation_fold": 1 if i >= 16 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def test_plan_fold_tail_is_last_20_percent_and_misses_val():
    frame = _dated_rows(20)
    train_rows = np.arange(16)
    val_rows = np.arange(16, 20)
    plan = plan_fold(frame, train_rows, val_rows)
    assert plan.use_early_stop
    tr_days = set(calendar_day(frame.iloc[train_rows]["start_date"]))
    va_days = set(calendar_day(frame.iloc[val_rows]["start_date"]))
    tail_days = set(calendar_day(frame.iloc[plan.tail_rows]["start_date"]))
    prefix_days = set(calendar_day(frame.iloc[plan.prefix_rows]["start_date"]))
    assert tail_days.isdisjoint(va_days)
    assert tail_days <= tr_days
    assert prefix_days.isdisjoint(tail_days)
    assert len(tail_days) == max(1, int(len(tr_days) * 0.20))
    assert plan.peeked_outer_val is False


def test_run_inner_early_stop_predicts_val_once():
    frame = _dated_rows(20)
    train_rows = np.arange(16)
    val_rows = np.arange(16, 20)
    plan = plan_fold(frame, train_rows, val_rows)
    calls = {"fit": 0, "refit": 0, "predict": 0, "saw_val_in_fit": False}

    def fit_prefix_tail(prefix, tail):
        calls["fit"] += 1
        val_set = set(val_rows.tolist())
        if val_set & set(np.asarray(prefix).tolist()):
            calls["saw_val_in_fit"] = True
        if tail is not None and val_set & set(np.asarray(tail).tolist()):
            calls["saw_val_in_fit"] = True
        return {"best": 3, "prefix": np.asarray(prefix), "tail": np.asarray(tail)}

    def refit(state, all_train):
        calls["refit"] += 1
        assert set(np.asarray(all_train).tolist()).isdisjoint(set(val_rows.tolist()))
        state = dict(state)
        state["refit_on"] = np.asarray(all_train)
        return state

    def predict(state, rows):
        calls["predict"] += 1
        assert np.array_equal(np.asarray(rows), val_rows)
        return np.full(len(rows), 0.4)

    _state, pred = run_inner_early_stop(
        plan,
        fit_prefix_tail=fit_prefix_tail,
        refit_all_train=refit,
        predict_val=predict,
        all_train_rows=train_rows,
    )
    assert calls["fit"] == 1
    assert calls["refit"] == 1
    assert calls["predict"] == 1
    assert calls["saw_val_in_fit"] is False
    assert pred.shape == (len(val_rows),)


def test_full_train_without_gpu_is_tagged():
    if not cuda_available():
        with pytest.raises(GpuRequiredError, match="GPU"):
            train_sequence(mode="full")
    else:
        with pytest.raises((ValueError, NotImplementedError)):
            train_sequence(mode="full")
    smoke = train_sequence(mode="smoke", kind="mlp_smoke")
    assert smoke.mode == "cpu_smoke"
    assert "GPU" in smoke.note or "gpu" in smoke.note.lower()


def _synthetic_fold_data(n_days: int = 12):
    from nn.tensors import WINDOW_FRAMES, synthetic_round

    seqs = []
    rows = []
    for i in range(n_days):
        day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
        seq = synthetic_round(
            n_times=WINDOW_FRAMES,
            map_id=f"syn-{i}-m1",
            round_num=1,
            seed=i + 3,
            y=float(i % 2),
        )
        seqs.append(seq)
        for t in seq.times:
            rows.append(
                {
                    "map_id": seq.map_id,
                    "round_num": seq.round_num,
                    "t": float(t),
                    "y": float(i % 2),
                    "series_id": str(i + 1),
                    "start_date": str(day.date()),
                    "tier": "VCT",
                    "train_weight": 1.0 / len(seq.times),
                    "validation_fold": 1 if i >= n_days - 3 else np.nan,
                    "is_main_eval": True,
                    "planted": 0,
                }
            )
    frame = pd.DataFrame(rows).reset_index(drop=True)
    n_train_days = n_days - 3
    train_rows = np.flatnonzero(frame["start_date"] < str((pd.Timestamp("2026-01-01") + pd.Timedelta(days=n_train_days)).date()))
    val_rows = np.flatnonzero(~np.isin(np.arange(len(frame)), train_rows))
    return frame, seqs, train_rows, val_rows


def test_real_fold_loop_ignores_outer_val_labels():
    from nn.bridge import torch_module
    from nn.loop import build_cache, train_one_fold
    from nn.train import plan_fold

    frame, seqs, train_rows, val_rows = _synthetic_fold_data()
    plan = plan_fold(frame, train_rows, val_rows)
    cache = build_cache(frame, seqs)
    torch = torch_module()
    device = torch.device("cpu") if torch is not None else None
    kwargs = dict(
        kind="mlp_smoke",
        n_agents=16,
        n_weapons=12,
        device=device,
        seed=0,
        window_cap=64,
        batch_size=16,
        max_epochs=2,
        patience=2,
    )
    a = train_one_fold(frame, cache, plan, train_rows, **kwargs)
    flipped = frame.copy()
    flipped.loc[val_rows, "y"] = 1.0 - flipped.loc[val_rows, "y"]
    plan_b = plan_fold(flipped, train_rows, val_rows)
    cache_b = build_cache(flipped, seqs)
    b = train_one_fold(flipped, cache_b, plan_b, train_rows, **kwargs)
    np.testing.assert_allclose(a.pred, b.pred, atol=1e-6)
    assert a.peeked_outer_val is False
    assert len(a.pred) == len(val_rows)
    assert np.all((a.pred > 0) & (a.pred < 1))
