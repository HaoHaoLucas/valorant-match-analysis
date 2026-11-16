"""Serving contract: predict until terminal, 0/1 at terminal, stop after; parquet alignment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from api.models.base import curve_payload, finalize_curve_points
from api.models.lightgbm import (
    DEFAULT_MODEL_ID,
    SERVING_MODELS,
    SERVING_SIDECAR,
    load_serving_sidecar,
    resolve_serving_default,
    serving_model_ids,
)
from api.round_events import clip_events_to_terminal, key_events_from_round
from fixtures import make_round
from lightgbm.columns import L1, slot_increment_cols
from lightgbm.sample import apply_service_probabilities, service_frame, terminal_event_t

ALLOWED_ALIGN_COLS = list(L1) + slot_increment_cols()
ROOT = Path(__file__).resolve().parents[1]


def _round_rows() -> pd.DataFrame:
    freeze = 28_500.0
    terminal = freeze + 8_000.0
    rows = []
    for t in (freeze, freeze + 1000, freeze + 4000, terminal, terminal + 1000, terminal + 2000):
        row = {
            "map_id": "360-m1",
            "round_num": 1,
            "t": t,
            "is_main_eval": t < terminal,
            "sample_kind": "grid",
            "is_terminal": abs(t - terminal) < 1.0,
            "terminal_t": terminal,
            "y": 1,
            "action_ms": t - freeze,
            "series_id": "360",
        }
        for col in ALLOWED_ALIGN_COLS:
            if t > terminal:
                row[col] = np.nan
            else:
                row[col] = float((hash(col) + int(t)) % 17)
        row["atk_hp_1"] = 140.0 if t < terminal else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def test_service_predicts_until_terminal_then_stops():
    frame = _round_rows()
    terminal = float(frame.loc[frame["is_terminal"], "t"].iloc[0])
    served = service_frame(frame)
    assert served["t"].max() == terminal
    assert not (served["t"] > terminal).any()
    assert served["is_terminal"].any()
    assert served.loc[~served["is_terminal"], "is_main_eval"].all()


def test_terminal_probability_is_label_zero_or_one():
    frame = _round_rows()
    served = service_frame(frame).reset_index(drop=True)
    model_p = np.full(len(served), 0.37)
    p = apply_service_probabilities(served, model_p)
    term = served["is_terminal"].to_numpy()
    assert np.allclose(p[~term], 0.37)
    assert np.allclose(p[term], served.loc[term, "y"].to_numpy(dtype=float))
    assert set(np.unique(p[term])).issubset({0.0, 1.0})


def test_api_features_match_parquet_on_allowed_columns():
    parquet = _round_rows()
    served = service_frame(parquet)
    key = ["map_id", "round_num", "t"]
    merged = served.merge(parquet, on=key, suffixes=("_api", "_pq"))
    cols = [c for c in ALLOWED_ALIGN_COLS if c in parquet.columns]
    assert cols
    for col in cols:
        a = merged[f"{col}_api"].to_numpy(dtype=float)
        b = merged[f"{col}_pq"].to_numpy(dtype=float)
        np.testing.assert_equal(np.isnan(a), np.isnan(b))
        both = ~np.isnan(a)
        if both.any():
            np.testing.assert_allclose(a[both], b[both])


def test_curve_payload_includes_terminal_flag_and_t():
    freeze = 28_500.0
    terminal = freeze + 8_000.0
    points = [
        {"t_ms": freeze, "action_s": 0.0, "p_atk": 0.55, "is_terminal": False},
        {"t_ms": terminal, "action_s": 8.0, "p_atk": 0.41, "is_terminal": True},
    ]
    payload = curve_payload("enhanced", "360-m1", 1, points, terminal_t=terminal, y=1.0)
    assert payload["terminal_t"] == terminal
    assert payload["points"][-1]["is_terminal"] is True
    assert payload["points"][-1]["p_atk"] == 1.0
    assert all("is_terminal" in pt for pt in payload["points"])


def test_api_appends_terminal_when_last_grid_is_more_than_1ms_away():
    freeze = 28_500.0
    terminal = freeze + 8_500.0
    points = [
        {"t_ms": freeze, "action_s": 0.0, "p_atk": 0.5, "is_terminal": False},
        {"t_ms": freeze + 8_000.0, "action_s": 8.0, "p_atk": 0.72, "is_terminal": False},
    ]
    out = finalize_curve_points(points, terminal_t=terminal, y=1.0)
    assert out[-1]["is_terminal"] is True
    assert out[-1]["t_ms"] == terminal
    assert out[-1]["p_atk"] == 1.0
    assert abs(out[-1]["action_s"] - 8.5) < 1e-9
    assert abs(out[-2]["t_ms"] - terminal) > 1.0
    assert out[-2]["is_terminal"] is False


def test_api_does_not_append_when_grid_already_on_terminal():
    freeze = 28_500.0
    terminal = freeze + 8_000.0
    points = [
        {"t_ms": freeze, "action_s": 0.0, "p_atk": 0.5, "is_terminal": False},
        {"t_ms": terminal, "action_s": 8.0, "p_atk": 0.4, "is_terminal": True},
    ]
    out = finalize_curve_points(points, terminal_t=terminal, y=0.0)
    assert len(out) == 2
    assert out[-1]["t_ms"] == terminal
    assert out[-1]["p_atk"] == 0.0


def test_explode_terminal_snaps_p_atk_to_one():
    freeze = 28_500.0
    explode_t = freeze + 12_000.0
    points = [
        {"t_ms": freeze, "action_s": 0.0, "p_atk": 0.48, "is_terminal": False},
        {"t_ms": explode_t - 400.0, "action_s": 11.6, "p_atk": 0.67, "is_terminal": False},
    ]
    payload = curve_payload("enhanced", "360-m1", 3, points, terminal_t=explode_t, y=1.0)
    snap = payload["points"][-1]
    assert snap["is_terminal"] is True
    assert snap["p_atk"] == 1.0
    assert snap["t_ms"] == explode_t


def test_overlay_clips_explode_after_wipe():
    freeze = 28_500.0
    extra = [
        {
            "type": "kill",
            "t": freeze + 5_000,
            "actorId": "0",
            "targetId": str(i),
            "pos": {"x": 0.0, "y": 0.0},
        }
        for i in range(6, 10)
    ]
    extra.append(
        {
            "type": "explode",
            "t": freeze + 12_000,
            "actorId": "0",
            "pos": {"x": 0.0, "y": 0.0},
        }
    )
    rnd, replay = make_round(
        freeze=freeze,
        extra_events=extra,
        winType="opponentEliminated",
        winner="A",
    )
    # This fixture models a wipe, so remove its otherwise normal later
    # alive=True state snapshots for the synthetic victims.
    for pid in range(6, 10):
        rnd["playerStates"][str(pid)] = [
            state for state in rnd["playerStates"][str(pid)] if state["t"] < freeze + 5_000
        ]
    terminal = terminal_event_t(rnd, replay)
    assert terminal == freeze + 5_000
    events = key_events_from_round(rnd, replay)
    assert all(e["t_ms"] <= terminal + 1 for e in events)
    assert not any(e["type"] == "explode" for e in events)


def test_overlay_keeps_explode_when_it_is_the_terminal():
    freeze = 28_500.0
    explode_t = freeze + 20_000.0
    extra = [{"type": "explode", "t": explode_t, "actorId": "0", "pos": {"x": 0.0, "y": 0.0}}]
    rnd, replay = make_round(
        freeze=freeze,
        extra_events=extra,
        winType="bombExploded",
        winner="A",
    )
    assert terminal_event_t(rnd, replay) == explode_t
    events = key_events_from_round(rnd, replay)
    assert any(e["type"] == "explode" and abs(e["t_ms"] - explode_t) < 1 for e in events)


def test_clip_events_helper_uses_1ms_slack():
    events = [
        {"t_ms": 100.0, "type": "kill"},
        {"t_ms": 101.5, "type": "explode"},
    ]
    clipped = clip_events_to_terminal(events, 100.0)
    assert [e["type"] for e in clipped] == ["kill"]


def test_serving_default_is_enhanced_from_sidecar_not_metrics():
    assert DEFAULT_MODEL_ID == "enhanced"
    assert SERVING_MODELS[0] == "enhanced"
    assert "enhanced" in serving_model_ids(None)
    loaded = ["l1", "l1l2", "l1l2l3", "enhanced"]
    assert resolve_serving_default(None, loaded) == "enhanced"
    assert resolve_serving_default({"default_model": "enhanced"}, loaded) == "enhanced"
    assert resolve_serving_default({}, ["l1l2l3"]) == "l1l2l3"
    cfg = load_serving_sidecar()
    assert cfg.get("default_model") == "enhanced"
    assert "enhanced" in serving_model_ids(cfg)
    assert SERVING_SIDECAR.exists()
    metrics_path = ROOT / "exports" / "winprob" / "lightgbm" / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert "accepted_model" not in metrics or resolve_serving_default(cfg, loaded) == "enhanced"
