"""Causal windows, length, train subsample vs full OOF coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nn.config import GRID_MS, MAX_TRAIN_T_PER_ROUND, N_PLAYERS, WINDOW_FRAMES, WINDOW_MS
from nn.tensors import (
    causal_window,
    group_round_sequences,
    oof_time_indices,
    round_sequence_from_frame,
    subsample_train_indices,
    synthetic_round,
    train_time_indices,
    window_anchor_times,
    windows_for_indices,
)
from nn.vocab import PAD_ID, UNK_ID, encode_name, vocab_maps


def test_window_length_is_20s_inclusive():
    anchors = window_anchor_times(50_000)
    assert len(anchors) == WINDOW_FRAMES
    assert anchors[-1] == 50_000
    assert anchors[0] == 50_000 - WINDOW_MS
    assert np.allclose(np.diff(anchors), GRID_MS)


def test_causal_window_never_reads_future_frames():
    seq = synthetic_round(n_times=40, seed=1)
    query_idx = 25
    query_t = float(seq.times[query_idx])
    future = seq.players.copy()
    future[query_idx + 1 :] = 999.0
    seq_future_agents = seq.agent_ids.copy()
    seq_future_agents[query_idx + 1 :] = 99
    _, p0, a0, w0, valid = causal_window(
        seq.times, seq.players, seq.agent_ids, seq.weapon_ids, query_t
    )
    _, p1, a1, w1, valid1 = causal_window(
        seq.times, future, seq_future_agents, seq.weapon_ids, query_t
    )
    assert np.allclose(p0, p1)
    assert np.array_equal(a0, a1)
    assert np.array_equal(w0, w1)
    assert valid[-1]
    assert np.all(window_anchor_times(query_t) <= query_t + 1e-9)


def test_early_query_is_left_padded():
    seq = synthetic_round(n_times=8, start_t=30_000, seed=2)
    query_t = float(seq.times[0])
    anchors, players, agents, _weapons, valid = causal_window(
        seq.times, seq.players, seq.agent_ids, seq.weapon_ids, query_t
    )
    assert anchors[-1] == query_t
    assert not valid[0]
    assert np.all(agents[0] == PAD_ID)
    assert np.allclose(players[0], 0.0)
    assert valid[-1]


def test_train_subsample_cap_oof_covers_all_main_eval():
    main = np.ones(80, dtype=bool)
    main[:5] = False
    seq = synthetic_round(n_times=80, main_eval=main, seed=3)
    train_idx = train_time_indices(seq)
    oof_idx = oof_time_indices(seq)
    assert len(train_idx) <= MAX_TRAIN_T_PER_ROUND
    assert len(oof_idx) == int(main.sum())
    assert np.array_equal(oof_idx, np.flatnonzero(main))
    assert np.all(seq.is_main_eval[train_idx])
    even = subsample_train_indices(100, max_times=32)
    assert len(even) <= 32
    assert even[0] == 0
    assert even[-1] == 99


def test_encode_frame_arrays_matches_row_loop():
    from nn.tensors import encode_frame_arrays, row_player_channels

    rows = []
    for t_i, t in enumerate([30000, 31000, 32000]):
        row = {
            "map_id": "360-m1",
            "round_num": 1,
            "t": t,
            "y": 1,
            "is_main_eval": True,
            "series_id": "360",
            "planted": 0,
            "spike_ms_left": -1,
            "action_ms": t - 28000,
            "score_atk": 0,
            "score_def": 0,
        }
        for side in ("atk", "def"):
            for slot in range(1, 6):
                row[f"{side}_x_{slot}"] = float(slot + t_i)
                row[f"{side}_y_{slot}"] = 0.5
                row[f"{side}_alive_id_{slot}"] = 2 if slot == 1 else 0
                row[f"{side}_weapon_id_{slot}"] = 3
                row[f"{side}_hp_{slot}"] = 100.0
        rows.append(row)
    frame = pd.DataFrame(rows)
    am, wm = {"omen": 2}, {"vandal": 2}
    vec_p, vec_a, vec_w = encode_frame_arrays(frame, agent_map=am, weapon_map=wm)
    for i, idx in enumerate(frame.index):
        p, a, w = row_player_channels(frame, idx, agent_map=am, weapon_map=wm)
        np.testing.assert_allclose(vec_p[i], p, atol=1e-5)
        np.testing.assert_array_equal(vec_a[i], a)
        np.testing.assert_array_equal(vec_w[i], w)


def test_causal_gather_never_reads_future():
    from nn.tensors import causal_gather_indices, snapshot_cache_from_sequences

    seq = synthetic_round(n_times=40, seed=1)
    query_idx = 25
    gi = causal_gather_indices(seq.times, seq.times[query_idx : query_idx + 1])[0]
    assert gi[-1] == query_idx
    assert np.all(gi[gi >= 0] <= query_idx)
    future = seq.players.copy()
    future[query_idx + 1 :] = 999.0
    seq_f = synthetic_round(n_times=40, seed=1)
    seq_f.players = future
    frame = pd.DataFrame(
        {
            "map_id": [seq.map_id],
            "round_num": [seq.round_num],
            "t": [float(seq.times[query_idx])],
            "y": [1.0],
        }
    )
    c0 = snapshot_cache_from_sequences([seq], frame)
    c1 = snapshot_cache_from_sequences([seq_f], frame)
    w0 = c0.windows(np.array([0]))
    w1 = c1.windows(np.array([0]))
    np.testing.assert_allclose(w0["players"], w1["players"])


def test_windows_for_oof_match_main_eval_keys():
    seq = synthetic_round(n_times=36, seed=4)
    batch = windows_for_indices(seq, oof_time_indices(seq))
    assert batch["players"].shape[1] == WINDOW_FRAMES
    assert batch["players"].shape[2] == N_PLAYERS
    assert len(batch["t"]) == seq.n_times
    assert np.allclose(batch["t"], seq.times)


def test_unseen_names_map_to_unk():
    agents, weapons = ["omen", "jett"], ["vandal", "phantom"]
    am, wm = vocab_maps(agents, weapons)
    assert encode_name("omen", am) == am["omen"]
    assert encode_name("harbor", am) == UNK_ID
    assert encode_name("", am) == PAD_ID
    assert encode_name("operator", wm) == UNK_ID
    assert encode_name("vandal", wm) == wm["vandal"]


def test_round_sequence_from_snapshot_rows_aligns_keys():
    rows = []
    for t_i, t in enumerate([30000, 31000, 32000]):
        row = {
            "map_id": "360-m1",
            "round_num": 1,
            "t": t,
            "y": 1,
            "is_main_eval": True,
            "series_id": "360",
            "planted": 0,
            "spike_ms_left": -1,
            "action_ms": t - 28000,
            "score_atk": 0,
            "score_def": 0,
        }
        for side in ("atk", "def"):
            for slot in range(1, 6):
                row[f"{side}_x_{slot}"] = float(slot + t_i)
                row[f"{side}_y_{slot}"] = 0.5
                row[f"{side}_alive_id_{slot}"] = 2 if slot == 1 else 0
                row[f"{side}_weapon_id_{slot}"] = 3
        rows.append(row)
    frame = pd.DataFrame(rows)
    seq = round_sequence_from_frame(
        frame, agent_map={"omen": 2}, weapon_map={"vandal": 2}
    )
    assert seq.times.tolist() == [30000, 31000, 32000]
    assert seq.players.shape == (3, 10, seq.players.shape[-1])
    grouped = group_round_sequences(
        frame, agent_map={"omen": 2}, weapon_map={"vandal": 2}
    )
    assert len(grouped) == 1
    assert grouped[0].map_id == "360-m1"
