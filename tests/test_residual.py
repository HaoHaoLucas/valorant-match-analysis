"""Tree-logit residual protocol: r=0 identity, prefix vs OOF, no val leak."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lightgbm.metrics import clip_p
from nn.config import POS_XY_SCALE, SPEED_SCALE
from nn.fusion import fusion_logit
from nn.residual import residual_prob, tree_logit, z_tree_for_fold
from nn.tensors import encode_frame_arrays


def test_r_zero_matches_tree():
    p = np.array([0.1, 0.5, 0.9, 1e-8, 1.0])
    got = residual_prob(p, np.zeros_like(p))
    np.testing.assert_allclose(got, clip_p(p), rtol=1e-6, atol=1e-6)
    z = tree_logit(p)
    np.testing.assert_allclose(z, fusion_logit(p))


def test_z_tree_train_uses_prefix_val_uses_oof():
    n = 10
    prefix_p = np.full(n, 0.2)
    oof_p = np.full(n, 0.8)
    train = np.arange(6)
    val = np.arange(6, 10)
    z = z_tree_for_fold(prefix_p=prefix_p, oof_p=oof_p, train_rows=train, val_rows=val)
    np.testing.assert_allclose(z[train], fusion_logit(np.full(6, 0.2)))
    np.testing.assert_allclose(z[val], fusion_logit(np.full(4, 0.8)))
    assert float(np.mean(z[train])) != float(np.mean(z[val]))


def test_xy_and_speed_are_scaled():
    n = 3
    frame = pd.DataFrame(
        {
            "planted": np.zeros(n),
            "spike_ms_left": np.zeros(n),
            "action_ms": np.zeros(n),
            "score_atk": np.zeros(n),
            "score_def": np.zeros(n),
        }
    )
    for side in ("atk", "def"):
        for slot in range(1, 6):
            frame[f"{side}_x_{slot}"] = 8000.0
            frame[f"{side}_y_{slot}"] = -4000.0
            frame[f"{side}_speed_{slot}"] = 400.0
            frame[f"{side}_hp_{slot}"] = 150.0
            frame[f"{side}_armor_{slot}"] = 0.0
            frame[f"{side}_loadout_{slot}"] = 0.0
            frame[f"{side}_holding_spike_{slot}"] = 0.0
            frame[f"{side}_facing_x_{slot}"] = 0.0
            frame[f"{side}_facing_y_{slot}"] = 0.0
            frame[f"{side}_pos_age_{slot}"] = 0.0
            frame[f"{side}_alive_id_{slot}"] = 2
            frame[f"{side}_weapon_id_{slot}"] = 2
    players, _a, _w = encode_frame_arrays(frame, agent_map={"jett": 2}, weapon_map={"vandal": 2})
    np.testing.assert_allclose(players[0, 0, 5], 8000.0 / POS_XY_SCALE)
    np.testing.assert_allclose(players[0, 0, 6], -4000.0 / POS_XY_SCALE)
    np.testing.assert_allclose(players[0, 0, 7], 400.0 / SPEED_SCALE)


def test_windows_include_valid_mask():
    from nn.tensors import synthetic_round, windows_for_indices

    seq = synthetic_round(n_times=8, start_t=30_000, seed=0)
    batch = windows_for_indices(seq, np.array([0]))
    assert "valid" in batch
    assert batch["valid"].shape[1] == batch["players"].shape[1]
    assert batch["valid"][0, -1]
    assert not batch["valid"][0, 0]


def test_residual_mlp_r_zero_at_init():
    from nn.bridge import numpy_to_torch, torch_module, torch_to_numpy
    from nn.torch_models import build_torch_model

    torch = torch_module()
    if torch is None:
        pytest.skip("torch missing")
    model = build_torch_model("residual_mlp", 8, 8, seed=0, n_l3=4)
    b, t, p, c = 2, 4, 10, 16
    players_np = np.zeros((b, t, p, c), dtype=np.float32)
    players_np[..., 0] = 1.0
    players = numpy_to_torch(players_np)
    agents = numpy_to_torch(np.ones((b, t, p), dtype=np.int64))
    weapons = numpy_to_torch(np.ones((b, t, p), dtype=np.int64))
    z = numpy_to_torch(np.array([0.2, -0.4], dtype=np.float32))
    l3 = numpy_to_torch(np.zeros((b, 4), dtype=np.float32))
    logits = model.logits(players, agents, weapons, z, l3=l3)
    np.testing.assert_allclose(torch_to_numpy(logits), np.array([0.2, -0.4], dtype=np.float32), atol=1e-5)
