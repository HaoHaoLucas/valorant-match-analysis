"""Tree-logit residual protocol: r=0 identity, strict OOF, no in-sample prefix."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lightgbm.metrics import clip_p
from nn.fusion import fusion_logit
from nn.residual import ScaledSnapshots, honest_margins, residual_prob, tree_logit
from nn.tensors import encode_frame_arrays


def test_r_zero_matches_tree():
    p = np.array([0.1, 0.5, 0.9, 1e-8, 1.0])
    got = residual_prob(p, np.zeros_like(p))
    np.testing.assert_allclose(got, clip_p(p), rtol=1e-6, atol=1e-6)
    z = tree_logit(p)
    np.testing.assert_allclose(z, fusion_logit(p))


def test_residual_only_uses_honest_tree_margins():
    frame = pd.DataFrame({"validation_fold": [None, None, 1, 1, 2, 2]})
    p = np.array([np.nan, np.nan, .2, .8, .3, .9])
    z = honest_margins(frame, p)
    np.testing.assert_allclose(z, fusion_logit(p), equal_nan=True)
    for idx, bad in [(0, .9), (3, np.nan), (5, -1.)]:
        changed = p.copy()
        changed[idx] = bad
        with pytest.raises(ValueError):
            honest_margins(frame, changed)


def test_residual_standardization_excludes_later_rows():
    x = np.array([[1., 2.], [3., 2.], [1.e5, 1.e6]])
    transform = ScaledSnapshots(x, np.arange(2))
    np.testing.assert_allclose(transform[:2], [[-1., 0.], [1., 0.]])
    np.testing.assert_allclose(transform.mean, [2., 2.])


def test_xy_and_speed_keep_snapshot_units():
    slots = {"x": .8, "y": .4, "speed": .02, "hp": 150., "armor": 0., "loadout": 0.,
             "holding_spike": 0., "facing_x": 0., "facing_y": 0., "pos_age": 0.,
             "alive_id": 2, "weapon_id": 2}
    context = dict.fromkeys(("planted", "spike_ms_left", "action_ms", "score_atk", "score_def"), 0.)
    frame = pd.DataFrame({
        **context,
        **{f"{side}_{field}_{slot}": val for side in ("atk", "def")
           for slot in range(1, 6) for field, val in slots.items()},
    }, index=range(3))
    players, _a, _w = encode_frame_arrays(frame, agent_map={"jett": 2}, weapon_map={"vandal": 2})
    np.testing.assert_allclose(players[0, 0, 5], 0.8)
    np.testing.assert_allclose(players[0, 0, 6], 0.4)
    np.testing.assert_allclose(players[0, 0, 7], 0.02)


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
    from nn.config import N_CONT_CHANNELS
    b, t, p, c = 2, 4, 10, N_CONT_CHANNELS
    players_np = np.zeros((b, t, p, c), dtype=np.float32)
    players_np[..., 0] = 1.0
    players = numpy_to_torch(players_np)
    agents = numpy_to_torch(np.ones((b, t, p), dtype=np.int64))
    weapons = numpy_to_torch(np.ones((b, t, p), dtype=np.int64))
    z = numpy_to_torch(np.array([0.2, -0.4], dtype=np.float32))
    l3 = numpy_to_torch(np.zeros((b, 4), dtype=np.float32))
    logits = model.logits(players, agents, weapons, z, l3=l3)
    np.testing.assert_allclose(torch_to_numpy(logits), np.array([0.2, -0.4], dtype=np.float32), atol=1e-5)
