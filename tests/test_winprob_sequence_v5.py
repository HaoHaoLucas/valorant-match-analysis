"""Training/inference parity, causal windows and group weights for experimental schema 5."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experiments.winprob.sequence import DenseCache, round_index
from nn.bridge import torch_module, torch_to_numpy
from nn.config import CONTEXT_CHANNELS, N_CONT_CHANNELS, SLOT_CONT_CHANNELS
from nn.tensors import (
    encode_frame_arrays,
    row_player_channels,
    sampled_weights,
    snapshot_cache_from_frame,
)
from nn.torch_models import _encode_set, build_torch_model

CHANNELS = SLOT_CONT_CHANNELS + CONTEXT_CHANNELS
VOCAB = {"agent_map": {"iso": 2, "sage": 3, "brimstone": 4}, "weapon_map": {"vandal": 2}}


def inputs():
    t = np.array([0, 1000, 2000, 0, 1000])
    return pd.DataFrame(
        {
            "map": "abyss",
            "map_id": "123-m1",
            "round_num": [1, 1, 1, 2, 2],
            "y": [1, 1, 1, 0, 0],
            "train_weight": [1 / 3, 1 / 3, 1 / 3, 0.125, 0.125],
            "t": t + 30000.0,
            "action_ms": t,
            "atk_alive_agents": "iso,,sage,unknown,brimstone",
            "atk_weapon_1": "vandal",
            "atk_alive_1": [1.0, 1.0, 1.0, 1.0, 0.0],
            "atk_hp_1": [100.0, 80.0, 75.0, 100.0, 0.0],
            "atk_x_1": [0.5, 0.6, 0.7, np.nan, 0.5],
            "atk_y_1": 0.45,
            "atk_speed_1": [0.02, 0.04, 0.99, 0.6, 0.3],
            "atk_dist_site_min_1": 0.15,
            "atk_dist_spike_1": 0.25,
            "planted": [0, 1, 1, 0, 0],
            "plant_x": 0.23,
            "plant_y": 0.45,
        },
        index=[5, 10, 15, 20, 25],
    )


def test_shared_scalar_and_batch_encoder_preserves_slot_order_units_life_and_spike():
    frame = inputs()
    p, a, w = encode_frame_arrays(frame, **VOCAB)
    for i, index in enumerate(frame.index):
        scalar = row_player_channels(frame, index, **VOCAB)
        for actual, expected in zip(scalar, [p[i], a[i], w[i]]):
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_equal(a[0, :5], [2, 0, 3, 1, 4])
    assert w[0, 0] == 2

    def slot(name):
        return p[:, 0, CHANNELS.index(name)]

    np.testing.assert_equal(slot("alive"), [1, 1, 1, 1, 0])
    np.testing.assert_equal(slot("position_valid"), [1, 1, 1, 0, 0])
    np.testing.assert_equal(slot("position_missing"), [0, 0, 0, 1, 0])
    np.testing.assert_allclose(slot("x"), [0.5, 0.6, 0.7, 0, 0])
    np.testing.assert_allclose(slot("speed"), [0.02, 0.04, 0.99, 0, 0])
    np.testing.assert_equal(slot("plant_valid"), [0, 1, 1, 0, 0])
    np.testing.assert_allclose(slot("plant_x"), [0, 0.23, 0.23, 0, 0])
    np.testing.assert_equal(slot("map_abyss"), 1.0)
    assert slot("dist_site_min")[0] == pytest.approx(0.15)
    assert slot("dist_spike")[0] == pytest.approx(0.25)
    assert np.isfinite(p).all()


def test_legacy_life_uses_hp_never_xy_and_masks_out_of_bounds():
    frame = inputs().drop(columns="atk_alive_1")
    frame.iloc[1, frame.columns.get_loc("atk_x_1")] = -4.0
    p = encode_frame_arrays(frame, **VOCAB)[0]
    np.testing.assert_equal(p[:, 0, 0], [1.0, 1.0, 1.0, 1.0, 0.0])
    np.testing.assert_equal(p[:, 0, CHANNELS.index("position_missing")], [0, 1, 0, 1, 0])
    assert p[1, 0, CHANNELS.index("speed_valid")] == 0.0
    assert p[1, 0, CHANNELS.index("site_valid")] == 0.0


def test_mass_conservation_after_32_tick_sampler_and_training_only_speed():
    rr = np.repeat([0, 1, 2], [120, 8, 36])
    w = np.repeat([1 / 120, 0.25 / 8, 0.25 / 36], [120, 8, 36])
    ids = np.r_[0:32, 120:128, 128:160]
    np.testing.assert_allclose(np.bincount(rr[ids], sampled_weights(rr, w, ids)), [1, 0.25, 0.25])
    cache = snapshot_cache_from_frame(inputs(), **VOCAB)
    fitted = cache.fitted([0, 1, 3])
    np.testing.assert_allclose(fitted.speed, (0.03, 0.01))
    np.testing.assert_allclose(fitted.weights[[0, 1, 3]], [0.5, 0.5, 0.25])
    np.testing.assert_allclose(cache.weights[[0, 1]], [1 / 3, 1 / 3])
    speeds = fitted.windows(np.array([1, 3]))["players"][:, :, 0, CHANNELS.index("speed")]
    np.testing.assert_allclose(speeds[0, -2:], [-1, 1], atol=1e-5)
    np.testing.assert_equal(speeds[1], 0.0)


def test_dense_grid_rejects_skipped_ticks_and_split_rounds():
    f = inputs().reset_index(drop=True)
    np.testing.assert_equal(round_index(f), [0, 0, 0, 1, 1])
    for broken in (f.drop(index=1), f.iloc[[0, 3, 4, 1, 2]], f.assign(action_ms=f.action_ms + 100)):
        with pytest.raises(ValueError, match="dense cache"):
            round_index(broken)


def test_device_window_matches_causal_scalar_cache_including_padding():
    if torch_module() is None:
        pytest.skip("optional PyTorch")
    f = inputs().reset_index(drop=True)
    arrays = encode_frame_arrays(f, **VOCAB)
    ids = np.array([0, 1, 3])
    dense = DenseCache.build(f, arrays, "cpu").fitted(ids)
    scalar = snapshot_cache_from_frame(f, **VOCAB).fitted(ids)
    rows = np.array([1, 2, 3, 4])
    control = scalar.windows(rows)
    for value, key in zip(dense.device_windows(rows), ("players", "agent_ids", "weapon_ids", "valid")):
        np.testing.assert_allclose(torch_to_numpy(value), control[key], atol=1e-5)
    np.testing.assert_allclose(dense.weights, scalar.weights)


def test_equal_mean_player_stats_still_expose_counts_and_full_tcn_has_21_frame_path():
    torch = torch_module()
    if torch is None:
        pytest.skip("optional PyTorch")
    for kind, expected in [("set_tcn", 7), ("set_tcn21", 21)]:
        model = build_torch_model(kind, 4, 4, seed=1)
        assert 1 + sum(layer.pad for layer in model.convs) == expected
        features = torch.zeros(2, 21, 10, N_CONT_CHANNELS)
        ids = torch.ones(2, 21, 10, dtype=torch.long)
        features[..., (0, 1, 3)] = 1.0
        features[1, :, 1:5, 0] = 0.0
        z = _encode_set(model.agent, model.weapon, model.player, features, ids, ids)
        assert torch.allclose(z[0, 0, :-6], z[1, 0, :-6])
        assert z[1, 0, -6:].tolist() == [1.0, 5.0, -4.0, 1.0, 5.0, -4.0]
        x = torch.ones(1, z.size(-1), 21, requires_grad=True)
        for layer in model.convs:
            torch.nn.init.constant_(layer.conv.weight, 0.01)
        out = x
        for layer in model.convs:
            out = layer(out)
        out[0, 0, -1].backward()
        assert int((x.grad[0, 0] > 0).sum()) == expected
