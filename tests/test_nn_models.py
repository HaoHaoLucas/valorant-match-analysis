"""Causal conv / TCN / GRU masking and param budget."""

from __future__ import annotations

import numpy as np

from nn.config import PARAM_BUDGET, SET_DIM, TEAM_SET_DIM, TCN_DILATIONS, TCN_HIDDEN, TCN_KERNEL, WINDOW_FRAMES
from nn.models import (
    assert_param_budget,
    build_mlp_smoke,
    build_set_gru,
    build_set_tcn,
    causal_conv1d,
)
from nn.tensors import synthetic_round, windows_for_indices
from nn.train import cpu_smoke


def test_causal_conv1d_ignores_future_timesteps():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 4, 16))
    w = rng.normal(size=(5, 4, TCN_KERNEL))
    b = rng.normal(size=(5,))
    y = causal_conv1d(x, w, b, dilation=1)
    x2 = x.copy()
    x2[:, :, 10:] = 50.0
    y2 = causal_conv1d(x2, w, b, dilation=1)
    assert np.allclose(y[:, :, :10], y2[:, :, :10])
    assert not np.allclose(y[:, :, 10:], y2[:, :, 10:])


def test_dilated_causal_conv_ignores_future():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1, 3, 20))
    w = rng.normal(size=(2, 3, TCN_KERNEL))
    y = causal_conv1d(x, w, None, dilation=2)
    x2 = x.copy()
    x2[:, :, 12:] = -7.0
    y2 = causal_conv1d(x2, w, None, dilation=2)
    assert np.allclose(y[:, :, :12], y2[:, :, :12])


def test_tcn_sequence_is_causal():
    model = build_set_tcn(16, 12, seed=2)
    seq = synthetic_round(n_times=WINDOW_FRAMES, seed=5)
    batch = windows_for_indices(seq, np.array([WINDOW_FRAMES - 1]))
    players = np.concatenate([batch["players"], batch["players"]], axis=0)
    agents = np.concatenate([batch["agent_ids"], batch["agent_ids"]], axis=0)
    weapons = np.concatenate([batch["weapon_ids"], batch["weapon_ids"]], axis=0)
    players[1, 10:] = 9.0
    agents[1, 10:] = 7
    logits = model.forward_sequence(players, agents, weapons)
    assert logits.shape == (2, WINDOW_FRAMES)
    assert np.allclose(logits[0, :10], logits[1, :10])
    assert not np.allclose(logits[0, 10:], logits[1, 10:])


def test_gru_sequence_is_causal():
    model = build_set_gru(16, 12, seed=3)
    seq = synthetic_round(n_times=WINDOW_FRAMES, seed=6)
    batch = windows_for_indices(seq, np.array([WINDOW_FRAMES - 1]))
    p0 = batch["players"]
    a0 = batch["agent_ids"]
    w0 = batch["weapon_ids"]
    p1 = p0.copy()
    p1[:, 8:] = 3.0
    h0 = model.forward_sequence(p0, a0, w0)
    h1 = model.forward_sequence(p1, a0, w0)
    assert np.allclose(h0[:, :8], h1[:, :8], atol=1e-6)
    assert not np.allclose(h0[:, 8:], h1[:, 8:])


def test_param_budget_under_2m():
    tcn = build_set_tcn(40, 24, seed=0)
    gru = build_set_gru(40, 24, seed=0)
    mlp = build_mlp_smoke(40, 24, seed=0)
    assert assert_param_budget(tcn) <= PARAM_BUDGET
    assert assert_param_budget(gru) <= PARAM_BUDGET
    assert mlp.param_count() < tcn.param_count()
    assert len(TCN_DILATIONS) == 2
    assert TCN_HIDDEN == 128
    assert SET_DIM == 64


def test_cpu_smoke_forward_shapes():
    for kind in ("set_tcn", "set_gru", "mlp_smoke"):
        result = cpu_smoke(kind, seed=1)
        assert result.p.ndim == 1
        assert np.all((result.p > 0) & (result.p < 1))
        assert result.mode == "cpu_smoke"
        assert result.aux.source == "placeholder_zeros"


def test_tcn_architecture_constants():
    model = build_set_tcn(8, 8, seed=0)
    assert len(model.tcn.convs) == 2
    w0, _b0, d0 = model.tcn.convs[0]
    w1, _b1, d1 = model.tcn.convs[1]
    assert d0 == 1 and d1 == 2
    assert w0.shape == (TCN_HIDDEN, TEAM_SET_DIM, TCN_KERNEL)
    assert w1.shape == (TCN_HIDDEN, TCN_HIDDEN, TCN_KERNEL)
