"""Set Encoder + causal TCN, GRU control, MLP smoke. NumPy CPU; optional Torch.

Architecture contract (≤2M params):
- DeepSets mean Set Encoder → 64d
- 2 causal conv layers, hidden 128, kernel 3, dilations 1 then 2
- GRU control: same encoder, 128 hidden
- MLP smoke: last frame only

Full GPU training lives in ``train.py`` and is tagged; this module is the
forward skeleton used by unit tests and CPU smoke.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import (
    EMBED_DIM,
    GRU_HIDDEN,
    N_CONT_CHANNELS,
    PARAM_BUDGET,
    SET_DIM,
    TEAM_SET_DIM,
    TCN_DILATIONS,
    TCN_HIDDEN,
    TCN_KERNEL,
    TCN_N_LAYERS,
)
from .vocab import n_agent_codes, n_weapon_codes


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def causal_conv1d(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    dilation: int,
) -> np.ndarray:
    """Causal 1d conv. ``x`` is (B, C_in, T), ``weight`` is (C_out, C_in, K).

    Output at time t uses only x[..., :t+1]. Left-padded; no right padding.
    """
    if x.ndim != 3:
        raise ValueError(f"expected (B, C, T), got {x.shape}")
    b, c_in, t = x.shape
    c_out, c_w, k = weight.shape
    if c_in != c_w:
        raise ValueError(f"in channels {c_in} != weight {c_w}")
    pad = (k - 1) * int(dilation)
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, 0)))
    out = np.zeros((b, c_out, t), dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    for i in range(k):
        sl = x_pad[:, :, i * dilation : i * dilation + t]
        out += np.einsum("bct,oc->bot", sl, w[:, :, i])
    if bias is not None:
        out += np.asarray(bias, dtype=np.float64)[None, :, None]
    return out.astype(x.dtype, copy=False)


def _param_list(items: list[np.ndarray]) -> int:
    return int(sum(int(np.asarray(p).size) for p in items))


@dataclass
class Linear:
    weight: np.ndarray  # (in, out)
    bias: np.ndarray

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.weight + self.bias

    def params(self) -> list[np.ndarray]:
        return [self.weight, self.bias]


def _init_linear(n_in: int, n_out: int, rng: np.random.Generator) -> Linear:
    scale = 1.0 / max(n_in, 1) ** 0.5
    w = rng.normal(0.0, scale, size=(n_in, n_out)).astype(np.float64)
    b = np.zeros(n_out, dtype=np.float64)
    return Linear(w, b)


@dataclass
class SetEncoder:
    """DeepSets: per-player MLP then mean over the 10 slots → ``SET_DIM``."""

    agent_emb: np.ndarray  # (n_agents, d)
    weapon_emb: np.ndarray
    fc1: Linear
    fc2: Linear

    def encode_players(self, players: np.ndarray, agent_ids: np.ndarray, weapon_ids: np.ndarray) -> np.ndarray:
        """players (..., 10, C) → (..., 10, SET_DIM)."""
        a = self.agent_emb[np.clip(agent_ids, 0, len(self.agent_emb) - 1)]
        w = self.weapon_emb[np.clip(weapon_ids, 0, len(self.weapon_emb) - 1)]
        x = np.concatenate([players.astype(np.float64), a, w], axis=-1)
        h = relu(self.fc1(x))
        return self.fc2(h)

    def __call__(self, players: np.ndarray, agent_ids: np.ndarray, weapon_ids: np.ndarray) -> np.ndarray:
        """Per-team masked mean, then concat. Side identity is not pooled away."""
        slot = self.encode_players(players, agent_ids, weapon_ids)
        alive = np.asarray(players[..., :1], dtype=np.float64)
        atk = (slot[..., :5, :] * alive[..., :5, :]).sum(axis=-2) / np.clip(
            alive[..., :5, :].sum(axis=-2), 1e-6, None
        )
        deff = (slot[..., 5:, :] * alive[..., 5:, :]).sum(axis=-2) / np.clip(
            alive[..., 5:, :].sum(axis=-2), 1e-6, None
        )
        return np.concatenate([atk, deff], axis=-1)

    def params(self) -> list[np.ndarray]:
        return [self.agent_emb, self.weapon_emb, *self.fc1.params(), *self.fc2.params()]


@dataclass
class CausalTcnHead:
    convs: list[tuple[np.ndarray, np.ndarray, int]]  # weight, bias, dilation
    head: Linear

    def sequence(self, set_seq: np.ndarray) -> np.ndarray:
        """set_seq (B, T, SET_DIM) → (B, T) logits (pre-sigmoid)."""
        x = np.transpose(set_seq, (0, 2, 1))
        for weight, bias, dilation in self.convs:
            x = relu(causal_conv1d(x, weight, bias, dilation))
        h = np.transpose(x, (0, 2, 1))
        return self.head(h)[..., 0]

    def __call__(self, set_seq: np.ndarray) -> np.ndarray:
        logits = self.sequence(set_seq)
        return sigmoid(logits[:, -1])

    def params(self) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for w, b, _d in self.convs:
            out.extend([w, b])
        out.extend(self.head.params())
        return out


@dataclass
class GruCell:
    wz: np.ndarray
    uz: np.ndarray
    bz: np.ndarray
    wr: np.ndarray
    ur: np.ndarray
    br: np.ndarray
    wh: np.ndarray
    uh: np.ndarray
    bh: np.ndarray

    def step(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        z = sigmoid(x @ self.wz + h @ self.uz + self.bz)
        r = sigmoid(x @ self.wr + h @ self.ur + self.br)
        n = np.tanh(x @ self.wh + (r * h) @ self.uh + self.bh)
        return (1.0 - z) * n + z * h

    def sequence(self, x: np.ndarray) -> np.ndarray:
        """x (B, T, F) → hidden (B, T, H). Causal: h_t uses x_{≤t} only."""
        b, t, _f = x.shape
        h = np.zeros((b, self.bz.shape[0]), dtype=np.float64)
        outs = np.zeros((b, t, self.bz.shape[0]), dtype=np.float64)
        for i in range(t):
            h = self.step(x[:, i], h)
            outs[:, i] = h
        return outs

    def params(self) -> list[np.ndarray]:
        return [self.wz, self.uz, self.bz, self.wr, self.ur, self.br, self.wh, self.uh, self.bh]


@dataclass
class SetTcn:
    encoder: SetEncoder
    tcn: CausalTcnHead
    name: str = "set_tcn"

    def forward_sequence(
        self, players: np.ndarray, agent_ids: np.ndarray, weapon_ids: np.ndarray
    ) -> np.ndarray:
        encoded = self.encoder(players, agent_ids, weapon_ids)
        return self.tcn.sequence(encoded)

    def __call__(self, players: np.ndarray, agent_ids: np.ndarray, weapon_ids: np.ndarray) -> np.ndarray:
        encoded = self.encoder(players, agent_ids, weapon_ids)
        return self.tcn(encoded)

    def param_count(self) -> int:
        return _param_list(self.encoder.params() + self.tcn.params())


@dataclass
class SetGru:
    encoder: SetEncoder
    gru: GruCell
    head: Linear
    name: str = "set_gru"

    def forward_sequence(
        self, players: np.ndarray, agent_ids: np.ndarray, weapon_ids: np.ndarray
    ) -> np.ndarray:
        encoded = self.encoder(players, agent_ids, weapon_ids)
        h = self.gru.sequence(encoded)
        return self.head(h)[..., 0]

    def __call__(self, players: np.ndarray, agent_ids: np.ndarray, weapon_ids: np.ndarray) -> np.ndarray:
        logits = self.forward_sequence(players, agent_ids, weapon_ids)
        return sigmoid(logits[:, -1])

    def param_count(self) -> int:
        return _param_list(self.encoder.params() + self.gru.params() + self.head.params())


@dataclass
class MlpSmoke:
    """Last-frame MLP only. For pipeline smoke, not a production sequence model."""

    encoder: SetEncoder
    fc1: Linear
    fc2: Linear
    name: str = "mlp_smoke"

    def __call__(self, players: np.ndarray, agent_ids: np.ndarray, weapon_ids: np.ndarray) -> np.ndarray:
        last_p = players[:, -1]
        last_a = agent_ids[:, -1]
        last_w = weapon_ids[:, -1]
        h = self.encoder(last_p[:, None], last_a[:, None], last_w[:, None])[:, 0]
        return sigmoid(self.fc2(relu(self.fc1(h)))[:, 0])

    def param_count(self) -> int:
        return _param_list(self.encoder.params() + self.fc1.params() + self.fc2.params())


def build_set_encoder(
    n_agents: int,
    n_weapons: int,
    rng: np.random.Generator,
    *,
    n_cont: int = N_CONT_CHANNELS,
    embed_dim: int = EMBED_DIM,
    set_dim: int = SET_DIM,
) -> SetEncoder:
    in_dim = n_cont + 2 * embed_dim
    agent_emb = rng.normal(0.0, 0.1, size=(n_agents, embed_dim)).astype(np.float64)
    weapon_emb = rng.normal(0.0, 0.1, size=(n_weapons, embed_dim)).astype(np.float64)
    return SetEncoder(
        agent_emb=agent_emb,
        weapon_emb=weapon_emb,
        fc1=_init_linear(in_dim, set_dim, rng),
        fc2=_init_linear(set_dim, set_dim, rng),
    )


def build_tcn_head(rng: np.random.Generator, *, set_dim: int = TEAM_SET_DIM, hidden: int = TCN_HIDDEN) -> CausalTcnHead:
    convs: list[tuple[np.ndarray, np.ndarray, int]] = []
    in_ch = set_dim
    if len(TCN_DILATIONS) != TCN_N_LAYERS:
        raise ValueError("TCN_DILATIONS length must match TCN_N_LAYERS")
    for dilation in TCN_DILATIONS:
        scale = 1.0 / (in_ch * TCN_KERNEL) ** 0.5
        w = rng.normal(0.0, scale, size=(hidden, in_ch, TCN_KERNEL)).astype(np.float64)
        b = np.zeros(hidden, dtype=np.float64)
        convs.append((w, b, int(dilation)))
        in_ch = hidden
    return CausalTcnHead(convs=convs, head=_init_linear(hidden, 1, rng))


def build_gru_cell(n_in: int, n_hidden: int, rng: np.random.Generator) -> GruCell:
    scale = 1.0 / max(n_in, 1) ** 0.5
    def mat(a, b):
        return rng.normal(0.0, scale, size=(a, b)).astype(np.float64)

    return GruCell(
        wz=mat(n_in, n_hidden),
        uz=mat(n_hidden, n_hidden),
        bz=np.zeros(n_hidden),
        wr=mat(n_in, n_hidden),
        ur=mat(n_hidden, n_hidden),
        br=np.zeros(n_hidden),
        wh=mat(n_in, n_hidden),
        uh=mat(n_hidden, n_hidden),
        bh=np.zeros(n_hidden),
    )


def build_set_tcn(
    n_agents: int,
    n_weapons: int,
    *,
    seed: int = 0,
) -> SetTcn:
    rng = np.random.default_rng(seed)
    enc = build_set_encoder(n_agents, n_weapons, rng)
    return SetTcn(encoder=enc, tcn=build_tcn_head(rng))


def build_set_gru(
    n_agents: int,
    n_weapons: int,
    *,
    seed: int = 0,
) -> SetGru:
    rng = np.random.default_rng(seed)
    enc = build_set_encoder(n_agents, n_weapons, rng)
    gru = build_gru_cell(TEAM_SET_DIM, GRU_HIDDEN, rng)
    return SetGru(encoder=enc, gru=gru, head=_init_linear(GRU_HIDDEN, 1, rng))


def build_mlp_smoke(
    n_agents: int,
    n_weapons: int,
    *,
    seed: int = 0,
) -> MlpSmoke:
    rng = np.random.default_rng(seed)
    enc = build_set_encoder(n_agents, n_weapons, rng)
    return MlpSmoke(encoder=enc, fc1=_init_linear(TEAM_SET_DIM, 32, rng), fc2=_init_linear(32, 1, rng))


def build_from_pools(
    kind: str,
    agents: list[str],
    weapons: list[str],
    *,
    seed: int = 0,
) -> SetTcn | SetGru | MlpSmoke:
    n_a = n_agent_codes(agents)
    n_w = n_weapon_codes(weapons)
    if kind == "set_tcn":
        return build_set_tcn(n_a, n_w, seed=seed)
    if kind == "set_gru":
        return build_set_gru(n_a, n_w, seed=seed)
    if kind == "mlp_smoke":
        return build_mlp_smoke(n_a, n_w, seed=seed)
    raise ValueError(f"unknown model kind {kind}")


def assert_param_budget(model: Any, budget: int = PARAM_BUDGET) -> int:
    n = int(model.param_count())
    if n > budget:
        raise ValueError(f"{getattr(model, 'name', type(model))} has {n} params > budget {budget}")
    return n


def try_torch_models() -> dict[str, Any] | None:
    """Optional Torch copies of the same architecture. None if torch is missing."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return None

    class CausalConv1d(nn.Module):
        def __init__(self, n_in: int, n_out: int, kernel: int, dilation: int) -> None:
            super().__init__()
            self.pad = (kernel - 1) * dilation
            self.conv = nn.Conv1d(n_in, n_out, kernel, dilation=dilation)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = nn.functional.pad(x, (self.pad, 0))
            return self.conv(x)

    class TorchSetTcn(nn.Module):
        def __init__(self, n_agents: int, n_weapons: int) -> None:
            super().__init__()
            self.agent = nn.Embedding(n_agents, EMBED_DIM, padding_idx=0)
            self.weapon = nn.Embedding(n_weapons, EMBED_DIM, padding_idx=0)
            in_dim = N_CONT_CHANNELS + 2 * EMBED_DIM
            self.player = nn.Sequential(nn.Linear(in_dim, SET_DIM), nn.ReLU(), nn.Linear(SET_DIM, SET_DIM))
            self.conv1 = CausalConv1d(TEAM_SET_DIM, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[0])
            self.conv2 = CausalConv1d(TCN_HIDDEN, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[1])
            self.head = nn.Linear(TCN_HIDDEN, 1)

        def forward(self, players, agent_ids, weapon_ids):
            a = self.agent(agent_ids.clamp(min=0))
            w = self.weapon(weapon_ids.clamp(min=0))
            x = torch.cat([players, a, w], dim=-1)
            slot = self.player(x)
            alive = players[..., :1]
            atk = (slot[..., :5, :] * alive[..., :5, :]).sum(dim=-2) / alive[..., :5, :].sum(dim=-2).clamp_min(1e-6)
            deff = (slot[..., 5:, :] * alive[..., 5:, :]).sum(dim=-2) / alive[..., 5:, :].sum(dim=-2).clamp_min(1e-6)
            h = torch.cat([atk, deff], dim=-1).transpose(1, 2)
            h = torch.relu(self.conv1(h))
            h = torch.relu(self.conv2(h))
            logit = self.head(h.transpose(1, 2)[:, -1])
            return torch.sigmoid(logit).squeeze(-1)

    return {"torch": torch, "nn": nn, "TorchSetTcn": TorchSetTcn}


@dataclass
class AuxTaskWeights:
    """Auxiliary losses. Weights may only be set from development CV, never outer val."""

    weights: dict[str, float] = field(
        default_factory=lambda: {"next_event_side": 0.0, "plant_within_5s": 0.0}
    )
    source: str = "placeholder_zeros"

    def frozen(self) -> dict[str, float]:
        return dict(self.weights)


def freeze_aux_weights_from_dev_cv(cv_scores: dict[str, float] | None = None) -> AuxTaskWeights:
    """Interface: later agent passes nested VCT CV scores; outer val must not enter."""
    if cv_scores is None:
        return AuxTaskWeights()
    return AuxTaskWeights(weights={k: float(v) for k, v in cv_scores.items()}, source="development_cv")
