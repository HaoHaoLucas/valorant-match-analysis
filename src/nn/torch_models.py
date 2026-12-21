"""PyTorch Set+TCN / GRU matching the NumPy skeleton. Optional import."""

from __future__ import annotations

from typing import Any

from .config import (
    EMBED_DIM,
    GRU_HIDDEN,
    N_CONT_CHANNELS,
    PARAM_BUDGET,
    RESIDUAL_BOUND,
    RESIDUAL_L3_HIDDEN,
    RESIDUAL_MLP_HIDDEN,
    SET_DIM,
    TEAM_SET_DIM,
    TCN_DILATIONS,
    FULL_TCN_DILATIONS,
    TCN_HIDDEN,
    TCN_KERNEL,
)
from .bridge import torch_module


def torch_available() -> bool:
    return torch_module() is not None


def _modules():
    torch = torch_module()
    if torch is None:
        raise ImportError("PyTorch is not installed")
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def build_torch_model(kind: str, n_agents: int, n_weapons: int, seed: int = 0, n_l3: int = 0):
    torch, _nn, _F = _modules()
    tcn_cls, gru_cls, mlp_cls, res_mlp_cls, res_tcn_cls = _classes()
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if kind in {"set_tcn", "tcn", "set_tcn21", "tcn21"}:
        full = kind in {"set_tcn21", "tcn21"}
        model = tcn_cls(n_agents, n_weapons, full_window=full)
    elif kind in {"set_gru", "gru"}:
        model = gru_cls(n_agents, n_weapons)
    elif kind in {"mlp_smoke", "mlp"}:
        model = mlp_cls(n_agents, n_weapons)
    elif kind in {"residual_mlp", "res_mlp"}:
        model = res_mlp_cls(n_agents, n_weapons, n_l3=max(1, int(n_l3)))
    elif kind in {"residual_tcn", "res_tcn"}:
        model = res_tcn_cls(n_agents, n_weapons, n_l3=max(1, int(n_l3)))
    else:
        raise ValueError(kind)
    n = param_count(model)
    if n > PARAM_BUDGET:
        raise ValueError(f"{kind} has {n} params > budget {PARAM_BUDGET}")
    return model


def param_count(model: Any) -> int:
    return int(sum(int(p.numel()) for p in model.parameters()))


def _causal_conv_cls(nn):
    class CausalConv1d(nn.Module):
        def __init__(self, n_in: int, n_out: int, kernel: int, dilation: int) -> None:
            super().__init__()
            self.pad = (kernel - 1) * dilation
            self.conv = nn.Conv1d(n_in, n_out, kernel, dilation=dilation)

        def forward(self, x):
            x = nn.functional.pad(x, (self.pad, 0))
            return self.conv(x)

    return CausalConv1d


def _set_encoder_parts(nn, n_agents: int, n_weapons: int):
    agent = nn.Embedding(int(n_agents), EMBED_DIM, padding_idx=0)
    weapon = nn.Embedding(int(n_weapons), EMBED_DIM, padding_idx=0)
    in_dim = N_CONT_CHANNELS + 2 * EMBED_DIM
    player = nn.Sequential(nn.Linear(in_dim, SET_DIM), nn.ReLU(), nn.Linear(SET_DIM, SET_DIM))
    return agent, weapon, player


def _encode_set(agent, weapon, player, players, agent_ids, weapon_ids):
    torch = torch_module()
    a = agent(agent_ids.clamp(min=0))
    w = weapon(weapon_ids.clamp(min=0))
    x = torch.cat([players, a, w], dim=-1)
    slot = player(x)
    alive = players[..., :1]
    def _mean(sl, al):
        return (sl * al).sum(dim=-2) / al.sum(dim=-2).clamp_min(1e-6)

    atk = _mean(slot[..., :5, :], alive[..., :5, :])
    deff = _mean(slot[..., 5:, :], alive[..., 5:, :])
    def totals(values):
        return values[..., :5, :].sum(dim=-2), values[..., 5:, :].sum(dim=-2)

    a, d = totals(alive)
    ah, dh = totals(alive * players[..., 1:2])
    av, dv = totals(alive * players[..., 3:4])
    return torch.cat([atk, deff, a, d, a - d, ah, dh, av - dv], dim=-1)


class _TorchBase:
    name: str = "torch"


def _make_classes():
    torch, nn, F = _modules()
    CausalConv1d = _causal_conv_cls(nn)

    class TorchSetTcn(nn.Module):
        name = "set_tcn"

        def __init__(self, n_agents: int, n_weapons: int, *, full_window=False) -> None:
            super().__init__()
            self.agent, self.weapon, self.player = _set_encoder_parts(nn, n_agents, n_weapons)
            self.name = "set_tcn21" if full_window else "set_tcn"
            dilations = FULL_TCN_DILATIONS if full_window else TCN_DILATIONS
            self.convs = nn.ModuleList([
                CausalConv1d(TEAM_SET_DIM if i == 0 else TCN_HIDDEN, TCN_HIDDEN, TCN_KERNEL, d)
                for i, d in enumerate(dilations)
            ])
            self.head = nn.Linear(TCN_HIDDEN, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def logits(self, players, agent_ids, weapon_ids, valid=None):
            slot = _encode_set(self.agent, self.weapon, self.player, players, agent_ids, weapon_ids)
            if valid is not None:
                slot = slot * valid.unsqueeze(-1).to(dtype=slot.dtype)
            h = slot.transpose(1, 2)
            for conv in self.convs:
                h = F.relu(conv(h))
            return self.head(h.transpose(1, 2)[:, -1]).squeeze(-1)

        def forward(self, players, agent_ids, weapon_ids, valid=None):
            return torch.sigmoid(self.logits(players, agent_ids, weapon_ids, valid=valid))

    class TorchSetGru(nn.Module):
        name = "set_gru"

        def __init__(self, n_agents: int, n_weapons: int) -> None:
            super().__init__()
            self.agent, self.weapon, self.player = _set_encoder_parts(nn, n_agents, n_weapons)
            self.gru = nn.GRU(TEAM_SET_DIM, GRU_HIDDEN, batch_first=True)
            self.head = nn.Linear(GRU_HIDDEN, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        def logits(self, players, agent_ids, weapon_ids, valid=None):
            slot = _encode_set(self.agent, self.weapon, self.player, players, agent_ids, weapon_ids)
            if valid is not None:
                slot = slot * valid.unsqueeze(-1).to(dtype=slot.dtype)
            h, _ = self.gru(slot)
            return self.head(h[:, -1]).squeeze(-1)

        def forward(self, players, agent_ids, weapon_ids, valid=None):
            return torch.sigmoid(self.logits(players, agent_ids, weapon_ids, valid=valid))

    class TorchMlpSmoke(nn.Module):
        name = "mlp_smoke"

        def __init__(self, n_agents: int, n_weapons: int) -> None:
            super().__init__()
            self.agent, self.weapon, self.player = _set_encoder_parts(nn, n_agents, n_weapons)
            self.fc1 = nn.Linear(TEAM_SET_DIM, 32)
            self.fc2 = nn.Linear(32, 1)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def logits(self, players, agent_ids, weapon_ids, valid=None):
            last_p = players[:, -1]
            last_a = agent_ids[:, -1]
            last_w = weapon_ids[:, -1]
            h = _encode_set(
                self.agent,
                self.weapon,
                self.player,
                last_p[:, None],
                last_a[:, None],
                last_w[:, None],
            )[:, 0]
            return self.fc2(F.relu(self.fc1(h))).squeeze(-1)

        def forward(self, players, agent_ids, weapon_ids, valid=None):
            return torch.sigmoid(self.logits(players, agent_ids, weapon_ids, valid=valid))

    class TorchResidualMlp(nn.Module):
        name = "residual_mlp"
        residual = True

        def __init__(self, n_agents: int, n_weapons: int, n_l3: int = 1) -> None:
            super().__init__()
            self.agent, self.weapon, self.player = _set_encoder_parts(nn, n_agents, n_weapons)
            self.n_l3 = int(n_l3)
            self.l3 = nn.Sequential(nn.Linear(self.n_l3, RESIDUAL_L3_HIDDEN), nn.ReLU())
            in_dim = TEAM_SET_DIM + RESIDUAL_L3_HIDDEN + 1
            self.fc = nn.Sequential(nn.Linear(in_dim, RESIDUAL_MLP_HIDDEN), nn.ReLU())
            self.head = nn.Linear(RESIDUAL_MLP_HIDDEN, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.bound = float(RESIDUAL_BOUND)

        def _features(self, players, agent_ids, weapon_ids, l3, valid=None):
            last_p = players[:, -1]
            last_a = agent_ids[:, -1]
            last_w = weapon_ids[:, -1]
            h = _encode_set(
                self.agent,
                self.weapon,
                self.player,
                last_p[:, None],
                last_a[:, None],
                last_w[:, None],
            )[:, 0]
            if l3 is None:
                l3 = players.new_zeros((players.size(0), self.n_l3))
            l3_h = self.l3(l3)
            return h, l3_h

        def logits(self, players, agent_ids, weapon_ids, z_tree, l3=None, valid=None):
            h, l3_h = self._features(players, agent_ids, weapon_ids, l3, valid=valid)
            feat = torch.cat([h, l3_h, z_tree.unsqueeze(-1)], dim=-1)
            raw = self.head(self.fc(feat)).squeeze(-1)
            r = self.bound * torch.tanh(raw)
            return z_tree + r

        def forward(self, players, agent_ids, weapon_ids, z_tree, l3=None, valid=None):
            return torch.sigmoid(self.logits(players, agent_ids, weapon_ids, z_tree, l3=l3, valid=valid))

    class TorchResidualTcn(nn.Module):
        name = "residual_tcn"
        residual = True

        def __init__(self, n_agents: int, n_weapons: int, n_l3: int = 1) -> None:
            super().__init__()
            self.agent, self.weapon, self.player = _set_encoder_parts(nn, n_agents, n_weapons)
            self.conv1 = CausalConv1d(TEAM_SET_DIM, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[0])
            self.conv2 = CausalConv1d(TCN_HIDDEN, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[1])
            self.n_l3 = int(n_l3)
            self.l3 = nn.Sequential(nn.Linear(self.n_l3, RESIDUAL_L3_HIDDEN), nn.ReLU())
            in_dim = TCN_HIDDEN + RESIDUAL_L3_HIDDEN + 1
            self.head = nn.Linear(in_dim, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.bound = float(RESIDUAL_BOUND)

        def logits(self, players, agent_ids, weapon_ids, z_tree, l3=None, valid=None):
            slot = _encode_set(self.agent, self.weapon, self.player, players, agent_ids, weapon_ids)
            if valid is not None:
                slot = slot * valid.unsqueeze(-1).to(dtype=slot.dtype)
            h = slot.transpose(1, 2)
            h = F.relu(self.conv1(h))
            h = F.relu(self.conv2(h))
            seq = h.transpose(1, 2)[:, -1]
            if l3 is None:
                l3 = players.new_zeros((players.size(0), self.n_l3))
            l3_h = self.l3(l3)
            feat = torch.cat([seq, l3_h, z_tree.unsqueeze(-1)], dim=-1)
            raw = self.head(feat).squeeze(-1)
            r = self.bound * torch.tanh(raw)
            return z_tree + r

        def forward(self, players, agent_ids, weapon_ids, z_tree, l3=None, valid=None):
            return torch.sigmoid(self.logits(players, agent_ids, weapon_ids, z_tree, l3=l3, valid=valid))

    return TorchSetTcn, TorchSetGru, TorchMlpSmoke, TorchResidualMlp, TorchResidualTcn


_CLASSES: tuple | None = None


def _classes():
    global _CLASSES
    if _CLASSES is None:
        _CLASSES = _make_classes()
    return _CLASSES


def _TorchSetTcn(*args, **kwargs):
    return _classes()[0](*args, **kwargs)


def _TorchSetGru(*args, **kwargs):
    return _classes()[1](*args, **kwargs)


def _TorchMlpSmoke(*args, **kwargs):
    return _classes()[2](*args, **kwargs)


# Lazy class aliases so ``from nn.torch_models import TorchSetTcn`` works after torch import.
def __getattr__(name: str):
    if name == "TorchSetTcn":
        return _classes()[0]
    if name == "TorchSetGru":
        return _classes()[1]
    if name == "TorchMlpSmoke":
        return _classes()[2]
    if name == "TorchResidualMlp":
        return _classes()[3]
    if name == "TorchResidualTcn":
        return _classes()[4]
    raise AttributeError(name)


TorchSetTcn = None  # populated via __getattr__ when imported as attribute in some paths
TorchSetGru = None
TorchMlpSmoke = None
