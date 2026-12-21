"""Inner early-stop protocol for sequence models. Full train is GPU-tagged.

Same date-tail rule as trees: last 20% of outer-train dates (via
``lightgbm.splits.inner_early_stop_indices``). Outer val is evaluated once
after freeze. Do not pass outer val into early stopping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from lightgbm.splits import inner_early_stop_indices

from .config import (
    CPU_SMOKE_BATCH,
    CPU_SMOKE_WINDOWS_PER_FOLD_CAP,
    FULL_TRAIN_NOTE,
    FULL_TRAIN_REQUIRES_GPU,
    MAX_TRAIN_T_PER_ROUND,
    WINDOW_FRAMES,
)
from .models import (
    AuxTaskWeights,
    MlpSmoke,
    SetGru,
    SetTcn,
    assert_param_budget,
    build_mlp_smoke,
    build_set_gru,
    build_set_tcn,
    freeze_aux_weights_from_dev_cv,
)
from .tensors import (
    RoundSequence,
    oof_time_indices,
    synthetic_round,
    train_time_indices,
    windows_for_indices,
)


class GpuRequiredError(RuntimeError):
    """Raised when ``mode='full'`` is requested without CUDA."""


@dataclass
class FoldTrainPlan:
    prefix_rows: np.ndarray
    tail_rows: np.ndarray
    val_rows: np.ndarray
    use_early_stop: bool
    peeked_outer_val: bool = False


def plan_fold(
    frame: pd.DataFrame,
    train_rows: np.ndarray,
    val_rows: np.ndarray,
    *,
    tier: str | None = None,
) -> FoldTrainPlan:
    prefix, tail, use_es = inner_early_stop_indices(frame, train_rows, tier=tier)
    return FoldTrainPlan(
        prefix_rows=np.asarray(prefix, dtype=int),
        tail_rows=np.asarray(tail, dtype=int),
        val_rows=np.asarray(val_rows, dtype=int),
        use_early_stop=bool(use_es),
        peeked_outer_val=False,
    )


FitFn = Callable[[np.ndarray, np.ndarray | None], Any]
PredictFn = Callable[[Any, np.ndarray], np.ndarray]


def run_inner_early_stop(
    plan: FoldTrainPlan,
    *,
    fit_prefix_tail: FitFn,
    refit_all_train: Callable[[Any, np.ndarray], Any],
    predict_val: PredictFn,
    all_train_rows: np.ndarray,
) -> tuple[Any, np.ndarray]:
    """Prefix+tail select epoch; refit on all outer train; predict outer val once."""
    if plan.peeked_outer_val:
        raise RuntimeError("outer val leaked into early stopping")
    if plan.use_early_stop:
        state = fit_prefix_tail(plan.prefix_rows, plan.tail_rows)
        state = refit_all_train(state, np.asarray(all_train_rows, dtype=int))
    else:
        state = fit_prefix_tail(all_train_rows, None)
    pred = predict_val(state, plan.val_rows)
    return state, np.asarray(pred, dtype=float)


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def require_gpu_for_full(mode: str) -> None:
    if mode != "full":
        return
    if not FULL_TRAIN_REQUIRES_GPU:
        return
    if not cuda_available():
        raise GpuRequiredError(FULL_TRAIN_NOTE)


def round_windows(
    seq: RoundSequence,
    *,
    for_oof: bool,
    max_train_t: int = MAX_TRAIN_T_PER_ROUND,
) -> dict[str, np.ndarray]:
    idx = oof_time_indices(seq) if for_oof else train_time_indices(seq, max_times=max_train_t)
    return windows_for_indices(seq, idx)


@dataclass
class SmokeResult:
    kind: str
    p: np.ndarray
    param_count: int
    mode: str = "cpu_smoke"
    aux: AuxTaskWeights = field(default_factory=AuxTaskWeights)
    note: str = FULL_TRAIN_NOTE


def _synthetic_batch(n: int = CPU_SMOKE_BATCH, seed: int = 0) -> dict[str, np.ndarray]:
    seq = synthetic_round(n_times=WINDOW_FRAMES + 8, seed=seed)
    batch = round_windows(seq, for_oof=False)
    if len(batch["y"]) > n:
        for key, value in list(batch.items()):
            batch[key] = value[:n]
    return batch


def cpu_smoke(
    kind: str = "set_tcn",
    *,
    n_agents: int = 16,
    n_weapons: int = 12,
    seed: int = 0,
    aux: AuxTaskWeights | None = None,
) -> SmokeResult:
    """Tiny CPU forward pass. Not a production fit; no outer-val peeking."""
    if kind in ("set_tcn", "set_tcn21"):
        model: SetTcn | SetGru | MlpSmoke = build_set_tcn(
            n_agents, n_weapons, seed=seed, full_window=kind == "set_tcn21"
        )
    elif kind == "set_gru":
        model = build_set_gru(n_agents, n_weapons, seed=seed)
    elif kind == "mlp_smoke":
        model = build_mlp_smoke(n_agents, n_weapons, seed=seed)
    else:
        raise ValueError(kind)
    n_params = assert_param_budget(model)
    batch = _synthetic_batch(seed=seed)
    p = model(batch["players"], batch["agent_ids"], batch["weapon_ids"])
    return SmokeResult(
        kind=kind,
        p=np.asarray(p, dtype=float),
        param_count=n_params,
        aux=aux if aux is not None else freeze_aux_weights_from_dev_cv(),
    )


def train_sequence(
    *,
    mode: str = "smoke",
    kind: str = "set_tcn",
    frame: pd.DataFrame | None = None,
    sequences: list[RoundSequence] | None = None,
    aux_cv: dict[str, float] | None = None,
    gpu_smoke: bool | None = None,
    window_cap: int | None = None,
    seed: int = 0,
) -> SmokeResult | dict[str, Any]:
    """Entry for sequence models.

    ``mode='smoke'``: CPU synthetic batch (always safe).
    ``mode='full'``: requires GPU; raises ``GpuRequiredError`` otherwise.
    ``mode='cpu_fold'``: real inner-ES loop on CPU with a 50k window cap.
      Metrics must be tagged ``gpu_smoke: true`` and are not a deploy decision
      unless fusion CI still prefers the tree.
    """
    aux = freeze_aux_weights_from_dev_cv(aux_cv)
    if mode == "smoke":
        return cpu_smoke(kind, aux=aux)
    if mode == "full":
        require_gpu_for_full(mode)
        smoke_flag = False if gpu_smoke is None else bool(gpu_smoke)
        cap = window_cap
    elif mode == "cpu_fold":
        smoke_flag = True if gpu_smoke is None else bool(gpu_smoke)
        cap = CPU_SMOKE_WINDOWS_PER_FOLD_CAP if window_cap is None else window_cap
    else:
        raise ValueError(mode)
    if frame is None:
        raise ValueError("full train needs frame + sequences; not implemented in this skeleton")
    from .loop import train_sequence_cv

    result = train_sequence_cv(
        frame,
        kind=kind,
        sequences=sequences,
        mode=mode,
        gpu_smoke=smoke_flag,
        window_cap=cap,
        seed=seed,
    )
    return {
        "kind": result.kind,
        "oof": result.oof,
        "best_epochs": result.best_epochs,
        "param_count": result.param_count,
        "backend": result.backend,
        "gpu_smoke": result.gpu_smoke,
        "mode": result.mode,
        "n_train_windows": result.n_train_windows,
        "aux": aux,
    }


def empty_oof_template(frame: pd.DataFrame) -> pd.DataFrame:
    """Later agent fills ``p_tcn`` / ``p_gru`` on these keys."""
    cols = [c for c in ("map_id", "round_num", "t", "series_id", "validation_fold", "tier", "y") if c in frame.columns]
    out = frame[cols].copy()
    out["p_tcn"] = np.nan
    out["p_gru"] = np.nan
    return out
