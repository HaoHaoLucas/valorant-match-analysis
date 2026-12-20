"""Real causal sequence fit: inner-date ES, freeze, outer-val once.

PyTorch is the primary trainer (GPU for mode='full', CPU for mode='cpu_fold').
If torch is missing, a documented NumPy path fits logistic regression on last-frame
DeepSets features from a frozen random encoder — not a confirmatory TCN score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lightgbm.metrics import clip_p, round_macro_brier
from lightgbm.splits import apply_mix, training_rows_for_mix

from .bridge import numpy_to_torch, torch_module, torch_to_numpy
from .config import (
    CPU_SMOKE_WINDOWS_PER_FOLD_CAP,
    FROZEN_MIX,
    FROZEN_MIX_ALPHA,
    NN_BATCH_SIZE,
    NN_LR,
    NN_LOG_EVERY,
    NN_MAX_EPOCHS,
    NN_MIN_EPOCHS,
    NN_NO_TAIL_EPOCHS,
    NN_PATIENCE,
    NN_SEED,
    NN_WEIGHT_DECAY,
    RESIDUAL_MIN_EPOCHS,
)
from .models import assert_param_budget, build_set_tcn
from .tensors import (
    RoundSequence,
    SnapshotCache,
    snapshot_cache_from_frame,
    snapshot_cache_from_sequences,
    subsample_rows_by_round,
)
from .vocab import load_frozen_vocabs, n_agent_codes, n_weapon_codes, vocab_maps


@dataclass
class FoldFitResult:
    pred: np.ndarray
    best_epoch: int
    param_count: int
    backend: str
    peeked_outer_val: bool = False
    train_windows: int = 0
    tail_windows: int = 0
    val_windows: int = 0
    prediction_seconds: float = 0.
    speed: tuple[float, float] = (0., 1.)


@dataclass
class SequenceCvResult:
    kind: str
    oof: np.ndarray
    best_epochs: list[int]
    param_count: int
    backend: str
    gpu_smoke: bool
    mode: str
    n_train_windows: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _kind_key(kind: str) -> str:
    if kind in {"set_tcn", "tcn"}:
        return "set_tcn"
    if kind in {"set_tcn21", "tcn21"}:
        return "set_tcn21"
    if kind in {"set_gru", "gru"}:
        return "set_gru"
    if kind in {"mlp_smoke", "mlp"}:
        return "mlp_smoke"
    if kind in {"residual_mlp", "res_mlp"}:
        return "residual_mlp"
    if kind in {"residual_tcn", "res_tcn"}:
        return "residual_tcn"
    raise ValueError(kind)


def _is_residual(kind: str) -> bool:
    return _kind_key(kind) in {"residual_mlp", "residual_tcn"}


def _cap_rows(rows: np.ndarray, cap: int | None, rng: np.random.Generator) -> np.ndarray:
    rows = np.asarray(rows, dtype=int)
    if cap is None or len(rows) <= cap:
        return rows
    return np.sort(rng.choice(rows, size=int(cap), replace=False))


def _split_cap(prefix: np.ndarray, tail: np.ndarray, cap: int | None, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if cap is None:
        return prefix, tail
    n = len(prefix) + len(tail)
    if n <= cap:
        return prefix, tail
    n_tail = min(len(tail), max(1, int(round(cap * (len(tail) / max(n, 1))))))
    n_prefix = cap - n_tail
    return _cap_rows(prefix, n_prefix, rng), _cap_rows(tail, n_tail, rng)


def _brier_rows(frame: pd.DataFrame, rows: np.ndarray, pred: np.ndarray) -> float:
    if len(rows) == 0:
        return float("nan")
    body = frame.iloc[np.asarray(rows, dtype=int)]
    return round_macro_brier(body, pred)


def _iter_batches(rows: np.ndarray, batch_size: int, shuffle: bool, rng: np.random.Generator):
    order = np.asarray(rows, dtype=int).copy()
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        yield order[i : i + batch_size]


def _numpy_last_frame_fit(
    cache: SnapshotCache,
    prefix: np.ndarray,
    tail: np.ndarray | None,
    all_train: np.ndarray,
    val_rows: np.ndarray,
    *,
    n_agents: int,
    n_weapons: int,
    seed: int,
) -> FoldFitResult:
    """Documented CPU fallback when PyTorch is missing.

    Frozen random DeepSets encoder + L2 logistic on the last frame. Not a TCN.
    """
    encoder = build_set_tcn(n_agents, n_weapons, seed=seed).encoder

    def features(rows: np.ndarray) -> np.ndarray:
        batch = cache.windows(rows)
        last_p = batch["players"][:, -1]
        last_a = batch["agent_ids"][:, -1]
        last_w = batch["weapon_ids"][:, -1]
        return encoder(last_p[:, None], last_a[:, None], last_w[:, None])[:, 0]

    fit_rows = np.asarray(all_train if tail is None else prefix, dtype=int)
    cache = cache.fitted(fit_rows)
    x = features(fit_rows)
    y = (cache.y[fit_rows] >= 0.5).astype(int)
    w = cache.weights[fit_rows]
    model = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=400)
    model.fit(x, y, sample_weight=w)
    pred = clip_p(model.predict_proba(features(val_rows))[:, 1])
    return FoldFitResult(
        pred=pred,
        best_epoch=1,
        param_count=int(np.prod(model.coef_.shape) + model.intercept_.shape[0]),
        backend="numpy_lastframe_logreg",
        train_windows=int(len(fit_rows)),
        tail_windows=int(len(tail) if tail is not None else 0),
        val_windows=int(len(val_rows)),
    )


def _torch_device(prefer_cuda: bool):
    torch = torch_module()
    if torch is None:
        return None
    if prefer_cuda and torch.cuda.is_available():
        torch.cuda.set_device(0)
        return torch.device("cuda:0")
    return torch.device("cpu")


def _describe_device(device) -> str:
    torch = torch_module()
    if torch is None or device is None:
        return "numpy_cpu"
    extra = ""
    if getattr(device, "type", None) == "cuda":
        extra = f" name={torch.cuda.get_device_name(device)} alloc_mb={torch.cuda.memory_allocated(device)/1e6:.1f}"
    return f"{device}{extra}"


def _torch_window_batch(cache, rows, device):
    if hasattr(cache, "device_windows"):
        return cache.device_windows(rows)
    batch = cache.windows(rows)
    return tuple(numpy_to_torch(batch[k], device=device) for k in
                 ("players", "agent_ids", "weapon_ids", "valid"))


def _torch_predict(
    model,
    cache: SnapshotCache,
    rows: np.ndarray,
    device,
    batch_size: int,
    *,
    z_tree: np.ndarray | None = None,
    l3: np.ndarray | None = None,
) -> np.ndarray:
    torch = torch_module()
    assert torch is not None
    model.eval()
    out = np.full(len(rows), np.nan, dtype=np.float64)
    if len(rows) == 0:
        return out
    rng = np.random.default_rng(0)
    residual = bool(getattr(model, "residual", False))
    with torch.no_grad():
        pos = 0
        for batch_rows in _iter_batches(rows, batch_size, shuffle=False, rng=rng):
            players, agents, weapons, valid = _torch_window_batch(cache, batch_rows, device)
            if residual:
                if z_tree is None:
                    raise ValueError("residual predict needs z_tree")
                zt = numpy_to_torch(np.asarray(z_tree[batch_rows], dtype=np.float32), device=device)
                l3b = None
                if l3 is not None:
                    l3b = numpy_to_torch(np.asarray(l3[batch_rows], dtype=np.float32), device=device)
                if device.type == "cuda":
                    with torch.cuda.amp.autocast():
                        p = model(players, agents, weapons, zt, l3=l3b, valid=valid)
                else:
                    p = model(players, agents, weapons, zt, l3=l3b, valid=valid)
            else:
                if device.type == "cuda":
                    with torch.cuda.amp.autocast():
                        p = model(players, agents, weapons, valid=valid) if valid is not None else model(players, agents, weapons)
                else:
                    p = model(players, agents, weapons, valid=valid) if valid is not None else model(players, agents, weapons)
            out[pos : pos + len(batch_rows)] = torch_to_numpy(p, dtype=np.float64)
            pos += len(batch_rows)
    return clip_p(out)


def _torch_train_epochs(
    model,
    cache: SnapshotCache,
    rows: np.ndarray,
    *,
    device,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    tail_rows: np.ndarray | None,
    patience: int | None,
    min_epochs: int,
    frame: pd.DataFrame | None,
    z_tree: np.ndarray | None = None,
    l3: np.ndarray | None = None,
) -> tuple[Any, int, float]:
    torch = torch_module()
    assert torch is not None
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=NN_WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    scheduler = None
    if tail_rows is not None and len(tail_rows):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    best_epoch = max(1, int(epochs))
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_score = float("inf")
    bad = 0
    residual = bool(getattr(model, "residual", False))
    model.train()
    for epoch in range(1, int(epochs) + 1):
        total = 0.0
        n_seen = 0
        model.train()
        for batch_rows in _iter_batches(rows, batch_size, shuffle=True, rng=rng):
            players, agents, weapons, valid = _torch_window_batch(cache, batch_rows, device)
            y = numpy_to_torch(cache.y[batch_rows].astype(np.float32), device=device)
            w = numpy_to_torch(cache.weights[batch_rows].astype(np.float32), device=device)
            opt.zero_grad(set_to_none=True)
            if residual:
                zt = numpy_to_torch(np.asarray(z_tree[batch_rows], dtype=np.float32), device=device)
                l3b = None if l3 is None else numpy_to_torch(np.asarray(l3[batch_rows], dtype=np.float32), device=device)
            if device.type == "cuda":
                with torch.cuda.amp.autocast():
                    if residual:
                        logits = model.logits(players, agents, weapons, zt, l3=l3b, valid=valid)
                    else:
                        logits = model.logits(players, agents, weapons, valid=valid)
                    per = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
                    loss = (per * w).sum() / w.sum().clamp_min(1e-8)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                if residual:
                    logits = model.logits(players, agents, weapons, zt, l3=l3b, valid=valid)
                else:
                    logits = model.logits(players, agents, weapons, valid=valid)
                per = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
                loss = (per * w).sum() / w.sum().clamp_min(1e-8)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total += float(loss.detach().cpu().item()) * len(batch_rows)
            n_seen += len(batch_rows)
        tail_score = total / max(n_seen, 1)
        if tail_rows is not None and len(tail_rows) and frame is not None:
            pred = _torch_predict(
                model, cache, tail_rows, device, batch_size, z_tree=z_tree, l3=l3
            )
            tail_score = _brier_rows(frame, tail_rows, pred)
            if scheduler is not None:
                scheduler.step(tail_score)
            if epoch >= min_epochs and tail_score < best_score - 1e-6:
                best_score = float(tail_score)
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            elif epoch >= min_epochs:
                bad += 1
                if patience is not None and bad >= patience:
                    print(
                        f"  inner ES stop epoch={epoch} best={best_epoch} tail_brier={best_score:.6f}",
                        flush=True,
                    )
                    break
        if epoch == 1 or epoch <= 8 or epoch % max(1, NN_LOG_EVERY // 10) == 0:
            print(
                f"  epoch {epoch} train_loss={total / max(n_seen, 1):.5f} tail={tail_score:.5f}",
                flush=True,
            )
        if tail_rows is None:
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    cpu_state = {k: v for k, v in best_state.items()}
    model.load_state_dict({k: v.to(device) for k, v in cpu_state.items()})
    return model, int(best_epoch), float(best_score)


def train_one_fold(
    frame: pd.DataFrame,
    cache: SnapshotCache,
    plan,
    all_train_rows: np.ndarray,
    *,
    kind: str,
    n_agents: int,
    n_weapons: int,
    device=None,
    seed: int = NN_SEED,
    window_cap: int | None = None,
    batch_size: int = NN_BATCH_SIZE,
    max_epochs: int = NN_MAX_EPOCHS,
    patience: int = NN_PATIENCE,
    z_tree: np.ndarray | None = None,
    l3: np.ndarray | None = None,
    n_l3: int = 0,
    min_epochs: int | None = None,
) -> FoldFitResult:
    """Prefix/tail ES, refit on outer train, predict outer val once."""
    from .train import run_inner_early_stop

    kind = _kind_key(kind)
    residual = _is_residual(kind)
    if residual and z_tree is None:
        raise ValueError("residual fold needs z_tree")
    es_min = RESIDUAL_MIN_EPOCHS if residual and min_epochs is None else (
        NN_MIN_EPOCHS if min_epochs is None else int(min_epochs)
    )
    rng = np.random.default_rng(seed)
    prefix = subsample_rows_by_round(frame, plan.prefix_rows)
    sampled_tail = subsample_rows_by_round(frame, plan.tail_rows) if plan.use_early_stop else np.array([], dtype=int)
    prefix, sampled_tail = _split_cap(prefix, sampled_tail, window_cap, rng)
    all_tr = np.concatenate([prefix, sampled_tail]) if len(sampled_tail) else prefix
    # Score every inner validation grid point in a full run. Refit still trains on <=32 per round.
    tail = plan.tail_rows if plan.use_early_stop and window_cap is None else sampled_tail
    val_rows = np.asarray(plan.val_rows, dtype=int)
    plan.prefix_rows = np.asarray(prefix, dtype=int)
    plan.tail_rows = np.asarray(tail, dtype=int)

    torch = torch_module()
    if device is None:
        device = _torch_device(prefer_cuda=True)
    elif getattr(device, "type", None) == "cuda":
        torch_mod = torch_module()
        if torch_mod is not None:
            torch_mod.cuda.set_device(device.index if device.index is not None else 0)

    if torch is None or device is None:
        if residual:
            raise RuntimeError("residual models require PyTorch")
        return _numpy_last_frame_fit(
            cache,
            prefix,
            tail if plan.use_early_stop else None,
            all_tr,
            val_rows,
            n_agents=n_agents,
            n_weapons=n_weapons,
            seed=seed,
        )

    from .torch_models import build_torch_model, param_count

    outer_cache = cache.fitted(all_tr)
    from .residual import ScaledSnapshots
    outer_l3 = ScaledSnapshots(l3, all_tr) if l3 is not None else None

    def _make():
        return build_torch_model(kind, n_agents, n_weapons, seed=seed, n_l3=n_l3).to(device)

    def fit_prefix_tail(prefix_rows, tail_rows):
        if plan.peeked_outer_val:
            raise RuntimeError("outer val leaked into early stopping")
        model = _make()
        param0 = next(model.parameters())
        if device.type == "cuda" and param0.device.type != "cuda":
            raise RuntimeError(f"model not on CUDA: {param0.device}")
        print(f"  train device={_describe_device(param0.device)}", flush=True)
        n_params = param_count(model)
        if not plan.use_early_stop or tail_rows is None or len(tail_rows) == 0:
            model, best_epoch, _score = _torch_train_epochs(
                model,
                outer_cache,
                np.asarray(prefix_rows if prefix_rows is not None else all_tr, dtype=int),
                device=device,
                epochs=NN_NO_TAIL_EPOCHS if not plan.use_early_stop else max_epochs,
                batch_size=batch_size,
                lr=NN_LR,
                seed=seed,
                tail_rows=None,
                patience=None,
                min_epochs=1,
                frame=frame,
                z_tree=z_tree,
                l3=outer_l3,
            )
            return {"model": model, "best_epoch": int(best_epoch), "param_count": n_params}
        model, best_epoch, _score = _torch_train_epochs(
            model,
            cache.fitted(prefix_rows),
            np.asarray(prefix_rows, dtype=int),
            device=device,
            epochs=max_epochs,
            batch_size=batch_size,
            lr=NN_LR,
            seed=seed,
            tail_rows=np.asarray(tail_rows, dtype=int),
            patience=patience,
            min_epochs=es_min,
            frame=frame,
            z_tree=z_tree,
            l3=ScaledSnapshots(l3, prefix_rows) if l3 is not None else None,
        )
        return {"model": model, "best_epoch": int(best_epoch), "param_count": n_params}

    def refit_all_train(state, train_rows):
        if not plan.use_early_stop:
            return state
        epochs = max(1, int(state["best_epoch"]))
        model = _make()
        model, _ep, _score = _torch_train_epochs(
            model,
            outer_cache,
            np.asarray(train_rows, dtype=int),
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=NN_LR,
            seed=seed,
            tail_rows=None,
            patience=None,
            min_epochs=1,
            frame=frame,
            z_tree=z_tree,
            l3=outer_l3,
        )
        state = dict(state)
        state["model"] = model
        return state

    def predict_val(state, rows):
        started = perf_counter()
        pred = _torch_predict(
            state["model"],
            outer_cache,
            np.asarray(rows, dtype=int),
            device,
            batch_size,
            z_tree=z_tree,
            l3=outer_l3,
        )
        state['prediction_seconds'] = perf_counter() - started
        return pred

    _state, pred = run_inner_early_stop(
        plan,
        fit_prefix_tail=fit_prefix_tail,
        refit_all_train=refit_all_train,
        predict_val=predict_val,
        all_train_rows=all_tr if plan.use_early_stop else prefix,
    )
    return FoldFitResult(
        pred=np.asarray(pred, dtype=float),
        best_epoch=int(_state["best_epoch"]),
        prediction_seconds=_state['prediction_seconds'],
        speed=outer_cache.speed,
        param_count=int(_state["param_count"]),
        backend="torch",
        train_windows=int(len(all_tr if plan.use_early_stop else prefix)),
        tail_windows=int(len(tail)),
        val_windows=int(len(val_rows)),
    )


def build_cache(
    frame: pd.DataFrame,
    sequences: list[RoundSequence] | None = None,
) -> SnapshotCache:
    if sequences:
        return snapshot_cache_from_sequences(sequences, frame)
    agents, weapons = load_frozen_vocabs()
    am, wm = vocab_maps(agents, weapons)
    return snapshot_cache_from_frame(frame, agent_map=am, weapon_map=wm)


def vocab_sizes() -> tuple[int, int]:
    agents, weapons = load_frozen_vocabs()
    return n_agent_codes(agents), n_weapon_codes(weapons)


def train_sequence_cv(
    frame: pd.DataFrame,
    *,
    kind: str = "set_tcn",
    sequences: list[RoundSequence] | None = None,
    cache: SnapshotCache | None = None,
    mix: str = FROZEN_MIX,
    vcl_alpha: float = FROZEN_MIX_ALPHA,
    mode: str = "full",
    gpu_smoke: bool = False,
    window_cap: int | None = None,
    seed: int = NN_SEED,
    device=None,
) -> SequenceCvResult:
    """Nested CV on the frozen manifest folds. Outer val is predict-once."""
    from lightgbm.splits import manifest_group_folds
    from .train import plan_fold

    kind = _kind_key(kind)
    work = apply_mix(frame, mix, vcl_alpha)
    if "validation_fold" not in work.columns:
        raise ValueError("frame needs validation_fold from split_manifest")
    cache = cache if cache is not None else build_cache(work, sequences)
    n_agents, n_weapons = vocab_sizes()
    if sequences:
        n_agents = max(n_agents, int(max((int(s.agent_ids.max()) for s in sequences), default=0) + 1))
        n_weapons = max(n_weapons, int(max((int(s.weapon_ids.max()) for s in sequences), default=0) + 1))
    folds = manifest_group_folds(work)
    oof = np.full(len(work), np.nan, dtype=float)
    best_epochs: list[int] = []
    n_windows: list[int] = []
    param_count = 0
    backend = "torch"
    cap = window_cap
    if gpu_smoke and cap is None:
        cap = CPU_SMOKE_WINDOWS_PER_FOLD_CAP
    for fold, tr, va in folds:
        fit_rows = training_rows_for_mix(work, tr, mix, vcl_alpha)
        if len(fit_rows) == 0:
            raise ValueError(f"mix {mix} left no training rows on fold {fold}")
        plan = plan_fold(work, fit_rows, va)
        print(
            f"{kind} fold {fold} prefix={len(plan.prefix_rows)} tail={len(plan.tail_rows)} "
            f"val={len(va)} es={plan.use_early_stop} cap={cap}",
            flush=True,
        )
        result = train_one_fold(
            work,
            cache,
            plan,
            fit_rows,
            kind=kind,
            n_agents=n_agents,
            n_weapons=n_weapons,
            device=device,
            seed=seed,
            window_cap=cap,
        )
        if len(result.pred) != len(va):
            raise RuntimeError(f"fold {fold} pred {len(result.pred)} != val {len(va)}")
        oof[va] = result.pred
        best_epochs.append(int(result.best_epoch))
        n_windows.append(int(result.train_windows))
        param_count = int(result.param_count)
        backend = result.backend
        print(
            f"{kind} fold {fold} best_epoch={result.best_epoch} backend={result.backend} "
            f"val_n={len(va)}",
            flush=True,
        )
        torch = torch_module()
        if torch is not None and torch.cuda.is_available():
            del result
            torch.cuda.empty_cache()
    if param_count:
        class _P:
            name = kind

            def param_count(self_inner):
                return param_count

        if backend == "torch":
            assert_param_budget(_P())
    return SequenceCvResult(
        kind=kind,
        oof=oof,
        best_epochs=best_epochs,
        param_count=int(param_count),
        backend=backend,
        gpu_smoke=bool(gpu_smoke),
        mode=mode,
        n_train_windows=n_windows,
    )


def train_residual_cv(
    frame: pd.DataFrame,
    *,
    kind: str,
    oof_tree: np.ndarray,
    l3: np.ndarray,
    cache: SnapshotCache | None = None,
    mix: str = FROZEN_MIX,
    vcl_alpha: float = FROZEN_MIX_ALPHA,
    mode: str = "full",
    gpu_smoke: bool = False,
    window_cap: int | None = None,
    seed: int = NN_SEED,
    device=None,
) -> SequenceCvResult:
    """Residual CV using only genuine earlier OOF logits for training."""
    from lightgbm.splits import manifest_group_folds
    from .train import plan_fold

    kind = _kind_key(kind)
    if not _is_residual(kind):
        raise ValueError(kind)
    work = apply_mix(frame, mix, vcl_alpha)
    cache = cache if cache is not None else build_cache(work)
    n_agents, n_weapons = vocab_sizes()
    n_l3 = int(l3.shape[1]) if l3.ndim == 2 else 1
    folds = manifest_group_folds(work)
    oof = np.full(len(work), np.nan, dtype=float)
    best_epochs: list[int] = []
    n_windows: list[int] = []
    param_count = 0
    backend = "torch"
    cap = window_cap
    if gpu_smoke and cap is None:
        cap = CPU_SMOKE_WINDOWS_PER_FOLD_CAP
    from .residual import honest_margins
    z_tree = honest_margins(work, oof_tree)

    for fold, tr, va in folds:
        fit_rows = training_rows_for_mix(work, tr, mix, vcl_alpha)
        fit_rows = fit_rows[np.isfinite(z_tree[fit_rows])]
        if not len(fit_rows):
            oof[va] = oof_tree[va]
            best_epochs.append(0)
            n_windows.append(0)
            print(f"{kind} fold {fold} r=0 (no earlier OOF); val copies OOF tree", flush=True)
            continue
        plan = plan_fold(work, fit_rows, va)
        print(
            f"{kind} fold {fold} prefix={len(plan.prefix_rows)} tail={len(plan.tail_rows)} "
            f"val={len(va)} es={plan.use_early_stop} cap={cap}",
            flush=True,
        )
        result = train_one_fold(
            work,
            cache,
            plan,
            fit_rows,
            kind=kind,
            n_agents=n_agents,
            n_weapons=n_weapons,
            device=device,
            seed=seed,
            window_cap=cap,
            z_tree=z_tree,
            l3=l3,
            n_l3=n_l3,
            min_epochs=RESIDUAL_MIN_EPOCHS,
        )
        oof[va] = result.pred
        best_epochs.append(int(result.best_epoch))
        n_windows.append(int(result.train_windows))
        param_count = int(result.param_count)
        backend = result.backend
        print(
            f"{kind} fold {fold} best_epoch={result.best_epoch} backend={result.backend} val_n={len(va)}",
            flush=True,
        )
        torch = torch_module()
        if torch is not None and torch.cuda.is_available():
            del result
            torch.cuda.empty_cache()
    return SequenceCvResult(
        kind=kind,
        oof=oof,
        best_epochs=best_epochs,
        param_count=int(param_count),
        backend=backend,
        gpu_smoke=bool(gpu_smoke),
        mode=mode,
        n_train_windows=n_windows,
    )
