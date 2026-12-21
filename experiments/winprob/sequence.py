"""Full rolling Set-TCN/GRU, honest tree residual and OOF stacking experiments."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.special import logit

from nn.bridge import numpy_to_torch, torch_module
from nn.config import GRID_MS, NN_SEED, WINDOW_FRAMES
from nn.fusion import nested_logit_fusion
from nn.loop import train_one_fold
from nn.residual import snapshot_numeric_cols
from nn.tensors import SPEED, SPEED_VALID, sampled_weights, speed_stats
from nn.train import plan_fold
from src.lightgbm.protocol import KEYS, file_digest
from src.lightgbm.splits import manifest_group_folds

from .data import BASE, load
from .evaluation import load_prediction, save_prediction
from .sequence_inputs import open_inputs

KINDS = ("set_tcn", "set_tcn21", "set_gru", "residual_mlp", "residual_tcn")


def round_index(frame):
    """Prove fast integer indexing is equivalent to causal time-based gathering."""
    boundaries = frame[KEYS[:2]].ne(frame[KEYS[:2]].shift()).any(axis=1).to_numpy()
    if (
        frame.loc[boundaries, KEYS[:2]].duplicated().any()
        or not np.allclose(frame.t.diff()[~boundaries], GRID_MS, rtol=0, atol=1e-5)
        or not np.allclose(frame.action_ms[boundaries], 0.0)
    ):
        raise ValueError("dense cache requires contiguous one-second rounds from action start")
    return np.cumsum(boundaries, dtype=np.int32) - 1


@dataclass
class DenseCache:
    """Gather only the requested windows, on device. Row zero is dedicated padding."""

    row_round: np.ndarray
    y: np.ndarray
    weights: np.ndarray
    last: np.ndarray
    players: object
    agents: object
    weapons: object
    start: object
    offsets: object
    speed: tuple = (0.0, 1.0)

    @classmethod
    def build(cls, frame, data, device):
        torch = torch_module()
        ids = round_index(frame)
        start = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])[ids]
        offsets = torch.arange(1 - WINDOW_FRAMES, 1, device=device)

        def copy(array, dtype):
            values = torch.zeros((len(array) + 1, *array.shape[1:]), dtype=dtype, device=device)
            for i in range(0, len(array), 16384):
                values[i + 1 : i + 1 + 16384] = numpy_to_torch(array[i : i + 16384], device=device)
            return values

        players, agents, weapons = data
        return cls(
            ids,
            frame.y.to_numpy(np.float32),
            frame.train_weight.to_numpy(float),
            players,
            copy(players, torch.float32),
            copy(agents, torch.uint8),
            copy(weapons, torch.uint8),
            numpy_to_torch(start, device=device),
            offsets,
        )

    def fitted(self, rows):
        weights = self.weights.copy()
        weights[rows] = sampled_weights(self.row_round, self.weights, rows)
        speeds = speed_stats(self.last[rows, :, SPEED], self.last[rows, :, SPEED_VALID])
        return replace(self, speed=speeds, weights=weights)

    def device_windows(self, rows):
        idx = numpy_to_torch(np.asarray(rows, np.int64), device=self.players.device)
        query = idx[:, None] + self.offsets
        valid = query >= self.start[idx, None]
        gather = (query + 1) * valid
        values = self.players[gather]
        mean, std = self.speed
        values[..., SPEED] = (values[..., SPEED] - mean) / std * values[..., SPEED_VALID]
        return values, self.agents[gather].long(), self.weapons[gather].long(), valid


def stack(run, frame, tree, raw, name, reference="enhanced"):
    start = time.perf_counter()
    fusion = nested_logit_fusion(frame, tree, raw)
    # No earlier OOF data exists on fold 1. The passthrough is never scored for selection.
    p = fusion.p_fusion
    first = frame.validation_fold.eq(1).fillna(False).to_numpy(bool)
    p[first] = tree[first]
    trace = [
        {
            "fold": f.fold,
            "n_fit": f.n_train,
            "n_val": f.n_val,
            "coef": f.coef.tolist() if f.coef is not None else None,
            "intercept": f.intercept,
        }
        for f in fusion.traces
    ]
    config = {
        "method": "earlier-vct-logistic",
        "first_fold": "tree",
        "parents": {k: file_digest(run / "oof" / f"{k}.parquet") for k in (reference, name)},
    }
    return save_prediction(
        run,
        f"{reference}_plus_{name}",
        frame,
        p,
        config,
        {"folds": trace, "total_s": time.perf_counter() - start},
        calibrate=False,
    )


class NumericContext:
    """Access the same numeric L3 block as the historical residual experiment."""

    def __init__(self, run):
        from .revival import load_repaired

        _, self.data, _ = load_repaired(run)
        self.names = snapshot_numeric_cols(BASE)
        self.columns = np.array([BASE.index(name) for name in self.names])
        self.shape = len(self.data), len(self.names)

    def __getitem__(self, rows):
        return np.nan_to_num(self.data[np.ix_(rows, self.columns)], nan=0.0).astype(np.float32)


def run_cv(run, artifact, models, batch_size, tree_name="enhanced", with_snapshot=False):
    torch = torch_module()
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("full sequence CV requires a CUDA device")
    device = torch.device("cuda:0")
    if with_snapshot and (tree_name != "v5_enhanced" or any(not k.startswith("residual") for k in models)):
        raise ValueError("numeric context requires a repaired tree and residual models")
    context = NumericContext(run) if with_snapshot else None
    frame = load(run)
    tree = load_prediction(run, tree_name, frame, "raw_p")
    meta, *data = open_inputs(artifact, run, len(frame))
    cache = DenseCache.build(frame, data, device)
    folds = manifest_group_folds(frame)
    print(f"device {torch.cuda.get_device_name(device)}, grid={len(frame):,}", flush=True)
    for kind in models:
        start = time.perf_counter()
        raw = np.full(len(frame), np.nan)
        config = {
            "kind": kind,
            "seed": NN_SEED,
            "batch_size": batch_size,
            "torch": str(torch.__version__),
            "projection": meta["inputs"],
        }
        margins = None
        if context is not None:
            config["numeric_context"] = context.names
            config["inputs"] = {"files": {"repaired.json": file_digest(run / "repaired.json")}}
        if kind.startswith("residual"):
            # No in-sample tree logits. Fit only on rows predicted by an earlier tree.
            margins = logit(np.clip(tree, 1e-6, 1 - 1e-6))
            config.update(
                {
                    "first_fold": "tree",
                    "tree_training": "strictly-earlier-oof",
                    "parents": {tree_name: file_digest(run / "oof" / f"{tree_name}.parquet")},
                }
            )
        trace = []
        for fold, tr, va in folds:
            if margins is not None:
                tr = tr[np.isfinite(margins[tr])]
                if fold == 1:
                    raw[va] = tree[va]
                    trace.append({"fold": 1, "n_fit": 0, "passthrough": True})
                    continue
                if not len(tr) or not np.isfinite(margins[va]).all():
                    raise ValueError("missing honest residual margins")
            plan = plan_fold(frame, tr, va)
            print(f"{kind} fold={fold} train={len(tr):,} validation={len(va):,}", flush=True)
            before = time.perf_counter()
            result = train_one_fold(
                frame,
                cache,
                plan,
                tr,
                kind=kind,
                device=device,
                n_agents=meta["vocab_sizes"][0],
                n_weapons=meta["vocab_sizes"][1],
                seed=NN_SEED,
                batch_size=batch_size,
                z_tree=margins,
                l3=context,
                n_l3=context.shape[1] if context is not None else 0,
            )
            raw[va] = result.pred
            trace.append(
                {
                    "fold": int(fold),
                    "n_fit": len(tr),
                    "n_val": len(va),
                    "train_windows": result.train_windows,
                    "epochs": result.best_epoch,
                    "params": result.param_count,
                    "speed": list(result.speed),
                    "predict_s": result.prediction_seconds,
                    "total_s": time.perf_counter() - before,
                }
            )
            print(trace[-1], flush=True)
        name = f"v5_{kind}" if margins is not None and tree_name == "v5_enhanced" else kind
        if with_snapshot:
            name += "_context"
        save_prediction(
            run, name, frame, raw, config, {"folds": trace, "total_s": time.perf_counter() - start}
        )
        if margins is None:
            stack(run, frame, tree, raw, kind, tree_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--tree-name", choices=["enhanced", "v5_enhanced"], default="enhanced")
    parser.add_argument("--with-snapshot", action="store_true")
    run_cv(**vars(parser.parse_args()))
