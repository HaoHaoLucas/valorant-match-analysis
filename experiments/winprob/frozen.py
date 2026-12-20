"""Fit one selected RIB candidate on the development prefix and serialize its full predictor."""

from __future__ import annotations

import gc
from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.special import expit

from src.lightgbm.calibrate import fit_production_calibrator
from src.lightgbm.metrics import clip_p
from src.lightgbm.protocol import file_digest
from src.lightgbm.splits import inner_early_stop_indices

from .ablation import Recipe, matrix, recipe_for
from .data import BASE, read
from .ensemble import POST_MODEL, route, tree_config, validate_group, validate_route
from .evaluation import load_prediction
from .inference import frozen_margin, project
from .mixture import apply_slopes, phase_codes
from .replay import catalog, checked_inputs, path_for
from .revival import load_repaired
from .tree import fit, probability


def calibrator(name, frame, raw):
    if name == "raw":
        return {"kind": "raw"}
    if name not in ("beta", "blend_beta_0.5"):
        raise ValueError("unknown production calibration")
    take = frame.tier.eq("VCT").to_numpy() & np.isfinite(raw)
    fitted = fit_production_calibrator(
        name,
        raw[take],
        frame.y.to_numpy(float)[take],
        frame.planted.to_numpy(int)[take],
        frame.train_weight.to_numpy(float)[take],
    )
    lr = fitted.lr if name == "beta" else fitted.beta.lr
    encoded = {"kind": name, "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    np.testing.assert_allclose(calibrate(encoded, raw[take]), fitted.predict(raw[take]), atol=1e-12, rtol=0.0)
    return encoded


def calibrate(spec, p):
    if spec["kind"] == "raw":
        return p
    if spec["kind"] not in ("beta", "blend_beta_0.5"):
        raise ValueError("unsupported calibration")
    q = clip_p(p)
    a, b = spec["coef"]
    beta = expit(a * np.log(q) + b * np.log(1 - q) + spec["intercept"])
    return beta if spec["kind"] == "beta" else 0.5 * (p + beta)


def tree_spec(run, name, frame, base, meta, *, threads):
    from src.lightgbm import train as trainer

    info = read(run / "results" / f"{name}.json")
    cfg = info["config"]
    recipe = recipe_for(run, name)
    if not tree_config(name, cfg) or len(cfg["settings"]) != 3 or cfg["lightgbm"] != trainer.lgb.__version__:
        raise ValueError("expected a repaired, three-seed RIB-only experiment")
    raw = load_prediction(run, name, frame, "raw_p")
    train = np.arange(len(frame))
    prefix, tail, _ = inner_early_stop_indices(frame[["start_date"]], train)
    models, iterations = [], []
    weights, y = frame.train_weight.to_numpy(float), frame.y.to_numpy(float)
    with matrix(run, base, recipe) as (x, columns, offset, files):
        files["repaired.json"] = file_digest(run / "repaired.json")
        if (
            cfg["inputs"]["files"] != files
            or cfg["columns"] != columns
            or cfg["init_score"] != (offset is not None)
        ):
            raise ValueError("refit input differs from development experiment")
        cats = [i for i, col in enumerate(columns) if col in meta["categories"]]
        for params in cfg["settings"]:
            model, count = fit(
                x, y, weights, cats, train, prefix, tail, {**params, "num_threads": threads}, offset
            )
            encoded = model.model_to_string(num_iteration=count)
            probe = np.linspace(0, len(frame) - 1, 1024, dtype=int)
            init = None if offset is None else offset[probe]
            restored = trainer.lgb.Booster(model_str=encoded)
            np.testing.assert_allclose(
                probability(model, x[probe], init, threads=threads),
                probability(restored, x[probe], init, threads=threads),
                rtol=0.0,
                atol=1e-12,
            )
            iterations.append(count)
            models.append(encoded)
            print(f"{name} seed {len(models) - 1} refit and reloaded at iteration {count}", flush=True)
            del model, restored
            gc.collect()
    return {
        "model": name,
        "oof_sha256": info["oof_sha256"],
        "recipe": asdict(recipe),
        "columns": columns,
        "iterations": iterations,
        "models": models,
        "calibration": calibrator(info["calibrator"], frame, raw),
    }


def refit(run, name, threads):
    frame, base, meta = load_repaired(run)
    info = read(run / "results" / f"{name}.json")
    cfg = info["config"]
    fuse = cfg.get("method") == "phase_prior"
    if fuse:
        if cfg["source"] != "rib":
            raise ValueError("only RIB priors may enter a RIB blind evaluation")
        load_prediction(run, name, frame)
    group = validate_group(name, cfg)
    members = cfg["components"] if group else [cfg["base"] if fuse else name]
    routed = validate_route(name, cfg)
    if routed:
        from .evaluation import deployed_oof

        members = [POST_MODEL]
        projected = route(
            frame.planted, deployed_oof(run, "enhanced", frame), deployed_oof(run, POST_MODEL, frame)
        )
        np.testing.assert_allclose(
            projected, load_prediction(run, name, frame, "raw_p"), rtol=0.0, atol=1e-12, equal_nan=True
        )
    if group:
        raw = load_prediction(run, name, frame, "raw_p")
        expected = np.mean([load_prediction(run, parent, frame, "raw_p") for parent in members], axis=0)
        np.testing.assert_allclose(raw, expected, rtol=0.0, atol=1e-12, equal_nan=True)
    specs = [tree_spec(run, parent, frame, base, meta, threads=threads) for parent in members]
    calibration = calibrator(info["calibrator"], frame, raw) if group else specs[0]["calibration"]
    payload = {
        "model": name,
        "trees": specs,
        "calibration": calibration,
        "categories": meta["categories"],
        "postplant_only": routed,
        "development_series": int(frame.series_id.nunique()),
        "rows": len(frame),
        "n_rounds": meta["rounds"],
        "last_training_day": str(frame.start_date.max().date()),
        "oof_sha256": info["oof_sha256"],
        "prior": None,
        "fusion": None,
    }
    if any(spec["recipe"]["prior"] for spec in specs) or fuse:
        prior = read(run / "prior" / "rib.json")
        if (
            prior["input"] != file_digest(run / "rib" / "inputs.json")
            or prior["source"] != "rib"
            or prior["sha256"] != file_digest(run / "prior/rib.npy")
        ):
            raise ValueError("prior mismatch")
        payload["prior"] = {k: prior["fit"][k] for k in ("coef", "intercept")}
    if fuse:
        payload["fusion"] = cfg["final_slopes"]
    return payload


class Predictor:
    def __init__(self, payload, artifact, history, threads=4):
        from src.lightgbm.train import lgb, load_booster_bundle

        self.reference = load_booster_bundle(artifact / "models" / "enhanced.pkl")
        if (
            self.reference["cols"] != BASE
            or len(self.reference["boosters"]) != 3
            or self.reference.get("calibrator") != "raw"
            or len(self.reference["best_iters"]) != 3
        ):
            raise ValueError("unexpected published control")
        self.members = []
        for spec in payload["trees"]:
            models = [lgb.Booster(model_str=s) for s in spec["models"]]
            if len(models) != 3 or any(m.num_feature() != len(spec["columns"]) for m in models):
                raise ValueError("invalid candidate weights")
            self.members.append((Recipe(**spec["recipe"]), spec["columns"], models))
        if len(self.members) not in (1, 3):
            raise ValueError("invalid candidate model count")
        self.calibration = payload["calibration"]
        self.postplant_only = payload.get("postplant_only", False)
        self.prior = payload["prior"]
        self.fusion = payload["fusion"]
        self.history = history
        self.threads = threads

    def default(self, inputs):
        raw = np.mean(
            [
                model.predict(inputs.base, num_iteration=it, num_threads=self.threads)
                for model, it in zip(self.reference["boosters"], self.reference["best_iters"])
            ],
            axis=0,
        )
        cal = self.reference.get("cal") or self.reference.get("iso")
        return raw if cal is None else cal.predict(raw)

    def candidate(self, inputs):
        prior = None
        if self.prior:
            prior = frozen_margin(inputs.rows, inputs.record, self.history, self.prior)
        predictions = []
        for recipe, columns, models in self.members:
            x, offset = inputs.matrix(recipe, columns, prior)
            predictions.append(
                np.mean([probability(m, x, offset, threads=self.threads) for m in models], axis=0)
            )
        raw = np.mean(predictions, axis=0)
        if self.fusion is not None:
            return apply_slopes(raw, prior, phase_codes(inputs.rows), self.fusion)
        output = calibrate(self.calibration, raw)
        return route(inputs.rows.planted, self.default(inputs), output) if self.postplant_only else output


def development_probe(run, rib, artifact, payload, threads):
    """Prove serving parity and exercise the saved predictor without opening a blind map."""
    from src.lightgbm.train import predict_ensemble

    history = read(run / "rib/history.json")
    # Use a map with a revival so the original and repaired paths both execute.
    revivals = pd.read_parquet(run / "revivals.parquet", columns=["map_id"])
    inputs = checked_inputs(run)
    mid = str(revivals.map_id.iloc[0]) if len(revivals) else sorted(inputs["maps"])[0]
    entry = catalog(rib)[mid]
    path = path_for(rib, entry)
    if file_digest(path) != inputs["maps"][mid]:
        raise ValueError("development probe changed")
    data = project(entry, read(path)["replayData"], artifact, payload["categories"])
    past = [row for row in history if row["result"]["start_date"] < data.record.start_date]
    engine = Predictor(payload, artifact, past, threads)
    provider_input = pd.DataFrame(data.base.copy(), columns=BASE)
    for column, vocabulary in payload["categories"].items():
        codes = provider_input[column].fillna(-1).astype(int)
        provider_input[column] = pd.Categorical.from_codes(codes, categories=vocabulary)
    provider_input["y"] = data.rows.y.to_numpy()
    reference = predict_ensemble(engine.reference, provider_input)[1]
    control = engine.default(data)
    np.testing.assert_allclose(control, reference, atol=1e-12, rtol=0.0)
    pred = engine.candidate(data)
    if pred.shape != control.shape or not ((pred >= 0) & (pred <= 1)).all():
        raise ValueError("reloaded predictor produced incomplete probabilities")
    # The target is used only to score downstream. Neither predictor may inspect it.
    data.rows["y"] = 1 - data.rows["y"]
    np.testing.assert_array_equal(engine.candidate(data), pred)
    np.testing.assert_array_equal(engine.default(data), control)
    return {
        "map_id": mid,
        "ticks": len(pred),
        "split": "development",
        "labels_ignored": True,
        "reference_max_abs_error": float(np.max(np.abs(control - reference))),
    }
