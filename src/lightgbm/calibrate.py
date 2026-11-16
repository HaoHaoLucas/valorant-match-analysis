"""Calibration methods with nested (cross-fitted) scoring."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

try:
    from .metrics import clip_p, score_pack
except ImportError:
    from metrics import clip_p, score_pack


CalibFactory = Callable[[], Any]


class IdentityCalibrator:
    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> IdentityCalibrator:
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(p, dtype=float)


class PlattCalibrator:
    def __init__(self) -> None:
        self.lr = LogisticRegression(solver="lbfgs", max_iter=1000)

    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> PlattCalibrator:
        x = clip_p(p).reshape(-1, 1)
        self.lr.fit(x, np.asarray(y, dtype=int), sample_weight=sample_weight)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        x = clip_p(p).reshape(-1, 1)
        return self.lr.predict_proba(x)[:, 1]


class BetaCalibrator:
    """Kull et al. beta calibration: logit(p') = a log(p) + b log(1-p) + c."""

    def __init__(self) -> None:
        self.lr = LogisticRegression(solver="lbfgs", max_iter=1000)

    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> BetaCalibrator:
        p = clip_p(p)
        x = np.column_stack([np.log(p), np.log(1.0 - p)])
        self.lr.fit(x, np.asarray(y, dtype=int), sample_weight=sample_weight)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = clip_p(p)
        x = np.column_stack([np.log(p), np.log(1.0 - p)])
        return self.lr.predict_proba(x)[:, 1]


class BlendBetaCalibrator:
    """Conservative calibration: average raw probabilities with beta calibration."""

    def __init__(self) -> None:
        self.beta = BetaCalibrator()

    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> BlendBetaCalibrator:
        self.beta.fit(p, y, sample_weight)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        return 0.5 * p + 0.5 * self.beta.predict(p)


class IsotonicCalibrator:
    def __init__(self) -> None:
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)

    def fit(self, p: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> IsotonicCalibrator:
        self.iso.fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float), sample_weight=sample_weight)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.iso.predict(np.asarray(p, dtype=float))


class SplitPlantCalibrator:
    """Separate calibrators for unplanted vs planted rows."""

    def __init__(self, factory: CalibFactory) -> None:
        self.unplanted = factory()
        self.planted = factory()
        self._has_u = False
        self._has_p = False

    def fit(
        self,
        p: np.ndarray,
        y: np.ndarray,
        planted: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> SplitPlantCalibrator:
        p = np.asarray(p, dtype=float)
        y = np.asarray(y, dtype=float)
        planted = np.asarray(planted, dtype=int) == 1
        w = sample_weight
        mask_u = ~planted
        mask_p = planted
        self._has_u = bool(mask_u.any())
        self._has_p = bool(mask_p.any())
        if self._has_u:
            self.unplanted.fit(p[mask_u], y[mask_u], None if w is None else w[mask_u])
        if self._has_p:
            self.planted.fit(p[mask_p], y[mask_p], None if w is None else w[mask_p])
        return self

    def predict(self, p: np.ndarray, planted: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        planted = np.asarray(planted, dtype=int) == 1
        out = np.array(p, dtype=float, copy=True)
        if self._has_u and (~planted).any():
            out[~planted] = self.unplanted.predict(p[~planted])
        if self._has_p and planted.any():
            out[planted] = self.planted.predict(p[planted])
        return out


CALIBRATORS: dict[str, CalibFactory] = {
    "raw": IdentityCalibrator,
    "platt": PlattCalibrator,
    "beta": BetaCalibrator,
    "blend_beta_0.5": BlendBetaCalibrator,
    "isotonic": IsotonicCalibrator,
}


def predict_calibrator(cal: Any, p: np.ndarray, planted: np.ndarray) -> np.ndarray:
    if isinstance(cal, SplitPlantCalibrator):
        return cal.predict(p, planted)
    return cal.predict(p)


CALIBRATION_CANDIDATES = ("raw", "beta", "blend_beta_0.5")
DEV_CALIBRATOR = "beta"  # Legacy default for callers that do not run selection.
SELECTION_FOLDS_MIN = 2


def nested_calibrate(
    frame,
    oof: np.ndarray,
    *,
    selection_tier: str = "VCT",
) -> dict[str, Any]:
    """Compare rolling calibration candidates using only earlier VCT OOF folds.

    Every candidate scores precisely the same later-fold rows.  This makes the
    choice a fair OOF comparison rather than an artefact of availability.
    """
    if "validation_fold" not in frame.columns:
        raise ValueError("nested calibration requires validation_fold from split_manifest")
    oof = np.asarray(oof, dtype=float)
    if len(oof) != len(frame):
        raise ValueError("oof length must match frame")
    y = frame["y"].to_numpy(dtype=float)
    planted = frame["planted"].to_numpy(dtype=int)
    w = frame["train_weight"].to_numpy(dtype=float) if "train_weight" in frame.columns else None
    try:
        from .splits import infer_tier
    except ImportError:
        from splits import infer_tier

    tier = infer_tier(frame).astype(str).to_numpy()
    fold_values = frame["validation_fold"]
    folds = sorted(int(v) for v in fold_values.dropna().unique())
    nested_pred = {name: np.full(len(frame), np.nan, dtype=float) for name in CALIBRATION_CANDIDATES}
    seen = np.zeros(len(frame), dtype=bool)
    calibration_folds: list[int] = []
    for fold in folds:
        earlier = (fold_values < fold).fillna(False).to_numpy(dtype=bool)
        is_va = (fold_values == fold).fillna(False).to_numpy(dtype=bool)
        finite = np.isfinite(oof)
        tr = np.flatnonzero(earlier & finite & (tier == "VCT"))
        va = np.flatnonzero(is_va & finite)
        if len(va) == 0 or len(tr) == 0:
            continue
        beta = BetaCalibrator().fit(oof[tr], y[tr], None if w is None else w[tr])
        beta_p = predict_calibrator(beta, oof[va], planted[va])
        nested_pred["raw"][va] = oof[va]
        nested_pred["beta"][va] = beta_p
        nested_pred["blend_beta_0.5"][va] = 0.5 * oof[va] + 0.5 * beta_p
        seen[va] = True
        calibration_folds.append(fold)

    if not seen.any():
        raise ValueError("rolling calibration produced no validation predictions")

    # `seen` is shared by construction. Keep the explicit all-candidate check
    # so future candidate additions cannot silently change the sample.
    common = seen.copy()
    for pred in nested_pred.values():
        common &= np.isfinite(pred)
    sel_mask = common & (tier == selection_tier)
    fold_ok = fold_values.fillna(0).astype(int).to_numpy() >= SELECTION_FOLDS_MIN
    sel_mask = sel_mask & fold_ok
    if not sel_mask.any():
        raise ValueError(
            f"no {selection_tier} nested-beta rows on folds {SELECTION_FOLDS_MIN}+ for selection"
        )
    sel_frame = frame.loc[sel_mask]
    scores: dict[str, Any] = {}
    for name, pred in nested_pred.items():
        packs: dict[str, Any] = {"overall": score_pack(frame.loc[common], pred[common])}
        for label in sorted(pd_unique_tiers(tier)):
            mask = common & (tier == label)
            if mask.any():
                packs[label] = score_pack(frame.loc[mask], pred[mask])
        packs["selection"] = score_pack(sel_frame, pred[sel_mask])
        scores[name] = packs
    # Prefer raw on exact ties: calibration must earn its complexity.
    chosen = min(
        CALIBRATION_CANDIDATES,
        key=lambda name: (float(scores[name]["selection"]["brier_round_macro"]), CALIBRATION_CANDIDATES.index(name)),
    )
    selection_pack = scores[chosen]["selection"]
    return {
        "nested_scores": scores,
        "chosen": chosen,
        "selection_scope": selection_tier,
        "selection_brier": float(selection_pack["brier_round_macro"]),
        "nested_pred": nested_pred,
        "seen": common,
        "selection_mask": sel_mask,
        "calibration_folds": calibration_folds,
    }


def pd_unique_tiers(tier: np.ndarray) -> list[str]:
    return sorted({str(v) for v in tier if str(v)})


def fit_production_calibrator(name: str, p: np.ndarray, y: np.ndarray, planted: np.ndarray, w: np.ndarray | None):
    if name == "isotonic_split":
        cal = SplitPlantCalibrator(IsotonicCalibrator)
        return cal.fit(p, y, planted, w)
    factory = CALIBRATORS[name]
    return factory().fit(p, y, w)
