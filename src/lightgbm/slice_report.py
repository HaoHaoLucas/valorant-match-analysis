"""Read-only nested VCT slice report for two named OOF candidates.

Uses frozen split_manifest + mix alpha_0.25 nested-beta p. Does not peek
locked / dev_future as holdout. Writes only slice_report.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from .calibrate import SELECTION_FOLDS_MIN
    from .columns import FEATURE_SCHEMA_VERSION, OOF_DIR, OUT_DIR, PARQUET, SPLIT_MANIFEST
    from .metrics import slice_scores
    from .splits import DEVELOPMENT, EXCLUDED_ROLES
except ImportError:
    from calibrate import SELECTION_FOLDS_MIN
    from columns import FEATURE_SCHEMA_VERSION, OOF_DIR, OUT_DIR, PARQUET, SPLIT_MANIFEST
    from metrics import slice_scores
    from splits import DEVELOPMENT, EXCLUDED_ROLES

FROZEN_MIX = "alpha_0.25"
SLICE_REPORT_PATH = OUT_DIR / "slice_report.json"
FOCUS_SLICES = (
    "overall",
    "5v5_unplanted",
    "planted",
    "pistol",
    "action_100s",
    "anti_eco",
    "near_terminal",
)
SCORE_KEYS = (
    "brier_time_micro",
    "brier_round_macro",
    "brier_round_weighted",
    "logloss",
    "ece",
)
SNAP_COLS = [
    "map_id",
    "round_num",
    "t",
    "atk_alive",
    "def_alive",
    "planted",
    "is_pistol",
    "is_anti_eco",
    "is_main_eval",
    "terminal_t",
    "map",
    "action_ms",
    "train_weight",
    "sample_kind",
]
OOF_COLS = [
    "map_id",
    "round_num",
    "t",
    "fold",
    "y",
    "series_id",
    "tier",
    "nested_calibrated_p",
]


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (float, np.floating)) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def _load_manifest_roles(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    roles = {str(row["series_id"]): str(row["role"]) for row in payload.get("series") or []}
    return payload, roles


def _load_aligned_oof(candidate_path: Path, reference_path: Path) -> pd.DataFrame:
    keys = ["map_id", "round_num", "t"]
    candidate = pd.read_parquet(candidate_path, columns=OOF_COLS)
    reference = pd.read_parquet(reference_path, columns=OOF_COLS)
    merged = candidate.merge(reference, on=keys, how="inner", suffixes=("_candidate", "_reference"))
    if merged.empty:
        raise ValueError("candidate and reference OOF have no overlapping (map_id, round_num, t)")
    merged["y"] = merged["y_candidate"].to_numpy(dtype=float)
    merged["fold"] = merged["fold_candidate"]
    merged["tier"] = merged["tier_candidate"].astype(str)
    merged["series_id"] = merged["series_id_candidate"].astype(str)
    merged["candidate_p"] = merged["nested_calibrated_p_candidate"].to_numpy(dtype=float)
    merged["reference_p"] = merged["nested_calibrated_p_reference"].to_numpy(dtype=float)
    return merged[
        ["map_id", "round_num", "t", "y", "fold", "tier", "series_id", "candidate_p", "reference_p"]
    ].copy()


def _load_snapshot_masks() -> pd.DataFrame:
    snap = pd.read_parquet(PARQUET, columns=SNAP_COLS)
    needed = ["is_pistol", "is_anti_eco", "planted", "atk_alive", "def_alive", "map"]
    absent = [c for c in needed if c not in snap.columns]
    if absent:
        raise SystemExit(f"snapshots.parquet missing {absent}; cannot build slice report")
    snap = snap[snap["is_main_eval"]].copy()
    snap = snap[snap["sample_kind"] != "event"].copy()
    return snap.drop_duplicates(subset=["map_id", "round_num", "t"], keep="first")


def nested_vct_sel_mask(frame: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    """Folds 2–5, VCT, finite nested p, development role only."""
    folds = frame["fold"] if "fold" in frame.columns else frame["validation_fold"]
    fold_ok = folds.fillna(0).astype(int).to_numpy() >= int(SELECTION_FOLDS_MIN)
    tier = frame["tier"].astype(str).to_numpy()
    finite = np.isfinite(np.asarray(p, dtype=float))
    role_ok = np.ones(len(frame), dtype=bool)
    if "role" in frame.columns:
        role = frame["role"].astype(str)
        role_ok = role.eq(DEVELOPMENT).to_numpy()
        if role.isin(list(EXCLUDED_ROLES)).any():
            # Explicitly drop locked/holdout even if they somehow appear in OOF.
            role_ok = role_ok & ~role.isin(list(EXCLUDED_ROLES)).to_numpy()
    return fold_ok & (tier == "VCT") & finite & role_ok


def _pack_diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    n = int(a.get("n") or 0)
    if n == 0 or int(b.get("n") or 0) == 0:
        return {"n": n}
    out: dict[str, Any] = {"n": n}
    for key in SCORE_KEYS:
        if key in a and key in b and a[key] is not None and b[key] is not None:
            out[key] = float(a[key]) - float(b[key])
    return out


def paired_diffs(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """candidate minus reference on shared slice packs. Negative means candidate is better."""
    out: dict[str, Any] = {}
    for key, aval in candidate.items():
        bval = reference.get(key)
        if key in {"by_map", "by_tier"} and isinstance(aval, dict):
            nested: dict[str, Any] = {}
            bmap = bval if isinstance(bval, dict) else {}
            for name, pack in aval.items():
                nested[str(name)] = _pack_diff(pack, bmap.get(name) or {})
            out[key] = nested
            continue
        if isinstance(aval, dict):
            out[key] = _pack_diff(aval, bval if isinstance(bval, dict) else {})
    return out


def _headline(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    diffs: dict[str, Any],
    *,
    candidate_id: str,
    reference_id: str,
) -> dict[str, Any]:
    keys = list(FOCUS_SLICES) + ["by_map"]
    out: dict[str, Any] = {}
    for key in keys:
        if key == "by_map":
            out[key] = {
                name: {
                    "candidate": (candidate.get("by_map") or {}).get(name),
                    "reference": (reference.get("by_map") or {}).get(name),
                    "diff": (diffs.get("by_map") or {}).get(name),
                }
                for name in (candidate.get("by_map") or {})
            }
            continue
        out[key] = {
            "candidate": candidate.get(key),
            "reference": reference.get(key),
            "diff": diffs.get(key),
        }
    out["candidate_id"] = candidate_id
    out["reference_id"] = reference_id
    return out


def build_report(candidate_id: str = "enhanced", reference_id: str = "l3") -> dict[str, Any]:
    if not candidate_id or not reference_id or candidate_id == reference_id:
        raise ValueError("candidate and reference must be distinct non-empty model IDs")
    if not SPLIT_MANIFEST.exists():
        raise SystemExit(f"missing {SPLIT_MANIFEST}")
    candidate_path = OOF_DIR / f"{candidate_id}.parquet"
    reference_path = OOF_DIR / f"{reference_id}.parquet"
    for path in (candidate_path, reference_path, PARQUET):
        if not path.exists():
            raise SystemExit(f"missing {path}")

    manifest, roles = _load_manifest_roles(SPLIT_MANIFEST)
    oof = _load_aligned_oof(candidate_path, reference_path)
    oof["role"] = oof["series_id"].map(roles)

    snap = _load_snapshot_masks()
    keys = ["map_id", "round_num", "t"]
    frame = oof.merge(snap, on=keys, how="inner")
    if frame.empty:
        raise ValueError("OOF did not align to snapshot mask columns")

    p_candidate = frame["candidate_p"].to_numpy(dtype=float)
    p_reference = frame["reference_p"].to_numpy(dtype=float)
    sel = nested_vct_sel_mask(frame, p_candidate) & nested_vct_sel_mask(frame, p_reference)
    n_locked = int(frame["role"].isin(list(EXCLUDED_ROLES)).sum()) if "role" in frame.columns else 0
    if n_locked and bool((sel & frame["role"].isin(list(EXCLUDED_ROLES)).to_numpy()).any()):
        raise RuntimeError("selection mask includes locked/holdout rows")

    body = frame.loc[sel].copy()
    if body.empty:
        raise ValueError("nested VCT _sel is empty")
    p_candidate_sel = p_candidate[sel]
    p_reference_sel = p_reference[sel]

    candidate_slices = slice_scores(body, p_candidate_sel)
    reference_slices = slice_scores(body, p_reference_sel)
    diffs = paired_diffs(candidate_slices, reference_slices)

    return {
        "protocol": {
            "split_manifest": str(SPLIT_MANIFEST),
            "split_manifest_version": manifest.get("schema_version"),
            "cutoff_date": manifest.get("cutoff_date"),
            "n_folds": manifest.get("n_folds"),
            "mix": FROZEN_MIX,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "selection": "nested_beta_vct_fold_2_5",
            "selection_folds_min": int(SELECTION_FOLDS_MIN),
            "locked_peeked": False,
            "deploy_calibrated_p_for_selection": False,
        },
        "inputs": {
            "candidate_oof": str(candidate_path),
            "reference_oof": str(reference_path),
            "snapshots": str(PARQUET),
        },
        "candidate_id": candidate_id,
        "reference_id": reference_id,
        "n_aligned": int(len(frame)),
        "n_sel": int(sel.sum()),
        "n_locked_in_oof": n_locked,
        "n_sel_series": int(body["series_id"].nunique()),
        "candidate": candidate_slices,
        "reference": reference_slices,
        "paired_diff_candidate_minus_reference": diffs,
        "headline": _headline(
            candidate_slices,
            reference_slices,
            diffs,
            candidate_id=candidate_id,
            reference_id=reference_id,
        ),
    }


def run(
    path: Path | None = None,
    *,
    candidate_id: str = "enhanced",
    reference_id: str = "l3",
) -> dict[str, Any]:
    payload = build_report(candidate_id=candidate_id, reference_id=reference_id)
    out = path or SLICE_REPORT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    payload["_path"] = str(out)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Write nested VCT OOF slice scores for two model candidates")
    parser.add_argument("--candidate", default="enhanced")
    parser.add_argument("--reference", default="l3")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = run(args.out, candidate_id=args.candidate, reference_id=args.reference)
    head = payload["headline"]
    summary = {
        "path": payload["_path"],
        "n_sel": payload["n_sel"],
        "mix": FROZEN_MIX,
        "candidate": payload["candidate_id"],
        "reference": payload["reference_id"],
        "overall": {
            "candidate": (head["overall"]["candidate"] or {}).get("brier_round_macro"),
            "reference": (head["overall"]["reference"] or {}).get("brier_round_macro"),
            "diff": (head["overall"]["diff"] or {}).get("brier_round_macro"),
        },
        "pistol": {
            "candidate": (head["pistol"]["candidate"] or {}).get("brier_round_macro"),
            "reference": (head["pistol"]["reference"] or {}).get("brier_round_macro"),
            "diff": (head["pistol"]["diff"] or {}).get("brier_round_macro"),
        },
        "anti_eco": {
            "candidate": (head["anti_eco"]["candidate"] or {}).get("brier_round_macro"),
            "reference": (head["anti_eco"]["reference"] or {}).get("brier_round_macro"),
            "diff": (head["anti_eco"]["diff"] or {}).get("brier_round_macro"),
        },
        "planted": {
            "candidate": (head["planted"]["candidate"] or {}).get("brier_round_macro"),
            "reference": (head["planted"]["reference"] or {}).get("brier_round_macro"),
            "diff": (head["planted"]["diff"] or {}).get("brier_round_macro"),
        },
        "5v5_unplanted": {
            "candidate": (head["5v5_unplanted"]["candidate"] or {}).get("brier_round_macro"),
            "reference": (head["5v5_unplanted"]["reference"] or {}).get("brier_round_macro"),
            "diff": (head["5v5_unplanted"]["diff"] or {}).get("brier_round_macro"),
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
