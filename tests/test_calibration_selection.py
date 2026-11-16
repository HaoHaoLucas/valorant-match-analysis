from __future__ import annotations

import numpy as np
import pandas as pd

from lightgbm.calibrate import CALIBRATION_CANDIDATES, nested_calibrate


def _frame(labels: list[int]) -> pd.DataFrame:
    rows = []
    for fold in (1, 2, 3):
        for offset in range(4):
            rows.append(
                {
                    "validation_fold": fold,
                    "tier": "VCT",
                    "y": labels[(fold - 1) * 4 + offset],
                    "planted": offset % 2,
                    "train_weight": 1.0,
                    "map_id": f"m{fold}",
                    "round_num": offset + 1,
                }
            )
    return pd.DataFrame(rows)


def test_nested_calibration_candidates_share_one_selection_mask():
    frame = _frame([0, 1] * 6)
    raw = np.linspace(0.15, 0.85, len(frame))
    result = nested_calibrate(frame, raw)

    assert set(result["nested_pred"]) == set(CALIBRATION_CANDIDATES)
    assert result["chosen"] in CALIBRATION_CANDIDATES
    mask = result["selection_mask"]
    assert mask.any()
    for pred in result["nested_pred"].values():
        assert np.isfinite(pred[mask]).all()
    # Fold 1 has no earlier OOF data; selection begins at fold 2.
    assert not mask[frame["validation_fold"].to_numpy() == 1].any()


def test_fold_two_calibration_does_not_read_its_own_labels():
    raw = np.linspace(0.12, 0.88, 12)
    first = _frame([0, 1] * 6)
    second = first.copy()
    second.loc[second["validation_fold"] == 2, "y"] = 1 - second.loc[
        second["validation_fold"] == 2, "y"
    ]
    a = nested_calibrate(first, raw)
    b = nested_calibrate(second, raw)
    fold2 = first["validation_fold"].to_numpy() == 2
    for name in CALIBRATION_CANDIDATES:
        np.testing.assert_allclose(a["nested_pred"][name][fold2], b["nested_pred"][name][fold2])
