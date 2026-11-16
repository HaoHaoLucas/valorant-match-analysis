from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lightgbm.metrics import slice_scores
from lightgbm.slice_report import nested_vct_sel_mask, paired_diffs
from lightgbm.splits import DEVELOPMENT, LOCKED_REPORT_ONLY


def _frame(n: int = 8) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "map_id": ["m1"] * n,
            "round_num": [1, 1, 2, 2, 2, 13, 3, 3],
            "t": list(range(n)),
            "y": [1, 1, 0, 0, 1, 1, 0, 1],
            "atk_alive": [5, 5, 5, 4, 5, 5, 5, 5],
            "def_alive": [5, 5, 5, 5, 5, 5, 5, 5],
            "planted": [0, 1, 0, 0, 0, 0, 0, 0],
            "is_pistol": [1, 1, 0, 0, 0, 1, 0, 0],
            "is_anti_eco": [0, 0, 1, 1, 1, 0, 0, 0],
            "action_ms": [0, 1000, 30000, 30000, 60000, 1000, 1000, 4000],
            "is_main_eval": [True] * n,
            "terminal_t": [5000] * n,
            "map": ["ascent"] * n,
            "train_weight": [1.0] * n,
            "tier": ["VCT"] * n,
            "fold": [2] * n,
            "role": [DEVELOPMENT] * n,
        }
    )


def test_slice_scores_includes_anti_eco():
    frame = _frame()
    frame.loc[7, "action_ms"] = 100_000
    p = np.linspace(0.2, 0.8, len(frame))
    scores = slice_scores(frame, p)
    assert scores["anti_eco"]["n"] == 3
    assert scores["pistol"]["n"] == 3
    assert scores["planted"]["n"] == 1
    assert scores["5v5_unplanted"]["n"] == 6
    assert scores["action_100s"]["n"] == 1


def test_nested_sel_drops_fold1_vcl_and_locked():
    frame = _frame()
    frame.loc[0, "fold"] = 1
    frame.loc[1, "tier"] = "VCL"
    frame.loc[2, "role"] = LOCKED_REPORT_ONLY
    p = np.ones(len(frame)) * 0.4
    p[3] = np.nan
    mask = nested_vct_sel_mask(frame, p)
    # rows 0 fold1, 1 VCL, 2 locked, 3 nan p → dropped; 4–7 kept
    assert mask.tolist() == [False, False, False, False, True, True, True, True]


def test_paired_diffs_enhanced_minus_l3():
    frame = _frame()
    p_a = np.full(len(frame), 0.9)
    p_b = np.full(len(frame), 0.5)
    enh = slice_scores(frame, p_a)
    l3 = slice_scores(frame, p_b)
    diffs = paired_diffs(enh, l3)
    assert diffs["overall"]["n"] == len(frame)
    assert diffs["anti_eco"]["n"] == 3
    assert diffs["overall"]["brier_round_macro"] == pytest.approx(
        enh["overall"]["brier_round_macro"] - l3["overall"]["brier_round_macro"]
    )
