from pathlib import Path

import pandas as pd

from lightgbm.columns import (
    FEATURE_SCHEMA_VERSION,
    PID_ID_COLS,
    l3plus_cols,
    pid_slots_cols,
)
from lightgbm.map_meta import (
    PAD_ID,
    UNK_ID,
    _attach_pid_sequences,
    freeze_pid_vocab,
    pid_id_map,
)
from lightgbm.splits import DEVELOPMENT, LOCKED_REPORT_ONLY

AGENT_COLS = [f"atk_alive_id_{i}" for i in range(1, 6)] + [f"def_alive_id_{i}" for i in range(1, 6)]

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PY = ROOT / "src" / "lightgbm" / "train.py"


def test_schema_is_4_for_pid_rebuild():
    assert FEATURE_SCHEMA_VERSION == 4


def test_pid_slots_keep_agent_columns():
    l3 = ["atk_alive"] + list(AGENT_COLS)
    plus = l3plus_cols(l3)
    stacked = pid_slots_cols(l3)
    for col in AGENT_COLS:
        assert col in stacked
        assert col in plus
    for col in PID_ID_COLS:
        assert col in stacked
        assert col not in plus
    assert stacked[: len(plus)] == plus


def test_pid_vocab_unk_and_pad(tmp_path: Path):
    mapping = pid_id_map(["100", "200"])
    assert mapping["100"] == 2
    assert mapping["200"] == 3
    assert UNK_ID == 1
    assert PAD_ID == 0
    assert "999" not in mapping

    frame = pd.DataFrame(
        {
            "atk_pid_1": ["100", "999", ""],
            "atk_alive_id_1": [2, 2, 2],
            "def_pid_1": ["200", "200", "200"],
        }
    )
    _attach_pid_sequences(frame, ["100", "200"])
    assert int(frame.loc[0, "atk_pid_id_1"]) == 2
    assert int(frame.loc[1, "atk_pid_id_1"]) == UNK_ID
    assert int(frame.loc[2, "atk_pid_id_1"]) == PAD_ID
    assert int(frame.loc[0, "def_pid_id_1"]) == 3
    assert "atk_alive_id_1" in frame.columns
    assert int(frame.loc[0, "atk_alive_id_1"]) == 2
    for col in ("atk_pid_id_1", "def_pid_id_1"):
        assert str(frame[col].dtype) == "category"


def test_freeze_pid_skips_locked_series(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "series_id": ["1", "1", "9"],
            "atk_pid_1": ["111", "111", "999"],
            "def_pid_1": ["222", "222", "888"],
        }
    )
    manifest = {
        "series": [
            {"series_id": "1", "role": DEVELOPMENT},
            {"series_id": "9", "role": LOCKED_REPORT_ONLY},
        ]
    }
    dest = tmp_path / "pid_pool.json"
    pool = freeze_pid_vocab(manifest, frame=frame, pid_path=dest)
    assert "111" in pool
    assert "222" in pool
    assert "999" not in pool
    assert "888" not in pool
    _attach_pid_sequences(frame, pool)
    assert int(frame.loc[2, "atk_pid_id_1"]) == UNK_ID
    assert int(frame.loc[0, "atk_pid_id_1"]) != UNK_ID


def test_dead_slot_keeps_pid_id():
    mapping = pid_id_map(["5"])
    frame = pd.DataFrame({"def_pid_4": ["5"], "def_alive_id_4": [4], "def_hp_4": [0.0]})
    _attach_pid_sequences(frame, ["5"])
    assert int(frame.loc[0, "def_pid_id_4"]) == mapping["5"]
    assert int(frame.loc[0, "def_pid_id_4"]) != PAD_ID
    assert "def_alive_id_4" in frame.columns


def test_pid_slots_cli_wired():
    src = TRAIN_PY.read_text(encoding="utf-8")
    assert '"pid-slots"' in src
    assert "run_pid_slots" in src
