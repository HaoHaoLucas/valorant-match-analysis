from pathlib import Path

from fixtures import make_round
from lightgbm.columns import (
    FEATURE_SCHEMA_VERSION,
    FROZEN_L3PLUS_SPEC,
    L3PLUS_EXTRA,
    enhanced_cols,
    l3plus_cols,
    slot_increment_cols,
)
from lightgbm.features import features_at

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PY = ROOT / "src" / "lightgbm" / "train.py"
MAIN_PY = ROOT / "src" / "lightgbm" / "__main__.py"


def test_schema_version_is_4():
    assert FEATURE_SCHEMA_VERSION == 4


def test_l3plus_extra_independent_of_enhanced_and_slots():
    assert L3PLUS_EXTRA == ["is_pistol", "is_anti_eco", "ability_5s", "ms_since_ability"]
    l3 = ["atk_alive", "planted"]
    enh = enhanced_cols(l3)
    plus = l3plus_cols(l3)
    slots = slot_increment_cols()
    for col in L3PLUS_EXTRA:
        assert col not in enh
        assert col not in slots
        assert col in plus
        assert plus.count(col) == 1
    assert plus[: len(l3)] == l3
    for col in slots[:4]:
        assert col in enh
        assert col not in plus


def test_l3plus_frozen_spec():
    assert FROZEN_L3PLUS_SPEC == {
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "learning_rate": 0.03,
        "feature_fraction": 0.7,
    }


def test_l3plus_features_already_in_snapshot_row():
    rnd, replay = make_round()
    freeze = float(rnd["freezetimeEndT"])
    feats = features_at(rnd, replay, freeze + 2_000)
    for col in L3PLUS_EXTRA:
        assert col in feats
    assert feats["is_pistol"] in {0, 1}
    assert feats["is_anti_eco"] in {0, 1}


def test_l3plus_cli_wired_through_train_stage():
    train_src = TRAIN_PY.read_text(encoding="utf-8")
    assert '"l3plus"' in train_src
    assert "run_l3plus" in train_src
    assert "--stage enhanced" in train_src
    main_src = MAIN_PY.read_text(encoding="utf-8")
    assert "train.py" in main_src
    assert 'args.cmd == "train"' in main_src


def test_l3plus_cli_help_lists_stage():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, str(TRAIN_PY), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "l3plus" in proc.stdout
