import json
from pathlib import Path

import pandas as pd

from lightgbm.columns import (
    FEATURE_SCHEMA_VERSION,
    SCOREPLUS_EXTRA,
    TEAM_PRIOR_COLS,
    l3plus_cols,
    scoreplus_cols,
    team_prior_cols,
)
from lightgbm.identity import (
    attach_scoreplus,
    attach_team_priors,
    derive_score_flags,
    encode_team_name,
    load_catalog_teams,
    side_team_names,
    team_id_map,
)
from lightgbm.map_meta import UNK_ID

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PY = ROOT / "src" / "lightgbm" / "train.py"


def test_schema_version_is_4():
    assert FEATURE_SCHEMA_VERSION == 4


def test_score_flags_regulation_and_ot():
    opening = derive_score_flags(0, 0, round_num=1)
    assert opening["score_diff"] == 0
    assert opening["is_ot"] == 0
    assert opening["atk_match_point"] == 0
    assert opening["def_match_point"] == 0

    atk_mp = derive_score_flags(12, 11, round_num=24)
    assert atk_mp["score_diff"] == 1
    assert atk_mp["is_ot"] == 0
    assert atk_mp["atk_match_point"] == 1
    assert atk_mp["def_match_point"] == 0

    def_mp = derive_score_flags(10, 12, round_num=23)
    assert def_mp["def_match_point"] == 1
    assert def_mp["atk_match_point"] == 0
    assert def_mp["is_ot"] == 0

    ot_start = derive_score_flags(12, 12, round_num=25)
    assert ot_start["is_ot"] == 1
    assert ot_start["atk_match_point"] == 0
    assert ot_start["def_match_point"] == 0
    assert ot_start["score_diff"] == 0

    ot_mp = derive_score_flags(13, 12, round_num=26)
    assert ot_mp["is_ot"] == 1
    assert ot_mp["atk_match_point"] == 1
    assert ot_mp["def_match_point"] == 0


def test_attach_scoreplus_from_parquet_cols():
    frame = pd.DataFrame(
        {
            "score_atk": [0, 12, 12, 13],
            "score_def": [0, 11, 12, 12],
            "round_num": [1, 24, 25, 26],
        }
    )
    out = attach_scoreplus(frame)
    for col in SCOREPLUS_EXTRA:
        assert col in out.columns
    assert list(out["is_ot"]) == [0, 0, 1, 1]
    assert list(out["atk_match_point"]) == [0, 1, 0, 1]
    assert list(out["def_match_point"]) == [0, 0, 0, 0]
    assert list(out["score_diff"]) == [0, 1, 0, 1]


def test_scoreplus_cols_stack_on_l3plus():
    l3 = ["atk_alive", "planted"]
    plus = l3plus_cols(l3)
    scored = scoreplus_cols(l3)
    assert scored[: len(plus)] == plus
    for col in SCOREPLUS_EXTRA:
        assert col in scored
        assert col not in plus


def test_catalog_last_line_wins_and_ab_order(tmp_path: Path):
    path = tmp_path / "catalog.jsonl"
    rows = [
        {"map_id": "9-m1", "series_id": 9, "teams": ["Old A", "Old B"]},
        {"map_id": "9-m1", "series_id": 9, "teams": ["Wolves Esports", "Titan Esports Club"]},
        {"map_id": "10-m1", "series_id": 10, "teams": ["Sentinels"]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    table = load_catalog_teams(path)
    one = table.set_index("map_id").loc["9-m1"]
    assert one["team_A"] == "Wolves Esports"
    assert one["team_B"] == "Titan Esports Club"
    ten = table.set_index("map_id").loc["10-m1"]
    assert ten["team_A"] == "Sentinels"
    assert ten["team_B"] == ""


def test_side_teams_follow_attacker():
    assert side_team_names("Alpha", "Bravo", "A") == ("Alpha", "Bravo")
    assert side_team_names("Alpha", "Bravo", "B") == ("Bravo", "Alpha")


def test_team_join_and_unk():
    catalog = pd.DataFrame(
        [
            {"map_id": "1-m1", "team_A": "Sentinels", "team_B": "Fnatic", "series_id": "1"},
            {"map_id": "2-m1", "team_A": "NRG", "team_B": "PRX", "series_id": "2"},
        ]
    )
    frame = pd.DataFrame(
        {
            "map_id": ["1-m1", "1-m1", "2-m1", "3-m1"],
            "attacker": ["A", "B", "A", "A"],
            "series_id": ["1", "1", "2", "3"],
            "role": ["development", "development", "development", "development"],
        }
    )
    out, pool, mapping = attach_team_priors(
        frame,
        catalog=catalog,
        pool=["Sentinels", "Fnatic"],
    )
    assert pool == ["Fnatic", "Sentinels"] or "Sentinels" in pool
    sent = mapping["Sentinels"]
    fnatic = mapping["Fnatic"]
    assert sent != UNK_ID and fnatic != UNK_ID
    assert int(out.loc[0, "atk_team"]) == sent
    assert int(out.loc[0, "def_team"]) == fnatic
    assert int(out.loc[1, "atk_team"]) == fnatic
    assert int(out.loc[1, "def_team"]) == sent
    assert int(out.loc[2, "atk_team"]) == UNK_ID
    assert int(out.loc[2, "def_team"]) == UNK_ID
    assert int(out.loc[3, "atk_team"]) == UNK_ID
    assert encode_team_name("Ghost Gaming", mapping) == UNK_ID
    assert encode_team_name("", mapping) == UNK_ID
    ids = team_id_map(["Sentinels", "Fnatic"])
    assert ids["Sentinels"] == 2
    assert UNK_ID == 1
    for col in TEAM_PRIOR_COLS:
        assert str(out[col].dtype) == "category"


def test_freeze_vocab_skips_locked_series():
    catalog = pd.DataFrame(
        [
            {"map_id": "1-m1", "team_A": "Dev Alpha", "team_B": "Dev Bravo", "series_id": "1"},
            {"map_id": "9-m1", "team_A": "Locked Club", "team_B": "Also Locked", "series_id": "9"},
        ]
    )
    frame = pd.DataFrame(
        {
            "map_id": ["1-m1", "9-m1"],
            "attacker": ["A", "A"],
            "series_id": ["1", "9"],
            "role": ["development", "locked_report_only"],
        }
    )
    manifest = {"series": [{"series_id": "1", "role": "development"}, {"series_id": "9", "role": "locked_report_only"}]}
    out, pool, mapping = attach_team_priors(frame, catalog=catalog, manifest=manifest)
    assert "Dev Alpha" in pool
    assert "Locked Club" not in pool
    assert int(out.loc[1, "atk_team"]) == UNK_ID
    assert mapping["Dev Alpha"] == 2 or mapping["Dev Alpha"] >= 2


def test_team_prior_cols_stack_on_l3plus():
    l3 = ["atk_alive"]
    scored = team_prior_cols(l3)
    for col in TEAM_PRIOR_COLS:
        assert col in scored
        assert col not in l3plus_cols(l3)


def test_wave1_cli_wired():
    src = TRAIN_PY.read_text(encoding="utf-8")
    assert '"scoreplus"' in src
    assert '"team-prior"' in src
    assert "run_scoreplus" in src
    assert "run_team_prior" in src


def test_wave1_cli_help_lists_stages():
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
    assert "scoreplus" in proc.stdout
    assert "team-prior" in proc.stdout
