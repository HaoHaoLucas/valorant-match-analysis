from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from lightgbm.map_meta import attach_time_and_agents
from lightgbm.splits import DEVELOPMENT, MANIFEST_VERSION


def test_attach_time_and_agents_prefers_explicit_artifact_paths(monkeypatch, tmp_path: Path) -> None:
    """Serving can encode an artifact without touching shared export metadata."""
    import lightgbm.map_meta as map_meta

    meta_path = tmp_path / "map_meta.parquet"
    pd.DataFrame(
        [{"map_id": "artifact-map", "start_date": "2026-01-02", "series_id": "artifact-series"}]
    ).to_parquet(meta_path, index=False)
    manifest_path = tmp_path / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": MANIFEST_VERSION,
                "n_folds": 5,
                "cutoff_date": "2026-02-01",
                "series": [
                    {
                        "series_id": "artifact-series",
                        "start_date": "2026-01-02",
                        "tier": "VCT",
                        "role": DEVELOPMENT,
                        "validation_fold": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    agent_path = tmp_path / "agent_pool.json"
    weapon_path = tmp_path / "weapon_pool.json"
    pid_path = tmp_path / "pid_pool.json"
    agent_path.write_text('["artifact-agent"]', encoding="utf-8")
    weapon_path.write_text('["artifact-gun"]', encoding="utf-8")
    pid_path.write_text('["artifact-pid"]', encoding="utf-8")

    # Any accidental fallback to shared paths fails the test immediately.
    missing = tmp_path / "shared-path-must-not-be-read"
    monkeypatch.setattr(map_meta, "META_PATH", missing / "map_meta.parquet")
    monkeypatch.setattr(map_meta, "SPLIT_MANIFEST", missing / "split_manifest.json")
    monkeypatch.setattr(map_meta, "AGENT_POOL_PATH", missing / "agent_pool.json")
    monkeypatch.setattr(map_meta, "WEAPON_POOL_PATH", missing / "weapon_pool.json")
    monkeypatch.setattr(map_meta, "PID_POOL_PATH", missing / "pid_pool.json")

    frame = pd.DataFrame(
        {
            "map_id": ["artifact-map"],
            "series_id": ["artifact-series"],
            "planted": [0],
            "replay_ms_since_plant": [-1.0],
            "atk_alive_agents": ["artifact-agent"],
            "def_alive_agents": ["other-agent"],
            "atk_weapon_1": ["artifact-gun"],
            "def_weapon_1": ["other-gun"],
            "atk_pid_1": ["artifact-pid"],
            "def_pid_1": ["other-pid"],
        }
    )
    out, info = attach_time_and_agents(
        frame,
        meta_path=meta_path,
        manifest_path=manifest_path,
        agent_path=agent_path,
        weapon_path=weapon_path,
        pid_path=pid_path,
    )

    assert info["map_meta"] == str(meta_path)
    assert info["split_manifest"] == str(manifest_path)
    assert info["agent_pool"] == ["artifact-agent"]
    assert info["weapon_pool"] == ["artifact-gun"]
    assert info["pid_pool"] == ["artifact-pid"]
    assert int(out.loc[0, "atk_alive_id_1"]) == 2
    assert int(out.loc[0, "def_alive_id_1"]) == 1
    assert int(out.loc[0, "atk_weapon_id_1"]) == 2
    assert int(out.loc[0, "def_weapon_id_1"]) == 1
    assert int(out.loc[0, "atk_pid_id_1"]) == 2
    assert int(out.loc[0, "def_pid_id_1"]) == 1
