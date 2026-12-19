from typing import Literal
from fastapi import APIRouter, HTTPException
from crosswalk.store import load

router = APIRouter(prefix="/api/crosswalk")


@router.get("/summary")
def summary():
    if not (data := load()):
        raise HTTPException(503, "Crosswalk unavailable")
    counts = data["summary"]
    return {
        **counts,
        "built_at": data.get("built_at"),
        "teams": len(data.get("teams", {})),
        "unmapped_maps": counts.get("catalog_maps", 0) - len(data.get("maps", {}))
        if "catalog_maps" in counts
        else None,
        "player_conflicts": len(data.get("player_conflicts", {})),
    }


@router.get("/map/{map_id}")
def map_link(map_id: str):
    if not (data := load()):
        raise HTTPException(503, "Crosswalk unavailable")
    key = data.get("vlr_to_rib_maps", {}).get(map_id, map_id)
    if key not in data.get("maps", {}):
        raise HTTPException(404, "Unknown map")
    mapping = data["maps"][key]
    # Older artifacts can contain candidate IDs that failed global validation.
    players = {
        pid: player for pid, player in mapping["players"].items()
        if not player.get("global_conflict")
        and data["players"].get(pid, {}).get("vlr_player_id") == player["vlr_player_id"]
    }
    return {**mapping, "players": players}


@router.get("/player/{source}/{player_id}")
def player_link(source: Literal["rib", "vlr"], player_id: str):
    if not (data := load()):
        raise HTTPException(503, "Crosswalk unavailable")
    key = (
        player_id
        if source == "rib"
        else data.get("vlr_to_rib_players", {}).get(player_id)
    )
    if key not in data.get("players", {}):
        raise HTTPException(404, "Unknown player")
    return {"rib_player_id": key, **data["players"][key]}
