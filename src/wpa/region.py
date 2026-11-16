"""Parse circuit region and stage class from catalog event/stage names."""

from __future__ import annotations

from typing import Any

REGION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("latam_north", ("latam north", "latin america north")),
    ("latam_south", ("latam south", "latin america south")),
    ("latin_america", ("latin america",)),
    ("north_america", ("north america",)),
    ("brazil", ("brazil",)),
    ("korea", ("korea",)),
    ("japan", ("japan",)),
    ("americas", ("americas",)),
    ("emea", ("emea",)),
    ("pacific", ("pacific",)),
    ("china", ("china",)),
)

REGION_LABELS = {
    "americas": "Americas",
    "emea": "EMEA",
    "pacific": "Pacific",
    "china": "China",
    "brazil": "Brazil",
    "latam_north": "LATAM North",
    "latam_south": "LATAM South",
    "north_america": "North America",
    "korea": "Korea",
    "japan": "Japan",
    "latin_america": "Latin America",
    "unknown": "未知",
}

STAGE_CLASS_LABELS = {
    "group": "小组赛",
    "playoffs": "季后赛",
    "qualifier": "资格赛",
    "other": "其他",
}

TIER_VCT = "VCT"
TIER_VCL = "VCL"


def region_label(region_id: str) -> str:
    return REGION_LABELS.get(region_id, region_id or "未知")


def infer_region(event_name: str | None) -> str:
    blob = str(event_name or "").lower()
    if not blob.strip():
        return "unknown"
    for region_id, needles in REGION_RULES:
        if any(needle in blob for needle in needles):
            return region_id
    return "unknown"


def infer_tier(event_name: str | None = None, circuit: str | None = None, raw_tier: str | None = None) -> str:
    token = str(raw_tier or "").strip().upper()
    if token in {TIER_VCT, TIER_VCL}:
        return token
    blob = f"{event_name or ''} {circuit or ''}".lower()
    name = str(event_name or "")
    if (
        name.startswith("Challengers")
        or name.startswith("VCL ")
        or "challengers" in blob
        or " vcl" in blob
        or blob.startswith("vcl")
    ):
        return TIER_VCL
    return TIER_VCT


def infer_stage_class(stage: str | None = None, event_name: str | None = None) -> str:
    blob = f"{stage or ''} {event_name or ''}".lower()
    if "last chance" in blob or " lcq" in blob or blob.endswith("lcq"):
        return "qualifier"
    text = str(stage or "").lower()
    if not text.strip():
        text = str(event_name or "").lower()
    if "play-in" in text or "play in" in text or "seed decid" in text or "relegation" in text:
        return "qualifier"
    if "playoff" in text or "main event" in text:
        return "playoffs"
    if "group" in text or "regular" in text or "swiss" in text or "preliminary" in text:
        return "group"
    return "other"


def catalog_meta(catalog: dict[str, Any]) -> dict[str, str]:
    event_name = str(catalog.get("event_name") or "")
    stage = str(catalog.get("stage") or "")
    circuit = str(catalog.get("circuit") or "")
    return {
        "event_name": event_name,
        "stage": stage,
        "circuit": circuit,
        "tier": infer_tier(event_name, circuit, str(catalog.get("tier") or "")),
        "region": infer_region(event_name),
        "stage_class": infer_stage_class(stage, event_name),
    }
