"""Report coverage of the all-ability source/direction alignment layer."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .alignment import map_time, segments_from
from .schema import AbilityObservation, AbilityVisualSpatial
from .skill_events import VERSION, _base_without_skills, _fingerprint
from .store import ROOT, atomic_json, digest, load


def _spatial_eligibility(item: AbilityVisualSpatial, observation: AbilityObservation,
                         alignment: list[dict], coordinate_version: str) -> str | None:
    """A status label alone cannot establish usable video spatial evidence."""
    if item.alignment_version != digest(alignment):
        return "stale_alignment"
    if item.map_asset_version != coordinate_version:
        return "stale_coordinate_version"
    if item.quality.method not in {"observed", "manual"}:
        return "not_visual_or_manual_geometry"
    if item.quality.status == "unknown":
        return "unknown_geometry"
    try:
        segments = segments_from(alignment)
    except (ValueError, TypeError):
        return "invalid_alignment"
    for sample in item.samples:
        mapped = map_time(segments, sample.video_ms)
        if mapped is None or sample.action_ms is None:
            return "unmapped_source_pts"
        if abs(mapped[0] - sample.action_ms) > 1e-3:
            return "stale_action_time"
        if sample.alignment_error_ms is None or sample.alignment_error_ms + 1e-6 < mapped[1]:
            return "understated_alignment_error"
    if item.association.status in {"inferred", "reviewed"}:
        eligible_casts = {observation.cast_id, *observation.source_event_ids}
        if not eligible_casts.intersection(item.association.candidate_cast_ids):
            return "association_does_not_include_source_cast"
    return None


def _build_layer(root: Path, maps: list[str] | None, layer: str) -> dict:
    maps = maps or sorted(p.name for p in (root / "maps").iterdir() if p.is_dir())
    rows, by_ability, by_family, by_role = [], Counter(), Counter(), Counter()
    groups, visual_candidates, visual_associated, visual_confirmed = set(), set(), set(), set()
    casts_with_candidates, casts_with_association = set(), set()
    visual_kinds = {kind: set() for kind in ("point", "path", "direction")}
    excluded_spatial = Counter()
    processed_rounds = 0
    for map_id in maps:
        for path in sorted((root / "maps" / map_id).glob("r*/skills.json")):
            record = {"map_id": map_id, "round_num": int(path.parent.name[1:]), "status": "stale"}
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                base = _base_without_skills(map_id, record["round_num"], root)
                config = json.loads((root / "configs" / f"{map_id}.json").read_text(encoding="utf-8"))
                if payload.get("map_id") != map_id or payload.get("round_num") != record["round_num"]:
                    raise ValueError("Skill artifact identity mismatch")
                reasons = []
                if payload.get("version") != VERSION:
                    reasons.append("algorithm_version_changed")
                if payload.get("base_digest") != digest(base):
                    reasons.append("upstream_changed")
                if payload.get("fingerprint") != _fingerprint(config, base, root):
                    reasons.append("material_or_config_changed")
                if reasons and layer == "automatic":
                    record["reasons"] = reasons
                    record["stored_events"] = len(payload.get("ability_observations", []))
                    rows.append(record)
                    continue
                raw_observations = payload.get("ability_observations", [])
                alignment = base.get("alignment", [])
                if layer == "corrected":
                    effective, changes = load(map_id, record["round_num"], root)
                    if effective is None:
                        raise ValueError("Missing effective round artifact")
                    raw_observations = effective.get("ability_observations", [])
                    alignment = effective.get("alignment", [])
                    record["correction_revision"] = len(changes)
                    conflicts = [c for c in effective.get("coverage", {}).get("review_conflicts", [])
                                 if c.get("collection") == "ability_observations"]
                    conflicted_ids = {c.get("record_id") for c in conflicts}
                    record["manual_review_conflicts"] = len(conflicts)
                    # Current manual records survive an upstream scan change;
                    # stale automatic rows cannot regain coverage via load().
                    if reasons:
                        raw_observations = [o for o in raw_observations if o.get("quality", {}).get("method") == "manual"]
                        record["upstream_stale_reasons"] = reasons
                        if not raw_observations:
                            record["reasons"] = reasons
                            record["stored_events"] = len(payload.get("ability_observations", []))
                            rows.append(record)
                            continue
                    selected = [o for o in raw_observations if o.get("alignment_version") == digest(alignment)
                                and o.get("id") not in conflicted_ids]
                    record["excluded_observations"] = len(raw_observations) - len(selected)
                    raw_observations = selected
                parsed = [AbilityObservation.model_validate(o) for o in raw_observations]
                if any(o.alignment_version != digest(alignment) for o in parsed):
                    record["reasons"] = ["observation_alignment_changed"]
                    record["stored_events"] = len(parsed)
                    rows.append(record)
                    continue
            except (OSError, ValueError, KeyError, TypeError) as exc:
                record.update(status="error", reason=str(exc))
                rows.append(record)
                continue
            observations = [o.model_dump(mode="json") for o in parsed]
            processed_rounds += 1
            groups.update(o.get("repeat_group_id") for o in observations if o.get("repeat_group_id"))
            by_ability.update(o.get("ability_id", "unknown") for o in observations)
            by_family.update(o.get("family", "unknown") for o in observations)
            by_role.update(o.get("event_role", "unknown") for o in observations)
            round_candidates, round_associated, round_confirmed, covered_observations = set(), set(), set(), set()
            for observation in parsed:
                for spatial in observation.visual_spatial:
                    reason = _spatial_eligibility(spatial, observation, alignment,
                                                  base.get("coordinate_version", "rib-overview-v1"))
                    if reason is not None:
                        excluded_spatial[reason] += 1
                        continue
                    identity = (map_id, record["round_num"], spatial.id)
                    visual_candidates.add(identity)
                    casts_with_candidates.add((map_id, record["round_num"], observation.cast_id))
                    round_candidates.add(identity)
                    visual_kinds[spatial.kind].add(identity)
                    if spatial.association.status in {"inferred", "reviewed"}:
                        visual_associated.add(identity)
                        round_associated.add(identity)
                        covered_observations.add(observation.id)
                        casts_with_association.add((map_id, record["round_num"], observation.cast_id))
                    if spatial.quality.status == "confirmed":
                        visual_confirmed.add(identity)
                        round_confirmed.add(identity)
            rows.append({**record, "status": "current",
                         "events": len(observations),
                         "source_points": sum(bool(o.get("cast_pos_rib")) for o in observations),
                         "directions": sum(bool(o.get("direction_rib")) for o in observations),
                         "trajectories": sum(len(o.get("trajectory_rib", [])) >= 2 for o in observations),
                         "video_aligned": sum(o.get("cast_video_ms") is not None for o in observations),
                         "visual_candidates": len(round_candidates),
                         "visual_targets": len(round_confirmed),
                         "visual_associated": len(round_associated),
                         "visual_research_confirmed": len(round_confirmed),
                         "unknown_impact": len(observations) - len(covered_observations)})
    result = {
        "version": "ability-alignment-report-2", "maps": rows, "layer": layer,
        "artifact_rounds": len(rows), "stale_rounds": sum(r["status"] == "stale" for r in rows),
        "error_rounds": sum(r["status"] == "error" for r in rows),
        "processed_rounds": processed_rounds, "events": sum(r.get("events", 0) for r in rows),
        "repeat_groups": len(groups), "source_points": sum(r.get("source_points", 0) for r in rows),
        "directions": sum(r.get("directions", 0) for r in rows),
        "trajectories": sum(r.get("trajectories", 0) for r in rows),
        "video_aligned": sum(r.get("video_aligned", 0) for r in rows),
        "visual_candidates": len(visual_candidates), "visual_targets": len(visual_confirmed),
        "visual_associated": len(visual_associated), "visual_research_confirmed": len(visual_confirmed),
        "casts_with_visual_candidates": len(casts_with_candidates),
        "casts_with_associated_visual": len(casts_with_association),
        "visual_by_kind": {kind: len(ids) for kind, ids in visual_kinds.items()},
        "excluded_visual_results": dict(sorted(excluded_spatial.items())),
        "excluded_observations": sum(r.get("excluded_observations", 0) for r in rows),
        "manual_review_conflicts": sum(r.get("manual_review_conflicts", 0) for r in rows),
        "unknown_impact": sum(r.get("unknown_impact", 0) for r in rows),
        "by_ability": dict(sorted(by_ability.items())), "by_family": dict(sorted(by_family.items())),
        "by_role": dict(sorted(by_role.items())),
        "semantics": {
            "cast_pos_rib": "RIB ability event source/caster position; never a landing or impact point",
            "direction_rib": "normalised nearest same-actor snapshot viewVector; inferred direction cue",
            "trajectory_rib": "bounding-box ray from source and direction; review cue, not observed projectile path",
            "visual_candidates": "deduplicated video point/path/direction fragments with current versions; fragments are not skill instances",
            "visual_targets": "legacy field now counts only research-confirmed visual spatial observations; current independent accuracy remains unmeasured",
            "visual_associated": "current visual geometry fragments associated by inference or review; not skill-instance count or accuracy",
            "unknown_impact": "source events without associated visual geometry; a direction or path still does not prove impact",
            "target_or_impact": "unknown until visual or manual evidence is submitted",
        },
        "acceptance": {"status": "INCOMPLETE", "visual_impact_status": "NOT_INDEPENDENTLY_MEASURED"},
    }
    result["generated_digest"] = digest(result)
    return result


def build(root: Path = ROOT, maps: list[str] | None = None) -> dict:
    automatic = _build_layer(root, maps, "automatic")
    corrected = _build_layer(root, maps, "corrected")
    result = {**automatic, "automatic": automatic, "corrected": corrected}
    result.pop("generated_digest", None)
    result["generated_digest"] = digest(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="*", default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/ability-alignment-quality.json")
    args = parser.parse_args()
    result = build(maps=args.maps)
    atomic_json(args.output, result)
    lines = ["# 全技能释放点与方向对齐报告", "", f"处理回合：{result['processed_rounds']}",
             f"RIB 技能事件：{result['events']}", f"重复事件组：{result['repeat_groups']}",
             f"可用施放源点：{result['source_points']}", f"可用方向：{result['directions']}",
             f"推算方向射线：{result['trajectories']}", f"视频时间已对齐：{result['video_aligned']}",
             f"过期回合：{result['stale_rounds']}；损坏回合：{result['error_rounds']}",
             f"视觉空间候选片段：{result['visual_candidates']}；已有技能关联片段：{result['visual_associated']}",
             f"含视觉候选的唯一施放记录：{result['casts_with_visual_candidates']}；含已关联视觉的唯一施放记录：{result['casts_with_associated_visual']}",
             f"研究精度确认：{result['visual_research_confirmed']}（独立精度验收尚未通过）",
             f"人工修正后视觉候选：{result['corrected']['visual_candidates']}；已有技能关联：{result['corrected']['visual_associated']}",
             f"人工修正后研究精度确认：{result['corrected']['visual_research_confirmed']}；待重新核对：{result['corrected']['manual_review_conflicts']}",
             "", "说明：RIB 的 ability.pos 是施放源点，不是落点；目标、爆炸点和真实投射轨迹仍需视频或人工证据。"]
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
