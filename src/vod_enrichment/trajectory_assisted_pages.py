import hashlib
import html
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "exports/vod_enrichment/trajectory/stage0/2d2f65234768e1b6f05b"
V = ROOT / "exports/vod_enrichment/validation/stage0_v5_closeout_20261101"
BASE = ROOT / "src/vod_enrichment/smoke_body_review.html"
STAGE0_JS = ROOT / "src/vod_enrichment/trajectory_review.js"
ICON_JS = ROOT / "src/vod_enrichment/player_icon_rib_review.js"
ADAPTER_JS = Path(__file__).with_name("trajectory_assisted_adapter.js")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def team_side(value):
    if isinstance(value, str) and value.endswith("team1"):
        return "A"
    if isinstance(value, str) and value.endswith("team2"):
        return "B"
    return value if value in ("A", "B") else "?"


def candidate_annotation(item, hint, index):
    candidate = hint["annotation_candidates"][index]
    row = {
        "annotation_id": f"rib:{item['id']}:{candidate.get('rib_player_id') or index}",
        "box": candidate["box"],
        "occlusion": candidate.get("occlusion") or "none",
        "instance_id": "",
        "class_name": "player_icon",
        "center_readable": bool(candidate.get("center_readable")),
        "center_px": candidate.get("center_px"),
        "center_method": candidate.get("center_method") or "rib_projection",
        "player_slot": candidate.get("player_slot"),
        "player_id": candidate.get("rib_player_id"),
        "player_name": candidate.get("player_name"),
        "agent_hint": candidate.get("agent_hint"),
        "team_hint": candidate.get("team_hint"),
        "team_name_hint": candidate.get("team_name_hint"),
        "rib_player_id": candidate.get("rib_player_id"),
        "identity_candidates": ([{"player_id": candidate.get("rib_player_id"),
                                   "distance_px": 0.0,
                                   "snapshot_delta_ms": candidate.get("rib_snapshot_delta_ms")}]
                                if candidate.get("rib_player_id") else []),
        "proposal_method": "rib_projected_box_unreviewed",
        "initial_box_size_px": 18,
        "box_size_estimated": True,
        "identity_prefill_pending": True,
        "prefill_conflict": False,
        "preview_path": candidate.get("preview_path"),
        "preview_sha256": candidate.get("preview_sha256"),
        "hint_image_sha256": item["image_sha256"],
        "hint_video_ms": item["video_ms"],
    }
    return row


def wsl_path(value):
    value = str(value)
    if os.name == 'nt':
        if re.match(r'^/mnt/[A-Za-z]/', value):
            return value[5].upper() + ':/' + value[7:]
        return value
    if re.match(r"^[A-Za-z]:[\\/]", value):
        return f"/mnt/{value[0].lower()}/" + value[3:].replace("\\", "/")
    return value


def display_packet(packet, hints, reviews, sources):
    display = json.loads(json.dumps(packet))
    display["initial_box_source"] = "rib"
    display["box_size_px"] = 18
    display["stage0_hints"] = {}
    for item in display["images"]:
        hint = hints["items"].get(item["id"])
        if not hint:
            continue
        packet_dir = Path(packet["_packet_dir"])
        source = sources[item["map_id"]]
        def rel(path):
            return os.path.relpath(Path(path), packet_dir).replace("\\", "/")
        item["image_url"] = rel(B / item["image_path"])
        item["full_image_url"] = rel(B / item["full_image_path"])
        overview = ROOT / "web" / "public" / "minimaps" / f"{source['map_name']}.png"
        item["overview_url"] = rel(overview) if overview.exists() else None
        item["source_url"] = rel(wsl_path(source["media_path"]))
        item["clip_url"] = item["source_url"]
        item.setdefault("clip", {"source_start_s": 0, "anchor_s": item["video_ms"] / 1000})
        item["review_hint"] = "新标注模板：局部放大与方向键可定位圆心；RIB/HUD 和模型候选只是线索，不是参考。"
        life = hint.get("life") or []
        item["players"] = [{"player_id": row.get("rib_player_id"), "slot": row.get("slot"),
                            "name": row.get("name"), "agent": row.get("agent"),
                            "team": team_side(row.get("team"))} for row in life]
        item["rib_cues"] = [{"player_id": cue.get("player_id"), "name": cue.get("name"),
                             "agent": cue.get("agent"), "team": cue.get("team"),
                             "pixel": cue.get("position_px"), "position_px": cue.get("position_px"),
                             "position_plot": cue.get("position_plot"),
                             "snapshot_delta_ms": cue.get("snapshot_delta_ms")}
                            for cue in (hint.get("rib", {}).get("players") or [])]
        item["prefill_conflicts"] = []
        item["source_covered"] = hint.get("status") not in ("invalid_view", "registration_interruption")
        window = (hint.get("action") or {}).get("window") or None
        item["action_ms"] = window.get("action_ms") if window else None
        item["alignment_error_ms"] = window.get("error_ms") if window else None
        item["calibration_status"] = "candidate"
        item["annotations"] = [candidate_annotation(item, hint, i)
                               for i in range(len(hint.get("annotation_candidates") or []))]
        display["stage0_hints"][item["id"]] = {"status": hint.get("status"),
                                                 "action": hint.get("action"),
                                                 "rib": {"players": hint.get("rib", {}).get("players") or []},
                                                 "life": life}
        source_hud = B / 'review-ui/hud-source/life-candidates.json'
        if source_hud.exists() and item['id'] not in reviews:
            extra = json.loads(source_hud.read_text(encoding='utf-8'))['rows'].get(item['id'])
            if extra and extra['image_sha256'] == item['image_sha256'] and extra['full_image_sha256'] == item['full_image_sha256']:
                evidence = Path(wsl_path(extra['evidence_path']))
                if sha(evidence) != extra['evidence_sha256']:
                    raise ValueError('Source HUD evidence changed')
                display['stage0_hints'][item['id']]['life'] = extra['life']
        existing = reviews.get(item["id"])
        if existing and not item.get("initial_review"):
            item["initial_review"] = json.loads(json.dumps(existing))
    for name, key in [('model-assistance.json', 'model_assistance'), ('visual-assistance.json', 'visual_hints')]:
        sidecar = B / 'review-ui' / 'circle-v2' / name
        if sidecar.exists():
            display[key] = json.loads(sidecar.read_text(encoding='utf-8'))
    return display


def build_page(packet_path, scope, hints, reviews, sources):
    packet = json.loads(packet_path.read_text())
    packet["_packet_dir"] = str(packet_path.parent)
    display = display_packet(packet, hints, reviews, sources)
    display.pop("_packet_dir", None)
    page = packet_path.parent / "review.html"
    backup = B / "review-ui" / f"old-template-{packet['packet_id'][:12]}.html"
    backup.parent.mkdir(parents=True, exist_ok=True)
    if page.exists() and not backup.exists():
        shutil.copy2(page, backup)
    template = (BASE.read_text()
                .replace("烟体", "头像")
                .replace("烟框", "头像框")
                .replace("无烟", "无头像")
                .replace("有烟", "有头像"))
    # trajectory_review.js replaces the details body with one paragraph. The
    # player-icon extension expects two; add the second display paragraph before
    # loading it. This changes only the guide text, not packet data.
    prelude = ("(() => { const d=document.querySelector('details'); "
               "if(d && d.querySelectorAll('p').length < 2) d.append(document.createElement('p')); })();")
    scripts = "\n".join([STAGE0_JS.read_text(), prelude, ICON_JS.read_text(), ADAPTER_JS.read_text()])
    if "\nload(0);" not in template:
        raise ValueError("base review template has no load(0) anchor")
    template = template.replace("\nload(0);", "\n" + scripts + "\nload(0);")
    text = template.replace("__REVIEW_SCOPE__", html.escape(scope)).replace(
        "__PACKET_JSON__", json.dumps(display, ensure_ascii=False).replace("<", "\\u003c"))
    page.write_text(text, encoding="utf-8")
    return {"packet_id": packet["packet_id"], "page": str(page), "backup": str(backup),
            "page_sha256": sha(page), "backup_sha256": sha(backup) if backup.exists() else None,
            "items": len(packet["images"]), "scope": scope}


def main(batch=None):
    global B
    if batch is not None:
        B = Path(batch).resolve()
    hints = json.loads((B / "assisted-hints" / "index.json").read_text())
    reviews = json.loads((B / "reviews.json").read_text())["rows"]
    pages = json.loads((B / "pages.json").read_text())
    manifest_data = json.loads((B / "run-manifest.json").read_text())
    sources = {row["map_id"]: row for row in manifest_data["sources"]}
    targets = []
    # The old 274-m2 page still holds the 028-049 drafts; keep its packet id.
    targets.append((B / "review-packets" / "a7b4009322d774952a4700630c1149980b2643c7cc755c2d55944eaeda3d3be1" / "packet.json",
                    "274-m2 / dev / frame / assisted"))
    for page in pages:
        if page.get("kind") == "frame" and page.get("review_group") == "assisted":
            targets.append((B / page["path"], page["scope"]))
    protected = {name: sha(B / name) for name in
                 ("run-manifest.json", "source-plan.json", "selection.json", "reviews.json", "acceptance-config.json")}
    built = []
    seen = set()
    for packet_path, scope in targets:
        if packet_path.name != "packet.json":
            # pages.json paths point at review.html; resolve the sibling packet.json.
            packet_path = packet_path.parent / "packet.json"
        packet = json.loads(packet_path.read_text())
        if packet["packet_id"] in seen:
            continue
        seen.add(packet["packet_id"])
        built.append(build_page(packet_path, scope, hints, reviews, sources))
    after = {name: sha(B / name) for name in protected}
    if protected != after:
        raise ValueError("Protected batch data changed while building the new template pages")
    manifest = {"version": "stage0-new-template-1",
                "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "batch_id": B.name, "template": "player_icon_rib_review.js",
                "scripts": {"trajectory_review.js": sha(STAGE0_JS),
                            "player_icon_rib_review.js": sha(ICON_JS),
                            "stage0_new_template_adapter.js": sha(ADAPTER_JS)},
                "pages": built, "protected_sha256": after,
                "frozen_data_changed": False, "human_reviews_created": 0}
    (B / "review-ui" / "new-template-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def import_reviews(batch, incoming):
    from . import trajectory_stage0 as stage
    report = stage.import_reviews(Path(batch), Path(incoming))
    main(batch)
    from .trajectory_landmark_ui import apply as apply_landmarks
    apply_landmarks(batch)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=Path, default=B)
    parser.add_argument('--file', type=Path)
    args = parser.parse_args()
    if args.file:
        import_reviews(args.batch, args.file)
    else:
        main(args.batch)
