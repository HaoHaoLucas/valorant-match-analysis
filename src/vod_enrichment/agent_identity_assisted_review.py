"""Validate immutable candidate evidence and import explicit assisted human review.

No trainer, model activation, or existing packet mutation is performed. The CLI
publishes a new directory only after every review row and all evidence validate.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from PIL import Image
from .agent_identity_data import MODEL_AGENTS


SCHEMA = "agent-identity-assisted-review-1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evidence_path(packet, value):
    path = Path(value)
    path = (packet / path).resolve() if not path.is_absolute() else path.resolve()
    require(path.is_relative_to(packet), f"Evidence outside packet: {value}")
    require(path.is_file(), f"Missing evidence: {path}")
    return path


def provenance(candidate, candidate_hash):
    return {
        "native_sha256": candidate["native_path_sha256"],
        "source_frame_sha256": candidate["frame"]["sha256"],
        "series_id": candidate["series_id"],
        "video_id": candidate["frame"]["video_id"],
        "source_video_time_s": candidate["frame"]["source_video_time_s"],
        "source_box_xyxy": candidate["source_box_xyxy"],
        "scale_measurement_id": candidate["scale_measurement_id"],
        "candidate_manifest_sha256": candidate_hash,
    }


def validate_packet(packet, expected_hash):
    packet = Path(packet).resolve()
    manifest_path = packet / "packet-manifest.json"
    packet_hash = sha256(manifest_path)
    require(packet_hash == expected_hash, "Packet manifest SHA256 mismatch")
    manifest = read_json(manifest_path)
    files = manifest["files"]
    for required in ("candidates.json", "sources.json", "scale-measurements.json"):
        require(required in files, f"Missing protected manifest: {required}")
    for name, digest in files.items():
        require(sha256(evidence_path(packet, name)) == digest, f"Manifest SHA256 mismatch: {name}")
    candidates = read_json(packet / "candidates.json")
    sources = read_json(packet / "sources.json")
    measurements = read_json(packet / "scale-measurements.json")
    ids = [c["sample_id"] for c in candidates]
    require(len(ids) == len(set(ids)), "Duplicate candidate IDs")
    source_by_series = {s["series_id"]: s for s in sources}
    require(len(source_by_series) == len(sources), "Duplicate source series IDs")
    for measurement in measurements.values():
        require(sha256(evidence_path(packet, measurement["source_frame_path"])) ==
                measurement["source_frame_sha256"], "Scale source frame SHA256 mismatch")
    for c in candidates:
        sid = c["sample_id"]
        frame, native, context = [evidence_path(packet, p) for p in
                                  (c["frame"]["path"], c["native_path"], c["context_path"])]
        for path, digest in ((frame, c["frame"]["sha256"]),
                             (native, c["native_path_sha256"]),
                             (context, c["context_path_sha256"])):
            require(sha256(path) == digest, f"Evidence SHA256 mismatch: {sid}: {path.name}")
        box = c["source_box_xyxy"]
        require(len(box) == 4 and all(type(x) is int for x in box), f"Invalid crop box: {sid}")
        require(c["series_id"] in source_by_series, f"Unknown source series: {sid}")
        source = source_by_series[c["series_id"]]
        require(c["split"] == source["split"] + "_candidate", f"Split mismatch: {sid}")
        require(c["frame"]["video_id"] in source["source_url"], f"Source video mismatch: {sid}")
        measurement = measurements[c["frame"]["video_id"]]
        require(c["scale_measurement_id"] == measurement["measurement_id"] ==
                c["geometry"]["scale_measurement_id"], f"Scale binding mismatch: {sid}")
        with Image.open(frame) as image, Image.open(native) as crop, Image.open(context) as ctx:
            image = image.convert("RGB")
            require(0 <= box[0] < box[2] <= image.width and
                    0 <= box[1] < box[3] <= image.height, f"Crop outside frame: {sid}")
            require(list(crop.size) == c["native_size_px"] == [box[2]-box[0], box[3]-box[1]],
                    f"Native size mismatch: {sid}")
            require(image.crop(box).tobytes() == crop.convert("RGB").tobytes(),
                    f"Native crop pixels mismatch: {sid}")
            cx, cy = c["center_xy"]
            context_box = (round(cx)-60, round(cy)-60, round(cx)+60, round(cy)+60)
            require(ctx.size == (120, 120) and
                    image.crop(context_box).tobytes() == ctx.convert("RGB").tobytes(),
                    f"Context crop pixels mismatch: {sid}")
    return manifest, candidates, packet_hash, files["candidates.json"]


def prepare_import(packet, review_path, expected_hash=None, readability_statement=None):
    packet = Path(packet).resolve()
    review_path = Path(review_path)
    original_bytes = review_path.read_bytes()
    review = json.loads(original_bytes.decode("utf-8-sig"))
    require(review.get("schema_version") == SCHEMA, "Review schema mismatch")
    require(review.get("prediction_seen") is True, "Review must record assisted exposure")
    expected_hash = expected_hash or review.get("packet_manifest_sha256")
    require(isinstance(expected_hash, str) and len(expected_hash) == 64, "Expected packet hash required")
    packet_manifest, candidates, packet_hash, candidate_hash = validate_packet(packet, expected_hash)
    require(review.get("packet_id") == packet_manifest["packet_id"], "Review packet ID mismatch")
    require(review.get("packet_manifest_sha256") == packet_hash, "Review packet hash mismatch")
    samples = review["samples"]
    ids = [s["sample_id"] for s in samples]
    require(len(ids) == len(set(ids)), "Duplicate review IDs")
    by_id = {c["sample_id"]: c for c in candidates}
    require(set(ids) <= set(by_id), "Unknown review IDs")
    if readability_statement is not None:
        require(bool(readability_statement.strip()), "Readability statement cannot be empty")
    for s in samples:
        c = by_id[s["sample_id"]]
        require(s["provenance"] == provenance(c, candidate_hash), f"Protected provenance mismatch: {s['sample_id']}")
        require(s.get("candidate_agent") == c["candidate_agent"] or
                (c["candidate_agent"] is None and s.get("candidate_agent") == "unknown"),
                "Candidate suggestion mismatch")
        require(s.get("identity_confirmed") is True, "Export contains unconfirmed identity row")
        require(type(s.get("geometry_confirmed")) is bool, "Geometry confirmation must be boolean")
        require(s.get("prediction_seen") is True, "Row must record assisted exposure")
        require(type(s.get("is_player")) is bool, "is_player must be boolean")
        require(s.get("agent_readable") is None or type(s["agent_readable"]) is bool,
                "agent_readable must be boolean or null")
        require(s.get("agent") is None or
                (isinstance(s["agent"], str) and s["agent"].strip() == s["agent"] and bool(s["agent"])),
                "Agent must be a nonempty name or null")
        require(s.get("agent") is None or s["agent"] in MODEL_AGENTS, "Unsupported agent")
        require(s["is_player"] or (s.get("agent") is None and s.get("agent_readable") is not True),
                "Non-player row contradicts identity/readability label")
        require(isinstance(s.get("notes", ""), str), "Notes must be text")
    reviewed = {s["sample_id"]: s for s in samples}
    ledger = []
    review_hash = hashlib.sha256(original_bytes).hexdigest()
    for c in candidates:
        s = reviewed.get(c["sample_id"])
        label = {"agent": None, "is_player": None, "agent_readable": None,
                 "identity_confirmed": False, "geometry_confirmed": False, "notes": ""}
        if s:
            label.update({k: s[k] for k in label if k in s})
        readability_source = None
        if s and readability_statement is not None and s["is_player"] is True and s.get("agent_readable") is None:
            label["agent_readable"] = True
            readability_source = {"source": "user_chat_statement", "text": readability_statement,
                                  "scope": "provided_reviewed_player_rows_only",
                                  "original_value": s.get("agent_readable")}
        identity_eligible = bool(s and label["identity_confirmed"] and label["geometry_confirmed"] and
                                 label["is_player"] is True and label["agent_readable"] is True and
                                 label["agent"] is not None)
        state = ("pending" if not s else "geometry_pending" if not label["geometry_confirmed"]
                 else "identity_unknown" if label["agent"] is None else
                 "identity_ready" if identity_eligible else "reviewed_ineligible")
        ledger.append({"sample_id": c["sample_id"], "candidate_agent": c["candidate_agent"],
                       "provenance": provenance(c, candidate_hash), "split": c["split"],
                       "series_id": c["series_id"], "video_id": c["frame"]["video_id"],
                       "native_path": str(evidence_path(packet, c["native_path"])),
                       "context_path": str(evidence_path(packet, c["context_path"])),
                       "source_frame_path": str(evidence_path(packet, c["frame"]["path"])), "label": label,
                       "review_status": state, "reviewed": s is not None,
                       "geometry_eligible": bool(s and label["geometry_confirmed"]),
                       "identity_eligible": identity_eligible,
                       "training_eligible": False,
                       "masks": {"agent_identity": identity_eligible,
                                 "readability": bool(s and label["geometry_confirmed"] and
                                                     label["is_player"] is True and
                                                     type(label["agent_readable"]) is bool),
                                 "faction": False, "hard_negative": False},
                       "prediction_seen": True,
                       "human_review_source": {"sha256": review_hash, "sample_id": c["sample_id"]} if s else None,
                       "confirmation_provenance": (s.get("confirmation_provenance") or
                           {"source": "imported_review_json", "original_review_sha256": review_hash,
                            "readability_override": readability_source}) if s else None,
                       "readability_override": readability_source})
    ready = [r for r in ledger if r["identity_eligible"]]
    summary = {"packet_id": review["packet_id"], "candidate_count": len(ledger),
               "reviewed_count": len(samples), "pending_count": len(ledger)-len(samples),
               "status_counts": dict(Counter(r["review_status"] for r in ledger)),
               "reviewed_agent_counts": dict(Counter(r["label"]["agent"] or "unknown" for r in ledger if r["reviewed"])),
               "identity_ready_count": len(ready),
               "identity_ready_by_agent": dict(Counter(r["label"]["agent"] for r in ready)),
               "veto_ready_by_split": dict(Counter(r["split"] for r in ready if r["label"]["agent"] == "veto")),
               "model_training_performed": False, "model_activation_performed": False}
    result = {"schema_version": "agent-identity-human-reviewed-1", "packet_id": review["packet_id"],
              "packet_manifest_sha256": packet_hash, "candidate_manifest_sha256": candidate_hash,
              "original_review_sha256": review_hash, "original_review_file": "original-review.json",
              "imported_at": datetime.now(timezone.utc).isoformat(),
              "label_authority": "explicit_assisted_human_review", "prediction_seen": True,
              "training_eligible": False, "samples": ledger, "summary": summary}
    return result, original_bytes


def render_page(manifest):
    rows = []
    for row in manifest["samples"]:
        r = dict(row)
        for key in ("native_path", "context_path"):
            r[key] = "data:image/png;base64," + base64.b64encode(Path(row[key]).read_bytes()).decode("ascii")
        r["source_frame_path"] = Path(row["source_frame_path"]).as_uri()
        rows.append(r)
    data = {"packet_id": manifest["packet_id"], "agents": list(MODEL_AGENTS),
            "import_state_sha256": hashlib.sha256(json.dumps(
                manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")).hexdigest(),
            "packet_manifest_sha256": manifest["packet_manifest_sha256"], "rows": rows}
    template = Path(__file__).with_name("agent_identity_assisted_review.html").read_text(encoding="utf-8")
    return template.replace("__REVIEW_DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))


def import_review(packet, review_path, output, expected_hash=None, readability_statement=None):
    packet, output = Path(packet).resolve(), Path(output).resolve()
    require(not output.exists(), "Output already exists; choose a new directory")
    require(not output.is_relative_to(packet), "Output must be outside immutable packet")
    result, original = prepare_import(packet, review_path, expected_hash, readability_statement)
    html = render_page(result)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".review-import-", dir=output.parent))
    try:
        (staging / "original-review.json").write_bytes(original)
        for name, value in (("human-reviewed-manifest.json", result), ("summary.json", result["summary"])):
            (staging / name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        (staging / "review.html").write_text(html, encoding="utf-8")
        (staging / "README.md").write_text(
            "# Assisted human review import\n\nOriginal review bytes are preserved in original-review.json. "
            "All packet metadata, image hashes, native/context crop pixels and protected row provenance "
            "were checked before publication. Pending and unknown identities remain unassigned. "
            "Unconfirmed geometry remains unconfirmed even with an explicit readability override. "
            "Identity eligibility is a review mask, not authorization to train or activate any model. "
            "Existing packet, drafts, datasets and model bundles were not modified.\n\n"
            "Open review.html for prefilled assisted review. Drafts are keyed by the packet SHA256. "
            "Only explicit confirmed rows are exported; bulk confirmation preserves marked exceptions.\n",
            encoding="utf-8")
        require(not output.exists(), "Output appeared during import")
        os.rename(staging, output)
    finally:
        if staging.exists():
            require(staging.resolve().parent == output.parent and staging.name.startswith(".review-import-"),
                    "Unsafe staging cleanup path")
            shutil.rmtree(staging)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-packet-sha256")
    parser.add_argument("--readability-statement")
    args = parser.parse_args()
    try:
        result = import_review(args.packet, args.review, args.output,
                               args.expected_packet_sha256, args.readability_statement)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"Review import rejected: {exc}\n")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
