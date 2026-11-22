"""Read missing camera-boundary identities from native center, agent and color evidence."""

from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .agent_names import agent_key
from .trajectory_reconstruction import sha
from .trajectory_route_appearance import project
from .trajectory_stage1_video import _detect, _load_detector


class CameraPortraits:
    def __init__(self, manifest):
        import torch

        path = Path(manifest)
        config = json.loads(path.read_bytes())
        spec = config["portraits"]
        weights = path.parent / spec["weights"]
        if sha(weights) != spec["model_sha256"]:
            raise ValueError("Camera portrait weights digest mismatch")
        self.device = config.get("device", "cpu")
        extra = {"metadata.json": ""}
        self.model = torch.jit.load(
            str(weights), map_location=self.device, _extra_files=extra
        ).eval()
        meta = json.loads(extra["metadata.json"])
        self.agents = [agent_key(name) for name in meta["agents"]]
        if (
            meta["format"] != "route-camera-portraits-v1"
            or meta["colors"] != ["red", "teal"]
            or len(set(self.agents)) != len(self.agents)
            or len(self.agents) < 2
        ):
            raise ValueError("Invalid camera portrait model metadata")
        detector = config["detector"]
        self.detector = _load_detector(
            {**detector, "weights": path.parent / detector["weights"]}
        )
        self.provenance = dict(
            manifest_sha256=sha(path),
            center_sha256=detector["model_sha256"],
            portraits_sha256=spec["model_sha256"],
            agent_sha256=meta["agent_sha256"],
            color_sha256=meta["color_sha256"],
        )

    def read(self, roi, diameter):
        rows = []
        for det in _detect(self.detector, roi, self.device):
            a, b, c, d = det["box"]
            rows.append(dict(center=[(a + c) / 2, (b + d) / 2], detection=det["score"]))
        return self.classify(roi, diameter, rows)

    def classify(self, roi, diameter, rows):
        """Classify native squares at the supplied detector centers."""
        import torch

        from .agent_identity_bundle_loader import compact_square_rgb128_v1

        batch = []
        side = math.ceil(diameter * 1.1)
        for row in rows:
            x, y = row["center"]
            left, top = math.floor(x - side / 2 + 0.5), math.floor(y - side / 2 + 0.5)
            if (
                left < 0
                or top < 0
                or left + side > roi.shape[1]
                or top + side > roi.shape[0]
            ):
                continue
            rgb = roi[top : top + side, left : left + side, ::-1].copy()
            resized = compact_square_rgb128_v1(Image.fromarray(rgb))
            batch.append((row, torch.from_numpy(np.array(resized)).permute(2, 0, 1)))
        if batch:
            with torch.inference_mode():
                images = (
                    torch.stack([image for _, image in batch]).to(self.device).float()
                    / 255
                )
                agent, readable, color = self.model(images)
                if (
                    agent.shape != (len(batch), len(self.agents))
                    or color.shape != (len(batch), 2)
                    or readable.numel() != len(batch)
                ):
                    raise ValueError("Unexpected camera portrait model output shape")
                agents = agent.softmax(-1).tolist()
                colors = color.softmax(-1).tolist()
                reads = readable.sigmoid().reshape(-1).tolist()
            for (row, _), probs, palette, score in zip(
                batch, agents, colors, reads, strict=True
            ):
                if not all(math.isfinite(v) for v in [*probs, *palette, score]):
                    continue
                i = int(np.argmax(probs))
                hue = int(np.argmax(palette))
                row.update(
                    agent=self.agents[i],
                    color=("red", "teal")[hue],
                    color_score=palette[hue],
                    score=probs[i],
                    margin=probs[i] - sorted(probs)[-2],
                    readable=score,
                )
        return rows


def _region(row, rows, matched, witnesses, uid, diameter, registration):
    """A crowded crop supports a region only when each touching resource has a distinct named owner."""
    center = row["center"]
    touching = [
        r
        for r in rows
        if r is not row and math.dist(center, r["center"]) < diameter * 0.85
    ]
    nearby_names = {
        u
        for u, m in matched.items()
        if math.dist(center, m["center_px"]) < diameter * 0.85
    }
    members = set()
    for other in touching:
        owners = [
            u
            for u in witnesses
            if math.dist(matched[u]["center_px"], other["center"]) <= diameter * 0.35
        ]
        if (
            len(owners) != 1
            or owners[0] in members
            or math.dist(other["center"], center) <= diameter * 0.45
        ):
            return None
        members.add(owners[0])
    if members != nearby_names:
        return None
    x, y = registration["rect"][:2]
    points = [
        project(registration["homography"], (x + px, y + py))
        for px, py in [center, *(r["center"] for r in touching)]
    ]
    if not all(0 <= v <= 100 for point in points for v in point):
        return None
    position = np.mean(points, axis=0).tolist()
    result = dict(position=position)
    if members:
        result.update(
            shared_members=sorted({uid, *members}),
            region_radius=max(math.dist(position, p) for p in points),
        )
    return result


def bind(rows, matched, roster, palette, diameter, registration):
    """Require agreement with distinct named teammates on this very frame."""
    by_uid = {p["player_uid"]: p for p in roster}
    support = defaultdict(set)
    for uid, m in matched.items():
        near = [
            r for r in rows if math.dist(r["center"], m["center_px"]) <= diameter * 0.45
        ]
        if len(near) != 1:
            continue
        r = near[0]
        team = by_uid[uid]["team_uid"]
        if (
            r.get("color_score", 0) >= 0.9
            and r.get("score", 0) >= 0.9
            and agent_key(r["agent"]) == agent_key(by_uid[uid]["agent"])
        ):
            if r["color"] != palette.get(team):
                return {}
            support[team].add(uid)
    candidates = defaultdict(list)
    for r in rows:
        if (
            r.get("score", 0) < 0.9
            or r["margin"] < 0.2
            or r["readable"] < 0.8
            or r["color_score"] < 0.9
            or r["detection"] < 0.5
        ):
            continue
        owners = [
            p
            for p in roster
            if agent_key(p["agent"]) == agent_key(r["agent"]) and palette.get(p["team_uid"]) == r["color"]
        ]
        if len(owners) == 1:
            candidates[owners[0]["player_uid"]].append(r)
    result = {}
    for uid, options in candidates.items():
        team = by_uid[uid]["team_uid"]
        if uid in matched or len(options) != 1 or len(support[team]) < 2:
            continue
        row = options[0]
        center = row["center"]
        region = _region(row, rows, matched, support[team], uid, diameter, registration)
        if region is not None:
            result[uid] = dict(
                **region,
                center_px=center,
                named_teammates=sorted(support[team]),
                color=row["color"],
                agent=row["agent"],
                agent_score=row["score"],
                color_score=row["color_score"],
                readable=row["readable"],
                detector_score=row["detection"],
            )
    return result
