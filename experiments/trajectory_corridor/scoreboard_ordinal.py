"""Read a round ordinal from native top-HUD scores and a descending action timer.

Input is the 82 x 370 top-centre luma crop from a 1920 x 1080 broadcast.
Archive timestamps are in seconds. Training examples come from caller-supplied
labelled headers. No replay data, player positions or event times are inputs.
"""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from experiments.trajectory_corridor.countdown_capture import TimerAtlas

# Left/right glyph centre, top, letter height in the registered header.
_LAYOUTS = {"wide": (51, 319, 15, 33), "compact": (33, 337, 8, 32)}


def _parts(header):
    if header.shape != (82, 370) or header.dtype != np.uint8:
        raise ValueError("Expected an 82 by 370 unsigned luma header")
    _, _, stats, _ = cv2.connectedComponentsWithStats(
        (header[:58] >= 166).astype(np.uint8)
    )
    pieces = stats[1:].tolist()
    found = []
    for layout, (left, right, top, height) in _LAYOUTS.items():
        pair = []
        for center in (left, right):
            boxes = sorted(
                (x, y, w, h, n)
                for x, y, w, h, n in pieces
                if abs(y - top) <= 2
                and abs(h - height) <= 2
                and 6 <= w <= 29
                and abs(x + (w - 1) / 2 - center) <= 23
                and n >= 120
            )
            if len(boxes) not in (1, 2):
                break
            lo = boxes[0][0]
            hi = boxes[-1][0] + boxes[-1][2]
            if abs((lo + hi) / 2 - center) > (2.5 if len(boxes) == 1 else 4):
                break
            if (
                len(boxes) == 2
                and not 1 <= boxes[1][0] - boxes[0][0] - boxes[0][2] <= 9
            ):
                break
            pair.append([header[y : y + h, x : x + w] for x, y, w, h, _ in boxes])
        if len(pair) == 2:
            found.append((layout, pair))
    return found[0] if len(found) == 1 else None


def _normalize(glyph):
    v = np.clip((glyph.astype(np.float32) - 90) / 150, 0, 1)
    return cv2.resize(v, (22, 32), interpolation=cv2.INTER_LINEAR)


def _holes(glyph):
    # A 0, 6, 8 or 9 may differ by just a few bright strokes.
    bg = np.pad(glyph < 0.5, 1, constant_values=True).astype(np.uint8)
    _, _, stats, center = cv2.connectedComponentsWithStats(bg)
    return tuple(
        sorted((c[1] - 1) / 32 for c, row in zip(center[2:], stats[2:]) if row[4] >= 12)
    )


def _same_holes(a, b):
    return len(a) == len(b) and all(abs(x - y) < 0.1 for x, y in zip(a, b))


@dataclass(eq=False)
class ScoreAtlas:
    digits: np.ndarray
    images: np.ndarray
    widths: np.ndarray
    derived_nine: bool = False

    def __post_init__(self):
        n = self.digits.size
        if (
            not 10 <= n <= 4096
            or self.digits.shape != (n,)
            or self.widths.shape != (n,)
            or not np.issubdtype(self.digits.dtype, np.integer)
            or not np.issubdtype(self.widths.dtype, np.integer)
            or set(self.digits.tolist()) != set(range(10))
            or self.images.shape != (n, 32, 22)
            or not np.issubdtype(self.images.dtype, np.floating)
            or not np.isfinite(self.images).all()
            or self.images.min() < 0
            or self.images.max() > 1
            or not np.isin(self.widths, range(6, 30)).all()
        ):
            raise ValueError("Invalid score glyph atlas")
        self.widths = self.widths.astype(np.int32)
        self.holes = [_holes(q) for q in self.images]

    @classmethod
    def train(cls, labelled, *, rotate_six=False):
        """Use labelled (header, left, right) tuples. No game-specific defaults."""
        rows = []
        for im, left, right in labelled:
            part = _parts(im)
            if not part:
                raise ValueError("Unregistered or ambiguous scoreboard layout")
            for value, boxes in zip((left, right), part[1]):
                if (
                    type(value) is not int
                    or not 0 <= value <= 99
                    or len(str(value)) != len(boxes)
                ):
                    raise ValueError("Score and glyph count disagree")
                for digit, glyph in zip(str(value), boxes):
                    rows.append((int(digit), _normalize(glyph), glyph.shape[1]))
        derived = rotate_six and all(d != 9 for d, _, _ in rows)
        if derived:
            rows += [
                (9, q[::-1, ::-1], w)
                for d, q, w in rows
                if d == 6 and len(_holes(q)) == 1 and _holes(q)[0] > 0.58
            ]
        if not rows:
            raise ValueError("Missing score templates")
        return cls(*(np.asarray(v) for v in zip(*rows)), derived_nine=derived)

    def _read(self, glyph):
        img = _normalize(glyph)
        error = np.abs(self.images - img).mean(axis=(1, 2)) + 0.005 * abs(
            self.widths - glyph.shape[1]
        )
        i = int(np.argmin(error))
        value = int(self.digits[i])
        loss = float(error[i])
        margin = float(error[self.digits != value].min() - loss)
        holes = _holes(img)
        if (
            loss > 0.09
            or margin < 0.02
            or not _same_holes(self.holes[i], holes)
            or value == 9
            and self.derived_nine
            and not (len(holes) == 1 and holes[0] < 0.4)
        ):
            return None
        return value, loss, margin

    def read(self, header):
        part = _parts(header)
        if part is None:
            return None
        layout, pair = part
        values = []
        worst, bound = 0.0, 1.0
        for boxes in pair:
            digits = []
            for glyph in boxes:
                q = self._read(glyph)
                if q is None:
                    return None
                digit, loss, margin = q
                digits.append(str(digit))
                worst = max(worst, loss)
                bound = min(bound, margin)
            if len(digits) > 1 and digits[0] == "0":
                return None
            values.append(int("".join(digits)))
        left, right = values
        return dict(
            layout=layout,
            left=left,
            right=right,
            ordinal=left + right + 1,
            worst_loss=round(worst, 5),
            min_margin=round(bound, 5),
        )


def _headers(path):
    with np.load(path, allow_pickle=False) as z:
        times, images = z["times"], z["images"]
    if (
        times.ndim != 1
        or not len(times)
        or not np.issubdtype(times.dtype, np.number)
        or times.dtype.kind not in "fiu"
        or not np.isfinite(times).all()
        or times[0] < 0
        or np.any(times[1:] <= times[:-1])
        or images.dtype != np.uint8
        or images.shape != (len(times), 82, 370)
    ):
        raise ValueError(
            "Expected strictly increasing seconds and matching luma headers"
        )
    return times, images


def train_manifest(path):
    """Read explicit local paths and labelled indices. No media discovery."""
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    cache = {}

    def item(v):
        key = path.parent / v["header"]
        if key not in cache:
            expected = manifest["header_sha256"][v["header"]]
            if sha256(key.read_bytes()).hexdigest() != expected:
                raise ValueError("Labelled header SHA-256 mismatch")
            cache[key] = _headers(key)[1]
        i = v["index"]
        if type(i) is not int or not 0 <= i < len(cache[key]):
            raise ValueError("Invalid labelled frame index")
        return cache[key][i]

    rotate = manifest.get("rotate_six", False)
    if type(rotate) is not bool:
        raise ValueError("rotate_six must be boolean")
    scores = ScoreAtlas.train(
        ((item(q), q["left"], q["right"]) for q in manifest["scores"]),
        rotate_six=rotate,
    )
    timer = TimerAtlas.train(
        (item(q)[:75, 125:245], q["label"]) for q in manifest["timer"]
    )
    return scores, timer


def _key(v):
    return v["layout"], v["left"], v["right"]


def _runs(observations):
    group = []
    low = high = None
    for v in observations:
        x = v["pts_s"] + v["seconds"]
        if group and (
            _key(v) != _key(group[-1])
            or v["pts_s"] - group[-1]["pts_s"] > 14
            or v["seconds"] > group[-1]["seconds"]
            or max(high, x) - min(low, x) > 1.35
        ):
            yield group
            group = []
        low = min(low, x) if group else x
        high = max(high, x) if group else x
        group.append(v)
    if group:
        yield group


def _candidate(group):
    # Keyframes may oversample a single displayed second. Give each second one vote.
    estimates = {}
    for q in group:
        estimates.setdefault(q["seconds"], []).append(q["pts_s"] + q["seconds"] - 99.5)
    origin = median(median(values) for values in estimates.values())
    first, last = group[0], group[-1]
    duration = last["pts_s"] - first["pts_s"]
    reasons = []
    if len(estimates) < 3 or duration < 3:
        reasons.append("insufficient_countdown")
    if first["seconds"] < 90 or origin < -0.75:
        reasons.append("opening_not_visible")
    # Every native reading gives a one-second quantisation interval.
    begin = max(max(v) for v in estimates.values()) - 0.5
    end = min(min(v) for v in estimates.values()) + 0.5
    if begin > end + 0.2:
        reasons.append("inconsistent_timer")
    return dict(
        ordinal=first["ordinal"],
        left=first["left"],
        right=first["right"],
        layout=first["layout"],
        start_s=round(origin, 4),
        window_s=[round(first["pts_s"], 4), round(last["pts_s"], 4)],
        first_seconds=first["seconds"],
        last_seconds=last["seconds"],
        samples=len(group),
        distinct_seconds=len(estimates),
        worst_loss=max(v["worst_loss"] for v in group),
        min_margin=min(v["min_margin"] for v in group),
        reasons=reasons,
    )


def _incompatible(a, b):
    if b["ordinal"] <= a["ordinal"]:
        return True
    x, y = a["left"], a["right"]
    u, v = b["left"], b["right"]
    if x <= u and y <= v:
        return False
    # Some broadcasts reverse the teams after half time and in overtime.
    swap = a["ordinal"] <= 12 < b["ordinal"] or b["ordinal"] >= 25
    return not (swap and y <= u and x <= v)


def _reset(candidate, pre):
    """An independent low timer just before the 1:xx reset can corroborate sparse video."""
    start = candidate["start_s"]
    low = [
        v
        for v in pre
        if _key(v) == _key(candidate)
        and v["pts_s"] < start
        and 0 <= v["seconds"] <= 10
        and -0.25 <= start - v["pts_s"] - v["seconds"] <= 1.5
    ]
    if not low or any(b["seconds"] > a["seconds"] for a, b in zip(low, low[1:])):
        return []
    return low


def _playable(left, right):
    return max(left, right) <= 12 or min(left, right) >= 12 and abs(left - right) <= 1


def decide(observations, pre=()):
    """A live opening needs both an active countdown and simultaneous scores.

    Repeated/contradictory credible runs are vetoed, never chosen by their
    distance to a requested schedule.
    """
    candidates = [_candidate(g) for g in _runs(observations)]
    for q in candidates:
        reset = _reset(q, pre)
        q["reset_ticks"] = [v["index"] for v in reset]
        q["basis"] = "countdown"
        if not _playable(q["left"], q["right"]):
            q["reasons"].append("finished_map")
        span = q["window_s"][1] - q["window_s"][0]
        if (
            q["reasons"] == ["insufficient_countdown"]
            and q["distinct_seconds"] >= 2
            and span >= 1.25
            and q["first_seconds"] >= 94
            and reset
            and reset[-1]["seconds"] <= 2
            and (span >= 3 or len({v["seconds"] for v in reset}) >= 2)
        ):
            q["reasons"].clear()
            q["basis"] = "countdown_with_reset"
    credible = [q for q in candidates if not q["reasons"]]
    for i, a in enumerate(credible):
        for b in credible[i + 1 :]:
            why = None
            if a["ordinal"] == b["ordinal"]:
                why = "repeated_ordinal"
            elif b["start_s"] - a["start_s"] < 15 or b["start_s"] <= a["window_s"][1]:
                why = "overlapping_openings"
            elif _incompatible(a, b):
                why = "score_order_conflict"
            if why:
                for q in (a, b):
                    if why not in q["reasons"]:
                        q["reasons"].append(why)
    for a in credible:
        for q in observations:
            if (
                _key(q) != _key(a)
                and abs(q["pts_s"] + q["seconds"] - 99.5 - a["start_s"]) <= 1.5
            ):
                a["reasons"].append("simultaneous_score_conflict")
                break
    for a in credible:
        # A single replay can have a perfectly coherent timer. Require either
        # an observed low-to-high reset or an adjacent scoreboard state.
        adjacent = any(
            abs(b["ordinal"] - a["ordinal"]) == 1 and not b["reasons"] for b in credible
        )
        if not a["reset_ticks"] and not adjacent:
            a["reasons"].append("isolated_unconfirmed_run")
    return dict(
        accepted=[q for q in candidates if not q["reasons"]],
        rejected=[q for q in candidates if q["reasons"]],
    )


def scan(times, images, scores, timer):
    if (
        len(times) != len(images)
        or not len(times)
        or any(
            not isfinite(t) or t < 0 or i and t <= times[i - 1]
            for i, t in enumerate(times)
        )
    ):
        raise ValueError("Need positive ordered PTS and one header per timestamp")
    observations = []
    pre = []
    count = 0
    for i, (t, img) in enumerate(zip(times, images)):
        reading = scores.read(img)
        if reading is None:
            continue
        count += 1
        value = timer.read(img[:75, 125:245])
        if value is not None and 0 <= value <= 10:
            pre.append(dict(index=i, pts_s=float(t), seconds=value, **reading))
        if value is not None and 60 <= value <= 99:
            observations.append(dict(index=i, pts_s=float(t), seconds=value, **reading))
    return dict(
        header_frames=len(times),
        recognized_scores=count,
        active_frames=len(observations),
        derived_nine=scores.derived_nine,
        **decide(observations, pre),
        observations=observations,
        reset_observations=pre,
    )


def verify_start(report, start_s, expected, *, tolerance_s=2.0):
    if (
        type(expected) is not int
        or expected < 1
        or not isfinite(start_s)
        or not isfinite(tolerance_s)
        or tolerance_s <= 0
    ):
        raise ValueError("Need a finite start, positive tolerance and ordinal")
    near = [q for q in report["accepted"] if abs(q["start_s"] - start_s) <= tolerance_s]
    if len(near) != 1:
        return "unverified"
    return "verified" if near[0]["ordinal"] == expected else "ordinal_conflict"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("header", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    scores, timer = train_manifest(args.manifest)
    result = scan(*_headers(args.header), scores, timer)
    result.update(
        header_sha256=sha256(args.header.read_bytes()).hexdigest(),
        manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest(),
    )
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
