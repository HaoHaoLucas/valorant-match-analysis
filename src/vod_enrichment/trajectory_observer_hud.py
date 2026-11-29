"""Read identities from a configured observer nameplate and team portrait bars."""

from collections import defaultdict
from pathlib import Path
import hashlib

import cv2
import numpy as np

from .agent_names import agent_key
from .trajectory_route_killfeed import _aliases, _normalized
from .trajectory_sidebar_colors import _engine


def _rect(rect):
    if (not isinstance(rect, (list, tuple)) or len(rect) != 4
            or any(type(v) is not int for v in rect)):
        raise ValueError("Observer HUD rectangles need four integer coordinates on 1920x1080")
    x, y, w, h = rect
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > 1920 or y+h > 1080:
        raise ValueError("Observer HUD rectangle outside 1920x1080")
    return x, y, w, h


def _crop(frame, rect):
    x, y, w, h = rect
    rows, cols = frame.shape[:2]
    return frame[round(y*rows/1080):round((y+h)*rows/1080),
                 round(x*cols/1920):round((x+w)*cols/1920)]


def _names(roster):
    aliases = _aliases()
    names = defaultdict(set)
    teams = defaultdict(set)
    for member in roster:
        teams[_normalized(member["team_uid"])].add(member["player_uid"])
        name = _normalized(member.get("name") or "")
        canonical = aliases.get(name, name)
        for label in {name, canonical} | {a for a, target in aliases.items() if target == canonical}:
            if label:
                uid = member["player_uid"]
                names[label].add(uid)
                names[_normalized(member["team_uid"]) + label].add(uid)
    return names, teams


def read_pov_name(crop, ocr, names):
    if crop.size == 0 or ocr is None:
        return None
    rows, _ = ocr(cv2.resize(crop, None, fx=2, fy=2), use_det=False, use_cls=False)
    if not rows or len(rows) != 1:
        return None
    text, score = rows[0]
    if not np.isfinite(score) or score < .90:
        return None
    words = text.strip().split()
    if not words:
        return None
    # A complete nickname, optionally preceded by a separate club tag. Accept
    # joined spellings only when the club prefix itself is known from the roster.
    spellings, teams = names
    candidates = set(spellings.get(_normalized(text), ()))
    if len(words) == 2:
        candidates.update(spellings.get(_normalized(words[-1]), ()))
        known_team = teams.get(_normalized(words[0]))
        if known_team:
            candidates &= known_team
    return next(iter(candidates)) if len(candidates) == 1 else None


class ObserverHUD:
    def __init__(self, layout, roster, templates=None):
        if not isinstance(layout, dict) or not layout or set(layout) - {"name_rect", "team_bars"}:
            raise ValueError("Expected observer_hud.name_rect or observer_hud.team_bars")
        self.name_rect = _rect(layout["name_rect"]) if "name_rect" in layout else None
        self.ocr = _engine() if self.name_rect else None
        self.names = _names(roster)
        self.agent_uids = defaultdict(list)
        for p in roster:
            self.agent_uids[agent_key(p["agent"])].append(p["player_uid"])
        self.templates = {}
        self.bars = {}
        self.last_bar_ms = -float("inf")
        if "team_bars" in layout:
            bars = layout["team_bars"]
            if set(bars) != {"red", "teal", "portrait_height"}:
                raise ValueError("Expected red and teal team rectangles and reference portrait_height")
            self.height = bars["portrait_height"]
            if type(self.height) is not int or not 1 <= self.height <= 1080:
                raise ValueError("Invalid team bar portrait_height")
            self.bars = {color: _rect(bars[color]) for color in ("red", "teal")}
            if not templates:
                raise ValueError("Team bars require a pinned team_bar_templates model manifest")
            for label, entry in templates.items():
                data = Path(entry["path"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                    raise ValueError("Team bar template checksum mismatch")
                template = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if template is None:
                    raise ValueError("Invalid team bar portrait template")
                self.templates[agent_key(label)] = template
        self.scaled = {}

    def read(self, frame, t):
        uid = read_pov_name(_crop(frame, self.name_rect), self.ocr, self.names) if self.name_rect else None
        votes = []
        if self.bars and t-self.last_bar_ms >= 240:
            self.last_bar_ms = t
            height = max(1, round(self.height*frame.shape[0]/1080))
            if height not in self.scaled:
                self.scaled[height] = []
                for label, image in self.templates.items():
                    for h in sorted({max(1, round(height*scale)) for scale in (.85, 1, 1.15)}):
                        small = cv2.resize(image, (max(1, round(h*image.shape[1]/image.shape[0])), h),
                                           interpolation=cv2.INTER_AREA)
                        self.scaled[height].extend([(label, small), (label, cv2.flip(small, 1))])
            for color, rect in self.bars.items():
                match = self.bar_player(_crop(frame, rect), color, self.scaled[height])
                if match:
                    votes.append((t, match, color, f"team_bar:{t}:{color}:{match}"))
        return uid, votes

    def bar_player(self, patch, color, templates):
        if not patch.size:
            return None
        # Read the observed bar tint as well as its configured location.
        signed = np.median(patch[:, :, 1].astype(np.int16) - patch[:, :, 2])
        if (color == "red" and signed > -10) or (color == "teal" and signed < 7):
            return None
        matches = []
        for label, template in templates:
            h, w = template.shape[:2]
            if h > patch.shape[0] or w > patch.shape[1]:
                continue
            _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED))
            matches.append((score, label, x+w/2, y+h/2, h))
        if not matches:
            return None
        score, label, x, y, h = max(matches)
        if score < .8 or len(self.agent_uids[label]) != 1:
            return None
        if any(other != label and score - rival < .08 and abs(cx-x) < h and abs(cy-y) < h
               for rival, other, cx, cy, _ in matches):
            return None
        return self.agent_uids[label][0]


def confirm_names(frames):
    """Require a second native read of the same name without crossing an invalid frame."""
    for i, frame in enumerate(frames):
        uid = frame.get("_pov_name")
        if not uid:
            continue
        for j in (i-1, i+1):
            if (0 <= j < len(frames) and frames[j].get("_pov_name") == uid
                    and abs(frames[j]["video_ms"]-frame["video_ms"]) <= 150):
                frame["pov_nameplate"] = {"player_uid": uid, "corroborating_ms": frames[j]["video_ms"]}
                break
    for frame in frames:
        frame.pop("_pov_name", None)


def resolve_team_bars(report, votes, roster):
    teams_by_uid = {p["player_uid"]: p["team_uid"] for p in roster}
    teams = set(teams_by_uid.values())
    if len(teams) != 2:
        return
    for interval in report["intervals"]:
        if interval["status"] != "insufficient_paired_named_hud":
            continue
        paired = defaultdict(dict)
        claims = {"red": set(), "teal": set()}
        for t, uid, color, ident in votes:
            if interval["start_ms"] <= t <= interval["end_ms"]:
                claims[color].add(teams_by_uid[uid])
                paired[t][color] = {"uid": uid, "color": color, "video_ms": t, "evidence_id": ident}
        if any(len(side) != 1 for side in claims.values()) or claims["red"] == claims["teal"]:
            continue
        times = sorted(t for t, reading in paired.items() if len(reading) == 2)
        if not times or times[-1] - times[0] < 450:
            continue
        witnesses = [w for t in (times[0], times[-1]) for w in paired[t].values()]
        pair = {color: next(iter(side)) for color, side in claims.items()}
        if any(set(interval.get("claims", {}).get(c, [])) - {team} for c, team in pair.items()):
            continue
        method = "team_bar_portraits"
        interval.update(status="visual_consensus", method=method, witnesses=witnesses, mapping={
            c: {"team_uid": team, "method": method, "evidence_ids": [w["evidence_id"] for w in witnesses]}
            for c, team in pair.items()
        })
