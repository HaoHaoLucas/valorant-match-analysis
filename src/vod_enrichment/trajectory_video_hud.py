"""Read named broadcast slots independently of minimap portrait predictions."""

from collections import defaultdict
import json
from pathlib import Path
import cv2
import numpy as np

from .hud_candidates import card_rect, health_bar_evidence, HudReader
from .rings import name_visible
from .trajectory_stage1_video import _colour_evidence, _hud_colour
from .trajectory_round_team_mapping import build_round_mapping


def _compact_card(image, template, side, *, red_floor=170):
    """Read a name-over-HP card and isolate just the validated bar rows."""
    x, y, w, h = template["rect"]
    if side == "right":
        x = image.shape[1] - x - w
        image = image[:, ::-1]
    if h < 12 or y < 0 or x < 3*h or x+8*h > image.shape[1] or y+2*h > image.shape[0]:
        return None, None
    portrait = image[y:y+h, x-3*h:x-h]
    chroma = cv2.cvtColor(portrait, cv2.COLOR_BGR2HSV)[:, :, 1]
    # A thin, long, saturated health bar immediately follows bright HP digits.
    hp = image[y+h:y+2*h, x:x+8*h]
    hue, sat, val = cv2.split(cv2.cvtColor(hp, cv2.COLOR_BGR2HSV))
    color = ((hue <= 10) | (hue >= red_floor) | ((hue >= 70) & (hue <= 110)))
    colored = color & (sat > 120) & (val > 165)
    rows = np.flatnonzero(colored[:, 3*h:7*h].mean(axis=1) >= .9)
    digits = (sat[:, h:2*h] < 65) & (val[:, h:2*h] > 195)
    if (h/8 <= len(rows) <= h/2 and rows[-1]-rows[0]+1 == len(rows)
            and digits.sum() >= h):
        return "living_bar", hp[rows[0]:rows[-1]+1, 3*h:7*h]
    return ("gray_portrait" if np.mean(chroma > 65) < .15 else None), None


def named_return_card(image, template, side):
    return _compact_card(image, template, side)[0]


def compact_bar_color(image, template, side):
    """Ignore the card background, which can carry the opposite team's colour."""
    _, pixels = _compact_card(image, template, side)
    return _colour_evidence(pixels)["label"] if pixels is not None else None


def _compact_red_fraction(image, template, side):
    """Recover a noisy red row only on a registered native name-over-HP card."""
    rect = template.get("rect")
    if not isinstance(rect, (tuple, list)) or len(rect) != 4 or not all(type(v) is int for v in rect):
        return None
    x, y, w, h = rect
    edge = x if x < 960 else 1920 - x - w
    if (not (89 <= edge <= 101 and 19 <= h <= 23 and 130 <= w <= 157)
            or not 0 <= y <= 1000 or template.get("shape") != [h, w]
            or (x >= 960) != (side == "right")
            or _compact_card(image, template, side)[0] is not None):
        return None
    # Only row selection tolerates codec noise. Keep the original color test
    # and require a majority of the pixels to be inside the strict red band.
    _, strip = _compact_card(image, template, side, red_floor=168)
    if strip is None or _colour_evidence(strip)["label"] != "red":
        return None
    hue = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)[:, :, 0]
    fraction = float(((hue <= 10) | (hue >= 170)).mean())
    return fraction if fraction >= 0.55 else None


class RoundHUD:
    def __init__(self, source, options):
        self.roster = source["roster"]
        profile = source.get("hud_card_profile", "standard")
        if profile not in ("standard", "name_over_hp"):
            raise ValueError("Unknown HUD card profile")
        self.compact = profile == "name_over_hp"
        self.collect_compact_life = self.compact and options.get("collect_compact_life") is True
        self.compact_life_readings = []
        self.templates = source.get("name_templates", [])
        if self.templates and len(self.templates) != len(self.roster):
            raise ValueError("HUD name templates must match the ordered roster")
        layout = Path(
            options.get("layout") or Path(__file__).with_name("hud_americas2026.json")
        )
        self.layout = json.loads(layout.read_bytes())
        self.reader = (
            HudReader(options["dependency"], str(layout))
            if options.get("dependency") and not self.compact
            else None
        )
        self.observations = []
        self.details = {}
        self.slots = []
        self.life = {}
        self.return_cards = defaultdict(dict)
        self.return_targets = {
            p["player_uid"] for p in self.roster
            if any((s.get("agent") or "").casefold() == "sage" and s.get("team_uid")
                   and s["team_uid"] == p.get("team_uid") and s["player_uid"] != p["player_uid"]
                   for s in self.roster)
        } if options.get("observe_returns") else set()

    def observe(self, rid, t, image, visible, *, broadcast_replay=False):
        visible = visible and not broadcast_replay
        native = (visible and self.collect_compact_life and image is not None
                  and image.shape == (1080, 1920, 3) and image.dtype == np.uint8)
        # The name and HP card can change between the slower full-HUD samples.
        if visible and self.return_targets and self.templates:
            if image.shape[:2] != (1080, 1920):
                image = cv2.resize(image, (1920, 1080))
            for i, (member, template) in enumerate(zip(self.roster, self.templates)):
                uid = member["player_uid"]
                if uid in self.return_targets:
                    self.return_cards[uid][t] = (
                        named_return_card(image, template, "left" if i < 5 else "right")
                        if name_visible(image, template) else None
                    )
        last = self.observations[-1] if self.observations else None
        if (last and last["view_valid"] == visible
                and last["broadcast_replay"] == broadcast_replay and t - last["video_ms"] < 199.999):
            return
        self.observations.append(dict(round_uid=rid, video_ms=t, view_valid=visible, broadcast_replay=broadcast_replay))
        self.life = {}
        if not visible or not self.templates:
            return
        image = (
            cv2.resize(image, (1920, 1080))
            if image.shape[:2] != (1080, 1920)
            else image
        )
        slots = self.reader.read(image).get("slots", []) if self.reader else []
        readings = {s["screen_slot"]: s for s in slots}
        groups = defaultdict(list)
        named = []
        for i, (member, template) in enumerate(
            zip(self.roster, self.templates, strict=True)
        ):
            if not name_visible(image, template):
                continue
            uid = member["player_uid"]
            side = "left" if i < 5 else "right"
            if self.compact:
                color = compact_bar_color(image, template, side)
                alive = color is not None
                if native and not alive:
                    fraction = _compact_red_fraction(image, template, side)
                    if fraction is not None:
                        self.compact_life_readings.append(
                            dict(round_uid=rid, video_ms=t, player_uid=uid, slot_index=i,
                                 strict_red_fraction=fraction)
                        )
            else:
                x, y, w, h = card_rect(self.layout, i)
                bar = health_bar_evidence(image[y : y + h, x : x + w], side, True)
                cue = dict(
                    card_rect_px=[x, y, w, h], screen_side=side, health_bar_evidence=bar
                )
                color = _hud_colour(cue, image)["label"]
                alive = bar["active_candidate"]
            if alive:
                self.life[uid] = dict(
                    life_state="alive", life_segment_id=None, life_observed_at_ms=t
                )
            if color:
                groups[color, member["team_uid"]].append(
                    dict(slot_index=i, identity_verified=True)
                )
            raw = {
                k: v
                for k, v in readings.get(i, {}).items()
                if k in ("agent", "ultimate", "abilities")
            }
            raw["name"] = dict(value=member["name"], source="slot_name_template")
            named.append(
                dict(player_uid=uid, slot_index=i, identity_status="assigned", raw=raw)
            )
        self.details[t] = dict(
            named_color_claims={color: sorted({u for c, u in groups if c == color}) for color in ("red", "teal")},
            team_bindings={
                color: dict(team_uid=team, start_ms=t, evidence=slots)
                for (color, team), slots in groups.items()
                if len(slots) >= 2
                and not any(c == color and other != team for c, other in groups)
            }
        )
        self.slots.append(
            dict(
                round_uid=rid,
                video_ms=t,
                layout=dict(coordinate_transform_valid=True),
                hud_life=dict(slots=named),
            )
        )

    def mapping(self):
        return build_round_mapping(self.observations, self.details, self.roster, continue_single_side=True)
