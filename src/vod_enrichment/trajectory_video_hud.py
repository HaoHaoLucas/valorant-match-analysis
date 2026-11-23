"""Read named broadcast slots independently of minimap portrait predictions."""

from collections import defaultdict
import json
from pathlib import Path
import cv2

from .hud_candidates import card_rect, health_bar_evidence, HudReader
from .rings import name_visible
from .trajectory_stage1_video import _hud_colour
from .trajectory_round_team_mapping import build_round_mapping


class RoundHUD:
    def __init__(self, source, options):
        self.roster = source["roster"]
        self.templates = source.get("name_templates", [])
        if self.templates and len(self.templates) != len(self.roster):
            raise ValueError("HUD name templates must match the ordered roster")
        layout = Path(
            options.get("layout") or Path(__file__).with_name("hud_americas2026.json")
        )
        self.layout = json.loads(layout.read_bytes())
        self.reader = (
            HudReader(options["dependency"], str(layout))
            if options.get("dependency")
            else None
        )
        self.observations = []
        self.details = {}
        self.slots = []
        self.life = {}

    def observe(self, rid, t, image, visible, *, broadcast_replay=False):
        visible = visible and not broadcast_replay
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
            x, y, w, h = card_rect(self.layout, i)
            side = "left" if i < 5 else "right"
            bar = health_bar_evidence(image[y : y + h, x : x + w], side, True)
            cue = dict(
                card_rect_px=[x, y, w, h], screen_side=side, health_bar_evidence=bar
            )
            if bar["active_candidate"]:
                self.life[uid] = dict(
                    life_state="alive", life_segment_id=None, life_observed_at_ms=t
                )
            color = _hud_colour(cue, image)["label"]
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
