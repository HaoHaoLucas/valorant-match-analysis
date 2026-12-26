"""Independent carried-Spike evidence from native 720p name-over-HP cards.

The badge names the holder only. It says nothing about the position of an
avatar, the observed player's identity, or ownership of a minimap detection.
"""

import cv2
import numpy as np

from src.vod_enrichment.rings import name_visible
from src.vod_enrichment.trajectory_stage1_video import _colour_evidence
from src.vod_enrichment.trajectory_video_hud import _compact_card, compact_bar_color


# A white inverted triangle with a hollow centre on the card's outer tab.
# Its interior differs from the eye symbol on the inner edge of the card.
_BADGE = np.array(
    [
        [int(ch == "#") for ch in row]
        for row in (
            "....................",
            "....................",
            "....................",
            "....................",
            "....#####..#####....",
            "...##.##....##..#...",
            "....#.#..##..#.#....",
            "....###.#..#..##....",
            ".....##.#..#..#.....",
            ".....##.#..#.##.....",
            ".........##.........",
            ".......#....#.......",
            ".......######.......",
            "........#..#........",
            "........#..#........",
            ".........##.........",
            "....................",
            "....................",
            "....................",
        )
    ],
    dtype=np.uint8,
)


def _badge(image, index):
    # Native pixels, mirrored into the right card's orientation. Search a
    # small offset only, rejecting cards still sliding into the layout.
    left = index < 5
    y = round((585 + 100 * (index % 5)) * 2 / 3) + 31
    strip = image[y : y + 25, :35][:, ::-1] if left else image[y : y + 25, -35:]
    low = strip.min(axis=2)
    white = ((low >= 154) & (strip.max(axis=2) - low <= 68)).astype(np.uint8)
    scores = cv2.matchTemplate(white, _BADGE, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores[:, 2:9])
    x = 35 - (dx + 2) - 20 if left else 1280 - 35 + dx + 2
    return float(score), [x, y + dy, 20, 19]


def _valid_slot(template, index):
    if not isinstance(template, dict):
        return False
    rect = template.get("rect")
    if (
        not isinstance(rect, list)
        or len(rect) != 4
        or not all(type(v) is int for v in rect)
    ):
        return False
    x, y, w, h = rect
    edge = x if index < 5 else 1920 - x - w
    return (
        89 <= edge <= 101
        and 130 <= w <= 157
        and 19 <= h <= 23
        and template.get("shape") == [h, w]
        and abs(y - (585 + 100 * (index % 5))) <= 3
    )


def named_carrier(image, source):
    """Return a unique named living holder in this exact BGR frame, or None.

    `source` is a single map's production configuration. Returned rectangles
    are in native image pixels. The score is a normalized badge correlation,
    not an identity probability. An ambiguous symbol invalidates the frame
    even if only one of the matching cards has a readable name.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.shape != (720, 1280, 3)
        or image.dtype != np.uint8
        or not isinstance(source, dict)
        or source.get("hud_card_profile") != "name_over_hp"
    ):
        return None
    templates = source.get("name_templates")
    roster = source.get("roster")
    if not all(
        isinstance(rows, list) and len(rows) == 10 for rows in (templates, roster)
    ):
        return None
    ids = [row.get("player_uid") if isinstance(row, dict) else None for row in roster]
    if not all(isinstance(uid, str) and uid for uid in ids) or len(set(ids)) != 10:
        return None
    if not all(_valid_slot(template, i) for i, template in enumerate(templates)):
        return None
    best, other, *_ = sorted(
        ((*_badge(image, i), i) for i in range(10)),
        reverse=True,
    )
    score, rect, index = best
    if score < 0.70 or other[0] >= 0.70 or score - other[0] < 0.15:
        return None
    template = templates[index]
    pixels = template.get("white_pixels")
    h, w = template["shape"]
    if (
        not isinstance(pixels, list)
        or not pixels
        or not all(type(n) is int and 0 <= n < h * w for n in pixels)
    ):
        return None
    # The registered name masks and HP bars use the canonical HUD scale.
    hud = cv2.resize(image, (1920, 1080))
    if not name_visible(hud, template):
        return None
    side = "left" if index < 5 else "right"
    color = compact_bar_color(hud, template, side)
    if color is None:
        # A compressed red bar can lose an entire row of votes at hue 170.
        # Relax only row selection. The pixels still need independent red
        # support under the standard HUD colour test and bright HP digits.
        _, bar = _compact_card(hud, template, side, red_floor=168)
        if bar is not None and _colour_evidence(bar)["label"] == "red":
            color = "red"
    if color not in ("red", "teal"):
        return None
    return dict(
        player_uid=ids[index],
        slot_index=index,
        team_color=color,
        score=score,
        badge_rect=rect,
    )
