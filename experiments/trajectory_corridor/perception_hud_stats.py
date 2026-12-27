"""Check the lower K/D/A line on a standard international broadcast card."""

import cv2
import numpy as np


def standard_death_evidence(card, side, *, named, active):
    """A live card has HP above equipment. A death card replaces it with K/D/A."""
    if (
        card.shape != (90, 320, 3)
        or card.dtype != np.uint8
        or side not in {"left", "right"}
    ):
        raise ValueError("Expected a standard 320 by 90 card and a screen side")
    if not named:
        return dict(life="unknown", reason="unnamed")
    if active:
        return dict(life="alive", reason="named_health_bar")
    normalized = card if side == "left" else card[:, ::-1]
    _, sat, val = cv2.split(cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV))
    glyphs = (sat < 75) & (val > 145)
    hp = int(glyphs[10:30, 262:311].sum())
    lower = glyphs[54:81, 63:151].astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(lower)[2][1:]
    digits = [
        int(x)
        for x, _, w, h, count in stats
        if 5 <= w <= 12 and 10 <= h <= 14 and count >= 16
    ]
    separators = [
        int(x)
        for x, _, w, h, count in stats
        if 5 <= w <= 12 and 15 <= h <= 18 and count >= 16
    ]
    # Depending on the number of digits, the slash spacing is about 20 or 30 px.
    line = False
    if len(separators) == 2:
        a, b = sorted(separators)
        line = (
            17 <= b - a <= 33
            and any(x < a for x in digits)
            and any(a < x < b for x in digits)
            and any(x > b for x in digits)
        )
    dead = hp < 12 and line
    return dict(
        life="dead" if dead else "unknown",
        reason="lower_kda" if dead else "insufficient_card_evidence",
        digit_x=digits,
        separator_x=separators,
        hp_glyphs=hp,
    )
