"""Independent compact broadcast card observations, restricted to a known layout."""

from math import isfinite

import cv2
import numpy as np


def _sample(image, slot):
    if (
        image.shape != (1080, 1920, 3)
        or image.dtype != np.uint8
        or type(slot) is not int
        or not 0 <= slot < 10
    ):
        raise ValueError("Expected a normalized compact card at a known slot")
    y = 585 + 100 * (slot % 5)
    side = image if slot < 5 else image[:, ::-1]
    return side[y - 10 : y + 75, :328]


def _glyphs(card):
    hue, sat, val = cv2.split(cv2.cvtColor(card, cv2.COLOR_BGR2HSV))
    return hue, sat, val, ((sat < 65) & (val > 190)).astype(np.uint8)


def eye_template(image, slot):
    """Take one independently verified observer eye from a training frame."""
    white = _glyphs(_sample(image, slot))[3]
    icon = white[4:20, 300:321].copy()
    if not 65 <= icon.sum() <= 210:
        raise ValueError("Unconfirmed observer eye")
    return icon


def compact_evidence(image, slot, *, named, positive_bar, eye):
    """Require explicit glyphs for both life cues. Absent color never proves death."""
    if eye.dtype != np.uint8 or eye.shape != (16, 21) or not 65 <= eye.sum() <= 210:
        raise ValueError("Expected the pinned observer template")
    if not named:
        return dict(life="unknown", reason="unnamed", observer_score=None)
    hue, sat, val, white = _glyphs(_sample(image, slot))
    score = float(
        cv2.matchTemplate(white[2:22, 298:323], eye, cv2.TM_CCOEFF_NORMED).max()
    )
    upper = int(white[13:31, 230:298].sum())
    hp = int(white[35:52, 117:151].sum())
    lower = int(white[36:55, 95:191].sum())
    credits = int(white[66:81, 95:194].sum())
    grey = float((sat[10:32, 28:72] > 65).mean())
    colored = (
        (sat > 100)
        & (val > 155)
        & ((hue <= 12) | (hue >= 167) | ((hue >= 70) & (hue <= 110)))
    )
    mid = colored[41:47, 151:207]
    columns = np.flatnonzero(mid.sum(axis=0) >= 3)
    start = width = None
    contrast = 0.0
    if columns.size:
        run = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)[0]
        start, width = int(run[0]), len(run)
        contrast = float(
            mid[:, run].mean()
            - 0.5
            * (colored[36:39, 151 + run].mean() + colored[49:52, 151 + run].mean())
        )
    short = (
        start is not None
        and start <= 5
        and width >= 4
        and contrast >= 0.35
        and hp >= 18
        and upper >= 45
    )
    dead = grey < 0.15 and lower >= 80 and credits >= 20 and upper < 40
    life, reason = "unknown", "insufficient_card_evidence"
    if dead and positive_bar:
        reason = "conflicting_card_evidence"
    elif positive_bar or short:
        life, reason = "alive", "original_bar" if positive_bar else "anchored_bar"
    elif dead:
        life, reason = "dead", "grey_portrait_lower_stats_and_credits"
    return dict(
        life=life,
        reason=reason,
        observer_score=score,
        portrait_chroma=grey,
        upper_glyphs=upper,
        lower_glyphs=lower,
        credit_glyphs=credits,
        hp_glyphs=hp,
        start=start,
        width=width,
        contrast=contrast,
    )


def spectator(slots):
    """Read one named eye. Reject conflicting, unverified and dead slots."""
    if len(slots) != 10:
        raise ValueError("Expected ten ordered slots")
    eligible = sorted(
        (s["observer_score"], i)
        for i, s in enumerate(slots)
        if s["observer_score"] is not None
    )
    if (
        not eligible
        or eligible[-1][0] < 0.70
        or len(eligible) > 1
        and eligible[-1][0] - eligible[-2][0] < 0.12
    ):
        return None
    slot = eligible[-1][1]
    return slot if slots[slot]["life"] != "dead" else None


def life_changes(readings):
    """Two consecutive positive samples confirm a transition within a live run.

    Times are native samples. Emit both first evidence and causal confirmation.
    Unknown or invalid readings cannot trigger a death or a return.
    """
    last_t = last_positive = state = pending = previous = None
    events = []
    for t, life in readings:
        if (
            not isfinite(t)
            or last_t is not None
            and t <= last_t
            or life not in {"alive", "dead", "unknown", "invalid"}
        ):
            raise ValueError("Invalid ordered life readings")
        if life == "invalid" or last_t is not None and t - last_t > 325:
            last_positive = state = pending = previous = None
        last_t = t
        if life in {"unknown", "invalid"}:
            pending = previous = None
            continue
        if life == state:
            last_positive = t
        elif previous == life:
            if state is not None and pending - last_positive <= 3000:
                events.append(
                    dict(
                        kind="death" if life == "dead" else "return",
                        last_positive_ms=last_positive,
                        onset_ms=pending,
                        confirmed_ms=t,
                    )
                )
            state, last_positive = life, t
        previous, pending = life, t
    return events
