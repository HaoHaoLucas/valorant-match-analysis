from __future__ import annotations

from typing import Any, Protocol, TypedDict

TERMINAL_SLACK_MS = 1.0


class CurvePoint(TypedDict):
    t_ms: float
    action_s: float
    p_atk: float
    is_terminal: bool


class RoundCurve(TypedDict):
    model_id: str
    map_id: str
    round_num: int
    points: list[CurvePoint]
    terminal_t: float | None


class ModelInfo(TypedDict):
    id: str
    name: str


class WinProbModel(Protocol):
    id: str
    name: str

    def predict_round(self, map_id: str, round_num: int) -> RoundCurve:
        ...


def finalize_curve_points(
    points: list[dict[str, Any]],
    *,
    terminal_t: float | None = None,
    y: float | None = None,
) -> list[dict[str, Any]]:
    """Attach is_terminal and append a snap point when the last grid t is >1ms away.

    Does not change the parquet 1ms is_terminal rule; this is a serving-layer patch so
    the UI can draw a linear snap to y instead of interpolating from the last grid.
    """
    if not points:
        return []
    out: list[dict[str, Any]] = []
    for pt in points:
        t = float(pt["t_ms"])
        is_term = bool(pt.get("is_terminal", False))
        if terminal_t is not None and abs(t - float(terminal_t)) < TERMINAL_SLACK_MS:
            is_term = True
        p = float(pt["p_atk"])
        if is_term and y is not None:
            p = float(y)
        out.append(
            {
                "t_ms": t,
                "action_s": float(pt["action_s"]),
                "p_atk": p,
                "is_terminal": is_term,
            }
        )
    if terminal_t is None or y is None:
        return out
    term = float(terminal_t)
    if any(abs(float(pt["t_ms"]) - term) < TERMINAL_SLACK_MS for pt in out):
        return out
    last = out[-1]
    last_t = float(last["t_ms"])
    freeze_ms = last_t - float(last["action_s"]) * 1000.0
    out.append(
        {
            "t_ms": term,
            "action_s": (term - freeze_ms) / 1000.0,
            "p_atk": float(y),
            "is_terminal": True,
        }
    )
    out.sort(key=lambda row: float(row["t_ms"]))
    return out


def curve_payload(
    model_id: str,
    map_id: str,
    round_num: int,
    points: list[dict[str, Any]],
    terminal_t: float | None = None,
    y: float | None = None,
) -> RoundCurve:
    finalized = finalize_curve_points(points, terminal_t=terminal_t, y=y)
    return {
        "model_id": model_id,
        "map_id": map_id,
        "round_num": round_num,
        "points": finalized,  # type: ignore[typeddict-item]
        "terminal_t": terminal_t,
    }
