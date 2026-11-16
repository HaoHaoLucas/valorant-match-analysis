from __future__ import annotations

from bisect import bisect_right
from typing import Any

from .players import player_teams


class RoundIndex:
    def __init__(
        self,
        events: list[dict[str, Any]],
        replay: dict[str, Any] | None = None,
        freeze_ms: float | None = None,
        attacker: str | None = None,
    ) -> None:
        teams = player_teams(replay) if replay else {}
        by_type: dict[str, list[float]] = {}
        by_type_side: dict[tuple[str, str], list[float]] = {}
        plants: list[tuple[float, tuple[float, float] | None]] = []
        kills: dict[str, list[float]] = {}
        kill_sides: list[tuple[float, str]] = []
        freeze = float(freeze_ms) if freeze_ms is not None else None
        first_contact: float | None = None
        for event in events:
            if "t" not in event:
                continue
            t = float(event["t"])
            etype = str(event.get("type") or "")
            by_type.setdefault(etype, []).append(t)
            side = None
            if attacker:
                pid = str(event.get("actorId") or "")
                team = teams.get(pid)
                if team == attacker:
                    side = "atk"
                elif team:
                    side = "def"
            if side is not None:
                by_type_side.setdefault((etype, side), []).append(t)
            if etype == "kill":
                tid = str(event.get("targetId") or "")
                kills.setdefault(tid, []).append(t)
                if side is not None:
                    kill_sides.append((t, side))
            elif etype == "plant":
                pos = event.get("pos") or {}
                xy = None
                try:
                    xy = (float(pos["x"]), float(pos["y"]))
                except (KeyError, TypeError, ValueError):
                    xy = None
                plants.append((t, xy))
            if (
                etype in {"kill", "damage"}
                and (freeze is None or t >= freeze - 1e-6)
                and (first_contact is None or t < first_contact)
            ):
                first_contact = t
        for ts in by_type.values():
            ts.sort()
        for ts in by_type_side.values():
            ts.sort()
        for ts in kills.values():
            ts.sort()
        plants.sort(key=lambda p: p[0])
        kill_sides.sort(key=lambda p: p[0])
        self.by_type = by_type
        self.by_type_side = by_type_side
        self.kills = kills
        self.kill_sides = kill_sides
        self.plants = plants
        self.first_contact = first_contact
        self.freeze_ms = freeze
        self.clears = sorted(
            [(t, "defuse") for t in by_type.get("defuse", [])]
            + [(t, "explode") for t in by_type.get("explode", [])]
        )

    def killed_by(self, pid: str, t: float) -> float | None:
        times = self.kills.get(pid)
        if not times:
            return None
        i = bisect_right(times, t + 1e-6) - 1
        if i < 0:
            return None
        return times[i]

    def count_since(self, etype: str, t: float, window_ms: float) -> int:
        return self._count(self.by_type.get(etype) or [], t, window_ms)

    def count_since_side(self, etype: str, side: str, t: float, window_ms: float) -> int:
        return self._count(self.by_type_side.get((etype, side)) or [], t, window_ms)

    def ms_since(self, etype: str, t: float) -> float:
        return self._ms_since(self.by_type.get(etype) or [], t)

    def ms_since_side(self, etype: str, side: str, t: float) -> float:
        return self._ms_since(self.by_type_side.get((etype, side)) or [], t)

    def last_kill_side(self, t: float) -> float:
        """1 if last kill <= t was by attackers, -1 by defenders, 0 if none."""
        i = bisect_right([kt for kt, _ in self.kill_sides], t + 1e-6) - 1
        if i < 0:
            return 0.0
        return 1.0 if self.kill_sides[i][1] == "atk" else -1.0

    def trade_window(self, t: float, window_ms: float = 2000.0) -> float:
        """1 if the last two kills <= t are opposite sides within window_ms."""
        i = bisect_right([kt for kt, _ in self.kill_sides], t + 1e-6) - 1
        if i < 1:
            return 0.0
        t1, s1 = self.kill_sides[i]
        t0, s0 = self.kill_sides[i - 1]
        if s0 == s1:
            return 0.0
        return 1.0 if (t1 - t0) <= window_ms + 1e-6 else 0.0

    def first_contact_ms(self, t: float) -> float:
        if self.first_contact is None or self.first_contact > t + 1e-6:
            return -1.0
        return t - self.first_contact

    def plant_at(self, t: float) -> tuple[bool, float, tuple[float, float] | None]:
        last_plant_t = None
        last_xy = None
        for pt, xy in self.plants:
            if pt <= t + 1e-6:
                last_plant_t = pt
                last_xy = xy
            else:
                break
        if last_plant_t is None:
            return False, -1.0, None
        for ct, _ in self.clears:
            if last_plant_t < ct <= t + 1e-6:
                return False, -1.0, None
        return True, t - last_plant_t, last_xy

    @staticmethod
    def _count(times: list[float], t: float, window_ms: float) -> int:
        if not times:
            return 0
        hi = bisect_right(times, t + 1e-6)
        lo = bisect_right(times, t - window_ms)
        return max(0, hi - lo)

    @staticmethod
    def _ms_since(times: list[float], t: float) -> float:
        if not times:
            return -1.0
        i = bisect_right(times, t + 1e-6) - 1
        if i < 0:
            return -1.0
        return t - times[i]
