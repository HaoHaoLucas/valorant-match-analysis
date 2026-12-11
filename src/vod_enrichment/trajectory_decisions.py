"""Ordered V2 repair passes and atomic, opt-in alternatives on frozen output."""
from collections import Counter, defaultdict
import math

from .trajectory_route_appearance import valid


def _allowed(old, new, origin):
    if (old.get("position") is None or old["life_state"] == "dead"
            or old.get("verified_displacement") or old.get("boundary_reason")
            or old.get("identity_conflict") or old.get("break_before")
            or any(old.get(k) != new.get(k) for k in
                   ("player_uid", "life_state", "life_segment_id", "life_source", "break_before"))):
        return False
    if origin == "regions":
        return (old.get("method") == "v2_bracket"
                and old.get("position_source") == "interpolated"
                and new.get("position") is None and new.get("position_source") is None
                and not new.get("observation_ids") and new.get("identity_status") == "unassigned")
    xy = new.get("position")
    return (origin == "overlap" and old.get("method") in ("v2_track_assignment", "v2_bracket")
            and old["life_state"] == "alive"
            and old.get("identity_status") == new.get("identity_status") == "ambiguous"
            and xy is not None and len(xy) == 2 and all(math.isfinite(v) and 0 <= v <= 100 for v in xy))


class Decisions:
    """Keep the V2 order. Alternative windows see the same finalized V2 states."""

    def __init__(self, routes, audit):
        self.routes = routes
        self.audit = audit

    def apply(self, stage, function, *args, **kwargs):
        result = function(*args, **kwargs)
        if self.audit:
            self.audit.snapshot(stage, self.routes)
        return result

    def alternatives(self, providers):
        frames = self.routes["frames"]
        slots = {(frame["video_ms"], p["player_uid"]): (i, j)
                 for i, frame in enumerate(frames) for j, p in enumerate(frame["players"])}
        groups = defaultdict(list)
        claims = Counter()
        reports = {}
        for name, report in providers.items():
            reports[name] = {k: v for k, v in report.items() if k not in ("proposals", "windows")}
            if self.audit:
                self.audit.emit("provider", provider=name, report=reports[name],
                                windows=report.get("windows", []))
            for p in report["proposals"]:
                key = p["video_ms"], p["player_uid"]
                groups[name, p["window_id"]].append((key, p["replacement"]))
                claims[key] += 1
        accepted = {}
        reasons = Counter()
        # Conflicting hypotheses are rejected as whole windows, independent of provider order.
        for (origin, window), updates in groups.items():
            reason = None
            balance = Counter()
            for key, new in updates:
                if key not in slots or claims[key] != 1:
                    reason = "missing_or_conflicting_slot"
                    break
                i, j = slots[key]
                old = frames[i]["players"][j]
                if not valid(frames[i]) or not _allowed(old, new, origin):
                    reason = "protected"
                    break
                for sign, state in ((-1, old), (1, new)):
                    for did in state.get("observation_ids", ()):
                        balance[i, did] += sign
            if reason is None and any(balance.values()):
                reason = "unbalanced_observations"
            if self.audit:
                self.audit.emit("decision", provider=origin, window=window,
                                decision=reason or "accepted", size=len(updates))
            reasons[reason or "accepted"] += 1
            if reason is None:
                accepted.update((slots[k], new) for k, new in updates)
        for (i, j), player in accepted.items():
            frames[i]["players"][j] = dict(player)
        for (i, j), player in accepted.items():
            if player.get("position") is None:
                frames[i]["players"][j]["break_before"] = True
                if i + 1 < len(frames):
                    frames[i + 1]["players"][j]["break_before"] = True
        if self.audit:
            self.audit.snapshot("final_decision", self.routes)
        return dict(providers=reports, window_decisions=dict(reasons), applied_cells=len(accepted))
