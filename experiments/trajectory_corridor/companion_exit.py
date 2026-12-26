"""Check whether a visible teammate remains a plausible guide after a brief interruption.

Only compare identities across the interruption. Position estimates stay in
the original shot and use its own detections exclusively.
"""

from dataclasses import dataclass
from math import dist

from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import (
    WindowEvidence,
    protected_player,
)
from src.vod_enrichment.trajectory_v2 import MAX_OBSERVER_PRIOR_MS, MAX_SAMPLE_GAP

from .mirrored_brackets import _observed
from .physical_paths import _SPEED
from .portal_return import _owned
from .recovery_guards import exclusive_guide, relocated_players, replay_overlap
from .surface_companion import _identity_vote


@dataclass(frozen=True)
class ExitEvidence:
    raw: dict
    frames: list
    rows: list
    times: list
    evidence: WindowEvidence
    reserved: dict

    def _indices(self, start, step):
        return range(start, len(self.times) if step > 0 else -1, step)

    def strong(self, i, uid):
        d = _owned(self.rows[i], self.times[i], uid, self.evidence)
        return (
            bool(d)
            and _identity_vote(d, uid) >= 0.5
            and (uid, self.times[i]) not in self.reserved
            and self.rows[i][uid].get("life_state") in ("alive", "unknown")
            and not protected_player(self.rows[i][uid])
            and not any(
                protected_player(p) or p.get("life_state") not in ("alive", "unknown")
                for p in self.raw["frames"][i]["players"]
                if p["player_uid"] == uid
            )
            and exclusive_guide(self.raw, self.rows[i], i, uid, self.evidence)
        )

    def _other_side(self, edge, step):
        cuts = 0
        for i in self._indices(edge + step, step):
            if abs(self.times[i] - self.times[edge]) > 120:
                return
            if valid_minimap_frame(self.frames[i]):
                if i != edge + step:
                    return i
                return
            native = self.raw["frames"][i]
            if valid_minimap_frame(native):
                return
            flags = set()
            for f in (native, self.frames[i]):
                if nonlive_frame(f):
                    return
                flags.add(bool(f.get("cut") or f.get("validity", {}).get("cut")))
            if len(flags) != 1:
                return
            cuts += int(True in flags)
            if cuts > 1:
                return

    def reappearance(self, uid, edge, step):
        """Find a direct return and an identity vote on the same continuous track."""
        start = self._other_side(edge, step)
        if start is None:
            return
        first = last = None
        for i in self._indices(start, step):
            if (
                not valid_minimap_frame(self.frames[i])
                or abs(self.times[i] - self.times[start]) > MAX_OBSERVER_PRIOR_MS
                or last is not None
                and abs(self.times[i] - self.times[last]) > MAX_SAMPLE_GAP
            ):
                return
            p = self.rows[i][uid]
            if _observed(p):
                if first is None:
                    first = i
                    for j in range(start, i, step):
                        prior = self.rows[j][uid]
                        if (
                            prior.get("support_ids") != p["observation_ids"]
                            or prior.get("position") != p["position"]
                        ):
                            return
                last = i
                if self.strong(i, uid):
                    return start, first, i
            elif first is None:
                if (
                    p.get("position_source") != "prior_only"
                    or p.get("method") != "v2_last_or_next_location"
                ):
                    return
            elif p.get("method") != "v2_bracket":
                return

    def _nearby(self, start, step, target):
        found = {}
        for i in self._indices(start, step):
            if (
                not valid_minimap_frame(self.frames[i])
                or abs(self.times[i] - self.times[start]) > 120
            ):
                break
            for uid in self.rows[i]:
                if uid != target and uid not in found and self.strong(i, uid):
                    found[uid] = i
        return found

    def _steady(self, target, edge, start, step):
        before = self._nearby(edge, -step, target)
        after = self._nearby(start, step, target)
        steady = set()
        for uid in before.keys() & after.keys():
            a, b = before[uid], after[uid]
            dt = abs(self.times[a] - self.times[b])
            if (
                dt <= MAX_SAMPLE_GAP
                and dist(self.rows[a][uid]["position"], self.rows[b][uid]["position"])
                <= 1 + _SPEED * dt
            ):
                steady.add(uid)
        return steady

    def supports(self, target, old, new, anchor, edge, start, last, step):
        # Two independent portraits must confirm a stable map in addition
        # to the proposed guide. The old guide cannot corroborate itself.
        steady = self._steady(target, edge, start, step)
        if new not in steady or len(steady - {old, new}) < 2:
            return False
        left, right = sorted((anchor, last))
        actors = {target, new}
        lo, hi = self.times[left], self.times[right]
        if replay_overlap(self.raw, lo, hi) or actors.intersection(
            relocated_players(self.raw, lo, hi)
        ):
            return False
        if any(
            lo <= tick["video_ms"] <= hi and nonlive_frame(tick)
            for tick in self.raw["observations"]
        ):
            return False
        feed = self.raw.get("killfeed_evidence", {})
        if any(
            event["player_uid"] in actors and lo <= event["video_ms"] <= hi
            for key in ("events", "special_banners")
            for event in feed.get(key, ())
        ):
            return False
        # The normal per-shot checks do not see the invalid frames themselves.
        segments = {uid: set() for uid in actors}
        for i in range(left, right + 1):
            native = [
                p for p in self.raw["frames"][i]["players"] if p["player_uid"] in actors
            ]
            if (
                len(native) != len(actors)
                or {p["player_uid"] for p in native} != actors
            ):
                return False
            for p in native:
                uid = p["player_uid"]
                if (uid, self.times[i]) in self.reserved:
                    return False
                for state in (p, self.rows[i][uid]):
                    if (
                        state.get("life_state") not in ("alive", "unknown")
                        or protected_player(state)
                        or state.get("boundary_reason")
                        or state.get("identity_conflict")
                        or state.get("rejected_observation_ids")
                    ):
                        return False
                    segment = state.get("life_segment_id")
                    if segment is not None:
                        segments[uid].add(segment)
        return all(len(values) <= 1 for values in segments.values())
