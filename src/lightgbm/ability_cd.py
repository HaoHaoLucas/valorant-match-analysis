from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from typing import Any

# Signature recharge abilities. Ults and one-shots are left out of the CD table
# used for features; recast gaps are still collected for every non-skip ability.
SMOKE_ABILITIES = frozenset(
    {
        "dark-cover",
        "sky-smoke",
        "stars",
        "nebula",
        "ruse",
        "cove",
        "poison-cloud",
        "toxic-screen",
        "cloudburst",
        "high-tide",
        "cyber-cage",
    }
)
FLASH_ABILITIES = frozenset(
    {
        "curveball",
        "flash-drive",
        "flashpoint",
        "guiding-light",
        "blindside",
        "fakeout",
        "paranoia",
        "relay-bolt",
        "saturate",
        "leer",
        "dizzy",
        "flash",
        "undercut",
    }
)
RECON_ABILITIES = frozenset(
    {
        "recon-bolt",
        "owl-drone",
        "haunt",
        "seize",
        "zero-point",
        "trailblazer",
        "seekers",
        "stealth-drone",
        "spycam",
        "turret",
        "alarmbot",
        "sonic-sensor",
        "trademark",
        "interceptor",
    }
)
SKIP_ABILITIES = frozenset({"nebula-dissipate"})

CD_GAP_MIN_MS = 8_000
CD_GAP_MAX_MS = 100_000
KINDS = ("smoke", "flash", "recon")
MAX_CHARGE_CAP = 5
START_CHARGES = 1
ABILITY_TABLE_VERSION = "vct2026-static-1"

# Versioned static kit. Remaining charges at t come from playerStates, not this table.
# cd_ms is only used to estimate time-to-ready when charges are below max.
ABILITY_TABLE: dict[str, dict[str, float | None]] = {
    "dark-cover": {"kind": "smoke", "cd_ms": 30_000, "max_charges": 2},
    "sky-smoke": {"kind": "smoke", "cd_ms": 20_000, "max_charges": 3},
    "ruse": {"kind": "smoke", "cd_ms": 40_000, "max_charges": 2},
    "cloudburst": {"kind": "smoke", "cd_ms": 20_000, "max_charges": 2},
    "stars": {"kind": "smoke", "cd_ms": 25_000, "max_charges": 1},
    "nebula": {"kind": "smoke", "cd_ms": 25_000, "max_charges": 1},
    "cove": {"kind": "smoke", "cd_ms": 40_000, "max_charges": 1},
    "poison-cloud": {"kind": "smoke", "cd_ms": None, "max_charges": 1},
    "toxic-screen": {"kind": "smoke", "cd_ms": None, "max_charges": 1},
    "high-tide": {"kind": "smoke", "cd_ms": 40_000, "max_charges": 1},
    "cyber-cage": {"kind": "smoke", "cd_ms": 30_000, "max_charges": 2},
    "curveball": {"kind": "flash", "cd_ms": 18_000, "max_charges": 2},
    "flash-drive": {"kind": "flash", "cd_ms": 40_000, "max_charges": 2},
    "flashpoint": {"kind": "flash", "cd_ms": 40_000, "max_charges": 2},
    "guiding-light": {"kind": "flash", "cd_ms": 40_000, "max_charges": 2},
    "blindside": {"kind": "flash", "cd_ms": 40_000, "max_charges": 2},
    "fakeout": {"kind": "flash", "cd_ms": 40_000, "max_charges": 2},
    "paranoia": {"kind": "flash", "cd_ms": 30_000, "max_charges": 1},
    "relay-bolt": {"kind": "flash", "cd_ms": 40_000, "max_charges": 1},
    "saturate": {"kind": "flash", "cd_ms": 40_000, "max_charges": 1},
    "leer": {"kind": "flash", "cd_ms": 40_000, "max_charges": 1},
    "dizzy": {"kind": "flash", "cd_ms": 40_000, "max_charges": 1},
    "flash": {"kind": "flash", "cd_ms": 40_000, "max_charges": 1},
    "undercut": {"kind": "flash", "cd_ms": 40_000, "max_charges": 1},
    "recon-bolt": {"kind": "recon", "cd_ms": 40_000, "max_charges": 1},
    "owl-drone": {"kind": "recon", "cd_ms": 40_000, "max_charges": 1},
    "haunt": {"kind": "recon", "cd_ms": 40_000, "max_charges": 1},
    "seize": {"kind": "recon", "cd_ms": 40_000, "max_charges": 1},
    "zero-point": {"kind": "recon", "cd_ms": 40_000, "max_charges": 1},
    "trailblazer": {"kind": "recon", "cd_ms": 40_000, "max_charges": 1},
    "seekers": {"kind": "recon", "cd_ms": None, "max_charges": 1},
    "stealth-drone": {"kind": "recon", "cd_ms": 40_000, "max_charges": 1},
    "spycam": {"kind": "recon", "cd_ms": None, "max_charges": 1},
    "turret": {"kind": "recon", "cd_ms": None, "max_charges": 1},
    "alarmbot": {"kind": "recon", "cd_ms": None, "max_charges": 1},
    "sonic-sensor": {"kind": "recon", "cd_ms": None, "max_charges": 1},
    "trademark": {"kind": "recon", "cd_ms": None, "max_charges": 1},
    "interceptor": {"kind": "recon", "cd_ms": 45_000, "max_charges": 1},
}


def ability_kind(name: str) -> str | None:
    info = ABILITY_TABLE.get(name)
    if info:
        kind = info.get("kind")
        return str(kind) if kind else None
    if name in SMOKE_ABILITIES:
        return "smoke"
    if name in FLASH_ABILITIES:
        return "flash"
    if name in RECON_ABILITIES:
        return "recon"
    return None


def static_ability_info(name: str) -> dict[str, float | None]:
    return ABILITY_TABLE.get(name) or {}


def cd_feature_names() -> list[str]:
    names: list[str] = []
    for prefix in ("atk", "def"):
        for kind in KINDS:
            names.extend(
                [
                    f"{prefix}_{kind}_charges",
                    f"{prefix}_{kind}_cd_rem",
                    f"{prefix}_{kind}_cd_rem_mean",
                    f"{prefix}_{kind}_cd_ready_n",
                    f"{prefix}_{kind}_ms_since_cast",
                ]
            )
    return names


def empty_cd_features() -> dict[str, float]:
    out: dict[str, float] = {}
    for name in cd_feature_names():
        out[name] = -1.0 if name.endswith("ms_since_cast") else 0.0
    return out


def charges_from_state(state: dict[str, Any], kind: str) -> tuple[int, bool]:
    """Sum remaining charges of this kind. known=False if abilities were never recorded."""
    if not state.get("abilities_known") and not state.get("abilities"):
        return 0, False
    total = 0
    found = False
    for item in state.get("abilities") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("id") or "")
        if ability_kind(name) != kind:
            continue
        found = True
        try:
            total += max(0, int(item.get("charges") or 0))
        except (TypeError, ValueError):
            continue
    return total, True if found or state.get("abilities_known") else False


def _agent_of(replay: dict[str, Any], pid: str) -> str:
    agents = replay.get("agents") or {}
    val = agents.get(pid)
    if val is None and pid.isdigit():
        val = agents.get(int(pid))
    return str(val or "").lower()


def observed_kit(rounds: list[dict[str, Any]]) -> dict[str, set[str]]:
    kit: dict[str, set[str]] = defaultdict(set)
    for rnd in rounds:
        for event in rnd.get("events") or []:
            if event.get("type") != "ability":
                continue
            name = str(event.get("ability") or "")
            if not name or name in SKIP_ABILITIES or ability_kind(name) is None:
                continue
            pid = str(event.get("actorId") or "")
            if pid:
                kit[pid].add(name)
    return dict(kit)


def _cast_times_by_player_ability(rnd: dict[str, Any]) -> dict[tuple[str, str], list[float]]:
    by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    for event in rnd.get("events") or []:
        if event.get("type") != "ability" or "t" not in event:
            continue
        name = str(event.get("ability") or "")
        if not name or name in SKIP_ABILITIES:
            continue
        pid = str(event.get("actorId") or "")
        by_key[(pid, name)].append(float(event["t"]))
    for times in by_key.values():
        times.sort()
    return by_key


def _in_cd_window(gap: float) -> bool:
    return CD_GAP_MIN_MS <= gap <= CD_GAP_MAX_MS


def _median(vals: list[float]) -> float | None:
    if not vals:
        return None
    vals = sorted(vals)
    return float(vals[len(vals) // 2])


def _state_max_charges(rounds: list[dict[str, Any]], replay: dict[str, Any]) -> dict[tuple[str, str], int]:
    out: dict[tuple[str, str], int] = defaultdict(int)
    for rnd in rounds:
        states = rnd.get("playerStates") or {}
        for pid, rows in states.items():
            agent = _agent_of(replay, str(pid))
            if not agent or not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                for item in row.get("abilities") or []:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("id") or "")
                    if not name:
                        continue
                    try:
                        ch = int(item.get("charges"))
                    except (TypeError, ValueError):
                        continue
                    key = (agent, name)
                    if ch > out[key]:
                        out[key] = ch
    return dict(out)


def _burst_max_charges(rounds: list[dict[str, Any]], replay: dict[str, Any]) -> dict[tuple[str, str], int]:
    """Max casts in an 8s window: extra starting charges would show up as a dump."""
    out: dict[tuple[str, str], int] = defaultdict(lambda: 1)
    for rnd in rounds:
        for (pid, name), times in _cast_times_by_player_ability(rnd).items():
            agent = _agent_of(replay, pid)
            if not agent or len(times) < 2:
                continue
            burst = 1
            j = 0
            for i, t0 in enumerate(times):
                while j < len(times) and times[j] <= t0 + 8_000:
                    j += 1
                burst = max(burst, j - i)
            key = (agent, name)
            if burst > out[key]:
                out[key] = burst
    return dict(out)


def _cd_samples(times: list[float], freeze: float, max_c: int) -> list[float]:
    samples: list[float] = []
    if max_c <= 1:
        for a, b in zip(times, times[1:]):
            if _in_cd_window(b - a):
                samples.append(b - a)
        return samples
    round_mins: list[float] = []
    if len(times) >= 2:
        extra = times[1] - freeze
        if _in_cd_window(extra):
            round_mins.append(extra)
    if len(times) >= max_c + 1:
        ret = times[max_c] - times[0]
        if _in_cd_window(ret):
            round_mins.append(ret)
    if round_mins:
        samples.append(min(round_mins))
    return samples


def simulate_charges(
    casts: list[float],
    t: float,
    cd_ms: float | None,
    max_charges: int,
    freeze_ms: float,
) -> tuple[int, float]:
    """Ready charges at t, and ms until the next recovering slot is back.

    Remaining is 0 only when every slot is ready. A spare charge does not
    hide the cooldown of a used slot.
    """
    max_c = max(START_CHARGES, min(MAX_CHARGE_CAP, int(max_charges or START_CHARGES)))
    used = [c for c in casts if c <= t + 1e-6]
    if cd_ms is None or cd_ms != cd_ms or cd_ms <= 0:
        n_ready = max(0, START_CHARGES - len(used))
        return n_ready, (0.0 if n_ready else float("nan"))
    slots = [0.0]
    for i in range(1, max_c):
        slots.append(float(freeze_ms) + i * cd_ms)
    for tc in used:
        ready = [i for i, ready_at in enumerate(slots) if ready_at <= tc + 1e-6]
        if ready:
            idx = min(ready, key=lambda i: slots[i])
        else:
            idx = min(range(max_c), key=lambda i: slots[i])
        slots[idx] = tc + cd_ms
    n_ready = sum(1 for ready_at in slots if ready_at <= t + 1e-6)
    waiting = [ready_at - t for ready_at in slots if ready_at > t + 1e-6]
    return n_ready, min(waiting) if waiting else 0.0


def estimate_match_cooldowns(
    rounds: list[dict[str, Any]], replay: dict[str, Any]
) -> dict[tuple[str, str], dict[str, float]]:
    """Per-map CD and max charges for rechargeable abilities.

    Cooldowns reset each round. Extra charges do not carry in: every round
    starts with 1 filled charge. Max charges and CD are fit on this match
    because both vary by agent and patch.
    """
    keys: set[tuple[str, str]] = set()
    grouped: dict[tuple[str, str], list[tuple[float, list[float]]]] = defaultdict(list)
    for rnd in rounds:
        freeze = float(rnd.get("freezetimeEndT") or 0)
        for (pid, name), times in _cast_times_by_player_ability(rnd).items():
            agent = _agent_of(replay, pid)
            if not agent:
                continue
            key = (agent, name)
            keys.add(key)
            grouped[key].append((freeze, times))

    state_max = _state_max_charges(rounds, replay)
    burst_max = _burst_max_charges(rounds, replay)
    out: dict[tuple[str, str], dict[str, float]] = {}
    for key in keys:
        max_c = min(
            MAX_CHARGE_CAP,
            max(START_CHARGES, state_max.get(key, 1), burst_max.get(key, 1)),
        )
        samples: list[float] = []
        for freeze, times in grouped[key]:
            samples.extend(_cd_samples(times, freeze, max_c))
        cd = _median(samples)
        out[key] = {
            "cd_ms": float(cd) if cd is not None else float("nan"),
            "n_gaps": float(len(samples)),
            "max_charges": float(max_c),
        }
    return out


def cds_to_rows(cds: dict[tuple[str, str], dict[str, float]]) -> list[dict[str, Any]]:
    rows = []
    for (agent, ability), info in sorted(cds.items()):
        rows.append(
            {
                "agent": agent,
                "ability": ability,
                "cd_ms": info.get("cd_ms"),
                "n_gaps": int(info.get("n_gaps") or 0),
                "max_charges": int(info.get("max_charges") or START_CHARGES),
            }
        )
    return rows


class AbilityClock:
    def __init__(
        self,
        events: list[dict[str, Any]],
        replay: dict[str, Any],
        freeze_ms: float,
        cds: dict[tuple[str, str], dict[str, float]] | None = None,
        kit: dict[str, set[str]] | None = None,
    ) -> None:
        self.replay = replay
        self.cds = cds or {}
        self.kit = kit or {}
        self.freeze_ms = float(freeze_ms)
        casts: dict[tuple[str, str], list[float]] = defaultdict(list)
        for event in events:
            if event.get("type") != "ability" or "t" not in event:
                continue
            name = str(event.get("ability") or "")
            if not name or name in SKIP_ABILITIES:
                continue
            pid = str(event.get("actorId") or "")
            casts[(pid, name)].append(float(event["t"]))
        for times in casts.values():
            times.sort()
        self.casts = casts

    def last_cast(self, pid: str, ability: str, t: float) -> float | None:
        times = self.casts.get((pid, ability))
        if not times:
            return None
        i = bisect_right(times, t + 1e-6) - 1
        if i < 0:
            return None
        return times[i]

    def first_cast(self, pid: str, ability: str, t: float) -> float | None:
        times = self.casts.get((pid, ability))
        if not times or times[0] > t + 1e-6:
            return None
        return times[0]

    def start_cast(self, pid: str, ability: str, t: float) -> float | None:
        if ability_kind(ability) == "smoke":
            return self.first_cast(pid, ability, t)
        return self.last_cast(pid, ability, t)

    def charge_state(self, pid: str, ability: str, t: float) -> tuple[int, float]:
        static = static_ability_info(ability)
        cd = static.get("cd_ms")
        max_c = int(static.get("max_charges") or START_CHARGES)
        casts = [c for c in self.casts.get((pid, ability), []) if c <= t + 1e-6]
        return simulate_charges(casts, t, cd, max_c, self.freeze_ms)

    def kit_at(self, pid: str, state: dict[str, Any], t: float) -> set[str]:
        names: set[str] = set()
        for item in state.get("abilities") or []:
            if isinstance(item, dict) and item.get("id"):
                names.add(str(item["id"]))
        for (actor, name), times in self.casts.items():
            if actor != pid:
                continue
            if any(tc <= t + 1e-6 for tc in times):
                names.add(name)
        names.update(self.kit.get(pid) or set())
        return names


def side_cooldown_features(
    pids: list[str],
    states: dict[str, dict[str, Any]],
    clock: AbilityClock,
    t: float,
    prefix: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for kind in KINDS:
        used_rems: list[float] = []
        ready_n = 0
        charges = 0
        first_side: float | None = None
        last_side: float | None = None
        smoke = kind == "smoke"
        for pid in pids:
            st = states.get(pid) or {}
            if not st.get("alive"):
                continue
            state_charges, known = charges_from_state(st, kind)
            if known:
                charges += state_charges
            for ability in clock.kit_at(pid, st, t):
                if ability_kind(ability) != kind:
                    continue
                n_ready, rem = clock.charge_state(pid, ability, t)
                if not known:
                    charges += n_ready
                ready_n += n_ready
                if rem == rem and rem > 0:
                    used_rems.append(rem)
                start = clock.start_cast(pid, ability, t)
                if start is None:
                    continue
                if smoke:
                    if first_side is None or start < first_side:
                        first_side = start
                else:
                    if last_side is None or start > last_side:
                        last_side = start
        if smoke:
            since = (t - first_side) if first_side is not None else -1.0
        else:
            since = (t - last_side) if last_side is not None else -1.0
        out[f"{prefix}_{kind}_charges"] = float(charges)
        out[f"{prefix}_{kind}_cd_rem"] = min(used_rems) if used_rems else 0.0
        out[f"{prefix}_{kind}_cd_rem_mean"] = (
            (sum(used_rems) / len(used_rems)) if used_rems else 0.0
        )
        out[f"{prefix}_{kind}_cd_ready_n"] = float(ready_n)
        out[f"{prefix}_{kind}_ms_since_cast"] = since
    return out
