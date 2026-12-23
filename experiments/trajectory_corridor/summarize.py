"""Aggregate paired score files, rejecting duplicates and inconsistent baselines."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math

import orjson

from .expanded import score


def index(rows):
    result = {}
    for a, b in rows:
        key = a["pid"], a["rib_ms"], a["pts"]
        if key != (b["pid"], b["rib_ms"], b["pts"]) or key in result:
            raise ValueError("Duplicate or mismatched sample")
        result[key] = a, b
    return result


def differences(before, after):
    """Join by original sample. An omitted row is unchanged from the same V2 input."""
    for name in (
        "considered",
        "eligible",
        "scored_rounds",
        "accurate",
        "available",
        "severe",
    ):
        if before["counts"].get(name, 0) != after["counts"].get(name, 0):
            raise ValueError("Different scoring baseline")
    left, right = index(before["changes"]), index(after["changes"])
    for key in sorted(left.keys() | right.keys()):
        original = (left.get(key) or right[key])[0]
        a, x = left.get(key, (original, original))
        b, y = right.get(key, (original, original))
        if a != b:
            raise ValueError("Conflicting sample baseline")
        if x != y:
            yield x, y


def delta(before, after):
    pairs = list(differences(before, after))
    counts, _ = score([x for x, _ in pairs], [y for _, y in pairs])
    result = Counter(changed=len(pairs), changed_rounds=int(bool(pairs)))
    for label in ("accurate", "available", "severe"):
        gain, loss = counts["gained_" + label], counts["lost_" + label]
        if gain - loss != after["counts"].get("new_" + label, 0) - before["counts"].get(
            "new_" + label, 0
        ):
            raise ValueError("Changed rows do not reconcile with totals")
        result["lost_" + label] = loss
        result["gained_" + label] = gain
    for a, b in pairs:
        if a["available"] and b["available"]:
            result["both_available"] += 1
            if not math.isclose(a["err"], b["err"], rel_tol=0.0, abs_tol=1e-8):
                result["farther" if a["err"] < b["err"] else "closer"] += 1
        if a["identity"] == "assigned" and b["identity"] != "assigned":
            result["lost_assignment"] += 1
    return result


def aggregate(records):
    totals = defaultdict(Counter)
    ids = set()
    maps = {}
    grid = None
    policy = None
    matched = None
    for item in records:
        audit = item.get("clock", {})
        current = (
            audit.get("mode", "legacy"),
            audit.get("latency_ms", 0),
            audit.get("countdown_guard", False),
        )
        if policy is None:
            policy = current
        if current != policy:
            raise ValueError("Mixed clock policies")
        pin = item["pin"]
        key = pin["key"]
        if key in ids:
            raise ValueError("Duplicate round " + key)
        ids.add(key)
        mid = key.split("-r")[0]
        if maps.setdefault(mid, pin["replay"]) != pin["replay"]:
            raise ValueError("Mixed references for " + mid)
        if grid is None:
            grid = set(item["scores"])
        if not grid or set(item["scores"]) != grid:
            raise ValueError("Different alignment shifts")
        if matched is None:
            matched = "matched_main" in item
        if matched != ("matched_main" in item):
            raise ValueError("Incomplete matched comparison")
        if matched:
            counts = item["matched_main"]
            if (
                set(counts) != grid
                or "0" not in grid
                or len({c["eligible"] for c in counts.values()}) != 1
            ):
                raise ValueError("Inconsistent matched comparison")
            for shift, sample in counts.items():
                totals[f"{shift}/main/matched"].update(sample)
        for shift, arms in item["scores"].items():
            for scope in ["main", "early"]:
                prefix = f"{shift}/{scope}/"
                for arm in ["previous", "current"]:
                    totals[prefix + arm].update(arms[arm][scope]["counts"])
                    totals[prefix + arm]["rounds"] += 1
                    totals[prefix + arm]["aligned"] += int(bool(pin["sync"]))
                totals[prefix + "delta"].update(
                    delta(arms["previous"][scope], arms["current"][scope])
                )
    if not ids:
        raise ValueError("Empty selection")
    clock = dict(mode=policy[0], latency_ms=policy[1])
    if policy[2]:
        clock["countdown_guard"] = True
    return dict(
        clock=clock,
        rounds=len(ids),
        maps=len(maps),
        series=len({k.split("-")[0] for k in maps}),
        totals=totals,
    )


def load(results):
    for folder in results:
        if not (folder / "summary.json").is_file():
            raise ValueError("Unfinished run " + str(folder))
        files = sorted(folder.glob("*-r*.json"))
        if not files:
            raise ValueError("No round results in " + str(folder))
        for path in files:
            r = orjson.loads(path.read_bytes())
            if r["pin"]["key"] != path.stem:
                raise ValueError("Wrong round name " + path.name)
            yield r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        orjson.dumps(aggregate(load(args.results)), option=orjson.OPT_INDENT_2).decode()
    )
