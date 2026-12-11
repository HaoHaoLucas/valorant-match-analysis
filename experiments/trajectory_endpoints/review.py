"""Build a local review queue grouped by original support, never by individual score alone."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

from experiments.trajectory_endpoints.study import ARMS, alarms


def read(path):
    with gzip.open(path) as fp:
        return list(map(json.loads, fp))


def reason(row):
    if row["identity"]["residual"] <= 10:
        return "retained_reselection"
    if any(e["near"] == 0 for e in row["ends"]):
        return "no_nearby_center"
    if any(e["missing"] for e in row["ends"]):
        return "contested"
    return "retained_unchanged"


def build(controls, validation, out):
    rows = read(controls / "paired.jsonl.gz")
    all_rows = read(controls / "all.jsonl.gz")
    bad = [r for r in rows if r["baseline"]["residual"] > 10]
    groups = defaultdict(list)
    for row in all_rows:
        if row["baseline"]["residual"] > 10:
            groups[row["group"]].append(row)
    paired = defaultdict(list)
    for row in bad:
        paired[row["group"]].append(row)
    entries = []
    for group, seq in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        first = seq[0]
        cohort = paired.get(group, [])
        ends = cohort[0]["ends"] if cohort else []
        entries.append(
            dict(
                key=first["key"],
                name=first["name"],
                pid=first["pid"],
                support=" | ".join(json.loads(group)[2]),
                span_ms=round(ends[-1]["video_ms"] - ends[0]["video_ms"], 3)
                if ends
                else None,
                first_pts=min(r["pts"] for r in seq),
                last_pts=max(r["pts"] for r in seq),
                severe=len(seq),
                paired=len(cohort),
                diagnosis=",".join(sorted(set(map(reason, cohort))))
                if cohort
                else ",".join(first["exclude"]),
                **{
                    k: sum(r[k]["residual"] > 10 for r in cohort) if cohort else None
                    for k in ARMS
                },
            )
        )
    swaps = {(e["did"], r["pid"]): e for r in bad for e in r["ends"] if e["switched"]}
    eligible = [
        r for r in all_rows if len(r["probes"]) == len(json.loads(r["group"])[2])
    ]

    def bilateral(rows):
        return sum(
            any(
                p["forward"] != "unknown" and p["backward"] != "unknown"
                for p in r["probes"]
            )
            for r in rows
        )

    external = [
        r["case"]
        for path in sorted(validation.glob("*.jsonl.gz"))
        for r in read(path)
        if r.get("case", {}).get("status") == "paired"
    ]
    top = entries[0]["key"]
    rest = [r for r in rows if r["key"] != top]
    report = dict(
        groups=len(entries),
        paired_groups=len(paired),
        causes=Counter(map(reason, bad)),
        changed_endpoints=len(swaps),
        isolated=sum(e["isolated"] for e in swaps.values()),
        original_first=sum(e["original"]["first"] for e in swaps.values()),
        replacement_first=sum(e["alternative"]["first"] for e in swaps.values()),
        replacement_strong=sum(e["alternative"]["strong"] for e in swaps.values()),
        eligible=len(eligible),
        eligible_severe=sum(r["baseline"]["residual"] > 10 for r in eligible),
        alarms=alarms(eligible),
        bilateral_coverage=bilateral(eligible),
        bilateral_severe_coverage=bilateral(
            [r for r in eligible if r["baseline"]["residual"] > 10]
        ),
        absent_round=top,
        remaining=len(rest),
        remaining_severe={k: sum(r[k]["residual"] > 10 for r in rest) for k in ARMS},
        outside_1s=sum(r["age"] > 1000 for r in rows),
        accurate_outside_1s=sum(
            r["age"] > 1000 and r["baseline"]["error"] <= 3 for r in rows
        ),
        external_paired_severe=len(external),
        external_severe={k: sum(r[k]["residual"] > 10 for r in external) for k in ARMS},
    )
    out.mkdir(parents=True, exist_ok=False)
    with (out / "groups.csv").open("x", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    (out / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controls", "validation", "out"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
