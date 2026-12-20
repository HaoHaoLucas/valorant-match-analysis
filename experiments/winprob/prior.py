"""A single pre-round logit from previously completed calendar days only."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.lightgbm.history import VCL_WEIGHT, causal_history_features
from src.lightgbm.protocol import KEYS, file_digest

from .data import load, read, write
from .replay import checked_inputs, map_record
from .vlr import load_supplement

MAPS = (
    "abyss",
    "ascent",
    "bind",
    "breeze",
    "fracture",
    "haven",
    "lotus",
    "pearl",
    "split",
    "summit",
    "sunset",
)
C = 0.1


def previous(records, day):
    """Exclude all same-day scores, including other maps and all VLR late identity links."""
    history, form = [], defaultdict(lambda: np.zeros(3))
    for row in records:
        if row["result"]["start_date"] >= day or row.get("known_after", "") >= day:
            continue
        rec = map_record(row)
        known = row.get("player_known_after", {})

        def roster(ids):
            return ids if len(ids) == 5 and all(known.get(pid, "") < day for pid in ids) else ()

        history.append(replace(rec, roster_a=roster(rec.roster_a), roster_b=roster(rec.roster_b)))
        for pid, values in row["players"].items():
            if known.get(pid, "") < day:
                form[pid] += np.asarray(values) * (VCL_WEIGHT if rec.tier == "VCL" else 1.0)
    return history, form


def day_features(past, targets, day):
    """Only map, date, teams and locked player IDs are exposed for target maps."""
    history, form = previous(past, day)
    # All target maps use a common probe day and have no scored rounds. Their
    # dummy winner is required by the existing retrospective history interface
    # and is never read before the entire day's features have been emitted.
    probes = [replace(t, start_date=day, winner=t.team_a, side_rounds=()) for t in targets]
    ratings = causal_history_features([*history, *probes])

    def player_form(roster):
        scores = []
        for pid in roster:
            kills, deaths, rounds = form[pid]
            scores.append((kills - deaths) / (rounds + 60))
        return float(np.mean(scores)) if scores else 0.0

    out = {}
    for target in probes:
        features = ratings[target.map_id]
        fa, fb = player_form(target.roster_a), player_form(target.roster_b)
        for side in ("A", "B"):
            atk, dfn = (
                (features.team_a, features.team_b) if side == "A" else (features.team_b, features.team_a)
            )
            out[(target.map_id, side)] = np.asarray(
                [
                    (atk.elo - dfn.elo) / 200.0,
                    (atk.map_attack_rate - 0.5) * 4,
                    (dfn.map_defense_rate - 0.5) * 4,
                    (np.log1p(atk.effective_rounds) - np.log1p(dfn.effective_rounds)) / 5,
                    atk.roster_continuity - dfn.roster_continuity,
                    atk.roster_missing - dfn.roster_missing,
                    5 * (fa - fb if side == "A" else fb - fa),
                    *(float(target.map_name == name) for name in MAPS),
                ]
            )
    return out


def coefficients(x, y, weight):
    if len(np.unique(y)) < 2:
        return np.zeros(x.shape[1]), 0.0
    model = LogisticRegression(C=C, max_iter=500, tol=1e-7).fit(x, y, sample_weight=weight)
    return model.coef_[0], float(model.intercept_[0])


def rolling(rounds, maps, supplement=()):
    """Calculate x and fit a separate prior model strictly before each match day."""
    by_map = {item["result"]["map_id"]: map_record(item) for item in maps}
    if len(by_map) != len(maps) or set(rounds.map_id) != set(by_map):
        raise ValueError("prior data missing maps or containing unregistered results")
    records = [*maps, *supplement]
    dates = pd.to_datetime(rounds.start_date).dt.strftime("%Y-%m-%d").to_numpy()
    w = np.where(rounds.tier.eq("VCL"), VCL_WEIGHT, 1.0)
    y = rounds.y.to_numpy(float)
    # Coefficients are fixed at the boundary of each validation fold. Raw history
    # may update between match days, subject to the strict availability filter.
    folds = (
        rounds.validation_fold.fillna(0).to_numpy(int)
        if "validation_fold" in rounds
        else np.zeros(len(rounds), int)
    )
    if any(len(np.unique(folds[dates == day])) != 1 for day in set(dates)):
        raise ValueError("a prior fold splits a calendar day")
    x = np.full((len(rounds), 7 + len(MAPS)), np.nan)
    prior = np.full(len(x), np.nan)
    trace = []
    for day in sorted(set(dates)):
        today = np.flatnonzero(dates == day)
        fold = int(folds[today[0]])
        before = dates < day
        if fold:
            before &= folds < fold
        earlier = np.flatnonzero(before)
        targets = [by_map[key] for key in rounds.map_id.iloc[today].unique()]
        if any(item.start_date != day for item in targets):
            raise ValueError("history date differs from the split manifest")
        current = day_features(records, targets, day)
        x[today] = np.stack(
            [current[key] for key in zip(rounds.map_id.iloc[today], rounds.attacker.iloc[today])]
        )
        coef, intercept = coefficients(x[earlier], y[earlier], w[earlier])
        prior[today] = x[today] @ coef + intercept
        trace.append(
            {
                "day": day,
                "fold": fold,
                "fit_rounds": len(earlier),
                "last_fit": max(dates[earlier]) if len(earlier) else None,
            }
        )
    coef, intercept = coefficients(x, y, w)
    return prior, x, {"coef": coef.tolist(), "intercept": intercept, "C": C, "days": trace}


def freeze_prior(run, *, database=None, crosswalk=None):
    checked_inputs(run)
    frame = load(run)
    rounds = frame.drop_duplicates(KEYS[:2]).reset_index(drop=True)
    maps = read(run / "rib" / "history.json")
    kind = "vlr" if database else "rib"
    history, audit = [], {}
    if database:
        history, audit = load_supplement(database, crosswalk, maps, str(rounds.start_date.max().date()))
    prior, x, fitted = rolling(rounds, maps, history)
    directory = run / "prior"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{kind}.npy"
    by_round = frame.groupby(KEYS[:2], sort=False).ngroup().to_numpy()
    expanded = prior[by_round]
    if not np.isfinite(expanded).all() or len(prior) != by_round.max() + 1:
        raise ValueError("invalid prior grid")
    np.save(path, expanded, allow_pickle=False)
    ledger = rounds[["map_id", "series_id", "round_num", "attacker", "start_date"]].copy()
    ledger["prior_logit"] = prior
    first, extra = {}, {}
    by_map = {}
    for item in [*maps, *history]:
        r = item["result"]
        day = max(r["start_date"], item.get("known_after", ""))
        teams = (r["team_a"], r["team_b"])
        by_map[r["map_id"]] = teams
        for team in teams:
            first[team] = min(day, first.get(team, day))
            if r.get("source") == "VLR":
                extra[team] = min(day, extra.get(team, day))

    def known(row, earliest):
        day = row.start_date.date().isoformat()
        return sum(earliest.get(team, "9999-12-31") < day for team in by_map[row.map_id])

    ledger["prior_teams"] = [known(r, first) for r in rounds.itertuples()]
    ledger["supplement_teams"] = [known(r, extra) for r in rounds.itertuples()]
    ledger["new_team"] = ledger.prior_teams < 2
    ledger["no_history"] = ledger.prior_teams == 0
    ledger.to_parquet(path.with_suffix(".parquet"), index=False)
    summary = {
        "source": kind,
        "rounds": len(rounds),
        "no_history": int(ledger.no_history.sum()),
        "coefficient_policy": "earlier-fold-only",
        "history_policy": "before-match-day",
        "both_teams_known": int(ledger.prior_teams.eq(2).sum()),
        "supplement_coverage": ledger.supplement_teams.value_counts().to_dict(),
        "input": file_digest(run / "rib" / "inputs.json"),
        "sha256": file_digest(path),
        "rounds_sha256": file_digest(path.with_suffix(".parquet")),
        "fit": fitted,
        "supplement": audit,
    }
    if kind == "vlr":
        reference = np.load(directory / "rib.npy", allow_pickle=False)
        if reference.shape != expanded.shape:
            raise ValueError("RIB and VLR prior grids are not aligned")
        summary["changed_rounds"] = int((abs(prior - reference[~frame.duplicated(KEYS[:2])]) > 1e-9).sum())
        summary["mean_absolute_change"] = float(np.mean(abs(expit(reference) - expit(expanded))))
    write(path.with_suffix(".json"), summary)
    print(f"{kind}: {len(rounds)} rounds, {len(fitted['days'])} days, {audit}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--crosswalk", type=Path)
    args = parser.parse_args()
    if bool(args.database) != bool(args.crosswalk):
        parser.error("specify both database and crosswalk or neither")
    freeze_prior(**vars(args))
