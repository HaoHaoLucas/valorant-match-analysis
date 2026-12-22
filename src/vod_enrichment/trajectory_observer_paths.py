"""Apply independent observer hypotheses to a single frozen V2 timeline."""

NATIVE_PATHS = frozenset(
    {
        "team-paths",
        "symbol-excursions",
        "short-excursions",
        "opening-paths",
        "prior-paths",
        "last-slot-portraits",
        "mirror-slots",
        "badge-paths",
        "transient-marks",
        "transient-opening",
    }
)
OBSERVER_RECOVERY = NATIVE_PATHS | {"template-marks", "weak-tracks", "decoy-votes"}
OBSERVER_CONTINUITY = OBSERVER_RECOVERY | {"continuity"}
PRESETS = {
    "observer-recovery": OBSERVER_RECOVERY,
    "observer-continuity": OBSERVER_CONTINUITY,
    "observer-anchor-recovery": OBSERVER_CONTINUITY | {
        "sustained", "reacquisition", "overlap-recovery", "overlap-chain", "hidden-teammate", "anchor-recovery"
    },
    "observer-hidden-teammate": OBSERVER_CONTINUITY | {
        "sustained", "reacquisition", "overlap-recovery", "overlap-chain", "hidden-teammate"
    },
    "observer-overlap-chain": OBSERVER_CONTINUITY | {
        "sustained", "reacquisition", "overlap-recovery", "overlap-chain"
    },
    "observer-overlap-recovery": OBSERVER_CONTINUITY | {
        "sustained", "reacquisition", "overlap-recovery"
    },
    "observer-reacquisition": OBSERVER_CONTINUITY | {"sustained", "reacquisition"},
    "observer-sustained": OBSERVER_CONTINUITY | {"sustained"},
}
PORTRAIT_STAGES = ("yoru-tracks", "candidate-paths", "companion-gaps")
PRESETS["observer-portrait-recovery"] = PRESETS["observer-anchor-recovery"].union(PORTRAIT_STAGES)
RELINK_STAGES = ("static-recovery", "disputed-chain", "crowd-relink", "long-bridge")
PRESETS["observer-relink"] = PRESETS["observer-portrait-recovery"].union(RELINK_STAGES)
OPENING_STAGES = ("opening-group", "opening-reconnect", "opening-approach")
PRESETS["observer-opening"] = PRESETS["observer-relink"].union(OPENING_STAGES)
CROWD_STAGES = ("track-mirror", "track-mixed", "track-bracket", "track-departure")
PRESETS["observer-crowds"] = PRESETS["observer-opening"].union(CROWD_STAGES)
REACQUIRE_STAGES = ("track-overlap", "track-outage", "track-spawn", "track-return")
PRESETS["observer-reacquire"] = PRESETS["observer-crowds"].union(REACQUIRE_STAGES)
BOUNDARY_STAGES = ("track-shift", "track-group", "track-cover")
PRESETS["observer-boundaries"] = PRESETS["observer-reacquire"].union(BOUNDARY_STAGES)
BASELINE_REQUIRED = frozenset(
    {"static-marks", "template-marks", "decoy-votes", "continuity"}
)
EXPERIMENTS = (
    NATIVE_PATHS
    | BASELINE_REQUIRED
    | frozenset(PORTRAIT_STAGES)
    | frozenset(RELINK_STAGES)
    | frozenset(OPENING_STAGES)
    | frozenset(CROWD_STAGES)
    | frozenset(REACQUIRE_STAGES)
    | frozenset(BOUNDARY_STAGES)
    | {"overlap", "regions", "temporal", "weak-tracks", "sustained", "reacquisition", "overlap-recovery", "overlap-chain", "hidden-teammate", "anchor-recovery"}
)


def expand_experiments(experiments, scope):
    """A named, reproducible replay preset. Its full switch list goes in the receipt."""
    selected = frozenset(experiments)
    presets = selected.intersection(PRESETS)
    if presets and len(selected) != 1:
        raise ValueError(
            "Use a single observer preset alone or specify individual experiments"
        )
    if selected.intersection(BOUNDARY_STAGES) and not set(REACQUIRE_STAGES) <= selected:
        raise ValueError("Boundary checks require all reacquisition stages")
    if selected.intersection(REACQUIRE_STAGES) and not set(CROWD_STAGES) <= selected:
        raise ValueError("Reacquisition checks require all crowd stages")
    if selected.intersection(CROWD_STAGES) and not set(OPENING_STAGES) <= selected:
        raise ValueError("Crowd recovery requires all opening stages")
    if selected.intersection(OPENING_STAGES) and not set(RELINK_STAGES) <= selected:
        raise ValueError("Opening recovery requires all relinking stages")
    if selected.intersection(RELINK_STAGES) and not set(PORTRAIT_STAGES) <= selected:
        raise ValueError("Relinking requires all portrait stages")
    if selected.intersection(PORTRAIT_STAGES) and "anchor-recovery" not in selected:
        raise ValueError("Portrait recovery requires anchor-recovery")
    if "anchor-recovery" in selected and "hidden-teammate" not in selected:
        raise ValueError("Anchor recovery requires hidden-teammate")
    if "hidden-teammate" in selected and "overlap-chain" not in selected:
        raise ValueError("Hidden teammate recovery requires overlap-chain")
    if "overlap-chain" in selected and "overlap-recovery" not in selected:
        raise ValueError("Overlap chain requires overlap-recovery")
    if "overlap-recovery" in selected and "reacquisition" not in selected:
        raise ValueError("Overlap recovery requires reacquisition")
    if "reacquisition" in selected and "sustained" not in selected:
        raise ValueError("Reacquisition requires sustained recovery")
    if "sustained" in selected and "continuity" not in selected:
        raise ValueError("Sustained recovery requires continuity")
    if (presets or "continuity" in selected) and scope is not None:
        raise ValueError("Observer recovery requires the full observer minimap")
    return PRESETS[next(iter(presets))] if presets else selected


def propose_paths(raw, routes, *, surface, experiments, source=None):
    """Callers supply native detections and finalized life/relocation evidence."""
    from .trajectory_badge_paths import propose_badge_paths
    from .trajectory_opening_paths import propose_openings
    from .trajectory_prior_paths import propose_prior_paths
    from .trajectory_short_excursions import propose_short_excursions
    from .trajectory_symbol_excursions import propose_excursions
    from .trajectory_team_paths import observer_timeline, propose_team_paths

    selected = NATIVE_PATHS.intersection(experiments)
    if not selected and "continuity" not in experiments:
        return {}
    timeline = None
    if (
        surface is not None
        and raw.get("minimap_team_uid") is None
        and routes.get("minimap_team_uid") is None
    ):
        timeline = observer_timeline(raw, routes)
    reports = {}
    if "continuity" in experiments:
        from .trajectory_moving_priors import propose_moving_priors

        reports["moving-priors"] = propose_moving_priors(
            raw, routes, surface=surface, _timeline=timeline
        )
    for key, provider in (
        ("team-paths", propose_team_paths),
        ("symbol-excursions", propose_excursions),
        ("short-excursions", propose_short_excursions),
        ("opening-paths", propose_openings),
        ("prior-paths", propose_prior_paths),
        ("badge-paths", propose_badge_paths),
    ):
        if key in selected:
            options = (
                {"carrier_overlap": True}
                if key == "team-paths" and "continuity" in experiments
                else {}
            )
            result = provider(
                raw, routes, surface=surface, _timeline=timeline, **options
            )
            if key == "prior-paths":
                reports.update(result)
            else:
                reports[key] = result
    if selected.intersection(
        {"last-slot-portraits", "mirror-slots", "transient-marks", "transient-opening"}
    ):
        from .trajectory_last_slot_portraits import propose_last_slot_paths
        from .trajectory_mirror_slots import propose_mirror_slots
        from .trajectory_transient_marks import (
            propose_transient_marks,
            propose_transient_opening,
        )

        for key, provider in (
            ("last-slot-portraits", propose_last_slot_paths),
            ("mirror-slots", propose_mirror_slots),
            ("transient-marks", propose_transient_marks),
            ("transient-opening", propose_transient_opening),
        ):
            if key in selected:
                reports[key] = provider(
                    raw,
                    routes,
                    surface=surface,
                    source=source,
                    media=source.get("media_path") if source else None,
                    _timeline=timeline,
                )
    if "continuity" in experiments and timeline and source:
        from .trajectory_background_squads import propose_background_squads
        from .trajectory_covered_paths import propose_covered_paths
        from .trajectory_partial_opening import propose_partial_opening
        from .trajectory_occlusion_review import BACKGROUND, COVERED, PARTIAL

        common = dict(source=source, surface=surface, _timeline=timeline)
        if not reports.get("opening-paths", {}).get("proposals"):
            reports[PARTIAL] = propose_partial_opening(raw, routes, **common)
        media = source.get("media_path")
        reports[COVERED] = propose_covered_paths(raw, routes, media=media, **common)
        reports[BACKGROUND] = propose_background_squads(
            raw, routes, media=media, **common
        )
    return reports
