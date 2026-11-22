"""Atomic artifacts and append-only, optimistic-concurrency review journal."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .schema import Correction, RoundData
from .locking import artifact_lock, LockTimeout

_DATA_ROOT = (
    Path(os.environ["VLR_DATA_ROOT"]).resolve()
    if os.environ.get("VLR_DATA_ROOT")
    else Path(__file__).resolve().parents[2]
)
ROOT = _DATA_ROOT / "exports" / "vod_enrichment"


class ConflictError(ValueError):
    pass


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as f:
            # One buffered write avoids hundreds of thousands of tiny Windows writes.
            # Keep the same JSON representation and flush/fsync/replace durability.
            f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
            f.flush()
            os.fsync(f.fileno())
        # Windows indexers/virus scanners can briefly hold a reader without delete sharing.
        # Retry replacement, never delete the valid destination to work around access errors.
        for attempt in range(8):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(min(.8, .05 * 2**attempt))
    finally:
        temp.unlink(missing_ok=True)


def round_dir(map_id: str, round_num: int, root: Path = ROOT) -> Path:
    if not re.fullmatch(r"[0-9]+-m[0-9]+", map_id) or round_num < 1:
        raise ValueError("Invalid map or round")
    return root / "maps" / map_id / f"r{round_num:03d}"


@contextmanager
def locked(directory: Path):
    try:
        with artifact_lock(directory):
            yield
    except LockTimeout as exc:
        raise ConflictError(str(exc)) from exc


def journal(directory: Path) -> list[dict]:
    path = directory / "corrections.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if [r["revision"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Broken correction journal sequence")
    return rows


def _visual_overlay(base: dict, overlay: dict) -> dict:
    if overlay.get('map_id') != base['map_id'] or overlay.get('round_num') != base['round_num']:
        raise ValueError('Visual artifact identity mismatch')
    if not overlay.get('version') or not overlay.get('fingerprint'):
        raise ValueError('Visual artifact needs version and fingerprint')
    allowed = {'map_id', 'round_num', 'base_digest', 'version', 'fingerprint', 'utility_instances',
               'ultimate_timeline', 'alignment', 'source', 'coverage', 'id_aliases'}
    if set(overlay) - allowed:
        raise ValueError('Unsupported visual artifact fields')
    result = copy.deepcopy(base)
    for key in ('utility_instances', 'ultimate_timeline', 'alignment'):
        if key in overlay:
            result[key] = copy.deepcopy(overlay[key])
    for key in ('source', 'coverage'):
        result.setdefault(key, {}).update(copy.deepcopy(overlay.get(key, {})))
    aliases = overlay.get('id_aliases', {})
    if not isinstance(aliases, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in aliases.items()):
        raise ValueError('Visual aliases must map old IDs to stable IDs')
    known = {item['id'] for item in result['utility_instances']}
    for old in aliases:
        current, seen = old, set()
        while current in aliases:
            if current in seen:
                raise ValueError('Cyclic visual ID aliases')
            seen.add(current)
            current = aliases[current]
        if current not in known:
            raise ValueError('Visual alias target is absent')
        if old in known and old != current:
            raise ValueError('Visual alias shadows a current record')
    result['generation'] = digest({'base': base['generation'], 'visual': digest(overlay)})
    result['source']['visual_version'] = overlay['version']
    result['coverage'].update(visual_stage='processed', visual_id_aliases=copy.deepcopy(aliases))
    RoundData.model_validate(result)
    return result


def skill_base(base: dict, directory: Path) -> dict:
    """Apply the all-ability alignment sidecar after visual/ownership layers."""
    path = directory / 'skills.json'
    if not path.exists():
        return copy.deepcopy(base)
    overlay = json.loads(path.read_text(encoding='utf-8'))
    if overlay.get('map_id') != base['map_id'] or overlay.get('round_num') != base['round_num']:
        raise ValueError('Skill artifact identity mismatch')
    if overlay.get('base_digest') != digest(base):
        result = copy.deepcopy(base)
        result.setdefault('coverage', {})['skills_stage'] = 'stale'
        result.setdefault('coverage', {})['skills_stale_reason'] = 'Upstream visual or attribution generation changed'
        return result
    if not overlay.get('version') or not overlay.get('fingerprint'):
        raise ValueError('Skill artifact needs version and fingerprint')
    allowed = {'map_id', 'round_num', 'base_digest', 'version', 'fingerprint',
               'ability_observations', 'source', 'coverage'}
    if set(overlay) - allowed:
        raise ValueError('Unsupported skill artifact fields')
    result = copy.deepcopy(base)
    result['ability_observations'] = copy.deepcopy(overlay.get('ability_observations', []))
    result.setdefault('source', {}).update(copy.deepcopy(overlay.get('source', {})))
    result.setdefault('coverage', {}).update(copy.deepcopy(overlay.get('coverage', {})))
    result['source']['skills_version'] = overlay['version']
    result['coverage']['skills_stage'] = 'processed'
    result['generation'] = digest({'base': base['generation'], 'skills': digest(overlay)})
    RoundData.model_validate(result)
    return result


def position_base(base: dict, directory: Path) -> dict:
    """Independent position recovery; applied before the manual journal."""
    from .smoke_artifacts import apply as apply_smokes
    result = copy.deepcopy(base)
    result.setdefault('smoke_position_candidates', [])
    path = directory / 'smoke-positions.json'
    if not path.exists():
        return apply_smokes(result, directory)
    overlay = json.loads(path.read_text(encoding='utf-8'))
    if (overlay.get('map_id'), overlay.get('round_num')) != (base['map_id'], base['round_num']):
        raise ValueError('Position artifact identity mismatch')
    if overlay.get('base_digest') != digest(base):
        result.setdefault('coverage', {})['positions_stage'] = 'stale'
        return apply_smokes(result, directory)
    if not overlay.get('version') or not overlay.get('fingerprint'):
        raise ValueError('Position artifact needs version and fingerprint')
    result['smoke_position_candidates'] = copy.deepcopy(overlay['smoke_position_candidates'])
    result.setdefault('coverage', {})['positions_stage'] = 'processed'
    result['generation'] = digest({'base': base['generation'], 'positions': digest(overlay)})
    RoundData.model_validate(result)
    return apply_smokes(result, directory)


def write_positions(map_id: str, round_num: int, overlay: dict, root: Path = ROOT) -> None:
    directory = round_dir(map_id, round_num, root)
    with locked(directory):
        automatic = json.loads((directory / 'automatic.json').read_text(encoding='utf-8'))
        upstream = attributed_base(visual_base(automatic, directory), directory)
        base = skill_base(upstream, directory)
        if overlay.get('base_digest') != digest(base):
            raise ConflictError('Position inputs changed; rerun recovery')
        from .schema import SmokePositionCandidate
        for row in overlay['smoke_position_candidates']:
            SmokePositionCandidate.model_validate(row)
        if (overlay.get('map_id'), overlay.get('round_num')) != (map_id, round_num):
            raise ValueError('Position artifact identity mismatch')
        if not overlay.get('version') or not overlay.get('fingerprint'):
            raise ValueError('Position artifact needs version and fingerprint')
        proposed = copy.deepcopy(base)
        proposed['smoke_position_candidates'] = copy.deepcopy(overlay['smoke_position_candidates'])
        RoundData.model_validate(proposed)
        materialize(proposed, journal(directory))
        atomic_json(directory / 'position-generations' / f'{digest(overlay)}.json', overlay)
        atomic_json(directory / 'smoke-positions.json', overlay)
        _publish(directory, upstream, journal(directory), root)


def visual_base(base: dict, directory: Path) -> dict:
    """Original scan -> optional visual recovery; never consumes manual corrections."""
    path = directory / 'visual.json'
    if not path.exists():
        return copy.deepcopy(base)
    overlay = json.loads(path.read_text(encoding='utf-8'))
    if overlay.get('base_digest') != digest(base):
        result = copy.deepcopy(base)
        result.setdefault('coverage', {})['visual_stage'] = 'stale'
        return result
    return _visual_overlay(base, overlay)


def _publish(directory: Path, data: dict, corrections: list[dict], root: Path) -> None:
    # A skill sidecar is independent of the visual/ownership writer.  If it is
    # still based on the current upstream generation, include it in the public
    # artifact; otherwise `skill_base` exposes a stale status instead of mixing
    # observations from different inputs.
    published = position_base(skill_base(data, directory), directory)
    published = materialize(published, corrections)
    atomic_json(directory / 'published.json', published)
    from .review_queue import write_index
    write_index(published, len(corrections), root)


def write_visual(map_id: str, round_num: int, overlay: dict, root: Path = ROOT) -> None:
    directory = round_dir(map_id, round_num, root)
    with locked(directory):
        base = json.loads((directory / 'automatic.json').read_text(encoding='utf-8'))
        if overlay.get('base_digest') != digest(base):
            raise ConflictError('Automatic observations changed during visual recovery')
        proposed = _visual_overlay(base, overlay)
        changes = journal(directory)
        corrected = materialize(attributed_base(proposed, directory), changes)
        atomic_json(directory / 'visual-generations' / f'{digest(overlay)}.json', overlay)
        atomic_json(directory / 'visual.json', overlay)
        _publish(directory, attributed_base(proposed, directory), changes, root)


def attributed_base(base: dict, directory: Path) -> dict:
    """Optional independent attribution overlay; manual journal is applied afterwards."""
    result = copy.deepcopy(base)
    path = directory / 'attribution.json'
    if not path.exists():
        return result
    overlay = json.loads(path.read_text(encoding='utf-8'))
    if overlay.get('base_digest') != digest(base):
        result.setdefault('coverage', {})['attribution_stage'] = 'stale'
        return result
    if overlay.get('map_id') != base['map_id'] or overlay.get('round_num') != base['round_num']:
        raise ValueError('Attribution artifact identity mismatch')
    updates = overlay['updates']
    known = {r['id'] for r in result['utility_instances']}
    if set(updates) - known:
        raise ValueError('Attribution references an absent visual record')
    for row in result['utility_instances']:
        if row['id'] in updates:
            patch = updates[row['id']]
            if set(patch) - {'attribution', 'player_id', 'ability_id', 'cast_id'}:
                raise ValueError('Attribution cannot rewrite geometry or activation')
            if not row.get('geometry_frames'):
                raise ValueError('Cast-only cues cannot be visual attributions')
            row.update(copy.deepcopy(patch))
    result['generation'] = digest({'base': base['generation'], 'attribution': digest(overlay)})
    result.setdefault('coverage', {})['attribution_stage'] = 'processed'
    result.setdefault('source', {})['attribution_version'] = overlay['version']
    return result


def write_attribution(map_id: str, round_num: int, overlay: dict, root: Path = ROOT) -> None:
    directory = round_dir(map_id, round_num, root)
    with locked(directory):
        base = visual_base(json.loads((directory/'automatic.json').read_text(encoding='utf-8')), directory)
        if overlay.get('base_digest') != digest(base):
            raise ConflictError('Automatic observations changed during attribution')
        # Validate without changing the current published overlay on failure.
        if overlay.get('map_id') != map_id or overlay.get('round_num') != round_num:
            raise ValueError('Attribution artifact identity mismatch')
        proposed = copy.deepcopy(base)
        records = {r['id']: r for r in proposed['utility_instances']}
        for rid, patch in overlay['updates'].items():
            if rid not in records or not records[rid].get('geometry_frames'):
                raise ValueError('Attribution must reference existing visual geometry')
            if set(patch) - {'attribution', 'player_id', 'ability_id', 'cast_id'}:
                raise ValueError('Attribution cannot rewrite geometry or activation')
            records[rid].update(patch)
        proposed['generation'] = digest({'base': base['generation'], 'attribution': digest(overlay)})
        materialize(proposed, journal(directory))
        atomic_json(directory/'attribution-generations'/f'{digest(overlay)}.json', overlay)
        atomic_json(directory/'attribution.json', overlay)
        changes = journal(directory)
        _publish(directory, attributed_base(base, directory), changes, root)


def write_skills(map_id: str, round_num: int, overlay: dict, root: Path = ROOT) -> None:
    """Publish all-ability observations without rewriting visual corrections."""
    directory = round_dir(map_id, round_num, root)
    with locked(directory):
        automatic = json.loads((directory / 'automatic.json').read_text(encoding='utf-8'))
        base = attributed_base(visual_base(automatic, directory), directory)
        if overlay.get('map_id') != map_id or overlay.get('round_num') != round_num:
            raise ValueError('Skill artifact identity mismatch')
        if overlay.get('base_digest') != digest(base):
            raise ConflictError('Automatic visual or attribution observations changed during skill alignment')
        proposed = skill_base(base, directory) if (directory / 'skills.json').exists() else copy.deepcopy(base)
        # Validate the candidate before replacing the sidecar.
        proposed['ability_observations'] = copy.deepcopy(overlay.get('ability_observations', []))
        proposed['source'].update(copy.deepcopy(overlay.get('source', {})))
        proposed['coverage'].update(copy.deepcopy(overlay.get('coverage', {})))
        proposed['source']['skills_version'] = overlay.get('version')
        proposed['coverage']['skills_stage'] = 'processed'
        proposed['generation'] = digest({'base': base['generation'], 'skills': digest(overlay)})
        RoundData.model_validate(proposed)
        changes = journal(directory)
        atomic_json(directory / 'skill-generations' / f'{digest(overlay)}.json', overlay)
        atomic_json(directory / 'skills.json', overlay)
        # Pass the upstream base to _publish; it applies the sidecar exactly
        # once and avoids hashing a skill-layered object as the sidecar base.
        _publish(directory, base, changes, root)


def write_visual_attribution(map_id: str, round_num: int, visual: dict, attribution: dict,
                             expected_visual: str, expected_attribution: str, root: Path = ROOT) -> None:
    """Publish one coherent visual refinement against its exact input layers.

    The two replacements share a round lock. If interrupted between them, the
    previous attribution is digest-stale and cannot attach to new geometry.
    A resumed caller can finish the publication; manual journals are untouched.
    """
    directory = round_dir(map_id, round_num, root)
    with locked(directory):
        old_visual = json.loads((directory / 'visual.json').read_text(encoding='utf-8'))
        old_attribution = json.loads((directory / 'attribution.json').read_text(encoding='utf-8'))
        if digest(old_visual) != expected_visual or digest(old_attribution) != expected_attribution:
            raise ConflictError('Visual or attribution inputs changed during refinement')
        automatic = json.loads((directory / 'automatic.json').read_text(encoding='utf-8'))
        if visual.get('base_digest') != digest(automatic):
            raise ConflictError('Automatic observations changed during refinement')
        proposed = _visual_overlay(automatic, visual)
        if attribution.get('base_digest') != digest(proposed):
            raise ValueError('Refined attribution must refer to the new visual generation')
        if attribution.get('map_id') != map_id or attribution.get('round_num') != round_num:
            raise ValueError('Attribution artifact identity mismatch')
        if not isinstance(attribution.get('version'), str) or not attribution['version']:
            raise ValueError('Attribution artifact needs a version')
        if not isinstance(attribution.get('updates'), dict):
            raise ValueError('Attribution updates must be an object')
        records = {r['id']: r for r in proposed['utility_instances']}
        for rid, patch in attribution['updates'].items():
            if rid not in records or not records[rid].get('geometry_frames'):
                raise ValueError('Attribution must reference visual geometry')
            if set(patch) - {'attribution', 'player_id', 'ability_id', 'cast_id'}:
                raise ValueError('Attribution cannot rewrite geometry or activation')
            records[rid].update(copy.deepcopy(patch))
        changes = journal(directory)
        # Validate every layer and all preserved manual edits before any replace.
        # Manual upserts must not hide invalid automatic records until an undo.
        RoundData.model_validate(proposed)
        materialize(proposed, changes)
        atomic_json(directory / 'visual-generations' / f'{digest(visual)}.json', visual)
        atomic_json(directory / 'attribution-generations' / f'{digest(attribution)}.json', attribution)
        atomic_json(directory / 'visual.json', visual)
        atomic_json(directory / 'attribution.json', attribution)
        combined = attributed_base(visual_base(automatic, directory), directory)
        _publish(directory, combined, changes, root)


def materialize(base: dict, corrections: list[dict]) -> dict:
    result = copy.deepcopy(base)
    result.setdefault('smoke_position_candidates', [])
    result.setdefault('smoke_positions', [])
    aliases = result.get('coverage', {}).get('visual_id_aliases', {})
    def resolve_id(value):
        while value in aliases:
            value = aliases[value]
        return value
    conflicts = list(result.get('coverage', {}).get('review_conflicts', []))
    alignment_digest = digest(result.get('alignment', []))
    manual_ult_ids = set()
    deleted_ult_ids = set()
    disabled = set()
    for item in reversed(corrections):
        if item["revision"] in disabled:
            continue
        if item["operation"] == "revert":
            disabled.add(item["revert_revision"])
    position_aliases = {}
    from .smoke_artifacts import manual_conflicts
    conflicts.extend(manual_conflicts(base, corrections, disabled))
    position_records = {p['id']: p for p in result['smoke_position_candidates']}
    automatic_positions = copy.deepcopy(position_records)
    for item in corrections:
        if item['revision'] in disabled or item.get('collection') != 'smoke_position_candidates':
            continue
        if item['operation'] == 'upsert':
            position_records[item['record_id']] = item['record']
        elif item['operation'] == 'delete':
            position_records.pop(item['record_id'], None)
    # A manual point saved before a marker->body upgrade must not erase the
    # automatically retained deep-link aliases for that same stable ID.
    for rid, original in automatic_positions.items():
        if rid in position_records:
            record = position_records[rid]
            position_records[rid] = record | {'legacy_ids': sorted(
                set(original.get('legacy_ids', [])) | set(record.get('legacy_ids', [])))}
    for record in position_records.values():
        for old in record.get('legacy_ids', []):
            if old == record['id'] or (old in position_aliases and position_aliases[old] != record['id']):
                raise ValueError('Conflicting position aliases')
            position_aliases[old] = record['id']
    def resolve_position(value):
        visited = set()
        while value in position_aliases:
            if value in visited:
                raise ValueError('Cyclic position aliases')
            visited.add(value)
            value = position_aliases[value]
        return value
    for alias in position_aliases:
        resolve_position(alias)
    alignment_reviews = [item for item in corrections if item['revision'] not in disabled and item['operation'] == 'review_alignment']
    if alignment_reviews:
        reviewed = alignment_reviews[-1]
        reviewed_digest = digest(reviewed['alignment'])
        result.setdefault('coverage', {})['alignment_review'] = {
            'revision': reviewed['revision'], 'alignment': reviewed['alignment'],
            'alignment_version': reviewed_digest, 'evidence': reviewed['evidence'], 'note': reviewed['note'],
            'status': 'applied' if reviewed_digest == alignment_digest else 'pending_reprocess'}
        # Do not relabel existing observations with an unapplied mapping. The
        # pipeline consumes reviewed_alignment() and publishes remapped source PTS.
        if reviewed_digest != alignment_digest:
            conflicts.append({'kind': 'alignment_reprocess', 'revision': reviewed['revision'],
                              'reason': 'Reviewed alignment saved; reprocess observations from native source PTS before using it'})
    for item in corrections:
        if item["revision"] in disabled or item["operation"] in {'revert', 'review_alignment'}:
            continue
        item = copy.deepcopy(item)
        collection = item["collection"]
        if collection == 'smoke_position_candidates':
            item['record_id'] = resolve_position(item['record_id'])
            if item.get('record'):
                item['record']['id'] = item['record_id']
                current = automatic_positions.get(item['record_id'])
                recorded = item.get('position_input_digest')
                changed = (recorded is not None and recorded != digest(current)) or (
                    recorded is None and current is not None and
                    current.get('position_basis') != item['record'].get('position_basis'))
                conflicts = [c for c in conflicts if not (c.get('kind') == 'position_input_changed'
                             and c.get('record_id') == item['record_id'])]
                if changed:
                    conflicts.append({'kind':'position_input_changed','collection':collection,
                        'record_id':item['record_id'],'revision':item['revision'],
                        'reason':'Automatic center evidence changed; manual position/ownership retained for review'})
        if collection == 'utility_instances':
            old_id = item['record_id']
            item['record_id'] = resolve_id(old_id)
            if item.get('record'):
                item['record']['id'] = item['record_id']
                if old_id != item['record_id']:
                    item['record']['legacy_ids'] = sorted(set(item['record'].get('legacy_ids', []) + [old_id]))
            item['attribution_record_ids'] = [resolve_id(rid) for rid in item.get('attribution_record_ids', [])]
        if item.get('record') and result.get('source', {}).get('visual_version'):
            recorded_alignment = item.get('alignment_digest')
            conflicts = [conflict for conflict in conflicts if not (
                conflict.get('kind') == 'alignment_changed' and conflict.get('record_id') == item['record_id']
                and conflict.get('collection') == collection)]
            if recorded_alignment != alignment_digest:
                conflicts.append({'kind': 'alignment_changed', 'record_id': item['record_id'],
                                  'collection': collection, 'revision': item['revision'],
                                  'reason': 'Source alignment changed or predates alignment tracking; manual values retained for review'})
        if item.get('attribution_group_id'):
            for member in result['utility_instances']:
                attr = member.get('attribution') or {}
                if (attr.get('group_id') == item['attribution_group_id']
                        or member['id'] in item.get('attribution_record_ids', [])):
                    for key in ('player_id','ability_id','cast_id','attribution'):
                        member[key] = copy.deepcopy(item['record'][key])
        result[collection] = [r for r in result[collection] if r["id"] != item["record_id"]]
        if collection == "ultimate_timeline":
            manual_ult_ids.discard(item["record_id"])
            if item["operation"] == "delete":
                deleted_ult_ids.add(item["record_id"])
            else:
                deleted_ult_ids.discard(item["record_id"])
        if item["operation"] == "upsert":
            result[collection].append(copy.deepcopy(item["record"]))
            if collection == "ultimate_timeline":
                manual_ult_ids.add(item["record_id"])
    result['smoke_position_candidates'] = [p for p in result['smoke_position_candidates'] if p['id'] not in position_aliases]
    for position in result['smoke_position_candidates']:
        position['legacy_ids'] = sorted(set(position.get('legacy_ids', [])) | {
            alias for alias in position_aliases if resolve_position(alias) == position['id']})
    # Derived references do not copy a candidate into multiple cast observations.
    for observation in result.get('ability_observations', []):
        observation['position_candidate_ids'] = [p['id'] for p in result['smoke_position_candidates']
            if p['quality']['status'] != 'unknown' and p['association']['status'] in {'inferred', 'reviewed'}
            and p['association']['candidate_cast_ids'] == [observation['cast_id']]]
    # A new recognition generation can change automatic IDs and state boundaries.
    # Preserve explicit manual intervals, trimming only overlapping automatic spans.
    manual = [r for r in result["ultimate_timeline"] if r["id"] in manual_ult_ids]
    rows = []
    for row in result["ultimate_timeline"]:
        if row["id"] in manual_ult_ids:
            rows.append(row)
            continue
        spans = [(row["start_ms"], row["end_ms"])]
        for reviewed in manual:
            if reviewed["player_id"] != row["player_id"]:
                continue
            start, end = reviewed["start_ms"], reviewed["end_ms"]
            remaining = []
            for a, b in spans:
                if b <= start or a >= end:
                    remaining.append((a, b))
                else:
                    if a < start:
                        remaining.append((a, start))
                    if b > end:
                        remaining.append((end, b))
            spans = remaining
        for a, b in spans:
            clipped = copy.deepcopy(row)
            clipped.update(start_ms=a, end_ms=b)
            if len(spans) > 1:
                clipped["id"] = f"{row['id'][:115]}-clip-{digest([row['id'], a, b])[:16]}"
            rows.append(clipped)
    result["ultimate_timeline"] = [r for r in rows if r["id"] not in deleted_ult_ids]
    if conflicts:
        result.setdefault('coverage', {})['review_conflicts'] = list({digest(c): c for c in conflicts}.values())
    return RoundData.model_validate(result).model_dump(mode="json")


def reviewed_alignment(map_id: str, round_num: int, root: Path = ROOT) -> dict | None:
    """Latest non-reverted alignment review for recognition; no automatic promotion."""
    directory = round_dir(map_id, round_num, root)
    with locked(directory):
        changes = journal(directory)
    disabled = set()
    for item in reversed(changes):
        if item['revision'] not in disabled and item['operation'] == 'revert':
            disabled.add(item['revert_revision'])
    return next((copy.deepcopy(item) for item in reversed(changes)
                 if item['revision'] not in disabled and item['operation'] == 'review_alignment'), None)


def load(map_id: str, round_num: int, root: Path = ROOT) -> tuple[dict | None, list[dict]]:
    directory = round_dir(map_id, round_num, root)
    path = directory / "automatic.json"
    if not path.exists():
        return None, []
    with locked(directory):
        base = json.loads(path.read_text(encoding='utf-8'))
        RoundData.model_validate(base)
        if base["map_id"] != map_id or base["round_num"] != round_num:
            raise ValueError("Artifact identity mismatch")
        changes = journal(directory)
        layered = position_base(skill_base(attributed_base(visual_base(base, directory), directory), directory), directory)
        return materialize(layered, changes), changes


def write_automatic(data: dict, root: Path = ROOT) -> None:
    data = RoundData.model_validate(data).model_dump(mode="json")
    directory = round_dir(data["map_id"], data["round_num"], root)
    with locked(directory):
        changes = journal(directory)
        corrected = materialize(attributed_base(visual_base(data, directory), directory), changes)
        # Archive each generation; review history is never overwritten.
        atomic_json(directory / "generations" / f"{digest(data)}.json", data)
        atomic_json(directory / "automatic.json", data)
        _publish(directory, attributed_base(visual_base(data, directory), directory), changes, root)


def append_correction(map_id: str, round_num: int, change: Correction, root: Path = ROOT) -> tuple[dict, list[dict]]:
    directory = round_dir(map_id, round_num, root)
    with locked(directory):
        path = directory / "automatic.json"
        if not path.exists():
            raise FileNotFoundError("No automatic artifact to review")
        upstream = attributed_base(visual_base(json.loads(path.read_text(encoding="utf-8")), directory), directory)
        # GET returns the complete layered generation, including the skills
        # sidecar. Check and materialize exactly that same snapshot for saves.
        # _publish takes upstream and applies the sidecar once itself.
        base = position_base(skill_base(upstream, directory), directory)
        changes = journal(directory)
        if change.expected_revision != len(changes) or change.generation != base["generation"]:
            raise ConflictError("Data changed; reload before saving")
        if change.operation == "revert" and change.revert_revision > len(changes):
            raise ValueError("Revision does not exist")
        item = change.model_dump(mode="json") | {"revision": len(changes) + 1, "created_at": datetime.now(timezone.utc).isoformat()}
        item['alignment_digest'] = digest(base.get('alignment', []))
        if change.collection in {'smoke_position_candidates', 'smoke_positions'}:
            original = next((p for p in base.get(change.collection, [])
                             if p['id'] == change.record_id or change.record_id in p.get('legacy_ids', [])), None)
            item['position_input_digest'] = digest(original)
        if change.attribution_group_id:
            current = materialize(base, changes)
            members = [r for r in current['utility_instances']
                       if (r.get('attribution') or {}).get('group_id') == change.attribution_group_id]
            if not members or change.record_id not in {r['id'] for r in members}:
                raise ConflictError('Attribution group changed; reload before saving')
            if any(r['category'] != change.record['category'] for r in members):
                raise ValueError('Attribution group categories differ')
            item['attribution_record_ids'] = [r['id'] for r in members]
        corrected = materialize(base, changes + [item])
        with (directory / "corrections.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        _publish(directory, upstream, changes + [item], root)
        return corrected, changes + [item]


def asset_path(asset_id: str, root: Path = ROOT) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", asset_id):
        raise ValueError("Invalid asset id")
    manifest = json.loads((root / "assets.json").read_text(encoding="utf-8"))
    row = manifest.get(asset_id)
    if row is None:
        raise FileNotFoundError("Unknown asset")
    directory = (root / "media").resolve()
    path = (directory / row["rel_path"]).resolve()
    if not path.is_relative_to(directory) or path.suffix.lower() not in {".mp4", ".webm", ".mkv", ".png", ".jpg"}:
        raise ValueError("Asset outside media directory or unsupported type")
    if not path.is_file():
        raise FileNotFoundError("Asset unavailable")
    return path
