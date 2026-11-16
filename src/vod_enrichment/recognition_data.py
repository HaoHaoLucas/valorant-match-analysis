"""Human-reference data contracts for agent/team and HUD life experiments.

No inference dependencies: this module audits labels, never manufactures them.
Sources must be explicitly assigned before a sample can enter an experiment.
"""
from collections import Counter, defaultdict
import math

VERSION = 'recognition-data-1'
AGENTS = ('chamber', 'cypher', 'fade', 'neon', 'omen', 'phoenix', 'skye', 'sova', 'viper')
# Annotation vocabulary can exceed the nine-class model's supported classes.
ANNOTATION_AGENTS = (*AGENTS, 'vyse')
SPLITS = ('train', 'development', 'calibration', 'independent_test')


def audit(manifest):
    errors, ids, allocations = [], {}, defaultdict(dict)
    sources = manifest.get('sources', {})
    rows = manifest.get('samples', [])
    if not rows:
        errors.append('empty sample inventory')
    for row in rows:
        sid = row.get('sample_id')
        split = row.get('split')
        source = sources.get(row.get('series_id'))
        if not isinstance(sid, str) or not sid or sid in ids:
            errors.append(f'{sid}: missing or duplicate sample_id')
        ids[sid] = row
        if split not in SPLITS:
            errors.append(f'{sid}: invalid split')
        if not source or source.get('split') != split:
            errors.append(f'{sid}: source not explicitly allocated to split')
        if source and source.get('protected') and split in ('train', 'calibration'):
            errors.append(f'{sid}: protected source cannot train or calibrate')
        if str(row.get('series_id')) == '274' and split != 'development':
            errors.append(f'{sid}: historical development source cannot change use')
        if str(row.get('series_id')) == '270' and row.get('round_num') == 13 and split != 'independent_test':
            errors.append(f'{sid}: 270 R13 is protected')
        if split == 'independent_test' and (not source or source.get('previously_used') is not False):
            errors.append(f'{sid}: independent test requires an unused source')
        if row.get('historical_100') and split != 'development':
            errors.append(f'{sid}: historical frames are development only')
        if row.get('reviewer_type') != 'human' or row.get('verified') is not True or not row.get('reviewer'):
            errors.append(f'{sid}: human verification required')
        if row.get('label_source') != 'human_video':
            errors.append(f'{sid}: reference must be independently reviewed video')
        if split == 'independent_test' and row.get('prediction_seen') is not False:
            errors.append(f'{sid}: independent labels must precede predictions')
        pts = row.get('video_ms')
        if isinstance(pts, bool) or not isinstance(pts, (int, float)) or not math.isfinite(pts) or pts < 0:
            errors.append(f'{sid}: invalid video PTS')
        for field in ('series_id', 'map_id', 'event_block', 'image_sha256',
                      'pixel_sha256', 'source_image_sha256'):
            value = row.get(field)
            if not isinstance(value, str) or not value:
                errors.append(f'{sid}: missing {field}')
                continue
            key = (row.get('series_id'), row.get('map_id'), value) if field == 'event_block' else value
            if field in ('series_id', 'map_id', 'event_block', 'image_sha256', 'pixel_sha256', 'source_image_sha256'):
                previous = allocations[field].setdefault(key, split)
                if previous != split:
                    errors.append(f'{sid}: {field} crosses splits')
        task = row.get('task')
        if task == 'agent':
            player = row.get('is_player')
            if type(player) is not bool:
                errors.append(f'{sid}: is_player must be explicit')
            if player is True and row.get('agent_readable') is True and row.get('agent') not in (*ANNOTATION_AGENTS,'other'):
                errors.append(f'{sid}: readable agent requires supported label or explicit other')
            if player is False and row.get('confirmed_no_player') is not True:
                errors.append(f'{sid}: non-player requires confirmed absence')
            for field in ('agent_readable', 'colour_readable'):
                if type(row.get(field)) is not bool:
                    errors.append(f'{sid}: explicit {field} required')
        elif task == 'hud_life':
            if row.get('life_state') not in ('alive', 'dead', 'unknown'):
                errors.append(f'{sid}: invalid life state')
            if row.get('card_state') not in ('alive_visible', 'dead_visible', 'unreadable_or_transition'):
                errors.append(f'{sid}: invalid card state')
            if type(row.get('readable')) is not bool or not row.get('slot_id') or not row.get('player_uid'):
                errors.append(f'{sid}: HUD readability and stable identity required')
        else:
            errors.append(f'{sid}: unsupported task')
    for row in rows:
        parent = row.get('parent_sample_id')
        if parent:
            if parent not in ids:
                errors.append(f'{row.get("sample_id")}: missing parent sample')
            elif any(row.get(k) != ids[parent].get(k) for k in ('split', 'series_id', 'map_id', 'event_block')):
                errors.append(f'{row.get("sample_id")}: parent lineage crosses allocation')
    return dict(version=VERSION, status='failed' if errors else 'passed', errors=errors,
                sample_count=len(rows), readiness=readiness(rows))


def readiness(rows):
    """Count independent blocks as well as crops; no quota implies acceptance."""
    inventory = {}
    for agent in AGENTS:
        subset = [r for r in rows if r.get('split') == 'train' and r.get('task') == 'agent'
                  and r.get('is_player') is True and r.get('agent_readable') is True and r.get('agent') == agent]
        # Augmented descendants do not fill real-image sampling quotas.
        real = [r for r in subset if not r.get('parent_sample_id') and not r.get('synthetic')]
        inventory[agent] = dict(clear_real_samples=len(real), event_blocks=len({
            (r.get('series_id'), r.get('map_id'), r.get('event_block')) for r in real}),
            missing_samples=max(0, 60-len(real)), missing_blocks=max(0, 5-len({
            (r.get('series_id'), r.get('map_id'), r.get('event_block')) for r in real})))
    return dict(agents=inventory, splits=dict(Counter(r.get('split') for r in rows)),
                engineering_acceptance=False)


def legacy_inventory(manifests):
    """Inventory existing verified crops without upgrading their provenance.

    Existing reviews lack prediction-blind readability and explicit source-use
    declarations. Counts are useful for planning, not new-policy acceptance.
    """
    from .trajectory_stage1_experiments import audit_samples
    rows, seen, errors, duplicates = [], set(), [], 0
    for manifest in manifests:
        samples = manifest.get('samples', [])
        errors.extend(audit_samples(samples)['errors'])
        for sample in samples:
            key = sample.get('pixel_sha256') or sample.get('image_sha256')
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            rows.append(sample)
    agents = {}
    for agent in AGENTS:
        subset = [r for r in rows if r.get('split') == 'train' and r.get('label') == agent
                  and r.get('verified') is True and r.get('reviewer_type') == 'human'
                  and r.get('visually_identifiable') is True]
        blocks = {(r.get('map_id'), r.get('group_id')) for r in subset}
        agents[agent] = dict(existing_clear_crops=len(subset), event_blocks=len(blocks),
                            missing_samples=max(0, 60-len(subset)), missing_blocks=max(0, 5-len(blocks)))
    return dict(version=VERSION, status='inventory_only' if not errors else 'failed',
                errors=errors, sample_count=len(rows), duplicate_pixels=duplicates,
                agents=agents, hud_life_label_count=sum(r.get('purpose') == 'hud_life' for r in rows),
                training_ready=False,
                missing_contracts=['explicit source allocation', 'four-way split',
                                   'prediction-blind readability labels', 'HUD event references'])
