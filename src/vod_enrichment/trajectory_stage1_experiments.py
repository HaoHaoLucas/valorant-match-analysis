"""Stage 1 experiment policy. Metadata only; never promotes weak labels."""
from __future__ import annotations

import math

VERSION = 'stage1-experiments-1'


def audit_samples(samples):
    """Validate explicit human sample manifests before any training or tuning.

    group_id must identify a whole round or a non-adjacent temporal segment.
    Pixel hashes additionally prevent identical crops crossing splits.
    """
    errors, groups, images, ids = [], {}, {}, set()
    for row in samples:
        sid = row.get('sample_id')
        split = row.get('split')
        source = row.get('map_id')
        if not sid or sid in ids:
            errors.append(f'{sid}: missing or duplicate sample id')
        ids.add(sid)
        if split not in ('train', 'dev', 'eval'):
            errors.append(f'{sid}: invalid split')
        if source not in ('270-m1', '274-m2'):
            errors.append(f'{sid}: unknown source')
        if type(row.get('round_num')) is not int:
            errors.append(f'{sid}: round_num required')
        if source == '274-m2' and split != 'dev':
            errors.append(f'{sid}: development source cannot leave dev')
        if source == '270-m1' and row.get('round_num') == 13 and split != 'eval':
            errors.append(f'{sid}: 270 R13 is evaluation only')
        for field, index in (('group_id', groups), ('image_sha256', images)):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f'{sid}: missing {field}')
                continue
            key = (source, value) if field == 'group_id' else value
            previous = index.setdefault(key, split)
            if previous != split:
                errors.append(f'{sid}: {field} crosses splits')
        if row.get('reviewer_type') != 'human' or row.get('verified') is not True:
            errors.append(f'{sid}: unverified label')
        if split == 'train' and row.get('purpose') == 'agent_classifier':
            label = row.get('label')
            if not label or label == 'unknown':
                errors.append(f'{sid}: classifier requires an explicit class')
            if label == 'non_player':
                if row.get('confirmed_no_player') is not True:
                    errors.append(f'{sid}: non_player requires confirmed absence')
            elif row.get('visually_identifiable') is not True:
                errors.append(f'{sid}: indistinct real player cannot train agent class')
        if split == 'train' and row.get('purpose') == 'detector':
            if row.get('all_visible_players_labeled') is not True:
                errors.append(f'{sid}: detector requires exhaustive visible-player labels')
            if row.get('empty_label') is True and row.get('confirmed_no_player') is not True:
                errors.append(f'{sid}: empty label requires confirmed absence')
    return {'version': VERSION, 'status': 'failed' if errors else 'passed',
            'sample_count': len(samples), 'errors': errors}


def _metric(row, key):
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'Missing or nonfinite metric: {key}')
    if value < 0 or key in ('recall', 'precision', 'error_rate', 'coverage') and value > 1:
        raise ValueError(f'Out-of-range metric: {key}')
    return value


def detector_gate(baseline, candidates):
    """Choose only a measured working point satisfying all three user gates."""
    eligible = []
    for row in candidates:
        if not baseline.get('evaluation_sha256') or row.get('evaluation_sha256') != baseline['evaluation_sha256']:
            raise ValueError('Detector comparisons require identical evaluation data')
        if (_metric(row, 'recall') >= _metric(baseline, 'recall')
                and _metric(row, 'false_positives_per_frame') < _metric(baseline, 'false_positives_per_frame')
                and _metric(row, 'center_p95_px') <= _metric(baseline, 'center_p95_px')):
            eligible.append(row)
    return {'replace': bool(eligible), 'selected': min(eligible,
        key=lambda r: (r['false_positives_per_frame'], -r['recall'], r['center_p95_px'])) if eligible else None,
        'reason': 'all_three_gates_passed' if eligible else 'retain_baseline'}


def identity_at_error_budget(curves, *, error_budget):
    """Compare measured coverage at one shared, explicit error budget.

    Do not interpolate empirical curves or equate independent best accuracies.
    """
    _metric({'error_rate': error_budget}, 'error_rate')
    evaluations = {p.get('evaluation_sha256') for points in curves.values() for p in points}
    if len(evaluations) != 1 or None in evaluations or '' in evaluations:
        raise ValueError('Identity curves require identical evaluation data')
    result = {}
    for method, points in curves.items():
        accepted = []
        for point in points:
            error = _metric(point, 'error_rate')
            coverage = _metric(point, 'coverage')
            if error <= error_budget and coverage > 0:
                accepted.append(point)
        result[method] = max(accepted, key=lambda p: (p['coverage'], -p['error_rate'])) if accepted else None
    return result
