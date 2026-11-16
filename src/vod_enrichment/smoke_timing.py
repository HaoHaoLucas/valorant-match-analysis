"""Versioned smoke mechanisms and a lossless ledger of RIB retrieval work.

Historical official values are evidence, not permission to assume a match patch
or metric scale. This layer is derived after manual corrections and never
converts appearance, a cast cue, or a duration prior into confirmed obstruction.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path

from .store import ROOT, atomic_json, digest, load, round_dir

VERSION = 'smoke-mechanisms-3'
MAPS = ('270-m1', '270-m2', '274-m1', '274-m2')
OFFICIAL = 'https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-'
RULES = {
    'dark-cover': {'agent': 'omen', 'distance_dependent': True,
        'formula': 'cast + release_offset + metric_distance / speed * 1000 + expansion',
        'event_semantics': 'launch_requires_verification',
        'historical_parameters': [{'name': 'projectile_speed', 'value': 6400,
            'unit': 'game_units_per_second', 'patch': '4.04', 'source': OFFICIAL + '4-04/'},
            {'name': 'smoke_duration_ms', 'value': 15000, 'unit': 'ms', 'patch': '0.50',
             'source': 'https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-0-50/'}],
        'requirements': ['match_patch', 'metric_scale', 'launch_semantics', 'release_offset', 'expansion', 'height_handling']},
    'cove': {'agent': 'harbor', 'distance_dependent': True,
        'formula': 'cast + release_offset + metric_distance / speed * 1000 + expansion',
        'event_semantics': 'placement_and_shield_reactivation_must_be_separated',
        'historical_parameters': [{'name': 'smoke_duration_ms', 'value': 19250, 'unit': 'ms',
            'patch': '12.02', 'source': OFFICIAL + '12-02/'}],
        'mechanism_source': OFFICIAL + '11-10/',
        'requirements': ['match_patch', 'metric_scale', 'launch_semantics', 'release_offset', 'speed', 'expansion', 'height_handling']},
    'poison-cloud': {'agent': 'viper', 'distance_dependent': False,
        'formula': 'activation_event + expansion; each deactivation is observed separately',
        'event_semantics': 'deployment_is_not_activation',
        'historical_parameters': [{'name': 'maximum_single_source_uptime_ms', 'value': 12000,
            'unit': 'ms', 'patch': '8.08', 'source': OFFICIAL + '8-08/'}],
        'requirements': ['match_patch', 'activation_event', 'expansion', 'deactivation_or_fuel_state']},
    'cyber-cage': {'agent': 'cypher', 'distance_dependent': False,
        'formula': 'activation_event + expansion; end = start + validated_duration',
        'event_semantics': 'deployment_is_not_activation',
        'historical_parameters': [], 'mechanism_source': 'https://playvalorant.com/en-gb/agents/cypher/',
        'requirements': ['match_patch', 'activation_event', 'expansion', 'duration']},
}


def _range(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name}: expected two bounds')
    lo, hi = value
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value) or lo > hi:
        raise ValueError(f'{name}: invalid finite bounds')
    return float(lo), float(hi)


def calculate(ability, *, trigger_ms, parameters, distance_units=None, activation_verified=False):
    """Pure interval arithmetic; validation of model provenance happens upstream.

    Parameters are ranges, not standard deviations. None is not replaced by 0.
    Timing and geometry uncertainty must be included in the supplied inputs.
    """
    rule = RULES[ability]
    start = list(_range(trigger_ms, 'trigger'))
    combined = ability == 'dark-cover' and 'combined_delay_ms' in parameters
    if combined and any(k in parameters for k in ('release_offset_ms', 'expansion_ms')):
        raise ValueError('Combined delay cannot also include release/expansion components')
    expansion = (0, 0) if combined else _range(parameters['expansion_ms'], 'expansion')
    if expansion[0] < 0:
        raise ValueError('Negative expansion')
    travel = None
    if rule['distance_dependent']:
        distance = _range(distance_units, 'distance')
        speed = _range(parameters['speed_units_s'], 'speed')
        release = _range(parameters['combined_delay_ms' if combined else 'release_offset_ms'], 'release')
        if distance[0] < 0 or speed[0] <= 0:
            raise ValueError('Invalid distance or speed')
        travel = [distance[0] / speed[1] * 1000, distance[1] / speed[0] * 1000]
        start = [start[i] + release[i] + travel[i] for i in (0, 1)]
    elif not activation_verified:
        return {'status': 'unknown', 'reason': 'activation_event_missing', 'start': None, 'end': None}
    start = [start[i] + expansion[i] for i in (0, 1)]
    end = None
    # Viper's maximum uptime is never used as its actual runtime.
    if ability != 'poison-cloud' and parameters.get('duration_ms') is not None:
        duration = _range(parameters['duration_ms'], 'duration')
        if duration[0] <= 0:
            raise ValueError('Invalid duration')
        end = [start[i] + duration[i] for i in (0, 1)]
    return {'status': 'inferred', 'start': start, 'end': end, 'travel_ms': travel,
            'formula': ('cast + combined_delay + metric_distance / speed * 1000' if combined else rule['formula']),
            'delay_components_identified': not combined, 'confirmed': False}


def model_blockers(model, ability, payload):
    """Gate a local calibration artifact; it cannot silently certify itself."""
    if not model:
        return ['mechanism_calibration_missing']
    reasons = []
    reasons.extend(model.get('dependency_blockers', []))
    if payload.get('coverage', {}).get('alignment_review', {}).get('status') == 'pending_reprocess':
        reasons.append('alignment_reprocess_pending')
    if model.get('status') != 'reviewed' or model.get('ability_id') != ability or not model.get('version'):
        reasons.append('mechanism_calibration_unreviewed')
    if not model.get('match_patch') or not model.get('patch_evidence'):
        reasons.append('match_patch_unverified')
    if payload.get('map_id') not in model.get('applicable_maps', []):
        reasons.append('model_map_mismatch')
    if model.get('coordinate_version') != payload.get('coordinate_version'):
        reasons.append('coordinate_version_mismatch')
    # An independently reviewed clock is required to estimate missing offsets.
    references = model.get('calibration_references', [])
    eligible = [r for r in references if r.get('map_id') in {'270-m1', '270-m2'}
                and r.get('independent_alignment') is True and r.get('evidence')
                and r.get('alignment_error_ms') is not None
                and isinstance(r['alignment_error_ms'], (int, float))
                and not isinstance(r['alignment_error_ms'], bool)
                and math.isfinite(r['alignment_error_ms']) and r['alignment_error_ms'] >= 0]
    for key, parameter in model.get('parameter_sources', {}).items():
        if parameter.get('kind') == 'calibrated':
            # Research precision is a separate gate. Wider measured calibration
            # uncertainty may support a candidate if its parameter interval
            # explicitly includes that uncertainty; missing budgets do not.
            budget = parameter.get('alignment_error_budget_ms', 100)
            bounds = model.get('parameters', {}).get(key)
            if not isinstance(budget, (int, float)) or isinstance(budget, bool) or not math.isfinite(budget) or budget < 0:
                reasons.append('invalid_calibration_error_budget:' + key)
                budget = -1
            if budget > 100 and (not bounds or (_range(bounds, key)[1] - _range(bounds, key)[0]) < 2 * budget):
                reasons.append('parameter_uncertainty_understates_alignment:' + key)
            ids = {r.get('id') for r in eligible if r.get('id') in parameter.get('reference_ids', [])
                   and r['alignment_error_ms'] <= budget}
            if len(ids) < 10:
                reasons.append('insufficient_independent_calibration:' + key)
        elif parameter.get('kind') != 'official' or not parameter.get('url', '').startswith('https://playvalorant.com/'):
            reasons.append('unsupported_parameter_source:' + key)
        elif parameter.get('ability_id') != ability or parameter.get('parameter') != key:
            reasons.append('official_parameter_identity_conflict:' + key)
        else:
            # Avoid the particularly easy mistake of citing 4.04's Brimstone
            # deployment time as an Omen constant, or altering a cited speed.
            names = {'speed_units_s': 'projectile_speed', 'duration_ms': 'smoke_duration_ms'}
            known = [p for p in RULES[ability]['historical_parameters']
                     if p['source'] == parameter['url'] and p['name'] == names.get(key)]
            if known and model.get('parameters', {}).get(key) != [known[0]['value']] * 2:
                reasons.append('official_parameter_value_conflict:' + key)
            if ability == 'dark-cover' and key == 'expansion_ms' and parameter['url'] == OFFICIAL + '4-04/':
                reasons.append('official_parameter_identity_conflict:' + key)
    combined = ability == 'dark-cover' and 'combined_delay_ms' in model.get('parameters', {})
    if combined and any(k in model['parameters'] for k in ('release_offset_ms', 'expansion_ms')):
        reasons.append('delay_parameter_conflict')
    required = ['combined_delay_ms'] if combined else ['expansion_ms']
    if RULES[ability]['distance_dependent']:
        required += ['speed_units_s'] + ([] if combined else ['release_offset_ms'])
        if not model.get('metric_scale_evidence') or not model.get('distance_unit'):
            reasons.append('metric_scale_unverified')
        if model.get('event_semantics') not in ({'launch', 'cast_with_calibrated_delay'} if combined else {'launch'}) or not model.get('event_semantics_evidence'):
            reasons.append('launch_semantics_unverified')
    for key in set(required + list(model.get('parameters', {})) + (['duration_ms'] if ability == 'cyber-cage' else [])):
        if key not in model.get('parameters', {}) or key not in model.get('parameter_sources', {}):
            reasons.append('parameter_missing:' + key)
    if model.get('input_alignment_version') != digest(payload.get('alignment', [])):
        reasons.append('calibration_alignment_changed')
    return sorted(set(reasons))


def _members(payload):
    groups = {}
    for item in payload.get('utility_instances', []):
        if item.get('category') != 'smoke' or not item.get('geometry_frames'):
            continue
        gid = (item.get('attribution') or {}).get('group_id') or item['id']
        groups.setdefault(gid, []).append(item)
    return groups


def measure_distance(frames, cast, payload, model):
    """Use a separately calibrated plot-to-game affine scale, never inverse RIB.

    The uncertainty must cover source/landing registration and missing height.
    A valid map scale alone does not justify zero error for a smoke detection.
    """
    from src.team_analysis.minimap import rib_to_plot
    matrix = model.get('plot_to_game_units')
    pos = cast.get('cast_pos_rib') if cast else None
    error = model.get('distance_error_units')
    height = model.get('height_bounds', {}).get(cast.get('cast_id')) if cast else None
    if not matrix or not pos or error is None or not height or not height.get('evidence'):
        return None
    if (len(matrix) != 2 or any(len(row) != 3 for row in matrix)
            or not all(math.isfinite(float(v)) for row in matrix for v in row)
            or abs(matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]) < 1e-12
            or not math.isfinite(error) or error < 0):
        raise ValueError('Invalid metric map transform or error bound')
    z = _range(height['absolute_difference_units'], 'height')
    if z[0] < 0:
        raise ValueError('Height magnitude cannot be negative')
    geometry = payload['geometry']
    source = rib_to_plot(pos['x'], pos['y'], geometry['bounds'], geometry['map_name'])
    def transform(point):
        return [row[0]*point[0]+row[1]*point[1]+row[2] for row in matrix]
    centres = [f['geometry'].get('center') for f in frames]
    if not centres or any(c is None for c in centres):
        return None
    distances = [math.dist(transform(source), transform(c)) for c in centres]
    low, high = max(0, min(distances)-error), max(distances)+error
    return {'range': [math.hypot(low, z[0]), math.hypot(high, z[1])],
            'height_handling': 'bounded', 'geometry_digest': digest(frames),
            'evidence': model['metric_scale_evidence'] + height['evidence'],
            'unit': model['distance_unit'], 'method': 'calibrated_plot_affine_with_height_bounds'}


def derive(payload, models=None):
    result = {'version': VERSION, 'status': 'available', 'input_generation': payload.get('generation'),
              'revision': payload.get('revision', 0), 'rules': copy.deepcopy(RULES),
              'instances': [], 'cast_ledger': [], 'conflicts': [], 'accuracy': 'not_independently_measured'}
    if payload.get('map_id') not in MAPS:
        return {**result, 'status': 'not_processed'}
    models = models or {}
    casts = {c['id']: c for c in payload.get('casts', []) if c['ability_id'] in RULES}
    roster = {p['player_id']: p for p in payload.get('players', [])}
    observations = {o['cast_id']: o for o in payload.get('ability_observations', [])}
    by_cast, candidate_by_cast = {}, {}
    for gid, members in _members(payload).items():
        identities = {(u.get('player_id'), u.get('ability_id')) for u in members if u.get('player_id')}
        identity = next(iter(identities)) if len(identities) == 1 else (None, None)
        pid, ability = identity
        exact = {u['cast_id'] for u in members if u.get('cast_id')}
        cid = next(iter(exact)) if len(exact) == 1 else None
        candidates = sorted({c['cast_id'] for u in members for c in (u.get('attribution') or {}).get('candidates', [])
                             if c.get('retained', True) and c['cast_id'] in casts})
        reasons = []
        if len(identities) > 1:
            reasons.append('conflicting_group_identity')
        if ability not in RULES or not pid:
            reasons.append('attribution_unresolved')
        elif roster.get(pid, {}).get('agent') != RULES[ability]['agent']:
            reasons.append('agent_ability_conflict')
        if cid and (cid not in casts or (casts[cid]['player_id'], casts[cid]['ability_id']) != identity):
            reasons.append('cast_identity_conflict')
        frames = [f for u in members for f in u['geometry_frames']]
        # All observed spans survive, including unknown gaps and repeated opens.
        row = {'instance_id': gid, 'utility_ids': [u['id'] for u in members], 'player_id': pid,
               'ability_id': ability, 'cast_id': cid, 'candidate_cast_ids': candidates,
               'status': 'unknown', 'reason_codes': reasons, 'predictions': [],
               'geometry_frames': frames,
               'observed_events': [e for u in members for e in u.get('lifecycle_events', [])],
               'observed_intervals': [s for u in members for s in u.get('observed_intervals', [])],
               'active_intervals': [s for u in members for s in u.get('active_intervals', [])],
               'source_active_spans': [s for u in members for s in u.get('source_active_spans', [])],
               'evidence': [e for u in members for e in u.get('evidence', [])][:3],
               'quality': {'attribution': 'resolved' if pid and ability and not reasons else 'unresolved',
                           'timing': 'unknown', 'geometry': 'observed', 'research_confirmed': all(u['quality']['status'] == 'confirmed' for u in members)}}
        result['instances'].append(row)
        if cid and not reasons:
            by_cast.setdefault(cid, []).append(gid)
        for candidate in candidates:
            candidate_by_cast.setdefault(candidate, []).append(gid)
        if reasons:
            if any(r.endswith('conflict') or r == 'conflicting_group_identity' for r in reasons):
                result['conflicts'].append({'instance_id': gid, 'severity': 'blocking', 'reasons': list(reasons)})
            continue
        model = models.get(ability)
        reasons.extend(model_blockers(model, ability, payload))
        if row['active_intervals'] or row['source_active_spans']:
            row['status'] = 'existing_obstruction_evidence'
            row['quality']['timing'] = 'existing_obstruction_evidence'
        if reasons:
            serious = [r for r in reasons if 'conflict' in r or r.endswith('_mismatch')]
            if serious:
                result['conflicts'].append({'instance_id': gid, 'severity': 'blocking', 'reasons': serious})
            continue
        row['model_version'] = model['version']
        row['component_versions'] = model.get('component_versions')
        row['parameter_sources'] = model['parameter_sources']
        inputs = []
        if RULES[ability]['distance_dependent']:
            # Distances must be independently supplied with geometry/version
            # provenance; a caster's location is never substituted for a landing.
            distance = model.get('distances', {}).get(gid)
            if distance is None and cid:
                distance = measure_distance(frames, observations.get(cid), payload, model)
            if not cid:
                reasons.append('exact_cast_unresolved')
            elif not distance or distance.get('geometry_digest') != digest(frames) or not distance.get('evidence'):
                reasons.append('metric_distance_missing_or_stale')
            elif distance.get('height_handling') not in {'verified_planar', 'bounded'}:
                reasons.append('height_uncertainty_unbounded')
            else:
                inputs.append(([casts[cid]['action_ms']] * 2, distance['range'], False))
                row['distance_input'] = distance
        else:
            for e in row['observed_events']:
                if e['kind'] == 'activation_start' and e.get('evidence') and e['quality']['status'] != 'unknown':
                    # This is already obstruction onset: don't add deployment
                    # or expansion a second time to an observed boundary.
                    window = e['window']
                    if window.get('earliest_ms') is not None and window.get('latest_ms') is not None:
                        inputs.append(([window['earliest_ms'], window['latest_ms']], None, True))
            if not inputs:
                reasons.append('activation_event_missing')
        for trigger, distance, observed_start in inputs:
            parameters = copy.deepcopy(model['parameters'])
            if observed_start:
                parameters['expansion_ms'] = [0, 0]
            prediction = calculate(ability, trigger_ms=trigger, parameters=parameters,
                                   distance_units=distance, activation_verified=observed_start)
            prediction['start_source'] = 'observed_obstruction' if observed_start else 'mechanism'
            observed = [e for e in row['observed_events'] if e['kind'] == 'activation_start'
                        and e['quality']['method'] in {'manual', 'observed'}
                        and e['quality']['status'] != 'unknown'
                        and e['window'].get('earliest_ms') is not None and e['window'].get('latest_ms') is not None]
            if (not observed_start and observed and not any(
                    prediction['start'][0] <= e['window']['latest_ms'] and
                    e['window']['earliest_ms'] <= prediction['start'][1] for e in observed)):
                reasons.append('independent_boundary_conflict')
                result['conflicts'].append({'instance_id': gid, 'severity': 'blocking',
                    'reasons': ['independent_boundary_conflict'], 'prediction': prediction,
                    'observed_events': observed})
                continue
            row['predictions'].append(prediction)
        if row['predictions']:
            row['status'] = 'inferred'
            row['quality']['timing'] = 'inferred'
    requests = {r['cast_id']: r for r in payload.get('coverage', {}).get('retrieval_requests', []) if 'cast_id' in r}
    for cid, cast in casts.items():
        obs = observations.get(cid, {})
        path_ids = sorted({p['id'] for p in obs.get('visual_spatial', []) if p.get('kind') == 'path'})
        point_ids = sorted({p['id'] for p in obs.get('visual_spatial', [])
            if p.get('kind') == 'point' and p.get('samples') and p.get('evidence')
            and p.get('quality', {}).get('status') != 'unknown'})
        independent_ids = sorted(p['id'] for p in payload.get('smoke_position_candidates', [])
            if p['quality']['status'] != 'unknown' and p['association']['status'] in {'inferred', 'reviewed'}
            and p['association']['candidate_cast_ids'] == [cid])
        point_ids = sorted(set(point_ids + independent_ids))
        exact = sorted(set(by_cast.get(cid, [])))
        candidates = sorted(set(candidate_by_cast.get(cid, [])) - set(exact))
        result['cast_ledger'].append({'cast_id': cid, 'player_id': cast['player_id'], 'ability_id': cast['ability_id'],
            'action_ms': cast['action_ms'], 'instance_ids': exact, 'candidate_instance_ids': candidates,
            'path_ids': path_ids, 'point_ids': point_ids, 'independent_position_ids': independent_ids, 'retrieval': requests.get(cid),
            'status': 'geometry_linked' if exact else 'ambiguous_geometry' if candidates else 'point_only' if point_ids else 'path_only' if path_ids else 'no_supported_geometry',
            'evidence': obs.get('evidence', [])[:1]})
    result['counts'] = dict(Counter(r['status'] for r in result['cast_ledger']))
    result['coverage_digest'] = digest([payload.get('generation'), payload.get('revision'), result['cast_ledger'], models, VERSION])
    return result


def for_payload(payload, root=ROOT):
    if payload.get('map_id') not in MAPS:
        return derive(payload)
    try:
        from .smoke_parameters import resolve_models
        models = resolve_models(payload, root)
        return derive(payload, models)
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        return {'version': VERSION, 'status': 'error', 'instances': [], 'cast_ledger': [],
                'reason': f'{type(exc).__name__}: {exc}'}


def run(maps=MAPS, root=ROOT):
    from .replay import context
    if set(maps) - set(MAPS):
        raise ValueError('Holdout excluded until an explicit algorithm freeze')
    report = {'version': VERSION, 'rounds': [], 'errors': [], 'by_ability': {},
              'holdout_processed': False, 'completion': 'incomplete', 'rules': RULES,
              'precision_acceptance': 'pending_independent_references'}
    for mid in maps:
        config = json.loads((root / 'configs' / f'{mid}.json').read_text(encoding='utf-8'))
        for rnd in config['rounds']:
            n = rnd['round_num']
            try:
                data, history = load(mid, n, root)
                payload = context(mid, n) | (data or {}) | {'revision': len(history)}
                result = for_payload(payload, root)
                atomic_json(round_dir(mid, n, root) / 'smoke-timing.json', result)
                report['rounds'].append({'map_id': mid, 'round_num': n, **result})
                if result['status'] == 'error':
                    report['errors'].append({'map_id': mid, 'round_num': n, 'reason': result['reason']})
            except (ValueError, KeyError, OSError) as exc:
                report['errors'].append({'map_id': mid, 'round_num': n, 'reason': str(exc)})
    for ability in RULES:
        rows = [c for r in report['rounds'] for c in r['cast_ledger'] if c['ability_id'] == ability]
        instances = [i for r in report['rounds'] for i in r['instances'] if i['ability_id'] == ability]
        report['by_ability'][ability] = {'cast_cues': len(rows), 'ledger_status': dict(Counter(c['status'] for c in rows)),
            'attributed_geometry_groups': len(instances), 'with_active_intervals': sum(bool(i['active_intervals']) for i in instances),
            'with_predictions': sum(bool(i['predictions']) for i in instances),
            'with_reviewed_source_activity': sum(bool(i['source_active_spans']) for i in instances),
            'research_confirmed': sum(i['quality']['research_confirmed'] for i in instances),
            'blocking_reasons': dict(Counter(reason for i in instances for reason in i['reason_codes']))}
    report['unresolved_geometry_groups'] = sum(i['quality']['attribution'] == 'unresolved' for r in report['rounds'] for i in r['instances'])
    report['cast_cues'] = sum(a['cast_cues'] for a in report['by_ability'].values())
    atomic_json(root / 'reports' / 'smoke-completion.json', report)
    lines = ['# 四图烟数据处理报告', '',
             f"已登记 {report['cast_cues']} 条 RIB 烟线索，处理 {len(report['rounds'])} 回合。整体状态：未完成。", '',
             '| 技能 | 施放线索 | 已归属烟位组 | 有生效区间 | 有机制推算 | 研究确认 |',
             '|---|---:|---:|---:|---:|---:|']
    for ability, values in report['by_ability'].items():
        lines.append(f"| {ability} | {values['cast_cues']} | {values['attributed_geometry_groups']} | {values['with_active_intervals']} | {values['with_predictions']} | {values['research_confirmed']} |")
    lines += ['', f"另有 {report['unresolved_geometry_groups']} 个归属未确定的视觉组；不是已验证技能实例，也不是召回率分母。", '',
              '## 剩余缺口', '',
              '- 官方历史参数已有出处，但比赛实际补丁、坐标尺度及 RIB 事件阶段尚未完成独立核验。',
              '- 当前缺少独立精确对齐参考，不能把广播偏移吸收到发射或展开延迟。',
              '- Viper/Cypher 的部署与主动开启必须分开。缺少开启事件时继续保留未知。',
              '- 逐条线索、候选实例、证据及失败原因见同名 JSON；缺失项目未从分母删除。',
              '- 第二场只作回归；272-m1 保持隐藏预测，未处理。尚无独立精度结果。',
              '- 原始 RIB 时间、原视频和人工修正历史均保留。', '']
    (root / 'reports' / 'smoke-completion.md').write_text('\n'.join(lines), encoding='utf-8')
    return {k: v for k, v in report.items() if k not in {'rounds', 'rules'}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--maps', nargs='+', choices=MAPS, default=MAPS)
    args = p.parse_args()
    result = run(args.maps)
    print(json.dumps(result, ensure_ascii=False))
    if result['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
