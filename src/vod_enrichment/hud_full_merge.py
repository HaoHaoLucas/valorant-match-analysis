"""Versioned alignment, post-match fusion and review artifacts for full scans."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
import statistics

import cv2

from . import store, utility_clock
from .alignment import map_time, segments_from
from . import hud_assisted as assisted
from .hud_full_reader import FullReader
from .hud_full_scan import read_jsonl, write_jsonl
from .hud_full_state import phases, phase_intervals, fit_clock, LifeTracker, KillTracker, select_life, RibResources
from .hud_full_orchestration import Managers
from .trajectory_hud_adapter import state_frames
from .trajectory_stage0 import read, sha256, immutable_json, contained
from .valoscribe_backend import DEFAULT_CACHE, lock_data, load

REGRESSION = store.ROOT / 'trajectory/hud-candidates/027b3901151d6b0e1b42'
BASELINE = store.ROOT / 'trajectory/assisted/0c24d0f6c84403aa51e4'


def verified_scan(root):
    root = Path(root).resolve()
    manifest = read(root / 'run-manifest.json')
    if root.name != store.digest(manifest)[:20]:
        raise ValueError('Scan manifest changed')
    complete = read(root / 'scan-complete.json')
    jobs = read(root / 'jobs.json')
    if complete['jobs'] != [j['key'] for j in jobs]:
        raise ValueError('Incomplete scan')
    for job in jobs:
        folder = root / 'rounds' / job['key']
        expected_source = manifest['sources'][job['map_id']]
        if job['root'] != str(root) or job['video_path'] != expected_source['video_path'] or job['asset_id'] != expected_source['config']['video']['asset_id']:
            raise ValueError('Job source changed')
        if sha256(folder / 'complete.json') != complete['checkpoints'][job['key']]:
            raise ValueError('Scan checkpoint changed')
        checkpoint = read(folder / 'complete.json')
        if checkpoint['job_hash'] != store.digest(job):
            raise ValueError('Scan job changed')
        for name, digest in checkpoint['files'].items():
            if sha256(folder / name) != digest:
                raise ValueError('Scan observations changed')
    return root, manifest, jobs


def observations(root, job):
    folder = root / 'rounds' / job['key']
    rows = list(read_jsonl(folder / 'base.jsonl')) + list(read_jsonl(folder / 'refined.jsonl'))
    unique = {}
    for r in rows:
        key = round(r['video_ms'], 5)
        if key in unique:
            raise ValueError('Duplicate observation PTS')
        unique[key] = r
    return sorted(rows, key=lambda r: r['video_ms'])


def align(run):
    root, manifest, jobs = verified_scan(run)
    spec = {'version': 'full-hud-alignment-1', 'scan_manifest_sha256': sha256(root / 'run-manifest.json'),
            'scan_complete_sha256': sha256(root / 'scan-complete.json'),
            'code': {n: sha256(Path(__file__).with_name(n)) for n in
                     ('hud_full_merge.py', 'hud_full_state.py', 'alignment.py', 'utility_clock.py')},
            'independent_reference': False}
    # Hash reviewed sidecars before using them, including absent entries.
    spec['reviewed_sidecars'] = {}
    for job in jobs:
        p = store.ROOT / 'alignment' / job['map_id'] / f'r{job["round_hint"]:03d}.json'
        native = store.ROOT / 'sources' / f'{job["map_id"]}-native-clock.json'
        spec['reviewed_sidecars'][job['key']] = {'reviewed_sha256': sha256(p) if p.exists() else None,
                                               'native_sha256': sha256(native) if native.exists() else None}
    output = root / 'alignments' / store.digest(spec)[:20]
    immutable_json(output / 'run-manifest.json', spec)
    results = {}
    for job in jobs:
        rows = observations(root, job)
        states = phases(rows, job['round_hint'])
        spans = phase_intervals(states, job['end_ms'], job['start_ms'])
        config = manifest['sources'][job['map_id']]['config']
        rnd = next(r for r in config['rounds'] if r['round_num'] == job['round_hint'])
        legacy = utility_clock.propose(config, rnd, store.ROOT)
        native = list(read_jsonl(root / 'rounds' / job['key'] / 'native.jsonl'))
        clocks = sorted({round(r['video_ms'], 5): r for r in rows + native}.values(), key=lambda r: r['video_ms'])
        result = fit_clock(clocks, spans, legacy['segments'])
        if legacy['status'] == 'independently_checked':
            result.update(status=legacy['status'], segments=legacy['segments'],
                          clock_fit_error_ms=legacy['clock_fit_error_ms'], latency_uncertainty_ms=legacy['latency_uncertainty_ms'])
        result.update(map_id=job['map_id'], round_num=job['round_hint'], phase_intervals=spans,
                      decoded_frames=len(rows), same_layout_replay_fully_verified=False,
                      legacy_clock_status=legacy['status'])
        live = [s for s in spans if s['phase'] == 'live']
        starts = [s['start_ms'] for s in live]
        plants = [s['video_ms'] for s in states if s['phase'] == 'live' and s['spike']]
        ends = [s['start_ms'] for s in spans if s['phase'] == 'post_round']
        result['boundary_review'] = [{'kind': kind, 'candidate_video_ms': min(values) if values else None,
                                     'status': 'reference_pending' if values else 'not_observed',
                                     'reviewer': None, 'independent_reference': False}
                                    for kind, values in [('action_start_first_visible', starts), ('plant_first_visible', plants), ('round_end_first_visible', ends)]]
        results[job['key']] = result
    immutable_json(output / 'alignment.json', {'version': spec['version'], 'rounds': results})
    return output


def context(manifest):
    settings = read(assisted.SOURCES)
    sources, rosters, replays = {}, {}, {}
    for mid in manifest['maps']:
        spec = settings['maps'][mid]
        if sha256(manifest['sources'][mid]['video_path']) != manifest['sources'][mid]['video_sha256']:
            raise ValueError('Source video changed since scan')
        snapshot, html = assisted.vlr_snapshot(spec['vlr_url'], assisted.OUTPUT / 'vlr-cache', False)
        vlr = assisted.parse_vlr(html, spec['map_number'], spec['map_name'])
        catalog, replay = assisted.load_replay(mid)
        path = contained(assisted.REPO / 'exports/vct_2026', catalog['rel_path'])
        rosters[mid] = assisted.reconcile_roster(catalog, replay, vlr)
        sources[mid] = {'vlr': snapshot, 'rib_sha256': sha256(path), 'rib_path': str(path),
                        'video': manifest['sources'][mid]}
        replays[mid] = replay
    return settings, sources, rosters, replays


def regression_rows(regression, manifest, jobs):
    """Re-read all frozen native frames; existing name evidence is not re-invented."""
    if regression is None:
        return {}
    regression = Path(regression)
    original = read(regression / 'run-manifest.json')
    if regression.name != store.digest(original)[:20]:
        raise ValueError('Regression manifest changed')
    candidates = read(regression / 'candidates.json')['rows']
    grouped = defaultdict(list)
    readers = {}
    for row in candidates:
        if row['map_id'] not in manifest['maps']:
            continue
        job = next((j for j in jobs if j['map_id'] == row['map_id'] and j['round_hint'] == row['round_num']), None)
        if job is None:
            continue
        if row['asset_id'] != job['asset_id']:
            raise ValueError('Regression source differs from scan')
        if job['map_id'] not in readers:
            readers[job['map_id']] = FullReader(Path(job['dependency']), Path(job['layout']), job['agents'], ocr=False)
        reader = readers[job['map_id']]
        path = contained(regression, row['frame_path'])
        if sha256(path) != row['evidence_files'][row['frame_path']]:
            raise ValueError('Regression frame changed')
        image = cv2.imread(str(path))
        current = reader.read(image, row['video_ms'])
        saved = read(regression / 'observations' / f'{row["id"]}.json')
        if saved != row:
            raise ValueError('Regression candidate differs from saved observation')
        for old, new in zip(row['slots'], current['slots']):
            new['name'] = deepcopy(old['name'])
        current.update(asset_id=row['asset_id'], map_id=row['map_id'], round_hint=row['round_num'],
                       sample_pass='regression_exact_pts', regression_id=row['id'], frame_sha256=sha256(path),
                       frame_path=str(path), original_name_evidence_sha256=sha256(regression / 'observations' / f'{row["id"]}.json'))
        grouped[job['key']].append(current)
    return grouped


def window_for(record, pts):
    mapped = map_time(segments_from(record['segments']), pts)
    if mapped is None:
        return None
    t, error = mapped
    # A fitted center slightly before action zero is not an unknown clock:
    # the complete uncertainty window can span the start, and RIB explicitly
    # stores pre-action states. Keep the full window and the signed estimate.
    if t+error < 0:
        return None
    return {'action_ms': t, 'error_ms': error, 'start_ms': t-error, 'end_ms': t+error,
            'alignment_status': record['status']}


def reviewed_correction(corrections, row, uid):
    for c in corrections['corrections']:
        if uid == c['player_uid'] and all(c[k] == row[k] for k in ('map_id', 'asset_id')) and c['round_num'] == row['round_hint'] and abs(c['video_ms']-row['video_ms']) < .001:
            if c['frame_sha256'] != row.get('frame_sha256'):
                raise ValueError('Correction needs its exact unchanged evidence frame')
            return deepcopy(c)
    return None


def match_rib_kills(events, rnd, alignment, namespace=''):
    rib = [{'event_uid': f'{namespace}:rib-kill:{i}', 'killer_uid': 'rib:'+str(e['actorId']), 'victim_uid': 'rib:'+str(e['targetId']),
            'action_ms': e['t']-rnd['freezetimeEndT'], 'raw': e} for i, e in enumerate(rnd['events']) if e['type'] == 'kill']
    used = set()
    for e in events:
        w = window_for(alignment, e['first_seen_ms'])
        e['association_policy'] = {'display_lookback_ms': 3000, 'uses_total_alignment_window': True,
                                   'is_measured_display_latency': False}
        choices = [r for r in rib if r['event_uid'] not in used and r['killer_uid'] == e['killer_uid'] and r['victim_uid'] == e['victim_uid'] and
                   w and w['start_ms']-3000 <= r['action_ms'] <= w['end_ms']]
        if len(choices) == 1 and e['observations'] >= 2:
            chosen = choices[0]
            used.add(chosen['event_uid'])
            e.update(association='pair_and_time_candidate', rib_event=chosen,
                     display_minus_rib_candidate_ms=w['action_ms']-chosen['action_ms'], independently_verified=False)
        else:
            same_pair = [r for r in rib if r['killer_uid'] == e['killer_uid'] and r['victim_uid'] == e['victim_uid']]
            nearby = [r for r in rib if w and w['start_ms']-3000 <= r['action_ms'] <= w['end_ms']]
            reason = ('identity_ambiguous' if e['identity_status'] != 'bound' else
                      'multiple_pair_time_candidates' if len(choices) > 1 else
                      'insufficient_repeat_evidence' if choices else
                      'time_conflict_candidate' if same_pair and w else
                      'time_unmapped' if not w else
                      'identity_or_missing_event_candidate' if nearby else 'video_only_candidate')
            e.update(association=reason, rib_candidates=same_pair or nearby, independently_verified=False)
    missing = [{**r, 'type': 'rib_only_kill', 'source': 'rib', 'association': 'not_matched_in_video', 'independently_verified': False} for r in rib if r['event_uid'] not in used]
    return events + missing


def merged_round(job, rows, record, roster, rnd, config, aliases, corrections, native=None):
    states = phases(rows, job['round_hint'])
    tracker, kills = LifeTracker(), KillTracker()
    rib_resource_reader = RibResources(rnd)
    managers = Managers(job['round_hint'], roster, rnd['attackerTeam'])
    timeline, differences, resources = [], [], []
    last_resources = {}
    post_started = None
    for row, state in zip(rows, states):
        pts, live = row['video_ms'], state['phase'] == 'live'
        if not live:
            tracker.chains.clear()
        # bind_slots accepts an active-like layout; preround identities are read
        # separately and are not used to assert positive health.
        binding_row = {'layout_status': 'active_hud_candidate' if row['layout'] in ('active', 'preround') else 'layout_unverified',
                       'slots': row['slots']}
        bindings = assisted.bind_slots(binding_row, roster, aliases)
        manager_state = managers.observe(row, state, bindings)
        if state['phase'] == 'post_round' and post_started is None:
            post_started = pts
        kills.observe(pts, row['killfeed'], roster, rnd['attackerTeam'],
                      live or state['phase'] == 'post_round' and pts-post_started <= 2000)
        window = window_for(record, pts)
        slots = []
        for raw, bound in zip(row['slots'], bindings):
            p = bound['player']
            uid = p['player_uid'] if p else None
            rib = assisted.life_at_window(rnd, p['rib_player_id'], window) if p and (live or record['status'] == 'independently_checked') else {
                'value': 'unknown', 'source': None, 'reason': 'identity_unresolved' if not p else 'unverified_video_interval'}
            mismatch = p and raw['agent']['value'] and p['agent'] != raw['agent']['value']
            kill_support = any(e['victim_uid'] == uid and e['observations'] >= 2 and 0 <= pts-e['first_seen_ms'] <= 2000 for e in kills.events)
            video = tracker.observe(uid, p['agent'] if p else None, pts, raw, live, kill_support,
                                    identity_ok=bool(p and not mismatch and p['roster_status'] == 'sources_agree'))
            if video.get('life_segment_id'):
                video['life_segment_id'] = job['key']+':'+video['life_segment_id']
            if video.get('transition'):
                resources.append({'type': 'life_transition_candidate', 'player_uid': uid,
                                  'video_ms': pts, 'transition': video['transition'],
                                  'life_segment_id': video['life_segment_id'], 'source': 'video',
                                  'confidence': None, 'special_state_classification': 'unverified'})
            correction = reviewed_correction(corrections, row, uid) if uid else None
            life = select_life(rib, video, correction)
            if correction:
                life['original_rib'] = rib
                life['reviewed_rib_value'] = correction['expected_rib_value']
            differences_here = []
            rib_resources = rib_resource_reader.at(p['rib_player_id'] if p else None,
                          window if p and (live or record['status'] == 'independently_checked') else None)
            comparisons = {}
            for field in ('health', 'armor', 'credits'):
                visual_value, rib_value = raw[field]['value'], rib_resources[field]['value']
                comparisons[field] = ('unavailable' if visual_value is None or rib_value is None else
                                      'sources_agree' if visual_value == rib_value else 'pending')
                if comparisons[field] == 'pending':
                    differences_here.append({'field': field, 'status': 'pending', 'video': visual_value,
                                             'rib': rib_value, 'reason': 'video_rib_numeric_difference',
                                             'time_window': window})
            if mismatch:
                differences_here.append({'field': 'agent', 'status': 'pending', 'video': raw['agent']['value'], 'rib': p['agent']})
            if bound['method'] in ('duplicate_identity_conflict', 'mixed_team_conflict'):
                differences_here.append({'field': 'identity', 'status': 'pending', 'reason': bound['method']})
            if correction or video['value'] in ('alive', 'dead') and rib['value'] in ('alive', 'dead') and video['value'] != rib['value']:
                differences_here.append({'field': 'life', 'status': 'human_corrected' if correction else 'video_adopted',
                                         'video': correction['value'] if correction else video['value'], 'rib': rib['value'],
                                         'rib_at_original_review': correction['expected_rib_value'] if correction else None,
                                         'correction_id': correction['id'] if correction else None})
            elif rib['value'] == 'dead' and raw['health_bar_evidence']['active_candidate'] and video['value'] == 'unknown':
                life = {'value': 'unknown', 'source': None, 'reason': 'insufficient_video_support_for_rib_conflict'}
                differences_here.append({'field': 'life', 'status': 'pending', 'video': 'active_bar_candidate', 'rib': 'dead'})
            # No frame reload just to compare another ring: use upstream candidates
            # and transfer only the existing per-player denominator calibration.
            calibration = next((s for s in config['slots'] if p and str(s['player_id']) == p['rib_player_id']), None)
            ultimate = deepcopy(raw['ultimate'])
            if calibration:
                ultimate['required'] = calibration['required']
                ultimate['required_source'] = 'existing_video_ring_calibration'
                if ultimate['ready'] is True:
                    ultimate['points'] = ultimate['required']
                if ultimate['points'] is not None and ultimate['points'] > ultimate['required']:
                    differences_here.append({'field': 'ultimate', 'status': 'pending', 'reason': 'points_exceed_required'})
                    ultimate.update(points=None, ready=None)
            if uid and live:
                now = {'ultimate': ultimate['points'], **{k: a['charges'] for k, a in raw['abilities'].items()}}
                old = last_resources.get(uid)
                if old and pts-old[0] <= 500:
                    for field, value in now.items():
                        before = old[1].get(field)
                        if before is not None and value is not None and value < before:
                            resources.append({'type': 'resource_drop_candidate', 'player_uid': uid, 'field': field,
                                              'video_interval_ms': [old[0], pts], 'before': before, 'after': value,
                                              'ability_id': None, 'source': 'video', 'effect_position': None,
                                              'confidence': None, 'reason': 'resource_change_is_not_verified_cast'})
                last_resources[uid] = (pts, now)
            for d in differences_here:
                differences.append({**d, 'video_ms': pts, 'player_uid': uid, 'screen_slot': raw['screen_slot'],
                                    'name': p['name'] if p else None})
            slots.append({'screen_slot': raw['screen_slot'], 'player_uid': uid, 'team_uid': p['team_uid'] if p else None,
                          'name': p['name'] if p else None, 'agent': p['agent'] if p else None,
                          'identity_method': bound['method'], 'life': life, 'rib_life': rib, 'video_life': video,
                          'health': raw['health'], 'armor': raw['armor'], 'credits': raw['credits'],
                          'rib_resources': rib_resources, 'resource_comparisons': comparisons,
                          'ultimate': ultimate, 'abilities': raw['abilities'], 'differences': differences_here,
                          'correction': correction})
        bound_states = {s['player_uid']: s for s in slots if s['player_uid']}
        player_states = []
        for player in roster:
            bound = bound_states.get(player['player_uid'])
            fallback = (assisted.life_at_window(rnd, player['rib_player_id'], window)
                        if record['status'] == 'independently_checked' else
                        {'value': 'unknown', 'source': None, 'reason': 'no_bound_video_identity_or_verified_clock'})
            player_states.append({'player_uid': player['player_uid'], 'team_uid': player['team_uid'],
                                  'name': player['name'], 'agent': player['agent'],
                                  'life': bound['life'] if bound else fallback,
                                  'screen_slot': bound['screen_slot'] if bound else None})
        timeline.append({'video_ms': pts, 'phase': state['phase'], 'phase_reason': state['reason'],
                         'action_window': window, 'regression_id': row.get('regression_id'),
                         'header': row['header'], 'sample_pass': row['sample_pass'], 'slots': slots,
                         'time_management': manager_state, 'player_states': player_states})
    # Refine the display onset only; native killfeed frames are not game-event anchors.
    for event in kills.events:
        event['event_uid'] = job['key']+':'+event['event_uid']
        signature = lambda d: tuple(d[k] for k in ('killer_agent', 'killer_side', 'victim_agent', 'victim_side'))
        expected = signature(event['raw'])
        nearby = [r for r in (native or []) if r.get('killfeed') is not None and
                  event['first_seen_ms']-450 <= r['video_ms'] <= event['first_seen_ms']+100]
        lower = None
        for r in sorted(nearby, key=lambda r: r['video_ms']):
            hits = [d for d in r['killfeed'] if signature(d) == expected]
            if hits:
                event['native_display_onset_interval_ms'] = [lower, r['video_ms']]
                break
            lower = r['video_ms']
    casts = assisted.round_events(job['map_id'], rnd)
    for candidate in resources:
        if candidate['type'] != 'resource_drop_candidate':
            continue
        w = window_for(record, candidate['video_interval_ms'][1])
        candidate['rib_cast_candidates'] = [c['event_uid'] for c in casts if w and
             c['player_uid'] == candidate['player_uid'] and w['start_ms'] <= c['action_ms'] <= w['end_ms']]
        candidate['corroboration_status'] = 'same_player_time_candidates_slot_unverified' if candidate['rib_cast_candidates'] else 'no_rib_corroboration'
    events = match_rib_kills(kills.events, rnd, record, job['key']) + resources + casts
    for event in events:
        if 'event_uid' not in event:
            event['event_uid'] = job['key']+':'+event['type']+':'+store.digest(event)[:16]
    return {'map_id': job['map_id'], 'round_num': job['round_hint'], 'timeline': timeline,
            'events': events, 'differences': differences, 'alignment': record,
            'roster': roster, 'scan_status': 'processed' if rows else 'missing_video'}


def merge(run, alignment=None, corrections_path=assisted.CORRECTIONS, regression=REGRESSION):
    root, manifest, jobs = verified_scan(run)
    alignment = Path(alignment) if alignment else align(root)
    alignment_spec = read(alignment / 'run-manifest.json')
    if alignment.name != store.digest(alignment_spec)[:20] or alignment_spec['scan_manifest_sha256'] != sha256(root / 'run-manifest.json'):
        raise ValueError('Alignment belongs to another scan')
    alignment_data = read(alignment / 'alignment.json')['rounds']
    corrections = assisted.validate_corrections(read(corrections_path))
    settings, sources, rosters, replays = context(manifest)
    if BASELINE.exists():
        original_sources = read(BASELINE / 'run-manifest.json')['sources']
        for mid in {c['map_id'] for c in corrections['corrections']} & sources.keys():
            if sources[mid]['rib_sha256'] != original_sources[mid]['rib_sha256']:
                raise ValueError('Correction source RIB changed; review the correction before reuse')
    spec = {'version': 'post-match-assisted-input-2', 'mode': 'multi_source_assisted', 'independent_reference': False,
            'scan_root': str(root), 'scan_manifest_sha256': sha256(root / 'run-manifest.json'),
            'alignment_sha256': sha256(alignment / 'alignment.json'), 'corrections': corrections,
            'settings': settings, 'sources': sources,
            'regression_sha256': sha256(Path(regression) / 'candidates.json') if regression else None,
            'code': {n: sha256(Path(__file__).with_name(n)) for n in ('hud_full_merge.py', 'hud_full_state.py', 'hud_full_orchestration.py', 'hud_full_review.html', 'hud_full_reader.py', 'hud_assisted.py', 'trajectory_hud_adapter.py', 'trajectory_schema.py')},
            'baseline_sha256': sha256(BASELINE / 'analysis-input.json') if BASELINE.exists() else None}
    output = root / 'analyses' / store.digest(spec)[:20]
    immutable_json(output / 'run-manifest.json', spec)
    extra = regression_rows(regression, manifest, jobs)
    round_files = []
    for job in jobs:
        rows = observations(root, job)
        by_pts = {round(r['video_ms'], 5): r for r in rows}
        for r in extra.get(job['key'], []):
            by_pts[round(r['video_ms'], 5)] = r
        rows = sorted(by_pts.values(), key=lambda r: r['video_ms'])
        mid = job['map_id']
        rnd = next(r for r in replays[mid]['rounds'] if r['roundNum'] == job['round_hint'])
        result = merged_round(job, rows, alignment_data[job['key']], rosters[mid], rnd,
                              manifest['sources'][mid]['config'], settings['name_aliases'], corrections,
                              list(read_jsonl(root / 'rounds' / job['key'] / 'native.jsonl')))
        result['video_url'] = Path(job['video_path']).as_uri()
        result['source_asset_id'] = job['asset_id']
        result['video_sha256'] = manifest['sources'][mid]['video_sha256']
        path = output / 'rounds' / (job['key'] + '.json')
        immutable_json(path, result)
        write_jsonl(path.with_suffix('.events.jsonl'), result['events'])
        write_jsonl(path.with_suffix('.trajectory.jsonl'), (s.model_dump(mode='json') for s in state_frames(result)))
        # Script transport supports file:// without a local server or fetch CORS.
        path.with_suffix('.js').write_text('window.HUD_ROUND=' + json.dumps(result, ensure_ascii=False).replace('<', '\\u003c') + ';', encoding='utf-8')
        round_files.append({'map_id': mid, 'round_num': job['round_hint'], 'path': 'rounds/'+path.name, 'sha256': sha256(path),
                            'events_path': 'rounds/'+path.with_suffix('.events.jsonl').name,
                            'events_sha256': sha256(path.with_suffix('.events.jsonl')),
                            'trajectory_path': 'rounds/'+path.with_suffix('.trajectory.jsonl').name,
                            'trajectory_sha256': sha256(path.with_suffix('.trajectory.jsonl'))})
    payload = {'version': spec['version'], 'mode': spec['mode'], 'independent_reference': False,
               'manifest_sha256': sha256(output / 'run-manifest.json'), 'rosters': rosters,
               'sources': sources, 'rounds': round_files, 'status': 'integration_candidate_reference_pending'}
    validate_v2(payload, output)
    immutable_json(output / 'analysis-input.json', payload)
    report(output)
    return output


def validate_v2(value, root=None):
    if value.get('version') != 'post-match-assisted-input-2' or value.get('mode') != 'multi_source_assisted' or value.get('independent_reference') is not False:
        raise ValueError('Expected assisted v2 input')
    if root is not None and sha256(Path(root) / 'run-manifest.json') != value['manifest_sha256']:
        raise ValueError('Analysis manifest changed')
    seen = set()
    event_ids = set()
    for r in value['rounds']:
        key = (r['map_id'], r['round_num'])
        if key in seen:
            raise ValueError('Duplicate round')
        seen.add(key)
        if root is None:
            continue
        path = contained(root, r['path'])
        if sha256(path) != r['sha256']:
            raise ValueError('Round artifact changed')
        for prefix in ('events', 'trajectory'):
            if sha256(contained(root, r[prefix+'_path'])) != r[prefix+'_sha256']:
                raise ValueError('Derived artifact changed')
        data = read(path)
        for event in data['events']:
            uid = event.get('event_uid')
            if not uid or uid in event_ids:
                raise ValueError('Missing or duplicate event identity')
            event_ids.add(uid)
        previous = -1
        roster = {p['player_uid'] for p in value['rosters'][r['map_id']]}
        for f in data['timeline']:
            t = f['video_ms']
            if not math.isfinite(t) or t <= previous:
                raise ValueError('Duplicate or nonfinite PTS')
            previous = t
            bound = [s['player_uid'] for s in f['slots'] if s['player_uid']]
            if len(bound) != len(set(bound)) or any(uid not in roster for uid in bound):
                raise ValueError('Invalid stable identity')
            for slot in f['slots']:
                if slot['life']['value'] not in ('alive', 'dead', 'unknown'):
                    raise ValueError('Invalid life state')
                if slot['life']['source'] == 'video_temporal':
                    pts = slot['life']['support_pts_ms']
                    if len(set(pts)) < 3 or max(pts)-min(pts) < 400.-1e-5:
                        raise ValueError('Insufficient automatic life evidence')
            states = f.get('player_states', [])
            if len(states) != 10 or {s['player_uid'] for s in states} != roster:
                raise ValueError('Ten stable player states required')
    return value


def report(run):
    root = Path(run)
    manifest = read(root / 'run-manifest.json')
    for name in ('hud_full_merge.py', 'hud_full_review.html'):
        if manifest['code'][name] != sha256(Path(__file__).with_name(name)):
            raise ValueError('Report code changed; merge into a new analysis version instead of replacing old output')
    payload = validate_v2(read(root / 'analysis-input.json'), root)
    summary = {'status': 'integration_candidate_reference_pending', 'rounds': [], 'independent_accuracy': None,
               'reference_status': 'human_reference_pending', 'unknown_reasons': {}, 'module_coverage': {},
               'difference_counts': {}, 'reviewed_correction_ids': [], 'regression': [], 'boundaries': []}
    counts, reasons, differences, corrections = Counter(), Counter(), Counter(), set()
    phase_counts, abstentions, associations = Counter(), defaultdict(Counter), Counter()
    difference_fields, resource_comparisons = Counter(), Counter()
    baseline = read(BASELINE / 'analysis-input.json') if BASELINE.exists() else None
    old = {f['id']: f for f in baseline['hud_states']} if baseline else {}
    for ref in payload['rounds']:
        data = read(root / ref['path'])
        local = Counter()
        for f in data['timeline']:
            counts['frames'] += 1
            phase_counts[f['phase']] += 1
            if f['header'].get('clock', {}).get('value') is not None:
                counts['clock_readings'] += 1
            if f['header'].get('scores', {}).get('value') is not None:
                counts['score_readings'] += 1
            for s in f['slots']:
                counts['slot_opportunities'] += 1
                counts['identity_bound'] += s['player_uid'] is not None
                resource_comparisons.update(f'{field}:{status}' for field, status in s['resource_comparisons'].items())
                local[s['life']['value']] += 1
                if s['life']['value'] == 'unknown':
                    reasons[s['life']['reason']] += 1
                for field in ('health', 'armor', 'credits'):
                    counts[field+'_readings'] += s[field]['value'] is not None
                    if s[field]['value'] is None:
                        abstentions[field][s[field].get('reason') or 'unreadable'] += 1
                counts['ultimate_readings'] += s['ultimate']['points'] is not None
                counts['ability_slot_opportunities'] += len(s['abilities'])
                counts['ability_slot_readings'] += sum(a['charges'] is not None for a in s['abilities'].values())
                counts['video_adopted_states'] += s['life']['source'] == 'video_temporal'
                if s['correction']:
                    corrections.add(s['correction']['id'])
            if f['regression_id']:
                previous = old.get(f['regression_id'])
                summary['regression'].append({'id': f['regression_id'], 'video_ms': f['video_ms'],
                     'old_unknown': sum(s['life']['value'] == 'unknown' for s in previous['slots']) if previous else None,
                     'new_unknown': sum(s['life']['value'] == 'unknown' for s in f['slots']),
                     'changes': [{'screen_slot': s['screen_slot'], 'name': s['name'],
                                  'before': previous['slots'][s['screen_slot']]['life'] if previous else None,
                                  'after': s['life'], 'video_evidence': s['video_life']} for s in f['slots']]})
        differences.update(d['status'] for d in data['differences'])
        difference_fields.update(d['field'] for d in data['differences'])
        associations.update(e['association'] for e in data['events'] if e.get('association'))
        counts.update({'events_'+k: v for k, v in Counter(e['type'] for e in data['events']).items()})
        summary['rounds'].append({'map_id': data['map_id'], 'round_num': data['round_num'], 'frames': len(data['timeline']),
                                  'scan_status': data['scan_status'],
                                  'life_counts': dict(local), 'alignment_status': data['alignment']['status'],
                                  'differences': dict(Counter(d['status'] for d in data['differences']))})
        summary['boundaries'].extend({**b, 'map_id': data['map_id'], 'round_num': data['round_num']} for b in data['alignment']['boundary_review'])
    summary.update(module_coverage=dict(counts), unknown_reasons=dict(reasons), difference_counts=dict(differences),
                   reviewed_correction_ids=sorted(corrections))
    summary['phase_counts'] = dict(phase_counts)
    summary['abstention_reasons'] = {k: dict(v) for k, v in abstentions.items()}
    summary['kill_associations'] = dict(associations)
    summary['difference_fields'] = dict(difference_fields)
    summary['resource_comparisons'] = dict(resource_comparisons)
    summary['module_acceptance'] = {
        name: {'output_count': counts[count], 'opportunities': counts[denominator],
               'coverage': counts[count]/counts[denominator] if counts[denominator] else None,
               'human_reference_count': 0, 'precision': None, 'recall': None, 'numeric_accuracy': None,
               'status': 'candidate_outputs_reference_pending' if counts[count] else 'no_accepted_readings'}
        for name, count, denominator in [('clock', 'clock_readings', 'frames'), ('score', 'score_readings', 'frames'),
            ('identity', 'identity_bound', 'slot_opportunities'), ('health', 'health_readings', 'slot_opportunities'),
            ('armor', 'armor_readings', 'slot_opportunities'), ('economy', 'credits_readings', 'slot_opportunities'),
            ('ultimate', 'ultimate_readings', 'slot_opportunities'),
            ('ability_resources', 'ability_slot_readings', 'ability_slot_opportunities')]}
    summary['module_acceptance']['killfeed'] = {'output_count': counts['events_kill_candidate'],
        'deduplication': 'continuous_episodes_and_row_shifts', 'human_reference_count': 0,
        'precision': None, 'recall': None, 'status': 'candidate_outputs_reference_pending'}
    summary['module_acceptance']['preround'] = {'observed_frames': phase_counts['preround'],
        'human_reference_count': 0, 'status': 'candidate_outputs_reference_pending' if phase_counts['preround'] else 'not_observed'}
    changes = [c for r in summary['regression'] for c in r['changes'] if c['before']]
    summary['regression_summary'] = {'frames': len(summary['regression']),
        'old_unknown': sum(c['before']['value'] == 'unknown' for c in changes),
        'new_unknown': sum(c['after']['value'] == 'unknown' for c in changes),
        'resolved_unknown': sum(c['before']['value'] == 'unknown' and c['after']['value'] != 'unknown' for c in changes),
        'newly_unknown': sum(c['before']['value'] != 'unknown' and c['after']['value'] == 'unknown' for c in changes),
        'still_unknown': sum(c['before']['value'] == 'unknown' and c['after']['value'] == 'unknown' for c in changes),
        'accuracy_change': None}
    summary['alignment_validation'] = {'independent_game_event_anchors': 0,
        'clock_tick_checks_are_independent_event_anchors': False,
        'latency_removed_ms': 0, 'same_layout_replay_exclusion': 'not_fully_verified'}
    scan = Path(read(root / 'run-manifest.json')['scan_root'])
    checkpoints = [read(p) for p in (scan / 'rounds').glob('*/complete.json')]
    summary['performance'] = {'worker_seconds': sum(c['elapsed_seconds'] for c in checkpoints),
                              'base_frames': sum(c['base_frames'] for c in checkpoints),
                              'refined_frames': sum(c['refined_frames'] for c in checkpoints),
                              'native_frames': sum(c['native_frames'] for c in checkpoints),
                              'scan_cache_bytes': sum(p.stat().st_size for p in scan.rglob('*') if p.is_file() and 'analyses' not in p.parts and 'alignments' not in p.parts),
                              'peak_worker_memory_bytes': max((c.get('peak_memory_bytes', 0) for c in checkpoints), default=0) or None,
                              'peak_memory_status': 'sampled_worker_rss_not_aggregate' if all(c.get('peak_memory_bytes') for c in checkpoints) else 'not_measured'}
    immutable_json(root / 'report.json', summary)
    immutable_json(root / 'boundary-review.json', {'version': 'hud-boundary-review-1', 'items': summary['boundaries']})
    lines = ['# 完整地图 HUD 接入报告', '', '状态：候选管线已执行，人工参考和独立准确率待验收。', '',
             f'回合数：{len(summary["rounds"])}；观测帧：{counts["frames"]}；用户修正：{len(corrections)}。', '',
             '| 地图 | 回合 | 观测帧 | 对齐 | 生命未知 |', '|---|---:|---:|---|---:|']
    lines += [f'| {r["map_id"]} | {r["round_num"]} | {r["frames"]} | {r["alignment_status"]} | {r["life_counts"].get("unknown",0)} |' for r in summary['rounds']]
    lines += ['', '模块输出数（不是正确数）：', '', '```json', json.dumps(dict(counts), ensure_ascii=False, indent=2), '```', '',
              '100 帧回归（增加的未知也保留）：', '', '```json', json.dumps(summary['regression_summary'], ensure_ascii=False, indent=2), '```', '',
              '限制：时钟拟合不等于 RIB/转播事件延迟校准；同布局回放排除仍待核验。资源变化不等于施放事件。',
              '经济与姓名 OCR 当前在布局切换或每 10 秒抽取；并非每个 5 fps 时刻都有数值，未抽取位置显式为空。',
              '买枪阶段、加时与左右槽位保留各自证据；未核验技能槽不会转换成具名施放事件。',
              '人工边界核验清单见 boundary-review.json；100 帧逐槽位回归见 report.json 的 regression。', '']
    (root / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    template = Path(__file__).with_name('hud_full_review.html').read_text(encoding='utf-8')
    data = {'input': payload, 'summary': summary}
    (root / 'review.html').write_text(template.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')), encoding='utf-8')
    return root
