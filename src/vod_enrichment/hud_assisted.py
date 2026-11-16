"""Post-match VLR + RIB + video reconciliation, separate from independent scoring."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from difflib import SequenceMatcher
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import urllib.request
from urllib.parse import urljoin

import cv2

from . import rings, store
from .alignment import map_time, segments_from
from .replay import REPO, load_replay
from .trajectory_stage0 import contained, immutable_json, local_url, read, sha256

SOURCES = Path(__file__).with_name('hud_sources.json')
CORRECTIONS = Path(__file__).with_name('hud_corrections.json')
OUTPUT = store.ROOT / 'trajectory' / 'assisted'


def normalized(value):
    return ''.join(c for c in str(value).casefold() if c.isalnum())


class Node:
    def __init__(self, tag='', attrs=()):
        self.tag, self.attrs, self.children, self.parts = tag, dict(attrs), [], []

    def find(self, *, cls=None, tag=None):
        result = []
        for node in self.children:
            if (cls is None or cls in node.attrs.get('class', '').split()) and (tag is None or tag == node.tag):
                result.append(node)
            result.extend(node.find(cls=cls, tag=tag))
        return result

    def text(self):
        return ' '.join(' '.join(p.text() if isinstance(p, Node) else p for p in self.parts).split())


class Document(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.root = Node()
        self.stack = [self.root]
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)
        self.stack[-1].parts.append(node)
        if tag not in {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for i in range(len(self.stack)-1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_data(self, text):
        self.stack[-1].parts.append(text)


def parse_vlr(text, map_number, map_name):
    doc = Document(text).root
    games = [g for g in doc.find(cls='vm-stats-game') if g.attrs.get('data-game-id') not in (None, 'all')]
    if not 1 <= map_number <= len(games):
        raise ValueError('Requested map missing from VLR page')
    game = games[map_number-1]
    headers = game.find(cls='vm-stats-game-header')
    if len(headers) != 1:
        raise ValueError('Unsupported VLR map header')
    header = headers[0]
    names = header.find(cls='map-name')
    actual_map = names[0].text().split()[0].casefold() if names else None
    if actual_map != map_name.casefold():
        raise ValueError(f'VLR map mismatch: {actual_map} != {map_name}')
    teams = [n.text() for n in header.find(cls='team-name')]
    scores = [int(n.text()) for n in header.find(cls='score')]
    tables = game.find(cls='ovw-table')
    if len(teams) != 2 or len(scores) != 2 or len(tables) != 2:
        raise ValueError('Unsupported VLR roster layout; do not fall back to all-map roster')
    roster = []
    for team, table in zip(teams, tables):
        players = []
        for row in table.find(cls='ovw-row'):
            names = row.find(cls='ovw-player-name')
            if not names:
                continue
            agents = [i.attrs.get('alt') for c in row.find(cls='mod-agents') for i in c.find(tag='img')]
            links = [a.attrs['href'] for a in row.find(tag='a') if a.attrs.get('href', '').startswith('/player/')]
            if len(names) != 1 or len(agents) != 1 or len(links) != 1:
                raise ValueError('Ambiguous map-specific VLR player')
            players.append({'name': names[0].text(), 'agent': agents[0].casefold(), 'team_name': team,
                            'vlr_player_id': links[0].split('/')[2], 'vlr_player_url': 'https://www.vlr.gg' + links[0]})
        if len(players) != 5:
            raise ValueError('VLR map must contain five players per team')
        roster.extend(players)
    if len({p['vlr_player_id'] for p in roster}) != 10:
        raise ValueError('Duplicate VLR player')
    patch = re.search(r'Patch\s+(\d+\.\d+)', doc.text())
    return {'map_name': actual_map, 'map_number': map_number, 'vlr_game_id': game.attrs['data-game-id'],
            'teams': teams, 'scores': scores, 'patch': patch[1] if patch else None, 'roster': roster}


def vlr_snapshot(url, cache, refresh=False):
    if not re.fullmatch(r'https://www\.vlr\.gg/\d+/[a-zA-Z0-9-]+', url):
        raise ValueError('Expected a specific VLR match URL')
    index = cache / (url.split('/')[3] + '.json')
    if index.exists() and not refresh:
        result = read(index)
        path = contained(cache, result['html_path'])
        if result['url'] != url or sha256(path) != result['sha256']:
            raise ValueError('Cached VLR source changed')
        return result, path.read_text(encoding='utf-8')
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (local post-match analysis)'})
    with urllib.request.urlopen(request, timeout=30) as response:
        content = response.read()
    import hashlib
    digest = hashlib.sha256(content).hexdigest()
    path = cache / (digest + '.html')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if sha256(path) != digest:
            raise ValueError('VLR snapshot was modified')
    else:
        path.write_bytes(content)
    result = {'url': url, 'html_path': path.name, 'sha256': digest, 'fetched_at': datetime.now(timezone.utc).isoformat()}
    store.atomic_json(index, result)
    return result, content.decode('utf-8')


def reconcile_roster(catalog, replay, vlr):
    if normalized(replay['map']) != normalized(vlr['map_name']) or catalog['map_number'] != vlr['map_number']:
        raise ValueError('RIB/VLR map association mismatch')
    if {normalized(t) for t in catalog['teams']} != {normalized(t) for t in vlr['teams']}:
        raise ValueError('RIB/VLR teams differ')
    score = Counter(r['winner'] for r in replay['rounds'])
    for team, n in zip(vlr['teams'], vlr['scores']):
        rib_team = 'AB'[[normalized(t) for t in catalog['teams']].index(normalized(team))]
        if score[rib_team] != n:
            raise ValueError('RIB/VLR map score differs')
    players = []
    for pid, value in replay['roster'].items():
        team = catalog['teams'][0 if value['team'] == 'A' else 1]
        matches = [p for p in vlr['roster'] if normalized(p['name']) == normalized(value['name']) and normalized(p['team_name']) == normalized(team)]
        match = matches[0] if len(matches) == 1 else None
        rib_agent = replay['agents'].get(pid)
        agreed = match is not None and normalized(match['agent']) == normalized(rib_agent)
        players.append({'player_uid': 'rib:' + pid, 'rib_player_id': pid, 'name': value['name'],
                        'team_uid': f'series:{catalog["series_id"]}:team:{value["team"]}', 'rib_team': value['team'],
                        'team_name': team, 'agent': rib_agent if agreed else None,
                        'roster_status': 'sources_agree' if agreed else 'source_conflict',
                        'rib_agent': rib_agent, 'vlr': match})
    if len(players) != 10 or len({p['player_uid'] for p in players}) != 10:
        raise ValueError('RIB roster must contain ten distinct players')
    return players


def bind_slots(row, roster, aliases):
    """Exact/explicit alias first; OCR typo requires both team and agent evidence."""
    bindings = []
    for slot in row['slots']:
        name = normalized(slot['name']['value'] or '')
        alias = aliases.get(name)
        search = normalized(alias['canonical']) if alias else name
        matches = [p for p in roster if search and normalized(p['name']) == search]
        p = matches[0] if len(matches) == 1 and row['layout_status'] == 'active_hud_candidate' else None
        bindings.append({'player': p, 'method': ('documented_alias' if alias else 'name_exact') if p else None,
                         'alias_evidence': alias['evidence'] if p and alias else None})
    for side in ('left', 'right'):
        indexes = [i for i, slot in enumerate(row['slots']) if slot['screen_side'] == side]
        counts = Counter(bindings[i]['player']['team_uid'] for i in indexes if bindings[i]['player'])
        if len(counts) != 1 or next(iter(counts.values()), 0) < 3:
            continue
        team = next(iter(counts))
        used = {b['player']['player_uid'] for b in bindings if b['player']}
        for i in indexes:
            slot = row['slots'][i]
            if bindings[i]['player'] or not slot['name']['value'] or not slot['agent']['value']:
                continue
            possible = [p for p in roster if p['team_uid'] == team and p['player_uid'] not in used
                        and p['agent'] == slot['agent']['value']
                        and SequenceMatcher(None, normalized(slot['name']['value']), normalized(p['name'])).ratio() >= .8]
            if len(possible) == 1:
                bindings[i] = {'player': possible[0], 'method': 'ocr_typo_team_agent_agree', 'alias_evidence': None}
                used.add(possible[0]['player_uid'])
    counts = Counter(b['player']['player_uid'] for b in bindings if b['player'])
    for i, b in enumerate(bindings):
        if b['player'] and counts[b['player']['player_uid']] > 1:
            bindings[i] = {'player': None, 'method': 'duplicate_identity_conflict', 'alias_evidence': None}
    # Mixed teams in one screen side signal a layout/identity problem, not a team swap.
    for side in ('left', 'right'):
        ix = [i for i, s in enumerate(row['slots']) if s['screen_side'] == side]
        teams = {bindings[i]['player']['team_uid'] for i in ix if bindings[i]['player']}
        if len(teams) > 1:
            for i in ix:
                bindings[i] = {'player': None, 'method': 'mixed_team_conflict', 'alias_evidence': None}
    return bindings


def action_window(config, row):
    rnd = next((r for r in config['rounds'] if r['round_num'] == row['round_num']), None)
    if not rnd or row['layout_status'] != 'active_hud_candidate':
        return None
    mapped = map_time(segments_from(rnd['segments']), row['video_ms'])
    if not mapped or not 0 <= mapped[0] <= rnd['action_end_ms']:
        return None
    t, error = mapped
    return {'action_ms': t, 'error_ms': error, 'start_ms': max(0, t-error),
            'end_ms': min(rnd['action_end_ms'], t+error),
            'alignment_status': rnd.get('alignment_status', 'unverified')}


def life_at_window(round_data, pid, window):
    if window is None:
        return {'value': 'unknown', 'reason': 'unmapped_video_time', 'source': 'rib'}
    freeze = round_data['freezetimeEndT']
    observations = [(s['t']-freeze, 0, s['alive']) for s in round_data.get('playerStates', {}).get(pid, []) if isinstance(s.get('alive'), bool)]
    observations += [(e['t']-freeze, 1, False) for e in round_data['events'] if e['type'] == 'kill' and str(e['targetId']) == pid]
    state, changes = None, []
    for t, _, alive in sorted(observations):
        if t <= window['start_ms']:
            state = alive
        elif t <= window['end_ms']:
            if state is None or state != alive:
                changes.append(t)
            state = alive if not changes else state
    if changes or state is None:
        return {'value': 'unknown', 'reason': 'life_transition_in_alignment_window' if changes else 'missing_rib_state', 'source': 'rib'}
    return {'value': 'alive' if state else 'dead', 'reason': None, 'source': 'rib', 'time_window': window}


def merge_ultimate(slot, binding, config, frame):
    result = {'points': slot['ultimate']['points'], 'required': None, 'ready': slot['ultimate']['ready'],
              'status': 'hud_only', 'confidence': None, 'sources': ['valoscribe'], 'conflicts': [], 'ring_observation': None}
    p = binding['player']
    if p is None or p['roster_status'] != 'sources_agree':
        return result
    known = [r for r in config['slots'] if str(r['player_id']) == p['rib_player_id']]
    if len(known) != 1:
        return result
    ring = known[0]
    result.update(required=ring['required'], required_source={'kind': 'existing_video_ring_calibration',
                  'video_ms': config['calibration_video_ms'], 'calibration_score': ring['calibration_score']},
                  status='calibration_assisted_candidate')
    result['sources'].append('existing_video_ring_calibration')
    index = slot['screen_slot']
    # Reuse ring geometry only when this observed identity occupies its calibrated slot.
    # Otherwise denominator may still transfer within this map; geometry does not.
    if index < len(config['slots']) and str(config['slots'][index]['player_id']) == p['rib_player_id'] and slot['card_status'] == 'active_bar_candidate':
        visual = rings.read_ring(frame, ring, check_name=False)
        result['ring_observation'] = visual
        if visual:
            result['sources'].append('ring_detector')
            if result['points'] is not None and result['points'] != visual['points']:
                result['conflicts'].append('detectors_disagree_on_points')
            if result['ready'] is not None and result['ready'] != visual['ready']:
                result['conflicts'].append('detectors_disagree_on_ready')
            if not result['conflicts']:
                result.update(points=visual['points'], ready=visual['ready'])
    if result['ready'] is True and not result['conflicts']:
        result['points'] = result['required']
    if result['points'] is not None and result['points'] > result['required']:
        result['conflicts'].append('points_exceed_calibrated_requirement')
    if result['conflicts']:
        result.update(points=None, ready=None, status='conflict')
    return result


def round_events(mid, rnd):
    return [{'event_uid': f'rib:{mid}:r{rnd["roundNum"]}:e{i}', 'round_num': rnd['roundNum'],
             'action_ms': e['t']-rnd['freezetimeEndT'], 'source': 'rib', 'type': 'ability_cast',
             'player_uid': 'rib:' + str(e['actorId']), 'ability_id': e['ability'],
             'cast_pos_rib': e.get('pos'), 'effect_position': None, 'video_verified': False}
            for i, e in enumerate(rnd['events']) if e['type'] == 'ability']


def event_video_window(action_ms, config, round_num):
    rnd = next((r for r in config['rounds'] if r['round_num'] == round_num), None)
    if not rnd:
        return None
    for s in segments_from(rnd['segments']):
        if s.kind == 'live' and s.action_start_ms <= action_ms < s.action_end_ms:
            scale = (s.video_end_ms-s.video_start_ms)/(s.action_end_ms-s.action_start_ms)
            center = s.video_start_ms + (action_ms-s.action_start_ms)*scale
            return {'center_video_ms': center, 'start_video_ms': max(s.video_start_ms, center-s.error_ms*scale),
                    'end_video_ms': min(s.video_end_ms, center+s.error_ms*scale),
                    'alignment_status': rnd.get('alignment_status', 'unverified'), 'video_verified': False}
    return None


def validate_input(value):
    """Consumers load this assisted contract explicitly, not as video-only truth."""
    if value.get('version') != 'post-match-assisted-input-1' or value.get('mode') != 'multi_source_assisted' or value.get('independent_reference') is not False:
        raise ValueError('Expected post-match assisted input, not independent reference')
    roster_ids = {}
    for mid, players in value['rosters'].items():
        ids = {p['player_uid']: p for p in players}
        if len(players) != 10 or len(ids) != 10 or sorted(Counter(p['team_uid'] for p in players).values()) != [5, 5]:
            raise ValueError('Assisted roster must have ten unique players and two teams')
        roster_ids[mid] = ids
    seen = set()
    for frame in value['hud_states']:
        key = (frame['asset_id'], frame['video_ms'])
        if key in seen:
            raise ValueError('Duplicate HUD PTS')
        seen.add(key)
        ids = roster_ids[frame['map_id']]
        bound = [s['player_uid'] for s in frame['slots'] if s['player_uid']]
        if len(set(bound)) != len(bound) or any(p not in ids for p in bound):
            raise ValueError('Duplicate or unknown HUD identity')
        if len(frame['slots']) != 10 or {s['screen_slot'] for s in frame['slots']} != set(range(10)):
            raise ValueError('Assisted frame requires ten distinct slots')
        for slot in frame['slots']:
            if slot['player_uid'] and slot['team_uid'] != ids[slot['player_uid']]['team_uid']:
                raise ValueError('HUD player/team mismatch')
            if not slot['player_uid'] and any(slot[k] is not None for k in ('team_uid', 'name', 'agent')):
                raise ValueError('Unbound HUD identity cannot carry roster attribution')
            ult = slot['ultimate']
            invalid_points = ult['points'] is not None and (ult['points'] < 0 or (ult['required'] is not None and ult['points'] > ult['required']))
            if ult['confidence'] is not None or invalid_points:
                raise ValueError('Invalid or uncalibrated ultimate value')
    return value


def load_assisted_input(path):
    value = read(path)
    if value.get('version') == 'post-match-assisted-input-2':
        from .hud_full_merge import validate_v2
        return validate_v2(value, Path(path).parent)
    return validate_input(value)


def validate_corrections(document):
    if document.get('version') != 'hud-assisted-corrections-1':
        raise ValueError('Unsupported HUD corrections version')
    seen, targets = set(), set()
    for c in document['corrections']:
        key = (c['map_id'], c['round_num'], c['asset_id'], c['video_ms'], c['player_uid'], c['field'])
        if c['id'] in seen or key in targets:
            raise ValueError('Duplicate HUD correction')
        seen.add(c['id'])
        targets.add(key)
        if (c['field'] != 'life' or c['value'] not in ('alive', 'dead') or
                c['expected_rib_value'] not in ('alive', 'dead', 'unknown') or
                not math.isfinite(c['video_ms']) or c['scope'] != 'exact_video_frame_and_player' or
                c['independent_reference'] is not False or not c['reviewed_by'] or not c['reason'] or
                not c['authorization'] or not re.fullmatch('[0-9a-f]{64}', c['frame_sha256'])):
            raise ValueError('Invalid HUD correction scope or provenance')
    return document


def apply_life_correction(row, player, rib_life, life, reasons, document):
    """A reviewed frame must never silently become a round-wide override."""
    if player is None:
        return life, reasons, None
    for c in document['corrections']:
        if (c['player_uid'] != player['player_uid'] or
                any(c[k] != row[k] for k in ('map_id', 'round_num', 'asset_id')) or
                abs(c['video_ms'] - row['video_ms']) > .001):
            continue
        if row['evidence_files'][row['frame_path']] != c['frame_sha256']:
            raise ValueError('Reviewed correction evidence changed')
        if rib_life['value'] != c['expected_rib_value']:
            raise ValueError('Reviewed correction RIB state changed; review again')
        resolved = [r for r in reasons if r == 'rib_dead_hud_active_conflict']
        resolution = {**deepcopy(c), 'frame_id': row['id'], 'resolved_reasons': resolved,
                      'rib_original': deepcopy(rib_life), 'previous_merged': deepcopy(life)}
        return ({'value': c['value'], 'reason': c['reason'], 'source': 'user_reviewed_video',
                 'correction_id': c['id']}, [r for r in reasons if r not in resolved], resolution)
    return life, reasons, None


def run(hud_run, source_config=SOURCES, output=OUTPUT, refresh=False, repo=REPO, corrections_path=CORRECTIONS):
    hud_run, output = Path(hud_run).resolve(), Path(output).resolve()
    candidates, old_manifest = read(hud_run / 'candidates.json'), read(hud_run / 'run-manifest.json')
    if hud_run.name != store.digest(old_manifest)[:20]:
        raise ValueError('HUD run identity changed')
    settings = read(source_config)
    corrections = validate_corrections(read(corrections_path))
    source_records, rosters, replays, configs = {}, {}, {}, {}
    for mid in sorted({r['map_id'] for r in candidates['rows']}):
        if mid.split('-')[0] == '272':
            raise ValueError('Holdout excluded from development integration')
        spec = settings['maps'][mid]
        snapshot, html = vlr_snapshot(spec['vlr_url'], output / 'vlr-cache', refresh)
        vlr = parse_vlr(html, spec['map_number'], spec['map_name'])
        catalog, replay = load_replay(mid, repo)
        replay_path = contained(repo / 'exports/vct_2026', catalog['rel_path'])
        config_path = repo / 'exports/vod_enrichment/configs' / f'{mid}.json'
        config = read(config_path)
        rosters[mid] = reconcile_roster(catalog, replay, vlr)
        source_records[mid] = {'vlr': snapshot, 'vlr_parsed': vlr, 'rib_path': str(replay_path), 'rib_sha256': sha256(replay_path),
                               'config_sha256': sha256(config_path), 'rib_source_url': catalog['source_url']}
        replays[mid], configs[mid] = replay, config
    manifest = {'version': 'hud-assisted-1', 'mode': 'multi_source_assisted', 'purpose': 'post_match_analysis',
                'hud_run_id': hud_run.name, 'hud_manifest_sha256': sha256(hud_run / 'run-manifest.json'),
                'candidates_sha256': sha256(hud_run / 'candidates.json'), 'settings': settings, 'sources': source_records,
                'corrections': corrections,
                'code': {n: sha256(Path(__file__).with_name(n)) for n in ('hud_assisted.py', 'hud_assisted.html', 'rings.py', 'alignment.py', 'replay.py')},
                'independent_reference': False, 'source_agreement_is_not_accuracy': True}
    root = output / store.digest(manifest)[:20]
    immutable_json(root / 'run-manifest.json', manifest)
    frames, events, conflicts, resolutions = [], {}, [], []
    for row in candidates['rows']:
        if row['manifest_sha256'] != manifest['hud_manifest_sha256'] or row['asset_id'] != configs[row['map_id']]['video']['asset_id']:
            raise ValueError('HUD observation belongs to another source')
        if read(hud_run / 'observations' / f'{row["id"]}.json') != row:
            raise ValueError('HUD observation differs from saved source')
        for path, digest in row['evidence_files'].items():
            if sha256(contained(hud_run, path)) != digest:
                raise ValueError('HUD evidence changed')
        mid = row['map_id']
        frame = cv2.imread(str(contained(hud_run, row['frame_path'])))
        binding = bind_slots(row, rosters[mid], settings['name_aliases'])
        config = configs[mid]
        window = action_window(config, row)
        rnd = next(r for r in replays[mid]['rounds'] if r['roundNum'] == row['round_num'])
        events[f'{mid}:r{row["round_num"]}'] = [
            {**e, 'video_window_candidate': event_video_window(e['action_ms'], config, row['round_num'])}
            for e in round_events(mid, rnd)]
        slots = []
        for raw, bound in zip(row['slots'], binding):
            p = bound['player']
            reasons = []
            if bound['method'] in ('duplicate_identity_conflict', 'mixed_team_conflict'):
                reasons.append(bound['method'])
            if p and p['roster_status'] != 'sources_agree':
                reasons.append('vlr_rib_roster_conflict')
            if p and p['agent'] and raw['agent']['value'] and p['agent'] != raw['agent']['value']:
                reasons.append('hud_roster_agent_conflict')
            ult = merge_ultimate(raw, bound, config, frame)
            reasons.extend(ult['conflicts'])
            life = life_at_window(rnd, p['rib_player_id'], window) if p else {'value': 'unknown', 'reason': 'unbound_identity', 'source': None}
            rib_life = deepcopy(life)
            if life['value'] == 'dead' and raw['card_status'] == 'active_bar_candidate':
                reasons.append('rib_dead_hud_active_conflict')
                life = {**life, 'value': 'unknown', 'reason': reasons[-1]}
            detected_reasons = list(reasons)
            life, reasons, resolution = apply_life_correction(row, p, rib_life, life, reasons, corrections)
            if resolution:
                resolutions.append(resolution)
            slot = {'screen_slot': raw['screen_slot'], 'screen_side': raw['screen_side'],
                    'player_uid': p['player_uid'] if p else None, 'team_uid': p['team_uid'] if p else None,
                    'name': p['name'] if p else None, 'team_name': p['team_name'] if p else None,
                    'agent': p['agent'] if p and not any('agent_conflict' in x for x in reasons) else None,
                    'identity_method': bound['method'], 'alias_evidence': bound['alias_evidence'],
                    'agent_source': 'vlr_rib_map_roster' if p and p['agent'] else None,
                    'life': life, 'rib_life': rib_life, 'life_resolution': resolution,
                    'detected_conflicts': detected_reasons, 'ultimate': ult, 'raw_hud': deepcopy(raw), 'conflicts': reasons,
                    'image_url': local_url(contained(hud_run, raw['image_path']), root)}
            if reasons:
                conflicts.append({'frame_id': row['id'], 'screen_slot': raw['screen_slot'], 'reasons': reasons})
            slots.append(slot)
        frames.append({'id': row['id'], 'map_id': mid, 'round_num': row['round_num'], 'video_ms': row['video_ms'],
                       'asset_id': row['asset_id'], 'layout_status': row['layout_status'], 'action_window': window, 'slots': slots,
                       'frame_url': local_url(contained(hud_run, row['frame_path']), root),
                       'video_url': urljoin(hud_run.as_uri() + '/', row['source_video_url'])})
    report = {'status': 'assisted_analysis_available_with_gaps', 'independent_accuracy': None, 'sources': {},
              'frames': len(frames), 'applied_corrections': len(resolutions),
              'unapplied_correction_ids': [c['id'] for c in corrections['corrections'] if c['id'] not in {r['id'] for r in resolutions}],
              'unresolved_reasons': dict(Counter(r for c in conflicts for r in c['reasons']))}
    for mid, roster in rosters.items():
        source_frames = [r for r in frames if r['map_id'] == mid]
        slots = [s for r in frames if r['map_id'] == mid for s in r['slots']]
        report['sources'][mid] = {'roster_agreed': sum(p['roster_status'] == 'sources_agree' for p in roster),
                                  'frames': len(source_frames),
                                  'rounds': sorted({r['round_num'] for r in source_frames}),
                                  'layout_status': dict(Counter(r['layout_status'] for r in source_frames)),
                                  'slots': len(slots), 'bound': sum(s['player_uid'] is not None for s in slots),
                                  'agent_available': sum(s['agent'] is not None for s in slots),
                                  'agent_filled_from_roster': sum(s['agent'] is not None and s['raw_hud']['agent']['value'] is None for s in slots),
                                  'ultimate_with_denominator': sum(s['ultimate']['points'] is not None and s['ultimate']['required'] is not None for s in slots),
                                  'life_known': sum(s['life']['value'] != 'unknown' for s in slots),
                                  'conflict_slots': sum(bool(s['conflicts']) for s in slots),
                                  'detected_conflict_slots': sum(bool(s['detected_conflicts']) for s in slots),
                                  'reviewed_corrections': sum(s['life_resolution'] is not None for s in slots),
                                  'unknown_life_slots': sum(s['life']['value'] == 'unknown' for s in slots),
                                  'unknown_life_reasons': dict(Counter(s['life']['reason'] for s in slots if s['life']['value'] == 'unknown')),
                                  'binding_methods': dict(Counter(s['identity_method'] or 'unresolved' for s in slots))}
    payload = {'version': 'post-match-assisted-input-1', 'mode': 'multi_source_assisted', 'independent_reference': False,
               'manifest_sha256': sha256(root / 'run-manifest.json'),
               'sources': source_records, 'rosters': rosters, 'hud_states': frames, 'rib_ability_casts': events,
               'conflicts': conflicts, 'resolutions': resolutions, 'report': report}
    validate_input(payload)
    immutable_json(root / 'analysis-input.json', payload)
    immutable_json(root / 'report.json', report)
    page = Path(__file__).with_name('hud_assisted.html').read_text(encoding='utf-8')
    (root / 'review.html').write_text(page.replace('__DATA__', json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c')), encoding='utf-8')
    lines = ['# HUD 扩展冲突检查', '', f'运行：`{root.name}`；输入候选：`{hud_run.name}`。', '',
             f'检查 {len(frames)} 帧；人工修正 {len(resolutions)} 条；待核对 {len(conflicts)} 个槽位。', '',
             '字段一致不等于准确率，未知不计为一致。人工修正仅作用于已确认的源帧及选手，RIB 原值保持可追溯。', '',
             '| 地图 | 帧 | 身份绑定/槽位 | 生命未知 | 待核对 | 已修正 |', '|---|---:|---:|---:|---:|---:|']
    for mid, s in report['sources'].items():
        lines.append(f'| {mid} | {s["frames"]} | {s["bound"]}/{s["slots"]} | {s["unknown_life_slots"]} | {s["conflict_slots"]} | {s["reviewed_corrections"]} |')
    lines += ['', '## 待核对', '', '| 源帧 | 回合 | 视频秒 | 选手 | 原因 |', '|---|---:|---:|---|---|']
    for c in conflicts:
        f = next(f for f in frames if f['id'] == c['frame_id'])
        slot = next(s for s in f['slots'] if s['screen_slot'] == c['screen_slot'])
        lines.append(f'| [{f["id"]}]({f["video_url"]}) | {f["round_num"]} | {f["video_ms"]/1000:.3f} | {slot["name"] or "未知"} | {", ".join(c["reasons"])} |')
    lines += ['', '## 已确认修正', '']
    lines += [f'- {r["frame_id"]} / {r["player_uid"]}：{r["reason"]}（RIB 原值 {r["rib_original"]["value"]}，采用 {r["value"]}）' for r in resolutions]
    lines += ['', '未实施精确时钟标定或全场连续事件验收；±1500 ms 为原配置容差，不是实测上界。', '']
    (root / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    return root, report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hud-run', type=Path, required=True)
    parser.add_argument('--sources', type=Path, default=SOURCES)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--refresh-vlr', action='store_true')
    parser.add_argument('--corrections', type=Path, default=CORRECTIONS)
    args = parser.parse_args()
    root, report = run(args.hud_run, args.sources, args.output, args.refresh_vlr, corrections_path=args.corrections)
    print(json.dumps({'run': str(root), 'report': report}, ensure_ascii=False, indent=2))
