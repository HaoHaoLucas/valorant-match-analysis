"""Build and apply assisted-frame candidates without touching frozen references.

The sidecar contains RIB projection cues, identity pairings and HUD/RIB life evidence.
It is auxiliary input for the human reviewer, never a reference or a stage-0
completion signal.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .agent_names import agent_key
from src.team_analysis.minimap import rib_to_broadcast_plot

from . import store, trajectory_stage0 as stage
from .alignment import map_time, segments_from
from .attribution_features import inverse_points
from .hud_assisted import life_at_window
from .replay import context, load_replay

VERSION = 'trajectory-assisted-hints-1'
RIB_BOX_SIZE_PX = 18.0
FULL_ROOT = store.ROOT / 'trajectory' / 'full'


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')


def _read(path: Path):
    return stage.read(path)


def _sha256(path: Path) -> str:
    return stage.sha256(path)


def _norm(value) -> str:
    return ''.join(str(value or '').casefold().split())


def _percentile(values: list[float], fraction: float):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def _nearest_frame(timeline: list[dict], video_ms: float):
    if not timeline:
        return None, None
    times = [row['video_ms'] for row in timeline]
    index = bisect.bisect_left(times, video_ms)
    choices = [i for i in (index - 1, index) if 0 <= i < len(times)]
    chosen = min(choices, key=lambda i: abs(times[i] - video_ms))
    return timeline[chosen], timeline[chosen]['video_ms'] - video_ms


def _action_window(round_data: dict, video_ms: float):
    alignment = round_data.get('alignment') or {}
    try:
        segments = segments_from(alignment.get('segments') or [])
    except ValueError:
        return None, 'invalid_alignment'
    mapped = map_time(segments, video_ms)
    if mapped is None:
        return None, 'not_in_live_alignment'
    action_ms, error_ms = mapped
    return {'action_ms': action_ms, 'error_ms': error_ms,
            'start_ms': max(0.0, action_ms - error_ms),
            'end_ms': action_ms + error_ms,
            'alignment_status': alignment.get('status') or 'unverified'}, None


def _interval_contains(rows: list[dict], video_ms: float) -> bool:
    for row in rows or []:
        start = row.get('start_video_ms')
        end = row.get('end_video_ms')
        if start is None:
            continue
        if end is None or start <= video_ms < end:
            return True
    return False


def _summarize_video_life(value: dict | None) -> dict:
    if not value:
        return {'value': 'unknown', 'source': None, 'reason': 'no_video_observation'}
    support = value.get('support_pts_ms') or []
    return {'value': value.get('value', 'unknown'), 'source': value.get('source'),
            'reason': value.get('reason'), 'support_count': len(support),
            'first_support_ms': support[0] if support else None,
            'last_support_ms': support[-1] if support else None,
            'life_segment_id': value.get('life_segment_id'),
            'transition': value.get('transition')}


def _summarize_rib_life(value: dict | None) -> dict:
    if not value:
        return {'value': 'unknown', 'source': 'rib', 'reason': 'unmapped_video_time'}
    return {'value': value.get('value', 'unknown'), 'source': 'rib',
            'reason': value.get('reason'), 'time_window': value.get('time_window')}


def _find_hud_analysis(batch: Path, explicit: Path | None = None):
    manifest = _read(batch / 'run-manifest.json')
    wanted = {row['map_id']: row['asset_id'] for row in manifest['sources']}
    candidates = []
    paths = [explicit] if explicit else sorted(FULL_ROOT.glob('*/analyses/*/run-manifest.json'))
    for path in paths:
        path = Path(path).resolve()
        if path.is_file():
            manifest_path = path
            root = path.parent
        else:
            root = path
            manifest_path = root / 'run-manifest.json'
        if not manifest_path.is_file() or not (root / 'analysis-input.json').is_file():
            continue
        try:
            analysis = _read(manifest_path)
            analysis_input = _read(root / 'analysis-input.json')
        except (OSError, ValueError):
            continue
        if analysis.get('version') != 'post-match-assisted-input-2':
            continue
        sources = analysis.get('sources') or {}
        if set(sources) != set(wanted):
            continue
        matched = True
        for mid, asset_id in wanted.items():
            try:
                source_asset = sources[mid]['video']['config']['video']['asset_id']
            except (KeyError, TypeError):
                matched = False
                break
            if source_asset != asset_id:
                matched = False
                break
        if not matched:
            continue
        rounds = {}
        for row in analysis_input.get('rounds') or []:
            key = f'{row.get("map_id")}-r{int(row.get("round_num")):03d}'
            path_round = root / row.get('path', '')
            if not path_round.is_file():
                matched = False
                break
            rounds[key] = path_round
        if not matched or set(rounds) != {f'{mid}-r{num:03d}' for mid in wanted for num in (2, 13, 17)}:
            continue
        candidates.append({'root': root, 'manifest_path': manifest_path,
                            'manifest': analysis, 'analysis_input': analysis_input,
                            'rounds': rounds, 'mtime_ns': root.stat().st_mtime_ns})
    if not candidates:
        raise ValueError('No complete six-round HUD analysis matches this batch')
    return max(candidates, key=lambda item: item['mtime_ns'])


class _Context:
    def __init__(self, batch: Path, analysis: dict):
        self.batch = Path(batch).resolve()
        self.analysis = analysis
        self.manifest = _read(self.batch / 'run-manifest.json')
        self.selection = _read(self.batch / 'selection.json')
        self.reviews = _read(self.batch / 'reviews.json')['rows'] if (self.batch / 'reviews.json').exists() else {}
        self.inputs = {row['map_id']: _read(self.batch / 'inputs' / f'{row["map_id"]}.json')
                       for row in self.manifest['sources']}
        self.local = {}
        for mid, inp in self.inputs.items():
            names = {}
            for slot, player in enumerate(inp['roster'], 1):
                names.setdefault(_norm(player.get('name')), []).append(slot)
            self.local[mid] = names
        self.round_data = {}
        self.raw_rounds = {}
        self.rib_context = {}
        self.timelines = {}
        self.rounds = {}
        self.raw_hud = {}
        self.analysis_rosters = {}
        self.corrections = (analysis['manifest'].get('corrections') or {}).get('corrections') or []

    def round(self, mid: str, number: int):
        key = f'{mid}-r{number:03d}'
        if key not in self.rounds:
            path = self.analysis['rounds'][key]
            value = _read(path)
            if value.get('map_id') != mid or int(value.get('round_num')) != number:
                raise ValueError(f'{path}: round identity mismatch')
            self.rounds[key] = value
            self.timelines[key] = value.get('timeline') or []
            self.analysis_rosters[key] = value.get('roster') or []
        return self.rounds[key]

    def raw(self, mid: str, number: int):
        key = (mid, number)
        if key not in self.raw_rounds:
            replay = load_replay(mid)[1]
            rnd = next(row for row in replay['rounds'] if int(row['roundNum']) == number)
            self.raw_rounds[key] = rnd
        return self.raw_rounds[key]

    def raw_hud_rows(self, mid: str, number: int):
        key = f'{mid}-r{number:03d}'
        if key not in self.raw_hud:
            scan_root = Path(self.analysis['manifest'].get('scan_root') or '')
            rows = {}
            for name in ('base.jsonl', 'refined.jsonl'):
                path = scan_root / 'rounds' / key / name
                if path.is_file():
                    for line in path.read_text(encoding='utf-8').splitlines():
                        if line.strip():
                            row = json.loads(line)
                            rows[float(row['video_ms'])] = row
            self.raw_hud[key] = [rows[t] for t in sorted(rows)]
        return self.raw_hud[key]

    def ctx(self, mid: str, number: int):
        key = (mid, number)
        if key not in self.rib_context:
            self.rib_context[key] = context(mid, number)
        return self.rib_context[key]

    def local_slot(self, mid: str, name: str):
        matches = self.local.get(mid, {}).get(_norm(name), [])
        return matches[0] if len(matches) == 1 else None

    def rib_id_to_local(self, mid: str, number: int):
        key = f'{mid}-r{number:03d}'
        roster = self.analysis_rosters.get(key) or []
        result = {}
        for row in roster:
            slot = self.local_slot(mid, row.get('name'))
            if slot is not None:
                result[str(row.get('rib_player_id'))] = slot
        return result


def _correction_for(ctx: _Context, mid: str, number: int, slot: int, video_ms: float):
    for row in ctx.corrections:
        if row.get('map_id') != mid or int(row.get('round_num', -1)) != number:
            continue
        if abs(float(row.get('video_ms', -1)) - video_ms) > 1.0:
            continue
        rib_id = str(row.get('player_uid', '')).split(':')[-1]
        if ctx.rib_id_to_local(mid, number).get(rib_id) == slot:
            return row
    return None


def _raw_slot_for_local(ctx: _Context, mid: str, raw_row: dict, slot: int):
    local = ctx.inputs[mid]['roster'][slot - 1]
    name = _norm(local.get('name'))
    agent = agent_key(str(local.get('agent') or '').casefold())
    by_name = [row for row in raw_row.get('slots') or []
               if _norm((row.get('name') or {}).get('value')) == name]
    if len(by_name) == 1:
        return by_name[0]
    by_agent = [row for row in raw_row.get('slots') or []
                if agent_key(str((row.get('agent') or {}).get('value') or '').casefold()) == agent]
    return by_agent[0] if agent and len(by_agent) == 1 else None


def _raw_video_fallback(ctx: _Context, mid: str, number: int, video_ms: float, slot: int):
    """Use raw refined HUD rows when merge/alignment rejected an otherwise visible HUD."""
    rows = ctx.raw_hud_rows(mid, number)
    if not rows:
        return None
    near = [row for row in rows if abs(float(row.get('video_ms', 0)) - video_ms) <= 1200
            and row.get('layout') == 'active']
    if not near:
        return None
    current = min(near, key=lambda row: abs(float(row['video_ms']) - video_ms))
    if abs(float(current['video_ms']) - video_ms) > 300:
        return None
    raw_slot = _raw_slot_for_local(ctx, mid, current, slot)
    if raw_slot is None:
        return None
    samples = []
    for row in near:
        match = _raw_slot_for_local(ctx, mid, row, slot)
        if match is not None:
            samples.append((float(row['video_ms']), match))
    if not samples:
        return None
    # Never carry a life value across a death/revival transition in this window.
    has_alive = any((m.get('health') or {}).get('value') not in (None, 0)
                    and m.get('card_status') == 'active_bar_candidate' for _, m in samples)
    has_dead = any(m.get('death_card') is True for _, m in samples)
    if has_alive and has_dead:
        return None
    health = (raw_slot.get('health') or {}).get('value')
    active = raw_slot.get('card_status') == 'active_bar_candidate'
    alive = [stamp for stamp, match in samples
             if (match.get('health') or {}).get('value') not in (None, 0)
             and match.get('card_status') == 'active_bar_candidate']
    if isinstance(health, (int, float)) and health > 0 and active and len(alive) >= 3 and max(alive) - min(alive) >= 400:
        raw_screen = raw_slot.get('screen_slot')
        return {'value': 'alive', 'source': 'video_raw_hud_fallback',
                'reason': 'positive_health_and_active_bar_in_raw_hud',
                'support_count': len(alive),
                'screen_slot': int(raw_screen) + 1 if isinstance(raw_screen, int) else None,
                'raw_video_ms': current['video_ms']}
    # Death cards in raw rows may flicker. Require a killfeed victim match or
    # a sustained death-card chain before calling the player dead.
    rib_player = next((row for row in ctx.ctx(mid, number)['players']
                       if _norm(row.get('name')) == _norm(ctx.inputs[mid]['roster'][slot - 1].get('name'))), None)
    side = None
    if rib_player is not None:
        side = 'attack' if rib_player.get('team') == ctx.ctx(mid, number).get('attacker_team') else 'defense'
    agent = agent_key(str(ctx.inputs[mid]['roster'][slot - 1].get('agent') or '').casefold())
    kill_match = False
    for row in near:
        if abs(float(row['video_ms']) - video_ms) > 1000:
            continue
        for entry in row.get('killfeed') or []:
            if agent_key(str(entry.get('victim_agent') or '').casefold()) == agent and entry.get('victim_side') == side:
                kill_match = True
                break
    death_samples = [stamp for stamp, match in samples if match.get('death_card') is True]
    if raw_slot.get('death_card') is True and (kill_match or (len(death_samples) >= 2 and max(death_samples) - min(death_samples) >= 200)):
        raw_screen = raw_slot.get('screen_slot')
        return {'value': 'dead', 'source': 'video_raw_hud_fallback',
                'reason': 'death_card_with_killfeed_or_sustained_raw_hud' if kill_match else 'sustained_death_card_in_raw_hud',
                'support_count': len(death_samples),
                'screen_slot': int(raw_screen) + 1 if isinstance(raw_screen, int) else None,
                'raw_video_ms': current['video_ms']}
    return None


def _local_life(ctx: _Context, mid: str, number: int, video_ms: float, action_window,
                nearest: dict | None, delta_ms: float | None):
    key = f'{mid}-r{number:03d}'
    roster = ctx.analysis_rosters.get(key) or []
    hud_by_local = {}
    if nearest and delta_ms is not None and abs(delta_ms) <= 300 and nearest.get('phase') == 'live':
        for row in nearest.get('slots') or []:
            rib_id = str(row.get('player_uid') or '').split(':')[-1]
            slot = ctx.rib_id_to_local(mid, number).get(rib_id)
            if slot:
                hud_by_local[slot] = row
    result = []
    raw = ctx.raw(mid, number)
    rib_roster = {str(row.get('rib_player_id')): row for row in roster}
    local_roster = ctx.inputs[mid]['roster']
    for slot, player in enumerate(local_roster, 1):
        name = player.get('name')
        agent = player.get('agent')
        team = player.get('team_uid')
        rib_id = next((pid for pid, row in rib_roster.items() if ctx.local_slot(mid, row.get('name')) == slot), None)
        hud = hud_by_local.get(slot)
        screen_slot = None
        if hud is not None and hud.get('screen_slot') is not None:
            screen_slot = int(hud['screen_slot']) + 1
        video = _summarize_video_life(hud.get('video_life') if hud else None)
        if hud is None:
            video = {'value': 'unknown', 'source': 'video',
                     'reason': 'hud_observation_unavailable_or_not_live'}
        fallback = _raw_video_fallback(ctx, mid, number, video_ms, slot)
        if fallback and video.get('reason') != 'phoenix_special_state_unresolved':
            if video.get('value') not in ('alive', 'dead'):
                video = fallback
            if screen_slot is None and fallback.get('screen_slot'):
                screen_slot = fallback['screen_slot']
        rib = _summarize_rib_life(life_at_window(raw, rib_id, action_window) if rib_id and action_window else None)
        correction = _correction_for(ctx, mid, number, slot, video_ms)
        status = 'unknown'
        suggested = {'value': 'unknown', 'source': None, 'reason': 'insufficient_video_and_rib_evidence'}
        if correction:
            status = 'human_corrected'
            suggested = {'value': correction['value'], 'source': 'user_reviewed_video',
                         'reason': correction.get('reason'), 'correction_id': correction.get('id')}
        elif video.get('reason') == 'phoenix_special_state_unresolved':
            status = 'special_phoenix'
        elif video.get('value') in ('alive', 'dead') and rib.get('value') in ('alive', 'dead'):
            status = 'agree' if video['value'] == rib['value'] else 'conflict'
            suggested = {'value': video['value'], 'source': 'video_temporal',
                         'reason': video.get('reason')}
        elif video.get('value') in ('alive', 'dead'):
            status = 'video_only'
            suggested = {'value': video['value'], 'source': 'video_temporal',
                         'reason': video.get('reason')}
        elif rib.get('value') in ('alive', 'dead'):
            status = 'rib_only'
            suggested = {'value': rib['value'], 'source': 'rib', 'reason': rib.get('reason')}
        result.append({'slot': slot, 'screen_slot': screen_slot,
                       'screen_side': ('left' if screen_slot is not None and screen_slot <= 5 else
                                       'right' if screen_slot is not None else None),
                       'player_uid': player.get('player_uid'),
                       'rib_player_id': rib_id, 'name': name, 'agent': agent, 'team': team,
                       'video': video, 'rib': rib, 'suggested': suggested,
                       'status': status, 'correction': correction})
    return result


def _rib_players(ctx: _Context, mid: str, number: int, video_ms: float, action_window,
                 action_reason: str | None, nearest: dict | None):
    key = f'{mid}-r{number:03d}'
    if action_window is None:
        return {'available': False, 'players': [], 'reason': action_reason,
                'sampling_hz': 1, 'note': 'RIB is a 1 Hz cue with alignment uncertainty'}
    if nearest is None or nearest.get('phase') != 'live':
        return {'available': False, 'players': [],
                'reason': f'no_live_hud_phase:{nearest.get("phase") if nearest else "missing"}',
                'sampling_hz': 1, 'note': 'RIB is a 1 Hz cue with alignment uncertainty'}
    raw = ctx.raw(mid, number)
    rib_context = ctx.ctx(mid, number)
    calibration = next(row['registration_candidate'] for row in ctx.manifest['sources'] if row['map_id'] == mid)
    x, y, w, h = next(row['roi_px'] for row in ctx.manifest['sources'] if row['map_id'] == mid)
    action_ms = action_window['action_ms']
    alive = {}
    for event in sorted(rib_context['life_states'], key=lambda row: row['action_ms']):
        if event['action_ms'] <= action_ms:
            alive[event['player_id']] = event['alive']
    result, skipped = [], []
    for player in rib_context['players']:
        pid = str(player['player_id'])
        if alive.get(pid) is not True:
            skipped.append({'player_id': pid, 'name': player['name'], 'reason': 'rib_not_alive'})
            continue
        candidates = [row for row in rib_context['positions'] if str(row['player_id']) == pid
                      and abs(row['action_ms'] - action_ms) <= 600 and row['valid_until_ms'] > action_ms]
        if not candidates:
            skipped.append({'player_id': pid, 'name': player['name'], 'reason': 'no_valid_rib_snapshot'})
            continue
        snapshot = min(candidates, key=lambda row: abs(row['action_ms'] - action_ms))
        plot = rib_to_broadcast_plot(snapshot['x'], snapshot['y'], rib_context['geometry']['bounds'], rib_context['map_name'])
        native = inverse_points([plot], calibration)[0]
        px, py = float(native[0]) - x, float(native[1]) - y
        if not (0 <= px < w and 0 <= py < h):
            skipped.append({'player_id': pid, 'name': player['name'], 'reason': 'outside_crop'})
            continue
        rib_life = life_at_window(raw, pid, action_window)
        if rib_life.get('value') != 'alive':
            skipped.append({'player_id': pid, 'name': player['name'], 'reason': rib_life.get('reason') or 'rib_not_alive'})
            continue
        result.append({'player_id': pid, 'name': player['name'], 'agent': player.get('agent'),
                       'team': player.get('team'), 'team_name': player.get('team_name'),
                       'local_slot': ctx.local_slot(mid, player['name']),
                       'position_plot': list(plot), 'position_px': [px, py],
                       'rib_xy': [snapshot['x'], snapshot['y']],
                       'snapshot_action_ms': snapshot['action_ms'],
                       'snapshot_delta_ms': snapshot['action_ms'] - action_ms,
                       'time_error_ms': action_window['error_ms'],
                       'sampling_hz': 1, 'observed': False,
                       'rib_life': rib_life})
    result.sort(key=lambda row: (row['local_slot'] is None, row['local_slot'] or 99, row['name']))
    return {'available': bool(result), 'players': result, 'skipped': skipped,
            'reason': None if result else 'no_stable_rib_player_position',
            'sampling_hz': 1, 'action_window': action_window,
            'note': 'RIB snapshot is a 1 Hz cue; not an observed video center'}


def _agent_portrait(agent: str | None, local_dir: Path | None = None):
    agent = agent_key(str(agent or '').casefold())
    if not agent:
        return None
    if local_dir is not None and (local_dir / f'{agent}.png').is_file():
        return local_dir / f'{agent}.png'
    roots = sorted((store.ROOT / 'dependencies' / 'valoscribe').glob('*/src/valoscribe/templates'))
    for root in roots:
        for relative in (f'active_round_agents/{agent}.jpg',
                         f'killfeed_agents/attack/{agent}.png',
                         f'killfeed_agents/defense/{agent}.png'):
            path = root / relative
            if path.is_file():
                return path
    return None


def _make_preview(ctx: _Context, item: dict, cue: dict, preview_dir: Path) -> dict:
    """Compose a quick visual check: agent portrait + canonical map + RIB marker."""
    preview_dir.mkdir(parents=True, exist_ok=True)
    folder = preview_dir / item['id']; folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f'{cue["player_id"]}.png'
    repo = Path(__file__).resolve().parents[2]
    map_name = ctx.ctx(item['map_id'], int(item['round_num']))['map_name']
    map_path = repo / 'web' / 'public' / 'minimaps' / f'{map_name}.png'
    width, height = 420, 470
    canvas = Image.new('RGB', (width, height), (15, 23, 34))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 15)
        small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 12)
    except OSError:
        try:
            font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 15)
            small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 12)
        except OSError:
            font = small = ImageFont.load_default()
    map_box = (30, 74, 390, 434)
    if map_path.is_file():
        with Image.open(map_path) as source:
            canvas.paste(source.convert('RGB').resize((360, 360)), map_box[:2])
    else:
        draw.rectangle(map_box, fill=(30, 45, 60))
    draw.rectangle(map_box, outline=(70, 92, 112), width=1)
    plot = cue.get('position_plot') or [50, 50]
    mx = map_box[0] + float(plot[0]) / 100 * (map_box[2] - map_box[0])
    my = map_box[1] + float(plot[1]) / 100 * (map_box[3] - map_box[1])
    draw.ellipse((mx-8, my-8, mx+8, my+8), outline=(255, 255, 255), width=3, fill=(225, 72, 92))
    draw.line((mx-13, my, mx+13, my), fill=(255, 255, 255), width=1)
    draw.line((mx, my-13, mx, my+13), fill=(255, 255, 255), width=1)
    portrait_path = _agent_portrait(cue.get('agent'), preview_dir.parent / 'agent-portraits')
    portrait_box = (12, 12, 104, 64)
    if portrait_path:
        with Image.open(portrait_path) as source:
            portrait = source.convert('RGBA')
            scale = min(92 / portrait.width, 52 / portrait.height)
            portrait = portrait.resize((max(1, int(portrait.width * scale)), max(1, int(portrait.height * scale))), Image.Resampling.LANCZOS)
            ox = portrait_box[0] + (92 - portrait.width) // 2
            oy = portrait_box[1] + (52 - portrait.height) // 2
            canvas.paste(portrait, (ox, oy), portrait)
    else:
        draw.rectangle(portrait_box, fill=(63, 45, 75), outline=(150, 110, 180), width=1)
        draw.text((24, 30), str(cue.get('agent') or '?')[:2].upper(), fill=(255, 255, 255), font=font)
    draw.rectangle(portrait_box, outline=(210, 165, 255), width=1)
    draw.text((110, 14), f'{cue.get("name") or cue.get("player_id")} · {cue.get("agent") or "未知特工"}', fill=(235, 242, 250), font=font)
    draw.text((110, 36), f'{cue.get("team_name") or cue.get("team") or "未知队伍"} · 固定 {cue.get("local_slot") or "未对应"}', fill=(170, 190, 210), font=small)
    draw.text((30, 444), f'RIB 1 Hz · Δ{round(cue.get("snapshot_delta_ms") or 0)} ms · 误差约 {round(cue.get("time_error_ms") or 0)} ms', fill=(170, 190, 210), font=small)
    canvas.save(destination)
    return {'preview_path': destination.relative_to(ctx.batch).as_posix() if destination.is_relative_to(ctx.batch) else str(destination),
            'preview_sha256': _sha256(destination)}


def _merge_annotations(item: dict, rib: dict):
    """Create editable boxes from RIB projection only; no model geometry is applied."""
    cues = rib.get('players') or []
    annotations = []
    for cue in cues:
        half = RIB_BOX_SIZE_PX / 2
        x, y = cue['position_px']
        box = [max(0.0, x-half), max(0.0, y-half),
               min(float(item['width']), x+half), min(float(item['height']), y+half)]
        center = [x, y]
        annotations.append({
            'candidate_id': f'{item["id"]}-rib-{cue["player_id"]}',
            'candidate_source': 'rib', 'box': box, 'center_px': center,
            'center_readable': True, 'center_method': 'rib_projection', 'occlusion': 'none',
            'class_name': 'player_icon', 'instance_id': '', 'player_slot': cue.get('local_slot'),
            'player_name': cue.get('name'), 'agent_hint': cue.get('agent'),
            'team_hint': cue.get('team'), 'team_name_hint': cue.get('team_name'),
            'identity_source': 'rib', 'rib_player_id': cue.get('player_id'),
            'rib_snapshot_delta_ms': cue.get('snapshot_delta_ms'),
            'rib_time_error_ms': cue.get('time_error_ms'), 'pairing': None,
            'box_size_estimated': True, 'box_size_px': RIB_BOX_SIZE_PX,
            'preview_path': cue.get('preview_path'), 'preview_sha256': cue.get('preview_sha256'),
            'identity_candidates': [],
        })
    return annotations


def _build_item(ctx: _Context, item: dict, preview_dir: Path | None = None):
    mid = item['map_id']; number = int(item['round_num']); video_ms = float(item['video_ms'])
    round_data = ctx.round(mid, number)
    nearest, delta = _nearest_frame(ctx.timelines[f'{mid}-r{number:03d}'], video_ms)
    input_round = next(row for row in ctx.inputs[mid]['rounds'] if int(row['round_num']) == number)
    invalid = _interval_contains(input_round.get('invalid_views') or [], video_ms)
    registration = _interval_contains(input_round.get('registration_interruptions') or [], video_ms)
    action_window, action_reason = _action_window(round_data, video_ms)
    if invalid:
        action_reason = 'invalid_view_interval'
    if registration:
        action_reason = 'registration_interruption'
    rib = _rib_players(ctx, mid, number, video_ms, action_window, action_reason, nearest) if not invalid and not registration else {
        'available': False, 'players': [], 'skipped': [], 'reason': action_reason,
        'sampling_hz': 1, 'note': 'RIB position withheld for invalid layout/registration'}
    if preview_dir is not None:
        for cue in rib.get('players') or []:
            cue.update(_make_preview(ctx, item, cue, preview_dir))
    life = _local_life(ctx, mid, number, video_ms, action_window, nearest, delta)
    annotation_candidates = _merge_annotations(item, rib)
    status = 'available'
    if invalid:
        status = 'invalid_view'
    elif registration:
        status = 'registration_interruption'
    elif action_window is None:
        status = 'no_live_alignment'
    return {'id': item['id'], 'map_id': mid, 'round_num': number,
            'video_ms': video_ms, 'image_sha256': item['image_sha256'],
            'roi_px': item['roi_px'], 'width': item['width'], 'height': item['height'],
            'status': status, 'action': {'window': action_window, 'reason': action_reason,
                                         'hud_nearest_video_ms': nearest.get('video_ms') if nearest else None,
                                         'hud_delta_ms': delta, 'hud_phase': nearest.get('phase') if nearest else None},
            'rib': rib,
            'annotation_candidates': annotation_candidates, 'life': life,
            'life_summary': {name: sum(1 for row in life if row['status'] == name)
                             for name in ('agree', 'conflict', 'video_only', 'rib_only',
                                          'human_corrected', 'special_phoenix', 'unknown')}}


def _audit(ctx: _Context, items: dict):
    audit = {'version': VERSION, 'batch_id': ctx.batch.name, 'created_at': _now(),
             'source': {'hud_analysis': str(ctx.analysis['root']),
                        'hud_manifest_sha256': _sha256(ctx.analysis['manifest_path']),
                        'projection_method': 'RIB planar coordinates -> rib_to_broadcast_plot -> inverse registration homography -> native crop offset',
                        'used_for_fit': False,
                        'independent_accuracy_claim': False,
                        'note': 'Human blind centers are used only as an audit reference; no transform or threshold is fitted.'},
             'maps': {}, 'life_status_counts': {}, 'coverage': {}}
    for mid in ctx.inputs:
        blind = [row for row in ctx.selection['rows'] if row['map_id'] == mid and row['kind'] == 'frame'
                 and row.get('review_group') == 'blind']
        matched, distances, missing = [], [], []
        for row in blind:
            hint = _build_item(ctx, row) if row['id'] not in items else items[row['id']]
            cues = {cue['local_slot']: cue for cue in (hint.get('rib', {}).get('players') or [])
                    if cue.get('local_slot') is not None}
            record = ctx.reviews.get(row['id'])
            if not record or record.get('status') != 'confirmed':
                continue
            for annotation in record.get('annotations') or []:
                slot = annotation.get('player_slot')
                center = annotation.get('center_px')
                if slot not in cues or not center:
                    missing.append(row['id']); continue
                distance = math.dist(center, cues[slot]['position_px'])
                matched.append(row['id']); distances.append(distance)
        reasons = Counter()
        statuses = Counter()
        for hint in (value for key, value in items.items() if value['map_id'] == mid):
            for name, count in hint['life_summary'].items():
                statuses[name] += count
            if hint['action'].get('reason'):
                reasons['action:' + str(hint['action']['reason'])] += 1
            for life in hint['life']:
                if life['status'] in ('unknown', 'conflict', 'special_phoenix'):
                    reasons['video:' + str(life['video'].get('reason'))] += 1
                    reasons['rib:' + str(life['rib'].get('reason'))] += 1
        audit['maps'][mid] = {'blind_frames': len(blind), 'matched_cues': len(matched),
                              'missing_cues': len(missing),
                              'distance_px_median': statistics.median(distances) if distances else None,
                              'distance_px_p95': _percentile(distances, .95),
                              'distance_px_max': max(distances) if distances else None,
                              'within_24_px': sum(v <= 24 for v in distances),
                              'within_40_px': sum(v <= 40 for v in distances),
                              'life_status_counts': dict(statuses),
                              'unknown_or_conflict_reasons': dict(reasons)}
        audit['life_status_counts'][mid] = dict(statuses)
    active = [value for value in items.values() if value['action']['window']]
    annotation_rows = [row for value in items.values() for row in value.get('annotation_candidates') or []]
    preview_rows = [cue for value in items.values() for cue in value.get('rib', {}).get('players') or []
                    if cue.get('preview_path')]
    audit['coverage'] = {
        'assisted_frames': len(items), 'with_live_alignment': len(active),
        'with_rib_cues': sum(bool(value['rib'].get('players')) for value in items.values()),
        'with_hud_life': sum(any(row['video']['value'] in ('alive', 'dead') for row in value['life']) for value in items.values()),
        'with_rib_life': sum(any(row['rib']['value'] in ('alive', 'dead') for row in value['life']) for value in items.values()),
        'annotation_candidates': len(annotation_rows),
        'rib_annotations': sum(row.get('identity_source') == 'rib' for row in annotation_rows),
        'model_only_annotations': sum(row.get('identity_source') != 'rib' for row in annotation_rows),
        'preview_images': len(preview_rows),
    }
    return audit


def build(batch: Path, hud_analysis: Path | None = None, output: Path | None = None):
    batch = Path(batch).resolve()
    ctx = _Context(batch, _find_hud_analysis(batch, hud_analysis))
    output = Path(output or (batch / 'assisted-hints'))
    preview_dir = output / 'previews'
    preview_dir.mkdir(parents=True, exist_ok=True)
    items = {}
    assisted = [row for row in ctx.selection['rows'] if row['kind'] == 'frame'
                and row.get('review_group') == 'assisted']
    if len(assisted) != 80:
        raise ValueError(f'Expected 80 assisted frames, found {len(assisted)}')
    for row in assisted:
        items[row['id']] = _build_item(ctx, row, preview_dir)
    audit = _audit(ctx, items)
    payload = {'version': VERSION, 'batch_id': batch.name, 'created_at': _now(),
               'rib_box_size_px': RIB_BOX_SIZE_PX,
               'source': {'source_plan_sha256': _sha256(batch / 'source-plan.json'),
                          'selection_sha256': _sha256(batch / 'selection.json'),
                          'hud_analysis': str(ctx.analysis['root']),
                          'hud_manifest_sha256': _sha256(ctx.analysis['manifest_path']),
                          'inputs_sha256': {mid: _sha256(batch / 'inputs' / f'{mid}.json') for mid in ctx.inputs},
                          'agent_portraits': ({'path': 'assisted-hints/agent-portraits/manifest.json',
                                               'sha256': _sha256(output / 'agent-portraits' / 'manifest.json')}
                                              if (output / 'agent-portraits' / 'manifest.json').is_file() else None),
                          'note': 'Auxiliary candidate sidecar; never a human reference.'},
               'audit': audit, 'items': items}
    output.mkdir(parents=True, exist_ok=True)
    store.atomic_json(output / 'index.json', payload)
    (output / 'hints.js').write_text('window.TRAJECTORY_ASSISTED_HINTS=' + json.dumps(payload, ensure_ascii=False).replace('<', '\\u003c') + ';', encoding='utf-8')
    store.atomic_json(output / 'audit.json', audit)
    return {'hints': str(output / 'index.json'), 'hints_js': str(output / 'hints.js'),
            'audit': str(output / 'audit.json'), 'items': len(items),
            'coverage': audit['coverage'], 'life_status_counts': audit['life_status_counts'],
            'hud_analysis': str(ctx.analysis['root'])}


SCRIPT = 'trajectory_assisted.js'


def apply(batch: Path) -> dict:
    batch = Path(batch).resolve()
    hints = batch / 'assisted-hints' / 'index.json'
    if not hints.is_file():
        raise ValueError('Build assisted hints before applying the UI')
    pages = _read(batch / 'pages.json')
    target_pages = [page for page in pages if page.get('kind') == 'frame'
                    and page.get('review_group') == 'assisted']
    if len(target_pages) != 2:
        raise ValueError('Expected two assisted-frame pages')
    protected_names = ('run-manifest.json', 'source-plan.json', 'selection.json', 'reviews.json')
    protected_before = {name: _sha256(batch / name) for name in protected_names if (batch / name).is_file()}
    ui_dir = batch / 'review-ui'; ui_dir.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name(SCRIPT)
    destination = ui_dir / SCRIPT
    destination.write_bytes(source.read_bytes())
    ui_sha = _sha256(destination)
    hints_sha = _sha256(batch / 'assisted-hints' / 'hints.js')
    changed = []
    packet_before = {}
    for page in target_pages:
        path = batch / page['path']
        packet = path.parent / 'packet.json'
        packet_before[str(packet)] = _sha256(packet)
        text = path.read_text(encoding='utf-8')
        if 'data-trajectory-assisted' in text:
            continue
        tag = ('\n<script data-trajectory-assisted-hints src="../../assisted-hints/hints.js"></script>'
               '\n<script data-trajectory-assisted src="../../review-ui/trajectory_assisted.js"></script>')
        if '</html>' not in text:
            raise ValueError(f'Missing html close: {path}')
        path.write_text(text.replace('</html>', tag + '\n</html>'), encoding='utf-8')
        changed.append(page['path'])
    for key, before in packet_before.items():
        if _sha256(Path(key)) != before:
            raise ValueError('Packet changed while applying assisted UI')
    protected_after = {name: _sha256(batch / name) for name in protected_before}
    if protected_after != protected_before:
        raise ValueError('Frozen batch data changed while applying assisted UI')
    manifest = {'version': VERSION, 'batch_id': batch.name, 'created_at': _now(),
                'ui_asset': str(destination), 'ui_asset_sha256': ui_sha,
                'hints_sha256': hints_sha, 'pages': [page['path'] for page in target_pages],
                'changed': changed, 'packet_ids_changed': False,
                'frozen_data_changed': False, 'human_reviews_created': 0,
                'protected_sha256': protected_after, 'human_reviews_changed': False}
    store.atomic_json(ui_dir / 'assisted-manifest.json', manifest)
    return manifest


def import_reviews(batch: Path, incoming: Path) -> dict:
    """Use the normal human-review import, then restore the assisted UI after re-export."""
    report = stage.import_reviews(Path(batch).resolve(), Path(incoming).resolve())
    ui = apply(Path(batch).resolve())
    return {'import': report, 'ui': ui}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build_parser = sub.add_parser('build')
    build_parser.add_argument('--batch', type=Path, required=True)
    build_parser.add_argument('--hud-analysis', type=Path)
    build_parser.add_argument('--output', type=Path)
    apply_parser = sub.add_parser('apply')
    apply_parser.add_argument('--batch', type=Path, required=True)
    import_parser = sub.add_parser('import')
    import_parser.add_argument('--batch', type=Path, required=True)
    import_parser.add_argument('--file', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'build':
        result = build(args.batch, args.hud_analysis, args.output)
    elif args.command == 'import':
        result = import_reviews(args.batch, args.file)
    else:
        result = apply(args.batch)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
