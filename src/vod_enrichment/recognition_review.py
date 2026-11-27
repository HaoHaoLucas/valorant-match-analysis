"""Prepare bounded human-video review packets; RIB is sampling guidance only."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from . import media, store

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'exports/vod_enrichment'
PROTECTED_SERIES = {'272'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def action_to_video(config, round_num, action_ms):
    rnd = next(r for r in config['rounds'] if r['round_num'] == round_num)
    for s in rnd['segments']:
        if s['kind'] == 'live' and s['action_start_ms'] <= action_ms < s['action_end_ms']:
            ratio = (action_ms-s['action_start_ms'])/(s['action_end_ms']-s['action_start_ms'])
            return s['video_start_ms']+ratio*(s['video_end_ms']-s['video_start_ms'])
    raise ValueError('Candidate outside mapped live interval')


def check_source(map_id, split, round_num):
    series = map_id.split('-')[0]
    allocation_path=Path(__file__).with_name('recognition_source_splits.json')
    if allocation_path.is_file():
        for source in read(allocation_path)['sources']:
            if source.get('series_id') is not None and str(source['series_id'])==series and source['split']!=split:
                raise ValueError('Source has a locked allocation; cannot change its split')
    if series in PROTECTED_SERIES or (series == '270' and round_num == 13):
        raise ValueError('Protected source cannot enter review expansion')
    if split not in ('train', 'development'):
        raise ValueError('This discovery packet is not independent evaluation or calibration')
    if series == '274' and split != 'development':
        raise ValueError('Development series cannot become training material')


def select_candidates(configs, replays):
    """18 identity units and 12 HUD units, at most one HUD event per round/type."""
    units = []
    for mid, agent, split, count in [('134-m1', 'sova', 'train', 12),
                                      ('274-m2', 'chamber', 'development', 6)]:
        replay = replays[mid]
        players = [pid for pid, name in replay['agents'].items() if name == agent]
        selected = 0
        for rd in replay['rounds'][1:]:
            for pid in players:
                if selected >= count:
                    break
                snaps = [e for e in rd['events'] if e['type'] == 'snapshot' and str(e['actorId']) == pid
                         and 10000 <= e['t']-rd['freezetimeEndT'] <= 16000]
                if not snaps:
                    continue
                event = min(snaps, key=lambda e: abs(e['t']-rd['freezetimeEndT']-12000))
                units.append(dict(task='agent', map_id=mid, split=split, round_num=rd['roundNum'],
                    action_ms=event['t']-rd['freezetimeEndT'], sampling_player_id=pid,
                    sampling_pos=event['pos'], sampling_kind='roster_gap', sampling_agent=agent))
                selected += 1
            if selected >= count:
                break
    replay = replays['270-m1']
    deaths, lows = [], []
    for rd in replay['rounds']:
        rn, freeze = rd['roundNum'], rd['freezetimeEndT']
        if rn == 13:
            continue
        kills = [e for e in rd['events'] if e['type'] == 'kill' and e['t']-freeze > 3000]
        if kills and len(deaths) < 6:
            e = kills[0]
            deaths.append(dict(task='hud_life', map_id='270-m1', split='train', round_num=rn,
                action_ms=e['t']-freeze, sampling_player_id=str(e['targetId']),
                sampling_kind='death_cold_start' if len(deaths) >= 3 else 'death_transition'))
        candidates = []
        for pid, states in rd['playerStates'].items():
            # Coalesce unchanged low-health states (weapon/credits updates are not boundaries).
            onset, end = None, None
            for state in sorted(states, key=lambda s: s['t']):
                low = state.get('alive') is True and 0 < state.get('health', 100) <= 10
                if low and onset is None:
                    onset = state['t']
                if not low and onset is not None:
                    if state['t']-onset >= 1200:
                        candidates.append((state['t']-onset, pid, onset+600))
                    onset = None
            if onset is not None and rd['durationMs']-onset >= 1200:
                candidates.append((rd['durationMs']-onset, pid, onset+600))
        if candidates and len(lows) < 6:
            duration, pid, t = max(candidates)
            lows.append(dict(task='hud_life', map_id='270-m1', split='train', round_num=rn,
                action_ms=t-freeze, sampling_player_id=str(pid), sampling_kind='low_health_alive'))
    units += deaths+lows
    if len(units) > 30:
        raise ValueError('Review batches cannot exceed 30 units')
    for unit in units:
        check_source(unit['map_id'], unit['split'], unit['round_num'])
        unit['requested_video_ms'] = action_to_video(configs[unit['map_id']], unit['round_num'], unit['action_ms'])
    return units


def prepare(output, candidates=None):
    import cv2
    import numpy as np
    from src.team_analysis.minimap import rib_to_broadcast_plot
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new review directory; existing drafts are immutable')
    mids = ('134-m1', '274-m2', '270-m1') if candidates is None else tuple(sorted({u['map_id'] for u in candidates}))
    configs = {mid: read(DATA/'configs'/f'{mid}.json') for mid in mids}
    catalog = {r['map_id']: r for line in (ROOT/'exports/vct_2026/catalog.jsonl').read_text().splitlines()
               if line.strip() for r in [json.loads(line)]}
    replays, replay_paths = {}, {}
    for mid in mids:
        path = ROOT/catalog[mid]['details_file']
        if not path.is_file():
            path = ROOT/'exports/vct_2026'/catalog[mid]['rel_path']
        replay_paths[mid] = path
        replays[mid] = read(path)['replayData']
    assets = read(DATA/'assets.json')
    units = select_candidates(configs, replays) if candidates is None else candidates
    if not units or len(units) > 30:
        raise ValueError('Review batches require 1 to 30 units')
    for unit in units:
        check_source(unit['map_id'], unit['split'], unit['round_num'])
    output.mkdir(parents=True)
    samples, selection = [], []
    def save(path, image):
        target = output/path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), image):
            raise OSError('Cannot save review evidence')
        return sha(target)
    for index, unit in enumerate(units):
        mid, rn = unit['map_id'], unit['round_num']
        cfg, replay = configs[mid], replays[mid]
        asset_id = cfg['video']['asset_id']
        video = DATA/'media'/assets[asset_id]['rel_path']
        target = unit['requested_video_ms']
        sid = f'{index+1:02d}-{mid}-r{rn:02d}'
        folder = Path('evidence')/sid
        found = media.nearest_frame(video, target, max(0,target-2000), target+2000, 100)
        if found is None:
            raise ValueError(f'{sid}: source frame unavailable')
        pts, frame = found
        context_path = (folder/'context.jpg').as_posix()
        files = {context_path: save(context_path, frame)}
        row = dict(sample_id=sid, task=unit['task'], map_id=mid, series_id=mid.split('-')[0],
            round_num=rn, event_block=f'{mid}:r{rn}', split=unit['split'], asset_id=asset_id,
            video_ms=pts, requested_video_ms=target, source_path=str(video.resolve()),
            source_size_bytes=video.stat().st_size, context_path=context_path,
            files=files, verified=False, reviewer=None, reviewer_type=None,
            label_source=None, prediction_seen=None)
        if unit['task'] == 'agent':
            plot = rib_to_broadcast_plot(unit['sampling_pos']['x'], unit['sampling_pos']['y'], replay['bounds'], replay['map'])
            vec = np.linalg.inv(np.asarray(cfg['minimap']['homography'])) @ np.array([*plot,1.])
            center = (vec[:2]/vec[2]).tolist()
            # Wide overview retained so a wrong weak projection can be corrected.
            x, y, w, h = cfg['minimap']['rect']
            fh, fw = frame.shape[:2]
            margin = round(.08 * max(w, h))
            left, top = max(0, x-margin), max(0, y-margin)
            box = [left, top, min(fw, x+w+margin)-left, min(fh, y+h+margin)-top]
            minimap = frame[box[1]:box[1]+box[3], box[0]:box[0]+box[2]]
            path = (folder/'minimap.png').as_posix()
            files[path] = save(path, minimap)
            row.update(minimap_path=path, minimap_box=box, proposal_center_px=center,
                       center_px=None, diameter_px=None, is_player=None, agent=None,
                       agent_readable=None, colour_readable=None, colour=None, occlusion=None,
                       observer_enlarged=None)
        else:
            slots = [i for i,s in enumerate(cfg['slots']) if str(s['player_id']) == unit['sampling_player_id']]
            if len(slots) != 1:
                raise ValueError('Sampling target has no unique configured HUD slot')
            slot = slots[0]
            box = [16 if slot < 5 else 1592, 551+(slot%5)*106, 320,90]
            cold = unit['sampling_kind'] == 'death_cold_start'
            start, end = (target+2000,target+7000) if cold else (target-3000,target+4000)
            timeline = []
            for n, (at, image) in enumerate(media.frames(video, start, end, fps=5)):
                card_path = (folder/f'card-{n:03d}.png').as_posix()
                full_path = (folder/f'frame-{n:03d}.jpg').as_posix()
                files[card_path] = save(card_path, image[box[1]:box[1]+box[3],box[0]:box[0]+box[2]])
                files[full_path] = save(full_path, image)
                timeline.append(dict(video_ms=at, card_path=card_path, context_path=full_path))
            if not timeline:
                raise ValueError('Empty HUD context')
            row.update(slot_id=f'{"left" if slot<5 else "right"}-{slot%5+1}', card_box=box,
                       timeline=timeline, cold_start=cold, player_uid=None, player_name=None,
                       team_name=None, card_state=None, life_state=None, readable=None,
                       special_state=None, last_alive_ms=None, first_dead_ms=None,
                       layout_supported=None)
        samples.append(row)
        selection.append(dict(sample_id=sid, **unit))
        print(f'Prepared {index+1}/{len(units)} {sid}', flush=True)
    sources = {str(k): dict(split=v, protected=False, previously_used=True)
               for k,v in [('134','train'),('270','train'),('274','development')]}
    manifest = dict(version='recognition-review-1', sources=sources, samples=samples,
        status='awaiting_human_review', labels_are_candidates=False,
        provenance=dict(configs={mid:sha(DATA/'configs'/f'{mid}.json') for mid in mids},
                        sampling_replays={mid:sha(p) for mid,p in replay_paths.items()},
                        selection_role='RIB-guided discovery only; no RIB labels are human reference'),
        source_allocation=dict(train=['1','134','270 except R13'], development=['274'],
            protected=['272','270 R13'], calibration=[], independent_test=[],
            missing=['new Chamber training source', 'new calibration source', 'new independent test source']))
    store.atomic_json(output/'review-manifest.json', manifest)
    store.atomic_json(output/'selection-provenance.json', selection)
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    payload = json.dumps(manifest,ensure_ascii=False).replace('<','\\u003c')
    (output/'review.html').write_text(template.replace('/*MANIFEST*/', payload),encoding='utf-8')
    (output/'recognition_review.js').write_bytes(Path(__file__).with_suffix('.js').read_bytes())
    return dict(status=manifest['status'], samples=len(samples),
                tasks=dict(Counter(r['task'] for r in samples)), review=str((output/'review.html').resolve()))


def import_reviews(batch, reviewed, output):
    original, incoming = read(Path(batch)/'review-manifest.json'), read(reviewed)
    expected = {r['sample_id']: r for r in original['samples']}
    rows = incoming.get('samples', [])
    if len(rows) != len(expected) or {r['sample_id'] for r in rows} != set(expected):
        raise ValueError('Review inventory changed')
    editable = {'verified','reviewer','reviewer_type','label_source','prediction_seen','reviewed_at',
        'center_px','diameter_px','is_player','agent','agent_readable','colour_readable','colour',
        'occlusion','observer_enlarged','player_uid','player_name','team_name','card_state','life_state',
        'readable','special_state','last_alive_ms','first_dead_ms','layout_supported','notes',
        'center_confirmed','annotation_video_ms','annotation_mode','assistance_provenance'}
    accepted = []
    for row in rows:
        before = expected[row['sample_id']]
        if {k:v for k,v in row.items() if k not in editable} != {k:v for k,v in before.items() if k not in editable}:
            raise ValueError('Protected sample metadata changed')
        for rel,digest in before['files'].items():
            path = Path(batch)/rel
            if sha(path) != digest:
                raise ValueError('Review evidence changed')
        if not row.get('verified'):
            continue
        if row.get('reviewer_type') != 'human' or not row.get('reviewer') or row.get('label_source') != 'human_video':
            raise ValueError('Human video verification required')
        check_source(row['map_id'],row['split'],row['round_num'])
        validate_review(row)
        accepted.append(deepcopy(row))
    if not accepted:
        raise ValueError('No completed human reviews')
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new import directory')
    output.mkdir(parents=True)
    (output/'human-reviews.json').write_bytes(Path(reviewed).read_bytes())
    result = dict(version='recognition-review-import-1', sources=original['sources'],
        batch_manifest_sha256=sha(Path(batch)/'review-manifest.json'), samples=accepted,
        status='human_reviews_imported', training_ready=False,
        reason='Further sample normalization, quota and dataset audit required')
    store.atomic_json(output/'human-manifest.json',result)
    return dict(status=result['status'], samples=len(accepted), output=str(output.resolve()))


def validate_review(row):
    """Validate human decisions independently of browser form validation."""
    def number(v):
        return not isinstance(v, bool) and isinstance(v, (int,float)) and math.isfinite(v)
    if type(row.get('prediction_seen')) is not bool:
        raise ValueError('Explicit prediction exposure declaration required')
    if row['prediction_seen'] and (row.get('split') not in ('train','development') or row.get('annotation_mode') != 'assisted'):
        raise ValueError('Assisted labels are allowed only in training/development')
    if row.get('annotation_mode') == 'assisted' and not row['prediction_seen']:
        raise ValueError('Assisted review cannot claim prediction blindness')
    if row['task'] == 'agent':
        if type(row.get('is_player')) is not bool:
            raise ValueError('Explicit player/nonplayer judgment required')
        if row['is_player'] is False:
            if row.get('agent') is not None or row.get('agent_readable') is not False:
                raise ValueError('Nonplayer cannot carry an agent label')
            return
        point, diameter = row.get('center_px'), row.get('diameter_px')
        if row.get('center_confirmed') is not True or not isinstance(point,list) or len(point)!=2 or not all(number(v) for v in point):
            raise ValueError('Human-confirmed finite native center required')
        x,y,w,h = row['minimap_box']
        if not (x <= point[0] < x+w and y <= point[1] < y+h) or not number(diameter) or not 8 <= diameter <= 80:
            raise ValueError('Invalid native crop geometry')
        from .recognition_data import ANNOTATION_AGENTS
        for key in ('agent_readable','colour_readable','observer_enlarged'):
            if type(row.get(key)) is not bool:
                raise ValueError('Explicit visual quality labels required')
        if row['agent_readable'] and row.get('agent') not in (*ANNOTATION_AGENTS,'other'):
            raise ValueError('Readable agent requires a supported label or other')
        if row['colour_readable'] and row.get('colour') not in ('red','teal','other'):
            raise ValueError('Readable colour requires a label')
        if row.get('occlusion') not in ('none','partial','severe'):
            raise ValueError('Occlusion judgment required')
    elif row['task'] == 'hud_life':
        times = {f['video_ms'] for f in row['timeline']}
        if row.get('annotation_video_ms') not in times:
            raise ValueError('HUD annotation must bind to an actual sampled PTS')
        if not row.get('player_name') or not row.get('team_name'):
            raise ValueError('Stable HUD identity evidence required')
        if type(row.get('layout_supported')) is not bool or type(row.get('readable')) is not bool:
            raise ValueError('Explicit HUD readability required')
        if row.get('card_state') not in ('alive_visible','dead_visible','unreadable_or_transition') or row.get('life_state') not in ('alive','dead','unknown'):
            raise ValueError('HUD card and life labels required')
        if row.get('special_state') not in ('none_observed','phoenix_unresolved','return_to_alive','other_unresolved'):
            raise ValueError('Explicit special-state judgment required')
        a,b = row.get('last_alive_ms'),row.get('first_dead_ms')
        if any(v is not None and v not in times for v in (a,b)) or a is not None and b is not None and a>=b:
            raise ValueError('Invalid HUD state boundary')
    else:
        raise ValueError('Unsupported review task')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare'); prep.add_argument('--output', type=Path, required=True)
    imp = sub.add_parser('import-reviews')
    for flag in ('batch','reviewed','output'):
        imp.add_argument('--'+flag,type=Path,required=True)
    args = vars(parser.parse_args()); command = args.pop('command')
    result = prepare(**args) if command == 'prepare' else import_reviews(**args)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
