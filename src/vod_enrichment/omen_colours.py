"""Offline per-round colour calibration with a separate material fingerprint."""
import json
from pathlib import Path

from . import store
from .alignment import segments_from, map_time
from .attribution_features import colour_votes, resolve_colours
from .media import frames
from .omen_flight import _signature
from .pipeline import round_header_visible


def signature(payload, config, root=store.ROOT):
    return store.digest({'source': _signature(store.asset_path(config['video']['asset_id'], root)),
        'config': config, 'alignment': payload['alignment'], 'round': payload['round_num'],
        'players': payload['players'], 'geometry': payload['geometry'],
        'code': {n: Path(__file__).with_name(n).read_text(encoding='utf-8') for n in
                 ('omen_colours.py', 'attribution_features.py', 'pipeline.py', 'media.py')}})


def current(payload, config, root=store.ROOT):
    path=store.round_dir(payload['map_id'],payload['round_num'],root)/'omen-colours.json'
    if not path.exists(): return {'status':'unknown','team_to_colour':{}}
    value=json.loads(path.read_text(encoding='utf-8'))
    if value.get('fingerprint')!=signature(payload,config,root):
        return {'status':'stale','team_to_colour':{}}
    return value


def process(payload, config, root=store.ROOT):
    cached=current(payload,config,root)
    if cached.get('fingerprint'): return cached
    source=store.asset_path(config['video']['asset_id'],root)
    rnd=next(r for r in config['rounds'] if r['round_num']==payload['round_num'])
    segments=segments_from(payload['alignment']); votes=[];pts_used=[]
    for seg in segments:
        if seg.kind!='live': continue
        for i in range(12):
            at=seg.video_start_ms+(seg.video_end_ms-seg.video_start_ms)*(i+.5)/12
            for pts,frame in frames(source,at,min(at+50,seg.video_end_ms),None):
                mapped=map_time(segments,pts)
                if mapped and round_header_visible(frame,rnd):
                    votes.append({'votes':colour_votes(frame,config,payload,mapped[0])});pts_used.append(pts)
                break
    value={**resolve_colours(votes),'fingerprint':signature(payload,config,root),'source_pts':pts_used}
    store.atomic_json(store.round_dir(payload['map_id'],payload['round_num'],root)/'omen-colours.json',value)
    return value
