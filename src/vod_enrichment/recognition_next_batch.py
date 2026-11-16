"""Select bounded Sova/low-health/death discovery units from mapped training video."""
import argparse
import json
from pathlib import Path
from .recognition_review import read,ROOT,DATA,check_source,action_to_video,prepare


def select(config,replay,map_id,used_blocks=()):
    sova,low,deaths=[],[],[]
    for rd in replay['rounds']:
        rn=rd['roundNum'];freeze=rd['freezetimeEndT']
        if (map_id,rn) in used_blocks:continue
        try:check_source(map_id,'train',rn)
        except ValueError:continue
        def unit(task,pid,t,kind,**extra):
            try:pts=action_to_video(config,rn,t-freeze)
            except ValueError:return None
            return dict(task=task,map_id=map_id,split='train',round_num=rn,
                action_ms=t-freeze,sampling_player_id=str(pid),sampling_kind=kind,
                requested_video_ms=pts,**extra)
        for pid,agent in replay['agents'].items():
            if agent!='sova':continue
            snaps=[e for e in rd['events'] if e['type']=='snapshot' and str(e['actorId'])==pid
                   and 10000<=e['t']-freeze<=16000]
            if snaps:
                e=min(snaps,key=lambda e:abs(e['t']-freeze-12000))
                u=unit('agent',pid,e['t'],'roster_gap',sampling_pos=e['pos'],sampling_agent='sova')
                if u:sova.append(u)
        # Coalesce low HP state updates. One independent low-health episode per round.
        candidates=[]
        for pid,states in rd['playerStates'].items():
            onset=None
            for state in sorted(states,key=lambda s:s['t'])+[dict(t=rd['durationMs'],alive=False)]:
                active=state.get('alive') is True and 0<state.get('health',100)<=10
                if active and onset is None:onset=state['t']
                if not active and onset is not None:
                    if state['t']-onset>=1200:candidates.append((state['t']-onset,pid,onset+600))
                    onset=None
        if candidates:
            _,pid,t=max(candidates)
            u=unit('hud_life',pid,t,'low_health_alive')
            if u:low.append(u)
        kills=[e for e in rd['events'] if e['type']=='kill' and e['t']-freeze>3000]
        if kills:
            e=kills[0];u=unit('hud_life',e['targetId'],e['t'],'death_transition')
            if u:deaths.append(u)
    selected=sova[:12]+low[:8]
    for i,u in enumerate(deaths[:30-len(selected)]):
        if i%2:u['sampling_kind']='death_cold_start'
        selected.append(u)
    return selected


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map-id',required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    current=read(args.root/'CURRENT.json')
    used={(r['map_id'],r['round_num']) for imported in current['authoritative_imports'].values()
          for r in read(args.root/imported/'human-manifest.json')['samples']}
    catalog={r['map_id']:r for l in (ROOT/'exports/vct_2026/catalog.jsonl').read_text().splitlines()
             if l.strip() for r in [json.loads(l)]}
    replay=read(ROOT/catalog[args.map_id]['details_file'])['replayData']
    units=select(read(DATA/'configs'/f'{args.map_id}.json'),replay,args.map_id,used)
    from collections import Counter
    print(dict(Counter(u['sampling_kind'] for u in units)),flush=True)
    print(prepare(args.output,candidates=units))
