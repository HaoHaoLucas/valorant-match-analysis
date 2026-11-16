"""Separate 15fps cold-reset behavior from continuous 5fps-to-15fps input."""
import argparse
from pathlib import Path
from .hud_life_state import VisualLifeTracker
from .hud_life_gap import GapTolerantLifeTracker
from .hud_slot_binding import SlotBindings
from .recognition_fullscreen import fresh_reading,roster_for
from .recognition_review import read,sha
from . import store


def run(root,output):
    root,output=Path(root),Path(output)
    if output.exists():raise ValueError('Use a new context comparison directory')
    source=root/'fullscreen-001';receipt=read(source/'predictions.json');pins={}
    for pin in receipt['clips']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Video evidence drift')
        clip=read(pin['path']);pins[clip['clip_id']]=(pin,clip)
    index=read(source/'input-current.json')
    originals={r['sample_id']:r for b in index['authoritative_imports'] for r in read(root/b/'review-manifest.json')['samples']}
    predictions=[]
    for _,refinement in pins.values():
        if refinement['fps']!=15:continue
        parent=pins[refinement['source_sample_id']][1];start=refinement['observations'][0]['video_ms']
        warm=[r for r in parent['observations'] if r['video_ms']<start]
        original=originals[refinement['source_sample_id']];side,n=original['slot_id'].split('-');target=int(n)-1+(5 if side=='right' else 0)
        roster,aliases,_=roster_for(refinement['map_id'])
        for name,rows in [('cold',refinement['observations']),('continuous',warm+refinement['observations'])]:
            binding=SlotBindings(roster,allow_exact_name_only=True)
            life={'old':VisualLifeTracker(allow_rule_proxy=True),'new':GapTolerantLifeTracker()};out=[]
            for row in rows:
                raw=dict(video_ms=row['video_ms'],layout=row['layout'],slots=[s['raw'] for s in row['slots']])
                p=binding.observe(fresh_reading(raw,aliases))[target]
                states={k:t.observe(p['player_uid'] if p else None,p['agent'] if p else None,row['video_ms'],
                    raw['slots'][target],row['layout']=='active',identity_ok=p is not None) for k,t in life.items()}
                out.append(dict(video_ms=row['video_ms'],phase='refined' if row['video_ms']>=start else 'warmup',identity=p,states=states))
            predictions.append(dict(clip_id=refinement['clip_id'],source_sample_id=refinement['source_sample_id'],mode=name,
                warmup_frames=len(warm) if name=='continuous' else 0,observations=out))
    output.mkdir(parents=True);store.atomic_json(output/'predictions.json',dict(samples=predictions,
        input_receipt_sha256=sha(source/'predictions.json'),code_sha256={n:sha(Path(__file__).with_name(n)) for n in
            ('hud_context_replay.py','hud_life_gap.py','hud_life_state.py','hud_slot_binding.py')}))
    refs={r['sample_id']:r for folder in index['authoritative_imports'].values() for r in read(root/folder/'human-manifest.json')['samples']}
    findings=[]
    for clip in predictions:
        first=refs[clip['source_sample_id']]['first_dead_ms']
        findings.append(dict(clip_id=clip['clip_id'],mode=clip['mode'],warmup_frames=clip['warmup_frames'],
            human_first_dead_5fps_ms=first,
            confirmations={k:next((r['video_ms'] for r in clip['observations'] if r['phase']=='refined' and r['states'][k]['value']=='dead'),None) for k in ('old','new')}))
    report=dict(purpose='development_context_and_gap_ablation',independent_acceptance=False,
        findings=findings,predictions_sha256=sha(output/'predictions.json'),
        limitations=['Cold and continuous input are different experiments, not interchangeable scores',
            'Missing samples remain unknown; no confirmed state is copied as current observation',
            '15fps frame-level reference is absent; first-dead times use prior 5fps manual labels'])
    store.atomic_json(output/'report.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output'):p.add_argument('--'+key,type=Path,required=True)
    print(run(**vars(p.parse_args())))
