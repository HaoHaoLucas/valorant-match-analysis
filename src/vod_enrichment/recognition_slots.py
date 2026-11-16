"""OCR slot stability diagnostic using cached map-specific VLR, never RIB."""
import argparse
from copy import deepcopy
from collections import Counter
from pathlib import Path
import cv2
from .recognition_review import read,sha
from . import store


def run(root, output):
    from .hud_full_reader import FullReader
    from .hud_slot_binding import SlotBindings
    from .hud_assisted import parse_vlr
    from .valoscribe_backend import DEFAULT_CACHE,lock_data
    root,output=Path(root),Path(output)
    if output.exists():
        raise ValueError('Use a new output directory')
    current=read(root/'CURRENT.json')
    cache=store.ROOT/'trajectory/assisted/vlr-cache'
    pin=read(cache/'706374.json'); html=cache/pin['html_path']
    if sha(html)!=pin['sha256']:
        raise ValueError('VLR cache drift')
    vlr=parse_vlr(html.read_text(encoding='utf-8'),1,'split')
    roster=[dict(player_uid='vlr:'+p['vlr_player_id'],name=p['name'],agent=p['agent'],
        team_uid=p['team_name']) for p in vlr['roster']]
    reader=FullReader(DEFAULT_CACHE/lock_data()['commit'],Path(__file__).with_name('hud_americas2026.json'),[],ocr=True)
    output.mkdir(parents=True)
    predictions=[]
    for batch,diagnostic in [('review-001','diagnostic-002'),('review-002','diagnostic-003')]:
        original=read(root/batch/'review-manifest.json')
        cached={r['sample_id']:r for r in read(root/diagnostic/'predictions.json')}
        for unit in original['samples']:
            if unit['task']!='hud_life':continue
            side,number=unit['slot_id'].split('-');index=int(number)-1+(5 if side=='right' else 0)
            tracker=SlotBindings(roster);last_ocr=-1e12;name=None;rows=[]
            for frame,evidence in zip(unit['timeline'],cached[unit['sample_id']]['observations']):
                assert frame['video_ms']==evidence['video_ms']
                pts=frame['video_ms'];raw=deepcopy(evidence['evidence'])
                sampled=pts-last_ocr>=999
                if sampled:
                    image=cv2.imread(str(root/batch/frame['context_path']))
                    with reader.cropper.frame_scope(image):
                        crops=reader.cropper.crop_player_info(image)
                        name=reader.text.read([crops[index]['player_name']])[0]
                    last_ocr=pts
                raw['name']=dict(name or {},observed_at_ms=last_ocr)
                # No name cache is fed to the interval manager between OCR samples.
                fresh=deepcopy(raw)
                if not sampled:fresh['name']={'value':None}
                stable=tracker.observe(dict(video_ms=pts,layout=evidence['layout'],slots=[fresh]))[0]
                exact=[p for p in roster if raw['name'].get('value') and
                       raw['name']['value'].casefold()==p['name'].casefold() and raw.get('agent',{}).get('value')==p['agent']]
                rows.append(dict(video_ms=pts,ocr_sampled=sampled,raw_name=raw['name'],
                    agent=raw.get('agent'),layout=evidence['layout'],
                    single_frame=exact[0] if len(exact)==1 else None,stable=stable))
            predictions.append(dict(sample_id=unit['sample_id'],observations=rows,intervals=tracker.intervals))
            store.atomic_json(output/'predictions.json',predictions)
            print(unit['sample_id'],flush=True)
    # Scoring reads corrected references after predictions are frozen.
    refs={r['sample_id']:r for imported in current['authoritative_imports'].values()
        for r in read(root/imported/'human-manifest.json')['samples'] if r['task']=='hud_life'}
    findings=[]
    for unit in predictions:
        ref=refs[unit['sample_id']]
        at=next(o for o in unit['observations'] if o['video_ms']==ref['annotation_video_ms'])
        findings.append(dict(sample_id=unit['sample_id'],expected_name=ref['player_name'],
            expected_team=ref['team_name'],video_ms=ref['annotation_video_ms'],
            raw_name=at['raw_name'],single_frame=at['single_frame'],stable=at['stable']))
    report=dict(purpose='training_development_diagnostic',independent_acceptance=False,
        vlr_cache_sha256=sha(html),predictions_sha256=sha(output/'predictions.json'),
        roster=roster,findings=findings,ocr_period_ms=1000,
        limitations=['One target slot per clip: cross-slot duplicate conflicts not measured',
            'Only exact roster names; verified abbreviation support evaluated separately',
            'Cold-start clips have no earlier alive identity initialization'])
    for mode in ('single_frame','stable'):
        report[mode]=dict(assigned=sum(r[mode] is not None for r in findings),
            name_correct=sum(r[mode] is not None and r[mode]['name'].casefold()==r['expected_name'].casefold() for r in findings),
            total=len(findings))
    store.atomic_json(output/'report.json',report)
    return {k:v for k,v in report.items() if k not in ('findings','roster')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output'):p.add_argument('--'+key,type=Path,required=True)
    print(run(**vars(p.parse_args())))
