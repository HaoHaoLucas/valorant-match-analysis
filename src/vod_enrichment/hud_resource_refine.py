"""Re-run a resource ROI candidate over frozen development frames and raw readers."""
import argparse
from copy import deepcopy
from pathlib import Path
import cv2
from . import store
from .recognition_review import read,sha
from .hud_resource_model import UltimateZeroReader,refine_ultimate
from .hud_information import HudInformation,native_regions
from .recognition_fullscreen import roster_for
from .hud_information_report import run as render
from .hud_field_evaluation import evaluate_resources
from .hud_resource_display import ArmorDisplayPolicy


def run(source,model,reference,output,armor_glyphs=False):
    import torch
    torch.set_num_threads(4)
    source,output=Path(source),Path(output)
    if output.exists():raise ValueError('Use a new candidate run directory')
    receipt=read(source/'observations.json')
    output.mkdir(parents=True)
    names=('hud_resource_model.py','hud_resource_refine.py','hud_information.py','hud_resource_display.py',
        'hud_resource_display_policy.json','hud_armor_digits.py','hud_resources.py','hud_resource_profiles.json','hud_americas2026.json')
    code={n:sha(Path(__file__).with_name(n)) for n in names}
    for n in names:
        target=output/'producer'/n;target.parent.mkdir(exist_ok=True);target.write_bytes(Path(__file__).with_name(n).read_bytes())
    reader=UltimateZeroReader(model)
    layout=Path(__file__).with_name('hud_americas2026.json')
    armor_policy=ArmorDisplayPolicy(sha(layout))
    from .hud_armor_digits import ArmorGlyphReader
    from .valoscribe_backend import DEFAULT_CACHE,lock_data
    glyph_reader=ArmorGlyphReader(DEFAULT_CACHE/lock_data()['commit'],sha(layout)) if armor_glyphs else None
    receipts=[];combined=[];baseline=[];changes=[];raw_receipts=[]
    for pin in receipt['clips']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Source predictions drift')
        old=read(pin['path'])['observations'];baseline.extend(old)
        raw_path=source/'raw'/Path(pin['path']).name
        raw_pin=next(p for p in read(source/'provenance-note.json')['raw_receipts'] if Path(p['path'])==raw_path.resolve())
        if sha(raw_path)!=raw_pin['sha256']:raise ValueError('Source raw drift')
        raws=read(raw_path)['observations']
        if len(raws)!=len(old):raise ValueError('Raw timeline length mismatch')
        mid=old[0]['source_group']['map_id'];roster,aliases,roster_pin=roster_for(mid)
        adapter=HudInformation(layout,roster,output/'evidence',asset_id=old[0]['asset_id'],round_uid=old[0]['round_uid'],aliases=aliases,
            semantic_config=Path(__file__).with_name('hud_resource_profiles.json'),game_version='unverified')
        rows=[];newraws=[]
        for previous,raw in zip(old,raws):
            if previous['video_ms']!=raw['video_ms']:raise ValueError('Timeline mismatch')
            frame=previous['source_frame']
            if sha(frame['path'])!=frame['sha256']:raise ValueError('Source frame drift')
            image=cv2.imread(frame['path']);raw=deepcopy(raw)
            if raw['layout']=='active':
                for i,slot in enumerate(raw['slots']):
                    x,y,w,h=native_regions(adapter.config,raw['layout'],i,image.shape)['ultimate']
                    before=deepcopy(slot['ultimate']);slot['ultimate']=refine_ultimate(before,image[y:y+h,x:x+w],reader)
                    x,y,w,h=native_regions(adapter.config,raw['layout'],i,image.shape)['armor']
                    slot['armor']=armor_policy.apply(slot.get('armor',{}),image[y:y+h,x:x+w],phase=raw['layout'],
                        card_visible=slot.get('card_status')=='active_bar_candidate')
                    if glyph_reader:
                        slot['armor']=glyph_reader.refine(slot['armor'],image[y:y+h,x:x+w],phase=raw['layout'],
                            card_visible=slot.get('card_status')=='active_bar_candidate')
                    if before.get('points')!=slot['ultimate'].get('points'):
                        changes.append(dict(asset_id=previous['asset_id'],video_ms=raw['video_ms'],slot_index=i,
                            before=before.get('points'),after=slot['ultimate']['points'],model=slot['ultimate']['zero_model']))
            result=adapter.observe(image,raw);result.update(source_frame=frame,source_group=previous['source_group'])
            rows.append(result);newraws.append(raw)
        path=output/'clips'/Path(pin['path']).name;store.atomic_json(path,dict(observations=rows))
        raw_target=output/'raw'/path.name
        store.atomic_json(raw_target,dict(observations=newraws));combined.extend(rows)
        raw_receipts.append(dict(path=str(raw_target.resolve()),sha256=sha(raw_target)))
        receipts.append(dict(clip_id=pin['clip_id'],path=str(path.resolve()),sha256=sha(path),roster_pin=roster_pin))
        print(pin['clip_id'],len(rows),'refined frames',flush=True)
    if any(sha(Path(__file__).with_name(n))!=h for n,h in code.items()):raise ValueError('Code drift')
    store.atomic_json(output/'observations.json',dict(clips=receipts,code_sha256=code,model_sha256=sha(model),
        source_receipt_sha256=sha(source/'observations.json'),independent_acceptance=False))
    store.atomic_json(output/'provenance-note.json',dict(raw_receipts=raw_receipts))
    # Human references open only after candidate predictions are frozen.
    refs=read(reference)['references']
    before=evaluate_resources(baseline,refs);after=evaluate_resources(combined,refs)
    report=dict(purpose='resource_ROI_candidate_development_comparison',baseline=before,candidate=after,
        model_report=read(model),changed_points=len(changes),changes=changes,
        model_training_split='round1_train_round2_development',
        evaluation_reference_sha256=sha(reference),default_enabled=False,independent_acceptance=False,
        limitations=['No calibration or independent test; all references prediction-exposed',
            'Model standalone errors must not override positive ring readings',
            'Armor blank means zero by explicit human-confirmed layout policy; obscured/inactive cards stay unknown'])
    report['armor_glyph_candidate_enabled']=armor_glyphs
    report['unchanged_fields_check']={name:all(a['value']==b['value'] for old,new in zip(baseline,combined)
        for s,t in zip(old['slots'],new['slots']) for a,b in [(s['fields'][name],t['fields'][name])])
        for name in baseline[0]['slots'][0]['fields'] if name not in ('armor','ultimate_points','ultimate_ready')}
    if not all(report['unchanged_fields_check'].values()):raise ValueError('Unrelated field values changed')
    store.atomic_json(output/'report.json',report);render(output,reference)
    summary={}
    for n in after['fields']:
        summary[n]=dict(before=before['fields'][n]['all']['counts'],after=after['fields'][n]['all']['counts'])
    store.atomic_json(output/'comparison-summary.json',summary)
    return dict(changed_points=len(changes),fields=summary,output=str(output.resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','model','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--armor-glyphs',action='store_true')
    print(run(**vars(p.parse_args())))
