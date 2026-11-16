"""Publish explicitly inspected ownership references as candidate geometry, never activation."""
import json
from .store import ROOT,load,append_correction
from .schema import Correction
from .replay import context


def main():
    refs=[json.loads(s) for s in (ROOT/'validation/attribution-reference.jsonl').read_text(encoding='utf-8').splitlines()]
    count=0
    for ref in refs:
        if not ref.get('reference_readable') or ref.get('reviewer_type')!='assistant_visual_review':continue
        mid,n=ref['map_id'],ref['round_num'];data,history=load(mid,n)
        rid='review-'+ref['reference_id']
        if any(r['id']==rid for r in data['utility_instances']):continue
        ctx=context(mid,n);cast=next(c for c in ctx['casts'] if c['id']==ref['prompt_cast_id'])
        assert cast['player_id']==ref['reference_player_id'] and cast['ability_id']==ref['ability_id']
        at=ref['reference_action_ms'];e=min(ref['evidence'],key=lambda e:abs(e['action_ms']-at))
        ev={k:e[k] for k in ('asset_id','video_ms','crop')};ev['frame_ms']=1000/59.94005994005994
        quality={'status':'candidate','method':'manual','score':0,'time_error_ms':None,'spatial_error_percent':None,
                 'reason':'Assistant ownership review with approximate native geometry; timing and spatial precision not measured'}
        row={'id':rid,'category':ref['kind'],'player_id':cast['player_id'],'ability_id':cast['ability_id'],'cast_id':cast['id'],
             'deployed_ms':None,'activation_state':'unknown','active_intervals':[],
             'observed_intervals':[{'start_ms':at,'end_ms':at+ev['frame_ms']}],
             'geometry_frames':[{'action_ms':at,'valid_until_ms':at+ev['frame_ms'],'geometry':ref['reference_geometry'],'evidence':ev,'quality':quality}],
             'evidence':[ev],'quality':quality,
             'attribution':{'status':'reviewed','method':'manual','group_id':'cast-'+cast['id'],
                 'candidates':[{'cast_id':cast['id'],'player_id':cast['player_id'],'ability_id':cast['ability_id'],'reason':'native reference review'}],
                 'evidence':[ev],'reason':ref['reference_reason'],
                 'features':{'reviewer_type':'assistant_visual_review','reference_id':ref['reference_id'],'not_human_ground_truth':True}}}
        change=Correction(expected_revision=len(history),generation=data['generation'],operation='upsert',collection='utility_instances',record_id=rid,
                          record=row,note='Assistant native-frame ownership inspection, not human annotation. '+ref['reference_reason']+' Geometry is approximate; effect time remains unknown.')
        append_correction(mid,n,change);count+=1
    print(json.dumps({'published_reviewed_ownership_examples':count}),flush=True)


if __name__=='__main__':main()
