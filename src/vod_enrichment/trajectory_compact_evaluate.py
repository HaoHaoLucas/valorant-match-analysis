"""Post-freeze exact-frame diagnostics for compact video identity candidates."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .agent_names import agent_key
from .agent_identity_bundle_loader import file_sha256
from .trajectory_compact_video import read, write
from .player_icon_circle_v2 import _match_center, POLICY


def evaluate(run, selection, reference, config_path, output):
    run, output = Path(run), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new evaluation directory')
    frozen = read(run/'frozen.json')
    if (file_sha256(run/'diagnostic-predictions.json') != frozen['diagnostics_sha256']
            or file_sha256(run/'predictions.json') != frozen['predictions_sha256']
            or frozen['inputs'].get(str(Path(config_path).resolve())) != file_sha256(config_path)):
        raise ValueError('Frozen predictions/config changed')
    diagnostics, config = read(run/'diagnostic-predictions.json'), read(config_path)
    # References are deliberately opened after prediction verification.
    selected, refs = read(selection), read(reference)
    if refs.get('selection_sha256') != file_sha256(selection):
        raise ValueError('Human reference selection mismatch')
    if not refs.get('quality', {}).get('stage0_complete'):
        raise ValueError('Expected frozen complete reference')
    lookup = {(r['map_id'],r['video_ms']):r for r in selected['rows'] if r['kind']=='frame'}
    if len(diagnostics) != len(lookup) or len({(d['map_id'],d['video_ms']) for d in diagnostics}) != len(lookup):
        raise ValueError('Missing or duplicate exact-frame diagnostics')
    counters = defaultdict(Counter); team_counters = defaultdict(Counter); findings=[]; natural=[]
    box=lambda c:{'box':[c[0]-.5,c[1]-.5,c[0]+.5,c[1]+.5]}
    for frame in diagnostics:
        item=lookup[frame['map_id'],frame['video_ms']]
        ref=refs['reviews']['rows'].get(item['id'])
        if not ref or ref['image_sha256']!=item['image_sha256']:
            raise ValueError('Reference image binding mismatch')
        if ref['status'] not in ('confirmed','negative'):
            continue
        roster=config['sources'][frame['map_id']]['roster']
        targets=[a for a in ref['annotations'] if a.get('center_readable')]
        hidden=[a['box'] for a in ref['annotations'] if not a.get('center_readable')]
        ds=frame['observation']['detections']
        match=_match_center([box(d['center_px']) for d in ds], [box(a['center_px']) for a in targets],limit=POLICY['match_center_px'])
        matches={m['prediction_index']:m['target_index'] for m in match['matches']}
        ignored={i for i,d in enumerate(ds) if i not in matches and any(x1<=d['center_px'][0]<=x2 and y1<=d['center_px'][1]<=y2 for x1,y1,x2,y2 in hidden)}
        target_to_detection={target_index:ds[prediction_index]['detection_id'] for prediction_index,target_index in matches.items()}
        for index,target in enumerate(targets):
            if not target.get('player_slot'):
                continue
            registration=config['sources'][frame['map_id']]['registration']
            px=target['center_px'][0]+registration['rect'][0]
            py=target['center_px'][1]+registration['rect'][1]
            projected=[sum(a*b for a,b in zip(row,(px,py,1))) for row in registration['homography']]
            if abs(projected[2])<1e-12:
                raise ValueError('Reference cannot be projected through source registration')
            natural.append(dict(round_uid=frame['round_uid'],video_ms=frame['video_ms'],
                player_uid=roster[target['player_slot']-1]['player_uid'],
                position=[projected[0]/projected[2],projected[1]/projected[2]],
                position_evaluable=True,visible=True,truth_source='exposed_human_development',
                observation_id=target_to_detection.get(index),reference_id=item['id']))
        branches={'old_template':{r['detection_id']:r for r in frame['old_assignments']},
                  'compact_frame':frame['direct_bindings'],'compact_temporal':frame['temporal_bindings']}
        for name,bindings in branches.items():
            for scope in ('all',frame['map_id']):
                c=counters[scope,name];c['frames']+=1
                c['reference_named_centers']+=sum(bool(a.get('player_slot')) for a in targets)
                c['detector_tp']+=match['tp'];c['detector_fp']+=match['fp']-len(ignored);c['detector_fn']+=match['fn']
            for i,d in enumerate(ds):
                if i in ignored:
                    continue
                binding=bindings.get(d['detection_id'],{});uid=binding.get('player_uid')
                target=targets[matches[i]] if i in matches else None
                player=roster[target['player_slot']-1] if target and target.get('player_slot') else None
                # A matched anonymous reference cannot establish identity correctness.
                if target is not None and player is None:
                    continue
                correct=bool(uid and player and uid==player['player_uid'])
                for scope in ('all',frame['map_id']):
                    c=counters[scope,name]
                    c['matched_named_centers']+=bool(player)
                    c['uid_outputs_scored']+=bool(uid)
                    c['uid_correct']+=correct
                    c['uid_wrong_on_named']+=bool(uid and player and not correct)
                    c['uid_on_detector_false_positive']+=bool(uid and not player)
                if name=='compact_frame' and player:
                    raw=frame['classifications'][d['detection_id']]
                    agent_correct = agent_key(raw['candidate_agent']) == agent_key(player['agent'])
                    predicted_team=raw.get('team_uid') if raw.get('team_binding_independent') else None
                    for scope in ('all',frame['map_id']):
                        c=counters[scope,'raw_agent_top1'];c['matched_named_centers']+=1
                        c['agent_correct']+=agent_correct
                        tc=team_counters[scope];tc['matched_named_centers']+=1
                        tc['team_outputs']+=bool(predicted_team)
                        tc['team_correct']+=bool(predicted_team and predicted_team==player.get('team_uid'))
                        tc['color_abstentions']+=raw.get('color_evidence',{}).get('label') is None
                if player and name=='compact_temporal':
                    raw=frame['classifications'][d['detection_id']]
                    row=dict(reference_id=item['id'],map_id=frame['map_id'],round_uid=frame['round_uid'],
                        video_ms=frame['video_ms'],detection_id=d['detection_id'],center_px=d['center_px'],
                        reference_uid=player['player_uid'],reference_agent=player['agent'],predicted_uid=uid,
                        candidate_agent=raw['candidate_agent'],score=raw['score'],reason=binding.get('reason'),
                        reference_image=str((Path(selection).parent/item['image_path']).resolve()),
                        geometry=raw['geometry'],readability_probability=raw['readability_probability'])
                    if not correct or agent_key(raw['candidate_agent']) != agent_key(player['agent']):
                        findings.append(row)
    ratio=lambda a,b:a/b if b else None
    summaries=[]
    for (scope,name),c in sorted(counters.items()):
        row=dict(scope=scope,method=name,**dict(c))
        if name=='raw_agent_top1':
            row['agent_top1_accuracy_on_matched']=ratio(c['agent_correct'],c['matched_named_centers'])
        else:
            row.update(uid_precision_including_detector_fp=ratio(c['uid_correct'],c['uid_outputs_scored']),
                correct_uid_coverage=ratio(c['uid_correct'],c['reference_named_centers']),
                uid_output_coverage=ratio(c['uid_outputs_scored'],c['reference_named_centers']))
        summaries.append(row)
    report=dict(status='exposed_development_diagnostic',independent_acceptance=False,
        reference_frames=len(diagnostics),predictions_sha256=frozen['diagnostics_sha256'],
        reference_sha256=file_sha256(reference),selection_sha256=file_sha256(selection),
        match_radius_px=POLICY['match_center_px'],nearest_frame_scoring=False,
        summaries=summaries,findings=findings,
        team_binding_on_matched_references=[dict(scope=scope,**dict(c),
            precision=ratio(c['team_correct'],c['team_outputs']),
            coverage=ratio(c['team_correct'],c['matched_named_centers']),
            scope_note='Matched readable human player identities joined to roster teams; not independent color gold.')
            for scope,c in sorted(team_counters.items())],limitations=[
            'Some source events were used for training; historical development frames are exposed.',
            'Scoring is limited to readable human centers at exact native PTS, not all continuous frames.',
            'Invisible positions, continuous identity switches and arbitrary new broadcasts remain unassessed.',
            'Detector/HUD evidence and geometry tracks were reused identically; no tracking retraining.'])
    write(output/'report.json',report);write(output/'natural-visible-references.json',natural)
    lines=['# Full-clip identity diagnostics','','Exact native-frame human development references; no independent acceptance.','',
           '| Scope | Method | Correct UID | Scored UID outputs | Named reference centers | Correct UID coverage |',
           '|---|---|---:|---:|---:|---:|']
    for row in summaries:
        if row['method']=='raw_agent_top1':continue
        lines.append(f"| {row['scope']} | {row['method']} | {row.get('uid_correct',0)} | {row.get('uid_outputs_scored',0)} | {row['reference_named_centers']} | {row['correct_uid_coverage']:.1%} |")
    lines+=['',*report['limitations']]
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','selection','reference','config','out'):p.add_argument('--'+name,required=True)
    a=p.parse_args();r=evaluate(a.run,a.selection,a.reference,a.config,a.out)
    print(json.dumps(r['summaries']))


if __name__=='__main__':main()
