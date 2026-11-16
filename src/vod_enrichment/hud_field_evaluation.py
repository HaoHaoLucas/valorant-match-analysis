"""Score only explicitly verified per-field references at exact source PTS."""
from collections import Counter
from .hud_information import integer_candidate
import math


def wilson(correct,total):
    if not total:return None
    z=1.959963984540054;p=correct/total;den=1+z*z/total
    mid=(p+z*z/(2*total))/den
    delta=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return [max(0,mid-delta),min(1,mid+delta)]


def evaluate_resources(observations,references):
    """Exact scoring with source/round independence counts, strata and explicit gates."""
    lookup={}
    for row in observations:
        for s in row['slots']:
            key=(row['asset_id'],row['video_ms'],s['slot_index'])
            if key in lookup:raise ValueError('Duplicate observation')
            lookup[key]=(row,s)
    groups={};findings=[];seen=set()
    for ref in references:
        key=(ref['asset_id'],ref['video_ms'],ref['slot_index'])
        if key not in lookup:raise ValueError('Reference PTS has no exact observation')
        row,slot=lookup[key]
        for name,label in ref.get('labels',{}).items():
            if label.get('verified') is not True:continue
            if (key,name) in seen:raise ValueError('Duplicate field reference')
            seen.add((key,name))
            if label.get('reviewer_type')!='human' or not label.get('reviewer') or label.get('label_source')!='human_video':
                raise ValueError('Human video provenance required')
            if type(label.get('readable')) is not bool:raise ValueError('Explicit readability required')
            f=slot['fields'][name];predicted=f['value'];expected=label.get('value')
            if label.get('crop_sha256')!=(f.get('crop') or {}).get('image_sha256'):
                raise ValueError('Field reference crop mismatch')
            if not label['readable'] and expected is not None:raise ValueError('Unreadable reference must be unknown')
            if label['readable'] and expected is None:raise ValueError('Readable reference needs a value')
            if label.get('validity','applicable')!='applicable':continue
            agent=ref.get('agent') or slot.get('agent') or 'unknown';phase=row['layout']['value'];side=slot.get('screen_side','unknown')
            group=ref.get('event_block')
            for stratum in ('all','agent:'+agent,'layout:'+phase,'side:'+side):
                g=groups.setdefault((name,stratum),dict(counts=Counter(),points=set(),positive=set(),negative=set()))
                c=g['counts'];c['references']+=1
                if label['readable']:
                    c['readable']+=1;c['outputs']+=predicted is not None
                    c['correct']+=type(predicted)==type(expected) and predicted==expected
                    # Adjacent PTS never add independent evidence for the same field/slot/round.
                    point=(ref['asset_id'],group,ref['slot_index'])
                    if group is not None:g['points'].add(point)
                    if name=='ultimate_ready':
                        if type(expected) is not bool:raise ValueError('Ready reference requires bool')
                        c['tp']+=expected is True and predicted is True
                        c['fp']+=expected is False and predicted is True
                        c['fn']+=expected is True and predicted is not True
                        if group is not None:(g['positive'] if expected else g['negative']).add(point)
                else:
                    c['unreadable']+=1;c['unreadable_outputs']+=predicted is not None
            if predicted!=expected or type(predicted)!=type(expected):
                findings.append(dict(key=list(key),field=name,expected=expected,predicted=predicted,
                    readable=label['readable'],crop=f.get('crop'),agent=agent,layout=phase,side=side))
    results={}
    for (name,stratum),g in groups.items():
        c=g['counts'];n=c['readable'];a=c['outputs'];ok=c['correct']
        precision=c['tp']/(c['tp']+c['fp']) if c['tp']+c['fp'] else None
        recall=c['tp']/(c['tp']+c['fn']) if c['tp']+c['fn'] else None
        enough=len(g['points'])>=100 and (name!='ultimate_ready' or (len(g['positive'])>=30 and len(g['negative'])>=30))
        metrics_ok=(precision is not None and precision>=.98 and recall is not None and recall>=.98) if name=='ultimate_ready' else (a>0 and ok/a>=.98 and a/n>=.9)
        results.setdefault(name,{})[stratum]=dict(counts=dict(c),independent_readable_points=len(g['points']),
            accuracy=ok/a if a else None,coverage=a/n if n else None,correct_over_readable=ok/n if n else None,
            accuracy_ci95=wilson(ok,a),coverage_ci95=wilson(a,n),correct_over_readable_ci95=wilson(ok,n),
            precision=precision,recall=recall,precision_ci95=wilson(c['tp'],c['tp']+c['fp']),
            recall_ci95=wilson(c['tp'],c['tp']+c['fn']),
            unreadable_output_rate=c['unreadable_outputs']/c['unreadable'] if c['unreadable'] else None,
            evidence_sufficient=enough,development_thresholds_met=bool(enough and metrics_ok),
            independent_acceptance=False)
    return dict(fields=results,findings=findings,independent_acceptance=False,
                status='field_diagnostic_only_requires_frozen_blind_acceptance')


def evaluate(observations,references):
    lookup={}
    for row in observations:
        for slot in row['slots']:
            key=(row['asset_id'],row['video_ms'],slot['slot_index'])
            if key in lookup:raise ValueError('Duplicate field observation key')
            lookup[key]=slot['fields']
    counts=Counter();life=Counter();readability=Counter();findings=[];seen=set()
    for ref in references:
        key=(ref['asset_id'],ref['video_ms'],ref['slot_index'])
        if key not in lookup:raise ValueError('Reference PTS has no exact observation')
        fields=lookup[key]
        for name,label in ref.get('labels',{}).items():
            if label.get('verified') is not True:continue
            if (key,name) in seen:raise ValueError('Duplicate verified field reference')
            seen.add((key,name))
            if label.get('reviewer_type')!='human' or not label.get('reviewer') or label.get('label_source')!='human_video':
                raise ValueError('Verified field labels require human video provenance')
            if label.get('crop_sha256') is not None and label['crop_sha256']!=(fields.get(name,{}).get('crop') or {}).get('image_sha256'):
                raise ValueError('Field reference crop does not match observation')
            if name=='health':
                if type(label.get('readable')) is not bool:raise ValueError('Explicit HP readability required')
                if label['readable']:
                    value,reason=integer_candidate({'value':label.get('value')},0,100)
                    if value is None:raise ValueError('Readable HP reference requires a valid value')
                elif label.get('value') is not None:raise ValueError('Unreadable HP cannot have a numeric reference')
                counts['health_references']+=1
                readable=fields['health_readability']['value']
                readability[f'{label["readable"]}->{readable or "unknown"}']+=1
                if label['readable']:
                    counts['health_readable_references']+=1
                    predicted=fields['health']['value']
                    if predicted is not None:counts['health_numeric_outputs']+=1
                    if predicted==label['value']:counts['health_exact_correct']+=1
                    else:findings.append(dict(key=list(key),field='health',expected=label['value'],predicted=predicted))
            elif name=='life':
                if label.get('value') not in ('alive','dead','unknown'):raise ValueError('Invalid life reference')
                counts['life_references']+=1
                value=fields['life']['value'] or 'unknown';life[f'{label["value"]}->{value}']+=1
            else:
                counts['unimplemented_field_reference:'+name]+=1
    n=counts['health_readable_references'];assigned=counts['health_numeric_outputs']
    return dict(version='hud-field-evaluation-1',counts=dict(counts),life_confusion=dict(life),
        health_readability_confusion=dict(readability),health_numeric_coverage=assigned/n if n else None,
        health_exact_accuracy_when_output=counts['health_exact_correct']/assigned if assigned else None,
        health_exact_correct_over_readable=counts['health_exact_correct']/n if n else None,findings=findings,
        health_evaluation_status='evaluated_on_explicit_field_labels' if counts['health_references'] else 'unassessed_no_verified_health_labels',
        whole_clip_death_precision=None,whole_clip_death_recall=None)
