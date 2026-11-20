"""Fixed-cell development evaluation; all representative sources remain scored.

No continuous identity-switch gold exists. Group/shared and prior representatives
are diagnostics, not independently established individual trajectories.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def point(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) and 0 <= x <= 100 for x in value))


def index(bundle):
    roster = [p['player_uid'] for p in bundle['roster']]
    if len(roster) != 10 or len(set(roster)) != 10:
        raise ValueError('Ten unique roster UIDs required')
    cells, frames = {}, {}
    for f in bundle['frames']:
        pts = f['video_ms']
        key = f['round_uid'], pts
        if isinstance(pts, bool) or not math.isfinite(pts) or pts < 0 or key in frames:
            raise ValueError('Duplicate or invalid exact frame PTS')
        if len(f['players']) != 10 or {p['player_uid'] for p in f['players']} != set(roster):
            raise ValueError('Ten identical UID slots per frame required')
        frames[key] = f
        for p in f['players']:
            if p.get('position') is not None and not point(p['position']):
                raise ValueError('Invalid baseline position')
            cells[(*key, p['player_uid'])] = p
    return cells, frames


def validate_patches(patches, cells, frames):
    seen = set()
    for patch in patches:
        key = patch['round_uid'], patch['video_ms'], patch['player_uid']
        if key in seen or key not in cells:
            raise ValueError('Duplicate/unknown exact patch cell')
        seen.add(key)
        p, f = cells[key], frames[key[:2]]
        pos = patch['position']
        if pos is not None and not point(pos):
            raise ValueError('Finite within-map patch position required')
        if not isinstance(patch.get('provenance'), dict) or not patch['provenance']:
            raise ValueError('Patch provenance required')
        source = patch.get('position_source', p.get('position_source'))
        if source not in (None, 'observed', 'tracked', 'group_shared', 'interpolated', 'extrapolated', 'prior_only'):
            raise ValueError('Unknown patch position source')
        if source in ('observed', 'tracked') and source != p.get('position_source'):
            raise ValueError('Observed/tracked promotion requires separate evidence contract')
        validity = f.get('validity') or {}
        invalid = (f.get('view_valid') is False or validity.get('layout_valid') is False
                   or validity.get('registration_valid') is False or validity.get('cut') is True)
        if pos != p.get('position') and (p.get('life_state') == 'dead'
                or invalid or p.get('position') is None):
            raise ValueError('Cannot change dead, invalid-view, or ineligible null cells')
    return { (p['round_uid'], p['video_ms'], p['player_uid']): p for p in patches }


def quantile(xs, q):
    if not xs:
        return None
    xs = sorted(xs); at = (len(xs)-1)*q; lo = int(at)
    return xs[lo] + (xs[min(lo+1, len(xs)-1)]-xs[lo])*(at-lo)


def metrics(rows, side):
    errors = [r[side+'_error'] for r in rows if r[side+'_error'] is not None]
    missing = len(rows)-len(errors)
    return dict(reference_cells=len(rows), scored=len(errors), missing=missing,
                coverage=len(errors)/len(rows) if rows else None,
                mean_error=sum(errors)/len(errors) if errors else None,
                fixed_denominator_mean_error=None if missing else sum(errors)/len(rows) if rows else None,
                fixed_denominator_p95_error=None if missing else quantile(errors,.95),
                fixed_denominator_max_error=None if missing else max(errors,default=None),
                median_error=quantile(errors,.5),p95_error=quantile(errors,.95),
                max_error=max(errors,default=None),
                threshold_counts={str(threshold): dict(
                    above=sum(e>threshold for e in errors),missing_failures=missing,
                    total_failures=sum(e>threshold for e in errors)+missing,
                    failure_fraction=(sum(e>threshold for e in errors)+missing)/len(rows) if rows else None)
                    for threshold in (3,5,10,20)},
                within3=sum(e<=3 for e in errors),
                within3_fraction=sum(e<=3 for e in errors)/len(rows) if rows else None)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['before_source'],r['after_source']].append(r)
    paired=[r for r in rows if r['before_error'] is not None and r['after_error'] is not None]
    return dict(before=metrics(rows,'before'),after=metrics(rows,'after'),
                finite_paired_subset=dict(reference_cells=len(paired),
                    excluded_missing_cells=len(rows)-len(paired),
                    before=metrics(paired,'before'),after=metrics(paired,'after')),
                fixed_denominator_verdict='missing_is_failure_no_abstention_gain',
                per_source_transition=[dict(before_source=a,after_source=b,
                    before=metrics(rs,'before'),after=metrics(rs,'after'))
                    for (a,b),rs in sorted(groups.items(),key=lambda x:str(x[0]))])


def compare(before, after, references, windows=()):
    bc,bf=index(before); ac,af=index(after)
    if before['map_uid'] != after['map_uid'] or bc.keys()!=ac.keys() or bf.keys()!=af.keys():
        raise ValueError('Map, exact native PTS and UID cells must be unchanged')
    ordered = lambda b: [(f.get('frame_id'), f['round_uid'], f['video_ms'],
                         tuple(p['player_uid'] for p in f['players'])) for f in b['frames']]
    if ordered(before) != ordered(after):
        raise ValueError('Ordered frame identity, PTS and UID slots must be unchanged')
    rows=[]; seen=set()
    for ref in references:
        key=ref['round_uid'],ref['video_ms'],ref['player_uid']
        if key in seen or key not in bc:
            raise ValueError('Duplicate or unmatched exact reference cell')
        seen.add(key)
        if not point(ref.get('position')):
            raise ValueError('Fixed reference must have finite position')
        a,b=bc[key],ac[key]
        error=lambda p: math.dist(ref['position'],p['position']) if point(p.get('position')) else None
        old,new=error(a),error(b)
        rows.append(dict(round_uid=key[0],video_ms=key[1],player_uid=key[2],
            reference=ref['position'],before_position=a.get('position'),after_position=b.get('position'),
            before_source=a.get('position_source'),after_source=b.get('position_source'),
            before_error=old,after_error=new,delta=new-old if old is not None and new is not None else None,
            before_provenance=a.get('provenance'),after_provenance=b.get('provenance'),
            changed=a.get('position')!=b.get('position'),
            in_window=any(w['round_uid']==key[0] and w['start_video_ms']<=key[1]<w['end_video_ms'] for w in windows)))
    coverage=lambda c:dict(total_slots=len(c),position_slots=sum(point(p.get('position')) for p in c.values()),
        source_counts=dict(Counter(p.get('position_source') or 'dead_or_unestimated' for p in c.values())))
    return rows,dict(before=coverage(bc),after=coverage(ac),exact_pts_unchanged=True,uid_cells_unchanged=True)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def evaluate(before_root, reference_path, output, *, after_root=None, patch_path=None,
             patch_sha256=None, window_path=None):
    if (after_root is None)==(patch_path is None):
        raise ValueError('Choose after-root or frozen patch')
    output=Path(output)
    if output.exists():
        raise ValueError('Use a new output path')
    inputs={}; paths=sorted(Path(before_root).rglob('display-reconstruction.json'))
    if not paths:
        raise ValueError('No display reconstruction inputs')
    for p in paths:
        inputs[str(p.resolve())]=sha256(p)
        if after_root:
            ap=Path(after_root)/p.relative_to(before_root)
            inputs[str(ap.resolve())]=sha256(ap)
    patches=[]
    if patch_path:
        if not patch_sha256 or sha256(patch_path)!=patch_sha256:
            raise ValueError('Expected frozen patch SHA256 mismatch/missing')
        inputs[str(Path(patch_path).resolve())]=patch_sha256
        patches=[json.loads(line) for line in Path(patch_path).read_text().splitlines() if line.strip()]
    windows=read(window_path)['windows'] if window_path else []
    if window_path:inputs[str(Path(window_path).resolve())]=sha256(window_path)
    # References are opened only after candidate inputs and patch are hash frozen.
    inputs[str(Path(reference_path).resolve())]=sha256(reference_path)
    refs=read(reference_path); allrows=[]; cover=[]; used=set();patchused=set()
    for p in paths:
        before=read(p);bc,bf=index(before);rounds={k[0] for k in bc}
        rr=[r for r in refs if r['round_uid'] in rounds]
        for r in rr:
            rk=r['round_uid'],r['video_ms'],r['player_uid']
            if rk in used:raise ValueError('Round duplicated across inputs')
            used.add(rk)
        if after_root:
            after=read(Path(after_root)/p.relative_to(before_root))
        else:
            pp=[r for r in patches if r['round_uid'] in rounds]
            pm=validate_patches(pp,bc,bf);patchused.update(pm)
            # Copy players only; leave observations and expensive evidence shared.
            after={**before,'frames':[{**f,'players':[{**c,**({
                'position':pm[(f['round_uid'],f['video_ms'],c['player_uid'])]['position'],
                'provenance':pm[(f['round_uid'],f['video_ms'],c['player_uid'])]['provenance'],
                'position_source':pm[(f['round_uid'],f['video_ms'],c['player_uid'])].get('position_source',c.get('position_source'))}
                if (f['round_uid'],f['video_ms'],c['player_uid']) in pm else {})} for c in f['players']]} for f in before['frames']]}
        rows,coverage=compare(before,after,rr,windows);allrows+=rows
        cover.append(dict(map_uid=before['map_uid'],round_uids=sorted(rounds),**coverage))
        del before,after,bc,bf
    if len(used)!=len(refs) or (patch_path and len(patchused)!=len(patches)):
        raise ValueError('Unmatched reference or patch cells; denominator cannot shrink')
    for path,digest in inputs.items():
        if sha256(path)!=digest:raise ValueError('Inputs changed during evaluation')
    result=dict(schema_version='trajectory-fixed-cell-audit-1',inputs_sha256=inputs,
        scope='exposed development references; all representative points including ambiguous/prior',
        independent_acceptance=False,continuous_id_switch_gold=False,
        overall=summarize(allrows),changed_references=summarize([r for r in allrows if r['changed']]),
        window_references=summarize([r for r in allrows if r['in_window']]),
        per_round=[dict(round_uid=uid,**summarize([r for r in allrows if r['round_uid']==uid])) for uid in sorted({r['round_uid'] for r in allrows})],
        coverage=cover,cells=allrows)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('before-root','reference','out'):p.add_argument('--'+name,required=True)
    for name in ('after-root','patch','patch-sha256','windows'):p.add_argument('--'+name)
    a=p.parse_args()
    r=evaluate(a.before_root,a.reference,a.out,after_root=a.after_root,patch_path=a.patch,
               patch_sha256=a.patch_sha256,window_path=a.windows)
    print(json.dumps({k:r[k] for k in ('overall','changed_references','window_references')}))


if __name__=='__main__':main()
