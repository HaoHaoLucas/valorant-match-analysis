"""Read-only Stage 1 outputs. No inference, training or implicit reference reads.

API: check(bundles), report(bundles), review(bundles, sources, output,
challenge_windows=()), evaluate(predictions, *, expected_sha256, selection,
reference, slot_uids, expected_frames=100). Bundles are {source_key: Bundle}.
The caller freezes the predictions JSON BEFORE evaluate; only evaluate opens
reference. selection is Stage 0 selection.json; slot_uids maps asset_id to ten
stable player UIDs in human slot order. No nearest-PTS matching is permitted.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from .trajectory_schema import TrajectoryBundle, prediction_crosses_interruption

UNASSESSED = ('identity_switches', 'identity_recovery_time_ms',
              'gap_position_error_px', 'wall_crossing_rate', 'calibration_error',
              'broadcast_latency_ms', 'continuous_trajectory_accuracy')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _bundles(values):
    return {key: TrajectoryBundle.model_validate(value) for key, value in values.items()}


def check(bundles):
    """Validate actual trajectory contracts plus required source/round bindings."""
    errors = []
    try:
        values = _bundles(bundles)
        for source, bundle in values.items():
            if bundle.schema_version != 'trajectory-2':
                errors.append(f'{source}: trajectory-2 required')
            for state in bundle.states:
                ctx = bundle.rounds.get(state.round_uid)
                if ctx is None or not ctx.video_start_ms <= state.video_ms < ctx.video_end_ms:
                    errors.append(f'{source}: {state.state_id}: missing context or PTS outside round')
    except (ValueError, TypeError) as exc:
        errors.append(str(exc))
    return {'status': 'passed' if not errors else 'failed', 'errors': errors,
            'stage1_complete': False, 'scope': 'schema and binding checks only'}


def report(bundles):
    """Descriptive sample counts, never inferred time coverage or acceptance."""
    validation = check(bundles)
    if validation['errors']:
        raise ValueError('; '.join(validation['errors']))
    rows = []
    for source, bundle in _bundles(bundles).items():
        for rid, ctx in bundle.rounds.items():
            frames = [s for s in bundle.states if s.round_uid == rid]
            counts = Counter(p.obs_status or 'dead' for s in frames for p in s.players)
            rows.append({'source': source, 'asset_id': ctx.asset_id, 'round_uid': rid,
                         'mode': bundle.mode, 'sampled_frames': len(frames),
                         'player_sample_counts': dict(counts),
                         'invalid_view_frames': sum(not s.view_valid for s in frames),
                         'round_video_ms': ctx.video_end_ms - ctx.video_start_ms})
    return {'status': 'descriptive_only', 'stage1_complete': False, 'rows': rows,
            'metrics': {key: {'value': None, 'status': 'unassessed',
                         'reason': 'Requires independent task-specific reference'} for key in UNASSESSED},
            'limitations': ['Sample counts do not measure duration coverage or accuracy',
                           'Historical exposed material is development diagnostics, not blind evaluation']}


def path_segments(bundle, round_uid, player_uid, *, max_gap_ms=250):
    """Never bridge missing/unknown/dead frames, life segments or clock breaks."""
    if not math.isfinite(max_gap_ms) or max_gap_ms <= 0:
        raise ValueError('Positive finite gap required')
    bundle = TrajectoryBundle.model_validate(bundle)
    ctx = bundle.rounds[round_uid]
    segments, current, previous, life = [], [], None, None
    for frame in bundle.states:
        if frame.round_uid != round_uid:
            continue
        player = next(p for p in frame.players if p.player_uid == player_uid)
        known = frame.view_valid and player.position is not None
        interrupted = previous is not None and (frame.video_ms - previous > max_gap_ms or
                       prediction_crosses_interruption(ctx, previous, frame.video_ms))
        if not known or interrupted or life != player.life_segment_id:
            if current:
                segments.append(current)
            current = []
        if known:
            current.append({'video_ms': frame.video_ms, 'position': list(player.position)})
        previous, life = frame.video_ms, player.life_segment_id
    if current:
        segments.append(current)
    return segments


def evaluate(predictions, *, expected_sha256, selection, reference, slot_uids, expected_frames=100):
    """Score hash-pinned frozen diagnostics at exact source PTS; no inference.

    predictions JSON is a mapping accepted by report(). Caller must persist its
    hash before calling. References cannot affect generation through this API.
    Detection scoring uses one-to-one native center matches under the frozen
    v2 radius. Identity scoring compares assigned detection UIDs against human
    slots. Legacy UID-conditioned center error fields remain available.
    """
    raw = Path(predictions).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError('Frozen prediction SHA256 mismatch')
    bundles = _bundles(json.loads(raw))
    validation = check(bundles)
    if validation['errors'] or not bundles:
        raise ValueError('Frozen predictions lack valid source-bound bundles')
    selected = _read(selection)['rows']
    frames = [r for r in selected if r['kind'] == 'frame']
    keys = [(r['asset_id'], r['video_ms']) for r in frames]
    if len(frames) != expected_frames or len(set(keys)) != len(keys):
        raise ValueError('Expected unique exact-PTS reference frames')
    indexes, observations = {}, {}
    for bundle in bundles.values():
        for state in bundle.states:
            ctx = bundle.rounds.get(state.round_uid)
            if ctx is None:
                raise ValueError('Evaluation requires source context')
            key = (ctx.asset_id, state.video_ms, bundle.mode)
            if key in indexes:
                raise ValueError('Duplicate source/PTS/mode prediction')
            indexes[key] = state
        for obs in bundle.observations:
            for detection in obs.detections:
                observations[(obs.asset_id, obs.video_ms, bundle.mode, detection.detection_id)] = detection
    # Human labels are opened only after frozen predictions have been validated.
    refs = _read(reference)
    if not refs.get('quality', {}).get('stage0_complete'):
        raise ValueError('Evaluation requires frozen complete Stage 0 reference')
    selection_digest = hashlib.sha256(Path(selection).read_bytes()).hexdigest()
    if refs.get('selection_sha256') != selection_digest:
        raise ValueError('Selection differs from frozen Stage 0 reference')
    records = refs['reviews']['rows']
    modes = sorted({b.mode for b in bundles.values()})
    from .player_icon_circle_v2 import POLICY, _match_center
    radius = POLICY['match_center_px']

    findings = []

    def score(items, mode, *, collect=False):
        errors, matched, missing, eligible, unknown = [], 0, 0, 0, 0
        life_correct, life_total = 0, 0
        confusion = {t: {p: 0 for p in ('alive', 'dead', 'unknown')}
                     for t in ('alive', 'dead', 'unknown')}
        tp = fp = fn = masked = detector_frames = 0
        identity_targets = identity_matched = identity_assigned = identity_correct = 0
        for item in items:
            rec = records.get(item['id'])
            if rec is None or rec.get('image_sha256') != item['image_sha256']:
                raise ValueError('Reference missing or image binding mismatch')
            uids = slot_uids[item['asset_id']]
            if len(uids) != 10 or len(set(uids)) != 10:
                raise ValueError('Explicit ten-slot UID mapping required')
            key = (item['asset_id'], item['video_ms'], mode)
            state = indexes.get(key)
            if state is None:
                missing += 1
            else:
                matched += 1
            players = {p.player_uid: p for p in state.players} if state else {}
            issues = Counter()
            for uid, target in zip(uids, rec.get('life_states', [])):
                prediction = players[uid].life_state if uid in players else 'unknown'
                confusion[target][prediction] += 1
                if target in ('alive', 'dead'):
                    life_total += 1
                    life_correct += prediction == target
                    if prediction != target:
                        issues['life_unknown' if prediction == 'unknown' else 'life_mismatch'] += 1
            if rec.get('status') not in ('confirmed', 'negative'):
                continue
            annotations = rec.get('annotations', [])
            targets = [a for a in annotations if a.get('center_readable')]
            unreadable = [a['box'] for a in annotations if not a.get('center_readable')]
            ds = [d for (asset, pts, m, _), d in observations.items()
                  if (asset, pts, m) == key]
            as_box = lambda center: {'box': [center[0]-0.5, center[1]-0.5,
                                             center[0]+0.5, center[1]+0.5]}
            match = _match_center([as_box(d.center_px) for d in ds],
                                  [as_box(a['center_px']) for a in targets], limit=radius)
            matched_ids = {m['prediction_index'] for m in match['matches']}
            # Only unmatched detections inside unreadable target boxes are ignored.
            ignored = sum(i not in matched_ids and any(
                x1 <= d.center_px[0] <= x2 and y1 <= d.center_px[1] <= y2
                for x1, y1, x2, y2 in unreadable) for i, d in enumerate(ds))
            detector_frames += 1
            tp += match['tp']; fp += match['fp'] - ignored; fn += match['fn']; masked += ignored
            issues['detector_false_positive'] = match['fp'] - ignored
            issues['detector_missed'] = match['fn']
            assigned = {did: player.player_uid for player in players.values()
                        if player.identity_status == 'assigned' for did in player.detection_ids}
            identity_targets += sum(bool(a.get('player_slot')) for a in targets)
            for m in match['matches']:
                target = targets[m['target_index']]
                if not target.get('player_slot'):
                    continue
                identity_matched += 1
                uid = assigned.get(ds[m['prediction_index']].detection_id)
                identity_assigned += uid is not None
                identity_correct += uid == uids[target['player_slot'] - 1]
                if uid != uids[target['player_slot'] - 1]:
                    issues['identity_unassigned' if uid is None else 'identity_mismatch'] += 1
            if collect and any(issues.values()):
                findings.append(dict(reference_id=item['id'], asset_id=item['asset_id'],
                    video_ms=item['video_ms'], mode=mode, issues={k: v for k, v in issues.items() if v},
                    scope='post_freeze_exact_pts_development_diagnostic'))
            # Preserve legacy UID-conditioned center metrics for existing consumers.
            for annotation in annotations:
                slot = annotation.get('player_slot')
                if not slot or not annotation.get('center_readable'):
                    continue
                eligible += 1
                player = players.get(uids[slot - 1])
                named = [observations.get((*key, did)) for did in player.detection_ids] if player else []
                named = [d for d in named if d is not None]
                if len(named) != 1:
                    unknown += 1
                else:
                    errors.append(math.dist(named[0].center_px, annotation['center_px']))
        ratio = lambda a, b: a / b if b else None
        return {'mode': mode, 'exact_pts_matched_frames': matched,
                'missing_exact_pts_frames': missing, 'eligible_named_centers': eligible,
                'scored_named_centers': len(errors), 'unscored_named_centers': unknown,
                'native_center_mean_error_px': ratio(sum(errors), len(errors)),
                'life_correct': life_correct, 'life_denominator': life_total,
                'life_accuracy': ratio(life_correct, life_total), 'life_confusion': confusion,
                'life_reference_unknown': sum(confusion['unknown'].values()),
                'life_unknown_fraction': ratio(sum(confusion[t]['unknown'] for t in ('alive', 'dead')), life_total),
                'life_predicted_unknown': sum(v['unknown'] for v in confusion.values()),
                'detector_scored_frames': detector_frames, 'detector_tp': tp,
                'detector_fp': fp, 'detector_fn': fn, 'detector_unscorable_predictions': masked,
                'detector_recall': ratio(tp, tp+fn), 'detector_precision': ratio(tp, tp+fp),
                'identity_targets': identity_targets, 'identity_matched': identity_matched,
                'identity_assigned': identity_assigned, 'identity_correct': identity_correct,
                'identity_accuracy': ratio(identity_correct, identity_assigned),
                'identity_coverage': ratio(identity_assigned, identity_targets),
                'identity_correct_fraction': ratio(identity_correct, identity_targets),
                'metric_status': {name: ('assessed' if denominator else 'unassessed')
                                  for name, denominator in {
                                      'detector_recall': tp+fn, 'detector_precision': tp+fp,
                                      'identity_accuracy': identity_assigned,
                                      'identity_coverage': identity_targets,
                                      'life_accuracy': life_total,
                                      'native_center_mean_error_px': len(errors)}.items()}}

    strata = sorted({(r.get('map_id', r['asset_id']), r.get('review_group', 'unknown')) for r in frames})
    stratified = [{**score([r for r in frames if
                    (r.get('map_id', r['asset_id']), r.get('review_group', 'unknown')) == (mid, group)], mode),
                   'map_id': mid, 'review_group': group,
                   'asset_ids': sorted({r['asset_id'] for r in frames if
                       (r.get('map_id', r['asset_id']), r.get('review_group', 'unknown')) == (mid, group)})}
                  for mid, group in strata for mode in modes]
    return {'status': 'development_diagnostic', 'prediction_sha256': digest,
            'reference_frames': len(frames), 'rows': [score(frames, mode, collect=True) for mode in modes],
            'diagnostic_findings': findings,
            'stratified_rows': stratified, 'stage1_complete': False,
            'matching_policy': {'source': 'player_icon_circle_v2.POLICY', 'match_center_px': radius,
                                'assignment': 'maximum_cardinality_then_minimum_distance',
                                'unreadable_boxes': 'mask_unmatched_predictions_only'},
            'metric_definitions': {'identity_accuracy': 'correct / assigned matched named targets',
                                   'identity_coverage': 'assigned matched named targets / all readable named targets',
                                   'life_accuracy': 'correct alive/dead / known reference life; unknown prediction is incorrect'},
            'unassessed': list(UNASSESSED), 'nearest_pts_matching': False}


def review(bundles, sources, output, *, challenge_windows=()):
    """Write offline HTML; sources maps bundle keys to browser-usable video URLs.

    Full-source video URLs have zero offset. Serve HTML and media via HTTP for
    browser seeking. Field evidence is shown verbatim; nothing is confirmed.
    """
    sources = {k: (v.resolve().as_uri() if isinstance(v, Path) else str(v)) for k, v in sources.items()}
    summary = report(bundles)
    payload = {'bundles': {k: b.model_dump(mode='json') for k, b in _bundles(bundles).items()},
               'sources': sources, 'challenge_windows': list(challenge_windows), 'report': summary}
    if set(payload['bundles']) - set(sources):
        raise ValueError('Every bundle requires a source video URL')
    payload['segments'] = {}
    for source, bundle in _bundles(bundles).items():
        payload['segments'][source] = {}
        for rid in bundle.rounds:
            ids = {p.player_uid for f in bundle.states if f.round_uid == rid for p in f.players}
            payload['segments'][source][rid] = {uid: path_segments(bundle, rid, uid) for uid in sorted(ids)}
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    page = '''<!doctype html><meta charset="utf-8"><title>Stage 1 trajectory review</title>
<style>body{font:15px system-ui;margin:20px;background:#111;color:#eee}video{width:65vw;display:block}#videoBox{position:relative;display:inline-block}#overlay{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;background:transparent}#plot{background:#222}pre{white-space:pre-wrap}button,select{margin:5px}</style>
<h1>Stage 1 review — candidate outputs</h1><p>Open this HTML locally with file video URLs, or serve the HTML and media together via HTTP. The source selector includes mode; metrics compare each source/round/mode separately. Unknown and interrupted paths are disconnected.</p><select id="source"></select><select id="round"></select>
<div id="windows"></div><div id="videoBox"><video id="video" controls></video><canvas id="overlay"></canvas></div><canvas id="plot" width="420" height="420"></canvas>
<p id="pts"></p><h2>Paired mode differences</h2><pre id="differences"></pre><pre id="fields"></pre><details><summary>Metrics and limitations</summary><pre id="metrics"></pre></details>
<script id="data" type="application/json">DATA</script><script>
const D=JSON.parse(document.getElementById('data').textContent), S=document.getElementById('source'),R=document.getElementById('round'),V=document.getElementById('video'),C=document.getElementById('plot'),G=C.getContext('2d');
for(const k of Object.keys(D.bundles)){S.add(new Option(k+' / '+D.bundles[k].mode,k));}
function seek(ms){V.currentTime=ms/1000;}
function load(){let b=D.bundles[S.value];V.src=D.sources[S.value];R.replaceChildren();for(const r of Object.keys(b.rounds))R.add(new Option(r,r));choose();}
function choose(){const b=D.bundles[S.value],c=b.rounds[R.value];if(!c)return;seek(c.video_start_ms);let w=document.getElementById('windows');w.replaceChildren();for(const x of D.challenge_windows){if(x.asset_id!==c.asset_id||x.round_uid!==R.value||(x.mode&&x.mode!==b.mode))continue;let t=document.createElement('button');t.textContent=x.label||'Challenge '+x.start_ms;t.onclick=()=>seek(x.start_ms);w.append(t);}}
function blocked(ctx,start,end){
 if(end<ctx.video_start_ms||end>=ctx.video_end_ms)return 'outside round';
 if(!ctx.spans.some(s=>s.kind==='live'&&s.video_start_ms<=start&&end<s.video_end_ms))return 'pause/replay/missing/unmapped time';
 for(const i of [...ctx.invalid_views,...ctx.registration_interruptions])if(i.start_video_ms<=end&&(i.end_video_ms===null||i.end_video_ms>start))return i.reason;
 return null;
}
function sampleCell(fs,now,ctx){
 let frame=null;for(const candidate of fs){if(candidate.video_ms>now)break;frame=candidate;}
 if(!frame)return {frame:null,reason:'before first sample'};
 const age=now-frame.video_ms,reason=age>250?'sample expired (>250ms)':blocked(ctx,frame.video_ms,now);
 if(reason)return {frame:null,reason};
 if(!frame.view_valid)return {frame:null,reason:'invalid view'};
 return {frame,age,reason:null};
}
function draw(now){
 const b=D.bundles[S.value],ctx=b.rounds[R.value],O=document.getElementById('overlay');
 O.width=V.videoWidth||1;O.height=V.videoHeight||1;
 const OG=O.getContext('2d');OG.clearRect(0,0,O.width,O.height);G.clearRect(0,0,420,420);if(!ctx)return;
 const cell=sampleCell(b.states.filter(s=>s.round_uid===R.value),now,ctx),f=cell.frame;
 document.getElementById('pts').textContent='Source '+ctx.asset_id+' / '+R.value+' / '+b.mode+' / video PTS '+now.toFixed(2)+' ms / '+(f?'sample at '+f.video_ms+' ms; age '+cell.age.toFixed(2)+' ms (held coordinates; no interpolation)':cell.reason);
 const obs=f?b.observations.filter(o=>o.asset_id===ctx.asset_id&&o.round_uid===R.value&&o.video_ms===f.video_ms):[];
 document.getElementById('fields').textContent=f?JSON.stringify({state:f,field_provenance:{observations:obs,time_context:ctx},break_reasons:f.players.filter(p=>!p.position).map(p=>({player_uid:p.player_uid,reason:p.unknown_reason||p.life_state}))},null,2):'No exact prediction displayed: '+cell.reason+'; no interpolation';
 const paired=[];
 for(const [key,other] of Object.entries(D.bundles)){
  if(other.mode===b.mode)continue;const context=other.rounds[R.value];if(!context||context.asset_id!==ctx.asset_id)continue;
  const exact=f?other.states.find(s=>s.round_uid===R.value&&s.video_ms===f.video_ms):null;
  const changes=exact?f.players.flatMap(p=>{const q=exact.players.find(q=>q.player_uid===p.player_uid);return JSON.stringify(p)===JSON.stringify(q)?[]:[{player_uid:p.player_uid,current:p,paired:q||null}]}):[];
  paired.push({source:key,mode:other.mode,asset_id:ctx.asset_id,round_uid:R.value,sample_pts:f?.video_ms??null,status:exact?'paired exact PTS':'no exact paired sample',differences:changes});
 }
 document.getElementById('differences').textContent=JSON.stringify(paired.length?paired:[{status:'no paired mode for this asset and round'}],null,2);
 if(!f)return;
 for(const segments of Object.values(D.segments[S.value][R.value]||{}))for(const segment of segments){
  const points=segment.filter(p=>p.video_ms<=f.video_ms);if(points.length<2)continue;
  G.beginPath();G.strokeStyle='#477c70';points.forEach((p,i)=>{const x=p.position[0]*4.2,y=p.position[1]*4.2;i?G.lineTo(x,y):G.moveTo(x,y)});G.stroke();
 }
 for(const p of f.players){if(!p.position)continue;G.beginPath();G.arc(p.position[0]*4.2,p.position[1]*4.2,4,0,7);G.fillStyle=p.obs_status==='observed'?'#70efb2':'#f0bd60';G.fill();G.fillText(p.player_uid,p.position[0]*4.2+6,p.position[1]*4.2);}
 for(const o of obs){
  if(!o.view_valid)continue;const [rx,ry,rw,rh]=o.roi_px;
  OG.strokeStyle='#f0bd60';OG.lineWidth=Math.max(1,O.width/960);OG.strokeRect(rx,ry,rw,rh);
  for(const d of o.detections){
   const nx=(rx+d.center_px[0])/O.width,ny=(ry+d.center_px[1])/O.height,x=nx*O.width,y=ny*O.height;
   OG.beginPath();OG.arc(x,y,Math.max(3,O.width/320),0,Math.PI*2);OG.stroke();
   const owner=f.players.find(p=>p.detection_ids.includes(d.detection_id));OG.fillStyle='#70efb2';OG.font=Math.max(12,O.width/100)+'px sans-serif';OG.fillText(d.detection_id+' / '+(owner?.player_uid||'unassigned'),x+6,y-6);
  }
 }
}

S.onchange=load;R.onchange=choose;V.ontimeupdate=()=>draw(V.currentTime*1000);if(V.requestVideoFrameCallback){const cb=(_,m)=>{draw(m.mediaTime*1000);V.requestVideoFrameCallback(cb)};V.requestVideoFrameCallback(cb);}
document.getElementById('metrics').textContent=JSON.stringify(D.report,null,2);load();
</script>'''.replace('DATA', data)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding='utf-8')
    return {'review_html': str(target.resolve()), 'stage1_complete': False}
