"""Auditable 29-agent identity candidates. Public boxes never certify circles.

Run ``python -m src.vod_enrichment.agent_identity_data audit-public --raw ... --out ...``.
Outputs are exclusive-create snapshots; source downloads and reference labels stay intact.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import html
import json
import math
from pathlib import Path
import re

VERSION = 'agent-identity-data-1'
MODEL_AGENTS = ('astra', 'breach', 'brimstone', 'chamber', 'clove', 'cypher',
                'deadlock', 'fade', 'gekko', 'harbor', 'iso', 'jett', 'kayo',
                'killjoy', 'neon', 'omen', 'phoenix', 'raze', 'reyna', 'sage',
                'skye', 'sova', 'tejo', 'viper', 'vyse', 'waylay', 'yoru', 'veto', 'miks')
AGENTS29 = MODEL_AGENTS
SPLITS = ('train', 'validation', 'independent_test', 'development')
EDITABLE = {'sample_id', 'protected_sha256', 'decision', 'agent', 'readability', 'is_player', 'reason', 'domain', 'orientation', 'alignment_confirmation'}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def protected_sha256(row):
    """Bind a review to every original field, including candidate provenance."""
    return digest(json.dumps(row, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode())


def write_json(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def model_agent_label(label):
    """Return the portrait classifier label for a display or training agent name."""
    if not isinstance(label, str):
        return label
    key = label.casefold()
    return {'kay/o': 'kayo', 'brimstione': 'brimstone'}.get(key, key)


def canonical_class(name):
    side, label = name.split('_', 1)
    label = model_agent_label(label)
    if side not in ('Ally', 'Enemy') or label not in MODEL_AGENTS:
        raise ValueError(f'unsupported public class: {name}')
    return label


def source_family(filename):
    """Conservative video family; frame/Roboflow descendants share one allocation.

    A filename family is not a verified match/series. Unknown provenance is train only.
    """
    frame = filename.split('.rf.')[0]
    if re.match(r'^frame[_-]*\d+', frame, flags=re.I):
        return frame, 'unknown-source'
    family = re.split(r'[_-]frame[_-]*\d+', frame, flags=re.I)[0]
    return frame, family or 'unknown-source'


def readiness(rows):
    result = {}
    for agent in MODEL_AGENTS:
        valid = [r for r in rows if r.get('agent') == agent and r.get('identity_eligible') is True
                 and r.get('review_state') in ('human_verified', 'external_reviewed')
                 and r.get('readability') == 'readable' and r.get('is_player') is True]
        train = [r for r in valid if r.get('split') == 'train']
        real = [r for r in train if r.get('label_source') == 'human_video'
                and not r.get('augmentation') and r.get('series_id')]
        val = [r for r in valid if r.get('split') == 'validation' and r.get('label_source') == 'human_video'
               and not r.get('augmentation') and r.get('previously_used') is False and r.get('series_id')]
        test = [r for r in valid if r.get('split') == 'independent_test' and r.get('label_source') == 'human_video'
                and not r.get('augmentation') and r.get('previously_used') is False
                and r.get('prediction_seen') is False and r.get('series_id')]
        # Duplicate/augmented crops cannot fill a sampling quota.
        unique = lambda rs: len({r.get('quota_group_id') or ((r.get('source_id'), r.get('parent_frame'), r.get('agent'))
                                if r.get('parent_frame') else r.get('pixel_sha256'))
                                for r in rs if r.get('pixel_sha256')})
        tr, rr, vv, tt = map(unique, (train, real, val, test))
        ts, xs = len({r['series_id'] for r in real}), len({r['series_id'] for r in test})
        result[agent] = dict(train=tr, real_train=rr, train_series=ts, validation=vv,
                             independent_test=tt, test_series=xs, first_pass_missing=max(0, 100-tr),
                             formal_missing=dict(train=max(0, 300-tr), real_train=max(0, 100-rr),
                                                 train_series=max(0, 3-ts), validation=max(0, 60-vv),
                                                 independent_test=max(0, 100-tt), test_series=max(0, 2-xs)))
    return result


def audit_manifest(manifest, formal=False):
    errors, ids, allocations = [], set(), defaultdict(dict)
    rows = manifest.get('samples', [])
    if not rows:
        errors.append('empty sample inventory')
    for row in rows:
        sid, split = row.get('sample_id'), row.get('split')
        if not sid or sid in ids:
            errors.append(f'{sid}: missing or duplicate sample_id')
        ids.add(sid)
        if split not in SPLITS:
            errors.append(f'{sid}: invalid split')
        for key in ('source_id', 'group_id', 'image_path', 'image_sha256', 'pixel_sha256', 'source_image_sha256'):
            if not row.get(key):
                errors.append(f'{sid}: missing {key}')
        for key in ('series_id', 'source_family', 'group_id', 'parent_frame', 'pixel_sha256', 'source_image_sha256', 'image_pixel_sha256'):
            value = row.get(key)
            if value:
                previous = allocations[key].setdefault(value, split)
                if previous != split:
                    errors.append(f'{sid}: {key} crosses splits')
        if not row.get('series_id') and split != 'train':
            errors.append(f'{sid}: unknown series is training only')
        if str(row.get('series_id')) == '274' and split != 'development':
            errors.append(f'{sid}: historical development series 274 cannot be reallocated')
        if (str(row.get('series_id')) == '272' or
                (str(row.get('series_id')) == '270' and row.get('round_num') == 13)) and split in ('train', 'validation'):
            errors.append(f'{sid}: protected historical series cannot train or tune')
        if row.get('agent') is not None and row['agent'] not in (*MODEL_AGENTS, 'non_player'):
            errors.append(f'{sid}: unsupported agent')
        if row.get('readability') not in ('unknown', 'readable', 'unreadable'):
            errors.append(f'{sid}: invalid readability')
        if row.get('identity_eligible'):
            if (row.get('review_state') not in ('human_verified', 'external_reviewed') or not row.get('reviewer')
                    or not ((row.get('readability') == 'readable' and row.get('is_player') is True and row.get('agent') in MODEL_AGENTS)
                            or (row.get('is_player') is False and row.get('agent') == 'non_player'))):
                errors.append(f'{sid}: identity eligibility lacks reviewed readable player label')
        if row.get('agent') == 'non_player' and row.get('is_player') is not False:
            errors.append(f'{sid}: non_player requires explicit confirmed absence')
        if row.get('label_source') == 'public_yolo' and row.get('geometry_eligible'):
            errors.append(f'{sid}: public bounding box is not verified circle geometry')
        if split == 'independent_test' and (row.get('previously_used') is not False or row.get('prediction_seen') is not False):
            errors.append(f'{sid}: independent test must be unused and prediction blind')
    matrix = readiness(rows)
    missing = [a for a, m in matrix.items() if any(m['formal_missing'].values())]
    if formal and missing:
        errors.append('formal 29-agent quotas unmet: ' + ', '.join(missing))
    return dict(version=VERSION, status='failed' if errors else 'passed', errors=errors,
                readiness=matrix, training_ready=not errors and not missing,
                geometry_policy='public boxes never certify circle centers')


def audit_public(raw, out):
    from PIL import Image
    raw, out = Path(raw).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    names_line = next(x for x in (raw/'data.yaml').read_text(encoding='utf-8').splitlines() if x.startswith('names:'))
    names = ast.literal_eval(names_line.split(':', 1)[1].strip())
    classes = {i: canonical_class(n) for i, n in enumerate(names)}
    rows, issues, images, families, pixels, parent_splits = [], [], [], Counter(), defaultdict(list), defaultdict(set)
    for path in sorted(raw.glob('*/images/*')):
        if not path.is_file():
            continue
        original_split = path.parent.parent.name
        label = path.parent.parent/'labels'/(path.stem+'.txt')
        sha = digest(path.read_bytes())
        frame, family = source_family(path.name)
        parent_splits[frame].add(original_split)
        try:
            with Image.open(path) as im:
                rgb = im.convert('RGB')
                width, height = rgb.size
                psha = digest(str(rgb.size).encode()+rgb.tobytes())
                pixels[psha].append(str(path))
                images.append(dict(image_path=str(path), image_sha256=sha, image_pixel_sha256=psha,
                                   width=width, height=height, original_split=original_split,
                                   parent_frame=frame, source_family=family))
                families[family] += 1
                if not label.exists():
                    issues.append(dict(image=str(path), reason='missing_label'))
                    continue
                for line_no, line in enumerate(label.read_text().splitlines(), 1):
                    try:
                        parts = line.split()
                        if len(parts) != 5:
                            raise ValueError('expected 5 YOLO fields')
                        ci, x, y, w, h = map(float, parts)
                        if not all(math.isfinite(v) for v in (ci,x,y,w,h)) or not ci.is_integer() or int(ci) not in classes:
                            raise ValueError('invalid class or nonfinite coordinate')
                        x1,y1,x2,y2 = (x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height
                        if w <= 0 or h <= 0 or min(x1,y1) < -0.01 or x2 > width+0.01 or y2 > height+0.01:
                            raise ValueError('box out of bounds or nonpositive')
                        box = [max(0,math.floor(x1)),max(0,math.floor(y1)),min(width,math.ceil(x2)),min(height,math.ceil(y2))]
                        crop = rgb.crop(box)
                        csha = digest(str(crop.size).encode()+crop.tobytes())
                        sid = digest(f'{path.relative_to(raw).as_posix()}:{line_no}:{sha}'.encode())[:24]
                        rows.append(dict(sample_id=sid,image_path=str(path),image_sha256=sha,pixel_sha256=csha,
                                         image_pixel_sha256=psha,source_image_sha256=sha,source_id='public-v7:'+family,
                                         source_family='public-v7:'+family,series_id=None,group_id='public-v7:'+family,
                                         split='train',original_split=original_split,parent_frame=frame,
                                         augmentation=True,augmentation_status='unknown_or_augmented_public',
                                         bbox_xyxy=box,original_yolo=[ci,x,y,w,h],original_class_id=int(ci),
                                         original_class_name=names[int(ci)],candidate_agent=classes[int(ci)],agent=None,
                                         label_source='public_yolo',review_state='pending',review_status='pending',
                                         identity_eligible=False,geometry_eligible=False,readability='unknown',readable=None,
                                         is_player=None,prediction_seen=True,rejection_reason=None,
                                         domain='unknown',orientation='unknown',native_coordinates_recoverable=False,
                                         preprocessing_provenance='downloaded 640 stretch; native aspect ratio unknown'))
                    except (ValueError, OverflowError) as exc:
                        issues.append(dict(image=str(path),line=line_no,raw=line,reason=str(exc)))
        except (OSError, ValueError) as exc:
            issues.append(dict(image=str(path),reason='image_decode: '+str(exc)))
    # Exact decoded-image duplicates connect filename families conservatively.
    parent = {r['group_id']: r['group_id'] for r in rows}
    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    seen = {}
    for row in rows:
        for key in ('image_sha256','image_pixel_sha256','pixel_sha256'):
            token = (key,row[key])
            if token in seen:
                a,b = find(row['group_id']),find(seen[token])
                parent[max(a,b)] = min(a,b)
            else:
                seen[token] = row['group_id']
    for row in rows:
        row['group_id'] = find(row['group_id'])
    manifest = dict(version=VERSION,source_root=str(raw),class_names=names,samples=rows,
                    policy=dict(public_geometry_verified=False,unknown_series_training_only=True,
                                original_split_is_not_independent=True,public_labels_are_candidates=True))
    counts = Counter(r['candidate_agent'] for r in rows)
    report = dict(image_count=len(images),valid_box_count=len(rows),issues=issues,
                  unique_parent_frames=len(parent_splits),source_family_counts=dict(families),
                  original_split_family_leaks={k:sorted(v) for k,v in parent_splits.items() if len(v)>1},
                  exact_decoded_duplicate_groups=sum(len(v)>1 for v in pixels.values()),
                  class_matrix={a:dict(candidate_boxes=counts[a],reviewed=0,identity_eligible=0,geometry_eligible=0,
                                       first_pass_missing=100,formal_train_missing=300,real_train_missing=100,
                                       validation_missing=60,test_missing=100) for a in MODEL_AGENTS},
                  structural_audit=audit_manifest(manifest),training_started=False)
    write_json(out/'manifest.json',manifest)
    write_json(out/'audit.json',report)
    write_json(out/'images.json',images)
    create_review(manifest,out/'review')
    return report


def create_review(manifest, out, limit=30):
    from PIL import Image, ImageDraw
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    (out/'media').mkdir()
    groups=defaultdict(list)
    for row in manifest['samples']:
        groups[(row['source_id'],row['candidate_agent'])].append(row)
    selected=[]
    for key, values in sorted(groups.items()):
        # Prefer unique parent frames, then size spread; never duplicate family augmentation just to fill quota.
        chosen={}
        for row in sorted(values,key=lambda r:(r['parent_frame'],r['sample_id'])):
            chosen.setdefault(row['parent_frame'],row)
        values=list(chosen.values())
        indexes=sorted({round(i*(len(values)-1)/max(1,min(limit,len(values))-1)) for i in range(min(limit,len(values)))})
        for index in indexes:
            row=values[index]
            with Image.open(row['image_path']) as im:
                im=im.convert('RGB')
                im.crop(row['bbox_xyxy']).save(out/'media'/f"{row['sample_id']}-crop.png")
                draw=ImageDraw.Draw(im)
                draw.rectangle(row['bbox_xyxy'],outline='red',width=2)
                im.thumbnail((960,960))
                im.save(out/'media'/f"{row['sample_id']}-context.jpg")
            selected.append(dict(**row,protected_sha256=protected_sha256(row)))
    group_records=[]
    for (source, agent), members in sorted(groups.items()):
        reps=[r['sample_id'] for r in selected if r['source_id']==source and r['candidate_agent']==agent]
        group_records.append(dict(source_id=source,candidate_agent=agent,representative_ids=reps,member_count=len(members),group_sha256=group_sha256(members),approval_allowed=not source.endswith(':unknown-source')))
    payload=json.dumps(selected,ensure_ascii=False).replace('</','<\\/')
    options=''.join(f'<option>{a}</option>' for a in MODEL_AGENTS)
    page='''<!doctype html><meta charset="utf-8"><title>29-agent candidate review</title>
<style>body{font:16px system-ui;margin:24px;background:#eef1f5}article{background:white;padding:20px;margin:20px 0}img.context{max-width:70vw;max-height:500px}img.crop{image-rendering:pixelated}select,input{margin:8px;padding:8px}header{position:sticky;top:0;background:#fff;padding:10px}</style>
<header>身份候选人工审阅：红框为公开原框；中心不是已验证圆心。候选已展示，prediction_seen=true。未操作项保持pending。<br>
审核人 <input id="reviewer"><button onclick="save()">导出已明确选择项</button><span id="count"></span><button onclick="turn(-1)">上一批40</button><button onclick="turn(1)">下一批40</button><span id="pager"></span></header><main id="main"></main>
<script>const groupRows=GROUPPAYLOAD;const rows=PAYLOAD; const decisions={}; const agents='OPTIONS';
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
for(const [i,g] of groupRows.entries()){const h=document.createElement('article');h.id='group-'+i;h.innerHTML=`组审核 ${esc(g.source_id)} / ${esc(g.candidate_agent)} / ${g.member_count}候选 / ${g.representative_ids.length}代表；未知来源仅逐样本确认。<select class="groupdecision"><option value="">未决定</option>${g.approval_allowed?'<option value="approve">明确组通过</option>':''}<option value="quarantine">隔离扩大审阅</option></select>确定语义错误<select class="semantic"><option value="">未评估</option><option value="false">无</option><option value="true">有</option></select>`;main.append(h);}for(const r of rows){let a=document.createElement('article');a.id=r.sample_id;a.innerHTML=`<b>${esc(r.candidate_agent)}</b> | ${esc(r.source_id)} | 原类别 ${esc(r.original_class_name)} #${r.original_class_id}<br>sample ${r.sample_id}<br><img class="context" src="media/${r.sample_id}-context.jpg"> <img class="crop" src="media/${r.sample_id}-crop.png"><br>决定<select class="decision"><option value="">未审阅</option><option value="confirm">确认/更正身份</option><option value="reject">拒绝</option></select>身份<select class="agent">${agents}</select>可读性<select class="readability"><option value="unknown">未知</option><option value="readable">可读</option><option value="unreadable">不可读</option></select>玩家<select class="player"><option value="">未知</option><option value="true">是玩家</option><option value="false">非玩家</option></select><br>领域<select class="domain"><option>unknown</option><option>player_minimap</option><option>broadcast_minimap</option><option>hud</option><option>other</option></select>方向<select class="orientation"><option>unknown</option><option>normal</option><option>hflip</option><option>vflip</option><option>rotated</option></select>拒绝/更正理由<input class="reason" size="60">`;a.querySelector('.agent').value=r.candidate_agent;main.append(a);}
let currentPage=0;const articles=Array.from(document.querySelectorAll('main article')).filter(a=>!a.id.startsWith('group-'));const draftKey='agent-review:'+rows.map(r=>r.protected_sha256).join('').slice(0,128);function turn(n){currentPage=Math.max(0,Math.min(Math.ceil(articles.length/40)-1,currentPage+n));articles.forEach((a,i)=>a.hidden=Math.floor(i/40)!==currentPage);pager.textContent=`批次${currentPage+1}/${Math.ceil(articles.length/40)}，共${articles.length}代表；草稿自动保存在当前浏览器`;};const stored=JSON.parse(localStorage.getItem(draftKey)||'{}');for(const input of document.querySelectorAll('select,input')){const id=input.closest('article')?.id||'header';const key=id+':'+input.className+':'+input.id;if(key in stored)input.value=stored[key];input.addEventListener('change',()=>{stored[key]=input.value;localStorage.setItem(draftKey,JSON.stringify(stored));});}turn(0);function save(){if(!reviewer.value.trim())return alert('请填写审核人');const samples=[];for(const r of rows){const a=document.getElementById(r.sample_id);const q=c=>a.querySelector('.'+c).value;if(!q('decision'))continue; samples.push({sample_id:r.sample_id,protected_sha256:r.protected_sha256,decision:q('decision'),agent:q('agent'),readability:q('readability'),is_player:q('player')===''?null:q('player')==='true',reason:q('reason'),domain:q('domain'),orientation:q('orientation')});}const groups=[];for(const [i,g] of groupRows.entries()){const h=document.getElementById('group-'+i),decision=h.querySelector('.groupdecision').value,semantic=h.querySelector('.semantic').value;if(!decision)continue;if(!semantic)return alert('组审核需明确语义错误评估');groups.push({source_id:g.source_id,candidate_agent:g.candidate_agent,group_sha256:g.group_sha256,reviewed_representative_ids:g.representative_ids,decision,semantic_error:semantic==='true'});}const b=new Blob([JSON.stringify({groups,version:'agent-identity-review-1',reviewer:reviewer.value.trim(),prediction_seen:true,samples},null,2)],{type:'application/json'});const x=document.createElement('a');x.href=URL.createObjectURL(b);x.download='agent-identity-review.json';x.click();count.textContent=` 导出${samples.length}条，未选择项仍pending`;}</script>'''
    (out/'index.html').write_text(page.replace('GROUPPAYLOAD',json.dumps(group_records).replace('</','<\\/')).replace('PAYLOAD',payload).replace('OPTIONS',options),encoding='utf-8')
    group_records=[]
    for (source, agent), members in sorted(groups.items()):
        reps=[r['sample_id'] for r in selected if r['source_id']==source and r['candidate_agent']==agent]
        group_records.append(dict(source_id=source,candidate_agent=agent,representative_ids=reps,
                                  member_count=len(members),group_sha256=group_sha256(members),
                                  approval_allowed=not source.endswith(':unknown-source')))
    write_json(out/'packet.json',dict(version='agent-identity-review-1',samples=selected,groups=group_records,
                                   selection='up to 30 unique frames per filename source family and class',
                                   group_approval_supported=True,prediction_seen=True))


def refresh_review_ui(review_dir, out):
    """Render a new page reusing immutable packet/media; only 40 crops enter DOM."""
    import os
    review_dir, out = Path(review_dir).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    packet=json.loads((review_dir/'packet.json').read_text(encoding='utf-8'))
    relative=os.path.relpath(review_dir/'media',out).replace('\\','/')
    data=json.dumps(packet,ensure_ascii=False).replace('</','<\\/')
    page=r"""<!doctype html><meta charset="utf-8"><title>29-agent候选审阅</title>
<style>body{font:16px system-ui;margin:20px;background:#eef1f5}header{position:sticky;top:0;background:white;padding:12px;z-index:2}article,details{background:white;margin:16px 0;padding:16px}input,select,button{padding:8px;margin:5px}.context{max-width:70vw;max-height:480px}.crop{image-rendering:pixelated}details>div{max-height:400px;overflow:auto}</style>
<header>公开候选身份审阅；原框不是圆心真值。未选择项保持pending；候选已展示。<br>审核人<input id="reviewer"><button id="prev">上一批40</button><button id="next">下一批40</button><button id="export">导出已审项</button><span id="pager"></span><br><small>自动草稿保存在当前浏览器。组抽审不把未观察方向改成normal；未知来源只支持逐条确认。</small></header>
<details><summary>展开当前批次涉及的组审核（默认收起）</summary><div id="groups"></div></details><main id="main"></main>
<script>const packet=PACKET,rows=packet.samples,media='MEDIA';const key='agent-review-v2:'+rows[0]?.protected_sha256;let state;try{state=JSON.parse(localStorage.getItem(key)||'{}')}catch{state={}};state.samples??={};state.groups??={};let page=0;const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const opts=(values,selected)=>values.map(v=>`<option value="${esc(v)}" ${v===selected?'selected':''}>${esc(v||'未选择')}</option>`).join('');function persist(){localStorage.setItem(key,JSON.stringify(state));}reviewer.value=state.reviewer||'';reviewer.oninput=()=>{state.reviewer=reviewer.value;persist()};
function render(){main.innerHTML='';groups.innerHTML='';const slice=rows.slice(page*40,(page+1)*40);pager.textContent=` ${page+1}/${Math.ceil(rows.length/40)}批；${rows.length}代表；草稿自动保存`;for(const r of slice){const d=state.samples[r.sample_id]||{decision:'',agent:r.candidate_agent,readability:'unknown',is_player:'',reason:'',domain:'unknown',orientation:'unknown'};const a=document.createElement('article');a.innerHTML=`<b>${esc(r.candidate_agent)}</b> | ${esc(r.source_id)} | 原类${esc(r.original_class_name)} #${r.original_class_id}<br>sample ${r.sample_id}<br><img loading="lazy" class="context" src="${media}/${r.sample_id}-context.jpg"> <img loading="lazy" class="crop" src="${media}/${r.sample_id}-crop.png"><br>决定<select data-k="decision">${opts(['','confirm','reject'],d.decision)}</select>身份<select data-k="agent">${opts(AGENTS,d.agent)}</select>可读性<select data-k="readability">${opts(['unknown','readable','unreadable'],d.readability)}</select>玩家<select data-k="is_player">${opts(['','true','false'],String(d.is_player))}</select><br>领域<select data-k="domain">${opts(['unknown','player_minimap','broadcast_minimap','hud','other'],d.domain)}</select>方向<select data-k="orientation">${opts(['unknown','normal','hflip','vflip','rotated'],d.orientation)}</select>理由<input data-k="reason" value="${esc(d.reason)}">`;for(const input of a.querySelectorAll('[data-k]'))input.onchange=()=>{d[input.dataset.k]=input.value;state.samples[r.sample_id]=d;persist()};main.append(a);}
for(const [i,g] of packet.groups.entries()){if(!slice.some(r=>r.source_id===g.source_id&&r.candidate_agent===g.candidate_agent))continue;const d=state.groups[i]||{decision:'',semantic_error:''};const a=document.createElement('article');a.innerHTML=`${esc(g.source_id)} / ${g.candidate_agent}：${g.representative_ids.length}代表，${g.member_count}候选<select data-k="decision">${opts(g.approval_allowed?['','approve','quarantine']:['','quarantine'],d.decision)}</select>语义错误<select data-k="semantic_error">${opts(['','false','true'],d.semantic_error)}</select>`;for(const input of a.querySelectorAll('select'))input.onchange=()=>{d[input.dataset.k]=input.value;state.groups[i]=d;persist()};groups.append(a);}}
prev.onclick=()=>{page=Math.max(0,page-1);render();window.scrollTo(0,0)};next.onclick=()=>{page=Math.min(Math.ceil(rows.length/40)-1,page+1);render();window.scrollTo(0,0)};document.getElementById('export').onclick=()=>{if(!reviewer.value.trim())return alert('填写审核人');const samples=[];for(const r of rows){const d=state.samples[r.sample_id];if(!d?.decision)continue;samples.push({sample_id:r.sample_id,protected_sha256:r.protected_sha256,...d,is_player:d.is_player===''?null:d.is_player==='true'});}const groups=[];for(const [i,g] of packet.groups.entries()){const d=state.groups[i];if(!d?.decision)continue;if(!d.semantic_error)return alert('组审核需要语义错误评估');if(!g.representative_ids.every(id=>state.samples[id]?.decision))return alert('组内所有代表须逐条明确审阅');groups.push({source_id:g.source_id,candidate_agent:g.candidate_agent,group_sha256:g.group_sha256,reviewed_representative_ids:g.representative_ids,decision:d.decision,semantic_error:d.semantic_error==='true'});}const b=new Blob([JSON.stringify({version:'agent-identity-review-1',reviewer:reviewer.value.trim(),prediction_seen:true,samples,groups},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='agent-identity-review.json';a.click();};render();</script>"""
    page=page.replace('PACKET',data).replace('MEDIA',relative).replace('AGENTS',json.dumps(MODEL_AGENTS))
    (out/'index.html').write_text(page,encoding='utf-8')


def group_sha256(rows):
    return digest(json.dumps(sorted((r['sample_id'],protected_sha256(r)) for r in rows)).encode())


def import_alignment_confirmation(row, confirmation, reviewer, protected_hash):
    """Confirm a circle in downloaded pixels, without certifying native geometry."""
    import copy
    from PIL import Image
    from .agent_identity_geometry import render_aligned_crop, POLICY_VERSION
    allowed = {'center_xy', 'diameter_px', 'source_coordinate_space', 'method'}
    if set(confirmation) != allowed or confirmation.get('source_coordinate_space') != 'downloaded_image_pixels' or confirmation.get('method') != 'manual_pixel_circle':
        raise ValueError('explicit downloaded-image pixel circle confirmation required')
    center, diameter = confirmation.get('center_xy'), confirmation.get('diameter_px')
    if not isinstance(center, list) or len(center) != 2 or not all(type(v) in (int,float) and math.isfinite(v) for v in center) or type(diameter) not in (int,float) or not math.isfinite(diameter) or diameter <= 0:
        raise ValueError('finite center and positive diameter required')
    if digest(Path(row['image_path']).read_bytes()) != row['image_sha256']:
        raise ValueError('alignment source image hash changed')
    with Image.open(row['image_path']) as source:
        source = source.convert('RGB')
        x, y = center; radius = diameter / 2
        if x-radius < 0 or y-radius < 0 or x+radius > source.width or y+radius > source.height:
            raise ValueError('confirmed circle outside source image bounds')
        result = copy.deepcopy(row)
        machine = copy.deepcopy(row.get('alignment'))
        span = diameter * 1.3
        context_truncated = x-span/2 < 0 or y-span/2 < 0 or x+span/2 > source.width-1 or y+span/2 > source.height-1
        result['alignment'] = dict(policy_version=POLICY_VERSION,
            source_coordinate_space='downloaded_image_pixels', center_xy=center,
            diameter_px=diameter, ellipse_axes_px=[diameter,diameter], human_confirmed=True,
            accepted=False, confidence=None, rejection_reasons=[], alignment_method='manual_pixel_circle',
            geometry_verified=False, native_geometry_known=False,
            review_provenance=dict(reviewer=reviewer, method='manual_pixel_circle',
                source_image_sha256=row['image_sha256'], input_protected_sha256=protected_hash,
                source_image_size=list(source.size), original_machine_proposal=machine), truncated=context_truncated)
        aligned = render_aligned_crop(source, result)
        result['alignment']['aligned_pixel_sha256'] = digest(str(aligned.size).encode()+aligned.tobytes())
        result['alignment']['aligned_image_size'] = list(aligned.size)
    result['geometry_eligible'] = False
    result['crop_route'] = 'aligned_player'
    return result


def create_alignment_review(manifest, out, limit=30, media_cache=None):
    """Create a fresh representative review with shared affine crops and manual fallback."""
    import copy
    import os
    import shutil
    from PIL import Image
    from .agent_identity_geometry import propose_alignment, render_aligned_crop
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out/'media').mkdir()
    snapshot = copy.deepcopy(manifest)
    groups = defaultdict(list)
    for row in snapshot['samples']:
        if row.get('review_state') == 'pending':
            groups[(row['source_id'],row.get('candidate_agent'))].append(row)
    selected = []
    sources = set()
    def save_media(image, filename):
        cached = Path(media_cache)/filename if media_cache else None
        if cached and cached.exists():
            with Image.open(cached) as cached_image:
                cached_image = cached_image.convert('RGB')
                if cached_image.size != image.size or cached_image.tobytes() != image.tobytes():
                    raise ValueError('cached review media pixels differ from source')
            try:
                os.link(cached, out/'media'/filename)
            except OSError:
                shutil.copyfile(cached,out/'media'/filename)
        else:
            image.save(out/'media'/filename)
    for _, members in sorted(groups.items()):
        frames = {}
        for row in sorted(members,key=lambda r:(r.get('parent_frame',''),r['sample_id'])):
            frames.setdefault(row.get('parent_frame',row['sample_id']), row)
        values = list(frames.values())
        count = min(limit, len(values))
        indexes = sorted({round(i*(len(values)-1)/max(1,count-1)) for i in range(count)})
        for index in indexes:
            row = values[index]
            if digest(Path(row['image_path']).read_bytes()) != row['image_sha256']:
                raise ValueError('review source image hash changed')
            with Image.open(row['image_path']) as source:
                source = source.convert('RGB')
                if not row.get('alignment'):
                    row['alignment'] = propose_alignment(source,row)
                raw = source.crop(row['bbox_xyxy'])
                # Raw crop is shown at native aspect ratio, never stretched.
                save_media(raw, f"{row['sample_id']}-raw.png")
                if row['alignment'].get('accepted') or row['alignment'].get('human_confirmed'):
                    aligned = render_aligned_crop(source,row)
                    aligned.save(out/'media'/f"{row['sample_id']}-aligned.png")
                    row['alignment']['aligned_pixel_sha256'] = digest(str(aligned.size).encode()+aligned.tobytes())
                source_key = row['image_sha256']
                if source_key not in sources:
                    save_media(source, f'{source_key}-source.png')
                    sources.add(source_key)
                selected.append(dict(**copy.deepcopy(row), source_size=list(source.size),
                    protected_sha256=protected_sha256(row)))
    write_json(out/'manifest.json', snapshot)
    packet = dict(version='agent-identity-alignment-review-1', samples=selected,
        groups=[], prediction_seen=True, group_approval_supported=False,
        coordinate_space='downloaded_image_pixels', selection=f'up to {limit} unique parents per source/class')
    write_json(out/'packet.json', packet)
    _write_alignment_page(packet,out/'index.html')
    return dict(samples=len(selected), source_images=len(sources), manifest=str(out/'manifest.json'))


def _write_alignment_page(packet, path):
    payload=json.dumps(packet,ensure_ascii=False).replace('</','<\\/')
    page=r'''<!doctype html><meta charset="utf-8"><title>身份与圆心对齐审核</title>
<style>body{font:16px system-ui;margin:20px;background:#eef1f5}header{position:sticky;top:0;background:white;z-index:2;padding:12px}article{padding:16px;background:white;margin:18px 0}canvas.context{max-width:75vw;max-height:420px;width:auto;height:auto;cursor:crosshair}img.raw{width:128px;height:128px;object-fit:contain;image-rendering:auto}.aligned{width:128px;height:128px;image-rendering:pixelated}label,input,select,button{margin:5px;padding:5px}.status{color:#754400}</style>
<header>TOTALALIGNMENT<br>红框=原框；青圈=机器候选/人工修改；金色ellipse=机器检测。点击原图设置圆心，直径单位为下载图片像素。<br>人工只确认当前图像对齐，不能证明原生地图几何。未确认保持候选，身份与圆心可分别审核。<br>审核人<input id="reviewer"><button id="prev">上一批20</button><button id="next">下一批20</button><button id="export">导出已审核项</button><span id="pager"></span></header><main id="main"></main>
<script>const packet=PACKET,rows=packet.samples;const key='agent-alignment-review:'+rows[0]?.protected_sha256;let state;try{state=JSON.parse(localStorage.getItem(key)||'{}')}catch{state={}}state.samples??={};let page=0;const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const opts=(values,value)=>values.map(v=>`<option value="${esc(v)}" ${v===value?'selected':''}>${esc(v||'未选择')}</option>`).join('');function persist(){localStorage.setItem(key,JSON.stringify(state))}reviewer.value=state.reviewer||'';reviewer.oninput=()=>{state.reviewer=reviewer.value;persist()};
function render(){main.innerHTML='';pager.textContent=` ${page+1}/${Math.max(1,Math.ceil(rows.length/20))}批，共${rows.length}代表`;for(const r of rows.slice(page*20,(page+1)*20)){const p=r.alignment||{},box=r.bbox_xyxy;const d=state.samples[r.sample_id]||{decision:'',agent:r.candidate_agent,readability:'unknown',is_player:'',domain:'unknown',orientation:'unknown',reason:'',center_x:p.center_xy?.[0]??((box[0]+box[2])/2),center_y:p.center_xy?.[1]??((box[1]+box[3])/2),diameter:p.diameter_px??Math.min(box[2]-box[0],box[3]-box[1]),alignment_confirmed:false};state.samples[r.sample_id]=d;const a=document.createElement('article');a.dataset.sample=r.sample_id;a.innerHTML=`<b>${esc(r.candidate_agent)}</b> | ${esc(r.source_id)} | ${r.sample_id}<p class="status">机器候选通过启发规则=${p.accepted===true}（不代表已校准可训练）；机器拒绝原因=${esc(JSON.stringify(p.rejection_reasons||[]))}；geometry_verified=false</p><canvas class="context" width="${r.source_size[0]}" height="${r.source_size[1]}"></canvas><p>原crop（保持比例） <img class="raw" src="media/${r.sample_id}-raw.png"> 共享规范crop（候选） ${p.aligned_pixel_sha256?`<img class="aligned" src="media/${r.sample_id}-aligned.png">`:'机器失败，待人工校正'} 浏览器修改预览（仅候选；导入后由共享render生成准确crop和hash） <canvas class="preview aligned" width="128" height="128"></canvas></p><p>坐标空间：downloaded_image_pixels (${r.source_size[0]}×${r.source_size[1]})<br>圆心X<input data-k="center_x" type="number" step="0.1" value="${d.center_x}"> Y<input data-k="center_y" type="number" step="0.1" value="${d.center_y}">直径<input data-k="diameter" type="number" min="0.1" step="0.1" value="${d.diameter}"><label><input class="align-confirm" type="checkbox" ${d.alignment_confirmed?'checked':''}>逐项确认当前像素圆心/直径</label></p>身份决定<select data-k="decision">${opts(['','confirm','reject'],d.decision)}</select>身份<select data-k="agent">${opts(AGENTS,d.agent)}</select>可读性<select data-k="readability">${opts(['unknown','readable','unreadable'],d.readability)}</select>玩家<select data-k="is_player">${opts(['','true','false'],String(d.is_player))}</select><br>领域<select data-k="domain">${opts(['unknown','player_minimap','broadcast_minimap','hud','other'],d.domain)}</select>方向<select data-k="orientation">${opts(['unknown','normal','hflip','vflip','rotated'],d.orientation)}</select>理由<input data-k="reason" value="${esc(d.reason)}">`;
const image=new Image(),canvas=a.querySelector('.context'),preview=a.querySelector('.preview');const ctx=canvas.getContext('2d'),pc=preview.getContext('2d');function draw(){if(!image.complete||!image.naturalWidth)return;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0);ctx.strokeStyle='red';ctx.lineWidth=2;ctx.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1]);if(p.center_xy&&p.ellipse_axes_px){ctx.strokeStyle='gold';ctx.beginPath();ctx.ellipse(p.center_xy[0],p.center_xy[1],p.ellipse_axes_px[0]/2,p.ellipse_axes_px[1]/2,0,0,Math.PI*2);ctx.stroke()}const x=Number(d.center_x),y=Number(d.center_y),diameter=Number(d.diameter);if(!Number.isFinite(diameter)||diameter<=0)return;ctx.strokeStyle='cyan';ctx.beginPath();ctx.arc(x,y,diameter/2,0,Math.PI*2);ctx.stroke();ctx.fillStyle='cyan';ctx.fillRect(x-2,y-2,4,4);const span=diameter*1.3;pc.fillStyle='rgb(127,127,127)';pc.fillRect(0,0,128,128);pc.drawImage(image,x-span/2,y-span/2,span,span,0,0,128,128)}image.onload=draw;image.src=`media/${r.image_sha256}-source.png`;canvas.onclick=e=>{const rect=canvas.getBoundingClientRect();d.center_x=Number(((e.clientX-rect.left)*canvas.width/rect.width).toFixed(2));d.center_y=Number(((e.clientY-rect.top)*canvas.height/rect.height).toFixed(2));d.alignment_confirmed=false;a.querySelector('.align-confirm').checked=false;for(const k of ['center_x','center_y'])a.querySelector(`[data-k="${k}"]`).value=d[k];persist();draw()};for(const input of a.querySelectorAll('[data-k]'))input.onchange=()=>{const k=input.dataset.k;d[k]=input.type==='number'?Number(input.value):input.value;if(['center_x','center_y','diameter'].includes(k)){d.alignment_confirmed=false;a.querySelector('.align-confirm').checked=false}persist();draw()};a.querySelector('.align-confirm').onchange=e=>{d.alignment_confirmed=e.target.checked;persist()};main.append(a);}}
prev.onclick=()=>{page=Math.max(0,page-1);render()};next.onclick=()=>{page=Math.min(Math.max(0,Math.ceil(rows.length/20)-1),page+1);render()};document.getElementById('export').onclick=()=>{if(!reviewer.value.trim())return alert('填写审核人');const samples=[];for(const r of rows){const d=state.samples[r.sample_id];if(!d||(!d.decision&&!d.alignment_confirmed))continue;const item={sample_id:r.sample_id,protected_sha256:r.protected_sha256,decision:d.decision||'alignment_only',agent:d.agent,readability:d.readability,is_player:d.is_player===''?null:d.is_player==='true',domain:d.domain,orientation:d.orientation,reason:d.reason};if(d.alignment_confirmed){const x=Number(d.center_x),y=Number(d.center_y),diameter=Number(d.diameter),radius=diameter/2;if(![x,y,diameter].every(Number.isFinite)||diameter<=0||x-radius<0||y-radius<0||x+radius>r.source_size[0]||y+radius>r.source_size[1])return alert('圆心或半径越过图片边界：'+r.sample_id);item.alignment_confirmation={center_xy:[x,y],diameter_px:diameter,source_coordinate_space:'downloaded_image_pixels',method:'manual_pixel_circle'}}samples.push(item)}const b=new Blob([JSON.stringify({version:'agent-identity-review-1',reviewer:reviewer.value.trim(),prediction_seen:true,samples},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='agent-alignment-review.json';a.click()};render();</script>'''
    page=page.replace('PACKET',payload).replace('AGENTS',json.dumps(MODEL_AGENTS)).replace('TOTALALIGNMENT', f"机器启发候选 {sum(r.get('alignment',{}).get('accepted') is True for r in packet['samples'])}/{len(packet['samples'])}；仅候选，不代表可训练。人工未确认不得记为verified。")
    Path(path).write_text(page,encoding='utf-8')


def import_review(manifest, review, packet=None):
    """Return a new manifest. No incoming provenance or geometry fields are accepted."""
    import copy
    if review.get('version') != 'agent-identity-review-1' or not str(review.get('reviewer','')).strip():
        raise ValueError('review version and named reviewer required')
    if review.get('prediction_seen') is not True:
        raise ValueError('candidate review must retain assisted exposure')
    result=copy.deepcopy(manifest)
    rows={r['sample_id']:r for r in result['samples']}
    touched=set()
    for item in review.get('samples',[]):
        sid=item.get('sample_id')
        if set(item)-EDITABLE:
            raise ValueError('protected or unexpected fields in review')
        if sid not in rows or sid in touched:
            raise ValueError('unknown or duplicate review sample')
        touched.add(sid)
        row=rows[sid]
        if protected_sha256(row) != item.get('protected_sha256'):
            raise ValueError('protected source fields changed or stale review')
        decision=item.get('decision')
        if row.get('review_state') != 'pending' and decision != 'alignment_only':
            raise ValueError('existing reference cannot be overwritten')
        if item.get('alignment_confirmation') is not None:
            row = import_alignment_confirmation(row,item['alignment_confirmation'],review['reviewer'],item['protected_sha256'])
            rows[sid] = row
            result['samples'] = [row if r['sample_id']==sid else r for r in result['samples']]
        if decision == 'alignment_only':
            if item.get('alignment_confirmation') is None:
                raise ValueError('alignment-only review requires explicit circle confirmation')
            continue
        if decision not in ('confirm','reject') or item.get('readability') not in ('unknown','readable','unreadable'):
            raise ValueError('explicit decision and readability required')
        if decision=='confirm' and (type(item.get('is_player')) is not bool or item['readability']=='unknown'):
            raise ValueError('confirmation requires explicit player and readability')
        if decision=='confirm' and item.get('is_player') and item['readability']=='readable' and item.get('agent') not in MODEL_AGENTS:
            raise ValueError('readable player requires canonical agent')
        if decision=='reject' and not str(item.get('reason','')).strip():
            raise ValueError('rejection reason required')
        eligible=decision=='confirm' and (item.get('is_player') is False or (item.get('is_player') is True and item['readability']=='readable'))
        target='non_player' if item.get('is_player') is False and eligible else item.get('agent') if eligible else None
        row.update(agent=target,readability=item['readability'],
                   readable={'readable':True,'unreadable':False,'unknown':None}[item['readability']],
                   is_player=item.get('is_player'),identity_eligible=eligible,
                   review_state='human_verified' if decision=='confirm' else 'rejected',
                   review_status='human_verified' if decision=='confirm' else 'rejected',
                   reviewer=review['reviewer'],prediction_seen=True,rejection_reason=item.get('reason'),
                   review_provenance=dict(input_protected_sha256=item['protected_sha256'],
                                          prior_label_source=row['label_source'],mode='assisted_individual'))
        if item.get('domain','unknown') not in ('unknown','player_minimap','broadcast_minimap','hud','other'):
            raise ValueError('invalid domain')
        if item.get('orientation','unknown') not in ('normal','hflip','vflip','rotated','unknown'):
            raise ValueError('invalid orientation')
        row.update(domain=item.get('domain','unknown'),orientation=item.get('orientation','unknown'))
        if decision == 'confirm':
            if (item.get('is_player') is False or item['readability']=='unreadable') and not row.get('alignment',{}).get('human_confirmed'):
                row['crop_route']='negative_raw_bbox'
            elif item.get('is_player') is True and item['readability']=='readable' and not row.get('alignment',{}).get('human_confirmed'):
                row['crop_route']='alignment_pending'
    if review.get('groups'):
        if not packet:
            raise ValueError('group review requires original representative packet')
        originals={r['sample_id']:r for r in manifest['samples']}
        groups={(g['source_id'],g['candidate_agent']):g for g in packet['groups']}
        seen=set()
        for request in review['groups']:
            key=(request.get('source_id'),request.get('candidate_agent'))
            if key not in groups or key in seen or request.get('decision') not in ('approve','quarantine'):
                raise ValueError('invalid or duplicate explicit group decision')
            seen.add(key)
            group=groups[key]
            members=[r for r in manifest['samples'] if (r['source_id'],r.get('candidate_agent'))==key]
            if request.get('group_sha256') != group_sha256(members) or group['group_sha256']!=request['group_sha256']:
                raise ValueError('group provenance changed')
            reps=set(group['representative_ids'])
            if not reps or set(request.get('reviewed_representative_ids',[]))!=reps or not reps<=touched:
                raise ValueError('every representative requires an explicit individual review')
            corrections=sum(rows[s]['agent']!=originals[s]['candidate_agent'] or rows[s]['readability']!='readable' for s in reps)
            if type(request.get('semantic_error')) is not bool:
                raise ValueError('explicit semantic error assessment required')
            quarantine=request['decision']=='quarantine' or request['semantic_error'] or corrections>=2
            if not quarantine:
                if not group['approval_allowed'] or key[0].endswith(':unknown-source'):
                    raise ValueError('unknown source cannot be approved as a homogeneous group')
                domains={rows[s].get('domain') for s in reps}
                orientations={rows[s].get('orientation') for s in reps}
                if len(domains)!=1 or 'unknown' in domains or orientations!={'normal'}:
                    raise ValueError('group approval requires known consistent domain and normal orientation')
            for original in members:
                r=rows[original['sample_id']]
                if quarantine:
                    r.update(identity_eligible=False,group_audit_state='quarantined_requires_expanded_review')
                elif r['sample_id'] not in touched and r.get('review_state')=='pending' and not r.get('automatic_exclusion'):
                    individually_usable=(r.get('orientation')=='normal' and r.get('domain') in domains)
                    r.update(agent=key[1],is_player=True,readability='readable',readable=True,
                             review_state='external_reviewed',review_status='external_reviewed',
                             identity_eligible=individually_usable,reviewer=review['reviewer'],
                             group_assumed_domain=next(iter(domains)),group_normal_representative_fraction=1.0,
                             group_audit_state='sampled_source_class_approved',
                             review_provenance=dict(mode='sampled_external_group',representative_ids=sorted(reps),
                                                    group_sha256=request['group_sha256'],risk='unsampled public labels; not individual human ground truth'))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('audit-public');p.add_argument('--raw',required=True);p.add_argument('--out',required=True)
    p=sub.add_parser('import-review');p.add_argument('--manifest',required=True);p.add_argument('--review',required=True);p.add_argument('--out',required=True);p.add_argument('--packet')
    p=sub.add_parser('alignment-review');p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=30);p.add_argument('--media-cache')
    args=parser.parse_args()
    if args.command=='audit-public':
        report=audit_public(args.raw,args.out)
        print(json.dumps({k:report[k] for k in ('image_count','valid_box_count','training_started')}))
    elif args.command=='alignment-review':
        if args.limit < 1:
            raise ValueError('limit must be positive')
        manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
        print(json.dumps(create_alignment_review(manifest,args.out,args.limit,args.media_cache)))
    else:
        manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
        review=json.loads(Path(args.review).read_text(encoding='utf-8'))
        packet=json.loads(Path(args.packet).read_text(encoding='utf-8')) if args.packet else None
        result=import_review(manifest,review,packet)
        audit=audit_manifest(result)
        if audit['errors']:
            raise ValueError(audit['errors'])
        write_json(args.out,result)


if __name__=='__main__':
    main()
