"""Read-only native-crop and per-field inspection for structured HUD sidecars."""
import argparse
import json
from pathlib import Path
from .recognition_review import read,sha


def run(output,field_reference=None):
    output=Path(output);receipt=read(output/'observations.json');view=[]
    references={}
    if field_reference:
        for r in read(field_reference)['references']:
            references[(r['asset_id'],r['video_ms'],r['slot_index'])]=r['labels']
    for pin in receipt['clips']:
        if sha(pin['path'])!=pin['sha256']:raise ValueError('Structured observations changed')
        source=read(pin['path'])['observations'];rows=[]
        for frame in source:
            slots=[]
            for s in frame['slots']:
                fields={}
                for name,f in s['fields'].items():
                    fields[name]=dict(value=f['value'],reason=f['unknown_reason'],status=f['status'],method=f['reader_method'],
                        model=f['model_version'],score=f['raw_score'],visual=f['visual'],temporal=f['temporal'],
                        semantic_config=f.get('semantic_config'),
                        crop=Path(f['crop']['path']).as_uri() if f['crop'] else None)
                    label=references.get((frame['asset_id'],frame['video_ms'],s['slot_index']),{}).get(name)
                    if label and label.get('verified') is True:
                        fields[name]['reference']=label
                        if label.get('validity')=='applicable':
                            fields[name]['error']=f['value']!=label.get('value')
                slots.append(dict(index=s['slot_index'],player=s['player_uid'],
                    card=Path(s['card']['path']).as_uri() if s['card'] else None,fields=fields,
                    derived=Path(s['crops']['death_model_input']['path']).as_uri() if 'death_model_input' in s['crops'] else None))
            rows.append(dict(pts=frame['video_ms'],slots=slots,
                source_frame=Path(frame['source_frame']['path']).as_uri() if frame.get('source_frame') else None))
        view.append(dict(id=pin['clip_id'],rows=rows))
    payload=json.dumps(view,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><meta charset="utf-8"><title>结构化 HUD 字段核查</title><style>body{font:15px system-ui;background:#151e29;color:#eee;max-width:1300px;margin:20px auto}select,input,button{font:inherit;padding:8px;margin:5px}section{padding:18px;background:#243248;margin:16px 0;border-radius:8px}.row{display:flex;gap:35px;flex-wrap:wrap}#card{width:640px;max-width:100%;image-rendering:pixelated}#crop{width:260px;height:auto;image-rendering:pixelated}#derived{width:224px}pre{white-space:pre-wrap;overflow-wrap:anywhere}p{color:#c5d3e7}</style>
<h1>结构化 HUD · 字段证据核查</h1><p>候选值不代表已验证准确。血量、护甲、技能语义未完成独立评估。此页面只读，不要求重新标注。</p>
<select id="clip"></select><input id="frame" type="range" min="0" value="0"><select id="slot"></select><span id="pts"></span>
<section><h2>十槽位完整字段</h2><label>筛选 <select id="filter"><option value="all">全部</option><option value="unknown">含未知</option><option value="conflict">存在冲突</option><option value="error">人工参考不一致</option></select></label><div style="overflow:auto"><table id="overview"></table></div><details><summary>源整屏图</summary><img id="source" style="width:100%"></details></section>
<section><h2>原生卡片（未遮罩、未翻转）</h2><img id="card"><p id="identity"></p><details><summary>死亡分类器派生输入（仅此图遮罩姓名）</summary><img id="derived"></details></section>
<section><select id="field"></select><div class="row"><div><h3>原生字段裁剪</h3><img id="crop"></div><pre id="details"></pre></div></section><script>
const clips=PAYLOAD,$=id=>document.getElementById(id);clips.forEach((c,i)=>$('clip').add(new Option(c.id,i)));for(let i=0;i<10;i++)$('slot').add(new Option((i<5?'左':'右')+(i%5+1),i));
const columns=['health','armor','credits','weapon','ability_1_visible_marks','ability_1_resource','ability_1_display_state','ability_2_visible_marks','ability_2_resource','ability_2_display_state','ability_3_visible_marks','ability_3_resource','ability_3_display_state','ultimate_points','ultimate_required','ultimate_ready'];
function overview(r){$('source').src=r.source_frame||'';const t=$('overview');t.replaceChildren();let tr=t.insertRow();['槽位',...columns].forEach(n=>{let c=document.createElement('th');c.textContent=n;tr.append(c)});r.slots.forEach(s=>{const unknown=columns.some(n=>s.fields[n]?.value==null),conflict=Object.entries(s.fields).some(([n,f])=>n.includes('conflict')&&(f.value===true||Array.isArray(f.value)&&f.value.length));const error=Object.values(s.fields).some(f=>f.error===true);if($('filter').value==='error'&&!error||$('filter').value==='unknown'&&!unknown||$('filter').value==='conflict'&&!conflict)return;tr=t.insertRow();tr.insertCell().textContent=(s.index<5?'左':'右')+(s.index%5+1);columns.forEach(n=>{const f=s.fields[n],c=tr.insertCell();c.style.cssText='padding:6px;border:1px solid #526176;cursor:pointer';c.textContent=f?.value==null?'未知':typeof f.value==='object'?JSON.stringify(f.value):String(f.value);if(f?.error)c.style.background='#77363d';if(f?.reference)c.title='人工值：'+JSON.stringify(f.reference.value)+'；'+f.reference.validity;else c.title=f?.reason||f?.method||'';c.onclick=()=>{$('slot').value=s.index;show();$('field').value=n;showField()}})})}
function show(){const c=clips[+$('clip').value],r=c.rows[+$('frame').value],s=r.slots[+$('slot').value],names=Object.keys(s.fields);overview(r);$('pts').textContent=r.pts.toFixed(3)+' ms';$('card').src=s.card||'';$('derived').src=s.derived||'';$('identity').textContent='选手：'+(s.player||'未知')+'；每个字段独立保留候选和未知原因';const old=$('field').value;$('field').replaceChildren();names.forEach(n=>$('field').add(new Option(n,n)));if(names.includes(old))$('field').value=old;showField()}
function showField(){const s=clips[+$('clip').value].rows[+$('frame').value].slots[+$('slot').value],f=s.fields[$('field').value];$('crop').src=f.crop||'';$('crop').style.display=f.crop?'block':'none';$('details').textContent=JSON.stringify({value:f.value,human_reference:f.reference,status:f.status,unknown_reason:f.reason,method:f.method,model:f.model,semantic_config:f.semantic_config,raw_score:f.score,visual:f.visual,temporal:f.temporal},null,2)}
$('clip').onchange=()=>{$('frame').max=clips[+$('clip').value].rows.length-1;$('frame').value=0;show()};$('frame').oninput=show;$('slot').onchange=show;$('field').onchange=showField;$('filter').onchange=show;$('clip').onchange();</script>'''.replace('PAYLOAD',payload)
    (output/'review.html').write_text(html,encoding='utf-8')
    return dict(clips=len(view),page=str((output/'review.html').resolve()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--field-reference',type=Path);print(run(**vars(p.parse_args())))
