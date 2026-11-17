"""Read-only native minimap replay of frozen full-clip identity comparisons."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .trajectory_compact_video import read
from .agent_identity_bundle_loader import file_sha256


def build(run, config_path):
    run=Path(run);config=read(config_path);frozen=read(run/'frozen.json')
    if file_sha256(run/'predictions.json')!=frozen['predictions_sha256']:
        raise ValueError('Frozen predictions changed')
    clips=[]
    for entry in config['clips']:
        old=read(entry['evidence']);directory=run/entry['map_id']/old['round_uid']
        preview=read(directory/'preview.json');raw=read(directory/'direct-bindings.json')
        old_predictions={d['detection_id']:d['identity'] for e in old['evidence'] for d in e['detections']}
        frames=[]
        for f in preview['frames']:
            detections=[]
            for d in f['observations']:
                did=d['detection_id'];r=preview['classifications'][did]
                detections.append(dict(xy=d['center_px'],agent=r['candidate_agent'],score=r['score'],
                    old=old_predictions[did].get('player_uid'),raw=raw[did].get('player_uid'),
                    temporal=preview['bindings'][did].get('player_uid'),
                    color=r.get('color_evidence',{}).get('label'),
                    color_score=r.get('color_evidence',{}).get('score'),
                    color_method=r.get('color_evidence',{}).get('method','legacy_rule'),
                    team=r.get('team_uid'),
                    reason=preview['bindings'][did].get('reason'),
                    team_source=r.get('team_binding_provenance',{}).get('method','current_named_hud'),
                    team_anchor_ms=r.get('team_binding_provenance',{}).get('start_ms')))
            frames.append(dict(t=f['video_ms'],image=f['image'],valid=f['view_valid'],detections=detections))
        clips.append(dict(name=entry['key'],roster=preview['roster'],frames=frames))
    payload=json.dumps(clips,ensure_ascii=False).replace('<','\\u003c')
    page=r'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>完整片段身份对照</title>
<style>body{margin:24px;background:#151922;color:#eee;font:16px system-ui}select,button,input{font:inherit;margin:5px;padding:6px}canvas{background:#222;max-width:90vw;image-rendering:pixelated}main{display:flex;gap:24px;flex-wrap:wrap}aside{width:420px}#seek{width:650px;max-width:80vw}pre{white-space:pre-wrap;font:14px system-ui}.muted{color:#acb5c6}</style>
<h1>完整片段：特工识别与选手归属</h1><p>只读候选回放。5 fps 原生时间戳；紫框为未绑定，绿色为选手候选。轨迹线仅连接已归属观测，不补隐藏位置。</p>
<label>片段 <select id="clip"></select></label><label>对照 <select id="mode"><option value="temporal">当前模型＋轨迹关联</option><option value="raw">当前模型逐帧</option><option value="old">旧模板逐帧</option></select></label><label>选手 <select id="player"></select></label>
<p><button id="prev">上一帧</button><button id="play">播放</button><button id="next">下一帧</button><input id="seek" type="range" min="0" value="0"><span id="time"></span></p>
<main><canvas id="map" width="830" height="830"></canvas><aside><h2>当前帧</h2><pre id="detail"></pre><p class="muted">轨迹归属和分数均未经独立校准。回放不是人工确认结果；原始模型、训练集与 HUD 状态未改变。</p></aside></main>
<script>const clips=PAYLOAD;const $=id=>document.getElementById(id);let timer=null;
clips.forEach((c,i)=>{$('clip').add(new Option(c.name,i));});
function current(){return clips[+$('clip').value]}
function setup(){let c=current();$('seek').max=c.frames.length-1;$('seek').value=0;$('player').replaceChildren(new Option('全部',''));c.roster.forEach(p=>$('player').add(new Option(p.name+' / '+p.agent,p.player_uid)));draw()}
function draw(){const c=current(),i=+$('seek').value,f=c.frames[i],mode=$('mode').value,filter=$('player').value,names=Object.fromEntries(c.roster.map(p=>[p.player_uid,p.name]));$('time').textContent=`${i+1}/${c.frames.length} · ${(f.t/1000).toFixed(3)} s`;
let text=[`布局有效：${f.valid}；归属候选 ${f.detections.filter(d=>d[mode]).length}/${f.detections.length}`];f.detections.forEach(d=>text.push(`${d.agent} ${(d.score*100).toFixed(1)}% → ${names[d[mode]]||'未知'}\n颜色：${d.color||'未知'}${d.color_score==null?'':` ${(d.color_score*100).toFixed(1)}%`}；队伍：${d.team||'未绑定'}\n${d.team_source==='offline_round_named_hud'?'同回合具名 HUD 回溯':'具名 HUD'}${d.team_anchor_ms==null?'':`；证据时刻 ${(d.team_anchor_ms/1000).toFixed(3)} s`}\n${d.reason||''}`));$('detail').textContent=text.join('\n\n');
const img=new Image();img.onload=()=>{if(+$('seek').value!==i||current()!==c)return;const canvas=$('map'),ctx=canvas.getContext('2d');canvas.width=img.width*2;canvas.height=img.height*2;ctx.imageSmoothingEnabled=false;ctx.drawImage(img,0,0,canvas.width,canvas.height);canvas.dataset.renderedFrame=String(i);canvas.dataset.renderedClip=$('clip').value;
if(filter){ctx.strokeStyle='#ffd84d';ctx.lineWidth=2;ctx.beginPath();let last=null;for(let j=Math.max(0,i-25);j<=i;j++){let det=c.frames[j].detections.filter(d=>d[mode]===filter);if(det.length!==1){last=null;continue}let xy=det[0].xy;if(last&&c.frames[j].t-last.t<=250)ctx.lineTo(xy[0]*2,xy[1]*2);else ctx.moveTo(xy[0]*2,xy[1]*2);last={t:c.frames[j].t}}ctx.stroke()}
ctx.font='13px system-ui';for(const d of f.detections){if(filter&&d[mode]!==filter)continue;let x=d.xy[0]*2,y=d.xy[1]*2;ctx.strokeStyle=d[mode]?'#58ef9d':'#ed86ff';ctx.lineWidth=2;ctx.strokeRect(x-20,y-20,40,40);let label=names[d[mode]]||d.agent+' ?';ctx.fillStyle='#000c';ctx.fillRect(x-20,y-37,Math.min(170,ctx.measureText(label).width+8),17);ctx.fillStyle='#fff';ctx.fillText(label,x-16,y-24)}};img.src=f.image}
function step(n){$('seek').value=Math.max(0,Math.min(+$('seek').max,+$('seek').value+n));draw()}
$('clip').onchange=setup;$('seek').oninput=draw;$('mode').onchange=draw;$('player').onchange=draw;$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='播放'}else{timer=setInterval(()=>{if(+$('seek').value>=+$('seek').max)$('seek').value=-1;step(1)},200);$('play').textContent='暂停'}};setup();</script></html>'''.replace('PAYLOAD',payload)
    (run/'review.html').write_text(page,encoding='utf-8')
    return run/'review.html'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--config',required=True)
    a=p.parse_args();print(build(a.run,a.config))
