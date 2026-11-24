"""Bounded natural-video research references, with no predicted coordinates shown."""
from __future__ import annotations

import json
from pathlib import Path


def prepare_reference_packet(sidecar, media_path, registration, output, *, count=16):
    import av
    import cv2
    from .media_digest import media_sha256
    from .store import atomic_json
    from .trajectory_reconstruction import sha
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    frames = sidecar['frames']
    chosen = [frames[round(i*(len(frames)-1)/(count-1))] for i in range(count)]
    records = []
    with av.open(str(media_path)) as container:
        stream = container.streams.video[0]
        for i, item in enumerate(chosen):
            pts = item['video_ms']
            container.seek(max(0, int(pts/1000/float(stream.time_base))), stream=stream, backward=True)
            for frame in container.decode(stream):
                t = float(frame.pts*stream.time_base)*1000 if frame.pts is not None else -1
                if t < pts-.01:
                    continue
                if abs(t-pts) > .02:
                    raise ValueError('Reference packet requires exact decoded PTS')
                x,y,w,h = map(int,registration['rect'])
                crop = frame.to_ndarray(format='bgr24')[y:y+h,x:x+w]
                target = directory/f'frame-{i:03d}.png'
                cv2.imwrite(str(target), crop)
                records.append(dict(frame_id=item['frame_id'],round_uid=item['round_uid'],video_ms=pts,
                    native_decoded_video_ms=t,crop_path=target.name,crop_sha256=sha(target),
                    players=[dict(player_uid=p['player_uid'],position=None,visible=None,life_state='unknown',
                                  position_evaluable=False,annotation_status='pending',prediction_seen=None)
                             for p in sidecar['roster']]))
                break
    packet = dict(schema_version='trajectory-natural-reference-packet-1',
        purpose='Development research labels; not a pre-frozen independent holdout',
        media_sha256=media_sha256(media_path),map_uid=sidecar['map_uid'],roster=sidecar['roster'],
        selection=dict(method='uniform native frame indices',count=count),records=records,
        predictions_displayed=False,prior_exposure_must_be_declared=True,
        population_size=10,labels_imported=False,accuracy_accepted=False)
    atomic_json(directory/'packet.json',packet)
    payload=json.dumps(packet,ensure_ascii=True).replace('<','\\u003c')
    page='''<!doctype html><meta charset="utf-8"><title>Natural video references</title>
<style>body{background:#111827;color:white;font:16px system-ui;margin:20px}canvas{width:620px;max-width:100%;image-rendering:pixelated}button,select,input{font:inherit;margin:5px}pre{white-space:pre-wrap}</style>
<h1>自然视频研发参考包</h1><p>逐帧核对身份后点击圆心。未知或遮挡保持不可评分；不能猜测遮挡坐标。页面不展示预测，但请如实声明之前是否看过预测。</p>
<label>帧<select id="frame"></select></label><label>选手<select id="player"></select></label>
<label>可见<select id="visible"><option value="">未知</option><option value="true">可见</option><option value="false">不可见</option></select></label>
<label>生命<select id="life"><option>unknown</option><option>alive</option><option>dead</option></select></label>
<label>已看过预测<select id="exposure"><option value="">未声明</option><option value="true">是</option><option value="false">否</option></select></label>
<label>审阅人<input id="reviewer"></label><button id="save">保存当前标签</button><button id="export">导出参考JSON</button><p id="status"></p><canvas id="canvas"></canvas><pre id="detail"></pre>
<script id="data" type="application/json">__PAYLOAD__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),C=$('canvas'),G=C.getContext('2d');let selected=null;const img=new Image();
for(let i=0;i<D.records.length;i++){const o=document.createElement('option');o.value=i;o.textContent=(D.records[i].video_ms/1000).toFixed(3)+'s';$('frame').append(o);}for(const p of D.roster){const o=document.createElement('option');o.value=p.player_uid;o.textContent=p.player_uid+(p.agent?' / '+p.agent:'');$('player').append(o);}
function row(){return D.records[Number($('frame').value)];}function player(){return row().players.find(p=>p.player_uid===$('player').value);}function show(){const p=player();$('visible').value=p.visible===null?'':String(p.visible);$('life').value=p.life_state;$('exposure').value=p.prediction_seen===null?'':String(p.prediction_seen);selected=p.position;$('detail').textContent=JSON.stringify(p,null,2);}
function load(){img.src=row().crop_path;show();}img.onload=()=>{C.width=img.width;C.height=img.height;G.drawImage(img,0,0);};
C.onclick=e=>{const b=C.getBoundingClientRect(),x=(e.clientX-b.left)*C.width/b.width,y=(e.clientY-b.top)*C.height/b.height;selected=[x/C.width*100,y/C.height*100];G.drawImage(img,0,0);G.strokeStyle='#ff3040';G.beginPath();G.arc(x,y,7,0,Math.PI*2);G.stroke();$('status').textContent='圆心 '+JSON.stringify(selected);};
$('save').onclick=()=>{const p=player();p.visible=$('visible').value===''?null:$('visible').value==='true';p.life_state=$('life').value;p.prediction_seen=$('exposure').value===''?null:$('exposure').value==='true';p.position=p.visible===true&&p.life_state!=='dead'?selected:null;p.position_evaluable=!!p.position;p.annotation_status='reviewed';show();};
$('export').onclick=()=>{if(!$('reviewer').value.trim()){alert('填写审阅人');return;}const references=D.records.flatMap(f=>f.players.filter(p=>p.annotation_status==='reviewed').map(p=>({...p,round_uid:f.round_uid,video_ms:f.video_ms,truth_source:'human_video_development'})));const result={...D,reviewer:$('reviewer').value.trim(),references};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:'application/json'}));a.download='natural-references-reviewed.json';a.click();};$('frame').onchange=load;$('player').onchange=show;load();
</script>'''
    (directory/'review.html').write_text(page.replace('__PAYLOAD__',payload),encoding='utf-8')
    return dict(directory=str(directory),frames=len(records),player_slots=len(records)*10,
                labels_imported=False,accuracy_accepted=False)
