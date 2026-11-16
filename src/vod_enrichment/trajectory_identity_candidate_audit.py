"""Bounded detector cross-check of machine anchor proposals, never identity truth."""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

from .trajectory_identity_model import sha256


def audit(anchor_path, model_metadata, output_dir, limit=30):
    import cv2
    from ultralytics import YOLO
    from .player_icon_circle_v2 import _predict, POLICY

    if not 1 <= limit <= 30:
        raise ValueError('Bounded audit requires 1..30 candidates')
    anchor_path, model_metadata = Path(anchor_path), Path(model_metadata)
    anchors = json.loads(anchor_path.read_text(encoding='utf-8'))
    metadata = json.loads(model_metadata.read_text(encoding='utf-8'))
    if metadata.get('version') != 'circle-center-v2':
        raise ValueError('Expected circle-center-v2 metadata')
    weights = Path(metadata['weights'])
    if sha256(weights) != metadata['model_sha256']:
        raise ValueError('Detector weights changed')
    candidates = anchors.get('partitions', {}).get('confirmed_map', [])
    selected = sorted(candidates, key=lambda c: (-c['quality']['score'], c['candidate_id']))[:limit]
    if not selected or any(c.get('verified') or c.get('player_uid') or not c.get('map_time_confirmed') for c in selected):
        raise ValueError('Expected unbound machine proposals in confirmed map intervals')
    paths = list(dict.fromkeys(c['frame_path'] for c in selected))
    for c in selected:
        if sha256(c['frame_path']) != c['frame_sha256'] or sha256(c['crop_path']) != c['crop_sha256']:
            raise ValueError('Candidate pixels changed')
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    (output/'images').mkdir()
    predictions = dict(zip(paths, _predict(YOLO(str(weights)), paths)))
    rows = []
    for index, c in enumerate(selected):
        detections = predictions[c['frame_path']]
        center = c['center_crop_px']
        nearest = min(detections, key=lambda d: math.dist(center, [(d['box'][0]+d['box'][2])/2, (d['box'][1]+d['box'][3])/2]), default=None)
        distance = math.dist(center, [(nearest['box'][0]+nearest['box'][2])/2, (nearest['box'][1]+nearest['box'][3])/2]) if nearest else None
        image = cv2.imread(c['frame_path'])
        cv2.circle(image, tuple(round(v) for v in center), 12, (0,255,255), 2)
        if nearest:
            x1,y1,x2,y2 = [round(v) for v in nearest['box']]
            cv2.rectangle(image,(x1,y1),(x2,y2),(255,255,0),1)
        image_path = f'images/{index:02d}.png'
        cv2.imwrite(str(output/image_path), image)
        rows.append(dict(candidate_id=c['candidate_id'], video_ms=c['video_ms'], round_uid=c.get('round_uid'),
            proposal_center=center, proposal_quality=c['quality'], frame_path=c['frame_path'],
            frame_sha256=c['frame_sha256'], crop_path=c['crop_path'], crop_sha256=c['crop_sha256'],
            detections=detections, nearest_detection=nearest, nearest_center_distance_px=distance,
            detector_agrees_within_9px=distance is not None and distance<=9,
            annotated_image=image_path, player_uid=None, human_label=None, verified=False,
            training_allowed=False, acceptance_status='machine_crosscheck_only'))
    report = dict(schema_version='trajectory-anchor-detector-audit-1', status='human_review_pending',
        anchor_set_path=str(anchor_path.resolve()), anchor_set_sha256=sha256(anchor_path),
        model_metadata_path=str(model_metadata.resolve()), model_metadata_sha256=sha256(model_metadata),
        weights_sha256=sha256(weights), detector_policy=POLICY, code_sha256=sha256(__file__),
        selection='top quality from confirmed_map partition only; maximum 30',
        selected_count=len(rows), frames_inferred=len(paths),
        detector_agreement_count=sum(r['detector_agrees_within_9px'] for r in rows),
        reference_count=0, independent_accuracy=None, uid_binding_ready=False, default_enabled=False,
        limitations=['Detector agreement is not independent truth', 'Final detector trained on 270-m1 rounds 2 and 17; overlapping candidates are development only',
            'Detector is position-only and cannot confirm agent or UID', 'No unconfirmed map intervals used'], rows=rows)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    cards=[]
    for i,r in enumerate(rows):
        d=r['nearest_center_distance_px']
        cards.append(f'<article><h3>{i+1}: {html.escape(r["candidate_id"])}</h3><p>PTS {r["video_ms"]} · nearest {d} px</p><img src="{r["annotated_image"]}"><label>人工确认图标 <select data-index="{i}" data-field="is_player"><option value="">未确认</option><option value="yes">是</option><option value="no">否</option><option value="unknown">不确定</option></select></label> <label>Agent <input data-index="{i}" data-field="agent"></label> <label>UID <input data-index="{i}" data-field="player_uid"></label></article>')
    skeleton=[dict(candidate_id=r['candidate_id'], frame_sha256=r['frame_sha256'], video_ms=r['video_ms'], is_player=None, agent=None, player_uid=None, verified=False) for r in rows]
    page='<!doctype html><meta charset="utf-8"><title>Top30 candidate review</title><style>body{font:16px sans-serif;max-width:1100px;margin:auto}article{border:1px solid #aaa;padding:15px;margin:15px 0}img{display:block;max-width:100%;image-rendering:pixelated}input{width:120px}</style><h1>Top30 候选人工审核</h1><p>黄色圆：原候选；青色框：circle-center-v2最近检测。所有字段为空，检测一致性不代表身份正确。仅已确认地图时段；审核结果供研发，不能直接确认初始化 UID。</p><label>Reviewer <input id="reviewer"></label><button id="download">下载审核 JSON</button>'+''.join(cards)+'<script>const rows='+json.dumps(skeleton)+';document.getElementById("download").onclick=()=>{document.querySelectorAll("[data-field]").forEach(e=>rows[+e.dataset.index][e.dataset.field]=e.value||null);const reviewer=document.getElementById("reviewer").value;const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({schema_version:"anchor-candidate-review-1",reviewer,reviewer_type:"human",prediction_seen:true,rows},null,2)],{type:"application/json"}));a.download="anchor-candidate-review.json";a.click();URL.revokeObjectURL(a.href)};</script>'
    (output/'review.html').write_text(page,encoding='utf-8')
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--anchors',required=True);p.add_argument('--model',required=True);p.add_argument('--output',required=True)
    a=p.parse_args()
    r=audit(a.anchors,a.model,a.output)
    print(json.dumps({k:r[k] for k in ('selected_count','frames_inferred','detector_agreement_count','status')}))
