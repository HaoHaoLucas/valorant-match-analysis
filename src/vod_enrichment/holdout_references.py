"""Freeze prediction-free source packets for the held-out blind review batch."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from .alignment import segments_from
from .references import create_source
from .replay import context
from .store import ROOT,asset_path,atomic_json
from .utility_temporal import inverse_time

def freeze(root=ROOT):
    manifest=json.loads((root/'validation/holdout-manifest.json').read_text())
    config=json.loads((root/'configs/272-m1.json').read_text()); chosen=set(manifest['selected_rounds']);rows=[]
    for n in sorted(chosen):
        ctx=context('272-m1',n);segments=segments_from(next(r for r in config['rounds'] if r['round_num']==n)['segments'])
        for cast in ctx['casts']:
            if cast['category'] not in ('smoke','wall'):continue
            video=inverse_time(segments,cast['action_ms'])
            if video is None:continue
            category=cast['category'];rid=f"holdout-272-m1-r{n:02d}-{category}-{len([r for r in rows if r['category']==category])+1:03d}"
            if len([r for r in rows if r['category']==category]) >= (30 if category=='smoke' else 10):continue
            source={'reference_id':rid,'map_id':'272-m1','round_num':n,'category':category,
                'evidence':[{'asset_id':config['video']['asset_id'],'video_ms':max(0,video),'frame_ms':1000/config['video']['fps']}],
                'video_window_ms':{'earliest_ms':max(0,video-5000),'latest_ms':video+8000},
                'coordinate_space':'plot_percent','coordinate_version':'rib-overview-v1',
                'instruction':'从原视频判断该时间窗内所有可辨认的烟墙实例；归属、几何和生效边界未知项保留编号。提交前不会显示自动结果。',
                'stratum':'selected-round-rib-cue','source_version':'holdout-blind-v1'}
            create_source(source,root);rows.append({'reference_id':rid,'round_num':n,'category':category,'evidence_video_ms':video})
    out={'version':'holdout-blind-v1','manifest_sample_sha256':manifest['sample_sha256'],'prediction_free':True,
         'packets':rows,'counts':{'smoke':sum(r['category']=='smoke' for r in rows),'wall':sum(r['category']=='wall' for r in rows)},
         'status':'awaiting_human_reference_submission'}
    atomic_json(root/'validation/holdout-reference-batch.json',out);return out

if __name__=='__main__':
    print(json.dumps(freeze(),ensure_ascii=False))
