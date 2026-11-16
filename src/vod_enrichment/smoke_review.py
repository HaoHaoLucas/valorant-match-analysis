"""Export an offline, editable annotation packet with native source-video links.

The page only downloads review JSON. Importing that JSON uses the same strict
complete-frame/hash/test-isolation validation as the CLI. Opening a proposal
does not mark a frame reviewed, and unfinished frames are never exported.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

from . import store
from .smoke_dataset import ROOT, read
from .smoke_registry import CLASSES, RULES


def export(root=ROOT, offset=0, limit=50, split=None, source_root=store.ROOT, drafts_only=False, maps=None):
    if offset<0 or not 1<=limit<=200:raise ValueError('Use a nonnegative offset and a batch of 1..200')
    manifest=read(root/'manifest.json')
    if not manifest:raise ValueError('Export source crops first')
    rows=[r for r in manifest['images'] if r['review_status']=='pending' and (split is None or r['split']==split)]
    if maps:rows=[r for r in rows if r['map_id'] in maps]
    if drafts_only:rows=[r for r in rows if (root/'review-drafts'/f'{r["id"]}.json').exists()]
    rows=rows[offset:offset+limit]
    if not rows:raise ValueError('No pending frames in this batch')
    prefix='-'.join(sorted({r['map_id'] for r in rows}))+'-' if maps else ''
    output=root/'review-packets'/f'{prefix}{"drafts" if drafts_only else split or "all"}-{offset:05d}.html'
    output.parent.mkdir(parents=True,exist_ok=True)
    from .replay import context
    from .alignment import map_time,segments_from
    packet=[];contexts={};configs={}
    for r in rows:
        image=(root/r['image']).resolve()
        if not image.is_relative_to(root.resolve()):raise ValueError('Image outside dataset')
        video=store.asset_path(r['asset_id'],source_root)
        key=(r['map_id'],r['round_num'])
        if key not in contexts:contexts[key]=context(*key)
        if r['map_id'] not in configs:configs[r['map_id']]=read(source_root/'configs'/f'{r["map_id"]}.json')
        rnd=next(v for v in configs[r['map_id']]['rounds'] if v['round_num']==r['round_num'])
        mapped=map_time(segments_from(rnd['segments']),r['video_ms'])
        ctx=contexts[key]
        draft=read(root/'review-drafts'/f'{r["id"]}.json') if r['split']!='test' else None
        if draft and draft.get('image_sha256')!=r['image_sha256']:draft=None
        uri=lambda p:quote(Path(os.path.relpath(p,output.parent)).as_posix(),safe='/.-')
        # No proposals or annotations may be exposed for held-out reference work.
        packet.append(r|{'image_url':uri(image),'video_url':uri(video),'draft':draft,
                         'rib_context':{'map_name':ctx['map_name'],'players':ctx['players'],'casts':ctx['ability_casts'],
                                        'action_ms':mapped[0] if mapped else None,'alignment_error_ms':mapped[1] if mapped else None},
                         'proposals':[] if r['split']=='test' else r.get('proposals',[])})
    data=json.dumps({'images':packet,'classes':list(CLASSES),'abilities':list(RULES)+['stars'],
                     'packet_id':store.digest(packet)},ensure_ascii=False).replace('<','\\u003c')
    template=Path(__file__).with_name('smoke_review.html').read_text(encoding='utf-8')
    output.write_text(template.replace('__PACKET_JSON__',data),encoding='utf-8')
    return {'output':str(output.resolve()),'pending_frames':len(packet)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--offset',type=int,default=0);p.add_argument('--limit',type=int,default=50)
    p.add_argument('--split',choices=['train','val','test']);p.add_argument('--drafts',action='store_true')
    p.add_argument('--maps',nargs='+');a=p.parse_args()
    print(json.dumps(export(a.root,a.offset,a.limit,a.split,drafts_only=a.drafts,maps=a.maps),ensure_ascii=False))


if __name__=='__main__':main()
