"""Recover a completely decoded prefix of an interrupted public VOD download.

The interrupted file stays untouched. A separate lossless video asset is
registered only after decoding every frame and verifying timestamp continuity.
Its provenance explicitly records that the original download is incomplete.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from . import media, store
from .smoke_dataset import sha256, read


def validate_video(path, required_end_ms):
    import av
    count=0;first=last=None;max_gap=0.0
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        stream.thread_type='AUTO'
        period=1000/float(stream.average_rate)
        width,height=stream.width,stream.height
        for frame in container.decode(stream):
            if frame.pts is None or frame.is_corrupt:
                raise ValueError('Missing timestamp or corrupt decoded frame')
            pts=float(frame.pts*stream.time_base)*1000
            if last is not None:
                gap=pts-last
                if gap<=0 or gap>period*1.6:
                    raise ValueError(f'Decoded timestamp discontinuity at {pts} ms')
                max_gap=max(max_gap,gap)
            if first is None:first=pts
            last=pts;count+=1
            if count%30000==0:print(json.dumps({'decoded_frames':count,'video_ms':pts}),flush=True)
    if first is None or first>period*1.6 or last+period<required_end_ms:
        raise ValueError('Recovered prefix does not cover the requested interval')
    return {'decoded_frames':count,'first_frame_ms':first,'last_frame_ms':last,
            'max_frame_gap_ms':max_gap,'width':width,'height':height,
            'fps':1000/period,'validated_end_ms':last+period}


def recover(path, end_ms, source_url, root=store.ROOT):
    import av
    path=path.resolve();media_root=(root/'media').resolve()
    if not path.is_relative_to(media_root) or not path.name.endswith('.part'):
        raise ValueError('Expected an interrupted download under the media directory')
    if not math.isfinite(end_ms) or end_ms<=0:raise ValueError('Positive finite end time required')
    output=media_root/f'{path.name.removesuffix(".mp4.part")}-prefix-{int(end_ms)}.mp4'
    receipt=root/'sources'/f'{output.stem}-recovery.json'
    with store.locked(root/'source-recovery'/output.stem):
        previous=read(receipt)
        if previous and output.exists():
            if previous['requested_end_ms']!=end_ms or previous['source_url']!=source_url:
                raise ValueError('Recovery request disagrees with existing provenance')
            if previous['output_sha256']!=sha256(output):raise ValueError('Recovered asset changed')
            return previous
        if output.exists():raise ValueError('Existing asset has no validated recovery receipt')
        pending=output.with_suffix('.unverified.mp4')
        if pending.exists():raise ValueError(f'Unverified recovery retained for inspection: {pending}')
        original_stat=path.stat()
        # Stop on a keyframe so all preceding B/P frames keep their references.
        with av.open(str(path)) as source, av.open(str(pending),'w') as target:
            stream=source.streams.video[0]
            copied=target.add_stream_from_template(stream,opaque=True)
            stopped=False
            for packet in source.demux(stream):
                if packet.dts is None:continue
                at=float(packet.dts*packet.time_base)*1000
                if at>=end_ms and packet.is_keyframe:
                    stopped=True;break
                packet.stream=copied;target.mux(packet)
            if not stopped:raise ValueError('Partial source ended before a complete requested prefix')
        validation=validate_video(pending,end_ms)
        now=path.stat()
        if (now.st_size,now.st_mtime_ns)!=(original_stat.st_size,original_stat.st_mtime_ns):
            raise ValueError('Source download changed during recovery')
        output_hash=sha256(pending)
        os.replace(pending,output)
        asset_id=media.register_asset(output,source_url=source_url,root=root)
        result={'status':'verified_partial_source_prefix','asset_id':asset_id,
                'source_url':source_url,'original_download_complete':False,
                'original_path':str(path),'original_size_bytes':original_stat.st_size,
                'original_mtime_ns':original_stat.st_mtime_ns,'source_start_ms':0,
                'requested_end_ms':end_ms,'output':str(output),'output_sha256':output_hash,
                'encoding':'video_stream_copy','validation':validation}
        store.atomic_json(receipt,result)
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path);p.add_argument('--end-ms',type=float,required=True)
    p.add_argument('--source-url',required=True);a=p.parse_args()
    print(json.dumps(recover(a.path,a.end_ms,a.source_url),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
