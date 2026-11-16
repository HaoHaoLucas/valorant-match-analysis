"""Bounded anonymous native-video sampling; no recognizers or RIB truth."""
import argparse
import io
import urllib.request
from pathlib import Path
import av
import cv2
from .recognition_review import read,sha
from . import store


class RangeVideo(io.RawIOBase):
    def __init__(self, fmt, budget=256*1024**2):
        self.fmt=fmt;self.pos=0;self.size=fmt['filesize'];self.cache={};self.total=0;self.budget=budget
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,n,whence=0):
        self.pos=n if whence==0 else self.pos+n if whence==1 else self.size+n
        if self.pos<0:raise ValueError('Negative seek')
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        out=[]
        while n>0 and self.pos<self.size:
            start=self.pos//2097152*2097152
            if start not in self.cache:
                if self.total+min(2097152,self.size-start)>self.budget:raise ValueError('Acquisition budget exceeded')
                req=urllib.request.Request(self.fmt['url'],headers={**self.fmt.get('http_headers',{}),
                    'Range':f'bytes={start}-{min(start+2097151,self.size-1)}'})
                with urllib.request.urlopen(req,timeout=25) as response:
                    if response.status!=206:raise ValueError('Server ignored bounded range request')
                    self.cache[start]=response.read(2097152)
                self.total+=len(self.cache[start])
            chunk=self.cache[start];offset=self.pos-start;count=min(n,len(chunk)-offset)
            if count<=0:break
            out.append(chunk[offset:offset+count]);self.pos+=count;n-=count
        return b''.join(out)


def acquire(allocation,metadata,output,map_indices,rounds):
    import yt_dlp
    allocation=read(allocation);output=Path(output)
    if output.exists():raise ValueError('Use a new acquisition directory')
    if allocation['split'] not in ('calibration','independent_test') or allocation['prediction_display_allowed'] is not False:
        raise ValueError('Locked blind allocation required')
    metadata=Path(metadata);match=next(m for m in read(metadata) if m['id']==allocation['vods_id'])
    jobs=[]
    for i in map_indices:
        for r in rounds:
            hint=match['timestamps'][i-1][r-1]
            jobs.append(dict(map_number=i,map_name_hint=match['maps'][i-1],round_hint=r,
                requested_ms=(hint['start_time']+12)*1000,phase_hint='active'))
    output.mkdir(parents=True)
    plan=dict(source=allocation,jobs=jobs,metadata_sha256=sha(metadata),
        policy='Third-party timestamps only sampling hints; no RIB or predictions',predictions_run=False)
    store.atomic_json(output/'sampling-plan.json',plan)  # Fixed before video acquisition.
    options=dict(quiet=True,skip_download=True,noplaylist=True,socket_timeout=20,retries=1,js_runtimes={'node':{}})
    with yt_dlp.YoutubeDL(options) as ydl:data=ydl.extract_info(allocation['source_url'],download=False)
    formats=[f for f in data['formats'] if f.get('height')==1080 and f.get('protocol')=='https' and f.get('filesize')]
    fmt=next((f for f in formats if f['format_id']=='399'),formats[0])
    remote=RangeVideo(fmt);frames=[]
    with av.open(remote) as container:
        stream=container.streams.video[0]
        if (stream.width,stream.height)!=(1920,1080):raise ValueError('Native 1080p required')
        for job in jobs:
            container.seek(int(job['requested_ms']/1000/float(stream.time_base)),stream=stream,backward=True)
            for frame in container.decode(stream):
                if frame.pts is None:continue
                pts=float(frame.pts*stream.time_base)*1000
                if pts<job['requested_ms']:continue
                if pts-job['requested_ms']>100:raise ValueError('PTS sampling drift')
                path=output/f'm{job["map_number"]}-r{job["round_hint"]:02}.png'
                if not cv2.imwrite(str(path),frame.to_ndarray(format='bgr24')):raise OSError(path)
                frames.append(dict(job,video_ms=pts,path=str(path.resolve()),sha256=sha(path),
                    native_size=[1920,1080],context_human_verified=False))
                print(path.name,round(pts,3),flush=True);break
            else:raise ValueError('Frame unavailable')
    receipt=dict(source=allocation,frames=frames,format_id=fmt['format_id'],title=data['title'],
        bytes_downloaded=remote.total,sampling_plan_sha256=sha(output/'sampling-plan.json'),predictions_run=False)
    store.atomic_json(output/'frames.json',receipt)
    return dict(frames=len(frames),bytes_downloaded=remote.total)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('allocation','metadata','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--map-indices',nargs='+',type=int,required=True)
    p.add_argument('--rounds',nargs='+',type=int,required=True)
    print(acquire(**vars(p.parse_args())))
