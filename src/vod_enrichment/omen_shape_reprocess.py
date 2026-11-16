"""Isolated offline shadow run; never writes production round artifacts."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch
import cv2
from . import store, omen_cast_tracks as tracks, omen_ring_shape as shape
from .omen_instances import read_current
from .omen_shape_benchmark import ROOT, code_hashes


def run():
    params=read_current(ROOT/'parameter-freeze.json');impl=read_current(ROOT/'implementation-freeze.json')
    acceptance=read_current(ROOT/'validation/results.json')
    if not acceptance.get('passed'):raise ValueError('Detector validation must pass before full processing')
    if code_hashes()!=impl['code_sha256']:raise ValueError('Frozen detector changed')
    source_signature=tracks.input_signature;save=store.atomic_json
    def signature(payload,config,root=store.ROOT):
        return store.digest({'upstream':source_signature(payload,config,root),'detector':impl,'config':params['config'],'experiment':str(ROOT)})
    def isolated_save(path,value):
        path=Path(path)
        if path.name=='omen-cast-tracks.json':
            path=ROOT/'processed'/value['map_id']/f"r{value['round_num']:03d}.json"
        elif 'omen-cast-tracks' not in path.parts:
            raise ValueError('Unexpected output path in shadow tracker: '+str(path))
        value={**value,'detector':{'version':shape.VERSION,'config':params['config'],'code_sha256':impl['code_sha256']},'shadow_only':True}
        save(path,value)
    jobs=[];protected={}
    for mid in tracks.MAPS:
        cfg=read_current(store.ROOT/'configs'/f'{mid}.json')
        for row in cfg['rounds']:
            n=row['round_num'];jobs.append((mid,n))
            for file in store.round_dir(mid,n).glob('*'):
                if file.is_file() and file.suffix in ('.json','.jsonl'):protected[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
            original=store.round_dir(mid,n)/'omen-cast-tracks.json'
            if original.exists():
                target=ROOT/'baseline-tracks'/mid/f'r{n:03d}.json';target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():target.write_bytes(original.read_bytes())
    save(ROOT/'protected-before-reprocess.json',protected)
    cv2.setNumThreads(2);started=time.monotonic();results=[]
    with patch.object(tracks,'candidates',partial(shape.candidates,**params['config'])),patch.object(tracks,'input_signature',signature),patch.object(store,'atomic_json',isolated_save):
        with ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(lambda job:tracks.process_round(*job),jobs):
                results.append(result);print(json.dumps(result),flush=True)
                save(ROOT/'processing-progress.json',{'completed_rounds':len(results),'total_rounds':len(jobs),'elapsed_seconds':time.monotonic()-started,'rows':results})
    unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items())
    report={'rounds':len(results),'wall_seconds':time.monotonic()-started,'production_files_unchanged':unchanged,'protected_files':len(protected),'rows':results}
    save(ROOT/'processing-results.json',report)
    if not unchanged:raise ValueError('Production artifact changed during isolated run')
    return report


if __name__=='__main__':run()
