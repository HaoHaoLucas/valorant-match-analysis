"""Isolated scratch store for browser save/undo checks. Never writes real corrections."""
import shutil
from fastapi import FastAPI
from src.api.enrichment import router
from . import store

scratch=store.ROOT/'research/qa-store'
target=store.round_dir('270-m1',2,scratch)
target.mkdir(parents=True,exist_ok=True)
shutil.copy2(store.round_dir('270-m1',2)/'automatic.json',target/'automatic.json')
attribution=store.round_dir('270-m1',2)/'attribution.json'
if attribution.exists():shutil.copy2(attribution,target/'attribution.json')
_load,_append=store.load,store.append_correction
store.load=lambda mid,n:_load(mid,n,scratch)
store.append_correction=lambda mid,n,change:_append(mid,n,change,scratch)
app=FastAPI();app.include_router(router)
