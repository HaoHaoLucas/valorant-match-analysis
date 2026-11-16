"""Independent player-statistics service, without replay/model startup costs.

uvicorn src.api.player_service:app --host 127.0.0.1 --port 8002 --workers 4
"""
from fastapi import FastAPI

from .vlr_routes import router

app = FastAPI(title="FIELDWORK player statistics", version="1.0.0")
app.include_router(router)
