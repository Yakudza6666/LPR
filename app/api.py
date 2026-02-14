from __future__ import annotations

import asyncio
import json
from typing import AsyncGenerator

import redis
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.db import fetch_history, init_db

app = FastAPI(title='Uzbekistan LPR', version='1.0.0')
templates = Jinja2Templates(directory='app/templates')


@app.on_event('startup')
def startup() -> None:
    init_db()


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/', response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse('index.html', {'request': request})


@app.get('/history')
def history(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
    return {'items': fetch_history(limit=limit, offset=offset)}


async def event_stream() -> AsyncGenerator[str, None]:
    client = redis.from_url(settings.redis_url, decode_responses=True)
    pubsub = client.pubsub(ignore_subscribe_messages=True)
    pubsub.subscribe(settings.events_channel)
    try:
        while True:
            message = pubsub.get_message(timeout=1.0)
            if message and message.get('type') == 'message':
                yield f"data: {message['data']}\n\n"
            await asyncio.sleep(0.05)
    finally:
        pubsub.close()


@app.get('/events')
async def events() -> StreamingResponse:
    return StreamingResponse(event_stream(), media_type='text/event-stream')


@app.websocket('/ws')
async def websocket_events(websocket):
    await websocket.accept()
    client = redis.from_url(settings.redis_url, decode_responses=True)
    pubsub = client.pubsub(ignore_subscribe_messages=True)
    pubsub.subscribe(settings.events_channel)
    try:
        while True:
            message = pubsub.get_message(timeout=1.0)
            if message and message.get('type') == 'message':
                await websocket.send_text(message['data'])
            await asyncio.sleep(0.05)
    finally:
        pubsub.close()


@app.get('/{full_path:path}', response_class=HTMLResponse)
def index_fallback(request: Request, full_path: str):
    # Some preview/proxy environments open non-root paths first (e.g. /preview).
    # Return the same dashboard page for unknown browser paths instead of raw 404.
    return templates.TemplateResponse('index.html', {'request': request})
