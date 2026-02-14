# Uzbekistan LPR (RTSP/Video)

Production-oriented pipeline for Uzbekistan license plate recognition (`NNLNNNLL`, e.g. `01A123BC`) from RTSP or MP4.

## Architecture

1. **reader** (`app/video_reader.py`) reads RTSP/mp4 using OpenCV and pushes JPEG frames to Redis queue (`frame_queue`).
2. **worker** (`app/worker.py`) pops frames, detects plate ROI, preprocesses image, runs OCR, normalizes/validates plate format, writes to PostgreSQL, and publishes events to Redis pub/sub channel (`events`).
3. **api** (`app/api.py`) serves:
   - `GET /events` SSE live stream,
   - `GET /ws` WebSocket live stream,
   - `GET /history` logs from PostgreSQL,
   - `GET /` UI table.

## Uzbekistan plate format

- Regex used: `^\d{2}[A-Z]\d{3}[A-Z]{2}$`
- OCR correction examples handled:
  - `O,Q,D -> 0`
  - `I,L -> 1`
  - `S -> 5`
  - `B -> 8`
  - reverse mapping at letter positions (`0->O`, `1->I`, ...)

## Run with Docker Compose

```bash
docker compose up --build
```

Then open:
- API/UI: `http://localhost:8000`
- SSE stream: `http://localhost:8000/events`

### Input source setup

Default reader source is `/data/sample.mp4`. Place your test file at `./data/sample.mp4`.

For RTSP, override environment variable:

```bash
VIDEO_SOURCE=rtsp://user:pass@camera-ip/stream docker compose up --build reader worker api
```

## REST and stream usage examples

```bash
curl -s http://localhost:8000/health
curl -s 'http://localhost:8000/history?limit=50&offset=0'
curl -N http://localhost:8000/events
```

Browser WebSocket test:

```js
const ws = new WebSocket('ws://localhost:8000/ws');
ws.onmessage = (e) => console.log(JSON.parse(e.data));
```

## Performance notes (<200ms target at 1080p, CPU)

- Limit ingest FPS (`READ_FPS_LIMIT=10..20`) to fit CPU budget.
- Keep queue short (`QUEUE_MAX_LEN`) to avoid stale frames.
- Use an optimized plate detector model (INT8/OpenVINO/ONNXRuntime CPU).
- Increase worker replicas horizontally and partition sources by stream.
- Tune ROI preprocessing and Tesseract config (`--psm 7`, whitelist).

## OCR quality improvements

- Train/fine-tune detector specifically on Uzbekistan plates.
- Add perspective correction before OCR.
- Use temporal voting: aggregate plate hypotheses across 3-5 frames.
- Use super-resolution on small ROIs.
- Replace generic OCR with CRNN/TrOCR model fine-tuned on local plates.

## Debug frames

Worker writes annotated frames to `./debug_frames` (if `DEBUG_ENABLED=true`).

## Modules

- `app/video_reader.py`
- `app/detector.py`
- `app/preprocess.py`
- `app/ocr.py`
- `app/api.py`


## Why you may see `Not Found`

If you open the service in a CI/browser preview environment, it may request a non-root URL first (for example `/preview`), which can return `Not Found` if only `/` exists.

This project now includes a browser-path fallback route in FastAPI that serves the dashboard for unknown UI paths. API routes (`/history`, `/events`, `/ws`, `/health`) continue to work normally.

Also verify:
- API container is actually running (`docker compose ps`),
- you open the API port (`8000` by default),
- dependencies are installed if you run locally without Docker (`uvicorn`, etc.).
