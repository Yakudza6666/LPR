from __future__ import annotations

import base64
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import redis

from app.config import settings
from app.db import init_db, insert_event
from app.detector import PlateDetector
from app.ocr import read_plate_text
from app.preprocess import preprocess_roi

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def _decode_frame(msg: str) -> tuple[int, np.ndarray, str]:
    payload = json.loads(msg)
    frame_id = int(payload['frame_id'])
    ts = payload['ts']
    image_bytes = base64.b64decode(payload['image_b64'])
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame_id, frame, ts


def _get_direction(plate: str, x_center: int, cache: dict[str, int]) -> str:
    prev = cache.get(plate)
    cache[plate] = x_center
    if prev is None:
        return 'unknown'
    return 'out' if x_center > prev else 'in'


def _save_debug(frame: np.ndarray, bbox: tuple[int, int, int, int], plate: str, conf: float, frame_id: int) -> None:
    if not settings.debug_enabled:
        return
    Path(settings.debug_frames_dir).mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = bbox
    vis = frame.copy()
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(vis, f'{plate} {conf:.2f}', (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(str(Path(settings.debug_frames_dir) / f'frame_{frame_id}_{plate}.jpg'), vis)


def run_worker() -> None:
    init_db()
    r = redis.from_url(settings.redis_url, decode_responses=True)
    detector = PlateDetector()
    track_cache: dict[str, int] = {}

    logger.info('Worker started')
    while True:
        item = r.brpop(settings.frame_queue_key, timeout=2)
        if not item:
            continue

        _, payload = item
        started = time.perf_counter()

        frame_id, frame, ts = _decode_frame(payload)
        detections = detector.detect(frame)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            roi = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            prep = preprocess_roi(roi)
            plate, ocr_conf = read_plate_text(prep)
            if not plate:
                continue

            conf = float(min(1.0, max(0.0, (det.confidence * 0.6 + ocr_conf * 0.4))))
            direction = _get_direction(plate, int((x1 + x2) / 2), track_cache)

            event = {
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'source_ts': ts,
                'frame_id': frame_id,
                'plate': plate,
                'direction': direction,
                'confidence': round(conf, 3),
                'bbox': [x1, y1, x2, y2],
                'latency_ms': int((time.perf_counter() - started) * 1000),
            }

            insert_event(plate, direction, conf, frame_id, det.bbox)
            r.publish(settings.events_channel, json.dumps(event))
            _save_debug(frame, det.bbox, plate, conf, frame_id)
            logger.info('Plate %s conf=%.2f latency=%dms', plate, conf, event['latency_ms'])


if __name__ == '__main__':
    run_worker()
