from __future__ import annotations

import base64
import json
import time
from datetime import datetime, timezone

import cv2
import redis

from app.config import settings


def open_capture(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.frame_height)
    return cap


def run_video_reader() -> None:
    r = redis.from_url(settings.redis_url, decode_responses=True)
    cap = open_capture(settings.video_source)

    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video source: {settings.video_source}')

    frame_id = 0
    frame_interval = 1.0 / max(settings.read_fps_limit, 1)

    while True:
        started = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            cap.release()
            cap = open_capture(settings.video_source)
            time.sleep(0.3)
            continue

        ok, encoded = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            continue

        payload = {
            'frame_id': frame_id,
            'ts': datetime.now(timezone.utc).isoformat(),
            'image_b64': base64.b64encode(encoded.tobytes()).decode('ascii'),
        }

        pipe = r.pipeline()
        pipe.lpush(settings.frame_queue_key, json.dumps(payload))
        pipe.ltrim(settings.frame_queue_key, 0, settings.queue_max_len - 1)
        pipe.execute()

        frame_id += 1

        elapsed = time.perf_counter() - started
        sleep_for = frame_interval - elapsed
        if sleep_for > 0:
            time.sleep(sleep_for)


if __name__ == '__main__':
    run_video_reader()
