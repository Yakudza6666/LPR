from __future__ import annotations

import psycopg2
from psycopg2.extras import RealDictCursor

from app.config import settings


SCHEMA_SQL = '''
CREATE TABLE IF NOT EXISTS plate_events (
    id BIGSERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    plate VARCHAR(16) NOT NULL,
    direction VARCHAR(16) NOT NULL,
    confidence REAL NOT NULL,
    frame_id BIGINT,
    bbox_x1 INT,
    bbox_y1 INT,
    bbox_x2 INT,
    bbox_y2 INT
);
CREATE INDEX IF NOT EXISTS idx_plate_events_ts ON plate_events (ts DESC);
CREATE INDEX IF NOT EXISTS idx_plate_events_plate ON plate_events (plate);
'''


def get_conn():
    return psycopg2.connect(settings.postgres_dsn)


def init_db() -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)


def insert_event(
    plate: str,
    direction: str,
    confidence: float,
    frame_id: int,
    bbox: tuple[int, int, int, int],
) -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                '''
                INSERT INTO plate_events
                (plate, direction, confidence, frame_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ''',
                (plate, direction, confidence, frame_id, bbox[0], bbox[1], bbox[2], bbox[3]),
            )


def fetch_history(limit: int = 100, offset: int = 0):
    with get_conn() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                '''
                SELECT id, ts, plate, direction, confidence, frame_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2
                FROM plate_events
                ORDER BY ts DESC
                LIMIT %s OFFSET %s
                ''',
                (limit, offset),
            )
            return cur.fetchall()
