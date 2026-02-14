from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from app.config import settings


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float


class PlateDetector:
    def __init__(self) -> None:
        self.model = None
        model_path = Path(settings.plate_model_path)
        if model_path.exists():
            self.model = YOLO(str(model_path))

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.model is not None:
            return self._detect_yolo(frame)
        return self._detect_fallback(frame)

    def _detect_yolo(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=frame,
            conf=settings.detector_conf_threshold,
            verbose=False,
            device='cpu',
        )
        detections: list[Detection] = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0].item())
                detections.append(Detection((x1, y1, x2, y2), conf))
        return detections

    def _detect_fallback(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(filtered, 30, 160)
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:20]:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)
            if len(approx) != 4:
                continue
            x, y, w, h = cv2.boundingRect(approx)
            aspect = w / max(h, 1)
            if 2.0 <= aspect <= 6.5 and w > 60 and h > 20:
                detections.append(Detection((x, y, x + w, y + h), 0.25))
        return detections[:3]
