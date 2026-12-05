"""YOLO wrapper for object detection on one frame (troops, towers, UI elements).

No detection model ships with this repo. YOLO_WEIGHTS_PATH starts with a generic COCO model so the pipeline
runs; real troop/tower detection needs the downloaded detector weights (see the installer).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from . import config


@dataclass
class Detection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2


class Detector:
    def __init__(self, weights_path: str = config.YOLO_WEIGHTS_PATH):
        self.model = YOLO(weights_path)

    def detect(self, frame: np.ndarray, conf_threshold: float = 0.4) -> list[Detection]:
        results = self.model.predict(frame, conf=conf_threshold, verbose=False)
        detections: list[Detection] = []
        for result in results:
            names = result.names
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                label = names[int(box.cls[0])]
                confidence = float(box.conf[0])
                detections.append(Detection(label, confidence, x1, y1, x2, y2))
        return detections
