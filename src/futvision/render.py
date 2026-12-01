"""Desenho das anotações nos frames."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from futvision.io.records import Detection

# Cores em BGR
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "player": (255, 255, 255),
    "goalkeeper": (0, 200, 255),
    "referee": (0, 0, 0),
    "ball": (0, 0, 255),
}


def draw_detections(frame: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        color = CLASS_COLORS.get(det.cls, (128, 128, 128))
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{det.cls} {det.conf:.2f}"
        cv2.putText(
            out, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA
        )
    return out
