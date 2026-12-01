"""Detector baseado no Ultralytics YOLO."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from futvision.detection.base import map_class_names
from futvision.detection.registry import ModelSpec
from futvision.io.records import Detection


class UltralyticsDetector:
    def __init__(
        self,
        spec: ModelSpec,
        weights_path: Path,
        device: str,
        conf: float = 0.25,
        imgsz: int = 1280,
    ) -> None:
        from ultralytics import YOLO, settings

        # Sem envio de estatísticas de uso para a Ultralytics.
        if settings.get("sync", False):
            settings.update({"sync": False})

        self.name = spec.name
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self._model = YOLO(str(weights_path))
        self.model_class_names = dict(self._model.names)
        self.class_ids = map_class_names(self.model_class_names, spec.class_map)
        if not self.class_ids:
            raise ValueError(
                f"Nenhuma classe de {spec.name} corresponde ao mapa {spec.class_map}. "
                f"Classes do modelo: {self.model_class_names}"
            )

    def detect(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        results = self._model.predict(
            list(frames),
            device=self.device,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=sorted(self.class_ids),
            # FP32 é o padrão do predict; não ativamos meia precisão, para manter o
            # mesmo resultado em CPU e CUDA (e a GTX 16xx tem histórico de problemas com FP16).
            verbose=False,
        )
        out: list[list[Detection]] = []
        for result in results:
            boxes = result.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            out.append(
                [
                    Detection(self.class_ids[c], float(p), tuple(map(float, b)))
                    for b, p, c in zip(xyxy, confs, clss)
                    if c in self.class_ids
                ]
            )
        return out
