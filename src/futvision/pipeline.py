"""Pipeline de análise de um clipe: frames -> detector -> JSONL + vídeo anotado."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any

from futvision import __version__
from futvision.detection.base import Detector
from futvision.detection.weights import sha256_file
from futvision.io.records import FrameRecord, RecordWriter
from futvision.io.video import VideoWriter, iter_frames, probe
from futvision.render import draw_detections

DETECTIONS_FILE = "detections.jsonl"
ANNOTATED_FILE = "anotado.mp4"


@dataclass(frozen=True)
class AnalysisResult:
    records_path: Path
    video_path: Path
    frames: int
    seconds: float

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds > 0 else 0.0


def analyze(
    video_path: str | Path,
    out_dir: str | Path,
    detector: Detector,
    *,
    device: str,
    model_meta: dict[str, Any],
    max_frames: int | None = None,
    batch_size: int = 8,
    progress: Callable[[int, int], None] | None = None,
) -> AnalysisResult:
    info = probe(video_path)
    out_dir = Path(out_dir)
    total = info.frame_count if max_frames is None else min(max_frames, info.frame_count)
    header = {
        "futvision_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": device,
        "video": {
            "name": info.path.name,
            "sha256": sha256_file(info.path),
            "fps": info.fps,
            "width": info.width,
            "height": info.height,
            "frame_count": info.frame_count,
        },
        "model": model_meta,
        "max_frames": max_frames,
    }

    records_path = out_dir / DETECTIONS_FILE
    annotated_path = out_dir / ANNOTATED_FILE
    frames_iter = iter_frames(info.path, max_frames)
    done = 0
    start = time.perf_counter()
    with RecordWriter(records_path, header) as records, VideoWriter(
        annotated_path, info.fps, info.width, info.height
    ) as video:
        while batch := list(islice(frames_iter, batch_size)):
            per_frame = detector.detect(batch)
            if len(per_frame) != len(batch):
                raise RuntimeError("O detector devolveu um número de resultados diferente do lote.")
            for frame, dets in zip(batch, per_frame):
                records.write_frame(FrameRecord(done, dets))
                video.write(draw_detections(frame, dets))
                done += 1
            if progress:
                progress(done, total)
    return AnalysisResult(records_path, annotated_path, done, time.perf_counter() - start)
