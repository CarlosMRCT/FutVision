"""Esquema dos dados de análise em JSON Lines.

Linha 1: cabeçalho  {"type": "header", "schema_version": 1, ...metadados}
Demais:  um frame   {"type": "frame", "frame": 0, "detections": [...]}

Cada detecção: {"cls": "player"|"goalkeeper"|"referee"|"ball", "conf": 0.91,
"bbox": [x1, y1, x2, y2]} em pixels do vídeo original. Valores arredondados
para que diffs entre execuções fiquem legíveis.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

SCHEMA_VERSION = 1
CLASSES = ("player", "goalkeeper", "referee", "ball")


@dataclass(frozen=True)
class Detection:
    cls: str
    conf: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2

    def to_dict(self) -> dict[str, Any]:
        return {
            "cls": self.cls,
            "conf": round(float(self.conf), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Detection:
        x1, y1, x2, y2 = data["bbox"]
        return cls(data["cls"], float(data["conf"]), (x1, y1, x2, y2))


@dataclass
class FrameRecord:
    frame: int
    detections: list[Detection] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "frame",
            "frame": self.frame,
            "detections": [d.to_dict() for d in self.detections],
        }


class RecordWriter:
    """Escreve o cabeçalho e depois os frames, um por linha."""

    def __init__(self, path: str | Path, header: dict[str, Any]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO = self.path.open("w", encoding="utf-8", newline="\n")
        self._write({"type": "header", "schema_version": SCHEMA_VERSION, **header})

    def _write(self, obj: dict[str, Any]) -> None:
        self._fh.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")

    def write_frame(self, record: FrameRecord) -> None:
        self._write(record.to_dict())

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> RecordWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def write_records(
    path: str | Path, header: dict[str, Any], frames: Iterable[FrameRecord]
) -> None:
    with RecordWriter(path, header) as writer:
        for record in frames:
            writer.write_frame(record)


def read_records(path: str | Path) -> tuple[dict[str, Any], list[FrameRecord]]:
    with Path(path).open(encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    if not lines or lines[0].get("type") != "header":
        raise ValueError(f"{path}: falta o cabeçalho na primeira linha.")
    header = lines[0]
    version = header.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"{path}: schema_version {version} não suportada (esperada {SCHEMA_VERSION})."
        )
    frames = [
        FrameRecord(obj["frame"], [Detection.from_dict(d) for d in obj["detections"]])
        for obj in lines[1:]
        if obj.get("type") == "frame"
    ]
    return header, frames
