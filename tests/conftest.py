from pathlib import Path

import cv2
import numpy as np
import pytest


def write_synthetic_video(path: Path, frames: int = 10, width: int = 160, height: int = 120) -> Path:
    """Vídeo com fundo verde e um quadrado branco que anda para a direita."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (40, 140, 40)
        x = 10 + i * 5
        frame[50:70, x : x + 10] = 255
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    return write_synthetic_video(tmp_path / "sintetico.mp4")
