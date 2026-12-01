"""Interface comum dos detectores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np

from futvision.io.records import CLASSES, Detection


class Detector(Protocol):
    name: str

    def detect(self, frames: Sequence[np.ndarray]) -> list[list[Detection]]:
        """Recebe frames BGR e devolve, para cada um, as detecções em classes canônicas."""
        ...


def map_class_names(
    model_names: Mapping[int, str], class_map: Mapping[str, str]
) -> dict[int, str]:
    """Traduz os ids de classe do modelo para as classes canônicas do FutVision.

    A comparação de nomes ignora maiúsculas. Classes do modelo fora de
    `class_map` (ex.: "car" no COCO) são descartadas.
    """
    lowered = {k.lower(): v for k, v in class_map.items()}
    result: dict[int, str] = {}
    for idx, name in model_names.items():
        target = lowered.get(name.lower())
        if target is None:
            continue
        if target not in CLASSES:
            raise ValueError(f"Classe canônica desconhecida: {target!r}")
        result[int(idx)] = target
    return result
