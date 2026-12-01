"""Detectores de objetos e registro de modelos."""

from futvision.detection.base import Detector, map_class_names
from futvision.detection.registry import MODELS, ModelSpec, get_spec

__all__ = ["MODELS", "Detector", "ModelSpec", "get_spec", "map_class_names"]
