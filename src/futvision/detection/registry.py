"""Modelos conhecidos e de onde vêm os pesos.

Os pesos são arquivos pickle do PyTorch: carregá-los executa código. Por isso
só são baixados pelo comando explícito `futvision baixar-pesos` e, quando há
um sha256 fixado aqui, o arquivo é conferido antes de ser usado.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str  # nome do arquivo dentro da pasta de pesos
    source: str  # "ultralytics:<asset>" ou URL https
    class_map: dict[str, str]  # nome da classe no modelo -> classe canônica
    license: str
    sha256: str | None = None  # None = ainda não fixado
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


MODELS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        ModelSpec(
            name="coco-yolo26n",
            filename="yolo26n.pt",
            source="ultralytics:yolo26n.pt",
            class_map={"person": "player", "sports ball": "ball"},
            license="AGPL-3.0 (Ultralytics)",
            sha256="9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
            notes="Plano B: COCO genérico. Não separa goleiro/árbitro (virá da cor).",
        ),
        ModelSpec(
            name="uisikdag-yolov8",
            filename="uisikdag-yolov8-football.pt",
            source="https://huggingface.co/uisikdag/yolo-v8-football-players-detection/resolve/main/best.pt",
            class_map={
                "player": "player",
                "goalkeeper": "goalkeeper",
                "referee": "referee",
                "ball": "ball",
            },
            license="não declarada no model card (pesos YOLOv8, AGPL-3.0)",
            sha256="844e9ad1ebafbd0c07f066e45aa87d9b87595dd9092dfee9cac3b10a6a5fa730",
            notes="Comunidade, 4 classes, 2023.",
        ),
        ModelSpec(
            name="soccana-yolo11n",
            filename="soccana-yolo11n.pt",
            source="https://huggingface.co/Adit-jain/soccana/resolve/main/Model/weights/best.pt",
            class_map={"player": "player", "ball": "ball", "referee": "referee"},
            license="não declarada no model card (pesos YOLO11, AGPL-3.0)",
            sha256="dd5f0bec29931dfe22f6dc691dde75d5cf3d3b48ec4cfe5ac2d115538cfd1123",
            notes="Comunidade, 3 classes (goleiro conta como jogador).",
        ),
    )
}

DEFAULT_MODEL = "coco-yolo26n"


def get_spec(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        known = ", ".join(sorted(MODELS))
        raise KeyError(f"Modelo desconhecido: {name!r}. Conhecidos: {known}") from None
