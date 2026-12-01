import hashlib

import numpy as np
import pytest

from futvision.detection.base import map_class_names
from futvision.detection.registry import DEFAULT_MODEL, MODELS, ModelSpec, get_spec
from futvision.detection.weights import WeightsError, resolve, verify
from futvision.io.records import CLASSES, Detection
from futvision.render import draw_detections


def test_mapa_de_classes_coco_descarta_o_resto():
    coco = {0: "person", 2: "car", 32: "sports ball"}
    assert map_class_names(coco, {"person": "player", "sports ball": "ball"}) == {
        0: "player",
        32: "ball",
    }


def test_mapa_de_classes_ignora_maiusculas():
    assert map_class_names({1: "Goalkeeper"}, {"goalkeeper": "goalkeeper"}) == {1: "goalkeeper"}


def test_mapa_para_classe_canonica_invalida_falha():
    with pytest.raises(ValueError):
        map_class_names({0: "person"}, {"person": "torcedor"})


def test_registro_so_usa_classes_canonicas():
    assert DEFAULT_MODEL in MODELS
    for spec in MODELS.values():
        assert set(spec.class_map.values()) <= set(CLASSES)


def test_modelo_desconhecido_lista_os_conhecidos():
    with pytest.raises(KeyError, match="coco-yolo26n"):
        get_spec("nao-existe")


def _spec(sha=None):
    return ModelSpec("teste", "pesos.pt", "https://exemplo.invalid/p.pt", {}, "-", sha256=sha)


def test_pesos_ausentes_explicam_como_baixar(tmp_path):
    with pytest.raises(WeightsError, match="baixar-pesos teste"):
        resolve(_spec(), tmp_path)


def test_hash_errado_e_rejeitado(tmp_path):
    path = tmp_path / "pesos.pt"
    path.write_bytes(b"abc")
    with pytest.raises(WeightsError, match="não confere"):
        verify(_spec(sha="0" * 64), path)


def test_hash_certo_e_aceito(tmp_path):
    path = tmp_path / "pesos.pt"
    path.write_bytes(b"abc")
    expected = hashlib.sha256(b"abc").hexdigest()
    assert verify(_spec(sha=expected), path) == expected
    assert resolve(_spec(), tmp_path) == path


def test_render_desenha_dentro_da_caixa_sem_alterar_original():
    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    out = draw_detections(frame, [Detection("ball", 0.9, (10, 10, 30, 30))])
    assert frame.sum() == 0
    assert out[10, 20].tolist() == [0, 0, 255]  # borda superior em vermelho (BGR)
