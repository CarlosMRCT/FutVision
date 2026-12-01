import json

import pytest

from futvision.io.records import (
    SCHEMA_VERSION,
    Detection,
    FrameRecord,
    read_records,
    write_records,
)


def test_ida_e_volta_preserva_dados(tmp_path):
    path = tmp_path / "d.jsonl"
    frames = [
        FrameRecord(0, [Detection("player", 0.912345, (1.234, 2.0, 30.0, 60.0))]),
        FrameRecord(1, []),
    ]
    write_records(path, {"device": "cpu"}, frames)

    header, back = read_records(path)
    assert header["schema_version"] == SCHEMA_VERSION
    assert header["device"] == "cpu"
    assert [f.frame for f in back] == [0, 1]
    det = back[0].detections[0]
    assert det.cls == "player"
    assert det.conf == pytest.approx(0.9123)
    assert det.bbox == (1.23, 2.0, 30.0, 60.0)
    assert back[1].detections == []


def test_uma_linha_por_frame_mais_cabecalho(tmp_path):
    path = tmp_path / "d.jsonl"
    write_records(path, {}, [FrameRecord(i) for i in range(3)])
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert json.loads(lines[0])["type"] == "header"


def test_versao_de_esquema_diferente_e_rejeitada(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"type":"header","schema_version":999}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        read_records(path)


def test_arquivo_sem_cabecalho_e_rejeitado(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text('{"type":"frame","frame":0,"detections":[]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="cabeçalho"):
        read_records(path)
