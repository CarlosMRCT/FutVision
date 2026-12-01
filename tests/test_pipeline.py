from futvision.io.records import Detection, read_records
from futvision.io.video import iter_frames, probe
from futvision.pipeline import analyze


class FakeDetector:
    """Detecta sempre uma "bola" no centro e conta quantos frames recebeu."""

    name = "fake"

    def __init__(self):
        self.seen = 0

    def detect(self, frames):
        self.seen += len(frames)
        return [[Detection("ball", 0.5, (70.0, 50.0, 90.0, 70.0))] for _ in frames]


def test_probe_e_leitura_do_video_sintetico(synthetic_video):
    info = probe(synthetic_video)
    assert (info.width, info.height) == (160, 120)
    assert info.frame_count == 10
    assert sum(1 for _ in iter_frames(synthetic_video)) == 10
    assert sum(1 for _ in iter_frames(synthetic_video, max_frames=3)) == 3


def test_analyze_gera_jsonl_e_video_anotado(synthetic_video, tmp_path):
    detector = FakeDetector()
    out = tmp_path / "saida"
    result = analyze(
        synthetic_video,
        out,
        detector,
        device="cpu",
        model_meta={"name": "fake"},
        batch_size=4,  # 10 frames => lotes 4, 4, 2
    )
    assert result.frames == 10 and detector.seen == 10

    header, frames = read_records(result.records_path)
    assert header["device"] == "cpu"
    assert header["model"] == {"name": "fake"}
    assert header["video"]["name"] == "sintetico.mp4"
    assert len(header["video"]["sha256"]) == 64
    assert [f.frame for f in frames] == list(range(10))
    assert all(f.detections[0].cls == "ball" for f in frames)

    annotated = probe(result.video_path)
    assert annotated.frame_count == 10
    assert (annotated.width, annotated.height) == (160, 120)


def test_analyze_respeita_max_frames(synthetic_video, tmp_path):
    result = analyze(
        synthetic_video,
        tmp_path / "saida",
        FakeDetector(),
        device="cpu",
        model_meta={},
        max_frames=4,
    )
    _, frames = read_records(result.records_path)
    assert result.frames == 4 and len(frames) == 4
