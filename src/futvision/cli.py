"""Interface de linha de comando: `futvision <comando>`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from futvision import __version__
from futvision.device import DeviceReport, format_report, inspect_device


def check_requirements(
    report: DeviceReport, require_cuda: bool, gpu_substring: str | None
) -> list[str]:
    """Retorna a lista de falhas para as exigências do `doctor` (vazia = ok)."""
    problems: list[str] = []
    if (require_cuda or gpu_substring) and report.device != "cuda":
        problems.append("CUDA exigido, mas o dispositivo escolhido é CPU.")
    if gpu_substring and report.device == "cuda":
        if gpu_substring.lower() not in (report.gpu_name or "").lower():
            problems.append(
                f"GPU esperada contendo '{gpu_substring}', encontrada '{report.gpu_name}'."
            )
    return problems


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = inspect_device()
    print(format_report(report))
    problems = check_requirements(report, args.exigir_cuda, args.gpu)
    for problem in problems:
        print(f"ERRO: {problem}", file=sys.stderr)
    return 1 if problems else 0


def _cmd_modelos(args: argparse.Namespace) -> int:
    from futvision.detection.registry import DEFAULT_MODEL, MODELS

    for spec in MODELS.values():
        default = " (padrão)" if spec.name == DEFAULT_MODEL else ""
        classes = ", ".join(sorted(set(spec.class_map.values())))
        print(f"{spec.name}{default}\n  classes: {classes}\n  licença: {spec.license}")
        if spec.notes:
            print(f"  {spec.notes}")
    return 0


def _cmd_baixar_pesos(args: argparse.Namespace) -> int:
    from futvision.detection.registry import get_spec
    from futvision.detection.weights import WeightsError, download

    spec = get_spec(args.modelo)
    print(f"Baixando pesos de {spec.name} de {spec.source} ...")
    try:
        path, digest = download(spec)
    except WeightsError as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1
    print(f"Pesos em {path}\nsha256: {digest}")
    if spec.sha256 is None:
        print("Aviso: este modelo ainda não tem sha256 fixado no registro.")
    return 0


def _cmd_analisar(args: argparse.Namespace) -> int:
    from pathlib import Path

    from futvision.detection.registry import get_spec
    from futvision.detection.ultralytics_backend import UltralyticsDetector
    from futvision.detection.weights import WeightsError, resolve, verify
    from futvision.device import select_device
    from futvision.pipeline import analyze

    clip = Path(args.clipe)
    if not clip.is_file():
        print(f"ERRO: clipe não encontrado: {clip}", file=sys.stderr)
        return 1
    spec = get_spec(args.modelo)
    try:
        weights_path = resolve(spec)
        weights_sha = verify(spec, weights_path)
    except WeightsError as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1

    device = select_device() if args.dispositivo == "auto" else args.dispositivo
    out_dir = Path(args.saida) if args.saida else Path("saidas") / clip.stem
    detector = UltralyticsDetector(spec, weights_path, device, conf=args.conf, imgsz=args.imgsz)
    model_meta = {
        "name": spec.name,
        "weights_file": spec.filename,
        "weights_sha256": weights_sha,
        "class_map": spec.class_map,
        "model_classes": {i: detector.model_class_names[i] for i in sorted(detector.class_ids)},
        "conf": args.conf,
        "imgsz": args.imgsz,
    }

    def progress(done: int, total: int) -> None:
        print(f"\r  frames {done}/{total}", end="", file=sys.stderr, flush=True)

    print(f"Analisando {clip.name} com {spec.name} em {device} ...")
    result = analyze(
        clip,
        out_dir,
        detector,
        device=device,
        model_meta=model_meta,
        max_frames=args.max_frames,
        progress=progress,
    )
    print(file=sys.stderr)
    print(f"{result.frames} frames em {result.seconds:.1f} s ({result.fps:.2f} fps)")
    print(f"Detecções: {result.records_path}\nVídeo:     {result.video_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="futvision", description=__doc__)
    parser.add_argument("--version", action="version", version=f"futvision {__version__}")
    sub = parser.add_subparsers(dest="comando", required=True)

    doctor = sub.add_parser("doctor", help="Diagnostica o ambiente (CUDA/CPU).")
    doctor.add_argument(
        "--exigir-cuda", action="store_true", help="Falha (código 1) se não houver CUDA validado."
    )
    doctor.add_argument(
        "--gpu",
        metavar="TEXTO",
        help='Exige CUDA e que o nome da GPU contenha TEXTO (ex.: --gpu "1660 SUPER").',
    )
    doctor.set_defaults(func=_cmd_doctor)

    from futvision.detection.registry import DEFAULT_MODEL, MODELS

    analisar = sub.add_parser("analisar", help="Detecta objetos num clipe e gera vídeo anotado.")
    analisar.add_argument("clipe", help="Caminho do vídeo.")
    analisar.add_argument("--modelo", default=DEFAULT_MODEL, choices=sorted(MODELS))
    analisar.add_argument("--saida", help="Pasta de saída (padrão: saidas/<nome do clipe>).")
    analisar.add_argument("--dispositivo", default="auto", choices=["auto", "cpu", "cuda"])
    analisar.add_argument("--conf", type=float, default=0.25, help="Confiança mínima.")
    analisar.add_argument("--imgsz", type=int, default=1280, help="Resolução de inferência.")
    analisar.add_argument(
        "--max-frames", type=int, help="Processa só os primeiros N frames (útil na CPU)."
    )
    analisar.set_defaults(func=_cmd_analisar)

    baixar = sub.add_parser("baixar-pesos", help="Baixa os pesos de um modelo para weights/.")
    baixar.add_argument("modelo", choices=sorted(MODELS))
    baixar.set_defaults(func=_cmd_baixar_pesos)

    modelos = sub.add_parser("modelos", help="Lista os modelos conhecidos.")
    modelos.set_defaults(func=_cmd_modelos)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
