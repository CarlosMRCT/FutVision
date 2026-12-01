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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
