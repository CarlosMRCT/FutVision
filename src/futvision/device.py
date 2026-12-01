"""Detecção do dispositivo de execução (CUDA ou CPU).

Regra: só se usa "cuda" quando a build do torch reconhece a GPU E um tensor de
teste calculado na GPU bate com o mesmo cálculo na CPU. Caso contrário, "cpu".
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True)
class DeviceReport:
    device: str  # "cuda" ou "cpu"
    torch_version: str | None
    cuda_build: str | None  # versão de CUDA da build do torch; None = build só-CPU
    cuda_available: bool
    gpu_name: str | None
    vram_gb: float | None
    tensor_test: bool | None  # None = não executado
    notes: tuple[str, ...] = ()


def run_gpu_tensor_test(torch: ModuleType) -> bool:
    """Multiplica duas matrizes na GPU e compara com a CPU."""
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(64, 64, generator=generator)
    b = torch.randn(64, 64, generator=generator)
    expected = a @ b
    got = (a.to("cuda") @ b.to("cuda")).cpu()
    return bool(torch.allclose(expected, got, atol=1e-3, rtol=1e-3))


def inspect_device(
    torch_module: ModuleType | None = None,
    tensor_test: Callable[[ModuleType], bool] = run_gpu_tensor_test,
    nvidia_smi_present: bool | None = None,
) -> DeviceReport:
    """Inspeciona torch/CUDA. Os parâmetros existem para permitir testes sem GPU."""
    notes: list[str] = []
    if nvidia_smi_present is None:
        nvidia_smi_present = shutil.which("nvidia-smi") is not None

    torch = torch_module
    if torch is None:
        try:
            import torch  # type: ignore[no-redef]
        except ImportError:
            notes.append("torch não está instalado (veja o README, seção Instalação).")
            return DeviceReport("cpu", None, None, False, None, None, None, tuple(notes))

    cuda_build = getattr(torch.version, "cuda", None)
    available = bool(torch.cuda.is_available())

    if not available:
        if cuda_build is None and nvidia_smi_present:
            notes.append(
                "Há driver NVIDIA, mas esta build do torch é só-CPU. "
                "Reinstale o torch com a build CUDA (pytorch.org/get-started/locally)."
            )
        elif cuda_build is not None:
            notes.append(
                f"Build CUDA {cuda_build} instalada, mas nenhuma GPU utilizável. "
                "Verifique o driver NVIDIA."
            )
        return DeviceReport(
            "cpu", torch.__version__, cuda_build, False, None, None, None, tuple(notes)
        )

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
    try:
        ok = bool(tensor_test(torch))
    except Exception as exc:  # noqa: BLE001 - qualquer falha na GPU deve cair para CPU
        ok = False
        notes.append(f"Tensor de teste falhou na GPU: {exc}")
    if not ok:
        notes.append("Tensor de teste na GPU não passou; usando CPU.")
    return DeviceReport(
        "cuda" if ok else "cpu",
        torch.__version__,
        cuda_build,
        True,
        gpu_name,
        vram_gb,
        ok,
        tuple(notes),
    )


def select_device() -> str:
    """Dispositivo a usar nas análises: "cuda" se validado, senão "cpu"."""
    return inspect_device().device


def format_report(report: DeviceReport) -> str:
    def val(x: object) -> str:
        return "-" if x is None else str(x)

    lines = [
        f"Dispositivo escolhido : {report.device}",
        f"torch                 : {val(report.torch_version)}",
        f"Build CUDA do torch   : {val(report.cuda_build)}",
        f"CUDA disponível       : {'sim' if report.cuda_available else 'não'}",
        f"GPU                   : {val(report.gpu_name)}",
        f"VRAM (GB)             : {val(report.vram_gb)}",
    ]
    if report.tensor_test is None:
        lines.append("Tensor de teste (GPU) : não executado")
    else:
        lines.append(f"Tensor de teste (GPU) : {'ok' if report.tensor_test else 'FALHOU'}")
    lines.extend(f"Aviso: {n}" for n in report.notes)
    return "\n".join(lines)
