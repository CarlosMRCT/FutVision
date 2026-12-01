"""Localização, download explícito e conferência de hash dos pesos."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

from futvision.detection.registry import ModelSpec


class WeightsError(RuntimeError):
    pass


def weights_dir() -> Path:
    """Pasta dos pesos: $FUTVISION_WEIGHTS ou ./weights."""
    return Path(os.environ.get("FUTVISION_WEIGHTS", "weights"))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify(spec: ModelSpec, path: Path) -> str:
    """Confere o sha256 (se fixado) e devolve o hash do arquivo."""
    actual = sha256_file(path)
    if spec.sha256 is not None and actual != spec.sha256:
        raise WeightsError(
            f"Hash dos pesos de {spec.name} não confere.\n"
            f"  esperado: {spec.sha256}\n  obtido:   {actual}\n"
            f"Apague {path} e baixe de novo."
        )
    return actual


def resolve(spec: ModelSpec, directory: Path | None = None) -> Path:
    """Caminho dos pesos já baixados; erro com instruções se faltarem."""
    path = (directory or weights_dir()) / spec.filename
    if not path.is_file():
        raise WeightsError(
            f"Pesos de {spec.name} não encontrados em {path}.\n"
            f"Baixe com: futvision baixar-pesos {spec.name}"
        )
    return path


def download(spec: ModelSpec, directory: Path | None = None) -> tuple[Path, str]:
    """Baixa os pesos para a pasta de pesos e devolve (caminho, sha256)."""
    directory = directory or weights_dir()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / spec.filename
    if target.is_file():
        return target, verify(spec, target)

    partial = target.with_suffix(target.suffix + ".part")
    if spec.source.startswith("ultralytics:"):
        from ultralytics.utils.downloads import attempt_download_asset

        asset = spec.source.split(":", 1)[1]
        fetched = Path(attempt_download_asset(str(directory / asset)))
        if fetched.resolve() != target.resolve():
            fetched.replace(target)
    elif spec.source.startswith("https://"):
        with urllib.request.urlopen(spec.source, timeout=60) as resp, partial.open("wb") as fh:
            while block := resp.read(1 << 20):
                fh.write(block)
        partial.replace(target)
    else:
        raise WeightsError(f"Origem de pesos não suportada: {spec.source}")

    try:
        return target, verify(spec, target)
    except WeightsError:
        target.unlink(missing_ok=True)
        raise
