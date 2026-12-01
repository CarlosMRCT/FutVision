from types import SimpleNamespace

import pytest

from futvision.device import format_report, inspect_device


def fake_torch(*, cuda_build, available, gpu_name="NVIDIA GeForce GTX 1660 SUPER"):
    cuda = SimpleNamespace(
        is_available=lambda: available,
        get_device_name=lambda idx: gpu_name,
        get_device_properties=lambda idx: SimpleNamespace(total_memory=6 * 1024**3),
    )
    return SimpleNamespace(
        __version__="2.15.0", version=SimpleNamespace(cuda=cuda_build), cuda=cuda
    )


def test_gpu_validada_escolhe_cuda():
    report = inspect_device(
        fake_torch(cuda_build="12.8", available=True),
        tensor_test=lambda t: True,
        nvidia_smi_present=True,
    )
    assert report.device == "cuda"
    assert report.gpu_name == "NVIDIA GeForce GTX 1660 SUPER"
    assert report.vram_gb == 6.0
    assert report.tensor_test is True


def test_tensor_de_teste_reprovado_cai_para_cpu():
    report = inspect_device(
        fake_torch(cuda_build="12.8", available=True),
        tensor_test=lambda t: False,
        nvidia_smi_present=True,
    )
    assert report.device == "cpu"
    assert report.tensor_test is False
    assert any("não passou" in n for n in report.notes)


def test_excecao_no_tensor_de_teste_cai_para_cpu():
    def boom(_torch):
        raise RuntimeError("no kernel image")

    report = inspect_device(
        fake_torch(cuda_build="12.8", available=True), tensor_test=boom, nvidia_smi_present=True
    )
    assert report.device == "cpu"
    assert any("no kernel image" in n for n in report.notes)


def test_build_so_cpu_com_driver_nvidia_avisa_para_reinstalar():
    report = inspect_device(
        fake_torch(cuda_build=None, available=False), nvidia_smi_present=True
    )
    assert report.device == "cpu"
    assert any("só-CPU" in n for n in report.notes)


def test_build_cuda_sem_gpu_utilizavel_avisa_driver():
    report = inspect_device(
        fake_torch(cuda_build="12.8", available=False), nvidia_smi_present=False
    )
    assert report.device == "cpu"
    assert any("driver" in n.lower() for n in report.notes)


def test_cpu_puro_sem_avisos():
    report = inspect_device(
        fake_torch(cuda_build=None, available=False), nvidia_smi_present=False
    )
    assert report.device == "cpu"
    assert report.notes == ()


def test_format_report_mostra_campos_principais():
    report = inspect_device(
        fake_torch(cuda_build="12.8", available=True),
        tensor_test=lambda t: True,
        nvidia_smi_present=True,
    )
    text = format_report(report)
    assert "cuda" in text and "1660 SUPER" in text and "ok" in text


def test_tensor_de_teste_real_na_cpu_do_proprio_torch():
    """Se o torch estiver instalado, o doctor real não pode quebrar."""
    pytest.importorskip("torch")
    report = inspect_device()
    assert report.device in {"cpu", "cuda"}
