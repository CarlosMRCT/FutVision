import pytest

from futvision import __version__
from futvision.cli import check_requirements, main
from futvision.device import DeviceReport


def report(device="cuda", gpu="NVIDIA GeForce GTX 1660 SUPER"):
    return DeviceReport(device, "2.15.0", "12.8", device == "cuda", gpu, 6.0, True, ())


def test_sem_exigencias_nao_ha_problemas():
    assert check_requirements(report("cpu", None), False, None) == []


def test_exigir_cuda_falha_em_cpu():
    assert check_requirements(report("cpu", None), True, None)


def test_gpu_esperada_confere_sem_diferenciar_maiusculas():
    assert check_requirements(report(), False, "1660 super") == []


def test_gpu_diferente_da_esperada_falha():
    assert check_requirements(report(gpu="NVIDIA GeForce RTX 3060"), False, "1660")


def test_gpu_exigida_em_cpu_falha():
    assert check_requirements(report("cpu", None), False, "1660")


def test_version_imprime_versao(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_doctor_roda_e_retorna_zero_sem_exigencias(capsys):
    assert main(["doctor"]) == 0
    assert "Dispositivo escolhido" in capsys.readouterr().out
