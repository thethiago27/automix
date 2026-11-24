"""Configuração compartilhada da suíte de testes."""

from __future__ import annotations

import pytest

# Módulos que testam a camada Apple MusicUnderstanding e controlam o backend por conta própria
_APPLE_TEST_MODULES = ("test_apple_music", "test_apple_planner", "test_apple_gui_cache", "test_apple_e2e")


@pytest.fixture(autouse=True)
def _deterministic_analysis_backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fora da suíte Apple, `analysis_backend="auto"` cai no caminho librosa em qualquer máquina.

    A análise da Apple varia entre execuções (medido em 2026-11-23: às vezes a grade inteira desloca
    68 µs, 3 amostras). É inaudível, mas vira decisões quase empatadas do planner, e os limiares dos
    testes gerais foram afinados no caminho librosa, que é determinístico. O caminho Apple tem testes
    próprios (`test_apple_*`), inclusive ponta a ponta com o binário real.
    """
    module = getattr(request.module, "__name__", "")
    if module.rsplit(".", 1)[-1] in _APPLE_TEST_MODULES:
        return
    import automix.analysis.features as features_mod

    monkeypatch.setattr(features_mod, "is_apple_music_available", lambda **kw: False)


@pytest.fixture(autouse=True)
def _no_neural_stems(monkeypatch: pytest.MonkeyPatch) -> None:
    """Os testes rodam como se o Demucs não estivesse instalado, tenha a máquina `demucs-mlx` ou não.

    Com ele instalado, o separador baixa pesos e leva segundos por trecho, e o planner muda de decisão
    (`stems_available`, mashup). Os limiares da suíte foram afinados com o separador DSP. Quem precisa do
    caminho neural troca `_demucs_available` e `separate_stems` no próprio teste (ex.: `test_mashup.py`).
    """
    import importlib.util as importlib_util

    real_find_spec = importlib_util.find_spec

    def find_spec(name: str, package: str | None = None):  # type: ignore[no-untyped-def]
        if name in ("demucs_mlx", "demucs"):
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib_util, "find_spec", find_spec)
