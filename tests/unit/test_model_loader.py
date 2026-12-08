"""DeviceSelector: the CPU torch variant must never select cuda from a preset (SIGABRT at first encode)."""

from __future__ import annotations

import os
from typing import Any

import pytest

from backend.model_config import ModelConfig
from backend.exceptions import GpuRequiredError, ModelLoadError
from backend.model_loader import DeviceSelector, ModelLoader, TorchBuild

pytestmark = pytest.mark.skipif(bool(os.getenv("STT_DEVICE")), reason="STT_DEVICE overrides preset selection")


def _selector(build: TorchBuild) -> DeviceSelector:
    return DeviceSelector(torch_build=lambda: build)


def test_cpu_torch_variant_downgrades_cuda_preset_to_cpu() -> None:
    config = ModelConfig(model_id="m", device="cuda", compute_type="float16")

    assert _selector("cpu").select(config) == ("cpu", "int8")


@pytest.mark.parametrize("build", ["cuda", "absent"])
def test_cuda_or_lean_install_keeps_cuda_preset(build: TorchBuild) -> None:
    config = ModelConfig(model_id="m", device="cuda", compute_type="float16")

    assert _selector(build).select(config) == ("cuda", "float16")


def test_cpu_preset_is_untouched_by_cpu_torch_variant() -> None:
    config = ModelConfig(model_id="m", device="cpu", compute_type="int8")

    assert _selector("cpu").select(config) == ("cpu", "int8")


def _loader(build: TorchBuild, calls: list[str], *, require_gpu: bool, gpu_fails: bool = False) -> ModelLoader:
    def factory(_path: str, device: str, _compute: str) -> Any:
        calls.append(device)
        if device == "cuda" and gpu_fails:
            raise RuntimeError("CUDA failed with error no CUDA-capable device is detected")
        return object()

    return ModelLoader(device_selector=_selector(build), model_factory=factory, require_gpu=require_gpu)


CUDA_PRESET = ModelConfig(model_id="m", device="cuda", compute_type="float16")


def test_require_gpu_refuses_a_cpu_selection_without_loading() -> None:
    calls: list[str] = []
    with pytest.raises(GpuRequiredError, match="GPU REQUIRED: m would run on the CPU"):
        _loader("cpu", calls, require_gpu=True).load("m", CUDA_PRESET)
    assert calls == []


def test_require_gpu_fails_the_file_instead_of_the_cpu_fallback_after_a_gpu_failure() -> None:
    calls: list[str] = []
    with pytest.raises(ModelLoadError, match="CPU fallback refused: CUDA failed") as info:
        _loader("cuda", calls, require_gpu=True, gpu_fails=True).load("m", CUDA_PRESET)
    assert not isinstance(info.value, GpuRequiredError)  # per-file failure, not a pass stop
    assert calls == ["cuda"]


def test_without_require_gpu_a_gpu_failure_still_falls_back_to_cpu() -> None:
    calls: list[str] = []
    _loader("cuda", calls, require_gpu=False, gpu_fails=True).load("m", CUDA_PRESET)
    assert calls == ["cuda", "cpu"]
