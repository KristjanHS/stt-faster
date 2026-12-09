"""Model loading with device selection and fallback logic.

This module handles the actual loading of Whisper models with automatic
GPU->CPU fallback and environment-based device configuration.
"""

import logging
import os
import time
from typing import Literal, cast
from collections.abc import Callable

from faster_whisper import WhisperModel

from backend.exceptions import GpuRequiredError, ModelLoadError, gpu_required
from backend.model_config import ComputeType, DeviceType, ModelConfig

LOGGER = logging.getLogger(__name__)


def _default_model_factory(model_path: str, device: DeviceType, compute_type: ComputeType) -> WhisperModel:
    return WhisperModel(model_path, device=device, compute_type=compute_type)


_ALLOWED_COMPUTE_TYPES = {"int8", "float16", "int8_float16", "float32"}

_FALLBACK_BANNER_WIDTH = 78


def _log_gpu_fallback_banner(
    model_path: str,
    device: DeviceType,
    compute_type: ComputeType,
    error: BaseException,
) -> None:
    """Emit a multi-line, highly visible banner when GPU load fails and we fall back to CPU.

    The banner is intentionally noisy: a single one-line warning is too easy to miss in
    INFO-level transcription logs, and users frequently don't realize an hour-long run
    was on CPU until they wonder why it was slow.
    """
    bar = "!" * _FALLBACK_BANNER_WIDTH
    lines = [
        "",
        bar,
        "!!  GPU UNAVAILABLE — FALLING BACK TO CPU",
        "!!",
        f"!!  GPU initialization failed for {model_path}",
        f"!!  Requested: device={device} compute={compute_type}",
        f"!!  Error: {error}",
        "!!",
        "!!  Continuing on CPU (compute=int8). Transcription will be SIGNIFICANTLY SLOWER.",
        "!!  Set STT_DEVICE=cpu to silence this banner, or fix the GPU/cuDNN setup to re-enable GPU.",
        bar,
        "",
    ]
    LOGGER.warning("\n".join(lines))


TorchBuild = Literal["absent", "cpu", "cuda"]


def _detect_torch_build() -> TorchBuild:
    try:
        import torch
    except ImportError:
        return "absent"
    return "cuda" if torch.version.cuda else "cpu"


class DeviceSelector:
    """Selects the appropriate device (CPU/GPU) for model loading.

    Device selection priority:
    1. STT_DEVICE environment variable (accepts device[/compute_type], e.g., cuda/float16)
    2. CPU when the venv holds the CPU torch variant: its first CUDA encode can
       ``abort()`` natively (no cuBLAS for system cuDNN), which (4) cannot catch
    3. Preferred device from configuration
    4. Auto-fallback to CPU if GPU fails (handled by ModelLoader)
    """

    def __init__(self, torch_build: Callable[[], TorchBuild] = _detect_torch_build):
        self._torch_build = torch_build

    def select(self, config: ModelConfig) -> tuple[DeviceType, ComputeType]:
        """Select device and compute type based on environment and preferences.

        Args:
            config: Model configuration with preferred device and compute type

        Returns:
            Tuple of (device, compute_type) to use
        """
        raw_env = os.getenv("STT_DEVICE", "").strip()
        if raw_env:
            normalized = raw_env.lower()
            parts = normalized.split("/", 1)
            device = parts[0]
            compute_override_input = None if len(parts) == 1 else parts[1]
            compute_override: ComputeType | None = None
            if device in ("cpu", "cuda"):
                if compute_override_input and compute_override_input not in _ALLOWED_COMPUTE_TYPES:
                    LOGGER.warning(
                        "Ignoring unsupported compute type from STT_DEVICE (%s); falling back to defaults",
                        compute_override_input,
                    )
                elif compute_override_input:
                    compute_override = cast(ComputeType, compute_override_input)
                compute_type: ComputeType = "int8" if device == "cpu" else (compute_override or config.compute_type)
                if device == "cpu" and compute_override and compute_override != "int8":
                    LOGGER.warning(
                        "STT_DEVICE requested CPU compute (%s) which is forced to int8 for compatibility.",
                        compute_override,
                    )
                LOGGER.info("Using device from STT_DEVICE env: %s (compute=%s)", device, compute_type)
                return device, compute_type
            LOGGER.warning("Ignoring STT_DEVICE=%s because '%s' is not a supported device", raw_env, device)

        if config.device == "cuda" and self._torch_build() == "cpu":
            LOGGER.warning(
                "CPU torch variant installed -- using CPU instead of the preset's cuda "
                "(run `make use-gpu` for GPU, or set STT_DEVICE=cuda to force it)."
            )
            return "cpu", "int8"

        # Use preferred device and compute type from config
        return config.device, config.compute_type


class ModelLoader:
    """Loads Whisper models with automatic fallback handling.

    Handles GPU->CPU fallback, performance timing, and error recovery.
    """

    def __init__(
        self,
        device_selector: DeviceSelector | None = None,
        model_factory: Callable[[str, DeviceType, ComputeType], WhisperModel] | None = None,
        require_gpu: bool | None = None,
    ):
        """Initialize ModelLoader.

        Args:
            device_selector: Device selection strategy (defaults to DeviceSelector)
            model_factory: Factory used to construct WhisperModel (defaults to WhisperModel)
            require_gpu: Never use the CPU: a CPU device choice raises GpuRequiredError, a failed GPU load
                raises ModelLoadError (defaults to `STT_REQUIRE_GPU=1`)
        """
        self._device_selector = device_selector or DeviceSelector()
        self._model_factory: Callable[[str, DeviceType, ComputeType], WhisperModel] = (
            model_factory or _default_model_factory
        )
        self._require_gpu = gpu_required() if require_gpu is None else require_gpu

    def load(self, model_path: str, config: ModelConfig) -> WhisperModel:
        """Load a Whisper model with automatic GPU->CPU fallback.

        Args:
            model_path: Path to the model (local or cached)
            config: Model configuration with preferred device/compute type

        Returns:
            Loaded WhisperModel instance

        Raises:
            ModelLoadError: If model fails to load on both GPU and CPU
        """
        device, compute_type = self._device_selector.select(config)

        # If device is CPU, use it directly (no fallback needed)
        if device == "cpu":
            if self._require_gpu:
                raise GpuRequiredError(model_path, "device selection picked cpu")
            LOGGER.info("Loading model on CPU (compute=int8): %s", model_path)
            return self._load_on_device(model_path, "cpu", "int8")

        # Try GPU first, fall back to CPU if it fails
        try:
            LOGGER.info("Loading model on GPU (compute=%s): %s", compute_type, model_path)
            return self._load_on_device(model_path, device, compute_type)
        except Exception as error:
            if self._require_gpu:  # this file fails; a host with no usable GPU is caught by the LID pre-check
                raise ModelLoadError(f"GPU load failed for {model_path}; CPU fallback refused: {error}") from error
            _log_gpu_fallback_banner(model_path, device, compute_type, error)
            try:
                return self._load_on_device(model_path, "cpu", "int8")
            except Exception as cpu_error:
                raise ModelLoadError(
                    f"Failed to load model {model_path} on both GPU and CPU: {cpu_error}"
                ) from cpu_error

    def _load_on_device(
        self,
        model_path: str,
        device: DeviceType,
        compute_type: ComputeType,
    ) -> WhisperModel:
        """Load model on specific device with timing.

        Args:
            model_path: Path to the model
            device: Device to use (cpu/cuda)
            compute_type: Quantization/precision type

        Returns:
            Loaded WhisperModel instance
        """
        start_time = time.time()
        model = self._model_factory(model_path, device, compute_type)
        load_time = time.time() - start_time

        device_name = "GPU" if device == "cuda" else "CPU"
        LOGGER.info("⏱️  Model loaded on %s in %.2f seconds", device_name, load_time)

        return model
