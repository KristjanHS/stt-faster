"""Composable preprocessing step system for variants."""

from __future__ import annotations

import logging
import re
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from collections.abc import Callable

from rich import get_console

from backend.preprocess.config import PreprocessConfig
from backend.preprocess.errors import StepExecutionError
from backend.preprocess.io import inspect_audio
from backend.preprocess.metrics import PreprocessMetrics, StepMetrics
from backend.preprocess.orchestrator import PreprocessResult
from backend.variants.steps import StepRegistry

LOGGER = logging.getLogger(__name__)
console = get_console()  # shared with the progress bar's Live; a separate Console bypasses it


def _execute_step_with_registry(
    step: Any,  # PreprocessStep - avoiding circular import
    current_path: Path,
    temp_dir: TemporaryDirectory[str],
    merged_config: PreprocessConfig,
    step_index: int,
    *,
    copy_intermediate: bool = False,
    variant_number: int | None = None,
    variant_description: str | None = None,
    base_name: str | None = None,
    datetime_suffix: str | None = None,
    output_dir: Path | None = None,
    original_filename: str = "",
) -> tuple[Path, StepMetrics]:
    """Execute a preprocessing step using the registry system.

    Returns:
        Tuple of (output_path, step_metrics)
    """
    # Determine output path for this step
    output_path = Path(temp_dir.name) / f"{step.step_type}_{step_index}.wav"

    # Log step execution with parameters
    LOGGER.info("Running: %s (%s)", step.name, step.step_type)
    if step.config:
        # Typed config - show dataclass fields
        config_dict = step.config.__dict__
        params_str = ", ".join(f"{k}={v}" for k, v in config_dict.items() if not k.startswith("_"))
        LOGGER.info("  Config params: %s", params_str)
    LOGGER.info(
        "  Global params: sample_rate=%d, channels=%d",
        merged_config.target_sample_rate,
        merged_config.target_channels or 1,
    )

    # Create step instance and execute
    step_instance = StepRegistry.create_step(step.step_type, step.config)
    metrics = step_instance.execute(
        input_path=current_path,
        output_path=output_path,
        global_config=merged_config,
        step_index=step_index,
    )

    # Handle intermediate file copying if requested
    if copy_intermediate:
        stage_name = f"{step_index:02d}_{step.step_type}"
        _copy_intermediate_file(
            output_path,
            stage_name,
            variant_number,
            variant_description,
            base_name,
            datetime_suffix,
            output_dir,
            original_filename,
            merged_config.output_dir,
        )

    return output_path, metrics


def _import_ffmpeg() -> Any:
    """Lazily import ``ffmpeg-python`` (default loader for the steps' ``ffmpeg_loader`` seam)."""
    import ffmpeg  # type: ignore[import-untyped]

    return ffmpeg


def _run_single_filter(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    filter_chain: list[tuple[str, dict[str, Any]]],
    step_name: str,
    metric_name: str,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Execute a single ffmpeg filter chain and return StepMetrics.

    Shared body for wrappers whose only ffmpeg work is `input -> filter(s) -> output -> run`
    with no parsed-stderr feedback loop or second pass. Each entry in ``filter_chain`` is
    ``(filter_name, filter_kwargs)`` and is applied in order. Output is always
    ``pcm_s16le`` at the requested sample rate and channel count.

    Errors are wrapped in :class:`StepExecutionError` tagged with ``step_name``; the
    returned ``StepMetrics.name`` is ``metric_name`` and ``backend`` is ``"ffmpeg"``.
    """
    ffmpeg = ffmpeg_loader()

    start = time.time()
    try:
        stream = ffmpeg.input(str(input_path))  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
        for filter_name, filter_kwargs in filter_chain:
            stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
                stream,  # type: ignore[reportUnknownArgumentType]
                filter_name,
                **filter_kwargs,  # type: ignore[reportUnknownArgumentType]
            )
        stream = ffmpeg.output(  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            str(output_path),
            ac=target_channels,
            ar=target_sample_rate,
            acodec="pcm_s16le",
        )
        ffmpeg.run(stream, overwrite_output=True, quiet=True, capture_stdout=True, capture_stderr=True)  # type: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    except ffmpeg.Error as exc:  # type: ignore[misc]
        stderr = exc.stderr.decode() if exc.stderr else "unknown error"  # type: ignore[union-attr]
        raise StepExecutionError(step_name, f"ffmpeg failed: {stderr}") from exc
    except Exception as exc:
        raise StepExecutionError(step_name, f"ffmpeg error: {exc}") from exc

    duration = time.time() - start
    return StepMetrics(name=metric_name, backend="ffmpeg", duration=duration)


def loudnorm_only(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    loudnorm_preset: str = "default",
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Lightweight ffmpeg step that only does resampling and loudness normalization (no highpass, no RNNoise)."""
    # NOTE: ``target_channels`` is intentionally ignored — this step forces mono (ac=1)
    # for Whisper/faster-whisper regardless of caller-provided channel count.
    del target_channels  # kept in signature for caller-API symmetry with other wrappers
    loudnorm_params = resolve_loudnorm_params(loudnorm_preset)
    return _run_single_filter(
        input_path=input_path,
        output_path=output_path,
        target_sample_rate=target_sample_rate,
        target_channels=1,  # Force mono for Whisper/faster-whisper
        filter_chain=[("loudnorm", dict(loudnorm_params))],
        step_name="loudnorm_only",
        metric_name=f"loudnorm_only_{loudnorm_preset}",
        ffmpeg_loader=ffmpeg_loader,
    )


def volume_with_limiter(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    volume_db: float,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply volume adjustment with limiter."""
    ffmpeg = ffmpeg_loader()

    start = time.time()
    try:
        stream = ffmpeg.input(str(input_path))  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
        # Apply volume adjustment
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "volume",
            volume=f"{volume_db}dB",
        )
        # Apply limiter to prevent clipping
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "alimiter",
        )
        stream = ffmpeg.output(  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            str(output_path),
            ac=target_channels,
            ar=target_sample_rate,
            acodec="pcm_s16le",
        )
        ffmpeg.run(stream, overwrite_output=True, quiet=True, capture_stdout=True, capture_stderr=True)  # type: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    except ffmpeg.Error as exc:  # type: ignore[misc]
        stderr = exc.stderr.decode() if exc.stderr else "unknown error"  # type: ignore[union-attr]
        raise StepExecutionError("volume_with_limiter", f"ffmpeg failed: {stderr}") from exc
    except Exception as exc:
        raise StepExecutionError("volume_with_limiter", f"ffmpeg error: {exc}") from exc

    duration = time.time() - start
    return StepMetrics(name=f"volume_with_limiter_{volume_db}dB", backend="ffmpeg", duration=duration)


def peak_normalize_2pass(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    target_db: float,
    max_gain_db: float,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply two-pass peak normalization."""

    ffmpeg = ffmpeg_loader()

    start = time.time()
    try:
        # Pass 1: volumedetect
        stream = ffmpeg.input(str(input_path))  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
        stream = ffmpeg.output(  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "null",
            af="volumedetect",
            f="null",
        )
        _, stderr = ffmpeg.run(  # type: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            stream,  # type: ignore[reportUnknownArgumentType]
            overwrite_output=True,
            quiet=True,
            capture_stdout=True,
            capture_stderr=True,
        )

        # Parse max_volume from stderr
        stderr_str = stderr.decode("utf-8") if isinstance(stderr, bytes) else stderr  # type: ignore[reportUnnecessaryIsInstance]
        match = re.search(r"max_volume:\s*([-\d.]+)\s*dB", stderr_str)
        if not match:
            raise StepExecutionError("peak_normalize_2pass", "Could not find max_volume in volumedetect output")

        max_volume_db = float(match.group(1))

        # Compute gain: clamp((-target_db - max_volume_db), 0.0, max_gain_db)
        gain_db = max(0.0, min(-target_db - max_volume_db, max_gain_db))

        LOGGER.info(
            "Peak normalize: max_volume=%.2f dBFS, target=%.2f dBFS, applying gain=%.2f dB",
            max_volume_db,
            target_db,
            gain_db,
        )

        # Pass 2: Apply gain + limiter
        if gain_db > 0.0:
            filter_graph = f"volume={gain_db}dB,alimiter=limit=0.98"
        else:
            # No gain needed, just apply limiter
            filter_graph = "alimiter=limit=0.98"

        stream = ffmpeg.input(str(input_path))  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
        stream = ffmpeg.output(  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            str(output_path),
            ac=target_channels,
            af=filter_graph,
            ar=target_sample_rate,
            acodec="pcm_s16le",
        )
        ffmpeg.run(stream, overwrite_output=True, quiet=True, capture_stderr=True)  # type: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    except ffmpeg.Error as exc:  # type: ignore[misc]
        stderr = exc.stderr.decode() if exc.stderr else "unknown error"  # type: ignore[union-attr]
        raise StepExecutionError("peak_normalize_2pass", f"ffmpeg failed: {stderr}") from exc
    except Exception as exc:
        raise StepExecutionError("peak_normalize_2pass", f"ffmpeg error: {exc}") from exc

    duration = time.time() - start
    return StepMetrics(name=f"peak_normalize_2pass_{target_db}dB_{max_gain_db}dB", backend="ffmpeg", duration=duration)


def loudnorm_with_highpass(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    loudnorm_preset: str = "default",
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply loudness normalization with highpass filter."""
    ffmpeg = ffmpeg_loader()

    start = time.time()
    try:
        # Get loudnorm params based on preset
        loudnorm_params = resolve_loudnorm_params(loudnorm_preset)

        stream = ffmpeg.input(str(input_path))  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
        # Apply highpass filter first
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "highpass",
            f="80",
        )
        # Then apply loudnorm
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "loudnorm",
            **loudnorm_params,  # type: ignore[reportUnknownArgumentType]
        )
        stream = ffmpeg.output(  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            str(output_path),
            ac=target_channels,
            ar=target_sample_rate,
            acodec="pcm_s16le",
        )
        ffmpeg.run(stream, overwrite_output=True, quiet=True, capture_stdout=True, capture_stderr=True)  # type: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    except ffmpeg.Error as exc:  # type: ignore[misc]
        stderr = exc.stderr.decode() if exc.stderr else "unknown error"  # type: ignore[union-attr]
        raise StepExecutionError("loudnorm_with_highpass", f"ffmpeg failed: {stderr}") from exc
    except Exception as exc:
        raise StepExecutionError("loudnorm_with_highpass", f"ffmpeg error: {exc}") from exc

    duration = time.time() - start
    return StepMetrics(name=f"loudnorm_with_highpass_{loudnorm_preset}", backend="ffmpeg", duration=duration)


def dynaudnorm_only(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply dynamic audio normalization."""
    return _run_single_filter(
        input_path=input_path,
        output_path=output_path,
        target_sample_rate=target_sample_rate,
        target_channels=target_channels,
        filter_chain=[("dynaudnorm", {})],
        step_name="dynaudnorm_only",
        metric_name="dynaudnorm_only",
        ffmpeg_loader=ffmpeg_loader,
    )


def highlow_aform_loudnorm(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply high-low audio format loudness normalization."""
    ffmpeg = ffmpeg_loader()

    start = time.time()
    try:
        stream = ffmpeg.input(str(input_path))  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
        # Apply highpass and lowpass filtering before loudnorm
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "highpass",
            f="80",
        )
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "lowpass",
            f="8000",
        )
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "loudnorm",
        )
        stream = ffmpeg.output(  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            str(output_path),
            ac=target_channels,
            ar=target_sample_rate,
            acodec="pcm_s16le",
        )
        ffmpeg.run(stream, overwrite_output=True, quiet=True, capture_stdout=True, capture_stderr=True)  # type: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    except ffmpeg.Error as exc:  # type: ignore[misc]
        stderr = exc.stderr.decode() if exc.stderr else "unknown error"  # type: ignore[union-attr]
        raise StepExecutionError("highlow_aform_loudnorm", f"ffmpeg failed: {stderr}") from exc
    except Exception as exc:
        raise StepExecutionError("highlow_aform_loudnorm", f"ffmpeg error: {exc}") from exc

    duration = time.time() - start
    return StepMetrics(name="highlow_aform_loudnorm", backend="ffmpeg", duration=duration)


def highlow_nosampl_loudnorm(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply high-low no sample loudness normalization."""
    ffmpeg = ffmpeg_loader()

    start = time.time()
    try:
        stream = ffmpeg.input(str(input_path))  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
        # Apply highpass and lowpass filtering before loudnorm
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "highpass",
            f="80",
        )
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "lowpass",
            f="8000",
        )
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "loudnorm",
            dual_mono="true",
        )
        stream = ffmpeg.output(  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            str(output_path),
            ac=target_channels,
            ar=target_sample_rate,
            acodec="pcm_s16le",
        )
        ffmpeg.run(stream, overwrite_output=True, quiet=True, capture_stdout=True, capture_stderr=True)  # type: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    except ffmpeg.Error as exc:  # type: ignore[misc]
        stderr = exc.stderr.decode() if exc.stderr else "unknown error"  # type: ignore[union-attr]
        raise StepExecutionError("highlow_nosampl_loudnorm", f"ffmpeg failed: {stderr}") from exc
    except Exception as exc:
        raise StepExecutionError("highlow_nosampl_loudnorm", f"ffmpeg error: {exc}") from exc

    duration = time.time() - start
    return StepMetrics(name="highlow_nosampl_loudnorm", backend="ffmpeg", duration=duration)


def aresampl_loudnorm_fixed(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    target_i: float,
    target_tp: float,
    target_lra: float,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply aresample with fixed loudness normalization parameters."""
    return _run_single_filter(
        input_path=input_path,
        output_path=output_path,
        target_sample_rate=target_sample_rate,
        target_channels=target_channels,
        filter_chain=[
            ("aresample", {"osr": target_sample_rate}),
            (
                "loudnorm",
                {
                    "i": f"{target_i:.1f}",
                    "tp": f"{target_tp:.1f}",
                    "lra": f"{target_lra:.1f}",
                },
            ),
        ],
        step_name="aresampl_loudnorm_fixed",
        metric_name=f"aresampl_loudnorm_fixed_{target_i}dB_{target_tp}dB_{target_lra}dB",
        ffmpeg_loader=ffmpeg_loader,
    )


def aresampl_loudnorm_fixed2(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    target_i: float,
    target_tp: float,
    target_lra: float,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply aresample with fixed loudness normalization parameters (variant 2)."""
    return _run_single_filter(
        input_path=input_path,
        output_path=output_path,
        target_sample_rate=target_sample_rate,
        target_channels=target_channels,
        filter_chain=[
            ("aresample", {"osr": target_sample_rate, "precision": "24"}),
            (
                "loudnorm",
                {
                    "i": f"{target_i:.1f}",
                    "tp": f"{target_tp:.1f}",
                    "lra": f"{target_lra:.1f}",
                },
            ),
        ],
        step_name="aresampl_loudnorm_fixed2",
        metric_name=f"aresampl_loudnorm_fixed2_{target_i}dB_{target_tp}dB_{target_lra}dB",
        ffmpeg_loader=ffmpeg_loader,
    )


def loudnorm_2pass_linear(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply two-pass linear loudness normalization."""
    return _run_single_filter(
        input_path=input_path,
        output_path=output_path,
        target_sample_rate=target_sample_rate,
        target_channels=target_channels,
        filter_chain=[("loudnorm", {"linear": "true", "dual_mono": "true"})],
        step_name="loudnorm_2pass_linear",
        metric_name="loudnorm_2pass_linear",
        ffmpeg_loader=ffmpeg_loader,
    )


def limiter_only(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply audio limiter only."""
    return _run_single_filter(
        input_path=input_path,
        output_path=output_path,
        target_sample_rate=target_sample_rate,
        target_channels=target_channels,
        filter_chain=[("alimiter", {})],
        step_name="limiter_only",
        metric_name="limiter_only",
        ffmpeg_loader=ffmpeg_loader,
    )


def sox_peak_normalize(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    target_db: float,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply SoX-style peak normalization."""
    # Use volume filter to normalize to target dB
    return _run_single_filter(
        input_path=input_path,
        output_path=output_path,
        target_sample_rate=target_sample_rate,
        target_channels=target_channels,
        filter_chain=[("volume", {"volume": f"{target_db:.1f}dB"})],
        step_name="sox_peak_normalize",
        metric_name=f"sox_peak_normalize_{target_db}dB",
        ffmpeg_loader=ffmpeg_loader,
    )


def compressor_with_limiter(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply compression with limiter."""
    ffmpeg = ffmpeg_loader()

    start = time.time()
    try:
        stream = ffmpeg.input(str(input_path))  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
        # Apply compressor
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "compand",
            attacks="0.3,1",
            decays="0.8,0.3",
            points="-70/-60|-30/-15|0/-3",
            gain="-3",
            volume="-3",
        )
        # Apply limiter
        stream = ffmpeg.filter(  # type: ignore[reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            "alimiter",
        )
        stream = ffmpeg.output(  # type: ignore[reportUnknownVariableType, reportUnknownMemberType]
            stream,  # type: ignore[reportUnknownArgumentType]
            str(output_path),
            ac=target_channels,
            ar=target_sample_rate,
            acodec="pcm_s16le",
        )
        ffmpeg.run(stream, overwrite_output=True, quiet=True, capture_stdout=True, capture_stderr=True)  # type: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    except ffmpeg.Error as exc:  # type: ignore[misc]
        stderr = exc.stderr.decode() if exc.stderr else "unknown error"  # type: ignore[union-attr]
        raise StepExecutionError("compressor_with_limiter", f"ffmpeg failed: {stderr}") from exc
    except Exception as exc:
        raise StepExecutionError("compressor_with_limiter", f"ffmpeg error: {exc}") from exc

    duration = time.time() - start
    return StepMetrics(name="compressor_with_limiter", backend="ffmpeg", duration=duration)


def dynaudnorm_conservative(
    input_path: Path,
    output_path: Path,
    target_sample_rate: int,
    target_channels: int,
    *,
    ffmpeg_loader: Callable[[], Any] = _import_ffmpeg,
) -> StepMetrics:
    """Apply conservative dynamic audio normalization."""
    return _run_single_filter(
        input_path=input_path,
        output_path=output_path,
        target_sample_rate=target_sample_rate,
        target_channels=target_channels,
        filter_chain=[("dynaudnorm", {"f": "150", "g": "15", "p": "0.95"})],
        step_name="dynaudnorm_conservative",
        metric_name="dynaudnorm_conservative",
        ffmpeg_loader=ffmpeg_loader,
    )


def resolve_loudnorm_params(preset: str) -> dict[str, Any]:
    """Resolve loudnorm parameters based on preset."""
    presets = {
        "default": {"I": -24, "TP": -2, "LRA": 15},
        "speech": {"I": -20, "TP": -1, "LRA": 20},
        "music": {"I": -16, "TP": -1, "LRA": 11},
    }
    return presets.get(preset, presets["default"])


def create_preprocess_runner(
    steps: list[Any],  # list[PreprocessStep] but avoiding circular import
    base_config: PreprocessConfig,
    *,
    variant_number: int | None = None,
    variant_description: str | None = None,
    base_name: str | None = None,
    datetime_suffix: str | None = None,
    output_dir: Path | None = None,
    copy_intermediate: bool = False,
) -> Callable[[str, PreprocessConfig], PreprocessResult]:
    """Create a preprocessing runner function from step definitions."""

    def preprocess_audio(input_path: str, config: PreprocessConfig) -> PreprocessResult:
        """Preprocess a single audio file."""
        start_time = time.time()
        step_metrics: list[StepMetrics] = []

        # Get audio info
        input_info = inspect_audio(Path(input_path))

        # Determine output path - use system temp dir as fallback if temp_dir is None
        import tempfile

        temp_dir_path = config.temp_dir or tempfile.gettempdir()
        output_path = Path(temp_dir_path) / f"preprocessed_{Path(input_path).stem}.wav"

        # Log preprocessing start
        LOGGER.info("Starting preprocessing: %s", Path(input_path).name)
        if steps:
            LOGGER.info("Steps: %s", [step.name for step in steps])
        else:
            LOGGER.info("No preprocessing steps configured")

        # Enable intermediate file copying if requested
        merged_config = config

        # Process steps
        current_path = Path(input_path)
        step_index = 0
        temp_dir = None  # Initialize to avoid unbound variable warning

        enabled_steps = [step for step in steps if step.enabled]

        if enabled_steps:
            temp_dir = TemporaryDirectory(prefix="stt-preprocess_", dir=merged_config.temp_dir)

            for step in enabled_steps:
                current_path, step_metric = _execute_step_with_registry(
                    step=step,
                    current_path=current_path,
                    temp_dir=temp_dir,
                    merged_config=merged_config,
                    step_index=step_index,
                    copy_intermediate=copy_intermediate,
                    variant_number=variant_number,
                    variant_description=variant_description,
                    base_name=base_name,
                    datetime_suffix=datetime_suffix,
                    output_dir=output_dir,
                    original_filename=Path(input_path).name,
                )
                step_metrics.append(step_metric)
                step_index += 1

            # Copy final result to output path
            shutil.copy2(str(current_path), str(output_path))
        else:
            # No preprocessing, just copy input to output
            shutil.copy2(str(input_path), str(output_path))

        # Calculate metrics
        total_duration = time.time() - start_time
        metrics = PreprocessMetrics(
            total_duration=total_duration,
            steps=step_metrics,
        )

        # Log completion
        LOGGER.info("Preprocessing completed in %.2fs", total_duration)
        if console.is_interactive:
            console.print(f"[green]✓[/green] Preprocessing completed in {total_duration:.2f}s")

        return PreprocessResult(
            output_path=output_path,
            input_info=input_info,
            metrics=metrics,
            profile="cpu",
            cleanup=temp_dir.cleanup if temp_dir else (lambda: None),
        )

    return preprocess_audio


def _copy_intermediate_file(
    source: Path,
    stage_prefix: str,
    variant_number: int | None,
    variant_description: str | None,
    base_name: str | None,
    datetime_suffix: str | None,
    output_dir: Path | None,
    original_filename: str,
    config_output_dir: str | None,
) -> None:
    """Copy intermediate file with variant naming if available, otherwise use standard naming."""
    import shutil  # noqa: PLC0415

    if variant_number is not None and variant_description and base_name and datetime_suffix and output_dir:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            dest_file = (
                output_dir / f"{variant_number}_{variant_description}_{stage_prefix}_{base_name}_{datetime_suffix}.wav"
            )
            shutil.copy2(source, dest_file)
            LOGGER.debug("Copied intermediate file to: %s", dest_file)
        except Exception as exc:
            LOGGER.warning("Failed to copy intermediate file %s: %s", source, exc)
    else:
        # Fallback: copy to config output dir if specified
        if config_output_dir:
            try:
                config_output_dir_path = Path(config_output_dir)
                config_output_dir_path.mkdir(parents=True, exist_ok=True)
                dest_file = config_output_dir_path / f"{stage_prefix}_{Path(original_filename).stem}.wav"
                shutil.copy2(source, dest_file)
                LOGGER.debug("Copied intermediate file to fallback: %s", dest_file)
            except Exception as exc:
                LOGGER.warning("Failed to copy intermediate file to fallback %s: %s", source, exc)
