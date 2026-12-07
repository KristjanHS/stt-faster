"""Composable preprocessing step system for variants."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any
from collections.abc import Callable


from backend.preprocess.errors import StepExecutionError
from backend.preprocess.metrics import StepMetrics

LOGGER = logging.getLogger(__name__)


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
