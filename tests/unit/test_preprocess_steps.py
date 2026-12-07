"""Unit tests for individual preprocess step functions in backend/variants/preprocess_steps.py.

These tests validate each preprocessing step function in isolation, ensuring:
- Correct ffmpeg filter construction
- Parameter passing
- Error handling
- Output metrics generation
"""

from __future__ import annotations

from pathlib import Path
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import pytest

from backend.preprocess.errors import StepExecutionError
from backend.variants.preprocess_steps import (
    aresampl_loudnorm_fixed,
    aresampl_loudnorm_fixed2,
    compressor_with_limiter,
    dynaudnorm_conservative,
    dynaudnorm_only,
    highlow_aform_loudnorm,
    highlow_nosampl_loudnorm,
    limiter_only,
    loudnorm_2pass_linear,
    loudnorm_only,
    loudnorm_with_highpass,
    peak_normalize_2pass,
    sox_peak_normalize,
    volume_with_limiter,
)


class MockFFmpegError(Exception):
    """Stand-in for ``ffmpeg.Error`` (carries ``stderr`` bytes like the real one)."""

    def __init__(self, cmd: str, stdout: bytes, stderr: bytes) -> None:
        self.cmd = cmd
        self.stdout = stdout
        self.stderr = stderr
        super().__init__(f"ffmpeg error: {stderr.decode()}")


@pytest.fixture
def mock_ffmpeg() -> MagicMock:
    """MagicMock standing in for the ``ffmpeg`` module; each ffmpeg call returns a fresh stream mock."""
    module = MagicMock()
    module.input.return_value = MagicMock()
    module.filter.return_value = MagicMock()
    module.output.return_value = MagicMock()
    module.run.return_value = None
    return module


def _loader(module: MagicMock) -> Callable[[], Any]:
    """Build the ``ffmpeg_loader`` loader the steps call instead of ``import ffmpeg``."""
    return lambda: module


_HP = ("highpass", {"f": "80"})
_LP = ("lowpass", {"f": "8000"})
_LOUDNORM_FIXED = ("loudnorm", {"i": "-24.0", "tp": "-2.0", "lra": "15.0"})

# (step, extra kwargs, expected ffmpeg filter chain in order, expected metric name)
SINGLE_PASS_STEPS: list[tuple[Callable[..., Any], dict[str, Any], list[tuple[str, dict[str, Any]]], str]] = [
    (loudnorm_only, {}, [("loudnorm", {"I": -24, "TP": -2, "LRA": 15})], "loudnorm_only_default"),
    (
        volume_with_limiter,
        {"volume_db": 3.0},
        [("volume", {"volume": "3.0dB"}), ("alimiter", {})],
        "volume_with_limiter_3.0dB",
    ),
    (
        loudnorm_with_highpass,
        {},
        [_HP, ("loudnorm", {"I": -24, "TP": -2, "LRA": 15})],
        "loudnorm_with_highpass_default",
    ),
    (dynaudnorm_only, {}, [("dynaudnorm", {})], "dynaudnorm_only"),
    (highlow_aform_loudnorm, {}, [_HP, _LP, ("loudnorm", {})], "highlow_aform_loudnorm"),
    (highlow_nosampl_loudnorm, {}, [_HP, _LP, ("loudnorm", {"dual_mono": "true"})], "highlow_nosampl_loudnorm"),
    (
        aresampl_loudnorm_fixed,
        dict(target_i=-24.0, target_tp=-2.0, target_lra=15.0),
        [("aresample", {"osr": 16000}), _LOUDNORM_FIXED],
        "aresampl_loudnorm_fixed_-24.0dB_-2.0dB_15.0dB",
    ),
    (
        aresampl_loudnorm_fixed2,
        dict(target_i=-24.0, target_tp=-2.0, target_lra=15.0),
        [("aresample", {"osr": 16000, "precision": "24"}), _LOUDNORM_FIXED],
        "aresampl_loudnorm_fixed2_-24.0dB_-2.0dB_15.0dB",
    ),
    (loudnorm_2pass_linear, {}, [("loudnorm", {"linear": "true", "dual_mono": "true"})], "loudnorm_2pass_linear"),
    (limiter_only, {}, [("alimiter", {})], "limiter_only"),
    (sox_peak_normalize, {"target_db": -3.0}, [("volume", {"volume": "-3.0dB"})], "sox_peak_normalize_-3.0dB"),
    (
        compressor_with_limiter,
        {},
        [
            (
                "compand",
                {
                    "attacks": "0.3,1",
                    "decays": "0.8,0.3",
                    "points": "-70/-60|-30/-15|0/-3",
                    "gain": "-3",
                    "volume": "-3",
                },
            ),
            ("alimiter", {}),
        ],
        "compressor_with_limiter",
    ),
    (dynaudnorm_conservative, {}, [("dynaudnorm", {"f": "150", "g": "15", "p": "0.95"})], "dynaudnorm_conservative"),
]
_IDS = [step.__name__ for step, *_ in SINGLE_PASS_STEPS]


@pytest.mark.parametrize(("step", "extra", "expected_chain", "metric_name"), SINGLE_PASS_STEPS, ids=_IDS)
def test_single_pass_step_builds_filter_chain(
    step: Callable[..., Any],
    extra: dict[str, Any],
    expected_chain: list[tuple[str, dict[str, Any]]],
    metric_name: str,
    tmp_path: Path,
    mock_ffmpeg: MagicMock,
) -> None:
    """Each single-pass step applies its filters in order, writes mono 16 kHz PCM, and names its metric."""
    input_file = tmp_path / "in.wav"

    metrics = step(
        input_path=input_file,
        output_path=tmp_path / "out.wav",
        target_sample_rate=16000,
        target_channels=1,
        ffmpeg_loader=_loader(mock_ffmpeg),
        **extra,
    )

    mock_ffmpeg.input.assert_called_once_with(str(input_file))
    assert [(c.args[1], c.kwargs) for c in mock_ffmpeg.filter.call_args_list] == expected_chain
    output_kwargs = mock_ffmpeg.output.call_args.kwargs
    assert (output_kwargs["ac"], output_kwargs["ar"], output_kwargs["acodec"]) == (1, 16000, "pcm_s16le")
    assert (metrics.name, metrics.backend) == (metric_name, "ffmpeg")
    assert metrics.duration >= 0


@pytest.mark.parametrize(("step", "extra"), [(step, extra) for step, extra, *_ in SINGLE_PASS_STEPS], ids=_IDS)
def test_single_pass_step_wraps_ffmpeg_error(
    step: Callable[..., Any], extra: dict[str, Any], tmp_path: Path, mock_ffmpeg: MagicMock
) -> None:
    """An ffmpeg.Error surfaces as StepExecutionError tagged with the step name and ffmpeg's stderr."""
    mock_ffmpeg.Error = MockFFmpegError
    mock_ffmpeg.run.side_effect = MockFFmpegError("ffmpeg", b"", b"Error: Option not found")

    with pytest.raises(StepExecutionError) as excinfo:
        step(
            input_path=tmp_path / "in.wav",
            output_path=tmp_path / "out.wav",
            target_sample_rate=16000,
            target_channels=1,
            ffmpeg_loader=_loader(mock_ffmpeg),
            **extra,
        )

    assert str(excinfo.value) == f"{step.__name__} failed: ffmpeg failed: Error: Option not found"


class TestPeakNormalize2Pass:
    """Tests for peak_normalize_2pass step."""

    def test_peak_normalize_2pass_calls_ffmpeg_correctly(self, tmp_path: Path, mock_ffmpeg: MagicMock) -> None:
        """Test that peak_normalize_2pass constructs correct ffmpeg pipeline."""
        input_file = tmp_path / "in.wav"
        output_file = tmp_path / "out.wav"
        input_file.write_bytes(b"\x00\x01")

        # First call returns volumedetect output, second call is for actual processing
        volumedetect_stderr = b"max_volume: -12.5 dB\nmean_volume: -20.0 dB"
        mock_ffmpeg.run.side_effect = [
            (b"", volumedetect_stderr),  # First pass: volumedetect
            None,  # Second pass: actual processing
        ]

        metrics = peak_normalize_2pass(
            input_path=input_file,
            output_path=output_file,
            target_sample_rate=16000,
            target_channels=1,
            target_db=-3.0,
            max_gain_db=3.0,
            ffmpeg_loader=_loader(mock_ffmpeg),
        )

        # Verify two calls to ffmpeg.run (volumedetect + processing)
        assert mock_ffmpeg.run.call_count == 2

        # Verify first pass uses volumedetect
        first_output_call = mock_ffmpeg.output.call_args_list[0]
        assert first_output_call[1].get("af") == "volumedetect"

        # Verify second pass uses volume filter with calculated gain
        second_output_call = mock_ffmpeg.output.call_args_list[1]
        af_value = second_output_call[1].get("af", "")
        assert "volume=" in af_value or "alimiter" in af_value

        # Verify metrics
        assert metrics.name.startswith("peak_normalize_2pass")
        assert metrics.backend == "ffmpeg"
