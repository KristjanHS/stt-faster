"""Integration test: the real ffmpeg cut of an English run lands where the stitch expects it."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path

import numpy as np
import pytest

from backend.autopilot import cut_wav

RATE = 16_000


def _write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(samples.astype("<i2").tobytes())


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as src:
        assert (src.getnchannels(), src.getsampwidth(), src.getframerate()) == (1, 2, RATE)
        return np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_cut_wav_starts_at_the_requested_time(tmp_path: Path) -> None:
    samples = np.zeros(20 * RATE, dtype=np.int16)
    samples[10 * RATE] = 30_000  # one click at 10.0 s
    src, dest = tmp_path / "src.wav", tmp_path / "cut.wav"
    _write_wav(src, samples)
    cut_wav(src, dest, 9.5, 2.0)
    cut = _read_wav(dest)
    assert abs(int(np.argmax(cut)) - RATE // 2) <= 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_failed_cut_reports_the_ffmpeg_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="Error opening input: No such file or directory"):
        cut_wav(tmp_path / "missing.wav", tmp_path / "cut.wav", 0.0, 1.0)
