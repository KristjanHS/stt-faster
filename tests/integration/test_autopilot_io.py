"""Autopilot I/O against real ffmpeg and a real (refused) socket."""

from __future__ import annotations

from pathlib import Path

from backend.autopilot import SAMPLE_RATE, ntfy_notifier, read_slice, wav_duration

SAMPLE = Path(__file__).resolve().parents[1] / "test.mp3"


def test_read_slice_returns_16k_mono_of_requested_length() -> None:
    assert wav_duration(SAMPLE) > 3
    audio = read_slice(SAMPLE, 1.0, 2.0)
    assert abs(len(audio) - 2 * SAMPLE_RATE) <= SAMPLE_RATE // 100


def test_unreachable_ntfy_never_raises() -> None:
    ntfy_notifier("http://127.0.0.1:1", "topic")("stt autopilot FAILED", "FAILED Kõne 07.12.wav", "high")
