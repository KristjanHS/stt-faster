"""Unit tests for the no-speech skip stats of ``backend.transcribe.collect_segments``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from backend.progress import ProgressReporter
from backend.transcribe import collect_segments

NO_SPEECH_THRESHOLD = 0.6
LOGPROB_THRESHOLD = -1.0


def _segment(**fields: float) -> Any:
    return SimpleNamespace(text=" hi ", **fields)


def _collect(
    segments: list[Any], *, no_speech_threshold: float | None, logprob_threshold: float | None
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    return collect_segments(
        segments,
        no_speech_threshold=no_speech_threshold,
        logprob_threshold=logprob_threshold,
        total_audio_duration=None,
        transcribe_start=0.0,
        reporter=ProgressReporter(enabled=False, bar=None),
    )


@pytest.mark.parametrize(
    ("segments", "expected_windows"),
    [
        pytest.param(
            [
                _segment(start=0.0, end=1.0, no_speech_prob=0.9, avg_logprob=-1.5),
                _segment(start=1.0, end=2.0, no_speech_prob=0.1, avg_logprob=-0.2),
            ],
            [{"start": 0.0, "end": 1.0, "no_speech_prob": 0.9, "avg_logprob": -1.5}],
            id="one-match-one-miss",
        ),
        pytest.param(
            [_segment(end=1.0, no_speech_prob=0.9, avg_logprob=-1.5)],
            [{"end": 1.0, "no_speech_prob": 0.9, "avg_logprob": -1.5}],
            id="match-without-start-drops-key",
        ),
        pytest.param(
            [_segment(start=0.0, end=1.0, no_speech_prob=NO_SPEECH_THRESHOLD, avg_logprob=-1.5)],
            [],
            id="no-speech-prob-at-threshold-not-counted",
        ),
    ],
)
def test_no_speech_skips_with_both_thresholds(segments: list[Any], expected_windows: list[dict[str, Any]]) -> None:
    payloads, skips, windows = _collect(
        segments, no_speech_threshold=NO_SPEECH_THRESHOLD, logprob_threshold=LOGPROB_THRESHOLD
    )

    assert len(payloads) == len(segments)
    assert windows == expected_windows
    assert skips == len(expected_windows)


@pytest.mark.parametrize(
    ("no_speech_threshold", "logprob_threshold"),
    [(None, LOGPROB_THRESHOLD), (NO_SPEECH_THRESHOLD, None)],
    ids=["no-speech-threshold-unset", "logprob-threshold-unset"],
)
def test_no_skip_stats_when_a_threshold_is_unset(
    no_speech_threshold: float | None, logprob_threshold: float | None
) -> None:
    segments = [_segment(start=0.0, end=1.0, no_speech_prob=0.9, avg_logprob=-1.5)]

    payloads, skips, windows = _collect(
        segments, no_speech_threshold=no_speech_threshold, logprob_threshold=logprob_threshold
    )

    assert len(payloads) == 1
    assert (skips, windows) == (0, [])
