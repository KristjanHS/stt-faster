"""Unit tests for ``backend.transcribe.collect_segments``: no-speech skip stats and the silence drop."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.preprocess.config import PreprocessConfig
from backend.preprocess.metrics import PreprocessMetrics
from backend.preprocess.orchestrator import PreprocessResult
from backend.progress import ProgressReporter
from backend.services.factory import create_transcription_service
from backend.services.interfaces import TranscriptionRequest
from backend.transcribe import collect_segments
from backend.variants.registry import SILENCE_DROP_NO_SPEECH_PROB, get_variant_by_number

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


def test_drop_no_speech_prob_leaves_out_silence_whatever_its_logprob() -> None:
    # D4: the et route's 00:00-01:00 windows (logprob above -1.0, so faster-whisper's own skip kept them)
    segments = [
        _segment(start=0.0, end=30.0, no_speech_prob=1.0, avg_logprob=-0.94),
        _segment(start=30.0, end=60.0, no_speech_prob=0.98, avg_logprob=-0.55),
        _segment(start=60.0, end=62.0, no_speech_prob=0.89, avg_logprob=-0.3),
    ]

    payloads, _, _ = collect_segments(
        segments,
        no_speech_threshold=None,
        logprob_threshold=None,
        total_audio_duration=None,
        transcribe_start=0.0,
        reporter=ProgressReporter(enabled=False, bar=None),
        drop_no_speech_prob=SILENCE_DROP_NO_SPEECH_PROB,
    )

    assert [p["start"] for p in payloads] == [60.0]


class _SilenceThenSpeechModel:
    """A faster-whisper stand-in: one silent segment (nsp 0.98) the drop must remove, one speech segment (nsp 0.1)."""

    def transcribe(self, *_args: Any, **_kwargs: Any) -> tuple[list[Any], Any]:
        segments = [
            SimpleNamespace(id=0, start=0.0, end=30.0, text=" silence ", no_speech_prob=0.98, avg_logprob=-0.55),
            SimpleNamespace(id=1, start=30.0, end=32.0, text=" tere ", no_speech_prob=0.1, avg_logprob=-0.2),
        ]
        return segments, SimpleNamespace(language="et", language_probability=0.99, duration=32.0)


def _no_preprocess(path: str, _cfg: PreprocessConfig, **_kwargs: Any) -> PreprocessResult:
    return PreprocessResult(
        output_path=Path(path),
        input_info=None,
        metrics=PreprocessMetrics(total_duration=0.0, steps=[]),
        profile="test",
    )


@pytest.mark.parametrize(("number", "kept"), [(52, [1]), (61, [1]), (36, [0, 1])])
def test_the_cli_variant_service_drops_silence_on_variants_52_and_61_only(
    tmp_path: Path, number: int, kept: list[int]
) -> None:
    # The CLI's path: create_transcription_service(variant=...) -> baseline (52/36) or minimal (61) executor
    variant = get_variant_by_number(number)
    assert variant is not None
    service = create_transcription_service(
        variant=replace(variant, custom_preprocess_runner=_no_preprocess),  # no ffmpeg; registry decoder config
        language="et",
        diarize=False,
        model_picker=lambda _preset: _SilenceThenSpeechModel(),
    )

    payload = service.transcribe(
        TranscriptionRequest(audio_path=str(tmp_path / "a.wav"), output_path=str(tmp_path), preset="et-large")
    ).payload

    assert [s["id"] for s in payload["segments"]] == kept
    assert "drop_no_speech_prob" not in payload["transcribe_kwargs"]
