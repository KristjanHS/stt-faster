from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.autopilot import AutopilotConfig, RouteConfig
from backend.components import PROCESSED_FOLDER_NAME
from backend.language_runs import Run
from scripts.lid_bakeoff import (
    FALSE_JA_CAP_S,
    NO_LABEL,
    Truth,
    et_segments,
    flagged_stretches,
    load_truth,
    non_estonian,
    overlay,
    parse_time,
    relabel,
    run_windows,
    runs_from_log,
    score_file,
    stretch_lang,
    trim,
    window_probs,
    window_runs,
)

ET = {"et": 0.8, "en": 0.1, "ja": 0.1}
JA = {"et": 0.2, "en": 0.1, "ja": 0.7}


def _truth(*spans: Run, fully_labelled: bool = False) -> Truth:
    return Truth(Path("x.wav"), list(spans), fully_labelled)


def test_parse_time_minutes_and_hours() -> None:
    assert parse_time("33:00") == 1980.0
    assert parse_time("1:05:30") == 3930.0


def test_load_truth_resolves_end_to_wav_duration(tmp_path: Path) -> None:
    toml = tmp_path / "a.toml"
    toml.write_text(
        'wav = "/audio/a.wav"\nfully_labelled = true\n'
        '[[span]]\nlang = "et"\nstart = "0:00"\nend = "2:49"\n'
        '[[span]]\nlang = "en"\nstart = "2:49"\nend = "end"\n',
        encoding="utf-8",
    )
    truth = load_truth(toml, duration=lambda _wav: 600.0)
    assert truth == Truth(Path("/audio/a.wav"), [Run("et", 0.0, 169.0), Run("en", 169.0, 600.0)], True)


def test_trim_cuts_30_s_per_edge_and_drops_short_spans() -> None:
    assert trim(Run("ja", 120.0, 240.0)) == Run("ja", 150.0, 210.0)
    assert trim(Run("ja", 0.0, 60.0)) is None


def test_majority_is_by_seconds_and_uncovered_time_counts() -> None:
    # span 30-270 after trim: 100 s en, 90 s et, 50 s uncovered -> majority en
    runs = [Run("et", 0.0, 120.0), Run("en", 120.0, 220.0)]
    (score,) = score_file(runs, _truth(Run("en", 0.0, 300.0))).spans
    assert score.seconds == {"et": 90.0, "en": 100.0, NO_LABEL: 50.0}
    assert score.majority == "en"
    assert not score.ok  # 100/240 correct is under 90 %


def test_et_span_needs_90_percent_but_ja_only_majority() -> None:
    # et span 30-270: 200 s et of 240 (83 %); ja span 430-670: 170 s ja of 240 (71 %)
    runs = [Run("et", 0.0, 230.0), Run("en", 230.0, 400.0), Run("ja", 400.0, 600.0), Run("et", 600.0, 700.0)]
    et_score, ja_score = score_file(runs, _truth(Run("et", 0.0, 300.0), Run("ja", 400.0, 700.0))).spans
    assert (et_score.majority, et_score.ok) == ("et", False)
    assert (ja_score.majority, ja_score.correct, ja_score.ok) == ("ja", pytest.approx(170 / 240), True)


def test_confusion_and_recall_sum_span_seconds() -> None:
    # ja span 2010-2110 after trim: 20 s et, 70 s ja, 10 s uncovered
    runs = [Run("et", 0.0, 2030.0), Run("ja", 2030.0, 2100.0)]
    score = score_file(runs, _truth(Run("et", 1320.0, 1560.0), Run("ja", 1980.0, 2140.0)))
    assert score.confusion() == {("et", "et"): 180.0, ("ja", "et"): 20.0, ("ja", "ja"): 70.0, ("ja", NO_LABEL): 10.0}
    assert score.recall() == {"et": (180.0, 180.0), "ja": (70.0, 100.0)}


def test_false_ja_cap_applies_only_to_fully_labelled_truth() -> None:
    runs = [Run("et", 0.0, 600.0), Run("ja", 600.0, 600.0 + FALSE_JA_CAP_S + 1), Run("et", 631.0, 1200.0)]
    spans = (Run("et", 0.0, 1200.0),)
    full = score_file(runs, _truth(*spans, fully_labelled=True))
    assert full.false_ja_s == FALSE_JA_CAP_S + 1
    assert not full.passed
    partial = score_file(runs, _truth(*spans))
    assert partial.false_ja_s is None
    assert partial.spans[0].ok and partial.passed


def test_false_ja_excludes_true_ja_spans() -> None:
    runs = [Run("ja", 100.0, 400.0)]
    score = score_file(runs, _truth(Run("ja", 120.0, 380.0), fully_labelled=True))
    assert score.false_ja_s == 40.0


def test_runs_from_log_reads_the_last_runs_line_of_the_stem() -> None:
    log = (
        "2026-12-09 INFO b: runs et 0.0-1.0 min\n"
        "2026-12-09 INFO a: runs et 0.0-2.8 min, en 2.8-3.0 min\n"
        "2026-12-09 INFO a: runs et 0.0-2.5 min, en 2.5-37.1 min, et 37.1-44.0 min\n"
    )
    runs = runs_from_log(log, "a")
    assert [(r.lang, round(r.start), round(r.end)) for r in runs] == [
        ("et", 0, 150),
        ("en", 150, 2226),
        ("et", 2226, 2640),
    ]
    with pytest.raises(ValueError, match="no runs line"):
        runs_from_log(log, "c")


def _cfg(tmp_path: Path) -> AutopilotConfig:
    return AutopilotConfig(
        inbox=tmp_path,
        input=tmp_path,
        archive=tmp_path,
        stable_seconds=0,
        model="small",
        slice_seconds=30,
        slice_positions=(0.5,),
        min_prob=0.5,
        code_routes={},
        routes={"et": RouteConfig("et", "et", 52)},
        ntfy_server="https://ntfy.invalid",
        ntfy_topic="t",
    )


def test_et_segments_runs_the_et_route_once_then_reads_the_cache(tmp_path: Path) -> None:
    wav = tmp_path / "src" / "a.wav"
    wav.parent.mkdir()
    wav.write_bytes(b"")
    calls: list[list[str]] = []

    def runner(argv: list[str], log: Path) -> int:
        calls.append(argv)
        out = log.parent / PROCESSED_FOLDER_NAME / "a.json"
        out.parent.mkdir()
        out.write_text(json.dumps({"segments": [{"start": 0.0, "end": 1.0, "text": "tere"}]}), encoding="utf-8")
        return 0

    cache = tmp_path / "cache"
    first = et_segments(wav, _cfg(tmp_path), runner, cache)
    second = et_segments(wav, _cfg(tmp_path), runner, cache)
    assert first == second == [{"start": 0.0, "end": 1.0, "text": "tere"}]
    assert len(calls) == 1
    assert calls[0][calls[0].index("--language") + 1] == "et"
    assert calls[0][calls[0].index("--output-format") + 1] == "json"
    assert (cache / "a" / "a.wav").resolve() == wav.resolve()


def test_et_segments_raises_when_the_route_fails(tmp_path: Path) -> None:
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"")
    with pytest.raises(RuntimeError, match="et pass failed"):
        et_segments(wav, _cfg(tmp_path), lambda _argv, _log: 1, tmp_path / "cache")


def test_run_windows_tile_the_run_with_a_short_tail() -> None:
    assert run_windows(Run("et", 10.0, 85.0)) == [(10.0, 30.0), (40.0, 30.0), (70.0, 15.0)]


def test_relabel_window_level_keeps_ja_stretches_of_a_minute_and_drops_lone_windows() -> None:
    runs = [Run("et", 0.0, 300.0), Run("en", 300.0, 400.0)]
    probs = {start: ET for start in range(0, 300, 30)} | {90: JA, 120: JA, 240: JA, 0: None}
    window, _whole = relabel(runs, {float(k): v for k, v in probs.items()}, 30.0, 60.0)
    assert window == [Run("et", 0.0, 90.0), Run("ja", 90.0, 150.0), Run("et", 150.0, 300.0), Run("en", 300.0, 400.0)]


def test_relabel_run_level_needs_mean_ja_above_half() -> None:
    runs = [Run("et", 0.0, 60.0), Run("en", 60.0, 200.0), Run("et", 200.0, 260.0)]
    probs: dict[float, dict[str, float] | None] = {
        0.0: {"ja": 0.9},
        30.0: {"ja": 0.2},
        200.0: {"ja": 0.6},
        230.0: {"ja": 0.4},
    }
    _window, whole = relabel(runs, probs, 30.0, 60.0)  # means 0.55 and 0.5
    assert whole == [Run("ja", 0.0, 60.0), Run("en", 60.0, 200.0), Run("et", 200.0, 260.0)]


def test_window_probs_skips_low_speech_windows_and_non_et_runs() -> None:
    scored: list[float] = []

    def reader(_wav: Path, start: float, _length: float) -> np.ndarray:
        return np.full(4, start, dtype=np.float32)

    def scorer(audio: np.ndarray) -> dict[str, float]:
        scored.append(float(audio[0]))
        return JA

    runs = [Run("et", 0.0, 60.0), Run("en", 60.0, 120.0)]
    probs = window_probs(Path("x.wav"), runs, scorer, reader, share=lambda audio: 0.1 if audio[0] == 0.0 else 0.15)
    assert probs == {0.0: None, 30.0: JA}
    assert scored == [30.0]


def _seg(start: float, end: float, text: str, logprob: float = -0.3) -> dict[str, object]:
    return {"start": start, "end": end, "text": text, "avg_logprob": logprob}


def test_non_estonian_on_low_logprob_or_few_estonian_function_words() -> None:
    assert not non_estonian(_seg(0, 1, "ja see on nagu väga hea"))
    assert non_estonian(_seg(0, 1, "ja see on nagu väga hea", logprob=-0.81))
    # 1 of 20 words is exactly 5 %: kept; 1 of 21 is under it: flagged
    assert not non_estonian(_seg(0, 1, "ja " + "sumimasen " * 19))
    assert non_estonian(_seg(0, 1, "ja " + "sumimasen " * 20))


def test_flagged_stretches_merge_consecutive_flags_inside_one_et_run() -> None:
    runs = [Run("et", 0.0, 100.0), Run("en", 100.0, 200.0), Run("et", 200.0, 300.0)]
    segments = [
        _seg(0, 10, "ja see on"),
        _seg(10, 30, "sumimasen"),
        _seg(30, 45, "arigato"),  # 10-45: 35 s, kept
        _seg(45, 60, "ja see on"),
        _seg(60, 80, "konnichiwa"),  # 20 s alone: dropped
        _seg(80, 100, "ja see on"),
        _seg(100, 200, "the and of"),  # en run: never flagged
        _seg(200, 240, "sumimasen"),  # 40 s, kept
    ]
    assert flagged_stretches(segments, runs) == [Run("et", 10.0, 45.0), Run("et", 200.0, 240.0)]


def test_stretch_lang_sums_window_probs_and_keeps_et_without_speech() -> None:
    assert stretch_lang({0.0: {"en": 0.6, "ja": 0.4}, 30.0: {"en": 0.1, "ja": 0.9}, 60.0: None}) == "ja"
    assert stretch_lang({0.0: None}) == "et"


def test_overlay_splits_et_runs_around_labelled_stretches() -> None:
    runs = [Run("et", 0.0, 300.0), Run("en", 300.0, 400.0)]
    labelled = [Run("ja", 100.0, 180.0), Run("en", 220.0, 250.0)]  # 30 s en stretch: under min run, back to et
    assert overlay(runs, labelled, 30.0, 60.0) == [
        Run("et", 0.0, 100.0),
        Run("ja", 100.0, 180.0),
        Run("et", 180.0, 300.0),
        Run("en", 300.0, 400.0),
    ]


def test_window_runs_fill_a_skipped_window_from_the_one_before() -> None:
    probs: dict[float, dict[str, float] | None] = {0.0: ET, 30.0: JA, 60.0: None, 90.0: ET}
    assert window_runs(probs, 120.0, 30.0, 60.0) == [
        Run("et", 0.0, 30.0),
        Run("ja", 30.0, 90.0),
        Run("et", 90.0, 120.0),
    ]
