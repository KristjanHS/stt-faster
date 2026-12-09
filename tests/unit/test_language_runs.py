from __future__ import annotations

from backend.language_runs import Run, classify_segment, language_runs, stitch

EN = "and this is what we have for the project"
ET = "ja see on nagu väga hea, et me oleme siin"


def _segs(*spans: tuple[float, float, str]) -> list[dict[str, object]]:
    return [{"start": start, "end": end, "text": text} for start, end, text in spans]


def test_classify_segment_by_function_words() -> None:
    assert classify_segment(EN) == "en"
    assert classify_segment(ET) == "et"
    assert classify_segment("Okei. Stsenaarium.") is None
    assert classify_segment("Just nii.") is None  # "just" is common Estonian too


def test_meeting_with_short_interjections_gives_three_runs() -> None:
    segments = _segs(
        (0, 60, ET),
        (60, 150, ET),
        (150, 160, ""),  # no words: takes the run before it
        (160, 900, EN),
        (900, 905, "jah, väga hea"),  # a 5 s Estonian interjection inside English
        (905, 2100, EN),
        (2100, 2600, ET),
    )
    assert language_runs(segments, min_island_s=30, min_run_s=60) == [
        Run("et", 0, 160),
        Run("en", 160, 2100),
        Run("et", 2100, 2600),
    ]


def test_short_english_run_stays_estonian() -> None:
    segments = _segs((0, 300, ET), (300, 345, EN), (345, 600, ET))
    assert language_runs(segments, min_island_s=30, min_run_s=60) == [Run("et", 0, 600)]


def test_all_english_is_one_run() -> None:
    # The leading blank is long enough to stand as its own run if it didn't take the first label.
    assert language_runs(_segs((0, 40, ""), (40, 200, EN)), min_island_s=30, min_run_s=60) == [Run("en", 0, 200)]


def test_all_estonian_or_unlabelled_is_one_estonian_run() -> None:
    assert language_runs(_segs((0, 70, ""), (70, 200, ET)), min_island_s=30, min_run_s=60) == [Run("et", 0, 200)]
    assert language_runs(_segs((0, 100, "Okei.")), min_island_s=30, min_run_s=60) == [Run("et", 0, 100)]


def test_stitch_takes_english_inside_runs_with_estonian_speakers() -> None:
    words = [{"start": 10.5, "end": 11.0, "word": "the"}]
    et = [
        {"start": 0.0, "end": 10.0, "text": "tere", "speaker": "SPEAKER_00"},
        {"start": 10.0, "end": 14.0, "text": "stsenaarium", "speaker": "SPEAKER_01"},
        {"start": 16.0, "end": 20.0, "text": "jah"},  # diarization left it unassigned
        {"start": 20.0, "end": 30.0, "text": "aitäh", "speaker": "SPEAKER_00"},
    ]
    en = [
        {"start": 4.0, "end": 9.0, "text": "outside the run"},
        {"start": 10.5, "end": 13.0, "text": "the scenario", "speaker": "SPEAKER_07", "words": words},
        {"start": 14.2, "end": 15.5, "text": "is"},  # overlaps no Estonian segment: nearest speaker, 0.2 s before
        {"start": 16.0, "end": 19.5, "text": "ready"},  # overlaps only the unassigned one: nearest speaker after
    ]
    out = stitch(et, en, [Run("et", 0, 10), Run("en", 10, 20), Run("et", 20, 30)])
    assert [(s["text"], s.get("speaker")) for s in out] == [
        ("tere", "SPEAKER_00"),
        ("the scenario", "SPEAKER_01"),
        ("is", "SPEAKER_01"),
        ("ready", "SPEAKER_00"),
        ("aitäh", "SPEAKER_00"),
    ]
    assert out[1]["words"] == words
