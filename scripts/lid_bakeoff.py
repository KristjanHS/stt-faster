"""LID bake-off: score an approach's language runs against hand-labelled spans.

Rule and approaches: docs/plans/2026-12-09-language-modes.md Stage 1. Truth TOMLs and the et-pass cache stay untracked.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import tomllib
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np

from backend.autopilot import (
    DEFAULT_CONFIG_PATH,
    REPO,
    AutopilotConfig,
    MixedConfig,
    load_config,
    read_slice,
    route_argv,
    run_subprocess,
    wav_duration,
)
from backend.components import PROCESSED_FOLDER_NAME
from backend.language_runs import ET_WORDS, _WORD, Run, Segment, _absorb_islands, _merge, language_runs

LOGGER = logging.getLogger("lid_bakeoff")
CACHE = REPO / "logs" / "lid_bakeoff"
EDGE_TRIM_S = 30.0
MIN_CORRECT = 0.9
FALSE_JA_CAP_S = 30.0
NO_LABEL = "-"
WINDOW_S = 30.0
MIN_SPEECH_SHARE = 0.15
RUN_JA_PROB = 0.5
LID_MODEL = "Systran/faster-whisper-large-v3"
LID_LANGUAGES = ("et", "en", "ja")
GIBBERISH_LOGPROB = -0.8
MIN_ET_WORD_SHARE = 0.05
MIN_STRETCH_S = 30.0

Approach = Callable[[Path, Sequence[Segment]], list[Run]]
Runner = Callable[[list[str], Path], int]


@dataclass(frozen=True)
class Truth:
    wav: Path
    spans: list[Run]
    fully_labelled: bool


@dataclass(frozen=True)
class SpanScore:
    span: Run
    seconds: dict[str, float]

    @property
    def majority(self) -> str:
        return max(self.seconds, key=lambda label: self.seconds[label])

    @property
    def correct(self) -> float:
        return self.seconds.get(self.span.lang, 0.0) / (self.span.end - self.span.start)

    @property
    def ok(self) -> bool:
        return self.majority == self.span.lang and (self.span.lang not in ("et", "en") or self.correct >= MIN_CORRECT)


@dataclass(frozen=True)
class FileScore:
    spans: list[SpanScore]
    false_ja_s: float | None  # None: truth not fully labelled, so `ja` outside its spans may be real

    @property
    def passed(self) -> bool:
        return all(s.ok for s in self.spans) and (self.false_ja_s is None or self.false_ja_s <= FALSE_JA_CAP_S)

    def confusion(self) -> dict[tuple[str, str], float]:
        out: dict[tuple[str, str], float] = defaultdict(float)
        for score in self.spans:
            for label, seconds in score.seconds.items():
                out[score.span.lang, label] += seconds
        return dict(out)

    def recall(self) -> dict[str, tuple[float, float]]:
        """Truth language -> (correct seconds, labelled seconds)."""
        out: dict[str, tuple[float, float]] = {}
        for (truth, label), seconds in self.confusion().items():
            hit, total = out.get(truth, (0.0, 0.0))
            out[truth] = (hit + (seconds if label == truth else 0.0), total + seconds)
        return out


def parse_time(text: str) -> float:
    """``"33:00"`` or ``"1:05:30"`` to seconds."""
    seconds = 0.0
    for part in text.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def load_truth(path: Path, duration: Callable[[Path], float] = wav_duration) -> Truth:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    wav = Path(data["wav"])
    spans = [
        Run(s["lang"], parse_time(s["start"]), duration(wav) if s["end"] == "end" else parse_time(s["end"]))
        for s in data["span"]
    ]
    return Truth(wav, spans, bool(data.get("fully_labelled", False)))


def _overlap(a: Run, b: Run) -> float:
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def trim(span: Run, edge: float = EDGE_TRIM_S) -> Run | None:
    start, end = span.start + edge, span.end - edge
    return Run(span.lang, start, end) if end > start else None


def span_seconds(span: Run, runs: Sequence[Run]) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for run in runs:
        if seconds := _overlap(span, run):
            out[run.lang] += seconds
    gap = span.end - span.start - sum(out.values())
    if gap > 1e-6:
        out[NO_LABEL] += gap
    return dict(out)


def false_ja_seconds(runs: Sequence[Run], spans: Sequence[Run]) -> float:
    ja = [s for s in spans if s.lang == "ja"]
    return sum(r.end - r.start - sum(_overlap(r, s) for s in ja) for r in runs if r.lang == "ja")


def score_file(runs: Sequence[Run], truth: Truth) -> FileScore:
    trimmed = [t for s in truth.spans if (t := trim(s)) is not None]
    false_ja = false_ja_seconds(runs, truth.spans) if truth.fully_labelled else None
    return FileScore([SpanScore(s, span_seconds(s, runs)) for s in trimmed], false_ja)


_RUN = re.compile(r"(\w+) ([\d.]+)-([\d.]+) min")


def runs_from_log(text: str, stem: str) -> list[Run]:
    """The last ``<stem>: runs …`` line autopilot logged, as runs."""
    marker = f"{stem}: runs "
    lines = [line.split(marker, 1)[1] for line in text.splitlines() if marker in line]
    if not lines:
        raise ValueError(f"no runs line for {stem}")
    return [Run(lang, float(a) * 60, float(b) * 60) for lang, a, b in _RUN.findall(lines[-1])]


def et_segments(wav: Path, cfg: AutopilotConfig, runner: Runner = run_subprocess, cache: Path = CACHE) -> list[Segment]:
    """The et route's segments for ``wav``, from ``cache/<stem>/`` or a real et pass written there."""
    stage = cache / wav.stem
    out = stage / PROCESSED_FOLDER_NAME / f"{wav.stem}.json"
    if not out.is_file():
        stage.mkdir(parents=True, exist_ok=True)
        link = stage / wav.name
        if not link.exists():
            link.symlink_to(wav)
        started = time.monotonic()
        code = runner(route_argv(cfg.routes["et"], stage, "json"), stage / "et.log")
        if code or not out.is_file():
            raise RuntimeError(f"et pass failed (exit {code}); see {stage / 'et.log'}")
        LOGGER.info("%s: et pass %.1f min", wav.stem, (time.monotonic() - started) / 60)
    return json.loads(out.read_text(encoding="utf-8"))["segments"]


def smooth(runs: Sequence[Run], min_island_s: float, min_run_s: float) -> list[Run]:
    """Production smoothing over any label set: islands join their longer neighbour, short non-et runs become et."""
    absorbed = _absorb_islands(_merge(list(runs)), min_island_s)
    short = [Run("et", r.start, r.end) if r.lang != "et" and r.end - r.start < min_run_s else r for r in absorbed]
    return _merge(short)


def run_windows(run: Run, size: float = WINDOW_S) -> list[tuple[float, float]]:
    """(start, length) windows tiling ``run``; the last one may be shorter."""
    starts = [run.start + i * size for i in range(ceil((run.end - run.start) / size))]
    return [(start, min(size, run.end - start)) for start in starts]


def relabel(
    runs: Sequence[Run], probs: dict[float, dict[str, float] | None], min_island_s: float, min_run_s: float
) -> tuple[list[Run], list[Run]]:
    """(window-level, run-level) relabelling of the et runs by audio LID; ``probs[start]`` None = window skipped.

    Window-level: a window whose top language is ``ja`` becomes ``ja``. Run-level: an et run whose mean ``ja`` prob
    over its scored windows exceeds ``RUN_JA_PROB`` becomes ``ja``. Both then take the same smoothing.
    """
    window: list[Run] = []
    whole: list[Run] = []
    for run in runs:
        if run.lang != "et":
            window.append(run)
            whole.append(run)
            continue
        scored = [(start, length, probs[start]) for start, length in run_windows(run)]
        for start, length, p in scored:
            top = max(p.items(), key=lambda item: item[1])[0] if p else "et"
            window.append(Run("ja" if top == "ja" else "et", start, start + length))
        ja = [p["ja"] for _start, _length, p in scored if p]
        whole.append(Run("ja" if ja and sum(ja) / len(ja) > RUN_JA_PROB else "et", run.start, run.end))
    return smooth(window, min_island_s, min_run_s), smooth(whole, min_island_s, min_run_s)


class RestrictedLid:
    """large-v3 language ID ranked over ``languages`` only, probabilities renormalised over that set."""

    def __init__(self, model_id: str = LID_MODEL, languages: tuple[str, ...] = LID_LANGUAGES) -> None:
        self._model_id = model_id
        self._languages = languages
        self._model: Any = None

    def __call__(self, audio: np.ndarray) -> dict[str, float]:
        if self._model is None:
            from faster_whisper import WhisperModel

            from backend.transcribe import restrict_languages

            try:
                model = WhisperModel(self._model_id, device="cuda", compute_type="float16", local_files_only=True)
            except Exception:
                model = WhisperModel(self._model_id, device="cuda", compute_type="float16")
            self._model = restrict_languages(model, self._languages)
        _lang, _prob, ranked = self._model.detect_language(audio=audio, language_detection_segments=1)
        total = sum(prob for _code, prob in ranked)
        return {code: prob / total for code, prob in ranked}


def speech_share(audio: np.ndarray) -> float:
    from faster_whisper.vad import get_speech_timestamps

    if not len(audio):
        return 0.0
    return sum(ts["end"] - ts["start"] for ts in get_speech_timestamps(audio)) / len(audio)


def window_probs(
    wav: Path,
    runs: Sequence[Run],
    scorer: Callable[[np.ndarray], dict[str, float]],
    reader: Callable[[Path, float, float], np.ndarray] = read_slice,
    share: Callable[[np.ndarray], float] = speech_share,
) -> dict[float, dict[str, float] | None]:
    """Audio LID per window of every et run; None where speech covers under ``MIN_SPEECH_SHARE`` of the window."""
    out: dict[float, dict[str, float] | None] = {}
    for run in runs:
        if run.lang != "et":
            continue
        for start, length in run_windows(run):
            audio = reader(wav, start, length)
            out[start] = scorer(audio) if share(audio) >= MIN_SPEECH_SHARE else None
    return out


def window_runs(
    probs: dict[float, dict[str, float] | None], end: float, min_island_s: float, min_run_s: float
) -> list[Run]:
    """Top language per window (a skipped window takes the one before it, ``et`` at the start), smoothed."""
    starts = sorted(probs)
    runs: list[Run] = []
    label = "et"
    for start, next_start in zip(starts, [*starts[1:], end], strict=True):
        p = probs[start]
        label = max(p.items(), key=lambda item: item[1])[0] if p else label
        runs.append(Run(label, start, next_start))
    return smooth(runs, min_island_s, min_run_s)


def _cached_window_probs(
    wav: Path, runs: Sequence[Run], name: str = "b_windows.json", cache: Path = CACHE
) -> dict[float, dict[str, float] | None]:
    path = cache / wav.stem / name
    if path.is_file():
        return {float(start): p for start, p in json.loads(path.read_text(encoding="utf-8")).items()}
    probs = window_probs(wav, runs, RestrictedLid())
    path.write_text(json.dumps({str(start): p for start, p in probs.items()}), encoding="utf-8")
    return probs


def non_estonian(segment: Segment) -> bool:
    words = _WORD.findall(segment["text"].lower())
    share = sum(word in ET_WORDS for word in words) / len(words) if words else 0.0
    return segment["avg_logprob"] < GIBBERISH_LOGPROB or share < MIN_ET_WORD_SHARE


def flagged_stretches(segments: Sequence[Segment], runs: Sequence[Run], min_s: float = MIN_STRETCH_S) -> list[Run]:
    """Consecutive non-Estonian segments merged within one et run, kept when at least ``min_s`` long."""
    et_runs = [r for r in runs if r.lang == "et"]
    stretches: list[tuple[int, float, float]] = []
    previous_flagged = False
    for segment in segments:
        mid = (segment["start"] + segment["end"]) / 2
        host = next((i for i, r in enumerate(et_runs) if r.start <= mid <= r.end), None)
        if host is None or not non_estonian(segment):
            previous_flagged = False
            continue
        if previous_flagged and stretches[-1][0] == host:
            stretches[-1] = (host, stretches[-1][1], segment["end"])
        else:
            stretches.append((host, segment["start"], segment["end"]))
        previous_flagged = True
    return [Run("et", start, end) for _host, start, end in stretches if end - start >= min_s]


def stretch_lang(probs: dict[float, dict[str, float] | None]) -> str:
    """``en`` or ``ja`` by summed window probability; ``et`` when no window had speech to score."""
    scored = [p for p in probs.values() if p]
    if not scored:
        return "et"
    return max(("en", "ja"), key=lambda lang: sum(p[lang] for p in scored))


def overlay(runs: Sequence[Run], labelled: Sequence[Run], min_island_s: float, min_run_s: float) -> list[Run]:
    """``runs`` with each et run split around the ``labelled`` stretches inside it, then smoothed."""
    pieces: list[Run] = []
    for run in runs:
        if run.lang != "et":
            pieces.append(run)
            continue
        cursor = run.start
        for stretch in sorted(
            (x for x in labelled if run.start <= x.start and x.end <= run.end), key=lambda x: x.start
        ):
            if stretch.start > cursor:
                pieces.append(Run("et", cursor, stretch.start))
            pieces.append(stretch)
            cursor = stretch.end
        if cursor < run.end:
            pieces.append(Run("et", cursor, run.end))
    return smooth(pieces, min_island_s, min_run_s)


def _cached_stretch_langs(wav: Path, stretches: Sequence[Run], cache: Path = CACHE) -> list[str]:
    path = cache / wav.stem / "c_stretches.json"
    known: dict[str, str] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    scorer: RestrictedLid | None = None
    for stretch in stretches:
        key = f"{stretch.start}:{stretch.end}"
        if key not in known:
            scorer = scorer or RestrictedLid(languages=("en", "ja"))
            known[key] = stretch_lang(window_probs(wav, [stretch], scorer))
    path.write_text(json.dumps(known), encoding="utf-8")
    return [known[f"{s.start}:{s.end}"] for s in stretches]


def approaches(mixed: MixedConfig) -> dict[str, Approach]:
    island, min_run = mixed.min_island_seconds, mixed.min_run_seconds

    def text_runs(et: Sequence[Segment]) -> list[Run]:
        return language_runs(et, island, min_run)

    def b(wav: Path, et: Sequence[Segment], level: int) -> list[Run]:
        runs = text_runs(et)
        return relabel(runs, _cached_window_probs(wav, runs), island, min_run)[level]

    def c(wav: Path, et: Sequence[Segment]) -> list[Run]:
        runs = text_runs(et)
        stretches = flagged_stretches(et, runs)
        langs = _cached_stretch_langs(wav, stretches)
        LOGGER.info("%s: %d flagged stretches %s", wav.stem, len(stretches), langs)
        labelled = [Run(lang, s.start, s.end) for s, lang in zip(stretches, langs, strict=True)]
        return overlay(runs, labelled, island, min_run)

    def e(wav: Path, et: Sequence[Segment]) -> list[Run]:
        whole = Run("et", 0.0, et[-1]["end"])
        return window_runs(_cached_window_probs(wav, [whole], "e_windows.json"), whole.end, island, min_run)

    return {
        "a": lambda _wav, et: text_runs(et),
        "e": e,
        "c": c,
        "b": lambda wav, et: b(wav, et, 0),
        "b-run": lambda wav, et: b(wav, et, 1),
    }


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def report_lines(name: str, label: str, runs: Sequence[Run], score: FileScore, runtime: float) -> list[str]:
    lines = [f"== {name} — {label} — {'PASS' if score.passed else 'FAIL'} ({runtime:.1f} s)"]
    lines.append("  runs: " + ", ".join(f"{r.lang} {_clock(r.start)}-{_clock(r.end)}" for r in runs))
    for s in score.spans:
        lines.append(
            f"  span {s.span.lang} {_clock(s.span.start)}-{_clock(s.span.end)}: majority {s.majority},"
            f" {s.correct:.1%} correct — {'ok' if s.ok else 'FAIL'}"
        )
    for lang, (hit, total) in sorted(score.recall().items()):
        lines.append(f"  recall {lang}: {hit:.0f}/{total:.0f} s")
    for (truth, label), seconds in sorted(score.confusion().items()):
        lines.append(f"  confusion {truth}->{label}: {seconds:.0f} s")
    if score.false_ja_s is not None:
        lines.append(f"  false ja: {score.false_ja_s:.0f} s (cap {FALSE_JA_CAP_S:.0f})")
    return lines


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", nargs="+", type=Path, help="Truth TOMLs (data/lid_truth/<stem>.toml)")
    parser.add_argument("--approach", default="a", help="Approach to score (default: a)")
    parser.add_argument("--runs-from-log", type=Path, help="Score the runs autopilot logged here instead")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Autopilot TOML (et route, mixed)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    CACHE.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(CACHE / "report.log", encoding="utf-8")],
    )
    from backend.config import HF_CACHE_DIR

    os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
    os.environ.setdefault("HF_HUB_CACHE", str(Path(HF_CACHE_DIR) / "hub"))
    cfg = load_config(args.config)
    log_text = args.runs_from_log.read_text(encoding="utf-8") if args.runs_from_log else None
    label = f"log {args.runs_from_log.name}" if args.runs_from_log else f"approach {args.approach}"
    approach = approaches(cfg.mixed)[args.approach]
    passed = True
    for path in args.truth:
        truth = load_truth(path)
        started = time.monotonic()
        if log_text is not None:
            runs = runs_from_log(log_text, truth.wav.stem)
        else:
            et = et_segments(truth.wav, cfg)
            started = time.monotonic()
            runs = approach(truth.wav, et)
        score = score_file(runs, truth)
        passed &= score.passed
        for line in report_lines(path.stem, label, runs, score, time.monotonic() - started):
            LOGGER.info("%s", line)
    LOGGER.info("OVERALL %s: %s", label, "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
