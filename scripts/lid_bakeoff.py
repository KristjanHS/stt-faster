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
from pathlib import Path

from backend.autopilot import (
    DEFAULT_CONFIG_PATH,
    REPO,
    AutopilotConfig,
    MixedConfig,
    load_config,
    route_argv,
    run_subprocess,
    wav_duration,
)
from backend.components import PROCESSED_FOLDER_NAME
from backend.language_runs import Run, Segment, language_runs

LOGGER = logging.getLogger("lid_bakeoff")
CACHE = REPO / "logs" / "lid_bakeoff"
EDGE_TRIM_S = 30.0
MIN_CORRECT = 0.9
FALSE_JA_CAP_S = 30.0
NO_LABEL = "-"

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


def approaches(mixed: MixedConfig) -> dict[str, Approach]:
    return {"a": lambda _wav, et: language_runs(et, mixed.min_island_seconds, mixed.min_run_seconds)}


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
