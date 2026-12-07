"""Transcribe autopilot: pick up inbox wavs, route each by detected language."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess  # nosec B404 - fixed ffmpeg argv
import time
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from backend.preprocess.io import inspect_audio

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("~/.config/stt-faster/autopilot.toml").expanduser()
LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "autopilot.log"
SAMPLE_RATE = 16_000
SHORT_WAV_SECONDS = 90.0
REVIEW_PROB = 0.7
ROUTE_CODE_KEYS = {"et": "et_codes", "en-ja": "en_ja_codes"}


@dataclass(frozen=True)
class RouteConfig:
    name: str
    language: str
    variant: int
    diarize: bool = True
    num_speakers: int = 2
    preset: str | None = None


@dataclass(frozen=True)
class AutopilotConfig:
    inbox: Path
    input: Path
    archive: Path
    stable_seconds: float
    model: str
    slice_seconds: float
    slice_positions: tuple[float, ...]
    min_prob: float
    code_routes: dict[str, str]
    routes: dict[str, RouteConfig]
    ntfy_server: str
    ntfy_topic: str


def load_config(path: Path) -> AutopilotConfig:
    data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    paths, detect = data["paths"], data.get("detect", {})
    routes = {name: RouteConfig(name=name, **raw) for name, raw in data["route"].items()}
    code_routes = {
        code: route for route, key in ROUTE_CODE_KEYS.items() if route in routes for code in detect.get(key, [])
    }
    return AutopilotConfig(
        inbox=Path(paths["inbox"]),
        input=Path(paths["input"]),
        archive=Path(paths["archive"]),
        stable_seconds=float(data.get("ingest", {}).get("stable_seconds", 120)),
        model=detect.get("model", "small"),
        slice_seconds=float(detect.get("slice_seconds", 30)),
        slice_positions=tuple(detect.get("slice_positions", (0.25, 0.5, 0.75))),
        min_prob=float(detect.get("min_prob", 0.5)),
        code_routes=code_routes,
        routes=routes,
        ntfy_server=data["notify"]["ntfy_server"],
        ntfy_topic=data["notify"]["ntfy_topic"],
    )


def top_level_wavs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav")


def stable_wavs(folder: Path, now: float, stable_seconds: float) -> list[Path]:
    """Wavs whose mtime is at least ``stable_seconds`` old (inbox finished syncing)."""
    return [p for p in top_level_wavs(folder) if now - p.stat().st_mtime >= stable_seconds]


def slice_windows(duration: float, positions: tuple[float, ...], slice_seconds: float) -> list[tuple[float, float]]:
    """(start, length) per slice, centred on each position; a short wav is one whole-file slice."""
    if duration < SHORT_WAV_SECONDS:
        return [(0.0, duration)]
    return [
        (min(max(0.0, pos * duration - slice_seconds / 2), duration - slice_seconds), slice_seconds)
        for pos in positions
    ]


def read_slice(path: Path, start: float, length: float) -> np.ndarray:
    """16 kHz mono float32 for one window; ffmpeg seeks, so the whole file is never decoded."""
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(path)]
    command += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout  # nosec B603 - fixed argv
    return np.frombuffer(raw, dtype=np.float32)


def wav_duration(path: Path) -> float:
    duration = inspect_audio(path).duration
    if duration is None:
        raise ValueError(f"ffprobe reported no duration for {path}")
    return duration


@dataclass(frozen=True)
class SliceResult:
    start: float
    lang: str
    prob: float


@dataclass(frozen=True)
class Decision:
    routes: tuple[str, ...]
    lang: str
    prob: float
    both: bool


Scorer = Callable[[np.ndarray], tuple[str, float]]
Detector = Callable[[Path], list[SliceResult]]


class WhisperScorer:
    """Unrestricted Whisper LID; the model loads on first use and is reused across slices."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None

    def __call__(self, audio: np.ndarray) -> tuple[str, float]:
        if self._model is None:
            from faster_whisper import WhisperModel

            from backend.model_config import ModelConfig
            from backend.model_loader import DeviceSelector

            device, compute = DeviceSelector().select(ModelConfig(model_id=self._model_name))
            LOGGER.info("Loading LID model %s on %s (%s)", self._model_name, device, compute)
            self._model = WhisperModel(self._model_name, device=device, compute_type=compute)
        lang, prob, _ranked = self._model.detect_language(audio=audio)
        return lang, float(prob)


def make_detector(
    cfg: AutopilotConfig,
    scorer: Scorer,
    reader: Callable[[Path, float, float], np.ndarray] = read_slice,
    duration: Callable[[Path], float] = wav_duration,
) -> Detector:
    def detect(path: Path) -> list[SliceResult]:
        windows = slice_windows(duration(path), cfg.slice_positions, cfg.slice_seconds)
        return [SliceResult(start, *scorer(reader(path, start, length))) for start, length in windows]

    return detect


def decide(
    results: list[SliceResult], code_routes: dict[str, str], all_routes: tuple[str, ...], min_prob: float
) -> Decision:
    """Majority of slices on one route with mean p ≥ min_prob → that route; else every route."""
    votes = Counter(code_routes[r.lang] for r in results if r.lang in code_routes)
    if votes:
        route, count = votes.most_common(1)[0]
        if count >= len(results) // 2 + 1:
            agreeing = [r for r in results if code_routes.get(r.lang) == route]
            lang = Counter(r.lang for r in agreeing).most_common(1)[0][0]
            prob = sum(r.prob for r in agreeing) / len(agreeing)
            if prob >= min_prob:
                return Decision((route,), lang, prob, both=False)
            return Decision(all_routes, lang, prob, both=True)
    lang = Counter(r.lang for r in results).most_common(1)[0][0]
    same = [r.prob for r in results if r.lang == lang]
    return Decision(all_routes, lang, sum(same) / len(same), both=True)


def run_pass(cfg: AutopilotConfig, *, detector: Detector, dry_run: bool, now: Callable[[], float] = time.time) -> int:
    missing = [p for p in (cfg.inbox, cfg.input, cfg.archive) if not p.is_dir()]
    if missing:
        LOGGER.error("Configured path(s) missing: %s", ", ".join(map(str, missing)))
        return 1
    if not dry_run:
        LOGGER.error("Only --dry-run is implemented")
        return 2
    incoming = stable_wavs(cfg.inbox, now(), cfg.stable_seconds)
    for wav in incoming:
        LOGGER.info("would ingest %s", wav.name)
    all_routes = tuple(cfg.routes)
    for wav in [*incoming, *top_level_wavs(cfg.input)]:
        results = detector(wav)
        for r in results:
            LOGGER.info("  %s  slice @%6.0fs  %s %.2f", wav.name, r.start, r.lang, r.prob)
        decision = decide(results, cfg.code_routes, all_routes, cfg.min_prob)
        flag = "  [REVIEW]" if decision.both or decision.prob < REVIEW_PROB else ""
        LOGGER.info(
            "%s → %s (top: %s %.2f)%s", wav.name, " + ".join(decision.routes), decision.lang, decision.prob, flag
        )
    return 0


def cmd_autopilot(args: argparse.Namespace) -> int:
    from backend.config import HF_CACHE_DIR

    os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
    os.environ.setdefault("HF_HUB_CACHE", str(Path(HF_CACHE_DIR) / "hub"))
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    cfg = load_config(Path(args.config))
    detector = make_detector(cfg, WhisperScorer(cfg.model))
    return run_pass(cfg, detector=detector, dry_run=args.dry_run)
