"""Transcribe autopilot: pick up inbox wavs, route each by detected language."""

from __future__ import annotations

import argparse
import fcntl
import filecmp
import gc
import json
import logging
import os
import re
import shutil
import subprocess  # nosec B404 - fixed ffmpeg argv
import sys
import time
import tomllib
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Callable, Mapping

from math import ceil

import numpy as np

from backend.components import FAILED_FOLDER_NAME, PROCESSED_FOLDER_NAME
from backend.exceptions import GPU_REQUIRED_MARKER, REQUIRE_GPU_ENV, GpuRequiredError
from backend.language_runs import language_runs, stitch
from backend.preprocess.io import inspect_audio

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("~/.config/stt-faster/autopilot.toml").expanduser()
REPO = Path(__file__).resolve().parents[1]
MANAGER = REPO / "scripts" / "transcribe_manager.py"
LOG_PATH = REPO / "logs" / "autopilot.log"
LOCK_PATH = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / "stt-autopilot.lock"  # nosec B108
STAGE_DIR = ".autopilot"
SAMPLE_RATE = 16_000
SHORT_WAV_SECONDS = 90.0
ROUTE_CODE_KEYS = {"et": "et_codes", "en-ja": "en_ja_codes"}
ENGLISH_ROUTE = "en"
CUT_PAD_SECONDS = 0.5


@dataclass(frozen=True)
class RouteConfig:
    name: str
    language: str
    variant: int
    diarize: bool = True
    num_speakers: int = 2
    preset: str | None = None


@dataclass(frozen=True)
class MixedConfig:
    english_preset: str = "large8gb"
    min_island_seconds: float = 30.0
    min_run_seconds: float = 60.0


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
    mixed: MixedConfig = MixedConfig()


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
        mixed=MixedConfig(**data.get("mixed", {})),
    )


def top_level_wavs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav")


def stable_wavs(folder: Path, now: float, stable_seconds: float) -> list[Path]:
    """Wavs whose mtime is at least ``stable_seconds`` old (the file finished arriving in the inbox)."""
    return [p for p in top_level_wavs(folder) if now - p.stat().st_mtime >= stable_seconds]


def slice_windows(duration: float, positions: tuple[float, ...], slice_seconds: float) -> list[tuple[float, float]]:
    """(start, length) per slice, centred on each position; a short wav is one whole-file slice."""
    if duration < SHORT_WAV_SECONDS:
        return [(0.0, duration)]
    return [
        (max(0.0, min(pos * duration - slice_seconds / 2, duration - slice_seconds)), slice_seconds)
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

    def __init__(self, model_name: str, select: Callable[[Any], tuple[str, str]] | None = None) -> None:
        self._model_name = model_name
        self._select = select
        self._model: Any = None

    def load(self) -> None:
        if self._model is None:
            from faster_whisper import WhisperModel

            from backend.model_config import ModelConfig
            from backend.model_loader import DeviceSelector

            device, compute = (self._select or DeviceSelector().select)(ModelConfig(model_id=self._model_name))
            LOGGER.info("Loading LID model %s on %s (%s)", self._model_name, device, compute)
            if device != "cuda":
                raise GpuRequiredError(f"LID model {self._model_name}", "device selection picked cpu")
            try:  # cache first: an online revision check on a slow link stalled a pass for 10 min
                self._model = WhisperModel(self._model_name, device=device, compute_type=compute, local_files_only=True)
            except Exception:
                self._model = WhisperModel(self._model_name, device=device, compute_type=compute)

    def __call__(self, audio: np.ndarray) -> tuple[str, float]:
        self.load()
        segments = max(1, ceil(len(audio) / (30 * SAMPLE_RATE)))
        lang, prob, _ranked = self._model.detect_language(audio=audio, language_detection_segments=segments)
        return lang, float(prob)

    def close(self) -> None:
        """Drop the model so its GPU memory is free before the route subprocesses run."""
        self._model = None
        gc.collect()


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


def decide(results: list[SliceResult], ja_codes: frozenset[str], min_prob: float) -> Decision:
    """Japanese on a slice majority with mean p ≥ min_prob → `en-ja`; a low-p Japanese majority or a Japanese half of
    the slices → both routes; a Japanese minority (or none) → `et`, as a slice majority is trusted.

    Audio LID calls accented English Estonian or Finnish, so it only picks out Japanese: the `et` pass finds English.
    """
    ja = [r for r in results if r.lang in ja_codes]
    if ja and 2 * len(ja) >= len(results):
        prob = sum(r.prob for r in ja) / len(ja)
        if len(ja) >= len(results) // 2 + 1 and prob >= min_prob:
            return Decision(("en-ja",), ja[0].lang, prob, both=False)
        return Decision(("et", "en-ja"), ja[0].lang, prob, both=True)
    lang = Counter(r.lang for r in results).most_common(1)[0][0]
    same = [r.prob for r in results if r.lang == lang]
    return Decision(("et",), lang, sum(same) / len(same), both=False)


Runner = Callable[[list[str], Path], int]
Cutter = Callable[[Path, Path, float, float], None]
Notifier = Callable[[str, str, str], None]


def unique_path(folder: Path, name: str) -> Path:
    """``folder/name``, or the first free ``<stem>-N<suffix>`` — never an existing file."""
    dest = folder / name
    stem, suffix = Path(name).stem, Path(name).suffix
    n = 0
    while dest.exists():
        n += 1
        dest = folder / f"{stem}-{n}{suffix}"
    if n:
        LOGGER.warning("%s exists in %s; using %s", name, folder, dest.name)
    return dest


def route_argv(route: RouteConfig, stage: Path, output_format: str = "both") -> list[str]:
    argv = [sys.executable, str(MANAGER), "process", str(stage), "--language", route.language]
    argv += [
        "--output-format",
        output_format,
        "--variant",
        str(route.variant),
        "--num-speakers",
        str(route.num_speakers),
    ]
    argv += ["--diarize" if route.diarize else "--no-diarize"]
    return argv + (["--preset", route.preset] if route.preset else [])


def run_subprocess(argv: list[str], log_path: Path, base_env: Mapping[str, str] = os.environ) -> int:
    """Runs a route with `STT_REQUIRE_GPU=1`: it raises GpuRequiredError instead of transcribing on the CPU."""
    env = {**base_env, REQUIRE_GPU_ENV: "1"}
    with log_path.open("w", encoding="utf-8") as log:
        return subprocess.run(  # nosec B603
            argv, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=env, check=False
        ).returncode


def ntfy_notifier(server: str, topic: str) -> Notifier:
    if not server.startswith(("https://", "http://")):
        raise ValueError(f"ntfy_server must be http(s): {server}")

    def notify(title: str, body: str, priority: str) -> None:
        request = urllib.request.Request(
            f"{server.rstrip('/')}/{topic}",
            data=body.encode("utf-8"),
            headers={"Title": title, "Priority": priority},
            method="POST",
        )
        try:
            urllib.request.urlopen(request, timeout=15).close()  # nosec B310 - scheme checked above
        except Exception as exc:
            LOGGER.warning("ntfy POST failed: %s", exc)

    return notify


def cut_wav(src: Path, dest: Path, start: float, length: float) -> None:
    command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(src)]
    try:
        subprocess.run([*command, "-c", "copy", str(dest)], check=True, capture_output=True)  # nosec B603 - fixed argv
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg cut of {src.name} at {start:.1f}s failed (exit {exc.returncode}): {stderr}"
        ) from exc


def _log_tail(path: Path, lines: int = 20) -> str:
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]) if path.is_file() else ""


def _link_or_copy(src: Path, dest: Path) -> None:
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def ingest(cfg: AutopilotConfig, now: float) -> None:
    for wav in top_level_wavs(cfg.inbox):
        if now - wav.stat().st_mtime < cfg.stable_seconds:
            LOGGER.info("%s still syncing; next pass", wav.name)
            continue
        dest = unique_path(cfg.input, wav.name)
        try:
            shutil.move(wav, dest)
        except OSError as exc:
            LOGGER.warning("ingest of %s failed (%s); next pass", wav.name, exc)
            continue
        LOGGER.info("ingested %s", dest.name)


def fail_wav(cfg: AutopilotConfig, wav: Path, report: str, notify: Notifier) -> None:
    failed = cfg.input / FAILED_FOLDER_NAME
    failed.mkdir(exist_ok=True)
    dest = unique_path(failed, wav.name)
    shutil.move(wav, dest)
    _report_failure(dest, wav.name, report, notify)


def _report_failure(dest: Path, name: str, report: str, notify: Notifier) -> None:
    """Write ``<dest stem>.error.log`` next to the failed wav's copy ``dest``, log it and notify once."""
    unique_path(dest.parent, f"{dest.stem}.error.log").write_text(report, encoding="utf-8")
    first = report.strip().splitlines()[0] if report.strip() else "unknown error"
    LOGGER.error("FAILED %s: %s", name, first)
    notify("stt autopilot FAILED", f"FAILED {name}: {first}", "high")


def deliver(cfg: AutopilotConfig, txt: Path, name: str) -> None:
    for folder in (cfg.inbox, cfg.archive):
        shutil.copy2(txt, unique_path(folder, name))


def remove_hold(hold: Path, remove: Callable[[Path], None] = shutil.rmtree) -> None:
    """Never raises: a Windows-side handle can block a drvfs rmdir for minutes; the next pass retries the removal."""
    try:
        remove(hold)
    except OSError as exc:
        try:
            left = sorted(p.name for p in hold.iterdir())
        except OSError:  # unreadable, or gone meanwhile
            left = []
        LOGGER.warning("%s: hold dir not removed (%s); left %s — the next pass retries", hold.name, exc, left)


def recover_orphans(
    cfg: AutopilotConfig, notify: Notifier, reason: str, remove: Callable[[Path], None] = shutil.rmtree
) -> None:
    """A hold dir left by a crash, kill or error mid-wav: deliver its finished route txts, fail the wav, remove it.

    A txt in a route's processed/ is finished and undelivered (moved there after the run; process_wav deletes a
    failed route's and each one it delivers). Salvaged names always carry the route suffix: the hold doesn't say
    how many routes were planned. A txt that can't be delivered goes to failed/: a broken inbox or archive must
    not raise here, or every later pass would stop at this hold. Any other OSError keeps that hold (and its wav)
    for the next pass and moves on to the next hold.
    """
    stage_root = cfg.input / STAGE_DIR
    if not stage_root.is_dir():
        return
    for hold in sorted(p for p in stage_root.iterdir() if p.is_dir()):
        try:
            _recover_hold(cfg, hold, notify, reason)
        except OSError as exc:
            LOGGER.warning("%s: recovery failed (%s); hold kept — the next pass retries", hold.name, exc)
            continue
        remove_hold(hold, remove)


def _recover_hold(cfg: AutopilotConfig, hold: Path, notify: Notifier, reason: str) -> None:
    notes = [reason]
    for txt in sorted(hold.glob(f"*/{PROCESSED_FOLDER_NAME}/*.txt")):
        name = f"{txt.stem}.{txt.parent.parent.name}.txt"
        try:
            deliver(cfg, txt, name)
        except OSError as exc:
            failed = cfg.input / FAILED_FOLDER_NAME
            failed.mkdir(exist_ok=True)
            shutil.move(txt, unique_path(failed, name))
            notes.append(f"{name}: delivery failed ({exc}); kept in failed/")
            continue
        txt.unlink()  # delivered: a kept hold must not salvage it a second time
        notes.append(f"salvaged {name} (delivered; no need to re-run that route)")
        LOGGER.warning("%s: salvaged %s from an unfinished wav", hold.name, name)
    for wav in top_level_wavs(hold):
        report = "\n".join(notes) + "\n"
        copy = _copy_in_failed(cfg, wav)
        if copy is None:
            fail_wav(cfg, wav, report, notify)
            continue
        LOGGER.warning("%s: %s already in failed/ as %s (the hold refused the move)", hold.name, wav.name, copy.name)
        if not (copy.parent / f"{copy.stem}.error.log").exists():  # the refused move raised before reporting
            _report_failure(copy, wav.name, report, notify)


def _copy_in_failed(cfg: AutopilotConfig, wav: Path) -> Path | None:
    """The copy an earlier pass's refused move left: ``failed/<stem>[-N]<suffix>`` with the same bytes."""
    failed = cfg.input / FAILED_FOLDER_NAME
    if not failed.is_dir():
        return None
    name = re.compile(rf"{re.escape(wav.stem)}(-\d+)?{re.escape(wav.suffix)}")
    size = wav.stat().st_size
    for p in sorted(failed.iterdir()):
        if name.fullmatch(p.name) and p.stat().st_size == size and filecmp.cmp(wav, p, shallow=False):
            return p
    return None


def _route_summary(log: Path, seconds: float) -> str:
    """Where each model ran and how fast, read from the route's own log — the early CPU/slow-GPU signal."""
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    whisper = re.search(r"Model loaded on (GPU|CPU)", text)
    diarize = re.search(r"Diarization pipeline on (GPU|CPU)", text)
    audio = re.search(r"Input duration: ([\d.]+) minutes", text)
    speed = f", {float(audio[1]) * 60 / seconds:.1f}x realtime" if audio and seconds > 0 else ""
    return (
        f"whisper on {whisper[1] if whisper else '?'}, diarization on {diarize[1] if diarize else '-'}, "
        f"{seconds / 60:.1f} min{speed}"
    )


def process_wav(
    cfg: AutopilotConfig,
    wav: Path,
    routes: tuple[str, ...],
    runner: Runner,
    notify: Notifier,
    remove: Callable[[Path], None] = shutil.rmtree,
    cut: Cutter = cut_wav,
) -> bool:
    stage_root = cfg.input / STAGE_DIR
    stage_root.mkdir(exist_ok=True)
    hold = unique_path(stage_root, wav.stem)  # an earlier hold for this stem may not have been removable yet
    hold.mkdir()
    held = hold / wav.name
    shutil.move(wav, held)
    errors: list[str] = []
    done: list[tuple[Path, str]] = []

    def run(route: RouteConfig, stage: Path, output_format: str = "both") -> tuple[int, Path]:
        log = hold / f"{route.name}.log"
        LOGGER.info("%s: running route %s", wav.name, route.name)
        started = time.monotonic()
        code = runner(route_argv(route, stage, output_format), log)
        summary = _route_summary(log, time.monotonic() - started)
        LOGGER.info("%s: route %s finished — %s", wav.name, route.name, summary)
        refused = _grep_marker(log)
        if refused:  # nothing delivered yet: the retry next pass can't duplicate a txt
            for txt, _name in done:  # a kill before the rmtree must not salvage what the retry redoes
                txt.unlink()
            shutil.move(held, unique_path(cfg.input, wav.name))  # untouched: the next pass retries it
            remove_hold(hold, remove)
            raise GpuRequiredError(f"{wav.name} route {route.name}", refused)
        return code, log

    for name in routes:
        stage = hold / name
        stage.mkdir()
        _link_or_copy(held, stage / f"{wav.stem}.wav")
        code, log = run(cfg.routes[name], stage)
        txt = stage / PROCESSED_FOLDER_NAME / f"{wav.stem}.txt"
        if code == 0 and txt.is_file():
            done.append((txt, name))
        else:
            txt.unlink(missing_ok=True)  # untrusted: recover_orphans must not salvage it
            errors.append(f"{name} exit {code}{'' if code else ', no txt'} — {_log_tail(log, 1)}\n{_log_tail(log)}\n")
    stitched = None
    if routes == ("et",) and done:
        stitched, error = _english_runs(cfg, held, done[0][0], run, cut)
        errors += [error] if error else []
    if stitched:  # delivered before the et txt is archived: a kill in between duplicates, never loses
        deliver(cfg, stitched, f"{wav.stem}.txt")
        LOGGER.info("%s: delivered %s.txt (stitched)", wav.name, wav.stem)
    for txt, name in done:
        if stitched:
            shutil.copy2(txt, unique_path(cfg.archive, f"{wav.stem}.{name}.txt"))
        else:
            delivered = f"{wav.stem}.txt" if len(routes) == 1 and not errors else f"{wav.stem}.{name}.txt"
            deliver(cfg, txt, delivered)
            LOGGER.info("%s: delivered %s", wav.name, delivered)
        txt.unlink()  # delivered: a kill before the rmtree must not salvage it a second time
    if errors:
        fail_wav(cfg, held, "\n".join(errors), notify)
    else:
        shutil.move(held, unique_path(cfg.archive, wav.name))
    remove_hold(hold, remove)
    return not errors


def _json_segments(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["segments"]


def _english_runs(
    cfg: AutopilotConfig,
    held: Path,
    et_txt: Path,
    run: Callable[[RouteConfig, Path, str], tuple[int, Path]],
    cut: Cutter,
) -> tuple[Path | None, str]:
    """The et transcript with its English runs re-transcribed in one English route run, as `<hold>/<stem>.txt`.

    (None, "") when the et JSON has no English run or can't be read; (None, report) when the English route fails.
    """
    stem = held.stem
    try:
        et = _json_segments(et_txt.with_suffix(".json"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOGGER.warning("%s: et JSON unreadable (%s); delivering the et txt", stem, exc)
        return None, ""
    runs = language_runs(et, cfg.mixed.min_island_seconds, cfg.mixed.min_run_seconds)
    LOGGER.info("%s: runs %s", stem, ", ".join(f"{r.lang} {r.start / 60:.1f}-{r.end / 60:.1f} min" for r in runs))
    starts = [max(0.0, r.start - CUT_PAD_SECONDS) for r in runs if r.lang == "en"]
    ends = [r.end + CUT_PAD_SECONDS for r in runs if r.lang == "en"]
    if not starts:
        return None, ""
    route = RouteConfig(ENGLISH_ROUTE, "en", cfg.routes["et"].variant, diarize=False, preset=cfg.mixed.english_preset)
    stage = held.parent / route.name
    stage.mkdir()
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        cut(held, stage / f"{stem}.en{i}.wav", start, end - start)
    code, log = run(route, stage, "json")
    if code:
        return None, f"{route.name} exit {code} — {_log_tail(log, 1)}\n{_log_tail(log)}\n"
    en: list[dict[str, Any]] = []
    try:
        for i, start in enumerate(starts):
            segments = _json_segments(stage / PROCESSED_FOLDER_NAME / f"{stem}.en{i}.json")
            en += [{**s, "start": s["start"] + start, "end": s["end"] + start} for s in segments]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"{route.name}: unreadable output ({exc})\n{_log_tail(log)}\n"
    from backend.transcribe import format_segments_as_text  # heavy import, needed only here

    out = held.parent / f"{stem}.txt"
    out.write_text(format_segments_as_text(stitch(et, en, runs)), encoding="utf-8")
    return out, ""


_REFUSAL = re.compile(rf"GpuRequiredError: {GPU_REQUIRED_MARKER}: (.*)")
_REFUSED = re.compile(rf"(.*) would run on the CPU \((.*)\); {REQUIRE_GPU_ENV}=1")


def _grep_marker(log: Path) -> str:
    """The refusal reason from a route log as `<what>: <why>` ("" when the route didn't refuse the CPU)."""
    found = _REFUSAL.findall(_log_tail(log, 400))
    if not found:
        return ""
    text = found[-1].strip()
    refused = _REFUSED.fullmatch(text)
    return f"{refused[1]}: {refused[2]}" if refused else text


def require_diarize_cuda(cfg: AutopilotConfig, cuda_available: Callable[[], bool] | None = None) -> None:
    """A diarizing route needs torch's CUDA too: refuse before whisper spends a full run on a file it can't finish."""
    if not any(route.diarize for route in cfg.routes.values()):
        return
    if cuda_available is None:
        import torch

        cuda_available = torch.cuda.is_available
    if not cuda_available():
        raise GpuRequiredError("diarization", "torch sees no CUDA device")


def run_pass(
    cfg: AutopilotConfig,
    *,
    detector: Detector,
    dry_run: bool,
    runner: Runner = run_subprocess,
    notify: Notifier | None = None,
    prepare: Callable[[], None] = lambda: None,
    release: Callable[[], None] = lambda: None,
    lock_path: Path = LOCK_PATH,
    now: Callable[[], float] = time.time,
    remove: Callable[[Path], None] = shutil.rmtree,
    cut: Cutter = cut_wav,
) -> int:
    send = notify or ntfy_notifier(cfg.ntfy_server, cfg.ntfy_topic)
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOGGER.info("previous pass still running")
            return 0
        missing = [p for p in (cfg.inbox, cfg.input, cfg.archive) if not p.is_dir()]
        if missing:
            LOGGER.error("Configured path(s) missing: %s", ", ".join(map(str, missing)))
            if not dry_run:
                send("stt autopilot FAILED", f"FAILED config: {', '.join(map(str, missing))} missing", "high")
            return 1
        if dry_run:
            wavs = stable_wavs(cfg.inbox, now(), cfg.stable_seconds)
            for wav in wavs:
                LOGGER.info("would ingest %s", wav.name)
            wavs += top_level_wavs(cfg.input)
        else:
            recover_orphans(cfg, send, "recovered from an interrupted pass", remove)
            ingest(cfg, now())
            wavs = top_level_wavs(cfg.input)
        if not wavs:
            return 0
        try:
            prepare()
        except Exception as exc:
            LOGGER.exception("GPU pre-check failed (diarization CUDA, LID model load)")
            if not dry_run:
                title = "stt autopilot STOPPED: no GPU" if isinstance(exc, GpuRequiredError) else "stt autopilot FAILED"
                send(title, f"FAILED pre-check: {exc}\nFiles stay in input/; the next pass retries.", "high")
            return 1
        decisions = [(wav, _detect(cfg, wav, detector)) for wav in wavs]
        release()
        if dry_run:
            return 0
        ok = True
        for wav, decision in decisions:
            if not wav.exists():
                LOGGER.warning("%s left input/ during the pass (manual run?); skipped", wav.name)
                continue
            try:
                ok = _route_wav(cfg, wav, decision, runner, send, remove, cut) and ok
            except GpuRequiredError as exc:
                LOGGER.error("STOPPED: %s — remaining files stay in input/ for the next pass", exc)
                send("stt autopilot STOPPED: no GPU", f"{exc}\nPass stopped; files stay in input/.", "urgent")
                return 1
            except Exception as exc:
                LOGGER.exception("%s: pass error", wav.name)
                recover_orphans(cfg, send, f"pass error: {exc}", remove)
                ok = False
        return 0 if ok else 1


def _route_wav(
    cfg: AutopilotConfig,
    wav: Path,
    decision: Decision | str,
    runner: Runner,
    send: Notifier,
    remove: Callable[[Path], None] = shutil.rmtree,
    cut: Cutter = cut_wav,
) -> bool:
    if isinstance(decision, str):
        fail_wav(cfg, wav, decision, send)
        return False
    if decision.both:
        send(
            "stt autopilot BOTH ROUTES", f"BOTH ROUTES {wav.name} (top: {decision.lang} {decision.prob:.2f})", "default"
        )
    return process_wav(cfg, wav, decision.routes, runner, send, remove, cut)


def _detect(cfg: AutopilotConfig, wav: Path, detector: Detector) -> Decision | str:
    """The route decision, or the error report when the wav can't be read."""
    try:
        results = detector(wav)
    except Exception as exc:
        return f"detect failed: {exc}\n"
    for r in results:
        LOGGER.info("  %s  slice @%6.0fs  %s %.2f", wav.name, r.start, r.lang, r.prob)
    ja_codes = frozenset(code for code, route in cfg.code_routes.items() if route == "en-ja") - {"en"}
    decision = decide(results, ja_codes, cfg.min_prob)
    flag = "  [REVIEW]" if decision.both else ""
    LOGGER.info("%s → %s (top: %s %.2f)%s", wav.name, " + ".join(decision.routes), decision.lang, decision.prob, flag)
    return decision


def cmd_autopilot(args: argparse.Namespace) -> int:
    from backend.config import HF_CACHE_DIR

    os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
    os.environ.setdefault("HF_HUB_CACHE", str(Path(HF_CACHE_DIR) / "hub"))
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    cfg = load_config(Path(args.config))
    scorer = WhisperScorer(cfg.model)
    detector = make_detector(cfg, scorer)

    def prepare() -> None:
        require_diarize_cuda(cfg)
        scorer.load()

    return run_pass(cfg, detector=detector, dry_run=args.dry_run, prepare=prepare, release=scorer.close)


_PROGRESS = re.compile(r"⌛ Transcription progress: ([\d.]+)/([\d.]+) min .*elapsed ([\d.]+) min")


def _minutes(path: Path, duration: Callable[[Path], float]) -> float | None:
    try:
        return duration(path) / 60
    except Exception:
        return None


def status_lines(cfg: AutopilotConfig, duration: Callable[[Path], float] = wav_duration) -> list[str]:
    """Where a pass stands: the file running now (route + its latest progress), then the queue."""
    lines: list[str] = []
    remaining, speed = 0.0, None
    stage_root = cfg.input / STAGE_DIR
    holds: list[Path] = []
    for hold in sorted(p for p in stage_root.iterdir() if p.is_dir()) if stage_root.is_dir() else []:
        try:
            logs = sorted(hold.glob("*.log"), key=lambda p: p.stat().st_mtime)
            wavs = top_level_wavs(hold)
            text = _log_tail(logs[-1], 400) if logs else ""
        except FileNotFoundError:  # the file finished between listing and reading
            continue
        if not wavs:  # a finished wav's hold that wasn't removed: nothing runs there
            continue
        holds.append(hold)
        total = _minutes(wavs[0], duration)
        lines.append(f"NOW     {hold.name}  ({total or 0:.1f} min audio)  route {logs[-1].stem if logs else '?'}")
        found = _PROGRESS.findall(text)
        if found:
            done, of, elapsed = (float(x) for x in found[-1])
            speed = done / elapsed if elapsed else None
            lines.append(f"        transcribed {done:.1f}/{of:.1f} min ({done / of:.0%}) in {elapsed:.1f} min")
            remaining += of - done
        last = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "(no output yet)")
        lines.append(f"        last: {last[:110]}")
    queue = [
        (w, where)
        for folder, where in ((cfg.input, "ingested"), (cfg.inbox, "in inbox"))
        if folder.is_dir()
        for w in top_level_wavs(folder)
    ]
    for i, (wav, where) in enumerate(queue, start=1):
        mins = _minutes(wav, duration)
        remaining += mins or 0
        lines.append(f"QUEUED  {i}. {wav.name}  ({f'{mins:.1f} min' if mins is not None else '? min'}, {where})")
    if not holds and not queue:
        lines.append("Idle: nothing running, nothing queued.")
    eta = f"; transcription ETA ~{remaining / speed:.0f} min at the current speed" if speed else ""
    lines.append(f"Remaining audio: {remaining:.1f} min in {len(holds) + len(queue)} file(s){eta}")
    results = re.compile(r"finished —|delivered|FAILED|STOPPED")
    recent = [line for line in _log_tail(LOG_PATH, 300).splitlines() if results.search(line)]
    if recent:
        lines += ["", "Recent results:", *(f"  {line[:140]}" for line in recent[-6:])]
    return lines


def cmd_autopilot_status(args: argparse.Namespace) -> int:
    sys.stdout.write("\n".join(status_lines(load_config(Path(args.config)))) + "\n")
    return 0
