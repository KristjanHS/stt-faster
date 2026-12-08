"""Unit tests for backend.autopilot (config, ingest stability, slicing, vote, dry-run pass)."""

from __future__ import annotations

import fcntl
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend.autopilot import (
    AutopilotConfig,
    SliceResult,
    WhisperScorer,
    _grep_marker,
    _route_summary,
    run_subprocess,
    status_lines,
    decide,
    load_config,
    make_detector,
    run_pass,
    slice_windows,
    stable_wavs,
)
from backend.components import FolderScanner
from backend.exceptions import GpuRequiredError
from scripts.transcribe_manager import create_parser

EXAMPLE = Path(__file__).resolve().parents[2] / "scripts" / "autopilot.example.toml"
CODES = {"et": "et", "fi": "et", "en": "en-ja", "ja": "en-ja"}
BOTH = ("et", "en-ja")


def _cfg(tmp: Path) -> AutopilotConfig:
    for name in ("inbox", "input", "archive"):
        (tmp / name).mkdir()
    cfg = load_config(EXAMPLE)
    return replace(cfg, inbox=tmp / "inbox", input=tmp / "input", archive=tmp / "archive")


def _touch(path: Path, mtime: float) -> Path:
    path.write_bytes(b"x")
    os.utime(path, (mtime, mtime))
    return path


def _r(lang: str, prob: float = 0.9) -> SliceResult:
    return SliceResult(0.0, lang, prob)


def test_example_config_loads_routes_and_code_map() -> None:
    cfg = load_config(EXAMPLE)
    assert cfg.code_routes == CODES
    assert cfg.routes["en-ja"].preset == "large8gb"
    assert cfg.routes["et"].preset is None
    assert cfg.slice_positions == (0.25, 0.5, 0.75)


def test_stable_wavs_skips_fresh_and_non_wav(tmp_path: Path) -> None:
    now = 10_000.0
    old = _touch(tmp_path / "old.WAV", now - 121)
    _touch(tmp_path / "fresh.wav", now - 30)
    _touch(tmp_path / "notes.txt", now - 500)
    (tmp_path / "sub").mkdir()
    _touch(tmp_path / "sub" / "nested.wav", now - 500)
    assert stable_wavs(tmp_path, now, 120) == [old]


def test_slice_windows_centred_and_clamped() -> None:
    assert slice_windows(1000.0, (0.25, 0.5, 0.75), 30) == [(235.0, 30), (485.0, 30), (735.0, 30)]
    assert slice_windows(100.0, (0.0, 1.0), 30) == [(0.0, 30), (70.0, 30)]


def test_short_wav_is_one_whole_file_slice() -> None:
    assert slice_windows(89.0, (0.25, 0.5, 0.75), 30) == [(0.0, 89.0)]


@pytest.mark.parametrize(
    ("langs", "routes", "both"),
    [
        (["et", "et", "et"], ("et",), False),
        (["fi", "et", "en"], ("et",), False),
        (["en", "ja", "et"], ("en-ja",), False),
        (["et", "en", "de"], BOTH, True),
        (["de", "de", "de"], BOTH, True),
        (["en"], ("en-ja",), False),
    ],
)
def test_vote_routes(langs: list[str], routes: tuple[str, ...], both: bool) -> None:
    decision = decide([_r(lang) for lang in langs], CODES, BOTH, 0.5)
    assert (decision.routes, decision.both) == (routes, both)


def test_low_mean_prob_runs_both_routes() -> None:
    decision = decide([_r("et", 0.4), _r("et", 0.5), _r("en", 0.9)], CODES, BOTH, 0.5)
    assert decision.routes == BOTH
    assert decision.lang == "et"
    assert decision.prob == pytest.approx(0.45)


def test_detector_scores_each_window(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    seen: list[tuple[float, float]] = []

    def reader(_path: Path, start: float, length: float) -> np.ndarray:
        seen.append((start, length))
        return np.zeros(1, dtype=np.float32)

    detect = make_detector(cfg, lambda _a: ("et", 0.8), reader=reader, duration=lambda _p: 1000.0)
    assert [r.lang for r in detect(tmp_path / "a.wav")] == ["et"] * 3
    assert seen == [(235.0, 30.0), (485.0, 30.0), (735.0, 30.0)]


def test_dry_run_detects_incoming_and_input_but_moves_nothing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    now = 10_000.0
    incoming = _touch(cfg.inbox / "rec.wav", now - 300)
    _touch(cfg.inbox / "syncing.wav", now - 10)
    manual = _touch(cfg.input / "manual.wav", now - 300)
    detected: list[Path] = []

    def detector(path: Path) -> list[SliceResult]:
        detected.append(path)
        return [_r("et")]

    assert run_pass(cfg, detector=detector, dry_run=True, now=lambda: now, lock_path=tmp_path / "lock") == 0
    assert detected == [incoming, manual]
    assert incoming.exists() and manual.exists()
    assert list(cfg.archive.iterdir()) == []


def test_missing_path_fails_before_any_detection(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.archive.rmdir()
    assert run_pass(cfg, detector=lambda _p: pytest.fail("detected"), dry_run=True, lock_path=tmp_path / "lock") == 1


def test_cli_parses_autopilot_once() -> None:
    args = create_parser().parse_args(["autopilot", "--once", "--dry-run", "--config", "/x.toml"])
    assert (args.command, args.once, args.dry_run, args.config) == ("autopilot", True, True, "/x.toml")


class _FakeProcess:
    """Stands in for `transcribe_manager.py process`: writes processed/<stem>.txt unless told to fail."""

    def __init__(self, fail_routes: tuple[str, ...] = (), exit_code: int = 0) -> None:
        self.fail_routes = fail_routes
        self.exit_code = exit_code
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], log_path: Path) -> int:
        self.calls.append(argv)
        stage = Path(argv[3])
        if stage.name in self.fail_routes:
            log_path.write_text("loading model\nCUDA out of memory\n", encoding="utf-8")
            return 1
        (stage / "processed").mkdir()
        for wav in stage.glob("*.wav"):
            (stage / "processed" / f"{wav.stem}.txt").write_text(stage.name, encoding="utf-8")
            wav.rename(stage / "processed" / wav.name)
        return self.exit_code


def _real_pass(
    cfg: AutopilotConfig, tmp: Path, langs: list[str], runner: _FakeProcess, sent: list[tuple[str, str, str]]
) -> int:
    return run_pass(
        cfg,
        detector=lambda _p: [_r(lang) for lang in langs],
        dry_run=False,
        runner=runner,
        notify=lambda *msg: sent.append(msg),
        lock_path=tmp / "lock",
        now=lambda: 10_000.0,
    )


def test_single_route_archives_wav_and_delivers_txt(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.inbox / "talk.wav", 9_000.0)
    runner, sent = _FakeProcess(), list[tuple[str, str, str]]()
    assert _real_pass(cfg, tmp_path, ["et", "et", "en"], runner, sent) == 0
    assert (cfg.archive / "talk.wav").exists()
    assert (cfg.inbox / "talk.txt").read_text() == "et" == (cfg.archive / "talk.txt").read_text()
    assert sorted(p.name for p in cfg.input.iterdir()) == [".autopilot"]
    assert list((cfg.input / ".autopilot").iterdir()) == []
    assert [c[c.index("--language") + 1] for c in runner.calls] == ["et"]
    assert sent == []


def test_both_routes_deliver_suffixed_txts_and_notify(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "mix.wav", 9_000.0)
    runner, sent = _FakeProcess(), list[tuple[str, str, str]]()
    assert _real_pass(cfg, tmp_path, ["de", "de", "de"], runner, sent) == 0
    assert sorted(p.name for p in cfg.inbox.iterdir()) == ["mix.en-ja.txt", "mix.et.txt"]
    assert "--preset" in runner.calls[1] and "large8gb" in runner.calls[1]
    assert [(title, priority) for title, _body, priority in sent] == [("stt autopilot BOTH ROUTES", "default")]


def test_delivery_never_overwrites(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    (cfg.archive / "talk.txt").write_text("old")
    _touch(cfg.archive / "talk.wav", 1.0)
    _touch(cfg.input / "talk.wav", 9_000.0)
    assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), []) == 0
    assert (cfg.archive / "talk.txt").read_text() == "old"
    assert (cfg.archive / "talk-1.txt").read_text() == "et"
    assert (cfg.archive / "talk-1.wav").exists()


def test_ingest_clash_keeps_both_wavs(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "talk.wav", 9_000.0)
    _touch(cfg.inbox / "talk.wav", 9_000.0)
    assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), []) == 0
    assert sorted(p.name for p in cfg.archive.glob("*.wav")) == ["talk-1.wav", "talk.wav"]


def test_failed_route_moves_wav_to_failed_and_keeps_partial_delivery(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "mix.wav", 9_000.0)
    sent: list[tuple[str, str, str]] = []
    assert _real_pass(cfg, tmp_path, ["de"], _FakeProcess(fail_routes=("en-ja",)), sent) == 1
    assert (cfg.input / "failed" / "mix.wav").exists()
    assert "en-ja exit 1 — CUDA out of memory" in (cfg.input / "failed" / "mix.error.log").read_text()
    assert sorted(p.name for p in cfg.inbox.iterdir()) == ["mix.et.txt"]
    assert list(cfg.archive.iterdir()) == [cfg.archive / "mix.et.txt"]
    assert sent[-1] == ("stt autopilot FAILED", "FAILED mix.wav: en-ja exit 1 — CUDA out of memory", "high")


def test_unreadable_wav_fails_without_running_routes(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "bad.wav", 9_000.0)
    runner, sent = _FakeProcess(), list[tuple[str, str, str]]()

    def broken(_path: Path) -> list[SliceResult]:
        raise ValueError("ffprobe reported no duration")

    rc = run_pass(
        cfg, detector=broken, dry_run=False, runner=runner, notify=lambda *m: sent.append(m), lock_path=tmp_path / "l"
    )
    assert rc == 1
    assert runner.calls == []
    assert "ffprobe reported no duration" in (cfg.input / "failed" / "bad.error.log").read_text()
    assert sent[0][2] == "high"


def test_missing_path_notifies_on_real_pass(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.archive.rmdir()
    sent: list[tuple[str, str, str]] = []
    assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), sent) == 1
    assert sent[0][1] == f"FAILED config: {cfg.archive} missing"


def test_held_lock_skips_pass(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "talk.wav", 9_000.0)
    with (tmp_path / "lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), []) == 0
    assert (cfg.input / "talk.wav").exists()


def test_process_scans_input_top_level_only(tmp_path: Path) -> None:
    (tmp_path / ".autopilot" / "talk").mkdir(parents=True)
    (tmp_path / ".autopilot" / "talk" / "talk.wav").write_bytes(b"x")
    assert FolderScanner(tmp_path).scan_folder() == []


def test_nonzero_exit_fails_even_when_txt_was_written(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "talk.wav", 9_000.0)
    assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(exit_code=3), []) == 1
    assert (cfg.input / "failed" / "talk.wav").exists()
    assert "et exit 3" in (cfg.input / "failed" / "talk.error.log").read_text()


def test_orphan_from_interrupted_pass_goes_to_failed_not_overwritten(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    (cfg.input / ".autopilot" / "Recording").mkdir(parents=True)
    (cfg.input / ".autopilot" / "Recording" / "Recording.wav").write_bytes(b"YESTERDAY")
    (cfg.input / "Recording.wav").write_bytes(b"TODAY")
    sent: list[tuple[str, str, str]] = []
    assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), sent) == 0
    assert (cfg.input / "failed" / "Recording.wav").read_bytes() == b"YESTERDAY"
    assert (cfg.archive / "Recording.wav").read_bytes() == b"TODAY"
    assert "interrupted pass" in sent[0][1]


def test_uppercase_wav_suffix_is_transcribed(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "ZOOM0001.WAV", 9_000.0)
    assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), []) == 0
    assert (cfg.inbox / "ZOOM0001.txt").exists()
    assert (cfg.archive / "ZOOM0001.WAV").exists()


def test_error_mid_wav_fails_that_wav_and_continues(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "a.wav", 9_000.0)
    _touch(cfg.input / "b.wav", 9_000.0)
    ok = _FakeProcess()

    def runner(argv: list[str], log_path: Path) -> int:
        if Path(argv[3]).parent.name == "a":
            raise OSError("archive disk full")
        return ok(argv, log_path)

    sent: list[tuple[str, str, str]] = []
    rc = run_pass(
        cfg,
        detector=lambda _p: [_r("et")],
        dry_run=False,
        runner=runner,
        notify=lambda *m: sent.append(m),
        lock_path=tmp_path / "lock",
    )
    assert rc == 1
    assert (cfg.input / "failed" / "a.wav").exists()
    assert (cfg.archive / "b.wav").exists()
    assert "archive disk full" in sent[0][1]


def test_model_load_failure_leaves_wavs_in_input(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "a.wav", 9_000.0)
    sent: list[tuple[str, str, str]] = []

    def prepare() -> None:
        raise RuntimeError("CUDA init failed")

    rc = run_pass(
        cfg,
        detector=lambda _p: [_r("et")],
        dry_run=False,
        notify=lambda *m: sent.append(m),
        prepare=prepare,
        lock_path=tmp_path / "lock",
    )
    assert rc == 1
    assert (cfg.input / "a.wav").exists()
    body = "FAILED LID model: CUDA init failed\nFiles stay in input/; the next pass retries."
    assert sent == [("stt autopilot FAILED", body, "high")]


def test_slice_longer_than_wav_never_seeks_negative() -> None:
    assert slice_windows(100.0, (0.5,), 120) == [(0.0, 120)]


class _CpuRefusingProcess(_FakeProcess):
    """`process` under STT_REQUIRE_GPU=1 on a host with no usable GPU: logs the marker, delivers nothing."""

    def __call__(self, argv: list[str], log_path: Path) -> int:
        self.calls.append(argv)
        log_path.write_text(
            "🎧 Input duration: 2.0 minutes (from metadata)\n"
            "GpuRequiredError: GPU REQUIRED: m would run on the CPU (GPU load failed: no CUDA device)\n",
            encoding="utf-8",
        )
        return 0


def test_gpu_refusal_stops_the_pass_leaves_wavs_in_input_and_notifies(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.inbox / "a.wav", 9_000.0)
    _touch(cfg.inbox / "b.wav", 9_000.0)
    runner, sent = _CpuRefusingProcess(), list[tuple[str, str, str]]()
    assert _real_pass(cfg, tmp_path, ["et", "et", "et"], runner, sent) == 1
    assert len(runner.calls) == 1  # b.wav never ran
    assert sorted(p.name for p in cfg.input.iterdir()) == [".autopilot", "a.wav", "b.wav"]
    assert list((cfg.input / ".autopilot").iterdir()) == []
    assert not (cfg.input / "failed").exists()
    assert [(title, prio) for title, _body, prio in sent] == [("stt autopilot STOPPED: no GPU", "urgent")]
    assert "GPU load failed: no CUDA device" in sent[0][1]


def test_route_summary_reports_devices_and_speed(tmp_path: Path) -> None:
    log = tmp_path / "et.log"
    log.write_text(
        "🎧 Input duration: 30.0 minutes (from metadata)\n"
        "⏱️  Model loaded on GPU in 2.10 seconds\n"
        "🐌 Diarization pipeline on CPU (no CUDA available)\n",
        encoding="utf-8",
    )
    assert _route_summary(log, 300.0) == "whisper on GPU, diarization on CPU, 5.0 min, 6.0x realtime"
    assert _route_summary(tmp_path / "missing.log", 0.0) == "whisper on ?, diarization on -, 0.0 min"


def test_status_shows_current_file_progress_queue_and_eta(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    hold = cfg.input / ".autopilot" / "talk"
    hold.mkdir(parents=True)
    _touch(hold / "talk.wav", 1.0)
    (hold / "et.log").write_text(
        "Model loaded\n⌛ Transcription progress: 10.0/40.0 min (25.0%), elapsed 2.0 min\n", encoding="utf-8"
    )
    _touch(cfg.input / "next.wav", 1.0)
    _touch(cfg.inbox / "later.wav", 1.0)
    lines = status_lines(cfg, duration=lambda p: {"talk": 2400.0, "next": 600.0}.get(p.stem, 1200.0))
    assert lines[:6] == [
        "NOW     talk  (40.0 min audio)  route et",
        "        transcribed 10.0/40.0 min (25%) in 2.0 min",
        "        last: ⌛ Transcription progress: 10.0/40.0 min (25.0%), elapsed 2.0 min",
        "QUEUED  1. next.wav  (10.0 min, ingested)",
        "QUEUED  2. later.wav  (20.0 min, in inbox)",
        "Remaining audio: 60.0 min in 3 file(s); transcription ETA ~12 min at the current speed",
    ]


def test_status_when_idle(tmp_path: Path) -> None:
    lines = status_lines(_cfg(tmp_path), duration=lambda _p: 60.0)
    assert lines[:2] == ["Idle: nothing running, nothing queued.", "Remaining audio: 0.0 min in 0 file(s)"]


class _SecondRouteRefuses(_FakeProcess):
    """et succeeds; en-ja refuses the CPU — nothing may be delivered before the refusal."""

    def __call__(self, argv: list[str], log_path: Path) -> int:
        if Path(argv[3]).name == "en-ja":
            self.calls.append(argv)
            log_path.write_text("GpuRequiredError: GPU REQUIRED: m would run on the CPU (no CUDA)\n", encoding="utf-8")
            return 0
        return super().__call__(argv, log_path)


def test_gpu_refusal_on_second_route_delivers_nothing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.inbox / "a.wav", 9_000.0)
    runner, sent = _SecondRouteRefuses(), list[tuple[str, str, str]]()
    assert _real_pass(cfg, tmp_path, ["et", "en", "xx"], runner, sent) == 1  # no majority → both routes
    assert len(runner.calls) == 2
    assert sorted(p.name for p in cfg.inbox.iterdir()) == []
    assert sorted(p.name for p in cfg.archive.iterdir()) == []
    assert sorted(p.name for p in cfg.input.iterdir()) == [".autopilot", "a.wav"]


def test_marker_needs_the_exception_prefix_not_just_the_words(tmp_path: Path) -> None:
    log = tmp_path / "et.log"
    log.write_text("Processing /in/GPU REQUIRED: notes.wav\nFailed to process x: ValueError\n", encoding="utf-8")
    assert _grep_marker(log) == ""
    log.write_text("backend.exceptions.GpuRequiredError: GPU REQUIRED: m would run on the CPU (x)\n", encoding="utf-8")
    assert _grep_marker(log) == "m would run on the CPU (x)"


def test_route_subprocess_gets_stt_require_gpu(tmp_path: Path) -> None:
    log = tmp_path / "env.log"
    code = run_subprocess([sys.executable, "-c", "import os; print(os.environ['STT_REQUIRE_GPU'])"], log)
    assert (code, log.read_text().strip()) == (0, "1")


def test_lid_scorer_refuses_a_cpu_selection_before_loading() -> None:
    scorer = WhisperScorer("small", select=lambda _config: ("cpu", "int8"))
    with pytest.raises(GpuRequiredError, match="LID model small would run on the CPU"):
        scorer.load()


def test_status_survives_a_missing_inbox(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.inbox.rmdir()
    assert status_lines(cfg, duration=lambda _p: 60.0)[0] == "Idle: nothing running, nothing queued."
