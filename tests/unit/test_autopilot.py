"""Unit tests for backend.autopilot (config, ingest stability, slicing, vote, dry-run pass)."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend.autopilot import (
    AutopilotConfig,
    MixedConfig,
    SliceResult,
    WhisperScorer,
    _grep_marker,
    _route_summary,
    run_subprocess,
    status_lines,
    decide,
    load_config,
    make_detector,
    remove_hold,
    require_diarize_cuda,
    run_pass,
    slice_windows,
    stable_wavs,
)
from backend.components import FolderScanner
from backend.exceptions import GpuRequiredError
from scripts.transcribe_manager import create_parser

CONFIG_TOML = """
[paths]
inbox = "/srv/drop"
input   = "/srv/input"
archive = "/srv/archive"

[ingest]
stable_seconds = 120

[detect]
model = "small"
slice_seconds = 30
slice_positions = [0.25, 0.5, 0.75]
min_prob = 0.5
et_codes    = ["et", "fi"]
en_ja_codes = ["en", "ja"]

[route.et]
language = "et"
variant = 52
diarize = true
num_speakers = 2

[route.en-ja]
preset = "large8gb"
language = "en+ja"
variant = 52
diarize = true
num_speakers = 2

[mixed]
english_preset = "large8gb"
min_island_seconds = 30
min_run_seconds = 60

[notify]
ntfy_server = "https://ntfy.invalid"
ntfy_topic  = "test-topic"
"""
JA = frozenset({"ja"})
BOTH = ("et", "en-ja")


def _load(tmp: Path) -> AutopilotConfig:
    path = tmp / "autopilot.toml"
    path.write_text(CONFIG_TOML, encoding="utf-8")
    return load_config(path)


def _cfg(tmp: Path) -> AutopilotConfig:
    for name in ("inbox", "input", "archive"):
        (tmp / name).mkdir()
    cfg = _load(tmp)
    return replace(cfg, inbox=tmp / "inbox", input=tmp / "input", archive=tmp / "archive")


def _touch(path: Path, mtime: float) -> Path:
    path.write_bytes(b"x")
    os.utime(path, (mtime, mtime))
    return path


def _r(lang: str, prob: float = 0.9) -> SliceResult:
    return SliceResult(0.0, lang, prob)


def test_config_loads_routes_and_code_map(tmp_path: Path) -> None:
    cfg = _load(tmp_path)
    assert cfg.code_routes == {"et": "et", "fi": "et", "en": "en-ja", "ja": "en-ja"}
    assert cfg.routes["en-ja"].preset == "large8gb"
    assert cfg.routes["et"].preset is None
    assert cfg.slice_positions == (0.25, 0.5, 0.75)
    assert cfg.mixed == MixedConfig()  # a config without [mixed] runs these values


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
        (["en", "en", "en"], ("et",), False),
        (["ja", "ja", "en"], ("en-ja",), False),
        (["et", "ja", "et"], ("et",), False),
        (["et", "ja", "de"], ("et",), False),
        (["et", "ja"], BOTH, True),
        (["de", "de", "de"], ("et",), False),
        (["ja"], ("en-ja",), False),
    ],
)
def test_vote_routes(langs: list[str], routes: tuple[str, ...], both: bool) -> None:
    decision = decide([_r(lang) for lang in langs], JA, 0.5)
    assert (decision.routes, decision.both) == (routes, both)


def test_low_mean_prob_japanese_runs_both_routes() -> None:
    decision = decide([_r("ja", 0.4), _r("ja", 0.5), _r("en", 0.9)], JA, 0.5)
    assert decision.routes == BOTH
    assert decision.lang == "ja"
    assert decision.prob == pytest.approx(0.45)


def test_japanese_minority_reports_the_top_language() -> None:
    decision = decide([_r("et", 0.8), _r("ja", 0.9), _r("et", 0.6)], JA, 0.5)
    assert (decision.lang, decision.prob) == ("et", pytest.approx(0.7))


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
    """Stands in for `transcribe_manager.py process`: writes processed/<stem>.txt (+ .json given per route, or per
    route and wav stem)."""

    def __init__(
        self,
        fail_routes: tuple[str, ...] = (),
        exit_code: int = 0,
        jsons: Mapping[str, str | Mapping[str, str]] | None = None,
    ) -> None:
        self.fail_routes = fail_routes
        self.exit_code = exit_code
        self.jsons = jsons or {}
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], log_path: Path) -> int:
        self.calls.append(argv)
        stage = Path(argv[3])
        if stage.name in self.fail_routes:
            log_path.write_text("loading model\nCUDA out of memory\n", encoding="utf-8")
            return 1
        output_format = argv[argv.index("--output-format") + 1]
        (stage / "processed").mkdir()
        for wav in stage.glob("*.wav"):
            if output_format != "json":
                (stage / "processed" / f"{wav.stem}.txt").write_text(stage.name, encoding="utf-8")
            if output_format != "txt" and stage.name in self.jsons:
                body = self.jsons[stage.name]
                text = body if isinstance(body, str) else body[wav.stem]
                (stage / "processed" / f"{wav.stem}.json").write_text(text, encoding="utf-8")
            wav.rename(stage / "processed" / wav.name)
        return self.exit_code


def _real_pass(
    cfg: AutopilotConfig,
    tmp: Path,
    langs: list[str],
    runner: _FakeProcess,
    sent: list[tuple[str, str, str]],
    remove: Callable[[Path], None] = shutil.rmtree,
    cut: Callable[[Path, Path, float, float], None] | None = None,
) -> int:
    return run_pass(
        cfg,
        detector=lambda _p: [_r(lang) for lang in langs],
        dry_run=False,
        runner=runner,
        notify=lambda *msg: sent.append(msg),
        lock_path=tmp / "lock",
        now=lambda: 10_000.0,
        remove=remove,
        cut=cut or _FakeCut(),
    )


class _FakeCut:
    def __init__(self) -> None:
        self.calls: list[tuple[str, float, float]] = []

    def __call__(self, _src: Path, dest: Path, start: float, length: float) -> None:
        self.calls.append((dest.name, start, length))
        dest.write_bytes(b"x")


def _refuse_removal(path: Path) -> None:
    raise PermissionError(13, "Permission denied", str(path))


def test_unremovable_hold_never_fails_the_pass_and_the_next_pass_clears_it(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    for name in ("a.wav", "b.wav"):
        _touch(cfg.input / name, 9_000.0)
    runner, sent = _FakeProcess(), list[tuple[str, str, str]]()
    assert _real_pass(cfg, tmp_path, ["et"] * 3, runner, sent, remove=_refuse_removal) == 0
    assert sorted(p.name for p in cfg.inbox.iterdir()) == ["a.txt", "b.txt"]
    assert sorted(p.name for p in (cfg.input / ".autopilot").iterdir()) == ["a", "b"]
    assert status_lines(cfg, duration=lambda _p: 60.0)[0] == "Idle: nothing running, nothing queued."
    assert _real_pass(cfg, tmp_path, ["et"] * 3, runner, sent) == 0
    assert list((cfg.input / ".autopilot").iterdir()) == []
    assert sent == []


def test_leftover_unremovable_hold_never_wedges_its_stem(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    (cfg.input / ".autopilot" / "a").mkdir(parents=True)  # an earlier a.wav's hold a Windows handle still pins
    _touch(cfg.input / "a.wav", 9_000.0)
    runner, sent = _FakeProcess(), list[tuple[str, str, str]]()
    assert _real_pass(cfg, tmp_path, ["et"] * 3, runner, sent, remove=_refuse_removal) == 0
    assert sorted(p.name for p in cfg.inbox.iterdir()) == ["a.txt"]
    assert (cfg.archive / "a.wav").exists()
    assert sent == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores the read-only hold, so nothing pins a.wav")
def test_unmovable_orphan_keeps_its_hold_and_later_holds_still_recover(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    for stem in ("a", "b"):
        (cfg.input / ".autopilot" / stem).mkdir(parents=True)
        (cfg.input / ".autopilot" / stem / f"{stem}.wav").write_bytes(b"x")
    pinned = cfg.input / ".autopilot" / "a"
    pinned.chmod(0o555)  # a.wav can't be moved out to failed/
    sent = list[tuple[str, str, str]]()
    try:
        assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), sent) == 0  # raised PermissionError before
        assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), sent) == 0  # copied a-1.wav before
        assert (pinned / "a.wav").exists()
    finally:
        pinned.chmod(0o755)
    failed = cfg.input / "failed"
    assert sorted(p.name for p in failed.glob("*.wav")) == ["a.wav", "b.wav"]
    assert [p.name for p in failed.glob("a*.error.log")] == ["a.error.log"]  # the refused move never reported
    assert [body for _title, body, _prio in sent if body.startswith("FAILED a.wav")] == [
        f"FAILED a.wav: {(failed / 'a.error.log').read_text().splitlines()[0]}"
    ]
    assert sorted(p.name for p in (cfg.input / ".autopilot").iterdir()) == ["a"]


def test_orphan_sharing_stem_and_size_with_a_different_failed_wav_is_still_moved(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    (cfg.input / "failed").mkdir()
    (cfg.input / "failed" / "a.wav").write_bytes(b"x")  # an older, different recording
    (cfg.input / ".autopilot" / "a").mkdir(parents=True)
    (cfg.input / ".autopilot" / "a" / "a.wav").write_bytes(b"y")
    assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), []) == 0
    assert (cfg.input / "failed" / "a.wav").read_bytes() == b"x"
    assert (cfg.input / "failed" / "a-1.wav").read_bytes() == b"y"
    assert list((cfg.input / ".autopilot").iterdir()) == []


def test_remove_hold_never_raises_on_an_unreadable_hold(tmp_path: Path) -> None:
    hold = tmp_path / "hold"
    hold.mkdir()
    hold.chmod(0o000)
    try:
        remove_hold(hold, _refuse_removal)
    finally:
        hold.chmod(0o755)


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


def _segments(*rows: tuple[float, float, str, str]) -> str:
    return json.dumps({"segments": [{"start": a, "end": b, "speaker": who, "text": text} for a, b, who, text in rows]})


_ET_JSON = _segments(
    (0, 40, "SPEAKER_00", "Tere, see on meie koosolek ja ma räägin kõigepealt"),
    (40, 80, "SPEAKER_01", "we are in the stsenaarium and this is the plan"),
    (80, 120, "SPEAKER_01", "the aktual diskus is about what we have to do"),
    (120, 160, "SPEAKER_00", "Aitäh, nüüd on kõik ja siis lõpetame"),
)
_EN_CUT_JSON = _segments(  # times inside the cut, which starts at 39.5 s
    (0.0, 0.8, "SPEAKER_07", "padding before the run"),
    (1.5, 40.5, "SPEAKER_07", "We are in the scenario and this is the plan"),
    (41.5, 79.5, "SPEAKER_07", "The actual discussion is about what we have to do"),
)


def test_et_first_retranscribes_english_runs_and_delivers_one_stitched_txt(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "mix.wav", 9_000.0)
    runner, cut, sent = (
        _FakeProcess(jsons={"et": _ET_JSON, "en": _EN_CUT_JSON}),
        _FakeCut(),
        list[tuple[str, str, str]](),
    )
    assert _real_pass(cfg, tmp_path, ["fi", "en", "de"], runner, sent, cut=cut) == 0
    assert cut.calls == [("mix.en0.wav", 39.5, 81.0)]
    english = runner.calls[1]
    assert [english[english.index(flag) + 1] for flag in ("--language", "--output-format", "--preset")] == [
        "en",
        "json",
        "large8gb",
    ]
    assert "--no-diarize" in english
    assert [p.name for p in cfg.inbox.iterdir()] == ["mix.txt"]
    lines = (cfg.inbox / "mix.txt").read_text(encoding="utf-8").splitlines()
    assert [line.split("] ", 1)[1] for line in lines] == [
        "SPEAKER_00: Tere, see on meie koosolek ja ma räägin kõigepealt",
        "SPEAKER_01: We are in the scenario and this is the plan",
        "SPEAKER_01: The actual discussion is about what we have to do",
        "SPEAKER_00: Aitäh, nüüd on kõik ja siis lõpetame",
    ]
    assert lines[1].startswith("[00:00:41.00 --> 00:01:20.00]")
    assert sorted(p.name for p in cfg.archive.iterdir()) == ["mix.et.txt", "mix.txt", "mix.wav"]
    assert sent == []


_TWO_RUNS_ET_JSON = _segments(
    (0, 40, "SPEAKER_00", "Tere, see on meie koosolek ja ma räägin kõigepealt"),
    (40, 110, "SPEAKER_01", "we are in the stsenaarium and this is the plan"),
    (110, 150, "SPEAKER_00", "Aitäh, nüüd on kõik ja siis räägime edasi"),
    (150, 220, "SPEAKER_01", "the next topic is about what we have to do"),
    (220, 260, "SPEAKER_00", "Aitäh, nüüd on kõik ja siis lõpetame"),
)


def test_two_english_runs_each_land_at_their_own_time(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "mix.wav", 9_000.0)
    cuts = {
        "mix.en0": _segments((0.5, 70.5, "SPEAKER_07", "We are in the scenario and this is the plan")),
        "mix.en1": _segments((0.5, 70.5, "SPEAKER_07", "The next topic is about what we have to do")),
    }
    runner, cut = _FakeProcess(jsons={"et": _TWO_RUNS_ET_JSON, "en": cuts}), _FakeCut()
    assert _real_pass(cfg, tmp_path, ["et"], runner, [], cut=cut) == 0
    assert cut.calls == [("mix.en0.wav", 39.5, 71.0), ("mix.en1.wav", 149.5, 71.0)]
    lines = (cfg.inbox / "mix.txt").read_text(encoding="utf-8").splitlines()
    assert lines[3] == "[00:02:30.00 --> 00:03:40.00] SPEAKER_01: The next topic is about what we have to do"


def test_english_run_at_the_file_start_is_cut_from_zero(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "mix.wav", 9_000.0)
    et = _segments(
        (0.2, 70, "SPEAKER_01", "we are in the stsenaarium and this is the plan"),
        (70, 110, "SPEAKER_00", "Aitäh, nüüd on kõik ja siis lõpetame"),
    )
    en = _segments((0.5, 70.0, "SPEAKER_07", "We are in the scenario and this is the plan"))
    runner, cut = _FakeProcess(jsons={"et": et, "en": en}), _FakeCut()
    assert _real_pass(cfg, tmp_path, ["et"], runner, [], cut=cut) == 0
    assert cut.calls == [("mix.en0.wav", 0.0, 70.5)]


class _EnglishStageRefuses(_FakeProcess):
    """et succeeds; the English re-transcription refuses the CPU."""

    def __call__(self, argv: list[str], log_path: Path) -> int:
        if Path(argv[3]).name == "en":
            self.calls.append(argv)
            log_path.write_text(
                "GpuRequiredError: GPU REQUIRED: m would run on the CPU (device selection picked cpu);"
                " STT_REQUIRE_GPU=1\n",
                encoding="utf-8",
            )
            return 0
        return super().__call__(argv, log_path)


def test_gpu_refusal_in_the_english_stage_delivers_nothing_and_keeps_the_wav(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "mix.wav", 9_000.0)
    runner = _EnglishStageRefuses(jsons={"et": _ET_JSON})
    assert _real_pass(cfg, tmp_path, ["et"], runner, []) == 1
    assert len(runner.calls) == 2
    assert list(cfg.inbox.iterdir()) == []
    assert list(cfg.archive.iterdir()) == []
    assert sorted(p.name for p in cfg.input.iterdir()) == [".autopilot", "mix.wav"]
    assert list((cfg.input / ".autopilot").iterdir()) == []


def test_error_in_the_english_stage_salvages_only_the_et_txt(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "mix.wav", 9_000.0)
    ok = _FakeProcess(jsons={"et": _ET_JSON})

    def runner(argv: list[str], log_path: Path) -> int:
        if Path(argv[3]).name == "en":
            raise OSError("disk full")
        return ok(argv, log_path)

    assert (
        run_pass(
            cfg,
            detector=lambda _p: [_r("et")],
            dry_run=False,
            runner=runner,
            notify=lambda *_m: None,
            lock_path=tmp_path / "lock",
            cut=_FakeCut(),
        )
        == 1
    )
    assert [p.name for p in cfg.inbox.iterdir()] == ["mix.et.txt"]
    leaked = [p for folder in (cfg.inbox, cfg.archive, cfg.input / "failed") for p in folder.rglob("mix.en0*")]
    assert leaked == []


@pytest.mark.parametrize(
    "et_json",
    [None, "{not json", _segments((0, 200, "SPEAKER_00", "Tere, see on meie koosolek ja ma räägin"))],
    ids=["no-json", "broken-json", "no-english"],
)
def test_et_pass_without_english_runs_delivers_the_et_txt(tmp_path: Path, et_json: str | None) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "talk.wav", 9_000.0)
    runner = _FakeProcess(jsons={"et": et_json} if et_json else {})
    assert _real_pass(cfg, tmp_path, ["et"], runner, []) == 0
    assert len(runner.calls) == 1
    assert [p.name for p in cfg.inbox.iterdir()] == ["talk.txt"]


def test_failed_english_pass_delivers_the_et_txt_and_fails_the_wav(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "mix.wav", 9_000.0)
    sent: list[tuple[str, str, str]] = []
    runner = _FakeProcess(fail_routes=("en",), jsons={"et": _ET_JSON})
    assert _real_pass(cfg, tmp_path, ["et"], runner, sent) == 1
    assert [p.name for p in cfg.inbox.iterdir()] == ["mix.et.txt"]
    assert "en exit 1 — CUDA out of memory" in (cfg.input / "failed" / "mix.error.log").read_text()


def test_ambiguous_japanese_runs_both_routes_delivers_suffixed_txts_and_notifies(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "mix.wav", 9_000.0)
    runner, sent = _FakeProcess(jsons={"et": _ET_JSON}), list[tuple[str, str, str]]()
    assert _real_pass(cfg, tmp_path, ["et", "ja"], runner, sent) == 0  # a 1-of-2 tie → both routes
    assert len(runner.calls) == 2  # English runs in the et txt get no re-transcription on both routes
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
    assert _real_pass(cfg, tmp_path, ["et", "ja"], _FakeProcess(fail_routes=("en-ja",)), sent) == 1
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
    body = "FAILED pre-check: CUDA init failed\nFiles stay in input/; the next pass retries."
    assert sent == [("stt autopilot FAILED", body, "high")]


def test_slice_longer_than_wav_never_seeks_negative() -> None:
    assert slice_windows(100.0, (0.5,), 120) == [(0.0, 120)]


class _CpuRefusingProcess(_FakeProcess):
    """`process` under STT_REQUIRE_GPU=1 on a host with no usable GPU: logs the marker, delivers nothing."""

    def __call__(self, argv: list[str], log_path: Path) -> int:
        self.calls.append(argv)
        log_path.write_text(
            "🎧 Input duration: 2.0 minutes (from metadata)\n"
            "GpuRequiredError: GPU REQUIRED: m would run on the CPU (device selection picked cpu); STT_REQUIRE_GPU=1\n",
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
    assert sent[0][1] == (  # one "would run on the CPU": the route's own reason is not wrapped twice
        "GPU REQUIRED: a.wav route et would run on the CPU (m: device selection picked cpu); STT_REQUIRE_GPU=1\n"
        "Pass stopped; files stay in input/."
    )


def test_route_error_after_a_finished_route_salvages_its_txt(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "a.wav", 9_000.0)

    def runner(argv: list[str], log_path: Path) -> int:
        if Path(argv[3]).name == "en-ja":
            raise OSError("disk full")
        return _FakeProcess()(argv, log_path)

    sent: list[tuple[str, str, str]] = []
    rc = run_pass(
        cfg,
        detector=lambda _p: [_r("et"), _r("ja")],  # a 1-of-2 tie → both routes
        dry_run=False,
        runner=runner,
        notify=lambda *m: sent.append(m),
        lock_path=tmp_path / "lock",
    )
    assert rc == 1
    assert (cfg.inbox / "a.et.txt").read_text() == "et"
    assert (cfg.archive / "a.et.txt").read_text() == "et"
    assert (cfg.input / "failed" / "a.wav").exists()
    assert list((cfg.input / ".autopilot").iterdir()) == []


def _killed_hold(cfg: AutopilotConfig) -> None:
    """What a kill mid-wav leaves: the wav, route et finished, route en-ja still running."""
    hold = cfg.input / ".autopilot" / "a"
    (hold / "et" / "processed").mkdir(parents=True)
    (hold / "en-ja").mkdir()
    (hold / "a.wav").write_bytes(b"x")
    (hold / "et" / "processed" / "a.txt").write_text("et", encoding="utf-8")


def test_killed_pass_salvages_finished_txt(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _killed_hold(cfg)
    assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), []) == 0
    assert sorted(p.name for p in cfg.inbox.iterdir()) == ["a.et.txt"]
    assert (cfg.archive / "a.et.txt").read_text() == "et"
    assert (cfg.input / "failed" / "a.wav").exists()
    assert "salvaged a.et.txt" in (cfg.input / "failed" / "a.error.log").read_text()
    assert list((cfg.input / ".autopilot").iterdir()) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores the read-only archive, so delivery never fails")
def test_salvage_into_a_broken_archive_keeps_the_txt_and_never_wedges(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _killed_hold(cfg)
    cfg.archive.chmod(0o555)
    try:
        assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), []) == 0  # raised PermissionError before
        assert _real_pass(cfg, tmp_path, ["et"], _FakeProcess(), []) == 0
    finally:
        cfg.archive.chmod(0o755)
    assert (cfg.input / "failed" / "a.et.txt").read_text() == "et"
    assert "a.et.txt: delivery failed" in (cfg.input / "failed" / "a.error.log").read_text()
    assert list((cfg.input / ".autopilot").iterdir()) == []
    assert sorted(p.name for p in cfg.inbox.iterdir()) == ["a.et.txt"]  # one copy, not one per tick


def test_failed_route_txt_is_dropped_before_a_later_error(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    _touch(cfg.input / "a.wav", 9_000.0)
    failing = _FakeProcess(exit_code=1)  # writes a txt, then exits non-zero

    def runner(argv: list[str], log_path: Path) -> int:
        if Path(argv[3]).name == "en-ja":
            raise OSError("disk full")
        return failing(argv, log_path)

    run_pass(
        cfg,
        detector=lambda _p: [_r("et"), _r("ja")],  # a 1-of-2 tie → both routes
        dry_run=False,
        runner=runner,
        notify=lambda *_m: None,
        lock_path=tmp_path / "lock",
    )
    assert list(cfg.inbox.iterdir()) == []
    assert (cfg.input / "failed" / "a.wav").exists()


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
    assert _real_pass(cfg, tmp_path, ["et", "ja"], runner, sent) == 1  # a 1-of-2 tie → both routes
    assert len(runner.calls) == 2
    assert sorted(p.name for p in cfg.inbox.iterdir()) == []
    assert sorted(p.name for p in cfg.archive.iterdir()) == []
    assert sorted(p.name for p in cfg.input.iterdir()) == [".autopilot", "a.wav"]


def test_marker_needs_the_exception_prefix_not_just_the_words(tmp_path: Path) -> None:
    log = tmp_path / "et.log"
    log.write_text("Processing /in/GPU REQUIRED: notes.wav\nFailed to process x: ValueError\n", encoding="utf-8")
    assert _grep_marker(log) == ""
    log.write_text(
        "backend.exceptions.GpuRequiredError: GPU REQUIRED: m would run on the CPU (x (y)); STT_REQUIRE_GPU=1\n",
        encoding="utf-8",
    )
    assert _grep_marker(log) == "m: x (y)"


def test_route_subprocess_gets_stt_require_gpu(tmp_path: Path) -> None:
    log = tmp_path / "env.log"
    argv = [sys.executable, "-c", "import os; print(os.environ['STT_REQUIRE_GPU'])"]
    assert (run_subprocess(argv, log, base_env={}), log.read_text().strip()) == (0, "1")


def test_diarizing_route_refuses_when_torch_has_no_cuda(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(GpuRequiredError, match="diarization would run on the CPU"):
        require_diarize_cuda(cfg, cuda_available=lambda: False)
    require_diarize_cuda(cfg, cuda_available=lambda: True)
    no_diarize = replace(cfg, routes={k: replace(r, diarize=False) for k, r in cfg.routes.items()})
    require_diarize_cuda(no_diarize, cuda_available=lambda: False)


def test_lid_scorer_refuses_a_cpu_selection_before_loading() -> None:
    scorer = WhisperScorer("small", select=lambda _config: ("cpu", "int8"))
    with pytest.raises(GpuRequiredError, match="LID model small would run on the CPU"):
        scorer.load()


def test_status_survives_a_missing_inbox(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    cfg.inbox.rmdir()
    assert status_lines(cfg, duration=lambda _p: 60.0)[0] == "Idle: nothing running, nothing queued."
