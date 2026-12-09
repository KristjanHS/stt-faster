"""Autopilot premise: single-variant `process` leaves processed/<stem>.txt + .json + the wav, top level only."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from backend.cli.transcription_commands import cmd_process
from scripts.transcribe_manager import create_parser


class _FakeModel:
    def transcribe(self, *_args: Any, **_kwargs: Any) -> tuple[list[Any], Any]:
        segment = SimpleNamespace(id=1, start=0.0, end=1.0, text="tere", speaker=None, words=None)
        return [segment], SimpleNamespace(language="et", language_probability=0.99, duration=1.0)


def test_single_variant_process_writes_txt_next_to_wav_in_processed(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    (stage / "nested").mkdir(parents=True)
    shutil.copy2(Path(__file__).resolve().parents[1] / "test_short.mp3", stage / "Talk 07.12.mp3")
    shutil.copy2(stage / "Talk 07.12.mp3", stage / "nested" / "other.mp3")
    args: argparse.Namespace = create_parser().parse_args(
        ["process", str(stage), "--language", "et", "--output-format", "both", "--variant", "52", "--no-diarize"]
    )
    rc = cmd_process(args, run_log_path=tmp_path / "runs.jsonl", model_picker=lambda _preset: _FakeModel())
    assert rc == 0
    assert "tere" in (stage / "processed" / "Talk 07.12.txt").read_text()
    assert json.loads((stage / "processed" / "Talk 07.12.json").read_text())["segments"][0]["text"] == "tere"
    assert (stage / "processed" / "Talk 07.12.mp3").exists()
    assert (stage / "nested" / "other.mp3").exists()
    assert not (stage / "processed" / "other.txt").exists()
