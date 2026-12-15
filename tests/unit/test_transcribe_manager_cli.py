"""Smoke tests for scripts/transcribe_manager.py: argparse flags and the HF_HOME default."""

from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
from pathlib import Path

from scripts.transcribe_manager import create_parser


class TestDiarizeFlag:
    def test_default_is_diarize_true(self) -> None:
        args = create_parser().parse_args(["process", "/tmp"])
        assert args.diarize is True

    def test_no_diarize_flips_to_false(self) -> None:
        args = create_parser().parse_args(["process", "/tmp", "--no-diarize"])
        assert args.diarize is False


class TestNumSpeakersFlag:
    def test_default_is_two(self) -> None:
        args = create_parser().parse_args(["process", "/tmp"])
        assert args.num_speakers == 2

    def test_override_is_parsed_as_int(self) -> None:
        args = create_parser().parse_args(["process", "/tmp", "--num-speakers", "5"])
        assert args.num_speakers == 5


# Imports the script in a fresh interpreter, so huggingface_hub is first imported by the
# script itself; the stubbed load_dotenv keeps a developer's .env out of the result.
_HF_PROBE = (
    "import dotenv; dotenv.load_dotenv = lambda *a, **k: False; "
    "import runpy, sys; runpy.run_path(sys.argv[1]); "
    "import huggingface_hub.constants as c; print(c.HF_HUB_CACHE)"
)


def test_hf_home_defaults_to_dot_cache_hf_when_unset(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")}
    env["HOME"] = str(tmp_path)
    script = Path(__file__).resolve().parents[2] / "scripts" / "transcribe_manager.py"

    result = subprocess.run(  # nosec B603
        [sys.executable, "-c", _HF_PROBE, str(script)], env=env, capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == str(tmp_path / ".cache" / "hf" / "hub")
