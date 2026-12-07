from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from backend.preprocess.config import PreprocessConfig, TranscriptionConfig
from backend.preprocess.errors import PreprocessError
from backend.preprocess.io import AudioInfo, inspect_audio
from backend.preprocess.orchestrator import PreprocessResult, preprocess_audio


def test_config_defaults() -> None:
    """Test that PreprocessConfig defaults work for both from_env and direct instantiation."""
    # Test from_env with empty env
    cfg_env = PreprocessConfig.from_env(env={})
    assert cfg_env.enabled is True
    assert cfg_env.target_sample_rate == 16_000
    assert cfg_env.rnnoise_model == "models/sh.rnnn"
    assert cfg_env.rnnoise_mix == 0.4

    # Test direct instantiation
    cfg_direct = PreprocessConfig()
    assert cfg_direct.rnnoise_model == "models/sh.rnnn"
    assert cfg_direct.rnnoise_mix == 0.4


def test_config_from_env_overrides() -> None:
    cfg = PreprocessConfig.from_env(
        env={
            "STT_PREPROCESS_ENABLED": "1",
            "STT_PREPROCESS_TARGET_SR": "8000",
            "STT_PREPROCESS_TARGET_CH": "2",
            "STT_PREPROCESS_TMP_DIR": "/tmp/foo",
            "STT_PREPROCESS_PROFILE": "cpu",
        }
    )

    assert cfg.enabled is True
    assert cfg.target_sample_rate == 8000
    assert cfg.target_channels == 2
    assert cfg.temp_dir == "/tmp/foo"
    assert cfg.profile == "cpu"


def test_transcription_config_from_env_defaults() -> None:
    """Test that TranscriptionConfig defaults are set correctly."""
    cfg = TranscriptionConfig.from_env(env={})

    # Verify key defaults are set (not checking every single value)
    assert cfg.beam_size == 5
    assert cfg.task == "transcribe"
    assert cfg.vad_filter is True
    assert cfg.temperature == [0.0, 0.2, 0.4, 0.8]
    assert cfg.initial_prompt is None
    # Verify VAD parameters dict is populated
    assert "min_speech_duration_ms" in cfg.vad_parameters


def test_invalid_env_values_warn_and_keep_defaults(caplog: pytest.LogCaptureFixture) -> None:
    """A typo'd env value falls back to the default but is no longer silent."""
    with caplog.at_level("WARNING", logger="backend.preprocess.config"):
        preprocess_cfg = PreprocessConfig.from_env(env={"STT_PREPROCESS_TARGET_CH": "two"})
        transcription_cfg = TranscriptionConfig.from_env(
            env={"STT_TRANSCRIBE_PATIENCE": "1,5", "STT_TRANSCRIBE_BEAM_SIZE": "seven"}
        )

    assert preprocess_cfg.target_channels is None
    assert transcription_cfg.patience == TranscriptionConfig().patience
    assert transcription_cfg.beam_size == TranscriptionConfig().beam_size
    messages = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert any("STT_PREPROCESS_TARGET_CH" in m and "'two'" in m for m in messages), messages
    assert any("STT_TRANSCRIBE_PATIENCE" in m and "'1,5'" in m for m in messages), messages
    assert any("STT_TRANSCRIBE_BEAM_SIZE" in m and "'seven'" in m for m in messages), messages


def test_target_channels_zero_means_auto_without_warning(caplog: pytest.LogCaptureFixture) -> None:
    """The Dockerfile's ``STT_PREPROCESS_TARGET_CH=0`` is the documented 'inherit channels' value, not a typo."""
    with caplog.at_level("WARNING", logger="backend.preprocess.config"):
        cfg = PreprocessConfig.from_env(env={"STT_PREPROCESS_TARGET_CH": "0"})

    assert cfg.target_channels is None
    assert [record.getMessage() for record in caplog.records if record.levelname == "WARNING"] == []


def test_inspect_audio_parses_ffprobe(tmp_path: Path) -> None:
    fake_audio = tmp_path / "sample.wav"
    fake_audio.write_bytes(b"data")

    payload: dict[str, Any] = {
        "streams": [
            {
                "sample_rate": "44100",
                "channels": 2,
                "duration": "1.23",
                "sample_fmt": "s16",
            }
        ]
    }

    def fake_check_output(cmd: list[str], stderr: Any, text: bool) -> str:
        return json.dumps(payload)

    info = inspect_audio(fake_audio, run_command=fake_check_output)

    assert info == AudioInfo(channels=2, sample_rate=44100, duration=1.23, sample_format="s16")


def test_inspect_audio_rejects_empty_file(tmp_path: Path) -> None:
    fake_audio = tmp_path / "empty.wav"
    fake_audio.write_bytes(b"")

    with pytest.raises(PreprocessError) as excinfo:
        inspect_audio(fake_audio, run_command=lambda *args, **kwargs: "")

    assert "empty" in str(excinfo.value)


def test_inspect_audio_formats_ffprobe_errors(tmp_path: Path) -> None:
    fake_audio = tmp_path / "broken.wav"
    fake_audio.write_bytes(b"data")

    def fake_check_output(cmd: list[str], stderr: Any, text: bool) -> str:
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=cmd,
            output="[mov,mp4,m4a] moov atom not found\n/tmp/foo: Invalid data found when processing input\n{\n}\n",
        )

    with pytest.raises(PreprocessError) as excinfo:
        inspect_audio(fake_audio, run_command=fake_check_output)

    message = str(excinfo.value)
    assert "ffprobe failed" in message
    assert "moov atom not found" in message
    assert "Invalid data" in message
    assert "\n" not in message
    assert "{" not in message
    assert "}" not in message


def test_preprocess_audio_disabled_passthrough(
    dummy_audio_info_mono,
    tmp_path: Path,
) -> None:
    fake_audio = tmp_path / "input.wav"
    fake_audio.write_bytes(b"data")

    cfg = PreprocessConfig(enabled=False)
    result = preprocess_audio(fake_audio, cfg, inspector=lambda _: dummy_audio_info_mono)

    assert result.output_path == fake_audio
    assert result.input_info == dummy_audio_info_mono
    assert result.metrics.total_duration == 0.0
    assert result.metrics.steps == []
    assert result.metrics.snr_delta is None
    assert result.profile == "disabled"


def test_preprocess_audio_runs_downmix(preprocess_pipeline_stubs, tmp_path: Path) -> None:
    fake_audio = tmp_path / "input.wav"
    fake_audio.write_bytes(b"data")

    calls: dict[str, Any] = preprocess_pipeline_stubs["calls"]
    temp_dir = preprocess_pipeline_stubs["temp_dir"]
    temp_root = preprocess_pipeline_stubs["temp_root"]

    cfg = PreprocessConfig(enabled=True, target_sample_rate=8000, target_channels=1, temp_dir=str(temp_root))
    result: PreprocessResult = preprocess_audio(
        fake_audio,
        cfg,
        inspector=preprocess_pipeline_stubs["inspector"],
        downmix_fn=preprocess_pipeline_stubs["downmix_fn"],
        loudnorm_fn=preprocess_pipeline_stubs["loudnorm_fn"],
        denoise_fn=preprocess_pipeline_stubs["denoise_fn"],
        snr_estimator=preprocess_pipeline_stubs["snr_estimator"],
        temp_dir_factory=preprocess_pipeline_stubs["temp_dir_factory"],
    )

    assert result.output_path.parent == temp_root
    assert result.output_path.exists()
    assert result.input_info is not None
    assert result.metrics.steps and result.metrics.steps[0].name == "downmix_resample"
    assert result.metrics.steps[1].name == "loudnorm"
    assert result.metrics.steps[2].name == "denoise_light"
    assert calls["input"] == fake_audio
    assert calls["loudnorm_input"] == temp_root / "downmixed.wav"
    assert calls["loudnorm_sr"] == 8000
    assert calls["denoise_input"] == temp_root / "loudnorm.wav"
    assert calls["sr"] == 8000
    assert calls["ch"] == 1
    assert calls["denoise_sr"] == 8000
    assert result.metrics.snr_before == 1.0
    assert result.metrics.snr_after == 3.0
    assert result.metrics.snr_delta == 2.0
    assert result.profile == "cpu"

    result.cleanup()
    assert temp_dir.cleaned is True
