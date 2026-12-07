"""Unit tests for the new variant system (backend/variants/).

These tests validate the new variant architecture independently from the legacy system.
The legacy system remains untouched and functional.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


from backend.preprocess.config import TranscriptionConfig
from backend.variants.registry import (
    get_all_variants,
    get_builtin_variants,
    get_variant_by_name,
    get_variant_by_number,
)
from backend.variants.transcription_presets import create_minimal_config
from backend.variants.variant import PreprocessStep, Variant


class TestVariantRegistry:
    """Tests for variant registry functionality."""

    def test_get_builtin_variants_returns_active_set(self) -> None:
        """get_builtin_variants returns exactly the active variants, in registry order."""
        variants = get_builtin_variants()
        assert [v.number for v in variants] == [60, 61, 62, 63]

    def test_all_variants_have_required_fields(self) -> None:
        """Test that all variants have required fields."""
        variants = get_builtin_variants()
        for variant in variants:
            assert isinstance(variant, Variant)
            assert variant.name
            assert variant.number > 0
            assert isinstance(variant.transcription_config, TranscriptionConfig)
            # Variants should have either preprocess_steps or custom_preprocess_runner
            assert variant.preprocess_steps is not None
            # Custom runner is optional, but if present it should be callable
            if variant.custom_preprocess_runner is not None:
                assert callable(variant.custom_preprocess_runner)

    def test_variant_numbers_are_unique(self) -> None:
        """Test that variant numbers are unique."""
        all_variants = get_all_variants()
        numbers = [v.number for v in all_variants]
        assert len(numbers) == len(set(numbers)), "Variant numbers must be unique"

    def test_variant_names_are_unique(self) -> None:
        """Test that variant names are unique."""
        all_variants = get_all_variants()
        names = [v.name for v in all_variants]
        assert len(names) == len(set(names)), "Variant names must be unique"

    def test_all_defined_variants_exist(self) -> None:
        """Test that all defined variants can be accessed by number."""
        all_variants = get_all_variants()

        # Verify all variants are accessible by number
        for variant in all_variants:
            found = get_variant_by_number(variant.number)
            assert found is not None, f"Variant {variant.number} should be accessible by number"
            assert found.number == variant.number
            assert found.name == variant.name

    def test_variants_with_no_preprocessing(self) -> None:
        """Test that variants with no preprocessing steps are correctly structured."""
        all_variants = get_all_variants()
        no_prep_variants = [v for v in all_variants if len(v.preprocess_steps) == 0]

        assert len(no_prep_variants) > 0, "At least one variant should have no preprocessing"

        for variant in no_prep_variants:
            assert isinstance(variant.transcription_config, TranscriptionConfig)
            assert variant.custom_preprocess_runner is None or callable(variant.custom_preprocess_runner)

    def test_get_variant_by_number(self) -> None:
        """Test getting variant by number."""
        all_variants = get_all_variants()
        assert len(all_variants) > 0, "No variants defined - this test requires at least one variant to be configured"

        # Test with an actual variant
        test_variant = all_variants[0]
        variant = get_variant_by_number(test_variant.number)
        assert variant is not None
        assert variant.number == test_variant.number
        assert variant.name == test_variant.name

        # Test non-existent variant
        variant = get_variant_by_number(999)
        assert variant is None

    def test_get_variant_by_name(self) -> None:
        """Test getting variant by name."""
        all_variants = get_all_variants()
        assert len(all_variants) > 0, "No variants defined - this test requires at least one variant to be configured"

        # Test with an actual variant
        test_variant = all_variants[0]
        variant = get_variant_by_name(test_variant.name)
        assert variant is not None
        assert variant.name == test_variant.name
        assert variant.number == test_variant.number

        # Test non-existent variant
        variant = get_variant_by_name("nonexistent_variant")
        assert variant is None

    def test_variant_preprocess_steps_structure(self) -> None:
        """Test that preprocess steps have correct structure for standard variants."""
        variants = get_all_variants()
        valid_step_types = (
            "ffmpeg",
            "denoise",
            "resample",
            "loudnorm_only",
            "loudnorm_highpass",
            "dynaudnorm",
            "denoise_custom",
            "highlow_aform_loudnorm",
            "highlow_nosampl_loudnorm",
            "aresampl_loudnorm_fixed",
            "aresampl_loudnorm_fixed2",
            "loudnorm_2pass_linear",
            "limiter_only",
            "volume_limiter",
            "peak_normalize_2pass",
            "sox_peak_normalize",
            "compressor_limiter",
            "dynaudnorm_conservative",
        )
        for variant in variants:
            # Only check variants without custom runners
            if variant.custom_preprocess_runner is None:
                for step in variant.preprocess_steps:
                    assert isinstance(step, PreprocessStep)
                    assert step.name
                    assert step.step_type in valid_step_types, f"Invalid step_type: {step.step_type}"
                    assert isinstance(step.enabled, bool)


class TestVariantExecutor:
    """Tests for variant executor functionality."""

    def test_execute_variant_returns_success_result(self, tmp_path: Path) -> None:
        """execute_variant wraps the transcriber's result in the success envelope."""
        from backend.variants.executor import execute_variant

        transcript = {"segments": [{"start": 0.0, "end": 1.5, "text": " Tere"}], "duration": 1.5, "language": "et"}
        variant = get_variant_by_number(1)  # baseline_true_defaults
        assert variant is not None
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake audio data")

        result = execute_variant(
            variant=variant,
            audio_path=str(audio_file),
            baseline_transcriber=lambda **_: transcript,
        )

        elapsed = result.pop("elapsed_seconds")
        assert result == {
            "variant": variant.name,
            "variant_number": 1,
            "status": "success",
            "result": transcript,
            "output_files": {},
        }
        assert elapsed >= 0.0

    def test_execute_variant_writes_output_files(self, tmp_path: Path) -> None:
        """With an output base path + suffix, execute_variant writes the TXT and JSON outputs."""
        from backend.run_config import VariantRunContext
        from backend.variants.executor import execute_variant

        transcript = {"segments": [{"start": 0.0, "end": 1.5, "text": " Tere"}], "duration": 1.5, "language": "et"}
        variant = get_variant_by_number(1)
        assert variant is not None
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake audio data")
        context = VariantRunContext(output_base_path=tmp_path / "talk.wav", datetime_suffix="20261207T1200")

        result = execute_variant(
            variant=variant,
            audio_path=str(audio_file),
            context=context,
            baseline_transcriber=lambda **_: transcript,
        )

        stem = f"1_{variant.name}_talk_20261207T1200"
        assert result["output_files"] == {"txt": str(tmp_path / f"{stem}.txt"), "json": str(tmp_path / f"{stem}.json")}
        assert (tmp_path / f"{stem}.txt").read_text(encoding="utf-8") == "[00:00:00.00 --> 00:00:01.50] Tere\n"
        assert json.loads((tmp_path / f"{stem}.json").read_text(encoding="utf-8")) == transcript

    def test_execute_variant_forwards_diarize_kwargs(self, tmp_path: Path) -> None:
        """execute_variant must forward diarize / num_speakers into the underlying helper."""
        from backend.variants import executor as executor_mod

        captured: dict[str, Any] = {}

        def fake_baseline(**kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"segments": [], "duration": 0.0, "language": "et"}

        variant = get_variant_by_number(1)  # baseline_true_defaults
        assert variant is not None

        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake audio data")

        result = executor_mod.execute_variant(
            variant=variant,
            audio_path=str(audio_file),
            preset="et-large",
            language="et",
            diarize=True,
            num_speakers=3,
            baseline_transcriber=fake_baseline,
        )

        assert result["status"] == "success"
        assert captured.get("diarize") is True
        assert captured.get("num_speakers") == 3


class TestVariantFiltering:
    """Tests for variant filtering functionality."""

    def test_filter_variants_by_number(self) -> None:
        """Test filtering variants by number."""
        variants = get_builtin_variants()
        # Filter out one variant
        assert len(variants) > 0, "No active variants to test - this test requires at least one active variant"

        skip_set = {variants[0].number}  # Skip the first active variant
        filtered = [v for v in variants if v.number not in skip_set]

        # Should have remaining active variants (one less than original)
        assert len(filtered) == len(variants) - 1
        # Filtered variants should not include the skipped one
        for variant in filtered:
            assert variant.number not in skip_set

    def test_filter_variants_by_name(self) -> None:
        """Test filtering variants by name."""
        variants = get_builtin_variants()
        skip_names = {"no_preprocessing", "noprep_minimal", "ffmpeg_only"}
        filtered = [v for v in variants if v.name not in skip_names]

        # All filtered variants should not be in skip list
        for variant in filtered:
            assert variant.name not in skip_names

    def test_all_variants_accessible_after_filtering(self) -> None:
        """Test that all variants remain accessible after filtering."""
        variants = get_builtin_variants()
        assert len(variants) > 0, "No active variants to test - this test requires at least one active variant"

        # Skip one active variant
        skip_set = {variants[0].number}
        filtered = [v for v in variants if v.number not in skip_set]

        # Should have one less variant after filtering
        assert len(filtered) == len(variants) - 1

        # Verify all variants (including inactive) are still accessible by number
        # Test that all variants in the registry are accessible by their number
        all_variants = get_all_variants()
        for variant in all_variants:
            retrieved = get_variant_by_number(variant.number)
            assert retrieved is not None, f"Variant {variant.number} should be accessible by number"
            assert retrieved.number == variant.number, "Retrieved variant should have correct number"


class TestVariantDataStructures:
    """Tests for variant data structure integrity."""

    def test_preprocess_step_dataclass(self) -> None:
        """Test PreprocessStep dataclass structure."""
        step = PreprocessStep(
            name="test_step",
            enabled=True,
            step_type="ffmpeg",
            config={"key": "value"},
        )
        assert step.name == "test_step"
        assert step.enabled is True
        assert step.step_type == "ffmpeg"
        assert step.config == {"key": "value"}

    def test_variant_dataclass(self) -> None:
        """Test Variant dataclass structure."""
        config = create_minimal_config()
        variant = Variant(
            name="test_variant",
            number=99,
            preprocess_steps=[],
            transcription_config=config,
        )
        assert variant.name == "test_variant"
        assert variant.number == 99
        assert variant.preprocess_steps == []
        assert variant.transcription_config == config
        assert variant.custom_preprocess_runner is None

    def test_variant_with_custom_runner(self, tmp_path: Path) -> None:
        """execute_variant routes preprocessing through the variant's custom runner."""
        from backend.variants.executor import execute_variant
        from backend.variants.transcription_presets import create_baseline_config

        runner_calls: list[tuple[str, dict[str, Any]]] = []

        def dummy_runner(path: str, config: Any, **kwargs: Any) -> str:
            runner_calls.append((path, kwargs))
            return "preprocessed"

        def fake_baseline(**kwargs: Any) -> dict[str, Any]:
            return {"preprocessed": kwargs["preprocess_runner"](kwargs["path"], kwargs["preprocess_config"])}

        variant = Variant(
            name="custom_variant",
            number=98,
            preprocess_steps=[],
            transcription_config=create_baseline_config(),
            custom_preprocess_runner=dummy_runner,
        )
        audio_file = tmp_path / "clip.wav"
        audio_file.write_bytes(b"fake audio data")

        result = execute_variant(variant=variant, audio_path=str(audio_file), baseline_transcriber=fake_baseline)

        assert result["result"] == {"preprocessed": "preprocessed"}
        assert runner_calls == [
            (
                str(audio_file),
                {
                    "variant_number": 98,
                    "variant_description": "custom_variant",
                    "base_name": "clip",
                    "datetime_suffix": None,
                    "output_dir": None,
                    "copy_intermediate": False,
                },
            )
        ]


class TestVariantPresets:
    """Tests for variant transcription configs."""

    def test_all_variant_configs_are_valid(self) -> None:
        """Test that all variant transcription configs are valid TranscriptionConfig instances.

        This ensures that all variants can produce valid configs that could be passed to
        model.transcribe() without missing required fields.
        """
        all_variants = get_all_variants()

        for variant in all_variants:
            config = variant.transcription_config
            assert isinstance(config, TranscriptionConfig), (
                f"Variant {variant.number} ({variant.name}) must have TranscriptionConfig instance"
            )

            # Verify essential fields are present and have valid types
            assert isinstance(config.beam_size, int), f"Variant {variant.number}: beam_size must be int"
            assert config.beam_size > 0, f"Variant {variant.number}: beam_size must be positive"
            assert isinstance(config.word_timestamps, bool), f"Variant {variant.number}: word_timestamps must be bool"
            assert config.task in ("transcribe", "translate"), (
                f"Variant {variant.number}: task must be 'transcribe' or 'translate'"
            )

            assert config.chunk_length > 0, f"Variant {variant.number}: chunk_length must be positive"
            assert config.patience > 0, f"Variant {variant.number}: patience must be positive"
            assert 0.0 <= config.no_speech_threshold <= 1.0, (
                f"Variant {variant.number}: no_speech_threshold must be a probability"
            )

    def test_minimal_config_variants(self) -> None:
        """Test that variants with minimal config are correctly identified."""
        from backend.variants.executor import is_minimal_config
        from backend.variants.transcription_presets import create_minimal_config

        # Verify that create_minimal_config() creates a config that is_minimal_config() identifies correctly
        minimal_config = create_minimal_config()
        assert is_minimal_config(minimal_config), "create_minimal_config() should create a config identified as minimal"

        all_variants = get_all_variants()

        # Identify variants that use minimal config using the executor's function
        minimal_variants = []
        for variant in all_variants:
            config = variant.transcription_config
            if is_minimal_config(config):
                minimal_variants.append(variant)

        # Verify minimal config variants can be identified
        # Note: Currently no variants use minimal config, but the system supports it
        # This test verifies that is_minimal_config() works correctly
        # If variants using create_minimal_config() are added in the future, they should be identified here
        for variant in minimal_variants:
            assert is_minimal_config(variant.transcription_config), (
                f"Variant {variant.number} should be identified as minimal config"
            )

    def test_baseline_config_to_kwargs_is_empty(self) -> None:
        """Test that baseline config returns empty kwargs (true baseline)."""
        from backend.variants.transcription_presets import create_baseline_config

        baseline = create_baseline_config()
        kwargs = baseline.to_kwargs()

        # True baseline should have no explicit fields
        assert kwargs == {}, f"Baseline config should return empty kwargs, got {kwargs}"

    def test_no_vad_baseline_config_to_kwargs_has_only_vad_filter(self) -> None:
        """Test that no-VAD baseline config only has vad_filter=False."""
        from backend.variants.transcription_presets import create_no_vad_baseline_config

        baseline = create_no_vad_baseline_config()
        kwargs = baseline.to_kwargs()

        # No-VAD baseline should only have vad_filter=False
        assert kwargs == {"vad_filter": False}, (
            f"No-VAD baseline config should only have vad_filter=False, got {kwargs}"
        )

    def test_minimal_config_to_kwargs_has_expected_keys(self) -> None:
        """Test that minimal config returns expected kwargs."""
        from backend.variants.transcription_presets import create_minimal_config

        minimal = create_minimal_config()
        kwargs = minimal.to_kwargs()

        # Minimal config should have at least beam_size, word_timestamps, task
        assert "beam_size" in kwargs, "Minimal config should have beam_size"
        assert "word_timestamps" in kwargs, "Minimal config should have word_timestamps"
        assert "task" in kwargs, "Minimal config should have task"
        assert kwargs["beam_size"] == 5, "Minimal config beam_size should be 5"
        assert kwargs["word_timestamps"] is True, "Minimal config word_timestamps should be True"
        assert kwargs["task"] == "transcribe", "Minimal config task should be 'transcribe'"

    def test_baseline_config_guard_in_executor(self) -> None:
        """Test that baseline configs are correctly identified and guarded."""
        from backend.variants.executor import is_baseline_config
        from backend.variants.transcription_presets import create_baseline_config, create_no_vad_baseline_config

        # True baseline (empty)
        baseline = create_baseline_config()
        assert is_baseline_config(baseline), "True baseline should be identified as baseline"

        # No-VAD baseline (only vad_filter=False)
        no_vad_baseline = create_no_vad_baseline_config()
        assert is_baseline_config(no_vad_baseline), "No-VAD baseline should be identified as baseline"

        # Verify to_kwargs() works correctly
        assert baseline.to_kwargs() == {}, "True baseline should have empty kwargs"
        assert no_vad_baseline.to_kwargs() == {"vad_filter": False}, "No-VAD baseline should have vad_filter=False"


class TestVariantCompatibility:
    """Tests to ensure variant system compatibility with legacy expectations."""

    def test_variant_output_keys_match_legacy_format(self, tmp_path: Path) -> None:
        """Success and error envelopes carry the legacy run_variant() keys."""
        from backend.variants.executor import execute_variant

        def failing_baseline(**_: Any) -> dict[str, Any]:
            raise RuntimeError("model exploded")

        variant = get_variant_by_number(1)
        assert variant is not None
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"fake audio data")
        common = {"variant", "variant_number", "status", "elapsed_seconds", "output_files"}

        ok = execute_variant(variant=variant, audio_path=str(audio_file), baseline_transcriber=lambda **_: {})
        failed = execute_variant(variant=variant, audio_path=str(audio_file), baseline_transcriber=failing_baseline)

        assert set(ok) == common | {"result"}
        assert set(failed) == common | {"error"}
        assert (failed["status"], failed["error"], failed["output_files"]) == ("error", "model exploded", {})

    def test_variant_names_are_consistent(self) -> None:
        """Test that variant names are consistent across lookups."""
        all_variants = get_all_variants()

        # Verify that each variant can be found by both number and name
        for variant in all_variants:
            # Find by number
            found_by_number = get_variant_by_number(variant.number)
            assert found_by_number is not None, f"Variant {variant.number} should be findable by number"
            assert found_by_number.name == variant.name

            # Find by name
            found_by_name = get_variant_by_name(variant.name)
            assert found_by_name is not None, f"Variant '{variant.name}' should be findable by name"
            assert found_by_name.number == variant.number
            assert found_by_name.name == variant.name
