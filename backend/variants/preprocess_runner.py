"""Run a variant's preprocess steps through the step registry, copying intermediates on request."""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from rich import get_console

from backend.preprocess.config import PreprocessConfig
from backend.preprocess.io import inspect_audio
from backend.preprocess.metrics import PreprocessMetrics, StepMetrics
from backend.preprocess.orchestrator import PreprocessResult
from backend.variants.steps import StepRegistry

LOGGER = logging.getLogger(__name__)
console = get_console()  # shared with the progress bar's Live; a separate Console bypasses it


def _execute_step_with_registry(
    step: Any,  # PreprocessStep
    current_path: Path,
    temp_dir: TemporaryDirectory[str],
    merged_config: PreprocessConfig,
    step_index: int,
    *,
    copy_intermediate: bool = False,
    variant_number: int | None = None,
    variant_description: str | None = None,
    base_name: str | None = None,
    datetime_suffix: str | None = None,
    output_dir: Path | None = None,
    original_filename: str = "",
) -> tuple[Path, StepMetrics]:
    """Execute a preprocessing step using the registry system.

    Returns:
        Tuple of (output_path, step_metrics)
    """
    # Determine output path for this step
    output_path = Path(temp_dir.name) / f"{step.step_type}_{step_index}.wav"

    # Log step execution with parameters
    LOGGER.info("Running: %s (%s)", step.name, step.step_type)
    if step.config:
        # Typed config - show dataclass fields
        config_dict = step.config.__dict__
        params_str = ", ".join(f"{k}={v}" for k, v in config_dict.items() if not k.startswith("_"))
        LOGGER.info("  Config params: %s", params_str)
    LOGGER.info(
        "  Global params: sample_rate=%d, channels=%d",
        merged_config.target_sample_rate,
        merged_config.target_channels or 1,
    )

    # Create step instance and execute
    step_instance = StepRegistry.create_step(step.step_type, step.config)
    metrics = step_instance.execute(
        input_path=current_path,
        output_path=output_path,
        global_config=merged_config,
        step_index=step_index,
    )

    # Handle intermediate file copying if requested
    if copy_intermediate:
        stage_name = f"{step_index:02d}_{step.step_type}"
        _copy_intermediate_file(
            output_path,
            stage_name,
            variant_number,
            variant_description,
            base_name,
            datetime_suffix,
            output_dir,
            original_filename,
            merged_config.output_dir,
        )

    return output_path, metrics


def create_preprocess_runner(
    steps: list[Any],  # list[PreprocessStep]
    base_config: PreprocessConfig,
    *,
    variant_number: int | None = None,
    variant_description: str | None = None,
    base_name: str | None = None,
    datetime_suffix: str | None = None,
    output_dir: Path | None = None,
    copy_intermediate: bool = False,
) -> Callable[[str, PreprocessConfig], PreprocessResult]:
    """Create a preprocessing runner function from step definitions."""

    def preprocess_audio(input_path: str, config: PreprocessConfig) -> PreprocessResult:
        """Preprocess a single audio file."""
        start_time = time.time()
        step_metrics: list[StepMetrics] = []

        # Get audio info
        input_info = inspect_audio(Path(input_path))

        # Determine output path - use system temp dir as fallback if temp_dir is None
        import tempfile

        temp_dir_path = config.temp_dir or tempfile.gettempdir()
        output_path = Path(temp_dir_path) / f"preprocessed_{Path(input_path).stem}.wav"

        # Log preprocessing start
        LOGGER.info("Starting preprocessing: %s", Path(input_path).name)
        if steps:
            LOGGER.info("Steps: %s", [step.name for step in steps])
        else:
            LOGGER.info("No preprocessing steps configured")

        # Enable intermediate file copying if requested
        merged_config = config

        # Process steps
        current_path = Path(input_path)
        step_index = 0
        temp_dir = None  # Initialize to avoid unbound variable warning

        enabled_steps = [step for step in steps if step.enabled]

        if enabled_steps:
            temp_dir = TemporaryDirectory(prefix="stt-preprocess_", dir=merged_config.temp_dir)

            for step in enabled_steps:
                current_path, step_metric = _execute_step_with_registry(
                    step=step,
                    current_path=current_path,
                    temp_dir=temp_dir,
                    merged_config=merged_config,
                    step_index=step_index,
                    copy_intermediate=copy_intermediate,
                    variant_number=variant_number,
                    variant_description=variant_description,
                    base_name=base_name,
                    datetime_suffix=datetime_suffix,
                    output_dir=output_dir,
                    original_filename=Path(input_path).name,
                )
                step_metrics.append(step_metric)
                step_index += 1

            # Copy final result to output path
            shutil.copy2(str(current_path), str(output_path))
        else:
            # No preprocessing, just copy input to output
            shutil.copy2(str(input_path), str(output_path))

        # Calculate metrics
        total_duration = time.time() - start_time
        metrics = PreprocessMetrics(
            total_duration=total_duration,
            steps=step_metrics,
        )

        # Log completion
        LOGGER.info("Preprocessing completed in %.2fs", total_duration)
        if console.is_interactive:
            console.print(f"[green]✓[/green] Preprocessing completed in {total_duration:.2f}s")

        return PreprocessResult(
            output_path=output_path,
            input_info=input_info,
            metrics=metrics,
            profile="cpu",
            cleanup=temp_dir.cleanup if temp_dir else (lambda: None),
        )

    return preprocess_audio


def _copy_intermediate_file(
    source: Path,
    stage_prefix: str,
    variant_number: int | None,
    variant_description: str | None,
    base_name: str | None,
    datetime_suffix: str | None,
    output_dir: Path | None,
    original_filename: str,
    config_output_dir: str | None,
) -> None:
    """Copy intermediate file with variant naming if available, otherwise use standard naming."""
    import shutil

    if variant_number is not None and variant_description and base_name and datetime_suffix and output_dir:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            dest_file = (
                output_dir / f"{variant_number}_{variant_description}_{stage_prefix}_{base_name}_{datetime_suffix}.wav"
            )
            shutil.copy2(source, dest_file)
            LOGGER.debug("Copied intermediate file to: %s", dest_file)
        except Exception as exc:
            LOGGER.warning("Failed to copy intermediate file %s: %s", source, exc)
    else:
        # Fallback: copy to config output dir if specified
        if config_output_dir:
            try:
                config_output_dir_path = Path(config_output_dir)
                config_output_dir_path.mkdir(parents=True, exist_ok=True)
                dest_file = config_output_dir_path / f"{stage_prefix}_{Path(original_filename).stem}.wav"
                shutil.copy2(source, dest_file)
                LOGGER.debug("Copied intermediate file to fallback: %s", dest_file)
            except Exception as exc:
                LOGGER.warning("Failed to copy intermediate file to fallback %s: %s", source, exc)
