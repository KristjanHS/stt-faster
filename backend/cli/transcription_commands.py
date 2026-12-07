"""CLI commands for transcription processing."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import shutil
import subprocess  # nosec B404
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Annotated, Any
from collections.abc import Callable

import typer

from backend.cli.ui import (
    console,
    display_config_table,
    display_multi_variant_summary,
    display_processing_summary,
    display_run_statistics,
)
from backend.config import setup_logging
from backend.processor import TranscriptionProcessor
from backend.run_config import RunConfig
from backend.transcribe import candidate_languages
from backend.services.factory import ServiceFactory
from backend.variants.registry import get_variant_by_number
from backend.variants.variant import Variant

LOGGER = logging.getLogger(__name__)


def _get_git_commit_hash() -> str | None:
    """Get the current git commit hash if available.

    Returns:
        Git commit hash as string, or None if not available
    """
    try:
        # Find git executable using shutil.which for security
        git_path = shutil.which("git")
        if not git_path:
            return None

        result = subprocess.run(  # nosec B603 - git path validated via shutil.which
            [git_path, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _get_variant_overrides(variant: Variant) -> dict[str, Any]:
    """Extract overridden transcription config fields from variant.

    Args:
        variant: Variant instance

    Returns:
        Dictionary of all explicitly set fields in the variant config
    """
    config = variant.transcription_config

    # Use to_kwargs() to get all explicitly set fields (public API)
    # This returns only fields that were explicitly set via config.set()
    if hasattr(config, "to_kwargs"):
        result: dict[str, Any] = config.to_kwargs()  # type: ignore[reportUnknownVariableType]
        return result

    # Fallback: check common fields if to_kwargs() is not available
    # This should rarely happen, but provides backward compatibility
    overrides: dict[str, Any] = {}
    common_fields = [
        "beam_size",
        "chunk_length",
        "no_speech_threshold",
        "logprob_threshold",
        "condition_on_previous_text",
        "vad_filter",
        "word_timestamps",
        "task",
        "patience",
        "vad_parameters",
    ]
    for field in common_fields:
        value = getattr(config, field, None)
        if value is not None:
            overrides[field] = value

    return overrides


def _format_overrides_concise(overrides: dict[str, Any]) -> str:
    """Format overrides dictionary into a concise string.

    Args:
        overrides: Dictionary of override values

    Returns:
        Concise string representation, e.g., "vad_filter=false, chunk_length=30, beam_size=5"
    """
    if not overrides:
        return "none"

    # Format each key-value pair concisely
    parts: list[str] = []
    for key, value in sorted(overrides.items()):
        # Handle special formatting for common types
        if isinstance(value, bool):
            parts.append(f"{key}={str(value).lower()}")
        elif isinstance(value, dict):
            # For dicts like vad_parameters, show a compact representation
            dict_items: list[tuple[str, Any]] = list(value.items())  # type: ignore[reportUnknownArgumentType]
            dict_str = ",".join(f"{k}={v}" for k, v in sorted(dict_items))
            parts.append(f"{key}={{{dict_str}}}")
        elif isinstance(value, (int, float)):
            parts.append(f"{key}={value}")
        elif isinstance(value, str):
            # For strings, show without quotes for common values
            parts.append(f"{key}={value}")
        else:
            # For other types, use string representation
            parts.append(f"{key}={value}")

    return ", ".join(parts)


def _configure_logging(verbose: bool) -> None:
    """Configure logging levels based on verbosity.

    Args:
        verbose: If True, show DEBUG logs. If False, show only WARNING+ for noisy modules.
    """
    # First, setup base logging from config
    setup_logging()

    # Then apply CLI-specific overrides
    if verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO
        # Reduce noise from internal modules in non-verbose mode
        logging.getLogger("backend.processor").setLevel(logging.WARNING)
        logging.getLogger("backend.model_loader").setLevel(logging.WARNING)
        logging.getLogger("faster_whisper").setLevel(logging.WARNING)
        # Keep important progress loggers at INFO
        logging.getLogger("backend.variants.executor").setLevel(logging.INFO)
        logging.getLogger("backend.variants.preprocess_steps").setLevel(logging.INFO)

    # Update root logger level without resetting handlers
    root = logging.getLogger()
    root.setLevel(level)

    # Ensure console handler uses message-only format (file handler keeps full format)
    for handler in root.handlers:
        if not isinstance(handler, TimedRotatingFileHandler):
            # This is a console handler - ensure it uses message-only format
            handler.setFormatter(logging.Formatter("%(message)s"))


def _parse_variant_numbers(args: argparse.Namespace) -> tuple[list[int], str | None]:
    """Parse variant numbers from command-line arguments.

    Args:
        args: Parsed command-line arguments

    Returns:
        Tuple of (variant_numbers list, error_message or None)
    """
    variant_numbers: list[int] = []
    if args.variants:
        try:
            variant_numbers = [int(v.strip()) for v in args.variants.split(",")]
        except ValueError:
            return [], f"Invalid variant list format: {args.variants}"
    elif args.variant is not None:
        variant_numbers = [args.variant]
    else:
        # Default to variant 1
        variant_numbers = [1]

    return variant_numbers, None


def _validate_variants(variant_numbers: list[int]) -> tuple[list[Any], str | None]:  # noqa: ANN401
    """Validate that all variant numbers exist.

    Args:
        variant_numbers: List of variant numbers to validate

    Returns:
        Tuple of (variants list, error_message or None)
    """
    variants: list[Variant] = []
    for num in variant_numbers:
        variant = get_variant_by_number(num)
        if variant is None:
            return [], f"Invalid variant number: {num}"
        variants.append(variant)
    return variants, None


def _process_single_variant(
    args: argparse.Namespace,
    input_folder: Path,
    variant: Any,  # noqa: ANN401
    *,
    run_log_path: Path | None = None,
    model_picker: Callable[[str], Any] | None = None,
) -> int:
    """Process files with a single variant.

    Args:
        args: Parsed command-line arguments
        input_folder: Path to input folder
        variant: Variant instance
        run_log_path: JSONL run-log location; ``None`` = XDG default.
        model_picker: Override for :func:`backend.transcribe.pick_model`; ``None`` = real loader.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    # Display configuration using Rich
    display_config_table(
        str(input_folder),
        args.preset,
        variant.number,
        variant.name,
        args.language,
        args.output_format,
    )

    LOGGER.debug("Starting transcription processing")
    LOGGER.debug("Input folder: %s", input_folder)
    LOGGER.debug("Model preset: %s", args.preset)
    LOGGER.debug("Using variant %d: %s", variant.number, variant.name)

    try:
        # Create run configuration
        run_config = RunConfig.from_env_and_variant(input_folder, variant)
        run_config.model_preset = args.preset
        run_config.language = args.language
        run_config.output_format = args.output_format
        run_config.diarize = args.diarize
        run_config.num_speakers = args.num_speakers

        # Create services using factory
        transcription_service = ServiceFactory.create_transcription_service(
            variant=variant,
            preset=args.preset,
            language=args.language,
            output_format=args.output_format,
            diarize=args.diarize,
            num_speakers=args.num_speakers,
            model_picker=model_picker,
        )
        run_log = ServiceFactory.create_run_log(run_log_path)
        file_mover = ServiceFactory.create_file_mover()
        output_writer = ServiceFactory.create_output_writer(include_timestamps=getattr(args, "timestamps", True))

        processor = TranscriptionProcessor(
            transcription_service=transcription_service,
            run_log=run_log,
            file_mover=file_mover,
            output_writer=output_writer,
            run_config=run_config,
        )

        results = processor.process_folder()

        # Display summary using Rich
        display_processing_summary(results)

        run_stats = results.get("run_statistics")
        if run_stats:
            display_run_statistics(run_stats)

        return 0

    except Exception as error:
        console.print(f"[red]Processing failed:[/red] {error}")
        if getattr(args, "verbose", False):
            LOGGER.exception("Full error details:")
        return 1


def _run_single_variant(
    variant: Variant,
    args: argparse.Namespace,
    input_folder: Path,
    run_folder: Path,
    *,
    run_log_path: Path | None = None,
    model_picker: Callable[[str], Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Process one variant inside a multi-variant run.

    Returns (variant_meta, results): the metadata block destined for
    ``run_meta.json`` and the per-variant counts dict consumed by the
    overall summary. On failure the returned dicts encode the error
    rather than raising — multi-variant runs must continue past a
    single failing variant.
    """
    overrides = _get_variant_overrides(variant)
    overrides_str = _format_overrides_concise(overrides)
    console.print(f"\n[cyan]Running variant {variant.number}: {variant.name}[/cyan] (overrides: {overrides_str})")

    try:
        run_config = RunConfig.from_env_and_variant(input_folder, variant)
        run_config.model_preset = args.preset
        run_config.language = args.language
        run_config.output_format = args.output_format
        run_config.diarize = args.diarize
        run_config.num_speakers = args.num_speakers

        transcription_service = ServiceFactory.create_transcription_service(
            variant=variant,
            preset=args.preset,
            language=args.language,
            output_format=args.output_format,
            diarize=args.diarize,
            num_speakers=args.num_speakers,
            model_picker=model_picker,
        )
        run_log = ServiceFactory.create_run_log(run_log_path)
        file_mover = ServiceFactory.create_file_mover()
        output_writer = ServiceFactory.create_output_writer(include_timestamps=getattr(args, "timestamps", True))

        processor = TranscriptionProcessor(
            transcription_service=transcription_service,
            run_log=run_log,
            file_mover=file_mover,
            output_writer=output_writer,
            run_config=run_config,
            disable_file_moving=True,
        )

        # Single run folder for all variants; the processor prefixes filenames
        # with variant number so outputs don't collide.
        processor.processed_folder = run_folder
        processor.failed_folder = run_folder / "failed"
        processor._output_base_dir = run_folder  # type: ignore[reportPrivateUsage]
        processor._variant_number = variant.number  # type: ignore[reportPrivateUsage]
        processor._variant_name = variant.name  # type: ignore[reportPrivateUsage]
        processor.processed_folder.mkdir(exist_ok=True, parents=True)
        processor.failed_folder.mkdir(exist_ok=True, parents=True)

        results = processor.process_folder()

        json_files = list(run_folder.glob(f"variant_{variant.number:03d}_{variant.name}_*.json"))
        json_filename = json_files[0].name if json_files else None

        transcription_config = variant.transcription_config
        variant_meta: dict[str, Any] = {
            "variant_number": variant.number,
            "variant_name": variant.name,
            "json_filename": json_filename,
            "transcription_config": {
                "beam_size": getattr(transcription_config, "beam_size", None),
                "chunk_length": getattr(transcription_config, "chunk_length", None),
                "no_speech_threshold": getattr(transcription_config, "no_speech_threshold", None),
                "logprob_threshold": getattr(transcription_config, "logprob_threshold", None),
                "vad_filter": getattr(transcription_config, "vad_filter", None),
                "condition_on_previous_text": getattr(transcription_config, "condition_on_previous_text", None),
            },
            "results": {
                "succeeded": results.get("succeeded", 0),
                "failed": results.get("failed", 0),
            },
        }

        console.print(
            f"[green]✓[/green] Variant {variant.number} completed: "
            f"{results.get('succeeded', 0)} succeeded, {results.get('failed', 0)} failed"
        )
        return variant_meta, results

    except Exception as error:
        console.print(f"[red]✗[/red] Variant {variant.number} failed: {error}")
        if getattr(args, "verbose", False):
            LOGGER.exception("Full error details:")
        failed_meta: dict[str, Any] = {
            "variant_number": variant.number,
            "variant_name": variant.name,
            "error": str(error),
            "results": {"succeeded": 0, "failed": 0},
        }
        failed_results: dict[str, Any] = {"succeeded": 0, "failed": 0, "error": str(error)}
        return failed_meta, failed_results


def _process_multi_variant(
    args: argparse.Namespace,
    input_folder: Path,
    variants: list[Any],  # noqa: ANN401
    *,
    run_log_path: Path | None = None,
    model_picker: Callable[[str], Any] | None = None,
) -> int:
    """Process files with multiple variants.

    Args:
        args: Parsed command-line arguments
        input_folder: Path to input folder
        variants: List of variant instances
        run_log_path: JSONL run-log location; ``None`` = XDG default.
        model_picker: Override for :func:`backend.transcribe.pick_model`; ``None`` = real loader.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    console.print(f"\n[bold]Running {len(variants)} variants[/bold]")

    git_commit = _get_git_commit_hash()
    timestamp = datetime.now()
    timestamp_str = timestamp.isoformat()
    timestamp_folder = timestamp.strftime("%Y-%m-%dT%H-%M-%S")

    run_folder = input_folder / timestamp_folder
    run_folder.mkdir(exist_ok=True)

    all_variant_metadata: list[dict[str, Any]] = []
    all_results: dict[int, dict[str, Any]] = {}

    for variant in variants:
        variant_meta, results = _run_single_variant(
            variant, args, input_folder, run_folder, run_log_path=run_log_path, model_picker=model_picker
        )
        all_variant_metadata.append(variant_meta)
        all_results[variant.number] = results

    # Write single run_meta.json with all variants
    run_meta = {
        "timestamp": timestamp_str,
        "git_commit_hash": git_commit,
        "preset": args.preset,
        "language": args.language,
        "output_format": args.output_format,
        "diarize": args.diarize,
        "num_speakers": args.num_speakers,
        "variants": all_variant_metadata,
        "summary": {
            "total_variants": len(variants),
            "total_succeeded": sum(int(r.get("succeeded", 0)) for r in all_results.values()),
            "total_failed": sum(int(r.get("failed", 0)) for r in all_results.values()),
        },
    }

    meta_path = run_folder / "run_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)

    # Display overall summary
    total_succeeded = sum(int(r.get("succeeded", 0)) for r in all_results.values())
    total_failed = sum(int(r.get("failed", 0)) for r in all_results.values())
    display_multi_variant_summary(len(variants), total_succeeded, total_failed, str(run_folder))

    return 0 if total_failed == 0 else 1


def _pyannote_installed() -> bool:
    # The lean install (no cpu/cu130 extra) ships without pyannote.audio.
    try:
        return importlib.util.find_spec("pyannote.audio") is not None
    except ModuleNotFoundError:
        return False


def cmd_process(
    args: argparse.Namespace,
    *,
    run_log_path: Path | None = None,
    model_picker: Callable[[str], Any] | None = None,
    pyannote_installed: Callable[[], bool] = _pyannote_installed,
    process_single_variant: Callable[..., int] = _process_single_variant,
) -> int:
    """Process audio files in the specified folder.

    Args:
        args: Parsed command-line arguments
        run_log_path: JSONL run-log location (test seam); ``None`` resolves the
            XDG default via :func:`backend.config.get_default_run_log_path`.
        model_picker: Override for :func:`backend.transcribe.pick_model` (test
            seam); ``None`` = the real loader.
        pyannote_installed: Probe for the optional pyannote.audio dependency (test seam).
        process_single_variant: Single-variant runner (test seam).

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    # Configure logging based on verbosity
    _configure_logging(getattr(args, "verbose", False))

    input_folder = Path(args.input_folder)

    if not input_folder.exists():
        console.print(f"[red]Error:[/red] Input folder does not exist: {input_folder}")
        return 1

    if not input_folder.is_dir():
        console.print(f"[red]Error:[/red] Input path is not a directory: {input_folder}")
        return 1

    try:
        candidate_languages(getattr(args, "language", None))
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1

    if getattr(args, "diarize", False) and not pyannote_installed():
        console.print(
            "[yellow]Warning:[/yellow] pyannote.audio is not installed — continuing WITHOUT speaker "
            "diarization. Re-sync with `--extra cpu` (or `--extra cu130`) to enable it."
        )
        args.diarize = False

    # Parse and validate variants
    variant_numbers, error = _parse_variant_numbers(args)
    if error:
        console.print(f"[red]Error:[/red] {error}")
        return 1

    variants, error = _validate_variants(variant_numbers)
    if error:
        console.print(f"[red]Error:[/red] {error}")
        return 1

    # If single variant, use original behavior (backward compatible)
    if len(variants) == 1:
        return process_single_variant(
            args, input_folder, variants[0], run_log_path=run_log_path, model_picker=model_picker
        )
    else:
        # Multi-variant mode
        return _process_multi_variant(
            args, input_folder, variants, run_log_path=run_log_path, model_picker=model_picker
        )


def create_app(*, process_fn: Callable[[argparse.Namespace], int] = cmd_process) -> typer.Typer:
    """Build the ``transcribe`` Typer app; ``process_fn`` receives the parsed namespace (test seam)."""
    cli = typer.Typer(name="transcribe", help="Transcription processing commands")

    def process(
        input_folder: Annotated[str, typer.Argument(help="Path to input folder containing audio files")],
        preset: Annotated[str, typer.Option("--preset", "-p", help="Model preset name")] = "et-large",
        language: Annotated[
            str | None,
            typer.Option(
                "--language",
                "-l",
                help="Language code, 'multi' (per-segment auto-detect), or 'en+ja' (auto-detect among those)",
            ),
        ] = None,
        output_format: Annotated[
            str, typer.Option("--output-format", "-f", help="Output format: txt, json, or both")
        ] = "both",
        variant: Annotated[int | None, typer.Option("--variant", "-v", help="Variant number")] = None,
        variants: Annotated[
            str | None, typer.Option("--variants", help="Comma-separated list of variant numbers")
        ] = None,
        verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Verbose output")] = False,
        diarize: Annotated[
            bool, typer.Option("--diarize/--no-diarize", help="Run pyannote speaker diarization (default: enabled)")
        ] = True,
        num_speakers: Annotated[int, typer.Option("--num-speakers", help="Number of speakers to diarize")] = 2,
        timestamps: Annotated[
            bool, typer.Option("--timestamps/--no-timestamps", help="Prefix TXT lines with segment times (default: on)")
        ] = True,
    ) -> None:
        """Process audio files in the specified folder."""
        # Create argparse-like namespace for backward compatibility
        args = argparse.Namespace()
        args.input_folder = input_folder
        args.preset = preset
        args.language = language
        args.output_format = output_format
        args.variant = variant
        args.variants = variants
        args.verbose = verbose
        args.diarize = diarize
        args.num_speakers = num_speakers
        args.timestamps = timestamps

        exit_code = process_fn(args)
        if exit_code != 0:
            raise typer.Exit(exit_code)

    cli.command()(process)
    return cli


# Typer app for the unified CLI
app = create_app()
