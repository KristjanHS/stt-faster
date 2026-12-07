"""File processing logic for transcription automation."""

import logging
import math
import time
from dataclasses import replace
from pathlib import Path
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Union

from backend.components import FileMoverPolicy, FileProcessor, FileProcessorSettings, FolderScanner, summarize_run
from backend.run_config import RunConfig
from backend.preprocess.io import AudioInfo, inspect_audio
from backend.progress import REPORTER, ProgressReporter
from backend.run_log import JsonlRunLog
from backend.services.interfaces import (
    FileMover,
    OutputWriter,
    TranscriptionService,
)
from backend.transcribe import DEFAULT_OUTPUT_FORMAT
from backend.types import FileProcessingStats

if TYPE_CHECKING:
    from backend.variants.variant import Variant

LOGGER = logging.getLogger(__name__)


def probe_duration(path: str, inspect: Callable[[Path], AudioInfo] = inspect_audio) -> float | None:
    """Audio seconds of ``path`` via ffprobe, or None when it can't be read — never raises (it only feeds an ETA)."""
    try:
        seconds = inspect(Path(path)).duration
    except Exception:
        LOGGER.debug("Duration probe failed for %s", path, exc_info=True)
        return None
    return seconds if seconds is not None and math.isfinite(seconds) else None


class TranscriptionProcessor:
    """Orchestrates audio file transcription using separate components."""

    def __init__(
        self,
        transcription_service: TranscriptionService,
        run_log: JsonlRunLog,
        file_mover: FileMover,
        output_writer: OutputWriter,
        run_config: RunConfig | None = None,
        # Backward compatibility parameters
        input_folder: str | Path | None = None,
        preset: str = "et-large",
        language: str | None = None,
        output_format: str | None = None,
        diarize: bool | None = None,
        num_speakers: int | None = None,
        variant: Union["Variant", None] = None,
        disable_file_moving: bool = False,
    ) -> None:
        """Initialize the processor with its component dependencies.

        Args:
            transcription_service: Service for transcribing audio files
            run_log: Append-only JSONL run log (one record per batch).
            file_mover: Service for moving files
            output_writer: Service for writing transcription output
            run_config: Complete run configuration with all settings (new API)
            input_folder: Folder containing audio files to process (legacy API)
            preset: Model preset for transcription (legacy API)
            language: Force specific language code (legacy API)
            output_format: Output format - "txt" or "json" (legacy API)
            variant: Optional variant to use for transcription (legacy API)
            disable_file_moving: If True, don't move files after processing (useful for multi-variant runs)
        """
        # Handle backward compatibility: create RunConfig from legacy parameters if needed
        if run_config is None:
            if input_folder is None:
                raise ValueError("Either run_config or input_folder must be provided")
            run_config = RunConfig.from_env_and_variant(Path(input_folder), variant)
            run_config.model_preset = preset
            run_config.language = language
            run_config.output_format = output_format or DEFAULT_OUTPUT_FORMAT
            if diarize is not None:
                run_config.diarize = diarize
            if num_speakers is not None:
                run_config.num_speakers = num_speakers

        self.run_config = run_config
        self.effective_config = run_config.get_effective_config()

        # Extract settings for backward compatibility and convenience
        self.input_folder = self.effective_config.input_folder
        self.preset = self.effective_config.model_preset
        self.language = self.effective_config.language
        self.output_format = self.effective_config.output_format
        self.diarize = self.effective_config.diarize
        self.num_speakers = self.effective_config.num_speakers

        # For backward compatibility with existing code that expects these attributes
        self.db = None  # Will be removed once all references are updated
        self._variant = variant

        # Initialize components
        self._folder_scanner = FolderScanner(self.input_folder)
        self._file_mover_policy = FileMoverPolicy(self.input_folder, file_mover)
        self._file_processor = FileProcessor(
            transcription_service=transcription_service,
            output_writer=output_writer,
            file_mover_policy=self._file_mover_policy,
            settings=FileProcessorSettings(
                preset=self.preset,
                language=self.language,
                output_format=self.output_format,
                disable_file_moving=disable_file_moving,
            ),
        )
        self._run_log = run_log

        # For backward compatibility
        self._move = file_mover.move

        LOGGER.debug("Processor initialized for folder: %s", self.input_folder)
        LOGGER.debug("Run configuration: %s", self.run_config.to_dict())

    @property
    def processed_folder(self) -> Path:
        """Get the processed folder path (backward compatibility)."""
        return self._file_mover_policy.processed_folder

    @processed_folder.setter
    def processed_folder(self, value: Path) -> None:
        """Set the processed folder path."""
        self._file_mover_policy.processed_folder = Path(value)

    @property
    def failed_folder(self) -> Path:
        """Get the failed folder path (backward compatibility)."""
        return self._file_mover_policy.failed_folder

    @failed_folder.setter
    def failed_folder(self, value: Path) -> None:
        """Set the failed folder path."""
        self._file_mover_policy.failed_folder = Path(value)

    def set_variant_output(self, run_folder: Path, number: int | None, name: str | None) -> None:
        """Write outputs under ``run_folder``, filenames prefixed with the variant number and name."""
        self._file_processor.settings = replace(
            self._file_processor.settings, output_base_dir=run_folder, variant_number=number, variant_name=name
        )

    def scan_folder(self) -> list[str]:
        """Scan the input folder for audio files.

        Returns:
            List of audio file paths found
        """
        return self._folder_scanner.scan_folder()

    def get_files_to_process(self) -> list[str]:
        """Get list of files to process (all files in input folder).

        File location is the source of truth:
        - Files in input folder = need processing
        - Files in processed/ = already done
        - Files in failed/ = previously failed

        Returns:
            List of file paths to process
        """
        return self._folder_scanner.get_files_to_process()

    def process_file(self, file_path: str) -> FileProcessingStats:
        """Process a single audio file.

        Args:
            file_path: Path to the audio file

        Returns:
            FileProcessingStats describing the outcome
        """
        return self._file_processor.process_file(file_path)

    def process_all_files(
        self,
        file_paths: list[str],
        reporter: ProgressReporter = REPORTER,
        probe: Callable[[str], float | None] = probe_duration,
    ) -> dict[str, Any]:
        """Process all files in the provided list.

        Args:
            file_paths: List of file paths to process

        Returns:
            Dictionary with file counts and per-file statistics
        """
        if not file_paths:
            LOGGER.debug("No files to process")
            return {"succeeded": 0, "failed": 0, "file_stats": []}

        LOGGER.debug("Processing %d files", len(file_paths))

        succeeded = 0
        failed = 0
        stats: list[FileProcessingStats] = []

        # Only the GUI channel consumes durations (its whole-job ETA); a lone file has no "later" to estimate.
        durations = [probe(path) for path in file_paths] if reporter.enabled and len(file_paths) > 1 else None
        try:
            for index, file_path in enumerate(file_paths, start=1):
                reporter.start_file(index, len(file_paths), durations if index == 1 else None)
                result = self.process_file(file_path)
                stats.append(result)
                if result.status == "completed":
                    succeeded += 1
                else:
                    failed += 1
        finally:
            reporter.close()

        LOGGER.info(
            "Processing complete: %d succeeded, %d failed",
            succeeded,
            failed,
        )

        return {"succeeded": succeeded, "failed": failed, "file_stats": stats}

    def process_folder(self) -> dict[str, Any]:
        """Main entry point: scan folder and process all files found.

        File location is the source of truth - if file is in the input folder,
        it needs processing. No database checks for "completed" status.

        Returns:
            Dictionary with processing results
        """
        LOGGER.debug("Starting folder processing")
        run_start = time.monotonic()

        # Use the effective config snapshot from run_config
        config_snapshot = self.effective_config.preprocess

        # Get all files in the input folder
        files_to_process = self.get_files_to_process()

        # Process them all
        results = self.process_all_files(files_to_process)
        results["files_found"] = len(files_to_process)
        total_processing_time = time.monotonic() - run_start
        results["run_statistics"] = summarize_run(
            run_log=self._run_log,
            results=results,
            config_snapshot=config_snapshot,
            total_processing_time=total_processing_time,
            input_folder=self.input_folder,
            preset=self.preset,
            language=self.language,
            output_format=self.output_format,
            diarize=self.diarize,
            num_speakers=self.num_speakers,
        )

        return results
