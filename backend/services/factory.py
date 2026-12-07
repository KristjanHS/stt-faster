"""Factory for creating service instances."""

from pathlib import Path
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

from backend.preprocess.config import PreprocessConfig, TranscriptionConfig
from backend.preprocess.orchestrator import PreprocessResult, preprocess_audio
from backend.run_log import JsonlRunLog
from backend.services.interfaces import (
    FileMover,
    OutputWriter,
    TranscriptionService,
)
from backend.services.json_output_writer import JsonOutputWriter
from backend.services.shutil_file_mover import ShutilFileMover
from backend.services.variant_transcription_service import VariantTranscriptionService
from backend.services.whisper_transcription_service import WhisperTranscriptionService

if TYPE_CHECKING:
    from backend.variants.variant import Variant


class ServiceFactory:
    """Factory for creating service instances."""

    @staticmethod
    def create_transcription_service(
        preprocess_config: PreprocessConfig | None = None,
        preprocess_runner: Callable[[str, PreprocessConfig], PreprocessResult] | None = None,
        transcription_config: TranscriptionConfig | None = None,
        variant: "Variant | None" = None,
        preset: str = "et-large",
        language: str | None = None,
        output_format: str = "txt",
        diarize: bool = True,
        num_speakers: int = 2,
        model_picker: Callable[[str], Any] | None = None,
    ) -> TranscriptionService:
        """Create transcription service with default implementations.

        ``model_picker`` overrides :func:`backend.transcribe.pick_model` (test
        seam); ``None`` = the real loader.
        """
        if variant is not None:
            # Create variant-aware service
            return VariantTranscriptionService(
                variant=variant,
                preset=preset,
                language=language,
                output_format=output_format,
                diarize=diarize,
                num_speakers=num_speakers,
                model_picker=model_picker,
            )

        # Create standard service with defaults
        if preprocess_config is None:
            preprocess_config = PreprocessConfig.from_env()
        if preprocess_runner is None:
            preprocess_runner = preprocess_audio
        if transcription_config is None:
            transcription_config = TranscriptionConfig.from_env()

        return WhisperTranscriptionService(
            preprocess_config=preprocess_config,
            preprocess_runner=preprocess_runner,
            transcription_config=transcription_config,
            diarize=diarize,
            num_speakers=num_speakers,
            model_picker=model_picker,
        )

    @staticmethod
    def create_run_log(path: str | Path | None = None) -> JsonlRunLog:
        """Create the append-only JSONL run log.

        When ``path`` is ``None``, falls back to
        :func:`backend.config.get_default_run_log_path` (XDG-compliant).
        """
        return JsonlRunLog(path)

    @staticmethod
    def create_file_mover() -> FileMover:
        """Create file mover with default implementation."""
        return ShutilFileMover()

    @staticmethod
    def create_output_writer(*, include_timestamps: bool = True) -> OutputWriter:
        """Create output writer with default implementation."""
        return JsonOutputWriter(include_timestamps=include_timestamps)
