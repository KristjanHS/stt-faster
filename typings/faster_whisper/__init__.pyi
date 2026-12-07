from __future__ import annotations

from typing import Any, BinaryIO
from collections.abc import Iterable

# Not re-exported: the real package's ``__all__`` lacks both, so import them from
# ``faster_whisper.transcribe`` (resolved from the installed package).
from faster_whisper.transcribe import Segment, TranscriptionInfo

class WhisperModel:
    def __init__(
        self,
        model_size_or_path: str,
        *,
        device: str = ...,
        compute_type: str = ...,
        local_files_only: bool = ...,
    ) -> None: ...
    def transcribe(
        self,
        audio: str | BinaryIO | Any,
        *,
        language: str | None = ...,
        task: str = ...,
        **kwargs: Any,
    ) -> tuple[Iterable[Segment], TranscriptionInfo]: ...
