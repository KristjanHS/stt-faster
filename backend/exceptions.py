"""Custom exceptions for the transcription system.

This module defines a unified hierarchy of exceptions for all transcription operations,
including model loading, audio processing, database operations, and file management.

All exceptions inherit from TranscriptionError base class for consistent error handling.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

REQUIRE_GPU_ENV = "STT_REQUIRE_GPU"
GPU_REQUIRED_MARKER = "GPU REQUIRED"  # the autopilot spots a refused CPU run by this text in a route log


class TranscriptionError(Exception):
    """Base exception for all transcription-related errors.

    All custom exceptions in the backend module inherit from this class,
    allowing callers to catch all transcription errors with a single except clause.
    """


# Model-related exceptions


class ModelLoadError(TranscriptionError):
    """Raised when a model fails to load or initialize.

    This can occur due to:
    - Missing model files
    - Incompatible model format
    - Insufficient GPU memory
    - CUDA/cuDNN library issues
    """


def gpu_required(env: Mapping[str, str] = os.environ) -> bool:
    """`STT_REQUIRE_GPU=1` (the autopilot sets it): refuse to run a model on the CPU."""
    return env.get(REQUIRE_GPU_ENV, "").strip() == "1"


class GpuRequiredError(ModelLoadError):
    """A model would run on the CPU while `STT_REQUIRE_GPU=1`; raised instead of loading it there.

    Only for a CPU device choice; a GPU load that errors is a plain ModelLoadError (the file fails, the pass goes on).
    """

    def __init__(self, what: str, reason: str) -> None:
        super().__init__(f"{GPU_REQUIRED_MARKER}: {what} would run on the CPU ({reason}); {REQUIRE_GPU_ENV}=1")


class ModelNotFoundError(TranscriptionError, FileNotFoundError):
    """Raised when a requested model cannot be found.

    Inherits from both TranscriptionError and FileNotFoundError to maintain
    backward compatibility with code catching FileNotFoundError.
    """


# Processing exceptions


class TranscriptionProcessingError(TranscriptionError):
    """Raised when audio transcription processing fails.

    This can occur due to:
    - Corrupted audio files
    - Unsupported audio format
    - Model inference errors
    """


# Database exceptions


class DatabaseError(TranscriptionError, RuntimeError):
    """Raised when database operations fail.

    This can occur due to:
    - Database not initialized
    - Connection failures
    - SQL execution errors
    - Constraint violations

    Inherits from both TranscriptionError and RuntimeError
    to maintain backward compatibility.
    """


# File operations exceptions


class FileProcessingError(TranscriptionError):
    """Raised when file processing operations fail.

    This can occur during:
    - Audio file transcription
    - JSON output generation
    - File validation
    """


class FileMoveError(FileProcessingError, OSError):
    """Raised when file move/copy operations fail.

    This can occur due to:
    - Permission issues
    - Disk space problems
    - File system errors

    Inherits from OSError to maintain compatibility with OS-level
    error handling patterns.
    """
