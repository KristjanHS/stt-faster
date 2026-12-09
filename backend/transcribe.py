"""
MINIMALISTIC solution to convert wav to a structured JSON transcript:

SYSTRAN/faster-whisper — a faster Whisper reimplementation (≈18.4k ⭐ as of Oct 5, 2025).
Why it's popular: up to ~4× faster and lower memory via CTranslate2; easy Python API; great on CPU or modest GPUs.

# Run these commands TO INITIALIZE:
source .venv/bin/activate

# to Install:
./run_uv.sh --reinstall-package ctranslate2
sudo apt-get update
sudo apt-get -y install cudnn9-cuda-13

# For faster HF transfer and cache:
# keep in your ~/.bashrc
export HF_HOME="$HOME/.cache/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_HIGH_PERFORMANCE=1

# To run:
python transcribe.py
"""

import copy
import json
import logging
import math
import os
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from collections.abc import Callable

from faster_whisper import WhisperModel
from faster_whisper.tokenizer import _LANGUAGE_CODES  # pyright: ignore[reportPrivateUsage, reportMissingTypeStubs]
from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore[import-untyped]
from huggingface_hub.utils import disable_progress_bars  # pyright: ignore[reportPrivateImportUsage]

from backend.exceptions import ModelNotFoundError

# Disable huggingface_hub download progress bars once at import time —
# replaces the previous _NoOpTqdm shim threaded through tqdm_class kwargs.
disable_progress_bars()


from backend.model_config import ModelConfig, get_preset
from backend.model_loader import ModelLoader
from backend.preprocess import PreprocessConfig, preprocess_audio
from backend.preprocess.config import TranscriptionConfig
from backend.preprocess.orchestrator import PreprocessResult
from backend.progress import REPORTER, ProgressReporter

if TYPE_CHECKING:
    from faster_whisper.transcribe import Segment, TranscriptionInfo  # pyright: ignore[reportMissingTypeStubs]


LOGGER = logging.getLogger(__name__)

# Output format and logging constants
DEFAULT_OUTPUT_FORMAT = "txt"
PROGRESS_LOG_INTERVAL_SECONDS = 60.0

# Float rounding precision for JSON output
FLOAT_PRECISION = 3


@dataclass(slots=True)
class TranscriptionMetrics:
    """Canonical statistics emitted for a transcription run."""

    # File and model info
    audio_path: str
    preset: str

    # Language detection
    requested_language: str | None
    applied_language: str | None
    detected_language: str | None
    language_probability: float | None

    # Timing metrics
    audio_duration: float | None
    total_processing_time: float
    transcribe_duration: float
    preprocess_duration: float
    speed_ratio: float | None

    # Preprocessing configuration
    preprocess_enabled: bool
    preprocess_profile: str
    target_sample_rate: int
    target_channels: int | None
    preprocess_snr_before: float | None
    preprocess_snr_after: float | None
    preprocess_steps: list[dict[str, Any]]
    rnnoise_model: str | None = None
    rnnoise_mix: float | None = None

    # Audio inspection (from input_info)
    input_channels: int | None = None
    input_sample_rate: int | None = None
    input_format: str | None = None

    # Downmix/resample parameters
    volume_adjustment_db: float | None = None
    resampler: str | None = None
    sample_format: str | None = None

    # Loudness normalization parameters
    loudnorm_preset: str | None = None
    loudnorm_target_i: float | None = None
    loudnorm_target_tp: float | None = None
    loudnorm_target_lra: float | None = None
    loudnorm_backend: str | None = None

    # Denoise parameters
    denoise_method: str | None = None
    denoise_library: str | None = None

    # SNR estimation
    snr_estimation_method: str | None = None

    # Transcription parameters
    beam_size: int | None = None
    patience: float | None = None
    word_timestamps: bool | None = None
    task: str | None = None
    chunk_length: int | None = None
    vad_filter: bool | None = None
    vad_threshold: float | None = None
    vad_min_speech_duration_ms: int | None = None
    vad_max_speech_duration_s: float | None = None
    vad_min_silence_duration_ms: int | None = None
    vad_speech_pad_ms: int | None = None
    temperature: float | list[float] | None = None
    temperature_increment_on_fallback: float | None = None
    best_of: int | None = None
    compression_ratio_threshold: float | None = None
    logprob_threshold: float | None = None
    no_speech_threshold: float | None = None
    length_penalty: float | None = None
    repetition_penalty: float | None = None
    no_repeat_ngram_size: int | None = None
    suppress_tokens: str | None = None
    condition_on_previous_text: bool | None = None
    initial_prompt: str | None = None

    # Model parameters
    model_id: str | None = None
    device: str | None = None
    compute_type: str | None = None

    # Output parameters
    output_format: str | None = None
    float_precision: int | None = None

    # Segment statistics
    segment_count: int | None = None
    no_speech_skips_count: int | None = None  # Legacy field - use segments_matching_no_speech_rule_count instead
    no_speech_skip_windows: list[dict[str, Any]] | None = None  # Legacy field
    # Note: segments_matching_no_speech_rule_count is NOT a skip count - it counts output segments
    # that match the heuristic. Truly skipped windows produce no segments.
    segments_matching_no_speech_rule_count: int | None = None
    segments_matching_no_speech_rule_windows: list[dict[str, Any]] | None = None


def _get_estonian_model_path(
    model_id: str,
    *,
    downloader: Callable[..., str] = snapshot_download,
    path_cls: Callable[[str], Path] = Path,
) -> str:
    """Download Estonian model and return path to CT2 subfolder.

    Estonian models from TalTechNLP store CT2 files in a 'ct2' subdirectory.
    This helper downloads only the CT2 files, skipping unnecessary formats.

    Args:
        model_id: HuggingFace model ID (e.g., 'TalTechNLP/whisper-large-v3-turbo-et-verbatim')

    Returns:
        Path to the CT2 model directory

    Raises:
        ModelNotFoundError: If CT2 folder doesn't exist in model
        ValueError: If model_id format is invalid or potentially unsafe
    """
    # Validate model_id format to ensure it's a safe HuggingFace model ID
    # Must contain "/" (org/model format) and only alphanumeric, dash, underscore
    if not model_id or "/" not in model_id:
        raise ValueError(f"Invalid HuggingFace model_id format: {model_id}")
    # Ensure model_id only contains safe characters (alphanumeric, dash, underscore, slash)
    if not re.match(r"^[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+$", model_id):
        raise ValueError(f"Unsafe model_id format detected: {model_id}")

    # Only download ct2 folder, skip transformers/native formats.
    # Progress bars are disabled module-wide via disable_progress_bars() above.
    # huggingface_hub uses HTTPS by default, ensuring secure downloads.
    model_path = downloader(model_id, allow_patterns=["ct2/*"])
    ct2_path = path_cls(model_path) / "ct2"
    if not ct2_path.exists():
        raise ModelNotFoundError(f"CT2 folder not found in {model_id}. Expected at: {ct2_path}")
    return str(ct2_path)


def _get_cached_model_path(model_id: str, *, downloader: Callable[..., str] = snapshot_download) -> str:
    """Download/retrieve cached Whisper model from HuggingFace.

    Args:
        model_id: HuggingFace model ID (e.g., 'Systran/faster-whisper-large-v3')

    Returns:
        Path to the cached model directory

    Raises:
        ValueError: If model_id format is invalid or potentially unsafe
    """
    # Validate model_id format to ensure it's a safe HuggingFace model ID
    # Must contain "/" (org/model format) and only alphanumeric, dash, underscore
    if not model_id or "/" not in model_id:
        raise ValueError(f"Invalid HuggingFace model_id format: {model_id}")
    # Ensure model_id only contains safe characters (alphanumeric, dash, underscore, slash)
    if not re.match(r"^[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+$", model_id):
        raise ValueError(f"Unsafe model_id format detected: {model_id}")

    # Progress bars disabled module-wide via disable_progress_bars() above.
    # huggingface_hub uses HTTPS by default, ensuring secure downloads.
    return downloader(model_id)


def _resolve_model_path(
    config: ModelConfig,
    estonian_resolver: Callable[[str], str] = _get_estonian_model_path,
    cached_resolver: Callable[[str], str] = _get_cached_model_path,
) -> str:
    """Resolve the model path based on configuration.

    Args:
        config: Model configuration

    Returns:
        Path to the model (local or cached from HuggingFace)
    """
    if config.is_estonian:
        return estonian_resolver(config.model_id)
    # For non-Estonian models, check if it's a simple preset name or HF model ID
    if "/" in config.model_id:
        # HuggingFace model ID (e.g., "Systran/faster-whisper-large-v3")
        return cached_resolver(config.model_id)
    # Simple model name (e.g., "small") - faster-whisper will download it
    return config.model_id


def _load_tokenizer(repo_id: str) -> Any:
    from tokenizers import Tokenizer

    # nosec B615 - same unpinned-main policy as every model snapshot (installer MODELS prefetches this repo)
    return Tokenizer.from_file(hf_hub_download(repo_id, "tokenizer.json"))  # nosec B615


def pick_model(
    preset: str = "et-large",
    *,
    resolver: Callable[[ModelConfig], str] = _resolve_model_path,
    loader: ModelLoader | None = None,
    tokenizer_loader: Callable[[str], Any] = _load_tokenizer,
) -> WhisperModel:
    """Load a Whisper model by preset name.

    This is the main entry point for loading models. It uses configuration-driven
    model selection with automatic device selection and GPU->CPU fallback.

    Available presets: see PRESETS in model_config.py

    Args:
        preset: Model preset name (see PRESETS in model_config.py)
        resolver: Maps the preset's ModelConfig to a local model path (downloads if needed)
        loader: ModelLoader used to load the model; a default ModelLoader is created when None
        tokenizer_loader: Loads the tokenizer for a model path

    Returns:
        Loaded WhisperModel instance

    Raises:
        KeyError: If preset is not recognized
        ModelLoadError: If model fails to load
        ModelNotFoundError: If Estonian model CT2 folder not found

    Example:
        >>> model = pick_model("et-large")  # Estonian model on GPU (or CPU fallback)
        >>> model = pick_model("small")     # Small model on CPU
    """
    # Get configuration for the preset
    config = get_preset(preset)

    # Resolve the model path (download if needed)
    model_path = resolver(config)

    # Load the model with automatic fallback
    model_loader = loader or ModelLoader()
    model = model_loader.load(model_path, config)
    if config.tokenizer_id:
        cast(Any, model).hf_tokenizer = tokenizer_loader(config.tokenizer_id)
    return model


def _round_floats(value: Any, places: int = FLOAT_PRECISION) -> Any:
    if isinstance(value, dict):
        return {key: _round_floats(item, places) for key, item in cast(dict[Any, Any], value).items()}
    if isinstance(value, list):
        return [_round_floats(item, places) for item in cast(list[Any], value)]
    if isinstance(value, float):
        return round(value, places)
    return value


def segment_to_payload(segment: "Segment") -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": getattr(segment, "id", None),
        "start": getattr(segment, "start", None),
        "end": getattr(segment, "end", None),
        "text": segment.text.strip(),
    }

    speaker = getattr(segment, "speaker", None)
    if speaker is not None:
        data["speaker"] = speaker

    # Include no_speech_prob and avg_logprob if available (from faster-whisper segments)
    no_speech_prob = getattr(segment, "no_speech_prob", None)
    if no_speech_prob is not None:
        data["no_speech_prob"] = float(no_speech_prob)

    avg_logprob = getattr(segment, "avg_logprob", None)
    if avg_logprob is not None:
        data["avg_logprob"] = float(avg_logprob)

    # Include word timestamps if available
    words = getattr(segment, "words", None)
    if words is not None:
        word_list: list[dict[str, Any]] = []
        for word in words:
            word_data: dict[str, Any] = {
                "word": getattr(word, "word", ""),
                "start": getattr(word, "start", None),
                "end": getattr(word, "end", None),
            }
            # Remove None values
            word_data = {k: v for k, v in word_data.items() if v is not None}
            if word_data:
                word_list.append(word_data)
        if word_list:
            data["words"] = word_list

    cleaned = {key: value for key, value in data.items() if value is not None}
    return _round_floats(cleaned)


def maybe_log_progress(
    processed_seconds: float,
    total_seconds: float | None,
    start_time: float,
    last_log_time: float,
) -> float:
    """Log incremental transcription progress without spamming."""
    now = time.time()
    if now - last_log_time < PROGRESS_LOG_INTERVAL_SECONDS:
        return last_log_time

    elapsed_minutes = (now - start_time) / 60
    processed_minutes = processed_seconds / 60
    if total_seconds and total_seconds > 0:
        percent = min(processed_seconds / total_seconds * 100, 100)
        LOGGER.info(
            "⌛ Transcription progress: %.1f/%.1f min (%.1f%%), elapsed %.1f min",
            processed_minutes,
            total_seconds / 60,
            percent,
            elapsed_minutes,
        )
    else:
        LOGGER.info(
            "⌛ Transcription progress: %.1f min processed, elapsed %.1f min",
            processed_minutes,
            elapsed_minutes,
        )

    return now


def _parse_suppress_tokens(raw: str | None) -> list[int] | None:
    """Parse ``transcription_config.suppress_tokens`` into the form faster-whisper expects.

    Empty/None → ``None`` (no suppression). ``"-1"`` → ``[-1]`` (the faster-whisper default).
    Comma-separated ints → parsed list. Malformed → log a warning and fall back to ``[-1]``.
    """
    if not raw:
        return None
    if raw == "-1":
        return [-1]
    try:
        return [int(t.strip()) for t in raw.split(",")]
    except ValueError:
        LOGGER.warning(
            "Invalid suppress_tokens format '%s', using default [-1]",
            raw,
        )
        return [-1]


def _fmt_time(seconds: float) -> str:
    """Format seconds as hh:mm:ss.ff (hundredths of a second).

    NaN / inf / negatives can sneak in from upstream float arithmetic; clamp
    rather than crash a batch on a malformed timestamp.
    """
    if not math.isfinite(seconds):
        return "??:??:??.??"
    seconds = max(0.0, seconds)
    total_centis = int(round(seconds * 100))
    cs = total_centis % 100
    total_seconds = total_centis // 100
    s = total_seconds % 60
    total_minutes = total_seconds // 60
    m = total_minutes % 60
    h = total_minutes // 60
    return f"{h:02d}:{m:02d}:{s:02d}.{cs:02d}"


def format_segments_as_text(segments: list[dict[str, Any]], *, include_timestamps: bool = True) -> str:
    """Render segments as `[hh:mm:ss.ff --> hh:mm:ss.ff] SPEAKER_NN: text` lines.

    Single source of truth for the TXT line format — used by transcribe_to_text
    and by the variant-aware output writers. ``include_timestamps=False`` drops the
    `[... --> ...] ` prefix, keeping one line per segment.
    """
    lines: list[str] = []
    for segment in segments:
        speaker = f"{segment['speaker']}: " if "speaker" in segment else ""
        line = f"{speaker}{segment['text'].lstrip()}"
        if include_timestamps:
            line = f"[{_fmt_time(segment['start'])} --> {_fmt_time(segment['end'])}] {line}"
        lines.append(f"{line}\n")
    return "".join(lines)


MULTILINGUAL = "multi"


def candidate_languages(language: str | None) -> tuple[str, ...] | None:
    """``en+ja`` ⇒ ``("en", "ja")``: per-segment auto-detect limited to those codes; else ``None``.

    Raises ``ValueError`` unless the ``+`` form names two or more known codes.
    """
    if language is None or "+" not in language:
        return None
    codes = tuple(dict.fromkeys(code.strip() for code in language.split("+") if code.strip()))
    unknown = sorted(set(codes) - set(_LANGUAGE_CODES))
    if len(codes) < 2 or unknown:
        raise ValueError(f"Language {language!r}: join two or more known codes with '+' (unknown: {unknown})")
    return codes


def resolve_language(language: str | None, preset: str) -> tuple[str | None, bool]:
    """Map the requested language to faster-whisper's ``(language, multilingual)``.

    ``multi`` or ``en+ja`` ⇒ auto-detect per segment (mixed-language audio; the ``+`` form is
    narrowed by :func:`restrict_languages`); unset on an ``et-*`` preset ⇒ ``et``.
    """
    if language == MULTILINGUAL or candidate_languages(language):
        return None, True
    if language is None and preset.startswith("et-"):
        return "et", False
    return language, False


class _LanguageRestrictedWhisper:
    """CTranslate2 Whisper wrapper whose ``detect_language`` ranks only the allowed codes.

    faster-whisper 1.2.1 has no candidate-language option: both the up-front and the per-segment
    (``multilingual=True``) detection take the argmax over every vocabulary language from
    ``WhisperModel.model.detect_language`` — so accented English can land on ``et``. Filtering
    here covers both detection paths; probabilities stay raw (not renormalised).
    """

    def __init__(self, inner: Any, languages: tuple[str, ...]) -> None:
        self._inner = inner
        self._tokens = {f"<|{code}|>" for code in languages}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def detect_language(self, *args: Any, **kwargs: Any) -> list[list[tuple[str, float]]]:
        restricted: list[list[tuple[str, float]]] = []
        for ranked in self._inner.detect_language(*args, **kwargs):
            kept = [(token, prob) for token, prob in ranked if token in self._tokens]
            if not kept:
                raise ValueError(f"Model vocabulary has none of {sorted(self._tokens)}")
            restricted.append(kept)
        return restricted


def restrict_languages(model: WhisperModel, languages: tuple[str, ...]) -> WhisperModel:
    """Return a shallow view of ``model`` whose language detection only picks from ``languages``.

    ``model`` itself is left untouched, so other holders of it stay unrestricted.
    """
    # The local WhisperModel stub omits ``model``.
    loaded: Any = model
    view: Any = copy.copy(loaded)
    view.model = _LanguageRestrictedWhisper(loaded.model, languages)
    return cast(WhisperModel, view)


def _no_speech_match(segment: Any, no_speech_threshold: float, logprob_threshold: float) -> dict[str, Any] | None:
    """Return the skip window of a segment matching the no-speech heuristic, else ``None``."""
    no_speech_prob = getattr(segment, "no_speech_prob", None)
    avg_logprob = getattr(segment, "avg_logprob", None)
    if no_speech_prob is None or avg_logprob is None:
        return None
    no_speech_val = float(no_speech_prob)
    avg_logprob_val = float(avg_logprob)
    if not (no_speech_val > no_speech_threshold and avg_logprob_val <= logprob_threshold):
        return None
    seg_start = getattr(segment, "start", None)
    seg_end = getattr(segment, "end", None)
    window = {
        "start": float(seg_start) if seg_start is not None else None,
        "end": float(seg_end) if seg_end is not None else None,
        "no_speech_prob": no_speech_val,
        "avg_logprob": avg_logprob_val,
    }
    return {k: v for k, v in window.items() if v is not None}


def collect_segments(
    segments: Iterable["Segment"],
    *,
    no_speech_threshold: float | None,
    logprob_threshold: float | None,
    total_audio_duration: float | None,
    transcribe_start: float,
    reporter: ProgressReporter = REPORTER,
    drop_no_speech_prob: float | None = None,
) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    """Drain the faster-whisper segment iterator into a payload list + skip stats.

    Returns ``(segment_payloads, no_speech_skips, no_speech_skip_windows)``; with either threshold
    ``None`` no segment is matched against the no-speech heuristic and the skip stats are ``(0, [])``.
    A segment with ``no_speech_prob >= drop_no_speech_prob`` is left out of the payloads.
    """
    segment_payloads: list[dict[str, Any]] = []
    no_speech_skips = 0
    no_speech_skip_windows: list[dict[str, Any]] = []
    audio_processed = 0.0
    last_progress_log = transcribe_start

    for segment in segments:
        no_speech_prob = getattr(segment, "no_speech_prob", None)
        if drop_no_speech_prob is not None and no_speech_prob is not None and no_speech_prob >= drop_no_speech_prob:
            LOGGER.info(
                "Dropped segment %.2f-%.2f (no_speech_prob %.2f, avg_logprob %s): %r",
                getattr(segment, "start", 0.0),
                getattr(segment, "end", 0.0),
                no_speech_prob,
                getattr(segment, "avg_logprob", None),
                segment.text.strip()[:40],
            )
        else:
            segment_payloads.append(segment_to_payload(segment))

        if no_speech_threshold is not None and logprob_threshold is not None:
            skip_window = _no_speech_match(segment, no_speech_threshold, logprob_threshold)
            if skip_window is not None:
                no_speech_skips += 1
                no_speech_skip_windows.append(skip_window)

        end_time = getattr(segment, "end", None)
        if end_time is not None:
            audio_processed = max(audio_processed, float(end_time))

        if not reporter.draws_bar:  # the terminal bar stands in for the ⌛ lines
            last_progress_log = maybe_log_progress(
                processed_seconds=audio_processed,
                total_seconds=total_audio_duration,
                start_time=transcribe_start,
                last_log_time=last_progress_log,
            )
        reporter.advance("transcribe", audio_processed, total_audio_duration)

    # The loop's last advance usually falls inside the throttle window; land the file at its end.
    reporter.advance("transcribe", total_audio_duration or audio_processed, total_audio_duration, force=True)

    return segment_payloads, no_speech_skips, no_speech_skip_windows


def preprocess_metric_fields(
    preprocess_result: PreprocessResult, preprocess_config: PreprocessConfig
) -> dict[str, Any]:
    """Return the preprocessing / audio-inspection :class:`TranscriptionMetrics` fields of one run."""
    steps = preprocess_result.metrics.steps
    loudnorm_step = next((s for s in steps if s.name == "loudnorm"), None)
    denoise_step = next((s for s in steps if s.name == "denoise_light"), None)
    input_info = preprocess_result.input_info
    return {
        "preprocess_duration": preprocess_result.metrics.total_duration,
        # Preprocessing configuration
        "preprocess_enabled": preprocess_config.enabled,
        "preprocess_profile": preprocess_result.profile,
        "target_sample_rate": preprocess_config.target_sample_rate,
        "target_channels": preprocess_config.target_channels,
        "preprocess_snr_before": preprocess_result.metrics.snr_before,
        "preprocess_snr_after": preprocess_result.metrics.snr_after,
        "preprocess_steps": [{"name": s.name, "backend": s.backend, "duration": s.duration} for s in steps],
        "rnnoise_model": preprocess_config.rnnoise_model,
        "rnnoise_mix": preprocess_config.rnnoise_mix,
        # Audio inspection (from input_info)
        "input_channels": input_info.channels if input_info else None,
        "input_sample_rate": input_info.sample_rate if input_info else None,
        "input_format": input_info.sample_format if input_info else None,
        # Downmix/resample parameters, hardcoded in downmix_and_resample
        "volume_adjustment_db": -6.0,
        "resampler": "soxr",
        "sample_format": "s16",
        # Loudness normalization parameters
        "loudnorm_preset": preprocess_config.loudnorm_preset,
        "loudnorm_target_i": preprocess_config.loudnorm_target_i(),
        "loudnorm_target_tp": preprocess_config.loudnorm_target_tp(),
        "loudnorm_target_lra": preprocess_config.loudnorm_target_lra(),
        "loudnorm_backend": loudnorm_step.backend if loudnorm_step else None,
        # Denoise parameters, hardcoded in denoise_light
        "denoise_method": "spectral_gate" if denoise_step else None,
        "denoise_library": "noisereduce" if denoise_step else None,
        "snr_estimation_method": "estimate_snr_db",
    }


def _build_metrics_payload(
    *,
    path: str,
    preset: str,
    preset_config: ModelConfig,
    requested_language: str | None,
    applied_language: str | None,
    detected_language: str | None,
    language_probability: float | None,
    audio_duration: float | None,
    overall_time: float,
    transcribe_time: float,
    speed_ratio: float | None,
    preprocess_result: PreprocessResult,
    preprocess_config: PreprocessConfig,
    transcription_config: TranscriptionConfig,
    segment_payloads: list[dict[str, Any]],
    no_speech_skips: int,
    no_speech_skip_windows: list[dict[str, Any]],
) -> TranscriptionMetrics:
    """Assemble the canonical :class:`TranscriptionMetrics` snapshot for one run.

    Pure construction — no logging, no I/O, no mutation of inputs.
    """
    return TranscriptionMetrics(
        # File and model info
        audio_path=path,
        preset=preset,
        # Language detection
        requested_language=requested_language,
        applied_language=applied_language,
        detected_language=detected_language,
        language_probability=language_probability,
        # Timing metrics
        audio_duration=audio_duration,
        total_processing_time=overall_time,
        transcribe_duration=transcribe_time,
        speed_ratio=speed_ratio,
        **preprocess_metric_fields(preprocess_result, preprocess_config),
        # Transcription parameters
        # Note: This function always passes all parameters from transcription_config to model.transcribe(),
        # so all values are known and captured here. For baseline/minimal variants (see variants/executor.py),
        # some parameters may be None because they weren't explicitly passed, and faster-whisper uses
        # its own internal defaults (which we don't know). Those None values are correctly preserved
        # in the database to indicate unknown library defaults rather than assumed config defaults.
        beam_size=transcription_config.beam_size,
        patience=transcription_config.patience,
        word_timestamps=transcription_config.word_timestamps,
        task=transcription_config.task,
        chunk_length=transcription_config.chunk_length,
        vad_filter=transcription_config.vad_filter,
        vad_threshold=transcription_config.vad_threshold,
        vad_min_speech_duration_ms=cast(int | None, transcription_config.vad_parameters.get("min_speech_duration_ms")),
        vad_max_speech_duration_s=transcription_config.vad_parameters.get("max_speech_duration_s"),
        vad_min_silence_duration_ms=cast(
            int | None, transcription_config.vad_parameters.get("min_silence_duration_ms")
        ),
        vad_speech_pad_ms=cast(int | None, transcription_config.vad_parameters.get("speech_pad_ms")),
        temperature=transcription_config.temperature,
        temperature_increment_on_fallback=transcription_config.temperature_increment_on_fallback,
        best_of=transcription_config.best_of,
        compression_ratio_threshold=transcription_config.compression_ratio_threshold,
        logprob_threshold=transcription_config.logprob_threshold,
        no_speech_threshold=transcription_config.no_speech_threshold,
        length_penalty=transcription_config.length_penalty,
        repetition_penalty=transcription_config.repetition_penalty,
        no_repeat_ngram_size=transcription_config.no_repeat_ngram_size,
        suppress_tokens=transcription_config.suppress_tokens,
        condition_on_previous_text=transcription_config.condition_on_previous_text,
        initial_prompt=transcription_config.initial_prompt,
        # Model parameters
        model_id=preset_config.model_id,
        device=preset_config.device,
        compute_type=preset_config.compute_type,
        # Output parameters (these will come from processor context in future enhancement)
        output_format=None,  # Not available at this level, will be set by processor
        float_precision=FLOAT_PRECISION,
        # Segment statistics
        segment_count=len(segment_payloads),
        no_speech_skips_count=no_speech_skips,  # Always record, even if 0
        no_speech_skip_windows=no_speech_skip_windows or None,
        # Full-config path knows real thresholds, so "matching the rule" == "skipped"
        # (same data as the legacy fields above; populate both per the canonical-field comment
        # at TranscriptionMetrics.no_speech_skips_count).
        segments_matching_no_speech_rule_count=no_speech_skips,
        segments_matching_no_speech_rule_windows=no_speech_skip_windows or None,
    )


def transcribe(
    path: str,
    preset: str = "et-large",
    language: str | None = None,
    *,
    preprocess_config_provider: Callable[[], PreprocessConfig] = PreprocessConfig.from_env,
    transcription_config_provider: Callable[[], TranscriptionConfig] = TranscriptionConfig.from_env,
    preprocess_runner: Callable[[str, PreprocessConfig], PreprocessResult] = preprocess_audio,
    model_picker: Callable[[str], Any] | None = None,
    metrics_collector: Callable[[TranscriptionMetrics], None] | None = None,
    diarize: bool = False,
    num_speakers: int = 2,
    diarize_runner: Any = None,
    reporter: ProgressReporter = REPORTER,
) -> dict[str, Any]:
    LOGGER.info("Starting transcription of: %s", os.path.basename(path))
    preset_config = get_preset(preset)
    LOGGER.info(
        "Using preset %s (%s compute, device %s)",
        preset,
        preset_config.compute_type,
        preset_config.device,
    )

    preprocess_config = preprocess_config_provider()
    transcription_config = transcription_config_provider()
    LOGGER.info("Beam size: %d", transcription_config.beam_size)
    overall_start = time.time()
    reporter.stage("preprocess")
    preprocess_result = preprocess_runner(path, preprocess_config)
    duration_hint = preprocess_result.input_info.duration if preprocess_result.input_info else None
    if duration_hint:
        LOGGER.info("Input duration: %.1f minutes (from metadata)", duration_hint / 60)

    try:
        reporter.stage("load model")
        model = (model_picker or pick_model)(preset)
        segments: Iterable[Segment]
        info: TranscriptionInfo

        # Auto-detect language based on preset if not explicitly provided
        requested_language = language
        applied_language, multilingual = resolve_language(requested_language, preset)
        languages = candidate_languages(requested_language)
        if languages:
            model = restrict_languages(model, languages)

        # Log language configuration
        if applied_language:
            LOGGER.info("Language: %s (forced)", applied_language)
        else:
            LOGGER.info(
                "Language: auto-detect%s%s",
                " per segment" if multilingual else "",
                f" among {', '.join(languages)}" if languages else "",
            )

        LOGGER.info("Transcribing audio")
        reporter.stage("transcribe")
        transcribe_start = time.time()
        # Merge vad_threshold into vad_parameters as 'threshold'
        vad_params = dict(transcription_config.vad_parameters)
        vad_params["threshold"] = transcription_config.vad_threshold

        suppress_tokens_list = _parse_suppress_tokens(transcription_config.suppress_tokens)

        segments, info = model.transcribe(
            str(preprocess_result.output_path),
            beam_size=transcription_config.beam_size,
            patience=transcription_config.patience,
            word_timestamps=transcription_config.word_timestamps,
            language=applied_language,
            multilingual=multilingual,
            task=transcription_config.task,
            chunk_length=transcription_config.chunk_length,
            vad_filter=transcription_config.vad_filter,
            vad_parameters=vad_params,
            temperature=transcription_config.temperature,
            compression_ratio_threshold=transcription_config.compression_ratio_threshold,
            log_prob_threshold=transcription_config.logprob_threshold,
            no_speech_threshold=transcription_config.no_speech_threshold,
            best_of=transcription_config.best_of,
            length_penalty=transcription_config.length_penalty,
            repetition_penalty=transcription_config.repetition_penalty,
            no_repeat_ngram_size=transcription_config.no_repeat_ngram_size,
            suppress_tokens=suppress_tokens_list,
            condition_on_previous_text=transcription_config.condition_on_previous_text,
            initial_prompt=transcription_config.initial_prompt,
        )

        total_audio_duration = getattr(info, "duration", None) or duration_hint
        if total_audio_duration and not duration_hint:
            LOGGER.info("Input duration: %.1f minutes", total_audio_duration / 60)

        segment_payloads, no_speech_skips, no_speech_skip_windows = collect_segments(
            segments,
            no_speech_threshold=transcription_config.no_speech_threshold,
            logprob_threshold=transcription_config.logprob_threshold,
            total_audio_duration=total_audio_duration,
            transcribe_start=transcribe_start,
            reporter=reporter,
            drop_no_speech_prob=transcription_config.drop_no_speech_prob,
        )

        whisper_elapsed_min = (time.time() - transcribe_start) / 60
        LOGGER.info(
            "✅ Transcription complete: %d segments, elapsed %.1f min",
            len(segment_payloads),
            whisper_elapsed_min,
        )

        if diarize:
            # Single point of truth: callers that bypass RunConfig (execute_variant,
            # transcribe_and_save, the __main__ shim) still hit this guard, because
            # pyannote silently produces garbage output for num_speakers < 2.
            if num_speakers < 2:
                raise ValueError(f"num_speakers must be >= 2 when diarize=True, got {num_speakers}")

            from backend.diarize import annotate as diarize_annotate

            audio_minutes = (total_audio_duration or 0) / 60
            LOGGER.info(
                "🎙️  Starting diarization (%d speakers, %.1f min audio)",
                num_speakers,
                audio_minutes,
            )
            diarize_start = time.time()
            reporter.stage("diarize")
            annotate_kwargs: dict[str, Any] = {
                "num_speakers": num_speakers,
                "audio_duration": total_audio_duration,
                "on_progress": reporter.substeps("diarize"),
            }
            if diarize_runner is not None:
                annotate_kwargs["runner"] = diarize_runner
            segment_payloads = diarize_annotate(
                segment_payloads,
                str(preprocess_result.output_path),
                **annotate_kwargs,
            )
            LOGGER.info(
                "✅ Diarization complete: elapsed %.1f min",
                (time.time() - diarize_start) / 60,
            )

        transcribe_time = time.time() - transcribe_start

        # Log detected/used language from result
        detected_lang = getattr(info, "language", None)
        lang_prob = getattr(info, "language_probability", None)
        if detected_lang:
            if lang_prob is not None:
                LOGGER.info("🗣️  Detected language: %s (confidence: %.2f%%)", detected_lang, lang_prob * 100)
            else:
                LOGGER.info("🗣️  Used language: %s", detected_lang)

        payload: dict[str, Any] = {
            "audio": os.path.basename(path),
            "language": detected_lang,
            "language_probability": lang_prob,
            "segments": segment_payloads,
        }

        duration = getattr(info, "duration", None)
        if duration is not None:
            payload["duration"] = duration

        overall_time = time.time() - overall_start

        # Log timing summary
        LOGGER.info("⏱️  Transcription completed in %.2f seconds", transcribe_time)
        speed_ratio: float | None = None
        if duration:
            speed_ratio = duration / transcribe_time if transcribe_time > 0 else 0
            LOGGER.info("⚡ Speed: %.2fx realtime (%.1fs audio in %.1fs)", speed_ratio, duration, transcribe_time)
        LOGGER.info("✅ Total processing time: %.2f seconds", overall_time)

        metrics_payload = _build_metrics_payload(
            path=path,
            preset=preset,
            preset_config=preset_config,
            requested_language=requested_language,
            applied_language=applied_language,
            detected_language=detected_lang,
            language_probability=lang_prob,
            audio_duration=duration,
            overall_time=overall_time,
            transcribe_time=transcribe_time,
            speed_ratio=speed_ratio,
            preprocess_result=preprocess_result,
            preprocess_config=preprocess_config,
            transcription_config=transcription_config,
            segment_payloads=segment_payloads,
            no_speech_skips=no_speech_skips,
            no_speech_skip_windows=no_speech_skip_windows,
        )
        if metrics_collector:
            metrics_collector(metrics_payload)

        # Add metrics to payload JSON for report generation
        metrics_dict: dict[str, Any] = {
            "segment_count": metrics_payload.segment_count,
            "no_speech_skips_count": metrics_payload.no_speech_skips_count,
        }
        if metrics_payload.no_speech_skip_windows:
            metrics_dict["no_speech_skip_windows"] = metrics_payload.no_speech_skip_windows
        payload["metrics"] = metrics_dict

        cleaned = {key: value for key, value in payload.items() if value is not None}
        return _round_floats(cleaned)
    finally:
        preprocess_result.cleanup()


def transcribe_to_json(
    audio_path: str,
    json_path: str,
    preset: str = "et-large",
    language: str | None = None,
    *,
    diarize: bool = False,
    num_speakers: int = 2,
    diarize_runner: Any = None,
    transcribe_fn: Callable[..., dict[str, Any]] = transcribe,
    json_dumper: Callable[..., None] = json.dump,
    opener: Callable[..., Any] = open,
) -> None:
    payload = transcribe_fn(
        audio_path,
        preset,
        language=language,
        diarize=diarize,
        num_speakers=num_speakers,
        diarize_runner=diarize_runner,
    )
    with opener(json_path, "w", encoding="utf-8") as json_file:
        json_dumper(payload, json_file, ensure_ascii=False, indent=2)


def transcribe_to_text(
    audio_path: str,
    text_path: str,
    preset: str = "et-large",
    language: str | None = None,
    *,
    diarize: bool = False,
    num_speakers: int = 2,
    diarize_runner: Any = None,
    transcribe_fn: Callable[..., dict[str, Any]] = transcribe,
    opener: Callable[..., Any] = open,
) -> None:
    """Transcribe audio and save as plain text.

    Args:
        audio_path: Path to input audio file
        text_path: Path to output text file
        preset: Model preset name
        language: Optional language code
        diarize: When True, run pyannote diarization and emit speaker-labeled text.
        num_speakers: Expected speaker count when ``diarize`` is True (>=2).
        diarize_runner: Optional diarization runner override (test seam).
        transcribe_fn: Transcription function to use
        opener: File opener function (for testing)
    """
    payload = transcribe_fn(
        audio_path,
        preset,
        language=language,
        diarize=diarize,
        num_speakers=num_speakers,
        diarize_runner=diarize_runner,
    )
    segments = payload.get("segments", [])

    with opener(text_path, "w", encoding="utf-8") as text_file:
        text_file.write(format_segments_as_text(segments))


def transcribe_and_save(
    audio_path: str,
    output_path: str,
    preset: str = "et-large",
    language: str | None = None,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    *,
    diarize: bool = False,
    num_speakers: int = 2,
    diarize_runner: Any = None,
    transcribe_fn: Callable[..., dict[str, Any]] = transcribe,
    json_dumper: Callable[..., None] = json.dump,
    opener: Callable[..., Any] = open,
) -> None:
    """Transcribe audio and save in the specified format.

    Args:
        audio_path: Path to input audio file
        output_path: Path to output file (extension will be adjusted based on format)
        preset: Model preset name
        language: Optional language code
        output_format: Output format - "txt", "json", or "both" (default: "txt")
        diarize: When True, run pyannote diarization and emit speaker labels.
        num_speakers: Expected speaker count when ``diarize`` is True (>=2).
        diarize_runner: Optional diarization runner override (test seam).
        transcribe_fn: Transcription function to use
        json_dumper: JSON dump function (for testing)
        opener: File opener function (for testing)

    Raises:
        ValueError: If output_format is not "txt", "json", or "both"
    """
    diarize_kwargs: dict[str, Any] = {
        "diarize": diarize,
        "num_speakers": num_speakers,
        "diarize_runner": diarize_runner,
    }
    if output_format == "txt":
        transcribe_to_text(
            audio_path,
            output_path,
            preset,
            language,
            transcribe_fn=transcribe_fn,
            opener=opener,
            **diarize_kwargs,
        )
    elif output_format == "json":
        transcribe_to_json(
            audio_path,
            output_path,
            preset,
            language,
            transcribe_fn=transcribe_fn,
            json_dumper=json_dumper,
            opener=opener,
            **diarize_kwargs,
        )
    elif output_format == "both":
        # Generate both txt and json files
        base_path = Path(output_path)
        txt_path = base_path.with_suffix(".txt")
        json_path = base_path.with_suffix(".json")

        transcribe_to_text(
            audio_path,
            str(txt_path),
            preset,
            language,
            transcribe_fn=transcribe_fn,
            opener=opener,
            **diarize_kwargs,
        )
        transcribe_to_json(
            audio_path,
            str(json_path),
            preset,
            language,
            transcribe_fn=transcribe_fn,
            json_dumper=json_dumper,
            opener=opener,
            **diarize_kwargs,
        )
    else:
        raise ValueError(f"Invalid output_format: {output_format}. Must be 'txt', 'json', or 'both'")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    project_root = Path(__file__).resolve().parent.parent
    input_audio_path = project_root / "UserData" / "RelMan.wav"
    output_text_path = input_audio_path.with_suffix(".txt")

    # Honor STT_DIARIZE / STT_NUM_SPEAKERS env vars (already exported by
    # scripts/windows/_runtime.bat). This is a dev shim, not a CLI entry
    # point — use scripts/transcribe_manager.py for real invocations.
    _diarize_env = os.getenv("STT_DIARIZE", "0") == "1"
    # `or "2"` collapses the common blank-string env-var case to the default.
    _num_speakers_env = int(os.getenv("STT_NUM_SPEAKERS") or "2")

    transcribe_to_text(
        str(input_audio_path),
        str(output_text_path),
        preset="et-large",
        diarize=_diarize_env,
        num_speakers=_num_speakers_env,
    )
    LOGGER.info("Wrote text transcript to %s", output_text_path)
