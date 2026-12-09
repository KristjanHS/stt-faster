# Audio Transcription: Technical Reference

Batch audio transcription system with Estonian and multilingual Whisper models, featuring flexible variant configurations for preprocessing and transcription parameter optimization.

## Overview

The system provides automated batch transcription of audio files with:
- **Multiple model presets** (Estonian fine-tuned, multilingual, fast/slow variants)
- **Variant system** (16 pre-configured combinations of preprocessing and transcription parameters)
- **Automatic file management** (processed/failed folder organization)
- **Run log** (JSONL append-only history and metrics)
- **Speaker diarization** (default-on; pyannote.audio with 2 speakers; local pinned model, no HF token; see [docs/diarization_setup.md](diarization_setup.md))
- **Flexible output formats** (TXT — default, with timestamps and speaker labels; JSON; or both)

## Models

### Estonian (Default)
**TalTechNLP/whisper-large-v3-turbo-et-verbatim**: fine-tuned on 1400h of Estonian audio, ~1.5GB, preset `et-large`

### English/Multilingual
| Preset | Model | Size | Language | Use Case |
|--------|-------|------|----------|----------|
| `large8gb` | Whisper large-v3 | ~3GB | Multi | Highest accuracy |
| `en-distil` | Systran/faster-distil-whisper-large-v3 | ~1.5GB | English only | Fast (`turbo`/`distil` = retired aliases) |
| `ja-en-distil` | kotoba-tech/kotoba-whisper-bilingual-v1.0-faster | ~1.5GB | Japanese + English | Fast mixed EN/JA; pair with `--language en+ja` |
| `et-32` | Estonian 32-bit | ~1.5GB | Estonian | CPU-optimized |

**Caching**: All models use `snapshot_download()` for HuggingFace cache (`~/.cache/hf/hub/`). Download once, reuse forever.

## Variant System

The variant system allows selecting from 16 pre-configured combinations of preprocessing steps and transcription parameters. This enables systematic comparison and optimization of transcription quality.

### Variant Categories

**Transcription Presets:**
- **`project`**: Project-specific defaults (optimized for Estonian)
- **`industry`**: Industry-standard faster-whisper defaults
- **`minimal`**: Minimal parameters, letting faster-whisper use internal defaults

**Preprocessing Options:**
- **No preprocessing**: Raw audio input
- **FFmpeg pipeline**: Resampling, normalization, optional denoising
- **Denoise only**: Light denoising with resampling
- **Lightweight normalization**: Specialized steps (loudnorm_only, loudnorm_highpass, dynaudnorm)
- **Custom preprocessing**: Advanced variants (12-16) with specialized pipelines

### Available Variants (1-16)

| # | Name | Preprocessing | Transcription | Description |
|---|------|----------------|---------------|-------------|
| 1 | `no_preprocessing` | None | Project defaults | Baseline with project config |
| 2 | `noprep_minimal` | None | Minimal defaults | Baseline with minimal config |
| 3 | `ffmpeg_only` | FFmpeg pipeline | Project defaults | Normalization only |
| 4 | `denoise_only` | Denoise light | Project defaults | Denoising only |
| 5 | `ffmpeg_minimal` | FFmpeg pipeline | Minimal defaults | Normalization + minimal config |
| 6 | `full_minimal` | FFmpeg + denoise | Minimal defaults | Full preprocessing + minimal |
| 7 | `baseline_raw_defaults` | None | Baseline | **No preprocessing, true baseline (raw whisper defaults, no parameter overrides)** |
| 8 | `normonly_noparamtrans` | FFmpeg pipeline | Minimal | Normalization + minimal params |
| 9 | `onlyden_noparamtrans` | Denoise light | Minimal | Denoising + minimal params |
| 10 | `norm_highp_noparamtrans` | Loudnorm + highpass | Minimal | Lightweight normalization with highpass filter |
| 11 | `norm_dynaud_noparamtrans` | Dynamic audio normalization | Minimal | Dynamic normalization (no loudnorm) |
| 12-16 | Custom preprocessing | Various | Minimal | Advanced preprocessing pipelines (custom functions) |

**Note**: Variant 7 is particularly useful for fast processing without VAD filtering. Variants 1-11 use declarative preprocessing steps, while variants 12-16 use custom preprocessing functions for specialized audio processing scenarios.

## CLI Usage

### Basic Commands

```bash
# Process folder with default settings (Estonian model)
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio

# Show recent run history (reads from ~/.local/share/stt-faster/runs.jsonl)
.venv/bin/python -m backend.cli.main db recent --limit 10

# Show a single run's details
.venv/bin/python -m backend.cli.main db show <run_id>
```

### Advanced Options

```bash
# Use different model preset
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --preset large8gb

# Force language detection
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --language et

# Output format options (default: txt)
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --output-format json
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --output-format both

# Diarization (default on, 2 speakers; see docs/diarization_setup.md)
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --no-diarize
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --num-speakers 3

# Use variant (NEW!)
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --variant 7
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --preset et-32 --variant 7 --language et
```

### Command Options

**`process` command:**
- `input_folder` (required): Path to folder containing audio files
- `--preset`: Model preset (`en-distil`, `large8gb`, `et-large`, `et-32`, `small`)
- `--language`: Force language code (e.g., `en`, `et`); `multi` = per-segment auto-detect for mixed-language audio (e.g. English + Japanese). Auto-detect once (first 30 s) if not specified
- `--output-format`: Output format (`txt`, `json`, `both`), default `txt`
- `--diarize` / `--no-diarize`: Speaker diarization toggle, default `--diarize` (needs the local speaker model, `make diarization-model`; see [docs/diarization_setup.md](diarization_setup.md))
- `--num-speakers N`: Expected speaker count, default `2`
- `--variant`: Variant number (1-16), defaults to the standard configuration

**Run history (`stt-faster db ...`):**
- `db recent --limit N`: Show the most recent N runs in compact format
- `db show <run_id>`: Show full detail for a single run

## Architecture

### Core Components

1. **`TranscriptionProcessor`** (`backend/processor.py`)
   - Manages file lifecycle (scan, process, move to processed/failed)
   - Handles variant-aware transcription when variant is specified
   - Appends per-run metrics and statistics to the JSONL run log

2. **Variant System** (`backend/variants/`)
   - **`registry.py`**: Defines 16 built-in variants (1-11 use declarative steps, 12-16 use custom functions)
   - **`executor.py`**: Executes variants with preprocessing and transcription
   - **`preprocess_steps.py`**: Composable preprocessing step system with support for: ffmpeg, denoise, resample, loudnorm_only, loudnorm_highpass, dynaudnorm, denoise_custom
   - **`transcription_presets.py`**: Transcription configuration presets (project, industry, minimal)

3. **Transcription Engine** (`backend/transcribe.py`)
   - Core transcription function with metrics collection
   - Supports custom preprocessing runners and transcription configs
   - Handles model loading, caching, and transcription execution

4. **Run Log** (`backend/run_log.py`)
   - Append-only JSONL log at `~/.local/share/stt-faster/runs.jsonl`
   - One JSON record per run with nested `preprocess`/`model`/`params`/`totals`/`files` groups
   - Read via `stt-faster db recent` / `stt-faster db show`

### File Flow

```
Input Folder/
├── audio1.wav          → Processing
├── audio2.mp3          → Processing
└── processed/         → Completed files + transcripts
└── failed/            → Failed files
```

**Status determination**: File location is the source of truth:
- Files in input folder → will be processed
- Files in `processed/` → already completed
- Files in `failed/` → previously failed

### Supported Formats

- `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.wma`, `.aac`

## Dependencies

Core dependencies (in `pyproject.toml`):
- `faster-whisper`: Fast Whisper implementation via CTranslate2
- `huggingface_hub`: Model downloading and caching
- `ctranslate2`: Inference engine
- `ffmpeg-python`: Audio preprocessing (for variants with preprocessing)

### CPU / GPU install variants

`./run_uv.sh` installs CPU torch wheels by default. GPU hosts run `make use-gpu` once per machine to switch to the `cu130` extra (writes the gitignored `.stt-variant.local`; linked worktrees without their own file inherit the main checkout's); subsequent syncs auto-pick GPU. `make use-cpu` switches back; `make show-variant` prints the current value. Runtime torch/torchaudio floors live in `docs/diarization_setup.md`. Historical design (shipped): `docs/plans/archive/2026-05-21-cuda-deps-cpu-gpu-extras-design.md`.

**Mechanism.** `pyproject.toml` declares two mutually-exclusive extras `cpu` and `cu130` via `[tool.uv.conflicts]`, with `[tool.uv.sources]` binding `torch` + `torchaudio` to the matching `pytorch-cpu` / `pytorch-cu130` index per extra. `torch`, `torchaudio` and `pyannote.audio` live **in the extras, not in base deps**; the base closure has no torch (guarded by `tests/unit/test_lean_deps.py`). A single `uv.lock` holds both resolutions.

**Wrappers always pass `--extra`.** `run_uv.sh`, `Makefile` targets, `Dockerfile` (`ARG STT_VARIANT=cpu`), and CI workflows all forward the variant explicitly. **A sync with no `cpu`/`cu130` extra is the lean install** (the Windows installer always adds a speaker extra: `cu130` in GPU mode on driver 580+, `cpu` otherwise — `deps_command` in `installer/setup_gui.py`) — no torch, no pyannote; `--diarize` warns and is skipped.

**Why not the rejected alternatives** (load-bearing — surfaces when reconsidering the layout):

- *Two parallel venvs + two lockfiles.* Maintenance overhead bumping both in lockstep for security updates; duplicates disk on machines that build both. uv extras give the same isolation without the duplication.
- *Hardware auto-detect (`nvidia-smi` / `wmic` probe).* Silent miscalibration: can't test the CPU path on a GPU box, CI runner GPU-passthrough misclassifies, Docker base-image variation drifts. Failures are quiet (wrong wheel installed). Explicit per-machine choice is the safer default.
- *Env-var-only (`STT_VARIANT=gpu uv sync`).* Doesn't persist across shell sessions without `.bashrc` edits; harder to discover from `git status`. The gitignored `.stt-variant.local` file is per-machine, persistent, and visible.

A CPU-isolation canary (`tests/unit/test_no_transitive_cuda.py`) asserts `nvidia-cublas` is not installed in the CPU venv via `importlib.metadata.distribution` — catches a GPU torch leaking into a CPU venv.

### Windows app (GUI + installer)

- `backend/gui.py`: `GUI_PROFILES` = Estonian→`et-large`, English→`en-distil`, Mixed EN/JA→`large8gb` + `--language en+ja` (per-segment detect limited to those codes; `multi` = all 99), all variant 52 like autopilot (+1.0 dB limiter; drops segments with `no_speech_prob ≥ 0.9`); config + HF token in `%APPDATA%\stt-faster`.
- `installer/setup_gui.py` fetches uv, source, deps, models, ffmpeg+ffprobe into `%LOCALAPPDATA%\stt-faster`; built by `installer/build_installer.bat`, shipped via `make release V=X.Y.Z` (CI attaches the exe).
- GPU mode (Windows only; dev venvs stay explicit): `nvidia-smi` vs `MIN_GPU_DRIVER`/`MIN_GPU_VRAM_MIB` → `device=cuda` + `gpu-win` extra (cuBLAS/cuDNN wheels, no torch); a failed GPU job re-runs once on CPU.
- Design history: `docs/plans/archive/2026-09-25-windows-installer-gui-design.md`.

## Output Formats

Selected via `--output-format {txt,json,both}`. Default: `txt`.

### TXT Format
One whisper segment per line. Timestamps are emitted unconditionally; speaker labels appear when diarization is on.

**With diarization (default):**
```
[00:00:00.40 --> 00:00:03.05] SPEAKER_00: Segment 1 text
[00:00:03.10 --> 00:00:05.70] SPEAKER_01: Segment 2 text
[00:00:05.80 --> 00:00:09.10] SPEAKER_00: Segment 3 text
```

**With `--no-diarize`:**
```
[00:00:00.40 --> 00:00:03.05] Segment 1 text
[00:00:03.10 --> 00:00:05.70] Segment 2 text
```

Line shape: `[hh:mm:ss.ff --> hh:mm:ss.ff] SPEAKER_NN: text` (or `[hh:mm:ss.ff --> hh:mm:ss.ff] text` without diarization). `SPEAKER_00` is deterministically the chronologically-first speaker in the file — re-runs of the same audio produce stable labels (see `backend/diarize/pipeline.py::anchor_speaker_zero`).

### JSON Format
Structured output with full metadata. The `speaker` field appears on each segment when diarization is on, and is absent otherwise (additive — JSON consumers that don't know about `speaker` are unaffected).

```json
{
  "audio": "filename.wav",
  "language": "et",
  "language_probability": 0.99,
  "duration": 240.5,
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 5.2,
      "text": "Segment text",
      "speaker": "SPEAKER_00"
    }
  ]
}
```

### Both Format
Generates both `.txt` and `.json` files for the same audio file. Used by `compare_variants.bat` (with `--no-diarize`, since the downstream report generators consume JSON and don't need speaker labels per variant).

## Validation

✅ Estonian/English models load correctly  
✅ Model caching works  
✅ Files move to correct folders  
✅ Run log tracking accurate  
✅ Windows batch files functional  
✅ Variant system integrated (16 variants: 1-11 declarative, 12-16 custom)  
✅ All unit tests pass (103 tests)  
✅ E2E test: 40min audio → 80sec processing → 96KB JSON  

## Performance

Typical processing speeds:
- **Fast preset** (`en-distil`): ~1-2 seconds per minute of audio
- **Balanced** (`et-large`): ~2-3 seconds per minute
- **Accurate** (`large8gb`): ~3-5 seconds per minute

Speed varies based on:
- Model preset (larger = slower)
- Audio quality (preprocessing overhead)
- Variant selection (minimal params = faster)
- Hardware (CPU vs GPU)

## References

- [Estonian Model](https://huggingface.co/TalTechNLP/whisper-large-v3-turbo-et-verbatim)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [CTranslate2](https://github.com/OpenNMT/CTranslate2)

---

**Status**: ✅ Production-ready | **Version**: 2.0 (with Variant System) | **Updated**: Dec 9, 2025 (Phase 4.0: Step types extended, variants 10-11 migrated to declarative)
