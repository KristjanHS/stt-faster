# Audio Transcription: Technical Reference

Batch transcription of audio folders with Estonian and multilingual Whisper models.

## Overview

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

**Caching**: models download once into the Hugging Face cache, `$HF_HOME/hub`. The Windows and Docker wrappers use `~/.cache/hf`; set `HF_HOME` to the same path when you call the CLI directly.

## Variant System

A variant is a numbered combination of preprocessing and decoding parameters. `backend/variants/registry.py` defines 16. The default is variant 1. The Windows app uses variant 52.

Parameters that a variant does not set keep the faster-whisper defaults.

| # | Preprocessing | Decoding overrides |
|---|---------------|--------------------|
| 1 | None | None |
| 2 | None | VAD (silence filter) set to off, which is also the library default |
| 36 | +1.1 dB and limiter | None |
| 52 | +1.0 dB and limiter | None |
| 42 | +1.1 dB and limiter | patience 1.2 |
| 53 | +1.0 dB and limiter | patience 1.2 |
| 43 | +1.0 dB and limiter | patience 1.3 |
| 45 | +1.0 dB and limiter | beam 7, patience 1.2 |
| 44 | +1.5 dB and limiter | beam 7, patience 1.2 |
| 56 | +1.5 dB and limiter | beam 7, patience 1.2, repetition penalty 1.05 |
| 57 | +1.5 dB and limiter | beam 7, patience 1.2, no repeated 2-grams |
| 58 | +1.5 dB and limiter | beam 7, patience 1.2, length penalty 0.98 |
| 60 | None | beam 7, patience 1.2 |
| 61 | None | beam 7, patience 1.2, repetition penalty 1.05 |
| 62 | None | beam 7, patience 1.2, no repeated 2-grams |
| 63 | None | beam 7, patience 1.2, length penalty 0.98 |

## CLI Usage

### Basic Commands

```bash
# Where the models are cached; `make diarization-model` puts the speaker model here
export HF_HOME=~/.cache/hf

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

# Force the language
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --language et

# Output format options (default: txt)
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --output-format json
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --output-format both

# Diarization (default on, 2 speakers; see docs/diarization_setup.md)
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --no-diarize
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --num-speakers 3

# Use a variant
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --variant 52
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio --preset et-32 --variant 52 --language et
```

### Command Options

**`process` command:**
- `input_folder` (required): Path to folder containing audio files
- `--preset`: Model preset (`et-large`, `et-32`, `en-distil`, `large8gb`, `ja-en-distil`, `small`)
- `--language`: Force language code (e.g., `en`, `et`); `multi` = per-segment auto-detect for mixed-language audio (e.g. English + Japanese). If not specified: `et` on the `et-*` presets, otherwise auto-detected once (first 30 s)
- `--output-format`: Output format (`txt`, `json`, `both`), default `txt`
- `--diarize` / `--no-diarize`: Speaker diarization toggle, default `--diarize` (needs the local speaker model, `make diarization-model`; see [docs/diarization_setup.md](diarization_setup.md))
- `--num-speakers N`: Expected speaker count, default `2`
- `--variant`: Variant number from the table above, default `1`

**Run history (`stt-faster db ...`):**
- `db recent --limit N`: Show the most recent N runs (`--compact` for a short form)
- `db show <run_id>`: Show full detail for a single run

## Architecture

### Core Components

1. **`TranscriptionProcessor`** (`backend/processor.py`)
   - Manages file lifecycle (scan, process, move to processed/failed)
   - Handles variant-aware transcription when variant is specified
   - Appends per-run metrics and statistics to the JSONL run log

2. **Variant System** (`backend/variants/`)
   - **`registry.py`**: Defines the 16 variants
   - **`executor.py`**: Executes variants with preprocessing and transcription
   - **`preprocess_steps.py`**: Preprocessing steps; `variant.py` lists the step types
   - **`transcription_presets.py`**: Decoding configurations (project, minimal, baseline)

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

- `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.wma`, `.aac`, `.mp4`, `.mkv`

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

- `backend/gui.py`: `GUI_PROFILES` = Estonian→`et-large`, English→`en-distil`, Mixed EN/JA→`large8gb` + `--language en+ja` (per-segment detect limited to those codes; `multi` = all 99), all variant 52 like autopilot (+1.0 dB limiter); config in `%APPDATA%\stt-faster`.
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

## Performance

Typical processing speeds:
- **Fast preset** (`en-distil`): ~1-2 seconds per minute of audio
- **Balanced** (`et-large`): ~2-3 seconds per minute
- **Accurate** (`large8gb`): ~3-5 seconds per minute

Speed varies based on:
- Model preset (larger = slower)
- Audio quality (preprocessing overhead)
- Variant selection
- Hardware (CPU vs GPU)

## References

- [Estonian Model](https://huggingface.co/TalTechNLP/whisper-large-v3-turbo-et-verbatim)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [CTranslate2](https://github.com/OpenNMT/CTranslate2)
