# stt-faster

Offline speech-to-text for Estonian and English recordings, with speaker labels.

[![CI](https://github.com/KristjanHS/stt-faster/actions/workflows/python-lint-test.yml/badge.svg)](https://github.com/KristjanHS/stt-faster/actions/workflows/python-lint-test.yml) [![Latest release](https://img.shields.io/github/v/release/KristjanHS/stt-faster?sort=semver)](https://github.com/KristjanHS/stt-faster/releases/latest) [![License: MIT](https://img.shields.io/github/license/KristjanHS/stt-faster)](LICENSE)

Predecessor of [transcribe-offline](https://github.com/KristjanHS/transcribe-offline), which rewrites this repo's GUI path as a smaller app that is easier to audit. Development continues there.

## Quick start

Windows: download [Transcribe-Setup.exe](https://github.com/KristjanHS/stt-faster/releases/latest/download/Transcribe-Setup.exe) and run it. The installer is unsigned, so Windows warns twice: click Keep, then More info → Run anyway.

From source on Linux or WSL2, with [uv](https://astral.sh/uv) installed:
```bash
./run_uv.sh
make diarization-model
.venv/bin/python scripts/transcribe_manager.py process /path/to/audio
```

## What it does

- Transcribes every recording in a folder to a timestamped `.txt` file, moves done files to `processed/` and failures to `failed/`.
- Model presets: `et-large` (Estonian, default), `large8gb` (English and other languages), `en-distil` (fastest, English only), `ja-en-distil` (Japanese with English).
- Labels speakers by default; `--no-diarize` turns that off. Setup: [docs/diarization_setup.md](docs/diarization_setup.md).
- The Windows app runs offline once installed, with no telemetry. A source run downloads the Whisper model on first use ([NOTICE](NOTICE) lists the models).
- Also runs in Docker, no local Python needed: [docker/README.md](docker/README.md). How the pipeline works: [docs/Transcription_solution.md](docs/Transcription_solution.md).

## How it was built

Claude Code wrote most of this code from written plans, and I reviewed what it produced. The Windows build is where that mattered. The GUI died silently when started from its shortcut, because agent-written startup code called `isatty()` on a stream that `pythonw.exe` leaves as `None`. No test started the GUI without streams, so the fix added one that imports it with both set to `None`. The installer once sat forever on a download that looked finished: `hf-xet` had left range requests hung, so the file had its full length but still held zeros. Setup now kills a download that stops moving and retries it over plain HTTP. I ruled that the app never offers anything that needs a network connection, so speaker labelling ships always installed, from a pinned model checked by hash, with no access token. Earlier agent sessions also left debt, such as duplicated segment collectors and tests that cannot fail, which a cleanup pass is working through. The workflow and agent setup are in [claudeconf](https://github.com/KristjanHS/claudeconf).

<!-- agentic-stats:start -->
| Metric | Value | Definition |
|---|---|---|
| Tests | 388 | static count: lines matching `^\s*(async\s+)?def test_` in `test_*.py`, `*/test_*.py`, `*_test.py` at HEAD, excl. `.claude`; `.each`/parametrized cases count once |
| CI gates | 6 | workflows triggered on push / pull_request / merge_group; schedule- or dispatch-only ops jobs excluded |
| Releases | 10 | git tags matching `v*` |
| ADRs | — | not tracked |
| Lines | 21158 | scc code lines (no blanks/comments) at HEAD, excl. docs/data formats, `.claude` |
| In prod since | — | first production deploy (manual) |
<!-- agentic-stats:end -->

## Tests

`make unit` runs the 353 unit tests in `tests/unit`. CI (`python-lint-test.yml`) gates on ruff, pyright and the same unit tests.

## Limits

- Unsigned installer. Smart App Control may block reopening the downloaded file, so update or remove through Start → Transcribe → Repair / Uninstall.
- No releases after v1.2.7 (2026-11-15); new work goes to transcribe-offline.
- The Docker image has no models in it. Mount the speaker and RNNoise models read-only.

## License

MIT, see [LICENSE](LICENSE).
