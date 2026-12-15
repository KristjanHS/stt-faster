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
.venv/bin/python scripts/transcribe_manager.py process /path/to/folder
```

## What it does

- Transcribes every recording in a folder to a timestamped `.txt` file, moves done files to `processed/` and failures to `failed/`.
- Model presets: `et-large` (Estonian, default), `large8gb` (English and other languages), `en-distil` (fastest, English only), `ja-en-distil` (Japanese with English).
- Labels speakers by default; `--no-diarize` turns that off. Setup: [docs/diarization_setup.md](docs/diarization_setup.md).
- The Windows app runs offline once installed, with no telemetry. A source run downloads the Whisper model on first use. [NOTICE](NOTICE) credits the speaker and noise-reduction models.
- Also runs in Docker, no local Python needed: [docker/README.md](docker/README.md). How the pipeline works: [docs/Transcription_solution.md](docs/Transcription_solution.md).

## How it was built

Claude Code wrote most of this code from written plans, and I reviewed what it produced. The Windows build is where that mattered:

- **GUI crash.** The GUI died silently when started from its shortcut, because agent-written startup code called `isatty()` on a stream that `pythonw.exe` leaves as `None`. No test started the GUI without streams, so the fix added one that imports it with both set to `None`: `test_gui_module_imports_without_stdout_or_stderr` in [tests/unit/test_gui.py](tests/unit/test_gui.py).
- **Stuck download.** The installer once sat forever on a download that looked finished: `hf-xet` had left range requests hung, so the file had its full length but still held zeros. Setup now kills a download that stops moving and retries it over plain HTTP.
- **No network features.** I ruled that the app never offers anything that needs a network connection, so speaker labelling ships always installed, from a pinned model checked by hash, with no access token.

Earlier agent sessions also left debt, such as duplicated segment collectors and tests that could not fail. A later cleanup pass removed both.

The workflow and agent setup are in [claudeconf](https://github.com/KristjanHS/claudeconf).

<!-- agentic-stats:start -->
| CI gate | Workflow | Runs on |
|---|---|---|
| CodeQL | [`codeql.yml`](.github/workflows/codeql.yml) | pull_request |
| Meta linters (workflows, YAML, Dockerfiles) | [`meta-linters.yml`](.github/workflows/meta-linters.yml) | pull_request, push |
| CI | [`python-lint-test.yml`](.github/workflows/python-lint-test.yml) | pull_request, push |
| Security | [`security.yml`](.github/workflows/security.yml) | pull_request, push |
| Semgrep | [`semgrep.yml`](.github/workflows/semgrep.yml) | pull_request |
| Security scans (pip-audit + Trivy) | [`trivy_pip-audit.yml`](.github/workflows/trivy_pip-audit.yml) | pull_request |

CI gates: workflows triggered on push / pull_request / merge_group; schedule- or dispatch-only ops jobs excluded; one that runs only on push checks a change after it is pushed and cannot block it.
<!-- agentic-stats:end -->

## Tests

`make unit` runs the unit tests in `tests/unit`. CI (`python-lint-test.yml`) gates on ruff, pyright and the same unit tests.

## Limits

- Unsigned installer. Smart App Control may block reopening the downloaded file, so update or remove through Start → Transcribe → Repair / Uninstall.
- No releases after v1.2.7; new work goes to transcribe-offline.
- The Docker image has no models in it. Mount the speaker and RNNoise models read-only.

## License

MIT, see [LICENSE](LICENSE).
