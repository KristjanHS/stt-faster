# stt-faster — small cleanups 2026-12-08

Status: OPEN — run after `2026-11-12-ai-debt-sweep.md` is archived (clone guard live first).
[USER DECIDED 2026-12-08]: own the ServiceFactory collapse and the ctranslate2 pin drift in this plan.

## Rung 1 — collapse `ServiceFactory` to module functions

- Edit: `backend/services/factory.py` — the four `@staticmethod`s become module-level functions, same names/signatures.
- Callers: `backend/cli/transcription_commands.py`, `tests/unit/test_gui.py`, `tests/unit/test_transcribe_processor.py`.
- Guard: drop the ` ServiceFactory` exemption in `tests/unit/test_architecture.py::test_backend_has_no_static_only_namespace_classes`.
- Done when: `grep -rn ServiceFactory backend tests scripts` empty; `pytest tests/unit tests/integration -q --no-cov`, `make pyright` green.

## Rung 2 — stale ctranslate2 version advice

- Edit: `scripts/check_gpu.py:144` advises `ctranslate2==4.6.2`; pin is `4.8.2` — replace with `uv sync --reinstall-package ctranslate2`.
- Done when: `grep -rnE 'ctranslate2==4\.[0-7]' --exclude-dir=.venv --exclude-dir=archive .` returns nothing.
