# Upstream PR candidates

## OpenNMT/CTranslate2
- Linux wheel dlopens `libcudnn.so.9` with no venv-aware RPATH, so a system cuDNN wins and torch then aborts on a version mismatch: prefer the venv's `nvidia/cudnn/lib` (preload: `backend/_cudnn_preload.py:76`, f836cc0).
- Windows wheel LoadLibrary's `cublas64_12.dll` and cuDNN sub-libs by bare name without searching `site-packages/nvidia/*/bin`: register those dirs on import (shim: `backend/_cudnn_preload.py:41`, pins: `pyproject.toml:54`, c02c4b8).
- Bundled cuDNN 9.1 dispatcher with mismatched system sub-libs / missing cuBLAS `abort()`s at first encode instead of raising a catchable error: validate CUDA libs at model load (guard: `backend/model_loader.py:119`, 3e7f440).

## pyannote/pyannote-audio
- 4.x imports torchcodec at module load and emits a UserWarning on failure even when only tensor input is used: defer the import/warning to file-decoding paths (filter: `backend/diarize/pyannote_runner.py:28`, PyAV decode: `backend/diarize/pyannote_runner.py:165`, 2c63874).
- Stats pooling emits `std(): degrees of freedom is <= 0` whenever a pooled window has a single frame: guard the single-frame case (filter: `backend/diarize/pyannote_runner.py:32`, f836cc0).
- `fix_reproducibility()` flips TF32 off and warns on every CUDA run (pyannote-audio #1370): make it opt-in or warn once (pre-set flags: `backend/diarize/pyannote_runner.py:270`, 5d6175f).

## huggingface/xet-core
- hf-xet 1.2.0 hangs forever on a stalled range request, leaving a full-length `.incomplete` blob with zero-filled holes (xet-core #789, #850): add read timeouts (stall kill + `HF_HUB_DISABLE_XET=1` retry: `installer/setup_gui.py:1444`, c946e1b).
