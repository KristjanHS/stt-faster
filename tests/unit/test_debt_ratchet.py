"""Count ratchet: no new weak-oracle (sole-weak-assert) test beyond tests/guards/debt-baseline.json."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCANNER = REPO_ROOT / "tests" / "guards" / "py_test_smells.py"
BASELINE = REPO_ROOT / "tests" / "guards" / "debt-baseline.json"


def weak_oracle_counts(cwd: Path, target: str) -> Counter[str]:
    out = subprocess.run(
        [sys.executable, "-I", str(SCANNER), target], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout
    return Counter(
        f"weak-oracle::{hit['file']}::{hit['test']}" for hit in json.loads(out) if hit["probe"] == "sole-weak-assert"
    )


def test_weak_oracle_count_does_not_rise() -> None:
    baseline: dict[str, int] = json.loads(BASELINE.read_text(encoding="utf-8"))
    counts = weak_oracle_counts(REPO_ROOT, "tests")
    risen = {key: n for key, n in counts.items() if n > baseline.get(key, 0)}
    assert risen == {}, f"new weak-oracle tests (strengthen the assert, never grow {BASELINE.name}): {risen}"


def test_scanner_flags_a_sole_weak_assert(tmp_path: Path) -> None:
    (tmp_path / "test_seed.py").write_text("def test_seed():\n    x = 1\n    assert x is not None\n", encoding="utf-8")
    assert weak_oracle_counts(tmp_path, ".") == Counter({"weak-oracle::test_seed.py::test_seed": 1})
