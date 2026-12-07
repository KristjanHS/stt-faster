"""Stdlib-only Python test-smell probe (gaps ruff PT does not cover).

Usage: python3 -I py_test_smells.py <path>...  -> JSON list on stdout.
Per test function (def test_* / async def test_* / methods of Test* classes):
  test-smells/no-oracle         no assert, no pytest.raises/warns, no mock assert_*, no self.assert*, no assert_* helper
  interaction-only-tests        only oracles are mock .assert_called*/assert_has_calls/... (no state assertion)
  test-smells/tautology         assert <literal truthy constant>
  test-smells/conditional-assert  assert nested under if/for/while (PT017 already covers except-blocks)
  weak-oracle/sole-weak-assert  every assert is `x`, `x is not None`, `isinstance(..)`, `len(x) > 0`
  test-smells/skipped           @pytest.mark.skip / skipif(True) / unittest.skip
"""

import ast
import json
import sys
from pathlib import Path

MOCK_ASSERTS = {
    "assert_called",
    "assert_called_once",
    "assert_called_with",
    "assert_called_once_with",
    "assert_any_call",
    "assert_has_calls",
    "assert_not_called",
    "assert_awaited",
    "assert_awaited_once",
    "assert_awaited_with",
    "assert_awaited_once_with",
    "assert_any_await",
    "assert_has_awaits",
    "assert_not_awaited",
}


def attr_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def is_weak(test):
    if isinstance(test, (ast.Name, ast.Attribute)):
        return True
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        op, right = test.ops[0], test.comparators[0]
        if isinstance(op, ast.IsNot) and isinstance(right, ast.Constant) and right.value is None:
            return True
        if (
            isinstance(op, (ast.Gt, ast.GtE, ast.NotEq))
            and isinstance(test.left, ast.Call)
            and attr_chain(test.left.func) == "len"
            and isinstance(right, ast.Constant)
        ):
            return True
    return isinstance(test, ast.Call) and attr_chain(test.func) in (
        "isinstance",
        "hasattr",
        "callable",
    )


def skip_marker(fn):
    for d in fn.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        name = attr_chain(target)
        if name.endswith("mark.skip") or name in ("unittest.skip", "skip"):
            return name
        if (
            name.endswith("mark.skipif")
            and isinstance(d, ast.Call)
            and d.args
            and isinstance(d.args[0], ast.Constant)
            and d.args[0].value is True
        ):
            return name + "(True)"
    return None


class Scan(ast.NodeVisitor):
    def __init__(self):
        (
            self.asserts,
            self.mock_asserts,
            self.raises,
            self.self_asserts,
            self.helpers,
        ) = [], 0, 0, 0, 0
        self.cond_asserts, self.depth = [], 0

    def visit_Assert(self, node):
        self.asserts.append(node)
        if self.depth:
            self.cond_asserts.append(node)
        self.generic_visit(node)

    def _cond(self, node):
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    visit_If = visit_For = visit_While = visit_AsyncFor = _cond

    def visit_Call(self, node):
        name = attr_chain(node.func)
        last = name.rsplit(".", 1)[-1]
        if last in MOCK_ASSERTS:
            self.mock_asserts += 1
        elif name.endswith(("pytest.raises", "pytest.warns", "pytest.fail")) or name in ("raises", "warns"):
            self.raises += 1
        elif name.startswith(("self.assert", "self.fail")):
            self.self_asserts += 1
        elif last.startswith(("assert", "check_", "verify", "expect")) or name.endswith(("verify", "snapshot")):
            self.helpers += 1
        self.generic_visit(node)

    def visit_Compare(self, node):  # syrupy: assert x == snapshot  -> counted via the Assert node already
        self.generic_visit(node)


def tests_in(tree):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            yield node
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test"):
                    yield sub


def scan_file(path):
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, UnicodeDecodeError):
        return []
    out = []

    def hit(tid, probe, fn, line=None, **kw):
        out.append(
            {
                "id": tid,
                "probe": probe,
                "file": str(path),
                "line": line or fn.lineno,
                "test": fn.name,
                **kw,
            }
        )

    for fn in tests_in(tree):
        mark = skip_marker(fn)
        if mark:
            hit("test-smells", "skipped", fn, marker=mark)
            continue
        s = Scan()
        for stmt in fn.body:
            s.visit(stmt)
        state_oracles = len(s.asserts) + s.raises + s.self_asserts + s.helpers
        if state_oracles == 0 and s.mock_asserts == 0:
            hit("test-smells", "no-oracle", fn)
        elif state_oracles == 0 and s.mock_asserts:
            hit(
                "interaction-only-tests",
                "mock-asserts-only",
                fn,
                mock_asserts=s.mock_asserts,
            )
        for a in s.asserts:
            if isinstance(a.test, ast.Constant) and a.test.value:
                hit("test-smells", "tautology", fn, a.lineno)
        for a in s.cond_asserts:
            hit("test-smells", "conditional-assert", fn, a.lineno)
        if (
            s.asserts
            and not (s.raises or s.self_asserts or s.helpers or s.mock_asserts)
            and all(is_weak(a.test) for a in s.asserts)
        ):
            hit("weak-oracle", "sole-weak-assert", fn, asserts=len(s.asserts))
    return out


def main(argv):
    files = []
    for arg in argv or ["."]:
        p = Path(arg)
        files += (
            [p]
            if p.is_file()
            else sorted(
                f
                for f in p.rglob("*.py")
                if (f.name.startswith("test_") or f.name.endswith("_test.py"))
                and not any(part in (".venv", "node_modules", ".git", "mutants") for part in f.parts)
            )
        )
    json.dump([h for f in files for h in scan_file(f)], sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
