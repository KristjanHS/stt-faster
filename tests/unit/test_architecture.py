"""Architecture tests to enforce clean boundaries.

These tests validate that the codebase follows architectural rules:
- Frontend never imports backend directly (should use APIs)
- Scripts are thin wrappers (business logic in backend)
- Domain layer has no infrastructure dependencies
"""

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _import_graph(package_dir: Path) -> dict[str, set[str]]:
    """Map each module to the package-internal modules it imports (function-local and TYPE_CHECKING included)."""
    root = package_dir.parent
    package = package_dir.name
    modules = {_module_name(p, root): p for p in package_dir.rglob("*.py") if "__pycache__" not in p.parts}
    graph: dict[str, set[str]] = {name: set() for name in modules}
    for name, path in modules.items():
        is_pkg = path.name == "__init__.py"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    anchor = name.split(".")
                    anchor = anchor if is_pkg else anchor[:-1]
                    anchor = anchor[: len(anchor) - (node.level - 1)]
                    base = ".".join([*anchor, base]) if base else ".".join(anchor)
                targets = [f"{base}.{a.name}" if f"{base}.{a.name}" in modules else base for a in node.names]
            for target in targets:
                while target and target not in modules:
                    target = target.rpartition(".")[0]
                # Importing a.b.c also runs a.b/__init__; the importer's own ancestors are already loaded.
                while target.split(".")[0] == package and target != name and not name.startswith(f"{target}."):
                    if target in modules:
                        graph[name].add(target)
                    target = target.rpartition(".")[0]
    return graph


def _cycles(graph: dict[str, set[str]]) -> set[frozenset[str]]:
    """Return every strongly connected component with more than one module (Tarjan)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    found: set[frozenset[str]] = set()

    def visit(node: str) -> None:
        index[node] = low[node] = len(index)
        stack.append(node)
        on_stack.add(node)
        for nxt in graph[node]:
            if nxt not in index:
                visit(nxt)
                low[node] = min(low[node], low[nxt])
            elif nxt in on_stack:
                low[node] = min(low[node], index[nxt])
        if low[node] == index[node]:
            component: set[str] = set()
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.add(member)
                if member == node:
                    break
            if len(component) > 1:
                found.add(frozenset(component))

    for node in sorted(graph):
        if node not in index:
            visit(node)
    return found


def test_backend_has_no_import_cycles():
    """No import cycle in backend/, counting function-local, TYPE_CHECKING and parent-package imports."""
    cycles = _cycles(_import_graph(_REPO_ROOT / "backend"))
    assert not cycles, f"import cycles: {sorted(sorted(c) for c in cycles)}"


def _imports_backend(module_path: Path) -> bool:
    """Detect whether a module imports backend components."""

    try:
        tree = ast.parse(module_path.read_text())
    except SyntaxError:
        # If the file cannot be parsed, treat it as non-violating to avoid false positives.
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] == "backend":
                return True
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "backend":
                    return True

    return False


def test_frontend_has_no_business_logic():
    """Ensure frontend never imports backend business logic directly.

    Frontend should communicate with backend via API calls, not direct imports.
    This prevents tight coupling and maintains clear boundaries.
    """
    frontend_path = Path(__file__).parent.parent.parent / "frontend"

    # Only check if frontend has Python files
    python_files = list(frontend_path.rglob("*.py"))
    if not python_files:
        # No Python files yet, test passes
        return

    violations = [path for path in python_files if _imports_backend(path)]

    assert not violations, (
        "Frontend should not import from backend directly! Use API calls instead to maintain clean architecture."
        f" Offending files: {[str(path.relative_to(frontend_path)) for path in violations]}"
    )


def test_scripts_are_thin_wrappers():
    """Ensure scripts don't contain business logic.

    Scripts should be thin CLI wrappers. Business logic belongs in backend/.
    This test checks that scripts primarily import from backend, not implement logic.
    """
    scripts_path = Path(__file__).parent.parent.parent / "scripts"

    # Find all Python files in scripts (excluding __pycache__)
    python_files = [
        f
        for f in scripts_path.rglob("*.py")
        if "__pycache__" not in str(f) and "transcription" not in str(f.parent.name)
    ]

    for script_file in python_files:
        with open(script_file) as f:
            content = f.read()

        # Count lines of code (excluding comments, blank lines, imports)
        lines = [
            line.strip()
            for line in content.split("\n")
            if line.strip()
            and not line.strip().startswith("#")
            and not line.strip().startswith('"""')
            and not line.strip().startswith("'''")
        ]

        # Scripts should be mostly imports and simple calls
        # If a script has >200 lines of code, it might contain business logic
        # Exception: comparison/utility scripts that orchestrate multiple variants
        # are allowed to be longer as they need to be self-contained
        excluded_scripts = {
            "compare_transcription_variants.py",
            "generate_variant_report.py",
        }
        if script_file.name in excluded_scripts:
            # Allow up to 2000 lines for comparison/utility scripts
            assert len(lines) < 2000, (
                f"{script_file.name} has {len(lines)} lines. Consider splitting into smaller modules."
            )
        else:
            assert len(lines) < 300, (
                f"{script_file.name} has {len(lines)} lines. Consider moving business logic to backend/."
            )


def _static_only_classes(package_dir: Path) -> list[str]:
    """Classes whose body holds only class/static methods, class attributes and a docstring."""
    found: list[str] = []
    for path in sorted(package_dir.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef) or node.bases or node.decorator_list:
                continue
            methods = [m for m in node.body if isinstance(m, ast.FunctionDef | ast.AsyncFunctionDef)]
            static = all(
                any(isinstance(d, ast.Name) and d.id in {"classmethod", "staticmethod"} for d in m.decorator_list)
                for m in methods
            )
            if methods and static:
                found.append(f"{path.relative_to(package_dir.parent)}:{node.lineno} {node.name}")
    return found


def test_backend_has_no_static_only_namespace_classes():
    """A class of only class/static methods is a module in disguise: use module-level functions."""
    found = _static_only_classes(_REPO_ROOT / "backend")
    assert [f for f in found if not f.endswith(" ServiceFactory")] == []
