"""scripts/compare_models.py must import xgboost before torch (or anything that imports torch).

On macOS xgboost and torch each load an OpenMP runtime; if torch's is first, XGBoost crashes the process when it trains
(measured with scripts/omp_check.py). The fix is an import order, and an import order is easy to undo by accident."""

from __future__ import annotations

import ast
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_models.py"


def _first_import_line(tree: ast.Module, module: str) -> int | None:
    best = None
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        if any(n == module or n.startswith(module + ".") for n in names):
            best = node.lineno if best is None else min(best, node.lineno)
    return best


def test_xgboost_is_imported_before_torch_and_before_flarenet():
    tree = ast.parse(SCRIPT.read_text())
    xgb = _first_import_line(tree, "xgboost")
    assert xgb is not None, "scripts/compare_models.py no longer imports xgboost first"
    for later in ("flarenet", "torch", "sklearn", "numpy", "pandas"):
        line = _first_import_line(tree, later)
        assert line is None or xgb < line, (
            f"`{later}` is imported (line {line}) before xgboost (line {xgb})"
        )


def test_a_missing_xgboost_does_not_stop_the_script():
    tree = ast.parse(SCRIPT.read_text())
    guarded = [
        n
        for n in tree.body
        if isinstance(n, ast.Try)
        and any(isinstance(b, ast.Import) and b.names[0].name == "xgboost" for b in n.body)
    ]
    assert guarded and any(
        isinstance(h.type, ast.Name) and h.type.id == "ImportError" for h in guarded[0].handlers
    )
