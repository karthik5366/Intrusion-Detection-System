"""AST scan: every module under bids/ must be free of banned capabilities.

Banned categories: networking, input injection/synthesis, screen capture,
process/system introspection, model/code persistence deserialisation,
and dynamic code execution. The scan parses each file's AST (it does not
grep), so comments and docstrings cannot hide an import, and the banned
names below — present here as data, in the test only — are not imports.
"""

import ast
from pathlib import Path

import pytest

BIDS_DIR = Path(__file__).resolve().parents[1] / "bids"

BANNED_IMPORT_ROOTS = {
    "socket",
    "websockets",
    "urllib",
    "http",
    "requests",
    "smtplib",
    "subprocess",
    "winreg",
    "ctypes",
    "pyautogui",
    "cv2",
    "PIL",
    "mss",
    "scapy",
    "psutil",
    "pickle",
    "joblib",
}

BANNED_CALLS = {"eval", "exec", "compile", "__import__"}


def _module_files():
    return sorted(BIDS_DIR.glob("*.py"))


def _violations_in(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    problems.append(f"{path.name}:{node.lineno}: banned import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    problems.append(f"{path.name}:{node.lineno}: banned import {node.module!r}")
        elif isinstance(node, ast.Call):
            func = node.func
            name = None
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name in BANNED_CALLS:
                problems.append(f"{path.name}:{node.lineno}: banned call {name!r}")
    return problems


def test_bids_package_files_exist():
    files = _module_files()
    assert len(files) >= 9  # config, features, rules, model, logger, collectors, synthetic, engine, dashboard, __main__
    names = {f.name for f in files}
    for expected in {
        "__init__.py", "__main__.py", "config.py", "features.py", "rules.py",
        "model.py", "logger.py", "collectors.py", "synthetic.py",
        "engine.py", "dashboard.py",
    }:
        assert expected in names


@pytest.mark.parametrize("path", _module_files(), ids=lambda p: p.name)
def test_no_banned_imports_or_calls(path):
    assert _violations_in(path) == []
