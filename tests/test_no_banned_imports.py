"""AST scan: every module under bids/ must be free of banned capabilities.

Banned categories: networking, input injection/synthesis, screen capture,
process/system introspection, model/code persistence deserialisation,
dynamic code execution, and unsafe os process execution helpers. The
scan parses each file's AST (it does not grep), so comments and
docstrings cannot hide an import, and the banned names below — present
here as data, in the test only — are not imports.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

BIDS_DIR = Path(__file__).resolve().parents[1] / "bids"

BANNED_IMPORT_ROOTS = {
    # Networking
    "socket",
    "websockets",
    "urllib",
    "urllib3",
    "http",
    "httpx",
    "aiohttp",
    "requests",
    "smtplib",
    "ftplib",
    "ssl",
    "xmlrpc",
    "telnetlib",
    "paramiko",
    "scapy",
    # Process / system / registry / FFI
    "subprocess",
    "winreg",
    "ctypes",
    "psutil",
    # Input injection / screen / camera capture
    "pyautogui",
    "cv2",
    "PIL",
    "mss",
    # Unsafe serialization / config loaders
    "pickle",
    "joblib",
    "marshal",
    "shelve",
    "dill",
    "cloudpickle",
    "yaml",
}

BANNED_BUILTIN_CALLS = {"eval", "exec", "compile", "__import__"}

BANNED_OS_ATTRS = {
    "system",
    "popen",
    "startfile",
    "execl",
    "execle",
    "execlp",
    "execlpe",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "spawnl",
    "spawnle",
    "spawnlp",
    "spawnlpe",
    "spawnv",
    "spawnve",
    "spawnvp",
    "spawnvpe",
}

BANNED_ATTR_CALLS = {"read_pickle"}


def _module_files():
    return sorted(BIDS_DIR.glob("*.py"))


def _violations_in_source(source: str, filename: str = "<snippet>") -> list[str]:
    tree = ast.parse(source, filename=filename)
    problems: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    problems.append(f"{filename}:{node.lineno}: banned import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in BANNED_IMPORT_ROOTS:
                    problems.append(f"{filename}:{node.lineno}: banned import {node.module!r}")
                if root == "pynput":
                    for alias in node.names:
                        if alias.name == "Controller":
                            problems.append(
                                f"{filename}:{node.lineno}: banned pynput Controller import"
                            )
        elif isinstance(node, ast.Attribute):
            if node.attr == "Controller":
                problems.append(f"{filename}:{node.lineno}: banned attribute {node.attr!r}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in BANNED_BUILTIN_CALLS:
                    problems.append(f"{filename}:{node.lineno}: banned call {func.id!r}")
            elif isinstance(func, ast.Attribute):
                attr = func.attr
                # Flag bare dynamic-code/exec attributes on any receiver except
                # scoped builtin `compile` (so `re.compile` stays allowed).
                if attr in {"eval", "exec", "__import__"} or attr in BANNED_ATTR_CALLS:
                    problems.append(f"{filename}:{node.lineno}: banned call {attr!r}")
                elif (
                    isinstance(func.value, ast.Name)
                    and func.value.id == "os"
                    and attr in BANNED_OS_ATTRS
                ):
                    problems.append(f"{filename}:{node.lineno}: banned os call {attr!r}")
                elif (
                    attr == "import_module"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "importlib"
                ):
                    # Permit importlib.import_module ONLY for constant "pynput.*" strings.
                    allowed = (
                        len(node.args) == 1
                        and not node.keywords
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                        and node.args[0].value.startswith("pynput.")
                    )
                    if not allowed:
                        problems.append(
                            f"{filename}:{node.lineno}: disallowed importlib.import_module call"
                        )
            # Flag allow_pickle=True in any call (e.g. numpy.load(..., allow_pickle=True)).
            for kw in node.keywords:
                if (
                    kw.arg == "allow_pickle"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    problems.append(f"{filename}:{node.lineno}: banned allow_pickle=True")
    return problems


def _violations_in(path: Path) -> list[str]:
    return _violations_in_source(path.read_text(encoding="utf-8"), filename=path.name)


def test_bids_package_files_exist():
    files = _module_files()
    assert len(files) >= 11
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


@pytest.mark.parametrize(
    "snippet",
    [
        "import httpx",
        "import urllib3",
        "import aiohttp",
        "import ftplib",
        "import ssl",
        "import xmlrpc.client",
        "import telnetlib",
        "import paramiko",
        "import marshal",
        "import shelve",
        "import dill",
        "import cloudpickle",
        "import yaml",
        "import os\nos.system('echo hi')",
        "import os\nos.popen('echo hi')",
        "import os\nos.startfile('x')",
        "import os\nos.spawnl(0, 'a', 'b')",
        "import os\nos.execv('a', ['b'])",
        "import pandas as pd\npd.read_pickle('x.pkl')",
        "import numpy as np\nnp.load('x.npy', allow_pickle=True)",
        "from pynput.keyboard import Controller",
        "kb.Controller()",
        "import importlib\nimportlib.import_module('socket')",
        "import importlib\nmod = 'pynput.keyboard'\nimportlib.import_module(mod)",
        "compile('1+1', '<x>', 'eval')",
    ],
)
def test_ast_scanner_catches_banned_vectors(snippet):
    assert _violations_in_source(snippet) != []


def test_ast_scanner_allows_safe_pynput_and_regex_compile():
    safe = (
        "import importlib\n"
        "import re\n"
        "p = re.compile(r'abc')\n"
        "k = importlib.import_module('pynput.keyboard')\n"
        "m = importlib.import_module('pynput.mouse')\n"
    )
    assert _violations_in_source(safe) == []
