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
    "multiprocessing",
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
    "posix_spawn",
    "fork",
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
BANNED_GETATTR_NAMES = (
    BANNED_BUILTIN_CALLS | BANNED_OS_ATTRS | BANNED_ATTR_CALLS | {"import_module", "Controller"}
)


def _is_allowed_pynput_import_module(node: ast.Call) -> bool:
    """Permit importlib.import_module ONLY for constant 'pynput.*' strings."""
    return (
        len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and node.args[0].value.startswith("pynput.")
    )


def _module_files():
    return sorted(BIDS_DIR.glob("*.py"))


def _violations_in_source(source: str, filename: str = "<snippet>") -> list[str]:
    tree = ast.parse(source, filename=filename)
    problems: list[str] = []

    # Pre-pass: track module and function aliases so renamed imports or
    # simple assignments (e.g. `import os as o`, `e = eval`) cannot bypass checks.
    os_aliases: set[str] = {"os"}
    importlib_aliases: set[str] = {"importlib"}
    builtins_aliases: set[str] = {"builtins"}
    import_module_aliases: set[str] = set()
    banned_func_aliases: set[str] = set(BANNED_BUILTIN_CALLS)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "os":
                    os_aliases.add(bound)
                elif alias.name == "importlib":
                    importlib_aliases.add(bound)
                elif alias.name == "builtins":
                    builtins_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "os":
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if alias.name in BANNED_OS_ATTRS:
                        banned_func_aliases.add(bound)
            elif node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        import_module_aliases.add(alias.asname or alias.name)
            elif node.module == "builtins":
                for alias in node.names:
                    if alias.name in BANNED_BUILTIN_CALLS:
                        banned_func_aliases.add(alias.asname or alias.name)

    # Propagate simple variable aliases (e.g. `e = eval`, `c = builtins.compile`,
    # `im = importlib.import_module`) to a fixed point.
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                target_name = node.targets[0].id
                val = node.value
                if isinstance(val, ast.Name):
                    if val.id in banned_func_aliases and target_name not in banned_func_aliases:
                        banned_func_aliases.add(target_name)
                        changed = True
                    elif val.id in import_module_aliases and target_name not in import_module_aliases:
                        import_module_aliases.add(target_name)
                        changed = True
                elif isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name):
                    base, attr = val.value.id, val.attr
                    is_banned_attr = (
                        (base in os_aliases and attr in BANNED_OS_ATTRS)
                        or (base in builtins_aliases and attr in BANNED_BUILTIN_CALLS)
                        or attr in {"eval", "exec", "__import__"}
                        or attr in BANNED_ATTR_CALLS
                    )
                    if is_banned_attr and target_name not in banned_func_aliases:
                        banned_func_aliases.add(target_name)
                        changed = True
                    elif base in importlib_aliases and attr == "import_module" and target_name not in import_module_aliases:
                        import_module_aliases.add(target_name)
                        changed = True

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
                if node.module == "os":
                    for alias in node.names:
                        if alias.name in BANNED_OS_ATTRS:
                            problems.append(
                                f"{filename}:{node.lineno}: banned os import {alias.name!r}"
                            )
                if node.module == "builtins":
                    for alias in node.names:
                        if alias.name in BANNED_BUILTIN_CALLS:
                            problems.append(
                                f"{filename}:{node.lineno}: banned builtins import {alias.name!r}"
                            )
        elif isinstance(node, ast.Attribute):
            if node.attr == "Controller":
                problems.append(f"{filename}:{node.lineno}: banned attribute {node.attr!r}")
            elif (
                isinstance(node.value, ast.Name)
                and node.value.id in builtins_aliases
                and node.attr == "compile"
            ):
                problems.append(f"{filename}:{node.lineno}: banned builtins.compile reference")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in banned_func_aliases:
                    problems.append(f"{filename}:{node.lineno}: banned call {func.id!r}")
                elif func.id in import_module_aliases:
                    if not _is_allowed_pynput_import_module(node):
                        problems.append(
                            f"{filename}:{node.lineno}: disallowed import_module call via {func.id!r}"
                        )
                elif (
                    func.id == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                    and node.args[1].value in BANNED_GETATTR_NAMES
                ):
                    problems.append(
                        f"{filename}:{node.lineno}: banned getattr lookup {node.args[1].value!r}"
                    )
            elif isinstance(func, ast.Attribute):
                attr = func.attr
                # Flag bare dynamic-code/exec attributes on any receiver except
                # scoped builtin `compile` (so `re.compile` stays allowed).
                if attr in {"eval", "exec", "__import__"} or attr in BANNED_ATTR_CALLS:
                    problems.append(f"{filename}:{node.lineno}: banned call {attr!r}")
                elif (
                    isinstance(func.value, ast.Name)
                    and func.value.id in builtins_aliases
                    and attr == "compile"
                ):
                    problems.append(f"{filename}:{node.lineno}: banned builtins.compile call")
                elif (
                    isinstance(func.value, ast.Name)
                    and func.value.id in os_aliases
                    and attr in BANNED_OS_ATTRS
                ):
                    problems.append(f"{filename}:{node.lineno}: banned os call {attr!r}")
                elif (
                    attr == "import_module"
                    and isinstance(func.value, ast.Name)
                    and func.value.id in importlib_aliases
                    and not _is_allowed_pynput_import_module(node)
                ):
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
        "import multiprocessing",
        "import os\nos.posix_spawn('/bin/sh', ['sh'], {})",
        "import os\nos.fork()",
        "import os as o\no.system('echo hi')",
        "from os import system as run\nrun('echo hi')",
        "from os import posix_spawn",
        "from os import fork",
        "import importlib as il\nil.import_module('socket')",
        "from importlib import import_module as im\nim('socket')",
        "import builtins\nbuiltins.compile('1+1', '<x>', 'eval')",
        "import builtins as b\nb.compile('1+1', '<x>', 'eval')",
        "from builtins import eval as e\ne('1+1')",
        "e = eval\ne('1+1')",
        "import os\ngetattr(os, 'system')('echo hi')",
        "import builtins\ngetattr(builtins, 'eval')('1+1')",
        "import importlib\ngetattr(importlib, 'import_module')('socket')",
    ],
)
def test_ast_scanner_catches_banned_vectors(snippet):
    assert _violations_in_source(snippet) != []


def test_ast_scanner_allows_safe_pynput_and_regex_compile():
    safe = (
        "import importlib\n"
        "from importlib import import_module\n"
        "import re\n"
        "p = re.compile(r'abc')\n"
        "k = importlib.import_module('pynput.keyboard')\n"
        "m = import_module('pynput.mouse')\n"
    )
    assert _violations_in_source(safe) == []
