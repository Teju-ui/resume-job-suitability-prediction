"""Simple one-command test runner for independent evaluators."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path


def _resolve_python(root: Path) -> str:
    if importlib.util.find_spec("pytest") is not None:
        return sys.executable
    for candidate in (
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
    ):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def main() -> int:
    root = Path(__file__).resolve().parent
    py_exe = _resolve_python(root)
    cmd = [py_exe, "-m", "pytest", "-v", str(root / "tests")]
    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(root))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

