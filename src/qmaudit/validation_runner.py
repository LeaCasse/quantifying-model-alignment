from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_THREAD_LIMITS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _environment(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(_THREAD_LIMITS)
    env["QMAUDIT_SKIP_RELEASE"] = "1"
    src = str(root / "src")
    env["PYTHONPATH"] = (
        src if not env.get("PYTHONPATH") else f"{src}{os.pathsep}{env['PYTHONPATH']}"
    )
    return env


def _run(command: list[str], *, root: Path, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=root, env=env, check=True)


def _stage(label: str) -> None:
    print(f"[validate] {label}", flush=True)


def _run_pytest_isolated(arguments: list[str], *, root: Path, env: dict[str, str]) -> None:
    """Run pytest and bypass interpreter shutdown after its return.

    Some Qiskit/BLAS combinations leave non-daemon workers alive during Python
    shutdown. Calling ``os._exit`` after ``pytest.main`` preserves the test
    result while making each file a deterministic process boundary.
    """
    code = (
        "import os, pytest, sys; "
        f"status=pytest.main({arguments!r}); "
        "sys.stdout.flush(); sys.stderr.flush(); os._exit(int(status))"
    )
    _run([sys.executable, "-c", code], root=root, env=env)


def validate_project(root: str | Path) -> None:
    """Run formatting, lint, release, core tests, and isolated QRU tests."""
    root = Path(root).resolve()
    env = _environment(root)

    _stage("format")
    _run(["ruff", "format", "--check", "src", "tests"], root=root, env=env)
    _stage("lint")
    _run(["ruff", "check", "src", "tests"], root=root, env=env)
    _stage("release")
    _run([sys.executable, "-m", "qmaudit", "release", "--root", str(root)], root=root, env=env)

    test_files = [
        *sorted((root / "tests").glob("test_*.py")),
        *sorted((root / "tests" / "qru").glob("test_*.py")),
    ]
    for test_file in test_files:
        _stage(str(test_file.relative_to(root)))
        _run_pytest_isolated(["-q", str(test_file.relative_to(root))], root=root, env=env)
