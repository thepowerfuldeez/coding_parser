import subprocess
import sys


def _run(cmd: list[str]) -> int:
    return subprocess.call(cmd)


def format_cli() -> None:
    sys.exit(_run([sys.executable, "-m", "ruff", "format", "."]))


def lint_cli() -> None:
    # Pass extra args (e.g., --fix --unsafe-fixes) through to ruff
    args = sys.argv[1:]
    cmd = [sys.executable, "-m", "ruff", "check", "."] + args
    sys.exit(_run(cmd))


def fix_cli() -> None:
    sys.exit(_run([sys.executable, "-m", "ruff", "check", "--fix", "."]))


def pytest_cli() -> None:
    sys.exit(_run([sys.executable, "-m", "pytest", "-q"]))
