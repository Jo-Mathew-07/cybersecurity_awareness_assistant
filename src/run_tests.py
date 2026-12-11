"""Run the unit tests and save the real output as evidence for the report.

Run:  python -m src.run_tests     -> results/pytest_output.txt (UTF-8, works on Windows)
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime

from src import config


def main() -> int:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider"],
                          cwd=config.ROOT, capture_output=True, text=True)
    out = f"Run at {datetime.now():%Y-%m-%d %H:%M}\n$ python -m pytest -q\n{proc.stdout}{proc.stderr}"
    (config.RESULTS_DIR / "pytest_output.txt").write_text(out, encoding="utf-8")
    print(out)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
