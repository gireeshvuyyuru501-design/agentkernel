from __future__ import annotations

import subprocess
import sys
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_quickstart_example_runs_and_demonstrates_policy():
    proc = subprocess.run(
        [sys.executable, str(EXAMPLES / "quickstart.py")],
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "above the maximum 100" in proc.stdout
    assert "approval: refund_order approved by human" in proc.stdout
    assert "refunded 50.00 on A-17" in proc.stdout
