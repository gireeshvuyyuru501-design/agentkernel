from __future__ import annotations

import json

import pytest

from agentkernel import __version__
from agentkernel.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0 and __version__ in capsys.readouterr().out


def test_demo_runs_offline_and_shows_each_safety_decision(capsys, tmp_path):
    assert main(["demo", "--trace-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "mean 14.2" in out and "pstdev 2.79" in out
    assert "above the maximum 500" in out
    assert "approval: transfer_funds approved by human" in out
    assert "status=completed" in out
    traces = list(tmp_path.glob("*.jsonl"))
    assert len(traces) == 1


def test_demo_with_approval_denied(capsys):
    assert main(["demo", "--approval", "deny"]) == 0
    out = capsys.readouterr().out
    assert "denied by human" in out and "did not approve" in out


def test_demo_interactive_approval(capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
    assert main(["demo", "--approval", "ask"]) == 0
    assert "APPROVAL NEEDED" in capsys.readouterr().out


def test_eval_command_passes_and_exits_zero(capsys):
    assert main(["eval"]) == 0
    out = capsys.readouterr().out
    assert "scenarios passed" in out and "[FAIL]" not in out


def test_eval_json_output(capsys):
    assert main(["eval", "--json", "--name", "policy"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data and all(item["passed"] for item in data)


def test_eval_exit_code_is_nonzero_on_failure(capsys, tmp_path):
    bad = {"name": "bad", "task": "x", "script": [{"text": "hi"}], "expect": {"status": "timeout"}}
    (tmp_path / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    assert main(["eval", "--dir", str(tmp_path)]) == 1
    assert "[FAIL] bad" in capsys.readouterr().out


def test_eval_with_no_matches(capsys):
    assert main(["eval", "--name", "zzz-no-such-scenario"]) == 1


def test_trace_summary_and_show(capsys, tmp_path):
    main(["demo", "--trace-dir", str(tmp_path)])
    capsys.readouterr()
    path = str(next(tmp_path.glob("*.jsonl")))
    assert main(["trace", "summary", path]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "completed" and summary["tool_calls_by_name"]["transfer_funds"] == 2
    assert main(["trace", "show", path]) == 0
    assert "run finished" in capsys.readouterr().out


def test_missing_trace_file_is_a_clean_error(capsys):
    assert main(["trace", "summary", "/definitely/not/here.jsonl"]) == 2
    assert "error" in capsys.readouterr().err


def test_run_without_api_key_is_a_clean_error(capsys, monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    code = main(["run", "hello", "--db", str(tmp_path / "m.db"), "--workspace", str(tmp_path / "w"),
                 "--trace-dir", str(tmp_path / "t")])
    assert code == 2 and "error" in capsys.readouterr().err


def test_python_dash_m_entry_point():
    import subprocess
    import sys

    proc = subprocess.run([sys.executable, "-m", "agentkernel", "--version"], capture_output=True, text=True,
                          timeout=60, check=False)
    assert proc.returncode == 0 and "agentkernel" in proc.stdout
