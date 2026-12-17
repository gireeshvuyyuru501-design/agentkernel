from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from helpers import call, make_runtime, turn  # noqa: E402

from agentkernel.evals import default_policy  # noqa: E402
from agentkernel.server import create_app  # noqa: E402


def client_for(turns, tmp_path, **kw):
    def factory():
        runtime, _ = make_runtime(turns, tmp_path=tmp_path, policy=default_policy(), **kw)
        return runtime

    return TestClient(create_app(factory, trace_dir=tmp_path / "traces"))


def test_health(tmp_path):
    assert client_for([{"text": "x"}], tmp_path).get("/healthz").json() == {"status": "ok"}


def test_run_roundtrip_with_trace(tmp_path):
    c = client_for([turn("", call("calculator", expression="6*7")), {"text": "42"}], tmp_path)
    body = c.post("/runs", json={"task": "6*7?", "user_id": "u1", "role": "analyst"}).json()
    assert body["status"] == "completed" and body["final_text"] == "42"
    assert body["tool_calls"][0]["name"] == "calculator" and body["total_tokens"] > 0

    stored = c.get(f"/runs/{body['run_id']}").json()
    assert stored["run_id"] == body["run_id"]
    trace = c.get(f"/runs/{body['run_id']}/trace").json()
    assert trace["summary"]["status"] == "completed" and trace["events"][0]["type"] == "run_start"


def test_default_role_is_least_privileged(tmp_path):
    c = client_for([turn("", call("run_python", code="print(1)")), {"text": "no"}], tmp_path)
    body = c.post("/runs", json={"task": "run code"}).json()  # no role given -> viewer
    assert body["tool_calls"][0]["outcome"] == "blocked"


def test_http_runs_cannot_approve_high_risk_actions(tmp_path):
    transfer = call("transfer_funds", from_account="ACC-1001", to_account="ACC-2002", amount=100)
    c = client_for([turn("", transfer), {"text": "denied"}], tmp_path)
    body = c.post("/runs", json={"task": "pay", "role": "analyst"}).json()
    assert body["tool_calls"][0]["outcome"] == "approval_denied"


def test_validation_and_not_found(tmp_path):
    c = client_for([{"text": "x"}], tmp_path)
    assert c.post("/runs", json={"task": ""}).status_code == 422
    assert c.post("/runs", json={}).status_code == 422
    assert c.get("/runs/doesnotexist").status_code == 404
    assert c.get("/runs/doesnotexist/trace").status_code == 404
    assert c.get("/runs/a-b/trace").status_code == 400
