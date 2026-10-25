from starlette.testclient import TestClient

from looseleaf_jupyter_server.app import create_app
from looseleaf_jupyter_server.protocol import parse_sse


def client():
    return TestClient(create_app(backend_url=None))


def new_session(c):
    return c.post("/api/sessions").json()["session_id"]


def run(c, session_id, code):
    resp = c.post(
        "/api/run",
        json={"session_id": session_id, "cell_id": "c1", "code": code},
    )
    assert resp.status_code == 200
    return parse_sse(resp.text)


def test_run_event_sequence():
    c = client()
    sid = new_session(c)
    events = run(c, sid, "print('out')\n40 + 2")
    kinds = [e for e, _ in events]
    assert kinds[0] == "status"
    assert "stream" in kinds
    assert kinds[-2:] == ["execute_result", "done"]

    by_kind = dict(events)
    assert by_kind["status"]["state"] == "busy"
    assert by_kind["execute_result"]["data"]["text/plain"] == "42"
    assert by_kind["execute_result"]["execution_count"] == 1
    assert by_kind["done"]["status"] == "ok"
    stream_text = "".join(
        d["text"] for e, d in events if e == "stream"
    )
    assert "out" in stream_text


def test_error_event_sequence():
    c = client()
    sid = new_session(c)
    events = run(c, sid, "raise ValueError('boom')")
    by_kind = dict(events)
    assert by_kind["error"]["ename"] == "ValueError"
    assert by_kind["error"]["evalue"] == "boom"
    assert by_kind["done"]["status"] == "error"


def test_execution_count_increments_per_session():
    c = client()
    sid = new_session(c)
    run(c, sid, "x = 1")
    events = run(c, sid, "x + 1")
    assert dict(events)["execute_result"]["execution_count"] == 2


def test_state_persists_within_session():
    c = client()
    sid = new_session(c)
    run(c, sid, "model = 'warm'")
    events = run(c, sid, "model")
    assert dict(events)["execute_result"]["data"]["text/plain"] == "'warm'"


def test_reset_clears_session():
    c = client()
    sid = new_session(c)
    run(c, sid, "x = 1")
    c.post("/api/reset", json={"session_id": sid})
    events = run(c, sid, "'x' in dir()")
    assert dict(events)["execute_result"]["data"]["text/plain"] == "False"


def test_prefetch_is_noop_in_dev():
    c = client()
    resp = c.post(
        "/api/prefetch",
        json={"cellId": "c1", "refs": ["model"], "defs": [], "refImports": []},
    )
    assert resp.status_code == 204
