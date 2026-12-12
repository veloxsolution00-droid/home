"""/chat/stream: live progress events, then exactly one verified result."""
import json

from fastapi.testclient import TestClient

import app.main as main
from app.rag.progress import emit_progress


def _events(body: str) -> list[tuple[str, dict]]:
    out = []
    for block in body.split("\n\n"):
        lines = [line for line in block.splitlines() if line and not line.startswith(":")]
        if not lines:
            continue
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
        out.append((event, data))
    return out


def test_stream_sends_progress_then_result(monkeypatch):
    def fake_answer(question, **_kwargs):
        emit_progress("retrieving", "Searching the documents")
        emit_progress("generating", "Writing the answer from the evidence")
        return {"status": "success", "answer": "Forty litres per minute [1].", "sources": []}

    monkeypatch.setattr(main, "answer", fake_answer)
    resp = TestClient(main.app).post("/chat/stream", json={"question": "What is the flow rate?"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _events(resp.text)
    kinds = [k for k, _ in events]
    assert kinds[0] == "progress" and events[0][1]["stage"] == "received"
    assert [d["stage"] for k, d in events if k == "progress"][1:] == ["retrieving", "generating"]
    assert kinds[-1] == "result" and kinds.count("result") == 1
    assert events[-1][1]["answer"] == "Forty litres per minute [1]."
    assert "response_seconds" in events[-1][1]


def test_stream_never_leaks_draft_text_in_progress(monkeypatch):
    def fake_answer(question, **_kwargs):
        emit_progress("generating", "Writing the answer from the evidence")
        return {"status": "success", "answer": "SECRET-DRAFT-TEXT [1].", "sources": []}

    monkeypatch.setattr(main, "answer", fake_answer)
    events = _events(TestClient(main.app).post("/chat/stream", json={"question": "q?"}).text)
    progress_dump = json.dumps([d for k, d in events if k == "progress"])
    assert "SECRET-DRAFT-TEXT" not in progress_dump


def test_stream_reports_errors_as_an_event(monkeypatch):
    def broken(question, **_kwargs):
        raise main.OllamaUnavailableError("model host offline")

    monkeypatch.setattr(main, "answer", broken)
    events = _events(TestClient(main.app).post("/chat/stream", json={"question": "q?"}).text)
    assert events[-1][0] == "error"
    assert events[-1][1]["status_code"] == 503
    assert "offline" in events[-1][1]["detail"]


def test_progress_is_silent_without_a_listener():
    emit_progress("retrieving", "no listener installed")  # must not raise
