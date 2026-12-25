import json
from pathlib import Path

from fastapi.testclient import TestClient

from tutor import server
from tutor.llm import TemplatePhraser
from tutor.schemas import BoardReading


class StaticReader:
    def __init__(self, reading):
        self.reading = reading

    def read(self, pack, image, student_text=""):
        return self.reading


def test_chat_round_trip(tmp_path, monkeypatch):
    board = json.loads((Path(__file__).parent / "boards" / "missing_friction.json").read_text())
    monkeypatch.setattr(server.engine, "reader", StaticReader(BoardReading.model_validate(board["reading"])))
    monkeypatch.setattr(server.engine, "phraser", TemplatePhraser())
    monkeypatch.setattr(server.learners, "root", tmp_path)
    monkeypatch.setattr(server.traces, "root", tmp_path / "traces")
    c = TestClient(server.app)
    assert "ramp" in c.get("/api/problem").json()["problem"]
    sid = c.post("/api/session", data={"learner_id": "t1"}).json()["session_id"]
    r1 = c.post("/api/message", data={"session_id": sid}, files={"image": ("w.jpg", b"fake", "image/jpeg")}).json()
    assert r1["action"]["rung"] == 1 and r1["action"]["step_id"] == "draw_friction"
    r2 = c.post("/api/message", data={"session_id": sid}).json()
    assert r2["action"]["rung"] == 2
    assert "weight" in c.get("/api/learner/t1").json()["mastery"]
    assert c.get("/").status_code == 200
