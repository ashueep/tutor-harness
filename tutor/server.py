"""Chat surface: a tiny web app around the engine.

Run:  uvicorn tutor.server:app --reload
Then open http://localhost:8000
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from .checker import load_pack
from .engine import Session, TutorEngine
from .learner import LearnerStore
from .llm import AUTH_ERRORS, PROVIDER_ERRORS, make_provider
from .trace import TraceStore

STATIC = Path(__file__).parent / "static"
DATA = Path(os.environ.get("TUTOR_DATA", Path.cwd() / "data"))
MAX_UPLOAD = 15 * 1024 * 1024

pack = load_pack(os.environ.get("TUTOR_PACK", "ramp_friction"))
reader, phraser, answerer = make_provider()
engine = TutorEngine(pack, reader, phraser, answerer)
learners = LearnerStore(DATA / "learners")
traces = TraceStore(DATA / "traces")
sessions: dict[str, Session] = {}

app = FastAPI(title="Tutor harness")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/problem")
def problem():
    return {"title": pack.title, "subject": pack.subject, "problem": pack.problem}


@app.post("/api/session")
def new_session(learner_id: str = Form("default")):
    session = Session(learner_id=learner_id)
    sessions[session.id] = session
    return {"session_id": session.id}


@app.post("/api/message")
async def message(
    background: BackgroundTasks,
    session_id: str = Form(...),
    text: str = Form(""),
    image: UploadFile | None = File(None),
):
    session = sessions.get(session_id)
    if session is None:
        raise HTTPException(404, "Session expired. Reload the page.")
    data = await image.read() if image is not None else None
    if data is not None and len(data) > MAX_UPLOAD:
        raise HTTPException(413, "That photo is too large (15 MB max).")
    began = time.monotonic()
    turn = {"time": datetime.now().isoformat(timespec="seconds"), "session": session.id, "learner": session.learner_id,
            "student": text.strip()}
    try:
        result = await run_in_threadpool(engine.hint, session, data or None, text.strip())
    except Exception as e:
        turn["error"] = f"{type(e).__name__}: {e}"
        await run_in_threadpool(traces.record, session.id, session.started, turn, data)
        raise _friendly(e) from e

    # Update the learner model after replying, so the student never waits on it.
    if result.evidence:
        background.add_task(learners.record, session.learner_id, result.evidence)

    reading = result.reading
    reply = {
        "action": result.action.model_dump(),
        "reading": reading.model_dump() if reading else None,
        "steps": [
            {"step": r.step.id, "status": r.status, "misconception": r.misconception.id if r.misconception else None}
            for r in (result.report.results if result.report else [])
        ],
    }
    turn |= {"seconds": round(time.monotonic() - began, 1), **reply, "how": session.notes}
    background.add_task(traces.record, session.id, session.started, turn, data)
    return reply


def _friendly(e: Exception) -> Exception:
    if isinstance(e, AUTH_ERRORS):
        return HTTPException(500, "The model provider rejected the credentials. Check the keys in your environment (see README), then restart.")
    if isinstance(e, PROVIDER_ERRORS):
        return HTTPException(502, f"The model call failed: {e}")
    return HTTPException(500, "Something went wrong while looking at your page. Please try again.")


@app.get("/api/learner/{learner_id}")
def learner(learner_id: str):
    return {"mastery": learners.load(learner_id), "concepts": pack.concepts}
