"""Chat surface: a tiny web app around the engine.

Run:  uvicorn tutor.server:app --reload
Then open http://localhost:8000
"""

from __future__ import annotations

import os
from pathlib import Path

import anthropic
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from .checker import load_pack
from .engine import Session, TutorEngine
from .learner import LearnerStore
from .llm import ClaudePhraser, ClaudeReader, ModelRefused, TemplatePhraser

STATIC = Path(__file__).parent / "static"
DATA = Path(os.environ.get("TUTOR_DATA", Path.cwd() / "data"))
MAX_UPLOAD = 15 * 1024 * 1024

pack = load_pack(os.environ.get("TUTOR_PACK", "ramp_friction"))
client = anthropic.Anthropic()
phraser = TemplatePhraser() if os.environ.get("TUTOR_PHRASER") == "template" else ClaudePhraser(client)
engine = TutorEngine(pack, ClaudeReader(client), phraser)
learners = LearnerStore(DATA / "learners")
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
    try:
        result = await run_in_threadpool(engine.hint, session, data or None, text.strip())
    except anthropic.AuthenticationError:
        raise HTTPException(500, "No valid Anthropic credentials. Run `ant auth login` or set ANTHROPIC_API_KEY, then restart.")
    except (anthropic.APIError, ModelRefused) as e:
        raise HTTPException(502, f"The model call failed: {e}")

    # Update the learner model after replying, so the student never waits on it.
    if result.evidence:
        background.add_task(learners.record, session.learner_id, result.evidence)

    reading = result.reading
    return {
        "action": result.action.model_dump(),
        "reading": reading.model_dump() if reading else None,
        "steps": [
            {"step": r.step.id, "status": r.status, "misconception": r.misconception.id if r.misconception else None}
            for r in (result.report.results if result.report else [])
        ],
    }


@app.get("/api/learner/{learner_id}")
def learner(learner_id: str):
    return {"mastery": learners.load(learner_id), "concepts": pack.concepts}
