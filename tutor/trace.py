"""Keeps a record of every conversation, for working out why the tutor said what it said.

One folder per session under data/traces (git-ignored, it holds photos of
student work):
  conversation.md  the chat, readable, with what was read and checked
  trace.jsonl      the same turns in full, one JSON object per line
  photo_1.jpg ...  the photos, without phone metadata such as location
"""

from __future__ import annotations

import io
import json
import logging
import threading
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

log = logging.getLogger(__name__)


class TraceStore:
    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.Lock()

    def record(self, session_id: str, started: datetime, turn: dict, image: bytes | None = None) -> None:
        """Never raises: a tracing problem must not break the tutor."""
        try:
            with self._lock:
                folder = self.root / f"{started:%Y-%m-%d_%H%M%S}_{session_id}"
                folder.mkdir(parents=True, exist_ok=True)
                if image:
                    turn = {**turn, "photo": self._save_photo(folder, image)}
                with open(folder / "trace.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(turn, ensure_ascii=False) + "\n")
                with open(folder / "conversation.md", "a", encoding="utf-8") as f:
                    f.write(as_markdown(turn))
        except Exception:
            log.exception("Could not save the conversation trace")

    def _save_photo(self, folder: Path, data: bytes) -> str:
        name = f"photo_{len(list(folder.glob('photo_*'))) + 1}.jpg"
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        except Exception:
            return "unreadable image"
        img.thumbnail((2400, 2400))
        clean = Image.new("RGB", img.size)
        clean.paste(img)
        clean.save(folder / name, "JPEG", quality=88)
        return name


def as_markdown(turn: dict) -> str:
    out = [f"### {turn['time']}\n"]
    if turn.get("photo"):
        out.append(f"![student's page]({turn['photo']})\n")
    out.append(f"**Student:** {turn.get('student') or ('(photo)' if turn.get('photo') else '(pressed Hint)')}\n")
    if turn.get("error"):
        out.append(f"**Error:** {turn['error']}\n")
    action = turn.get("action")
    if action:
        rung = f", hint {action['rung']} of 4" if action.get("rung") else ""
        out.append(f"**Tutor** ({action['kind']}{rung}, about `{action.get('gap_id')}`): {action['text']}\n")
    how = turn.get("how") or {}
    if how.get("cut"):
        out.append("Held back from the reply: " + " / ".join(how["cut"]) + "\n")
    reading = turn.get("reading")
    if reading:
        out.append("What it read:\n")
        out += [f"- arrow `{o['label']}`: {o['kind']}, {o['direction']} ({o['confidence']:.2f})" for o in reading["objects"]]
        out += [f"- {e['id']}: `{e['latex']}` → `{e['sympy']}` ({e['confidence']:.2f})" for e in reading["expressions"]]
        out.append("\nChecks: " + ", ".join(f"{s['step']} {s['status']}" for s in turn.get("steps", [])) + "\n")
    return "\n".join(out) + "\n"
