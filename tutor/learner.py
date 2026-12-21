"""Learner model: one mastery estimate per concept (Bayesian Knowledge Tracing).

It runs after the hint has gone out, off the critical path, so the student
never waits on it. It does not choose hints yet (the MVP hints on the first
error); it records evidence for later sessions and for spaced review.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

# Hand-tuned BKT parameters; fit from data once there are real students.
P_INIT, P_LEARN, P_SLIP, P_GUESS = 0.2, 0.15, 0.1, 0.2


@dataclass
class Evidence:
    concept: str
    correct: bool
    weight: float = 1.0  # < 1 when the step was done after a hint


def bkt_update(p: float, correct: bool, weight: float = 1.0) -> float:
    if correct:
        posterior = p * (1 - P_SLIP) / (p * (1 - P_SLIP) + (1 - p) * P_GUESS)
    else:
        posterior = p * P_SLIP / (p * P_SLIP + (1 - p) * (1 - P_GUESS))
    posterior = posterior + (1 - posterior) * P_LEARN
    return p + weight * (posterior - p)  # hinted evidence moves the estimate less


def hint_weight(max_rung: int) -> float:
    """A step done after a rung-3 or rung-4 hint is weak evidence of mastery."""
    return {0: 1.0, 1: 0.7, 2: 0.5, 3: 0.25, 4: 0.1}.get(max_rung, 0.1)


class LearnerStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, learner_id: str) -> Path:
        safe = "".join(c for c in learner_id if c.isalnum() or c in "-_") or "default"
        return self.root / f"{safe}.json"

    def load(self, learner_id: str) -> dict[str, float]:
        path = self._path(learner_id)
        return json.loads(path.read_text()) if path.exists() else {}

    def record(self, learner_id: str, evidence: list[Evidence]) -> dict[str, float]:
        with self._lock:
            mastery = self.load(learner_id)
            for e in evidence:
                mastery[e.concept] = round(bkt_update(mastery.get(e.concept, P_INIT), e.correct, e.weight), 4)
            self._path(learner_id).write_text(json.dumps(mastery, indent=2, sort_keys=True))
            return mastery
