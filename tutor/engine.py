"""The tutor loop: observe -> check -> decide -> act -> hand back.

Subject-agnostic: everything it knows about the topic comes from the Pack.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from .checker import CheckReport, StepResult, check_board
from .learner import Evidence, hint_weight
from .llm import Phraser, Reader, TemplatePhraser
from .schemas import BoardReading, DrawnObject, Pack, TutorAction, WrittenExpression

MAX_RUNG = 4


@dataclass
class Session:
    learner_id: str = "default"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    image: bytes | None = None
    reading: BoardReading | None = None
    last_gap: str | None = None
    rung: int = 0
    max_rung_by_step: dict[str, int] = field(default_factory=dict)
    credited_steps: set[str] = field(default_factory=set)
    penalised_gaps: set[str] = field(default_factory=set)
    log: list[dict] = field(default_factory=list)


@dataclass
class HintResult:
    action: TutorAction
    reading: BoardReading | None
    report: CheckReport | None
    evidence: list[Evidence]  # for the learner model, applied in the background


class TutorEngine:
    def __init__(self, pack: Pack, reader: Reader, phraser: Phraser | None = None):
        self.pack = pack
        self.reader = reader
        self.phraser = phraser or TemplatePhraser()

    # ------------------------------------------------------------ the loop

    def hint(self, session: Session, image: bytes | None = None, student_text: str = "") -> HintResult:
        # Observe. Re-read on a new photo, or when the student says something
        # about the last one (e.g. "yes, that arrow is friction").
        if image is not None:
            session.image = image
        if session.image is None:
            return self._result(session, TutorAction(kind="unreadable", text="Send me a photo of your working and I'll take a look."))
        if image is not None or student_text or session.reading is None:
            session.reading = self.reader.read(self.pack, session.image, student_text)
            fresh = True
        else:
            fresh = False
        reading = session.reading
        if not reading.readable:
            return self._result(session, TutorAction(kind="unreadable", text="I couldn't read that page. Could you send a clearer photo of your working?"), reading)

        # Check (deterministic) and decide: the first gap, in solution order.
        report = check_board(self.pack, reading)
        evidence = self._evidence(session, report) if fresh else []
        gap = report.first_gap
        if gap is None:
            session.last_gap, session.rung = None, 0
            action = TutorAction(kind="complete", text="Everything I can check here holds up. Try a quick sanity check on your answer, such as a limiting case.")
            return self._result(session, action, reading, report, evidence)

        if gap.status == "unsure":
            action = TutorAction(kind="confirm", text=self._confirm_text(gap), gap_id=gap.gap_id, step_id=gap.step.id, concept=gap.step.concept)
            return self._result(session, action, reading, report, evidence)

        # Act: climb the ladder on the same gap, restart at rung 1 on a new one.
        rung = min(session.rung + 1, MAX_RUNG) if gap.gap_id == session.last_gap else 1
        session.last_gap, session.rung = gap.gap_id, rung
        step_id = gap.step.id
        session.max_rung_by_step[step_id] = max(session.max_rung_by_step.get(step_id, 0), rung)

        template = self._template(gap, rung)
        text = self.phraser.phrase(self.pack, template, rung, reading.summary)
        action = TutorAction(kind="hint", text=text, gap_id=gap.gap_id, step_id=step_id, concept=gap.step.concept, rung=rung)
        # Hand back: the result goes to the student; nothing more happens until they act.
        return self._result(session, action, reading, report, evidence)

    # ------------------------------------------------------------ helpers

    def _template(self, gap: StepResult, rung: int) -> str:
        if gap.misconception:
            ladder = gap.misconception.hints
        elif gap.status == "wrong" and gap.step.wrong_hints:
            ladder = gap.step.wrong_hints
        else:
            ladder = gap.step.hints or gap.step.wrong_hints
        return ladder[min(rung, len(ladder)) - 1]

    def _confirm_text(self, gap: StepResult) -> str:
        ev = gap.evidence
        if isinstance(ev, DrawnObject):
            kinds = self.pack.observe.objects["kinds"]
            dirs = self.pack.observe.objects["directions"]
            label = f"the arrow labelled “{ev.label}”" if ev.label else "one of your arrows"
            kind = ev.kind if ev.kind in kinds and ev.kind != "other" else "a force I couldn't identify"
            where = dirs.get(ev.direction, ev.direction)
            return f"Before I say anything: I read {label} as {kind}, pointing {where}. Is that what you meant? If not, tell me what it is."
        if isinstance(ev, WrittenExpression):
            what = self.pack.observe.expressions.get(ev.id, ev.id)
            return f"Before I say anything: I read {what} as ${ev.latex}$. Is that what you wrote?"
        return "I'm not sure I read your page right. Could you tell me what you've drawn so far?"

    def _evidence(self, session: Session, report: CheckReport) -> list[Evidence]:
        out: list[Evidence] = []
        for r in report.results:
            if r.status == "ok" and r.evidence is not None and r.step.id not in session.credited_steps:
                session.credited_steps.add(r.step.id)
                out.append(Evidence(r.step.concept, True, hint_weight(session.max_rung_by_step.get(r.step.id, 0))))
            elif r.status == "wrong" and r.gap_id not in session.penalised_gaps:
                session.penalised_gaps.add(r.gap_id)
                out.append(Evidence(r.step.concept, False))
        return out

    def _result(self, session, action, reading=None, report=None, evidence=None) -> HintResult:
        session.log.append(action.model_dump())
        return HintResult(action, reading, report, evidence or [])
