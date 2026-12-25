"""The tutor loop: observe -> check -> decide -> act -> hand back.

Subject-agnostic: everything it knows about the topic comes from the Pack.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime

from .answerer import AnswerContext, Answer, Answerer, PlainAnswerer, shown
from .checker import CheckReport, StepResult, check_board
from .learner import Evidence, hint_weight
from .llm import Phraser, Reader, TemplatePhraser
from .schemas import BoardReading, DrawnObject, Pack, TutorAction, WrittenExpression

MAX_RUNG = 4
LAST_HINT = "That was my biggest hint for this one. Tell me how you're thinking about it, or which bit is unclear, and we'll work from there."
FOUND = "You've already worked this one out. Change that part on your page and send me a new photo, and we'll check the next line together."
COMPLETE = "Everything I can check here holds up. Try a quick sanity check on your answer, such as a limiting case."


@dataclass
class Session:
    learner_id: str = "default"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    image: bytes | None = None
    reading: BoardReading | None = None
    rungs: dict[str, int] = field(default_factory=dict)  # how far up each gap's ladder
    found: set[str] = field(default_factory=set)  # gaps whose fix the student worked out
    notes: dict = field(default_factory=dict)  # how the last reply was made, for the trace
    awaiting_confirm: bool = False
    history: list[dict] = field(default_factory=list)  # the chat so far
    started: datetime = field(default_factory=datetime.now)
    max_rung_by_step: dict[str, int] = field(default_factory=dict)
    credited_steps: set[str] = field(default_factory=set)
    penalised_gaps: set[str] = field(default_factory=set)
    log: list[dict] = field(default_factory=list)


@dataclass
class HintResult:
    action: TutorAction
    reading: BoardReading | None = None
    report: CheckReport | None = None
    evidence: list[Evidence] = field(default_factory=list)  # for the learner model, applied in the background


class TutorEngine:
    def __init__(self, pack: Pack, reader: Reader, phraser: Phraser | None = None, answerer: Answerer | None = None):
        self.pack = pack
        self.reader = reader
        self.phraser = phraser or TemplatePhraser()
        self.answerer = answerer or PlainAnswerer()

    # ------------------------------------------------------------ the loop

    def hint(self, session: Session, image: bytes | None = None, student_text: str = "") -> HintResult:
        session.notes = {}
        result = self._respond(session, image, student_text)
        if student_text:
            session.history.append({"student": student_text})
        session.history.append({"tutor": result.action.text})
        session.awaiting_confirm = result.action.kind == "confirm"
        session.log.append(result.action.model_dump())
        return result

    def _respond(self, session: Session, image: bytes | None, student_text: str) -> HintResult:
        # Observe. A new photo is read on its own: what the student says about
        # their work must not colour what the reader sees.
        fresh = image is not None or session.reading is None
        if image is not None:
            session.image, session.reading = image, None
        if session.image is None:
            return HintResult(TutorAction(kind="unreadable", text="Send me a photo of your working and I'll take a look."))
        if session.reading is None:
            session.reading = self.reader.read(self.pack, session.image)
        elif student_text and session.awaiting_confirm:
            # They're answering "is that what you meant?", so it settles the reading.
            session.reading, fresh = self.reader.read(self.pack, session.image, student_text), True
            student_text = ""
        if not session.reading.readable:
            return HintResult(TutorAction(kind="unreadable", text="I couldn't read that page. Could you send a clearer photo of your working?"), session.reading)

        # Check (deterministic) and decide: the first gap, in solution order.
        report = check_board(self.pack, session.reading)
        evidence = self._evidence(session, report) if fresh else []

        if student_text and not fresh:
            answer = self._answer(session, report, student_text)
            if answer.intent == "misread":
                corrected = self.reader.read(self.pack, session.image, student_text)
                before = report.first_gap
                session.reading, report = corrected, check_board(self.pack, corrected)
                after = report.first_gap
                if (before and before.gap_id) != (after and after.gap_id):
                    return self._next_hint(session, report, self._evidence(session, report))
            if answer.intent != "wants_more_help":
                gap = report.first_gap
                action = TutorAction(kind="answer", text=answer.reply)
                if gap:
                    action = TutorAction(kind="answer", text=answer.reply, gap_id=gap.gap_id, step_id=gap.step.id,
                                         concept=gap.step.concept, rung=session.rungs.get(gap.gap_id) or None)
                return HintResult(action, session.reading, report, evidence)
            student_text = ""
            result = self._next_hint(session, report, evidence)
            result.action.text = f"{answer.opening} {result.action.text}".strip()
            return result
        return self._next_hint(session, report, evidence, student_text)

    def _next_hint(self, session: Session, report: CheckReport, evidence: list[Evidence], student_text: str = "") -> HintResult:
        reading, gap = session.reading, report.first_gap
        if gap is None:
            text = COMPLETE
            if student_text:
                text = self._answer(session, report, student_text).reply
            return HintResult(TutorAction(kind="complete", text=text), reading, report, evidence)

        if gap.status == "unsure":
            action = TutorAction(kind="confirm", text=self._confirm_text(gap), gap_id=gap.gap_id, step_id=gap.step.id, concept=gap.step.concept)
            return HintResult(action, reading, report, evidence)

        # Act: one rung up on this gap. Each gap remembers its own rung, so a
        # gap that comes back carries on where it left off.
        before = session.rungs.get(gap.gap_id, 0)
        if gap.gap_id in session.found and not student_text:
            action = TutorAction(kind="answer", text=FOUND, gap_id=gap.gap_id, step_id=gap.step.id, concept=gap.step.concept, rung=before)
            return HintResult(action, reading, report, evidence)
        rung, step_id = self._climb(session, gap), gap.step.id
        if student_text:  # a new photo sent with a question: answer it with this hint
            text = self._answer(session, report, student_text, new_photo=True).reply
        elif before == MAX_RUNG and shown(self._template(gap, rung), session.history):
            text = LAST_HINT
        else:
            text = self.phraser.phrase(self.pack, self._template(gap, rung), rung, reading.summary)
        action = TutorAction(kind="hint", text=text, gap_id=gap.gap_id, step_id=step_id, concept=gap.step.concept, rung=rung)
        # Hand back: the result goes to the student; nothing more happens until they act.
        return HintResult(action, reading, report, evidence)

    # ------------------------------------------------------------ helpers

    def _climb(self, session: Session, gap: StepResult) -> int:
        rung = min(session.rungs.get(gap.gap_id, 0) + 1, MAX_RUNG)
        session.rungs[gap.gap_id] = rung
        session.max_rung_by_step[gap.step.id] = max(session.max_rung_by_step.get(gap.step.id, 0), rung)
        return rung

    def _answer(self, session: Session, report: CheckReport, message: str, new_photo: bool = False) -> Answer:
        answer = self.answerer.answer(self.pack, self._context(session, report, message, new_photo))
        session.notes, gap = answer.notes, report.first_gap
        if gap and answer.found:
            session.found.add(gap.gap_id)
        if gap and answer.moved_on and not new_photo and answer.intent == "question":
            self._climb(session, gap)
        return answer

    def _context(self, session: Session, report: CheckReport, message: str, new_photo: bool = False) -> AnswerContext:
        """What the answerer may know: the facts of the page and the checker's verdict."""
        observe, gap = self.pack.observe, report.first_gap
        dirs = observe.objects["directions"]
        seen = [f"an arrow labelled {o.label or '(nothing)'}, pointing {dirs.get(o.direction, o.direction)}" for o in session.reading.objects]
        seen += [f"{observe.expressions.get(e.id, e.id)}: {e.latex}" for e in session.reading.expressions]
        right = [self._describe(r.step) for r in report.results if r.status == "ok"]
        if gap is None:
            return AnswerContext(message, COMPLETE, seen, right, history=session.history)
        ev = gap.evidence
        quote = (ev.latex if isinstance(ev, WrittenExpression) else ev.label if isinstance(ev, DrawnObject) else "")
        state = ("not on the page yet" if gap.status == "missing"
                 else "the size they wrote is off; the direction of its arrow is not the problem" if gap.step.check.expression
                 else "something is off here")
        rung, m = max(1, session.rungs.get(gap.gap_id, 0)), gap.misconception
        # On a new photo this rung's hint hasn't been said yet.
        later = [self._template(gap, r) for r in range(rung if new_photo else rung + 1, MAX_RUNG + 1)]
        after = self.pack.steps[self.pack.steps.index(gap.step) + 1:]
        # Later answers long enough to recognise in a sentence.
        secrets = [form for s in after for form in s.check.equals_list() if form.count("theta") > 1]
        return AnswerContext(message, self._template(gap, rung), seen, right,
                             f"{self._describe(gap.step)} ({state})", quote if gap.status == "wrong" else "",
                             [self._describe(r.step) for r in report.results if r.status == "wrong" and r is not gap],
                             [e.latex for e in session.reading.expressions if "=" in e.latex], session.history,
                             next_hints=[h for h in later if not shown(h, session.history)],
                             beliefs=m.beliefs if m else [], found_if=m.found_if if m else [],
                             why=[w for w in m.why if not shown(w, session.history)] if m else [],
                             found=gap.gap_id in session.found, secrets=secrets)

    def _describe(self, step) -> str:
        c, observe = step.check, self.pack.observe
        if c.object:
            return f"the {c.object} arrow and which way it points"
        if c.expression:
            return observe.expressions.get(c.expression, c.expression)
        return "no extra arrows that aren't real forces"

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
