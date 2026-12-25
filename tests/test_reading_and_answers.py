"""Cases from the first real session (two handwritten photos, sin and cos swapped)."""

import json
import re
from datetime import datetime

from PIL import Image

from tutor.answerer import OUT_OF_HINTS, AnswerContext, Heard, ModelAnswerer, already_asked, compose, has_found_it, sentence_is_safe
from tutor.checker import check_board, load_pack
from tutor.drawing import Sighting as S, combine
from tutor.engine import FOUND, Session, TutorEngine
from tutor.schemas import BoardReading
from tutor.staged_reader import (ArrowList, Cells, Named, OneTip, Page, PlacedList, RoundTheBlock, StagedReader, Triangle)
from tutor.trace import TraceStore

PACK = load_pack("ramp_friction")
FORCES = [("gravity", "vertical_down", "mg", "m*g"), ("normal", "perpendicular_out", "N", "N"), ("friction", "up_slope", "μN", "mu*N")]


def board(objects=(), **expressions):
    return BoardReading(
        readable=True, other_work_latex=[], summary="",
        objects=[dict(kind=k, direction=d, label=l, sympy=s, confidence=0.9, note="") for k, d, l, s in [*FORCES, *objects]],
        expressions=[dict(id=i, latex=s, sympy=s, confidence=0.9) for i, v in expressions.items() for s in ([v] if isinstance(v, str) else v)])


SWAPPED_ARROWS = [("gravity", "down_slope", "mg cosθ", "m*g*cos(theta)"), ("gravity", "perpendicular_in", "mg sinθ", "m*g*sin(theta)")]
SWAPPED = dict(normal_force="N = m*g*sin(theta)",
               net_force_along_slope=["m*a = m*g*cos(theta) - mu*N", "m*g*cos(theta) - mu*m*g*sin(theta)"],
               acceleration="a = g*cos(theta) - mu*g*sin(theta)")


def gap(b):
    g = check_board(PACK, b).first_gap
    return g and g.gap_id


# ---- checks


def test_swapped_components_found_from_arrow_labels_or_equations():
    assert gap(board(SWAPPED_ARROWS, **SWAPPED)) == "sin_cos_swapped_along"
    assert gap(board(SWAPPED_ARROWS)) == "sin_cos_swapped_along"
    assert gap(board(**SWAPPED)) == "sin_cos_swapped_along"  # components never drawn


def test_right_equations_are_not_called_missing_or_wrong():
    right = dict(normal_force="N = m*g*cos(theta)", net_force_along_slope="Eq(m*a, m*g*sin(theta) - mu*N)",
                 acceleration="a = g*sin(theta) - mu*g*cos(theta) = g*(sin(theta) - mu*cos(theta))")
    assert gap(board(**right)) is None
    assert gap(board(acceleration="g*(sin(theta) - mu*cos(theta))")) is None


def test_one_wrong_version_of_an_equation_is_still_wrong():
    results = check_board(PACK, board(normal_force=["m*g*cos(theta)", "m*g"])).results
    assert next(r.status for r in results if r.step.id == "normal_balance") == "wrong"


def test_odd_input_does_not_run_or_crash():
    for text in ("__import__('os').getcwd()", "m*g*", "Eq(N)", "lambda: 1"):
        results = check_board(PACK, board(normal_force=text)).results
        assert next(r.status for r in results if r.step.id == "normal_balance") == "unsure"  # ask, don't correct


def test_leftover_latex_in_an_expression_is_understood():
    b = board([("gravity", "down_slope", "mg cosθ", r"m*g*\cos(\theta)")])
    assert gap(b) == "sin_cos_swapped_along"
    assert gap(board([("gravity", "down_slope", "mg cosθ", "m*g*sympy.cos(theta)")])) == "sin_cos_swapped_along"


def test_acceleration_arrow_is_not_an_extra_force():
    assert gap(board([*SWAPPED_ARROWS, ("acceleration", "down_slope", "a_x", "a")])) == "sin_cos_swapped_along"


def test_first_hint_is_about_splitting_mg_without_naming_the_mistake():
    hints = next(m for m in PACK.misconceptions if m.id == "sin_cos_swapped_along").hints
    assert "how you broke mg into its two components" in hints[0]
    assert not any(w in hints[0].lower() for w in ("sin", "cos", "swap"))


# ---- drawing


def seen(sightings, rises_right=True):
    return {a.label: a.direction for a in combine(sightings, rises_right)}


def test_looks_are_combined_into_ramp_directions():
    looks = [S("list", "mgcosθ", -1, 0), S("place", "mg \\cos\\theta", -1, 0), S("round", "mg cos θ", -1, 1, weight=0.3),
             S("list", "mgsinθ", 1, 0), S("place", "mgsinθ", 1, -1), S("list", "N", 0, 1), S("place", "N", 0, 1),
             S("list", "mg", 0, -1), S("place", "mg", 0, -1), S("place", "f", -1, 0), S("list", "f", -1, 0)]
    assert seen(looks) == {"mgcosθ": "down_slope", "mgsinθ": "perpendicular_in", "N": "perpendicular_out", "mg": "vertical_down", "f": "down_slope"}
    assert seen([S("list", "f", -1, 0), S("place", "f", -1, 1)], rises_right=False) == {"f": "up_slope"}


def test_dropped_letter_is_one_arrow_and_disputes_are_low_confidence():
    looks = [S("list", "N", 0, 1), S("place", "N", 0, 1), S("round", "N", 0, 1, weight=0.3), S("place", "N", 1, 0), S("round", "μN", 1, 1, weight=0.3)]
    assert seen(looks) == {"N": "perpendicular_out", "μN": "up_slope"}
    [arrow] = combine([S("list", "f", 1, 0), S("place", "f", -1, 0)], True)
    assert arrow.confidence < 0.6


class FakeAsker:
    def __init__(self, naming):
        self.naming, self.calls = naming, []

    def ask(self, system, schema, text="", image=None):
        self.calls.append(schema)
        both = [dict(label="mgcosθ", tip="left", touches_block=True), dict(label="mg", tip="down", touches_block=True)]
        placed = [dict(label="mgcosθ", touches_box=True, tip_height="same height", tip_side="left of the box centre", slant="tilted"),
                  dict(label="mg", touches_box=True, tip_height="lower than the box centre", tip_side="directly above or below it", slant="exactly vertical")]
        return {
            Page: lambda: Page(is_student_work=True, lines=["N = mg\\sin\\theta", "mg"]),
            Cells: lambda: Cells(has_drawing=True, block_cell="B2", ramp_cells=["B3", "C2"], arrow_cells=["zz"]),
            RoundTheBlock: lambda: RoundTheBlock(ramp_high_end="right", up_left="", up="", up_right="", down_right="", down="", down_left="", away_from_block=[]),
            ArrowList: lambda: ArrowList(arrows=both), PlacedList: lambda: PlacedList(arrows=placed),
            Triangle: lambda: Triangle(vertical_edge_side="right", sharp_corner_side="left"),
            OneTip: lambda: OneTip(found=False, tip_height="same height", tip_side="left of the box centre"),
            Named: lambda: Named.model_validate(self.naming),
        }[schema]()


def named(label_sympy, line_sympy):
    blank = dict(student_says_label="", student_says_direction="", confirmed_by_student=False)
    return {"labels": [dict(index=0, kind="gravity", sympy=label_sympy, **blank), dict(index=1, kind="gravity", sympy="m*g", **blank)],
            "expressions": [dict(line=0, id="normal_force", latex="N = mg\\sin\\theta", sympy=line_sympy),
                            dict(line=1, id="gravity_along_slope", latex="mg", sympy="m*g")]}


def photo(tmp_path):
    path = tmp_path / "p.jpg"
    Image.new("RGB", (300, 400), "white").save(path)
    return path.read_bytes()


def test_reader_keeps_the_students_version_and_reuses_a_photo(tmp_path):
    asker = FakeAsker(named("m*g*cos(theta)", "m*g*sin(theta)"))
    reader, data = StagedReader(asker), photo(tmp_path)
    first = reader.read(PACK, data)
    assert [(o.label, o.direction, o.sympy) for o in first.objects][0] == ("mgcosθ", "down_slope", "m*g*cos(theta)")
    assert [e.id for e in first.expressions] == ["normal_force"]  # the bare "mg" states nothing
    looks = len(asker.calls)
    assert reader.read(PACK, data) == first and len(asker.calls) == looks + 1  # only the text step again


def test_reader_does_not_trust_a_corrected_transcription(tmp_path):
    reading = StagedReader(FakeAsker(named("m*g*sin(theta)", "m*g*cos(theta)"))).read(PACK, photo(tmp_path))
    assert reading.objects[0].sympy == "" and reading.expressions[0].confidence < 0.6


# ---- answers

M = next(m for m in PACK.misconceptions if m.id == "sin_cos_swapped_along")
HINT = M.hints[0]


def context(message="", **kw):
    kw = {"quotable": "mg\\cos\\theta", "lines": ["N = mg\\sin\\theta"], "next_hints": M.hints[1:], "beliefs": M.beliefs,
          "found_if": M.found_if, "why": M.why, "history": [{"tutor": HINT}],
          "secrets": ["g*sin(theta) - mu*g*cos(theta)", "g*(sin(theta) - mu*cos(theta))"], **kw}
    return AnswerContext(message, HINT, **kw)


def heard(respond="Okay.", follow_up="What do you notice about the angle?", **kw):
    base = dict(intent="question", answered_last_question=False, belief="")
    return Heard(respond=respond, follow_up=follow_up, **{**base, **kw})


def test_guard_lets_it_talk_about_sin_and_cos_but_not_tell():
    ctx = context("x is cos so i wrote mgcos and y is sin so i wrote mgsin")
    for fine in ("You used cos because x usually gets cos.", "Yes, using your axes is fine.", "You were taught x is cos and y is sin.", "You wrote N = mg sin θ.",
                 "Yes, you are right that the x part usually uses cosine."):
        assert sentence_is_safe(ctx, fine), fine
    for leak in ("It should be mg sin θ.", "You swapped them.", "Use sine instead.", "The size you wrote, mg cos θ, is actually the one perpendicular to the ramp.", "a = g", "So a is g sin θ - μ g cos θ."):
        assert not sentence_is_safe(ctx, leak), leak
    found = context("switch them?", found=True)
    assert sentence_is_safe(found, "The part along the ramp gets sin.")
    assert not sentence_is_safe(found, "That makes it g(sin θ − μ cos θ).")


def test_a_question_is_never_asked_twice():
    ctx = context("because x is cos")
    a = compose(ctx, heard("I see.", "How did you decide on the size of each one?", answered_last_question=True))
    assert a.reply == "I see. " + M.hints[1] and a.moved_on
    ctx = context("dunno", next_hints=[], history=[{"tutor": h} for h in M.hints])
    assert already_asked("In that triangle, which side is opposite to theta?", ctx.history)
    a = compose(ctx, heard("", M.hints[3]))
    assert a.reply == OUT_OF_HINTS and not a.moved_on


def test_no_leftover_question_when_part_of_the_reply_is_cut():
    a = compose(context("how is it not parallel?"), heard("Yes, it is parallel.", "It should be mg sin θ. Does yours give that result?"))
    assert a.reply == "Yes, it is parallel. " + M.hints[1]


def test_belief_is_explained_in_steps():
    first = compose(context("x axis is usually cos right?"), heard("That's a fair thing to say.", belief="x_is_always_cos"))
    assert first.reply == "That's a fair thing to say. " + M.beliefs[0].explain[0]
    again = compose(context("i was taught x is cos", history=[{"tutor": first.reply}]), heard("", belief="x_is_always_cos"))
    assert again.reply == M.beliefs[0].explain[1]


def test_finding_the_fix_is_confirmed_and_explained():
    a = compose(context("so it has to be switched? why??"), heard("Not quite. It is something else."))
    assert a.found and a.reply.startswith("Yes, exactly.") and "Not quite" not in a.reply and M.why[0] in a.reply
    b = compose(context("i still dont get why", found=True, why=M.why[1:]), heard("Sorry, let me try another way."))
    assert b.reply == "Sorry, let me try another way. " + M.why[1]


def test_what_counts_as_finding_the_fix():
    for yes in ("so it has to be switched?", "why the components have to be swapped", "should it be mg sin theta along the ramp?", "how is it mg sin theta for x axes"):
        assert has_found_it(context(yes)), yes
    for no in ("x is cos so i wrote it as mgcos and y is usually sin so i wrote it as mgsin", "should i flip the x axis?",
               "are you trying to say the x axes should have been pointing down?", "is N = mg sin theta wrong?"):
        assert not has_found_it(context(no)), no


def test_explanations_before_the_fix_do_not_state_it():
    for m in PACK.misconceptions:
        for text in [t for b in m.beliefs for t in b.explain]:
            assert "mg sin" not in text and "mg cos" not in text


class FixedReader:
    def __init__(self, reading):
        self.reading, self.calls = reading, 0

    def read(self, pack, image, student_text=""):
        self.calls += 1
        return self.reading


class ScriptedAsker:
    def __init__(self, **kw):
        self.say(**kw)
        self.seen = []

    def say(self, **kw):
        self.next = heard(**kw)

    def ask(self, system, schema, text="", image=None):
        self.seen.append(json.loads(text))
        return self.next


def tutor(asker, reading):
    reader = FixedReader(reading)
    return reader, TutorEngine(PACK, reader, answerer=ModelAnswerer(asker)), Session()


def test_the_session_that_went_wrong():
    """25 Dec: the student's answers were ignored and one question came five times."""
    asker = ScriptedAsker()
    reader, engine, session = tutor(asker, board(SWAPPED_ARROWS, **SWAPPED))
    said = [engine.hint(session, image=b"p").action]
    asker.say(respond="That makes sense as a rule.", belief="x_is_always_cos", answered_last_question=True)
    said.append(engine.hint(session, student_text="x axes is cos so i wrote mgcos and y is sin").action)
    said.append(engine.hint(session, student_text="i was taught that x axes is cos").action)
    said.append(engine.hint(session).action)
    asker.say(respond="Yes, exactly.")
    said.append(engine.hint(session, student_text="at 0 it becomes mg. ohhh that is wrong. it has to be switched? why??").action)
    asker.say(respond="Sorry, that was unfair of me.")
    said.append(engine.hint(session, student_text="why are you so rude? i still dont get why").action)
    texts = [a.text for a in said]
    assert reader.calls == 1
    questions = [s for t in texts for s in re.split(r"(?<=[.?!]) ", t) if s.endswith("?")]
    assert len(questions) == len(set(questions))
    assert M.why[0] in texts[4] and M.why[1] in texts[5] and texts[5].startswith("Sorry")
    assert not any("settle one thing" in t for t in texts)
    assert engine.hint(session).action.text == FOUND


def test_answering_moves_the_ladder_and_a_plain_question_does_not():
    asker = ScriptedAsker(respond="Yes, your friction arrow is right.", follow_up="What else acts along the ramp?")
    reader, engine, session = tutor(asker, board(SWAPPED_ARROWS, **SWAPPED))
    assert engine.hint(session, image=b"p").action.rung == 1
    a = engine.hint(session, student_text="is my friction arrow right?").action
    assert (a.kind, a.rung) == ("answer", 1) and a.text.startswith("Yes, your friction")
    asker.say(follow_up="What happens on a flat floor?", answered_last_question=True)
    assert engine.hint(session, student_text="i used the x axis").action.rung == 2
    asker.say(intent="wants_more_help")
    assert engine.hint(session, student_text="bigger hint").action.rung == 3


def test_new_photo_with_a_question_and_a_gap_that_comes_back():
    asker = ScriptedAsker(respond="Your axis is fine.", follow_up="How do the two parts of mg compare?")
    reader, engine, session = tutor(asker, board(SWAPPED_ARROWS, **SWAPPED))
    first = engine.hint(session, image=b"p", student_text="is my axis ok?").action
    assert (first.kind, first.rung) == ("hint", 1) and first.text.startswith("Your axis is fine")
    reader.reading = board()
    assert engine.hint(session, image=b"p2").action.gap_id == "resolve_gravity_along:missing"
    reader.reading = board(SWAPPED_ARROWS)
    assert engine.hint(session, image=b"p3").action.rung == 2  # carries on, doesn't restart


def test_mg_and_its_component_are_told_apart():
    class Order:
        def ask(self, system, schema, text="", image=None):
            return schema(further_right="first" if "First arrow: mgsin" in text else "second")
    looks = [S("list", "mg", 1, -1), S("place", "mg", 1, -1), S("list", "mgsinθ", 0, -1), S("place", "mgsinθ", 0, -1)]
    arrows = combine(looks, True)
    StagedReader(Order())._check_order(arrows, True, b"")
    assert {a.label: a.direction for a in arrows} == {"mg": "vertical_down", "mgsinθ": "perpendicular_in"}


# ---- trace


def test_trace_keeps_photo_and_both_sides(tmp_path):
    store, started = TraceStore(tmp_path / "traces"), datetime(2026, 1, 2, 3, 4, 5)
    base = {"time": "2026-01-02T03:04:05", "steps": [], "reading": None}
    store.record("abc", started, {**base, "student": "", "action": {"kind": "hint", "rung": 1, "gap_id": "g", "text": "θ?"}}, photo(tmp_path))
    store.record("abc", started, {**base, "student": "why?", "error": "boom"})
    store.record("abc", started, {**base, "student": "bad photo", "error": "x"}, b"not an image")
    [folder] = (tmp_path / "traces").iterdir()
    turns = [json.loads(line) for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(turns) == 3 and turns[0]["photo"] == "photo_1.jpg" and (folder / "photo_1.jpg").exists()
    chat = (folder / "conversation.md").read_text(encoding="utf-8")
    assert "θ?" in chat and "why?" in chat and "boom" in chat
