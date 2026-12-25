"""Replies to what the student says: listens first, then moves them on.

Who decides what:
  - The model reads the student's message: did they answer the last question,
    or show one of the wrong beliefs the pack knows about? It also writes the sentence that responds to them.
  - The pack supplies the physics: the explanation of each belief, why the fix
    is the fix, and the next hint.
  - Code decides whether they have found the fix, from the words the pack lists.
    It makes sure the reply doesn't give the fix away before that, and that no
    question is asked twice.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from .drawing import label_key
from .schemas import Belief, Pack
from .staged_reader import Asker


@dataclass
class AnswerContext:
    message: str
    hint: str  # the hint the student is on now
    seen: list[str] = field(default_factory=list)  # what was read, in words
    right: list[str] = field(default_factory=list)  # parts the checker passed
    problem_part: str = ""  # the part the checker stopped at
    quotable: str = ""  # what the student wrote for that part
    unsettled: list[str] = field(default_factory=list)  # later parts that can't be judged until it's fixed
    lines: list[str] = field(default_factory=list)  # equations on the page, safe to quote back whole
    history: list[dict] = field(default_factory=list)
    next_hints: list[str] = field(default_factory=list)  # hints not shown yet, in order
    beliefs: list[Belief] = field(default_factory=list)  # wrong ideas that lead to this mistake
    found_if: list[str] = field(default_factory=list)  # what a student says when they've found the fix
    why: list[str] = field(default_factory=list)  # explanations not shown yet, once they have found it
    found: bool = False  # they found the fix in an earlier message
    secrets: list[str] = field(default_factory=list)  # later answers, never to be written out


class Heard(BaseModel):
    """What the model makes of the student's message."""

    intent: Literal["question", "misread", "wants_more_help"] = Field(description=(
        "misread: the student says the tutor copied a label, equation or arrow from their page wrongly, and what it really "
        "is. wants_more_help: they only ask for another or bigger hint. question: anything else, including answering the "
        "tutor, disagreeing, being confused or upset, or asking for the answer."))
    answered_last_question: bool = Field(description="True if the message answers, or tries to answer, the tutor's last question.")
    belief: str = Field(description="The id of the listed belief the student shows, in this message or by repeating it. Empty if none.")
    respond: str = Field(description="One or two short sentences responding directly to what the student just said.")
    follow_up: str = Field(description="One or two short sentences that take them forward, ending in one new question.")


@dataclass
class Answer:
    intent: str
    reply: str
    opening: str = ""  # just the part that responds to them
    moved_on: bool = False  # used the next hint, so the ladder goes up one
    found: bool = False
    belief: str = ""
    notes: dict = field(default_factory=dict)  # for the trace: the raw reply and what was cut


class Answerer(Protocol):
    def answer(self, pack: Pack, ctx: AnswerContext) -> Answer: ...


ANSWER_SYSTEM = """You are a warm, patient tutor talking with one student about their own working. First listen: work out what their latest message says. Then write a reply in two parts.

"respond" answers what they just said.
- If they answered your question, say what is right in their answer. If their reasoning was right, say so plainly ("Yes, exactly").
- If they asked something, answer it. If something is in the "right" list you may say it is right.
- If they are confused, say it differently, not again. If they are annoyed or say you were rude, apologise in a few words and mean it. Do not defend yourself.
- Never open by telling them what you can see on their page unless they asked what you can see.
"follow_up" moves them one small step forward with ONE new question, based on "idea_for_next_question".
- Never ask anything in "already_asked", in any wording.

Rules:
- If "student_found_the_fix" is false: do not say what the right expression is or which function belongs where. You may talk about what they wrote and what they were taught.
- If "student_found_the_fix" is true: confirm it, and explain using only "facts".
- Never write out the final answer or a later part of the solution. Never call something wrong unless it is the part that needs another look.
- Never invent physics that is not in the JSON.
- Short, plain, friendly sentences. Write maths like mg cos θ, not LaTeX."""

_GIVEAWAYS = ("trig", "swap", "switch", "interchang", "exchang", "revers", "mixed up", "mix up", "other way", "wrong way", "backward", "flip")
_TRIG = {"sin": r"(?<!co)sin(?=e\b|theta|θ|[\W\d_]|$)", "cos": r"cos(?=ine|theta|θ|[\W\d_]|$)", "tan": r"tan(?=gent|theta|θ|[\W\d_]|$)"}
_TELLING = r"\b(should|must|needs? to|ought|instead|actually|really|not|the one)\b"
_TELLING_ONE = r"\b(correct|right|use|becomes?)\b"  # only telling when a single function is named


def trig_in(text: str) -> set[str]:
    return {name for name, p in _TRIG.items() if re.search(p, text.lower())}


def sentence_is_safe(ctx: AnswerContext, sentence: str) -> bool:
    """Does this sentence keep the solution to itself?"""
    key = label_key(sentence)
    if any(s and label_key(s) in key for s in ctx.secrets):
        return False
    if ctx.found:
        return "=" not in sentence or "θ = 0" in sentence
    if ctx.quotable and trig_in(ctx.quotable) & trig_in(sentence) and re.search(r"\b(actually|really|the one|not)\b.*(perpendicular|parallel|along|into)", sentence.lower()):
        return False  # says where their expression really belongs
    text = sentence
    for quote in sorted([ctx.quotable, *ctx.lines], key=len, reverse=True):
        text = _without_quote(text, quote)
    low, said = text.lower(), " ".join([ctx.hint, *ctx.next_hints[:1], ctx.message]).lower()
    if any(w in low and w not in said for w in _GIVEAWAYS):
        return False
    # Talking about sin and cos is fine; telling them which one belongs is not.
    # Only a function they did NOT use for this part can give it away.
    new = trig_in(low) - trig_in(ctx.quotable)
    both = len(trig_in(low)) > 1
    if new and (re.search(_TELLING, low) or not new <= trig_in(said) or (not both and re.search(_TELLING_ONE, low))):
        return False
    return "=" not in low or "θ = 0" in low or "θ=0" in low


def _without_quote(reply: str, quote: str) -> str:
    """Drop the student's own expression, however it is spelled."""
    key = label_key(quote)
    if len(key) < 3:
        return reply
    names = {"theta": r"\\?(?:theta|θ)", "mu": r"\\?(?:mu|μ|µ)", "sin": r"\\?sin", "cos": r"\\?cos"}
    parts = re.findall(r"theta|sin|cos|mu|.", key)
    pattern = r"(?:equals?|[\s\\,(){}$*_=+\-])*".join(names.get(p, re.escape(p)) for p in parts)
    return re.sub(rf"(?<![A-Za-z]){pattern}(?![A-Za-z])", " it ", reply, flags=re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


_FILLER = set("""a an the is are was be of to in on at by for from and or it its this that these those your you i me my we does do did
    can could would should how what which when where why if then so with as about think tell look now here there formed""".split())


def _content(question: str) -> set[str]:
    """The words that carry the question, so a reworded repeat is recognised."""
    words = re.findall(r"[a-z0-9]+", question.lower().replace("θ", " theta "))
    return {w.rstrip("s") for w in words} - _FILLER


def already_asked(question: str, history: list[dict]) -> bool:
    asked = [s for turn in history for s in split_sentences(turn.get("tutor", "")) if s.endswith("?")]
    new = _content(question)
    for old in map(_content, asked):
        if new and old and len(new & old) / min(len(new), len(old)) >= 0.7:
            return True
    return False


def shown(text: str, history: list[dict]) -> bool:
    return any(text in turn.get("tutor", "") for turn in history)


def tidy_maths(text: str) -> str:
    """Plain symbols: the chat doesn't render loose LaTeX."""
    text = re.sub(r"\\[()\[\]]|\$", "", text)
    text = re.sub(r"\\(sin|cos|tan)\s*", r" \1 ", text).replace("\\theta", "θ").replace("\\mu", "μ")
    text = re.sub(r"\b(sin|cos|tan)\s*(?:theta|θ)", r"\1 θ", text)
    text = re.sub(r"\bmg\s*(sin|cos|tan)", r"mg \1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


OUT_OF_HINTS = "I don't want to go round in circles. Which part of that feels unclear? We can take just that bit."


class ModelAnswerer:
    def __init__(self, asker: Asker):
        self.asker = asker

    def answer(self, pack: Pack, ctx: AnswerContext) -> Answer:
        just_found = not ctx.found and has_found_it(ctx)
        idea = next(iter(ctx.next_hints), ctx.hint)
        request = {
            "problem": pack.problem, "on_their_page": ctx.seen, "right": ctx.right,
            "needs_another_look": ctx.problem_part, "what_they_wrote_for_it": ctx.quotable,
            "later_parts_that_depend_on_it": ctx.unsettled,
            "beliefs": {b.id: b.says for b in ctx.beliefs},
            "student_found_the_fix": ctx.found or just_found,
            "facts": [*ctx.why, *(b.explain[-1] for b in ctx.beliefs)] if ctx.found or just_found else [],
            "idea_for_next_question": idea,
            "already_asked": [s for t in ctx.history for s in split_sentences(t.get("tutor", "")) if s.endswith("?")][-8:],
            "conversation": ctx.history[-8:], "student_says": ctx.message,
        }
        heard = self.asker.ask(ANSWER_SYSTEM, Heard, text=json.dumps(request, ensure_ascii=False))
        return compose(ctx, heard)


def has_found_it(ctx: AnswerContext) -> bool:
    return any(re.search(p, ctx.message.lower()) for p in ctx.found_if)


def compose(ctx: AnswerContext, heard: Heard) -> Answer:
    just_found = not ctx.found and has_found_it(ctx)
    found = ctx.found = ctx.found or just_found
    cut: list[str] = []

    def keep(text: str) -> list[str]:
        out = []
        for s in split_sentences(tidy_maths(text)):
            ok = sentence_is_safe(ctx, s) and not (s.endswith("?") and already_asked(s, ctx.history))
            (out if ok else cut).append(s)
        return out

    respond = [s for s in keep(heard.respond) if not s.endswith("?")]
    if cut and cut[0] == next(iter(split_sentences(tidy_maths(heard.respond))), ""):
        respond = [s for s in respond if not re.match(r"(but|so|that|this|and|because)\b", s.lower())]  # lost what they refer to
    belief = next((b for b in ctx.beliefs if b.id == heard.belief and re.search(b.said_if, ctx.message.lower())), None)
    explain = next((t for t in belief.explain if not shown(t, ctx.history)), "") if belief else ""
    moved_on = False

    if found:
        # They have it, so the job now is the why. The pack's words, so it's right.
        reason = explain or next(iter(ctx.why), "")
        if just_found:
            respond = ["Yes, exactly. You found it yourself."]
        body = [reason] if reason else keep(heard.follow_up)
        if reason:
            respond = respond[:1]  # the pack explains; the model only listens
        if just_found:
            body.append("Try changing that on your page, then see what it does to the lines below.")
    elif explain:
        body, respond = [explain], respond[:1]
    else:
        body = keep(heard.follow_up)
        # With a sentence missing, what's left may refer to nothing: use the pack's hint.
        if len(body) < len(split_sentences(tidy_maths(heard.follow_up))) or not any(s.endswith("?") for s in body):
            hint = next((h for h in ctx.next_hints if not shown(h, ctx.history)), "")
            body, moved_on = [hint or OUT_OF_HINTS], bool(hint)
        elif heard.answered_last_question and ctx.next_hints:
            moved_on = True

    notes = {"model_reply": heard.model_dump(), "cut": cut, "student_found_the_fix": found}
    return Answer(heard.intent, " ".join([*respond, *body]).strip(), " ".join(respond), moved_on, found, belief.id if belief else "", notes)


class PlainAnswerer:
    """No model call: moves on to the next hint."""

    def answer(self, pack: Pack, ctx: AnswerContext) -> Answer:
        hint = next(iter(ctx.next_hints), "")
        return Answer("question", hint or OUT_OF_HINTS, moved_on=bool(hint))
