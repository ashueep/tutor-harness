"""The contracts between the parts of the harness.

- BoardReading: reader -> engine. What is on the student's page, in one
  consistent form (objects + LaTeX/sympy expressions), each with a confidence.
- TutorAction: engine -> surface. One move: a hint at some rung, a confirming
  question, or a well-done.
- Pack: topic file -> engine. Loaded from YAML; see packs/ramp_friction.yaml.

Nothing in here knows any physics.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- board state


class DrawnObject(BaseModel):
    """Something drawn on the page, such as a force arrow."""

    kind: str = Field(description="One of the pack's object kinds, e.g. 'friction'. Use 'other' if none fit.")
    direction: str = Field(description="One of the pack's directions, e.g. 'up_slope'. Use 'unclear' if you cannot tell.")
    label: str = Field(description="The label exactly as the student wrote it, e.g. 'f_k'. Empty if unlabelled.")
    confidence: float = Field(description="0 to 1: how sure you are about BOTH kind and direction.")
    note: str = Field(description="Anything odd about this object, or empty.")


class WrittenExpression(BaseModel):
    """A quantity the pack asks about, as the student wrote it."""

    id: str = Field(description="One of the pack's expression ids, e.g. 'normal_force'.")
    latex: str = Field(description="What the student wrote, transcribed faithfully into LaTeX, mistakes included.")
    sympy: str = Field(description="The same expression in sympy syntax using ONLY the pack's symbol names, e.g. 'm*g*cos(theta)'.")
    confidence: float = Field(description="0 to 1: how sure you are that you read and mapped it correctly.")


class BoardReading(BaseModel):
    readable: bool = Field(description="False if the image is not student work or is too unclear to read.")
    objects: list[DrawnObject]
    expressions: list[WrittenExpression]
    other_work_latex: list[str] = Field(description="Any other lines the student wrote, in LaTeX, in order.")
    summary: str = Field(description="One or two plain sentences describing what is on the page.")


# ---------------------------------------------------------------- tutor action

ActionKind = Literal["hint", "confirm", "complete", "unreadable"]


class TutorAction(BaseModel):
    kind: ActionKind
    text: str
    gap_id: str | None = None  # the step or misconception being hinted on
    step_id: str | None = None
    concept: str | None = None
    rung: int | None = None  # 1..4 for hints


# ---------------------------------------------------------------- topic pack


class Check(BaseModel):
    """How to tell whether a step is done. Exactly one form is used:

    - {object, direction}: an object of this kind, pointing this way
    - {no_objects: [...]}: none of these kinds may appear
    - {expression, equals: [...]}: the expression equals one of these forms
    """

    object: str | None = None
    direction: str | None = None
    no_objects: list[str] | None = None
    expression: str | None = None
    equals: list[str] | str | None = None
    allow_sign_flip: bool = False

    def equals_list(self) -> list[str]:
        if self.equals is None:
            return []
        return [self.equals] if isinstance(self.equals, str) else list(self.equals)


class Step(BaseModel):
    id: str
    concept: str
    check: Check
    hints: list[str]  # rungs 1..4 when the step is missing
    wrong_hints: list[str] = []  # rungs 1..4 when the step is attempted but wrong


class Misconception(BaseModel):
    id: str
    step: str
    when: Check
    hints: list[str]


class Observe(BaseModel):
    objects: dict  # {what, kinds: {name: description}, directions: {name: description}}
    expressions: dict[str, str]


class Pack(BaseModel):
    id: str
    subject: str
    title: str
    problem: str
    symbols: dict[str, str]
    relations: dict[str, str] = {}
    observe: Observe
    concepts: dict[str, str]
    steps: list[Step]
    misconceptions: list[Misconception] = []

    def step(self, step_id: str) -> Step:
        return next(s for s in self.steps if s.id == step_id)
