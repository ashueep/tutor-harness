"""Deterministic checker: compares a BoardReading with a Pack's steps.

This is where correctness is decided, not in the model. It walks the pack's
steps in order and returns the first one that is missing or wrong, so the
tutor always nudges on the clear first error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import sympy
import yaml

from .schemas import BoardReading, Check, DrawnObject, Misconception, Pack, Step, WrittenExpression

PACK_DIR = Path(__file__).parent / "packs"

# Below this confidence the engine asks the student to confirm what it read
# instead of correcting them (design doc: "confirm before correcting").
CONFIDENCE_THRESHOLD = 0.6

Status = Literal["ok", "missing", "wrong", "unsure"]


def load_pack(name_or_path: str) -> Pack:
    path = Path(name_or_path)
    if not path.exists():
        path = PACK_DIR / f"{name_or_path}.yaml"
    return Pack.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass
class StepResult:
    step: Step
    status: Status
    misconception: Misconception | None = None
    evidence: DrawnObject | WrittenExpression | None = None  # what we looked at

    @property
    def gap_id(self) -> str:
        return self.misconception.id if self.misconception else f"{self.step.id}:{self.status}"


@dataclass
class CheckReport:
    results: list[StepResult]

    @property
    def first_gap(self) -> StepResult | None:
        """The first step that is not ok. 'Clear first error' rule."""
        return next((r for r in self.results if r.status != "ok"), None)


# ---------------------------------------------------------------- expressions


class ExpressionMath:
    """Compares the student's expressions with the pack's forms using sympy."""

    def __init__(self, pack: Pack):
        self.names = {name: sympy.Symbol(name, positive=True) for name in pack.symbols}
        # Apply relations repeatedly so f -> mu*N -> mu*m*g*cos(theta).
        self.relations = {self.names[k]: self.parse(v) for k, v in pack.relations.items()}

    def parse(self, text: str) -> sympy.Expr | None:
        # Models sometimes leave LaTeX in: "m*g*\\cos(\\theta)".
        text = text.replace("\\", "").replace("θ", "theta").replace("μ", "mu").replace("µ", "mu")
        text = re.sub(r"\b(?:sympy|sp|math)\.", "", text)
        # sympify evaluates its input, so only let plain maths through.
        if not re.fullmatch(r"[\w\s.+\-*/^()]+", text):
            return None
        if set(re.findall(r"[A-Za-z_]\w*", text)) - set(self.names) - {"sin", "cos", "tan", "sqrt"}:
            return None
        try:
            return sympy.sympify(text, locals=self.names)
        except (sympy.SympifyError, SyntaxError, TypeError, AttributeError, ValueError):
            return None

    def sides(self, text: str) -> list[str]:
        """What a quantity was set equal to. The reader sometimes sends the whole
        equation, "N = m*g*cos(theta)" or "m*a = X = Y"; the first side is then
        the name of the quantity, and the rest are its values."""
        eq = re.fullmatch(r"\s*Eq\((.*),(.*)\)\s*", text)
        parts = list(eq.groups()) if eq else [p for p in re.split(r"[=\n;]+", text)]
        parts = [p.strip() for p in parts if p.strip()]
        return parts[1:] if len(parts) > 1 else parts

    def normalise(self, expr: sympy.Expr) -> sympy.Expr:
        for _ in range(len(self.relations) + 1):
            expr = expr.subs(self.relations)
        return sympy.simplify(expr)

    def equal(self, student: str, form: str, allow_sign_flip: bool = False) -> bool:
        a, b = self.parse(student), self.parse(form)
        if a is None or b is None:
            return False
        a, b = self.normalise(a), self.normalise(b)
        if sympy.simplify(a - b) == 0:
            return True
        return allow_sign_flip and sympy.simplify(a + b) == 0


@lru_cache(maxsize=16)
def _math_for(pack_id: str, pack_json: str) -> ExpressionMath:
    return ExpressionMath(Pack.model_validate_json(pack_json))


def math_for(pack: Pack) -> ExpressionMath:
    return _math_for(pack.id, pack.model_dump_json())


# ---------------------------------------------------------------- checking


def _objects(reading: BoardReading, kind: str) -> list[DrawnObject]:
    return [o for o in reading.objects if o.kind == kind]


def _expressions(reading: BoardReading, expr_id: str) -> list[WrittenExpression]:
    return [e for e in reading.expressions if e.id == expr_id and e.sympy.strip()]


def with_label_expressions(pack: Pack, reading: BoardReading) -> BoardReading:
    """Add the quantities the student stated as arrow labels, not as equations."""
    names = set(pack.symbols)
    added = []
    for o in reading.objects:
        if not o.sympy.strip() or o.sympy.strip() in names:  # a bare "f" or "N" states nothing
            continue
        for rule in pack.observe.from_labels:
            if o.kind == rule.object and rule.direction in (None, o.direction):
                added.append(WrittenExpression(id=rule.expression, latex=o.label, sympy=o.sympy, confidence=o.confidence))
    return reading.model_copy(update={"expressions": reading.expressions + added}) if added else reading


def _matches(check: Check, reading: BoardReading, math: ExpressionMath, every: bool = True) -> tuple[bool, object | None]:
    """Does the board satisfy this check? Returns (matched, evidence).

    A quantity can be written more than once. With `every`, all versions must
    match (is the step right?); without it, one is enough (is this mistake there?).
    """
    if check.no_objects is not None:
        extra = [o for o in reading.objects if o.kind in check.no_objects]
        return (not extra, extra[0] if extra else None)
    if check.object is not None:
        objs = _objects(reading, check.object)
        if check.direction is None:
            return (bool(objs), objs[0] if objs else None)
        good = [o for o in objs if o.direction == check.direction]
        if good:
            return True, good[0]
        return False, (objs[0] if objs else None)
    if check.expression is not None:
        written = _expressions(reading, check.expression)
        if not written:
            return False, None

        def right(side: str) -> bool:
            return any(math.equal(side, form, check.allow_sign_flip) for form in check.equals_list())

        verdicts = [(e, [right(side) for side in math.sides(e.sympy)]) for e in written]
        if every:
            bad = [e for e, v in verdicts if not v or not all(v)]
            # Maths we can't make sense of is a reading problem, not a mistake: ask.
            bad = [e if any(math.parse(s) is not None for s in math.sides(e.sympy)) else e.model_copy(update={"confidence": 0.3}) for e in bad]
            return (False, max(bad, key=lambda e: e.confidence)) if bad else (True, written[0])
        hits = [e for e, v in verdicts if any(v)]
        return (True, max(hits, key=lambda e: e.confidence)) if hits else (False, written[0])
    raise ValueError(f"Check has no condition: {check}")


def check_board(pack: Pack, reading: BoardReading) -> CheckReport:
    math = math_for(pack)
    reading = with_label_expressions(pack, reading)
    results: list[StepResult] = []
    for step in pack.steps:
        ok, evidence = _matches(step.check, reading, math)
        if ok:
            # A correct read we're unsure of still counts as ok: never block on it.
            results.append(StepResult(step, "ok", evidence=evidence))
            continue

        # Not satisfied. Is it absent, or attempted and wrong?
        misconception = None
        for m in (m for m in pack.misconceptions if m.step == step.id):
            hit = next((ev for w in m.patterns() for ok, ev in [_matches(w, reading, math, every=False)] if ok), None)
            if hit is not None:
                misconception, evidence = m, hit
                break

        if evidence is None and any(_matches(pack.step(s).check, reading, math)[0] for s in step.implied_by):
            results.append(StepResult(step, "ok"))
            continue

        if evidence is None and step.check.object is not None:
            # Missing an arrow while some other arrow is a shaky read? Maybe that
            # arrow IS the one we want: ask before saying it's missing.
            shaky = [o for o in reading.objects if o.confidence < CONFIDENCE_THRESHOLD]
            if shaky:
                results.append(StepResult(step, "unsure", None, shaky[0]))
                continue

        attempted = evidence is not None
        if not attempted:
            status: Status = "missing"
        elif evidence.confidence < CONFIDENCE_THRESHOLD:
            status = "unsure"  # don't tell them they're wrong on a shaky read
        else:
            status = "wrong"
        results.append(StepResult(step, status, misconception if status != "missing" else None, evidence))
    return CheckReport(results)
