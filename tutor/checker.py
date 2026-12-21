"""Deterministic checker: compares a BoardReading with a Pack's steps.

This is where correctness is decided, not in the model. It walks the pack's
steps in order and returns the first one that is missing or wrong, so the
tutor always nudges on the clear first error.
"""

from __future__ import annotations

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
    return Pack.model_validate(yaml.safe_load(path.read_text()))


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
        try:
            return sympy.sympify(text, locals=self.names)
        except (sympy.SympifyError, SyntaxError, TypeError, AttributeError):
            return None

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


def _expression(reading: BoardReading, expr_id: str) -> WrittenExpression | None:
    found = [e for e in reading.expressions if e.id == expr_id and e.sympy.strip()]
    return max(found, key=lambda e: e.confidence) if found else None


def _matches(check: Check, reading: BoardReading, math: ExpressionMath) -> tuple[bool, object | None]:
    """Does the board satisfy this check? Returns (matched, evidence)."""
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
        expr = _expression(reading, check.expression)
        if expr is None:
            return False, None
        ok = any(math.equal(expr.sympy, form, check.allow_sign_flip) for form in check.equals_list())
        return ok, expr
    raise ValueError(f"Check has no condition: {check}")


def check_board(pack: Pack, reading: BoardReading) -> CheckReport:
    math = math_for(pack)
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
            hit, ev = _matches(m.when, reading, math)
            if hit:
                misconception, evidence = m, ev
                break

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
