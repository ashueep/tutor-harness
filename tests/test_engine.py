import json
from pathlib import Path

import pytest

from tutor.checker import check_board, load_pack
from tutor.engine import Session, TutorEngine
from tutor.learner import LearnerStore
from tutor.llm import safe_rewording
from tutor.schemas import BoardReading

BOARDS = sorted((Path(__file__).parent / "boards").glob("*.json"))
PACK = load_pack("ramp_friction")


class StaticReader:
    """Stands in for the vision model: returns a fixed reading."""

    def __init__(self, reading: BoardReading):
        self.reading = reading
        self.calls = 0

    def read(self, pack, image, student_text=""):
        self.calls += 1
        return self.reading


def fixture(path):
    data = json.loads(path.read_text())
    return data["expected_gap"], BoardReading.model_validate(data["reading"])


@pytest.mark.parametrize("path", BOARDS, ids=lambda p: p.stem)
def test_first_gap(path):
    expected, reading = fixture(path)
    gap = check_board(PACK, reading).first_gap
    assert (gap.gap_id if gap else None) == expected


@pytest.mark.parametrize("path", BOARDS, ids=lambda p: p.stem)
def test_first_press_is_rung_one_or_confirm(path):
    expected, reading = fixture(path)
    result = TutorEngine(PACK, StaticReader(reading)).hint(Session(), image=b"photo")
    if expected is None:
        assert result.action.kind == "complete"
    elif expected.endswith(":unsure"):
        assert result.action.kind == "confirm"
        assert "Is that what you meant" in result.action.text
    else:
        assert result.action.kind == "hint" and result.action.rung == 1


def test_ladder_climbs_caps_and_resets():
    _, missing = fixture(Path(__file__).parent / "boards" / "missing_friction.json")
    _, wrong_dir = fixture(Path(__file__).parent / "boards" / "friction_down.json")
    reader = StaticReader(missing)
    engine, session = TutorEngine(PACK, reader), Session()
    rungs = [engine.hint(session, image=b"p" if i == 0 else None).action.rung for i in range(5)]
    assert rungs == [1, 2, 3, 4, 4]
    assert reader.calls == 1  # repeat presses reuse the reading
    # A new photo with a different gap restarts the ladder.
    reader.reading = wrong_dir
    action = engine.hint(session, image=b"p2").action
    assert (action.gap_id, action.rung) == ("friction_points_down_slope", 1)


def test_hints_never_contain_an_equation():
    for step in PACK.steps:
        for text in step.hints + step.wrong_hints:
            assert "=" not in text or "θ =" in text or "μ =" in text, text
    for m in PACK.misconceptions:
        assert len(m.hints) == 4


def test_every_step_has_four_rungs():
    for step in PACK.steps:
        assert len(step.hints) in (0, 4) and len(step.wrong_hints) in (0, 4)
        assert step.hints or step.wrong_hints


def test_phraser_guard_blocks_added_maths():
    template = "There is a normal force from the ramp. Which way does a surface push?"
    assert safe_rewording(template, "The ramp pushes on the block too. Which way does that push go?")
    assert not safe_rewording(template, "The ramp pushes with N = mg cos θ.")


def test_learner_model_credits_and_penalises(tmp_path):
    _, missing = fixture(Path(__file__).parent / "boards" / "missing_friction.json")
    _, correct = fixture(Path(__file__).parent / "boards" / "correct.json")
    reader = StaticReader(missing)
    engine, session, store = TutorEngine(PACK, reader), Session(learner_id="t"), LearnerStore(tmp_path)
    for i in range(3):  # three presses on missing friction: rung 3
        r = engine.hint(session, image=b"p" if i == 0 else None)
        store.record("t", r.evidence)
    reader.reading = correct
    r = engine.hint(session, image=b"p2")
    mastery = store.record("t", r.evidence)
    # Weight done unaided climbs more than friction, which needed a rung-3 hint.
    assert mastery["weight"] > mastery["friction_direction"] > 0.2
