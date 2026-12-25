"""Turns several rough looks at a drawing into one list of arrows.

The vision model is unreliable at two things: it tends to report the diagram it
expects rather than the one on the page, and its idea of an arrow's angle is
coarse. So it is only ever asked where each arrowhead sits on screen, in plain
words and without being told the physics, and it is asked in more than one way.
This module combines those answers and works out the direction on the ramp.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

# Screen angle in degrees for each ramp direction, for a ramp of about 30°
# rising to the right. A ramp rising to the left is mirrored.
RAMP_ANGLES = {"up_slope": 30, "perpendicular_out": 120, "down_slope": 210, "vertical_down": 270, "perpendicular_in": 300}


@dataclass
class Sighting:
    """One arrow as reported by one look at the drawing. x is right, y is up."""

    look: str
    label: str
    x: float
    y: float
    on_block: bool = True
    weight: float = 1.0


@dataclass
class SeenArrow:
    label: str
    direction: str
    confidence: float
    on_block: bool  # at least one look put it on the block
    surely_on_block: bool  # every look did


@dataclass
class _Group:
    sightings: list[Sighting] = field(default_factory=list)

    @property
    def looks(self) -> set[str]:
        return {s.look for s in self.sightings}

    @property
    def angle(self) -> float:
        x = sum(s.x * s.weight for s in self.sightings)
        y = sum(s.y * s.weight for s in self.sightings)
        return math.degrees(math.atan2(y, x)) % 360


def label_key(label: str) -> str:
    """'mg \\sin\\theta', 'mg sin θ' and 'mgsinθ' are the same label."""
    text = label.replace("θ", "theta").replace("Θ", "theta").replace("μ", "mu").replace("µ", "mu")
    return re.sub(r"[^a-z0-9]", "", text.replace("\\text", "").lower())


def _apart(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def combine(sightings: list[Sighting], rises_right: bool) -> list[SeenArrow]:
    groups: dict[str, list[_Group]] = {}
    for s in sightings:
        key = label_key(s.label)
        if not key or (s.x == 0 and s.y == 0):
            continue
        same = groups.setdefault(key, [])
        angle = math.degrees(math.atan2(s.y, s.x)) % 360
        fits = [g for g in same if s.look not in g.looks and _apart(g.angle, angle) <= 90]
        if fits:
            min(fits, key=lambda g: _apart(g.angle, angle)).sightings.append(s)
        else:
            same.append(_Group([s]))

    # A letter is often dropped ("μN" seen as "N"). If a longer label ends with
    # a shorter one, points the same way, and no single look saw both, it is
    # one arrow.
    for long_key in list(groups):
        for short_key in list(groups):
            if long_key == short_key or not long_key.endswith(short_key):
                continue
            for lg in groups[long_key]:
                for sg in list(groups[short_key]):
                    if not (lg.looks & sg.looks) and _apart(lg.angle, sg.angle) <= 45:
                        lg.sightings.extend(sg.sightings)
                        groups[short_key].remove(sg)

    out = []
    for key, gs in groups.items():
        # The same label in two places, though no single look saw it twice, is
        # one arrow the looks disagree about: keep the better-backed place.
        looks = [l for g in gs for l in g.looks]
        disputed = len(gs) > 1 and len(looks) == len(set(looks))
        if disputed:
            gs = [max(gs, key=lambda g: sum(s.weight for s in g.sightings))]
        for g in gs:
            angle = g.angle if rises_right else (180 - g.angle) % 360
            ranked = sorted(RAMP_ANGLES, key=lambda d: _apart(RAMP_ANGLES[d], angle))
            margin = _apart(RAMP_ANGLES[ranked[1]], angle) - _apart(RAMP_ANGLES[ranked[0]], angle)
            confidence = 0.9 if len(g.looks) > 1 else 0.5
            strays = [s for s in g.sightings if s.weight >= 1 and _apart(math.degrees(math.atan2(s.y, s.x)), g.angle) > 60]
            if margin < 5 or disputed or strays:
                confidence = min(confidence, 0.55)
            label = next(s.label for s in g.sightings if label_key(s.label) == key)
            out.append(SeenArrow(label, ranked[0], confidence, any(s.on_block for s in g.sightings),
                                 all(s.on_block for s in g.sightings)))
    # Two differently labelled arrows on the block rarely share a direction, so
    # one of them has probably been misplaced.
    taken = Counter(a.direction for a in out if a.on_block)
    for a in out:
        if a.on_block and taken[a.direction] > 1:
            a.confidence = min(a.confidence, 0.55)
    return out
