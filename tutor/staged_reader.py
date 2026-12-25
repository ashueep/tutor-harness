"""Reads a page in small steps, so the model copies the page instead of the textbook.

Asked to read a whole page while knowing the problem, the model "corrects" a
swapped sin/cos or a backwards friction arrow. So the looks at the photo never
mention physics:

  1. copy the written lines, and find the drawing (red grid laid over the photo)
  2. zoom in on the drawing and ask, three ways, where each arrowhead is
  3. code combines those into arrows with a direction on the ramp (drawing.py)
  4. a text-only step says which line or label is which quantity; code rejects
     it if the maths no longer matches what was copied
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from collections import Counter, OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field

from .drawing import SeenArrow, Sighting, combine
from .schemas import BoardReading, DrawnObject, Pack, WrittenExpression

T = TypeVar("T", bound=BaseModel)
GRID = 8
COLUMNS = "ABCDEFGH"
VISION_EDGE = 1500


class Asker(Protocol):
    """One model call: instructions + optional JPEG + text in, a filled-in schema out."""

    def ask(self, system: str, schema: type[T], text: str = "", image: bytes | None = None) -> T: ...


# ---------------------------------------------------------------- what we ask

Side = Literal["left", "right"]


class Page(BaseModel):
    is_student_work: bool = Field(description="False if this is not handwritten or drawn physics/maths working, or cannot be read at all.")
    lines: list[str] = Field(description="Every line of writing outside the drawing, top to bottom, in LaTeX. Copy a line that starts with '=' as its own line. Leave out anything crossed out.")


class Cells(BaseModel):
    has_drawing: bool
    block_cell: str = Field(description="the one cell holding the block (the small box on the ramp)")
    ramp_cells: list[str] = Field(description="every cell the ramp triangle passes through")
    arrow_cells: list[str] = Field(description="every cell holding an arrow attached to the block, or that arrow's label")


class RoundTheBlock(BaseModel):
    ramp_high_end: Side
    up_left: str
    up: str
    up_right: str
    down_right: str
    down: str
    down_left: str
    away_from_block: list[str] = Field(description="labels of arrows not attached to the block, such as axes")


class ListedArrow(BaseModel):
    label: str = Field(description="text written beside this arrow's tip, copied character for character")
    tip: Literal["up", "down", "left", "right", "up-left", "up-right", "down-left", "down-right"] = Field(
        description="where the arrowhead is on screen, seen from the other end of the arrow")
    touches_block: bool = Field(description="true if the arrow starts on or in the block; false for axes and arrows drawn off to the side")


class ArrowList(BaseModel):
    arrows: list[ListedArrow]


class PlacedArrow(BaseModel):
    label: str = Field(description="text written beside this arrow's tip, copied character for character")
    touches_box: bool = Field(description="true if the arrow starts on or in the box; false for arrows drawn off to the side")
    tip_height: Literal["higher than the box centre", "same height", "lower than the box centre"]
    tip_side: Literal["left of the box centre", "directly above or below it", "right of the box centre"]
    slant: Literal["exactly vertical", "tilted", "exactly horizontal"]


class PlacedList(BaseModel):
    arrows: list[PlacedArrow]


class OneTip(BaseModel):
    found: bool
    tip_height: Literal["higher than the box centre", "same height", "lower than the box centre"]
    tip_side: Literal["left of the box centre", "directly above or below it", "right of the box centre"]


class FurtherRight(BaseModel):
    further_right: Literal["first", "second", "cannot tell"]


class Triangle(BaseModel):
    vertical_edge_side: Side = Field(description="which side of the triangle its vertical edge is on")
    sharp_corner_side: Side = Field(description="which side the sharp bottom corner is on, where the sloping edge meets the bottom edge")


class NamedLabel(BaseModel):
    index: int
    kind: str
    sympy: str = Field(description="The label in sympy syntax, e.g. 'm*g*cos(theta)'. Empty if it is not maths.")
    student_says_label: str = Field(description="Only if the student's message says this label was copied wrongly: the label they give. Otherwise empty.")
    student_says_direction: str = Field(description="Only if the student's message says the direction given for this arrow is wrong: the direction they give. Otherwise empty.")
    confirmed_by_student: bool = Field(description="True only if the student's message confirms or explains this arrow.")


class NamedLine(BaseModel):
    line: int = Field(description="index of the line this comes from")
    id: str
    latex: str = Field(description="The part of the line used, unchanged.")
    sympy: str


class Named(BaseModel):
    labels: list[NamedLabel]
    expressions: list[NamedLine]


PAGE_PROMPT = ("Copy what is written in this photo. Do not interpret or correct: copy character by character, "
               "including anything that looks wrong.")
GRID_PROMPT = ("A red grid has been laid over a photo of handwritten physics working. Columns are A to H from the left, "
               "rows 1 to 8 from the top; each cell's name is in its top-left corner. Find the drawing of the block on "
               "the ramp, not the equations.")
_COPYING = ("You are copying the drawing, not explaining it. Labels may be unusual or wrong: copy what is written, never "
            "what you would expect. ")
ROUND_PROMPT = ("The photo shows a hand-drawn diagram: a sloped line (the ramp), a block on it, and arrows starting at the "
                "block. " + _COPYING + "Go round the block one direction at a time. For each direction, look for an "
                "arrowhead on that side of the block and copy the label beside that arrowhead. Leave it empty if there is "
                "no arrowhead on that side. The sloped ramp line itself is not an arrow.")
LIST_PROMPT = ("The photo shows a hand-drawn diagram: a sloped line (the ramp), a block on it, and arrows. " + _COPYING
               + "List every arrow, one entry each. Look at the arrowhead to decide which end is the tip.")
PLACE_PROMPT = ("The picture is a line drawing: a triangle with a sloping top edge, a small tilted box sitting on that edge, "
                "and arrows. Report only the geometry. For every arrow, find its arrowhead (the end with the two short "
                "barbs) and say where that arrowhead is compared with the centre of the box. Copy the text beside each "
                "arrowhead exactly as written, even if it looks odd. One entry per arrow; the triangle's edges are not arrows.")
TIP_PROMPT = ("The picture is a line drawing: a triangle with a sloping top edge, a small tilted box sitting on that edge, "
              "and arrows. Find the one arrow you are asked about by the text written beside it, find its arrowhead (the "
              "end with the two short barbs), and say where that arrowhead is compared with the centre of the box.")
ORDER_PROMPT = ("The picture is a line drawing with a small tilted box and arrows. You are asked about two arrows, each named by the "
                "text written beside its arrowhead. Say which of the two arrowheads is further to the right in the picture.")
TRIANGLE_PROMPT = "The picture is a line drawing with one large right-angled triangle. Report only the triangle's shape."


def naming_prompt(pack: Pack) -> str:
    def listing(d):
        return "\n".join(f"  - {k}: {v}" for k, v in d.items())
    o = pack.observe
    return f"""You sort a student's copied working into named slots. You are not the tutor: never judge, correct, complete or simplify. The student's maths may be wrong, and it must stay exactly as wrong as it is.

You get JSON with "arrow_labels" and "lines" (LaTeX), both numbered, and sometimes "student_message".

For every arrow label, give its kind:
{listing(o.objects["kinds"])}
Directions, used only when the student's message states one:
{listing(o.objects["directions"])}

For the lines, record these quantities, only where a line states one. A line starting with "=" continues the line above it, and is another version of the same quantity. Skip lines that fit none.
{listing(o.expressions)}

Write sympy with only these names (map the student's notation onto them, e.g. F_N or R to N, f_k or F_f to f, a_x to a):
{listing(pack.symbols)}
Give only the side of the equation that states the quantity, translated term by term in the same order: "N = 3mg" gives "3*m*g".

If the student's message says something was copied wrongly, use their correction. Otherwise, including when they only repeat what is already there, the message changes nothing."""


# ---------------------------------------------------------------- the reader


@dataclass
class Scan:
    page: Page
    arrows: list[SeenArrow]
    sightings: list[Sighting]  # what each look reported, for debugging
    crop: bytes = b""
    rises_right: bool = True


def _jpeg(img: Image.Image, edge: int = VISION_EDGE, enlarge: bool = False) -> bytes:
    k = edge / max(img.size)
    if k < 1 or enlarge:
        img = img.resize((max(1, round(img.width * k)), max(1, round(img.height * k))))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _with_grid(img: Image.Image) -> Image.Image:
    g = img.copy()
    g.thumbnail((VISION_EDGE, VISION_EDGE))
    d = ImageDraw.Draw(g)
    w, h = g.width / GRID, g.height / GRID
    font = ImageFont.load_default(size=max(10, int(min(w, h) * 0.22)))
    for i in range(GRID):
        d.line([(i * w, 0), (i * w, g.height)], fill="red", width=2)
        d.line([(0, i * h), (g.width, i * h)], fill="red", width=2)
        for j in range(GRID):
            d.text((i * w + 4, j * h + 2), f"{COLUMNS[i]}{j + 1}", fill="red", font=font)
    return g


def _crop_to(img: Image.Image, cells: Cells) -> Image.Image:
    found = [(COLUMNS.index(c[0]), int(c[1]) - 1)
             for c in (x.strip().upper() for x in [cells.block_cell, *cells.ramp_cells, *cells.arrow_cells])
             if re.fullmatch(r"[A-H][1-8]", c)]
    if not found:
        return img
    xs, ys = [c[0] for c in found], [c[1] for c in found]
    w, h, m = img.width / GRID, img.height / GRID, 0.5  # margin, in cells
    return img.crop((int(max(0, (min(xs) - m) * w)), int(max(0, (min(ys) - m) * h)),
                     int(min(img.width, (max(xs) + 1 + m) * w)), int(min(img.height, (max(ys) + 1 + m) * h))))


_TIP = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0),
        "up-left": (-1, 1), "up-right": (1, 1), "down-left": (-1, -1), "down-right": (1, -1)}


def _place(a: PlacedArrow | OneTip) -> tuple[int, int]:
    return {"l": -1, "d": 0, "r": 1}[a.tip_side[0]], {"h": 1, "s": 0, "l": -1}[a.tip_height[0]]


def sightings(around: RoundTheBlock, listed: ArrowList, placed: PlacedList) -> list[Sighting]:
    out = []
    for a in listed.arrows:
        out.append(Sighting("list", a.label, *_TIP[a.tip], on_block=a.touches_block))
    for a in placed.arrows:
        x, y = _place(a)
        if a.slant == "exactly vertical":
            x = 0
        out.append(Sighting("place", a.label, x, y, on_block=a.touches_box))
    # This look finds labels the others miss, but its angles are the roughest.
    for slot in ("up_left", "up", "up_right", "down_right", "down", "down_left"):
        label = getattr(around, slot)
        if label.strip():
            out.append(Sighting("round", label, *_TIP[slot.replace("_", "-")], weight=0.3))
    return out


def trig_order(text: str) -> list[str]:
    return re.findall(r"sin|cos|tan", text)


class StagedReader:
    def __init__(self, asker: Asker):
        self.asker = asker
        self._scans: OrderedDict[str, Scan] = OrderedDict()  # same photo, same reading

    def read(self, pack: Pack, image: bytes, student_text: str = "") -> BoardReading:
        key = hashlib.sha256(image).hexdigest()
        scan = self._scans.get(key)
        if scan is None:
            scan = self._scan(image)
            self._scans[key] = scan
            while len(self._scans) > 32:
                self._scans.popitem(last=False)
            with ThreadPoolExecutor(1) as pool:  # naming doesn't need the directions, so do both at once
                order = pool.submit(self._check_order, scan.arrows, scan.rises_right, scan.crop)
                return self._name(pack, scan, student_text, wait_for=order)
        if not scan.page.is_student_work and not scan.arrows:
            return BoardReading(readable=False, objects=[], expressions=[], other_work_latex=[], summary="")
        return self._name(pack, scan, student_text)

    # -- looking at the photo

    def _scan(self, data: bytes) -> Scan:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        ask = self.asker.ask
        with ThreadPoolExecutor(5) as pool:
            page = pool.submit(ask, PAGE_PROMPT, Page, image=_jpeg(img))
            cells = ask(GRID_PROMPT, Cells, image=_jpeg(_with_grid(img)))
            if not cells.has_drawing:
                return Scan(page.result(), [], [])
            crop = _jpeg(_crop_to(img, cells), enlarge=True)
            around = pool.submit(ask, ROUND_PROMPT, RoundTheBlock, image=crop)
            listed = pool.submit(ask, LIST_PROMPT, ArrowList, image=crop)
            placed = pool.submit(ask, PLACE_PROMPT, PlacedList, image=crop)
            triangle = pool.submit(ask, TRIANGLE_PROMPT, Triangle, image=crop).result()
            sides = Counter([around.result().ramp_high_end, triangle.vertical_edge_side,
                             "left" if triangle.sharp_corner_side == "right" else "right"])
            seen = sightings(around.result(), listed.result(), placed.result())
            rises_right = sides["right"] >= 2
            arrows = combine(seen, rises_right)
            # Where the looks disagree about an arrow on the block, ask about that arrow alone.
            unclear = [a.label for a in arrows if a.confidence < 0.6 and a.on_block][:4]
            if unclear:
                tips = pool.map(lambda label: ask(TIP_PROMPT, OneTip, text=f"The arrow labelled: {label}", image=crop), unclear)
                for label, tip in zip(unclear, tips):
                    if tip.found:
                        seen.append(Sighting("tip", label, *_place(tip), weight=1.5))
                arrows = combine(seen, rises_right)
            return Scan(page.result(), arrows, seen, crop, rises_right)

    def _check_order(self, arrows: list[SeenArrow], rises_right: bool, crop: bytes) -> None:
        """Straight down and into the ramp are close together, so those two arrows
        get mixed up. Compare them directly, and trust a surprise only if it holds
        when asked the other way round."""
        down = [a for a in arrows if a.direction == "vertical_down"]
        into = [a for a in arrows if a.direction == "perpendicular_in"]
        if len(down) != 1 or len(into) != 1:
            return
        low, high = down[0], into[0]
        expected = high if rises_right else low

        def further_right(first: SeenArrow, second: SeenArrow) -> SeenArrow | None:
            text = f"First arrow: {first.label}\nSecond arrow: {second.label}"
            order = self.asker.ask(ORDER_PROMPT, FurtherRight, text=text, image=crop).further_right
            return {"first": first, "second": second}.get(order)

        if further_right(low, high) not in (expected, None) and further_right(high, low) not in (expected, None):
            low.direction, high.direction = high.direction, low.direction

    # -- naming what was seen (text only)

    def _name(self, pack: Pack, scan: Scan, student_text: str, wait_for: Future | None = None) -> BoardReading:
        request = {"arrow_labels": dict(enumerate(a.label for a in scan.arrows)), "lines": dict(enumerate(scan.page.lines))}
        if student_text:
            request["arrow_directions"] = dict(enumerate(a.direction for a in scan.arrows))
            request["student_message"] = student_text
        named = self.asker.ask(naming_prompt(pack), Named, text=json.dumps(request, ensure_ascii=False))
        if wait_for:
            wait_for.result()
        kinds, directions = pack.observe.objects["kinds"], pack.observe.objects["directions"]

        objects = []
        by_index = {n.index: n for n in named.labels}
        for i, arrow in enumerate(scan.arrows):
            n = by_index.get(i)
            kind = n.kind if n and n.kind in kinds else "other"
            label, direction, confidence = arrow.label, arrow.direction, arrow.confidence
            if student_text and n and n.confirmed_by_student:
                confidence = 1.0
                label = n.student_says_label.strip() or label
                if n.student_says_direction in directions and n.student_says_direction != "unclear":
                    direction = n.student_says_direction
            # Never raise a stray mark as an extra force unless it was clearly seen on the block.
            if kind == "other" and (confidence < 0.6 or not arrow.surely_on_block):
                continue
            sympy = n.sympy if n and trig_order(n.sympy) == trig_order(label) else ""
            objects.append(DrawnObject(kind=kind, direction=direction, label=label, sympy=sympy, confidence=confidence, note=""))

        expressions, used = [], set()
        for e in named.expressions:
            if e.id not in pack.observe.expressions or not 0 <= e.line < len(scan.page.lines):
                continue
            # "mg" or "N" on its own is a label from the drawing, not a statement.
            if not re.search("[=:]", scan.page.lines[e.line]) or e.sympy.strip() in pack.symbols:
                continue
            # The sin/cos order must be the order on the page, or the naming step changed the maths.
            # A student correcting the reading is the exception.
            faithful = bool(student_text) or trig_order(e.sympy) == trig_order(scan.page.lines[e.line])
            used.add(e.line)
            expressions.append(WrittenExpression(id=e.id, latex=e.latex, sympy=e.sympy, confidence=0.9 if faithful else 0.4))
        return BoardReading(
            readable=True, objects=objects, expressions=expressions,
            other_work_latex=[l for i, l in enumerate(scan.page.lines) if i not in used],
            summary=self._summary(pack, objects, scan.page.lines))

    def _summary(self, pack: Pack, objects: list[DrawnObject], lines: list[str]) -> str:
        dirs = pack.observe.objects["directions"]
        arrows = "; ".join(f"{o.label} ({dirs.get(o.direction, o.direction)})" for o in objects) or "none"
        return f"Arrows: {arrows}. Lines of working: {len(lines)}."


def as_data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.standard_b64encode(jpeg).decode()
