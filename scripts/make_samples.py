"""Draw a few sample 'student working' pages for trying the chat.

These are clean drawings, not real handwriting; real phone photos of paper
are the proper test. Run: python scripts/make_samples.py
"""

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "samples"
THETA = math.radians(30)


def font(size):
    for name in ("DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def arrow(d, start, angle, length, label, f):
    x0, y0 = start
    x1, y1 = x0 + length * math.cos(angle), y0 - length * math.sin(angle)
    d.line([(x0, y0), (x1, y1)], fill="black", width=4)
    for side in (+1, -1):
        a = angle + math.pi + side * 0.4
        d.line([(x1, y1), (x1 + 22 * math.cos(a), y1 - 22 * math.sin(a))], fill="black", width=4)
    d.text((x1 + 10, y1 - 30), label, fill="black", font=f)


def page(name, forces, lines):
    img = Image.new("RGB", (1400, 1000), "white")
    d = ImageDraw.Draw(img)
    f, small = font(34), font(30)
    base_l, base_r = (100, 700), (800, 700)
    top = (800, 700 - 700 * math.tan(THETA))
    d.polygon([base_l, base_r, top], outline="black", width=4)
    d.arc([40, 640, 160, 760], start=-30, end=0, fill="black", width=3)
    d.text((170, 655), "θ", fill="black", font=f)
    # Block on the slope.
    cx, cy = 480, 700 - 380 * math.tan(THETA) - 55
    s = 55
    pts = [(-s, -s), (s, -s), (s, s), (-s, s)]
    rot = [(cx + x * math.cos(THETA) + y * math.sin(THETA), cy - x * math.sin(THETA) + y * math.cos(THETA)) for x, y in pts]
    d.polygon(rot, outline="black", width=4)
    dirs = {
        "down": -math.pi / 2,
        "perp_out": math.pi / 2 + THETA,
        "up_slope": THETA,
        "down_slope": math.pi + THETA,
    }
    for label, direction in forces:
        arrow(d, (cx, cy), dirs[direction], 170, label, f)
    y = 120
    for line in lines:
        d.text((880, y), line, fill="black", font=small)
        y += 52
    OUT.mkdir(exist_ok=True)
    img.save(OUT / f"{name}.png")


page("missing_friction", [("mg", "down"), ("N", "perp_out")], ["Forces: mg, N"])
page("friction_wrong_way", [("mg", "down"), ("N", "perp_out"), ("f", "down_slope")], ["Forces: mg, N, f"])
page(
    "normal_equals_mg",
    [("mg", "down"), ("N", "perp_out"), ("f", "up_slope")],
    ["Along slope: mg sinθ", "Perp: mg cosθ", "N = mg", "f = μN = μmg"],
)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
