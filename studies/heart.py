"""Draw the moving pictures for the README: beating hearts as they would look on ultrasound.

    python studies/heart.py

These are illustrations. No patient data is used: the anatomy is a sketch, and the
grain comes from random scatterers blurred the way an ultrasound beam blurs them.
The left ventricle's volume is drawn to scale, so each heart really has the EF it shows.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import xray
from PIL import Image, ImageDraw, ImageFont

IMAGES = Path(__file__).resolve().parents[1] / "images"
FONT = "C:/Windows/Fonts/bahnschrift.ttf"

FRAMES, FRAME_MS = 30, 33  # one beat a second
DEPTHS, BEAMS, HALF_ANGLE = 620, 300, np.radians(39)
GRAIN = 900  # size of the random texture
TOP = 26

# Left ventricle when full: apex, middle of the mitral valve, half-width.
APEX, VALVE, WIDTH = np.array([0.075, 0.17]), np.array([0.085, 0.625]), 0.122
SHORTENING = 0.13  # how much a ventricle with EF 60 shortens along its length; weaker ones shorten less


def squeeze(phase):
    """0 when the heart is full, 1 when it is most contracted."""
    phase = phase % 1
    if phase < 0.36:
        return 0.5 - 0.5 * np.cos(np.pi * phase / 0.36)
    if phase < 0.62:
        return 0.12 + 0.88 * (0.5 + 0.5 * np.cos(np.pi * (phase - 0.36) / 0.26))
    if phase < 0.82:
        return 0.12
    return 0.12 * (0.5 + 0.5 * np.cos(np.pi * (phase - 0.82) / 0.18))


def ventricle(ef, s):
    """Valve position and half-width. Volume goes as width squared times length, so EF is exact at s = 1."""
    length = 1 - SHORTENING * ef / 60 * s
    volume = 1 - ef / 100 * s
    return APEX + (VALVE - APEX) * length, WIDTH * np.sqrt(volume / length)


def profile(u):
    """Half-width along the ventricle, from apex (0) to valve (1), as a share of the widest part."""
    u = np.clip(u, 0, 1)
    return np.sqrt(1 - (1 - u) ** 2.3) * (1 - 0.2 * u**3)


def outline(ef, s, n=60):
    valve, width = ventricle(ef, s)
    axis = valve - APEX
    side = np.array([-axis[1], axis[0]]) / np.hypot(*axis)
    u = np.linspace(0, 1, n) ** 1.7
    half = (profile(u) * width)[:, None] * side
    middle = APEX + u[:, None] * axis
    return np.concatenate([(middle + half)[::-1], middle - half])


def step(distance, soft):
    """1 inside (negative distance), 0 outside, with a soft edge."""
    return 1 / (1 + np.exp(np.clip(distance / soft, -40, 40)))


def chamber(x, y, apex, base, width):
    """Rough distance to a ventricle-shaped wall, negative inside."""
    axis = base - apex
    length = np.hypot(*axis)
    along = ((x - apex[0]) * axis[0] + (y - apex[1]) * axis[1]) / length
    across = ((x - apex[0]) * -axis[1] + (y - apex[1]) * axis[0]) / length
    u = along / length
    wall = np.abs(across) - profile(u) * width
    cap = np.hypot(across, np.minimum(along, 0)) * (along < 0)
    return np.maximum(np.where(along < 0, cap, wall * 0.9), along - length)


def oval(x, y, cx, cy, rx, ry):
    return (np.hypot((x - cx) / rx, (y - cy) / ry) - 1) * min(rx, ry)


def leaflet(x, y, hinge, tip, bend):
    """Distance to a thin curved valve leaflet."""
    t = np.linspace(0, 1, 14)
    mid = (hinge + tip) / 2 + bend
    curve = ((1 - t) ** 2)[:, None] * hinge + (2 * t * (1 - t))[:, None] * mid + (t**2)[:, None] * tip
    return np.min([np.hypot(x - a, y - b) for a, b in curve], axis=0)


def tissue(x, y, ef, s, opening):
    """How strongly each point reflects sound."""
    valve, width = ventricle(ef, s)
    lift = VALVE - valve
    lv = chamber(x, y, APEX, valve, width)
    rv_apex, rv_base = np.array([-0.075, 0.275]), np.array([-0.185, 0.625]) - lift * 1.15
    rv = chamber(x, y, rv_apex, rv_base, 0.088 * (1 - 0.24 * s))
    la = oval(x, y, 0.10, 0.795 - lift[1] * 0.45, 0.112 + 0.012 * s, 0.128 + 0.016 * s)
    ra = oval(x, y, -0.175, 0.79 - lift[1] * 0.45, 0.105 + 0.012 * s, 0.122 + 0.014 * s)
    wall = 0.050 + 0.020 * s

    muscle = np.maximum.reduce(
        [
            step(lv - wall, 0.006),
            step(rv - 0.026, 0.006),
            0.8 * step(la - 0.018, 0.005),
            0.8 * step(ra - 0.018, 0.005),
        ]
    )
    blood = np.maximum.reduce([step(d, 0.0045) for d in (lv, rv, la, ra)])
    around = 0.030 + 0.10 * step(y - 0.13, 0.03) + 0.05 * step(np.minimum(lv, rv) - 0.09, 0.02)
    out = around * (1 - muscle) + 0.21 * muscle

    # Edges facing the beam shine: the inner lining, and the sac around the heart.
    out += 0.50 * np.exp(-((lv - 0.004) ** 2) / 0.006**2) + 0.30 * np.exp(-((rv - 0.004) ** 2) / 0.006**2)
    sac = np.minimum(lv - wall, rv - 0.026)
    out += 0.85 * np.exp(-((sac - 0.008) ** 2) / 0.007**2) * step(0.27 - y, 0.05) * step(y - 0.60, 0.012)
    out = out * (1 - blood) + 0.0022 * blood

    # Mitral and tricuspid valves: shut while the heart squeezes, open while it fills.
    for base, reach in ((valve, width * 0.80), (rv_base, 0.068)):
        for sign in (-1, 1):
            hinge = base + [sign * reach, 0]
            shut, wide = base + [sign * 0.004, -0.022], hinge + [-sign * 0.022, -0.105]
            d = leaflet(x, y, hinge, shut + (wide - shut) * opening, np.array([0, -0.014 * (1 - opening)]))
            out += 0.95 * np.exp(-(d**2) / 0.0052**2)
            ring = np.hypot(x - hinge[0], y - hinge[1])
            out += 0.7 * np.exp(-(ring**2) / 0.013**2)
    return out


@lru_cache(maxsize=8)
def speckle(seed):
    """The random texture of one heart: two layers of fine grain, coarse patches, and beam-to-beam unevenness."""
    rng = np.random.default_rng(seed)
    noise = [rng.normal(size=(GRAIN, GRAIN)).astype(np.float32) for _ in range(4)]
    patches = sum(cv2.GaussianBlur(n, (0, 0), k) * k for n, k in zip(noise[2:], (14, 45), strict=True))
    return noise[0], noise[1], patches, cv2.GaussianBlur(rng.normal(size=(1, BEAMS)), (0, 0), 9)


def pose(tilt, wide, tall):
    """Turn and stretch a heart. Stretching scales every volume alike, so EF does not change."""
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    return np.array([[c, -s], [s, c]]) @ np.diag([wide, tall])


def scan(ef, frame, seed=3, shape=(0, 1, 1), view="four"):
    """One frame of one heart, as brightness by depth and beam angle."""
    phase = frame / FRAMES
    s = squeeze(phase)
    early = np.exp(-(((phase - 0.60) / 0.075) ** 2))
    late = 0.65 * np.exp(-(((phase - 0.90) / 0.05) ** 2))
    opening = np.clip(early + late + 0.35 * (0.52 < phase < 0.97) * (1 - s), 0, 1)

    r = np.linspace(0.0, 1.03, DEPTHS)[:, None]
    a = np.linspace(-HALF_ANGLE, HALF_ANGLE, BEAMS)[None]
    x, y = r * np.sin(a), r * np.cos(a)
    back = np.linalg.inv(pose(*shape))
    x, y = back[0, 0] * x + back[0, 1] * y, back[1, 0] * x + back[1, 1] * y

    # Grain is attached to the muscle, so it moves with each beat instead of boiling.
    valve, width = ventricle(ef, s)
    if view == "four":
        strength = tissue(x, y, ef, s, opening)
        centre = (APEX + valve) / 2
        near = np.exp(-(((x - centre[0]) / 0.24) ** 2) - ((y - centre[1]) / 0.33) ** 2)
        gx = x + near * (x - centre[0]) * (WIDTH / width - 1) * 0.6
        gy = y + near * (y - APEX[1]) * SHORTENING * ef / 60 * s
    else:
        strength = slice_across(x, y, width / WIDTH)
        near = np.exp(-(((x - RING[0]) / 0.30) ** 2) - ((y - RING[1]) / 0.30) ** 2) * (WIDTH / width - 1) * 0.6
        gx, gy = x + near * (x - RING[0]), y + near * (y - RING[1])
    u, v = ((gx + 0.75) / 1.5 * GRAIN).astype(np.float32), (gy / 1.1 * GRAIN).astype(np.float32)
    one, two, patches, beams = speckle(seed)

    def look(texture):
        return cv2.remap(texture, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    echo = strength * np.exp(1.15 * look(patches))
    # The beam blurs sideways far more than along its path.
    fan = [cv2.GaussianBlur((look(g) * echo).astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=1.25) for g in (one, two)]
    level = np.hypot(*fan)
    flicker = np.random.default_rng(seed + 1000 + frame).rayleigh(0.0016, level.shape)
    level = (level + cv2.GaussianBlur(flicker, (0, 0), 1.0)) * (1 + 1.6 * beams)
    level *= np.interp(r, [0, 0.05, 0.14, 0.75, 1.03], [1.6, 1.3, 1.0, 1.0, 0.7])
    level *= np.cos(a / HALF_ANGLE * 1.15) ** 0.45
    return (np.clip(1 + 20 * np.log10(np.maximum(level, 1e-5) / 0.34) / 44, 0, 1) ** 1.35).astype(np.float32)


RING, HOLE = np.array([0.070, 0.53]), 0.160  # short-axis view: centre and radius of the left ventricle when full


def slice_across(x, y, shrink):
    """The heart cut across the middle: a thick ring of muscle, with the right ventricle wrapped around its side."""
    hole = HOLE * shrink
    outer = np.sqrt(hole**2 + (HOLE + 0.075) ** 2 - HOLE**2)  # muscle keeps its area as it thickens
    dx, dy = x - RING[0], y - RING[1]
    away, angle = np.hypot(dx, dy), np.arctan2(dy, dx)
    lv = away - hole * (1 + 0.025 * np.cos(3 * angle + 0.6))
    for turn in (0.75, 2.45):  # the two muscles that hold the valve strings
        reach = hole * 0.80
        bump = oval(x, y, RING[0] + reach * np.cos(turn), RING[1] + reach * np.sin(turn), 0.040, 0.046)
        lv = np.maximum(lv, -bump)
    rv = np.maximum(oval(x, y, RING[0] - 0.155, RING[1] - 0.075, 0.200 * (0.55 + 0.45 * shrink), 0.205), outer - away)
    wall = away - outer
    muscle = np.maximum(step(wall, 0.006), step(rv - 0.026, 0.006))
    blood = np.maximum(step(lv, 0.0045), step(rv, 0.0045))
    out = (0.030 + 0.09 * step(y - 0.15, 0.03) + 0.05 * step(wall - 0.12, 0.03)) * (1 - muscle) + 0.21 * muscle
    out += 0.50 * np.exp(-((lv - 0.004) ** 2) / 0.006**2) * step(away - outer, 0.004)
    out += 0.30 * np.exp(-((rv - 0.004) ** 2) / 0.006**2)
    edge = np.minimum(wall, rv - 0.026)
    out += 0.80 * np.exp(-((edge - 0.008) ** 2) / 0.008**2) * step(RING[1] + 0.02 - y, 0.05)
    return out * (1 - blood) + 0.0022 * blood


def show(shade, size, scale, top):
    """Lay the beams out as a fan: `scale` pixels for each unit of depth, starting `top` pixels down."""
    w, h = size
    px, py = np.meshgrid((np.arange(w) - w / 2) / scale, (np.arange(h) - top) / scale)
    rr, aa = np.hypot(px, py), np.arctan2(px, py)
    col = ((aa + HALF_ANGLE) / (2 * HALF_ANGLE) * (BEAMS - 1)).astype(np.float32)
    row = (rr / 1.03 * (DEPTHS - 1)).astype(np.float32)
    picture = cv2.remap(shade, col, row, cv2.INTER_CUBIC, borderValue=0)
    edge = np.clip((HALF_ANGLE - np.abs(aa)) * rr * scale, 0, 1) * np.clip((1.02 - rr) * scale, 0, 1)
    return Image.fromarray((np.clip(picture * edge, 0, 1) * 255).astype(np.uint8)).convert("RGB")


BLUE, ORANGE, INK, SOFT = "#58aee8", "#ff7a42", "#ffffff", "#a9b8c0"
NOTE = "Drawn by computer. Not a real patient."
SCALE_UP = 2  # draw at double size, then shrink, for smooth lines


@lru_cache(maxsize=32)
def face(size, bold=False):
    font = ImageFont.truetype(FONT, size * SCALE_UP)
    font.set_variation_by_axes([700 if bold else 400, 100])
    return font


class Sheet:
    """A black picture that takes scans, see-through shapes, lines and words in final pixels."""

    def __init__(self, w, h):
        self.size = (w, h)
        self.image = Image.new("RGB", (w * SCALE_UP, h * SCALE_UP), "#000000")

    def paste(self, picture, x, y):
        big = picture.resize((picture.width * SCALE_UP, picture.height * SCALE_UP), Image.BICUBIC)
        self.image.paste(big, (round(x * SCALE_UP), round(y * SCALE_UP)))

    def fill(self, shape, colour, strength, hole=None):
        mask = Image.new("L", self.image.size, 0)
        pen = ImageDraw.Draw(mask)
        pen.polygon([(a * SCALE_UP, b * SCALE_UP) for a, b in shape], fill=round(255 * strength))
        if hole is not None:
            pen.polygon([(a * SCALE_UP, b * SCALE_UP) for a, b in hole], fill=0)
        self.image.paste(Image.new("RGB", self.image.size, colour) if isinstance(colour, str) else colour, mask=mask)

    def line(self, points, colour, width):
        flat = [(a * SCALE_UP, b * SCALE_UP) for a, b in points]
        ImageDraw.Draw(self.image).line(flat, fill=colour, width=round(width * SCALE_UP), joint="curve")

    def dashes(self, points, colour, width):
        for k in range(0, len(points) - 2, 5):
            self.line(points[k : k + 3], colour, width)

    def dot(self, x, y, radius, colour):
        box = [(x - radius) * SCALE_UP, (y - radius) * SCALE_UP, (x + radius) * SCALE_UP, (y + radius) * SCALE_UP]
        ImageDraw.Draw(self.image).ellipse(box, fill=colour)

    def words(self, x, y, text, size, colour=INK, bold=False, anchor="ls"):
        spot = (x * SCALE_UP, y * SCALE_UP)
        ImageDraw.Draw(self.image).text(spot, text, font=face(size, bold), fill=colour, anchor=anchor)

    def done(self):
        return self.image.resize(self.size, Image.LANCZOS)


def place(points, x, y, w, scale, top, shape=(0, 1, 1)):
    """Heart coordinates to sheet pixels, for a fan pasted at (x, y) and w wide."""
    p = np.asarray(points) @ pose(*shape).T
    return [(x + w / 2 + a * scale, y + top + b * scale) for a, b in p]


def two_scans(frame):
    sheet = Sheet(1280, 600)
    for i, (ef, name, colour) in enumerate(((60, "First scan", BLUE), (52, "Second scan", ORANGE))):
        x = 640 * i
        sheet.paste(show(scan(ef, frame), (640, 545), 494, TOP), x, 20)
        sheet.dashes(place(outline(ef, 0, 90), x, 20, 640, 494, TOP), INK, 2)
        sheet.line(place(outline(ef, squeeze(frame / FRAMES)), x, 20, 640, 494, TOP), colour, 3)
        sheet.words(x + 24, 40, name, 24)
        sheet.words(x + 24, 86, f"EF {ef}", 48, colour, True)
    sheet.words(640, 589, NOTE, 18, SOFT, anchor="ms")
    return sheet.done()


def banner(frame):
    """The heart on the right feeds a tide on the left: chamber volume over time, for both scans."""
    w, h = 1280, 600
    sheet = Sheet(w, h)
    heart_x, heart_w, scale = 610, 760, 570
    sheet.paste(show(scan(52, frame), (heart_w, h), scale, 6), heart_x, 0)

    now = frame / FRAMES
    head, beat, full, empty = 722, 290, 336, 580  # right end of the tide, pixels a beat, and the volume axis
    xs = np.arange(0, head + 1, 2)
    level = {}
    for ef in (60, 52):
        volume = np.array([1 - ef / 100 * squeeze(now - (head - x) / beat) for x in xs])
        level[ef] = full + (1 - volume) * (empty - full) / 0.72
    bottom = [(head, h), (0, h)]
    depth = np.clip((np.arange(h * SCALE_UP) / SCALE_UP - full) / (h - full), 0, 1)[:, None, None]
    water = np.array([22, 100, 155]) * (1 - depth) + np.array([4, 26, 46]) * depth
    water = np.broadcast_to(water.astype(np.uint8), (h * SCALE_UP, w * SCALE_UP, 3))
    sheet.fill([*zip(xs, level[60], strict=True), *bottom], Image.fromarray(water.copy()), 1)
    gap = [*zip(xs, level[52], strict=True), *zip(xs[::-1], level[60][::-1], strict=True)]
    sheet.fill(gap, ORANGE, 0.92)
    sheet.line(list(zip(xs, level[60], strict=True)), BLUE, 3)
    sheet.line(list(zip(xs, level[52], strict=True)), ORANGE, 4)

    s = squeeze(now)
    edge = place(outline(52, s), heart_x, 0, heart_w, scale, 6)
    sheet.fill(edge, "#1b7fc4", 0.42)
    sheet.dashes(place(outline(52, 0, 90), heart_x, 0, heart_w, scale, 6), INK, 2)
    sheet.line(edge, ORANGE, 4)
    sheet.dot(head, level[60][-1], 7, BLUE)
    sheet.dot(head, level[52][-1], 9, ORANGE)

    sheet.words(60, 146, "Ironheart", 124, INK, True)
    sheet.words(58, 200, "Is the drop between two heart scans real,", 29)
    sheet.words(58, 238, "or just noise?", 29)
    sheet.words(58, 296, "EF 60", 30, BLUE, True)
    sheet.words(150, 296, "first scan", 24)
    sheet.words(300, 296, "EF 52", 30, ORANGE, True)
    sheet.words(392, 296, "second scan", 24)
    sheet.words(w - 20, h - 14, NOTE, 17, SOFT, anchor="rs")
    return sheet.done()


# EF, texture, and how the heart is turned and stretched. Weak hearts tend to be larger, so these grow wider.
WALL = (
    (70, 3, (0, 0.94, 0.98)), (65, 5, (3, 1.0, 0.95)), (60, 8, (-3, 0.97, 1.0)), (55, 11, (1, 1.00, 0.97)),
    (45, 5, (-2, 1.04, 1.0)), (35, 8, (2, 1.09, 1.01)), (25, 11, (-1, 1.14, 1.02)), (15, 3, (1, 1.18, 1.03)),
)  # fmt: skip


def wall(frame):
    sheet = Sheet(1280, 640)
    s = squeeze(frame / FRAMES)
    for i, (ef, seed, shape) in enumerate(WALL):
        x, y = 320 * (i % 4), 8 + 302 * (i // 4)
        sheet.paste(show(scan(ef, frame, seed, shape), (320, 300), 268, 14), x, y)
        full = place(outline(ef, 0, 90), x, y, 320, 268, 14, shape)
        now = place(outline(ef, s), x, y, 320, 268, 14, shape)
        sheet.fill(full, "#2f9bea", 0.62, hole=now)
        sheet.line(now, INK, 2)
        sheet.words(x + 14, y + 36, f"EF {ef}", 32, INK, True)
    sheet.words(640, 630, NOTE, 18, SOFT, anchor="ms")
    return sheet.done()


def views(frame, chest):
    sheet = Sheet(1280, 560)
    s = squeeze(frame / FRAMES)
    x0, y0, side = 0, 92, 420
    sheet.paste(
        Image.fromarray((chest * 255).astype(np.uint8)).convert("RGB").resize((side, 430), Image.LANCZOS), x0, y0
    )
    k = side / chest.shape[1]
    edge = [(x0 + a * k, y0 + b * 430 / chest.shape[0]) for a, b in xray.heart_edge()]
    sheet.dashes([*edge, *edge[:2]], BLUE, 3)

    for x, view in ((430, "four"), (860, "across")):
        sheet.paste(show(scan(60, frame, view=view), (420, 430), 372, 22), x, y0)
    sheet.line(place(outline(60, s), 430, y0, 420, 372, 22), BLUE, 3)
    hole = HOLE * ventricle(60, s)[1] / WIDTH
    turn = np.linspace(0, 2 * np.pi, 90)
    ring = np.stack([RING[0] + hole * np.cos(turn), RING[1] + hole * np.sin(turn)], 1)
    sheet.line(place(ring, 860, y0, 420, 372, 22), BLUE, 3)

    for x, title, line in (
        (4, "Chest X-ray", "The heart's size, but no movement"),
        (444, "Ultrasound, four chambers", "Used to measure EF"),
        (874, "Ultrasound, cut across", "The pumping chamber squeezing"),
    ):
        sheet.words(x + 8, 36, title, 28, INK, True)
        sheet.words(x + 8, 68, line, 21, SOFT)
    sheet.words(640, 549, NOTE, 18, SOFT, anchor="ms")
    return sheet.done()


def draw(job):
    name, frame, chest = job
    return (
        {"banner": banner, "two-scans": two_scans, "wall": wall}[name](frame) if chest is None else views(frame, chest)
    )


def save(job):
    name, frames = job
    size = {"quality": 62, "method": 4}
    frames[0].save(IMAGES / f"{name}.webp", save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0, **size)
    frames[round(0.36 * FRAMES)].save(IMAGES / f"{name}-still.webp", quality=85)


def main():
    chest = xray.chest()
    names = ("banner", "wall", "views", "two-scans")
    jobs = [(name, f, chest if name == "views" else None) for name in names for f in range(FRAMES)]
    with ProcessPoolExecutor(6, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        frames = list(pool.map(draw, jobs, chunksize=5))
        list(pool.map(save, [(name, frames[i * FRAMES : (i + 1) * FRAMES]) for i, name in enumerate(names)]))


if __name__ == "__main__":
    main()
