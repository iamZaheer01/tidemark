"""Draw two beating hearts as they would look on ultrasound, one with EF 60 and one with EF 52.

    python studies/heart.py

This is an illustration. No patient data is used: the anatomy is a sketch of the
four-chamber view, and the grain comes from random scatterers blurred the way an
ultrasound beam blurs them. The left ventricle's volume is drawn to scale.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMAGES = Path(__file__).resolve().parents[1] / "images"
FONT = "C:/Windows/Fonts/bahnschrift.ttf"

FRAMES, FRAME_MS = 30, 33  # one beat a second
DEPTHS, BEAMS, HALF_ANGLE = 620, 300, np.radians(39)
SCREEN = (640, 545)  # one fan, in pixels
SCALE = 494  # pixels per unit of depth
TOP = 26

# Left ventricle when full: apex, middle of the mitral valve, half-width.
APEX, VALVE, WIDTH = np.array([0.075, 0.17]), np.array([0.085, 0.625]), 0.122
SHORTENING = 0.13  # how much the ventricle shortens along its length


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
    length = 1 - SHORTENING * s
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


def scan(job):
    """One frame of one heart as a grey fan on black."""
    ef, frame, seed = job
    phase = frame / FRAMES
    s = squeeze(phase)
    fill = 1 - squeeze(phase)
    early = np.exp(-(((phase - 0.60) / 0.075) ** 2))
    late = 0.65 * np.exp(-(((phase - 0.90) / 0.05) ** 2))
    opening = np.clip(early + late + 0.35 * (0.52 < phase < 0.97) * fill, 0, 1)

    r = np.linspace(0.0, 1.03, DEPTHS)[:, None]
    a = np.linspace(-HALF_ANGLE, HALF_ANGLE, BEAMS)[None]
    x, y = r * np.sin(a), r * np.cos(a)

    # Grain is attached to the muscle, so it moves with each beat instead of boiling.
    rng = np.random.default_rng(seed)
    size = 900
    grain = [rng.normal(size=(size, size)).astype(np.float32) for _ in range(2)]
    valve, width = ventricle(ef, s)
    centre = (APEX + valve) / 2
    near = np.exp(-(((x - centre[0]) / 0.24) ** 2) - ((y - centre[1]) / 0.33) ** 2)
    gx = x + near * (x - centre[0]) * (WIDTH / width - 1) * 0.6
    gy = y + near * (y - APEX[1]) * SHORTENING * s
    u, v = ((gx + 0.75) / 1.5 * size).astype(np.float32), (gy / 1.1 * size).astype(np.float32)
    # Real tissue is uneven: patches of brighter and darker muscle, also moving with it.
    patches = [cv2.GaussianBlur(rng.normal(size=(size, size)).astype(np.float32), (0, 0), k) * k for k in (14, 45)]
    uneven = sum(cv2.remap(p, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) for p in patches)
    echo = tissue(x, y, ef, s, opening) * np.exp(1.15 * uneven)
    fan = [cv2.remap(g, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * echo for g in grain]
    # The beam blurs sideways far more than along its path.
    fan = [cv2.GaussianBlur(f.astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=1.25) for f in fan]
    level = np.hypot(*fan)

    flicker = np.random.default_rng(seed + 1000 + frame).rayleigh(0.0016, level.shape)
    beams = cv2.GaussianBlur(rng.normal(size=(1, BEAMS)), (0, 0), 9)
    level = (level + cv2.GaussianBlur(flicker, (0, 0), 1.0)) * (1 + 1.6 * beams)
    level *= np.interp(r, [0, 0.05, 0.14, 0.75, 1.03], [1.6, 1.3, 1.0, 1.0, 0.7])
    level *= np.cos(a / HALF_ANGLE * 1.15) ** 0.45
    shade = np.clip(1 + 20 * np.log10(np.maximum(level, 1e-5) / 0.34) / 44, 0, 1) ** 1.35

    w, h = SCREEN
    px, py = np.meshgrid((np.arange(w) - w / 2) / SCALE, (np.arange(h) - TOP) / SCALE)
    rr, aa = np.hypot(px, py), np.arctan2(px, py)
    picture = cv2.remap(
        shade.astype(np.float32),
        ((aa + HALF_ANGLE) / (2 * HALF_ANGLE) * (BEAMS - 1)).astype(np.float32),
        (rr / 1.03 * (DEPTHS - 1)).astype(np.float32),
        cv2.INTER_CUBIC,
        borderValue=0,
    )
    edge = np.clip((HALF_ANGLE - np.abs(aa)) * rr * SCALE, 0, 1) * np.clip((1.02 - rr) * SCALE, 0, 1)
    return (np.clip(picture * edge, 0, 1) * 255).astype(np.uint8)


def face(size, bold=False):
    font = ImageFont.truetype(FONT, size)
    font.set_variation_by_axes([700 if bold else 400, 100])
    return font


def compose(frame, fans):
    w, h = 1280, 600
    picture = Image.new("RGB", (w * 2, h * 2), "#000000")  # drawn at double size for smooth lines
    draw = ImageDraw.Draw(picture)
    blue, orange, ink, soft = "#58aee8", "#ff7a42", "#ffffff", "#a9b8c0"
    for i, (ef, name, colour) in enumerate(((60, "First scan", blue), (52, "Second scan", orange))):
        fan = Image.fromarray(fans[i]).resize((SCREEN[0] * 2, SCREEN[1] * 2), Image.LANCZOS)
        x0 = i * w
        picture.paste(Image.merge("RGB", (fan, fan, fan)), (x0, 40))

        def place(points, x0=x0):
            return [(x0 + 2 * (SCREEN[0] / 2 + a * SCALE), 40 + 2 * (TOP + b * SCALE)) for a, b in points]

        full = place(outline(ef, 0, 90))
        for k in range(0, len(full) - 2, 5):
            draw.line(full[k : k + 3], fill=ink, width=4)
        draw.line(place(outline(ef, squeeze(frame / FRAMES))), fill=colour, width=6, joint="curve")
        draw.text((x0 + 48, 44), name, font=face(46), fill=ink)
        draw.text((x0 + 48, 96), f"EF {ef}", font=face(92, True), fill=colour)
    draw.text((w, 2 * h - 22), "Drawn by computer. Not a real patient.", font=face(34), fill=soft, anchor="ms")
    return picture.resize((w, h), Image.LANCZOS)


def main():
    jobs = [(ef, f, seed) for f in range(FRAMES) for ef, seed in ((60, 3), (52, 3))]
    with ProcessPoolExecutor(4) as pool:
        fans = list(pool.map(scan, jobs, chunksize=4))
    frames = [compose(f, fans[2 * f : 2 * f + 2]) for f in range(FRAMES)]
    frames[0].save(
        IMAGES / "two-scans.webp",
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_MS,
        loop=0,
        quality=62,
        method=4,
    )
    frames[round(0.36 * FRAMES)].save(IMAGES / "two-scans-still.webp", quality=85)
    return frames


if __name__ == "__main__":
    main()
