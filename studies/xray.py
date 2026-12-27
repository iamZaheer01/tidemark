"""Draw a chest X-ray by adding up what the beam passes through.

An illustration, not a patient. Every part of the chest is given a thickness in
centimetres of water, the thicknesses are summed along the beam, and the total is
shown the way a radiograph is: more in the way means whiter. The picture faces the
viewer, so the patient's left side is on the right.
"""

import cv2
import numpy as np

WIDE, TALL, DOTS = 34.0, 36.0, 26  # centimetres, centimetres, pixels per centimetre


def smooth(points, rounds=4):
    """Round off the corners of a closed shape."""
    p = np.array(points, float)
    for _ in range(rounds):
        after = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * after, 0.25 * p + 0.75 * after], 1).reshape(-1, 2)
    return p


RIGHT_LUNG = [
    *((-3.2, 6.2), (-5.6, 5.6), (-8.6, 8.2), (-11.0, 12.5), (-12.6, 18), (-13.3, 24), (-13.7, 29.6)),
    *((-13.2, 29.8), (-11.0, 26.6), (-7.6, 25.0), (-4.2, 25.8), (-1.6, 28.0), (-1.4, 22), (-1.6, 14)),
]
LEFT_LUNG = [
    *((3.2, 6.2), (5.6, 5.6), (8.6, 8.2), (11.0, 12.5), (12.6, 18), (13.3, 24), (13.8, 30.2)),
    *((13.3, 30.4), (11.2, 27.6), (8.0, 26.2), (4.4, 26.8), (1.4, 28.6), (1.2, 22), (1.4, 14)),
]
HEART = [(-1.2, 13.5), (-2.4, 16.5), (-3.7, 19.5), (-4.1, 22.8), (-3.2, 26.0), (0.5, 27.6), (5.0, 28.0), (8.2, 27.4),
         (9.2, 25.4), (8.0, 21.8), (5.8, 18.4), (4.0, 15.8), (3.0, 13.6)]  # fmt: skip
VESSELS = [(-2.1, 7.0), (-2.6, 11), (-2.3, 15), (2.5, 16), (3.4, 13.4), (3.5, 11.4), (2.5, 9.8), (2.0, 7.0)]


def pixels(points):
    p = np.asarray(points, float)
    return np.stack([(p[..., 0] + WIDE / 2) * DOTS, p[..., 1] * DOTS], -1)


def blur(a, cm):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), cm * DOTS)


def solid(points, thickest, rim):
    """A rounded solid: thin at its edge, full thickness once `rim` centimetres inside."""
    shape = (int(TALL * DOTS), int(WIDE * DOTS))
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(pixels(smooth(points)) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    depth = np.clip(cv2.distanceTransform(mask, cv2.DIST_L2, 5) / DOTS / rim, 0, 1)
    return thickest * np.sqrt(1 - (1 - depth) ** 2)


def tube(path, radius, hollow=0.0):
    """Thickness of a round tube along a 3-D path; it adds up where the tube runs along the beam."""
    path = np.asarray(path, float)
    out = np.zeros((int(TALL * DOTS), int(WIDE * DOTS)), np.float32)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    middle = pixels((path[1:, :2] + path[:-1, :2]) / 2)
    ok = (middle > 1).all(1) & (middle[:, 0] < out.shape[1] - 2) & (middle[:, 1] < out.shape[0] - 2)
    col, row = middle[ok].astype(int).T
    np.add.at(out, (row, col), steps[ok])
    n = int(np.ceil(radius * DOTS)) + 1
    d = np.hypot(*np.mgrid[-n : n + 1, -n : n + 1]) / DOTS
    disc = np.sqrt(np.clip(radius**2 - d**2, 0, None))
    if hollow:
        disc = disc - 0.75 * np.sqrt(np.clip((hollow * radius) ** 2 - d**2, 0, None))
    # A straight tube lying across the beam should come out one diameter thick at its centre.
    centre = np.sqrt(np.clip(radius**2 - (np.arange(-n, n + 1) / DOTS) ** 2, 0, None)).sum() / DOTS
    return cv2.filter2D(out, -1, (disc * 2 * radius / centre).astype(np.float32))


def rib(side, i):
    wide = [5.6, 8.2, 10.1, 11.4, 12.3, 12.9, 13.3, 13.6, 13.7, 13.5][i]
    t = np.linspace(0.13, 2.62 - 0.05 * max(i - 5, 0), 900)
    x = side * (wide * np.sin(t) ** 0.85 + 0.3)
    y = 5.0 + 2.32 * i + (3.6 + 0.55 * i) * (1 - np.cos(t)) / 2 + 0.9 * np.sin(t) - 0.5
    return np.stack([x, y, 8.5 * np.cos(t)], 1)


def branches(rng, start, angle, radius, out):
    """Lung vessels: they fork, thin out and fade towards the edge."""
    if radius < 0.045:
        return
    length = rng.uniform(1.5, 2.6) * (radius / 0.4) ** 0.25
    bend = rng.normal(0, 0.25)
    turn = angle + bend * np.linspace(0, 1, 60)
    path = start + np.cumsum(np.stack([np.cos(turn), np.sin(turn)], 1), 0) * length / 60
    out.append((np.column_stack([path, np.zeros(60)]), radius))
    for spread in (rng.uniform(0.2, 0.5), -rng.uniform(0.2, 0.6)):
        branches(rng, path[-1], turn[-1] + spread, radius * rng.uniform(0.66, 0.82), out)


def chest(seed=4):
    """The X-ray as numbers from 0 (black) to 1 (white)."""
    rng = np.random.default_rng(seed)
    h, w = int(TALL * DOTS), int(WIDE * DOTS)
    y, x = np.mgrid[0:h, 0:w] / DOTS
    x = x - WIDE / 2

    # Soft tissue: neck, shoulders and trunk.
    half = np.interp(y, [0, 2.0, 4.0, 6.5, 10, 16, 24, 36], [5.4, 6.2, 11.5, 17.2, 18.6, 16.9, 16.0, 16.2])
    body = np.interp(y, [0, 3, 7, 14, 36], [11, 12, 15, 19, 21]) * np.sqrt(np.clip(1 - (x / half) ** 2, 0, 1)) ** 0.8

    heart = np.maximum(blur(solid(HEART, 10.5, 4.2), 0.10), blur(solid(VESSELS, 6.5, 2.0), 0.12))
    lungs = np.maximum(solid(RIGHT_LUNG, 14.5, 4.6), solid(LEFT_LUNG, 14.5, 4.6))
    air = 0.74 * np.clip(blur(lungs, 0.05) - 1.15 * heart, 0, None)

    vessels = []
    for side, base in ((-1, 0.0), (1, 0.0)):
        for angle in np.linspace(-1.25, 1.35, 7):
            towards = angle if side > 0 else np.pi - angle
            hilum = np.array([side * 3.0, 15.6 + base + 1.3 * np.sin(angle)])
            branches(rng, hilum, towards + rng.normal(0, 0.08), rng.uniform(0.28, 0.40), vessels)
    tree = sum(tube(p, r) for p, r in vessels) * (lungs > 0) * np.clip(lungs / 9, 0, 1)

    bones = sum(tube(rib(side, i), 0.62 - 0.012 * i, 0.80) for side in (-1, 1) for i in range(10))
    t = np.linspace(0, 1, 500)
    for side in (-1, 1):
        collar = np.stack([side * (1.9 + 12.2 * t), 7.4 - 3.1 * t + 0.75 * np.sin(2 * np.pi * t), 3 * t], 1)
        bones = bones + 1.25 * tube(collar, 0.62, 0.72)
        blade = np.stack([side * (10.4 + 3.4 * np.sin(2.2 * t)), 6.2 + 12.0 * t, 0 * t], 1)
        bones = bones + 0.45 * tube(blade, 0.34)

    spine = np.zeros((h, w))
    for k in range(17):
        top = 0.6 + 2.12 * k
        wide = 1.45 + 0.035 * k
        inside = np.minimum(wide + 0.22 * np.abs((y - top - 0.9) / 0.9) ** 2 - np.abs(x), 0.92 - np.abs(y - top - 0.9))
        spine += 2.6 * np.clip(inside / 0.22, 0, 1) + 1.0 * np.exp(-(((inside - 0.07) / 0.09) ** 2))
        for side in (-1, 1):
            ring = np.hypot((x - side * wide * 0.62) / 0.34, (y - top - 0.7) / 0.46)
            spine += 1.1 * np.exp(-(((ring - 1) / 0.32) ** 2))
        spine += 1.2 * np.exp(-((x / 0.24) ** 2) - ((y - top - 1.5) / 0.55) ** 2)
    windpipe = 2.6 * np.sqrt(np.clip(1 - ((x - 0.15) / 0.85) ** 2, 0, 1)) * (y < 13.6)
    stomach = solid([(4.2, 28.6), (7.6, 28.0), (9.6, 29.4), (8.4, 31.6), (5.2, 31.4)], 2.4, 1.5)

    total = body - air + 2.0 * tree + 1.35 * bones + 0.34 * blur(spine, 0.06) - blur(windpipe, 0.1) - blur(stomach, 0.2)
    total = blur(total, 0.035)
    total += 0.55 * (total - blur(total, 1.0)) + 0.35 * (total - blur(total, 3.0))
    seen = np.clip((total - 3.0) / (23.5 - 3.0), 0, 1) ** 1.35
    seen = seen + blur(rng.normal(size=(h, w)), 0.045) * 0.055 * (0.4 + seen)
    return np.clip(seen, 0, 1).astype(np.float32)


def heart_edge():
    """The outline of the heart's shadow, in pixels."""
    return pixels(smooth(HEART))
