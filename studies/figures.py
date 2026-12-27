"""Draw the README pictures, in light and dark. Every number is simulated on the spot.

    python studies/figures.py

Lettering is Bahnschrift, a DIN face like the one on harbour gauge boards. It ships
with Windows and is drawn as shapes, so the pictures look the same everywhere, but
redrawing them needs that font file.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import simulation as sim  # noqa: E402

from tidemark import CANT_TELL, DROP, NO_DROP  # noqa: E402
from tidemark.simulate import simulate_pairs  # noqa: E402

FONT = Path("C:/Windows/Fonts/bahnschrift.ttf")
IMAGES = HERE.parent / "images"

DAY = {
    "name": "light", "ink": "#10212b", "soft": "#546772", "grid": "#dde5e9",
    "drop": "#d9480f", "no drop": "#1f78b8", "can't tell": "#a9b6bd",
    "wall": "#e4ecef", "wet": "#bccdd4", "water": "#2279ab", "deep": "#124a6e", "board": "#ffffff", "mark": "#10212b",
}  # fmt: skip
NIGHT = {
    "name": "dark", "ink": "#e9f1f4", "soft": "#9db0ba", "grid": "#26323a",
    "drop": "#e8622c", "no drop": "#3d94d1", "can't tell": "#5f6f79",
    "wall": "#1d2d37", "wet": "#121e26", "water": "#1c6a99", "deep": "#0a3049", "board": "#dbe5e9", "mark": "#14222b",
}  # fmt: skip


class Lettering:
    def __init__(self):
        if not FONT.exists():
            raise SystemExit(f"{FONT} not found. It is part of Windows 10 and later.")
        self.font = TTFont(FONT)
        self.cmap, self.unit, self.sets = self.font.getBestCmap(), self.font["head"].unitsPerEm, {}

    def width(self, words, size, weight=400):
        glyphs = self.sets.setdefault(weight, self.font.getGlyphSet(location={"wght": weight, "wdth": 100}))
        return sum(glyphs[self.cmap[ord(ch)]].width for ch in words) * size / self.unit

    def __call__(self, x, y, words, size, fill, weight=400, anchor="start", track=0.0):
        glyphs = self.sets.setdefault(weight, self.font.getGlyphSet(location={"wght": weight, "wdth": 100}))
        scale, pen_x, shapes = size / self.unit, 0.0, []
        for ch in words:
            glyph = glyphs[self.cmap[ord(ch)]]
            pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.0f}")
            glyph.draw(pen)
            if pen.getCommands():
                shapes.append(f'<path transform="translate({pen_x:.0f})" d="{pen.getCommands()}"/>')
            pen_x += glyph.width + track * self.unit
        shift = {"start": 0, "middle": 0.5, "end": 1}[anchor] * pen_x * scale
        return f'<g fill="{fill}" transform="translate({x - shift:.1f} {y:.1f}) scale({scale:.5f} {-scale:.5f})">{"".join(shapes)}</g>'


def save(name, theme, width, height, title, body):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">'
        f"<title>{title}</title>{''.join(body)}</svg>\n"
    )
    (IMAGES / f"{name}-{theme['name']}.svg").write_text(svg, encoding="utf8", newline="\n")


def line(points):
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)


# --- banner --------------------------------------------------------------------


def banner(t, text, h=430, name="banner"):
    w = 1280
    y = lambda ef: 190 + (60 - ef) * 12  # noqa: E731
    first, second = y(60), y(52)
    rng = np.random.default_rng(4)
    xs = np.arange(0, w + 4, 3)

    # The mark left by the water: level on average, uneven at the edges.
    def ragged(reach, size):
        bumps = rng.gamma(1.5, size, xs.size + reach - 1)
        return np.convolve(bumps, np.hanning(reach + 2)[1:-1], "valid") / (reach / 2)

    top, low = first - 0.6 - ragged(5, 0.9), first + 0.6 + ragged(7, 2.4)
    mark = line([*zip(xs, top, strict=True), *zip(xs[::-1], low[::-1], strict=True)]) + "Z"
    wave = [
        (x, second + 4 * np.sin(2 * np.pi * x / 320) + 1.5 * np.sin(2 * np.pi * x / 160)) for x in range(-640, w + 9, 8)
    ]
    crest = line(wave)

    gx, gw = 912, 104  # the gauge board
    board = [f'<rect x="{gx}" y="0" width="{gw}" height="{h}" fill="{t["board"]}"/>']
    for ef in range(38, 77):
        if ef % 2 == 0:
            side = gx if (ef // 10) % 2 == 0 else gx + gw - 26
            board.append(f'<rect x="{side}" y="{y(ef) - 12:.0f}" width="26" height="12" fill="{t["mark"]}"/>')
    for ef in (70, 60, 50):
        x = gx + (gw - 26) / 2 + (0 if ((ef - 1) // 10) % 2 else 26)
        board.append(text(x, y(ef) + 46, str(ef), 50, t["mark"], 600, "middle"))

    style = (
        "@keyframes fall{0%,12%{transform:translateY(-96px)}100%{transform:none}}"
        "@keyframes drift{from{transform:translateX(640px)}to{transform:none}}"
        ".fall{animation:fall 4s cubic-bezier(.45,.05,.25,1) both}"
        ".drift{animation:drift 7s cubic-bezier(.2,.5,.3,1) both}"
        "@media(prefers-reduced-motion:reduce){.fall,.drift{animation:none}}"
    )
    body = [
        f"<style>{style}</style>",
        f'<defs><linearGradient id="w" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{t["water"]}"/>'
        f'<stop offset="1" stop-color="{t["deep"]}"/></linearGradient>'
        f'<clipPath id="c"><rect width="{w}" height="{h}" rx="14"/></clipPath></defs><g clip-path="url(#c)">',
        f'<rect width="{w}" height="{h}" fill="{t["wall"]}"/>',
        f'<rect y="{first}" width="{w}" height="{h}" fill="{t["wet"]}"/>',
        *board,
        f'<path d="{mark}" fill="{t["drop"]}"/>',
        text(56, 146, "Tidemark", 132, t["ink"], 700, track=-0.012),
        text(60, 250, "Is the drop between two heart scans real, or just noise?", 32, t["ink"], 400),
        text(1040, first - 20, "60", 50, t["ink"], 700),
        text(1106, first - 20, "first scan", 25, t["ink"], 400),
        text(1040, second - 20, "52", 50, t["ink"], 700),
        text(1106, second - 20, "second scan", 25, t["ink"], 400),
        f'<g class="fall"><g class="drift"><path d="{crest}V{h + 100}H-640Z" fill="url(#w)" opacity=".93"/>'
        f'<path d="{crest}" fill="none" stroke="#fff" stroke-opacity=".55" stroke-width="2"/></g></g></g>',
    ]
    save(name, t, w, h, "Tidemark. Is the drop between two heart scans real, or just noise?", body)


# --- 100 patients --------------------------------------------------------------


def answers(t):
    """Share of each answer, for stable patients and for big falls, under both methods."""
    d = simulate_pairs(sim.N_TEST, sim.BASE, seed=1_000_000 + t)
    out = []
    for who in (~d["is_drop"], d["real_change"] <= -10):
        for call in (sim.ten_point_rule(d), sim.tidemark(sim.fit(sim.BASE, t), d)):
            out.append([np.mean(call[who] == a) for a in (DROP, CANT_TELL, NO_DROP)])
    return out


def whole(shares):
    """Round shares to whole patients that still add up to 100."""
    exact = 100 * np.asarray(shares)
    counts = np.floor(exact).astype(int)
    for i in np.argsort(counts - exact)[: 100 - counts.sum()]:
        counts[i] += 1
    return counts


def patients(t, text, shares):
    w, h = 880, 436
    body = [
        text(0, 26, "A reported fall of 10 points decides", 19, t["ink"], 600),
        text(460, 26, "Tidemark decides", 19, t["ink"], 600),
    ]
    rows = (
        ("100 simulated patients whose hearts stayed stable", 0),
        ("100 simulated patients whose EF fell by 10 points or more", 2),
    )
    for r, (title, wrong) in enumerate(rows):
        y0 = 72 + r * 212
        body.append(text(0, y0, title, 16, t["soft"]))
        for c in range(2):
            x0, counts = 460 * c, whole(shares[2 * r + c])
            kinds = np.repeat([DROP, CANT_TELL, NO_DROP], counts)
            for i, kind in enumerate(kinds):
                x, y = x0 + 8 + (i // 5) * 20.5, y0 + 24 + (i % 5) * 20.5
                body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7.6" fill="{t[kind]}"/>')
            x = x0
            for i, kind in enumerate((DROP, CANT_TELL, NO_DROP)):
                if counts[i]:
                    label = f"{kind}, wrong" if i == wrong else kind
                    body.append(f'<circle cx="{x + 6}" cy="{y0 + 139}" r="6" fill="{t[kind]}"/>')
                    body.append(text(x + 18, y0 + 145, str(counts[i]), 17, t["ink"], 700))
                    after = x + 24 + text.width(str(counts[i]), 17, 700)
                    body.append(text(after, y0 + 145, label, 16, t["ink"]))
                    x = after + text.width(label, 16) + 26
    save("patients", t, w, h, "Answers for 100 stable patients and 100 patients with a big fall", body)


# --- how it decides ------------------------------------------------------------


def hills(t, text, data):
    w, h, base = 880, 412, 310
    x = lambda v: 20 + (v + 30) / 45 * 840  # noqa: E731
    grid, stable, fell, low, high, peak = data
    y = lambda p: base - p / peak * 226  # noqa: E731
    body = []
    for lo, hi, kind in ((-30, low, DROP), (low, high, CANT_TELL), (high, 15, NO_DROP)):
        body.append(
            f'<rect x="{x(lo) + 1:.1f}" y="{base + 6}" width="{x(hi) - x(lo) - 2:.1f}" height="34" rx="3" fill="{t[kind]}"/>'
        )
        ink = "#ffffff" if kind != CANT_TELL else t["ink"]
        body.append(text((x(lo) + x(hi)) / 2, base + 29, kind.capitalize(), 17, ink, 600, "middle"))
    for density, kind in ((stable, NO_DROP), (fell, DROP)):
        shape = line([(x(v), y(p)) for v, p in zip(grid, density, strict=True)])
        body.append(f'<path d="{shape}V{base}H{x(grid[0]):.1f}Z" fill="{t[kind]}" opacity=".18"/>')
        body.append(f'<path d="{shape}" fill="none" stroke="{t[kind]}" stroke-width="2.5"/>')
    for cut in (low, high):
        body.append(
            f'<path d="M{x(cut):.1f} 12V{base + 40}" stroke="{t["ink"]}" stroke-width="1.5" stroke-dasharray="5 4"/>'
        )
    body += [
        text(x(low) - 12, 26, "At most 5% of stable", 16, t["ink"], anchor="end"),
        text(x(low) - 12, 46, "patients land below this", 16, t["ink"], anchor="end"),
        text(x(high) + 12, 26, "At most 10% of big falls", 16, t["ink"]),
        text(x(high) + 12, 46, "land above this", 16, t["ink"]),
        text(x(-19.5), 206, "Big falls", 18, t["ink"], 600, "end"),
        text(x(7.6), 206, "Stable hearts", 18, t["ink"], 600),
    ]
    for v in (-30, -20, -10, 0, 10):
        body.append(text(x(v), base + 64, f"{v:+d}".replace("+0", "0"), 15, t["soft"], anchor="middle"))
    body.append(
        text(
            w / 2,
            base + 92,
            "Change in EF reported by the AI, in points (simulated patients)",
            16,
            t["soft"],
            anchor="middle",
        )
    )
    save("cutoffs", t, w, h, "Two cut-offs turn the reported change into drop, can't tell or no drop", body)


def hill_data():
    """Reported change for stable and big-fall patients on one scanner, with the two cut-offs."""
    d = simulate_pairs(1_000_000, replace(sim.BASE, new_scanner_rate=0), seed=11)
    x, y = d["ef_pred_change"].to_numpy(), d["ef_true_change"].to_numpy()
    det = sim.ChangeDetector().fit(x, y)
    edges = np.linspace(-30, 15, 91)
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    curves = [
        np.convolve(np.histogram(x[who], edges, density=True)[0], kernel / kernel.sum(), "same")
        for who in (np.abs(y) < det.stable_within, y <= -det.concern)
    ]
    return ((edges[1:] + edges[:-1]) / 2, *curves, *det.cutoffs_["all"], max(c.max() for c in curves))


# --- size of fall --------------------------------------------------------------


def detection(t, text, curves):
    w, h = 880, 388
    body = []
    for c, (title, data) in enumerate(
        zip(("Same scanner both times", "New scanner the second time"), curves, strict=True)
    ):
        x0 = 44 + c * 432
        x = lambda v, x0=x0: x0 + v / 25 * 372  # noqa: E731
        y = lambda p: 314 - p * 236  # noqa: E731
        body.append(text(x0, 24, title, 19, t["ink"], 600))
        body.append(text(x0, 50, "Chance of the answer “drop”", 16, t["soft"]))
        for p in (0, 0.25, 0.5, 0.75, 1):
            body.append(f'<path d="M{x0} {y(p):.0f}h372" stroke="{t["grid"]}" stroke-width="1"/>')
            if c == 0:
                body.append(text(x0 - 9, y(p) + 5, f"{100 * p:.0f}%", 14, t["soft"], anchor="end"))
        for v in (0, 5, 10, 15, 20, 25):
            body.append(text(x(v), 336, str(v), 14, t["soft"], anchor="middle"))
        for col, colour, dash in ((0, t["soft"], ' stroke-dasharray="7 5"'), (1, t["drop"], "")):
            path = line([(x(f), y(p)) for f, p in zip(sim.FALLS, data[:, col], strict=True)])
            body.append(
                f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="3" stroke-linejoin="round"{dash}/>'
            )
        body.append(text(x0 + 186, 366, "Real fall in EF, in points (simulated)", 16, t["soft"], anchor="middle"))
    for i, (label, colour, dash) in enumerate(
        (("Tidemark", t["drop"], ""), ("10-point rule", t["soft"], ' stroke-dasharray="7 5"'))
    ):
        body.append(f'<path d="M58 {100 + 25 * i}h34" stroke="{colour}" stroke-width="3"{dash}/>')
        body.append(text(102, 106 + 25 * i, label, 16, t["ink"]))
    save("detection", t, w, h, "Chance of answering drop, by size of the real fall", body)


def main():
    with ProcessPoolExecutor(4) as pool:
        lines = [pool.submit(sim.curve, flag) for flag in (False, True)]
        hill = pool.submit(hill_data)
        shares = np.mean(list(pool.map(answers, range(sim.TRIALS), chunksize=25)), axis=0)
        lines, hill = [j.result() for j in lines], hill.result()
    text = Lettering()
    for theme in (DAY, NIGHT):
        banner(theme, text)
        patients(theme, text, shares)
        hills(theme, text, hill)
        detection(theme, text, lines)
    names = ("stable, 10-point rule", "stable, Tidemark", "big fall, 10-point rule", "big fall, Tidemark")
    print(f"{'':<26}{'drop':>8}{'cant tell':>11}{'no drop':>9}")
    for name, s in zip(names, shares, strict=True):
        print(f"{name:<26}{100 * s[0]:>7.1f}%{100 * s[1]:>10.1f}%{100 * s[2]:>8.1f}%")
    print("cut-offs", round(hill[3], 1), round(hill[4], 1))


if __name__ == "__main__":
    main()
