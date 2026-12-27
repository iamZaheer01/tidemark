"""Build what the demo page needs: simulated past patients and drawings of beating hearts.

    python studies/demo.py

Writes docs/patients.js and docs/hearts/. The page itself is docs/index.html, and
its copy of the decision rule is docs/rule.js, which tests/test_demo.py checks
against the real one. No patient data is used anywhere.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ironheart import ChangeDetector  # noqa: E402
from ironheart.simulate import simulate_pairs  # noqa: E402

DOCS = ROOT / "docs"
PATIENTS, SEED = 1000, 1
EFS = range(20, 76, 5)  # one drawing per 5 points; the page draws the exact outline on top
COLUMNS, WIDE, TALL, SCALE, TOP = 6, 320, 288, 266, 8


def patients():
    """One row per simulated patient: AI-reported change, kind (0 stable, 1 big fall, 2 between), 1 if new scanner."""
    d, rule = simulate_pairs(PATIENTS, seed=SEED), ChangeDetector()
    kind = np.select([d["ef_true_change"].abs() < rule.stable_within, d["ef_true_change"] <= -rule.concern], [0, 1], 2)
    new = (d["scanner_group"] == "new scanner").astype(int)
    return [list(row) for row in zip(d["ef_pred_change"].round(2).tolist(), kind.tolist(), new.tolist(), strict=True)]


def patients_file():
    return "// Simulated patients, written by studies/demo.py\nconst PATIENTS = " + json.dumps(patients()) + ";\n"


def hearts(ef):
    """Every frame of one beat, laid out in a grid."""
    import cv2
    import heart
    from PIL import Image

    cv2.setNumThreads(1)
    sheet = Image.new("RGB", (WIDE * COLUMNS, TALL * (heart.FRAMES // COLUMNS)))
    for f in range(heart.FRAMES):
        sheet.paste(heart.show(heart.scan(ef, f), (WIDE, TALL), SCALE, TOP), (f % COLUMNS * WIDE, f // COLUMNS * TALL))
    sheet.save(DOCS / "hearts" / f"ef-{ef}.webp", quality=45, method=6)


def main():
    (DOCS / "hearts").mkdir(exist_ok=True)
    (DOCS / "patients.js").write_text(patients_file(), encoding="utf-8", newline="\n")
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(hearts, EFS))


if __name__ == "__main__":
    main()
