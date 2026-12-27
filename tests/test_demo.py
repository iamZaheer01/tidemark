"""The demo page must give the same answers as the real decision rule."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ironheart import ChangeDetector

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "studies"))

import demo  # noqa: E402

SIZES, ALARMS, MISSES = (100, 300, 1000), (0.01, 0.05, 0.1, 0.2), (0.05, 0.1, 0.2)
CHANGES = list(range(-55, 56))
REAL_CHANGE = np.array([0.0, -12.0, -7.0])  # a stand-in for each kind: stable, big fall, between


def test_patients_file_is_up_to_date():
    assert (DOCS / "patients.js").read_text(encoding="utf-8") == demo.patients_file()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the page's code")
def test_page_and_engine_agree_on_every_setting():
    script = f"""
      const {{ fit, decide }} = require({json.dumps(str(DOCS / "rule.js"))});
      const rows = {json.dumps(demo.patients())}, out = [];
      for (const n of {list(SIZES)}) for (const g of [0, 1]) for (const a of {list(ALARMS)})
      for (const m of {list(MISSES)}) {{
        const cut = fit(rows.slice(0, n).filter((p) => p[2] === g), a, m);
        out.push({json.dumps(CHANGES)}.map((c) => decide(c, cut)));
      }}
      console.log(JSON.stringify(out));
    """
    page = json.loads(
        subprocess.run(["node", "-"], input=script, capture_output=True, text=True, check=True, timeout=60).stdout
    )
    rows, engine = np.array(demo.patients()), []
    for n in SIZES:
        for g in (0, 1):
            for a in ALARMS:
                for m in MISSES:
                    past = rows[:n]
                    rule = ChangeDetector(a, m).fit(past[:, 0], REAL_CHANGE[past[:, 1].astype(int)], past[:, 2])
                    engine.append(rule.decide(CHANGES, np.full(len(CHANGES), float(g))).tolist())
    assert page == engine
    assert {answer for row in page for answer in row} == {"drop", "no drop", "can't tell"}


def test_every_heart_the_page_can_ask_for_exists():
    for ef in range(20, 76, 5):
        assert (DOCS / "hearts" / f"ef-{ef}.webp").exists()
