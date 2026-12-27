// The decision rule from ironheart/detector.py and ironheart/conformal.py, for the demo page.
// tests/test_demo.py checks that both give the same answers.

const DROP = "drop", NO_DROP = "no drop", CANT_TELL = "can't tell";

function upperQuantile(scores, alpha) {
  const sorted = [...scores].sort((a, b) => a - b);
  const rank = Math.ceil((sorted.length + 1) * (1 - alpha) - 1e-9);
  return rank > sorted.length ? Infinity : sorted[rank - 1];
}

const lowerQuantile = (scores, alpha) => -upperQuantile(scores.map((s) => -s), alpha);

// patients: rows of [change the AI reported, kind (0 stable, 1 big fall, 2 between)]
function fit(patients, falseAlarm, missedDrop) {
  const pick = (kind) => patients.filter((p) => p[1] === kind).map((p) => p[0]);
  const stable = pick(0), fell = pick(1);
  return {
    drop: stable.length ? lowerQuantile(stable, falseAlarm) : -Infinity,
    clear: fell.length ? upperQuantile(fell, missedDrop) : Infinity,
    stable, fell,
  };
}

function decide(change, cut) {
  const dropped = change < cut.drop, clear = change > cut.clear;
  return dropped && !clear ? DROP : clear && !dropped ? NO_DROP : CANT_TELL;
}

if (typeof module !== "undefined") module.exports = { upperQuantile, lowerQuantile, fit, decide };
