"""Checks for nexthit.py (run from this folder):

    python3 -B test_nexthit.py

1. For every prefix of the synthetic groove (8 events or more), NextHit.predict_next
   gives what src/predict.py (the code that made the test predictions)
   gives for the same event on the whole list, within 1 microsecond (float32
   rounding: the batch holds a different number of windows; c-audit saw 38 ns).
2. The placeholder's time is never read: moving it (21 ms, 0.5 s, 1 hour after
   the last hit) changes nothing.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nexthit  # noqa: E402
from nexthit import NextHit, _predict  # noqa: E402

MODEL = os.path.join(HERE, "out", "model")
GROOVE = os.path.join(HERE, "examples", "synthetic_groove.json")


def main():
    model = NextHit(MODEL)
    g = json.load(open(GROOVE))
    full = g["events"] + [g["next_hit"]]
    rows = _predict.predict_rows(model.model, model.recipe, [{"id": "g", "events": full}])
    by_index = {r["index"]: r for r in rows}
    n_checked = 0
    worst = 0.0
    for j in range(8, len(full)):
        p = model.predict_next(full[:j])
        r = by_index[j]
        for k_ours, k_ref in (("time", "pred_time"), ("q10", "q10"), ("q50", "q50"), ("q90", "q90")):
            assert abs(p[k_ours] - r[k_ref]) < 1e-6, (j, k_ours, p[k_ours], r[k_ref])
            worst = max(worst, abs(p[k_ours] - r[k_ref]))
        n_checked += 1
    base = model.predict_next(g["events"])
    for gap in (0.021, 0.5, 3600.0):
        nexthit.PLACEHOLDER_GAP_S = gap
        p = model.predict_next(g["events"])
        assert p == base, (gap, p, base)
    print(json.dumps({"ok": True, "prefixes_checked": n_checked, "worst_diff_s": worst,
                      "placeholder_gaps_checked": 3}))


if __name__ == "__main__":
    main()
