#!/usr/bin/env python3
"""Checks for pilot.py on synthetic inputs only (no dataset).

  1. pilot.gate / pilot.gate_ident equal 2/src/gate.py's gate / gate_ident on 20,000 random inputs each;
  2. for each operating point, 300 random tasks (three scopes, cut-off outputs, stops, calls after
     the stop) are decided by pilot.Pilot and by the Lean controller (lean --run 2/lean/Gate.lean):
     every decision must match. Needs Lean 4.19.0 (LEAN=/path/to/lean); skipped if it is missing.

  python3 -B test_pilot.py        (from this folder)
"""
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "2", "src"))
import pilot  # noqa: E402
import gate as G  # noqa: E402  (2/src/gate.py: the replay's Python gates)


def main() -> int:
    rng = random.Random(20261217)
    ids = ["a", "b", "c", "d"]
    bad = 0
    for _ in range(20000):
        b = frozenset(x for x in ids if rng.random() < 0.4)
        a = frozenset(x for x in ids if rng.random() < 0.4)
        l, s, f, ok = rng.choice([0, 1, 5]), rng.choice([0, 1, 2]), rng.random() < 0.9, rng.random() < 0.5
        bad += pilot.gate(l, s, b, a, f, ok) != G.gate(l, s, b, a, f, ok)
        bad += pilot.gate_ident(l, s, b, a, f, ok) != G.gate_ident(l, s, b, a, f, ok)
    print(f"1. gates vs 2/src/gate.py: {bad} mismatches in 40,000 calls")
    ok_all = bad == 0
    lean = os.environ.get("LEAN", "lean")
    # isfile, not exists: a folder named "lean" in the working directory is not the executable
    if not (os.path.isfile(lean) or shutil.which(lean)):
        print("2. Lean cross-check skipped (set LEAN=/path/to/lean-4.19.0/bin/lean)")
        return 0 if ok_all else 1
    for op in (pilot.PRIMARY, pilot.SECONDARY):
        pilots = []
        for t in range(300):
            p = pilot.Pilot(op, f"t{t}")
            for _ in range(rng.randint(1, 14)):
                scope = rng.choice(["python r.py", "pytest tests/a.py", "python other.py"])
                fresh = rng.random() < 0.9
                if scope.startswith("pytest"):
                    p.check(scope, failing=[x for x in ids if rng.random() < 0.35], fresh=fresh)
                else:
                    p.check(scope, exception=rng.choice([None, "TypeError: x", "TypeError: x", "KeyError: 3"]),
                            fresh=fresh)
            pilots.append(p)
        r = pilot.lean_check(pilots, lean_bin=lean)
        print(f"2. {op}: {r}")
        ok_all = ok_all and r.get("ok", False)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
