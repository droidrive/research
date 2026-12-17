#!/usr/bin/env python3
"""Lean Pilot: notice when an AI coding agent re-runs the same failing check, and stop it.

Feed Pilot every check the agent runs, in order. A check is one run of a test command
(pytest, unittest, ...) or of a reproduce script (python reproduce.py). For each check give

    scope      what was run, as a stable string: "pytest tests/test_dates.py", "python reproduce.py"
    failing    for a test run: the failing test ids (empty = everything passed)
    exception  for a script run: the raw last line of the traceback, e.g.
               "TypeError: unsupported operand type(s) for +: 'int' and 'str'" (None = no traceback)
    fresh      False when the output is not a complete result (time-out, cut by a pipe,
               redirected to a file). Such a check is skipped, as in the replay: it never
               reaches the gate and the answer is `continue`. (The issue's gate itself would
               answer `review` for a result that is not fresh; the Lean proofs say nothing
               about this skipping.)

and Pilot answers one of

    continue    keep going (the first result of a scope, a strictly smaller failure set,
                or an incomplete output that was ignored)
    explore     the failure changed (a different exception, or a new failing test): keep going,
                no credit used (primary operating point only)
    changePlan  the same failure as the previous run of this scope: one credit used; tell the
                agent to change its plan
    review      the same failure again with no credit left: stop and hand the task to a person
    done        the re-run came back clean (no failing test, no traceback)

Two operating points, both chosen on the dev half only (2/out/OPERATING_POINT.json):
    "ident_k2_job_raw"  primary: only an identical failure uses a credit; 2 credits per task
    "gate_k6_job_raw"   secondary: the gate of issue #2 as written (Progress.lean); any result
                        that is not a strict shrink uses a credit; 6 credits per task

Not every answer comes from the gate: the first result of a scope is only its baseline, and
an incomplete output is skipped (both answer `continue`). Every other check is a gate call,
decided by a Python mirror of the two gates in 2/lean/Gate.lean (Ident.gate and Repair.gate, line
by line). `lean_check()` sends the recorded gate calls to the Lean executable (`lean --run
2/lean/Gate.lean`, the controller that decided the published tables) and compares its decisions
with the mirror's; baselines and skipped outputs are not sent. The mirror is tested against
Lean, not proven equal to it. This file reads no dataset and imports only the standard library.

    python3 pilot.py            # bundled synthetic example (Python mirror, well under a second)
    python3 pilot.py --lean     # the same, then the Lean cross-check (needs Lean 4.19.0;
                                # set LEAN=/path/to/lean, a few seconds)
    python3 pilot.py --secondary [--lean]   # the same example with the issue's gate as written
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Iterable, Optional

DONE, REVIEW, CHANGE, CONT, EXPLORE = "done", "review", "changePlan", "continueWork", "explore"
FUEL = 10 ** 9      # `left` in the gate: unbounded here (a step cap is a separate control)

OPERATING_POINTS = {
    # name: (family, credits per task). "job" = one credit pool per task; "raw" = the exception
    # line and the test ids are compared as they are (no normalization).
    "ident_k2_job_raw": ("ident", 2),
    "gate_k6_job_raw": ("gate", 6),
}
PRIMARY, SECONDARY = "ident_k2_job_raw", "gate_k6_job_raw"


# --- the two gates (2/lean/Gate.lean, line by line; lists of distinct ids == sets) -----------

def gate(left: int, stalls: int, before, after, fresh: bool, final_ok: bool) -> str:
    """Repair.gate of issue #2 (Progress.lean), unchanged."""
    if not fresh:
        return REVIEW
    if len(after) == 0:
        return DONE if final_ok else REVIEW
    if left == 0:
        return REVIEW
    if all(i in before for i in after) and any(i not in after for i in before):
        return CONT
    if stalls == 0:
        return REVIEW
    return CHANGE


def gate_ident(left: int, stalls: int, before, after, fresh: bool, final_ok: bool) -> str:
    """Ident.gate: the same, except that only an identical failure set uses a credit; a changed
    set that is not a strict shrink is `explore` (continue, no credit)."""
    if not fresh:
        return REVIEW
    if len(after) == 0:
        return DONE if final_ok else REVIEW
    if left == 0:
        return REVIEW
    if all(i in before for i in after) and any(i not in after for i in before):
        return CONT
    if all(i in before for i in after) and all(i in after for i in before):
        return REVIEW if stalls == 0 else CHANGE
    return EXPLORE


GATES = {"gate": gate, "ident": gate_ident}


@dataclass(frozen=True)
class Decision:
    action: str                 # continue | explore | changePlan | review | done
    reason: str
    credits_left: int
    gate_call: bool             # False: no gate call (first result of a scope, ignored output, after the stop)


class Pilot:
    """One task (one agent run). Not thread-safe; one instance per task."""

    def __init__(self, operating_point: str = PRIMARY, task_id: str = "task"):
        if operating_point not in OPERATING_POINTS:
            raise ValueError(f"unknown operating point {operating_point!r}; use one of {list(OPERATING_POINTS)}")
        self.operating_point = operating_point
        self.family, self.k = OPERATING_POINTS[operating_point]
        self.task_id = task_id
        self.credits = self.k
        self.stopped = False
        self.base: dict = {}          # scope -> failure set of its last complete result
        self.calls: list = []         # every gate call, recorded for lean_check (also after the stop)

    def check(self, scope: str, failing: Optional[Iterable[str]] = None,
              exception: Optional[str] = None, fresh: bool = True) -> Decision:
        if failing is not None and exception is not None:
            raise ValueError("give failing (a test run) or exception (a script run), not both")
        if not fresh:
            if self.stopped:
                return Decision("review", "already stopped", self.credits, False)
            return Decision("continue", "incomplete output: not a result, ignored", self.credits, False)
        if exception is not None and exception.strip():
            after = frozenset({"X|" + exception})       # the raw line, as the replay used it
        else:
            after = frozenset(f"T|{t}" for t in (failing or ()))
        if scope not in self.base:
            self.base[scope] = after
            if self.stopped:
                return Decision("review", "already stopped", self.credits, False)
            return Decision("continue", "first result of this scope (baseline)", self.credits, False)
        before = self.base[scope]
        self.base[scope] = after
        call = {"left": FUEL - len(self.calls), "before": before, "after": after,
                "fresh": True, "finalOK": len(after) == 0, "scope": scope, "live": None}
        self.calls.append(call)
        if self.stopped:
            return Decision("review", "already stopped", self.credits, False)
        gate_fn = GATES[self.family]
        act = gate_fn(call["left"], self.credits, before, after, True, len(after) == 0)
        call["live"] = act
        if act == CHANGE:
            self.credits -= 1
            return Decision(CHANGE, "same failure as the previous run of this check: change the plan",
                            self.credits, True)
        if act == REVIEW:
            self.stopped = True
            return Decision(REVIEW, "same failure again and no credit left: stop, hand to a person",
                            self.credits, True)
        if act == EXPLORE:
            return Decision(EXPLORE, "the failure changed: keep exploring (no credit used)", self.credits, True)
        if act == CONT:
            return Decision("continue", "fewer failures than last time", self.credits, True)
        return Decision(DONE, "the re-run came back clean", self.credits, True)

    def lean_lines(self) -> list:
        """This task's gate calls in the input format of 2/lean/Gate.lean's controller mode
        (failure ids interned to Nat per task)."""
        ids: dict = {}

        def nat(xs):
            for x in sorted(xs):
                ids.setdefault(x, len(ids))
            return sorted(ids[x] for x in xs)

        return [json.dumps({"id": f"{self.task_id}#{i}", "traj": self.task_id, "step": i, "left": c["left"],
                            "before": nat(c["before"]), "after": nat(c["after"]), "fresh": True,
                            "finalOK": c["finalOK"]}) for i, c in enumerate(self.calls)]


def _replay_python(p: Pilot) -> list:
    """The Python decisions for p's recorded calls, as the Lean controller reports them
    (None after the stop)."""
    credits, stopped, out = p.k, False, []
    for c in p.calls:
        if stopped:
            out.append(None)
            continue
        gate_fn = GATES[p.family]
        a = gate_fn(c["left"], credits, c["before"], c["after"], True, c["finalOK"])
        out.append(a)
        if a == CHANGE:
            credits -= 1
        elif a == REVIEW:
            stopped = True
    return out


def lean_check(pilots: list, lean_bin: Optional[str] = None, gate_lean: Optional[str] = None) -> dict:
    """Send every recorded gate call of the given tasks (one operating point) to the Lean
    controller and compare its decisions with the Python mirror. Nothing is written to disk."""
    names = {p.operating_point for p in pilots}
    if len(names) != 1:
        raise ValueError("lean_check takes tasks of one operating point at a time")
    name = names.pop()
    family, k = OPERATING_POINTS[name]
    lean_bin = lean_bin or os.environ.get("LEAN", "lean")
    gate_lean = gate_lean or os.environ.get(
        "PILOT_GATE_LEAN", os.path.join(os.path.dirname(os.path.abspath(__file__)), "2", "lean", "Gate.lean"))
    header = json.dumps({"config": {"name": name, "k": k, "pool": "job", "detect": "raw"}})
    lines = [header] + [x for p in pilots for x in p.lean_lines()]
    proc = subprocess.run([lean_bin, "--run", gate_lean], input="\n".join(lines) + "\n",
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        return {"ok": False, "error": f"lean exit {proc.returncode}: {proc.stderr[-500:]}{proc.stdout[-500:]}"}
    lines_out = [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
    got = lines_out[1:]
    want = [c["live"] for p in pilots for c in p.calls]          # the decisions check() returned
    if want != [a for p in pilots for a in _replay_python(p)]:
        return {"ok": False, "error": "live decisions differ from a fresh replay of the same calls"}
    mism = sum(1 for g, w in zip(got, want) if g.get("action") != w) + abs(len(got) - len(want))
    return {"ok": mism == 0, "operating_point": name, "calls": len(want), "lean_decided":
            sum(1 for g in got if g.get("action") is not None), "mismatches": mism}


# --- bundled synthetic example (made up; not from any dataset) --------------------------------

DEMO = [
    # (task, what the agent did, scope, failing tests, last exception line, complete output?)
    ("fix-sum", "run 1", "python reproduce.py", None, 'TypeError: can only concatenate str (not "int") to str', True),
    ("fix-sum", "edit utils.py, run 2", "python reproduce.py", None, 'TypeError: can only concatenate str (not "int") to str', True),
    ("fix-sum", "edit utils.py, run 3", "python reproduce.py", None, "AttributeError: 'NoneType' object has no attribute 'items'", True),
    ("fix-sum", "edit utils.py, run 4", "python reproduce.py", None, "AttributeError: 'NoneType' object has no attribute 'items'", True),
    ("fix-sum", "edit utils.py, run 5", "python reproduce.py", None, "AttributeError: 'NoneType' object has no attribute 'items'", True),
    ("fix-dates", "run 1", "pytest tests/test_dates.py", ["test_parse", "test_tz", "test_leap"], None, True),
    ("fix-dates", "edit dates.py, run 2", "pytest tests/test_dates.py", ["test_tz", "test_leap"], None, True),
    ("fix-dates", "edit dates.py, run 3", "pytest tests/test_dates.py", None, None, False),
    ("fix-dates", "edit dates.py, run 4", "pytest tests/test_dates.py", ["test_leap", "test_dst"], None, True),
    ("fix-dates", "edit dates.py, run 5", "pytest tests/test_dates.py", [], None, True),
]


def demo(operating_point: str = PRIMARY, out=sys.stdout) -> list:
    """Synthetic example (made up; not from any dataset)."""
    pilots: dict = {}
    print(f"operating point: {operating_point}", file=out)
    for task, did, scope, failing, exc, fresh in DEMO:
        p = pilots.setdefault(task, Pilot(operating_point, task))
        d = p.check(scope, failing=failing, exception=exc, fresh=fresh)
        if not fresh:
            seen = "(timed out: output cut off)"
        elif exc is not None:
            seen = exc
        else:
            seen = "failing: " + (", ".join(failing) if failing else "none")
        print(f"{task:9}  {did:20}  {seen:58}  -> {d.action:10}  credits left {d.credits_left}", file=out)
    return list(pilots.values())


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    op = SECONDARY if "--secondary" in argv else PRIMARY
    pilots = demo(op)
    if "--lean" in argv:
        r = lean_check(pilots)
        print(json.dumps(r), file=sys.stdout)
        return 0 if r.get("ok") else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
