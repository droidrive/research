#!/usr/bin/env python3
"""Lane B (#2 Lean Pilot): the Lean path of the replay. Python only parses; lean/Gate.lean decides.

  1. Parse (CallRecorder, on gate.CheckReader's checks): every complete check of a trajectory
     becomes the inputs of one gate call, as if the controller never stopped:
       before  = the previous complete result of the same check scope,
       after   = this result (the failure ids of gate.CheckReader, "raw" or "norm"),
       left    = the fuel (gate.FUEL minus the calls so far; unbounded here),
       fresh   = true (an incomplete output is not a result and makes no call),
       finalOK = after is empty (the complete re-run came back clean).
     The first complete result of a scope is its baseline (no call). Failure ids are interned to
     Nat per trajectory. Nothing is decided here: `stalls` and the stop depend on the
     controller's own earlier decisions, so the Lean controller (`Pilot.step`) keeps them.
  2. lean --run lean/Gate.lean < in.jsonl > out.jsonl. The first input line is the
     configuration; Lean refuses anything but its two ported operating points (exit 1):
     the primary `ident_k2_job_raw` (`Ident.step`, identical-only credits; it also answers
     `explore`) and the secondary `gate_k6_job_raw` (`Pilot.step`, the issue's gate).
  3. Apply (apply_decisions): per trajectory, the stop is the step of Lean's first `review`;
     the plan-change notifications are Lean's `changePlan` lines before it. replay.py scores
     these with gate.score, so the table is Lean's.

The Python controller (gate.GateState) runs in the same pass for the comparison only.
"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import time
from typing import Optional

import gate

LANE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # research/ideas/2
LEAN_BIN = os.environ.get("LEAN", "lean")
GATE_LEAN = os.path.join(LANE, "lean", "Gate.lean")
ACTIONS = (gate.DONE, gate.REVIEW, gate.CHANGE, gate.CONT, gate.EXPLORE)
LEAN_ACTIONS = {"gate": (gate.DONE, gate.REVIEW, gate.CHANGE, gate.CONT),
                "ident": (gate.DONE, gate.REVIEW, gate.CHANGE, gate.CONT, gate.EXPLORE)}


class CallRecorder:
    """Decision-free inputs of every gate call of one trajectory (feed every check, in order)."""

    def __init__(self, detect: str):
        self.detect = detect
        self.base: dict = {}
        self.calls: list = []

    def on_check(self, chk: Optional[dict]) -> None:
        if chk is None or not chk["fresh"]:
            return
        obl = chk[self.detect]
        scope = chk["scope"]
        if scope in self.base:
            self.calls.append({"step": chk["step"], "left": gate.FUEL - len(self.calls),
                               "before": self.base[scope], "after": obl,
                               "fresh": True, "finalOK": len(obl) == 0})
        self.base[scope] = obl

    def interned(self) -> list:
        """Ids -> Nat (first appearance over sorted ids, per trajectory)."""
        ids: dict = {}

        def nat(xs):
            out = []
            for x in sorted(xs):
                if x not in ids:
                    ids[x] = len(ids)
                out.append(ids[x])
            return sorted(out)

        return [{"step": c["step"], "left": c["left"], "before": nat(c["before"]), "after": nat(c["after"]),
                 "fresh": c["fresh"], "finalOK": c["finalOK"]} for c in self.calls]


def header(cfg: gate.Config) -> dict:
    return {"config": {"name": cfg.name, "k": cfg.k, "pool": cfg.pool, "detect": cfg.detect}}


def input_lines(row_key: str, calls: list) -> list:
    return [json.dumps({"id": f"{row_key}#{i}", "traj": row_key, **c}) for i, c in enumerate(calls)]


def run_lean(in_path: str, out_path: str, lean_bin: str = LEAN_BIN, gate_lean: str = GATE_LEAN,
             timeout: int = 3600) -> dict:
    t0 = time.monotonic()
    with open(in_path) as fin, open(out_path, "w") as fout:
        proc = subprocess.run([lean_bin, "--run", gate_lean], stdin=fin, stdout=fout,
                              stderr=subprocess.PIPE, text=True, timeout=timeout)
    return {"returncode": proc.returncode, "seconds": round(time.monotonic() - t0, 2),
            "stderr_tail": proc.stderr[-2000:]}


def apply_decisions(out_path: str, order: list, cfg: gate.Config) -> dict:
    """order: [(row_key, interned calls)] in input order. Returns per-row decisions and the
    checks that the output answers every input line, in order, without errors."""
    with open(out_path) as f:
        lines = [json.loads(x) for x in f if x.strip()]
    probs = []
    head = lines[0] if lines else {}
    if head.get("config") != header(cfg)["config"]:
        probs.append(f"header: {json.dumps(head)[:300]}")
    body = lines[1:]
    n_in = sum(len(c) for _, c in order)
    if len(body) != n_in:
        probs.append(f"{len(body)} output lines for {n_in} input calls")
    errors = sum(1 for b in body if "error" in b)
    if errors:
        probs.append(f"{errors} error lines")
    per_row = {}
    acts = collections.Counter()
    decided = after_stop = 0
    i = 0
    for row_key, calls in order:
        stop = None
        counts = collections.Counter()
        dec = []
        for j, c in enumerate(calls):
            b = body[i] if i < len(body) else {}
            i += 1
            if b.get("id") != f"{row_key}#{j}" or b.get("step") != c["step"]:
                probs.append(f"line {i}: id/step {b.get('id')!r}/{b.get('step')!r} "
                             f"!= {row_key}#{j}/{c['step']}")
                continue
            a = b.get("action")
            if a is None:
                after_stop += 1
                if stop is None:
                    probs.append(f"line {i}: no decision before any stop ({row_key})")
                continue
            if stop is not None or a not in LEAN_ACTIONS[cfg.family]:
                probs.append(f"line {i}: action {a!r} after the stop or unknown ({row_key})")
                continue
            decided += 1
            acts[a] += 1
            counts[a] += 1
            dec.append({"step": c["step"], "stalls": b.get("stalls"), "action": a})
            if a in (gate.CHANGE, gate.REVIEW) and c["after"]:
                counts["stall_identical" if c["after"] == c["before"] else "stall_new_failure"] += 1
            if a == gate.REVIEW:
                stop = c["step"]
        per_row[row_key] = {"stop": stop, "changeplan": counts[gate.CHANGE], "counts": dict(counts),
                            "decided": dec}
    return {"per_row": per_row, "problems": probs[:50], "n_problems": len(probs),
            "input_calls": n_in, "output_lines": len(body), "decided": decided, "after_stop": after_stop,
            "errors": errors, "lean_actions": dict(acts)}


PREFLIGHT_IN = [
    {"id": "p#0", "traj": "p", "step": 1, "left": 9, "before": [0], "after": [1], "fresh": True, "finalOK": False},
    {"id": "p#1", "traj": "p", "step": 2, "left": 8, "before": [1], "after": [], "fresh": True, "finalOK": True},
    {"id": "q#0", "traj": "q", "step": 4, "left": 9, "before": [0, 1], "after": [1], "fresh": True, "finalOK": False},
    {"id": "r#0", "traj": "r", "step": 3, "left": 9, "before": [2], "after": [2], "fresh": True, "finalOK": False},
]
# expected (id, stalls shown, action) per operating point, written by hand from the two gates
PREFLIGHT_WANT = {
    "gate_k6_job_raw": [("p#0", 6, gate.CHANGE), ("p#1", 5, gate.DONE), ("q#0", 6, gate.CONT),
                        ("r#0", 6, gate.CHANGE)],
    "ident_k2_job_raw": [("p#0", 2, gate.EXPLORE), ("p#1", 2, gate.DONE), ("q#0", 2, gate.CONT),
                         ("r#0", 2, gate.CHANGE)],
}


def preflight(cfg: gate.Config, scratch_dir: str, lean_bin: str = LEAN_BIN, gate_lean: str = GATE_LEAN) -> list:
    """Run lean/Gate.lean on four synthetic calls (three trajectories) before the sealed set is opened.
    Returns the problems (empty = Lean is ready). Files stay in scratch_dir (no deletion)."""
    if cfg.name not in PREFLIGHT_WANT:
        return [f"lean preflight: no expected answers for {cfg.name}"]
    os.makedirs(scratch_dir, exist_ok=True)
    pin = os.path.join(scratch_dir, f"lean_preflight_in_{cfg.name}.jsonl")
    pout = os.path.join(scratch_dir, f"lean_preflight_out_{cfg.name}.jsonl")
    with open(pin, "w") as f:
        f.write(json.dumps(header(cfg)) + "\n")
        for c in PREFLIGHT_IN:
            f.write(json.dumps(c) + "\n")
    try:
        r = run_lean(pin, pout, lean_bin, gate_lean, timeout=600)
    except Exception as e:  # noqa: BLE001
        return [f"lean preflight failed: {type(e).__name__}: {e}"]
    if r["returncode"] != 0:
        return [f"lean preflight: exit {r['returncode']}: {r['stderr_tail'] [-500:]}"]
    try:
        got = [json.loads(x) for x in open(pout) if x.strip()] [1:]
    except Exception as e:  # noqa: BLE001
        return [f"lean preflight: unreadable output: {e}"]
    want = [{"id": i, "stalls": s, "action": a} for i, s, a in PREFLIGHT_WANT[cfg.name]]
    if [{k: g.get(k) for k in ("id", "stalls", "action")} for g in got] != want:
        return [f"lean preflight: unexpected output {got}"]
    return []


def compare_with_python(recs: list, lean: dict, cfg_name: str, py_key: str) -> dict:
    """Per trajectory: the stop, the notifications and every decided call (step, stalls, action)
    of the Lean path against the Python controller's recorded calls (r["py_calls"] [cfg_name])."""
    traj_diff = call_mism = 0
    examples = []
    for r in recs:
        lr = lean["per_row"].get(r["row_key"])
        py_calls = [{"step": c["step"], "stalls": c["stalls"], "action": c["action"]} for c in r["py_calls"] [cfg_name]]
        if lr is None:
            traj_diff += 1
            call_mism += len(py_calls)
            continue
        same = (lr["stop"] == r["stops"] [py_key] and lr["changeplan"] == r["changeplan_before_stop"] [py_key])
        a, b = lr["decided"], py_calls
        m = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
        call_mism += m
        if not same or m:
            traj_diff += 1
            if len(examples) < 10:
                examples.append({"row_key": r["row_key"], "lean_stop": lr["stop"], "py_stop": r["stops"] [py_key],
                                 "lean_cp": lr["changeplan"], "py_cp": r["changeplan_before_stop"] [py_key]})
    return {"trajectories": len(recs), "trajectories_differing": traj_diff,
            "python_calls": sum(len(r["py_calls"] [cfg_name]) for r in recs), "call_mismatches": call_mism,
            "examples": examples}
