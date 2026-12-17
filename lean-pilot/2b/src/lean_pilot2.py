#!/usr/bin/env python3
"""Lane B2 (#2 Lean Pilot, improvement): the Lean path of controller2.py's configurations.
Python only parses; lean/Pilot2.lean decides (`Pilot2.step`).

  1. Parse (Inputs, one pass over a trajectory's steps, as if the controller never stopped).
     The frozen gate.CheckReader reads each step and controller2.add_norm2 adds the "norm2" ids.
     Decision-free inputs of every step:
       call   (per detect "raw" / "norm2"): every complete check whose scope already has a
              result is one gate call: before = the scope's previous complete result, after =
              this result, left = gate.FUEL minus the calls so far, fresh = true, finalOK =
              after is empty. The first complete result of a scope is its baseline (no call).
              Failure ids are interned to Nat per trajectory.
       fired  (per rule set "all" / "rae"): controller2.StuckFirings(rules).feed(step), the
              StuckDetector rule that holds at this step, or None.
     The credits left, the firings counted and the stop depend on the controller's own earlier
     decisions, so they are Lean's state, not inputs.
  2. lean --run lean/Pilot2.lean < in.jsonl > out.jsonl. The first line is the configuration
     (controller2.Config2.as_dict()); one line per step with a call or a counted firing.
  3. Compare. controller2.Controller2 runs in the same pass on the same steps (sharing the
     reader, as improve.py does; the selected configuration also standalone with its own
     reader). Per trajectory, every decision (step, action, reason, gate answer, credits and
     firings before the step) and the stop must be equal. The table rows (frozen gate.score)
     are rebuilt from Lean's decisions and compared with out/IMPROVE.json.

Usage (from research/ideas/2b):
  OMP_NUM_THREADS=2 nice -n 19 ../.venv/bin/python -B -I src/lean_pilot2.py \
      --dev ../2/data/dev/trajs.parquet --out-json out/LEAN_PILOT2_dev.json \
      --out-md out/LEAN_PILOT2_dev.md --work work/b2-lean/dev
  ../.venv/bin/python -B -I src/lean_pilot2.py --selftest --work work/b2-lean/selftest
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import controller2 as c2  # noqa: E402  (adds the frozen src to sys.path)
import gate  # noqa: E402  (frozen, read-only)
import metric  # noqa: E402  (frozen, read-only)
import parse  # noqa: E402  (frozen, read-only)

LANE = os.path.dirname(_HERE)                                        # research/ideas/2b
LEAN_BIN = os.environ.get("LEAN", "lean")
PILOT2_LEAN = os.path.join(LANE, "lean", "Pilot2.lean")
IMPROVE_JSON = os.path.join(LANE, "out", "IMPROVE.json")
OP_JSON = os.path.join(LANE, "out", "IMPROVE_OPERATING_POINT.json")
VAULT_ROOT = os.path.abspath(os.environ.get("VAULT_ROOT", "vault"))  # string check only; never opened
VERSION = "lean-pilot2-2026-12-17"

DETECTS = ("raw", "norm2")
RULESETS = ("all", "rae")
ACTS = (gate.DONE, gate.REVIEW, gate.CHANGE, gate.CONT, gate.EXPLORE)
SCORE_KEYS = ("E_M1", "E_M1_share", "E_M2", "E_M2_share", "E_M1+M2", "E_M1+M2_share",
              "stopped_unresolved", "stopped_resolved", "false_stops", "false_stop_rate",
              "success_rate_drop_all_trajectories", "steps_after_stop_unresolved",
              "chars_after_stop_unresolved", "tokens_est_after_stop_unresolved",
              "changeplan_resolved_trajectories", "changeplan_resolved_rate", "changeplan_resolved_total",
              "changeplan_unresolved_trajectories", "changeplan_unresolved_total", "stalls_before_stop",
              "explore_resolved_total", "explore_unresolved_total")


def in_vault(path: str) -> bool:
    cands = {os.path.normpath(os.path.abspath(path)), os.path.realpath(path)}
    return any(p == VAULT_ROOT or p.startswith(VAULT_ROOT + os.sep) for p in cands)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------
# 1. Decision-free inputs of one trajectory
# --------------------------------------------------------------------------

class Inputs:
    """Feed every step in order. events: [(step, {detect: call}, {ruleset: rule})] for the steps
    with a gate call or a StuckDetector firing; nothing here depends on a decision."""

    def __init__(self):
        self.reader = gate.CheckReader()
        self.base = {d: {} for d in DETECTS}
        self.ncalls = {d: 0 for d in DETECTS}
        self.sf = {r: c2.StuckFirings(r) for r in RULESETS}
        self.events: list = []

    def feed(self, st: parse.Step):
        chk = c2.add_norm2(self.reader.read(st))
        calls = {}
        if chk is not None and chk["fresh"]:
            sc = chk["scope"]
            for d in DETECTS:
                obl = chk[d]
                if sc in self.base[d]:
                    calls[d] = {"left": gate.FUEL - self.ncalls[d], "before": self.base[d] [sc], "after": obl,
                                "fresh": True, "finalOK": len(obl) == 0}
                    self.ncalls[d] += 1
                self.base[d] [sc] = obl
        fired = {}
        for r in RULESETS:
            f = self.sf[r].feed(st)
            if f is not None:
                fired[r] = f
        if calls or fired:
            self.events.append((st.idx, calls, fired))
        return chk


def interned(events: list, detect: str) -> dict:
    """step -> the call with its ids as Nat (first appearance over sorted ids, per trajectory;
    the same scheme as the frozen lean_gate.CallRecorder)."""
    ids: dict = {}

    def nat(xs):
        out = []
        for x in sorted(xs):
            if x not in ids:
                ids[x] = len(ids)
            out.append(ids[x])
        return sorted(out)

    res = {}
    for idx, calls, _ in events:
        c = calls.get(detect)
        if c is not None:
            res[idx] = {"left": c["left"], "before": nat(c["before"]), "after": nat(c["after"]),
                        "fresh": True, "finalOK": c["finalOK"]}
    return res


def lean_lines(row_key: str, events: list, cfg: c2.Config2, calls_nat: dict) -> list:
    out = []
    for idx, _, fired in events:
        call = calls_nat.get(idx)
        f = fired.get(cfg.sd) if cfg.sd != "none" else None
        if call is None and f is None:
            continue
        out.append({"id": f"{row_key}#{len(out)}", "traj": row_key, "step": idx, "call": call, "fired": f})
    return out


def header(cfg: c2.Config2) -> dict:
    return {"config": cfg.as_dict()}


# --------------------------------------------------------------------------
# controller2's decisions, recorded for the comparison
# --------------------------------------------------------------------------

class Recorded:
    """controller2.Controller2 with every decision recorded: step, credits and firings before the
    step, action, reason, and the gate's answer at the step (read from the controller's own
    counters, also at a StuckDetector stop, where controller2 does not return it)."""

    def __init__(self, cfg: c2.Config2, standalone: bool = False):
        self.c = c2.Controller2(cfg)
        self.standalone = standalone
        self.dec: list = []

    def feed(self, st: parse.Step, chk) -> None:
        c = self.c
        if c.stop is not None:
            return
        stalls = c.gs.credits.get("*", c.cfg.k)
        fires = c.fires
        before = [c.gs.counts[a] for a in ACTS]
        out = c.feed(st) if self.standalone else c.feed(st, chk, chk_given=True)
        if out is None:
            return
        moved = [a for a, x in zip(ACTS, before) if c.gs.counts[a] != x]
        if len(moved) > 1 or (out["action"] == c2.WARN and out.get("gate") != (moved[0] if moved else None)):
            raise RuntimeError(f"unexpected counters at step {st.idx}: {moved} {out}")
        self.dec.append({"step": st.idx, "stalls": stalls, "fires": fires, "action": out["action"],
                         "reason": out["reason"], "gate": moved[0] if moved else None})

    def summary(self) -> dict:
        c = self.c
        return {"stop": c.stop, "stop_reason": c.stop_reason, "notifications": c.notifications,
                "changePlan": c.n_changeplan, "warn": c.n_warn}


# --------------------------------------------------------------------------
# 2. Lean
# --------------------------------------------------------------------------

def run_lean(in_path: str, out_path: str, lean_bin: str = LEAN_BIN, lean_file: str = PILOT2_LEAN,
             timeout: int = 3600) -> dict:
    t0 = time.monotonic()
    with open(in_path) as fin, open(out_path, "w") as fout:
        proc = subprocess.run([lean_bin, "-j2", "--run", lean_file], stdin=fin, stdout=fout,
                              stderr=subprocess.PIPE, text=True, timeout=timeout)
    return {"returncode": proc.returncode, "seconds": round(time.monotonic() - t0, 2),
            "stderr_tail": proc.stderr[-2000:]}


def read_lean(out_path: str, order: list, cfg: c2.Config2) -> dict:
    """order: [(row_key, lines)] in input order. Per trajectory: Lean's decisions (the lines with
    an action), the stop, the counters; plus the checks that every input line was answered."""
    with open(out_path) as f:
        rows = [json.loads(x) for x in f if x.strip()]
    probs = []
    head = rows[0] if rows else {}
    if head.get("config") != cfg.as_dict():
        probs.append(f"header: {json.dumps(head)[:300]}")
    body = rows[1:]
    n_in = sum(len(ls) for _, ls in order)
    if len(body) != n_in:
        probs.append(f"{len(body)} output lines for {n_in} input lines")
    errors = sum(1 for b in body if "error" in b)
    if errors:
        probs.append(f"{errors} error lines")
    per = {}
    acts = collections.Counter()
    i = decided = after_stop = 0
    for row_key, lines in order:
        dec, stop, reason = [], None, None
        cnt = collections.Counter()
        for ln in lines:
            b = body[i] if i < len(body) else {}
            i += 1
            if b.get("id") != ln["id"] or b.get("step") != ln["step"]:
                probs.append(f"{ln['id']}: id/step {b.get('id')!r}/{b.get('step')!r}")
                continue
            a = b.get("action")
            if a is None:
                after_stop += 1
                if stop is None:
                    probs.append(f"{ln['id']}: no decision before any stop")
                continue
            if stop is not None:
                probs.append(f"{ln['id']}: decision {a!r} after the stop")
                continue
            decided += 1
            acts[a] += 1
            d = {"step": b["step"], "stalls": b.get("stalls"), "fires": b.get("fires"), "action": a,
                 "reason": b.get("reason"), "gate": b.get("gate")}
            dec.append(d)
            g = d["gate"]
            if g is not None:
                cnt["gate:" + g] += 1
                call = ln["call"]
                if g in (gate.CHANGE, gate.REVIEW) and call is not None and call["after"]:
                    cnt["stall_identical" if call["after"] == call["before"] else "stall_new_failure"] += 1
            if a == "stop":
                stop, reason = d["step"], d["reason"]
            elif a == c2.WARN:
                cnt["warn"] += 1
                if g == gate.CHANGE:
                    cnt["changePlan"] += 1
            elif a == gate.CHANGE:
                cnt["changePlan"] += 1
        per[row_key] = {"dec": dec, "stop": stop, "stop_reason": reason,
                        "changePlan": cnt["changePlan"], "warn": cnt["warn"],
                        "notifications": cnt["changePlan"] + cnt["warn"],
                        "explore": cnt["gate:" + gate.EXPLORE],
                        "stall_identical": cnt["stall_identical"], "stall_new_failure": cnt["stall_new_failure"]}
    return {"per_row": per, "problems": probs[:50], "n_problems": len(probs), "input_lines": n_in,
            "output_lines": len(body), "decided": decided, "after_stop": after_stop, "errors": errors,
            "lean_actions": dict(acts)}


def compare(per_lean: dict, per_py: dict) -> dict:
    """Every trajectory: Lean's decisions == controller2's decisions (all fields) and the same stop."""
    traj_diff = dec_mism = 0
    examples = []
    n_dec = 0
    for rk, py in per_py.items():
        lr = per_lean.get(rk)
        n_dec += len(py["dec"])
        if lr is None:
            traj_diff += 1
            dec_mism += len(py["dec"])
            continue
        m = sum(1 for x, y in zip(lr["dec"], py["dec"]) if x != y) + abs(len(lr["dec"]) - len(py["dec"]))
        same = (m == 0 and lr["stop"] == py["stop"] and lr["stop_reason"] == py["stop_reason"]
                and lr["notifications"] == py["notifications"] and lr["changePlan"] == py["changePlan"]
                and lr["warn"] == py["warn"])
        dec_mism += m
        if not same:
            traj_diff += 1
            if len(examples) < 5:
                first = next((j for j, (x, y) in enumerate(zip(lr["dec"], py["dec"])) if x != y), None)
                examples.append({"row_key": rk, "lean_stop": lr["stop"], "py_stop": py["stop"],
                                 "first_differing_decision": None if first is None else
                                 {"lean": lr["dec"] [first], "python": py["dec"] [first]}})
    return {"trajectories": len(per_py), "trajectories_differing": traj_diff,
            "python_decisions": n_dec, "decision_mismatches": dec_mism, "examples": examples}


# --------------------------------------------------------------------------
# One pass over the trajectories
# --------------------------------------------------------------------------

def configs_from_improve() -> tuple:
    """The 18 declared candidates and the frozen primary through controller2 (improve.py's rows),
    and the selected configuration (out/IMPROVE_OPERATING_POINT.json)."""
    op = json.load(open(OP_JSON))
    sel = c2.Config2.from_dict(op["selected"] ["config"])
    imp = json.load(open(IMPROVE_JSON))
    names = [c["name"] for c in imp["declared_candidates"]] if isinstance(imp["declared_candidates"] [0], dict) \
        else list(imp["declared_candidates"])
    cfgs = []
    for n in [c2.PRIMARY_FROZEN.name] + names:
        row = imp["table"] ["rows"] [n]
        cfgs.append(c2.Config2.from_dict({k: row[k] for k in ("name", "k", "pool", "detect", "family", "sd", "R")}))
    if sel.name not in [c.name for c in cfgs]:
        cfgs.append(sel)
    return cfgs, sel


def one_pass(rows_iter, cfgs: list, sel: c2.Config2) -> tuple:
    """Returns (base records for scoring, {cfg name: [(row_key, lean lines)]}, {cfg name: {row_key: python}},
    standalone selected {row_key: python})."""
    recs = []
    order = {c.name: [] for c in cfgs}
    py = {c.name: {} for c in cfgs}
    py_alone = {}
    for row_key, steps in rows_iter:
        inp = Inputs()
        ctr = [Recorded(c) for c in cfgs]
        alone = Recorded(sel, standalone=True)
        for st in steps:                      # online: every controller sees the same prefix
            chk = inp.feed(st)
            for r in ctr:
                r.feed(st, chk)
            alone.feed(st, None)
        nat = {d: interned(inp.events, d) for d in DETECTS}
        for c, r in zip(cfgs, ctr):
            order[c.name].append((row_key, lean_lines(row_key, inp.events, c, nat[c.detect])))
            py[c.name] [row_key] = {"dec": r.dec, **r.summary()}
        py_alone[row_key] = {"dec": alone.dec, **alone.summary()}
        chars = [len(s.thought) + len(s.action or "") + len(s.obs or "") for s in steps]
        suffix = [0] * (len(chars) + 1)
        for i in range(len(chars) - 1, -1, -1):
            suffix[i] = suffix[i + 1] + chars[i]
        recs.append({"row_key": row_key, "last_step": len(steps) - 1,
                     "events": [[e["step_index"], e["kind"]] for e in metric.events(steps)],   # scoring only
                     "suffix_chars": suffix, "stops": {}, "changeplan_before_stop": {}, "counts": {}})
    return recs, order, py, py_alone


def lean_config(cfg: c2.Config2, order: list, work: str) -> tuple:
    pin = os.path.join(work, f"lean_in_{cfg.name}.jsonl")
    pout = os.path.join(work, f"lean_out_{cfg.name}.jsonl")
    with open(pin, "w") as f:
        f.write(json.dumps(header(cfg)) + "\n")
        for _, lines in order:
            for ln in lines:
                f.write(json.dumps(ln) + "\n")
    r = run_lean(pin, pout)
    lean = read_lean(pout, order, cfg) if r["returncode"] == 0 or os.path.getsize(pout) else None
    return r, lean, pin, pout


def run(args) -> dict:
    import pyarrow.parquet as pq
    if in_vault(args.dev) or in_vault(args.work):
        raise SystemExit("refusing a path inside the sealed vault")
    os.makedirs(args.work, exist_ok=True)
    t0 = time.monotonic()
    cfgs, sel = configs_from_improve()
    targets = {}

    def rows():
        n = 0
        pf = pq.ParquetFile(args.dev)
        for batch in pf.iter_batches(batch_size=500, columns=["row_key", "target", "trajectory"]):
            for row in batch.to_pylist():
                targets[row["row_key"]] = bool(row["target"])          # scoring only
                yield row["row_key"], parse.to_steps(row["trajectory"])
                n += 1
                if args.limit and n >= args.limit:
                    return

    recs, order, py, py_alone = one_pass(rows(), cfgs, sel)
    t_pass = time.monotonic() - t0
    out = {"version": VERSION, "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "input": {"dev_parquet": args.dev, "rows_read": len(recs), "limit": args.limit,
                     "sha256": sha256_file(args.dev) if not args.limit else None},
           "lean": {"bin": LEAN_BIN, "file": os.path.relpath(PILOT2_LEAN, LANE),
                    "sha256": sha256_file(PILOT2_LEAN)},
           "selected": sel.name, "configs": {}, "seconds_pass": round(t_pass, 1)}
    imp = json.load(open(IMPROVE_JSON))
    for cfg in cfgs:
        r, lean, pin, pout = lean_config(cfg, order[cfg.name], args.work)
        entry = {"lean_run": r, "input_file": os.path.relpath(pin, LANE), "output_file": os.path.relpath(pout, LANE)}
        if lean is None:
            entry["lean"] = None
            out["configs"] [cfg.name] = entry
            continue
        cmp_ = compare(lean["per_row"], py[cfg.name])
        entry.update({"lean_input_lines": lean["input_lines"], "lean_output_lines": lean["output_lines"],
                      "lean_decided": lean["decided"], "lean_after_stop": lean["after_stop"],
                      "lean_errors": lean["errors"], "lean_problems": lean["n_problems"],
                      "lean_problem_examples": lean["problems"] [:5], "lean_actions": lean["lean_actions"],
                      "compare_controller2": cmp_})
        if cfg.name == sel.name:
            entry["compare_controller2_standalone"] = compare(lean["per_row"], py_alone)
        # the table row from Lean's decisions (frozen gate.score) against out/IMPROVE.json
        for rec in recs:
            lr = lean["per_row"] [rec["row_key"]]
            rec["stops"] [cfg.name] = lr["stop"]
            rec["changeplan_before_stop"] [cfg.name] = lr["notifications"]
            rec["counts"] [cfg.name] = {"changePlan": lr["changePlan"], "warn": lr["warn"],
                                       gate.EXPLORE: lr["explore"], "stall_identical": lr["stall_identical"],
                                       "stall_new_failure": lr["stall_new_failure"]}
        row = gate.score(recs, targets, [cfg.name])["rows"] [cfg.name]
        if not args.limit:
            ref = imp["table"] ["rows"].get(cfg.name)
            diff = {k: (row[k], ref[k]) for k in SCORE_KEYS if ref is None or row[k] != ref.get(k)}
            entry["row_equals_IMPROVE_json"] = {"equal": not diff, "differences": diff}
        entry["row_from_lean"] = {k: row[k] for k in SCORE_KEYS}
        out["configs"] [cfg.name] = entry
    out["summary"] = {
        "configs": len(cfgs),
        "all_lean_runs_rc0": all(e["lean_run"] ["returncode"] == 0 for e in out["configs"].values()),
        "all_zero_mismatches": all(e.get("compare_controller2", {}).get("decision_mismatches") == 0
                                   and e.get("compare_controller2", {}).get("trajectories_differing") == 0
                                   and e.get("lean_problems") == 0 for e in out["configs"].values()),
        "selected_zero_mismatches_standalone": (out["configs"] [sel.name].get("compare_controller2_standalone", {})
                                                .get("decision_mismatches") == 0),
        "all_rows_equal_IMPROVE_json": None if args.limit else all(
            e.get("row_equals_IMPROVE_json", {}).get("equal") for e in out["configs"].values()),
    }
    out["seconds_total"] = round(time.monotonic() - t0, 1)
    return out


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def render(d: dict) -> str:
    sel = d["selected"]
    L = ["# LEAN_PILOT2 — controller2.py の判断を Lean (`lean/Pilot2.lean` の `Pilot2.step`) にさせた照合(開発用)", "",
         f"台本 `src/lean_pilot2.py`(版 `{d['version']}`)の出力 `out/LEAN_PILOT2_dev.json` から写した(手で書いていない)。"
         f"入力: 第 1 部の開発用 {d['input'] ['rows_read']:,} 件(`{d['input'] ['dev_parquet']}`)。"
         f"Lean のファイルの SHA-256 `{d['lean'] ['sha256'] [:16]}…`。", "",
         "| 設定 | Lean への入力行 | Lean が判断した行(止めた後) | controller2 の判断 | 判断の不一致 | 違った作業記録 | 表の行と IMPROVE.json |",
         "|---|---:|---:|---:|---:|---:|---|"]
    for name, e in d["configs"].items():
        cm = e.get("compare_controller2", {})
        eq = e.get("row_equals_IMPROVE_json", {}).get("equal")
        mark = "**" if name == sel else ""
        L.append(f"| {mark}`{name}`{mark} | {e.get('lean_input_lines', 0):,} | {e.get('lean_decided', 0):,}"
                 f"({e.get('lean_after_stop', 0):,}) | {cm.get('python_decisions', 0):,} | "
                 f"{cm.get('decision_mismatches')} | {cm.get('trajectories_differing')} | "
                 f"{'一致' if eq else ('—' if eq is None else '不一致')} |")
    s = d["summary"]
    es = d["configs"] [sel]
    L += ["", f"- 選ばれた設定 `{sel}`: 自前の読み取りで単独に動かした controller2 とも照合し、判断の不一致 "
              f"{es.get('compare_controller2_standalone', {}).get('decision_mismatches')}・違った作業記録 "
              f"{es.get('compare_controller2_standalone', {}).get('trajectories_differing')}。",
          f"- 全設定で Lean の終了コード 0: {s['all_lean_runs_rc0']}。全設定で不一致 0: {s['all_zero_mismatches']}。"
          f"表の行が IMPROVE.json と全項目一致: {s['all_rows_equal_IMPROVE_json']}。",
          f"- 比べた項目: 判断ごとに、歩・判断の前の枠の残り・判断の前の発火の数・判断(継続・探索・方針変更・完了・警告・停止)・理由・その歩の gate の答え。作業記録ごとに、停止の歩・理由・知らせの数。",
          f"- 時間: 読み取り {d['seconds_pass']} 秒、全体 {d['seconds_total']} 秒。"]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------
# Self-test (synthetic, no dataset)
# --------------------------------------------------------------------------

def selftest(work: str) -> None:
    os.makedirs(work, exist_ok=True)
    S = lambda i, a, o: parse.Step(i, "", a, o)  # noqa: E731
    tb = ("Traceback (most recent call last):\n  File \"reproduce.py\", line 3, in <module>\n"
          "    f()\nValueError: bad value {v}\n(Open file: n/a)\n(Current directory: /r)\nbash-$")
    err = "Your proposed edit has introduced new syntax error(s). Please read this error message carefully"
    steps = [
        S(0, "create reproduce.py", "[File: /r/reproduce.py]\nbash-$"),
        S(1, "python reproduce.py", tb.format(v="0x1")),
        S(2, "edit 1:1\nx\ny\nend_of_edit", err),
        S(3, "edit 1:1\nx\ny\nend_of_edit", err),
        S(4, "edit 1:1\nx\ny\nend_of_edit", err),
        S(5, "edit 1:1\nx\ny\nend_of_edit", err),
        S(6, "python reproduce.py", tb.format(v="0x2")),
        S(7, "python reproduce.py", tb.format(v="0x3")),
        S(8, "python reproduce.py", tb.format(v="0x4")),
        S(9, "submit", None),
    ]
    steps2 = [S(i, "python reproduce.py", tb.format(v=str(i % 2))) for i in range(6)]
    cfgs = [c2.PRIMARY_FROZEN, c2.Config2(2, "norm2", "none", 0), c2.Config2(3, "norm2", "none", 0),
            c2.Config2(2, "raw", "all", 1), c2.Config2(2, "raw", "rae", 2), c2.Config2(2, "raw", "all", 3),
            c2.Config2(2, "norm2", "rae", 3), c2.Config2(1, "norm2", "all", 2)]
    sel = c2.Config2(2, "norm2", "none", 0)
    recs, order, py, py_alone = one_pass([("t1", steps), ("t2", steps2), ("t3", steps[:7])], cfgs, sel)
    for cfg in cfgs:
        r, lean, _, _ = lean_config(cfg, order[cfg.name], work)
        assert r["returncode"] == 0, (cfg.name, r)
        assert lean["n_problems"] == 0, (cfg.name, lean["problems"])
        cm = compare(lean["per_row"], py[cfg.name])
        assert cm["decision_mismatches"] == 0 and cm["trajectories_differing"] == 0, (cfg.name, cm)
    # the expected stops of controller2's own self-test, now decided by Lean
    want = {"ident_k2_job_raw": None, "ident_k2_job_norm2": 8, "ident_k3_job_norm2": None,
            "ident_k2_job_raw+sd_all_R1": 4, "ident_k2_job_raw+sd_rae_R2": 5, "ident_k2_job_raw+sd_all_R3": None,
            "ident_k2_job_norm2+sd_rae_R3": 8}
    for name, stop in want.items():
        lean = read_lean(os.path.join(work, f"lean_out_{name}.jsonl"), order[name],
                         next(c for c in cfgs if c.name == name))
        assert lean["per_row"] ["t1"] ["stop"] == stop, (name, lean["per_row"] ["t1"] ["stop"])
    # negative control: Lean with k = 1 against controller2 with k = 2 must disagree
    bad = c2.Config2(1, "norm2", "none", 0)
    os.makedirs(os.path.join(work, "neg"), exist_ok=True)
    r, lean, _, _ = lean_config(bad, order[sel.name], os.path.join(work, "neg"))
    cm = compare(lean["per_row"], py[sel.name])
    assert cm["decision_mismatches"] > 0, cm
    # Lean refuses an invalid header and a firing without a signal
    for hdr, line in ((dict(c2.Config2(2, "norm2", "none", 0).as_dict(), R=1), None),
                      (c2.Config2(2, "norm2", "none", 0).as_dict(),
                       {"id": "x#0", "traj": "x", "step": 1, "call": None, "fired": "repeating_action_error"})):
        p_in, p_out = os.path.join(work, "refuse_in.jsonl"), os.path.join(work, "refuse_out.jsonl")
        with open(p_in, "w") as f:
            f.write(json.dumps({"config": hdr}) + "\n")
            if line:
                f.write(json.dumps(line) + "\n")
        rr = run_lean(p_in, p_out, timeout=600)
        assert rr["returncode"] == 1, (hdr, rr)
    print("lean_pilot2 selftest ok")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev")
    ap.add_argument("--out-json")
    ap.add_argument("--out-md")
    ap.add_argument("--work", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest(a.work)
        return 0
    d = run(a)
    if a.out_json:
        with open(a.out_json, "w") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
            f.write("\n")
    if a.out_md:
        with open(a.out_md, "w") as f:
            f.write(render(d))
    print(json.dumps(d["summary"], ensure_ascii=False))
    return 0 if d["summary"] ["all_zero_mismatches"] else 1


if __name__ == "__main__":
    sys.exit(main())
