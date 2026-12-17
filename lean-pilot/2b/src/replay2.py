#!/usr/bin/env python3
"""Lane B2 (#2 Lean Pilot, part 2): replay every row of spec B on ONE new test set in ONE pass.

Rows (one invocation per set, one pass over its trajectories, part 1's metric and scoring, the
same columns as part 1's out/test/REPLAY_test.json):
  primary        part 1's frozen primary   (2/out/OPERATING_POINT.json "primary", ident_k2_job_raw);
                 Lean decides through part 1's lean_gate path (2/lean/Gate.lean, `Ident.step`)
  secondary      part 1's frozen secondary (gate_k6_job_raw; 2/lean/Gate.lean, `Pilot.step`)
  improved       2b/out/IMPROVE_OPERATING_POINT.json "selected" (ident_k2_job_norm2), only when a
                 configuration was selected; Lean decides through 2b/lean/Pilot2.lean (`Pilot2.step`,
                 src/lean_pilot2.py); controller2.Controller2 runs in the same pass for the comparison
  stuck_a        StuckDetector (a), OpenHands V0 stuck.py @ 18365e0323d9 (base of the allowance)
  stuck_a_loose  StuckDetector (a''), sensitivity: shell results compared by command only
  step_cap       stop after part 1's dev-chosen step (42)
  no_control     never stops
Per set: allowance = StuckDetector (a) false stops + floor(n_resolved / 200) on THIS set; 2E line.
The frozen rows come from part 1's own functions (replay.replay_row, replay._lean_decide,
gate.score), imported read-only; parse.to_steps is wrapped with a one-entry identity cache so each
trajectory is parsed once and the frozen replay_row and the improved controller see the same steps.

Sets (sealed in the vault, each opened once):
  t2  <vault>/2b/sealed/t2.parquet   SWE-agent rows, the frozen reader (2/src/parse.py)
  t3  <vault>/2b/sealed/t3.parquet   OpenHands rows, src/parse_oh.py install("footer")

  test:    replay2.py --set t2 --freeze out/FREEZE2.json
           replay2.py --set t3 --freeze out/FREEZE2.json
           The parquet is opened only after every check below passes:
             * FREEZE2.json records the sha256 of every 2b/src/*.py, 2b/lean/*.lean,
               2b/out/IMPROVE.json, 2b/out/IMPROVE_OPERATING_POINT.json and of part 1's frozen
               files (2/src/*.py, 2/out/OPERATING_POINT.json, 2/lean/Gate.lean); the files on disk
               match (same sets, same bytes);
             * part 1's files also match part 1's own 2/out/FREEZE.json (part 1 unchanged);
             * FREEZE2.json names the same primary, secondary and improved configurations as the
               operating-point files;
             * <vault>/2b/TEST_RUNS.log has no line for this set (one run per set); a line that
               cannot be read or names no known set refuses every set (fail closed);
             * Lean answers a synthetic preflight as expected for all three Lean rows.
           A "start" line is appended before the parquet is opened, a "done" line after the outputs.
           Outputs: out/test/REPLAY2_<set>.json and .md, out/test/replay2_<set>.jsonl.gz,
           Lean input/output in work/replay2/test_<set>/.
  dry run: replay2.py --dry-run-dev [--freeze out/FREEZE2.json]
           The test code path (guards, preflight, start/done lines, one pass, Lean, outputs) on
           part 1's dev parquet (SWE reader) and on data/oh_dev.parquet (OpenHands reader). The
           freeze is the given one or a throw-away one, and the one-run log is a new file, both in
           a new work/replay2/dryrun/<time>/. Never touches the vault. Then checks that the frozen
           rows on SWE dev equal 2/out/REPLAY_dryrun_dev.json, the improved row equals
           out/IMPROVE_OPERATING_POINT.json's dev row, and the frozen Lean counts on OH-dev equal
           out/OH_LEAN_CHECK.json. Outputs: out/REPLAY2_dryrun_dev_{swe,oh}.{json,md},
           out/REPLAY2_dryrun_dev_CHECK.json.
  freeze:  replay2.py --write-freeze out/FREEZE2.json     (the commander's step)
  check:   replay2.py --selftest --scratch DIR            (guards on throw-away files; no Lean)
  smoke:   replay2.py --smoke N                           (first N rows of both dev sets, no guards)
"""
from __future__ import annotations

import argparse
import datetime
import glob
import gzip
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import parse_oh  # noqa: E402  (adds the frozen part-1 src to sys.path; installs nothing at import)
import controller2 as c2  # noqa: E402
import lean_pilot2 as lp2  # noqa: E402
import gate  # noqa: E402  (frozen, read-only)
import lean_gate  # noqa: E402  (frozen, read-only)
import metric  # noqa: E402  (frozen, read-only)
import parse  # noqa: E402  (frozen, read-only)
import replay  # noqa: E402  (frozen, read-only)

REPLAY2_VERSION = "replay2-2026-12-17"
LANE = os.path.dirname(_HERE)                                        # research/ideas/2b
PART1 = os.path.normpath(os.path.join(LANE, "..", "2"))              # research/ideas/2 (frozen)
VAULT_ROOT = os.path.abspath(os.environ.get("VAULT_ROOT", "vault"))
VAULT = os.path.join(VAULT_ROOT, "2b")
TEST_LOG = os.path.join(VAULT, "TEST_RUNS.log")
SETS = {"t2": {"parquet": os.path.join(VAULT, "sealed", "t2.parquet"), "reader": "swe"},
        "t3": {"parquet": os.path.join(VAULT, "sealed", "t3.parquet"), "reader": "oh"}}
DEV_SETS = {"dryrun_dev_swe": {"parquet": os.path.join(PART1, "data", "dev", "trajs.parquet"), "reader": "swe"},
            "dryrun_dev_oh": {"parquet": os.path.join(LANE, "data", "oh_dev.parquet"), "reader": "oh"}}
OH_CD_MODE = "footer"
PART1_DRYRUN = os.path.join(PART1, "out", "REPLAY_dryrun_dev.json")
OH_LEAN_CHECK = os.path.join(LANE, "out", "OH_LEAN_CHECK.json")
ROLES = ("primary", "secondary")
PY = replay.PY_PREFIX                       # "python:" — the Python controllers, comparison only
NO_CONTROL, STUCK_LOOSE = replay.NO_CONTROL, replay.STUCK_LOOSE
MUST = ("2b/out/IMPROVE.json", "2b/out/IMPROVE_OPERATING_POINT.json", "2b/lean/Pilot2.lean",
        "2/out/OPERATING_POINT.json", "2/lean/Gate.lean")


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _sha(path: str) -> str:
    return gate.sha256_file(path)


# --------------------------------------------------------------------------
# Reader: the frozen SWE-agent parse.to_steps, or the OpenHands adapter installed on it,
# wrapped with a one-entry identity cache (each trajectory is parsed once per pass)
# --------------------------------------------------------------------------

_FROZEN_TO_STEPS = parse.to_steps            # captured at import, before any install


class _Memo:
    def __init__(self, fn):
        self.fn, self.key, self.val, self.calls, self.hits = fn, None, None, 0, 0

    def __call__(self, trajectory):
        self.calls += 1
        if self.key is not None and trajectory is self.key:
            self.hits += 1
            return self.val
        self.key = self.val = None
        val = self.fn(trajectory)
        self.key, self.val = trajectory, val
        return val


def set_reader(reader: str) -> _Memo:
    if reader == "swe":
        parse.to_steps = _FROZEN_TO_STEPS
    elif reader == "oh":
        parse_oh.install(OH_CD_MODE)          # OpenHands messages -> adapter; SWE-agent -> frozen function
    else:
        raise ValueError(reader)
    m = _Memo(parse.to_steps)
    parse.to_steps = m
    return m


def reader_info(reader: str) -> str:
    if reader == "swe":
        return "frozen 2/src/parse.py to_steps (SWE-agent)"
    return f"src/parse_oh.py {parse_oh.ADAPTER_VERSION} (OpenHands), cd_mode {OH_CD_MODE}, installed on the frozen parse.to_steps"


# --------------------------------------------------------------------------
# Freeze, operating points, one-run-per-set guard (paths are parameters for the self-test)
# --------------------------------------------------------------------------

def layout(lane: str = LANE, part1: str = PART1) -> dict:
    return {"lane": lane, "part1": part1,
            "op1": os.path.join(part1, "out", "OPERATING_POINT.json"),
            "op2": os.path.join(lane, "out", "IMPROVE_OPERATING_POINT.json"),
            "part1_freeze": os.path.join(part1, "out", "FREEZE.json")}


def frozen_files(L: dict) -> dict:
    f = {}
    for p in sorted(glob.glob(os.path.join(L["lane"], "src", "*.py"))):
        f[f"2b/src/{os.path.basename(p)}"] = p
    for p in sorted(glob.glob(os.path.join(L["lane"], "lean", "*.lean"))):
        f[f"2b/lean/{os.path.basename(p)}"] = p
    f["2b/out/IMPROVE.json"] = os.path.join(L["lane"], "out", "IMPROVE.json")
    f["2b/out/IMPROVE_OPERATING_POINT.json"] = L["op2"]
    for p in sorted(glob.glob(os.path.join(L["part1"], "src", "*.py"))):
        f[f"2/src/{os.path.basename(p)}"] = p
    f["2/out/OPERATING_POINT.json"] = L["op1"]
    f["2/lean/Gate.lean"] = os.path.join(L["part1"], "lean", "Gate.lean")
    return f


def manifest(L: dict) -> dict:
    return {k: (_sha(p) if os.path.isfile(p) else "missing") for k, p in frozen_files(L).items()}


def op_names2(L: dict) -> dict:
    op1, op2 = json.load(open(L["op1"])), json.load(open(L["op2"]))
    sel = op2.get("selected")
    return {"primary": op1["primary"] ["config"] ["name"], "secondary": op1["secondary"] ["config"] ["name"],
            "improved": None if not sel else sel["config"] ["name"]}


def load_improved(L: dict):
    """controller2.Config2 of the selected configuration, or None when none qualified."""
    op2 = json.load(open(L["op2"]))
    sel = op2.get("selected")
    if not sel:
        if op2.get("outcome") != "none qualifies":
            raise ValueError(f"no selected configuration but outcome {op2.get('outcome')!r}")
        return None
    cfg = c2.Config2.from_dict(sel["config"])
    if op2.get("outcome") != cfg.name:
        raise ValueError(f"outcome {op2.get('outcome')!r} != selected {cfg.name}")
    return cfg


def write_freeze2(path: str, L: dict) -> dict:
    d = {"created": _now(), "version": REPLAY2_VERSION, "operating_point": op_names2(L), "files": manifest(L)}
    with open(path, "w") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    return d


def verify_freeze2(freeze_path: str, L: dict) -> list:
    try:
        rec = json.load(open(freeze_path))["files"]
    except Exception as e:  # noqa: BLE001
        return [f"cannot read freeze file: {e}"]
    if not isinstance(rec, dict):
        return ["cannot read freeze file: 'files' is not an object"]
    now = manifest(L)
    probs = [f"freeze does not record {m}" for m in MUST if m not in rec]
    probs += [f"missing on disk: {k}" for k, v in now.items() if v == "missing"]
    for k in sorted(set(rec) | set(now)):
        if k not in rec:
            probs.append(f"not in freeze: {k}")
        elif k not in now:
            probs.append(f"missing on disk: {k}")
        elif rec[k] != now[k] and now[k] != "missing":
            probs.append(f"sha256 differs: {k}")
    return probs


def part1_consistency(L: dict) -> list:
    """Part 1's files on disk must equal part 1's own FREEZE.json (the frozen first part)."""
    try:
        rec = json.load(open(L["part1_freeze"]))["files"]
    except Exception as e:  # noqa: BLE001
        return [f"cannot read part 1's FREEZE.json: {e}"]
    now = {k[len("2/"):]: v for k, v in manifest(L).items() if k.startswith("2/")}
    return [f"part 1 differs from its FREEZE.json: {k}" for k in sorted(set(rec) | set(now)) if rec.get(k) != now.get(k)]


def guard_test2(freeze_path: str, L: dict, log_path: str, set_name: str, known_sets: tuple) -> list:
    if set_name not in known_sets:
        return [f"unknown set {set_name!r}"]
    probs = verify_freeze2(freeze_path, L)
    if probs:
        return probs
    probs = part1_consistency(L)
    if probs:
        return probs
    try:
        frozen = json.load(open(freeze_path)).get("operating_point")
        names = op_names2(L)
    except Exception as e:  # noqa: BLE001
        return [f"cannot read the operating points: {e}"]
    if frozen != names:
        probs.append(f"freeze names {frozen!r}, the operating-point files name {names!r}")
    for r in ROLES:
        if names.get(r) not in gate.CONFIG_BY_NAME:
            probs.append(f"unknown configuration ({r}): {names.get(r)}")
    try:
        imp = load_improved(L)
        if (imp.name if imp else None) != names.get("improved"):
            probs.append("improved configuration does not match its name")
    except Exception as e:  # noqa: BLE001
        probs.append(f"improved configuration: {e}")
    if probs:
        return probs
    try:
        prev = replay.read_log(log_path)
    except Exception as e:  # noqa: BLE001  (an unreadable log must not open a test set)
        return [f"refused: cannot read {log_path}: {type(e).__name__}: {e}"]
    bad = [e for e in prev if not isinstance(e, dict) or "unparsed" in e or e.get("set") not in known_sets]
    same = [e for e in prev if isinstance(e, dict) and e.get("set") == set_name]
    if bad:
        probs.append(f"refused: {len(bad)} unreadable line(s) or line(s) without a known set in {log_path} "
                     "(every set is refused: fail closed)")
    if same:
        probs.append(f"refused: {len(same)} earlier line(s) for set {set_name} in {log_path}; each set is used once")
    return probs


# --------------------------------------------------------------------------
# Lean preflight of the improved row (Pilot2.lean) on synthetic trajectories
# --------------------------------------------------------------------------

def _synthetic() -> list:
    S = lambda i, a, o: parse.Step(i, "", a, o)  # noqa: E731
    tb = ("Traceback (most recent call last):\n  File \"reproduce.py\", line 3, in <module>\n"
          "    f()\nValueError: bad value {v}\n(Open file: n/a)\n(Current directory: /r)\nbash-$")
    err = "Your proposed edit has introduced new syntax error(s). Please read this error message carefully"
    p1 = [S(0, "create reproduce.py", "[File: /r/reproduce.py]\nbash-$"), S(1, "python reproduce.py", tb.format(v="0x1"))]
    p1 += [S(i, "edit 1:1\nx\ny\nend_of_edit", err) for i in range(2, 6)]
    p1 += [S(i, "python reproduce.py", tb.format(v=f"0x{i - 4}")) for i in range(6, 9)] + [S(9, "submit", None)]
    p2 = [S(i, "python reproduce.py", tb.format(v=str(i % 2))) for i in range(6)]
    return [("p1", p1), ("p2", p2), ("p3", p1[:7])]


# expected stops, written by hand from the gate (norm2 ids: 0x.. and digits are one id; k = 2)
PILOT2_PREFLIGHT_WANT = {"ident_k2_job_norm2": {"p1": 8, "p2": 3, "p3": None}}


def pilot2_preflight(cfg, scratch_dir: str) -> list:
    if cfg.name not in PILOT2_PREFLIGHT_WANT:
        return [f"pilot2 preflight: no expected answers for {cfg.name}"]
    os.makedirs(scratch_dir, exist_ok=True)
    order, py = [], {}
    for rk, steps in _synthetic():
        inp, rc = lp2.Inputs(), lp2.Recorded(cfg)
        for st in steps:
            rc.feed(st, inp.feed(st))
        order.append((rk, lp2.lean_lines(rk, inp.events, cfg, lp2.interned(inp.events, cfg.detect))))
        py[rk] = {"dec": rc.dec, **rc.summary()}
    try:
        r, lean, _, _ = lp2.lean_config(cfg, order, scratch_dir)
    except Exception as e:  # noqa: BLE001
        return [f"pilot2 preflight failed: {type(e).__name__}: {e}"]
    if r["returncode"] != 0 or lean is None or lean["n_problems"]:
        return [f"pilot2 preflight: exit {r['returncode']}, problems {None if lean is None else lean['problems']}"]
    cm = lp2.compare(lean["per_row"], py)
    got = {rk: lean["per_row"] [rk] ["stop"] for rk in PILOT2_PREFLIGHT_WANT[cfg.name]}
    if cm["decision_mismatches"] or cm["trajectories_differing"] or got != PILOT2_PREFLIGHT_WANT[cfg.name]:
        return [f"pilot2 preflight: unexpected stops {got} or mismatches {cm}"]
    return []


# --------------------------------------------------------------------------
# One pass, every row
# --------------------------------------------------------------------------

def lean_decide_pilot2(recs: list, order: list, py: dict, cfg, lean_in: str, lean_out: str) -> dict:
    """Pilot2.lean decides the improved row; the row starts as controller2's and Lean's decisions
    replace it when Lean answers every line without a problem (as part 1's replay._lean_decide)."""
    pk = PY + cfg.name
    for r in recs:
        r["stops"] [cfg.name] = r["stops"] [pk]
        r["changeplan_before_stop"] [cfg.name] = r["changeplan_before_stop"] [pk]
        r["counts"] [cfg.name] = r["counts"] [pk]
    lc = {"decided_by": "python (lean failed)", "lean_bin": lp2.LEAN_BIN,
          "lean_file": os.path.relpath(lp2.PILOT2_LEAN, LANE), "lean_file_sha256": _sha(lp2.PILOT2_LEAN),
          "input": os.path.relpath(lean_in, LANE), "output": os.path.relpath(lean_out, LANE),
          "calls": None, "mismatches": None, "errors": None}
    try:
        with open(lean_in, "w") as f:
            f.write(json.dumps(lp2.header(cfg)) + "\n")
            for _, lines in order:
                for ln in lines:
                    f.write(json.dumps(ln) + "\n")
        lr = lp2.run_lean(lean_in, lean_out)
        lc.update(returncode=lr["returncode"], seconds_lean=lr["seconds"], stderr_tail=lr["stderr_tail"] [-500:])
        ap = lp2.read_lean(lean_out, order, cfg)
    except Exception as e:  # noqa: BLE001  (a failed Lean run must not lose the replay outputs)
        lc["error"] = f"{type(e).__name__}: {e}"
        return lc
    lc.update(input_calls=ap["input_lines"], output_lines=ap["output_lines"], after_stop=ap["after_stop"],
              errors=ap["errors"], lean_actions=ap["lean_actions"], n_problems=ap["n_problems"],
              problems=ap["problems"], calls=ap["decided"])
    if lr["returncode"] == 0 and ap["n_problems"] == 0:
        for r in recs:
            x = ap["per_row"] [r["row_key"]]
            r["stops"] [cfg.name] = x["stop"]
            r["changeplan_before_stop"] [cfg.name] = x["notifications"]
            r["counts"] [cfg.name] = {"changePlan": x["changePlan"], "warn": x["warn"], gate.EXPLORE: x["explore"],
                                     "stall_identical": x["stall_identical"], "stall_new_failure": x["stall_new_failure"]}
        lc["decided_by"] = "lean"
    cm = lp2.compare(ap["per_row"], py)
    lc.update(python_calls=cm["python_decisions"], mismatches=cm["decision_mismatches"],
              trajectories_differing=cm["trajectories_differing"], differing_examples=cm["examples"])
    return lc


def run_all2(set_name: str, reader: str, parquet: str, ops: dict, imp, out_json: str, out_md: str,
             out_traj: str, lean_dir: str, freeze_info: dict = None, limit: int = 0, extra: dict = None) -> dict:
    import pyarrow.parquet as pq
    memo = set_reader(reader)
    os.makedirs(lean_dir, exist_ok=True)
    cfgs = [ops[r] for r in ROLES]
    cap = ops.get("cap")
    recs, targets = [], {}
    order = {c.name: [] for c in cfgs}
    imp_order, imp_py = [], {}
    lean_in = {c.name: os.path.join(lean_dir, f"lean_in_{set_name}_{c.name}.jsonl") for c in cfgs}
    if imp is not None:
        lean_in[imp.name] = os.path.join(lean_dir, f"lean_in_{set_name}_{imp.name}.jsonl")
    lean_out = {n: p[:-len(".jsonl")] + ".lean_out.jsonl" for n, p in lean_in.items()}
    if reader == "oh":
        cols, bs = ["trajectory_id", "repo", "resolved", "trajectory"], 200
    else:
        cols, bs = ["row_key", "repo", "target", "trajectory"], 500
    t0 = time.monotonic()
    fins = {c.name: open(lean_in[c.name], "w") for c in cfgs}
    try:
        for c in cfgs:
            fins[c.name].write(json.dumps(lean_gate.header(c)) + "\n")
        done = 0
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=bs, columns=cols):
            for raw in batch.to_pylist():
                row = parse_oh.oh_row_to_replay_row(raw) if reader == "oh" else raw
                rk = row["row_key"]
                targets[rk] = bool(row["target"])                 # scoring only
                rec = replay.replay_row(row, cfgs, cap)           # frozen; parses the trajectory (memo)
                calls = rec.pop("lean_calls")
                for c in cfgs:
                    for line in lean_gate.input_lines(rk, calls[c.name]):
                        fins[c.name].write(line + "\n")
                    order[c.name].append((rk, calls[c.name]))
                if imp is not None:
                    steps = parse.to_steps(row["trajectory"])     # memo hit: the steps replay_row read
                    inp, rc = lp2.Inputs(), lp2.Recorded(imp)
                    for st in steps:                              # online, as lean_pilot2.one_pass
                        rc.feed(st, inp.feed(st))
                    imp_order.append((rk, lp2.lean_lines(rk, inp.events, imp, lp2.interned(inp.events, imp.detect))))
                    imp_py[rk] = {"dec": rc.dec, **rc.summary()}
                    k = rc.c
                    rec["stops"] [PY + imp.name] = k.stop
                    rec["changeplan_before_stop"] [PY + imp.name] = k.notifications
                    rec["counts"] [PY + imp.name] = {"changePlan": k.n_changeplan, "warn": k.n_warn,
                                                    gate.EXPLORE: k.gs.counts[gate.EXPLORE],
                                                    "stall_identical": k.gs.counts["stall_identical"],
                                                    "stall_new_failure": k.gs.counts["stall_new_failure"]}
                recs.append(rec)
                done += 1
                if limit and done >= limit:
                    break
            if limit and done >= limit:
                break
    finally:
        for f in fins.values():
            f.close()
    timing = {"seconds_parse_and_write": round(time.monotonic() - t0, 2)}
    lcs = {}
    for c in cfgs:
        lcs[c.name] = replay._lean_decide(recs, order[c.name], c, lean_in[c.name], lean_out[c.name])
        timing[f"seconds_lean_{c.name}"] = lcs[c.name].pop("seconds_lean", None)
    if imp is not None:
        lcs[imp.name] = lean_decide_pilot2(recs, imp_order, imp_py, imp, lean_in[imp.name], lean_out[imp.name])
        timing[f"seconds_lean_{imp.name}"] = lcs[imp.name].pop("seconds_lean", None)
    comparators = [NO_CONTROL, gate.STUCK, STUCK_LOOSE] + ([gate.STEP_CAP] if cap is not None else [])
    lean_rows = [c.name for c in cfgs] + ([imp.name] if imp is not None else [])
    table = gate.score(recs, targets, comparators + lean_rows + [PY + n for n in lean_rows])
    py_rows = {n: table["rows"].pop(PY + n) for n in lean_rows}

    def _strip(r):
        return {k: v for k, v in r.items() if k not in ("name", "k", "pool", "detect", "family")}
    for n in lean_rows:
        lc = lcs[n]
        lc["table_equal_python"] = (_strip(table["rows"] [n]) == _strip(py_rows[n])) if lc["decided_by"] == "lean" else None
        lc["all_equal"] = (lc["decided_by"] == "lean" and lc["table_equal_python"] and lc["mismatches"] == 0
                           and lc["trajectories_differing"] == 0)
    if imp is not None:
        table["rows"] [imp.name].update({k: v for k, v in imp.as_dict().items() if k != "name"})
    rows = table["rows"]
    st = rows[gate.STUCK]
    allowance = st["false_stops"] + table["n_resolved"] // 200
    summary = {}
    for n in comparators + lean_rows:
        r = rows[n]
        summary[n] = {"E_M1+M2": r["E_M1+M2"], "false_stops": r["false_stops"],
                      "ratio_vs_stuck_a": round(r["E_M1+M2"] / st["E_M1+M2"], 4) if st["E_M1+M2"] else None,
                      "within_allowance": r["false_stops"] <= allowance,
                      "reaches_twoE": r["E_M1+M2"] >= 2 * st["E_M1+M2"],
                      "steps_after_stop_unresolved": r["steps_after_stop_unresolved"],
                      "steps_after_ratio_vs_stuck_a": round(r["steps_after_stop_unresolved"] / st["steps_after_stop_unresolved"], 4)
                      if st["steps_after_stop_unresolved"] else None,
                      "steps_after_at_least_stuck_a": r["steps_after_stop_unresolved"] >= st["steps_after_stop_unresolved"]}
    for n in lean_rows:
        summary[n] ["passes_part1_lines"] = summary[n] ["within_allowance"] and summary[n] ["reaches_twoE"]
    ops_d = {r: ops[r].as_dict() for r in ROLES}
    ops_d["improved"] = None if imp is None else imp.as_dict()
    d = {
        "version": REPLAY2_VERSION,
        "set": set_name,
        "side": "test" if set_name in SETS else "dry_run" if set_name in DEV_SETS else "smoke",
        "reader": reader_info(reader),
        "rows_order": comparators + lean_rows,
        "operating_points": ops_d,
        "step_cap": cap,
        "gate_version": gate.GATE_VERSION,
        "gate_ident_version": gate.GATE_IDENT_VERSION,
        "metric_version": metric.METRIC_VERSION,
        "controller2_version": c2.CONTROLLER2_VERSION,
        "lean_pilot2_version": lp2.VERSION,
        "comparator_versions": {gate.STUCK: "openhands/controller/stuck.py @ 18365e0323d9, command/text",
                                STUCK_LOOSE: "same, command/loose (shell results compared by command only)"},
        "input": {"parquet": f"<vault>/2b/sealed/{set_name}.parquet" if set_name in SETS else os.path.relpath(parquet, LANE),
                  "rows_read": len(recs), "limit": limit, "sha256": None if limit else _sha(parquet)},
        "freeze": freeze_info,
        "table": table,
        "allowance_rule": "StuckDetector (a) false stops on this set + floor(n_resolved / 200)",
        "allowance_false_stops": allowance,
        "twoE": 2 * st["E_M1+M2"],
        "summary": summary,
        "decided_by": {n: lcs[n] ["decided_by"] for n in lean_rows},
        "lean_check": lcs,
        "python_path": {"note": "the Python controllers (gate.GateState; controller2.Controller2 for the improved row) "
                                "on the same inputs; comparison only", "rows": py_rows},
        "parse_once": {"to_steps_calls": memo.calls, "cache_hits": memo.hits},
    }
    if extra:
        d.update(extra)
    with open(out_json, "w") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    with open(out_md, "w") as f:
        f.write(render2(d))
    with gzip.open(out_traj, "wt") as f:
        for r in recs:
            x = {"row_key": r["row_key"], "repo": r["repo"], "last_step": r["last_step"],
                 "target_scoring_only": targets[r["row_key"]], "events": r["events"],
                 "stops": {n: r["stops"] [n] for n in comparators + lean_rows},
                 "stops_python": {n: r["stops"] [PY + n] for n in lean_rows},
                 "changeplan_before_stop": {n: r["changeplan_before_stop"] [n] for n in lean_rows},
                 "counts": {n: r["counts"] [n] for n in lean_rows}}
            if any(lcs[n] ["decided_by"] != "lean" for n in lean_rows):
                x["suffix_chars"] = r["suffix_chars"]
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    d["timing"] = timing
    return d


def render2(d: dict) -> str:
    t = d["table"]
    rows = t["rows"]
    st = rows[gate.STUCK]
    den = t["denominator_unresolved_events"]
    f, p = gate._f, gate._pct
    set_ja = {"t2": "試験 T2(SWE-agent。未使用の束 3〜5 番から、第 1 部の開発用のリポジトリを除いたもの)",
              "t3": "試験 T3(OpenHands の作業記録。リポジトリ単位で分けて封印した側)",
              "dryrun_dev_swe": "予行: 第 1 部の開発用(SWE-agent)で試験の経路を通した",
              "dryrun_dev_oh": "予行: OH-dev(OpenHands、形式合わせ用)で試験の経路を通した"}.get(d["set"], d["set"])
    ops = d["operating_points"]
    L = [f"# REPLAY2 — 凍結した主・副、改善版、比較相手の再生({set_ja})", "",
         f"台本 `src/replay2.py`(版 `{d['version']}`)の出力。読み取り: {d['reader']}。",
         f"- 入力: `{d['input'] ['parquet']}`({f(t['n_trajectories'])} 件、解決 {f(t['n_resolved'])} 件・未解決 {f(t['n_unresolved'])} 件)"
         + (f"、SHA-256 `{d['input'] ['sha256'] [:16]}…`" if d["input"].get("sha256") else ""),
         f"- 主: `{ops['primary'] ['name']}`、副: `{ops['secondary'] ['name']}`(どちらも第 1 部で凍結、`2/lean/Gate.lean` が判断)。"
         + (f"改善版: `{ops['improved'] ['name']}`(開発用で選んだ。`lean/Pilot2.lean` が判断)。" if ops.get("improved") else "改善版: なし(選び方を満たす設定が無かった)。")]
    if d.get("freeze"):
        L.append(f"- 凍結: `{d['freeze'] ['path']}`(SHA-256 `{d['freeze'] ['sha256'] [:16]}…`)。台本・動かす点・Lean のファイルが凍結と一致することを確かめてから読んだ")
    L.append(f"- 許容(この資料で計算): (a) の誤停止 {f(st['false_stops'])} 件 + ⌊{f(t['n_resolved'])}/200⌋ = {f(d['allowance_false_stops'])} 件。2E = {f(d['twoE'])} 回")
    L += ["", f"分母(未解決の事象の全件): M1 {f(den['M1'])}、M2 {f(den['M2'])}、M1+M2 {f(den['M1+M2'])}。", "",
          "| 止め方 | E(M1) | E(M2) | E(M1+M2) | 分母に対する割合 | (a) に対する倍率 | 誤停止 | 許容内 | 誤停止率 | 全件での成功率の低下 | 止めた未解決 | 止めた後の歩数 | (a) に対する歩数の倍率 | 止めた後の文字数 | トークンの見積もり | 知らせ(解決) | 知らせの率 |",
          "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {NO_CONTROL: "制御なし", gate.STUCK: "StuckDetector (a) 完全一致の検出【基準】",
              STUCK_LOOSE: "StuckDetector (a'') 感度: シェルの結果をコマンドだけで比べる",
              gate.STEP_CAP: f"歩数の上限だけ(歩 {d.get('step_cap')} の後で止める。上限は第 1 部の開発用で選んだ)",
              ops["primary"] ["name"]: f"**主: `{ops['primary'] ['name']}`(凍結。Lean が判断)**",
              ops["secondary"] ["name"]: f"副: `{ops['secondary'] ['name']}`(凍結。issue の gate のまま。Lean が判断)"}
    if ops.get("improved"):
        labels[ops["improved"] ["name"]] = f"**改善版: `{ops['improved'] ['name']}`(Lean が判断)**"
    for n in d["rows_order"]:
        r = rows[n]
        ratio = f"{r['E_M1+M2'] / st['E_M1+M2']:.2f}" if st["E_M1+M2"] else "—"
        sratio = f"{r['steps_after_stop_unresolved'] / st['steps_after_stop_unresolved']:.2f}" if st["steps_after_stop_unresolved"] else "—"
        within = "(基準)" if n == gate.STUCK else ("はい" if r["false_stops"] <= d["allowance_false_stops"] else "いいえ")
        L.append(f"| {labels[n]} | {f(r['E_M1'])} | {f(r['E_M2'])} | {f(r['E_M1+M2'])} | {p(r['E_M1+M2_share'])} | {ratio} | {f(r['false_stops'])} | {within} | "
                 f"{gate._pct2(r['false_stop_rate'])} | {gate._pct2(r['success_rate_drop_all_trajectories'])} | {f(r['stopped_unresolved'])} | "
                 f"{f(r['steps_after_stop_unresolved'])} | {sratio} | {f(r['chars_after_stop_unresolved'])} | {f(r['tokens_est_after_stop_unresolved'])} | "
                 f"{f(r['changeplan_resolved_trajectories'])} | {p(r['changeplan_resolved_rate'])} |")
    L += ["", "E は「未解決の作業記録で、最初に止めた歩より後に起きた M1・M2 の事象の数」(止めるきっかけの検査は含めない)。"
          "誤停止は「最後に解決した作業記録を、最後の歩より前で止めた件数」。止めた後の歩数は、未解決の作業記録で止めた歩より後に残っていた歩数(省けた見込みで、実測の節約ではない)。", ""]
    s = d["summary"]
    heads = {ops["primary"] ["name"]: "主", ops["secondary"] ["name"]: "副"}
    if ops.get("improved"):
        heads[ops["improved"] ["name"]] = "改善版"
    for n, head in heads.items():
        x = s[n]
        yn = lambda b: "はい" if b else "いいえ"  # noqa: E731
        line = (f"- 判定 {head} `{n}`: E {f(x['E_M1+M2'])}((a) の {x['ratio_vs_stuck_a']} 倍)→ 2 倍に届くか {yn(x['reaches_twoE'])}。"
                f"誤停止 {f(x['false_stops'])} 件 → 許容 {f(d['allowance_false_stops'])} 件の内か {yn(x['within_allowance'])}。")
        if head == "改善版":
            line += f"止めた後の歩数 {f(x['steps_after_stop_unresolved'])}((a) の {x['steps_after_ratio_vs_stuck_a']} 倍)→ StuckDetector 以上か {yn(x['steps_after_at_least_stuck_a'])}。"
        L.append(line)
    L.append("")
    for n, head in heads.items():
        lc = d["lean_check"] [n]
        lf = lc.get("gate_lean") or lc.get("lean_file")
        if lc.get("decided_by") != "lean":
            why = lc.get("error") or f"終了コード {lc.get('returncode')}、問題 {f(lc.get('n_problems') or 0)} 件"
            L.append(f"- {head} `{n}`: **Lean の経路が失敗した({why})。この行は Python の制御の判断で、Lean の判断ではない。**")
        else:
            L.append(f"- {head} `{n}`: 行は `{lf}` の制御が判断した結果から作った。入力 {f(lc['input_calls'])} 行のうち、Lean が判断したのは {f(lc['calls'])} 行"
                     f"(止めた後の {f(lc['after_stop'])} 行は判断なし)。読めない行 {f(lc['errors'])}。Lean の判断の内訳: "
                     + ", ".join(f"{k} {f(v)}" for k, v in sorted(lc["lean_actions"].items())) + "。")
        if lc.get("mismatches") is not None:
            L.append(f"  Python の制御との突き合わせ: 違った作業記録 {f(lc['trajectories_differing'])} 件、判断の不一致 {f(lc['mismatches'])} 回"
                     f"(Python の判断 {f(lc['python_calls'])} 回)。表の行は"
                     + ("全項目で一致した。" if lc.get("table_equal_python")
                        else "比べていない(Lean の経路が失敗したため)。" if lc.get("table_equal_python") is None
                        else "**一致しない**(JSON の `python_path.rows` を参照)。"))
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------
# The test code path (also run by --dry-run-dev on the two dev parquets)
# --------------------------------------------------------------------------

def test_path2(set_name: str, freeze_path: str, log_path: str, out_json: str, out_md: str, out_traj: str,
               lean_dir: str, preflight_dir: str, L: dict = None) -> tuple:
    L = L or layout()
    known = tuple(SETS) if set_name in SETS else tuple(DEV_SETS)
    spec = (SETS if set_name in SETS else DEV_SETS).get(set_name)
    probs = guard_test2(freeze_path, L, log_path, set_name, known)
    if probs:
        print("refused:\n  " + "\n  ".join(probs), file=sys.stderr)
        return 2, None
    if set_name in DEV_SETS and replay.in_vault(spec["parquet"], roots=(VAULT_ROOT,)):
        print("refused: a dev parquet resolves into the vault", file=sys.stderr)
        return 2, None
    if not os.path.isfile(spec["parquet"]):          # a stat only; the set is not opened
        print(f"refused (the set was not opened): no file {spec['parquet']}", file=sys.stderr)
        return 2, None
    ops = replay.load_op(L["op1"])
    imp = load_improved(L)
    for r in ROLES:          # Lean must answer synthetic calls as expected before the set is opened
        probs = lean_gate.preflight(ops[r], preflight_dir, lean_gate.LEAN_BIN, lean_gate.GATE_LEAN)
        if probs:
            print("refused (the set was not opened):\n  " + "\n  ".join(probs), file=sys.stderr)
            return 2, None
    if imp is not None:
        probs = pilot2_preflight(imp, os.path.join(preflight_dir, "pilot2"))
        if probs:
            print("refused (the set was not opened):\n  " + "\n  ".join(probs), file=sys.stderr)
            return 2, None
    freeze_info = {"path": os.path.abspath(freeze_path), "sha256": _sha(freeze_path)}
    names = op_names2(L)
    other = [e for e in replay.read_log(log_path) if isinstance(e, dict) and e.get("set") != set_name]
    other_info = [{"set": e.get("set"), "status": e.get("status"), "time": e.get("time"),
                   "same_freeze": e.get("freeze_sha256") == freeze_info["sha256"]} for e in other]
    if any(not x["same_freeze"] for x in other_info):
        print("warning: the other set ran with a different freeze (recorded in the output)", file=sys.stderr)
    replay.append_log(log_path, {"time": _now(), "set": set_name, "config": names, "status": "start",
                                 "freeze_sha256": freeze_info["sha256"]})
    d = run_all2(set_name, spec["reader"], spec["parquet"], ops, imp, out_json, out_md, out_traj, lean_dir,
                 freeze_info, extra={"other_set_runs": other_info})
    replay.append_log(log_path, {"time": _now(), "set": set_name, "config": names, "status": "done",
                                 "freeze_sha256": freeze_info["sha256"], "out_json": out_json,
                                 "rows_read": d["input"] ["rows_read"]})
    return 0, d


# --------------------------------------------------------------------------
# Dry-run checks against the recorded dev results
# --------------------------------------------------------------------------

LC_KEYS = ("decided_by", "gate_lean_sha256", "calls", "mismatches", "errors", "returncode", "input_calls",
           "output_lines", "after_stop", "lean_actions", "n_problems", "python_calls", "trajectories_differing",
           "table_equal_python", "all_equal")


def check_part1(d: dict, ref_path: str = PART1_DRYRUN) -> dict:
    """The frozen rows on SWE dev against part 1's out/REPLAY_dryrun_dev.json (exact)."""
    ref = json.load(open(ref_path))
    diffs = []
    names = ref["rows_order"]

    def eq(label, a, b):
        if a != b:
            diffs.append({"what": label, "replay2": a, "part1": b})
    eq("rows_order", d["rows_order"] [:len(names)], names)
    for k in ("n_trajectories", "n_resolved", "n_unresolved", "denominator_unresolved_events"):
        eq(f"table.{k}", d["table"] [k], ref["table"] [k])
    for n in names:
        eq(f"table.rows.{n}", d["table"] ["rows"] [n], ref["table"] ["rows"] [n])
        eq(f"summary.{n}", {k: d["summary"] [n] [k] for k in ref["summary"] [n]}, ref["summary"] [n])
    for k in ("allowance_false_stops", "twoE", "step_cap", "gate_version", "gate_ident_version", "metric_version",
              "comparator_versions"):
        eq(k, d[k], ref[k])
    eq("input.sha256", d["input"] ["sha256"], ref["input"] ["sha256"])
    eq("input.rows_read", d["input"] ["rows_read"], ref["input"] ["rows_read"])
    for r in ROLES:
        eq(f"operating_points.{r}", d["operating_points"] [r], ref["operating_points"] [r])
    for n in ref["decided_by"]:
        eq(f"decided_by.{n}", d["decided_by"] [n], ref["decided_by"] [n])
        eq(f"lean_check.{n}", {k: d["lean_check"] [n].get(k) for k in LC_KEYS}, {k: ref["lean_check"] [n].get(k) for k in LC_KEYS})
        eq(f"python_path.rows.{n}", d["python_path"] ["rows"] [n], ref["python_path"] ["rows"] [n])
    return {"reference": os.path.relpath(ref_path, LANE), "reference_sha256": _sha(ref_path),
            "compared": ["rows_order", "table (n, denominators, every key of the 6 rows)", "summary", "allowance",
                         "twoE", "versions", "input sha256 and rows", "operating points", "decided_by",
                         f"lean_check {list(LC_KEYS)}", "python_path rows"],
            "equal": not diffs, "differences": diffs[:20], "n_differences": len(diffs)}


def check_improved(d: dict, L: dict) -> dict:
    """The improved row on SWE dev against IMPROVE_OPERATING_POINT.json's dev row (every score key)."""
    op2 = json.load(open(L["op2"]))
    name = op2["selected"] ["config"] ["name"]
    ref, got = op2["selected"] ["dev"], d["table"] ["rows"] [name]
    diffs = {k: (got.get(k), ref.get(k)) for k in lp2.SCORE_KEYS if got.get(k) != ref.get(k)}
    return {"reference": "out/IMPROVE_OPERATING_POINT.json selected.dev", "keys": list(lp2.SCORE_KEYS),
            "equal": not diffs, "differences": diffs}


def check_oh(d: dict, ref_path: str = OH_LEAN_CHECK) -> dict:
    """The frozen Lean rows on OH-dev against b2-ohparse's out/OH_LEAN_CHECK.json (same reader, same Lean)."""
    ref = json.load(open(ref_path))
    keys = ("decided_by", "calls", "input_calls", "output_lines", "errors", "n_problems", "python_calls",
            "mismatches", "trajectories_differing", "lean_actions", "returncode")
    diffs = []
    if d["input"] ["rows_read"] != ref["rows"]:
        diffs.append({"what": "rows", "replay2": d["input"] ["rows_read"], "ref": ref["rows"]})
    for n, x in ref["lean"].items():
        a = {k: d["lean_check"] [n].get(k) for k in keys}
        b = {k: x.get(k) for k in keys}
        if a != b:
            diffs.append({"what": n, "replay2": a, "ref": b})
    return {"reference": os.path.relpath(ref_path, LANE), "keys": list(keys), "equal": not diffs, "differences": diffs}


# --------------------------------------------------------------------------
# Self-test of the guards (throw-away files only; nothing is deleted)
# --------------------------------------------------------------------------

def selftest(scratch: str) -> None:
    import tempfile
    base = tempfile.mkdtemp(prefix="replay2-selftest-", dir=scratch)
    n_case = [0]
    P, S, I = "ident_k2_job_raw", "gate_k6_job_raw", "ident_k2_job_norm2"
    known = tuple(SETS)

    def setup(primary=P, improved=I):
        n_case[0] += 1
        d = os.path.join(base, f"case{n_case[0]:02d}")
        lane, part1 = os.path.join(d, "2b"), os.path.join(d, "2")
        for sub in ("2b/src", "2b/lean", "2b/out", "2/src", "2/out", "2/lean"):
            os.makedirs(os.path.join(d, sub))
        for fn, txt in (("2b/src/replay2.py", "# r\n"), ("2b/src/controller2.py", "# c\n"),
                        ("2b/lean/Pilot2.lean", "-- p\n"), ("2b/out/IMPROVE.json", "{}\n"),
                        ("2/src/gate.py", "# g\n"), ("2/lean/Gate.lean", "-- g\n")):
            with open(os.path.join(d, fn), "w") as f:
                f.write(txt)
        with open(os.path.join(d, "2/out/OPERATING_POINT.json"), "w") as f:
            json.dump({"primary": {"config": {"name": primary}}, "secondary": {"config": {"name": S}},
                       "comparator_step_cap": {"cap": 42}}, f)
        with open(os.path.join(d, "2b/out/IMPROVE_OPERATING_POINT.json"), "w") as f:
            if improved:
                json.dump({"outcome": improved, "selected": {"config": c2.Config2(2, "norm2", "none", 0).as_dict()}}, f)
            else:
                json.dump({"outcome": "none qualifies", "selected": None}, f)
        Lx = layout(lane, part1)
        p1 = {k[len("2/"):]: v for k, v in manifest(Lx).items() if k.startswith("2/")}
        with open(Lx["part1_freeze"], "w") as f:
            json.dump({"files": p1}, f)
        fz = os.path.join(d, "FREEZE2.json")
        write_freeze2(fz, Lx)
        return d, Lx, fz, os.path.join(d, "TEST_RUNS.log")

    def refused(probs):
        return any("refused" in p for p in probs)

    d, Lx, fz, log = setup()
    assert verify_freeze2(fz, Lx) == [] and guard_test2(fz, Lx, log, "t2", known) == []
    rec = json.load(open(fz))
    assert rec["operating_point"] == {"primary": P, "secondary": S, "improved": I}
    assert all(m in rec["files"] for m in MUST) and "2b/src/replay2.py" in rec["files"]
    # one run per set: a t2 line refuses t2, not t3
    replay.append_log(log, {"set": "t2", "status": "start"})
    assert refused(guard_test2(fz, Lx, log, "t2", known))
    assert guard_test2(fz, Lx, log, "t3", known) == []
    # an unreadable line, a line without a set, a non-object line: every set refused
    for line in ("{broken", json.dumps({"status": "start"}), "[1, 2]", json.dumps({"set": "t9"})):
        d2, L2, fz2, log2 = setup()
        with open(log2, "w") as f:
            f.write(line + "\n")
        assert refused(guard_test2(fz2, L2, log2, "t2", known)) and refused(guard_test2(fz2, L2, log2, "t3", known)), line
    assert guard_test2(fz, Lx, log, "t4", known) == ["unknown set 't4'"]
    # edited / added / missing files of 2b and of part 1
    for fn, how in (("2b/src/controller2.py", "a"), ("2b/src/new.py", "w"), ("2b/lean/Pilot2.lean", "a"),
                    ("2b/lean/Other.lean", "w"), ("2b/out/IMPROVE.json", "a"), ("2/src/gate.py", "a"),
                    ("2/src/extra.py", "w"), ("2/lean/Gate.lean", "a"), ("2/out/OPERATING_POINT.json", "a")):
        d2, L2, fz2, log2 = setup()
        with open(os.path.join(d2, fn), how) as f:
            f.write("\n")
        assert guard_test2(fz2, L2, log2, "t2", known) != [], fn
        assert not os.path.exists(log2), fn
    # part 1 changed and refrozen together with FREEZE2 (FREEZE2 matches, part 1's FREEZE.json does not)
    d2, L2, fz2, log2 = setup()
    with open(os.path.join(d2, "2/src/gate.py"), "a") as f:
        f.write("x = 1\n")
    write_freeze2(fz2, L2)
    assert verify_freeze2(fz2, L2) == [] and any("part 1 differs" in p for p in guard_test2(fz2, L2, log2, "t2", known))
    # a hand-edited FREEZE2 naming another configuration; a FREEZE2 without a must file; a missing freeze
    for role, other in (("primary", "ident_k1_job_raw"), ("improved", "ident_k3_job_norm2")):
        d2, L2, fz2, log2 = setup()
        r2 = json.load(open(fz2))
        r2["operating_point"] [role] = other
        with open(fz2, "w") as f:
            json.dump(r2, f)
        assert guard_test2(fz2, L2, log2, "t2", known) != [] and not os.path.exists(log2)
    d2, L2, fz2, log2 = setup()
    r2 = json.load(open(fz2))
    del r2["files"] ["2b/out/IMPROVE.json"]
    with open(fz2, "w") as f:
        json.dump(r2, f)
    assert any("does not record 2b/out/IMPROVE.json" in p for p in verify_freeze2(fz2, L2))
    assert verify_freeze2(os.path.join(d2, "missing.json"), L2) != []
    # unknown primary; "none qualifies" is a valid state without an improved row
    d2, L2, fz2, log2 = setup(primary="no_such_config")
    assert any("unknown configuration" in p for p in guard_test2(fz2, L2, log2, "t2", known))
    d2, L2, fz2, log2 = setup(improved=None)
    assert guard_test2(fz2, L2, log2, "t2", known) == [] and load_improved(L2) is None
    # the vault: path strings and a symlink into a fake vault; dev parquets are outside
    assert replay.in_vault(SETS["t2"] ["parquet"], roots=(VAULT_ROOT,)) and replay.in_vault(SETS["t3"] ["parquet"], roots=(VAULT_ROOT,))
    assert not any(replay.in_vault(s["parquet"], roots=(VAULT_ROOT,)) for s in DEV_SETS.values())
    fake = os.path.join(d2, "fake-vault")
    os.makedirs(os.path.join(fake, "sealed"))
    link = os.path.join(d2, "innocent.parquet")
    os.symlink(os.path.join(fake, "sealed", "t.parquet"), link)
    assert replay.in_vault(link, roots=(fake,))
    # the memo returns the cached steps only for the same object
    m = _Memo(lambda t: [len(t)])
    a, b = ["x"], ["x"]
    assert m(a) is m(a) and m(b) is not None and m.hits == 1 and m.calls == 3
    print(f"replay2 selftest ok ({n_case[0]} throw-away cases kept in {base})")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _print_result(d: dict) -> None:
    rows = d["table"] ["rows"]
    print(f"[{d['set']}] n={d['table'] ['n_trajectories']} resolved={d['table'] ['n_resolved']} "
          f"allowance={d['allowance_false_stops']} twoE={d['twoE']}")
    for n in d["rows_order"]:
        r = rows[n]
        print(f"  {n:22s} E={r['E_M1+M2']:5d} (M1 {r['E_M1']} M2 {r['E_M2']}) FS={r['false_stops']} "
              f"stopU={r['stopped_unresolved']} stepsAfter={r['steps_after_stop_unresolved']} "
              f"cpRes={r['changeplan_resolved_trajectories']}")
    print(json.dumps({"decided_by": d["decided_by"], "timing": d.get("timing"), "parse_once": d.get("parse_once"),
                      "lean_check": {n: {k: lc.get(k) for k in ("all_equal", "table_equal_python", "calls", "mismatches",
                                                                 "trajectories_differing", "n_problems", "error")}
                                     for n, lc in d["lean_check"].items()}}, ensure_ascii=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--set", choices=tuple(SETS))
    ap.add_argument("--dry-run-dev", action="store_true")
    ap.add_argument("--freeze")
    ap.add_argument("--write-freeze", metavar="PATH")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--scratch")
    ap.add_argument("--smoke", type=int, default=0, metavar="N")
    args = ap.parse_args(argv)
    try:
        import pyarrow as pa
        pa.set_cpu_count(2)
        pa.set_io_thread_count(2)
    except Exception:  # noqa: BLE001
        pass
    if args.selftest:
        if not args.scratch:
            ap.error("--selftest needs --scratch DIR")
        selftest(args.scratch)
        return 0
    if args.write_freeze:
        print(json.dumps(write_freeze2(args.write_freeze, layout()), indent=1, ensure_ascii=False))
        return 0
    if sum(bool(x) for x in (args.set, args.dry_run_dev, args.smoke)) != 1:
        ap.error("exactly one of --set t2|t3, --dry-run-dev, --smoke N")
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    if args.set:
        if not args.freeze:
            print("refused: --set needs --freeze FREEZE2.json", file=sys.stderr)
            return 2
        tdir, wdir = os.path.join(LANE, "out", "test"), os.path.join(LANE, "work", "replay2", f"test_{args.set}")
        os.makedirs(tdir, exist_ok=True)
        os.makedirs(wdir, exist_ok=True)
        rc, d = test_path2(args.set, args.freeze, TEST_LOG, os.path.join(tdir, f"REPLAY2_{args.set}.json"),
                           os.path.join(tdir, f"REPLAY2_{args.set}.md"), os.path.join(tdir, f"replay2_{args.set}.jsonl.gz"),
                           wdir, os.path.join(wdir, "lean_preflight"))
        if rc:
            return rc
        _print_result(d)
        return 0
    if args.smoke:
        L = layout()
        ops, imp = replay.load_op(L["op1"]), load_improved(L)
        wdir = os.path.join(LANE, "work", "replay2", "smoke", stamp)
        os.makedirs(wdir)
        for name, spec in DEV_SETS.items():
            if replay.in_vault(spec["parquet"], roots=(VAULT_ROOT,)):
                print("refused: a dev parquet resolves into the vault", file=sys.stderr)
                return 2
            d = run_all2(name, spec["reader"], spec["parquet"], ops, imp, os.path.join(wdir, f"{name}.json"),
                         os.path.join(wdir, f"{name}.md"), os.path.join(wdir, f"{name}.jsonl.gz"), wdir, limit=args.smoke)
            _print_result(d)
        return 0
    # dry run: the test path on both dev parquets, a throw-away freeze and log, never the vault
    ddir = os.path.join(LANE, "work", "replay2", "dryrun", stamp)
    os.makedirs(ddir)
    L = layout()
    fz = args.freeze or os.path.join(ddir, "FREEZE2.json")
    if not args.freeze:
        write_freeze2(fz, L)
    log = os.path.join(ddir, "TEST_RUNS.log")
    res = {}
    for name in DEV_SETS:
        rc, d = test_path2(name, fz, log, os.path.join(LANE, "out", f"REPLAY2_{name}.json"),
                           os.path.join(LANE, "out", f"REPLAY2_{name}.md"), os.path.join(ddir, f"replay2_{name}.jsonl.gz"),
                           ddir, os.path.join(ddir, f"lean_preflight_{name}"), L)
        if rc:
            return rc
        _print_result(d)
        res[name] = d
    rc2, _ = test_path2("dryrun_dev_swe", fz, log, os.devnull, os.devnull, os.devnull, ddir, ddir, L)   # must refuse
    chk = {"created": _now(), "version": REPLAY2_VERSION, "dry_run_dir": os.path.relpath(ddir, LANE),
           "freeze": {"path": os.path.relpath(fz, LANE) if fz.startswith(LANE) else fz, "sha256": _sha(fz)},
           "frozen_rows_swe_dev_vs_part1_REPLAY_dryrun_dev": check_part1(res["dryrun_dev_swe"]),
           "improved_row_swe_dev_vs_IMPROVE_OPERATING_POINT": check_improved(res["dryrun_dev_swe"], L)
           if res["dryrun_dev_swe"] ["operating_points"].get("improved") else None,
           "frozen_lean_oh_dev_vs_OH_LEAN_CHECK": check_oh(res["dryrun_dev_oh"]),
           "second_run_of_a_set_refused": rc2 == 2,
           "log_lines": replay.read_log(log),
           "timing": {n: res[n].get("timing") for n in res}}
    with open(os.path.join(LANE, "out", "REPLAY2_dryrun_dev_CHECK.json"), "w") as f:
        json.dump(chk, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: (v.get("equal") if isinstance(v, dict) and "equal" in v else v)
                      for k, v in chk.items() if k not in ("log_lines", "timing")}, ensure_ascii=False))
    print(f"dry run directory: {ddir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
