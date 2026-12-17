#!/usr/bin/env python3
"""Lane B (#2 Lean Pilot): replay the frozen operating points and every comparator over a
trajectory parquet in ONE pass; write per-trajectory results and the table.

Rows (one invocation, one pass over the trajectories, the same scoring):
  primary    out/OPERATING_POINT.json "primary"   (ident_k2_job_raw; Lean decides)
  secondary  out/OPERATING_POINT.json "secondary" (gate_k6_job_raw, the issue's gate; Lean decides)
  stuck_a        StuckDetector (a), OpenHands V0 stuck.py @ 18365e0323d9 (the base of the allowance)
  stuck_a_loose  StuckDetector (a''), sensitivity: shell results compared by command only
  step_cap       stop after the dev-chosen step (OPERATING_POINT.json comparator_step_cap, 42)
  no_control     never stops

  test:    replay.py --side test --freeze out/FREEZE.json
           Reads the sealed test parquet only after every check below passes:
             * FREEZE.json records the sha256 of every src/*.py, of out/OPERATING_POINT.json and
               of lean/Gate.lean, and they match the files on disk (same set of src/*.py, same
               bytes);
             * FREEZE.json's "operating_point" names the same primary and secondary as
               out/OPERATING_POINT.json (no other configuration can be run on the test side);
             * TEST_RUNS.log in the vault has no line at all: one test run in total (a started
               run counts, and so does a line that cannot be read);
             * Lean answers a four-call preflight as expected, for both operating points.
           Appends a "start" line to TEST_RUNS.log before opening the parquet and a "done" line
           after writing the outputs. Outputs: out/test/REPLAY_test.json and .md (the table),
           out/test/replay_test.jsonl.gz (per trajectory: every row's stop), Lean input and
           output in work/lean_in_test_<config>.jsonl and .lean_out.jsonl.
  dry run: replay.py --dry-run-dev [--freeze out/FREEZE.json]
           Exactly the test code path (guards, preflight, start/done log lines, one pass, Lean,
           outputs) on the DEV parquet. The freeze is the given one, or one written by
           write_freeze into a new directory work/dryrun/<time>/; the one-run log is a new file in
           that directory. Never touches the vault. Outputs: out/REPLAY_dryrun_dev.json and .md,
           work/replay_dryrun_dev.jsonl.gz, work/lean_in_dryrun_dev_<config>.jsonl.
  dev:     replay.py --side dev [--parquet data/dev/trajs.parquet]   (same pass, no guards)
  freeze:  replay.py --write-freeze out/FREEZE.json  (the commander's step)
  check:   replay.py --selftest --scratch DIR     (freeze and log guards on throw-away files in a
           new directory under DIR; never touches the vault and deletes nothing)
  The dev side and the dry run refuse a parquet inside the vault (path string and realpath).

Lean decides (spec 11.7: the table comes from the Lean version's output): Python only parses
each trajectory into the inputs of every gate call (src/lean_gate.py: left, before ids, after
ids, fresh, finalOK, plus the configuration header) and writes them as JSON lines, one file per
operating point; lean/Gate.lean keeps the stall credits and the stop and decides every call
(`Ident.step` for the primary, `Pilot.step` for the secondary); Python applies the decisions
(stop = Lean's first `review`) and scores them. The Python controllers (gate.GateState) run in
the same pass and are compared with Lean per trajectory and per call (`lean_check`); their rows
are not the table's. If Lean fails, the output says so and that row is the Python controller's.

Each trajectory is read step by step (gate.CheckReader); the controllers never see a later step,
and `target` is used only for scoring.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import gzip
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import gate  # noqa: E402
import lean_gate  # noqa: E402
import metric  # noqa: E402
import parse  # noqa: E402

LANE = os.path.dirname(_HERE)                                   # research/ideas/2
OP_PATH = os.path.join(LANE, "out", "OPERATING_POINT.json")
DEV_PARQUET = os.path.join(LANE, "data", "dev", "trajs.parquet")
VAULT = os.path.join(os.path.abspath(os.environ.get("VAULT_ROOT", "vault")), "2")
VAULT_ROOT = os.path.dirname(VAULT)                             # every lane's vault
TEST_PARQUET = os.path.join(VAULT, "sealed", "trajs_test.parquet")
TEST_LOG = os.path.join(VAULT, "TEST_RUNS.log")
NO_CONTROL = "no_control"
STUCK_LOOSE = "stuck_a_loose"       # (a''): sensitivity of the comparator
STUCK_LOOSE_DET = parse.ExactMatchDetector("command", "loose")
LEAN_BIN = os.environ.get("LEAN", "lean")
GATE_LEAN = os.path.join(LANE, "lean", "Gate.lean")
ROLES = ("primary", "secondary")


# --------------------------------------------------------------------------
# Operating points
# --------------------------------------------------------------------------

def load_op(op_path: str = OP_PATH) -> dict:
    """{"primary": Config, "secondary": Config, "cap": int|None} from OPERATING_POINT.json."""
    op = json.load(open(op_path))
    out = {r: gate.CONFIG_BY_NAME[op[r] ["config"] ["name"]] for r in ROLES}
    out["cap"] = (op.get("comparator_step_cap") or {}).get("cap")
    return out


def op_names(op_path: str) -> dict:
    op = json.load(open(op_path))
    return {r: op[r] ["config"] ["name"] for r in ROLES}


# --------------------------------------------------------------------------
# Freeze and one-run guards (paths are parameters so the self-test can use
# throw-away files)
# --------------------------------------------------------------------------

def _sha(path: str) -> str:
    return gate.sha256_file(path)


def freeze_manifest(src_dir: str, op_path: str, lean_path: str = None) -> dict:
    files = {f"src/{os.path.basename(p)}": _sha(p) for p in sorted(glob.glob(os.path.join(src_dir, "*.py")))}
    files["out/OPERATING_POINT.json"] = _sha(op_path)
    files["lean/Gate.lean"] = _sha(lean_path or GATE_LEAN)
    return files


def write_freeze(path: str, src_dir: str, op_path: str, lean_path: str = None) -> dict:
    d = {"created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
         "operating_point": op_names(op_path),
         "files": freeze_manifest(src_dir, op_path, lean_path)}
    with open(path, "w") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    return d


def verify_freeze(freeze_path: str, src_dir: str, op_path: str, lean_path: str = None) -> list:
    """Return the list of problems (empty when the freeze matches the disk)."""
    try:
        rec = json.load(open(freeze_path))["files"]
    except Exception as e:  # noqa: BLE001
        return [f"cannot read freeze file: {e}"]
    if not isinstance(rec, dict):
        return ["cannot read freeze file: 'files' is not an object"]
    now = freeze_manifest(src_dir, op_path, lean_path)
    probs = []
    for must in ("out/OPERATING_POINT.json", "lean/Gate.lean"):
        if must not in rec:
            probs.append(f"freeze does not record {must}")
    for k in sorted(set(rec) | set(now)):
        if k not in rec:
            probs.append(f"not in freeze: {k}")
        elif k not in now:
            probs.append(f"missing on disk: {k}")
        elif rec[k] != now[k]:
            probs.append(f"sha256 differs: {k}")
    return probs


def read_log(log_path: str) -> list:
    if not os.path.exists(log_path):
        return []
    out = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    out.append({"unparsed": line})
    return out


def previous_runs(log_path: str) -> list:
    """Every non-blank line of the test log, whatever its side, configuration or
    readability. Only test runs write this log, so any line means the sealed
    test set has already been opened (or the log was damaged): fail closed."""
    return read_log(log_path)


def append_log(log_path: str, entry: dict) -> None:
    with open(log_path, "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def guard_test(freeze_path: str, src_dir: str, op_path: str, log_path: str, lean_path: str = None) -> list:
    """Checks in order; the log is read only after the freeze and the operating points pass.
    Spec 1.2(a): the test set is used once, with the frozen operating points only."""
    probs = verify_freeze(freeze_path, src_dir, op_path, lean_path)
    if probs:
        return probs
    try:
        frozen = json.load(open(freeze_path)).get("operating_point")
        names = op_names(op_path)
    except Exception as e:  # noqa: BLE001
        return [f"cannot read the frozen operating points: {e}"]
    if frozen != names:
        probs.append(f"freeze names operating points {frozen!r}, out/OPERATING_POINT.json names {names!r}")
    for r in ROLES:
        if names.get(r) not in gate.CONFIG_BY_NAME:
            probs.append(f"unknown configuration ({r}): {names.get(r)}")
    if probs:
        return probs
    try:
        prev = previous_runs(log_path)
    except Exception as e:  # noqa: BLE001  (an unreadable log must not open the test set)
        return [f"refused: cannot read {log_path}: {type(e).__name__}: {e}"]
    if prev:
        cfgs = sorted({str(e.get("config")) if isinstance(e, dict) and "unparsed" not in e else "<unreadable>"
                       for e in prev})
        probs.append(f"refused: {len(prev)} earlier test run line(s) in {log_path} "
                     f"(configurations: {', '.join(cfgs)}); the test set is used once, whatever the name")
    return probs


def in_vault(path: str, roots: tuple = None) -> bool:
    """Path-string check plus realpath (a symlink into the vault is caught); never opens a file."""
    roots = roots or (VAULT_ROOT, VAULT)
    cands = {os.path.normpath(os.path.abspath(path)), os.path.realpath(path)}
    rs = [os.path.normpath(os.path.abspath(r)) for r in roots]
    return any(p == r or p.startswith(r + os.sep) for p in cands for r in rs)


# --------------------------------------------------------------------------
# Replay: one pass, every row
# --------------------------------------------------------------------------

def replay_row(row: dict, cfgs: list, cap: int = None) -> dict:
    """One pass over the steps. For each operating point: "lean_calls" (the inputs of every gate
    call for the Lean path; parse only, no decision) and the Python controller's results
    (gate.GateState, which ignores checks after its own stop); run_all() moves the Python
    results aside and puts Lean's in their place."""
    steps = parse.to_steps(row["trajectory"])
    reader = gate.CheckReader()
    gs = [gate.GateState(c, record_calls=True) for c in cfgs]
    rins = [lean_gate.CallRecorder(c.detect) for c in cfgs]
    for st in steps:                        # online: a check is read from this step and the cwd so far
        chk = reader.read(st)
        for g, rin in zip(gs, rins):
            g.on_check(chk)
            rin.on_check(chk)
    chars = [len(s.thought) + len(s.action or "") + len(s.obs or "") for s in steps]
    suffix = [0] * (len(chars) + 1)
    for i in range(len(chars) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + chars[i]
    rec = {
        "row_key": row["row_key"],
        "repo": row["repo"],
        "last_step": len(steps) - 1,
        "events": [[e["step_index"], e["kind"]] for e in metric.events(steps)],
        "suffix_chars": suffix,
        "stops": {gate.STUCK: gate.STUCK_DET.first_stop(steps)[0],
                  STUCK_LOOSE: STUCK_LOOSE_DET.first_stop(steps)[0], NO_CONTROL: None},
        "changeplan_before_stop": {gate.STUCK: 0, STUCK_LOOSE: 0, NO_CONTROL: 0},
        "counts": {},
        "lean_calls": {},
        "py_calls": {},
    }
    if cap is not None:
        rec["stops"] [gate.STEP_CAP] = cap if rec["last_step"] > cap else None
        rec["changeplan_before_stop"] [gate.STEP_CAP] = 0
    for c, g, rin in zip(cfgs, gs, rins):
        rec["stops"] [c.name] = g.stop
        rec["changeplan_before_stop"] [c.name] = g.counts[gate.CHANGE]
        rec["counts"] [c.name] = dict(g.counts)
        rec["lean_calls"] [c.name] = rin.interned()
        rec["py_calls"] [c.name] = [{"step": x["step"], "stalls": x["stalls"], "action": x["action"]} for x in g.calls]
    return rec


PY_PREFIX = "python:"     # the Python controller's results, kept for the comparison only


def _lean_decide(recs: list, order: list, cfg: gate.Config, lean_in: str, lean_out: str) -> dict:
    """Run lean/Gate.lean on the written inputs and apply its decisions to recs in place.
    The Python controller's results move to PY_PREFIX + cfg.name. If Lean fails, cfg.name keeps
    the Python controller's results and the returned dict says so."""
    py = PY_PREFIX + cfg.name
    for r in recs:
        r["stops"] [py] = r["stops"] [cfg.name]
        r["changeplan_before_stop"] [py] = r["changeplan_before_stop"] [cfg.name]
        r["counts"] [py] = r["counts"] [cfg.name]
    lc = {"decided_by": "python (lean failed)", "lean_bin": LEAN_BIN, "gate_lean": os.path.relpath(GATE_LEAN, LANE),
          "gate_lean_sha256": _sha(GATE_LEAN), "input": os.path.relpath(lean_in, LANE),
          "output": os.path.relpath(lean_out, LANE), "calls": None, "mismatches": None, "errors": None}
    try:
        lr = lean_gate.run_lean(lean_in, lean_out, LEAN_BIN, GATE_LEAN)
        lc.update(returncode=lr["returncode"], seconds_lean=lr["seconds"], stderr_tail=lr["stderr_tail"] [-500:])
        ap = lean_gate.apply_decisions(lean_out, order, cfg)
    except Exception as e:  # noqa: BLE001  (a failed Lean run must not lose the replay outputs)
        lc["error"] = f"{type(e).__name__}: {e}"
        return lc
    lc.update({k: ap[k] for k in ("input_calls", "output_lines", "after_stop", "errors", "lean_actions",
                                  "n_problems", "problems")})
    lc["calls"] = ap["decided"]
    if lr["returncode"] == 0 and ap["n_problems"] == 0:
        for r in recs:
            x = ap["per_row"] [r["row_key"]]
            r["stops"] [cfg.name] = x["stop"]
            r["changeplan_before_stop"] [cfg.name] = x["changeplan"]
            r["counts"] [cfg.name] = x["counts"]
        lc["decided_by"] = "lean"
    cmp = lean_gate.compare_with_python(recs, ap, cfg.name, py)
    lc.update(python_calls=cmp["python_calls"], mismatches=cmp["call_mismatches"],
              trajectories_differing=cmp["trajectories_differing"], differing_examples=cmp["examples"])
    return lc


def run_all(side: str, parquet: str, ops: dict, out_json: str, out_md: str, out_traj: str,
            lean_dir: str, freeze_info: dict = None, limit: int = 0) -> dict:
    """One pass over the parquet; Lean decides both operating points; every row scored the same way."""
    import time
    import pyarrow.parquet as pq
    cfgs = [ops[r] for r in ROLES]
    cap = ops.get("cap")
    recs, targets = [], {}
    order = {c.name: [] for c in cfgs}
    lean_in = {c.name: os.path.join(lean_dir, f"lean_in_{side}_{c.name}.jsonl") for c in cfgs}
    lean_out = {n: p[:-len(".jsonl")] + ".lean_out.jsonl" for n, p in lean_in.items()}
    t0 = time.monotonic()
    fins = {c.name: open(lean_in[c.name], "w") for c in cfgs}
    try:
        for c in cfgs:
            fins[c.name].write(json.dumps(lean_gate.header(c)) + "\n")
        pf = pq.ParquetFile(parquet)
        done = 0
        for batch in pf.iter_batches(batch_size=500, columns=["row_key", "repo", "target", "trajectory"]):
            for row in batch.to_pylist():
                targets[row["row_key"]] = bool(row["target"])      # scoring only
                rec = replay_row(row, cfgs, cap)
                calls = rec.pop("lean_calls")
                for c in cfgs:
                    for line in lean_gate.input_lines(row["row_key"], calls[c.name]):
                        fins[c.name].write(line + "\n")
                    order[c.name].append((row["row_key"], calls[c.name]))
                recs.append(rec)
                done += 1
                if limit and done >= limit:
                    break
            if limit and done >= limit:
                break
    finally:
        for f in fins.values():
            f.close()
    t_parse = round(time.monotonic() - t0, 2)
    lcs, timing = {}, {"seconds_parse_and_write": t_parse}
    for c in cfgs:
        lcs[c.name] = _lean_decide(recs, order[c.name], c, lean_in[c.name], lean_out[c.name])
        timing[f"seconds_lean_{c.name}"] = lcs[c.name].pop("seconds_lean", None)
    comparators = [NO_CONTROL, gate.STUCK, STUCK_LOOSE] + ([gate.STEP_CAP] if cap is not None else [])
    names = comparators + [c.name for c in cfgs] + [PY_PREFIX + c.name for c in cfgs]
    table = gate.score(recs, targets, names)
    py_rows = {c.name: table["rows"].pop(PY_PREFIX + c.name) for c in cfgs}

    def _strip(r):
        return {k: v for k, v in r.items() if k not in ("name", "k", "pool", "detect", "family")}
    for c in cfgs:
        lc = lcs[c.name]
        # None when Lean failed: the row is then the Python controller's own, so equality would say nothing
        lc["table_equal_python"] = (_strip(table["rows"] [c.name]) == _strip(py_rows[c.name])) \
            if lc["decided_by"] == "lean" else None
        lc["all_equal"] = (lc["decided_by"] == "lean" and lc["table_equal_python"] and lc["mismatches"] == 0
                           and lc["trajectories_differing"] == 0)
    rows = table["rows"]
    st = rows[gate.STUCK]
    allowance = st["false_stops"] + table["n_resolved"] // 200
    summary = {}
    for n in comparators + [c.name for c in cfgs]:
        r = rows[n]
        summary[n] = {"E_M1+M2": r["E_M1+M2"], "false_stops": r["false_stops"],
                      "ratio_vs_stuck_a": round(r["E_M1+M2"] / st["E_M1+M2"], 4) if st["E_M1+M2"] else None,
                      "within_allowance": r["false_stops"] <= allowance,
                      "reaches_twoE": r["E_M1+M2"] >= 2 * st["E_M1+M2"]}
    d = {
        "side": side,
        "rows_order": comparators + [c.name for c in cfgs],
        "operating_points": {r: ops[r].as_dict() for r in ROLES},
        "step_cap": cap,
        "gate_version": gate.GATE_VERSION,
        "gate_ident_version": gate.GATE_IDENT_VERSION,
        "metric_version": metric.METRIC_VERSION,
        "comparator_versions": {gate.STUCK: "openhands/controller/stuck.py @ 18365e0323d9, command/text",
                                STUCK_LOOSE: "same, command/loose (shell results compared by command only)"},
        "input": {"parquet": "<vault>/sealed/trajs_test.parquet" if side == "test" else os.path.relpath(parquet, LANE),
                  "rows_read": len(recs), "sha256": _sha(parquet)},
        "freeze": freeze_info,
        "table": table,
        "allowance_false_stops": allowance,
        "twoE": 2 * st["E_M1+M2"],
        "summary": summary,
        "decided_by": {c.name: lcs[c.name] ["decided_by"] for c in cfgs},
        "lean_check": lcs,
        "python_path": {"note": "the Python controllers (gate.GateState) on the same inputs; comparison only",
                        "rows": py_rows},
    }
    with open(out_json, "w") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    with open(out_md, "w") as f:
        f.write(render(d))
    with gzip.open(out_traj, "wt") as f:
        for r in recs:
            x = {"row_key": r["row_key"], "repo": r["repo"], "last_step": r["last_step"],
                 "target_scoring_only": targets[r["row_key"]], "events": r["events"],
                 "stops": {n: r["stops"] [n] for n in comparators + [c.name for c in cfgs]},
                 "stops_python": {c.name: r["stops"] [PY_PREFIX + c.name] for c in cfgs},
                 "changeplan_before_stop": {c.name: r["changeplan_before_stop"] [c.name] for c in cfgs},
                 "counts": {c.name: r["counts"] [c.name] for c in cfgs}}
            if any(lcs[c.name] ["decided_by"] != "lean" for c in cfgs):
                x["suffix_chars"] = r["suffix_chars"]      # enough to score Lean's decisions later
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    d["timing"] = timing                       # printed by main, not written to the JSON
    return d


def render(d: dict) -> str:
    t = d["table"]
    rows = t["rows"]
    st = rows[gate.STUCK]
    den = t["denominator_unresolved_events"]
    f, p = gate._f, gate._pct
    side_ja = {"dev": "開発用", "dryrun_dev": "開発用で試験の経路を通した予行", "test": "試験用"}[d["side"]]
    ops = d["operating_points"]
    L = [f"# REPLAY — 動かす点(主・副)と比較相手の再生({side_ja})", ""]
    L.append(f"- 入力: `{d['input'] ['parquet']}`({f(t['n_trajectories'])} 件、解決 {f(t['n_resolved'])} 件・未解決 {f(t['n_unresolved'])} 件)、SHA-256 `{d['input'] ['sha256'] [:16]}…`")
    L.append(f"- 主: `{ops['primary'] ['name']}`(同一の失敗だけが枠を使う変種、k = {ops['primary'] ['k']})。"
             f"副: `{ops['secondary'] ['name']}`(issue の gate のまま、k = {ops['secondary'] ['k']})。"
             f"版: 制御 `{d['gate_version']}`・`{d['gate_ident_version']}`、指標 `{d['metric_version']}`")
    if d.get("freeze"):
        L.append(f"- 凍結: `{d['freeze'] ['path']}`(SHA-256 `{d['freeze'] ['sha256'] [:16]}…`)。台本・動かす点・Lean のファイルが凍結と一致することを確かめてから読んだ")
    L.append(f"- 許容: (a) の誤停止 {f(st['false_stops'])} 件 + ⌊{f(t['n_resolved'])}/200⌋ = {f(d['allowance_false_stops'])} 件。2E = {f(d['twoE'])} 回")
    L.append("")
    L.append(f"分母(未解決の事象の全件): M1 {f(den['M1'])}、M2 {f(den['M2'])}、M1+M2 {f(den['M1+M2'])}。")
    L.append("")
    L.append("| 止め方 | E(M1) | E(M2) | E(M1+M2) | 分母に対する割合 | (a) に対する倍率 | 誤停止 | 許容内 | 誤停止率 | 全件での成功率の低下 | 止めた未解決 | 止めた後の歩数 | 止めた後の文字数 | トークンの見積もり | 知らせ(解決) | 知らせの率 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    labels = {NO_CONTROL: "制御なし", gate.STUCK: "StuckDetector (a) 完全一致の検出【基準】",
              STUCK_LOOSE: "StuckDetector (a'') 感度: シェルの結果をコマンドだけで比べる",
              gate.STEP_CAP: f"歩数の上限だけ(歩 {d.get('step_cap')} の後で止める。上限は開発用で選んだ)",
              ops["primary"] ["name"]: f"**主: `{ops['primary'] ['name']}`(Lean が判断)**",
              ops["secondary"] ["name"]: f"副: `{ops['secondary'] ['name']}`(issue の gate のまま。Lean が判断)"}
    for n in d["rows_order"]:
        r = rows[n]
        ratio = f"{r['E_M1+M2'] / st['E_M1+M2']:.2f}" if st["E_M1+M2"] else "—"
        within = "(基準)" if n == gate.STUCK else ("はい" if r["false_stops"] <= d["allowance_false_stops"] else "いいえ")
        L.append(f"| {labels[n]} | {f(r['E_M1'])} | {f(r['E_M2'])} | {f(r['E_M1+M2'])} | {p(r['E_M1+M2_share'])} | {ratio} | {f(r['false_stops'])} | {within} | "
                 f"{gate._pct2(r['false_stop_rate'])} | {gate._pct2(r['success_rate_drop_all_trajectories'])} | {f(r['stopped_unresolved'])} | "
                 f"{f(r['steps_after_stop_unresolved'])} | {f(r['chars_after_stop_unresolved'])} | {f(r['tokens_est_after_stop_unresolved'])} | "
                 f"{f(r['changeplan_resolved_trajectories'])} | {p(r['changeplan_resolved_rate'])} |")
    L.append("")
    L.append("E は「未解決の作業記録で、最初に止めた歩より後に起きた M1・M2 の事象の数」(止めるきっかけの検査は含めない)。誤停止は「最後に解決した作業記録を、最後の歩より前で止めた件数」。")
    L.append("")
    for role in ROLES:
        name = ops[role] ["name"]
        lc = d["lean_check"] [name]
        head = {"primary": "主", "secondary": "副"}[role]
        if lc.get("decided_by") != "lean":
            why = lc.get("error") or f"終了コード {lc.get('returncode')}、問題 {f(lc.get('n_problems') or 0)} 件"
            L.append(f"- {head} `{name}`: **Lean の経路が失敗した({why})。この行は Python の制御の判断で、Lean の判断ではない。**")
        else:
            L.append(f"- {head} `{name}`: 行は `{lc['gate_lean']}` の制御が判断した結果から作った。入力 {f(lc['input_calls'])} 回のうち、Lean が判断したのは {f(lc['calls'])} 回"
                     f"(止めた後の {f(lc['after_stop'])} 回は判断なし)。読めない行 {f(lc['errors'])} 回。Lean の判断の内訳: "
                     + ", ".join(f"{k} {f(v)}" for k, v in sorted(lc["lean_actions"].items())) + "。")
        if lc.get("mismatches") is not None:
            L.append(f"  Python の制御との突き合わせ: 違った作業記録 {f(lc['trajectories_differing'])} 件、呼び出しの不一致 {f(lc['mismatches'])} 回"
                     f"(Python の呼び出し {f(lc['python_calls'])} 回)。表の行は"
                     + ("全項目で一致した。" if lc.get("table_equal_python")
                        else "比べていない(Lean の経路が失敗したため)。" if lc.get("table_equal_python") is None
                        else "**一致しない**(JSON の `python_path.rows` を参照)。"))
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------
# The test code path (also run by --dry-run-dev on the dev parquet)
# --------------------------------------------------------------------------

def test_path(side: str, parquet: str, freeze_path: str, log_path: str, out_json: str, out_md: str,
              out_traj: str, lean_dir: str, preflight_dir: str) -> tuple:
    """Guards -> Lean preflight (both operating points) -> "start" log line -> one pass, Lean decides
    -> outputs -> "done" log line. Returns (exit code, result dict or None)."""
    probs = guard_test(freeze_path, _HERE, OP_PATH, log_path, GATE_LEAN)
    if probs:
        print("refused:\n  " + "\n  ".join(probs), file=sys.stderr)
        return 2, None
    ops = load_op(OP_PATH)
    for r in ROLES:          # Lean must answer the synthetic calls as expected before the set is opened
        probs = lean_gate.preflight(ops[r], preflight_dir, LEAN_BIN, GATE_LEAN)
        if probs:
            print("refused (the set was not opened):\n  " + "\n  ".join(probs), file=sys.stderr)
            return 2, None
    freeze_info = {"path": os.path.abspath(freeze_path), "sha256": _sha(freeze_path)}
    names = {r: ops[r].name for r in ROLES}
    append_log(log_path, {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                          "side": side, "config": names, "status": "start",
                          "freeze_sha256": freeze_info["sha256"]})
    d = run_all(side, parquet, ops, out_json, out_md, out_traj, lean_dir, freeze_info)
    append_log(log_path, {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                          "side": side, "config": names, "status": "done",
                          "freeze_sha256": freeze_info["sha256"], "out_json": out_json,
                          "rows_read": d["input"] ["rows_read"]})
    return 0, d


# --------------------------------------------------------------------------
# Self-test of the guards (throw-away files only)
# --------------------------------------------------------------------------

def selftest(scratch: str) -> None:
    """Each case builds its own fresh directory under a new base in `scratch`;
    nothing is deleted (spec 13: no deletion tonight; clean-up later)."""
    import tempfile
    base = tempfile.mkdtemp(prefix="replay-selftest-", dir=scratch)
    n_case = [0]
    P, S = "ident_k2_job_raw", "gate_k6_job_raw"

    def setup(primary=P, secondary=S):
        n_case[0] += 1
        d = os.path.join(base, f"case{n_case[0]:02d}")
        (src) = os.path.join(d, "src")
        os.makedirs(src)
        for fn in ("a.py", "b.py"):
            with open(os.path.join(src, fn), "w") as f:
                f.write(f"# {fn}\n")
        op = os.path.join(d, "OPERATING_POINT.json")
        with open(op, "w") as f:
            json.dump({"primary": {"config": {"name": primary}}, "secondary": {"config": {"name": secondary}}}, f)
        lean = os.path.join(d, "Gate.lean")
        with open(lean, "w") as f:
            f.write("-- gate\n")
        fz = os.path.join(d, "FREEZE.json")
        write_freeze(fz, src, op, lean)
        return d, src, op, lean, fz, os.path.join(d, "TEST_RUNS.log")

    def refused(probs):
        return any("refused" in p for p in probs)

    # a fresh freeze passes
    d, src, op, lean, fz, log = setup()
    assert verify_freeze(fz, src, op, lean) == []
    assert "lean/Gate.lean" in json.load(open(fz))["files"]
    assert json.load(open(fz))["operating_point"] == {"primary": P, "secondary": S}
    assert guard_test(fz, src, op, log, lean) == []
    # after one started run, the next run is refused (the one-run rule ignores the names)
    append_log(log, {"side": "test", "config": {"primary": P, "secondary": S}, "status": "start"})
    assert refused(guard_test(fz, src, op, log, lean))
    # an unreadable line, or a line of another side, also counts as an earlier run
    for i, line in enumerate(("{broken start line", json.dumps({"side": "dev", "config": "x"}), "[1, 2]")):
        d2, src2, op2, lean2, fz2, log2 = setup()
        with open(log2, "w") as f:
            f.write(line + "\n")
        assert refused(guard_test(fz2, src2, op2, log2, lean2)), i
    # a hand-edited freeze naming another primary or secondary is refused; the log is never touched
    for role, other in (("primary", "ident_k1_job_raw"), ("secondary", "gate_k5_job_raw")):
        d, src, op, lean, fz, log = setup()
        rec = json.load(open(fz))
        rec["operating_point"] [role] = other
        with open(fz, "w") as f:
            json.dump(rec, f)
        assert guard_test(fz, src, op, log, lean) != []
        assert not os.path.exists(log)
    # an OPERATING_POINT.json naming an unknown configuration is refused
    d, src, op, lean, fz, log = setup(primary="no_such_config")
    assert any("unknown configuration" in p for p in guard_test(fz, src, op, log, lean))
    # edited code / added code / changed operating point / edited Lean gate / missing freeze
    d, src, op, lean, fz, log = setup()
    with open(os.path.join(src, "a.py"), "a") as f:
        f.write("x = 1\n")
    assert any("sha256 differs: src/a.py" in p for p in verify_freeze(fz, src, op, lean))
    d, src, op, lean, fz, log = setup()
    with open(os.path.join(src, "c.py"), "w") as f:
        f.write("# c\n")
    assert any("not in freeze: src/c.py" in p for p in verify_freeze(fz, src, op, lean))
    d, src, op, lean, fz, log = setup()
    with open(op, "w") as f:
        json.dump({"primary": {"config": {"name": "ident_k3_job_raw"}}, "secondary": {"config": {"name": S}}}, f)
    assert any("OPERATING_POINT" in p for p in verify_freeze(fz, src, op, lean))
    assert guard_test(fz, src, op, log, lean) != []
    d, src, op, lean, fz, log = setup()
    with open(lean, "a") as f:
        f.write("-- edited\n")
    assert any("sha256 differs: lean/Gate.lean" in p for p in verify_freeze(fz, src, op, lean))
    assert verify_freeze(os.path.join(d, "missing.json"), src, op, lean) != []
    # the vault check: path string, and a symlink into a (fake) vault through realpath
    assert in_vault(os.path.join(VAULT_ROOT, "2", "sealed", "trajs_test.parquet"))
    assert in_vault(os.path.join(VAULT_ROOT, "1", "x.parquet"))
    assert not in_vault(DEV_PARQUET)
    d, src, op, lean, fz, log = setup()
    fake_vault = os.path.join(d, "fake-vault")
    os.makedirs(os.path.join(fake_vault, "sealed"))
    link = os.path.join(d, "innocent.parquet")
    os.symlink(os.path.join(fake_vault, "sealed", "t.parquet"), link)
    assert in_vault(link, roots=(fake_vault,)) and not in_vault(DEV_PARQUET, roots=(fake_vault,))
    print(f"replay selftest ok ({n_case[0]} throw-away cases kept in {base})")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def _print_result(d: dict) -> None:
    rows = d["table"] ["rows"]
    for n in d["rows_order"]:
        r = rows[n]
        print(f"{n:22s} E={r['E_M1+M2']:5d} (M1 {r['E_M1']} M2 {r['E_M2']}) FS={r['false_stops']} "
              f"stopU={r['stopped_unresolved']} stepsAfter={r['steps_after_stop_unresolved']} "
              f"cpRes={r['changeplan_resolved_trajectories']}")
    print(json.dumps({"allowance_false_stops": d["allowance_false_stops"], "twoE": d["twoE"],
                      "summary": d["summary"], "decided_by": d["decided_by"], "timing": d.get("timing"),
                      "lean_check": {n: {k: lc.get(k) for k in ("all_equal", "table_equal_python", "input_calls", "calls",
                                                                 "after_stop", "errors", "n_problems", "python_calls",
                                                                 "mismatches", "trajectories_differing", "returncode",
                                                                 "lean_actions", "error")}
                                     for n, lc in d["lean_check"].items()}}, ensure_ascii=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--side", choices=("dev", "test"))
    ap.add_argument("--dry-run-dev", action="store_true",
                    help="the test code path end to end on the DEV parquet (never touches the vault)")
    ap.add_argument("--parquet", help="--side dev only (default data/dev/trajs.parquet)")
    ap.add_argument("--freeze", help="FREEZE.json (required for --side test; optional for --dry-run-dev)")
    ap.add_argument("--lean-check", action="store_true",
                    help="accepted for compatibility: Lean always decides, and the Python controllers are always compared")
    ap.add_argument("--limit", type=int, default=0, help="--side dev only")
    ap.add_argument("--write-freeze", metavar="PATH")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--scratch", help="directory for --selftest throw-away files")
    args = ap.parse_args(argv)

    if args.selftest:
        if not args.scratch:
            ap.error("--selftest needs --scratch DIR")
        selftest(args.scratch)
        return 0
    if args.write_freeze:
        d = write_freeze(args.write_freeze, _HERE, OP_PATH)
        print(json.dumps(d, indent=1, ensure_ascii=False))
        return 0
    if args.dry_run_dev and args.side:
        ap.error("--dry-run-dev and --side are exclusive")
    if not args.side and not args.dry_run_dev:
        ap.error("--side dev|test or --dry-run-dev is required")

    if args.side == "test":
        if not args.freeze:
            print("refused: --side test needs --freeze FREEZE.json", file=sys.stderr)
            return 2
        if args.parquet or args.limit:
            print("refused: --parquet and --limit are dev only", file=sys.stderr)
            return 2
        tdir = os.path.join(LANE, "out", "test")
        os.makedirs(tdir, exist_ok=True)
        rc, d = test_path("test", TEST_PARQUET, args.freeze, TEST_LOG,
                          os.path.join(tdir, "REPLAY_test.json"), os.path.join(tdir, "REPLAY_test.md"),
                          os.path.join(tdir, "replay_test.jsonl.gz"), os.path.join(LANE, "work"),
                          os.path.join(LANE, "work", "lean_preflight"))
    elif args.dry_run_dev:
        if args.parquet or args.limit:
            print("refused: the dry run reads the whole dev parquet, as the test run reads the whole test parquet",
                  file=sys.stderr)
            return 2
        if in_vault(DEV_PARQUET):
            print("refused: the dev parquet resolves into the vault", file=sys.stderr)
            return 2
        stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        ddir = os.path.join(LANE, "work", "dryrun", stamp)       # new and kept (no deletion tonight)
        os.makedirs(ddir)
        fz = args.freeze or os.path.join(ddir, "FREEZE.json")
        if not args.freeze:
            write_freeze(fz, _HERE, OP_PATH)                      # the commander's freeze step, on a throw-away copy
        rc, d = test_path("dryrun_dev", DEV_PARQUET, fz, os.path.join(ddir, "TEST_RUNS.log"),
                          os.path.join(LANE, "out", "REPLAY_dryrun_dev.json"),
                          os.path.join(LANE, "out", "REPLAY_dryrun_dev.md"),
                          os.path.join(LANE, "work", "replay_dryrun_dev.jsonl.gz"),
                          os.path.join(LANE, "work"), os.path.join(ddir, "lean_preflight"))
        print(f"dry run directory: {ddir}")
    else:
        if args.freeze:
            print("note: --freeze is ignored on the dev side", file=sys.stderr)
        parquet = args.parquet or DEV_PARQUET
        if in_vault(parquet):
            print("refused: the dev side never reads the vault (the test set runs once, via --side test)",
                  file=sys.stderr)
            return 2
        d = run_all("dev", parquet, load_op(OP_PATH), os.path.join(LANE, "out", "REPLAY_dev.json"),
                    os.path.join(LANE, "out", "REPLAY_dev.md"), os.path.join(LANE, "work", "replay_dev.jsonl.gz"),
                    os.path.join(LANE, "work"), None, args.limit)
        rc = 0
    if rc:
        return rc
    _print_result(d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
