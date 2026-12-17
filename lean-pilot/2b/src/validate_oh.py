#!/usr/bin/env python3
"""Lane B2: validate the OpenHands reader (src/parse_oh.py) on OH-dev only
(research/ideas/2b/data/oh_dev.parquet). The sealed T3 side is never read here.

For each trajectory and each cd_mode ("footer" = the adapter's declared default, "keep" = the
strict reading), the adapted steps go through the FROZEN code unchanged:
  metric.check_details / metric.events (M1, M2), gate.analyse_steps with the frozen primary
  (ident_k2_job_raw) and secondary (gate_k6_job_raw), StuckDetector (a) (gate.STUCK_DET) and
  (a'') (parse.ExactMatchDetector("command", "loose")), the step cap 42 (part 1's dev value), and
  gate.score for the comparison rows. OH-dev is the reader-format side: nothing here chooses a
  setting; the rows only show that the pipeline runs end to end on OpenHands data.

Usage (from research/ideas/2b):
  OMP_NUM_THREADS=2 nice -n 19 ../.venv/bin/python -B -I src/validate_oh.py \
      --parquet data/oh_dev.parquet --out-json out/OH_READER.json \
      --work work/b2-ohparse/oh_dev_traj.jsonl.gz [--limit N]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import parse_oh  # noqa: E402  (adds the frozen src to sys.path)
import parse     # noqa: E402  (frozen)
import metric    # noqa: E402  (frozen)
import gate      # noqa: E402  (frozen)

PRIMARY = gate.CONFIG_BY_NAME["ident_k2_job_raw"]
SECONDARY = gate.CONFIG_BY_NAME["gate_k6_job_raw"]
STUCK_LOOSE = "stuck_a_loose"
LOOSE_DET = parse.ExactMatchDetector("command", "loose")
NO_CONTROL = "no_control"
STEP_CAP_VALUE = 42            # part 1's dev choice (research/ideas/2/out/DEVTABLE.md), unchanged
NAMES = [NO_CONTROL, gate.STUCK, STUCK_LOOSE, gate.STEP_CAP, PRIMARY.name, SECONDARY.name]


def last_obs_counterfactual(steps: list) -> list:
    """DIAGNOSTIC ONLY (never a table row): the OH export ends with the last tool call and no
    observation (the conversation is the input of the last LLM call plus its output). Give the
    last step the observation of the latest earlier step with the same action text, to ask
    whether the port's action/observation equality agrees with OpenHands' own StuckDetector."""
    if not steps or steps[-1].obs is not None or steps[-1].action is None:
        return steps
    last = steps[-1]
    for st in reversed(steps[:-1]):
        if st.action == last.action and st.obs is not None:
            return steps[:-1] + [parse.Step(last.idx, last.thought, last.action, st.obs)]
    return steps


def analyse(row: dict, mode: str) -> tuple[dict, dict]:
    steps, metas = parse_oh.oh_to_steps_meta(row["trajectory"], mode)
    rec = gate.analyse_steps(steps, [PRIMARY, SECONDARY])
    rec["row_key"] = row["trajectory_id"]
    rec["repo"] = row["repo"]
    rec["stops"] [STUCK_LOOSE] = LOOSE_DET.first_stop(steps)[0]
    rec["changeplan_before_stop"] [STUCK_LOOSE] = 0
    rec["stops"] [NO_CONTROL] = None
    rec["changeplan_before_stop"] [NO_CONTROL] = 0
    s_a, why_a = gate.STUCK_DET.first_stop(steps)
    assert s_a == rec["stops"] [gate.STUCK]
    det = metric.check_details(steps)
    # diagnostics (reader only; no decision uses them)
    d = collections.Counter()
    cwd_seen = None
    by_step = {x["step_index"]: x for x in det}
    for st, me in zip(steps, metas):
        d["steps"] += 1
        d[f"tool_{me.tool}"] += 1
        if me.tool == "execute_bash":
            d["bash"] += 1
            d["bash_returned"] += bool(me.returned)
            d["bash_timed_out"] += me.timed_out
            d["bash_not_executed"] += me.not_executed
            d["bash_cd_stripped"] += me.cd_target is not None
            d["bash_truncated"] += me.truncated
            d["bash_is_input"] += me.is_input
            d["bash_empty_command"] += (me.raw_command or "").strip() == ""
        d["tool_error"] += me.tool_error
        d["no_obs"] += st.obs is None
        d["bad_arguments"] += me.bad_arguments
        x = by_step.get(st.idx)
        if x is not None:
            d["checks"] += 1
            d["checks_bash"] += me.tool == "execute_bash"
            if me.cd_target is not None and cwd_seen is not None and me.cd_target.rstrip("/") != cwd_seen.rstrip("/"):
                d["checks_cd_target_ne_prev_cwd"] += 1
            if cwd_seen is None:
                d["checks_before_any_cwd"] += 1
            if me.truncated:
                d["checks_truncated"] += 1
                d["checks_truncated_complete"] += bool(x["test_fully_observed"] or x["script_fully_observed"])
        if me.cwd:
            cwd_seen = me.cwd
    rec["_check_summary"] = {
        "n_checks": len(det),
        "n_test_checks": sum(1 for x in det if x["check_kind"] != "script"),
        "n_script_checks": sum(1 for x in det if x["check_kind"] == "script"),
        "test_complete": sum(1 for x in det if x["test_fully_observed"]),
        "test_complete_nonempty": 0,
        "script_complete": sum(1 for x in det if x["script_fully_observed"]),
        "script_complete_with_line": sum(1 for x in det if x["m2_line"] is not None),
        "m1": sum(1 for x in det if x["kind"] == "M1"),
        "m2": sum(1 for x in det if x["kind"] == "M2"),
    }
    chk = parse.find_checks(steps)
    rec["_check_summary"] ["test_complete_nonempty"] = sum(1 for c in chk if c.fully_observed and c.fail_ids)
    rec["_stuck_reason"] = why_a
    if "AgentStuckInLoopError" in (row.get("exit_status") or ""):
        cf = last_obs_counterfactual(steps)
        rec["_cf"] = {"a": gate.STUCK_DET.first_stop(cf), "loose": LOOSE_DET.first_stop(cf),
                      "last_action_repeats_prev": len(steps) > 1 and steps[-1].action == steps[-2].action}
    return rec, dict(d)


def summarize(recs: list, diags: list, targets: dict, exit_status: dict) -> dict:
    n = len(recs)
    out = {"n_trajectories": n, "n_resolved": sum(1 for r in recs if targets[r["row_key"]])}
    out["n_unresolved"] = n - out["n_resolved"]
    cov = collections.Counter()
    ev = collections.Counter()
    tot = collections.Counter()
    for r in recs:
        cs = r["_check_summary"]
        side = "resolved" if targets[r["row_key"]] else "unresolved"
        cov["any_check"] += cs["n_checks"] > 0
        cov["test_check"] += cs["n_test_checks"] > 0
        cov["test_complete"] += cs["test_complete"] > 0
        cov["test_complete_nonempty"] += cs["test_complete_nonempty"] > 0
        cov["script_complete"] += cs["script_complete"] > 0
        cov["any_complete_result"] += (cs["test_complete"] + cs["script_complete"]) > 0
        for k, v in cs.items():
            tot[k] += v
        for e in r["events"]:
            ev[f"{e[1]}_{side}"] += 1
        ev[f"traj_with_event_{side}"] += bool(r["events"])
    out["coverage_trajectories"] = {k: v for k, v in sorted(cov.items())}
    out["coverage_share"] = {k: round(v / n, 6) for k, v in sorted(cov.items())}
    out["check_totals"] = dict(sorted(tot.items()))
    out["events"] = dict(sorted(ev.items()))
    dd = collections.Counter()
    for d in diags:
        dd.update(d)
    out["reader_diagnostics"] = dict(sorted(dd.items()))
    # OpenHands' own StuckDetector fired during collection (exit_status AgentStuckInLoopError)
    ag = [r for r in recs if "AgentStuckInLoopError" in (exit_status.get(r["row_key"]) or "")]
    ag_res = {"n": len(ag)}
    for name in (gate.STUCK, STUCK_LOOSE):
        fired = [r for r in ag if r["stops"] [name] is not None]
        dist = sorted(r["last_step"] - r["stops"] [name] for r in fired)
        ag_res[name] = {"fired": len(fired), "at_last_step": sum(1 for x in dist if x == 0),
                        "within_3_steps_of_end": sum(1 for x in dist if x <= 3),
                        "median_steps_before_end": dist[len(dist) // 2] if dist else None}
    cf = [r["_cf"] for r in ag if "_cf" in r]
    ag_res["counterfactual_last_obs_diagnostic_only"] = {
        "n": len(cf),
        "a_fires": sum(1 for x in cf if x["a"] [0] is not None),
        "loose_fires": sum(1 for x in cf if x["loose"] [0] is not None),
        "a_reasons": dict(collections.Counter(x["a"] [1] for x in cf if x["a"] [1]).most_common()),
        "last_action_repeats_previous": sum(1 for x in cf if x["last_action_repeats_prev"]),
    }
    ag_res["counterfactual_last_obs_diagnostic_only"] ["a_fires_at_last_step"] = sum(
        1 for r in ag if "_cf" in r and r["_cf"] ["a"] [0] == r["last_step"])
    out["openhands_own_stuck_runs"] = ag_res
    reasons = collections.Counter(r["_stuck_reason"] for r in recs if r["_stuck_reason"])
    out["stuck_a_reasons"] = dict(reasons.most_common())
    gate.apply_step_cap(recs, STEP_CAP_VALUE)
    out["table"] = gate.score(recs, targets, NAMES)
    allowance = out["table"] ["rows"] [gate.STUCK] ["false_stops"] + out["n_resolved"] // 200
    out["allowance_false_stops_reference"] = allowance
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--modes", default=",".join(parse_oh.CD_MODES))
    ap.add_argument("--merge", nargs="*", help="merge per-mode JSON files into --out-json and exit")
    args = ap.parse_args(argv)
    if args.merge:
        parts = [json.load(open(p)) for p in args.merge]
        res = dict(parts[0])
        res["modes"] = {}
        for p in parts:
            assert p["input"] == parts[0] ["input"]
            res["modes"].update(p["modes"])
        res["seconds"] = [p["seconds"] for p in parts]
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
        print("merged", list(res["modes"]))
        return 0
    modes = [m for m in args.modes.split(",") if m]
    assert all(m in parse_oh.CD_MODES for m in modes)
    rp = os.path.realpath(args.parquet)
    if "/.cache/dd-ideas-vault/" in rp or not rp.endswith("oh_dev.parquet"):
        print("refused: OH-dev only", file=sys.stderr)
        return 2
    import pyarrow.parquet as pq

    t0 = time.time()
    pf = pq.ParquetFile(args.parquet)
    recs = {m: [] for m in modes}
    diags = {m: [] for m in modes}
    targets, exit_status = {}, {}
    done = 0
    for batch in pf.iter_batches(batch_size=200, columns=["trajectory_id", "repo", "trajectory", "exit_status", "resolved"]):
        for row in batch.to_pylist():
            targets[row["trajectory_id"]] = bool(row["resolved"])        # scoring only
            exit_status[row["trajectory_id"]] = row["exit_status"]
            for m in modes:
                r, d = analyse(row, m)
                recs[m].append(r)
                diags[m].append(d)
            done += 1
            if args.limit and done >= args.limit:
                break
        if args.limit and done >= args.limit:
            break
    res = {"adapter_version": parse_oh.ADAPTER_VERSION, "gate_version": gate.GATE_VERSION,
           "ident_version": gate.GATE_IDENT_VERSION, "metric_version": metric.METRIC_VERSION,
           "input": {"parquet": os.path.relpath(args.parquet), "rows_read": done,
                     "sha256": gate.sha256_file(args.parquet)},
           "names": NAMES, "step_cap": STEP_CAP_VALUE, "default_cd_mode": "footer", "modes": {}}
    for m in modes:
        res["modes"] [m] = summarize(recs[m], diags[m], targets, exit_status)
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    os.makedirs(os.path.dirname(os.path.abspath(args.work)), exist_ok=True)
    with gzip.open(args.work, "wt") as f:
        for m in modes:
            for i, r in enumerate(recs[m]):
                f.write(json.dumps({"mode": m, "row_key": r["row_key"], "repo": r["repo"],
                                    "resolved_scoring_only": targets[r["row_key"]],
                                    "exit_status": exit_status[r["row_key"]], "last_step": r["last_step"],
                                    "events": r["events"], "stops": r["stops"], "checks": r["_check_summary"],
                                    "stuck_reason": r["_stuck_reason"], "counts": r["counts"],
                                    "diag": diags[m] [i]}, ensure_ascii=False) + "\n")
    for m in modes:
        s = res["modes"] [m]
        print(m, json.dumps({"n": s["n_trajectories"], "coverage_share": s["coverage_share"], "events": s["events"]}))
        for nm in NAMES:
            rw = s["table"] ["rows"] [nm]
            print("  ", nm, {k: rw[k] for k in ("E_M1", "E_M2", "E_M1+M2", "false_stops", "steps_after_stop_unresolved")})
    print("seconds", res["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
