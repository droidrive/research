#!/usr/bin/env python3
"""Lane B: count the fixed metric (M1, M2; spec 12.2) on the dev split and
re-score the OpenHands StuckDetector replay from B0 against it.

Reads only research/ideas/2/data/dev/trajs.parquet (dev split). `target` is
used for scoring only; neither the metric nor the detector sees it.

Outputs:
  out/M2.json  every number
  out/M2.md    Japanese report; every number in it is copied from M2.json
               by render() below (spec rule 2c)

Usage (from research/ideas/2):
  OMP_NUM_THREADS=2 nice -n 19 ../.venv/bin/python -I src/m2_report.py \
      --dev data/dev/trajs.parquet --b0 out/B0.json \
      --b0-work work/b0_dev_checks.jsonl.gz \
      --out-json out/M2.json --out-md out/M2.md
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import metric  # noqa: E402
import parse  # noqa: E402

COMPARATORS = {
    # main comparator: action = command text, result = full observation text
    "a_exact": parse.ExactMatchDetector("command", "text"),
    # sensitivity: shell results compared by command only (no exit code in the logs)
    "a_exact_loose": parse.ExactMatchDetector("command", "loose"),
}
KINDS = ("M1", "M2", "M1+M2")


def _kind_match(ev_kind: str, k: str) -> bool:
    return k == "M1+M2" or ev_kind == k


def analyse(row: dict) -> dict:
    steps = parse.to_steps(row["trajectory"])
    det = metric.check_details(steps)
    evs = [(r["step_index"], r["kind"], r["m2_line"]) for r in det if r["kind"]]
    stops = {name: d.first_stop(steps)[0] for name, d in COMPARATORS.items()}
    chars = [len(s.thought) + len(s.action or "") + len(s.obs or "") for s in steps]
    suffix = [0] * (len(chars) + 1)
    for i in range(len(chars) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + chars[i]
    return {
        "row_key": row["row_key"],
        "repo": row["repo"],
        "last_step": len(steps) - 1,
        "events": evs,
        "stops": stops,
        "suffix_chars": suffix,
        "n_script": sum(1 for r in det if r["check_kind"] == "script"),
        "n_script_full": sum(1 for r in det if r["script_fully_observed"]),
        "n_script_line": sum(1 for r in det if r["m2_line"] is not None),
        "n_both": sum(1 for r in det if r["m1"] and r["m2"]),
        "any_test_full": any(r["test_fully_observed"] for r in det),
        "any_script_line": any(r["m2_line"] is not None for r in det),
    }


def compute(recs: list[dict], targets: dict) -> dict:
    n = len(recs)
    n_res = sum(1 for r in recs if targets[r["row_key"]])
    n_unres = n - n_res
    allowance_extra = n_res // 200
    out: dict = {
        "metric_version": metric.METRIC_VERSION,
        "n_trajectories": n, "n_resolved": n_res, "n_unresolved": n_unres,
    }
    # ---- readability -------------------------------------------------------
    out["readability"] = {
        "script_runs": sum(r["n_script"] for r in recs),
        "script_runs_fully_observed": sum(r["n_script_full"] for r in recs),
        "script_runs_with_final_exception_line": sum(r["n_script_line"] for r in recs),
        "trajectories_with_fully_observed_test_result": sum(r["any_test_full"] for r in recs),
        "trajectories_with_readable_script_exception": sum(r["any_script_line"] for r in recs),
        "trajectories_readable_for_m1_or_m2": sum(r["any_test_full"] or r["any_script_line"] for r in recs),
        "checks_meeting_m1_and_m2_counted_as_m1": sum(r["n_both"] for r in recs),
    }
    out["readability"] ["trajectories_readable_for_m1_or_m2_share"] = round(
        out["readability"] ["trajectories_readable_for_m1_or_m2"] / n, 6)
    # ---- event counts, concentration, cap ----------------------------------
    ev_stats = {}
    for k in KINDS:
        unres_n = res_n = unres_t = res_t = 0
        by_repo = collections.Counter()
        res_traj_by_repo = collections.Counter()
        per_traj = []
        fs_false = fs_stopped_res = 0
        fs_steps_after = fs_chars_after = 0
        bare = 0
        exc_types = collections.Counter()
        for r in recs:
            ev = [e for e in r["events"] if _kind_match(e[1], k)]
            if not ev:
                continue
            first = min(e[0] for e in ev)
            if targets[r["row_key"]]:
                res_n += len(ev)
                res_t += 1
                res_traj_by_repo[r["repo"]] += 1
                fs_stopped_res += 1
                if first < r["last_step"]:
                    fs_false += 1
            else:
                unres_n += len(ev)
                unres_t += 1
                by_repo[r["repo"]] += len(ev)
                per_traj.append(len(ev))
                fs_steps_after += r["last_step"] - first
                fs_chars_after += r["suffix_chars"] [first + 1]
                for e in ev:
                    if e[1] == "M2":
                        line = e[2].rstrip()
                        if ":" not in line:
                            bare += 1
                        exc_types[line.split(":", 1)[0]] += 1
        per_traj.sort(reverse=True)
        cap = unres_n - unres_t
        top5 = by_repo.most_common(5)
        ev_stats[k] = {
            "unresolved_events": unres_n,
            "unresolved_trajectories_with_any": unres_t,
            "resolved_events": res_n,
            "resolved_trajectories_with_any": res_t,
            "repos_with_unresolved_events": len(by_repo),
            "top5_repos_share_of_unresolved_events": round(sum(v for _, v in top5) / unres_n, 6) if unres_n else None,
            "top5_repos": [[a, b] for a, b in top5],
            "max_unresolved_events_in_one_trajectory": per_traj[0] if per_traj else 0,
            "top10_trajectories_share_of_unresolved_events": round(sum(per_traj[:10]) / unres_n, 6) if unres_n else None,
            "repos_with_resolved_event_trajectories": len(res_traj_by_repo),
            "max_resolved_event_trajectories_in_one_repo": max(res_traj_by_repo.values()) if res_traj_by_repo else 0,
            # a controller that must see one repeat first can save at most every event after the first one
            "cap_E_see_one_first": cap,
            "cap_share_see_one_first": round(cap / unres_n, 6) if unres_n else None,
            # reference only (not a controller under test): stop at the first event of this kind
            "fastest_stop_false_stops": fs_false,
            "fastest_stop_stopped_resolved": fs_stopped_res,
            "fastest_stop_steps_after_stop_unresolved": fs_steps_after,
            "fastest_stop_chars_after_stop_unresolved": fs_chars_after,
        }
        if k != "M1":
            ev_stats[k] ["m2_events_bare_exception_type_unresolved"] = bare
            ev_stats[k] ["m2_top_exception_types_unresolved"] = [[a, b] for a, b in exc_types.most_common(8)]
    out["events"] = ev_stats
    # ---- StuckDetector replay scored on M1 / M2 / M1+M2 --------------------
    ctrl = {}
    for name in COMPARATORS:
        stopped_unres = stopped_res = false_stops = 0
        steps_after = chars_after = 0
        E = {k: 0 for k in KINDS}
        for r in recs:
            s = r["stops"] [name]
            if s is None:
                continue
            if targets[r["row_key"]]:
                stopped_res += 1
                if s < r["last_step"]:
                    false_stops += 1
            else:
                stopped_unres += 1
                steps_after += r["last_step"] - s
                chars_after += r["suffix_chars"] [s + 1]
                for e in r["events"]:
                    if e[0] > s:
                        for k in KINDS:
                            if _kind_match(e[1], k):
                                E[k] += 1
        c = {
            "stopped_unresolved": stopped_unres,
            "stopped_resolved": stopped_res,
            "false_stops": false_stops,
            "false_stop_rate": round(false_stops / n_res, 6) if n_res else None,
            "success_rate_drop_all_trajectories": round(false_stops / n, 6) if n else None,
            "steps_after_stop_unresolved": steps_after,
            "chars_after_stop_unresolved": chars_after,
            "tokens_est_after_stop_unresolved": chars_after // 4,
            "false_stop_allowance": false_stops + allowance_extra,
        }
        for k in KINDS:
            den = ev_stats[k] ["unresolved_events"]
            cap = ev_stats[k] ["cap_E_see_one_first"]
            c[f"E_{k}"] = E[k]
            c[f"E_{k}_share"] = round(E[k] / den, 6) if den else None
            c[f"twoE_{k}"] = 2 * E[k]
            c[f"cap_reaches_twoE_{k}"] = cap >= 2 * E[k]
            c[f"fastest_stop_within_allowance_{k}"] = (
                ev_stats[k] ["fastest_stop_false_stops"] <= false_stops + allowance_extra)
        ctrl[name] = c
    out["comparators"] = ctrl
    out["allowance_extra_floor_n_resolved_over_200"] = allowance_extra
    # ---- reference only: stop at the k-th M1+M2 event of the trajectory ----
    # (the simplest family of controllers that must see repeats first; not a
    # controller under test, it shows the E / false-stop trade-off of the metric)
    kth = []
    den = ev_stats["M1+M2"] ["unresolved_events"]
    for k in range(1, 7):
        E = fs = stopped_res = steps_after = chars_after = 0
        for r in recs:
            st = sorted(e[0] for e in r["events"])
            if len(st) < k:
                continue
            s = st[k - 1]
            if targets[r["row_key"]]:
                stopped_res += 1
                fs += s < r["last_step"]
            else:
                E += len(st) - k
                steps_after += r["last_step"] - s
                chars_after += r["suffix_chars"] [s + 1]
        row = {"k": k, "E": E, "E_share": round(E / den, 6) if den else None,
               "false_stops": fs, "false_stop_rate": round(fs / n_res, 6) if n_res else None,
               "steps_after_stop_unresolved": steps_after,
               "chars_after_stop_unresolved": chars_after}
        for name in COMPARATORS:
            row[f"within_allowance_{name}"] = fs <= ctrl[name] ["false_stop_allowance"]
            row[f"reaches_twoE_{name}"] = E >= ctrl[name] ["twoE_M1+M2"]
        kth.append(row)
    out["kth_event_stop_reference_M1+M2"] = kth
    # spec 12.4 selection rule applied to this reference family (dev only):
    # false stops within the main comparator's allowance, largest E
    ok = [r for r in kth if r["within_allowance_a_exact"]]
    out["kth_selected_by_rule_12_4_vs_a_exact"] = max(ok, key=lambda r: (r["E"], -r["k"])) if ok else None
    return out


def check_b0(out: dict, recs: list[dict], b0_path: str, work_path: str) -> dict:
    b0 = json.load(open(b0_path))
    o, m1 = b0["opportunity"], out["events"] ["M1"]
    pairs = {
        "M1_unresolved_events": (m1["unresolved_events"], o["npr_total_unresolved_denominator"]),
        "M1_unresolved_trajectories": (m1["unresolved_trajectories_with_any"], o["unresolved_with_npr"]),
        "M1_resolved_events": (m1["resolved_events"], o["npr_total_resolved"]),
        "M1_resolved_trajectories": (m1["resolved_trajectories_with_any"], o["resolved_with_npr"]),
        "M1_top5_share": (m1["top5_repos_share_of_unresolved_events"], o["top5_repos_share_of_unresolved_npr"]),
        "M1_repos": (m1["repos_with_unresolved_events"], o["repos_with_unresolved_npr"]),
    }
    for name in COMPARATORS:
        a, b = out["comparators"] [name], b0["controllers"] [name]
        pairs[f"{name}_E_M1"] = (a["E_M1"], b["E_saved_npr_unresolved"])
        pairs[f"{name}_false_stops"] = (a["false_stops"], b["false_stops"])
        pairs[f"{name}_stopped_unresolved"] = (a["stopped_unresolved"], b["stopped_unresolved"])
        pairs[f"{name}_steps_after"] = (a["steps_after_stop_unresolved"], b["steps_after_stop_unresolved"])
        pairs[f"{name}_chars_after"] = (a["chars_after_stop_unresolved"], b["chars_after_stop_unresolved"])
    mism = {k: v for k, v in pairs.items() if v[0] != v[1]}
    # per-trajectory stops against the B0 work file
    stop_mism = 0
    npr_mism = 0
    seen = 0
    by_key = {r["row_key"]: r for r in recs}
    with gzip.open(work_path, "rt") as f:
        for line in f:
            w = json.loads(line)
            r = by_key.get(w["row_key"])
            if r is None:
                stop_mism += 1
                continue
            seen += 1
            for name in COMPARATORS:
                if w["stops"] [name] != r["stops"] [name]:
                    stop_mism += 1
            b0_npr = sorted(c["step"] for c in w["checks"] if c["npr"])
            ours = sorted(e[0] for e in r["events"] if e[1] == "M1")
            if b0_npr != ours:
                npr_mism += 1
    return {
        "aggregate_pairs_checked": len(pairs),
        "aggregate_mismatches": {k: list(v) for k, v in mism.items()},
        "work_rows_compared": seen,
        "per_row_stop_mismatches": stop_mism,
        "per_row_m1_step_mismatches": npr_mism,
        "reproduces_b0": not mism and stop_mism == 0 and npr_mism == 0 and seen == len(recs),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--b0", required=True)
    ap.add_argument("--b0-work", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.render_only:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(args.dev)
        recs, targets = [], {}
        for batch in pf.iter_batches(batch_size=500, columns=["row_key", "repo", "target", "trajectory"]):
            for row in batch.to_pylist():
                targets[row["row_key"]] = bool(row["target"])  # scoring only
                recs.append(analyse(row))
        out = compute(recs, targets)
        out["b0_consistency"] = check_b0(out, recs, args.b0, args.b0_work)
        out["input"] = {"dev_parquet": args.dev, "rows_read": len(recs)}
        out["baseline_source"] = json.load(open(args.b0))["baseline_source"]
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
    d = json.load(open(args.out_json))
    from m2_render import render  # noqa: E402
    with open(args.out_md, "w") as f:
        f.write(render(d))
    print(json.dumps({"events": {k: {kk: v[kk] for kk in ("unresolved_events", "unresolved_trajectories_with_any",
                                                          "resolved_events", "resolved_trajectories_with_any",
                                                          "top5_repos_share_of_unresolved_events",
                                                          "cap_E_see_one_first", "fastest_stop_false_stops")}
                                 for k, v in d["events"].items()},
                      "comparators": d["comparators"], "b0": d["b0_consistency"],
                      "readability": d["readability"]}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
