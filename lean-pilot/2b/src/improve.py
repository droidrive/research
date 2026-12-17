#!/usr/bin/env python3
"""Lane B2 (#2 Lean Pilot, improvement): evaluate the improvement candidates on the FIRST PART'S
DEV split only (research/ideas/2/data/dev/trajs.parquet), score them with the frozen metric and
the frozen scoring (research/ideas/2/src: metric.events, gate.score), and apply the selection
rule that spec B (research/ideas/PUSH2-2026-12-17.md) fixed before the run.

Candidates (declared before the run, 18 of at most 20; src/controller2.py):
  (a) the frozen primary gate (ident_k2_job_raw) + a StuckDetector signal with its own budget:
      stop at the R-th firing, R = 1..4, rules "all" (the detector as ported) or "rae" (only
      "repeating_action_error")                                                  8 configurations
  (b) the primary gate with detection on the normalized exception line ("norm2"), with k = 2
      (the primary's credits) and k = 3 (one more credit, since normalization merges more
      failures into "identical")                                                 2 configurations
  (c) (a) x (b): the normalized gate with k = 2 + the same eight StuckDetector budgets
                                                                                 8 configurations
Selection (spec B, fixed before the run): among the candidates whose dev false stops are at most
StuckDetector (a)'s dev false stops + floor(n_resolved / 200) AND whose E(M1+M2) is at least the
frozen primary's dev E, the one with the most steps after the stop in unresolved trajectories.
Ties (declared here, before the run): fewer false stops, then larger E(M1+M2), then fewer resolved
trajectories with a notification, then the earlier candidate in the declared order.
If no candidate qualifies: "none qualifies" (no improved version; only the frozen primary is
confirmed on the new test sets).

Reference rows (not candidates): no control, StuckDetector (a) (the frozen port), the frozen primary
(the frozen gate.GateState), and the same primary through controller2 (must match it exactly).

Checks written to IMPROVE.json:
  * the frozen primary and StuckDetector (a) rows equal research/ideas/2/out/GATE.json;
  * controller2's primary equals the frozen GateState on every trajectory (stop and notifications);
  * StuckFirings("all")'s first firing equals the frozen first_stop() on every trajectory;
  * every candidate's stop equals min(its gate's stop, the R-th firing) on every trajectory;
  * standalone controllers (own reader) equal the shared-reader pass on a random sample;
  * prefix causality: on a random sample, the decisions on a prefix equal those on the full run.

Usage (from research/ideas/2b):
  OMP_NUM_THREADS=2 nice -n 19 ../.venv/bin/python -B -I src/improve.py \
      --dev ../2/data/dev/trajs.parquet --out-json out/IMPROVE.json --out-md out/IMPROVE.md \
      --work work/b2-improve/improve_dev_traj.jsonl.gz --op out/IMPROVE_OPERATING_POINT.json
  ../.venv/bin/python -B -I src/improve.py --out-json out/IMPROVE.json --out-md out/IMPROVE.md --render-only
"""
from __future__ import annotations

import argparse
import collections
import datetime
import gzip
import hashlib
import json
import os
import random
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import controller2 as c2  # noqa: E402  (adds the frozen src to sys.path)
import gate  # noqa: E402  (frozen)
import metric  # noqa: E402  (frozen)
import parse  # noqa: E402  (frozen)

LANE = os.path.dirname(_HERE)                                       # research/ideas/2b
FROZEN_LANE = os.path.dirname(c2.FROZEN_SRC)                         # research/ideas/2
FROZEN_GATE_JSON = os.path.join(FROZEN_LANE, "out", "GATE.json")
VAULT_ROOT = os.path.abspath(os.environ.get("VAULT_ROOT", "vault"))  # string check only; never opened
IMPROVE_VERSION = "improve-b2-2026-12-17"

P = "ident_k2_job_raw"                 # the frozen primary (first part)
REF_P = "frozen:" + P                  # its row from the frozen gate.GateState
NO_CONTROL = "no_control"
STUCK = gate.STUCK                     # "stuck_a"
CHECK_P = c2.PRIMARY_FROZEN.name       # the same primary through controller2 (check row)

SD_VARIANTS = [(sd, R) for sd in ("all", "rae") for R in (1, 2, 3, 4)]
CANDIDATES = (
    [("a", c2.Config2(2, "raw", sd, R)) for sd, R in SD_VARIANTS]
    + [("b", c2.Config2(2, "norm2", "none", 0)), ("b", c2.Config2(3, "norm2", "none", 0))]
    + [("c", c2.Config2(2, "norm2", sd, R)) for sd, R in SD_VARIANTS]
)
CAND_NAMES = [c.name for _, c in CANDIDATES]
GROUP = {c.name: g for g, c in CANDIDATES}
assert len(CANDIDATES) <= 20 and len(set(CAND_NAMES)) == len(CAND_NAMES)
GATE_ONLY = {c.name: c2.Config2(c.k, c.detect, "none", 0).name for _, c in CANDIDATES}
CHECK_CONFIGS = [c2.PRIMARY_FROZEN]          # sd = none gates needed for the min() check
for _, c in CANDIDATES:
    g = c2.Config2(c.k, c.detect, "none", 0)
    if g.name not in [x.name for x in CHECK_CONFIGS] + CAND_NAMES:
        CHECK_CONFIGS.append(g)

SELECTION_RULE = ("spec B (PUSH2-2026-12-17.md): qualify = dev false stops <= StuckDetector (a) dev false "
                  "stops + floor(n_resolved/200) AND dev E(M1+M2) >= the frozen primary's dev E(M1+M2); "
                  "choose the qualifying candidate with the most steps after the stop in unresolved "
                  "trajectories; if none qualifies, no improved version")
TIE_BREAKS = ("fewer false stops; larger E(M1+M2); fewer resolved trajectories with a notification; "
              "earlier in the declared order")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def in_vault(path: str) -> bool:
    cands = {os.path.normpath(os.path.abspath(path)), os.path.realpath(path)}
    return any(p == VAULT_ROOT or p.startswith(VAULT_ROOT + os.sep) for p in cands)


# --------------------------------------------------------------------------
# One trajectory, one pass (target is not passed in)
# --------------------------------------------------------------------------

def analyse_steps(steps: list) -> dict:
    reader = gate.CheckReader()
    ref = gate.GateState(gate.CONFIG_BY_NAME[P])
    ctrls = {c.name: c2.Controller2(c) for c in CHECK_CONFIGS + [c for _, c in CANDIDATES]}
    live = list(ctrls.values())
    sf_all, sf_rae = c2.StuckFirings("all"), c2.StuckFirings("rae")
    fires_all, fires_rae = [], []
    prev_raw, prev_n2, merges = {}, {}, []    # script re-runs that only the normalized line calls identical
    for st in steps:                         # online: every controller sees the same prefix
        chk = c2.add_norm2(reader.read(st))
        ref.on_check(chk)
        for c in live:
            c.feed(st, chk, chk_given=True)
        live = [c for c in live if c.stop is None]
        f = sf_all.feed(st)
        if f:
            fires_all.append([st.idx, f])
        f = sf_rae.feed(st)
        if f:
            fires_rae.append(st.idx)
        if chk is not None and chk["fresh"]:
            sc = chk["scope"]
            if (sc in prev_raw and chk["src"] == "script" and chk["raw"] and chk["norm2"] == prev_n2[sc]
                    and chk["raw"] != prev_raw[sc]):
                merges.append([st.idx, next(iter(prev_raw[sc]))[2:], next(iter(chk["raw"]))[2:]])
            prev_raw[sc], prev_n2[sc] = chk["raw"], chk["norm2"]
    chars = [len(s.thought) + len(s.action or "") + len(s.obs or "") for s in steps]
    suffix = [0] * (len(chars) + 1)
    for i in range(len(chars) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + chars[i]
    stuck_stop, stuck_rule = gate.STUCK_DET.first_stop(steps)
    rec = {
        "last_step": len(steps) - 1,
        "events": [[e["step_index"], e["kind"]] for e in metric.events(steps)],    # scoring only
        "suffix_chars": suffix,
        "stops": {NO_CONTROL: None, STUCK: stuck_stop, REF_P: ref.stop},
        "changeplan_before_stop": {NO_CONTROL: 0, STUCK: 0, REF_P: ref.counts[gate.CHANGE]},
        "counts": {REF_P: dict(ref.counts)},
        "stop_reason": {STUCK: stuck_rule},
        "fires_all": fires_all,
        "fires_rae": fires_rae,
        "norm_merges": merges,
    }
    for name, c in ctrls.items():
        rec["stops"] [name] = c.stop
        rec["changeplan_before_stop"] [name] = c.notifications
        rec["counts"] [name] = {"changePlan": c.n_changeplan, "warn": c.n_warn,
                               gate.EXPLORE: c.gs.counts[gate.EXPLORE],
                               "stall_identical": c.gs.counts["stall_identical"],
                               "stall_new_failure": c.gs.counts["stall_new_failure"]}
        rec["stop_reason"] [name] = c.stop_reason
    return rec


def expected_stop(rec: dict, cfg: c2.Config2):
    """min(the gate's own stop, the step of the R-th firing): the composition the controller should be."""
    g = rec["stops"] [GATE_ONLY[cfg.name]]
    if cfg.sd == "none":
        return g
    fires = [x[0] for x in rec["fires_all"]] if cfg.sd == "all" else rec["fires_rae"]
    f = fires[cfg.R - 1] if len(fires) >= cfg.R else None
    cands = [x for x in (g, f) if x is not None]
    return min(cands) if cands else None


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def select(table: dict) -> dict:
    rows = table["rows"]
    allowance = rows[STUCK] ["false_stops"] + table["n_resolved"] // 200
    e_ref = rows[REF_P] ["E_M1+M2"]
    order = {n: i for i, n in enumerate(CAND_NAMES)}
    verdict = {}
    for n in CAND_NAMES:
        r = rows[n]
        verdict[n] = {"false_stops_ok": r["false_stops"] <= allowance, "E_ok": r["E_M1+M2"] >= e_ref}
        verdict[n] ["qualifies"] = verdict[n] ["false_stops_ok"] and verdict[n] ["E_ok"]
    qual = [n for n in CAND_NAMES if verdict[n] ["qualifies"]]
    best = None
    if qual:
        best = max(qual, key=lambda n: (rows[n] ["steps_after_stop_unresolved"], -rows[n] ["false_stops"],
                                        rows[n] ["E_M1+M2"], -rows[n] ["changeplan_resolved_trajectories"],
                                        -order[n]))
    return {"rule": SELECTION_RULE, "tie_breaks": TIE_BREAKS,
            "allowance_false_stops": allowance, "stuck_a_false_stops": rows[STUCK] ["false_stops"],
            "allowance_extra_floor_n_resolved_over_200": table["n_resolved"] // 200,
            "E_threshold_frozen_primary": e_ref,
            "frozen_primary_steps_after_stop_unresolved": rows[REF_P] ["steps_after_stop_unresolved"],
            "n_candidates": len(CAND_NAMES), "verdict": verdict, "qualifying": qual,
            "chosen": best if best else None,
            "outcome": best if best else "none qualifies"}


# --------------------------------------------------------------------------
# Extra per-row facts (from the per-trajectory records; target used here only)
# --------------------------------------------------------------------------

def extras(recs: list, targets: dict, names: list) -> dict:
    out = {}
    for n in names:
        reasons = collections.Counter()
        fs_reasons = collections.Counter()
        res_cp = res_warn = 0
        steps_by = collections.Counter()
        for r in recs:
            s = r["stops"] [n]
            res = targets[r["row_key"]]
            cn = r["counts"].get(n, {})
            if res:
                res_cp += cn.get("changePlan", 0) > 0
                res_warn += cn.get("warn", 0) > 0
            if s is None:
                continue
            why = r["stop_reason"].get(n) or ("gate_review" if n == REF_P else n)
            why = "sd" if why.startswith("sd:") or n == STUCK else why
            if res:
                if s < r["last_step"]:
                    fs_reasons[why] += 1
            else:
                reasons[why] += 1
                steps_by[why] += r["last_step"] - s
        out[n] = {"stopped_unresolved_by": dict(reasons), "steps_after_stop_unresolved_by": dict(steps_by),
                  "false_stops_by": dict(fs_reasons),
                  "resolved_trajectories_with_gate_changeplan": res_cp,
                  "resolved_trajectories_with_sd_warning": res_warn}
    return out


def overlap_vs(recs: list, targets: dict, a: str, b: str) -> dict:
    both = only_a = only_b = 0
    fs_both = fs_a = fs_b = 0
    for r in recs:
        sa, sb = r["stops"] [a], r["stops"] [b]
        if targets[r["row_key"]]:
            fa = sa is not None and sa < r["last_step"]
            fb = sb is not None and sb < r["last_step"]
            fs_both += fa and fb
            fs_a += fa and not fb
            fs_b += fb and not fa
        else:
            both += sa is not None and sb is not None
            only_a += sa is not None and sb is None
            only_b += sb is not None and sa is None
    return {"unresolved_stopped_both": both, f"unresolved_stopped_only_{a}": only_a,
            f"unresolved_stopped_only_{b}": only_b, "false_stop_both": fs_both,
            f"false_stop_only_{a}": fs_a, f"false_stop_only_{b}": fs_b}


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run(args) -> dict:
    import pyarrow.parquet as pq
    t0 = time.monotonic()
    recs, targets = [], {}
    sample_rows = []                     # (row_key, steps) for the standalone and prefix checks
    rng = random.Random(20261217)
    pf = pq.ParquetFile(args.dev)
    done = 0
    for batch in pf.iter_batches(batch_size=500, columns=["row_key", "repo", "target", "trajectory"]):
        for row in batch.to_pylist():
            targets[row["row_key"]] = bool(row["target"])          # scoring only
            steps = parse.to_steps(row["trajectory"])
            rec = analyse_steps(steps)
            rec["row_key"], rec["repo"] = row["row_key"], row["repo"]
            recs.append(rec)
            if rng.random() < args.sample_rate:
                sample_rows.append((row["row_key"], steps))
            done += 1
            if args.limit and done >= args.limit:
                break
        if args.limit and done >= args.limit:
            break
    t_pass = time.monotonic() - t0

    names = [NO_CONTROL, STUCK, REF_P, CHECK_P] + CAND_NAMES
    gate_only_names = sorted({GATE_ONLY[n] for n in CAND_NAMES} - set(CAND_NAMES) - {CHECK_P})
    table = gate.score(recs, targets, names + gate_only_names)
    for n in CAND_NAMES + [CHECK_P] + gate_only_names:
        cfg = next((c for _, c in CANDIDATES if c.name == n), None) or \
            next(c for c in CHECK_CONFIGS if c.name == n)
        table["rows"] [n].update(cfg.as_dict())
        table["rows"] [n] ["group"] = GROUP.get(n, "check")

    # ---- checks
    checks = {}
    keys = ["E_M1", "E_M2", "E_M1+M2", "false_stops", "stopped_unresolved", "stopped_resolved",
            "steps_after_stop_unresolved", "chars_after_stop_unresolved", "tokens_est_after_stop_unresolved",
            "changeplan_resolved_trajectories", "changeplan_resolved_total"]
    if os.path.exists(FROZEN_GATE_JSON) and not args.limit:
        g = json.load(open(FROZEN_GATE_JSON))
        grows = g["table"] ["rows"]
        checks["frozen_gate_json_rows_equal"] = {
            REF_P: {k: (table["rows"] [REF_P] [k], grows[P] [k]) for k in keys if table["rows"] [REF_P] [k] != grows[P] [k]},
            STUCK: {k: (table["rows"] [STUCK] [k], grows[STUCK] [k]) for k in keys if table["rows"] [STUCK] [k] != grows[STUCK] [k]},
        }
        checks["frozen_gate_json_rows_equal"] ["all_equal"] = not any(
            checks["frozen_gate_json_rows_equal"] [x] for x in (REF_P, STUCK))
        checks["dev_input_sha256_equals_frozen_gate_json"] = None    # filled below
        checks["_frozen_dev_sha256"] = g["input"] ["sha256"]
    checks["controller2_primary_equals_frozen"] = {
        "trajectories_differing": sum(1 for r in recs if r["stops"] [CHECK_P] != r["stops"] [REF_P]
                                      or r["changeplan_before_stop"] [CHECK_P] != r["changeplan_before_stop"] [REF_P]),
        "n": len(recs)}
    checks["sd_first_firing_equals_frozen_first_stop"] = {
        "trajectories_differing": sum(1 for r in recs
                                      if ((r["fires_all"] [0] [0], r["fires_all"] [0] [1]) if r["fires_all"] else (None, None))
                                      != (r["stops"] [STUCK], r["stop_reason"] [STUCK])),
        "n": len(recs)}
    checks["stop_equals_min_gate_and_Rth_firing"] = {
        "mismatches": sum(1 for r in recs for _, c in CANDIDATES if r["stops"] [c.name] != expected_stop(r, c)),
        "pairs": len(recs) * len(CANDIDATES)}
    # standalone controllers (own reader) on the sample == the shared-reader pass
    by_key = {r["row_key"]: r for r in recs}
    sa_mism = 0
    for key, steps in sample_rows:
        for _, c in CANDIDATES:
            x = c2.run_online(c, steps)
            r = by_key[key]
            sa_mism += (x.stop != r["stops"] [c.name]) or (x.notifications != r["changeplan_before_stop"] [c.name])
    checks["standalone_equals_shared_reader"] = {"trajectories": len(sample_rows),
                                                 "pairs": len(sample_rows) * len(CANDIDATES),
                                                 "mismatches": sa_mism, "seed": 20261217,
                                                 "sample_rate": args.sample_rate}
    # prefix causality on 30 sample trajectories with at least one decision
    prng = random.Random(20261218)
    pref = [kv for kv in sample_rows if any(by_key[kv[0]] ["stops"] [n] is not None for n in CAND_NAMES)]
    prng.shuffle(pref)
    pc_mism = pc_cuts = 0
    for key, steps in pref[:30]:
        for _, c in CANDIDATES:
            full = c2.run_online(c, steps, record=True)
            cut = prng.randint(0, len(steps))
            part = c2.run_online(c, steps[:cut], record=True)
            pc_cuts += 1
            pc_mism += part.log != [x for x in full.log if x[0] < cut]
    checks["prefix_causality"] = {"trajectories": min(30, len(pref)), "cuts": pc_cuts, "mismatches": pc_mism,
                                  "seed": 20261218}

    sel = select(table)
    ex = extras(recs, targets, [STUCK, REF_P] + CAND_NAMES)
    chosen = sel["chosen"]
    d = {
        "version": IMPROVE_VERSION,
        "controller2_version": c2.CONTROLLER2_VERSION,
        "gate_ident_version": gate.GATE_IDENT_VERSION,
        "metric_version": metric.METRIC_VERSION,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": {"dev_parquet": os.path.relpath(os.path.abspath(args.dev), LANE), "rows_read": len(recs),
                  "sha256": sha256_file(args.dev)},
        "declared_candidates": [{"group": g, **c.as_dict()} for g, c in CANDIDATES],
        "references": {NO_CONTROL: "never stops", STUCK: "StuckDetector (a), the frozen port parse.ExactMatchDetector('command','text')",
                       REF_P: "the frozen primary ident_k2_job_raw (frozen gate.GateState)",
                       CHECK_P: "the same primary through controller2 (check row; must equal the frozen one)"},
        "gate_only_rows": {n: "the gate of a combined candidate without the StuckDetector signal (check row)"
                           for n in gate_only_names},
        "table": table,
        "selection": sel,
        "extras": ex,
        "overlap": {"chosen_vs_frozen_primary": overlap_vs(recs, targets, chosen, REF_P) if chosen else None,
                    "chosen_vs_stuck_a": overlap_vs(recs, targets, chosen, STUCK) if chosen else None,
                    "frozen_primary_vs_stuck_a": overlap_vs(recs, targets, REF_P, STUCK)},
        "sd_firing_facts": {
            "trajectories_with_firing_all": {"resolved": sum(1 for r in recs if r["fires_all"] and targets[r["row_key"]]),
                                             "unresolved": sum(1 for r in recs if r["fires_all"] and not targets[r["row_key"]])},
            "trajectories_with_firing_rae": {"resolved": sum(1 for r in recs if r["fires_rae"] and targets[r["row_key"]]),
                                             "unresolved": sum(1 for r in recs if r["fires_rae"] and not targets[r["row_key"]])},
        },
        "norm2_facts": norm2_facts(recs, targets),
        "checks": checks,
        "code_sha256": {
            "2b/src/controller2.py": sha256_file(os.path.join(_HERE, "controller2.py")),
            "2b/src/improve.py": sha256_file(os.path.join(_HERE, "improve.py")),
            **{f"2/src/{fn} (frozen, read-only)": sha256_file(os.path.join(c2.FROZEN_SRC, fn))
               for fn in ("gate.py", "parse.py", "metric.py")},
        },
        "seconds_pass": round(t_pass, 1),
    }
    if "_frozen_dev_sha256" in checks:
        checks["dev_input_sha256_equals_frozen_gate_json"] = checks.pop("_frozen_dev_sha256") == d["input"] ["sha256"]
    if args.work:
        with gzip.open(args.work, "wt") as f:
            for r in recs:
                f.write(json.dumps({"row_key": r["row_key"], "repo": r["repo"], "last_step": r["last_step"],
                                    "target_scoring_only": targets[r["row_key"]], "events": r["events"],
                                    "stops": r["stops"], "notifications": r["changeplan_before_stop"],
                                    "stop_reason": r["stop_reason"], "fires_all": r["fires_all"],
                                    "fires_rae": r["fires_rae"], "norm_merges_n": len(r["norm_merges"])},
                                   ensure_ascii=False) + "\n")
    return d


def norm2_facts(recs: list, targets: dict, n_examples: int = 6) -> dict:
    """What the normalized line changes: script re-runs whose raw final exception line differs from the
    previous run of the scope while the normalized line is the same (counted over the whole trajectory,
    as if nothing stopped), and the trajectories where ident_k2_job_norm2 stops differently from the
    frozen primary, with the first merged pair of up to n_examples of them (in parquet order, one per
    exception type), cut to a window around the first character where the two raw lines differ."""
    n2 = c2.Config2(2, "norm2", "none", 0).name
    res = {"merged_reruns_resolved": 0, "merged_reruns_unresolved": 0,
           "trajectories_with_merge": {"resolved": 0, "unresolved": 0},
           "stop_differs_from_frozen_primary": {"resolved": 0, "unresolved": 0}, "examples": []}
    seen = set()
    for r in recs:
        side = "resolved" if targets[r["row_key"]] else "unresolved"
        res[f"merged_reruns_{side}"] += len(r["norm_merges"])
        res["trajectories_with_merge"] [side] += bool(r["norm_merges"])
        if r["stops"] [n2] != r["stops"] [REF_P]:
            res["stop_differs_from_frozen_primary"] [side] += 1
            if len(res["examples"]) < n_examples and r["norm_merges"]:
                step, a, b = r["norm_merges"] [0]
                etype = a.split(":", 1)[0]
                if etype in seen:
                    continue
                seen.add(etype)
                i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                s = max(0, i - 60)
                pre = "…" if s else ""
                res["examples"].append({"side": side, "step": step, "type": etype,
                                        "before": pre + a[s:s + 140], "after": pre + b[s:s + 140]})
    return res


# --------------------------------------------------------------------------
# Japanese report (every number copied from IMPROVE.json)
# --------------------------------------------------------------------------

def _f(x) -> str:
    return f"{x:,}" if isinstance(x, int) else str(x)


def _pct(a, b, nd=1) -> str:
    return "—" if not b else f"{100 * a / b:.{nd}f}%"


SD_JA = {"none": "なし", "all": "全規則", "rae": "同じ操作のエラー 3 回だけ"}
DET_JA = {"raw": "生", "norm2": "正規化"}


def label(r: dict) -> str:
    det = DET_JA[r["detect"]]
    sd = "" if r["sd"] == "none" else f" + StuckDetector({SD_JA[r['sd']]}、{r['R']} 回目で停止)"
    return f"gate(同一だけ枠、k = {r['k']}、例外の行 = {det}){sd}"


def render(d: dict) -> str:
    t = d["table"]
    rows = t["rows"]
    sel = d["selection"]
    ex = d["extras"]
    den = t["denominator_unresolved_events"] ["M1+M2"]
    n_res = t["n_resolved"]
    st, rp = rows[STUCK], rows[REF_P]
    chosen = sel["chosen"]
    L = []
    L.append("# IMPROVE — 止めた後に省ける手順を増やす改善の候補を、開発用だけで比べて選ぶ(#2 Lean Pilot の第 2 部)")
    L.append("")
    L.append("AI の修正エージェント(SWE-agent)が、直らないまま同じテストや再現スクリプトを何度も実行し続けるのを、途中で止める制御を作っている。"
             "第 1 部で凍結した主の設定 `ident_k2_job_raw` は、同じ失敗の繰り返し(無進展)を StuckDetector よりずっと多く止めるが、"
             "止めた後に省ける手順の数では StuckDetector に負けている"
             f"(この開発用で主 {_f(rp['steps_after_stop_unresolved'])} 歩、StuckDetector {_f(st['steps_after_stop_unresolved'])} 歩。第 1 部の試験用でも同じ向き、`../2/out/TEST.md`)。"
             "StuckDetector は、エディタに弾かれた edit の繰り返しのような、テストや再現スクリプトとは別の種類の繰り返しを止めるからだ。"
             "そこで、主の gate に StuckDetector の信号を別の枠で足す案と、例外の行の数字・アドレス・パスを消して「言い回しの違う同じ失敗」も同一とみなす案を、"
             f"第 1 部の開発用 {_f(t['n_trajectories'])} 件の上だけで比べ、仕様 B で事前に決めた選び方で 1 つを選んだ。試験用(T2・T3、第 1 部の試験用)は読んでいない。")
    L.append("")
    L.append(f"- 入力: 第 1 部の開発用 `{d['input'] ['dev_parquet']}`({_f(t['n_trajectories'])} 件、解決 {_f(n_res)} 件・未解決 {_f(t['n_unresolved'])} 件、SHA-256 `{d['input'] ['sha256'] [:16]}…`)")
    L.append(f"- 台本: `src/improve.py`(評価・選択・この文書)、`src/controller2.py`(制御)。指標と採点は第 1 部の凍結した台本(`metric.events`、`gate.score`)を読み込んで使い、変えていない。")
    L.append(f"- 版: 制御 `{d['controller2_version']}`(中の gate は `{d['gate_ident_version']}`)、指標 `{d['metric_version']}`、評価 `{d['version']}`。表の数字はすべて `out/IMPROVE.json` から台本が写した。")
    L.append("")
    L.append("## 結論")
    L.append("")
    if chosen:
        c = rows[chosen]
        L.append(f"1. **選ばれた設定は `{chosen}`**({label(c)})。")
        L.append(f"   止めた後に省ける手順(未解決の作業記録で、止めた歩より後に残っていた歩数)は {_f(c['steps_after_stop_unresolved'])} 歩で、"
                 f"凍結した主の {_f(rp['steps_after_stop_unresolved'])} 歩の {c['steps_after_stop_unresolved'] / rp['steps_after_stop_unresolved']:.2f} 倍、"
                 f"StuckDetector (a) の {_f(st['steps_after_stop_unresolved'])} 歩の {c['steps_after_stop_unresolved'] / st['steps_after_stop_unresolved']:.2f} 倍"
                 f"(トークンの見積もり {_f(c['tokens_est_after_stop_unresolved'])}。主 {_f(rp['tokens_est_after_stop_unresolved'])}、(a) {_f(st['tokens_est_after_stop_unresolved'])})。")
        L.append(f"   止めた無進展の繰り返し E(M1+M2) は {_f(c['E_M1+M2'])} 回(分母 {_f(den)} 回の {_pct(c['E_M1+M2'], den)}。主 {_f(rp['E_M1+M2'])} 回、(a) {_f(st['E_M1+M2'])} 回)、"
                 f"誤停止は {_f(c['false_stops'])} 件(許容 {_f(sel['allowance_false_stops'])} 件。主 {_f(rp['false_stops'])} 件、(a) {_f(st['false_stops'])} 件)。")
        L.append(f"   方針変更の知らせ(gate の changePlan と StuckDetector の警告)が止める前に 1 回以上出た解決の作業記録は {_f(c['changeplan_resolved_trajectories'])} 件"
                 f"({_pct(c['changeplan_resolved_trajectories'], n_res)}。主 {_f(rp['changeplan_resolved_trajectories'])} 件・{_pct(rp['changeplan_resolved_trajectories'], n_res)})。")
        sb = ex[chosen] ["steps_after_stop_unresolved_by"]
        ub = ex[chosen] ["stopped_unresolved_by"]
        fb = ex[chosen] ["false_stops_by"]
        L.append(f"   止めたきっかけの内訳: 未解決で gate {_f(ub.get('gate_review', 0))} 件・{_f(sb.get('gate_review', 0))} 歩、StuckDetector {_f(ub.get('sd', 0))} 件・{_f(sb.get('sd', 0))} 歩。"
                 f"誤停止は gate {_f(fb.get('gate_review', 0))} 件、StuckDetector {_f(fb.get('sd', 0))} 件。")
        gain = c["steps_after_stop_unresolved"] - rp["steps_after_stop_unresolved"]
        if c["steps_after_stop_unresolved"] < st["steps_after_stop_unresolved"]:
            L.append(f"   **主からの上積みは小さい**: 止めた後の歩数 +{_f(gain)} 歩、E +{_f(c['E_M1+M2'] - rp['E_M1+M2'])} 回、誤停止 +{_f(c['false_stops'] - rp['false_stops'])} 件。"
                     f"仕様 B が改善版に置いた目標「省ける手順の数で StuckDetector 以上」には、開発用でも届いていない"
                     f"({_f(c['steps_after_stop_unresolved'])} 歩と {_f(st['steps_after_stop_unresolved'])} 歩)。")
    else:
        L.append("1. **満たす設定は無かった(none qualifies)。** 仕様 B のとおり、改善版は出さず、試験では凍結した主の設定の確認だけを行う。")
    q = sel["qualifying"]
    L.append(f"2. **選び方を満たした設定は {len(q)} 通り**(候補 {sel['n_candidates']} 通り): {', '.join('`' + x + '`' for x in q) or 'なし'}。")
    L.append(f"   条件は、誤停止が「(a) の誤停止 {_f(sel['stuck_a_false_stops'])} 件 + ⌊{_f(n_res)}/200⌋ = {_f(sel['allowance_extra_floor_n_resolved_over_200'])} 件」= {_f(sel['allowance_false_stops'])} 件以内、"
             f"かつ E(M1+M2) が凍結した主の開発用の {_f(sel['E_threshold_frozen_primary'])} 回以上。その中で、止めた後に省ける手順の数が最大のもの。")
    # what limited the candidates
    fails_fs = [n for n in CAND_NAMES if not sel["verdict"] [n] ["false_stops_ok"]]
    fails_e = [n for n in CAND_NAMES if not sel["verdict"] [n] ["E_ok"]]
    L.append(f"3. **外れた理由**: 誤停止が許容を超えた {len(fails_fs)} 通り、E が主に届かなかった {len(fails_e)} 通り(重なりあり)。"
             "StuckDetector の信号を足すと止める時点が早まるだけなので、E と止めた後の歩数はその gate だけのときより減らない。代わりに誤停止が増える。"
             f"主はすでに誤停止 {_f(rp['false_stops'])} 件で、許容 {_f(sel['allowance_false_stops'])} 件までの余裕は {_f(sel['allowance_false_stops'] - rp['false_stops'])} 件しかない。")
    sd_c = [n for n in CAND_NAMES if rows[n] ["sd"] != "none"]
    if sd_c:
        add = {n: rows[n] ["false_stops"] - rows[GATE_ONLY[n]] ["false_stops"] for n in sd_c}
        m = min(sd_c, key=lambda n: (add[n], CAND_NAMES.index(n)))
        L.append(f"   StuckDetector の信号を足した {len(sd_c)} 通りで、足したことで増えた誤停止は最少でも {_f(add[m])} 件(`{m}`。誤停止 {_f(rows[m] ['false_stops'])} 件、"
                 f"止めた後の歩数 {_f(rows[m] ['steps_after_stop_unresolved'])} 歩)、最多で {_f(max(add.values()))} 件。"
                 "この開発用では、全規則で発火する解決の作業記録 "
                 f"{_f(d['sd_firing_facts'] ['trajectories_with_firing_all'] ['resolved'])} 件が、そのまま (a) の誤停止 {_f(st['false_stops'])} 件になっている"
                 "(解決する作業記録でも、発火すれば最後の歩より前で止めてしまう)。")
    # reference only: candidates that beat StuckDetector on steps while keeping E (not used for the choice)
    beat = [n for n in CAND_NAMES if rows[n] ["steps_after_stop_unresolved"] >= st["steps_after_stop_unresolved"]
            and rows[n] ["E_M1+M2"] >= sel["E_threshold_frozen_primary"]]
    if beat:
        lowest = min(beat, key=lambda n: (rows[n] ["false_stops"], CAND_NAMES.index(n)))
        r = rows[lowest]
        L.append(f"4. **参考(選びには使わない)**: 止めた後の歩数で (a) 以上、かつ E が主以上の候補は {len(beat)} 通り"
                 f"({', '.join('`' + x + '`' for x in beat)})。そのうち誤停止が最も少ない `{lowest}` は、"
                 f"止めた後の歩数 {_f(r['steps_after_stop_unresolved'])} 歩((a) の {r['steps_after_stop_unresolved'] / st['steps_after_stop_unresolved']:.2f} 倍)・"
                 f"E {_f(r['E_M1+M2'])} 回((a) の {r['E_M1+M2'] / st['E_M1+M2']:.2f} 倍)で、誤停止は {_f(r['false_stops'])} 件"
                 f"({_pct(r['false_stops'], n_res, 2)}。(a) は {_pct(st['false_stops'], n_res, 2)}、許容は {_f(sel['allowance_false_stops'])} 件)。"
                 "誤停止の許容を広げるかどうかは仕様の外の判断なので、ここでは選ばない。")
    nf = d.get("norm2_facts")
    if nf:
        sd2 = nf["stop_differs_from_frozen_primary"]
        L.append(f"5. **正規化(b)が変えたもの**: 生の例外の行は前回と違うが、数字・アドレス・パスを消すと同じになるスクリプトの再実行は、"
                 f"未解決で {_f(nf['merged_reruns_unresolved'])} 回({_f(nf['trajectories_with_merge'] ['unresolved'])} 件)、"
                 f"解決で {_f(nf['merged_reruns_resolved'])} 回({_f(nf['trajectories_with_merge'] ['resolved'])} 件)"
                 "(止めずに最後まで数えた回数)。"
                 f"`ident_k2_job_norm2` の止め方が凍結した主と変わった作業記録は、未解決 {_f(sd2['unresolved'])} 件・解決 {_f(sd2['resolved'])} 件。"
                 "そのうち、例外の型ごとに最初の 1 件で、同じとみなした行の組(前回 → 今回。違いが始まる所の 60 字前から 140 字)は次のとおり。"
                 "アドレスや一時ファイルの名前だけが違う「同じ失敗」のほかに、エージェントが入力を変えた行(別の ID・別のパス・別の待ち時間)もまとめている。")
        for ex_ in nf["examples"]:
            clean = lambda s: "".join(ch if ch.isprintable() else "?" for ch in s).replace("`", "'").replace("|", "/")  # noqa: E731
            L.append(f"   - {'解決' if ex_['side'] == 'resolved' else '未解決'}、歩 {ex_['step']}: `{clean(ex_['before'])}` → `{clean(ex_['after'])}`")
    L.append("")
    L.append(f"## 表 1 候補 {sel['n_candidates']} 通りと比較の行(開発用、全件)")
    L.append("")
    L.append(f"E = 未解決の作業記録で、止めた歩より後に起きた M1・M2 の回数(分母 {_f(den)})。誤停止 = 最後に解決した作業記録を、最後の歩より前で止めた件数(解決 {_f(n_res)} 件中)。"
             "止めた後の歩数とトークン = 未解決の作業記録で止めた後に残っていた量(トークンは文字数 ÷ 4 の見積もり。実測の節約ではない)。"
             "知らせ = 止める前に方針変更の知らせ(gate の changePlan、または R 回目より前の StuckDetector の警告)が 1 回以上出た、解決の作業記録。")
    L.append("")
    L.append("| 設定 | 群 | E(M1+M2) | 分母に対する割合 | (a) に対する倍率 | 誤停止 | 誤停止の許容内 | E が主以上 | 選び方を満たす | 止めた未解決 | 止めた後の歩数 | 主に対する倍率 | 止めた後のトークンの見積もり | 知らせ(解決) | 知らせの率 |")
    L.append("|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|")
    for n in [NO_CONTROL, STUCK, REF_P] + CAND_NAMES:
        r = rows[n]
        if n == NO_CONTROL:
            lab, grp = "制御なし", "比較"
        elif n == STUCK:
            lab, grp = "StuckDetector (a) 完全一致の検出【誤停止の許容の基準】", "比較"
        elif n == REF_P:
            lab, grp = "**凍結した主 `ident_k2_job_raw`**【E の基準】", "比較"
        else:
            tag = "(選択)" if n == chosen else ""
            lab, grp = (f"**`{n}`{tag}**" if tag else f"`{n}`"), r["group"]
        if n in CAND_NAMES:
            v = sel["verdict"] [n]
            fs_ok, e_ok, ok = ("はい" if v["false_stops_ok"] else "いいえ"), ("はい" if v["E_ok"] else "いいえ"), ("**はい**" if v["qualifies"] else "いいえ")
        else:
            fs_ok = "はい" if r["false_stops"] <= sel["allowance_false_stops"] else "いいえ"
            e_ok = "はい" if r["E_M1+M2"] >= sel["E_threshold_frozen_primary"] else "いいえ"
            ok = "—"
        ratio_a = f"{r['E_M1+M2'] / st['E_M1+M2']:.2f}" if st["E_M1+M2"] else "—"
        ratio_p = f"{r['steps_after_stop_unresolved'] / rp['steps_after_stop_unresolved']:.2f}" if rp["steps_after_stop_unresolved"] else "—"
        L.append(f"| {lab} | {grp} | {_f(r['E_M1+M2'])} | {_pct(r['E_M1+M2'], den)} | {ratio_a} | {_f(r['false_stops'])} | {fs_ok} | {e_ok} | {ok} | "
                 f"{_f(r['stopped_unresolved'])} | {_f(r['steps_after_stop_unresolved'])} | {ratio_p} | {_f(r['tokens_est_after_stop_unresolved'])} | "
                 f"{_f(r['changeplan_resolved_trajectories'])} | {_pct(r['changeplan_resolved_trajectories'], n_res)} |")
    L.append("")
    L.append("設定の名前: `ident_k{k}_job_{raw|norm2}` = 主の gate(前回と同一の失敗だけが枠を使う。枠は作業記録で 1 つ、k 個)。`raw` は例外の行を加工なし、`norm2` は数字・アドレス・パスを消した行で同一かを見る。"
             "`+sd_{all|rae}_R{R}` = StuckDetector の信号を別の枠で足し、R 回目の発火で止める(`all` は移植した全規則、`rae` は「同じ操作が 3 回続き、毎回エラー」の規則だけ)。")
    L.append("")
    L.append("## 表 2 止めたきっかけの内訳(開発用)")
    L.append("")
    L.append("| 設定 | 未解決で止めた: gate | 同: StuckDetector | 止めた後の歩数: gate | 同: StuckDetector | 誤停止: gate | 誤停止: StuckDetector | 知らせ(解決): gate の changePlan | 同: StuckDetector の警告 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in [REF_P] + CAND_NAMES:
        e = ex[n]
        ub, sb, fb = e["stopped_unresolved_by"], e["steps_after_stop_unresolved_by"], e["false_stops_by"]
        lab = "凍結した主" if n == REF_P else f"`{n}`"
        L.append(f"| {lab} | {_f(ub.get('gate_review', 0))} | {_f(ub.get('sd', 0))} | {_f(sb.get('gate_review', 0))} | {_f(sb.get('sd', 0))} | "
                 f"{_f(fb.get('gate_review', 0))} | {_f(fb.get('sd', 0))} | {_f(e['resolved_trajectories_with_gate_changeplan'])} | {_f(e['resolved_trajectories_with_sd_warning'])} |")
    L.append("")
    ov = d["overlap"] ["frozen_primary_vs_stuck_a"]
    L.append(f"参考(開発用): 凍結した主と (a) が止める未解決の作業記録は、両方 {_f(ov['unresolved_stopped_both'])} 件、主だけ {_f(ov['unresolved_stopped_only_' + REF_P])} 件、(a) だけ {_f(ov['unresolved_stopped_only_' + STUCK])} 件。"
             f"誤停止は、両方 {_f(ov['false_stop_both'])} 件、主だけ {_f(ov['false_stop_only_' + REF_P])} 件、(a) だけ {_f(ov['false_stop_only_' + STUCK])} 件。"
             f"StuckDetector がどこかで発火する作業記録は、全規則で解決 {_f(d['sd_firing_facts'] ['trajectories_with_firing_all'] ['resolved'])} 件・未解決 {_f(d['sd_firing_facts'] ['trajectories_with_firing_all'] ['unresolved'])} 件、"
             f"「同じ操作のエラー 3 回」だけで解決 {_f(d['sd_firing_facts'] ['trajectories_with_firing_rae'] ['resolved'])} 件・未解決 {_f(d['sd_firing_facts'] ['trajectories_with_firing_rae'] ['unresolved'])} 件。")
    if chosen:
        oc = d["overlap"] ["chosen_vs_frozen_primary"]
        L.append(f"選んだ設定と凍結した主: 止めた未解決は両方 {_f(oc['unresolved_stopped_both'])} 件、選んだ設定だけ {_f(oc['unresolved_stopped_only_' + chosen])} 件、主だけ {_f(oc['unresolved_stopped_only_' + REF_P])} 件。"
                 f"誤停止は両方 {_f(oc['false_stop_both'])} 件、選んだ設定だけ {_f(oc['false_stop_only_' + chosen])} 件、主だけ {_f(oc['false_stop_only_' + REF_P])} 件。")
    L.append("")
    L.append("## 作り(`src/controller2.py`)")
    L.append("")
    L.append("1. 歩と検査の見分け方、検査の範囲、失敗の義務の作り方は第 1 部(`parse.py`・`gate.CheckReader`)のまま読み込んで使う。gate も第 1 部の `gate.gate_ident` と `gate.GateState`(枠は作業記録で 1 つ)をそのまま使う。")
    L.append("2. **(a) StuckDetector の信号を別の枠で足す。** 第 1 部の移植(OpenHands V0 の StuckDetector @ 18365e0)の規則を、各歩の後に、その歩までの記録だけで評価する。規則が成り立った歩を 1 回の発火と数え、R 回目の発火で止めて人に戻す。"
             "1〜R−1 回目は警告(方針変更の知らせ)として数える。窓はずらしながら数え、発火の後も記録を捨てない(R = 2 は「検出の 1 歩後も同じ繰り返しが続いた」)。gate の枠と StuckDetector の発火は互いに消費しない。"
             "全規則の 1 回目の発火は、第 1 部の `first_stop` と全件で一致する(下の確認)。")
    L.append("3. **(b) 例外の行の正規化(検出だけ)。** スクリプトの出力を最後まで読めたとき、最後の例外の行から 16 進のアドレス、パス(`/` を含む語)、数字を消してから、前回と同一かを比べる。テストの結果は生の失敗テスト ID のまま。指標(M1・M2)は生のまま変えない。")
    L.append("4. 止める歩は、gate が `review` を返した歩と、R 回目の発火の歩の早い方。同じ歩で両方が起きたときは gate を先に数える。止めた歩の知らせは数えない。")
    L.append("5. 再生では、知らせも停止もエージェントのその後の動きを変えない。")
    if chosen and rows[chosen] ["sd"] == "none":
        L.append(f"6. **Lean への申し送り**: 選んだ `{chosen}` の判断は、凍結した主と同じ `Ident.step`(k = {rows[chosen] ['k']})がする。違うのは Python の読み取りが作る義務(正規化した例外の行)だけで、"
                 "Lean に渡す入力は、失敗の義務を番号に置き換えた集合なので形は同じ。ただし凍結した `../2/lean/Gate.lean` は 2 つの設定の見出ししか受け付けないので、"
                 f"Lean に判断させるには、見出し `{chosen}` を `Ident.step` に割り当てる写しが要る(`Ident.changePlans_le_credits` は、どの初期の状態でも方針変更が最初の枠の数以下という定理なので、k 回以下という上限はそのまま成り立つ。新しい証明は要らない)。")
    L.append("")
    L.append("## 確認")
    L.append("")
    ck = d["checks"]
    fg = ck.get("frozen_gate_json_rows_equal")
    if fg is not None:
        L.append(f"- 凍結した主と (a) の行が、第 1 部の `out/GATE.json` と 11 項目で一致: {'はい' if fg['all_equal'] else 'いいえ ' + json.dumps({k: v for k, v in fg.items() if k != 'all_equal'}, ensure_ascii=False)}。"
                 f"開発用の parquet の SHA-256 が GATE.json の記録と一致: {'はい' if ck.get('dev_input_sha256_equals_frozen_gate_json') else 'いいえ'}。")
    x = ck["controller2_primary_equals_frozen"]
    L.append(f"- `controller2` を StuckDetector なし・生・k = 2 で動かすと、凍結した主(`gate.GateState`)と作業記録ごとの止めた歩と知らせの数が一致: 違った作業記録 {_f(x['trajectories_differing'])} / {_f(x['n'])} 件。")
    x = ck["sd_first_firing_equals_frozen_first_stop"]
    L.append(f"- 全規則の 1 回目の発火が、第 1 部の `ExactMatchDetector.first_stop` の歩と規則に一致: 違った作業記録 {_f(x['trajectories_differing'])} / {_f(x['n'])} 件。")
    x = ck["stop_equals_min_gate_and_Rth_firing"]
    L.append(f"- 各候補の止めた歩が「その gate だけの止めた歩」と「R 回目の発火の歩」の早い方と一致: 不一致 {_f(x['mismatches'])} / {_f(x['pairs'])} 組。")
    x = ck["standalone_equals_shared_reader"]
    L.append(f"- 読み取りを共有しない単独の制御(1 歩ずつ自分で読む)が、共有した 1 回の読み取りと一致(乱数で選んだ {_f(x['trajectories'])} 件 × {sel['n_candidates']} 通り): 不一致 {_f(x['mismatches'])} 組。")
    x = ck["prefix_causality"]
    L.append(f"- 因果性: 判断のある作業記録 {_f(x['trajectories'])} 件を乱数で選び、候補ごとに乱数の歩で切って再生すると、切った歩までの判断が全体の再生と一致: 不一致 {_f(x['mismatches'])} / {_f(x['cuts'])} 回。")
    L.append("")
    L.append("## この選び方から言えないこと")
    L.append("")
    L.append("- 候補(18 通り)も、表の数字も、開発用の上のもの。選んだ設定の開発用の数字には、選んだ側の有利さが入っている。確かめるのは、封印した新しい試験用 T2・T3 の 1 回だけの再生。")
    L.append("- 再生では、方針変更の知らせも停止もエージェントの動きを変えない。知らせが修正を助けるか邪魔するか、実際に減るトークンの量は言えない。")
    L.append("- StuckDetector の発火は、第 1 部の移植(SWE-agent の記録に合わせた置き換え 2 つを含む)の上で数えた。OpenHands 自身の記録の上での発火とは違いうる。")
    L.append("")
    L.append("## 再現")
    L.append("")
    L.append("```")
    L.append("cd research/ideas/2b")
    L.append("../.venv/bin/python -B -I src/controller2.py --selftest")
    L.append("OMP_NUM_THREADS=2 nice -n 19 ../.venv/bin/python -B -I src/improve.py --dev ../2/data/dev/trajs.parquet \\")
    L.append("    --out-json out/IMPROVE.json --out-md out/IMPROVE.md --work work/b2-improve/improve_dev_traj.jsonl.gz \\")
    L.append("    --op out/IMPROVE_OPERATING_POINT.json")
    L.append("```")
    L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--dev")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md")
    ap.add_argument("--work")
    ap.add_argument("--op", help="write the selected configuration (IMPROVE_OPERATING_POINT.json)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample-rate", type=float, default=0.1)
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.render_only:
        if not args.dev or in_vault(args.dev):
            print("refused: --dev must be the first part's dev parquet (never the vault)", file=sys.stderr)
            return 2
        d = run(args)
        with open(args.out_json, "w") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        if args.op:
            rows, sel = d["table"] ["rows"], d["selection"]
            ch = sel["chosen"]
            op = {
                "selected": None if ch is None else {
                    "config": {k: rows[ch] [k] for k in ("name", "k", "pool", "detect", "family", "sd", "R")},
                    "group": rows[ch] ["group"], "dev": rows[ch]},
                "outcome": sel["outcome"],
                "frozen_primary": {"name": P, "dev": rows[REF_P]},
                "stuck_a_dev": rows[STUCK],
                "selection": {k: v for k, v in sel.items() if k != "verdict"},
                "controller": "research/ideas/2b/src/controller2.py: Controller2(Config2.from_dict(selected.config)); "
                              "feed(step) once per step, in order",
                "versions": {k: d[k] for k in ("version", "controller2_version", "gate_ident_version", "metric_version")},
                "dev_input_sha256": d["input"] ["sha256"],
                "code_sha256_at_selection": d["code_sha256"],
            }
            with open(args.op, "w") as f:
                json.dump(op, f, indent=1, ensure_ascii=False)
    d = json.load(open(args.out_json))
    if args.out_md:
        with open(args.out_md, "w") as f:
            f.write(render(d))
    rows = d["table"] ["rows"]
    for n in [NO_CONTROL, STUCK, REF_P, CHECK_P] + CAND_NAMES:
        r = rows[n]
        print(f"{n:34s} E={r['E_M1+M2']:5d} FS={r['false_stops']:3d} stopU={r['stopped_unresolved']:5d} "
              f"stepsAfter={r['steps_after_stop_unresolved']:6d} tok={r['tokens_est_after_stop_unresolved']:9d} "
              f"cpRes={r['changeplan_resolved_trajectories']:4d}")
    s = d["selection"]
    print(json.dumps({k: s[k] for k in ("allowance_false_stops", "E_threshold_frozen_primary", "qualifying", "outcome")}))
    print(json.dumps(d["checks"], ensure_ascii=False))
    print("seconds_pass", d.get("seconds_pass"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
