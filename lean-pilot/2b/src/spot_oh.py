#!/usr/bin/env python3
"""Lane B2: pick 10 OH-dev trajectories by a fixed rule and dump what the OpenHands reader and the
frozen code saw in them, for a reading by hand (research/ideas/2b/out/OH_READER.md, spot check).

Selection (fixed before reading any dump; footer mode records of src/validate_oh.py):
  order inside each stratum = sha256(row_key + "|b2-ohparse-spot"); strata in this order, one
  trajectory not already taken per slot:
    2 x unresolved with an M2 event, 1 x unresolved with an M1 event, 1 x resolved with an M1 or
    M2 event, 1 x resolved stopped by the primary gate (a false stop), 1 x stopped by
    StuckDetector (a), 1 x OpenHands' own AgentStuckInLoopError, 3 x any trajectory.
OH-dev only. Usage (from research/ideas/2b):
  ../.venv/bin/python -B -I src/spot_oh.py --traj work/b2-ohparse/oh_dev_traj_footer.jsonl.gz \
      --parquet data/oh_dev.parquet --out work/b2-ohparse/spot10.txt
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import parse_oh  # noqa: E402
import parse     # noqa: E402  (frozen)
import metric    # noqa: E402  (frozen)
import gate      # noqa: E402  (frozen)

PRIMARY = gate.CONFIG_BY_NAME["ident_k2_job_raw"]


def key(rk: str) -> str:
    return hashlib.sha256((rk + "|b2-ohparse-spot").encode()).hexdigest()


def select(recs: list) -> list:
    recs = sorted(recs, key=lambda r: key(r["row_key"]))
    P = PRIMARY.name
    strata = [
        ("unresolved, M2 event", lambda r: not r["resolved_scoring_only"] and any(e[1] == "M2" for e in r["events"])),
        ("unresolved, M2 event", lambda r: not r["resolved_scoring_only"] and any(e[1] == "M2" for e in r["events"])),
        ("unresolved, M1 event", lambda r: not r["resolved_scoring_only"] and any(e[1] == "M1" for e in r["events"])),
        ("resolved, M1 or M2 event", lambda r: r["resolved_scoring_only"] and bool(r["events"])),
        ("resolved, primary gate stop (false stop)", lambda r: r["resolved_scoring_only"] and r["stops"] [P] is not None),
        ("StuckDetector (a) stop", lambda r: r["stops"] [gate.STUCK] is not None),
        ("OpenHands AgentStuckInLoopError", lambda r: "AgentStuckInLoopError" in (r["exit_status"] or "")),
        ("any", lambda r: True), ("any", lambda r: True), ("any", lambda r: True),
    ]
    taken, out = set(), []
    for label, f in strata:
        for r in recs:
            if r["row_key"] not in taken and f(r):
                taken.add(r["row_key"])
                out.append((label, r["row_key"]))
                break
    return out


def one_line(s, n=160):
    s = (s or "").replace("\n", "\\n")
    return s if len(s) <= n else s[:n] + "…"


def dump(row: dict, label: str) -> list:
    steps, metas = parse_oh.oh_to_steps_meta(row["trajectory"], "footer")
    det = {d["step_index"]: d for d in metric.check_details(steps)}
    st_a = gate.STUCK_DET.first_stop(steps)
    g = gate.run_online(PRIMARY, steps, record_calls=True)
    calls = {c["step"]: c for c in g.calls}
    raw_obs = {}
    res = {m["tool_call_id"]: m.get("content") for m in row["trajectory"] if m.get("role") == "tool"}
    L = [f"=== [{label}] {row['trajectory_id']} repo={row['repo']} resolved={row['resolved']} "
         f"exit={row['exit_status'] [:40]!r} messages={len(row['trajectory'])} steps={len(steps)}",
         f"    StuckDetector (a) stop={st_a}  primary gate stop={g.stop} counts={dict(g.counts)}"]
    for st, me in zip(steps, metas):
        d = det.get(st.idx)
        flag = ""
        if me.tool == "execute_bash":
            flag = f" ret={me.returned} ec={me.exit_code} to={me.timed_out} cd={'Y' if me.cd_target else 'N'} trunc={me.truncated}"
        L.append(f"  [{st.idx:3}] {me.tool}{flag} err={me.tool_error} ACT={one_line(st.action, 140)!s}")
        if d is not None:
            ids = None
            for c in parse.find_checks(steps):
                if c.step == st.idx:
                    ids = c.fail_ids
            L.append(f"        CHECK scope={d['scope']!r} kind={d['check_kind']} test_full={d['test_fully_observed']} "
                     f"script_full={d['script_fully_observed']} EVENT={d['kind']}")
            if ids is not None:
                L.append(f"        fail_ids({len(ids)})={[x[1] for x in ids] [:4]}")
            if d["m2_line"] is not None:
                L.append(f"        m2_line={d['m2_line']!r}")
            if st.idx in calls:
                c = calls[st.idx]
                L.append(f"        GATE {c['action']} stalls={c['stalls']} before={sorted(c['before'])[:2]} after={sorted(c['after'])[:2]}")
            L.append(f"        OBS tail: {one_line((st.obs or '')[-260:], 260)}")
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if "/.cache/dd-ideas-vault/" in os.path.realpath(args.parquet):
        print("refused", file=sys.stderr)
        return 2
    with gzip.open(args.traj, "rt") as f:
        recs = [json.loads(x) for x in f]
    recs = [r for r in recs if r.get("mode", "footer") == "footer"]
    sel = select(recs)
    want = {rk: lab for lab, rk in sel}
    import pyarrow.parquet as pq
    rows = {}
    for batch in pq.ParquetFile(args.parquet).iter_batches(
            batch_size=200, columns=["trajectory_id", "repo", "trajectory", "exit_status", "resolved"]):
        for row in batch.to_pylist():
            if row["trajectory_id"] in want:
                rows[row["trajectory_id"]] = row
    out = [f"spot check selection ({len(sel)}): rule in src/spot_oh.py"]
    for lab, rk in sel:
        out.append(f"  {lab}: {rk}")
    for lab, rk in sel:
        out.extend(dump(rows[rk], lab))
    with open(args.out, "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out[:len(sel) + 1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
