#!/usr/bin/env python3
"""Lane B2: the TEST code path of part 1 on OpenHands rows, OH-dev only.

parse_oh.install() makes the frozen parse.to_steps read OpenHands messages; then the FROZEN
replay.replay_row (the function the sealed test run uses) reads each converted OH-dev row, Lean
(lean/Gate.lean, frozen, run read-only) decides the primary and the secondary, and
replay._lean_decide compares Lean with the Python controller per trajectory and per call.
Also checks that the install() path gives the same stops and events as src/validate_oh.py's direct
path (work/b2-ohparse/oh_dev_traj_footer.jsonl.gz). Outputs only under work/b2-ohparse/lean/.

Usage (from research/ideas/2b):
  OMP_NUM_THREADS=1 nice -n 19 ../.venv/bin/python -B -I src/lean_check_oh.py \
      --parquet data/oh_dev.parquet --limit 3000 --out-json work/b2-ohparse/lean/LEAN_CHECK_OH.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import parse_oh  # noqa: E402
import gate      # noqa: E402  (frozen)
import lean_gate  # noqa: E402  (frozen)
import replay    # noqa: E402  (frozen)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = every row")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--direct", default=os.path.join(_HERE, "..", "work", "b2-ohparse", "oh_dev_traj_footer.jsonl.gz"))
    args = ap.parse_args(argv)
    rp = os.path.realpath(args.parquet)
    if "/.cache/dd-ideas-vault/" in rp or not rp.endswith("oh_dev.parquet"):
        print("refused: OH-dev only", file=sys.stderr)
        return 2
    import pyarrow.parquet as pq

    parse_oh.install("footer")
    cfgs = [gate.CONFIG_BY_NAME["ident_k2_job_raw"], gate.CONFIG_BY_NAME["gate_k6_job_raw"]]
    out_dir = os.path.dirname(os.path.abspath(args.out_json))
    os.makedirs(out_dir, exist_ok=True)
    lean_in = {c.name: os.path.join(out_dir, f"lean_in_ohdev_{c.name}.jsonl") for c in cfgs}
    lean_out = {n: p[:-len(".jsonl")] + ".lean_out.jsonl" for n, p in lean_in.items()}
    fins = {c.name: open(lean_in[c.name], "w") for c in cfgs}
    order = {c.name: [] for c in cfgs}
    recs = []
    for c in cfgs:
        fins[c.name].write(json.dumps(lean_gate.header(c)) + "\n")
    done = 0
    for batch in pq.ParquetFile(args.parquet).iter_batches(batch_size=200, columns=["trajectory_id", "repo", "trajectory", "resolved"]):
        for row in batch.to_pylist():
            rec = replay.replay_row(parse_oh.oh_row_to_replay_row(row), cfgs, 42)
            calls = rec.pop("lean_calls")
            for c in cfgs:
                for line in lean_gate.input_lines(rec["row_key"], calls[c.name]):
                    fins[c.name].write(line + "\n")
                order[c.name].append((rec["row_key"], calls[c.name]))
            recs.append(rec)
            done += 1
            if args.limit and done >= args.limit:
                break
        if args.limit and done >= args.limit:
            break
    for f in fins.values():
        f.close()
    res = {"rows": done, "adapter_version": parse_oh.ADAPTER_VERSION, "lean": {}}
    for c in cfgs:
        lc = replay._lean_decide(recs, order[c.name], c, lean_in[c.name], lean_out[c.name])
        res["lean"] [c.name] = {k: lc.get(k) for k in ("decided_by", "calls", "input_calls", "output_lines", "errors",
                                                       "n_problems", "python_calls", "mismatches",
                                                       "trajectories_differing", "lean_actions", "returncode",
                                                       "seconds_lean", "error")}
    # install() path vs the direct path of validate_oh.py (same rows, footer mode)
    direct = {}
    with gzip.open(args.direct, "rt") as f:
        for line in f:
            x = json.loads(line)
            direct[x["row_key"]] = x
    diff = {"events": 0, "stuck_a": 0, "stuck_a_loose": 0, "primary_lean": 0, "secondary_lean": 0, "last_step": 0}
    P, S = cfgs[0].name, cfgs[1].name
    for r in recs:
        d = direct[r["row_key"]]
        diff["events"] += r["events"] != d["events"]
        diff["last_step"] += r["last_step"] != d["last_step"]
        diff["stuck_a"] += r["stops"] [gate.STUCK] != d["stops"] [gate.STUCK]
        diff["stuck_a_loose"] += r["stops"] [replay.STUCK_LOOSE] != d["stops"] ["stuck_a_loose"]
        diff["primary_lean"] += r["stops"] [P] != d["stops"] [P]
        diff["secondary_lean"] += r["stops"] [S] != d["stops"] [S]
    res["install_path_vs_direct_path_differing_trajectories"] = diff
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
