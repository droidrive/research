#!/usr/bin/env python3
"""Write out/BASELINES.md (dev) from the scorer output and out/baseline_params.json.

All numbers in the file come from score.py (same scorer as for any model) and
from the tuning record of baselines.py; nothing is typed by hand.
Run: research/ideas/.venv/bin/python -B research/ideas/5/src/report_baselines.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402

LANE = score.LANE
OUT = os.path.join(LANE, "out")
NAMES = ["last", "ma", "linear", "kalman", "periodic"]


def describe(name, p):
    if name == "last":
        return "t[j-1] + last interval"
    if name == "ma":
        return f"t[j-1] + mean of the last k = {p['k']} intervals"
    if name == "linear":
        return f"least-squares line through the last m = {p['m']} intervals, one step ahead"
    if name == "kalman":
        return (f"Kalman tempo tracker (phase, period), mode {p['mode']}, "
                f"q_phase/r = {p['q_phase']}, q_period/r = {p['q_period']}, r = (10 ms)^2, "
                f"re-anchor the phase beyond {p.get('gate', 5.0)} sigma")
    if name == "periodic":
        return (f"autocorrelation period over the last {p['window_s']} s, lags >= {p['lag_min_s']} s, "
                f"{p['norm']} autocorrelation, anchor {p['anchor']}; without a match: {p.get('fallback', 'ma')}")
    return ""


def main():
    with open(os.path.join(OUT, "baseline_params.json")) as f:
        params = json.load(f)
    preds = {k: os.path.join(OUT, f"pred_dev_{k}.jsonl") for k in NAMES}
    res = score.score(score.DEV_EVENTS, preds, side="dev")
    with open(os.path.join(OUT, "baselines_dev_score.json"), "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    L = []
    L.append("# #5 comparators on dev (next-event time)")
    L.append("")
    L.append("Spec A of `research/ideas/PUSH2-2026-12-17.md`. Dev side only (6 dev drummers); the sealed "
             "test drummers are not used here. Every comparator sees only the event times t[0..j-1] and "
             "predicts t[j] for every j >= 8. Hyper-parameters were chosen on dev by the median absolute "
             "error, so this dev table is in-sample for them; the test table comes from one frozen run.")
    L.append("")
    L.append(f"Tuned: {params['created']}. dev events sha256 `{params['dev_events_sha256'] [:16]}…`, "
             f"baselines.py sha256 at tuning `{params['baselines_py_sha256'] [:16]}…`.")
    L.append("")
    L.append("## Comparators (chosen on dev)")
    L.append("")
    L.append("| name | rule |")
    L.append("|---|---|")
    for k in NAMES:
        L.append(f"| {k} | {describe(k, params['chosen'] [k])} |")
    L.append("")
    L.append("## Dev table (score.py)")
    L.append("")
    L.append("early = fired >= 30 ms before the human event; miss = fired >= 30 ms late or waited "
             "(comparators always fire). Pause = the actual gap is >= 3x the median of the previous "
             "8 intervals and >= 0.25 s; post-pause = the next 2 targets.")
    L.append("")
    L.append(score.render_md(res))
    L.append("## Tuning (dev median absolute error, ms; best 5 per comparator)")
    L.append("")
    for k in ("ma", "linear", "kalman", "periodic"):
        rows = sorted(params["tuning"] [k], key=lambda r: r["median_ms"])
        L.append(f"**{k}** ({len(rows)} settings tried)")
        L.append("")
        L.append("| params | median | p90 | p95 |" + (" matched |" if k == "periodic" else ""))
        L.append("|---|---|---|---|" + ("---|" if k == "periodic" else ""))
        for r in rows[:5]:
            extra = f" {100 * r['periodic_match_share']:.1f}% |" if k == "periodic" else ""
            L.append(f"| `{json.dumps(r['params'])}` | {r['median_ms']:.2f} | {r['p90_ms']:.1f} | {r['p95_ms']:.1f} |"
                     + extra)
        worst = rows[-1]
        L.append(f"| worst: `{json.dumps(worst['params'])}` | {worst['median_ms']:.2f} | {worst['p90_ms']:.1f} | "
                 f"{worst['p95_ms']:.1f} |" + (f" {100 * worst['periodic_match_share']:.1f}% |" if k == "periodic" else ""))
        L.append("")
    L.append("## Reproduce")
    L.append("")
    L.append("```")
    L.append("research/ideas/.venv/bin/python -B research/ideas/5/src/baselines.py tune      # dev only")
    L.append("research/ideas/.venv/bin/python -B research/ideas/5/src/report_baselines.py    # this file")
    L.append("# test side (independent worker, after the freeze): baselines.py predict --events <sealed> "
             "--params research/ideas/5/out/baseline_params.json --out-dir research/ideas/5/out/test --tag test")
    L.append("```")
    with open(os.path.join(OUT, "BASELINES.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
