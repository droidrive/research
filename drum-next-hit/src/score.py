#!/usr/bin/env python3
"""Scorer for #5: next-event time prediction on Groove MIDI events.

Spec: research/ideas/PUSH2-2026-12-17.md, section A (fixed; this file only
implements it). Lane: research/ideas/5/.

Problem
  Events come from research/ideas/5/data/dev/events.jsonl (--side dev) or the
  sealed test file (--side test). For every performance and every event index
  j >= 8 (the first 8 events of a performance are never predicted, for every
  method), a method has seen events 0..j-1 and predicts the time of event j.
  Every method must predict every target exactly once (same problems for all).

Prediction file (jsonl, one row per target)
  perf_id    str    the performance id (events.jsonl "id")
  index      int    j, the index of the predicted event (j >= 8)
  pred_time  float  predicted time of event j, seconds, same clock as events[j].t
  q10 q50 q90 float optional: quantiles of the time of event j, seconds
  fire       bool   optional wait policy: true = fire at pred_time,
                    false = wait (do not fire ahead of the human)
  q10/q50/q90 and fire are all-or-none per file. A file without "fire" fires
  on every target. Waits are never dropped from any denominator.

Metrics (err = |pred_time - t_j|, ms)
  * median / p90 / p95 of err (numpy linear percentiles), overall, per drummer
    and per beat_type (beat/fill is metadata, used here only for aggregation).
  * Calibration when quantiles are given: share of t_j below q10, q50, q90
    (nominal 0.10 / 0.50 / 0.90), coverage of [q10, q90] (nominal 0.80), median
    width of [q10, q90] (ms), mean pinball loss over the 3 quantiles (ms).
  * Wait policy, as shares of ALL targets:
      early (先走り) = fired and pred_time <= t_j - 30 ms
      hit           = fired and |pred_time - t_j| < 30 ms
      late          = fired and pred_time >= t_j + 30 ms
      wait          = not fired
      miss (取りこぼし) = late + wait  (no fire within 30 ms of the human event)
    reported overall and on the pause subsets below.
  * Pause subsets (ground-truth labels, identical for every method; fixed in
    this file before any model result existed):
      pause      target j with d_j = t_j - t_{j-1} >= 3 x the median of the
                 up-to-8 intervals ending at t_{j-1}, and d_j >= 0.25 s
                 (the human stops: firing on the usual beat is early)
      post_pause the next 2 targets after a pause target (j+1, j+2) that are
                 not pause targets themselves (the restart)
      around     pause or post_pause ("休止の前後")
  * Bootstrap, only with --ours: clusters = performances (with targets);
    10,000 resamples with replacement, seed 20261217. In each resample the
    median err of ours and of every comparator over the pooled targets of the
    resampled performances; best = the smallest comparator median IN THAT
    RESAMPLE. Reported: relative reduction 1 - ours/best and difference
    best - ours (ms), point value on the full sample and the 2.5 / 97.5
    percentiles over resamples, the share of resamples with ours < best, and
    how often each comparator was the best.
  * Pass-line readout (spec A, --ours only): point reduction >= 20% against the
    best comparator on the full sample; lower 95% bound of the difference > 0;
    in every drummer, ours median < the best comparator median of that drummer.

Sides
  --side dev  reads research/ideas/5/data/dev/events.jsonl.
  --side test reads <vault>/sealed/events_test.jsonl (vault =
    $NEXTHIT_VAULT, default ./vault) and only when ALL of these hold:
    (1) --freeze FREEZE.json is given, its "files" maps paths (absolute, or
        relative to the repository root) to sha256, every file matches, and
        this scorer itself is one of the files;
    (2) the sealed file matches the sha256 recorded in <vault>/SEAL.json;
    (3) <vault>/TEST_RUNS.log has no completed (DONE) run. A START line is
        appended before the sealed events are read, a DONE line (with the
        sha256 of the result JSON) after the metrics are computed and
        serialised, and before anything is written or printed. A started run
        that crashed before DONE (nothing was shown) may be rerun; it is
        logged as a new attempt. Output directories are created and checked
        before START.

Usage
  python -B score.py --side dev --pred last=out/pred_dev_last.jsonl \\
      --pred ma=out/pred_dev_ma.jsonl ... [--ours NAME] [--comparators a,b,..] \\
      [--out-json PATH] [--out-md PATH] [--boot 10000]
  python -B score.py --selftest
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import sys

import numpy as np

LANE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REPO = os.path.abspath(os.path.join(LANE, "..", "..", ".."))
DEV_EVENTS = os.path.join(LANE, "data", "dev", "events.jsonl")
VAULT = os.path.abspath(os.environ.get("NEXTHIT_VAULT", "vault"))

FIRST_UNPREDICTED = 8
EARLY_MS = 30.0
PAUSE_RATIO = 3.0
PAUSE_MIN_S = 0.25
PAUSE_CONTEXT = 8
POST_PAUSE_N = 2
BOOT_N = 10_000
BOOT_SEED = 20261217
QUANTS = (("q10", 0.10), ("q50", 0.50), ("q90", 0.90))


# ----------------------------------------------------------------------------
# events and targets


def load_events(path):
    perfs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            perfs.append({
                "id": r["id"], "drummer": r["drummer"], "beat_type": r["beat_type"],
                "t": np.array([e["t"] for e in r["events"]], dtype=np.float64),
            })
    return perfs


def build_targets(perfs):
    """Flat arrays over all targets (perf order, then index order)."""
    perf_ids, cluster, drummer, beat_type, index, actual, prev = [], [], [], [], [], [], []
    pause, post = [], []
    c = 0
    for p in perfs:
        t = p["t"]
        n = len(t)
        if n <= FIRST_UNPREDICTED:
            continue
        d = np.diff(t)  # d[i - 1] = t[i] - t[i - 1]
        is_pause = np.zeros(n, dtype=bool)
        for j in range(FIRST_UNPREDICTED, n):
            ctx = d[max(0, j - 1 - PAUSE_CONTEXT):j - 1]
            dj = d[j - 1]
            is_pause[j] = dj >= PAUSE_RATIO * float(np.median(ctx)) and dj >= PAUSE_MIN_S
        is_post = np.zeros(n, dtype=bool)
        for j in np.nonzero(is_pause)[0]:
            for k in range(j + 1, min(n, j + 1 + POST_PAUSE_N)):
                if not is_pause[k]:
                    is_post[k] = True
        js = np.arange(FIRST_UNPREDICTED, n)
        perf_ids.extend([p["id"]] * len(js))
        cluster.append(np.full(len(js), c, dtype=np.int64))
        drummer.extend([p["drummer"]] * len(js))
        beat_type.extend([p["beat_type"]] * len(js))
        index.append(js)
        actual.append(t[js])
        prev.append(t[js - 1])
        pause.append(is_pause[js])
        post.append(is_post[js])
        c += 1
    T = {
        "perf_id": np.array(perf_ids, dtype=object),
        "cluster": np.concatenate(cluster),
        "n_clusters": c,
        "drummer": np.array(drummer, dtype=object),
        "beat_type": np.array(beat_type, dtype=object),
        "index": np.concatenate(index),
        "actual": np.concatenate(actual),
        "prev": np.concatenate(prev),
        "pause": np.concatenate(pause),
        "post_pause": np.concatenate(post),
    }
    T["around"] = T["pause"] | T["post_pause"]
    T["key"] = {(pid, int(j)): i for i, (pid, j) in enumerate(zip(T["perf_id"], T["index"]))}
    return T


# ----------------------------------------------------------------------------
# predictions


def load_preds(path, T):
    """Read one prediction file and align it to the targets. Strict coverage."""
    n = len(T["actual"])
    pred = np.full(n, np.nan)
    q = {k: np.full(n, np.nan) for k, _ in QUANTS}
    fire = np.ones(n, dtype=bool)
    seen = np.zeros(n, dtype=bool)
    has_q = has_fire = None
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["perf_id"], int(r["index"]))
            i = T["key"].get(key)
            if i is None:
                raise ValueError(f"{path}:{ln}: {key} is not a target")
            if seen[i]:
                raise ValueError(f"{path}:{ln}: duplicate prediction for {key}")
            seen[i] = True
            v = float(r["pred_time"])
            if not math.isfinite(v):
                raise ValueError(f"{path}:{ln}: pred_time not finite")
            pred[i] = v
            rq = all(k in r for k, _ in QUANTS)
            if any(k in r for k, _ in QUANTS) and not rq:
                raise ValueError(f"{path}:{ln}: q10/q50/q90 must come together")
            if has_q is None:
                has_q = rq
            elif has_q != rq:
                raise ValueError(f"{path}:{ln}: quantiles present in some rows only")
            if rq:
                for k, _ in QUANTS:
                    qv = float(r[k])
                    if not math.isfinite(qv):
                        raise ValueError(f"{path}:{ln}: {k} not finite")
                    q[k] [i] = qv
            rf = "fire" in r
            if has_fire is None:
                has_fire = rf
            elif has_fire != rf:
                raise ValueError(f"{path}:{ln}: fire present in some rows only")
            if rf:
                if not isinstance(r["fire"], bool):
                    raise ValueError(f"{path}:{ln}: fire must be true/false")
                fire[i] = r["fire"]
    if not seen.all():
        miss = np.nonzero(~seen)[0]
        ex = (T["perf_id"] [miss[0]], int(T["index"] [miss[0]]))
        raise ValueError(f"{path}: {len(miss)} of {n} targets have no prediction (e.g. {ex})")
    return {"pred": pred, "q": q if has_q else None, "fire": fire, "has_fire": bool(has_fire)}


# ----------------------------------------------------------------------------
# metrics


def err_stats(e):
    if len(e) == 0:
        return {"n": 0, "median_ms": None, "p90_ms": None, "p95_ms": None, "mean_ms": None}
    p50, p90, p95 = np.percentile(e, [50, 90, 95])
    return {"n": int(len(e)), "median_ms": float(p50), "p90_ms": float(p90),
            "p95_ms": float(p95), "mean_ms": float(np.mean(e))}


def wait_stats(signed_ms, fire, mask):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    s, f = signed_ms[mask], fire[mask]
    early = int(np.sum(f & (s <= -EARLY_MS)))
    late = int(np.sum(f & (s >= EARLY_MS)))
    wait = int(np.sum(~f))
    hit = n - early - late - wait
    return {"n": n, "early": early / n, "hit": hit / n, "late": late / n,
            "wait": wait / n, "miss": (late + wait) / n}


def calib_stats(actual, q, mask):
    a = actual[mask]
    if len(a) == 0:
        return {"n": 0}
    out = {"n": int(len(a))}
    for k, lev in QUANTS:
        out[f"below_{k}"] = float(np.mean(a < q[k] [mask]))
    lo, hi = q["q10"] [mask], q["q90"] [mask]
    out["cover_q10_q90"] = float(np.mean((a >= lo) & (a <= hi)))
    out["width_q10_q90_median_ms"] = float(np.median(hi - lo) * 1000)
    pin = 0.0
    for k, lev in QUANTS:
        u = (a - q[k] [mask]) * 1000
        pin += float(np.mean(np.maximum(lev * u, (lev - 1) * u)))
    out["pinball_mean_ms"] = pin / len(QUANTS)
    out["crossed_quantiles"] = float(np.mean((q["q10"] [mask] > q["q50"] [mask]) | (q["q50"] [mask] > q["q90"] [mask])))
    return out


def method_report(T, P):
    signed = (P["pred"] - T["actual"]) * 1000.0
    e = np.abs(signed)
    all_mask = np.ones(len(e), dtype=bool)
    rep = {"overall": err_stats(e), "by_drummer": {}, "by_beat_type": {}, "subsets": {}}
    for d in sorted(set(T["drummer"])):
        m = T["drummer"] == d
        rep["by_drummer"] [d] = err_stats(e[m])
    for b in sorted(set(T["beat_type"])):
        m = T["beat_type"] == b
        rep["by_beat_type"] [b] = err_stats(e[m])
    for name in ("pause", "post_pause", "around"):
        m = T[name]
        rep["subsets"] [name] = err_stats(e[m])
    rep["wait"] = {"has_fire": P["has_fire"]}
    for name, m in (("all", all_mask), ("pause", T["pause"]), ("post_pause", T["post_pause"]),
                    ("around", T["around"])):
        rep["wait"] [name] = wait_stats(signed, P["fire"], m)
    if P["q"] is not None:
        rep["calibration"] = {"all": calib_stats(T["actual"], P["q"], all_mask), "by_drummer": {}}
        for d in sorted(set(T["drummer"])):
            rep["calibration"] ["by_drummer"] [d] = calib_stats(T["actual"], P["q"], T["drummer"] == d)
        for name in ("pause", "around"):
            rep["calibration"] [name] = calib_stats(T["actual"], P["q"], T[name])
    return rep, e


# ----------------------------------------------------------------------------
# cluster bootstrap of medians (exact weighted medians)


class SortedErr:
    """Errors sorted once; the median of a cluster-resample is a weighted median."""

    def __init__(self, err, cluster):
        o = np.argsort(err, kind="stable")
        self.e = err[o]
        self.c = cluster[o]

    def median(self, w):
        cs = np.cumsum(w[self.c])
        total = int(cs[-1])
        lo = np.searchsorted(cs, (total - 1) // 2, side="right")
        hi = np.searchsorted(cs, total // 2, side="right")
        return 0.5 * (self.e[lo] + self.e[hi])


def bootstrap(errs, ours, comps, cluster, n_clusters, n_boot=BOOT_N, seed=BOOT_SEED):
    S = {k: SortedErr(errs[k], cluster) for k in [ours] + comps}
    ones = np.ones(n_clusters, dtype=np.int64)
    point = {k: S[k].median(ones) for k in S}
    best_name = min(comps, key=lambda k: point[k])
    best = point[best_name]
    rng = np.random.default_rng(seed)
    rel = np.empty(n_boot)
    diff = np.empty(n_boot)
    best_count = {k: 0 for k in comps}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
        mo = S[ours].median(w)
        mc = {k: S[k].median(w) for k in comps}
        kb = min(comps, key=lambda k: mc[k])
        best_count[kb] += 1
        diff[b] = mc[kb] - mo
        rel[b] = 1.0 - mo / mc[kb] if mc[kb] > 0 else float("nan")
    lo_r, hi_r = np.nanpercentile(rel, [2.5, 97.5])
    lo_d, hi_d = np.percentile(diff, [2.5, 97.5])
    return {
        "n_boot": n_boot, "seed": seed, "clusters": n_clusters, "unit": "performance",
        "ours": ours, "comparators": comps,
        "point_median_ms": {k: float(v) for k, v in point.items()},
        "point_best_comparator": best_name,
        "point_rel_reduction": float(1.0 - point[ours] / best) if best > 0 else None,
        "point_diff_ms": float(best - point[ours]),
        "rel_reduction_ci95": [float(lo_r), float(hi_r)],
        "diff_ms_ci95": [float(lo_d), float(hi_d)],
        "share_resamples_ours_better": float(np.mean(diff > 0)),
        "best_comparator_count": best_count,
    }


def drummer_check(reports, ours, comps):
    out = {}
    overall_best = min(comps, key=lambda k: reports[k] ["overall"] ["median_ms"])
    for d in reports[ours] ["by_drummer"]:
        mo = reports[ours] ["by_drummer"] [d] ["median_ms"]
        mc = {k: reports[k] ["by_drummer"] [d] ["median_ms"] for k in comps}
        kb = min(comps, key=lambda k: mc[k])
        out[d] = {"ours_ms": mo, "best_comparator": kb, "best_ms": mc[kb],
                  "ours_below_drummer_best": bool(mo < mc[kb]),
                  "overall_best_ms": mc[overall_best],
                  "ours_below_overall_best": bool(mo < mc[overall_best])}
    return out


# ----------------------------------------------------------------------------
# reporting


def fmt(x, nd=1):
    if x is None:
        return "-"
    return f"{x:.{nd}f}"


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def render_md(res):
    L = []
    side = res["side"]
    names = list(res["methods"])
    L.append(f"Side: **{side}**. Targets: {res['targets'] ['n']} in {res['targets'] ['clusters']} performances "
             f"({res['targets'] ['drummers']} drummers). Pause targets {res['targets'] ['pause']}, "
             f"post-pause {res['targets'] ['post_pause']}.")
    L.append("")
    L.append("| method | median ms | p90 ms | p95 ms | mean ms | early | miss | pause: median ms | pause: early | post-pause: median ms |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in names:
        r = res["methods"] [k]
        o, w, s = r["overall"], r["wait"], r["subsets"]
        L.append(f"| {k} | {fmt(o['median_ms'])} | {fmt(o['p90_ms'])} | {fmt(o['p95_ms'])} | {fmt(o['mean_ms'])} | "
                 f"{pct(w['all'].get('early'))} | {pct(w['all'].get('miss'))} | {fmt(s['pause'] ['median_ms'])} | "
                 f"{pct(w['pause'].get('early'))} | {fmt(s['post_pause'] ['median_ms'])} |")
    L.append("")
    drummers = list(res["methods"] [names[0]] ["by_drummer"])
    L.append("Median absolute error (ms) per drummer:")
    L.append("")
    L.append("| drummer | targets | " + " | ".join(names) + " |")
    L.append("|---|---|" + "---|" * len(names))
    for d in drummers:
        n = res["methods"] [names[0]] ["by_drummer"] [d] ["n"]
        L.append(f"| {d} | {n} | " + " | ".join(fmt(res["methods"] [k] ["by_drummer"] [d] ["median_ms"]) for k in names) + " |")
    bts = list(res["methods"] [names[0]] ["by_beat_type"])
    for b in bts:
        n = res["methods"] [names[0]] ["by_beat_type"] [b] ["n"]
        L.append(f"| (all {b}) | {n} | " + " | ".join(fmt(res["methods"] [k] ["by_beat_type"] [b] ["median_ms"]) for k in names) + " |")
    cal = [k for k in names if "calibration" in res["methods"] [k]]
    if cal:
        L.append("")
        L.append("| method | below q10 | below q50 | below q90 | cover [q10,q90] | width median ms | pinball ms |")
        L.append("|---|---|---|---|---|---|---|")
        for k in cal:
            c = res["methods"] [k] ["calibration"] ["all"]
            L.append(f"| {k} | {pct(c['below_q10'])} | {pct(c['below_q50'])} | {pct(c['below_q90'])} | "
                     f"{pct(c['cover_q10_q90'])} | {fmt(c['width_q10_q90_median_ms'])} | {fmt(c['pinball_mean_ms'], 2)} |")
    if "bootstrap" in res:
        b = res["bootstrap"]
        L.append("")
        L.append(f"Bootstrap ({b['n_boot']} resamples of {b['clusters']} performances, seed {b['seed']}): "
                 f"ours = {b['ours']}, best comparator on the full sample = {b['point_best_comparator']}. "
                 f"Relative reduction of the median {pct(b['point_rel_reduction'])} "
                 f"(95% {pct(b['rel_reduction_ci95'] [0])} to {pct(b['rel_reduction_ci95'] [1])}); "
                 f"difference {fmt(b['point_diff_ms'], 2)} ms (95% {fmt(b['diff_ms_ci95'] [0], 2)} to "
                 f"{fmt(b['diff_ms_ci95'] [1], 2)} ms); ours better in {pct(b['share_resamples_ours_better'])} of resamples.")
    if "pass_line" in res:
        L.append("")
        L.append("Pass line (spec A): " + json.dumps(res["pass_line"]))
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------
# freeze / test-side guard


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")


def check_freeze(freeze_path):
    """Return (freeze sha256, list of checked files). Raise SystemExit on any mismatch."""
    with open(freeze_path) as f:
        fr = json.load(f)
    files = fr.get("files")
    if not isinstance(files, dict) or not files:
        raise SystemExit("FREEZE.json has no 'files' {path: sha256} map; refusing the test side")
    me = os.path.abspath(__file__)
    seen_me = False
    checked = []
    for p, want in files.items():
        ap = p if os.path.isabs(p) else os.path.join(REPO, p)
        ap = os.path.abspath(ap)
        if not os.path.isfile(ap):
            raise SystemExit(f"frozen file missing: {p}")
        got = sha256_file(ap)
        if got != want:
            raise SystemExit(f"frozen file changed since the freeze: {p} ({got} != {want})")
        if os.path.samefile(ap, me):
            seen_me = True
        checked.append(ap)
    if not seen_me:
        raise SystemExit("the scorer itself is not among the frozen files; refusing the test side")
    return sha256_file(freeze_path), checked


def read_log(log_path):
    rows = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def append_log(log_path, row):
    with open(log_path, "a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def test_side_open(freeze_path, pred_paths, vault):
    """All guards of the test side; returns (events path, log path, attempt). Logs START."""
    if not freeze_path:
        raise SystemExit("--side test needs --freeze FREEZE.json")
    freeze_sha, checked = check_freeze(freeze_path)
    log_path = os.path.join(vault, "TEST_RUNS.log")
    log = read_log(log_path)
    if any(r.get("event") == "DONE" for r in log):
        raise SystemExit(f"a completed test run is already logged in {log_path}; refusing a second test run")
    attempt = 1 + sum(r.get("event") == "START" for r in log)
    with open(os.path.join(vault, "SEAL.json")) as f:
        seal = json.load(f)
    events_path = os.path.join(vault, "sealed", "events_test.jsonl")
    if sha256_file(events_path) != seal["test"] ["sha256"]:
        raise SystemExit("sealed test events do not match SEAL.json; refusing")
    append_log(log_path, {
        "event": "START", "time": now_iso(), "attempt": attempt,
        "freeze": os.path.abspath(freeze_path), "freeze_sha256": freeze_sha,
        "frozen_files": len(checked),
        "preds": {k: {"path": os.path.abspath(p), "sha256": sha256_file(p)} for k, p in pred_paths.items()},
        "argv": sys.argv,
    })
    return events_path, log_path, attempt


# ----------------------------------------------------------------------------
# main scoring


def score(events_path, pred_paths, ours=None, comps=None, n_boot=BOOT_N, side="dev"):
    perfs = load_events(events_path)
    T = build_targets(perfs)
    preds = {k: load_preds(p, T) for k, p in pred_paths.items()}
    res = {
        "side": side, "spec": "research/ideas/PUSH2-2026-12-17.md section A",
        "events_file_sha256": sha256_file(events_path),
        "settings": {"first_unpredicted": FIRST_UNPREDICTED, "early_ms": EARLY_MS,
                     "pause_ratio": PAUSE_RATIO, "pause_min_s": PAUSE_MIN_S,
                     "pause_context": PAUSE_CONTEXT, "post_pause_n": POST_PAUSE_N},
        "targets": {"n": int(len(T["actual"])), "clusters": T["n_clusters"],
                    "drummers": len(set(T["drummer"])),
                    "pause": int(T["pause"].sum()), "post_pause": int(T["post_pause"].sum())},
        "pred_files": {k: {"path": os.path.abspath(p), "sha256": sha256_file(p)} for k, p in pred_paths.items()},
        "methods": {},
    }
    errs = {}
    for k in pred_paths:
        res["methods"] [k], errs[k] = method_report(T, preds[k])
    if ours:
        if ours not in pred_paths:
            raise SystemExit(f"--ours {ours} is not among --pred")
        comps = comps or [k for k in pred_paths if k != ours]
        for k in comps:
            if k not in pred_paths or k == ours:
                raise SystemExit(f"bad comparator {k}")
        res["bootstrap"] = bootstrap(errs, ours, comps, T["cluster"], T["n_clusters"], n_boot=n_boot)
        dc = drummer_check(res["methods"], ours, comps)
        b = res["bootstrap"]
        res["pass_line"] = {
            "point_rel_reduction": b["point_rel_reduction"],
            "target_reduction_ge_20pct": bool(b["point_rel_reduction"] is not None and b["point_rel_reduction"] >= 0.20),
            "diff_ci95_lower_ms": b["diff_ms_ci95"] [0],
            "ci_lower_above_0": bool(b["diff_ms_ci95"] [0] > 0),
            "every_drummer_below_drummer_best": bool(all(v["ours_below_drummer_best"] for v in dc.values())),
            "every_drummer_below_overall_best": bool(all(v["ours_below_overall_best"] for v in dc.values())),
        }
        res["per_drummer_check"] = dc
    return res


def parse_preds(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--pred wants NAME=PATH, got {it}")
        k, p = it.split("=", 1)
        if k in out:
            raise SystemExit(f"duplicate method name {k}")
        out[k] = p
    return out


def render_outputs(res):
    """Serialise everything first, so a formatting error cannot happen after DONE."""
    return json.dumps(res, indent=1) + "\n", render_md(res)


def write_outputs(js, md, out_json, out_md):
    if out_json:
        with open(out_json, "w") as f:
            f.write(js)
    if out_md:
        with open(out_md, "w") as f:
            f.write(md)
    return md


def check_out_paths(*paths):
    for p in paths:
        if p:
            d = os.path.dirname(os.path.abspath(p))
            os.makedirs(d, exist_ok=True)
            if not os.access(d, os.W_OK):
                raise SystemExit(f"output directory not writable: {d}")


def run(argv=None, vault=VAULT):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--side", choices=["dev", "test"], default="dev")
    ap.add_argument("--pred", action="append", help="NAME=PATH (repeat)")
    ap.add_argument("--ours", default=None)
    ap.add_argument("--comparators", default=None, help="comma list; default all --pred except --ours")
    ap.add_argument("--freeze", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--boot", type=int, default=BOOT_N)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    pred_paths = parse_preds(a.pred)
    if not pred_paths:
        raise SystemExit("give at least one --pred NAME=PATH")
    comps = a.comparators.split(",") if a.comparators else None
    check_out_paths(a.out_json, a.out_md)
    if a.side == "dev":
        res = score(DEV_EVENTS, pred_paths, a.ours, comps, a.boot, side="dev")
        js, md = render_outputs(res)
        write_outputs(js, md, a.out_json, a.out_md)
        print(md)
        return res
    if a.boot != BOOT_N:
        raise SystemExit("the test side always uses the fixed bootstrap size")
    for k, p in pred_paths.items():
        if not os.path.isfile(p):
            raise SystemExit(f"prediction file missing: {p}")
    events_path, log_path, attempt = test_side_open(a.freeze, pred_paths, vault)
    res = score(events_path, pred_paths, a.ours, comps, BOOT_N, side="test")
    res["test_attempt"] = attempt
    js, md = render_outputs(res)
    append_log(log_path, {"event": "DONE", "time": now_iso(), "attempt": attempt,
                          "out_json": os.path.abspath(a.out_json) if a.out_json else None,
                          "result_sha256": hashlib.sha256(js.encode()).hexdigest()})
    write_outputs(js, md, a.out_json, a.out_md)
    print(md)
    return res


# ----------------------------------------------------------------------------
# self-test (dev events + synthetic predictions; a fake vault for the guard)


def _write_preds(path, T, pred, q=None, fire=None):
    with open(path, "w") as f:
        for i in range(len(T["actual"])):
            r = {"perf_id": T["perf_id"] [i], "index": int(T["index"] [i]), "pred_time": float(pred[i])}
            if q is not None:
                for k, _ in QUANTS:
                    r[k] = float(q[k] [i])
            if fire is not None:
                r["fire"] = bool(fire[i])
            f.write(json.dumps(r) + "\n")


def selftest():
    scratch = os.environ.get("SCORE_SELFTEST_DIR", os.path.join(LANE, "work", "score-selftest"))
    os.makedirs(scratch, exist_ok=True)
    assert os.path.abspath(scratch) != os.path.abspath(VAULT)
    perfs = load_events(DEV_EVENTS)
    T = build_targets(perfs)
    n = len(T["actual"])
    rng = np.random.default_rng(1)
    a = T["actual"]
    sigma = 0.020
    z90 = 1.2815515655446004
    noise = rng.normal(0, sigma, n)
    files = {
        "perfect": (a.copy(), None, None),
        "plus10": (a + 0.010, None, None),
        "minus40_fire": (a - 0.040, None, np.ones(n, dtype=bool)),
        "minus20_fire": (a - 0.020, None, np.ones(n, dtype=bool)),
        "wait_all": (a - 0.040, None, np.zeros(n, dtype=bool)),
        "random": (a + noise, {"q10": a + noise - z90 * sigma, "q50": a + noise, "q90": a + noise + z90 * sigma}, None),
        "uniform": (T["prev"] + rng.uniform(0, 0.5, n), None, None),
    }
    paths = {}
    for k, (p, q, f) in files.items():
        paths[k] = os.path.join(scratch, f"pred_{k}.jsonl")
        _write_preds(paths[k], T, p, q, f)
    res = score(DEV_EVENTS, paths, ours="perfect", comps=["plus10", "random"], n_boot=200)
    M = res["methods"]
    ok = []

    def check(name, cond):
        ok.append((name, bool(cond)))
        print(("PASS " if cond else "FAIL ") + name)

    check("targets = 190811 on dev", res["targets"] ["n"] == 190811)
    check("perfect: median/p95 = 0", M["perfect"] ["overall"] ["median_ms"] == 0 and M["perfect"] ["overall"] ["p95_ms"] == 0)
    o = M["plus10"] ["overall"]
    check("plus10: median/p90/p95 = 10 ms", all(abs(o[k] - 10) < 1e-6 for k in ("median_ms", "p90_ms", "p95_ms")))
    check("plus10: no early, all hit", M["plus10"] ["wait"] ["all"] ["early"] == 0 and M["plus10"] ["wait"] ["all"] ["hit"] == 1)
    check("minus40: all early", M["minus40_fire"] ["wait"] ["all"] ["early"] == 1)
    check("minus20: no early, all hit", M["minus20_fire"] ["wait"] ["all"] ["early"] == 0 and M["minus20_fire"] ["wait"] ["all"] ["hit"] == 1)
    w = M["wait_all"] ["wait"] ["all"]
    check("wait_all: wait = miss = 1, early = 0", w["wait"] == 1 and w["miss"] == 1 and w["early"] == 0)
    med_expect = sigma * 1000 * 0.6744897501960817  # median of |N(0, sigma)|
    check("random: median ~ 0.674 sigma", abs(M["random"] ["overall"] ["median_ms"] - med_expect) < 0.3)
    c = M["random"] ["calibration"] ["all"]
    check("random: coverage ~ 0.80", abs(c["cover_q10_q90"] - 0.80) < 0.01)
    check("random: below q10/q50/q90 ~ 0.1/0.5/0.9",
          abs(c["below_q10"] - 0.1) < 0.01 and abs(c["below_q50"] - 0.5) < 0.01 and abs(c["below_q90"] - 0.9) < 0.01)
    b = res["bootstrap"]
    check("bootstrap: perfect vs best(plus10, random) reduction = 100%",
          b["point_rel_reduction"] == 1.0 and b["rel_reduction_ci95"] == [1.0, 1.0])
    check("bootstrap: best comparator = plus10 (10 ms < 13.5 ms)", b["point_best_comparator"] == "plus10")
    check("pass line: every drummer", res["pass_line"] ["every_drummer_below_drummer_best"])
    # exactness of the weighted median against a naive resample
    e = np.abs(files["uniform"] [0] - a) * 1000
    S = SortedErr(e, T["cluster"])
    r2 = np.random.default_rng(7)
    by_c = [e[T["cluster"] == i] for i in range(T["n_clusters"])]
    exact = True
    for _ in range(20):
        idx = r2.integers(0, T["n_clusters"], T["n_clusters"])
        w_ = np.bincount(idx, minlength=T["n_clusters"])
        naive = float(np.median(np.concatenate([by_c[i] for i in idx])))
        exact &= abs(S.median(w_) - naive) < 1e-9
    check("weighted median == naive resample median (20 draws)", exact)
    check("weighted median with unit weights == np.median", abs(S.median(np.ones(T["n_clusters"], dtype=np.int64)) - np.median(e)) < 1e-9)
    # bootstrap reversed: ours = uniform (bad) vs perfect-free comparators -> negative reduction
    res2 = score(DEV_EVENTS, {"uniform": paths["uniform"], "plus10": paths["plus10"]}, ours="uniform", n_boot=100)
    check("bootstrap: bad method gets negative reduction and fails",
          res2["bootstrap"] ["point_rel_reduction"] < 0 and not res2["pass_line"] ["ci_lower_above_0"])
    # coverage errors
    bad = os.path.join(scratch, "pred_bad_missing.jsonl")
    with open(paths["plus10"]) as f, open(bad, "w") as g:
        for i, line in enumerate(f):
            if i != 5:
                g.write(line)
    try:
        load_preds(bad, T)
        check("missing row is rejected", False)
    except ValueError:
        check("missing row is rejected", True)
    dup = os.path.join(scratch, "pred_bad_dup.jsonl")
    with open(paths["plus10"]) as f, open(dup, "w") as g:
        lines = f.readlines()
        g.writelines(lines + lines[:1])
    try:
        load_preds(dup, T)
        check("duplicate row is rejected", False)
    except ValueError:
        check("duplicate row is rejected", True)
    # test-side guard on a FAKE vault in the scratchpad (never the real vault)
    fake = os.path.join(scratch, "fake_vault")
    os.makedirs(os.path.join(fake, "sealed"), exist_ok=True)
    assert os.path.abspath(fake) != os.path.abspath(VAULT) and not os.path.abspath(fake).startswith(VAULT)
    sub = os.path.join(fake, "sealed", "events_test.jsonl")
    with open(DEV_EVENTS) as f, open(sub, "w") as g:
        for i, line in enumerate(f):
            if i < 12:
                g.write(line)
    with open(os.path.join(fake, "SEAL.json"), "w") as f:
        json.dump({"test": {"path": sub, "sha256": sha256_file(sub)}}, f)
    log = os.path.join(fake, "TEST_RUNS.log")
    with open(log, "w") as f:
        f.write("")  # a fresh fake log for this self-test (overwritten each run)
    Tf = build_targets(load_events(sub))
    pf = os.path.join(scratch, "pred_fake_perfect.jsonl")
    pq = os.path.join(scratch, "pred_fake_plus10.jsonl")
    _write_preds(pf, Tf, Tf["actual"])
    _write_preds(pq, Tf, Tf["actual"] + 0.01)
    good_freeze = os.path.join(scratch, "FREEZE_good.json")
    with open(good_freeze, "w") as f:
        json.dump({"files": {os.path.abspath(__file__): sha256_file(os.path.abspath(__file__))}}, f)
    bad_freeze = os.path.join(scratch, "FREEZE_bad.json")
    with open(bad_freeze, "w") as f:
        json.dump({"files": {os.path.abspath(__file__): "0" * 64}}, f)
    nome_freeze = os.path.join(scratch, "FREEZE_noscorer.json")
    with open(nome_freeze, "w") as f:
        json.dump({"files": {sub: sha256_file(sub)}}, f)
    out_json = os.path.join(scratch, "fake_out_" + datetime.datetime.now().strftime("%H%M%S%f"), "fake_test.json")
    argv = ["--side", "test", "--pred", f"perfect={pf}", "--pred", f"plus10={pq}", "--ours", "perfect",
            "--out-json", out_json]

    def refused(extra, av=None):
        try:
            run((av or argv) + extra, vault=fake)
            return False
        except SystemExit:
            return True

    check("test side refuses without --freeze", refused([]))
    check("test side refuses a changed frozen file", refused(["--freeze", bad_freeze]))
    check("test side refuses a freeze without the scorer", refused(["--freeze", nome_freeze]))
    check("nothing logged by refusals", read_log(log) == [])
    # a run that crashes after START (a prediction row is missing) shows nothing and may be rerun
    pbad = os.path.join(scratch, "pred_fake_missing.jsonl")
    with open(pf) as f, open(pbad, "w") as g:
        g.writelines(f.readlines()[1:])
    av_bad = ["--side", "test", "--pred", f"perfect={pbad}", "--pred", f"plus10={pq}", "--ours", "perfect",
              "--out-json", out_json]
    try:
        run(av_bad + ["--freeze", good_freeze], vault=fake)
        crashed = False
    except ValueError:
        crashed = True
    check("a crash after START leaves only START and no output", crashed and [x["event"] for x in read_log(log)] == ["START"]
          and not os.path.exists(out_json))
    r = run(argv + ["--freeze", good_freeze], vault=fake)
    check("test side runs once with a good freeze (attempt 2)", r["side"] == "test" and r["test_attempt"] == 2
          and r["pass_line"] ["target_reduction_ge_20pct"])
    check("test side refuses a second run", refused(["--freeze", good_freeze]))
    lg = read_log(log)
    check("log has START, START, DONE", [x["event"] for x in lg] == ["START", "START", "DONE"])
    check("DONE records the sha256 of the written result", lg[-1] ["result_sha256"] == sha256_file(out_json))
    n_fail = sum(not c for _, c in ok)
    print(f"selftest: {len(ok) - n_fail} passed, {n_fail} failed")
    if n_fail:
        raise SystemExit(1)
    return {"passed": len(ok), "failed": n_fail}


if __name__ == "__main__":
    run()
