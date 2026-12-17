#!/usr/bin/env python3
"""Wait policy (the gate) for #5: fire ahead of the human only when the
predicted next interval is tight; otherwise wait for the human event.

Spec: research/ideas/PUSH2-2026-12-17.md section A (the wait judgment and the
"upside" line). Thresholds are chosen on dev only and frozen in out/GATE.json;
the test side applies them unchanged (subcommand apply).

Ours (the sequence model, out/model, src/predict.py)
  Every prediction row carries q10/q50/q90 = quantiles of the time of event j,
  made after event j-1. With prev = t[j-1]:
      rel_spread = (q90 - q10) / (q50 - prev)
  = the width of the 10-90% band of the next interval relative to its median.
  Fire iff rel_spread <= tau_ours. The time that is fired is the row's
  pred_time (mode:30 or q50, decided upstream by predict.py --point); the gate
  never changes pred_time.

Comparator (the best comparator on dev: periodic)
  Its own spread proxy: rolling variance of the last k observed intervals
  d[j-k..j-1] (only t[0..j-1]), either the variance itself ("var", s^2) or
  normalised by the squared mean ("cv2" = var / mean^2). Fire iff
  proxy <= tau_comp. The variant (kind, k) is chosen on dev to give the
  comparator its lowest early-fire rate at pauses at the same fire rate.

Thresholds: tau = the 80th percentile of the spread over all dev targets, so
that each method fires on 80% of the dev targets. For ours the dev spreads
come from the drummer-grouped cross-fit predictions (every dev drummer is
predicted by a model that never saw that drummer), not from in-sample ones.

Scoring definitions are those of src/score.py (imported): early = fired and
pred_time <= t_j - 30 ms; late = fired and pred_time >= t_j + 30 ms;
miss = late + wait; shares of ALL targets of a subset (waits stay in every
denominator). Extra subset used here (task c-gate): pause5 = targets whose
actual interval t_j - t_{j-1} is >= the 95th percentile (numpy linear) of the
target intervals of the same performance ("the longest 5% within the
performance"). score.py's own pause / around subsets are reported too.

Usage
  python -B src/gate.py dev [--boot 10000]
  python -B src/gate.py apply --gate out/GATE.json --events EVENTS.jsonl \\
      --pred PRED.jsonl --method ours|ours_abs_width|comparator --out OUT.jsonl
"""

import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
import score as S  # noqa: E402

LANE = S.LANE
REPO = S.REPO
OUT = os.path.join(LANE, "out")
CROSSFIT = {"mode30": os.path.join(LANE, "work", "crossfit", "pred_dev_crossfit_mode30.jsonl"),
            "q50": os.path.join(LANE, "work", "crossfit", "pred_dev_crossfit_q50.jsonl")}
COMP_NAME = "periodic"
COMP_PRED = os.path.join(OUT, "pred_dev_periodic.jsonl")
FIRE_TARGET = 0.80
CAL_NOMINAL = 0.80
CAL_TOL = 0.01          # a scale factor is applied only if |coverage - 0.80| > 1 point
PROXY_KINDS = ("var", "cv2")
PROXY_KS = (4, 8, 16, 32, 64)
PAUSE5_Q = 95.0
BOOT_SEED = 20261217
CURVE = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(path):
    return os.path.relpath(os.path.abspath(path), REPO)


# ----------------------------------------------------------------------------
# spreads and subsets (aligned with score.build_targets order)


def ours_spread(q, prev):
    den = q["q50"] - prev
    if not np.all(den > 0):
        raise ValueError("q50 is not after t[j-1] for some target")
    return (q["q90"] - q["q10"]) / den


def proxy_spread(perfs, kind, k):
    out = []
    for p in perfs:
        t = p["t"]
        n = len(t)
        if n <= S.FIRST_UNPREDICTED:
            continue
        d = np.diff(t)  # d[i] = t[i+1] - t[i]; observed before t[j]: d[0..j-2]
        c1 = np.concatenate([[0.0], np.cumsum(d)])
        c2 = np.concatenate([[0.0], np.cumsum(d * d)])
        js = np.arange(S.FIRST_UNPREDICTED, n)
        hi = js - 1
        lo = np.maximum(0, hi - k)
        cnt = (hi - lo).astype(np.float64)
        m = (c1[hi] - c1[lo]) / cnt
        v = np.maximum((c2[hi] - c2[lo]) / cnt - m * m, 0.0)
        out.append(v if kind == "var" else v / (m * m))
    return np.concatenate(out)


def pause5_mask(perfs):
    out = []
    for p in perfs:
        t = p["t"]
        n = len(t)
        if n <= S.FIRST_UNPREDICTED:
            continue
        dj = t[S.FIRST_UNPREDICTED:] - t[S.FIRST_UNPREDICTED - 1:-1]
        out.append(dj >= np.percentile(dj, PAUSE5_Q))
    return np.concatenate(out)


# ----------------------------------------------------------------------------
# policy statistics


def pstats(signed_ms, fire, mask):
    n = int(mask.sum())
    s, f = signed_ms[mask], fire[mask]
    early = int(np.sum(f & (s <= -S.EARLY_MS)))
    late = int(np.sum(f & (s >= S.EARLY_MS)))
    wait = int(np.sum(~f))
    fe = np.abs(s[f])
    out = {"n": n, "fire": float(f.mean()), "early": early / n, "late": late / n, "wait": wait / n,
           "miss": (late + wait) / n, "hit": (n - early - late - wait) / n,
           "fired_median_ms": float(np.median(fe)) if len(fe) else None,
           "fired_p90_ms": float(np.percentile(fe, 90)) if len(fe) else None,
           "all_median_ms": float(np.median(np.abs(s)))}
    ref = S.wait_stats(signed_ms, fire, mask)  # same definitions as the scorer
    assert abs(ref["early"] - out["early"]) < 1e-12 and abs(ref["miss"] - out["miss"]) < 1e-12
    return out


def policy(signed_ms, fire, masks):
    return {name: pstats(signed_ms, fire, m) for name, m in masks.items()}


def threshold(spread, rate):
    if rate >= 1.0:
        return float("inf")
    return float(np.quantile(spread, rate))


def boot_rate_diffs(cluster, n_clusters, items, n_boot, seed):
    """Cluster (performance) bootstrap of differences of two rates on one subset."""
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=n_boot).astype(np.float64)
    res = {}
    for name, x1, x2, mask in items:
        c = cluster[mask]
        M = np.bincount(c, minlength=n_clusters).astype(np.float64)
        X1 = np.bincount(c, weights=x1[mask].astype(np.float64), minlength=n_clusters)
        X2 = np.bincount(c, weights=x2[mask].astype(np.float64), minlength=n_clusters)
        d = (W @ X1 - W @ X2) / (W @ M)
        lo, hi = np.percentile(d, [2.5, 97.5])
        res[name] = {"point": float((X1.sum() - X2.sum()) / M.sum()), "ci95": [float(lo), float(hi)],
                     "share_below_0": float(np.mean(d < 0))}
    return res


# ----------------------------------------------------------------------------
# calibration


def coverage(actual, q, s=1.0):
    lo = q["q50"] - s * (q["q50"] - q["q10"])
    hi = q["q50"] + s * (q["q90"] - q["q50"])
    return float(np.mean((actual >= lo) & (actual <= hi)))


def fit_scale(actual, q, target=CAL_NOMINAL):
    a, b = 0.25, 4.0
    for _ in range(60):
        m = 0.5 * (a + b)
        if coverage(actual, q, m) < target:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


def calib_block(actual, q, mask):
    a = actual[mask]
    qm = {k: v[mask] for k, v in q.items()}
    return {"n": int(mask.sum()), "below_q10": float(np.mean(a < qm["q10"])),
            "below_q50": float(np.mean(a < qm["q50"])), "below_q90": float(np.mean(a < qm["q90"])),
            "cover_q10_q90": coverage(a, qm)}


# ----------------------------------------------------------------------------
# dev: choose and freeze


def dev(n_boot):
    t0 = datetime.datetime.now().astimezone()
    perfs = S.load_events(S.DEV_EVENTS)
    T = S.build_targets(perfs)
    actual, prev = T["actual"], T["prev"]
    P = {k: S.load_preds(p, T) for k, p in CROSSFIT.items()}
    for k in P:
        if P[k] ["q"] is None:
            raise SystemExit(f"{CROSSFIT[k]} has no quantiles")
    for qk in ("q10", "q50", "q90"):  # the two files differ only in pred_time
        if not np.array_equal(P["mode30"] ["q"] [qk], P["q50"] ["q"] [qk]):
            raise SystemExit(f"{qk} differs between the two cross-fit files")
    if not np.allclose(P["q50"] ["pred"], P["q50"] ["q"] ["q50"], rtol=0, atol=1e-12):
        raise SystemExit("the q50 file does not fire at q50")
    q = P["mode30"] ["q"]
    C = S.load_preds(COMP_PRED, T)

    pause5 = pause5_mask(perfs)
    # alignment self-checks against score.build_targets (same perf order, j >= 8)
    gaps = actual - prev
    p5ref = np.zeros(len(actual), dtype=bool)
    for c in range(T["n_clusters"]):
        m = T["cluster"] == c
        p5ref[m] = gaps[m] >= np.percentile(gaps[m], PAUSE5_Q)
    if not np.array_equal(p5ref, pause5):
        raise SystemExit("pause5 misaligned")
    rng = np.random.default_rng(1)
    pv = proxy_spread(perfs, "var", 32)
    by_id = {p["id"]: p["t"] for p in perfs}
    for i in rng.choice(len(actual), 200, replace=False):
        tt, j = by_id[T["perf_id"] [i]], int(T["index"] [i])
        dd = np.diff(tt[:j])[-32:]
        if abs(np.var(dd) - pv[i]) > 1e-12:
            raise SystemExit("proxy misaligned")
    masks = {"all": np.ones(len(actual), dtype=bool), "pause5": pause5,
             "sp_pause": T["pause"], "sp_around": T["around"]}

    # (1) calibration
    cal = {"all": calib_block(actual, q, masks["all"]), "pause5": calib_block(actual, q, pause5),
           "sp_pause": calib_block(actual, q, T["pause"]), "by_drummer": {}}
    for d in sorted(set(T["drummer"])):
        cal["by_drummer"] [d] = calib_block(actual, q, T["drummer"] == d)
    spread = ours_spread(q, prev)
    edges = np.quantile(spread, [0.2, 0.4, 0.6, 0.8])
    qbin = np.searchsorted(edges, spread, side="right")
    cal["by_spread_quintile"] = []
    for b in range(5):
        m = qbin == b
        blk = calib_block(actual, q, m)
        blk["rel_spread_range"] = [float(spread[m].min()), float(spread[m].max())]
        cal["by_spread_quintile"].append(blk)
    s_fit = fit_scale(actual, q)
    needed = abs(cal["all"] ["cover_q10_q90"] - CAL_NOMINAL) > CAL_TOL
    cal["scale"] = {"fit": s_fit, "cover_at_fit": coverage(actual, q, s_fit), "needed": bool(needed),
                    "frozen": s_fit if needed else 1.0,
                    "rule": f"scale q10/q90 about q50 by s only if |cover - {CAL_NOMINAL}| > {CAL_TOL}; "
                            "the gate is invariant to s (s multiplies rel_spread and its threshold alike)"}

    # (2) thresholds
    tau = threshold(spread, FIRE_TARGET)
    fire_ours = spread <= tau
    width = q["q90"] - q["q10"]  # alternative (not the specified form): absolute width, seconds
    tau_abs = threshold(width, FIRE_TARGET)
    fire_abs = width <= tau_abs
    signed = {k: (P[k] ["pred"] - actual) * 1000.0 for k in P}
    signed["comp"] = (C["pred"] - actual) * 1000.0
    always = np.ones(len(actual), dtype=bool)

    variants = []
    for kind in PROXY_KINDS:
        for k in PROXY_KS:
            px = proxy_spread(perfs, kind, k)
            tc = threshold(px, FIRE_TARGET)
            fc = px <= tc
            st = policy(signed["comp"], fc, masks)
            variants.append({"kind": kind, "k": k, "tau": tc, "fire": st["all"] ["fire"],
                             "pause5_early": st["pause5"] ["early"], "sp_pause_early": st["sp_pause"] ["early"],
                             "all_early": st["all"] ["early"], "all_miss": st["all"] ["miss"],
                             "fired_median_ms": st["all"] ["fired_median_ms"]})
    best = min(variants, key=lambda v: (v["pause5_early"], v["all_miss"]))
    px_best = proxy_spread(perfs, best["kind"], best["k"])
    fire_comp = px_best <= best["tau"]

    # (3) policies on dev
    pol = {
        "ours_mode30_always": policy(signed["mode30"], always, masks),
        "ours_mode30_gated": policy(signed["mode30"], fire_ours, masks),
        "ours_q50_always": policy(signed["q50"], always, masks),
        "ours_q50_gated": policy(signed["q50"], fire_ours, masks),
        "ours_mode30_abs": policy(signed["mode30"], fire_abs, masks),
        "ours_q50_abs": policy(signed["q50"], fire_abs, masks),
        "periodic_always": policy(signed["comp"], always, masks),
        "periodic_gated_proxy": policy(signed["comp"], fire_comp, masks),
        "ours_mode30_gated_by_proxy": policy(signed["mode30"], px_best <= best["tau"], masks),
    }
    by_drummer = {}
    for d in sorted(set(T["drummer"])):
        m = T["drummer"] == d
        mm = {"all": m, "pause5": m & pause5}
        by_drummer[d] = {
            "ours_mode30_always": policy(signed["mode30"], always, mm),
            "ours_mode30_gated": policy(signed["mode30"], fire_ours, mm),
            "ours_mode30_abs": policy(signed["mode30"], fire_abs, mm),
            "periodic_gated_proxy": policy(signed["comp"], fire_comp, mm),
        }
    curve = []
    for r in CURVE:
        fo = spread <= threshold(spread, r)
        fa = width <= threshold(width, r)
        fc = px_best <= threshold(px_best, r)
        so, sc = policy(signed["mode30"], fo, masks), policy(signed["comp"], fc, masks)
        curve.append({"rate": r, "ours": so, "ours_abs": policy(signed["mode30"], fa, masks), "periodic": sc})
    # exploratory only (not frozen): other spreads of ours at the same 80% fire rate
    alts = {
        "rel_spread (frozen)": spread,
        "upper tail (q90 - q50) / (q50 - t[j-1])": (q["q90"] - q["q50"]) / (q["q50"] - prev),
        "absolute width q90 - q10 (s) (alternative)": width,
        "rolling variance var k=32 (comparator proxy)": px_best,
    }
    alt_rows = {}
    for name, sp in alts.items():
        f = sp <= threshold(sp, FIRE_TARGET)
        alt_rows[name] = policy(signed["mode30"], f, masks)

    def early_x(sg, f):
        return f & (sg <= -S.EARLY_MS)

    def miss_x(sg, f):
        return (~f) | (f & (sg >= S.EARLY_MS))

    sm, sc_ = signed["mode30"], signed["comp"]
    boot = boot_rate_diffs(T["cluster"], T["n_clusters"], [
        ("pause5_early: ours_gated - periodic_gated", early_x(sm, fire_ours), early_x(sc_, fire_comp), pause5),
        ("pause5_early: ours_gated - ours_always", early_x(sm, fire_ours), early_x(sm, always), pause5),
        ("sp_around_early: ours_gated - periodic_gated", early_x(sm, fire_ours), early_x(sc_, fire_comp), T["around"]),
        ("sp_around_early: ours_gated - ours_always", early_x(sm, fire_ours), early_x(sm, always), T["around"]),
        ("all_early: ours_gated - periodic_gated", early_x(sm, fire_ours), early_x(sc_, fire_comp), masks["all"]),
        ("all_miss: ours_gated - periodic_gated", miss_x(sm, fire_ours), miss_x(sc_, fire_comp), masks["all"]),
        ("all_miss: ours_gated - ours_always", miss_x(sm, fire_ours), miss_x(sm, always), masks["all"]),
        ("all_miss: ours_gated - periodic_always", miss_x(sm, fire_ours), miss_x(sc_, always), masks["all"]),
        ("pause5_miss: ours_gated - periodic_gated", miss_x(sm, fire_ours), miss_x(sc_, fire_comp), pause5),
        ("pause5_early: abs_gated - periodic_gated", early_x(sm, fire_abs), early_x(sc_, fire_comp), pause5),
        ("sp_around_early: abs_gated - periodic_gated", early_x(sm, fire_abs), early_x(sc_, fire_comp), T["around"]),
        ("all_early: abs_gated - periodic_gated", early_x(sm, fire_abs), early_x(sc_, fire_comp), masks["all"]),
        ("all_miss: abs_gated - periodic_gated", miss_x(sm, fire_abs), miss_x(sc_, fire_comp), masks["all"]),
        ("pause5_early: abs_gated - rel_gated", early_x(sm, fire_abs), early_x(sm, fire_ours), pause5),
        ("all_miss: abs_gated - rel_gated", miss_x(sm, fire_abs), miss_x(sm, fire_ours), masks["all"]),
    ], n_boot, BOOT_SEED)

    gate = {
        "agent": "c-gate", "created": t0.isoformat(timespec="seconds"),
        "spec": "research/ideas/PUSH2-2026-12-17.md section A (wait judgment); task c-gate",
        "ours": {
            "spread": "rel_spread = (q90 - q10) / (q50 - t[j-1]); q10/q50/q90 = the row's quantiles of the time of event j",
            "fire_if": "rel_spread <= threshold", "threshold": tau,
            "dev_fire_rate": float(fire_ours.mean()), "fire_target": FIRE_TARGET,
            "fired_time": "the row's pred_time (predict.py --point; the gate does not change it)",
            "chosen_on": "dev, drummer-grouped cross-fit predictions (out-of-sample per drummer)",
        },
        "alternative_abs_width": {
            "status": "NOT the specified form; frozen only if the commander picks it before the test",
            "spread": "width = q90 - q10 (seconds); q10/q90 = the row's quantiles of the time of event j",
            "fire_if": "width <= threshold", "threshold": tau_abs, "dev_fire_rate": float(fire_abs.mean()),
            "why": "early/miss use an absolute 30 ms line, so the absolute width tracks the risk of a >= 30 ms error",
        },
        "thresholds_by_fire_rate_dev": {
            "note": "informational; only the 80% values above are frozen unless the commander picks another row",
            "rel_spread": {f"{r:.2f}": threshold(spread, r) for r in CURVE if r < 1},
            "abs_width_s": {f"{r:.2f}": threshold(width, r) for r in CURVE if r < 1},
        },
        "calibration": {"cover_q10_q90_dev": cal["all"] ["cover_q10_q90"], "scale_fit": s_fit,
                        "scale_needed": bool(needed), "scale_frozen": cal["scale"] ["frozen"],
                        "rule": cal["scale"] ["rule"]},
        "comparator": {"name": COMP_NAME, "proxy": best["kind"], "k": best["k"],
                       "spread": ("var = population variance of the last k observed intervals d[j-k..j-1]"
                                  if best["kind"] == "var" else
                                  "cv2 = variance / mean^2 of the last k observed intervals d[j-k..j-1]"),
                       "fire_if": "proxy <= threshold", "threshold": best["tau"],
                       "dev_fire_rate": float(fire_comp.mean()),
                       "chosen_by": "lowest early-fire share on pause5 at the 80% fire rate (ties: lower miss), "
                                    f"over kinds {list(PROXY_KINDS)} x k {list(PROXY_KS)}"},
        "pause5": f"targets whose actual interval is >= the {PAUSE5_Q:g}th percentile of the target intervals of the same performance",
        "inputs": {rel(S.DEV_EVENTS): sha256_file(S.DEV_EVENTS),
                   **{rel(p): sha256_file(p) for p in CROSSFIT.values()},
                   rel(COMP_PRED): sha256_file(COMP_PRED)},
        "code": {rel(__file__): sha256_file(__file__), rel(S.__file__): sha256_file(S.__file__)},
        "apply_on_test": [
            "python -B research/ideas/5/src/gate.py apply --gate research/ideas/5/out/GATE.json "
            "--events <test events.jsonl> --pred <ours test pred.jsonl> --method ours --out <ours gated.jsonl>",
            "python -B research/ideas/5/src/gate.py apply --gate research/ideas/5/out/GATE.json "
            "--events <test events.jsonl> --pred <periodic test pred.jsonl> --method comparator --out <periodic gated.jsonl>",
            "(only if the commander picks the alternative) the same with --method ours_abs_width",
            "score.py: pass the gated files under new names and keep --comparators last,ma,linear,kalman,periodic "
            "so that the gated rows do not enter the bootstrap",
        ],
    }
    detail = {"gate": gate, "targets": {"n": int(len(actual)), "clusters": T["n_clusters"],
                                        "pause5": int(pause5.sum()), "sp_pause": int(T["pause"].sum()),
                                        "sp_around": int(T["around"].sum())},
              "calibration": cal, "proxy_variants": variants, "policies": pol, "by_drummer": by_drummer,
              "curve": curve, "alt_spreads": alt_rows,
              "bootstrap": {"n_boot": n_boot, "seed": BOOT_SEED, "diffs": boot}}
    return gate, detail


# ----------------------------------------------------------------------------
# report


def pc(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def ms(x):
    return "—" if x is None else f"{x:.1f}"


def key_findings(detail):
    pol, b, cal, g = detail["policies"], detail["bootstrap"] ["diffs"], detail["calibration"], detail["gate"]
    oa, og, ob = pol["ours_mode30_always"], pol["ours_mode30_gated"], pol["ours_mode30_abs"]
    pa, pg = pol["periodic_always"], pol["periodic_gated_proxy"]
    c95 = next(c for c in detail["curve"] if abs(c["rate"] - 0.95) < 1e-9)["ours_abs"]

    def d(name):
        v = b[name]
        return f"{100 * v['point']:+.1f} pt, 95% {100 * v['ci95'] [0]:+.1f} to {100 * v['ci95'] [1]:+.1f}"

    covs = [v["cover_q10_q90"] for v in cal["by_drummer"].values()]
    qcov = [v["cover_q10_q90"] for v in cal["by_spread_quintile"]]
    t95 = g["thresholds_by_fire_rate_dev"] ["abs_width_s"] ["0.95"]
    return [
        "## Key findings (dev)", "",
        f"1. **Calibration.** [q10, q90] covers {pc(cal['all'] ['cover_q10_q90'])} of the dev targets (nominal 80%; "
        f"per drummer {pc(min(covs))}–{pc(max(covs))}; per rel_spread quintile {pc(min(qcov))}–{pc(max(qcov))}). "
        f"The fitted single scale is s = {cal['scale'] ['fit']:.4f}, so no scaling is applied (frozen s = 1). "
        f"At pauses the band is too low: the human comes after q90 in {pc(1 - cal['pause5'] ['below_q90'])} of pause5 targets "
        f"and {pc(1 - cal['sp_pause'] ['below_q90'])} of score.py pauses (a pause is a surprise for the model).",
        f"2. **Frozen gate (the specified form)**: fire when rel_spread <= {g['ours'] ['threshold']:.4f} "
        f"(fires on {pc(g['ours'] ['dev_fire_rate'])} of dev). Early fires overall {pc(oa['all'] ['early'])} → {pc(og['all'] ['early'])}; "
        f"at pause5 {pc(oa['pause5'] ['early'])} → {pc(og['pause5'] ['early'])} ({d('pause5_early: ours_gated - ours_always')}); "
        f"around score.py pauses {pc(oa['sp_around'] ['early'])} → {pc(og['sp_around'] ['early'])}. "
        f"Misses rise {pc(oa['all'] ['miss'])} → {pc(og['all'] ['miss'])} because every wait counts as a miss in score.py. "
        f"Fired median {ms(og['all'] ['fired_median_ms'])} ms (always-fire {ms(oa['all'] ['fired_median_ms'])} ms).",
        f"3. **Against periodic gated by its own rolling variance at the same 80%** ({g['comparator'] ['proxy']}, k = {g['comparator'] ['k']}): "
        f"ours fires early less overall ({pc(og['all'] ['early'])} vs {pc(pg['all'] ['early'])}; {d('all_early: ours_gated - periodic_gated')}), "
        f"misses less ({pc(og['all'] ['miss'])} vs {pc(pg['all'] ['miss'])}; {d('all_miss: ours_gated - periodic_gated')}) and has a lower fired median "
        f"({ms(og['all'] ['fired_median_ms'])} vs {ms(pg['all'] ['fired_median_ms'])} ms), but it does NOT fire early less around pauses "
        f"(pause5 {pc(og['pause5'] ['early'])} vs {pc(pg['pause5'] ['early'])}, {d('pause5_early: ours_gated - periodic_gated')}; "
        f"around score.py pauses {pc(og['sp_around'] ['early'])} vs {pc(pg['sp_around'] ['early'])}, {d('sp_around_early: ours_gated - periodic_gated')}). "
        f"The relative spread hardly singles out pauses: the gate fires on {pc(og['pause5'] ['fire'])} of pause5 targets (80.0% overall).",
        f"4. **Alternative, not the specified form: gate on the absolute width** q90 − q10 <= {1000 * g['alternative_abs_width'] ['threshold']:.1f} ms "
        f"(fires on {pc(g['alternative_abs_width'] ['dev_fire_rate'])}). Pause5 early {pc(ob['pause5'] ['early'])} "
        f"(vs periodic gated: {d('pause5_early: abs_gated - periodic_gated')}), around score.py pauses {pc(ob['sp_around'] ['early'])} "
        f"({d('sp_around_early: abs_gated - periodic_gated')}), miss {pc(ob['all'] ['miss'])} ({d('all_miss: abs_gated - periodic_gated')}), "
        f"early overall {pc(ob['all'] ['early'])}, fired median {ms(ob['all'] ['fired_median_ms'])} ms. It fires on {pc(ob['pause5'] ['fire'])} of pause5 targets. "
        "The early/miss line is an absolute 30 ms, so the absolute width tracks that risk better than the relative width. "
        "It was picked after comparing 4 spreads on dev; which form is frozen is the commander's call (dev only, before the test).",
        f"5. **The upside line** (fewer early fires around pauses without more misses): at an 80% fire rate the waits alone are 20% misses, "
        f"so on dev every gated policy misses more than both always-fire policies (ours always-fire miss {pc(oa['all'] ['miss'])}, "
        f"periodic always-fire {pc(pa['all'] ['miss'])}). "
        "Against periodic gated at the same rate, the alternative meets it on dev and the specified form does not. "
        f"For reference, the alternative at a 95% fire rate (width <= {1000 * t95:.1f} ms) has miss {pc(c95['all'] ['miss'])} "
        f"(periodic always-fire {pc(pa['all'] ['miss'])}), pause5 early {pc(c95['pause5'] ['early'])} (periodic always-fire {pc(pa['pause5'] ['early'])}), "
        f"around score.py pauses {pc(c95['sp_around'] ['early'])} (periodic always-fire {pc(pa['sp_around'] ['early'])}).",
        "6. The thresholds come from cross-fit models trained on 2 or 5 drummers; the test uses the final model trained on all 6, "
        "so its fire rate on the test drummers can differ from 80% (per dev drummer the specified gate fires on "
        f"{pc(min(v['ours_mode30_gated'] ['all'] ['fire'] for v in detail['by_drummer'].values()))}–"
        f"{pc(max(v['ours_mode30_gated'] ['all'] ['fire'] for v in detail['by_drummer'].values()))}). The median error over all targets "
        "(score.py, the pass line) does not change with the gate.",
        "",
    ]


def render(detail):
    g, pol, cal = detail["gate"], detail["policies"], detail["calibration"]
    tg = detail["targets"]
    L = ["# #5 wait policy (the gate) on dev — c-gate", "",
         f"Created {g['created']} by `src/gate.py dev` (all numbers below are printed by the script). "
         "Dev side only; the sealed test drummers were not opened.", ""]
    L += ["## Setup", "",
          f"- Predictions: the drummer-grouped cross-fit predictions of c-model (`work/crossfit/`): every dev drummer is "
          f"predicted by a model that never saw that drummer. Targets {tg['n']} in {tg['clusters']} performances.",
          "- Our spread: `rel_spread = (q90 - q10) / (q50 - t[j-1])` (10–90% band of the next interval, relative to its median). "
          "Fire at the row's point when `rel_spread <= tau`, else wait for the human event.",
          f"- `tau` = the 80th percentile of rel_spread over dev = **{g['ours'] ['threshold']:.6f}** "
          f"(dev fire rate {pc(g['ours'] ['dev_fire_rate'])}).",
          f"- Best comparator `periodic` with its own spread proxy (rolling interval variance): chosen variant "
          f"**{g['comparator'] ['proxy']}, k = {g['comparator'] ['k']}**, threshold {g['comparator'] ['threshold']:.6g} "
          f"(dev fire rate {pc(g['comparator'] ['dev_fire_rate'])}); chosen {g['comparator'] ['chosen_by']}.",
          f"- Subsets: **pause5** = {g['pause5']} ({tg['pause5']} targets). score.py's pause = gap >= 3x the median of the "
          f"previous 8 intervals and >= 0.25 s ({tg['sp_pause']}); around = pause + the next 2 targets ({tg['sp_around']}).",
          "- early = fired >= 30 ms before the human event; miss = fired >= 30 ms late, or waited (score.py). "
          "Both are shares of ALL targets of the subset (waits stay in the denominator). "
          "'fired median' = median |error| over fired targets only; the score.py median (all targets) does not change with the gate.",
          ""]
    L += key_findings(detail)
    L += ["## (1) Calibration of q10..q90 (ours, cross-fit)", "",
          "| subset | n | below q10 | below q50 | below q90 | cover [q10,q90] |", "|---|---|---|---|---|---|"]
    rows = [("all", cal["all"]), ("pause5", cal["pause5"]), ("score.py pause", cal["sp_pause"])]
    rows += [(d, v) for d, v in cal["by_drummer"].items()]
    rows += [(f"rel_spread quintile {i + 1} ({v['rel_spread_range'] [0]:.3f}–{v['rel_spread_range'] [1]:.3f})", v)
             for i, v in enumerate(cal["by_spread_quintile"])]
    for name, v in rows:
        L.append(f"| {name} | {v['n']} | {pc(v['below_q10'])} | {pc(v['below_q50'])} | {pc(v['below_q90'])} | {pc(v['cover_q10_q90'])} |")
    sc = cal["scale"]
    L += ["", f"Single scale factor fitted on dev (q10/q90 about q50, coverage 80%): s = {sc['fit']:.4f} "
              f"(coverage {pc(sc['cover_at_fit'])}). Needed: **{'yes' if sc['needed'] else 'no'}** → frozen s = {sc['frozen']:.4f}. "
              "The gate does not depend on s.", ""]
    L += ["## (2)+(3) Policies on dev at the frozen thresholds", "",
          "| policy | fire | early (all) | miss (all) | late (all) | fired median ms | fired p90 ms | pause5: fire | pause5: early | pause5: miss | sp around: early | sp around: miss |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    names = [("ours_mode30_always", "ours, mode:30, always fire"), ("ours_mode30_gated", "**ours, mode:30, gated (80%)**"),
             ("ours_q50_always", "ours, q50, always fire"), ("ours_q50_gated", "**ours, q50, gated (80%)**"),
             ("ours_mode30_abs", "(alternative) ours, mode:30, gated by abs width (80%)"),
             ("ours_q50_abs", "(alternative) ours, q50, gated by abs width (80%)"),
             ("periodic_always", "periodic, always fire"), ("periodic_gated_proxy", "periodic, gated by rolling variance (80%)"),
             ("ours_mode30_gated_by_proxy", "(ablation) ours mode:30, gated by the rolling variance")]
    for k, lab in names:
        p = pol[k]
        L.append(f"| {lab} | {pc(p['all'] ['fire'])} | {pc(p['all'] ['early'])} | {pc(p['all'] ['miss'])} | {pc(p['all'] ['late'])} | "
                 f"{ms(p['all'] ['fired_median_ms'])} | {ms(p['all'] ['fired_p90_ms'])} | {pc(p['pause5'] ['fire'])} | "
                 f"{pc(p['pause5'] ['early'])} | {pc(p['pause5'] ['miss'])} | {pc(p['sp_around'] ['early'])} | {pc(p['sp_around'] ['miss'])} |")
    L += ["", "score.py pause only (the gap itself): "
          + "; ".join(f"{lab.strip('*')}: early {pc(pol[k] ['sp_pause'] ['early'])}, miss {pc(pol[k] ['sp_pause'] ['miss'])}"
                      for k, lab in names[:8]), ""]
    b = detail["bootstrap"]
    L += [f"### Differences, performance bootstrap ({b['n_boot']} resamples, seed {b['seed']}; ours = mode:30)", "",
          "| difference (percentage points) | point | 95% interval |", "|---|---|---|"]
    for name, v in b["diffs"].items():
        L.append(f"| {name} | {100 * v['point']:+.1f} | {100 * v['ci95'] [0]:+.1f} to {100 * v['ci95'] [1]:+.1f} |")
    L += ["", "## Per drummer (mode:30; gated = 80% threshold)", "",
          "| drummer | n | gated fire | early: always → gated | miss: always → gated | fired median ms | pause5 early: always → gated | abs-width gate: fire / early / miss / pause5 early | periodic gated: early / miss / pause5 early |",
          "|---|---|---|---|---|---|---|---|---|"]
    for d, v in detail["by_drummer"].items():
        a, gq, pp, ab = v["ours_mode30_always"], v["ours_mode30_gated"], v["periodic_gated_proxy"], v["ours_mode30_abs"]
        L.append(f"| {d} | {a['all'] ['n']} | {pc(gq['all'] ['fire'])} | {pc(a['all'] ['early'])} → {pc(gq['all'] ['early'])} | "
                 f"{pc(a['all'] ['miss'])} → {pc(gq['all'] ['miss'])} | {ms(gq['all'] ['fired_median_ms'])} | "
                 f"{pc(a['pause5'] ['early'])} → {pc(gq['pause5'] ['early'])} | "
                 f"{pc(ab['all'] ['fire'])} / {pc(ab['all'] ['early'])} / {pc(ab['all'] ['miss'])} / {pc(ab['pause5'] ['early'])} | "
                 f"{pc(pp['all'] ['early'])} / {pc(pp['all'] ['miss'])} / {pc(pp['pause5'] ['early'])} |")
    L += ["", "## Trade-off by fire rate (dev; thresholds re-chosen per row; only the 80% row is frozen)", "",
          "| fire rate | ours: early | ours: miss | ours: fired median ms | ours: pause5 early | ours: sp pause early | ours: sp around early "
          "| periodic: early | periodic: miss | periodic: fired median ms | periodic: pause5 early | periodic: sp pause early | periodic: sp around early |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in detail["curve"]:
        o, p = c["ours"], c["periodic"]
        L.append(f"| {pc(c['rate'])} | {pc(o['all'] ['early'])} | {pc(o['all'] ['miss'])} | {ms(o['all'] ['fired_median_ms'])} | "
                 f"{pc(o['pause5'] ['early'])} | {pc(o['sp_pause'] ['early'])} | {pc(o['sp_around'] ['early'])} | "
                 f"{pc(p['all'] ['early'])} | {pc(p['all'] ['miss'])} | "
                 f"{ms(p['all'] ['fired_median_ms'])} | {pc(p['pause5'] ['early'])} | {pc(p['sp_pause'] ['early'])} | "
                 f"{pc(p['sp_around'] ['early'])} |")
    L += ["", "Alternative gate (absolute width q90 - q10) by fire rate:", "",
          "| fire rate | early | miss | fired median ms | pause5 early | sp pause early | sp around early |", "|---|---|---|---|---|---|---|"]
    for c in detail["curve"]:
        o = c["ours_abs"]
        L.append(f"| {pc(c['rate'])} | {pc(o['all'] ['early'])} | {pc(o['all'] ['miss'])} | {ms(o['all'] ['fired_median_ms'])} | "
                 f"{pc(o['pause5'] ['early'])} | {pc(o['sp_pause'] ['early'])} | {pc(o['sp_around'] ['early'])} |")
    L += ["", "## Exploratory, not frozen: other spreads for ours (mode:30) at the same 80% fire rate", "",
          "| spread | early (all) | miss (all) | fired median ms | pause5: fire | pause5: early | sp pause: fire | sp pause: early | sp around: early | sp around: miss |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, p in detail["alt_spreads"].items():
        L.append(f"| {name} | {pc(p['all'] ['early'])} | {pc(p['all'] ['miss'])} | {ms(p['all'] ['fired_median_ms'])} | "
                 f"{pc(p['pause5'] ['fire'])} | {pc(p['pause5'] ['early'])} | {pc(p['sp_pause'] ['fire'])} | {pc(p['sp_pause'] ['early'])} | "
                 f"{pc(p['sp_around'] ['early'])} | {pc(p['sp_around'] ['miss'])} |")
    L += ["", "## Comparator proxy variants (periodic, 80% fire rate)", "",
          "| kind | k | pause5 early | sp pause early | early (all) | miss (all) | fired median ms |", "|---|---|---|---|---|---|---|"]
    for v in detail["proxy_variants"]:
        L.append(f"| {v['kind']} | {v['k']} | {pc(v['pause5_early'])} | {pc(v['sp_pause_early'])} | {pc(v['all_early'])} | "
                 f"{pc(v['all_miss'])} | {ms(v['fired_median_ms'])} |")
    L += ["", "## Frozen (out/GATE.json)", "", "```json", json.dumps(g, indent=1), "```", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------
# apply (test side, or any side): add "fire" with the frozen thresholds


def apply(gate_path, events_path, pred_path, method, out_path):
    with open(gate_path) as f:
        g = json.load(f)
    perfs = S.load_events(events_path)
    T = S.build_targets(perfs)
    if method == "ours":
        P = S.load_preds(pred_path, T)
        if P["q"] is None:
            raise SystemExit("ours needs q10/q50/q90")
        fire = ours_spread(P["q"], T["prev"]) <= g["ours"] ["threshold"]
    elif method == "ours_abs_width":
        P = S.load_preds(pred_path, T)
        if P["q"] is None:
            raise SystemExit("ours_abs_width needs q10/q50/q90")
        fire = (P["q"] ["q90"] - P["q"] ["q10"]) <= g["alternative_abs_width"] ["threshold"]
    elif method == "comparator":
        S.load_preds(pred_path, T)  # strict coverage check
        c = g["comparator"]
        fire = proxy_spread(perfs, c["proxy"], int(c["k"])) <= c["threshold"]
    else:
        raise SystemExit("--method ours|ours_abs_width|comparator")
    if os.path.abspath(out_path) == os.path.abspath(pred_path):
        raise SystemExit("--out must differ from --pred")
    n = 0
    with open(pred_path) as f, open(out_path, "w") as o:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            r["fire"] = bool(fire[T["key"] [(r["perf_id"], int(r["index"]))]])
            o.write(json.dumps(r) + "\n")
            n += 1
    print(json.dumps({"out": out_path, "rows": n, "fire_rate": float(fire.mean()), "method": method}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("dev")
    a.add_argument("--boot", type=int, default=10_000)
    a.add_argument("--out-json", default=os.path.join(OUT, "GATE.json"))
    a.add_argument("--out-detail", default=os.path.join(LANE, "work", "gate_dev_detail.json"))
    a.add_argument("--out-md", default=os.path.join(OUT, "GATE.md"))
    b = sub.add_parser("apply")
    b.add_argument("--gate", required=True)
    b.add_argument("--events", required=True)
    b.add_argument("--pred", required=True)
    b.add_argument("--method", required=True)
    b.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "dev":
        if os.path.abspath(S.DEV_EVENTS) != os.path.join(LANE, "data", "dev", "events.jsonl"):
            raise SystemExit("dev events path changed")
        gate, detail = dev(args.boot)
        md = render(detail)
        with open(args.out_json, "w") as f:
            f.write(json.dumps(gate, indent=1) + "\n")
        with open(args.out_detail, "w") as f:
            f.write(json.dumps(detail, indent=1) + "\n")
        with open(args.out_md, "w") as f:
            f.write(md + "\n")
        print(md)
    else:
        apply(args.gate, args.events, args.pred, args.method, args.out)


if __name__ == "__main__":
    main()
