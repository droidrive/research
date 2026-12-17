#!/usr/bin/env python3
"""Five causal comparators for #5 (next-event time), spec A of
research/ideas/PUSH2-2026-12-17.md. Lane: research/ideas/5/.

Every comparator predicts the time of event j (j >= 8) from the event TIMES
t[0..j-1] only (no velocities, classes or metadata; meta.bpm is never read).
All hyper-parameters are chosen on dev by the median absolute error (the
primary metric of spec A) and written to out/baseline_params.json; the test
side reuses that file unchanged (`predict`), never re-tunes.

  last      t[j-1] + (t[j-1] - t[j-2])
  ma        t[j-1] + mean of the last k intervals (fewer if fewer exist); k on dev
  linear    least-squares line through the last m intervals (interval vs index),
            extrapolated one step (linear tempo change); m on dev
  kalman    tempo tracker, state = (phase, period). phase = grid time of the
            latest event, period = grid step. Each event advances the grid by
            n steps: mode "event" n = 1 (period = inter-event interval), mode
            "grid" n = the ratio d/period snapped (in log scale) to
            {1/4, 1/3, 1/2, 2/3, 1, 3/2, 2, 3, 4, 6, 8}. Process noise
            diag(q_phase, q_period) * n, observation noise r = (10 ms)^2;
            q_phase / r and q_period / r on dev. Innovations beyond `gate` sigma
            (on dev) or steps beyond 12 periods re-anchor the phase on the event
            (period kept), so the period follows the common inter-event step.
            Next event = phase + n_next * period, n_next = 1 (event) or the
            last snapped ratio (grid).
  periodic  period from the autocorrelation of the past onsets in a window of W
            seconds (histogram of pairwise onset differences, 5 ms bins, Gaussian
            smoothing sigma 10 ms, lag range [lag_min, min(lag_max, W/2)],
            raw or overlap-normalised, peak refined by the mean of the
            differences within 15 ms). The past event a closest to
            t[j-1] - period (within 60 ms) is the match of the current event;
            anchor "past":    next = t[a+1] + period  (one period after the
                              matching past event),
            anchor "current": next = t[j-1] + (t[a+1] - t[a]).
            Without a match or with too little history: the fallback
            comparator (ma or kalman with their chosen settings).
            W, lag_min, normalisation, anchor and fallback on dev.
Predicted intervals are floored at 20 ms (two events are always more than
20 ms apart by the event rule of spec A).

Usage
  python -B baselines.py tune                    # dev only: tune, write params, dev predictions
  python -B baselines.py predict --events E --params out/baseline_params.json \\
         --out-dir D --tag test                  # frozen params on any events file
"""

import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import os
import sys
import time

import numpy as np

LANE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEV_EVENTS = os.path.join(LANE, "data", "dev", "events.jsonl")
OUT = os.path.join(LANE, "out")
FIRST = 8
MIN_INTERVAL = 0.020
NAMES = ["last", "ma", "linear", "kalman", "periodic"]

KF_R = 1e-4  # (10 ms)^2; only the ratios q / r matter
KF_RATIOS = np.array([0.25, 1 / 3, 0.5, 2 / 3, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0])
KF_LOG_RATIOS = np.log(KF_RATIOS)
KF_MAX_STEPS = 12.0

PER_BIN = 0.005
PER_SIGMA_BINS = 2.0
PER_REFINE = 0.015
PER_MATCH_TOL = 0.060
PER_LAG_MAX = 5.0
PER_D_MIN = 0.05  # below every lag_min tried

GRID = {
    # first pass (16:57) had its best at the grid edge for ma, linear, kalman and periodic;
    # the grids below extend those edges (both passes are in work/c-baselines_tune*.log)
    "ma": [{"k": k} for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 100000)],
    "linear": [{"m": m} for m in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256)],
    "kalman": [{"mode": mo, "q_phase": qf, "q_period": qp, "gate": g}
               for mo in ("event", "grid")
               for qf in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
               for qp in (1e-3, 1e-2, 1e-1, 1.0)
               for g in (3.0, 5.0, 8.0)],
    "periodic": [{"window_s": w, "lag_min_s": lm, "norm": nm, "anchor": an}
                 for w in (8.0, 12.0, 16.0, 24.0)
                 for lm in (0.1, 0.15, 0.25)
                 for nm in ("raw", "unbiased")
                 for an in ("past", "current")],
}


def load_times(path):
    perfs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            perfs.append((r["id"], np.array([e["t"] for e in r["events"]], dtype=np.float64)))
    return perfs


# ----------------------------------------------------------------------------
# predictors: f(t, params) -> predictions for j = FIRST..len(t)-1, from t[:j] only


def pred_last(t, p=None):
    j = np.arange(FIRST, len(t))
    return t[j - 1] + np.maximum(t[j - 1] - t[j - 2], MIN_INTERVAL)


def pred_ma(t, p):
    k = p["k"]
    j = np.arange(FIRST, len(t))
    a = np.maximum(0, j - 1 - k)
    return t[j - 1] + np.maximum((t[j - 1] - t[a]) / (j - 1 - a), MIN_INTERVAL)


def _linear_one(y):
    m = len(y)
    x = np.arange(-m + 1, 1, dtype=np.float64)
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    b = ((x - xm) * (y - ym)).sum() / sxx if sxx > 0 else 0.0
    return ym + b * (1.0 - xm)


def pred_linear(t, p):
    m = p["m"]
    n = len(t)
    d = np.diff(t)  # d[i] = t[i+1] - t[i], the interval ending at event i+1
    out = np.empty(n - FIRST)
    for j in range(FIRST, n):
        # intervals ending at events j-m+1..j-1  ->  d[j-1-m .. j-2]
        lo = max(0, j - 1 - m)
        if j - 1 - lo >= m:
            break
        out[j - FIRST] = t[j - 1] + max(_linear_one(d[lo:j - 1]), MIN_INTERVAL)
    # full windows, vectorised: target j uses d[j-1-m : j-1], i.e. window start s = j-1-m
    js = np.arange(max(FIRST, m + 1), n)
    if len(js):
        win = np.lib.stride_tricks.sliding_window_view(d, m)[js - 1 - m]
        x = np.arange(-m + 1, 1, dtype=np.float64)
        xm = x.mean()
        sxx = ((x - xm) ** 2).sum()
        ym = win.mean(axis=1)
        if sxx > 0:
            b = ((win - ym[:, None]) * (x - xm)).sum(axis=1) / sxx
        else:
            b = np.zeros(len(js))
        out[js - FIRST] = t[js - 1] + np.maximum(ym + b * (1.0 - xm), MIN_INTERVAL)
    return out


def pred_kalman(t, p):
    n = len(t)
    grid = p["mode"] == "grid"
    r = KF_R
    qf, qp = p["q_phase"] * r, p["q_period"] * r
    d0 = np.diff(t[:FIRST])
    P0 = float(np.median(d0))
    x0, x1 = float(t[0]), P0  # phase, period
    c00, c01, c11 = r, 0.0, (0.1 * P0) ** 2
    n_last = 1.0
    out = np.empty(n - FIRST)
    gate2 = p.get("gate", 5.0) ** 2
    for j in range(1, n):
        if j >= FIRST:
            step = n_last if grid else 1.0
            out[j - FIRST] = max(x0 + step * x1, t[j - 1] + MIN_INTERVAL)
        tj = t[j]
        dlt = tj - x0
        ratio = dlt / x1 if x1 > 0 else 1e9
        if grid:
            if ratio > 0:
                k = int(np.argmin(np.abs(KF_LOG_RATIOS - np.log(ratio))))
                s = float(KF_RATIOS[k])
            else:
                s = 1.0
        else:
            s = 1.0
        # predict
        p0 = x0 + s * x1
        p1 = x1
        a00 = c00 + 2 * s * c01 + s * s * c11 + qf * s
        a01 = c01 + s * c11
        a11 = c11 + qp * s
        # update with the observed time
        S = a00 + r
        nu = tj - p0
        if ratio > KF_MAX_STEPS or nu * nu > gate2 * S:
            x0 = tj  # re-anchor the phase, keep the period
            c00, c01, c11 = r, 0.0, a11
            continue
        k0, k1 = a00 / S, a01 / S
        x0 = p0 + k0 * nu
        x1 = p1 + k1 * nu
        c00, c01, c11 = (1 - k0) * a00, (1 - k0) * a01, a11 - k1 * a01
        x1 = min(max(x1, MIN_INTERVAL), 4.0)
        n_last = s
    return out


def _kernel():
    h = int(np.ceil(3 * PER_SIGMA_BINS))
    x = np.arange(-h, h + 1)
    k = np.exp(-0.5 * (x / PER_SIGMA_BINS) ** 2)
    return k / k.sum()


_KERNEL = _kernel()


def pred_periodic_multi(t, W, lmins, norms, anchors):
    """All (lag_min, norm, anchor) variants for one window W in one pass.

    Returns {(lag_min, norm, anchor): predictions}, NaN where there is no match
    (the caller fills those from the fallback comparator).
    """
    lmax = min(PER_LAG_MAX, W / 2.0)
    n = len(t)
    res = {(lm, nm, an): np.full(n - FIRST, np.nan)
           for lm in lmins for nm in norms for an in anchors}
    lmin_all = min(lmins)
    nb = int(np.ceil(lmax / PER_BIN)) + len(_KERNEL) + 2
    lags = np.arange(nb) * PER_BIN
    valid0 = {lm: (lags >= lm) & (lags <= lmax) for lm in lmins}
    for j in range(FIRST, n):
        cur = t[j - 1]
        lo = int(np.searchsorted(t, cur - W, side="left"))
        tw = t[lo:j]
        span = cur - tw[0]
        if len(tw) < 4 or span < 1.5 * lmin_all:
            continue
        D = tw[:, None] - tw[None, :]
        D = D[(D >= PER_D_MIN) & (D <= lmax + 3 * PER_BIN)]  # fixed bounds: same result alone or in a sweep
        if D.size == 0:
            continue
        h = np.bincount(np.rint(D / PER_BIN).astype(np.int64), minlength=nb)[:nb]
        hs_raw = np.convolve(h, _KERNEL, mode="same")
        enough = lags <= span / 1.5
        for nm in norms:
            hs = hs_raw if nm == "raw" else hs_raw / np.maximum(span - lags, PER_BIN)
            for lm in lmins:
                if span < 1.5 * lm:
                    continue
                hv = np.where(valid0[lm] & enough, hs, -1.0)
                i0 = int(np.argmax(hv))
                if hv[i0] <= 0:
                    continue
                T0 = lags[i0]
                near = D[np.abs(D - T0) <= PER_REFINE]
                T = float(near.mean()) if near.size else T0
                u = cur - T
                a = int(np.searchsorted(tw, u))
                if a > 0 and (a == len(tw) or abs(tw[a - 1] - u) <= abs(tw[a] - u)):
                    a -= 1
                if abs(tw[a] - u) > PER_MATCH_TOL or a >= len(tw) - 1:
                    continue
                for an in anchors:
                    if an == "past":
                        b = a + 1
                        while b < len(tw) - 1 and tw[b] + T <= cur + MIN_INTERVAL:
                            b += 1
                        if b >= len(tw) - 1:
                            continue
                        pr = tw[b] + T
                    else:
                        pr = cur + (tw[a + 1] - tw[a])
                    res[(lm, nm, an)] [j - FIRST] = max(pr, cur + MIN_INTERVAL)
    return res


def pred_periodic(t, p, fallback):
    key = (p["lag_min_s"], p["norm"], p["anchor"])
    y = pred_periodic_multi(t, p["window_s"], [key[0]], [key[1]], [key[2]])[key]
    used = ~np.isnan(y)
    return np.where(used, y, fallback), used


# ----------------------------------------------------------------------------
# running over a whole events file


def predict_all(perfs, name, p, chosen=None):
    preds, used_n, tot = [], 0, 0
    for pid, t in perfs:
        if len(t) <= FIRST:
            preds.append(np.empty(0))
            continue
        if name == "last":
            y = pred_last(t)
        elif name == "ma":
            y = pred_ma(t, p)
        elif name == "linear":
            y = pred_linear(t, p)
        elif name == "kalman":
            y = pred_kalman(t, p)
        elif name == "periodic":
            fb = p.get("fallback", "ma")
            fy = pred_ma(t, chosen["ma"]) if fb == "ma" else pred_kalman(t, chosen["kalman"])
            y, used = pred_periodic(t, p, fy)
            used_n += int(used.sum())
            tot += len(used)
        else:
            raise ValueError(name)
        preds.append(y)
    info = {"periodic_match_share": used_n / tot} if name == "periodic" and tot else {}
    return preds, info


def actuals(perfs):
    return np.concatenate([t[FIRST:] for _, t in perfs if len(t) > FIRST])


def write_preds(path, perfs, preds):
    with open(path, "w") as f:
        for (pid, t), y in zip(perfs, preds):
            for i, v in enumerate(y):
                f.write(json.dumps({"perf_id": pid, "index": FIRST + i, "pred_time": round(float(v), 6)},
                                   separators=(",", ":")) + "\n")


_PERFS = None
_ACT = None


def _init(path):
    global _PERFS, _ACT
    _PERFS = load_times(path)
    _ACT = actuals(_PERFS)


def _eval(job):
    name, p, chosen = job
    t0 = time.time()
    preds, info = predict_all(_PERFS, name, p, chosen)
    e = np.abs(np.concatenate(preds) - _ACT) * 1000
    p50, p90, p95 = np.percentile(e, [50, 90, 95])
    return {"name": name, "params": p, "median_ms": float(p50), "p90_ms": float(p90),
            "p95_ms": float(p95), "mean_ms": float(e.mean()), "sec": round(time.time() - t0, 1), **info}


def _eval_periodic_window(job):
    """All periodic variants of one window W (one pass); one result per variant and fallback."""
    W, chosen = job
    t0 = time.time()
    lmins = sorted({g["lag_min_s"] for g in GRID["periodic"]})
    norms = sorted({g["norm"] for g in GRID["periodic"]})
    anchors = sorted({g["anchor"] for g in GRID["periodic"]})
    acc, fbs = {}, {"ma": [], "kalman": []}
    for pid, t in _PERFS:
        if len(t) <= FIRST:
            continue
        fbs["ma"].append(pred_ma(t, chosen["ma"]))
        fbs["kalman"].append(pred_kalman(t, chosen["kalman"]))
        for k, y in pred_periodic_multi(t, W, lmins, norms, anchors).items():
            acc.setdefault(k, []).append(y)
    fbs = {k: np.concatenate(v) for k, v in fbs.items()}
    out = []
    for (lm, nm, an), ys in sorted(acc.items()):
        y = np.concatenate(ys)
        used = ~np.isnan(y)
        for fb in ("ma", "kalman"):
            e = np.abs(np.where(used, y, fbs[fb]) - _ACT) * 1000
            p50, p90, p95 = np.percentile(e, [50, 90, 95])
            out.append({"name": "periodic",
                        "params": {"window_s": W, "lag_min_s": lm, "norm": nm, "anchor": an, "fallback": fb},
                        "median_ms": float(p50), "p90_ms": float(p90), "p95_ms": float(p95),
                        "mean_ms": float(e.mean()), "periodic_match_share": float(used.mean()),
                        "sec_window_pass": round(time.time() - t0, 1)})
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tune(workers):
    _init(DEV_EVENTS)
    os.makedirs(OUT, exist_ok=True)
    results = {"last": [_eval(("last", {}, None))]}
    print(json.dumps(results["last"] [0]), flush=True)
    chosen = {"last": {}}
    with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(DEV_EVENTS,)) as ex:
        for name in ("ma", "linear", "kalman"):
            jobs = [(name, p, chosen) for p in GRID[name]]
            results[name] = list(ex.map(_eval, jobs))
            best = min(results[name], key=lambda r: r["median_ms"])
            chosen[name] = best["params"]
            print(name, "best", json.dumps(best), flush=True)
        windows = sorted({g["window_s"] for g in GRID["periodic"]})
        results["periodic"] = [r for rs in ex.map(_eval_periodic_window, [(w, dict(chosen)) for w in windows])
                               for r in rs]
        best = min(results["periodic"], key=lambda r: r["median_ms"])
        chosen["periodic"] = best["params"]
        print("periodic best", json.dumps(best), flush=True)
    params = {
        "created": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds"),
        "spec": "research/ideas/PUSH2-2026-12-17.md section A",
        "selection": "dev median absolute error of the predicted next-event time (all dev targets)",
        "dev_events_sha256": sha256_file(DEV_EVENTS),
        "baselines_py_sha256": sha256_file(os.path.abspath(__file__)),
        "chosen": chosen,
        "tuning": results,
    }
    with open(os.path.join(OUT, "baseline_params.json"), "w") as f:
        json.dump(params, f, indent=1)
        f.write("\n")
    predict(DEV_EVENTS, os.path.join(OUT, "baseline_params.json"), OUT, "dev")


def predict(events_path, params_path, out_dir, tag):
    with open(params_path) as f:
        params = json.load(f)
    ch = params["chosen"]
    perfs = load_times(events_path)
    os.makedirs(out_dir, exist_ok=True)
    for name in NAMES:
        preds, info = predict_all(perfs, name, ch[name], ch)
        path = os.path.join(out_dir, f"pred_{tag}_{name}.jsonl")
        write_preds(path, perfs, preds)
        print(name, path, json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--workers", type=int, default=2)
    pr = sub.add_parser("predict")
    pr.add_argument("--events", required=True)
    pr.add_argument("--params", default=os.path.join(OUT, "baseline_params.json"))
    pr.add_argument("--out-dir", required=True)
    pr.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.cmd == "tune":
        tune(min(a.workers, 2))
    else:
        predict(a.events, a.params, a.out_dir, a.tag)


if __name__ == "__main__":
    main()
