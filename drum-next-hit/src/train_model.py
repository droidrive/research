"""Train the next-interval quantile model on dev drummers (#5, lane C).

Usage (system python3 with torch; CPU, 2 threads):
  nice -n 19 python3 -B src/train_model.py --val-drummers drummer2,drummer9,drummer10,drummer4 \
      --out work/runs/<name> [hyperparameters]
  --val-drummers none  -> train on every dev drummer for exactly --stop-epoch epochs.

Only research/ideas/5/data/dev/events.jsonl is read. Validation, when used, is
drummer-grouped (whole drummers held out). Early stopping keeps the epoch with
the lowest validation median absolute error (ms) of the q50 prediction.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqmodel as sm  # noqa: E402

LANE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = os.path.join(LANE, "data", "dev", "events.jsonl")


def metrics(q, y, point=None):
    """q (N,3) log-seconds quantiles, y (N,) log-seconds truth -> dict in ms.
    point (N,) log seconds; default q50."""
    pred = np.exp((q[:, 1] if point is None else point).astype(np.float64))
    true = np.exp(y.astype(np.float64))
    err = np.abs(pred - true) * 1000.0
    cover = float(np.mean((y >= q[:, 0]) & (y <= q[:, 2])))
    below10 = float(np.mean(y < q[:, 0]))
    above90 = float(np.mean(y > q[:, 2]))
    return {"n": int(len(y)), "medae_ms": float(np.median(err)),
            "p90_ms": float(np.percentile(err, 90)), "p95_ms": float(np.percentile(err, 95)),
            "mae_ms": float(np.mean(err)), "cover80": cover,
            "below_q10": below10, "above_q90": above90}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-drummers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="transformer")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--head", default="quantile", choices=["quantile", "hist"])
    ap.add_argument("--feat", default="v1", choices=["v1", "v2", "v3"])
    ap.add_argument("--oref", default="ref", choices=["ref", "c1"],
                    help="origin of the output bins/quantiles: window ref, or the periodic candidate c1 (v3)")
    ap.add_argument("--point", default="q50",
                    help="point prediction recorded in the recipe for predict.py: q50 or mode:<w ms>")
    ap.add_argument("--sigma-bins", type=float, default=1.0)
    ap.add_argument("--box-ms", default="0,10,20,30",
                    help="hist head: box half-widths (ms) of the decoded points")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=12, help="length of the LR schedule")
    ap.add_argument("--stop-epoch", type=int, default=0, help="stop after this epoch (0 = all)")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=1,
                    help="validate every N epochs (and always after the last epoch)")
    ap.add_argument("--save-epochs", action="store_true",
                    help="also save the weights after every epoch (weights_epochN.pt)")
    ap.add_argument("--select", default="best", choices=["best", "last"],
                    help="best: keep the epoch with the lowest validation error (model "
                         "selection); last: keep the final epoch, validation only reported "
                         "(cross-fitting, no selection on the held-out drummers)")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--subsample", type=float, default=1.0,
                    help="fraction of training targets used per epoch")
    ap.add_argument("--aug-tempo", type=float, default=0.0,
                    help="train-time tempo augmentation: add U(-a,a) to every log interval of a window")
    ap.add_argument("--aug-vel", type=float, default=0.0,
                    help="train-time velocity augmentation: scale velocities by exp(U(-a,a))")
    ap.add_argument("--bench", type=int, default=0, help="time this many batches and exit")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    rows = sm.read_jsonl(DEV)
    val_set = set() if args.val_drummers == "none" else set(args.val_drummers.split(","))
    unknown = val_set - {r["drummer"] for r in rows}
    if unknown:
        raise SystemExit(f"unknown drummers {unknown}")
    tr_rows = [r for r in rows if r["drummer"] not in val_set]
    va_rows = [r for r in rows if r["drummer"] in val_set]
    tr = sm.Corpus(tr_rows)
    va = sm.Corpus(va_rows) if va_rows else None

    cfg = {"arch": args.arch, "d_model": args.d_model, "n_layers": args.n_layers,
           "n_heads": args.n_heads, "d_ff": args.d_ff, "hidden": args.hidden,
           "dropout": args.dropout, "head": args.head, "feat": args.feat, "oref": args.oref}
    box_ms = tuple(float(v) for v in args.box_ms.split(",")) if args.head == "hist" else (0.0,)
    model = sm.build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n_tr = len(tr.targets)
    per_epoch = int(np.ceil(n_tr * args.subsample / args.batch))
    total_steps = per_epoch * args.epochs
    warm = max(1, per_epoch // 4)

    def lr_at(step):
        if step < warm:
            return args.lr * (step + 1) / warm
        p = min(1.0, (step - warm) / max(1, total_steps - warm))
        return args.lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * p)))

    def augment(inp, ref, y):
        y = np.array(y, dtype=np.float32)
        if args.aug_tempo > 0:
            sh = rng.uniform(-args.aug_tempo, args.aug_tempo, len(y)).astype(np.float32)
            inp[:, :, 0] += sh[:, None] * inp[:, :, 1]  # only where an interval exists
            ref = ref + sh
            y = y + sh
            if args.feat in ("v2", "v3"):  # elapsed seconds scale with the tempo
                inp[:, :, sm.COL_ELAPSED_S] *= np.exp(sh)[:, None]
        if args.aug_vel > 0:
            sc = np.exp(rng.uniform(-args.aug_vel, args.aug_vel, len(y))).astype(np.float32)
            inp[:, :, 2:4] *= sc[:, None, None]
        return inp, ref, y

    def loss_fn(model, inp, pad, ref, y, train=False):
        if train:
            inp, ref, y = augment(inp, ref, y)
        ref_t, y_t = torch.from_numpy(ref), torch.from_numpy(np.ascontiguousarray(y))
        o, oref = model(torch.from_numpy(inp), torch.from_numpy(pad), ref_t)
        if args.head == "hist":
            return sm.hist_loss(o, y_t, oref, args.sigma_bins)
        return sm.pinball(o, y_t)

    print(json.dumps({"train_targets": n_tr, "val_targets": len(va.targets) if va else 0,
                      "params": n_params, "cfg": cfg, "steps_per_epoch": per_epoch}), flush=True)

    if args.bench:
        model.train()
        t0 = time.time()
        for b in range(args.bench):
            idx = rng.choice(tr.targets, args.batch, replace=False)
            inp, pad, ref = tr.windows(idx, args.feat)
            loss = loss_fn(model, inp, pad, ref, tr.x[idx, 0])
            opt.zero_grad()
            loss.backward()
            opt.step()
        dt = (time.time() - t0) / args.bench
        print(json.dumps({"sec_per_batch": dt, "est_min_per_epoch": dt * per_epoch / 60}))
        return

    history, best, best_state, bad = [], None, None, 0
    step, t_start = 0, time.time()
    stop_epoch = args.stop_epoch or args.epochs
    for ep in range(1, stop_epoch + 1):
        model.train()
        order = rng.permutation(tr.targets)[: per_epoch * args.batch]
        tot, cnt = 0.0, 0
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            inp, pad, ref = tr.windows(idx, args.feat)
            loss = loss_fn(model, inp, pad, ref, tr.x[idx, 0], train=True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(idx)
            cnt += len(idx)
            step += 1
        rec = {"epoch": ep, "train_pinball": tot / cnt, "minutes": (time.time() - t_start) / 60}
        if va is not None and (ep % args.eval_every == 0 or ep == stop_epoch):
            qv, pv = sm.predict_targets(model, va, box_ms=box_ms, feat=args.feat)
            rec["val"] = metrics(qv, va.y)
            rec["val_pinball"] = float(sm.pinball(torch.from_numpy(qv), torch.from_numpy(va.y)))
            if args.head == "hist":
                rec["val_points"] = {str(w): metrics(qv, va.y, pv[b]) for b, w in enumerate(box_ms)}
            score = min([rec["val"] ["medae_ms"]] + [m["medae_ms"] for m in rec.get("val_points", {}).values()])
            rec["score"] = score
            if best is None or score < best["score"]:
                best, bad = rec, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                np.save(os.path.join(args.out, "val_quantiles.npy"), qv)
                np.save(os.path.join(args.out, "val_points.npy"), pv)
            else:
                bad += 1
        history.append(rec)
        if args.save_epochs:
            torch.save(model.state_dict(), os.path.join(args.out, f"weights_epoch{ep}.pt"))
        print(json.dumps(rec), flush=True)
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        if va is not None and args.select == "best" and bad >= args.patience:
            break
        if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
            print("time limit reached", flush=True)
            break

    if va is None or args.select == "last":
        best_state = model.state_dict()
        best = history[-1]
        if va is not None:
            np.save(os.path.join(args.out, "val_quantiles.npy"), qv)
            np.save(os.path.join(args.out, "val_points.npy"), pv)
    torch.save(best_state, os.path.join(args.out, "weights.pt"))
    recipe = {
        "cfg": cfg, "params": n_params, "seed": args.seed, "lr": args.lr, "wd": args.wd,
        "batch": args.batch, "schedule_epochs": args.epochs, "stop_epoch": stop_epoch,
        "subsample": args.subsample, "warmup_steps": warm, "lr_schedule": "linear warmup, cosine to 2%",
        "loss": ("soft cross-entropy over %d bins of log(next interval s) - ref, sigma %.2f bins"
                 % (sm.HIST_NB, args.sigma_bins)) if args.head == "hist"
                else "mean pinball over q10/q50/q90 of log(next interval s)",
        "box_ms": list(box_ms), "aug_tempo": args.aug_tempo, "aug_vel": args.aug_vel, "optimizer": "AdamW",
        "grad_clip": 1.0, "threads": args.threads, "torch": torch.__version__,
        "window": sm.WINDOW, "first_target": sm.FIRST_TARGET, "ref_last": sm.REF_LAST,
        "train_drummers": sorted({r["drummer"] for r in tr_rows}),
        "val_drummers": sorted(val_set), "train_targets": n_tr,
        "data": {"path": os.path.relpath(DEV, LANE), "sha256": sm.file_sha256(DEV)},
        "best_epoch": best["epoch"], "best": best, "select": args.select, "point": args.point,
        "command": " ".join(sys.argv),
    }
    with open(os.path.join(args.out, "recipe.json"), "w") as f:
        json.dump(recipe, f, indent=1)
    print(json.dumps({"done": True, "best_epoch": best["epoch"]}), flush=True)


if __name__ == "__main__":
    main()
