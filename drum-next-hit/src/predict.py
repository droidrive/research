"""Causal next-event predictions from the saved sequence model (#5, lane C).

Usage (system python3 with torch, CPU):
  python3 -B src/predict.py --model out/model --events <events.jsonl> --out <pred.jsonl>
      [--threads 2] [--point q50|mode]

Input: any events file with the schema of data/dev/events.jsonl (one
performance per line: "id" and "events" = [{t, vel_sum, vel_max, n, classes}]).
Only "events" is read for the model input; no metadata.

For every performance and every event index j >= 8, the model sees only the
events j-64 .. j-1 (fewer at the start) and predicts the time of event j.
Output rows follow the scorer's format (src/score.py):
  {"perf_id", "index", "pred_time", "q10", "q50", "q90"}   (seconds)
pred_time = t[j-1] + point interval; q10/q50/q90 = t[j-1] + interval quantiles.
The point interval is recipe["point"]: "q50" (the median quantile) or, for a
histogram head, "mode:<w>" (the interval with the most probability mass within
+-w ms). --point overrides it.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqmodel as sm  # noqa: E402


def load_model(model_dir):
    """-> (model or list of models, recipe). recipe["members"] (optional) lists
    weight files in model_dir trained with the same recipe but different seeds;
    their bin probabilities are averaged (ensemble). Default: weights.pt only."""
    with open(os.path.join(model_dir, "recipe.json")) as f:
        recipe = json.load(f)
    models = []
    for w in recipe.get("members", ["weights.pt"]):
        model = sm.build_model(recipe["cfg"])
        state = torch.load(os.path.join(model_dir, w), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        models.append(model)
    return (models[0] if len(models) == 1 else models), recipe


def predict_rows(model, recipe, rows, point=None):
    point = point or recipe.get("point", "q50")
    if point == "q50":
        box = (0.0,)
    elif point.startswith("mode:"):
        first = model[0] if isinstance(model, list) else model
        if first.head_kind != "hist":
            raise SystemExit("mode points need a histogram head")
        box = (float(point.split(":", 1)[1]),)
    else:
        raise SystemExit(f"unknown point {point}")
    corpus = sm.Corpus(rows)
    q, pts = sm.predict_targets(model, corpus, box_ms=box, feat=recipe["cfg"].get("feat", "v1"))
    iv_point = pts[0] if point != "q50" else q[:, 1]
    out = []
    for k, g in enumerate(corpus.targets):
        p = int(corpus.perf[g])
        j = int(g - corpus.start[g])
        t_prev = float(corpus.t[g - 1])
        out.append({
            "perf_id": corpus.ids[p], "index": j,
            "pred_time": t_prev + float(np.exp(np.float64(iv_point[k]))),
            "q10": t_prev + float(np.exp(np.float64(q[k, 0]))),
            "q50": t_prev + float(np.exp(np.float64(q[k, 1]))),
            "q90": t_prev + float(np.exp(np.float64(q[k, 2]))),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--point", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--drummers", default=None,
                    help="optional comma list: only these drummers' performances (dev cross-fitting)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, recipe = load_model(args.model)
    rows = sm.read_jsonl(args.events)
    if args.drummers:
        keep = set(args.drummers.split(","))
        rows = [r for r in rows if r.get("drummer") in keep]
    out = predict_rows(model, recipe, rows, args.point)
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"targets": len(out), "point": args.point or recipe.get("point", "q50"),
                      "out": args.out}))


if __name__ == "__main__":
    main()
