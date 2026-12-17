"""Predict the time of the next drum hit from the hits so far.

A thin wrapper around the frozen model (src/seqmodel.py, src/predict.py,
out/model/). It answers one question at a time: given the hits played so far,
when will the next one come?

    from nexthit import NextHit
    model = NextHit("out/model")
    p = model.predict_next(events)   # events = the hits so far, oldest first
    p["time"], p["q10"], p["q50"], p["q90"]   # seconds, same clock as events

`events` uses the schema of the event files made by src/split.py: one dict per event
{"t": seconds, "vel_sum": int, "vel_max": int, "n": int, "classes": [...]},
where an event is all the drum onsets within 20 ms of the first one and
"classes" are names from seqmodel.CLASS_ORDER (kick, snare, hh_closed, ...).
At least 8 events are needed (the first 8 of a performance are never
predicted, spec A). Only the last 64 events are read.

How it works: the model predicts event j from events j-64 .. j-1 only. To ask
for the event after the last one, we append a placeholder event and predict
it; the placeholder's own values are never read (checked in test_nexthit.py).

The weights are read from out/model/weights.json (tensor name -> shape and
float32 values). src/predict.py, the code that made the test predictions,
reads a PyTorch file instead; write it once with

    python3 -B nexthit.py --write-pt out/model/weights.pt

Needs torch (CPU is enough). The results were made with torch 2.4.1+cpu.
"""

import argparse
import collections
import json
import math
import os
import sys

import numpy as np
import torch

_SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, os.path.abspath(_SRC_DIR))
import predict as _predict  # noqa: E402  (src/predict.py)
import seqmodel as _sm  # noqa: E402  (src/seqmodel.py)

PLACEHOLDER_GAP_S = 60.0  # placeholder time = last hit + 60 s; never read


def load_state(path):
    """weights.json -> state dict of float32 tensors (the same bits as the trained weights)."""
    with open(path) as f:
        doc = json.load(f)
    return collections.OrderedDict(
        (name, torch.tensor(np.asarray(v["data"], dtype=np.float32).reshape(v["shape"])))
        for name, v in doc["tensors"].items())


def load_model(model_dir):
    """-> (model, recipe) from model_dir/recipe.json and model_dir/weights.json."""
    with open(os.path.join(model_dir, "recipe.json")) as f:
        recipe = json.load(f)
    model = _sm.build_model(recipe["cfg"])
    model.load_state_dict(load_state(os.path.join(model_dir, "weights.json")))
    model.eval()
    return model, recipe


class NextHit:
    def __init__(self, model_dir, point=None):
        self.model, self.recipe = load_model(model_dir)
        self.point = point or self.recipe.get("point", "q50")
        self.feat = self.recipe["cfg"].get("feat", "v1")
        if self.point == "q50":
            self.box = (0.0,)
        elif self.point.startswith("mode:"):
            self.box = (float(self.point.split(":", 1)[1]),)
        else:
            raise ValueError(f"unknown point {self.point}")

    def predict_next(self, events):
        """-> {"time", "q10", "q50", "q90"} in seconds for the hit after events[-1]."""
        if len(events) < _sm.FIRST_TARGET:
            raise ValueError(f"need at least {_sm.FIRST_TARGET} events, got {len(events)}")
        last = events[-1]
        placeholder = {"t": last["t"] + PLACEHOLDER_GAP_S, "vel_sum": 0, "vel_max": 0,
                       "n": 1, "classes": []}
        corpus = _sm.Corpus([{"id": "live", "events": list(events) + [placeholder]}])
        tgt = corpus.targets[-1:]  # the placeholder's index
        q, pts = _sm.predict_targets(self.model, corpus, tgt=tgt, box_ms=self.box, feat=self.feat)
        t_prev = float(last["t"])
        first_box = pts[0]  # point intervals for the one box width in self.box
        iv_point = q[0, 1] if self.point == "q50" else first_box[0]

        def at(log_iv):
            return t_prev + math.exp(float(np.float64(log_iv)))

        return {"time": at(iv_point), "q10": at(q[0, 0]), "q50": at(q[0, 1]), "q90": at(q[0, 2]),
                "point": self.point}


def main():
    ap = argparse.ArgumentParser(description="Write out/model/weights.json as a PyTorch file for src/predict.py.")
    ap.add_argument("--write-pt", required=True, help="where to write, normally out/model/weights.pt")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "model"))
    args = ap.parse_args()
    torch.save(load_state(os.path.join(args.model, "weights.json")), args.write_pt)
    print(json.dumps({"written": args.write_pt}))


if __name__ == "__main__":
    main()
