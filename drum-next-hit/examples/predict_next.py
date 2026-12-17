import json, sys  # run from this folder: python3 -B examples/predict_next.py
sys.path.insert(0, ".")
from nexthit import NextHit
model = NextHit("out/model")  # the frozen 94,016-parameter model; CPU is enough
groove = json.load(open("examples/synthetic_groove.json"))  # made-up 4-bar rock beat
hits = groove["events"]  # what has been played so far (times in seconds)
last, real = hits[-1], groove["next_hit"]  # the last hit played, and the hit that really came next
p = model.predict_next(hits)  # reads only these hits: no tempo, no metadata
print(f"last hit {last['t']:.3f} s -> next hit predicted at {p['time']:.3f} s "
      f"(80% range {p['q10']:.3f} to {p['q90']:.3f} s); it really came at {real['t']:.3f} s")
