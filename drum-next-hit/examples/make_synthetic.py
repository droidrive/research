"""Write examples/synthetic_groove.json: a short, made-up drum groove for the usage example.

Not from the Groove MIDI Dataset. Four bars of a plain rock beat at 100 bpm
(eighth-note closed hi-hat, kick on beats 1 and 3, snare on 2 and 4, and in
bars 2 and 4 an extra kick one sixteenth note before beat 3), with each hit
moved by a random human-like timing error (Gaussian, sd 7 ms, seed 5).
Hits on the same grid position form one event, as in src/events.py (all
onsets within 20 ms of the first one). The file holds the 34 events of the
four bars and, separately, the hit that really comes next (beat 1 of bar 5),
so the example can compare the prediction with it.

    python3 -B examples/make_synthetic.py      (from this folder)
"""

import json
import os
import random

BPM = 100.0
EIGHTH_S = 60.0 / BPM / 2.0  # 0.3 s at 100 bpm
JITTER_SD_S = 0.007
SEED = 5
CLASS_ORDER = ["kick", "snare", "tom_high", "tom_lowmid", "tom_floor",
               "hh_open", "hh_closed", "crash", "ride"]


def bar_pattern(bar):
    """-> list of (position in eighth notes, [(class, velocity range)])."""
    hits = []
    for pos in range(8):
        inst = [("hh_closed", (80, 92) if pos % 2 == 0 else (62, 74))]
        if pos == 0 and bar == 0:
            inst = [("crash", (108, 116))]
        if pos in (0, 4):
            inst.append(("kick", (98, 110)))
        if pos in (2, 6):
            inst.append(("snare", (104, 116)))
        hits.append((float(pos), inst))
    if bar in (1, 3):
        hits.append((3.5, [("kick", (84, 96))]))  # sixteenth-note pickup before beat 3
    return sorted(hits)


def make_events(n_bars, rng):
    events = []
    for bar in range(n_bars + 1):
        for pos, inst in bar_pattern(bar):
            if bar == n_bars and pos > 0:
                break  # only beat 1 of the extra bar: the hit that comes next
            t = (bar * 8 + pos) * EIGHTH_S + 0.05 + rng.gauss(0.0, JITTER_SD_S)
            vels = [(c, rng.randint(*vr)) for c, vr in inst]
            if bar == n_bars:
                vels = [("kick", rng.randint(98, 110)), ("crash", rng.randint(108, 116))]
            events.append({
                "t": round(t, 6),
                "vel_sum": sum(v for _, v in vels),
                "vel_max": max(v for _, v in vels),
                "n": len(vels),
                "classes": sorted({c for c, _ in vels}, key=CLASS_ORDER.index),
            })
    return events


def main():
    rng = random.Random(SEED)
    events = make_events(4, rng)
    times = [e["t"] for e in events]
    assert all(b - a > 0.020 for a, b in zip(times, times[1:])), "events must be > 20 ms apart"
    out = {
        "about": ("Synthetic, made by examples/make_synthetic.py (seed 5). Not from the "
                  "Groove MIDI Dataset. Four bars of a rock beat at 100 bpm with random timing "
                  "errors (sd 7 ms). 'events' = the hits so far; 'next_hit' = the hit that really "
                  "comes next. The model reads only 'events' (no tempo, no metadata)."),
        "events": events[:-1],
        "next_hit": events[-1],
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_groove.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    next_hit = out["next_hit"]
    print(json.dumps({"events": len(out["events"]), "next_hit_t": next_hit["t"], "out": path}))


if __name__ == "__main__":
    main()
