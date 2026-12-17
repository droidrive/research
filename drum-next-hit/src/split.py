"""Drummer-level dev/test split of the Groove MIDI events, and the seal.

Spec: research/ideas/PUSH2-2026-12-17.md, section A (fixed before any split).

Rule
  * Unit = drummer (info.csv `drummer`). All performances of a drummer go to
    the same side, so test drummers are unseen in dev.
  * Drummers are ordered by sha256(f"{drummer}|{SALT}") hex digest, ascending.
  * Walking that order, each drummer goes to the side that holds fewer events
    so far (tie -> dev, the same tie rule as research/ideas/2/src/split.py).
    "Events" = all events of the drummer (events.py), counted before the split.
  * As soon as test holds >= 30% of all events (checked after every
    assignment, exact integer test 10 * test >= 3 * total), every remaining
    drummer goes to dev.

Outputs
  * dev rows   -> research/ideas/5/data/dev/events.jsonl (+ SPLIT_SUMMARY.json, counts only)
  * test rows  -> <vault>/sealed/events_test.jsonl   (sealed; model builders never open it)
  * <vault>/split.json : the rule, the drummer order and sides, performance id -> side
  * <vault>/SEAL.json  : sha256 of sources, code and outputs, counts per side, salt

Only `events` in a row may be a model input; every other field is metadata.
Run: research/ideas/.venv/bin/python -B -I research/ideas/5/src/split.py
"""

import argparse
import datetime
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own src/ only
import events as ev  # noqa: E402

SALT = "push2-2026-12-17"
FIRST_UNPREDICTED = 8  # spec A: the first 8 events of each performance are not targets
LANE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
VAULT = os.path.abspath(os.environ.get("NEXTHIT_VAULT", "vault"))
RULE = ("unit=drummer; order=sha256(f'{drummer}|" + SALT + "') hex ascending; "
        "each drummer -> side with fewer events so far (tie -> dev); "
        "once test events >= 30% of all events, all remaining drummers -> dev")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def drummer_key(drummer):
    return hashlib.sha256(f"{drummer}|{SALT}".encode("utf-8")).hexdigest()


def assign_drummers(drummer_events):
    total = sum(drummer_events.values())
    n = {"dev": 0, "test": 0}
    order, filled = [], False
    for d in sorted(drummer_events, key=drummer_key):
        if filled:
            side = "dev"
        else:
            side = "dev" if n["dev"] <= n["test"] else "test"
        n[side] += drummer_events[d]
        order.append({"drummer": d, "sha256": drummer_key(d), "events": drummer_events[d], "side": side})
        if not filled and 10 * n["test"] >= 3 * total:
            filled = True
    return order


def counts(rows):
    return {
        "drummers": len({r["drummer"] for r in rows}),
        "sessions": len({r["session"] for r in rows}),
        "performances": len(rows),
        "performances_beat": sum(r["beat_type"] == "beat" for r in rows),
        "performances_fill": sum(r["beat_type"] == "fill" for r in rows),
        "performances_with_targets": sum(r["n_events"] > FIRST_UNPREDICTED for r in rows),
        "onsets": sum(r["n_onsets"] for r in rows),
        "events": sum(r["n_events"] for r in rows),
        "targets": sum(max(0, r["n_events"] - FIRST_UNPREDICTED) for r in rows),
        "hours": round(sum(r["meta"] ["duration_s"] for r in rows) / 3600, 4),
    }


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(VAULT, "raw", "groove"))
    ap.add_argument("--overwrite", action="store_true", help="allow rewriting an existing split.json")
    args = ap.parse_args()

    split_path = os.path.join(VAULT, "split.json")
    if os.path.exists(split_path) and not args.overwrite:
        sys.exit(f"{split_path} exists; refusing to re-split without --overwrite")

    rows = ev.build_all(args.raw)
    drummer_events = {}
    for r in rows:
        drummer_events[r["drummer"]] = drummer_events.get(r["drummer"], 0) + r["n_events"]
    order = assign_drummers(drummer_events)
    side_of = {o["drummer"]: o["side"] for o in order}
    dev = [r for r in rows if side_of[r["drummer"]] == "dev"]
    test = [r for r in rows if side_of[r["drummer"]] == "test"]

    dev_dir = os.path.join(LANE, "data", "dev")
    os.makedirs(dev_dir, exist_ok=True)
    os.makedirs(os.path.join(VAULT, "sealed"), exist_ok=True)
    dev_path = os.path.join(dev_dir, "events.jsonl")
    test_path = os.path.join(VAULT, "sealed", "events_test.jsonl")
    write_jsonl(dev_path, dev)
    write_jsonl(test_path, test)

    now = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")
    total = sum(drummer_events.values())
    c_dev, c_test = counts(dev), counts(test)
    split = {
        "created": now, "spec": "research/ideas/PUSH2-2026-12-17.md section A",
        "salt": SALT, "rule": RULE, "total_events": total,
        "test_event_share": round(c_test["events"] / total, 4),
        "order": order,
        "performances": {r["id"]: side_of[r["drummer"]] for r in rows},
    }
    with open(split_path, "w") as f:
        json.dump(split, f, indent=1)
        f.write("\n")

    raw_dir = os.path.dirname(os.path.abspath(args.raw))
    zip_path = os.path.join(raw_dir, "groove-v1.0.0-midionly.zip")
    seal = {
        "created": now, "salt": SALT, "rule": RULE,
        "sources": {
            "zip": {"path": zip_path, "sha256": sha256_file(zip_path)},
            "info_csv": {"path": os.path.join(args.raw, "info.csv"),
                         "sha256": sha256_file(os.path.join(args.raw, "info.csv"))},
        },
        "code": {
            "events_py": {"path": os.path.abspath(ev.__file__), "sha256": sha256_file(os.path.abspath(ev.__file__))},
            "split_py": {"path": os.path.abspath(__file__), "sha256": sha256_file(os.path.abspath(__file__))},
        },
        "split_json": {"path": split_path, "sha256": sha256_file(split_path)},
        "dev": dict(c_dev, path=dev_path, sha256=sha256_file(dev_path)),
        "test": dict(c_test, path=test_path, sha256=sha256_file(test_path)),
    }
    with open(os.path.join(VAULT, "SEAL.json"), "w") as f:
        json.dump(seal, f, indent=2)
        f.write("\n")

    summary = {
        "created": now, "spec": "research/ideas/PUSH2-2026-12-17.md section A",
        "salt": SALT, "rule": RULE,
        "event_rule": "onsets (note_on vel>0, tempo-map times) within 20 ms of the event's first onset form one event; t = first onset",
        "first_unpredicted_events_per_performance": FIRST_UNPREDICTED,
        "model_input": "only `events` (t, vel_sum, vel_max, n, classes); every other field incl. meta.bpm is metadata, never input",
        "class_order": ev.CLASS_ORDER,
        "test_event_share": split["test_event_share"],
        "dev": c_dev, "test": c_test,
        "dev_file": {"path": dev_path, "sha256": seal["dev"] ["sha256"]},
        "seal": os.path.join(VAULT, "SEAL.json"),
    }
    with open(os.path.join(dev_dir, "SPLIT_SUMMARY.json"), "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    keys = ("drummers", "performances", "events", "targets", "hours")
    print(json.dumps({"total_events": total, "test_event_share": split["test_event_share"],
                      "dev": {k: c_dev[k] for k in keys}, "test": {k: c_test[k] for k in keys}}))


if __name__ == "__main__":
    main()
