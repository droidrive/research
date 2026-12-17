"""Groove MIDI Dataset v1.0.0 -> per-performance event sequences.

Spec: research/ideas/PUSH2-2026-12-17.md, section A (fixed).

Onsets
  Every note_on with velocity > 0 is an onset (note_on with velocity 0 is a
  note-off by MIDI convention and is skipped). Onset times are computed from
  absolute ticks with the file's own tempo map (every set_tempo is honoured;
  the default tempo before the first set_tempo is 500000 us per beat). Times
  are kept exactly in integer units of (us * ticks_per_beat) and converted to
  seconds only for output, so the 20 ms rule below has no float edge cases.

Events (spec A)
  Onsets are merged into one event when they fall within 20 ms of the event's
  FIRST onset (anchored window, inclusive: t - t_first <= 20 ms). The next
  onset beyond the window starts a new event. Event time = the first onset.
  So two consecutive events are always more than 20 ms apart.
  Per event:  t        seconds from the start of the MIDI file (6 decimals)
              vel_sum  sum of the merged onsets' velocities
              vel_max  max of the merged onsets' velocities
              n        number of merged onsets
              classes  sorted list of GMD drum classes (CLASS_ORDER order)

Drum classes: the 9-class "Paper Mapping" of the GMD homepage
(the Groove MIDI Dataset page, Gillick et al. 2019):
  kick       Bass (36)            <- 36
  snare      Snare (38)           <- 38, 40, 37
  tom_high   High Tom (50)        <- 48, 50
  tom_lowmid Low-Mid Tom (47)     <- 45, 47
  tom_floor  High Floor Tom (43)  <- 43, 58
  hh_open    Open Hi-Hat (46)     <- 46, 26
  hh_closed  Closed Hi-Hat (42)   <- 42, 22, 44
  crash      Crash Cymbal (49)    <- 49, 55, 57, 52
  ride       Ride Cymbal (51)     <- 51, 59, 53
Any other pitch raises an error (none occur in v1.0.0).

Metadata from info.csv (drummer, session, style, beat_type, bpm, ...) is kept
only as metadata. It is never a model input: bpm is the metronome setting,
and spec A allows only past and present observations (the events).

The MIDI files are untrusted downloaded data; they are only parsed as data.
"""

import bisect
import csv
import os

import mido

EVENT_WINDOW_US = 20_000  # 20 ms, spec A
DEFAULT_TEMPO_US = 500_000  # MIDI default (120 bpm) before the first set_tempo

CLASS_ORDER = ["kick", "snare", "tom_high", "tom_lowmid", "tom_floor",
               "hh_open", "hh_closed", "crash", "ride"]
GMD_PITCH_TO_CLASS = {
    36: "kick",
    38: "snare", 40: "snare", 37: "snare",
    48: "tom_high", 50: "tom_high",
    45: "tom_lowmid", 47: "tom_lowmid",
    43: "tom_floor", 58: "tom_floor",
    46: "hh_open", 26: "hh_open",
    42: "hh_closed", 22: "hh_closed", 44: "hh_closed",
    49: "crash", 55: "crash", 57: "crash", 52: "crash",
    51: "ride", 59: "ride", 53: "ride",
}
_CLASS_RANK = {c: i for i, c in enumerate(CLASS_ORDER)}


def read_onsets(path):
    """Return (ticks_per_beat, [(u, pitch, velocity), ...]) sorted by time.

    u = time in units of (microseconds * ticks_per_beat), exact integers.
    seconds = u / (ticks_per_beat * 1e6).
    """
    mid = mido.MidiFile(path)
    if mid.type == 2:
        raise ValueError(f"type-2 MIDI not supported: {path}")
    tpq = mid.ticks_per_beat
    if not isinstance(tpq, int) or tpq <= 0:
        raise ValueError(f"unsupported time division {tpq!r}: {path}")
    tempos = []  # (tick, seq, tempo)
    notes = []  # (tick, pitch, velocity)
    seq = 0
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, seq, msg.tempo))
                seq += 1
            elif msg.type == "note_on" and msg.velocity > 0:
                notes.append((tick, msg.note, msg.velocity))
    # Tempo map: segments (start_tick, start_u, tempo). Later set_tempo at the
    # same tick overrides earlier ones; u is continuous across segments.
    tempos.sort()
    seg_ticks, seg_u, seg_tempo = [0], [0], [DEFAULT_TEMPO_US]
    for tick, _, tempo in tempos:
        if tick == seg_ticks[-1]:
            seg_tempo[-1] = tempo
            continue
        seg_u.append(seg_u[-1] + (tick - seg_ticks[-1]) * seg_tempo[-1])
        seg_ticks.append(tick)
        seg_tempo.append(tempo)
    onsets = []
    for tick, pitch, vel in notes:
        i = bisect.bisect_right(seg_ticks, tick) - 1
        u = seg_u[i] + (tick - seg_ticks[i]) * seg_tempo[i]
        onsets.append((u, pitch, vel))
    onsets.sort()
    return tpq, onsets


def onsets_to_events(tpq, onsets):
    """Merge onsets into events with the anchored 20 ms window (spec A)."""
    window_u = EVENT_WINDOW_US * tpq
    scale = tpq * 1_000_000
    events = []
    start = None
    vel_sum = vel_max = n = 0
    classes = set()

    def flush():
        events.append({
            "t": round(start / scale, 6),
            "vel_sum": vel_sum,
            "vel_max": vel_max,
            "n": n,
            "classes": sorted(classes, key=_CLASS_RANK.__getitem__),
        })

    for u, pitch, vel in onsets:
        cls = GMD_PITCH_TO_CLASS.get(pitch)
        if cls is None:
            raise ValueError(f"pitch {pitch} not in the GMD 9-class mapping")
        if start is None or u - start > window_u:
            if start is not None:
                flush()
            start, vel_sum, vel_max, n, classes = u, 0, 0, 0, set()
        vel_sum += vel
        vel_max = max(vel_max, vel)
        n += 1
        classes.add(cls)
    if start is not None:
        flush()
    return events


def read_info(root):
    with open(os.path.join(root, "info.csv"), newline="") as f:
        return list(csv.DictReader(f))


def build_performance(root, info_row):
    """One output row per performance. Only `events` may be a model input."""
    tpq, onsets = read_onsets(os.path.join(root, info_row["midi_filename"]))
    events = onsets_to_events(tpq, onsets)
    return {
        "id": info_row["id"],
        "drummer": info_row["drummer"],
        "session": info_row["session"],
        "style": info_row["style"],
        "beat_type": info_row["beat_type"],
        "meta": {  # metadata only, never a model input (spec A)
            "bpm": int(info_row["bpm"]),
            "time_signature": info_row["time_signature"],
            "duration_s": float(info_row["duration"]),
            "midi_filename": info_row["midi_filename"],
            "gmd_split": info_row["split"],
        },
        "n_onsets": len(onsets),
        "n_events": len(events),
        "events": events,
    }


def build_all(root):
    return [build_performance(root, r) for r in read_info(root)]


if __name__ == "__main__":
    import sys

    rows = build_all(sys.argv[1])
    print({"performances": len(rows),
           "onsets": sum(r["n_onsets"] for r in rows),
           "events": sum(r["n_events"] for r in rows)})
