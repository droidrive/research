#!/usr/bin/env python3
"""Lane B (#2 Lean Pilot), B1: the Progress.lean gate as a replay controller,
evaluated on the dev split, and the pre-declared choice of its operating point.

Spec: research/ideas/PUSH-2026-12-17.md 4.3, 11.2, 12.2 (12 overrides).

Controller (sees only the history up to the current step; never `target`,
never a later step):

  * Steps and checks come from parse.py (B0) unchanged: a check is a test run
    or a script run, with a scope = runner kind + normalized target.
  * At each check the adapter forms the failure obligations of that check:
      - a complete test result (pytest / unittest, parse.Outcome fully
        observed): the raw failing test ids (the M1 ids), as "F|id" / "E|id";
      - a complete script run (metric.script_output_fully_observed): the raw
        final exception line (the M2 line), as "X|<line>"; empty if the run
        ended without a traceback.
        Detection variant "norm" replaces the raw line with parse's
        normalized signature (type + message without numbers, addresses,
        temp paths). DETECTION ONLY: the metric (metric.py) stays raw.
    An incomplete output (time-out, pipe, redirection, no final result line)
    is not a result: the adapter makes no gate call for it (it never feeds
    fresh=false to the gate).
  * The first complete result of a scope is its baseline (no gate call).
    Every later complete result of the scope is one gate call with
      before = the scope's previous complete result, after = this result,
      fresh = true, finalOK = (after is empty: the complete re-run came back
      clean), left = remaining fuel (unbounded here: the step cap is a
      separate comparator), stalls = remaining stall credits of the pool.
  * gate() below is Progress.lean's `gate` line by line:
      continueWork  only if after is a strict subset of before (the failure
                    set strictly shrank and nothing new appeared);
      changePlan    otherwise, if a stall credit is left (one credit used;
                    in a replay this is a notification, the agent's later
                    steps are unchanged);
      review        when the credits are used up = stop, hand back to a
                    human (the stop step of the replay);
      done          only for an empty after with finalOK. In the replay
                    `done` clears the scope's obligations; it does not end
                    the run (the agent's own submit does).
    Credits are never restored (Progress.lean: no reset on an intervening
    success).

Configurations (16 candidates):
  k      stall credits, 0..7
  pool   "job":   one credit pool per trajectory (Progress.lean: the
                  controller owns one budget); script checks and test checks,
                  of the same target or not, share it.
         "scope": one pool per check scope (runner kind + target); a script
                  check and a test check of the same target do not share.
  detect "raw" for every candidate. The "norm" twin of each candidate is
         replayed too, as an equivalence check only: a script result holds a
         single obligation, so it can never be a strict subset of the previous
         one unless it is empty, and normalizing the line cannot change any
         gate action (checked per trajectory, see GATE.json "equivalence").
  History (dev only): the first declared set was k 0..3 x job/scope x
  raw/norm (16). None of it met the false-stop allowance (spec 12.2), so the
  credit range was widened to 0..7 (spec 4.3: the credit size is chosen on
  dev) and the duplicate "norm" half was turned into the equivalence check.

Family "ident" (identical-only credits; commander decision 2026-12-17 13:15,
12 more candidates: k 1..6 x job/scope, raw only). The same gate in the
issue's style, with one change: only an IDENTICAL failure set uses a credit.
  continueWork  after is a strict subset of before (as above);
  changePlan    after equals before as a set (raw obligations equal to the
                previous complete result of the scope), a credit is left;
  review        identical and no credit left = stop, hand back to a human;
  explore       the failure set CHANGED and is not a strict shrink: continue
                without using a credit (a new failure is exploration, not a
                stall; dev: a changed exception line is more frequent in
                resolved runs, 63.2%, than in unresolved runs, 55.8%);
  done          as above (fresh, empty after, finalOK).
Family "gate" is the issue's gate as written (`gate` below, unchanged).

Operating point (spec 12.2): among ALL candidates (16 "gate" + 12 "ident"),
those whose false stops on dev are <= the false stops of StuckDetector (a) +
floor(n_resolved / 200); the largest E(M1+M2); ties: fewer false stops, fewer
changePlan notifications on resolved trajectories, smaller k, the issue's gate
before ident, job before scope. OPERATING_POINT.json: "primary" = that choice,
"secondary" = gate_k6_job_raw (the issue's gate as written; the choice of the
same rule among the 16 "gate" candidates).

Usage (from research/ideas/2):
  OMP_NUM_THREADS=2 nice -n 19 ../.venv/bin/python -I src/gate.py \
      --dev data/dev/trajs.parquet --out-json out/GATE.json --out-md out/GATE.md \
      --op out/OPERATING_POINT.json --work work/gate_dev_traj.jsonl.gz
  ../.venv/bin/python -I src/gate.py --selftest
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from typing import Iterable, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:          # python -I does not add the script dir
    sys.path.insert(0, _HERE)

import metric  # noqa: E402
import parse  # noqa: E402

GATE_VERSION = "gate-b1-2026-12-17"
FUEL = 10 ** 9                      # `left`: unbounded in these configurations

DONE, REVIEW, CHANGE, CONT = "done", "review", "changePlan", "continueWork"
EXPLORE = "explore"     # family "ident" only: a changed failure set, continue without using a credit
GATE_IDENT_VERSION = "ident-b1-2026-12-17"


# --------------------------------------------------------------------------
# Progress.lean `gate`, line by line (lists of distinct ids == sets)
# --------------------------------------------------------------------------

def gate(left: int, stalls: int, before, after, fresh: bool, final_ok: bool) -> str:
    if not fresh:
        return REVIEW
    if len(after) == 0:
        return DONE if final_ok else REVIEW
    if left == 0:
        return REVIEW
    if all(i in before for i in after) and any(i not in after for i in before):
        return CONT
    if stalls == 0:
        return REVIEW
    return CHANGE


def gate_ident(left: int, stalls: int, before, after, fresh: bool, final_ok: bool) -> str:
    """Identical-only credits (lean/Gate.lean `Ident.gate`, line by line): the issue's gate,
    except that only an identical failure set uses a credit; a changed set that is not a
    strict shrink is `explore` (continue, no credit)."""
    if not fresh:
        return REVIEW
    if len(after) == 0:
        return DONE if final_ok else REVIEW
    if left == 0:
        return REVIEW
    if all(i in before for i in after) and any(i not in after for i in before):
        return CONT
    if all(i in before for i in after) and all(i in after for i in before):
        return REVIEW if stalls == 0 else CHANGE
    return EXPLORE


GATE_FN = {"gate": gate, "ident": gate_ident}


# --------------------------------------------------------------------------
# Configurations
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Config:
    k: int
    pool: str      # "job" | "scope"
    detect: str    # "raw" | "norm"
    family: str = "gate"   # "gate" (the issue's gate as written) | "ident" (identical-only credits)

    @property
    def name(self) -> str:
        return f"{self.family}_k{self.k}_{self.pool}_{self.detect}"

    def as_dict(self) -> dict:
        return {"name": self.name, "family": self.family, "k": self.k, "pool": self.pool, "detect": self.detect}


CONFIGS = [Config(k, pool, "raw") for pool in ("job", "scope") for k in range(8)]
# commander decision 13:15: the identical-only-credit family, raw obligations only
IDENT_CONFIGS = [Config(k, pool, "raw", "ident") for pool in ("job", "scope") for k in range(1, 7)]
CANDIDATES = CONFIGS + IDENT_CONFIGS
SECONDARY = "gate_k6_job_raw"      # the issue's gate as written, the earlier operating point
# detection-only variant: same configurations with the normalized exception line. Not candidates:
# a script result holds one obligation, so after can be a strict subset of before only when it is
# empty, and normalizing the line cannot change any gate action. Run as an equivalence check.
NORM_TWINS = [Config(c.k, c.pool, "norm") for c in CONFIGS]
FIRST_DECLARED = [Config(k, pool, det).name for det in ("raw", "norm") for pool in ("job", "scope") for k in range(4)]
CONFIG_BY_NAME = {c.name: c for c in CANDIDATES + NORM_TWINS}
STUCK = "stuck_a"     # comparator: OpenHands V0 StuckDetector, main form (a)
STUCK_DET = parse.ExactMatchDetector("command", "text")


# --------------------------------------------------------------------------
# Online adapter: step -> check result (only this step and the cwd so far)
# --------------------------------------------------------------------------

class CheckReader:
    """Reads one step at a time, in order. Keeps only the working directory
    seen in earlier observations (for the scope), exactly as parse.find_checks."""

    def __init__(self):
        self.cwd: Optional[str] = None
    def read(self, st: parse.Step) -> Optional[dict]:
        chk = None
        c = parse.detect_check(st.action, self.cwd)
        if c is not None:
            kind, scope = c
            o = parse.parse_outcome(st.obs)
            if o.fmt is not None and o.fully_observed:
                ids = frozenset(f"{k}|{tid}" for k, tid in o.fail_ids)
                chk = {"step": st.idx, "scope": scope, "kind": kind, "src": "test",
                       "fresh": True, "raw": ids, "norm": ids}
            elif kind == "script" and o.fmt is None and metric.script_output_fully_observed(st.action, st.obs):
                line = metric.final_exception_line(st.obs)
                if line is not None and not line.strip():
                    line = None
                sig = parse.script_signature(st.obs) if line is not None else None
                chk = {"step": st.idx, "scope": scope, "kind": kind, "src": "script", "fresh": True,
                       "raw": frozenset() if line is None else frozenset({"X|" + line}),
                       "norm": frozenset() if sig is None else frozenset({"X|" + sig})}
            else:
                chk = {"step": st.idx, "scope": scope, "kind": kind, "src": None,
                       "fresh": False, "raw": None, "norm": None}
        if st.obs:
            m = None
            for m in parse._FOOTER_CWD.finditer(st.obs[-400:]):
                pass
            if m is not None:
                self.cwd = m.group(1).strip()
        return chk


# --------------------------------------------------------------------------
# Gate state for one configuration and one trajectory
# --------------------------------------------------------------------------

class GateState:
    def __init__(self, cfg: Config, record_calls: bool = False):
        self.cfg = cfg
        self.base: dict = {}          # scope -> obligations of its last complete result
        self.credits: dict = {}       # pool key -> stall credits left
        self.left = FUEL
        self.stop: Optional[int] = None
        self.counts = collections.Counter()
        self.calls: Optional[list] = [] if record_calls else None

    def on_check(self, chk: Optional[dict]) -> Optional[str]:
        if self.stop is not None or chk is None or not chk["fresh"]:
            return None
        obl = chk[self.cfg.detect]
        scope = chk["scope"]
        if scope not in self.base:
            self.base[scope] = obl
            self.counts["baseline"] += 1
            return None
        before = self.base[scope]
        pool = "*" if self.cfg.pool == "job" else scope
        stalls = self.credits.get(pool, self.cfg.k)
        final_ok = len(obl) == 0
        act = GATE_FN[self.cfg.family] (self.left, stalls, before, obl, True, final_ok)
        if self.calls is not None:
            self.calls.append({"step": chk["step"], "left": self.left, "stalls": stalls,
                               "before": before, "after": obl, "fresh": True,
                               "finalOK": final_ok, "action": act})
        self.counts[act] += 1
        if act in (CHANGE, REVIEW) and len(obl):
            # why the gate saw no progress: the same failure set again, or a new failure appeared
            self.counts["stall_identical" if obl == before else "stall_new_failure"] += 1
        self.left = max(self.left - 1, 0)
        if act == REVIEW:
            self.stop = chk["step"]
            return act
        if act == CHANGE:
            self.credits[pool] = stalls - 1
        self.base[scope] = obl
        return act


class GateController:
    """Fully online controller: feed steps in order; returns the gate action
    taken at that step (None when the step is not a complete check)."""

    def __init__(self, cfg: Config, record_calls: bool = False):
        self.reader = CheckReader()
        self.state = GateState(cfg, record_calls)

    def feed(self, st: parse.Step) -> Optional[str]:
        if self.state.stop is not None:
            raise RuntimeError("controller already stopped")
        return self.state.on_check(self.reader.read(st))

    @property
    def stop(self) -> Optional[int]:
        return self.state.stop


def run_online(cfg: Config, steps: list, record_calls: bool = False) -> GateState:
    g = GateController(cfg, record_calls)
    for st in steps:
        g.feed(st)
        if g.stop is not None:
            break
    return g.state


# --------------------------------------------------------------------------
# Per-trajectory analysis (target is not passed in; scoring happens later)
# --------------------------------------------------------------------------

def analyse_steps(steps: list, configs: list, record_calls: bool = False) -> dict:
    reader = CheckReader()
    states = [GateState(c, record_calls) for c in configs]
    tgt_kinds = collections.defaultdict(set)
    complete_scopes = set()
    for st in steps:                       # one pass, every state sees the same prefix
        chk = reader.read(st)
        if chk is None:
            continue
        kind, _, tgt = chk["scope"].partition("|")
        tgt_kinds[tgt].add("script" if kind == "script" else "test")
        if chk["fresh"]:
            complete_scopes.add(chk["scope"])
        for g in states:
            g.on_check(chk)
    chars = [len(s.thought) + len(s.action or "") + len(s.obs or "") for s in steps]
    suffix = [0] * (len(chars) + 1)
    for i in range(len(chars) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + chars[i]
    stuck_stop = STUCK_DET.first_stop(steps)[0]
    evs = metric.events(steps)             # the fixed metric, scoring only
    out = {
        "last_step": len(steps) - 1,
        "events": [[e["step_index"], e["kind"]] for e in evs],
        "suffix_chars": suffix,
        "stops": {STUCK: stuck_stop},
        "changeplan_before_stop": {STUCK: 0},
        "counts": {},
        "same_target_script_test": any(len(v) == 2 for v in tgt_kinds.values()),
        "n_scopes_complete": len(complete_scopes),
    }
    for c, g in zip(configs, states):
        out["stops"] [c.name] = g.stop
        out["changeplan_before_stop"] [c.name] = g.counts[CHANGE]
        out["counts"] [c.name] = dict(g.counts)
        if record_calls:
            out.setdefault("calls", {})[c.name] = g.calls
    return out


def analyse_row(row: dict, configs: list, record_calls: bool = False) -> dict:
    rec = analyse_steps(parse.to_steps(row["trajectory"]), configs, record_calls)
    rec["row_key"] = row["row_key"]
    rec["repo"] = row["repo"]
    return rec


# --------------------------------------------------------------------------
# Scoring (target used here only)
# --------------------------------------------------------------------------

KINDS = ("M1", "M2", "M1+M2")


def _match(kind: str, k: str) -> bool:
    return k == "M1+M2" or kind == k


def score(recs: list, targets: dict, names: list) -> dict:
    n = len(recs)
    n_res = sum(1 for r in recs if targets[r["row_key"]])
    den = {k: sum(1 for r in recs if not targets[r["row_key"]] for e in r["events"] if _match(e[1], k))
           for k in KINDS}
    rows = {}
    for name in names:
        E = {k: 0 for k in KINDS}
        stopped_unres = stopped_res = fs = 0
        steps_after = chars_after = 0
        notif_res_traj = notif_res_total = notif_unres_traj = notif_unres_total = 0
        explore_res = explore_unres = 0
        stall = {"res_identical": 0, "res_new_failure": 0, "unres_identical": 0, "unres_new_failure": 0,
                 "fs_identical": 0, "fs_new_failure": 0}
        for r in recs:
            res = targets[r["row_key"]]
            s = r["stops"] [name]
            cp = r["changeplan_before_stop"] [name]
            cn = r.get("counts", {}).get(name, {})
            side = "res" if res else "unres"
            stall[f"{side}_identical"] += cn.get("stall_identical", 0)
            stall[f"{side}_new_failure"] += cn.get("stall_new_failure", 0)
            if res and s is not None and s < r["last_step"]:
                stall["fs_identical"] += cn.get("stall_identical", 0)
                stall["fs_new_failure"] += cn.get("stall_new_failure", 0)
            if res:
                notif_res_total += cp
                notif_res_traj += cp > 0
                explore_res += cn.get(EXPLORE, 0)
            else:
                notif_unres_total += cp
                notif_unres_traj += cp > 0
                explore_unres += cn.get(EXPLORE, 0)
            if s is None:
                continue
            if res:
                stopped_res += 1
                fs += s < r["last_step"]
            else:
                stopped_unres += 1
                steps_after += r["last_step"] - s
                chars_after += r["suffix_chars"] [s + 1]
                for e in r["events"]:
                    if e[0] > s:
                        for k in KINDS:
                            if _match(e[1], k):
                                E[k] += 1
        row = {"name": name}
        for k in KINDS:
            row[f"E_{k}"] = E[k]
            row[f"E_{k}_share"] = round(E[k] / den[k], 6) if den[k] else None
        row.update({
            "stopped_unresolved": stopped_unres,
            "stopped_resolved": stopped_res,
            "false_stops": fs,
            "false_stop_rate": round(fs / n_res, 6) if n_res else None,
            "success_rate_drop_all_trajectories": round(fs / n, 6) if n else None,
            "steps_after_stop_unresolved": steps_after,
            "chars_after_stop_unresolved": chars_after,
            "tokens_est_after_stop_unresolved": chars_after // 4,
            "changeplan_resolved_trajectories": notif_res_traj,
            "changeplan_resolved_rate": round(notif_res_traj / n_res, 6) if n_res else None,
            "changeplan_resolved_total": notif_res_total,
            "changeplan_unresolved_trajectories": notif_unres_traj,
            "changeplan_unresolved_total": notif_unres_total,
            "stalls_before_stop": stall,
            "explore_resolved_total": explore_res,
            "explore_unresolved_total": explore_unres,
        })
        if name in CONFIG_BY_NAME:
            c = CONFIG_BY_NAME[name]
            row.update({"k": c.k, "pool": c.pool, "detect": c.detect, "family": c.family})
        rows[name] = row
    return {"n_trajectories": n, "n_resolved": n_res, "n_unresolved": n - n_res,
            "denominator_unresolved_events": den, "rows": rows}


STEP_CAP = "step_cap"   # comparator (3): stop at a fixed step index, the cap chosen on dev


def apply_step_cap(recs: list, cap: int) -> None:
    """Comparator (3) of spec 4.3: stop after step `cap` (0-based) when the run is longer."""
    for r in recs:
        r["stops"] [STEP_CAP] = cap if r["last_step"] > cap else None
        r["changeplan_before_stop"] [STEP_CAP] = 0


def choose_step_cap(recs: list, targets: dict, allowance: int) -> int:
    """Smallest cap whose dev false stops (resolved runs longer than the cap) are within the
    same allowance as the gate (StuckDetector (a) false stops + floor(n_resolved/200)).
    The smallest such cap stops the most, so it has the largest E."""
    lasts = sorted((r["last_step"] for r in recs if targets[r["row_key"]]), reverse=True)
    # false stops at cap c = number of resolved runs with last_step > c
    if len(lasts) <= allowance:
        return 0
    return lasts[allowance]          # the (allowance+1)-th longest resolved run: exactly `allowance` exceed it


def select_operating_point(table: dict, names: Optional[list] = None) -> dict:
    rows = table["rows"]
    names = names or [c.name for c in CANDIDATES]
    allowance = rows[STUCK] ["false_stops"] + table["n_resolved"] // 200
    det_order = {"raw": 0, "norm": 1}
    pool_order = {"job": 0, "scope": 1}
    fam_order = {"gate": 0, "ident": 1}
    cands = [rows[n] for n in names if rows[n] ["false_stops"] <= allowance]
    best = None
    if cands:
        best = max(cands, key=lambda r: (r["E_M1+M2"], -r["false_stops"], -r["changeplan_resolved_total"],
                                         -r["k"], -fam_order[r.get("family", "gate")],
                                         -det_order[r["detect"]], -pool_order[r["pool"]]))
    return {
        "rule": "spec 12.2: false stops <= StuckDetector (a) false stops + floor(n_resolved/200); "
                "maximize E(M1+M2); ties: fewer false stops, fewer changePlan notifications on resolved, "
                "smaller k, the issue's gate before ident, raw before norm, job before scope",
        "allowance_false_stops": allowance,
        "stuck_a_false_stops": rows[STUCK] ["false_stops"],
        "allowance_extra_floor_n_resolved_over_200": table["n_resolved"] // 200,
        "n_candidates": len(names),
        "candidates_within_allowance": [r["name"] for r in cands],
        "min_false_stops": min(rows[n] ["false_stops"] for n in names),
        "chosen": None if best is None else best["name"],
    }


# --------------------------------------------------------------------------
# Hashes (for OPERATING_POINT.json and the freeze)
# --------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Japanese report (every number copied from the JSON)
# --------------------------------------------------------------------------

def _f(x) -> str:
    return f"{x:,}" if isinstance(x, int) else str(x)


def _pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _pct2(x) -> str:
    return "—" if x is None else f"{100 * x:.2f}%"


POOL_JA = {"job": "作業記録で 1 つ", "scope": "検査の範囲ごと"}
DET_JA = {"raw": "生", "norm": "正規化"}
FAM_JA = {"gate": "issue の gate", "ident": "同一だけ枠"}


def render(d: dict) -> str:
    t = d["table"]
    rows = t["rows"]
    sel = d["selection"]
    sel_gate = d.get("selection_issue_gate_only") or {}
    first = d["first_declared_set"]
    den = t["denominator_unresolved_events"]
    st = rows[STUCK]
    chosen = sel["chosen"]
    second = d.get("secondary")
    cand = [c["name"] for c in d["configs"]]
    two_e = 2 * st["E_M1+M2"]

    def ratio(x):
        return f"{x / st['E_M1+M2']:.2f}" if st["E_M1+M2"] else "—"

    def share(a, b):
        return _pct(a / (a + b)) if (a + b) else "—"
    L = []
    L.append("# GATE — 無進展の繰り返しを止める制御の設定を、開発用で選ぶ(B1。13:15 に変種を追加)")
    L.append("")
    L.append("AI の修正エージェント(SWE-agent)が、直らないまま同じテストや再現スクリプトを何度も実行し続けるのを、途中で止める制御を作っている。")
    L.append("制御は issue #2 の Progress.lean の `gate` と同じ形の判断で、方針変更の枠(stall credit)を使い切ったら止めて人に戻す。")
    L.append("ここでは、枠の数などを振った設定を開発用の作業記録で頭から再生し、固定の指標 M1・M2(`src/metric.py`)で採点して、")
    L.append("仕様第 12 節 2 の選び方で動かす点を選んだ。試験用(封印)は読んでいない。")
    L.append("13:15 の司令塔の判断で、「前回と同一の失敗だけが枠を使う」変種(系統 `ident`)の 12 通りを足し、issue の gate のまま(系統 `gate`)の 16 通りと合わせた 28 通りから選び直した。")
    L.append("")
    L.append(f"- 入力: 開発用 {_f(t['n_trajectories'])} 件(解決 {_f(t['n_resolved'])} 件・未解決 {_f(t['n_unresolved'])} 件)。`{d['input'] ['dev_parquet']}`")
    L.append("- 台本: `src/gate.py`(制御・採点・選択・この文書)。表の数字はすべて `out/GATE.json` から台本が写したもの")
    L.append(f"- 版: 制御 `{d['gate_version']}`(issue の gate)・`{d.get('gate_ident_version')}`(変種)、指標 `{d['metric_version']}`、"
             "比較相手は `openhands/controller/stuck.py` @ 18365e0323d9 の (a)(B0・M2 と同じ)")
    L.append("- 制御は、その歩までの記録だけを見る(先の歩と `target` は見ない)。`target` は採点だけに使う")
    L.append("")
    L.append("## 結論")
    L.append("")
    if chosen:
        c = rows[chosen]
        L.append(f"1. **動かす点(主)は `{chosen}`(系統 = {FAM_JA[c['family']]}、方針変更の枠 k = {c['k']}、枠の持ち方 = {POOL_JA[c['pool']]}、例外の行 = {DET_JA[c['detect']]})。**")
        L.append(f"   止めた無進展の繰り返し E(M1+M2)は {_f(c['E_M1+M2'])} 回(分母 {_f(den['M1+M2'])} 回の {_pct(c['E_M1+M2_share'])})で、"
                 f"比較相手 (a) の {_f(st['E_M1+M2'])} 回の {ratio(c['E_M1+M2'])} 倍。"
                 f"誤停止は {_f(c['false_stops'])} 件で、許容 {_f(sel['allowance_false_stops'])} 件の内"
                 f"((a) の {_f(sel['stuck_a_false_stops'])} 件 + ⌊{_f(t['n_resolved'])}/200⌋ = {_f(sel['allowance_extra_floor_n_resolved_over_200'])} 件)。")
        if c["E_M1+M2"] >= two_e:
            L.append(f"   **(a) の 2 倍({_f(two_e)} 回)に届いた**(開発用。k = {c['k']} は開発用で選んだので、選んだ側の有利さが入っている)。")
        else:
            L.append(f"   (a) の 2 倍({_f(two_e)} 回)には届かない。")
    else:
        L.append(f"1. **許容内の設定が無かった。** どの設定も、誤停止が許容 {_f(sel['allowance_false_stops'])} 件を超えた(最少 {_f(sel['min_false_stops'])} 件)。")
    if second and second in rows:
        s2 = rows[second]
        L.append(f"2. **副は `{second}`(issue の gate のまま、k = {s2['k']}、{POOL_JA[s2['pool']]})。** これまでの動かす点で、同じ選び方を系統 `gate` の 16 通りだけに掛けると、これが選ばれる"
                 f"({'一致' if sel_gate.get('chosen') == second else '不一致: ' + str(sel_gate.get('chosen'))})。"
                 f"E(M1+M2) {_f(s2['E_M1+M2'])} 回((a) の {ratio(s2['E_M1+M2'])} 倍)、誤停止 {_f(s2['false_stops'])} 件。試験では主と副の両方を Lean の判断で 1 回だけ再生する。")
        sb = s2.get("stalls_before_stop") or {}
        if sb:
            L.append(f"3. **変種を足した理由(司令塔の判断 13:15)。** issue の gate は、失敗の集合が真に縮んだときだけ継続し、それ以外は枠を使う。"
                     "スクリプトの義務は最後の例外の行 1 つなので、例外の行が変わった再実行も枠を使う。"
                     f"副で、枠を使った(または止めた)回のうち前回と違う失敗が出た回の割合は、解決した作業記録で {share(sb['res_new_failure'], sb['res_identical'])}"
                     f"({_f(sb['res_new_failure'])} / {_f(sb['res_new_failure'] + sb['res_identical'])} 回)、"
                     f"未解決で {share(sb['unres_new_failure'], sb['unres_identical'])}({_f(sb['unres_new_failure'])} / {_f(sb['unres_new_failure'] + sb['unres_identical'])} 回)。"
                     "最後に解決する作業記録の方が、違う失敗に出会う割合が高い。そこで、違う失敗は停滞ではなく探索として扱い、枠を使わずに続ける(`explore` と記録する)。"
                     "前回と同一の失敗(生の義務が前回と全く同じ)だけが枠を使い、枠が尽きたら止めて人に戻す。完了の条件(新しい結果・失敗が空・最終の検査が通る)と、真に縮んだら継続は、issue の gate と同じ。")
    if chosen and rows[chosen].get("family") == "ident":
        c = rows[chosen]
        L.append(f"4. **主は、解決した作業記録への知らせが少ない。** 方針変更の知らせ(changePlan)が出た解決の作業記録は、主 {_f(c['changeplan_resolved_trajectories'])} 件({_pct(c['changeplan_resolved_rate'])})、"
                 + (f"副 {_f(rows[second] ['changeplan_resolved_trajectories'])} 件({_pct(rows[second] ['changeplan_resolved_rate'])})。" if second in rows else "")
                 + f"主が枠を使わずに続けた「探索」(`explore`)は、解決した作業記録で {_f(c['explore_resolved_total'])} 回、未解決で {_f(c['explore_unresolved_total'])} 回。"
                 "再生では、知らせも停止もエージェントの動きを変えないので、実運用での邪魔の度合いはこの数で見る。")
    if chosen:
        c = rows[chosen]
        L.append(f"5. **止める対象は (a) と違う。** (a) は未解決 {_f(st['stopped_unresolved'])} 件を止め、止めた後に残っていた歩は {_f(st['steps_after_stop_unresolved'])} 歩。"
                 f"主は未解決 {_f(c['stopped_unresolved'])} 件・{_f(c['steps_after_stop_unresolved'])} 歩。"
                 "(a) は弾かれた edit などの同じ操作の繰り返しを止め、gate は検査の失敗の繰り返しを止める。歩数で見ると (a) の方が多く省く(B0 の結論 3 と同じ)。")
        if STEP_CAP in rows:
            sc = rows[STEP_CAP]
            L.append(f"   比較相手 (3) 歩数の上限だけ(仕様第 4.3 節)は、同じ許容の内で最も早い上限を開発用で選んだ(歩 {sc['cap']} の後で止める)。"
                     f"E は {_f(sc['E_M1+M2'])} 回((a) の {ratio(sc['E_M1+M2'])} 倍)・誤停止 {_f(sc['false_stops'])} 件、止めた後の歩数は {_f(sc['steps_after_stop_unresolved'])} 歩。")
    L.append(f"6. **最初に宣言した組(issue の gate、枠 0〜3 × 枠の持ち方 2 × 例外の行 2 = 16 通り)では、許容内の設定が 1 つも無かった。**"
             f" 誤停止は最少でも {_f(first['min_false_stops'])} 件(許容 {_f(first['allowance_false_stops'])} 件)。"
             "仕様第 4.3 節(枠の大きさは開発用だけで決める)に従い、枠を 0〜7 に広げた。広げたのも変種を足したのも開発用の上だけで、試験用は見ていない。")
    eq = d["equivalence"]
    L.append(f"7. **issue の gate では、例外の行を正規化しても結果は変わらない。** 16 通りそれぞれの正規化版を再生し、作業記録ごとの停止の歩と知らせの数を比べた。"
             f"不一致 {_f(eq['norm_vs_raw_mismatches'])} 件({_f(eq['pairs'])} 組 × {_f(eq['trajectories'])} 件)。理由は「作り」の 4。"
             "変種では同一か違うかで判断が分かれるので、正規化は判断を変えうる。司令塔の指示どおり、変種は生の義務だけで動かした。")
    df = d["data_facts"]
    L.append(f"8. **枠の持ち方(作業記録で 1 つか、範囲ごとか)の差は小さい。** 2 つ以上の範囲で結果を読めた作業記録は {_f(df['trajectories_with_2plus_complete_scopes'])} 件、"
             f"同じ対象をスクリプトとテストの両方で検査した作業記録は {_f(df['same_target_script_and_test_trajectories'])} 件だけ。")
    L.append("")
    L.append(f"## 表 1 {len(cand)} 通りの設定と比較相手(開発用、全件)")
    L.append("")
    L.append(f"E は「未解決の作業記録で、最初に止めた歩より後に起きた事象の数」(止めるきっかけの検査は含めない)。分母は未解決の事象の全件(M1 {_f(den['M1'])}、M2 {_f(den['M2'])}、M1+M2 {_f(den['M1+M2'])})。")
    L.append(f"誤停止は「最後に解決した作業記録を、最後の歩より前で止めた件数」(人に戻すのも停止)。許容は {_f(sel['allowance_false_stops'])} 件。")
    L.append("「知らせ」は、方針変更(枠を 1 つ使った回)が止める前に 1 回以上出た、解決した作業記録の件数。歩数・文字数は、未解決で止めた後に残っていた分(トークンは文字数 ÷ 4 の見積もり)。")
    L.append("系統: 「issue の gate」= Progress.lean の gate のまま(違う失敗も枠を使う)。「同一だけ枠」= 前回と同一の失敗だけが枠を使い、違う失敗は枠を使わずに続ける変種。")
    L.append("")
    L.append("| 設定 | 系統 | k | 枠の持ち方 | E(M1) | E(M2) | E(M1+M2) | 分母に対する割合 | (a) に対する倍率 | 誤停止 | 許容内 | 止めた未解決 | 止めた後の歩数 | 止めた後の文字数 | トークンの見積もり | 知らせ(解決) | 知らせの率 |")
    L.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    extra = [STEP_CAP] if STEP_CAP in rows else []
    for name in [STUCK] + extra + cand:
        r = rows[name]
        if name == STUCK:
            label, fam, k, pool, within = "比較相手 (a) 完全一致の検出(StuckDetector)", "—", "—", "—", "(基準)"
        elif name == STEP_CAP:
            label, fam, k, pool = f"比較相手 (3) 歩数の上限だけ(歩 {r['cap']} の後で止める)", "—", "—", "—"
            within = "はい" if r["false_stops"] <= sel["allowance_false_stops"] else "いいえ"
        else:
            tag = "(主)" if name == chosen else ("(副)" if name == second else "")
            label = f"**`{name}`{tag}**" if tag else f"`{name}`"
            fam, k, pool = FAM_JA[r.get("family", "gate")], str(r["k"]), POOL_JA[r["pool"]]
            within = "はい" if r["false_stops"] <= sel["allowance_false_stops"] else "いいえ"
        L.append(f"| {label} | {fam} | {k} | {pool} | {_f(r['E_M1'])} | {_f(r['E_M2'])} | {_f(r['E_M1+M2'])} | {_pct(r['E_M1+M2_share'])} | {ratio(r['E_M1+M2'])} | "
                 f"{_f(r['false_stops'])} | {within} | {_f(r['stopped_unresolved'])} | {_f(r['steps_after_stop_unresolved'])} | "
                 f"{_f(r['chars_after_stop_unresolved'])} | {_f(r['tokens_est_after_stop_unresolved'])} | {_f(r['changeplan_resolved_trajectories'])} | {_pct(r['changeplan_resolved_rate'])} |")
    L.append("")
    if chosen:
        c = rows[chosen]
        L.append(f"- 誤停止率(解決 {_f(t['n_resolved'])} 件中): 主 {_pct2(c['false_stop_rate'])}、"
                 + (f"副 {_pct2(rows[second] ['false_stop_rate'])}、" if second in rows else "")
                 + f"(a) {_pct2(st['false_stop_rate'])}。全件での成功率の低下(誤停止 ÷ {_f(t['n_trajectories'])} 件): 主 {_pct2(c['success_rate_drop_all_trajectories'])}、(a) {_pct2(st['success_rate_drop_all_trajectories'])}。")
    L.append("- 最初に宣言した 16 通り(枠 0〜3)のうち、例外の行が「生」の 8 通りは上の表の系統 `gate` の k = 0〜3 の行。「正規化」の 8 通りは、それぞれ同じ k・枠の持ち方の「生」と全件で同じ結果(結論 7)。")
    L.append("")
    L.append("## 動かす点の選び方(仕様第 12 節 2。司令塔の判断 13:15 で、候補を 28 通りに)")
    L.append("")
    L.append(f"- 誤停止が「(a) の誤停止 {_f(sel['stuck_a_false_stops'])} 件 + ⌊解決件数/200⌋ = {_f(sel['allowance_extra_floor_n_resolved_over_200'])} 件」= {_f(sel['allowance_false_stops'])} 件以内の設定のうち、E(M1+M2)が最大のもの。")
    L.append("- 同点なら、誤停止が少ない → 解決した作業記録への知らせが少ない → k が小さい → issue の gate → 作業記録で 1 つ、の順(この表では同点は起きていない)。")
    L.append(f"- 許容内の設定({len(sel['candidates_within_allowance'])} 通り): {', '.join('`' + x + '`' for x in sel['candidates_within_allowance']) or 'なし'}")
    L.append(f"- 選んだ設定: 主 `{chosen}`、副 `{second}`。`out/OPERATING_POINT.json` に書いた(`primary` と `secondary`。設定の中身、開発用の数字、選んだ時点の台本の SHA-256)。")
    L.append("")
    L.append("## 作り(`src/gate.py`)")
    L.append("")
    L.append("1. 歩と検査の見分け方、検査の範囲は B0(`src/parse.py`)のまま。1 歩ずつ順に読み、その歩の操作と結果、それまでの作業ディレクトリだけを使う。")
    L.append("2. 検査ごとに失敗の義務を作る。テストの結果を最後まで読めたら、生の失敗テスト ID の集合(M1 と同じ ID)。スクリプトの出力を最後まで読めたら、最後の例外の行 1 つ(M2 と同じ行。例外が無ければ空)。")
    L.append("   最後まで読めない出力(時間切れ・パイプ・向け替え・結果行なし)は結果とみなさず、gate を呼ばない(Progress.lean の `fresh = false` は渡さない)。")
    L.append("3. 範囲ごとに、最初に読めた結果を基準にする(gate は呼ばない)。2 回目からは、直前の結果を before、今回を after として gate を呼ぶ。")
    L.append("   issue の gate: 失敗の集合が真に縮み、新しい失敗が無いときだけ継続。そうでなければ方針変更の枠を 1 つ使い、枠が尽きていたら人に戻す(停止)。")
    L.append("   変種(`gate_ident`、Lean の `Ident.gate`): 真に縮めば継続。前回と同一なら枠を 1 つ使い、尽きていたら人に戻す。違う失敗(真に縮んではいない)なら、枠を使わずに継続(`explore`)。")
    L.append("   どちらも、after が空(読めた再実行が通った)なら完了(finalOK は「読めた再実行が空」)で、その範囲の義務を空にする。再生では、完了で作業を打ち切らない(終わりはエージェント自身の submit)。")
    L.append("   枠は一度使ったら戻らない(Progress.lean の「途中の成功で戻さない」)。燃料 `left` はここでは無制限(歩数の上限は別の比較相手)。")
    L.append("4. スクリプトの義務は 1 つの行だけなので、after が before の真の部分集合になるのは空のときだけ。issue の gate では、例外が残る再実行は同じ行でも違う行でも継続にならない。")
    L.append("   このため、issue の gate では行を正規化しても(違う行を同じとみなしても)判断は変わらない。")
    L.append("5. 枠の持ち方: 「作業記録で 1 つ」は Progress.lean の予算と同じく、作業 1 件に 1 つの枠(スクリプトとテストの検査は、同じ対象でも違う対象でも枠を共有)。")
    L.append("   「検査の範囲ごと」は、範囲(実行の種類+対象)ごとに枠を持つ(同じ対象のスクリプトとテストでも共有しない)。")
    L.append("6. この表(28 通りの比較と選択)は、Python の写し(`gate` と `gate_ident`)で判断した。")
    L.append("   主と副の再生 `src/replay.py`(開発用・試験用)では、判断は `lean/Gate.lean` がする: 主は `Ident.step`(中の gate は `Ident.gate`)、副は `Pilot.step`(中の gate は Progress.lean のまま)が枠と停止を持ち、"
             "Python は呼び出しごとの入力を書いて、Lean の判断を当てはめて採点するだけ。同じ入力での Python の制御とも、作業記録ごと・呼び出しごとに比べる(`src/lean_gate.py`、`lean/README.md`)。")
    lcd = d.get("lean_check_dev") or {}
    for role, name in (("主", chosen), ("副", second)):
        lc = lcd.get(name) if isinstance(lcd, dict) else None
        if lc and lc.get("calls") is not None:
            L.append(f"   開発用の{role} `{name}`: Lean が判断した呼び出し {_f(lc['calls'])} 回で、Python の制御との不一致 {_f(lc['mismatches'])} 回・違った作業記録 {_f(lc['trajectories_differing'])} 件・読めない行 {_f(lc['errors'])} 回"
                     f"(Lean の判断の内訳: {', '.join(f'{k} {_f(v)}' for k, v in sorted(lc['lean_actions'].items()))})。出典 `{lcd.get('source')}`。")
    L.append("")
    L.append("## 再現")
    L.append("")
    L.append("```")
    L.append("cd research/ideas/2")
    L.append("export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2")
    L.append("nice -n 19 ../.venv/bin/python -B -I src/gate.py --dev data/dev/trajs.parquet \\")
    L.append("    --out-json out/GATE.json --out-md out/GATE.md --op out/OPERATING_POINT.json --work work/gate_dev_traj.jsonl.gz")
    L.append("../.venv/bin/python -B -I src/gate.py --selftest")
    L.append("# 主と副と比較相手を 1 回で再生(試験の経路を開発用で通す予行。金庫は触らない)")
    L.append("nice -n 19 ../.venv/bin/python -B -I src/replay.py --dry-run-dev")
    L.append("../.venv/bin/python -B -I src/gate.py --out-json out/GATE.json --out-md out/GATE.md --render-only")
    L.append("```")
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------
# Self-test (synthetic, no dataset)
# --------------------------------------------------------------------------

def selftest() -> None:
    # Progress.lean #eval lines
    assert gate(8, 1, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], True, False) == CHANGE
    assert gate(7, 0, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], True, False) == REVIEW
    assert gate(7, 0, [1, 2, 3, 4, 5], [2, 4], True, False) == CONT
    assert gate(7, 1, [1, 2, 3, 4, 5], [2, 6], True, False) == CHANGE
    assert gate(7, 1, [2, 4], [], False, True) == REVIEW
    assert gate(7, 1, [2, 4], [], True, True) == DONE
    # identical-only credits: the same six calls, plus the identical / changed / shrink cases
    assert gate_ident(8, 1, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], True, False) == CHANGE
    assert gate_ident(7, 0, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], True, False) == REVIEW
    assert gate_ident(7, 0, [1, 2, 3, 4, 5], [2, 4], True, False) == CONT
    assert gate_ident(7, 1, [1, 2, 3, 4, 5], [2, 6], True, False) == EXPLORE
    assert gate_ident(7, 0, [1, 2, 3, 4, 5], [2, 6], True, False) == EXPLORE      # no credit needed
    assert gate_ident(7, 1, [2, 4], [], False, True) == REVIEW
    assert gate_ident(7, 1, [2, 4], [], True, True) == DONE
    assert gate_ident(7, 1, [2], [2, 4], True, False) == EXPLORE                  # grew
    assert gate_ident(7, 1, [], [3], True, False) == EXPLORE                      # after a done
    tb = ("Traceback (most recent call last):\n  File \"reproduce.py\", line 3, in <module>\n"
          "    f()\nValueError: bad value {v}\n(Open file: n/a)\n(Current directory: /r)\nbash-$")
    ok = "all good\n(Open file: n/a)\n(Current directory: /r)\nbash-$"
    S = lambda i, a, o: parse.Step(i, "", a, o)  # noqa: E731
    steps = [
        S(0, "create reproduce.py", "[File: /r/reproduce.py]\nbash-$"),
        S(1, "python reproduce.py", tb.format(v=1)),          # baseline
        S(2, "edit 1:1\nx\nend_of_edit", "ok\nbash-$"),
        S(3, "python reproduce.py", tb.format(v=2)),          # new line: stall 1
        S(4, "python reproduce.py | head", tb.format(v=2)),   # incomplete: no call
        S(5, "python reproduce.py", tb.format(v=2)),          # identical: stall 2
        S(6, "python reproduce.py", ok),                      # clean: done
        S(7, "python reproduce.py", tb.format(v=3)),          # new failure: stall 3
        S(8, "submit", None),
    ]
    res = {c: run_online(CONFIG_BY_NAME[c], steps) for c in
           ("gate_k0_job_raw", "gate_k1_job_raw", "gate_k2_job_raw", "gate_k3_job_raw", "gate_k0_job_norm",
            "ident_k1_job_raw", "ident_k2_job_raw")}
    assert res["gate_k0_job_raw"].stop == 3, res["gate_k0_job_raw"].stop
    assert res["gate_k1_job_raw"].stop == 5
    assert res["gate_k2_job_raw"].stop == 7
    assert res["gate_k3_job_raw"].stop is None and res["gate_k3_job_raw"].counts[DONE] == 1
    assert res["gate_k0_job_norm"].stop == 3          # normalized: identical at 3; raw: new line at 3
    # ident: 3 new line = explore (no credit), 5 identical = changePlan, 6 done, 7 new failure after
    # the done = explore; one credit is enough, so neither stops
    for c in ("ident_k1_job_raw", "ident_k2_job_raw"):
        assert res[c].stop is None, (c, res[c].stop)
        assert res[c].counts[EXPLORE] == 2 and res[c].counts[CHANGE] == 1 and res[c].counts[DONE] == 1, res[c].counts
    steps2 = steps[:6] + [S(6, "python reproduce.py", tb.format(v=2)), S(7, "python reproduce.py", tb.format(v=2))]
    assert run_online(CONFIG_BY_NAME["ident_k1_job_raw"], steps2).stop == 6      # 2nd identical, no credit left
    assert run_online(CONFIG_BY_NAME["ident_k2_job_raw"], steps2).stop == 7
    assert run_online(CONFIG_BY_NAME["gate_k2_job_raw"], steps2).stop == 6
    # prefix property: decisions on a prefix equal the decisions on the full run
    for c in CANDIDATES:
        full = run_online(c, steps, record_calls=True)
        for cut in range(len(steps) + 1):
            part = run_online(c, steps[:cut], record_calls=True)
            want = [x for x in full.calls if x["step"] < cut]
            assert part.calls == want, (c.name, cut)
    # multi-config single pass == per-config online run
    for sts in (steps, steps2):
        rec = analyse_steps(sts, CANDIDATES)
        for c in CANDIDATES:
            assert rec["stops"] [c.name] == run_online(c, sts).stop
    print("selftest ok")


# --------------------------------------------------------------------------
# Driver: all 16 configurations on dev, selection, outputs
# --------------------------------------------------------------------------

def iter_rows(parquet_path: str, limit: int = 0) -> Iterable[dict]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(parquet_path)
    done = 0
    for batch in pf.iter_batches(batch_size=500, columns=["row_key", "repo", "target", "trajectory"]):
        for row in batch.to_pylist():
            yield row
            done += 1
            if limit and done >= limit:
                return


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--dev")
    ap.add_argument("--out-json")
    ap.add_argument("--out-md")
    ap.add_argument("--op", help="write the chosen configuration (OPERATING_POINT.json)")
    ap.add_argument("--work", help="per-trajectory stops of every configuration (jsonl.gz)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        selftest()
        return 0
    vault_root = os.path.abspath(os.environ.get("VAULT_ROOT", "vault"))   # string check only; never opened here
    if args.dev and any((lambda p: p == vault_root or p.startswith(vault_root + os.sep))(q) for q in (
            os.path.normpath(os.path.abspath(args.dev)), os.path.realpath(args.dev))):
        print("refused: --dev must not point into the vault (the test set runs once, via replay.py --side test)",
              file=sys.stderr)
        return 2
    if not args.render_only:
        recs, targets = [], {}
        for row in iter_rows(args.dev, args.limit):
            targets[row["row_key"]] = bool(row["target"])      # scoring only
            recs.append(analyse_row(row, CANDIDATES + NORM_TWINS))
        names = [STUCK] + [c.name for c in CANDIDATES + NORM_TWINS]
        table = score(recs, targets, names)
        sel = select_operating_point(table)                    # all 28 candidates (primary)
        sel_gate = select_operating_point(table, [c.name for c in CONFIGS])   # the issue's gate only
        cap = choose_step_cap(recs, targets, sel["allowance_false_stops"])
        apply_step_cap(recs, cap)
        table["rows"] [STEP_CAP] = dict(score(recs, targets, [STEP_CAP])["rows"] [STEP_CAP], cap=cap)
        first = select_operating_point(table, FIRST_DECLARED)
        # detection-only twins: per-trajectory stop and notification equality with the raw candidate
        mism = 0
        for c in NORM_TWINS:
            raw = Config(c.k, c.pool, "raw").name
            mism += sum(1 for r in recs if r["stops"] [c.name] != r["stops"] [raw]
                        or r["changeplan_before_stop"] [c.name] != r["changeplan_before_stop"] [raw])
        m2_ref = None
        m2_path = os.path.join(os.path.dirname(_HERE), "out", "M2.json")
        if os.path.exists(m2_path):
            m2 = json.load(open(m2_path))
            m2_ref = {"source": "out/M2.json kth_selected_by_rule_12_4_vs_a_exact",
                      "row": m2.get("kth_selected_by_rule_12_4_vs_a_exact")}
        d = {
            "gate_version": GATE_VERSION,
            "gate_ident_version": GATE_IDENT_VERSION,
            "metric_version": metric.METRIC_VERSION,
            "input": {"dev_parquet": args.dev, "rows_read": len(recs), "sha256": sha256_file(args.dev)},
            "configs": [c.as_dict() for c in CANDIDATES],
            "table": table,
            "selection": sel,
            "selection_issue_gate_only": sel_gate,
            "secondary": SECONDARY,
            "commander_decision_1315": "add the identical-only-credit family (k 1..6 x job/scope, raw) and choose by "
                                       "spec 12.2 across all candidates; primary = the choice, secondary = "
                                       "gate_k6_job_raw (the issue's gate as written)",
            "first_declared_set": first,
            "equivalence": {"pairs": len(NORM_TWINS), "trajectories": len(recs),
                            "norm_vs_raw_mismatches": mism},
            "data_facts": {"same_target_script_and_test_trajectories": sum(r["same_target_script_test"] for r in recs),
                           "trajectories_with_2plus_complete_scopes": sum(r["n_scopes_complete"] >= 2 for r in recs)},
            "reference_identical_only_kth_event": m2_ref,
        }
        with open(args.out_json, "w") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)
        if args.work:
            with gzip.open(args.work, "wt") as f:
                for r in recs:
                    f.write(json.dumps({"row_key": r["row_key"], "repo": r["repo"], "last_step": r["last_step"],
                                        "target_scoring_only": targets[r["row_key"]],
                                        "events": r["events"],
                                        "stops": {k: v for k, v in r["stops"].items() if not k.endswith("_norm")},
                                        "changeplan_before_stop": {k: v for k, v in r["changeplan_before_stop"].items()
                                                                   if not k.endswith("_norm")},
                                        "counts": {k: v for k, v in r["counts"].items() if not k.endswith("_norm")}},
                                       ensure_ascii=False) + "\n")
        if args.op and sel["chosen"]:
            c = CONFIG_BY_NAME[sel["chosen"]]
            c2 = CONFIG_BY_NAME[SECONDARY]
            op = {
                "primary": {"config": c.as_dict(),
                            "role": "chosen by spec 12.2 across all 28 candidates (commander decision 13:15)",
                            "dev": {k: table["rows"] [c.name] [k] for k in table["rows"] [c.name]}},
                "secondary": {"config": c2.as_dict(),
                              "role": "the issue's gate as written (Progress.lean gate); the same rule's choice "
                                      "among the 16 candidates of that family",
                              "chosen_by_rule_among_issue_gate_only": sel_gate["chosen"] == SECONDARY,
                              "dev": {k: table["rows"] [c2.name] [k] for k in table["rows"] [c2.name]}},
                "gate_version": GATE_VERSION,
                "gate_ident_version": GATE_IDENT_VERSION,
                "metric_version": metric.METRIC_VERSION,
                "selection": sel,
                "selection_issue_gate_only": sel_gate,
                "dev_comparator_stuck_a": table["rows"] [STUCK],
                "comparator_step_cap": {"cap": cap, "rule": "smallest cap with dev false stops <= the same allowance",
                                        "dev": table["rows"] [STEP_CAP]},
                "dev_n": {k: table[k] for k in ("n_trajectories", "n_resolved", "n_unresolved")},
                "dev_input_sha256": d["input"] ["sha256"],
                "code_sha256_at_selection": {f"src/{fn}": sha256_file(os.path.join(_HERE, fn))
                                             for fn in sorted(os.listdir(_HERE)) if fn.endswith(".py")},
                "how_to_replay": "python -I src/replay.py --dry-run-dev (the test code path on dev) / "
                                 "--side test --freeze out/FREEZE.json (once, after the commander's freeze)",
            }
            with open(args.op, "w") as f:
                json.dump(op, f, indent=1, ensure_ascii=False)
    d = json.load(open(args.out_json))
    chosen = d["selection"] ["chosen"]
    # the Lean check of the primary and the secondary, from the dry run of the test code path on dev
    rp = os.path.join(os.path.dirname(_HERE), "out", "REPLAY_dryrun_dev.json")
    if chosen and os.path.exists(rp):
        rj = json.load(open(rp))
        ops = rj.get("operating_points") or {}
        if ((ops.get("primary") or {}).get("name") == chosen and (ops.get("secondary") or {}).get("name") == d.get("secondary")
                and rj["input"] ["sha256"] == d["input"] ["sha256"]):
            d["lean_check_dev"] = dict(rj["lean_check"], source="out/REPLAY_dryrun_dev.json")
    if args.out_md:
        with open(args.out_md, "w") as f:
            f.write(render(d))
    t = d["table"]
    for name in [STUCK] + [c.name for c in CANDIDATES]:
        r = t["rows"] [name]
        print(f"{name:22s} E={r['E_M1+M2']:5d} (M1 {r['E_M1']:3d} M2 {r['E_M2']:5d}) FS={r['false_stops']:4d} "
              f"stopU={r['stopped_unresolved']:5d} stepsAfter={r['steps_after_stop_unresolved']:6d} "
              f"cpRes={r['changeplan_resolved_trajectories']:4d}")
    print(json.dumps(d["selection"], ensure_ascii=False))
    print(json.dumps(d.get("selection_issue_gate_only"), ensure_ascii=False))
    print(json.dumps(d["first_declared_set"], ensure_ascii=False))
    print(json.dumps(d["equivalence"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
