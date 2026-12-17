#!/usr/bin/env python3
"""Lane B2 (#2 Lean Pilot, improvement): an online controller that stops an AI coding
agent's no-progress re-runs. It extends the frozen primary of the first part
(`ident_k2_job_raw`, research/ideas/2/out/OPERATING_POINT.json) in two ways:

  (a) StuckDetector signal with its own budget. OpenHands V0 StuckDetector (the first
      part's port, parse.ExactMatchDetector("command", "text")) is evaluated after every
      step, on the history up to that step. A step at which a selected rule holds is one
      FIRING. The controller stops (hands the task to a person) at the R-th firing; firings
      1..R-1 are warnings (a change-plan message to the agent; in a replay they change
      nothing). Rule sets: "all" (the detector as ported: repeating action+observation x4,
      repeating action with an error observation x3, alternating pattern x6) or "rae"
      (only "repeating_action_error"). The budget is separate from the gate's stall
      credits: a firing never uses a gate credit and a gate changePlan never uses a firing.
      Firings are counted on the sliding window, without reset: R = 2 means the stuck
      pattern was still there one step after it was first detected.

  (b) Detection on a normalized exception line. For a fully observed script run the
      gate's obligation is the final exception line with hexadecimal addresses, file
      paths (any token with a '/') and numbers replaced ("norm2"), so the same failure
      with a different address, path or number counts as identical and uses a credit.
      Test results keep their raw failing test ids. DETECTION ONLY: the metric
      (research/ideas/2/src/metric.py) stays raw.

The gate itself is the frozen `gate.gate_ident` (lean/Gate.lean `Ident.gate`), driven by the
frozen `gate.GateState` with one credit pool per task ("job"): only an identical failure set
uses a credit, a changed set is `explore`, a strict shrink continues, an empty complete
re-run is `done`, and an identical set with no credit left is `review` = stop.

Causal: feed() sees one step (its action and its observation) plus what the controller kept
from earlier steps (the working directory, each scope's last complete result, the credits,
the last six steps for the StuckDetector rules). It never sees a later step and never the
task's outcome (`target`). The frozen modules (research/ideas/2/src: parse, metric, gate)
are imported read-only; run Python with -B so no bytecode is written next to them.

Usage:
  ../.venv/bin/python -B -I src/controller2.py --selftest
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN_SRC = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "2", "src")
if FROZEN_SRC not in sys.path:
    sys.path.insert(0, FROZEN_SRC)

import gate  # noqa: E402  (frozen, read-only)
import parse  # noqa: E402  (frozen, read-only)

CONTROLLER2_VERSION = "controller2-2026-12-17"

STOP, WARN = "stop", "warn"
RULE_RAO = "repeating_action_observation"
RULE_RAE = "repeating_action_error"
RULE_PAT = "repeating_action_observation_pattern"
SD_RULESETS = {"all": (RULE_RAO, RULE_RAE, RULE_PAT), "rae": (RULE_RAE,)}


# --------------------------------------------------------------------------
# (b) normalized exception line (detection only)
# --------------------------------------------------------------------------

_HEX = re.compile(r"0x[0-9a-fA-F]+")
_PATH_CH = r"[\w.\-+@~]"
_PATH = re.compile(rf"(?:~|\.{{1,2}})?(?:/{_PATH_CH}+)+/?|{_PATH_CH}+(?:/{_PATH_CH}+)+/?")
_NUM = re.compile(r"\d+(?:\.\d+)?")


def normalize_exception_line(line: str) -> str:
    """Final exception line with addresses, paths and numbers replaced; whitespace collapsed."""
    s = _HEX.sub("<addr>", line)
    s = _PATH.sub("<path>", s)
    s = _NUM.sub("N", s)
    return " ".join(s.split())


def add_norm2(chk: Optional[dict]) -> Optional[dict]:
    """Adds the "norm2" obligations to a check read by the frozen gate.CheckReader.
    Script result: {"X|" + normalized line} (empty when the run ended without a traceback).
    Test result: the raw failing test ids, unchanged. Incomplete output: None."""
    if chk is None or "norm2" in chk:
        return chk
    if not chk["fresh"]:
        chk["norm2"] = None
    elif chk["src"] == "script":
        chk["norm2"] = frozenset("X|" + normalize_exception_line(x[2:]) for x in chk["raw"])
    else:
        chk["norm2"] = chk["raw"]
    return chk


# --------------------------------------------------------------------------
# (a) StuckDetector firings, online
# --------------------------------------------------------------------------

class StuckFirings:
    """OpenHands V0 StuckDetector rules (the first part's port, parse.ExactMatchDetector), evaluated
    after every step that has an observation, on the steps so far. feed() returns the rule that
    holds at this step (the first in the port's order among the selected rules) or None.
    With rules "all", the first firing is exactly ExactMatchDetector.first_stop()."""

    def __init__(self, rules: str = "all", det: parse.ExactMatchDetector = None):
        if rules not in SD_RULESETS:
            raise ValueError(f"unknown StuckDetector rule set {rules!r}")
        self.rules = SD_RULESETS[rules]
        self.det = det or gate.STUCK_DET
        self.n_hist = 0                 # steps with an observation so far
        self.last: list = []            # the last six of them

    def feed(self, st: parse.Step) -> Optional[str]:
        if st.obs is None:
            return None
        self.n_hist += 1
        self.last.append(st)
        if len(self.last) > 6:
            del self.last[0]
        if 2 * self.n_hist < 3:
            return None
        det, h = self.det, self.last
        if RULE_RAO in self.rules and self.n_hist >= 4:
            l4 = h[-4:] [::-1]
            if all(det.act_eq(l4[0], s) for s in l4) and all(det.obs_eq(l4[0], s) for s in l4):
                return RULE_RAO
        if RULE_RAE in self.rules and self.n_hist >= 3:
            l3 = h[-3:] [::-1]
            if all(det.act_eq(l3[0], s) for s in l3) and all(parse.is_error_obs(s.obs) for s in l3):
                return RULE_RAE
        if RULE_PAT in self.rules and self.n_hist >= 6:
            l6 = h[-6:] [::-1]
            if (det.act_eq(l6[0], l6[2]) and det.act_eq(l6[0], l6[4])
                    and det.act_eq(l6[1], l6[3]) and det.act_eq(l6[1], l6[5])
                    and det.obs_eq(l6[0], l6[2]) and det.obs_eq(l6[0], l6[4])
                    and det.obs_eq(l6[1], l6[3]) and det.obs_eq(l6[1], l6[5])):
                return RULE_PAT
        return None


# --------------------------------------------------------------------------
# Configuration and controller
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Config2:
    k: int = 2                 # gate stall credits per task (identical failures only)
    detect: str = "raw"        # "raw" | "norm2"
    sd: str = "none"           # "none" | "all" | "rae"
    R: int = 0                 # stop at the R-th StuckDetector firing (R >= 1 when sd != "none")

    def __post_init__(self):
        if self.detect not in ("raw", "norm2"):
            raise ValueError(f"detect {self.detect!r}")
        if self.sd == "none":
            if self.R != 0:
                raise ValueError("R must be 0 without a StuckDetector signal")
        elif self.sd not in SD_RULESETS or self.R < 1:
            raise ValueError(f"sd {self.sd!r} R {self.R}")
        if self.k < 1:
            raise ValueError("k >= 1")

    @property
    def gate_config(self) -> gate.Config:
        return gate.Config(self.k, "job", self.detect, "ident")

    @property
    def name(self) -> str:
        base = f"ident_k{self.k}_job_{self.detect}"
        return base if self.sd == "none" else f"{base}+sd_{self.sd}_R{self.R}"

    def as_dict(self) -> dict:
        return {"name": self.name, "k": self.k, "pool": "job", "detect": self.detect,
                "family": "ident", "sd": self.sd, "R": self.R}

    @classmethod
    def from_dict(cls, d: dict) -> "Config2":
        """Inverse of as_dict (e.g. out/IMPROVE_OPERATING_POINT.json "selected"."config");
        refuses a dict whose name does not match its fields."""
        c = cls(int(d["k"]), d["detect"], d["sd"], int(d["R"]))
        if d.get("name", c.name) != c.name or d.get("pool", "job") != "job" or d.get("family", "ident") != "ident":
            raise ValueError(f"inconsistent configuration {d}")
        return c


PRIMARY_FROZEN = Config2(2, "raw", "none", 0)     # == gate_k... ident_k2_job_raw of the first part


class Controller2:
    """Feed steps in order. feed() returns a dict {"action", "reason"} or None:
       gate actions "continueWork" / "explore" / "changePlan" / "done" (from the gate),
       "warn" (a StuckDetector firing below the budget), "stop" (gate `review`, or the R-th
       StuckDetector firing). After "stop" the controller refuses more steps."""

    def __init__(self, cfg: Config2, record: bool = False):
        self.cfg = cfg
        self.reader = gate.CheckReader()
        self.gs = gate.GateState(cfg.gate_config)
        self.sd = StuckFirings(cfg.sd) if cfg.sd != "none" else None
        self.fires = 0
        self.stop: Optional[int] = None
        self.stop_reason: Optional[str] = None
        self.notifications = 0          # changePlan + warn messages sent before the stop
        self.n_changeplan = 0
        self.n_warn = 0
        self.log: Optional[list] = [] if record else None

    def feed(self, st: parse.Step, chk: Optional[dict] = None, chk_given: bool = False) -> Optional[dict]:
        """chk / chk_given: a check already read from this same step by a gate.CheckReader that has
        seen exactly the same steps (a replay shares one reader between controllers); otherwise the
        controller reads the step itself."""
        if self.stop is not None:
            raise RuntimeError("controller already stopped")
        if not chk_given:
            chk = self.reader.read(st)
        add_norm2(chk)
        act = self.gs.on_check(chk)
        fired = self.sd.feed(st) if self.sd is not None else None
        out = None
        if act == gate.REVIEW:
            out = {"action": STOP, "reason": "gate_review"}
        elif fired is not None:
            self.fires += 1
            if self.fires >= self.cfg.R:
                out = {"action": STOP, "reason": "sd:" + fired}
        if out is not None:
            self.stop, self.stop_reason = st.idx, out["reason"]
        else:
            if act == gate.CHANGE:
                self.notifications += 1
                self.n_changeplan += 1
            if fired is not None:
                self.notifications += 1
                self.n_warn += 1
                out = {"action": WARN, "reason": "sd:" + fired, "gate": act}
            elif act is not None:
                out = {"action": act, "reason": "gate"}
        if self.log is not None and out is not None:
            self.log.append((st.idx, out["action"], out["reason"]))
        return out


def run_online(cfg: Config2, steps: list, record: bool = False) -> Controller2:
    c = Controller2(cfg, record)
    for st in steps:
        c.feed(st)
        if c.stop is not None:
            break
    return c


# --------------------------------------------------------------------------
# Self-test (synthetic, no dataset)
# --------------------------------------------------------------------------

def selftest() -> None:
    n = normalize_exception_line
    assert n("ValueError: bad value 0x7f3a12") == "ValueError: bad value <addr>"
    assert n("FileNotFound" "Error: [Errno 2] No such file or directory: '/" "tmp/x1/a.txt'") == \
        "FileNotFound" "Error: [Errno N] No such file or directory: '<path>'"
    assert n("TypeError: unsupported operand type(s) for /: 'int' and 'str'") == \
        "TypeError: unsupported operand type(s) for /: 'int' and 'str'"
    assert n("AssertionError: 3 != 4") == n("AssertionError: 2 != 4") == "AssertionError: N != N"
    assert n("ImportError: cannot import name 'x' from 'pkg' (src/pkg/__init__.py)") == \
        "ImportError: cannot import name 'x' from 'pkg' (<path>)"
    S = lambda i, a, o: parse.Step(i, "", a, o)  # noqa: E731
    tb = ("Traceback (most recent call last):\n  File \"reproduce.py\", line 3, in <module>\n"
          "    f()\nValueError: bad value {v}\n(Open file: n/a)\n(Current directory: /r)\nbash-$")
    err = "Your proposed edit has introduced new syntax error(s). Please read this error message carefully"
    steps = [
        S(0, "create reproduce.py", "[File: /r/reproduce.py]\nbash-$"),
        S(1, "python reproduce.py", tb.format(v="0x1")),        # baseline
        S(2, "edit 1:1\nx\ny\nend_of_edit", err),
        S(3, "edit 1:1\nx\ny\nend_of_edit", err),
        S(4, "edit 1:1\nx\ny\nend_of_edit", err),                # rae fires (1)
        S(5, "edit 1:1\nx\ny\nend_of_edit", err),                # rae fires (2)
        S(6, "python reproduce.py", tb.format(v="0x2")),        # raw: changed (explore); norm2: identical
        S(7, "python reproduce.py", tb.format(v="0x3")),
        S(8, "python reproduce.py", tb.format(v="0x4")),
        S(9, "submit", None),
    ]
    # StuckFirings "all": first firing equals the frozen first_stop
    sf = StuckFirings("all")
    fires = [(st.idx, r) for st in steps for r in [sf.feed(st)] if r]
    assert fires[0] == (4, RULE_RAE), fires
    assert gate.STUCK_DET.first_stop(steps) == (4, RULE_RAE)
    assert [f[0] for f in fires] == [4, 5], fires
    # the frozen primary: raw lines all differ -> explore, never stops
    c = run_online(PRIMARY_FROZEN, steps, record=True)
    assert c.stop is None and c.notifications == 0, (c.stop, c.log)
    ref = gate.run_online(gate.CONFIG_BY_NAME["ident_k2_job_raw"], steps)
    assert ref.stop is None
    # (a) R = 1 stops at the first firing, R = 2 at the second, R = 3 never (with a warning sent)
    assert run_online(Config2(2, "raw", "all", 1), steps).stop == 4
    assert run_online(Config2(2, "raw", "rae", 2), steps).stop == 5
    c3 = run_online(Config2(2, "raw", "all", 3), steps)
    assert c3.stop is None and c3.n_warn == 2, (c3.stop, c3.n_warn)
    # (b) normalized: 6, 7 identical -> changePlan x2, 8 identical with no credit -> stop
    c = run_online(Config2(2, "norm2", "none", 0), steps, record=True)
    assert c.stop == 8 and c.n_changeplan == 2 and c.stop_reason == "gate_review", (c.stop, c.log)
    assert run_online(Config2(3, "norm2", "none", 0), steps).stop is None
    # (c) both: the earliest stop wins
    assert run_online(Config2(2, "norm2", "rae", 3), steps).stop == 8
    for cfg in (PRIMARY_FROZEN, Config2(2, "norm2", "none", 0), Config2(3, "raw", "rae", 4)):
        assert Config2.from_dict(cfg.as_dict()) == cfg
    # causality: decisions on every prefix equal the decisions on the full run up to that step
    for cfg in (PRIMARY_FROZEN, Config2(2, "raw", "all", 2), Config2(2, "norm2", "rae", 1),
                Config2(3, "norm2", "all", 4)):
        full = run_online(cfg, steps, record=True)
        for cut in range(len(steps) + 1):
            part = run_online(cfg, steps[:cut], record=True)
            assert part.log == [x for x in full.log if x[0] < cut], (cfg.name, cut)
    print("controller2 selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        selftest()
    else:
        print(__doc__)
