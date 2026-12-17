#!/usr/bin/env python3
"""Lane B (#2 Lean Pilot): the fixed no-progress-retry metric, M1 and M2.

Spec: research/ideas/PUSH-2026-12-17.md, section 12.2 (overrides 11.6).
The metric is defined on the trajectory alone. It never looks at `target`
(resolved or not) and never at any controller's decision, so every
controller is scored against the same events.

Steps and checks come from parse.py (B0), unchanged:
  - a step is one agent action plus the observation that follows it
    (parse.to_steps);
  - a check is a test run or a script run, with a scope = runner kind +
    normalized target (parse.detect_check / parse.find_checks).

Events (at most one per check; a check is compared with the previous check
of the same scope only):

  M1  exactly B0's no-progress retry (parse.find_checks -> Check.npr): this
      check and the previous check of the same scope both have a fully
      observed test result, and their raw failing test id sets are identical
      and non-empty.

  M2  same-scope script re-run (B0 scope, kind "script"): this run and the
      previous run of the same scope both have fully observed output, and
      the final exception line of the output (the "Type: message" line that
      ends the last Python traceback, taken raw, no normalization at all) is
      identical in both runs and non-empty.
      Output is fully observed when
        * the step has an observation that ends with the SWE-agent prompt
          (`bash-$`), i.e. the command returned;
        * the observation does not contain SWE-agent's timeout marker
          (`EXECUTION TIMED OUT`);
        * the action is a single command (no pipe, `;`, `&&`, `||` or second
          line) and redirects no output away (any `>`-style redirection
          except `2>&1`).
      A check that meets both M1 and M2 is counted once, as M1.

Public API:
  events(trajectory_steps) -> [{"step_index", "kind": "M1"|"M2", "scope"}]
  events_from_trajectory(messages) -> same, from the raw dataset messages
  check_details(trajectory_steps) -> per-check fields behind the events
"""
from __future__ import annotations

import os
import re
import shlex
import sys
from typing import Iterable, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:          # python -I does not add the script dir
    sys.path.insert(0, _HERE)

import parse  # noqa: E402  (B0 reader, same directory)

METRIC_VERSION = "m1m2-2026-12-17"

TB_HEADER = "Traceback (most recent call last):"
TIMEOUT_MARK = "EXECUTION TIMED OUT"
PROMPT_END = "bash-$"
_OUT_REDIR = re.compile(r"^(?:\d*>>?|&>>?|>&)")


# --------------------------------------------------------------------------
# M2 building blocks
# --------------------------------------------------------------------------

def final_exception_line(obs: Optional[str]) -> Optional[str]:
    """Raw final exception line of the last Python traceback in the output.

    Same scan as parse.script_signature (B0): after the last traceback
    header, the first line that is neither blank nor indented, if it looks
    like `Type` or `Type: message`. Returned exactly as it appears (no
    strip, no number or address removal)."""
    if not obs:
        return None
    k = obs.rfind(TB_HEADER)
    if k < 0:
        return None
    for ln in obs[k:].split("\n")[1:]:
        if not ln.strip() or ln.startswith((" ", "\t")):
            continue
        if parse._EXC_LINE.match(ln.rstrip()):
            return ln
        return None
    return None


def script_output_fully_observed(action: Optional[str], obs: Optional[str]) -> bool:
    if not action or obs is None:
        return False
    if TIMEOUT_MARK in obs:
        return False
    if not obs.rstrip().endswith(PROMPT_END):
        return False
    segs = [s for s in parse._SEG_SPLIT.split(action.strip()) if s]
    if len(segs) != 1:
        return False
    try:
        toks = shlex.split(action, posix=True)
    except ValueError:
        toks = action.split()
    for t in toks:
        if t == "2>&1":
            continue
        if _OUT_REDIR.match(t):
            return False
    return True


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------

def _as_steps(trajectory_steps: Iterable) -> list:
    """Accept parse.Step objects, or dicts with action/obs (and optional
    idx / step_index / thought)."""
    out = []
    for pos, s in enumerate(trajectory_steps):
        if isinstance(s, parse.Step):
            out.append(s)
            continue
        if isinstance(s, dict):
            idx = s.get("step_index", s.get("idx", pos))
            out.append(parse.Step(idx, s.get("thought") or "", s.get("action"), s.get("obs")))
            continue
        out.append(parse.Step(getattr(s, "idx", pos), getattr(s, "thought", "") or "",
                              getattr(s, "action", None), getattr(s, "obs", None)))
    return out


# --------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------

def check_details(trajectory_steps: Iterable) -> list[dict]:
    """One dict per check, in step order, with the fields behind M1/M2."""
    steps = _as_steps(trajectory_steps)
    by_idx = {s.idx: s for s in steps}
    checks = parse.find_checks(steps)          # B0: scopes, outcomes, Check.npr (= M1)
    rows: list[dict] = []
    prev: dict = {}
    for c in checks:
        st = by_idx[c.step]
        is_script = c.kind == "script"
        full = is_script and script_output_fully_observed(st.action, st.obs)
        line = final_exception_line(st.obs) if full else None
        if line is not None and not line.strip():
            line = None
        p = prev.get(c.scope)
        m2 = bool(is_script and p is not None and line is not None
                  and p["m2_line"] is not None and line == p["m2_line"])
        m1 = bool(c.npr)
        rows.append({
            "step_index": c.step,
            "scope": c.scope,
            "check_kind": c.kind,
            "test_fully_observed": c.fully_observed,
            "script_fully_observed": full,
            "m2_line": line,
            "m1": m1,
            "m2": m2,
            "kind": "M1" if m1 else ("M2" if m2 else None),
        })
        prev[c.scope] = rows[-1]
    return rows


def events(trajectory_steps: Iterable) -> list[dict]:
    """M1/M2 events of one trajectory: [{step_index, kind, scope}]."""
    return [{"step_index": r["step_index"], "kind": r["kind"], "scope": r["scope"]}
            for r in check_details(trajectory_steps) if r["kind"]]


def events_from_trajectory(messages: list) -> list[dict]:
    """Same as events(), from the dataset's raw `trajectory` messages."""
    return events(parse.to_steps(messages))


if __name__ == "__main__":
    # tiny self-check on a synthetic trajectory (no dataset needed)
    tb = ("Traceback (most recent call last):\n  File \"reproduce.py\", line 3, in <module>\n"
          "    f()\nValueError: bad value 0x1\n(Open file: n/a)\n(Current directory: /r)\nbash-$")
    steps = [
        {"action": "python reproduce.py", "obs": tb},
        {"action": "python reproduce.py", "obs": tb},
        {"action": "python reproduce.py | head", "obs": tb},
        {"action": "python reproduce.py", "obs": tb},
        {"action": "python reproduce.py", "obs": tb.replace("0x1", "0x2")},
        {"action": "python reproduce.py", "obs": "\nEXECUTION TIMED OUT\nbash-$"},
    ]
    ev = events(steps)
    assert ev == [{"step_index": 1, "kind": "M2", "scope": "script|reproduce.py"}], ev
    print("ok", ev)
