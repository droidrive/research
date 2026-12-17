#!/usr/bin/env python3
"""Lane B (#2 Lean Pilot), step B0: read SWE-agent trajectories, find checks,
compute the fixed no-progress-retry metric, replay two baseline controllers.

Input: the dev split only (research/ideas/2/data/dev/trajs.parquet,
nebius/SWE-agent-trajectories). The sealed test split is never read here.

What this script does (spec research/ideas/PUSH-2026-12-17.md, 4.2, 11.2, 11.6):

1. Trajectory -> ordered steps. A step is one agent message split into
   (thought, action) with SWE-agent's ThoughtActionParser rule (the action is
   the last top-level fenced block), plus the observation that follows it
   (None when the run ended before an observation, normally the final
   `submit`).
2. Checks: test runs (pytest, python -m pytest, unittest, nose, tox, Django
   runtests / manage.py test, setup.py test, make test) and script runs
   (`python <file>.py ...`, e.g. reproduce.py). Each check has a scope (the
   normalized command target: runner kind + targets + selection options, no
   verbosity/output flags, no redirections) and, when the observation contains
   a complete pytest or unittest result, its raw set of failing test ids
   (pytest FAILED/ERROR node ids, unittest FAIL/ERROR ids). "Fully observed"
   means the final result line is present and the number of parsed failing
   ids equals the counts printed in that line. For scripts the exception type
   plus a normalized message is kept in a separate field that the metric does
   NOT use.
3. Fixed metric (11.6), independent of any detector: a no-progress retry
   (NPR) is a check whose scope was checked before, where both this check and
   the previous check of that scope are fully observed and their raw failing
   test id sets are identical and non-empty.
4. Controllers replayed from the start, each seeing only the history up to
   the current step:
   (a) exact-match detector, a port of OpenHands' V0 StuckDetector
       (openhands/controller/stuck.py, OpenHands/OpenHands@18365e0323d9,
       the last commit before the V0 controller was removed in 180a35f);
   (b) zero-budget fastest stop: stop at the first NPR.
   `target` (resolved or not) is used only for scoring.

Usage:
  python -I parse.py --dev research/ideas/2/data/dev/trajs.parquet \
      --out-json research/ideas/2/out/B0.json \
      --work research/ideas/2/work/b0_dev_checks.jsonl.gz
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import shlex
import sys
from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------
# 1. Steps
# --------------------------------------------------------------------------

# SWE-agent ThoughtActionParser: the action is the last top-level fenced block.
_CODE_BLOCK = re.compile(r"^```(\S*)\s*\n|^```\s*$", re.MULTILINE)


def split_thought_action(text: str) -> tuple[str, Optional[str]]:
    stack: list = []
    last = None
    for m in _CODE_BLOCK.finditer(text):
        if stack and not m.group(1):
            start = stack.pop()
            if not stack:
                last = (start, m)
        elif m.group(1) is not None:
            stack.append(m)
    if last is None:
        return text, None
    s, e = last
    return text[: s.start()] + text[e.end():], text[s.end(): e.start()]


@dataclass
class Step:
    idx: int
    thought: str
    action: Optional[str]
    obs: Optional[str]


def to_steps(trajectory: list) -> list[Step]:
    steps: list[Step] = []
    n = len(trajectory)
    for i, m in enumerate(trajectory):
        if m.get("role") != "ai":
            continue
        thought, action = split_thought_action(m.get("text") or "")
        obs = None
        if i + 1 < n and trajectory[i + 1].get("role") == "user":
            obs = trajectory[i + 1].get("text") or ""
        steps.append(Step(len(steps), thought.strip(), None if action is None else action.strip(), obs))
    return steps


# --------------------------------------------------------------------------
# 2. Check detection and scope
# --------------------------------------------------------------------------

SPECIAL_COMMANDS = {
    "open", "goto", "scroll_down", "scroll_up", "create", "submit", "search_dir",
    "search_file", "find_file", "edit", "end_of_session", "exit", "skip",
}
_SEG_SPLIT = re.compile(r"\s*(?:&&|\|\||;|\||\n)\s*")
_ENV_ASSIGN = re.compile(r"^[A-Za-z_]" r"[A-Za-z0-9_]*=")
_PYTHON = re.compile(r"^(?:\S*/)?python(?:\d(?:\.\d+)?)?$")
_REDIR_ALONE = re.compile(r"^(?:\d*(?:>>?|<)|&>)$")
_REDIR_ATTACHED = re.compile(r"^(?:\d*(?:>>?|<)&?\S+|&>\S+)$")
_FOOTER_CWD = re.compile(r"\(Current directory: ([^)\n]*)\)")
WRAPPERS = {"sudo", "time", "nice", "env", "xvfb-run", "timeout", "stdbuf", "command", "exec"}

# pytest options that take a separate value; only the selection ones are kept in the scope.
PYTEST_VALUE_OPTS = {
    "-k", "-m", "-p", "-c", "-o", "-W", "-n", "-r", "--tb", "--maxfail", "--deselect",
    "--ignore", "--ignore-glob", "--rootdir", "--confcutdir", "--basetemp", "--cov",
    "--cov-report", "--cov-config", "--log-level", "--log-cli-level", "--durations",
    "--junitxml", "--junit-xml", "--html", "--timeout", "--randomly-seed",
    "--import-mode", "--capture", "--color", "--override-ini", "--dist", "--count",
}
PYTEST_KEEP_OPTS = {"-k", "-m", "--deselect", "--ignore", "--ignore-glob"}
TEST_KINDS = {"pytest", "unittest", "nose", "tox", "django", "setup-test", "make-test"}


def _tokens(seg: str) -> list[str]:
    try:
        toks = shlex.split(seg, posix=True)
    except ValueError:
        toks = seg.split()
    out = list(toks)
    while out:
        t = out[0]
        if _ENV_ASSIGN.match(t):
            out.pop(0)
            continue
        if t in WRAPPERS:
            out.pop(0)
            if t == "timeout":
                while out and out[0].startswith("-"):
                    out.pop(0)
                if out and re.match(r"^\d+(?:\.\d+)?[smhd]?$", out[0]):
                    out.pop(0)
            elif t == "nice":
                if out and out[0] == "-n":
                    del out[:2]
                elif out and re.match(r"^-\d+$", out[0]):
                    out.pop(0)
            elif t in ("xvfb-run", "env", "stdbuf"):
                while out and (out[0].startswith("-") or _ENV_ASSIGN.match(out[0])):
                    out.pop(0)
            continue
        break
    res: list[str] = []
    skip = False
    for t in out:
        if skip:
            skip = False
            continue
        if _REDIR_ALONE.match(t):
            skip = True
            continue
        if _REDIR_ATTACHED.match(t):
            continue
        res.append(t)
    return res


def _norm_path(p: str, cwd: Optional[str]) -> str:
    p = p.strip()
    if cwd and cwd != "/" and (p == cwd or p.startswith(cwd.rstrip("/") + "/")):
        p = p[len(cwd.rstrip("/")):].lstrip("/")
    while p.startswith("./"):
        p = p[2:]
    return p.rstrip("/") or "."


def _classify(toks: list[str]) -> Optional[tuple[str, list[str]]]:
    if not toks:
        return None
    t0, rest = toks[0], toks[1:]
    base0 = t0.rsplit("/", 1)[-1]
    if base0 in ("pytest", "py.test"):
        return "pytest", rest
    if _PYTHON.match(t0):
        i = 0
        while i < len(rest) and rest[i].startswith("-") and rest[i] not in ("-m", "-c"):
            i += 2 if rest[i] in ("-W", "-X") else 1
        if i >= len(rest) or rest[i] == "-c":
            return None
        if rest[i] == "-m":
            if i + 1 >= len(rest):
                return None
            mod, args = rest[i + 1], rest[i + 2:]
            if mod in ("pytest", "py.test"):
                return "pytest", args
            if mod == "unittest":
                return "unittest", args
            if mod in ("nose", "nose2"):
                return "nose", args
            if mod == "tox":
                return "tox", args
            if mod == "django" and args[:1] == ["test"]:
                return "django", args[1:]
            return None
        script, args = rest[i], rest[i + 1:]
        if not script.endswith(".py"):
            return None
        b = script.rsplit("/", 1)[-1]
        if b == "setup.py":
            return ("setup-test", args) if "test" in args else None
        if b == "manage.py":
            return ("django", args[1:]) if args[:1] == ["test"] else None
        if b == "runtests.py":
            return "django", [script] + args
        return "script", [script] + args
    if base0 in ("nosetests", "nose2"):
        return "nose", rest
    if base0 == "tox":
        return "tox", rest
    if base0 == "runtests.py":
        return "django", [t0] + rest
    if base0 == "coverage" and rest[:1] == ["run"]:
        r = rest[1:]
        while r and r[0].startswith("-") and r[0] != "-m":
            r = r[1:]
        return _classify(["python"] + r)
    if base0 == "make" and any("test" in a for a in rest):
        return "make-test", rest
    if t0.startswith("./") and t0.endswith(".py"):
        return "script", [t0] + rest
    return None


def _scope(kind: str, args: list[str], cwd: Optional[str]) -> str:
    if kind == "pytest":
        targets, keep = [], []
        i = 0
        while i < len(args):
            a = args[i]
            if a.startswith("-"):
                name, eq, val = a.partition("=")
                if name in PYTEST_VALUE_OPTS and not eq:
                    val = args[i + 1] if i + 1 < len(args) else ""
                    i += 2
                else:
                    i += 1
                if name in PYTEST_KEEP_OPTS:
                    keep.append(f"{name}={val}")
                continue
            targets.append(_norm_path(a, cwd))
            i += 1
        parts = sorted(set(targets)) + sorted(keep)
    elif kind == "script":
        parts = [_norm_path(args[0], cwd)] + [a for a in args[1:]]
    else:
        parts = []
        i = 0
        while i < len(args):
            a = args[i]
            if a.startswith("-"):
                name, eq, val = a.partition("=")
                if name in ("-e", "-k", "-p", "-s", "-t", "--settings") and not eq and i + 1 < len(args):
                    parts.append(f"{name}={args[i + 1]}")
                    i += 2
                    continue
                if name in ("-e", "-k", "-p", "-s", "-t", "--settings"):
                    parts.append(f"{name}={val}")
                i += 1
                continue
            parts.append(_norm_path(a, cwd) if "/" in a else a)
            i += 1
        if kind != "django":
            parts = sorted(set(parts))
    return kind + "|" + " ".join(parts)


def detect_check(action: Optional[str], cwd: Optional[str]) -> Optional[tuple[str, str]]:
    """Return (kind, scope) when the action runs tests or a script, else None.

    For a compound shell command the first test-runner segment wins; a script
    segment is used only when no test-runner segment exists."""
    if not action:
        return None
    first = action.split(None, 1)[0] if action.split() else ""
    if first in SPECIAL_COMMANDS:
        return None
    found_script = None
    for seg in _SEG_SPLIT.split(action):
        if not seg:
            continue
        c = _classify(_tokens(seg))
        if c is None:
            continue
        kind, args = c
        if kind == "script":
            if found_script is None:
                found_script = (kind, _scope(kind, args, cwd))
            continue
        return kind, _scope(kind, args, cwd)
    return found_script


# --------------------------------------------------------------------------
# 3. Test outcome parsing
# --------------------------------------------------------------------------

_PT_FINAL = re.compile(r"^=+ (.+?) in [\d.]+ ?s(?:econds)?(?: \([\d:]+\))? =+\s*$")
_PT_SESSION = "test session starts"
_PT_SUMMARY_HDR = re.compile(r"^=+ short test summary info =+\s*$")
_PT_SECTION = re.compile(r"^=+ (.+?) =+\s*$")
_PT_VERBOSE = re.compile(r"^(\S+::\S.*?) (FAILED|ERROR)(?:\s+\[\s*\d+%\])?\s*$")
_PT_XDIST = re.compile(r"^\[gw\d+\] \[\s*\d+%\] (FAILED|ERROR) (\S.*?)\s*$")
_PT_HEADER = re.compile(r"^_{2,} (.+?) _{2,}\s*$")
_UT_RAN = re.compile(r"^Ran (\d+) tests? in [\d.]+s")
_UT_FAILED = re.compile(r"^FAILED \((.*)\)\s*$")
_UT_OK = re.compile(r"^OK(?: \([^)]*\))?$")
_UT_HDR = re.compile(r"^(FAIL|ERROR): (\S+) \(([^)\s]*)\)")
_COUNT = re.compile(r"^(\d+) (\w+)")


@dataclass
class Outcome:
    fmt: Optional[str]            # "pytest", "unittest" or None (no test result in the output)
    fully_observed: bool
    fail_ids: Optional[tuple]     # sorted (kind, id) pairs; None unless fully observed
    n_failed: int = 0
    n_errors: int = 0


def _pytest_counts(summary: str) -> dict:
    out: dict = collections.Counter()
    for part in summary.split(", "):
        m = _COUNT.match(part.strip())
        if m:
            w = m.group(2)
            if w in ("error", "errors"):
                w = "error"
            out[w] += int(m.group(1))
    return out


def _parse_pytest(lines: list[str]) -> Optional[Outcome]:
    final = None
    for i in range(len(lines) - 1, -1, -1):
        ln = lines[i]
        if ln.startswith("=") and _PT_FINAL.match(ln):
            final = i
            break
    if final is None:
        return None
    start = 0
    for i in range(final, -1, -1):
        if _PT_SESSION in lines[i]:
            start = i
            break
    counts = _pytest_counts(_PT_FINAL.match(lines[final]).group(1))
    nf, ne = counts.get("failed", 0), counts.get("error", 0)
    region = lines[start:final]
    if nf == 0 and ne == 0:
        return Outcome("pytest", True, tuple(), 0, 0)
    # source 1: short test summary
    srcs = []
    summ, in_summ = [], False
    verb = []
    head = []
    section = None
    for ln in region:
        if ln.startswith("="):
            if _PT_SUMMARY_HDR.match(ln):
                in_summ = True
                section = "summary"
                continue
            m = _PT_SECTION.match(ln)
            if m:
                in_summ = False
                section = m.group(1).strip()
                continue
        if in_summ:
            if ln.startswith("FAILED "):
                summ.append(("F", ln[7:].split(" - ", 1)[0].strip()))
            elif ln.startswith("ERROR "):
                summ.append(("E", ln[6:].split(" - ", 1)[0].strip()))
            continue
        m = _PT_VERBOSE.match(ln)
        if m:
            verb.append(("F" if m.group(2) == "FAILED" else "E", m.group(1).strip()))
            continue
        m = _PT_XDIST.match(ln)
        if m:
            verb.append(("F" if m.group(1) == "FAILED" else "E", m.group(2).strip()))
            continue
        if section in ("FAILURES", "ERRORS") and ln.startswith("_"):
            m = _PT_HEADER.match(ln)
            if m:
                name = m.group(1).strip()
                if section == "FAILURES":
                    head.append(("F", "::" + name))
                else:
                    mm = re.match(r"^ERROR (?:at (?:setup|teardown) of|collecting) (.+)$", name)
                    if mm:
                        nm = mm.group(1).strip()
                        head.append(("E", nm if name.startswith("ERROR collecting") else "::" + nm))
                    else:
                        head.append(("E", "::" + name))
    srcs = [summ, verb, head]
    for src in srcs:
        f = sum(1 for k, _ in src if k == "F")
        e = sum(1 for k, _ in src if k == "E")
        if src and f == nf and e == ne:
            return Outcome("pytest", True, tuple(sorted(set(src))), nf, ne)
    return Outcome("pytest", False, None, nf, ne)


def _ut_result(s: str):
    s = s.strip()
    if _UT_OK.match(s):
        return ("ok", {})
    m = _UT_FAILED.match(s)
    if m:
        c = {}
        for part in m.group(1).split(","):
            k, _, v = part.strip().partition("=")
            if v.isdigit():
                c[k.strip()] = int(v)
        return ("failed", c)
    return None


def _parse_unittest(lines: list[str]) -> Optional[Outcome]:
    rans = [i for i, ln in enumerate(lines) if ln.startswith("Ran ") and _UT_RAN.match(ln)]
    if not rans:
        return None
    ran = rans[-1]                              # last run in the output
    lo = rans[-2] + 1 if len(rans) > 1 else 0   # its region starts after the previous run
    # The result line normally follows "Ran ..."; stdout may interleave, so take the
    # first result line after it, else the last one between the previous run and it.
    res = None
    for ln in lines[ran + 1:]:
        res = _ut_result(ln)
        if res:
            break
    if res is None:
        for ln in reversed(lines[lo:ran]):
            res = _ut_result(ln)
            if res:
                break
    if res is None:
        return Outcome("unittest", False, None)
    nf = res[1].get("failures", 0)
    ne = res[1].get("errors", 0)
    if res[0] == "ok":
        return Outcome("unittest", True, tuple(), 0, 0)
    ids = []
    for ln in lines[lo:ran]:
        if ln.startswith(("FAIL: ", "ERROR: ")):
            m = _UT_HDR.match(ln)
            if m:
                name, where = m.group(2), m.group(3)
                tid = where if where.endswith("." + name) else f"{where}.{name}"
                ids.append(("F" if m.group(1) == "FAIL" else "E", tid))
    f = sum(1 for k, _ in ids if k == "F")
    e = sum(1 for k, _ in ids if k == "E")
    if (nf or ne) and f == nf and e == ne:
        return Outcome("unittest", True, tuple(sorted(set(ids))), nf, ne)
    return Outcome("unittest", False, None, nf, ne)


def parse_outcome(obs: Optional[str]) -> Outcome:
    if not obs:
        return Outcome(None, False, None)
    lines = obs.split("\n")
    o = _parse_pytest(lines)
    if o is not None:
        return o
    o = _parse_unittest(lines)
    if o is not None:
        return o
    return Outcome(None, False, None)


_EXC_LINE = re.compile(r"^((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*)(?::\s?(.*))?$")


def _norm_msg(msg: str) -> str:
    msg = re.sub(r"0x[0-9a-fA-F]+", "<addr>", msg)
    msg = re.sub(r"(?:/tmp|/var/folders|/private/var)/\S+", "<tmp>", msg)
    msg = re.sub(r"\bline \d+", "line N", msg)
    msg = re.sub(r"\d+(?:\.\d+)?", "N", msg)
    return msg.strip()[:200]


def script_signature(obs: Optional[str]) -> Optional[str]:
    """Exception type + normalized message of the last traceback (not used by the metric)."""
    if not obs:
        return None
    k = obs.rfind("Traceback (most recent call last):")
    if k < 0:
        return None
    for ln in obs[k:].split("\n")[1:]:
        if not ln.strip() or ln.startswith((" ", "\t")):
            continue
        m = _EXC_LINE.match(ln.rstrip())
        if m:
            return f"{m.group(1)}: {_norm_msg(m.group(2) or '')}"
        return None
    return None


# --------------------------------------------------------------------------
# 4. Per-trajectory analysis: checks and the fixed metric
# --------------------------------------------------------------------------

@dataclass
class Check:
    step: int
    kind: str
    scope: str
    fmt: Optional[str]
    fully_observed: bool
    fail_ids: Optional[tuple]
    script_sig: Optional[str]
    npr: bool = False            # fixed metric (11.6)
    sig_repeat: bool = False     # supplementary only: same scope, same non-empty script signature


def find_checks(steps: list[Step]) -> list[Check]:
    checks: list[Check] = []
    cwd = None
    for st in steps:
        c = detect_check(st.action, cwd)
        if c is not None:
            kind, scope = c
            o = parse_outcome(st.obs)
            sig = script_signature(st.obs) if kind == "script" else None
            checks.append(Check(st.idx, kind, scope, o.fmt, o.fully_observed, o.fail_ids, sig))
        if st.obs:
            m = None
            for m in _FOOTER_CWD.finditer(st.obs[-400:]):
                pass
            if m is not None:
                cwd = m.group(1).strip()
    # fixed metric: compare with the previous check of the same scope
    prev: dict = {}
    for c in checks:
        p = prev.get(c.scope)
        if p is not None:
            if (p.fully_observed and c.fully_observed and c.fail_ids
                    and c.fail_ids == p.fail_ids):
                c.npr = True
            if c.script_sig and p.script_sig and c.script_sig == p.script_sig:
                c.sig_repeat = True
        prev[c.scope] = c
    return checks


# --------------------------------------------------------------------------
# 5. Controllers
# --------------------------------------------------------------------------

# SWE-agent tool messages that play the role of OpenHands' ErrorObservation
# (errors the tool itself reports; a failing shell command is a normal output,
# as CmdOutputObservation is in OpenHands).
TOOL_ERROR_PREFIXES = (
    "Your proposed edit has introduced new syntax error",
    "Usage: ",
    "Error: ",
    "EXECUTION FAILED OR COMMAND MALFORMED",
    "No file open",
)


def is_error_obs(obs: Optional[str]) -> bool:
    return bool(obs) and obs.lstrip().startswith(TOOL_ERROR_PREFIXES)


def _is_edit(cmd: str) -> bool:
    return cmd.startswith("edit ") or cmd == "edit"


class ExactMatchDetector:
    """Port of OpenHands V0 StuckDetector.is_stuck (headless mode).

    Events: each step contributes Action then Observation (the issue text is a
    user MessageAction and is filtered out, as in OpenHands). Scenarios:
      1 same action and same observation, last 4 pairs;
      2 same action, last 3 observations are errors;
      3 agent monologue (MessageAction x3 with no observation between) - never
        fires on SWE-agent logs, every action gets an observation;
      4 alternating (A1,O1,A2,O2) pattern over the last 6 pairs;
      5 context-window condensation loop - no such events in SWE-agent logs.
    Equality (_eq_no_pid): SWE-agent `edit` maps to edit_file_by_replace (first
    3 lines of the code, more than 2 lines required, thought ignored).
    action_mode: "command" (thought ignored, primary) or "command+thought"
    (dataclass equality incl. thought, as for CmdRunAction).
    obs_mode: "text" (exact observation text, primary) or "loose" (shell
    commands compare command only, since SWE-agent logs carry no exit code).
    """

    def __init__(self, action_mode: str = "command", obs_mode: str = "text"):
        self.action_mode = action_mode
        self.obs_mode = obs_mode

    def act_eq(self, a: Step, b: Step) -> bool:
        ca, cb = a.action or "", b.action or ""
        if _is_edit(ca) and _is_edit(cb):
            la, lb = ca.split("\n"), cb.split("\n")
            return len(la) > 2 and la[:3] == lb[:3]
        if self.action_mode == "command+thought":
            return ca == cb and a.thought == b.thought
        return ca == cb

    def obs_eq(self, a: Step, b: Step) -> bool:
        if self.obs_mode == "loose":
            ca, cb = a.action or "", b.action or ""
            fa = ca.split(None, 1)[0] if ca.split() else ""
            fb = cb.split(None, 1)[0] if cb.split() else ""
            if fa not in SPECIAL_COMMANDS and fb not in SPECIAL_COMMANDS:
                return ca == cb
        return a.obs == b.obs

    def first_stop(self, steps: list[Step]) -> tuple[Optional[int], Optional[str]]:
        hist: list[Step] = []
        for st in steps:
            if st.obs is None:
                continue
            hist.append(st)
            if 2 * len(hist) < 3:
                continue
            if len(hist) >= 4:
                l4 = hist[-4:] [::-1]
                if all(self.act_eq(l4[0], s) for s in l4) and all(self.obs_eq(l4[0], s) for s in l4):
                    return st.idx, "repeating_action_observation"
            if len(hist) >= 3:
                l3 = hist[-3:] [::-1]
                if all(self.act_eq(l3[0], s) for s in l3) and all(is_error_obs(s.obs) for s in l3):
                    return st.idx, "repeating_action_error"
            if len(hist) >= 6:
                l6 = hist[-6:] [::-1]
                if (self.act_eq(l6[0], l6[2]) and self.act_eq(l6[0], l6[4])
                        and self.act_eq(l6[1], l6[3]) and self.act_eq(l6[1], l6[5])
                        and self.obs_eq(l6[0], l6[2]) and self.obs_eq(l6[0], l6[4])
                        and self.obs_eq(l6[1], l6[3]) and self.obs_eq(l6[1], l6[5])):
                    return st.idx, "repeating_action_observation_pattern"
        return None, None


def zero_budget_stop(checks: list[Check]) -> Optional[int]:
    for c in checks:
        if c.npr:
            return c.step
    return None


CONTROLLERS = {
    "a_exact": ExactMatchDetector("command", "text"),
    "a_exact_thought": ExactMatchDetector("command+thought", "text"),
    "a_exact_loose": ExactMatchDetector("command", "loose"),
}


# --------------------------------------------------------------------------
# 6. Driver
# --------------------------------------------------------------------------

def analyse_row(row: dict) -> dict:
    steps = to_steps(row["trajectory"])
    checks = find_checks(steps)
    stops = {}
    reasons = {}
    for name, det in CONTROLLERS.items():
        s, r = det.first_stop(steps)
        stops[name], reasons[name] = s, r
    stops["b_zero_budget"] = zero_budget_stop(checks)
    reasons["b_zero_budget"] = "first_no_progress_retry" if stops["b_zero_budget"] is not None else None
    return {
        "row_key": row["row_key"],
        "repo": row["repo"],
        "n_steps": len(steps),
        "last_step": len(steps) - 1,
        "checks": [
            {"step": c.step, "kind": c.kind, "scope": c.scope, "fmt": c.fmt,
             "fully_observed": c.fully_observed,
             "fail_ids": None if c.fail_ids is None else [list(x) for x in c.fail_ids],
             "script_sig": c.script_sig, "npr": c.npr, "sig_repeat": c.sig_repeat}
            for c in checks
        ],
        "stops": stops,
        "stop_reasons": reasons,
        "_step_chars": [len(s.thought) + len(s.action or "") + len(s.obs or "") for s in steps],
    }


def score(records: list[dict], targets: dict) -> dict:
    n = len(records)
    res_n = sum(1 for r in records if targets[r["row_key"]])
    unres_n = n - res_n
    kinds = collections.Counter()
    cov_any = cov_test = cov_full = cov_full_nonempty = 0
    unres_3same = unres_3same_test = 0
    npr_unres = npr_res = 0
    unres_with_npr = res_with_npr = 0
    sigrep_unres = 0
    fmt_counts = collections.Counter()
    repos = set()
    npr_by_repo = collections.Counter()
    res_npr_traj_by_repo = collections.Counter()
    for r in records:
        cs = r["checks"]
        tgt = targets[r["row_key"]]
        for c in cs:
            kinds[c["kind"]] += 1
            fmt_counts[(c["fmt"] or "none", c["fully_observed"])] += 1
        if cs:
            cov_any += 1
        if any(c["kind"] in TEST_KINDS or c["fmt"] for c in cs):
            cov_test += 1
        if any(c["fully_observed"] for c in cs):
            cov_full += 1
        if any(c["fully_observed"] and c["fail_ids"] for c in cs):
            cov_full_nonempty += 1
        n_npr = sum(1 for c in cs if c["npr"])
        repos.add(r["repo"])
        if tgt:
            npr_res += n_npr
            res_with_npr += n_npr > 0
            if n_npr:
                res_npr_traj_by_repo[r["repo"]] += 1
        else:
            npr_unres += n_npr
            if n_npr:
                npr_by_repo[r["repo"]] += n_npr
            unres_with_npr += n_npr > 0
            sc = collections.Counter(c["scope"] for c in cs)
            unres_3same += any(v >= 3 for v in sc.values())
            sct = collections.Counter(c["scope"] for c in cs if c["fully_observed"])
            unres_3same_test += any(v >= 3 for v in sct.values())
            sigrep_unres += sum(1 for c in cs if c["sig_repeat"])
    allowance = res_n // 200
    ctrl = {}
    for name in list(CONTROLLERS) + ["b_zero_budget"]:
        E = 0
        stopped_unres = stopped_res = false_stops = 0
        steps_after_unres = 0
        chars_after_unres = 0
        reasons = collections.Counter()
        for r in records:
            s = r["stops"] [name]
            if s is None:
                continue
            reasons[r["stop_reasons"] [name]] += 1
            if targets[r["row_key"]]:
                stopped_res += 1
                if s < r["last_step"]:
                    false_stops += 1
            else:
                stopped_unres += 1
                E += sum(1 for c in r["checks"] if c["npr"] and c["step"] > s)
                steps_after_unres += r["last_step"] - s
                chars_after_unres += sum(r["_step_chars"] [s + 1:])
        ctrl[name] = {
            "E_saved_npr_unresolved": E,
            "E_share_of_denominator": round(E / npr_unres, 6) if npr_unres else None,
            "stopped_unresolved": stopped_unres,
            "stopped_resolved": stopped_res,
            "false_stops": false_stops,
            "false_stop_rate": round(false_stops / res_n, 6) if res_n else None,
            "success_rate_drop_all_trajectories": round(false_stops / n, 6) if n else None,
            "steps_after_stop_unresolved": steps_after_unres,
            "chars_after_stop_unresolved": chars_after_unres,
            "stop_reasons": dict(reasons),
        }
    a, b = ctrl["a_exact"], ctrl["b_zero_budget"]
    verdict = {}
    for name in CONTROLLERS:
        Ea = ctrl[name] ["E_saved_npr_unresolved"]
        Eb = b["E_saved_npr_unresolved"]
        verdict[name] = {
            "E_a": Ea,
            "E_b": Eb,
            "b_reaches_2E": (Eb >= 2 * Ea) if Ea > 0 else None,
            "ratio_b_over_a": round(Eb / Ea, 4) if Ea > 0 else None,
            "count_difference_b_minus_a": Eb - Ea,
            "false_stops_a": ctrl[name] ["false_stops"],
            "false_stops_b": b["false_stops"],
            "net_false_stop_increase_b_minus_a": b["false_stops"] - ctrl[name] ["false_stops"],
            "allowance_floor_n_resolved_over_200": allowance,
            "b_within_allowance": (b["false_stops"] - ctrl[name] ["false_stops"]) <= allowance,
        }
    return {
        "n_trajectories": n,
        "n_resolved": res_n,
        "n_unresolved": unres_n,
        "check_kinds": dict(kinds.most_common()),
        "check_outcomes": {f"{k[0]}|fully_observed={k[1]}": v for k, v in sorted(fmt_counts.items())},
        "coverage": {
            "any_check": cov_any,
            "any_check_share": round(cov_any / n, 6),
            "test_check": cov_test,
            "test_check_share": round(cov_test / n, 6),
            "fully_observed_test_outcome": cov_full,
            "fully_observed_test_outcome_share": round(cov_full / n, 6),
            "fully_observed_nonempty_failing_set": cov_full_nonempty,
            "fully_observed_nonempty_failing_set_share": round(cov_full_nonempty / n, 6),
        },
        "opportunity": {
            "unresolved_with_3plus_checks_one_scope": unres_3same,
            "unresolved_with_3plus_fully_observed_test_checks_one_scope": unres_3same_test,
            "npr_total_unresolved_denominator": npr_unres,
            "unresolved_with_npr": unres_with_npr,
            "npr_total_resolved": npr_res,
            "resolved_with_npr": res_with_npr,
            "supplementary_script_signature_repeats_unresolved_not_in_metric": sigrep_unres,
            "repos_in_input": len(repos),
            "repos_with_unresolved_npr": len(npr_by_repo),
            "top5_repos_share_of_unresolved_npr": round(sum(v for _, v in npr_by_repo.most_common(5)) / npr_unres, 6) if npr_unres else None,
            "repos_with_resolved_npr_trajectories": len(res_npr_traj_by_repo),
            "max_resolved_npr_trajectories_in_one_repo": max(res_npr_traj_by_repo.values()) if res_npr_traj_by_repo else 0,
        },
        "controllers": ctrl,
        "verdict_b_vs_a": verdict,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--work", required=True, help="per-trajectory checks and stops (jsonl.gz)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(args.dev)
    records, targets = [], {}
    done = 0
    for batch in pf.iter_batches(batch_size=500, columns=["row_key", "repo", "target", "trajectory"]):
        for row in batch.to_pylist():
            targets[row["row_key"]] = bool(row["target"])  # scoring only
            records.append(analyse_row(row))
            done += 1
            if args.limit and done >= args.limit:
                break
        if args.limit and done >= args.limit:
            break
    result = score(records, targets)
    result["input"] = {"dev_parquet": args.dev, "rows_read": done}
    result["baseline_source"] = {
        "repo": "OpenHands/OpenHands on GitHub (formerly All-Hands-AI/OpenHands)",
        "file": "openhands/controller/stuck.py",
        "commit": "18365e0323d92421ed2cc0b0d80f117056250981",
        "note": "last commit with the V0 StuckDetector; removed in 180a35f013f7 (2026-04-24)",
    }
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    with gzip.open(args.work, "wt") as f:
        for r in records:
            r = dict(r)
            r["target_scoring_only"] = targets[r["row_key"]]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("n_trajectories", "n_resolved", "coverage", "opportunity")}, indent=1))
    for name, v in result["verdict_b_vs_a"].items():
        print(name, json.dumps(v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
