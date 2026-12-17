#!/usr/bin/env python3
"""Lane B2 (#2 Lean Pilot, part 2): read one OpenHands trajectory into the step structure that
the FROZEN SWE-agent reader (research/ideas/2/src/parse.py) produces, so that the frozen metric
(metric.py), the frozen gate (gate.py, Lean path in replay.py) and the StuckDetector port run
unchanged on nebius/SWE-rebench-openhands-trajectories (OpenHands v0.54.0, CodeAct function calls).

FORMAT ADAPTATION ONLY. No threshold, no tuning, no new rule of the metric or the gate: every
decision below maps an OpenHands convention onto the SWE-agent convention that the frozen code
already reads. The rules were fixed before the adapter was run on OH-dev (NOTES.md 16:47).

Input: the `trajectory` column of the OH parquet (ChatML messages: system, user, assistant with
`tool_calls`, tool with `tool_call_id`). Output: a list of frozen `parse.Step(idx, thought,
action, obs)`, plus per-step metadata used only for diagnostics.

Steps (frozen parse.to_steps: one agent action + the observation that follows it)
  * One step per tool call, in message order. thought = the assistant text (given to the first
    call of a message only, as OpenHands' response_to_actions does). obs = the content of the
    tool message with the same tool_call_id (None when there is none, e.g. `finish`).
  * An assistant message without a tool call is one step with action None and obs = the next
    message when it is a user message (OpenHands headless "Please continue ..."), exactly as
    parse.to_steps treats an SWE-agent message without an action block.
  * Other messages (system, the task, tool or user messages that answer no call) are not steps.

Action text
  * execute_bash: the command itself (stripped like parse.split_thought_action strips the block).
    cd_mode "footer" (default, declared before the run): a single leading `cd <dir> &&` is moved
    out of the command text. OpenHands models write the working directory into the command
    (96% of OH-dev bash calls start with `cd /workspace/<repo> &&`); SWE-agent shows it in the
    prompt footer `(Current directory: <dir>)`, which this adapter writes from OpenHands'
    `[Current working directory: ...]` line. `cd` prints nothing, so the remaining command's
    output is the whole output. cd_mode "keep" leaves the command untouched (reported as the
    strict variant; then a `cd X && python s.py` run is compound and never a complete script
    result under the frozen single-command rule).
    is_input=true (keys sent to a running process, not a new command): `is_input <json>`.
  * Every other tool call is never a check. It is written as `<word> <canonical JSON of the
    arguments>` on one line (keys sorted; `;`, `|`, `&` written as JSON \\u escapes, so the text
    has no shell separator and can never be split into a test or script segment):
      str_replace_editor view   -> `open ...`    (SWE-agent's file viewer; a special command)
      str_replace_editor create -> `create ...`  (special command)
      str_replace_editor str_replace / insert / undo_edit / other -> three lines
          `edit <path>` / `<command>` / `<canonical JSON>`: the frozen port compares two SWE-agent
          `edit` actions by their first three lines, so for OpenHands edits that comparison is
          the equality of the whole call, as OpenHands' own StuckDetector compares FileEditAction.
      finish -> `submit ...` (special command; no observation, as SWE-agent's final submit)
      think, task_tracker, any other tool -> `<tool name> ...` (not a runner, not special)

Observation text (only bash observations change, by appending SWE-agent's footer)
  * OpenHands ends a returned command with `[The command completed with exit code N.]`,
    `[Current working directory: D]`, `[Python interpreter: P]`, `[Command finished with exit
    code N]`. The content is kept verbatim and the adapter appends
        `\\nEXECUTION TIMED OUT`   when OpenHands reports a time-out (`[The command has no new
                                  output after N seconds...` or `[The command timed out after`),
        `\\n(Current directory: D)` when OpenHands reports D (parse reads the cwd from here),
        `\\nbash-$`                only when the command returned (`[Command finished with exit
                                  code N]` is the last line), the frozen metric's sign that the
                                  command returned (metric.script_output_fully_observed).
  * A tool-reported error (content starting with `ERROR:` and no command-completion line: the
    editor's "No replacement was performed", "Invalid `view_range`", bash "No previous running
    command") gets the prefix `Error: `, the SWE-agent tool-error prefix that parse.is_error_obs
    reads (the port's definition: errors the tool itself reports; a failing shell command stays a
    normal output).

Usage:
  from parse_oh import oh_to_steps, oh_row_to_replay_row, install
  steps = oh_to_steps(row["trajectory"])            # list[parse.Step]
  install()   # parse.to_steps (frozen module object, not the file) then also accepts OH messages,
              # so gate.analyse_row / replay.replay_row / metric.events_from_trajectory run as is
  ../.venv/bin/python -B -I src/parse_oh.py --selftest
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN_SRC = os.path.normpath(os.path.join(_HERE, "..", "..", "2", "src"))
for _p in (_HERE, FROZEN_SRC):
    if _p not in sys.path:          # python -I does not add the script dir
        sys.path.insert(0, _p)

import parse  # noqa: E402  (frozen, read-only)

ADAPTER_VERSION = "oh-reader-2026-12-17"
CD_MODES = ("footer", "keep")

_ORIG_TO_STEPS = parse.to_steps

# OpenHands v0.54 bash metadata (openhands/runtime/utils/bash.py, CmdOutputObservation.to_agent_observation)
_FINISHED = re.compile(r"\[Command finished with exit code (-?\d+)\]\s*$")
_CWD_LINE = re.compile(r"^\[Current working directory: (.*)\]\s*$", re.MULTILINE)
_SOFT_TIMEOUT = "[The command has no new output after "
_HARD_TIMEOUT = "[The command timed out after "
_NOT_EXECUTED = "is NOT executed. The previous command is still running"
_TRUNCATED = ("Observation truncated", "[Previous command outputs are truncated")
_LEADING_CD = re.compile(r"""^\s*cd\s+("[^"\n]*"|'[^'\n]*'|[^\s&;|<>()`$"']+)\s*&&\s*""")
_ESC = {";": "\\u003b", "|": "\\u007c", "&": "\\u0026"}
TOOL_ERROR_PREFIX = "Error: "        # one of parse.TOOL_ERROR_PREFIXES

assert TOOL_ERROR_PREFIX in parse.TOOL_ERROR_PREFIXES
for _w in ("open", "create", "edit", "submit"):
    assert _w in parse.SPECIAL_COMMANDS


def canon(args) -> str:
    """Canonical one-line JSON: sorted keys, no shell separator characters."""
    s = json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    for k, v in _ESC.items():
        s = s.replace(k, v)
    return s


@dataclass
class StepMeta:
    tool: Optional[str]                 # tool name, None for a message without a call
    editor_command: Optional[str] = None
    returned: Optional[bool] = None     # bash only: OpenHands printed the exit code
    exit_code: Optional[int] = None
    timed_out: bool = False
    not_executed: bool = False
    cwd: Optional[str] = None
    cd_target: Optional[str] = None     # the stripped leading `cd <dir>` (cd_mode footer)
    raw_command: Optional[str] = None
    tool_error: bool = False
    truncated: bool = False
    is_input: bool = False
    obs_link: str = "id"                # how the observation was found: id | none | user
    bad_arguments: bool = False


def _args(call: dict) -> tuple[dict, bool]:
    raw = (call.get("function") or {}).get("arguments")
    if isinstance(raw, dict):
        return raw, False
    try:
        a = json.loads(raw or "{}")
        return (a if isinstance(a, dict) else {"_value": a}), False
    except (ValueError, TypeError):
        return {"_raw_arguments": raw}, True


def strip_leading_cd(cmd: str) -> tuple[Optional[str], str]:
    m = _LEADING_CD.match(cmd)
    if not m:
        return None, cmd
    rest = cmd[m.end():]
    if not rest.strip():
        return None, cmd
    d = m.group(1)
    if len(d) >= 2 and d[0] == d[-1] and d[0] in "\"'":
        d = d[1:-1]
    return d, rest


def bash_obs(content: Optional[str], meta: StepMeta) -> Optional[str]:
    if content is None:
        return None
    m = _FINISHED.search(content)
    meta.returned = m is not None
    meta.exit_code = int(m.group(1)) if m else None
    tail = content[-1500:]
    cwds = _CWD_LINE.findall(tail)
    meta.cwd = cwds[-1].strip() if cwds else None
    meta.timed_out = (_SOFT_TIMEOUT in tail) or (_HARD_TIMEOUT in tail)
    meta.not_executed = _NOT_EXECUTED in tail
    meta.truncated = any(t in content for t in _TRUNCATED)
    if not meta.returned and content.lstrip().startswith("ERROR:"):
        meta.tool_error = True
        content = TOOL_ERROR_PREFIX + content
    out = content
    if meta.timed_out:
        out += "\nEXECUTION TIMED OUT"
    if meta.cwd:
        out += f"\n(Current directory: {meta.cwd})"
    if meta.returned:
        out += "\nbash-$"
    return out


def action_text(name: str, args: dict, meta: StepMeta, cd_mode: str) -> str:
    if name == "execute_bash":
        cmd = args.get("command")
        cmd = "" if cmd is None else str(cmd)
        meta.raw_command = cmd
        if str(args.get("is_input", "")).lower() == "true":
            meta.is_input = True
            return "is_input " + canon({"command": cmd})
        if cd_mode == "footer":
            d, rest = strip_leading_cd(cmd)
            if d is not None:
                meta.cd_target = d
                cmd = rest
        return cmd.strip()
    if name == "str_replace_editor":
        c = str(args.get("command"))
        meta.editor_command = c
        if c == "view":
            return "open " + canon(args)
        if c == "create":
            return "create " + canon(args)
        return f"edit {args.get('path')}\n{c}\n{canon(args)}"
    if name == "finish":
        return "submit " + canon(args)
    return f"{name} " + canon(args)


def oh_to_steps_meta(messages: list, cd_mode: str = "footer") -> tuple[list, list]:
    """OpenHands messages -> (list[parse.Step], list[StepMeta])."""
    if cd_mode not in CD_MODES:
        raise ValueError(cd_mode)
    results: dict = {}
    for m in messages:
        if m.get("role") == "tool" and m.get("tool_call_id") and m["tool_call_id"] not in results:
            results[m["tool_call_id"]] = m.get("content")
    steps: list = []
    metas: list = []
    n = len(messages)
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        thought = (m.get("content") or "").strip()
        calls = m.get("tool_calls") or []
        if not calls:
            meta = StepMeta(tool=None, obs_link="none")
            obs = None
            if i + 1 < n and messages[i + 1].get("role") == "user":
                obs = messages[i + 1].get("content") or ""
                meta.obs_link = "user"
            steps.append(parse.Step(len(steps), thought, None, obs))
            metas.append(meta)
            continue
        for j, call in enumerate(calls):
            name = (call.get("function") or {}).get("name") or "unknown"
            args, bad = _args(call)
            meta = StepMeta(tool=name, bad_arguments=bad)
            act = action_text(name, args, meta, cd_mode)
            cid = call.get("id")
            content = results.get(cid) if cid else None
            if content is None:
                meta.obs_link = "none"
            if name == "execute_bash":
                obs = bash_obs(content, meta)
            else:
                obs = content
                if content is not None and content.lstrip().startswith("ERROR:"):
                    meta.tool_error = True
                    obs = TOOL_ERROR_PREFIX + content
            steps.append(parse.Step(len(steps), thought if j == 0 else "", act, obs))
            metas.append(meta)
    return steps, metas


def oh_to_steps(messages: list, cd_mode: str = "footer") -> list:
    return oh_to_steps_meta(messages, cd_mode)[0]


def is_openhands(messages: list) -> bool:
    return any((m or {}).get("role") in ("assistant", "tool") for m in messages or [])


def oh_row_to_replay_row(row: dict) -> dict:
    """OH parquet row -> the row shape the frozen scripts read (row_key, repo, target, trajectory)."""
    return {"row_key": row["trajectory_id"], "repo": row["repo"],
            "target": row["resolved"], "trajectory": row["trajectory"]}


def install(cd_mode: str = "footer") -> None:
    """Make the frozen parse.to_steps also read OpenHands messages (SWE-agent messages go to the
    frozen function unchanged). Patches the imported module object only; no file is written."""
    def to_steps(trajectory: list):
        if is_openhands(trajectory):
            return oh_to_steps(trajectory, cd_mode)
        return _ORIG_TO_STEPS(trajectory)
    to_steps.__doc__ = f"frozen parse.to_steps + OpenHands reader ({ADAPTER_VERSION}, cd_mode={cd_mode})"
    parse.to_steps = to_steps


# --------------------------------------------------------------------------
# Self-test on a synthetic trajectory (no dataset needed)
# --------------------------------------------------------------------------

def _tc(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _bash_done(out, code, cwd="/workspace/r__r__1.0"):
    return (f"{out}\n[The command completed with exit code {code}.]\n[Current working directory: {cwd}]\n"
            f"[Python interpreter: /opt/conda/envs/testbed/bin/python]\n[Command finished with exit code {code}]")


def selftest() -> None:
    import metric  # noqa: E402  (frozen)
    import gate    # noqa: E402  (frozen)
    tb = 'Traceback (most recent call last):\n  File "/workspace/r__r__1.0/reproduce.py", line 3, in <module>\n    f()\nValueError: bad value'
    pyt = ("============================= test session starts ==============================\n"
           "collected 2 items\n\ntests/test_a.py F.                                                       [100%]\n\n"
           "=========================== short test summary info ============================\n"
           "FAILED tests/test_a.py::test_x - AssertionError\n========================= 1 failed, 1 passed in 0.10s =========================")
    R = "/workspace/r__r__1.0"
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    seq = [
        ("execute_bash", {"command": f"cd {R} && python reproduce.py"}, _bash_done(tb, 1)),
        ("execute_bash", {"command": f"cd {R} && python reproduce.py"}, _bash_done(tb, 1)),
        ("execute_bash", {"command": f"cd {R} && python reproduce.py | head -5"}, _bash_done(tb, 1)),
        ("execute_bash", {"command": f"cd {R} && python -m pytest tests/test_a.py -v"}, _bash_done(pyt, 1)),
        ("str_replace_editor", {"command": "str_replace", "path": f"{R}/a.py", "old_str": "x; y", "new_str": "python reproduce.py && pytest"},
         "ERROR:\nNo replacement was performed, old_str `x; y` did not appear verbatim in a.py."),
        ("think", {"thought": "next: python reproduce.py; pytest tests"}, "Your thought has been logged."),
        ("execute_bash", {"command": f"cd {R} && python -m pytest tests/test_a.py"}, _bash_done(pyt, 1)),
        ("execute_bash", {"command": f"cd {R} && python reproduce.py"},
         tb + "\n[The command has no new output after 30 seconds. You may wait longer ...]"),
        ("execute_bash", {"command": f"cd {R} && python reproduce.py"}, _bash_done(tb.replace("bad value", "other"), 1)),
    ]
    for k, (name, args, out) in enumerate(seq):
        msgs.append({"role": "assistant", "content": f"t{k}", "tool_calls": [_tc(f"c{k}", name, args)]})
        msgs.append({"role": "tool", "name": name, "tool_call_id": f"c{k}", "content": out})
    msgs.append({"role": "assistant", "content": "no call"})
    msgs.append({"role": "user", "content": "Please continue working on the task"})
    msgs.append({"role": "assistant", "content": "done", "tool_calls": [_tc("cf", "finish", {"message": "ok"})]})

    steps, metas = oh_to_steps_meta(msgs)
    assert len(steps) == len(seq) + 2, len(steps)
    assert steps[0].action == "python reproduce.py" and metas[0].cd_target == R
    assert steps[0].obs.endswith(f"\n(Current directory: {R})\nbash-$")
    assert metric.script_output_fully_observed(steps[0].action, steps[0].obs)
    assert not metric.script_output_fully_observed(steps[2].action, steps[2].obs)       # pipe
    assert steps[4].action.startswith(f"edit {R}/a.py\nstr_replace\n") and steps[4].action.count("\n") == 2
    assert parse.is_error_obs(steps[4].obs) and metas[4].tool_error
    assert parse.detect_check(steps[4].action, R) is None and parse.detect_check(steps[5].action, R) is None
    assert "EXECUTION TIMED OUT" in steps[7].obs and not steps[7].obs.rstrip().endswith("bash-$")
    assert steps[9].action is None and steps[9].obs.startswith("Please continue")
    assert steps[10].action.startswith("submit ") and steps[10].obs is None
    ev = metric.events(steps)
    assert ev == [{"step_index": 1, "kind": "M2", "scope": "script|reproduce.py"},
                  {"step_index": 6, "kind": "M1", "scope": "pytest|tests/test_a.py"}], ev
    det = metric.check_details(steps)
    assert [d["step_index"] for d in det] == [0, 1, 2, 3, 6, 7, 8]
    assert det[0] ["m2_line"] == "ValueError: bad value" and det[5] ["script_fully_observed"] is False
    # the frozen gate, the primary operating point, end to end
    prim = gate.CONFIG_BY_NAME["ident_k2_job_raw"]
    rec = gate.analyse_steps(steps, [prim])
    assert rec["events"] == [[1, "M2"], [6, "M1"]]
    # keep mode: the compound `cd && python` run is never a complete script result
    ev_keep = metric.events(oh_to_steps(msgs, "keep"))
    assert ev_keep == [{"step_index": 6, "kind": "M1", "scope": "pytest|tests/test_a.py"}], ev_keep
    # install(): the frozen to_steps keeps SWE-agent messages, reads OpenHands messages
    install()
    swe = [{"role": "ai", "text": "x\n```\npython reproduce.py\n```"}, {"role": "user", "text": "out\nbash-$"}]
    assert parse.to_steps(swe) == _ORIG_TO_STEPS(swe)
    assert parse.to_steps(msgs) == steps
    assert metric.events_from_trajectory(msgs) == ev
    parse.to_steps = _ORIG_TO_STEPS
    print("selftest ok", ev, "stops:", rec["stops"])


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
