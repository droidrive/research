# Lean Pilot: stopping an AI coding agent that keeps re-running the same failing check

We are building a small controller for AI coding agents such as SWE-agent, OpenHands and Codex. It watches the checks the agent runs while it fixes a bug (`pytest`, `python -m unittest`, or a script like `python reproduce.py`), and after each check it says whether the agent should keep going, change its plan, or stop and hand the task to a person.

The reason is a pattern that is easy to find in agent logs. The agent edits a file, runs `python reproduce.py`, and gets `TypeError: can only concatenate str (not "int") to str`. It edits the file again, runs the script again, and gets the same `TypeError`, character for character. Every round costs time and tokens, and it can go on for a long time: in the dev half of the data below, one run has 70 re-runs that each failed exactly as the run before. Loop detectors such as OpenHands' StuckDetector (the one we tested) look for the same action several times in a row, with the same observation or with an error each time. In an edit-run loop the actions are not the same (every edit is a little different, and there is an edit between every two runs), so a detector of this kind can miss the loop: StuckDetector stopped 17.6% of these repeated failures on the test half of the data below. The version we tested is OpenHands' V0 StuckDetector (`openhands/controller/stuck.py` at commit `18365e0`, the last commit before it was removed together with the V0 controller in `180a35f`, 2026-04-24), which we re-implemented for SWE-agent's logs.

So we looked only at the results of the checks. Issue #2 of our idea tracker (an internal design note; "the issue" below) already had a decision rule for this, written in Lean 4 with proofs (`gate` in `2/lean/Progress.lean`). It compares the failures of a check, given as a list of IDs, with those of the previous run of the same check. The adapter we wrote for this work fills that list with the failing test IDs or, for a script, with the last line of its traceback (the last line is our choice; the issue does not say how to name a script's failure). If the failures strictly shrank, the agent continues. Otherwise the agent uses one "change plan" credit, and when the credits are used up, the controller stops the task and hands it to a person. We replayed this rule, and a variant of it, on 20,010 recorded SWE-agent runs, and compared them with StuckDetector on the same runs. On the half of the runs we had kept sealed, the variant stopped 3.28 times as many repeated failures as StuckDetector (3,802 against 1,160), and stopped about as many resolved runs by mistake (37 against 44 of 1,501; a difference this small is within chance). StuckDetector does better on another count: it stops more of the unresolved runs (1,443 against 619) and cuts off more steps after its stops (37,986 against 13,950 steps). The two mostly stop different runs: of the unresolved runs, 142 were stopped by both, 1,301 by StuckDetector only and 477 by the variant only. Later the same day we replayed the frozen controllers once on two more sealed sets. On 14,073 new SWE-agent runs the variant again stopped 2.91 times as many repeated failures as StuckDetector, with no more false stops (58 against 73). On 53,656 runs of another agent, OpenHands, it stopped 292 resolved runs by mistake, over our limit of 193 (StuckDetector: 64), while the issue's gate as written stayed within it. An improvement chosen on dev gained little (section "Confirmation on new data and a second agent"). The details, and what this replay cannot tell, follow.

## What we did

1. **Data.** nebius/SWE-agent-trajectories on Hugging Face (CC-BY-4.0, revision `68195a1450865274106246d0d0296a1d6807b88e`), the first 3 of its 12 parquet shards: 20,010 runs of SWE-agent on 517 Python repositories, each labelled with whether the final patch resolved the issue. We split them by repository into a dev half (9,979 runs, 255 repositories) and a test half (10,031 runs, 262 repositories). No repository, and so no issue, is on both sides. The test half was sealed in a separate folder and was not opened during development.

2. **A fixed measure, written before the controllers' settings were chosen.** We count a *repeated failure* when the agent re-runs the same check and it fails exactly as on the previous run of that check:
   - **M1**: a test run (pytest, unittest) whose set of failing test IDs is the same non-empty set as last time;
   - **M2**: a script run (`python reproduce.py` and the like) whose last traceback line (`TypeError: ...`) is the same text, character for character, as last time.

   Outputs that were cut off (time-outs, pipes, redirects) are not counted. The measure is its own script (`2/src/metric.py`, version `m1m2-2026-12-17`); it does not know which controller is running and counts the same way for all of them. Our controllers, however, read the same check results that the measure counts (the same failing test IDs, the same last exception line), so they are built to score well on it and StuckDetector is not. That is why the table also shows false stops and the steps left after each stop. We started with M1 alone (the issue's wording), but this agent runs `python reproduce.py` far more often than pytest, so M1 alone was too rare to measure; M2 was added before any controller setting was chosen. In the unresolved runs of the test half there are 6,583 repeated failures (607 M1, 5,976 M2).

3. **The comparator.** StuckDetector (a) is our port of OpenHands' V0 StuckDetector at commit `18365e0` (`ExactMatchDetector` in `2/src/parse.py`): the same action and observation 4 times in a row, the same action 3 times in a row with an error each time, or two action-observation pairs alternating 3 times. SWE-agent's logs differ from OpenHands' events, so two things are substituted (both in `2/src/parse.py`): the logs carry no exit code, so the full observation text stands in for OpenHands' "command + exit code"; and SWE-agent's own tool errors (an `edit` the editor rejects for a syntax error, `Usage:`, `Error:` and the like) count as OpenHands' `ErrorObservation`. (a'') compares shell results by command only, as a sensitivity check.

4. **What we score.** *E* is the number of repeated failures in unresolved runs that came **after** the controller stopped the run (the repeat that triggered the stop is not counted). A *false stop* is a run that was resolved in the end but that the controller stopped before its last step. *Steps and tokens after the stop* are what was left of the unresolved runs after the stop (tokens estimated as characters / 4): what a stop could have saved, not a measured saving.

5. **Choosing the setting, on dev only.** The rule for choosing was fixed first: among the settings whose false stops on dev are at most StuckDetector's plus floor(resolved runs / 200), that is, at most 0.5 points more of the resolved runs (the 0.5 follows the issue's limit of a 0.5-point drop in success rate), take the one with the largest E. The range first declared for the issue's gate (0 to 3 credits per task) had no setting within this limit, so we widened it to 0 to 7, still on dev only. The issue's gate as written needed 6 credits per task to stay within that limit, and then stopped 1.88 times StuckDetector's repeated failures on dev (3,305 against 1,762), short of the 2x we had set as the day's target. On dev we also looked at the calls where the issue's gate used a credit or stopped the run. In many of them the failure had *changed* since the previous run of the check without strictly shrinking (a different exception, or a different set of failing tests): 63.2% of those calls (800 of 1,265) in runs that ended resolved, against 55.8% (4,950 of 8,871) in runs that did not. From this we formed a hypothesis: a changed failure is more often a step toward a fix than an identical one, so it should not use up a credit. It was a hypothesis, not a finding: the evidence is only a difference in shares, and most of the calls with a changed failure (4,950 of 5,750) were in runs that were never resolved. To test it we added a variant: only an identical failure uses a credit; a changed failure is `explore` and uses none. **This variant was added after looking at the dev numbers**, so its dev numbers carry a selection advantage; the check of the hypothesis is the sealed test half (step 6 and the results below). Over all 28 settings (16 of the issue's gate, 12 of the variant), 14 stayed within the limit on dev, and the rule picked the variant with 2 credits per task (`ident_k2_job_raw`, the primary): the third time a check fails exactly as on its previous run (counted over the whole task), the task stops. The issue's gate as written with 6 credits (`gate_k6_job_raw`) is kept as the secondary. The step cap of 42 is the earliest cap that stays within the same limit on dev.

6. **Freeze, then one test run.** The code, the two settings and the Lean file were frozen by SHA-256 (`2/out/FREEZE.json`, `105a7b27aa420c34…`). A separate worker that had not built the controller then replayed the sealed test half once (2026-12-17T13:41:37+09:00 to 2026-12-17T13:42:20+09:00), all six controllers in one pass. In that run the Lean executable (`lean --run 2/lean/Gate.lean`, through its input loop `RepairIO.controllerLoop`) made the stop decisions of the primary and the secondary (18,912 and 18,297 decisions); the Python mirror, run alongside, agreed on every call (0 mismatches).

## What happened (test half, run once)

| Controller | Repeated failures stopped (E) | Share of all 6,583 | Ratio to (a) | False stops (of 1,501 resolved runs) | Within 51 | Steps after stop (unresolved runs) | Est. tokens after stop |
|---|---:|---:|---:|---:|---|---:|---:|
| **Primary** `ident_k2_job_raw`: only an identical failure uses a credit, 2 credits per task (Lean decides) | 3,802 | 57.8% | 3.28 | 37 (2.47%) | yes | 13,950 | 6,342,167 |
| Secondary `gate_k6_job_raw`: the gate of issue #2 as written, 6 credits per task (Lean decides) | 2,921 | 44.4% | 2.52 | 38 (2.53%) | yes | 14,067 | 5,370,161 |
| StuckDetector (a), the baseline, ported from OpenHands V0 (`18365e0`). Most of its stops come from the rule "the same action 3 times in a row, each time with an error" (on dev, 796 of 1,311) | 1,160 | 17.6% | 1.00 | 44 (2.93%) | (baseline) | 37,986 | 19,427,248 |
| StuckDetector (a''), sensitivity: shell results compared by command only | 1,231 | 18.7% | 1.06 | 47 (3.13%) | yes | 50,983 | 20,945,751 |
| Step cap only: stop after step 42 (cap chosen on dev) | 1,567 | 23.8% | 1.35 | 52 (3.46%) | **no** | 54,553 | 11,106,393 |
| No control | 0 | 0.0% | 0.00 | 0 (0.00%) | yes | 0 | 0 |

*E* and its share: repeated failures (M1 + M2) in unresolved runs after the stop, out of all 6,583. *Within 51*: false stops at most StuckDetector's 44 plus floor(1,501 / 200) = 7. Steps and tokens after the stop: unresolved runs only; tokens are characters / 4; an estimate of what a stop could save, not a measured saving. Percentages are computed from the counts. Table generated by a script from `2/out/test/REPLAY_test.json`, and recounted from the per-run file of the test run (not published; see Files).

- The primary stopped 3,802 of the 6,583 repeated failures (57.8%), 3.28 times StuckDetector's 1,160, and stopped 37 of the 1,501 resolved runs early (2.47%), against StuckDetector's 44 (2.93%). That difference in false stops is within chance: 7 resolved runs were stopped early by both, 30 by the primary only and 37 by StuckDetector only (exact McNemar test, p = 0.46). The target set before the test run was at least twice StuckDetector's E (2,320) with at most 51 false stops. Both the primary and the secondary meet it (the secondary: 2,921, 2.52x, 38 false stops). Against the sensitivity version (a'') the primary's ratio is 3.09.
- This is also the check of the hypothesis behind the variant (step 5). The variant (the primary) stopped more repeated failures than the issue's gate as written (the secondary), 3,802 against 2,921, with about the same false stops (37 against 38). That fits the hypothesis. The two also differ in their number of credits (2 against 6, each chosen on dev by the same rule), so this result does not separate the reasons for the difference.
- The ratio is higher than on dev (2.37x there). The primary stopped about the same share of repeated failures on both halves (58.0% on dev, 57.8% on test), while StuckDetector stopped a smaller share on test (24.5% on dev, 17.6% on test).
- The cost on resolved runs: the primary sent at least one plan-change message in 167 of the 1,501 resolved runs (11.1%), the secondary in 313 (20.9%). In a replay the message changes nothing; in a live run it might help or get in the way.
- Where StuckDetector does better: it cuts off more steps after its stops, 37,986 against the primary's 13,950 (about 19,427,248 against 6,342,167 tokens), and it stops more unresolved runs (1,443 against 619). The two stop mostly different runs: of the unresolved runs, 142 were stopped by both, 1,301 by StuckDetector only and 477 by the primary only. On dev, 796 of StuckDetector's 1,311 stops came from its rule "the same action three times in a row, each time with an error", such as an `edit` that the editor rejects with a syntax error. The primary watches only the results of tests and scripts, not edits.
- The step cap alone has 52 false stops on the test half, over the limit of 51.
- Concentration: 8.6% of the primary's E comes from one repository (`iterative__dvc`), 27.1% from the top five.

## What Lean proves, and what it does not

`2/lean/Gate.lean` contains the gate of issue #2 byte for byte (`Repair.gate` and its three theorems, rebuilt with the original proofs), the secondary's controller (`Pilot`) and the primary's (`Ident`). Lean 4.19.0, no `sorry`; the axioms are `propext` and `Quot.sound` (and `Classical.choice` for the issue's `bounded`).

Proven:

- **`done` is sound.** The gate answers `done` if and only if the results are fresh, the failure set is empty and the final check passed (`Repair.sound` from the issue; `Ident.sound` for the variant).
- **Identical failures never continue.** For the issue's gate, as the issue states it: when the results are fresh, the final check has not passed and the failure set is the same as last time, the gate never answers `continueWork` (`Repair.identical`). For the variant, more generally: with the same failure set as last time, whatever the other inputs, it answers neither `continueWork` nor `explore` (`Ident.identical`).
- **The plan-change bound holds for the Lean controller written as a function.** `Pilot.run` and `Ident.run` take one task's checks in order and keep the credits; for any sequence of checks they send at most k plan changes per task: at most 6 for the secondary, 2 for the primary (`Pilot.changePlans_le_credits`, `Ident.changePlans_le_credits`). The issue proved its bound on an abstract trace and listed the link to a running controller as future work; these theorems make that link for `run`, not for the loop that made the test decisions (next list). The variant also only plans a change with a credit left and an identical failure set (`Ident.gate_changePlan`). In the test run, the most plan changes in any one run were 2 for the primary and 6 for the secondary.

Not proven:

- that the loop that made the test decisions computes the same as `run`. That loop (`RepairIO.controllerLoop` in `2/lean/Gate.lean`) reads the JSON lines, starts fresh credits at each new run and calls the same `step` function as `run`, but no proof links the two. In the test run its decisions agreed with the Python controller on every call;
- that `pilot.py` decides as the Lean controller does. It is a Python mirror, checked by tests (random inputs against the replay's gates and against the Lean controller), not proven;
- what is done with incomplete outputs. The issue's gate answers `review` for a result that is not fresh (`if !fresh then review`, as in the fifth of the issue's six logged examples). The replay and `pilot.py` never pass such outputs to the gate: they skip them, and `pilot.py` answers `continue`. The proofs say nothing about this skipping;
- that a real agent follows the decisions (in a replay nothing acts on them);
- that the inputs are parsed correctly: which commands are checks, which tests failed, which line is the last exception line. That is ordinary Python (`2/src/parse.py`, `2/src/metric.py`), checked by tests and two audits, not by Lean;
- that a plan change helps the agent;
- in this replay the "final check" is the clean re-run itself, not a separate independent check.

## Confirmation on new data and a second agent

Later the same day we replayed the frozen controllers on two more sealed sets, on which nothing had been chosen, and tested one improvement chosen on dev only. The code, the three settings and both Lean files were first frozen by SHA-256 (`2b/out/FREEZE2.json`, `ca2f4865d29c1ad5…`, 25 files). A separate worker that had not built the controllers then opened each set once (2026-12-17T18:04:20+09:00 to 2026-12-17T18:44:42+09:00), and one pass produced all rows of its table. The files of this part are in `2b/`.

**The two sets.**

- **T2: more SWE-agent runs.** The next three shards of the same dataset (`train-00003` to `train-00005`), keeping only the runs on repositories outside the dev half above: 14,073 runs (1,826 resolved) on 416 repositories. 102 of these repositories (5,578 runs) were also in the first test half, on which nothing was chosen; the other 314 (8,495 runs) are new. No issue is in both.
- **T3: another agent, OpenHands.** nebius/SWE-rebench-openhands-trajectories on Hugging Face (CC-BY-4.0, revision `35455389ab51bf5e2306bfd436ef72d0f98bf882`): runs of the OpenHands agent, which has its own tools and log format. We split it by repository into a dev part (13,418 runs), used only to adapt our reader to OpenHands' logs, and the sealed part T3: 53,656 runs (25,902 resolved) on 1,407 repositories. No setting was chosen on OpenHands runs. Every controller keeps the setting chosen on the SWE-agent dev half, the step cap of 42 included.

**One improvement, chosen on dev only.** The weak point above is that StuckDetector cuts off more steps after its stops. Before the new sets were opened, we fixed a rule for choosing an improved setting on the SWE-agent dev half: among the settings whose false stops stay within StuckDetector's plus floor(resolved runs / 200) and whose E is at least the primary's, take the one that leaves the most steps after its stops in unresolved runs. Of 18 candidates, 16 added StuckDetector's own rules as a second, separate trigger; none of these stayed within the false-stop limit on dev. One candidate met both conditions and became the improved version, `ident_k2_job_norm2`: the primary with one change. Before a script's last exception line is compared with the previous one, memory addresses (such as `0x7f…`), file paths and numbers in it are replaced, so the same error with another temporary file name counts as the same failure. The replacement also merges some lines in which the agent had changed its input (another ID, another path). On dev it merged 115 re-runs in unresolved runs and 39 in resolved runs. The gain on dev was small: 15,453 steps after its stops against the primary's 15,247 (StuckDetector: 32,755), E 4,185 against 4,177, false stops 55 against 52 (limit 60). The goal set for it before the tests, at least as many steps after its stops as StuckDetector, was not reached even on dev (0.47 times StuckDetector's).

**The lines** were fixed before the tests and are computed on each set as in the first part: false stops at most StuckDetector's plus floor(resolved runs / 200), and an E at least twice StuckDetector's.

### T2: more SWE-agent runs (run once)

| Controller | Repeated failures stopped (E) | Share of all 9,019 | Ratio to (a) | False stops (of 1,826 resolved runs) | Within 82 | Steps after stop (unresolved runs; ratio to (a)) | Est. tokens after stop |
|---|---:|---:|---:|---:|---|---:|---:|
| **Primary** `ident_k2_job_raw` (frozen in the first part; Lean decides) | 5,360 | 59.4% | 2.91 | 58 (3.18%) | yes | 19,603 (0.40) | 8,357,078 |
| Secondary `gate_k6_job_raw` (frozen in the first part; Lean decides) | 4,245 | 47.1% | 2.31 | 53 (2.90%) | yes | 20,315 (0.42) | 7,205,680 |
| **Improved** `ident_k2_job_norm2`: the primary, with the exception line normalized (chosen on dev; Lean decides) | 5,382 | 59.7% | 2.93 | 62 (3.40%) | yes | 20,264 (0.41) | 8,606,644 |
| StuckDetector (a), the baseline | 1,839 | 20.4% | 1.00 | 73 (4.00%) | (baseline) | 48,890 (1.00) | 25,709,229 |
| StuckDetector (a''), sensitivity: shell results compared by command only | 1,955 | 21.7% | 1.06 | 78 (4.27%) | yes | 63,997 (1.31) | 27,681,792 |
| Step cap only: stop after step 42 (chosen on SWE-agent's dev half) | 2,565 | 28.4% | 1.39 | 74 (4.05%) | yes | 75,673 (1.55) | 15,039,604 |
| No control | 0 | 0.0% | 0.00 | 0 (0.00%) | yes | 0 (0.00) | 0 |

### T3: OpenHands runs (run once)

| Controller | Repeated failures stopped (E) | Share of all 7,057 | Ratio to (a) | False stops (of 25,902 resolved runs) | Within 193 | Steps after stop (unresolved runs; ratio to (a)) | Est. tokens after stop |
|---|---:|---:|---:|---:|---|---:|---:|
| **Primary** `ident_k2_job_raw` (frozen in the first part; Lean decides) | 597 | 8.5% | 42.64 | 292 (1.13%) | **no** | 12,698 (3.48) | 12,126,000 |
| Secondary `gate_k6_job_raw` (frozen in the first part; Lean decides) | 198 | 2.8% | 14.14 | 71 (0.27%) | yes | 3,224 (0.88) | 3,101,960 |
| **Improved** `ident_k2_job_norm2`: the primary, with the exception line normalized (chosen on dev; Lean decides) | 608 | 8.6% | 43.43 | 307 (1.19%) | **no** | 13,615 (3.73) | 13,007,978 |
| StuckDetector (a), the baseline | 14 | 0.2% | 1.00 | 64 (0.25%) | (baseline) | 3,648 (1.00) | 2,936,381 |
| StuckDetector (a''), sensitivity: shell results compared by command only | 14 | 0.2% | 1.00 | 70 (0.27%) | yes | 3,662 (1.00) | 2,952,853 |
| Step cap only: stop after step 42 (chosen on SWE-agent's dev half) | 5,150 | 73.0% | 367.86 | 21,789 (84.12%) | **no** | 738,511 (202.44) | 648,182,207 |
| No control | 0 | 0.0% | 0.00 | 0 (0.00%) | yes | 0 (0.00) | 0 |

The columns are those of the first table; *Steps after stop* also gives the ratio to StuckDetector (a). Percentages and ratios are computed from the counts. Tables generated by a script from `2b/out/test/REPLAY2_t2.json` and `REPLAY2_t3.json`, and recounted from the per-run files of the two test runs (not published; see Files).

- **On new SWE-agent runs (T2), both frozen settings pass again.** The primary stopped 5,360 repeated failures, 2.91 times StuckDetector's 1,839 (line: 3,678), with 58 false stops against StuckDetector's 73 (limit 82). Of the resolved runs, 14 were stopped early by both, 44 by the primary only and 59 by StuckDetector only (exact McNemar test, p = 0.17; a recount after the test). The secondary passes too (2.31x, 53 false stops). As in the first part, StuckDetector cuts off more steps after its stops (48,890 against the primary's 19,603).
- **On OpenHands runs (T3), the primary fails: it stops too many runs that end resolved.** It stopped 292 of the 25,902 resolved runs early (1.13%), over the limit of 193. StuckDetector stopped 64; 0 resolved runs were stopped early by both (exact McNemar test, p < 0.01; a recount after the test). The primary's ratio of 42.64 means little: StuckDetector stopped only 14 repeated failures on these runs, so the 2x line (28) is a low bar. The secondary, the issue's gate with 6 credits, stays within the limit (71 false stops) and stops 198 repeated failures (14.14x). Without the 10,389 T3 runs on repositories that are also in the first part's dev half (recorded with the other agent), the primary still has 235 false stops against a limit of 156 (a recount, not a line fixed before the test).
- **The improved version does not replace the primary.** On T2 it passes the same lines (2.93x, 62 false stops), but its differences from the primary are small (steps after its stops +661, E +22, false stops +4), and it leaves 0.41 times StuckDetector's steps after its stops (20,264 against 48,890): its goal is not reached. On T3 it leaves more steps after its stops than StuckDetector (13,615 against 3,648), but with 307 false stops, over the limit, so this does not count. `pilot.py` keeps the primary and the secondary only.
- **Why StuckDetector looks so weak on OpenHands runs.** OpenHands' own StuckDetector was running when these runs were recorded, so loops it catches were already cut short in the data (in the OpenHands dev part, 61 of 13,418 runs end with its `AgentStuckInLoopError`, and 1,006 stop at OpenHands' iteration limit). The last call of each recorded run also has no observation, so our port cannot stop there. Both push StuckDetector's E and its steps after stop down. On T3 the fair comparison is the false stops.
- **The step cap was not fitted to OpenHands.** Stopping after step 42, chosen on SWE-agent's dev half, stops 84.12% of the resolved OpenHands runs early.
- **Lean made the decisions.** In both test runs the Lean executables decided the primary and the secondary (`2/lean/Gate.lean`) and the improved version (`2b/lean/Pilot2.lean`): 71,107 decisions on T2 and 707,856 on T3, with 0 differences from the Python controllers run alongside.

**What Lean proves for the improved version, and what it does not.** `2b/lean/Pilot2.lean` repeats the first 457 lines of `2/lean/Gate.lean` byte for byte and adds the controller `Pilot2`, which can also count StuckDetector's firings (switched off in the improved version). Lean 4.19.0, no `sorry`; the axioms are `propext` and `Quot.sound`, and also `Classical.choice` for `run_sdOff_eq_ident`, as for the issue's `bounded`. Proven:

- **It is the primary's controller, fed with other IDs.** With StuckDetector's firings switched off, `Pilot2` gives the same answers, credits and stops as the primary's frozen `Ident.step` (`step_sdOff_eq_ident`, `run_sdOff_eq_ident`). The improved version is the primary's controller run on the replaced failure IDs.
- **`done` is still sound** (`done_sound`, from `Ident.sound`), and the improved version sends at most 2 plan changes per task, counted over any sequence of checks (`operatingPoint_changePlans`).
- **Exactly when it stops.** Under the input conditions the Python side guarantees (`Contract` in `2b/lean/Pilot2.lean`), a run stops at a check if and only if that check fails with the same non-empty failure set as the previous run of the check and the task's 2 plan changes have all been sent (`stop_iff`; with StuckDetector's firings switched on, it also stops at the R-th firing).

Not proven:

- that replacing addresses, paths and numbers is right, or merges only the same failure. It is Python (`2b/src/controller2.py`), and, as said above, it also merges some failures in which the agent had changed its input;
- that the loop that made the test decisions (`Pilot2IO.loop`) computes the same as `Pilot2.run`, as with `RepairIO.controllerLoop` above. In both test runs its decisions agreed with Python's on every call;
- that the inputs are parsed correctly. For OpenHands runs the reader is new (`2b/src/parse_oh.py`), adapted on the OpenHands dev part only;
- that a real agent is helped by the decisions.

## Limits

- **Replay only.** No agent was run live. Whether a plan-change message helps or hurts, the success rate after handing a task to a person, and the tokens really saved are not measured. The issue's third target (30% lower 95th-percentile completion time) is not measured either.
- **StuckDetector cuts off more steps after its stops, and we have not measured the two together.** StuckDetector stops more of the unresolved runs (1,443 against 619, with 142 stopped by both), mostly in a different loop (such as an `edit` the editor rejects again and again), and so cuts off more steps after its stops (37,986 against 13,950; a replay estimate, not a measured saving). We did not choose or test a combination of the two on dev. As a warning only, recounted after the test run from its per-run file: stopping each run at whichever of the two stops first would have stopped 74 resolved runs early (4.93%), over the limit of 51, and added only 109 repeated failures to the primary's 3,802 (the secondary with StuckDetector: 75 false stops). Running both would need its own setting, chosen on dev.
- **The issue's target of 80% fewer no-progress retries cannot be reached by this kind of detector.** A detector that must see one repeated failure before it acts cannot stop that first repeat, so on the test half it can stop at most 79.8% of the repeated failures (dev: 79.2%). The primary stops 57.8%.
- **One dataset, one agent family.** SWE-agent with Llama-based models (mostly the 70B one), Python repositories, the first 3 of 12 shards. Other agents (OpenHands, Codex and others) run tests differently and may loop differently. The section "Confirmation on new data and a second agent" adds three more shards and one other agent, OpenHands, on which the primary stopped too many resolved runs; the settings were not chosen on OpenHands runs, and other agents, such as Codex, remain untested.
- **Our controllers watch the signal the measure counts.** A large E is expected for them; the fair comparisons are the false stops and the steps after the stop.
- **Exact repeats only.** Both the measure and the primary look at exact repeats. A loop that alternates between two failures (A, B, A, B) is neither counted nor stopped, and two wordings of the same failure count as different (the improved version in the section above only replaces addresses, paths and numbers in the exception line). The comparison is "the same check result" (ours) against "the same action and observation" (StuckDetector).
- **The variant was added after looking at dev.** The test half was used once, for both the primary and the secondary, after the freeze.

## Use it

`pilot.py` is one file with no dependencies. Feed it every check in order; it answers `continue`, `explore`, `changePlan`, `review` or `done`. Not every answer comes from the gate. The first result of a check is only its baseline, and an incomplete output (time-out, cut by a pipe, redirected) is skipped, as in the replay; both answer `continue` without calling the gate. (The issue's gate itself would answer `review` for an incomplete result.) Every other check is a gate call, decided by a Python mirror of the two Lean gates. `lean_check()` sends the gate calls to the Lean executable and compares its decisions with the mirror's; in the example below, 7 of the 10 checks are gate calls, and the other 3 (2 first results, 1 time-out) never reach Lean.

```python
from pilot import Pilot

pilot = Pilot()                      # primary: identical failures use a credit, 2 per task
for run in agent_checks():           # your harness: one item per test or script run
    d = pilot.check(run.scope, failing=run.failing_tests,      # or exception=run.last_line
                    fresh=run.output_complete)
    if d.action == "changePlan":
        agent.say("This check failed exactly as last time. Try a different approach.")
    elif d.action == "review":
        agent.stop(); hand_to_person(run)                      # credits used up
        break
```

The bundled synthetic example (made up, not from the dataset) has two tasks. In `fix-sum` the agent edits `utils.py` and re-runs `python reproduce.py`; in `fix-dates` it edits `dates.py` and re-runs `pytest`. `python3 pilot.py` prints:

```
operating point: ident_k2_job_raw
fix-sum    run 1                 TypeError: can only concatenate str (not "int") to str      -> continue    credits left 2
fix-sum    edit utils.py, run 2  TypeError: can only concatenate str (not "int") to str      -> changePlan  credits left 1
fix-sum    edit utils.py, run 3  AttributeError: 'NoneType' object has no attribute 'items'  -> explore     credits left 1
fix-sum    edit utils.py, run 4  AttributeError: 'NoneType' object has no attribute 'items'  -> changePlan  credits left 0
fix-sum    edit utils.py, run 5  AttributeError: 'NoneType' object has no attribute 'items'  -> review      credits left 0
fix-dates  run 1                 failing: test_parse, test_tz, test_leap                     -> continue    credits left 2
fix-dates  edit dates.py, run 2  failing: test_tz, test_leap                                 -> continue    credits left 2
fix-dates  edit dates.py, run 3  (timed out: output cut off)                                 -> continue    credits left 2
fix-dates  edit dates.py, run 4  failing: test_leap, test_dst                                -> explore     credits left 2
fix-dates  edit dates.py, run 5  failing: none                                               -> done        credits left 2
```

`LEAN=/path/to/lean-4.19.0/bin/lean python3 pilot.py --lean` runs the same example and then asks the Lean executable to decide the same 7 gate calls, and prints how many decisions differ (a few seconds, most of it Lean checking the proofs as it loads the file). `python3 -B test_pilot.py` checks `pilot.py` on random synthetic inputs: its two gates against the replay's (`2/src/gate.py`), and 300 random tasks per operating point against the Lean controller.

## Reproduce

All commands run from this folder, with Python 3 and `pyarrow`; step 3 also needs Lean 4.19.0. Two environment variables replace the paths of the machine we ran on: `LEAN`, the Lean executable (default `lean` on the `PATH`), and `VAULT_ROOT`, the folder that holds the sealed test sets (default `vault` in the current folder; part 1 uses `$VAULT_ROOT/2`, part 2 `$VAULT_ROOT/2b`). The data files are not in this folder: download them from Hugging Face (revisions above).

```
# 1. Download train-00000..00002-of-00012.parquet of nebius/SWE-agent-trajectories (revision above)
python3 -I 2/src/split.py <the 3 parquet files> --vault <a folder for the test half> --dev-dir 2/data/dev
# 2. Dev half: reading the runs, the measure, StuckDetector, all settings, the choice of the settings
python3 -I 2/src/parse.py --dev 2/data/dev/trajs.parquet --out-json 2/out/B0.json --work 2/work/b0_dev_checks.jsonl.gz
python3 -I 2/src/m2_report.py --dev 2/data/dev/trajs.parquet --b0 2/out/B0.json \
    --b0-work 2/work/b0_dev_checks.jsonl.gz --out-json 2/out/M2.json --out-md 2/out/M2.md
python3 -B -I 2/src/gate.py --dev 2/data/dev/trajs.parquet --out-json 2/out/GATE.json --out-md 2/out/GATE.md \
    --op 2/out/OPERATING_POINT.json --work 2/work/gate_dev_traj.jsonl.gz
# 3. The test code path on the dev half (Lean decides; freeze checks, one pass, all six rows)
LEAN=/path/to/lean-4.19.0/bin/lean python3 -B -I 2/src/replay.py --dry-run-dev
```

The sealed test half was replayed **once**, on 2026-12-17, with `2/src/replay.py --side test --freeze 2/out/FREEZE.json`; the script refuses a second run, and refuses code, settings or a Lean file that differ from the freeze. Its outputs are in `2/out/test/`, so the table can be checked without running it again. The two sets of the second part were each replayed once, on 2026-12-17, with `2b/src/replay2.py --set t2` and `--set t3` (`--freeze 2b/out/FREEZE2.json`); that script also refuses a second run of a set. How the sets were built is in `2b/src/build_t2.py` and `2b/src/build_t3.py`; how the improved setting was chosen is in `2b/src/improve.py` and `2b/out/IMPROVE*.json`.

**What ran, and what is published.** The code, settings and Lean files were frozen by SHA-256 before each test run (`2/out/FREEZE.json`, `2b/out/FREEZE2.json`; the second freeze repeats the 11 files of the first). The published copies are not all byte-identical to the frozen files, so a freeze check (`--freeze`) refuses them; `--dry-run-dev` writes its own freeze of the published code. The differences, file by file:

- *path lines changed*: the lines that named a folder of the machine we ran on (the Lean executable, the sealed folder) or a web address recorded as text (the download sources, the OpenHands repository) now read `LEAN` or `VAULT_ROOT`, or name the source in words. No other line differs, apart from the spacing below.
- *spacing*: a space after a closing bracket `]` that was directly followed by `[` or `(`, a string literal split in two (`"FileNotFound" "Error..."`), or parentheses around an assigned name (`(src) = ...`). Our publishing tool refuses these character sequences; Python reads the published file as the same program (we checked that the syntax tree of every published script, docstrings aside, equals that of the frozen file with only its path lines changed; one docstring gained a space).
- *parentheses only*: the Lean type `Pilot.Config` is written `(Pilot.Config)` in 2 lines of `2/lean/Gate.lean`, and `Pilot.Config` / `Pilot2.Config` likewise in 4 lines of `2b/lean/Pilot2.lean`, for the same reason. The published Lean files give byte-identical outputs to the frozen ones on the three frozen Lean test inputs (6 issue examples, 2,000 synthetic steps, the controller example), and the first 457 lines of the two files are still identical.
- *six quoted lines removed*: `2b/out/IMPROVE.json` held six example exception lines quoted from dataset runs (`norm2_facts.examples`); they are replaced by a note. Nothing else in it differs.

In the result files (`2/out/`, `2b/out/`), the local absolute paths are replaced by `<release>/` (this folder), `<vault>/` (the sealed folder) and `<lean-4.19.0>/` (the Lean installation), and one web address by words; no count or other value is changed.

| Frozen file | SHA-256 in the freeze | Published copy |
|---|---|---|
| `2b/src/build_t2.py` | `5a6d7b169802814d9d7ab362edb4fef5cba0c4b1b92554633282675da8539c0f` | path lines changed |
| `2b/src/build_t3.py` | `a5fccb539b826dc799e0468158e18750774a08a84d9f2d21106bed422e663b0b` | path lines changed, spacing |
| `2b/src/controller2.py` | `90fd7604091142845ca18ac3a199a84caaee81cb5f493e47d363f333cd8ec3e7` | spacing only |
| `2b/src/improve.py` | `a3445f6df5f8e48e79a32a8c074965d5481019728ef1b5b69ba2bb45d354911d` | path lines changed, spacing |
| `2b/src/lean_check_oh.py` | `c944b4c70b47e196e7eb0c31f4161616aa51b7425a8a6b2291b1c71ad3b451f5` | spacing only |
| `2b/src/lean_pilot2.py` | `ce4aafeafa5cd0f90e5a37d842b49fd0e7a9aeda30ee6a0ed46176afb306930f` | path lines changed, spacing |
| `2b/src/oh_reader_md.py` | `d09bfeb6150d8a860b18e7a4d78071a9f8437e0f80192f13fa76bbdc490c5386` | spacing only |
| `2b/src/parse_oh.py` | `453934d0e586da3c85fc61a470873d8a95bdb89f762e181f94069ccc37ebd0a5` | spacing only |
| `2b/src/replay2.py` | `49abe13f8e84068a87231272068ed8aeabcd0af0e90c6842cee7cc0dd8bdfff9` | path lines changed, spacing |
| `2b/src/spot_oh.py` | `1f325fe73f7c05b6d2656fd2bc24f73b6c52446db7a4f126745cc62cb6260b4a` | spacing only |
| `2b/src/validate_oh.py` | `9efe037f89a2936ed5a7707e121fb0863e650d72d2d5dc630c076d76d4f69269` | spacing only |
| `2b/lean/Pilot2.lean` | `c51a9b9c51a13874e1386ae28c5a949bcd3317fd2770993544a24e6ae31d33eb` | parentheses only |
| `2b/out/IMPROVE.json` | `943dd89188e48a8c892eb90c3f03866588a6f8c40a1853e48efa77d14f39cc80` | six quoted lines removed |
| `2b/out/IMPROVE_OPERATING_POINT.json` | `f0b05c2e8ebfa70b1562bdf0e75fe028d1712dc0c449b06ca4cf15b0358aa2fd` | unchanged |
| `2/src/b0_report.py` | `44ca07fe057e4abdddc18000ae679f4721268ee2cb89be686be753ebcacf032a` | unchanged |
| `2/src/gate.py` | `6ef81a48c8befaba93d406fd8bbeacfd2370dd56809a7f81661554fba83960dc` | path lines changed, spacing |
| `2/src/lean_gate.py` | `302c28606b4a06334cfdf1302cb173d288318da9421f4c8a74118f2065ca9ac0` | path lines changed, spacing |
| `2/src/m2_render.py` | `0d4587e715c7da9f6520cea471af60fabb029ac790e178a7838f38f1c0607cd0` | spacing only |
| `2/src/m2_report.py` | `b0f509a901063457bf6c8d0c9bd388f8991b63d6390e39c495bf698a70eaa1f9` | spacing only |
| `2/src/metric.py` | `a252a6b4cc18762d1909f7b9d820d5768ab9814d1339449fbc813a9bf4ef22fe` | unchanged |
| `2/src/parse.py` | `4c24e4d031cfa64c647fbe4baafbb26b5873eacf9192871c3ec3c76ee110da53` | path lines changed, spacing |
| `2/src/replay.py` | `d0d189a66977191ba951bd82478f62d307086a016d9c3592ccff4ca34b95803e` | path lines changed, spacing |
| `2/src/split.py` | `d177de86cd857d1655fbc9f7e630949f69d59acf345cc50b8ad4387800ca2cde` | path lines changed |
| `2/out/OPERATING_POINT.json` | `fd6ab3402befffb2fa6bef9b9491de6546fec42305a86f68e4e20288af0326dd` | unchanged |
| `2/lean/Gate.lean` | `8d0223115cee53754d8e597bcbc613e71a34224764c65510fbf585b8b7f2ebb6` | parentheses only |

## Files

- `pilot.py`: the controller in one file (the primary and the secondary), with the synthetic example; `test_pilot.py`: its checks.
- `2/`: the first part. `2/lean/Gate.lean`: the gates, the two controllers, the proofs, and the JSON-lines driver (`RepairIO.controllerLoop`) that made the test decisions; `2/lean/Progress.lean` is the issue's original. `2/src/`: reading the runs and the StuckDetector port (`parse.py`, `ExactMatchDetector`), the fixed measure (`metric.py`), the controllers, the settings and the choice of the settings (`gate.py`), the Lean adapter (`lean_gate.py`), the replay (`replay.py`), the split (`split.py`), and the reports of the dev half (`b0_report.py`, `m2_report.py`, `m2_render.py`). `2/out/`: dev results (`GATE.json`, `M2.json`, `B0.json`, `REPLAY_dryrun_dev.json`, `REPLAY_dev_gate_k6_job_raw.json`, `OPERATING_POINT.json`, `FREEZE.json`) and the one test run (`2/out/test/`).
- `2b/`: the second part. The reader for OpenHands runs (`src/parse_oh.py`, with `validate_oh.py`, `spot_oh.py`, `lean_check_oh.py`, `oh_reader_md.py`), the improved controller (`src/controller2.py`) and its Lean file (`lean/Pilot2.lean`, driven by `src/lean_pilot2.py`), the choice of the improved setting (`src/improve.py`, `out/IMPROVE*.json`), the building of the new sets (`src/build_t2.py`, `src/build_t3.py`), the replay of the new sets (`src/replay2.py`, `out/FREEZE2.json`) and its outputs (`out/test/`), and the dev results of the same code path (`out/REPLAY2_dryrun_dev_*.json`, `out/LEAN_PILOT2_dev.json`, `out/OH_READER.json`, `out/OH_LEAN_CHECK.json`).
- `RIGHTS.md`: licenses and attributions.
- Not published: the data and the per-run files (`*.jsonl.gz`: one line per run, with run keys and repository names), the split lists, the seal pre-check of the second part (it lists repository names of the split), and our working notes and reports in Japanese. The published result files hold counts, scores, settings and hashes.
- Language: this README is in English; `README.ja.md` is its Japanese translation.

## License and data

The code in this folder is under the MIT License (the repository's `LICENSE`). The data are nebius/SWE-agent-trajectories and nebius/SWE-rebench-openhands-trajectories on Hugging Face (both CC-BY-4.0); only counts derived from the runs are published here. The StuckDetector port in `2/src/parse.py` is adapted from OpenHands (MIT). Lean 4 is used, not redistributed. Details and attributions: [RIGHTS.md](RIGHTS.md).
