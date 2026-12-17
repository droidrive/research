# Rights and attributions

What this folder uses, under which terms.

## 1. This folder's code and text: MIT

The code and text in this folder are under the MIT License, the license of the whole repository (its top-level `LICENSE`). The port described in section 4 is also under MIT, with OpenHands' notice below.

## 2. Dataset: nebius/SWE-agent-trajectories (CC-BY-4.0)

- Source: nebius/SWE-agent-trajectories on Hugging Face, revision `68195a1450865274106246d0d0296a1d6807b88e`.
- Files used: `train-00000-of-00012.parquet` to `train-00002-of-00012.parquet` (part 1) and `train-00003-of-00012.parquet` to `train-00005-of-00012.parquet` (set T2 of part 2), 6 of its 12 shards. The SHA-256 of the first three are in `2/out/test/PRECHECK.json`.
- What we did with it: split the runs by repository into a dev half and test sets, and derived counts from the runs (which commands were checks, the failing test IDs, the last exception line, the step at which each controller would stop).
- What is published here: only aggregate results derived from the runs (counts, scores, settings, hashes, and the names of the few repositories that contributed most to a count, with their counts). No run text, no per-run file and no split list is published.
- The dataset card also notes that the runs were made with Llama-based models (their outputs are subject to the Llama 3.1 license) and that the licenses of the repositories the agent worked on are listed in nebius/SWE-bench-extra. We do not redistribute the runs.
- Attribution:

  > This work uses SWE-agent-trajectories by Nebius (nebius/SWE-agent-trajectories on Hugging Face), licensed under CC BY 4.0. We used 6 of its 12 parquet shards (revision 68195a1). Changes: split by repository into a development half and test sets; counts derived from the runs. No run text is redistributed.

## 3. Dataset: nebius/SWE-rebench-openhands-trajectories (CC-BY-4.0)

- Source: nebius/SWE-rebench-openhands-trajectories on Hugging Face, revision `35455389ab51bf5e2306bfd436ef72d0f98bf882` (file `trajectories.parquet`).
- What we did with it: split the runs by repository into a dev part (used only to adapt our reader to OpenHands' log format) and the sealed set T3, and derived counts from the runs, as above.
- What is published here: only aggregate results (counts, scores, settings, hashes, and the names of the few repositories that contributed most to a count, with their counts). No run text, no per-run file and no split list is published.
- The runs contain outputs of the model Qwen/Qwen3-Coder-480B-A35B-Instruct, and the dataset card does not state the licenses of the repositories the agent worked on. For this reason nothing from the runs themselves is published.
- Attribution:

  > This work uses SWE-rebench-openhands-trajectories by Nebius (nebius/SWE-rebench-openhands-trajectories on Hugging Face), licensed under CC BY 4.0 (revision 3545538). Changes: split by repository into a development part and a test set; counts derived from the runs. No run text is redistributed.

## 4. StuckDetector port: OpenHands (MIT)

- Source: OpenHands/OpenHands on GitHub (formerly All-Hands-AI/OpenHands), file `openhands/controller/stuck.py` at commit `18365e0323d92421ed2cc0b0d80f117056250981`, the last commit with the V0 StuckDetector (it was removed in `180a35f013f7`). SHA-256 of the file we read: `f4f8ca95cd1fa4f9696f04b1deed6c29911c0b168107175236bb98e802373e54`.
- Where it is: `ExactMatchDetector` in `2/src/parse.py`, the comparator "(a)" and the sensitivity version "(a'')" in every table, also used by the scripts in `2b/src/`. It re-implements the headless rules of `StuckDetector.is_stuck` for SWE-agent's and OpenHands' records (the same action and observation 4 times, the same action 3 times with errors, two action-observation pairs alternating 3 times).
- License: the OpenHands repository's `LICENSE` at that commit puts everything outside `enterprise/` under MIT; `openhands/controller/` is outside it. Notice for the port, copied from that `LICENSE` (SHA-256 of the file `90bd960a6d24cce8f64f3f2b9be5923d5b33e2650afd6fb683ced4be83e5bb94`):

  ```
  Portions of 2/src/parse.py (ExactMatchDetector) are adapted from OpenHands
  (OpenHands/OpenHands on GitHub), openhands/controller/stuck.py at
  commit 18365e0323d92421ed2cc0b0d80f117056250981.

  The MIT License (MIT)

  Copyright © 2025

  Permission is hereby granted, free of charge, to any person
  obtaining a copy of this software and associated documentation
  files (the “Software”), to deal in the Software without
  restriction, including without limitation the rights to use,
  copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the
  Software is furnished to do so, subject to the following
  conditions:

  The above copyright notice and this permission notice shall be
  included in all copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND,
  EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
  OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
  NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
  HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
  WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
  FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
  OTHER DEALINGS IN THE SOFTWARE.
  ```

## 5. Lean 4 (Apache-2.0): used, not redistributed

- The Lean files (`2/lean/Gate.lean`, `2/lean/Progress.lean`, `2b/lean/Pilot2.lean`) were checked with Lean 4.19.0 (Apache License 2.0). They use only Lean's core library and `Std`, which ship with Lean (no Mathlib). Lean itself is not included here; install it yourself (for example with `elan`).
- `2/lean/Progress.lean`, and the copy of it inside `2/lean/Gate.lean` (from the comment "Lean 4.19.0. Simulated" to `end Repair`), come from issue #2 of our own idea repository: our own text, under the same MIT License.

## 6. Not used

- No language model was used to make the controllers' decisions. The issue's candidate models LFM2-350M-Extract and Nemotron 3.5 Decision 8B were not used in this work, so their licenses do not apply here.
