import Lean.Data.Json
import Std.Data.HashSet
/- Gate.lean (Lane B, #2 Lean Pilot). Lines from the comment "Lean 4.19.0. Simulated" down to
   `end Repair` are a byte-for-byte copy of Progress.lean from issue #2 (gate and the three
   theorems, unchanged, so the original proofs are rebuilt as they are; only the #eval and
   #print lines are left out). Everything after `end Repair` is new:

   * `Pilot` is the secondary operating point (out/OPERATING_POINT.json "secondary",
     `gate_k6_job_raw`: the issue's gate as written), ported: k = 6 stall credits, one credit
     pool per trajectory ("job"), raw exception lines (the adapter's choice of failure ids). Its
     controller owns the stall budget and the stop: `changePlan` uses one credit (never
     restored), `review` hands the job back (stop), and after the stop no call is decided.
     `changePlans_le_credits` proves that a run of the controller emits at most k `changePlan`
     (Progress.lean's `bounded`, on the controller that actually runs).
   * `Ident` is the primary operating point ("primary", `ident_k2_job_raw`, commander decision
     13:15): the same gate in the issue's style except that only an IDENTICAL failure set uses a
     credit, and a changed set that is not a strict shrink is `explore` (continue, no credit).
     k = 2, "job", raw. Proved: `Ident.sound` (done iff fresh, empty, final check passed),
     `Ident.identical` (an identical set never yields continueWork or explore),
     `Ident.changePlans_le_credits` (along any run, changePlan <= credits).
   * `RepairIO` is the JSON-lines driver, with two modes chosen by the first line:

   Run:  lean --run Gate.lean < in.jsonl > out.jsonl

   Controller mode (the first line is a configuration header). The Lean controller decides:
   `Ident.step` for {"name":"ident_k2_job_raw","k":2,"pool":"job","detect":"raw"}, `Pilot.step`
   for {"name":"gate_k6_job_raw","k":6,"pool":"job","detect":"raw"}; any other header is refused.
     In:  {"config":{"name":"gate_k6_job_raw","k":6,"pool":"job","detect":"raw"}}
          then one line per gate call, trajectories contiguous, calls in step order, every call
          of the trajectory as if the controller never stopped (the adapter does not know where
          Lean stops):
          {"id":..,"traj":String,"step":Nat,"left":Nat,"before":[Nat],"after":[Nat],
           "fresh":Bool,"finalOK":Bool}
          The adapter (src/lean_gate.py) only parses: `before` is the previous complete result
          of the same check scope, `after` this result, `left` the fuel. `stalls` is not an
          input: it depends on the controller's own earlier decisions, so Lean keeps it.
     Out: one header line {"config":..,"decider":..}, then one line per call, in input order:
          {"id":..,"step":Nat,"stalls":Nat,"action":"done"|"review"|"changePlan"|"continueWork"}
          (the primary may also answer "explore") or "action":null after the trajectory's stop.
          A header that is not one of the two ported operating points, or a trajectory that
          reappears after another one, stops the run
          (exit 1). A call line that cannot be read gets "action":"review" and an "error"
          field, and the exit code is 1 (no row is dropped silently).
   Gate mode (any other first line; the earlier format, kept for lean/test/*.jsonl):
     In:  {"id":..(optional),"left":Nat,"stalls":Nat,"before":[Nat],"after":[Nat],
           "fresh":bool,"finalOK":bool}
     Out: {"id":..,"action":"done"|"review"|"changePlan"|"continueWork"}
          A line that cannot be read gives "review" (the gate's own answer to an unclear
          observation) plus an "error" field.
   Failure IDs are Nat; the adapter interns its fixed obligation IDs (test IDs, exception lines)
   to Nat per trajectory before calling the gate. -/
/- Lean 4.19.0. Simulated, isolated repair job. Every ID represents
   a distinct fixed obligation. The adapter must supply complete fresh
   results, including any regression. Only an independent final check
   can authorize 'done'. The controller owns both budgets. -/
namespace Repair
inductive Action where
  | done | review | changePlan | continueWork
  deriving DecidableEq, Repr
open Action

def gate (left stalls : Nat) (before after : List Nat)
    (fresh finalOK : Bool) : Action :=
  if !fresh then review
  else if after.isEmpty then (if finalOK then done else review)
  else if left = 0 then review
  else if after.all (fun i => before.contains i) &&
          before.any (fun i => !(after.contains i)) then continueWork
  else if stalls = 0 then review else changePlan

theorem sound (l s : Nat) (b a : List Nat) (f ok : Bool) :
    gate l s b a f ok = done ↔ f = true ∧ a = [] ∧ ok = true := by
  cases f <;> cases ok <;> cases a <;> simp [gate]
  all_goals repeat' split
  all_goals simp_all

theorem identical (l s : Nat) (b : List Nat) :
    gate l s b b true false ≠ continueWork := by
  have h : b.any (fun i => !(b.contains i)) = false := by
    simp
  simp [gate, h]
  all_goals repeat' split
  all_goals simp_all

-- A non-progress proposal consumes one stall credit. No reset on a
-- rewritten prompt or an intervening success. Both kinds consume fuel.
inductive Trace : Nat → Nat → Nat → Nat → Prop where
  | stop (l s : Nat) : Trace l s 0 0
  | advance {l s n k : Nat} : Trace l s n k → Trace (l+1) s (n+1) k
  | revise {l s n k : Nat} : Trace l s n k → Trace (l+1) (s+1) (n+1) (k+1)

theorem bounded {l s n k : Nat} (h : Trace l s n k) : n ≤ l ∧ k ≤ s := by
  induction h <;> omega
end Repair

/- The operating point chosen on dev (research/ideas/2/out/OPERATING_POINT.json), ported.
   Chosen by spec 12.2 among 16 candidates: false stops on dev within StuckDetector (a) +
   floor(n_resolved/200), the largest E(M1+M2). -/
namespace Pilot
open Repair Action

structure Config where
  name : String
  k : Nat          -- stall credits (plan changes allowed) per trajectory
  pool : String    -- "job": one credit pool for the whole trajectory (the only pool ported)
  detect : String  -- "raw": the adapter's failure ids use the raw exception line
  deriving Repr, BEq

def operatingPoint : Config :=
  { name := "gate_k6_job_raw", k := 6, pool := "job", detect := "raw" }

/-- One trajectory's controller state: stall credits left and whether the job was handed back. -/
structure State where
  credits : Nat
  stopped : Bool
  deriving Repr

def State.init (c : Config) : State := { credits := c.k, stopped := false }

/-- One gate call. The controller passes its own credits as `stalls`: `changePlan` uses one
    credit (never restored), `review` stops (hand back to a human), and after the stop no call
    is decided (`none`). -/
def step (s : State) (left : Nat) (before after : List Nat) (fresh finalOK : Bool) :
    Option Action × State :=
  if s.stopped then (none, s)
  else
    match gate left s.credits before after fresh finalOK with
    | changePlan => (some changePlan, { s with credits := s.credits - 1 })
    | review => (some review, { s with stopped := true })
    | a => (some a, s)

/-- The inputs of one call (what the adapter parses from one complete check). -/
structure Call where
  left : Nat
  before : List Nat
  after : List Nat
  fresh : Bool
  finalOK : Bool

/-- The controller over one trajectory's calls, in order (the driver's loop, as a function). -/
def run : State → List Call → List (Option Action)
  | _, [] => []
  | s, c :: cs =>
    let r := step s c.left c.before c.after c.fresh c.finalOK
    r.1 :: run r.2 cs

def changePlans (xs : List (Option Action)) : Nat :=
  xs.countP (fun x => decide (x = some changePlan))

/-- `changePlan` needs a credit: the gate answers `review` when `stalls = 0`. -/
theorem gate_changePlan_credit {l s : Nat} {b a : List Nat} {f ok : Bool}
    (h : gate l s b a f ok = changePlan) : 0 < s := by
  cases s with
  | zero =>
    unfold gate at h
    repeat' split at h
    all_goals simp_all
  | succ n => omega

/-- The controller that runs consumes the stall budget as the gate decides: whatever the
    calls, it emits at most `credits` plan changes (Progress.lean's `bounded`, on this
    controller; the issue left this link as future work). -/
theorem changePlans_le_credits (s : State) (cs : List Call) :
    changePlans (run s cs) ≤ s.credits := by
  induction cs generalizing s with
  | nil => simp [run, changePlans]
  | cons c cs ih =>
    by_cases hs : s.stopped = true
    · have h2 := ih s
      simp [run, step, hs, changePlans] at h2 ⊢
      omega
    · generalize hg : gate c.left s.credits c.before c.after c.fresh c.finalOK = g
      cases g with
      | changePlan =>
        have hp := gate_changePlan_credit hg
        have h2 := ih { s with credits := s.credits - 1 }
        simp [run, step, hs, hg, changePlans] at h2 ⊢
        omega
      | review =>
        have h2 := ih { s with stopped := true }
        simp [run, step, hs, hg, changePlans] at h2 ⊢
        omega
      | done =>
        have h2 := ih s
        simp [run, step, hs, hg, changePlans] at h2 ⊢
        omega
      | continueWork =>
        have h2 := ih s
        simp [run, step, hs, hg, changePlans] at h2 ⊢
        omega

/-- With the operating point: at most 6 plan changes per trajectory. -/
theorem operatingPoint_changePlans (cs : List Call) :
    changePlans (run (State.init operatingPoint) cs) ≤ 6 :=
  changePlans_le_credits _ cs
end Pilot

/- Variant: identical-only credits (commander decision 2026-12-17 13:15; the primary operating
   point, research/ideas/2/out/OPERATING_POINT.json "primary" = `ident_k2_job_raw`, chosen by spec
   12.2 across the 16 `gate` and 12 `ident` candidates on dev). The gate keeps the issue's style
   (fresh results, done only with a passing final check, continue only on a strict shrink); the
   one change: only an IDENTICAL failure set (the same ids as the previous check of the scope) uses
   a stall credit. A CHANGED failure set that is not a strict shrink is `explore`: continue without
   using a credit (a new failure is exploration, not a stall). `Repair.gate` above is untouched. -/
namespace Ident

inductive Action where
  | done | review | changePlan | continueWork | explore
  deriving DecidableEq, Repr
open Action

/-- `before` and `after` hold the same ids (as sets). -/
def same (before after : List Nat) : Bool :=
  after.all (fun i => before.contains i) && before.all (fun i => after.contains i)

def gate (left stalls : Nat) (before after : List Nat)
    (fresh finalOK : Bool) : Action :=
  if !fresh then review
  else if after.isEmpty then (if finalOK then done else review)
  else if left = 0 then review
  else if after.all (fun i => before.contains i) &&
          before.any (fun i => !(after.contains i)) then continueWork
  else if same before after then (if stalls = 0 then review else changePlan)
  else explore

/-- Soundness of done: `done` iff the results are fresh, the failure set is empty and the final
    check passed (the issue's `sound`, for the variant). -/
theorem sound (l s : Nat) (b a : List Nat) (f ok : Bool) :
    gate l s b a f ok = done ↔ f = true ∧ a = [] ∧ ok = true := by
  cases f <;> cases ok <;> cases a <;> simp [gate]
  all_goals repeat' split
  all_goals simp_all

theorem same_self (b : List Nat) : same b b = true := by
  simp [same]

/-- An identical failure set never yields a continue: neither `continueWork` nor `explore`
    (for any fuel, credits, freshness and final check). -/
theorem identical (l s : Nat) (b : List Nat) (f ok : Bool) :
    gate l s b b f ok ≠ continueWork ∧ gate l s b b f ok ≠ explore := by
  have h : b.any (fun i => !(b.contains i)) = false := by
    simp
  have h2 := same_self b
  constructor
  all_goals simp [gate, h, h2]
  all_goals repeat' split
  all_goals simp_all

/-- `changePlan` needs a credit, and only an identical failure set gets one. -/
theorem gate_changePlan {l s : Nat} {b a : List Nat} {f ok : Bool}
    (h : gate l s b a f ok = changePlan) : 0 < s ∧ same b a = true := by
  unfold gate at h
  repeat' split at h
  all_goals simp_all
  all_goals omega

/-- The controller (one trajectory; the same state as `Pilot`): `changePlan` uses one credit
    (never restored), `review` stops (hand back to a human), `explore` / `continueWork` / `done`
    keep the credits, and after the stop no call is decided (`none`). -/
def step (s : Pilot.State) (left : Nat) (before after : List Nat) (fresh finalOK : Bool) :
    Option Action × Pilot.State :=
  if s.stopped then (none, s)
  else
    match gate left s.credits before after fresh finalOK with
    | changePlan => (some changePlan, { s with credits := s.credits - 1 })
    | review => (some review, { s with stopped := true })
    | a => (some a, s)

def run : Pilot.State → List Pilot.Call → List (Option Action)
  | _, [] => []
  | s, c :: cs =>
    let r := step s c.left c.before c.after c.fresh c.finalOK
    r.1 :: run r.2 cs

def changePlans (xs : List (Option Action)) : Nat :=
  xs.countP (fun x => decide (x = some changePlan))

/-- Along any run, the number of `changePlan` decisions is at most the credits
    (`Pilot.changePlans_le_credits`, for the variant). -/
theorem changePlans_le_credits (s : Pilot.State) (cs : List Pilot.Call) :
    changePlans (run s cs) ≤ s.credits := by
  induction cs generalizing s with
  | nil => simp [run, changePlans]
  | cons c cs ih =>
    by_cases hs : s.stopped = true
    · have h2 := ih s
      simp [run, step, hs, changePlans] at h2 ⊢
      omega
    · generalize hg : gate c.left s.credits c.before c.after c.fresh c.finalOK = g
      cases g with
      | changePlan =>
        have hp := (gate_changePlan hg).1
        have h2 := ih { s with credits := s.credits - 1 }
        simp [run, step, hs, hg, changePlans] at h2 ⊢
        omega
      | review =>
        have h2 := ih { s with stopped := true }
        simp [run, step, hs, hg, changePlans] at h2 ⊢
        omega
      | done =>
        have h2 := ih s
        simp [run, step, hs, hg, changePlans] at h2 ⊢
        omega
      | continueWork =>
        have h2 := ih s
        simp [run, step, hs, hg, changePlans] at h2 ⊢
        omega
      | explore =>
        have h2 := ih s
        simp [run, step, hs, hg, changePlans] at h2 ⊢
        omega

def operatingPoint : (Pilot.Config) :=
  { name := "ident_k2_job_raw", k := 2, pool := "job", detect := "raw" }

/-- With the primary operating point: at most 2 plan changes per trajectory. -/
theorem operatingPoint_changePlans (cs : List Pilot.Call) :
    changePlans (run (Pilot.State.init operatingPoint) cs) ≤ 2 :=
  changePlans_le_credits _ cs

def actionStr : Action → String
  | .done => "done"
  | .review => "review"
  | .changePlan => "changePlan"
  | .continueWork => "continueWork"
  | .explore => "explore"
end Ident

namespace RepairIO
open Lean

def actionStr : Repair.Action → String
  | .done => "done"
  | .review => "review"
  | .changePlan => "changePlan"
  | .continueWork => "continueWork"

/- Gate mode: one pure `gate` call per line (the earlier format). -/

structure Step where
  left : Nat
  stalls : Nat
  before : List Nat
  after : List Nat
  fresh : Bool
  finalOK : Bool

def parseStep (j : Json) : Except String Step := do
  let left ← j.getObjValAs? Nat "left"
  let stalls ← j.getObjValAs? Nat "stalls"
  let before ← j.getObjValAs? (List Nat) "before"
  let after ← j.getObjValAs? (List Nat) "after"
  let fresh ← j.getObjValAs? Bool "fresh"
  let finalOK ← j.getObjValAs? Bool "finalOK"
  pure { left, stalls, before, after, fresh, finalOK }

def handleLine (line : String) : String :=
  match Json.parse line with
  | .error e =>
    (Json.mkObj [("id", Json.null), ("action", "review"), ("error", "parse_error: " ++ e)]).compress
  | .ok j =>
    let idv := (j.getObjVal? "id").toOption.getD Json.null
    match parseStep j with
    | .error e =>
      (Json.mkObj [("id", idv), ("action", "review"), ("error", "input_error: " ++ e)]).compress
    | .ok s =>
      let a := Repair.gate s.left s.stalls s.before s.after s.fresh s.finalOK
      (Json.mkObj [("id", idv), ("action", actionStr a)]).compress

/-- Iterative on purpose: a self-recursive loop overflows the `lean --run` interpreter stack
    after about 5,000 lines (measured), while `repeat` runs inside compiled core code. -/
def loop (inp : IO.FS.Stream) (out : IO.FS.Stream) : IO Unit := do
  repeat
    let line ← inp.getLine
    if line.isEmpty then break
    let l := line.trim
    unless l.isEmpty do out.putStrLn (handleLine l)

/- Controller mode: the ported operating point decides, keeping each trajectory's state. -/

def configJson (c : Pilot.Config) : Json :=
  Json.mkObj [("name", toJson c.name), ("k", toJson c.k), ("pool", toJson c.pool),
              ("detect", toJson c.detect)]

def parseConfig (j : Json) : Except String (Pilot.Config) := do
  let c ← j.getObjVal? "config"
  let name ← c.getObjValAs? String "name"
  let k ← c.getObjValAs? Nat "k"
  let pool ← c.getObjValAs? String "pool"
  let detect ← c.getObjValAs? String "detect"
  pure { name, k, pool, detect }

structure CallLine where
  traj : String
  step : Nat
  call : Pilot.Call

def parseCall (j : Json) : Except String CallLine := do
  let traj ← j.getObjValAs? String "traj"
  let step ← j.getObjValAs? Nat "step"
  let left ← j.getObjValAs? Nat "left"
  let before ← j.getObjValAs? (List Nat) "before"
  let after ← j.getObjValAs? (List Nat) "after"
  let fresh ← j.getObjValAs? Bool "fresh"
  let finalOK ← j.getObjValAs? Bool "finalOK"
  pure { traj, step, call := { left, before, after, fresh, finalOK } }

def errorLine (idv : Json) (msg : String) : String :=
  (Json.mkObj [("id", idv), ("action", "review"), ("error", msg)]).compress

/-- Runs a controller's `step` over the call lines, one state per trajectory (the same fold as
    `Pilot.run` / `Ident.run`). `stepFn` is `Pilot.step` (the issue's gate, secondary) or
    `Ident.step` (identical-only credits, primary). Returns the exit code: 0, or 1 after an
    unreadable line or a fatal input. -/
def controllerLoop {α : Type} (cfg : Pilot.Config)
    (stepFn : Pilot.State → Nat → List Nat → List Nat → Bool → Bool → Option α × Pilot.State)
    (showA : α → String) (inp : IO.FS.Stream) (out : IO.FS.Stream) : IO UInt32 := do
  let mut cur : String := ""
  let mut started := false
  let mut seen : Std.HashSet String := {}
  let mut st := Pilot.State.init cfg
  let mut errors := 0
  repeat
    let line ← inp.getLine
    if line.isEmpty then break
    let l := line.trim
    if l.isEmpty then continue
    match Json.parse l with
    | .error e =>
      errors := errors + 1
      out.putStrLn (errorLine Json.null ("parse_error: " ++ e))
    | .ok j =>
      let idv := (j.getObjVal? "id").toOption.getD Json.null
      match parseCall j with
      | .error e =>
        errors := errors + 1
        out.putStrLn (errorLine idv ("input_error: " ++ e))
      | .ok c =>
        if !started || c.traj != cur then
          if seen.contains c.traj then
            out.putStrLn (errorLine idv ("fatal: trajectory reappears after another one: " ++ c.traj))
            return 1
          if started then seen := seen.insert cur
          cur := c.traj
          started := true
          st := Pilot.State.init cfg
        let stalls := st.credits
        let (a, st') := stepFn st c.call.left c.call.before c.call.after c.call.fresh c.call.finalOK
        st := st'
        let av : Json := match a with
          | some x => toJson (showA x)
          | none => Json.null
        out.putStrLn (Json.mkObj [("id", idv), ("step", toJson c.step), ("stalls", toJson stalls),
                                  ("action", av)]).compress
  return (if errors == 0 then 0 else 1)

end RepairIO

/- ============================================================================================
   Pilot2 (Lane B2, 2026-12-17, worker b2-lean). Everything above (from the first line down to
   `end RepairIO`) is research/ideas/2/lean/Gate.lean byte for byte: the issue's `Repair.gate` and
   its three theorems, `Pilot`, `Ident`, every theorem in them, and the earlier JSON-lines driver
   are unchanged. What follows is new.

   `Pilot2` is the controller of research/ideas/2b/src/controller2.py (`Controller2`), ported, and
   its operating point research/ideas/2b/out/IMPROVE_OPERATING_POINT.json "selected" =
   `ident_k2_job_norm2` (k = 2, detection on the normalized exception line, no StuckDetector
   signal). It composes two budgets, as controller2.py does:
     * the gate part: `Ident.gate`, unchanged (only an identical failure set uses a credit), with
       k credits per trajectory; the gate's `review` stops (hands the task to a person);
     * the StuckDetector signal (configurations with sd = "all" / "rae"): OpenHands V0
       StuckDetector rules, evaluated by Python after every step (`StuckFirings` in
       controller2.py) and given to Lean as an observation, `fired`. Lean counts the firings:
       firings 1 .. R-1 are warnings (a message to the agent), the R-th firing stops. A firing
       never uses a gate credit and a gate `changePlan` never uses a firing. With sd = "none" the
       signal is off and R = 0.
   Python computes only decision-free inputs: the gate call of a step (before, after, left,
   fresh, finalOK; the failure ids "raw" or "norm2" are Python's choice, interned to Nat) and
   whether the StuckDetector fired at the step. The credits left, the firings counted and the stop
   are Lean's state: they depend on Lean's own earlier decisions.

   Proved below (no sorry; axioms printed by `#print axioms` in work/b2-lean/axioms.lean):
     `step_gateAnswer`        every gate answer inside a verdict is `Ident.gate` of this step's
                              call with the controller's own credits (the gate is not changed);
     `done_sound`             a verdict carries the gate's `done` only if the call was fresh, its
                              failure set empty and the final check passed (via `Ident.sound`);
     `credits_add_changePlans`, `changePlans_le_credits`, `operatingPoint_changePlans`
                              the gate part's plan-change bound is unchanged: along any run,
                              changePlan answers <= the credits (2 at the operating point);
     `step_stop_iff`          one step stops iff the controller was running and (the gate
                              answered `review`, or the signal is on, fired at this step, and
                              this is at least the R-th firing);
     `gate_review_iff`        under the adapter's contract (fresh, finalOK = empty, fuel left) the
                              gate answers `review` iff the failure set is non-empty, identical to
                              the previous one, and no credit is left;
     `stop_iff`               (the precise statement) from the initial state, after any
                              observations xs that did not stop the controller, the next
                              observation o stops it iff
                                (o's call failed with the same non-empty failure set as before and
                                 the plan changes answered along xs number exactly k), or
                                (the signal is on, fired at o, and fired exactly R - 1 times
                                 along xs: o is the R-th firing);
     `warnings_lt`            a running controller with the signal on has counted fewer than R
                              firings (at most R - 1 warnings before the stop);
     `run_sdOff_eq_ident`     with the signal off, the controller decides exactly as the frozen
                              `Ident.step` (the primary's controller of the first part) on the
                              same calls; so the operating point is `Ident` on the normalized ids.
   ============================================================================================ -/
namespace Pilot2

/-- The adapter's failure ids (Python side): the raw final exception line, or "norm2". -/
inductive Detect where
  | raw | norm2
  deriving DecidableEq, Repr, BEq

/-- The StuckDetector rule set whose firings Python reports (`none`: no signal). -/
inductive Signal where
  | none | all | rae
  deriving DecidableEq, Repr, BEq

/-- controller2.py `Config2` (pool "job" and family "ident" are fixed). -/
structure Config where
  name : String
  k : Nat          -- gate stall credits per trajectory (identical failures only)
  detect : Detect  -- read by the adapter only
  sd : Signal      -- read by the adapter (which rules); Lean only needs whether it is on
  R : Nat          -- stop at the R-th firing (R >= 1 when sd is on; 0 when off)
  deriving Repr, BEq

def Config.sdOn (c : Config) : Bool := c.sd != .none

/-- The configurations controller2.py accepts (`Config2.__post_init__`). -/
def Config.valid (c : Config) : Bool :=
  decide (1 ≤ c.k) && (if c.sd == .none then c.R == 0 else decide (1 ≤ c.R))

/-- The improved operating point chosen on dev (out/IMPROVE_OPERATING_POINT.json "selected"). -/
def operatingPoint : Config :=
  { name := "ident_k2_job_norm2", k := 2, detect := .norm2, sd := .none, R := 0 }

/-- One trajectory's controller state. -/
structure State where
  credits : Nat    -- gate stall credits left
  fires : Nat      -- StuckDetector firings counted so far
  stopped : Bool   -- the task was handed back
  deriving Repr

def State.init (c : Config) : State := { credits := c.k, fires := 0, stopped := false }

theorem State.init_credits (c : Config) : (State.init c).credits = c.k := rfl
theorem State.init_fires (c : Config) : (State.init c).fires = 0 := rfl
theorem State.init_stopped (c : Config) : (State.init c).stopped = false := rfl

/-- What Python observed at one step: the gate call of this step (if the step completed a
    re-run of a check) and whether the StuckDetector signal fired at this step. -/
structure Obs where
  call : Option Pilot.Call
  fired : Bool

/-- Lean's decision at one step (controller2.py `feed`'s return value). -/
inductive Verdict where
  | gate (a : Ident.Action)              -- the gate's answer, no firing at this step
  | warn (g : Option Ident.Action)       -- a firing below the budget; g = the gate's answer here
  | stopGate                             -- the gate answered `review`: hand the task back
  | stopSignal (g : Option Ident.Action) -- the R-th firing: hand the task back
  deriving DecidableEq, Repr

/-- The gate's answer at this step, with the controller's own credits as `stalls`. -/
def gateOf (s : State) (o : Obs) : Option Ident.Action :=
  o.call.map (fun c => Ident.gate c.left s.credits c.before c.after c.fresh c.finalOK)

/-- The credits after the gate's answer: `changePlan` uses one (never restored). -/
def newCredits (s : State) (o : Obs) : Nat :=
  if gateOf s o = some .changePlan then s.credits - 1 else s.credits

/-- A firing the controller counts: the signal is on and fired at this step. -/
def counted (cfg : Config) (o : Obs) : Bool := cfg.sdOn && o.fired

/-- One step. As controller2.py: the gate decides first (`changePlan` uses one credit, never
    restored; `review` stops); otherwise a counted firing either warns or, at the R-th firing,
    stops; after the stop nothing is decided. -/
def step (cfg : Config) (s : State) (o : Obs) : Option Verdict × State :=
  if s.stopped then (none, s)
  else if gateOf s o = some .review then (some .stopGate, { s with stopped := true })
  else if counted cfg o then
    if cfg.R ≤ s.fires + 1 then
      (some (.stopSignal (gateOf s o)), { credits := newCredits s o, fires := s.fires + 1, stopped := true })
    else (some (.warn (gateOf s o)), { credits := newCredits s o, fires := s.fires + 1, stopped := false })
  else ((gateOf s o).map .gate, { s with credits := newCredits s o })

/-- The controller over one trajectory's observations, in order (the driver's loop as a function). -/
def run (cfg : Config) : State → List Obs → List (Option Verdict)
  | _, [] => []
  | s, o :: os => (step cfg s o).1 :: run cfg (step cfg s o).2 os

/-- The state after the observations. -/
def exec (cfg : Config) : State → List Obs → State
  | s, [] => s
  | s, o :: os => exec cfg (step cfg s o).2 os

def Verdict.gateAnswer : Verdict → Option Ident.Action
  | .gate a => some a
  | .warn g => g
  | .stopGate => some .review
  | .stopSignal g => g

def isChangePlan (x : Option Verdict) : Bool := decide (x.bind Verdict.gateAnswer = some .changePlan)

/-- Gate `changePlan` answers in a run (inside any verdict, also at a signal stop). -/
def changePlans (xs : List (Option Verdict)) : Nat := xs.countP isChangePlan

def isStop : Option Verdict → Bool
  | some .stopGate => true
  | some (.stopSignal _) => true
  | _ => false

def isWarn : Option Verdict → Bool
  | some (.warn _) => true
  | _ => false

/-- Firings the controller counts (only when the signal is on). -/
def firings (cfg : Config) (os : List Obs) : Nat := os.countP (counted cfg)

/-- The adapter's contract for a call (src/lean_pilot2.py): a complete fresh result, finalOK =
    the complete re-run came back clean, and fuel left. -/
def Contract (c : Pilot.Call) : Prop := c.fresh = true ∧ c.finalOK = c.after.isEmpty ∧ 0 < c.left

/-! Step equations (one per branch of `step`). -/

theorem step_of_stopped (cfg : Config) {s : State} (o : Obs) (h : s.stopped = true) :
    step cfg s o = (none, s) := by
  simp [step, h]

theorem step_of_review (cfg : Config) {s : State} {o : Obs} (h : s.stopped = false)
    (hg : gateOf s o = some .review) :
    step cfg s o = (some .stopGate, { s with stopped := true }) := by
  simp [step, h, hg]

theorem step_of_signalStop (cfg : Config) {s : State} {o : Obs} (h : s.stopped = false)
    (hg : gateOf s o ≠ some .review) (hf : counted cfg o = true) (hR : cfg.R ≤ s.fires + 1) :
    step cfg s o = (some (.stopSignal (gateOf s o)),
      { credits := newCredits s o, fires := s.fires + 1, stopped := true }) := by
  simp only [step, h, hg, hf, hR, if_true, if_false, Bool.false_eq_true]

theorem step_of_warn (cfg : Config) {s : State} {o : Obs} (h : s.stopped = false)
    (hg : gateOf s o ≠ some .review) (hf : counted cfg o = true) (hR : ¬ cfg.R ≤ s.fires + 1) :
    step cfg s o = (some (.warn (gateOf s o)),
      { credits := newCredits s o, fires := s.fires + 1, stopped := false }) := by
  simp only [step, h, hg, hf, hR, if_true, if_false, Bool.false_eq_true]

theorem step_of_plain (cfg : Config) {s : State} {o : Obs} (h : s.stopped = false)
    (hg : gateOf s o ≠ some .review) (hf : counted cfg o = false) :
    step cfg s o = ((gateOf s o).map .gate, { s with credits := newCredits s o }) := by
  simp only [step, h, hg, hf, if_false, Bool.false_eq_true]

theorem gateOf_changePlan {s : State} {o : Obs} (h : gateOf s o = some .changePlan) :
    0 < s.credits := by
  unfold gateOf at h
  cases hc : o.call with
  | none => simp [hc] at h
  | some c =>
    simp [hc] at h
    exact (Ident.gate_changePlan h).1

theorem newCredits_add (s : State) (o : Obs) :
    newCredits s o + (if gateOf s o = some .changePlan then 1 else 0) = s.credits := by
  unfold newCredits
  by_cases hc : gateOf s o = some .changePlan
  · have := gateOf_changePlan hc
    simp [hc]
    omega
  · simp [hc]

theorem map_gate_bind (g : Option Ident.Action) : (g.map Verdict.gate).bind Verdict.gateAnswer = g := by
  cases g <;> rfl

/-! The gate part is the unchanged `Ident.gate`; `done` stays sound. -/

/-- Every gate answer carried by a verdict is `Ident.gate` of this step's call, with the
    controller's own credits as `stalls`. -/
theorem step_gateAnswer (cfg : Config) (s : State) (o : Obs) (v : Verdict)
    (h : (step cfg s o).1 = some v) : v.gateAnswer = gateOf s o := by
  by_cases hs : s.stopped = true
  · rw [step_of_stopped cfg o hs] at h
    cases h
  · have hs' : s.stopped = false := by simpa using hs
    by_cases hr : gateOf s o = some .review
    · rw [step_of_review cfg hs' hr] at h
      cases h
      simp [Verdict.gateAnswer, hr]
    · cases hf : counted cfg o with
      | true =>
        by_cases hR : cfg.R ≤ s.fires + 1
        · rw [step_of_signalStop cfg hs' hr hf hR] at h
          cases h
          rfl
        · rw [step_of_warn cfg hs' hr hf hR] at h
          cases h
          rfl
      | false =>
        rw [step_of_plain cfg hs' hr hf] at h
        cases hg : gateOf s o with
        | none => simp [hg] at h
        | some a =>
          simp [hg] at h
          subst h
          rfl

/-- Soundness of done is unchanged: a verdict carries the gate's `done` only if this step's call
    was fresh, its failure set empty and the final check passed (`Ident.sound`). -/
theorem done_sound (cfg : Config) (s : State) (o : Obs) (v : Verdict)
    (h : (step cfg s o).1 = some v) (hd : v.gateAnswer = some .done) :
    ∃ c, o.call = some c ∧ c.fresh = true ∧ c.after = [] ∧ c.finalOK = true := by
  have hg := step_gateAnswer cfg s o v h
  rw [hd] at hg
  unfold gateOf at hg
  cases hc : o.call with
  | none => simp [hc] at hg
  | some c =>
    simp [hc] at hg
    exact ⟨c, rfl, (Ident.sound _ _ _ _ _ _).1 hg.symm⟩

/-! The gate part's plan-change bound is unchanged. -/

theorem step_credits (cfg : Config) (s : State) (o : Obs) :
    (step cfg s o).2.credits + (if isChangePlan (step cfg s o).1 then 1 else 0) = s.credits := by
  by_cases hs : s.stopped = true
  · simp [step_of_stopped cfg o hs, isChangePlan]
  · have hs' : s.stopped = false := by simpa using hs
    have hna := newCredits_add s o
    by_cases hr : gateOf s o = some .review
    · simp [step_of_review cfg hs' hr, isChangePlan, Verdict.gateAnswer]
    · cases hf : counted cfg o with
      | true =>
        by_cases hR : cfg.R ≤ s.fires + 1
        · rw [step_of_signalStop cfg hs' hr hf hR]
          simpa [isChangePlan, Verdict.gateAnswer] using hna
        · rw [step_of_warn cfg hs' hr hf hR]
          simpa [isChangePlan, Verdict.gateAnswer] using hna
      | false =>
        rw [step_of_plain cfg hs' hr hf]
        simpa [isChangePlan, map_gate_bind] using hna

/-- Along any run, the credits left plus the plan changes answered equal the starting credits. -/
theorem credits_add_changePlans (cfg : Config) (s : State) (os : List Obs) :
    (exec cfg s os).credits + changePlans (run cfg s os) = s.credits := by
  induction os generalizing s with
  | nil => simp [exec, run, changePlans]
  | cons o os ih =>
    have h1 := ih (step cfg s o).2
    have h2 := step_credits cfg s o
    simp only [exec, run, changePlans, List.countP_cons] at h1 h2 ⊢
    omega

/-- Along any run, at most `credits` gate `changePlan` answers (`Ident.changePlans_le_credits`
    for the composed controller; a firing never uses a credit). -/
theorem changePlans_le_credits (cfg : Config) (s : State) (os : List Obs) :
    changePlans (run cfg s os) ≤ s.credits := by
  have h := credits_add_changePlans cfg s os
  omega

/-- At the improved operating point: at most 2 plan changes per trajectory. -/
theorem operatingPoint_changePlans (os : List Obs) :
    changePlans (run operatingPoint (State.init operatingPoint) os) ≤ 2 :=
  changePlans_le_credits _ _ os

/-! When the controller stops. -/

theorem counted_iff (cfg : Config) (o : Obs) :
    counted cfg o = true ↔ cfg.sdOn = true ∧ o.fired = true := by
  simp [counted]

/-- One step stops iff the controller was running and either the gate answered `review`, or
    the firing is counted (the signal is on and fired at this step, `counted_iff`) and it is at
    least the R-th. -/
theorem step_stop_iff (cfg : Config) (s : State) (o : Obs) :
    isStop (step cfg s o).1 = true ↔
      s.stopped = false ∧
        (gateOf s o = some .review ∨ (counted cfg o = true ∧ cfg.R ≤ s.fires + 1)) := by
  by_cases hs : s.stopped = true
  · simp [step_of_stopped cfg o hs, isStop, hs]
  · have hs' : s.stopped = false := by simpa using hs
    by_cases hr : gateOf s o = some .review
    · simp [step_of_review cfg hs' hr, isStop, hs', hr]
    · cases hf : counted cfg o with
      | true =>
        by_cases hR : cfg.R ≤ s.fires + 1
        · simp [step_of_signalStop cfg hs' hr hf hR, isStop, hs', hR]
        · simp [step_of_warn cfg hs' hr hf hR, isStop, hs', hr, hR]
      | false =>
        rw [step_of_plain cfg hs' hr hf]
        cases hg : gateOf s o with
        | none => simp [isStop]
        | some a =>
          rw [hg] at hr
          cases a <;> simp_all [isStop]

theorem same_not_shrink (b a : List Nat) (h : Ident.same b a = true) :
    (a.all (fun i => b.contains i) && b.any (fun i => !(a.contains i))) = false := by
  simp only [Ident.same, Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨_, h2⟩ := h
  simp only [Bool.and_eq_false_iff, List.any_eq_false]
  right
  intro i hi
  have h3 := h2 i hi
  simp at h3
  simp [h3]

/-- Under the adapter's contract the gate answers `review` iff the failure set is non-empty,
    identical (as a set) to the previous result of the check, and no credit is left. -/
theorem gate_review_iff (st : Nat) (c : Pilot.Call) (hc : Contract c) :
    Ident.gate c.left st c.before c.after c.fresh c.finalOK = .review ↔
      c.after ≠ [] ∧ Ident.same c.before c.after = true ∧ st = 0 := by
  obtain ⟨hf, hok, hl⟩ := hc
  have hl' : ¬ c.left = 0 := by omega
  cases ha : c.after with
  | nil => simp [Ident.gate, hf, hok, ha]
  | cons x xs =>
    have hok' : c.finalOK = false := by rw [hok, ha]; rfl
    unfold Ident.gate
    rw [hf, hok', if_neg hl']
    cases hs : Ident.same c.before (x :: xs) with
    | true =>
      rw [same_not_shrink _ _ hs]
      by_cases hst : st = 0 <;> simp [hst]
    | false =>
      cases hsh : ((x :: xs).all (fun i => c.before.contains i) &&
          c.before.any (fun i => !((x :: xs).contains i))) <;> simp

theorem exec_of_stopped (cfg : Config) {s : State} (os : List Obs) (h : s.stopped = true) :
    exec cfg s os = s := by
  induction os with
  | nil => rfl
  | cons o os ih => simp only [exec, step_of_stopped cfg o h, ih]

/-- A step that leaves the controller running started from a running controller, did not get
    `review`, and counted the firing (if any) without reaching R. -/
theorem step_live (cfg : Config) (s : State) (o : Obs) (h : (step cfg s o).2.stopped = false) :
    s.stopped = false ∧
      (step cfg s o).2.fires = s.fires + (if counted cfg o = true then 1 else 0) ∧
      (counted cfg o = true → s.fires + 1 < cfg.R) := by
  by_cases hs : s.stopped = true
  · simp [step_of_stopped cfg o hs, hs] at h
  · have hs' : s.stopped = false := by simpa using hs
    by_cases hr : gateOf s o = some .review
    · simp [step_of_review cfg hs' hr] at h
    · cases hf : counted cfg o with
      | true =>
        by_cases hR : cfg.R ≤ s.fires + 1
        · simp [step_of_signalStop cfg hs' hr hf hR] at h
        · refine ⟨hs', ?_, ?_⟩
          · simp [step_of_warn cfg hs' hr hf hR]
          · intro _
            omega
      | false =>
        refine ⟨hs', ?_, ?_⟩
        · simp [step_of_plain cfg hs' hr hf]
        · intro h'
          cases h'

theorem exec_live_step (cfg : Config) (s : State) (o : Obs) (os : List Obs)
    (h : (exec cfg (step cfg s o).2 os).stopped = false) : (step cfg s o).2.stopped = false := by
  cases hst : (step cfg s o).2.stopped with
  | false => rfl
  | true =>
    rw [exec_of_stopped cfg os hst] at h
    rw [hst] at h
    cases h

/-- Along a run that has not stopped, every counted firing was counted by the state. -/
theorem exec_live_fires (cfg : Config) (s : State) (os : List Obs)
    (h : (exec cfg s os).stopped = false) :
    s.stopped = false ∧ (exec cfg s os).fires = s.fires + firings cfg os := by
  induction os generalizing s with
  | nil => simp_all [exec, firings]
  | cons o os ih =>
    simp only [exec] at h
    have hlive := exec_live_step cfg s o os h
    obtain ⟨_, h2⟩ := ih (step cfg s o).2 h
    obtain ⟨l1, l3, _⟩ := step_live cfg s o hlive
    refine ⟨l1, ?_⟩
    simp only [exec, firings, List.countP_cons] at h2 l3 ⊢
    rw [h2, l3]
    cases counted cfg o <;> simp <;> omega

/-- A running controller with the signal on has counted fewer than R firings (so it sent at most
    R - 1 warnings), when it started below R. -/
theorem warnings_lt (cfg : Config) (s : State) (os : List Obs)
    (h : (exec cfg s os).stopped = false) (hs : cfg.sdOn = true → s.fires < cfg.R) :
    cfg.sdOn = true → (exec cfg s os).fires < cfg.R := by
  induction os generalizing s with
  | nil => simpa [exec] using hs
  | cons o os ih =>
    simp only [exec] at h ⊢
    have hlive := exec_live_step cfg s o os h
    apply ih (step cfg s o).2 h
    intro hon
    obtain ⟨_, l3, l4⟩ := step_live cfg s o hlive
    rw [l3]
    cases hf : counted cfg o with
    | true =>
      have := l4 hf
      simp
      omega
    | false =>
      simp
      exact hs hon

/-- **When the controller stops (the precise statement).** From the initial state, after any
    observations `xs` that did not stop the controller, the next observation `o` (whose call, if
    any, satisfies the adapter's contract) stops it if and only if
      * the gate part: `o`'s call failed with a non-empty failure set identical to the previous
        result of the same check, and the plan changes answered along `xs` number exactly k (the
        credits are exhausted); or
      * the signal part: the StuckDetector signal is on, fired at `o`, and was counted exactly
        R - 1 times along `xs` (`o` is the R-th firing).
    (`hR`: R >= 1 when the signal is on, as `Config.valid` requires.) -/
theorem stop_iff (cfg : Config) (hR : cfg.sdOn = true → 1 ≤ cfg.R) (xs : List Obs) (o : Obs)
    (hc : ∀ c, o.call = some c → Contract c)
    (hlive : (exec cfg (State.init cfg) xs).stopped = false) :
    isStop (step cfg (exec cfg (State.init cfg) xs) o).1 = true ↔
      (∃ c, o.call = some c ∧ c.after ≠ [] ∧ Ident.same c.before c.after = true ∧
          changePlans (run cfg (State.init cfg) xs) = cfg.k) ∨
      (cfg.sdOn = true ∧ o.fired = true ∧ firings cfg xs + 1 = cfg.R) := by
  have hcr := credits_add_changePlans cfg (State.init cfg) xs
  have hfi := (exec_live_fires cfg (State.init cfg) xs hlive).2
  have hlt := warnings_lt cfg (State.init cfg) xs hlive (by
    intro hon
    have := hR hon
    rw [State.init_fires]
    omega)
  rw [State.init_credits] at hcr
  rw [State.init_fires, Nat.zero_add] at hfi
  rw [step_stop_iff, counted_iff]
  simp only [hlive, true_and]
  constructor
  · intro h
    rcases h with hg | ⟨⟨hon, hfo⟩, hle⟩
    · left
      unfold gateOf at hg
      cases hcall : o.call with
      | none => simp [hcall] at hg
      | some c =>
        simp only [hcall, Option.map_some', Option.some.injEq] at hg
        have := (gate_review_iff _ c (hc c hcall)).1 hg
        refine ⟨c, rfl, this.1, this.2.1, ?_⟩
        have := this.2.2
        omega
    · right
      have := hlt hon
      refine ⟨hon, hfo, ?_⟩
      omega
  · intro h
    rcases h with ⟨c, hcall, hne, hsame, hk⟩ | ⟨hon, hfo, heq⟩
    · left
      unfold gateOf
      rw [hcall]
      simp only [Option.map_some', Option.some.injEq]
      exact (gate_review_iff _ c (hc c hcall)).2 ⟨hne, hsame, by omega⟩
    · right
      refine ⟨⟨hon, hfo⟩, ?_⟩
      omega

/-! With the signal off, the controller is the frozen `Ident` controller. -/

/-- A verdict as the frozen `Ident` controller would print it (signal verdicts have no
    counterpart and never occur with the signal off). -/
def Verdict.toIdent : Verdict → Option Ident.Action
  | .gate a => some a
  | .stopGate => some .review
  | .warn _ => none
  | .stopSignal _ => none

/-- With the signal off, one step decides as `Ident.step` (same answer, same credits, same stop). -/
theorem step_sdOff_eq_ident (cfg : Config) (h : cfg.sdOn = false) (s : State) (c : Pilot.Call)
    (f : Bool) :
    (step cfg s ⟨some c, f⟩).1.bind Verdict.toIdent =
        (Ident.step ⟨s.credits, s.stopped⟩ c.left c.before c.after c.fresh c.finalOK).1 ∧
      (step cfg s ⟨some c, f⟩).2.credits =
        (Ident.step ⟨s.credits, s.stopped⟩ c.left c.before c.after c.fresh c.finalOK).2.credits ∧
      (step cfg s ⟨some c, f⟩).2.stopped =
        (Ident.step ⟨s.credits, s.stopped⟩ c.left c.before c.after c.fresh c.finalOK).2.stopped := by
  have hf : counted cfg ⟨some c, f⟩ = false := by simp [counted, h]
  by_cases hs : s.stopped = true
  · simp [step_of_stopped cfg _ hs, Ident.step, hs]
  · have hs' : s.stopped = false := by simpa using hs
    cases hg : Ident.gate c.left s.credits c.before c.after c.fresh c.finalOK with
    | review =>
      have hr : gateOf s ⟨some c, f⟩ = some .review := by simp [gateOf, hg]
      simp [step_of_review cfg hs' hr, Ident.step, hs', hg, Verdict.toIdent]
    | changePlan =>
      have hr : gateOf s ⟨some c, f⟩ ≠ some .review := by simp [gateOf, hg]
      have hc : gateOf s ⟨some c, f⟩ = some .changePlan := by simp [gateOf, hg]
      simp [step_of_plain cfg hs' hr hf, Ident.step, hs', hg, Verdict.toIdent, hc, newCredits]
    | done =>
      have hr : gateOf s ⟨some c, f⟩ ≠ some .review := by simp [gateOf, hg]
      have hc : gateOf s ⟨some c, f⟩ = some .done := by simp [gateOf, hg]
      simp [step_of_plain cfg hs' hr hf, Ident.step, hs', hg, Verdict.toIdent, hc, newCredits]
    | continueWork =>
      have hr : gateOf s ⟨some c, f⟩ ≠ some .review := by simp [gateOf, hg]
      have hc : gateOf s ⟨some c, f⟩ = some .continueWork := by simp [gateOf, hg]
      simp [step_of_plain cfg hs' hr hf, Ident.step, hs', hg, Verdict.toIdent, hc, newCredits]
    | explore =>
      have hr : gateOf s ⟨some c, f⟩ ≠ some .review := by simp [gateOf, hg]
      have hc : gateOf s ⟨some c, f⟩ = some .explore := by simp [gateOf, hg]
      simp [step_of_plain cfg hs' hr hf, Ident.step, hs', hg, Verdict.toIdent, hc, newCredits]

/-- With the signal off, a run decides as `Ident.run` on the same calls (the firing flags are
    ignored). In particular the improved operating point is the frozen primary's controller,
    `Ident`, run on the normalized failure ids. -/
theorem run_sdOff_eq_ident (cfg : Config) (h : cfg.sdOn = false) (s : State)
    (cs : List Pilot.Call) (fs : List Bool) (hlen : fs.length = cs.length) :
    (run cfg s ((cs.zip fs).map (fun p => ⟨some p.1, p.2⟩))).map (fun x => x.bind Verdict.toIdent) =
      Ident.run ⟨s.credits, s.stopped⟩ cs := by
  induction cs generalizing s fs with
  | nil => simp [run, Ident.run]
  | cons c cs ih =>
    cases fs with
    | nil => simp at hlen
    | cons f fs =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
      obtain ⟨e1, e2, e3⟩ := step_sdOff_eq_ident cfg h s c f
      simp only [List.zip_cons_cons, List.map_cons, run, Ident.run, List.cons.injEq]
      refine ⟨e1, ?_⟩
      rw [ih (step cfg s ⟨some c, f⟩).2 fs hlen, e2, e3]

theorem operatingPoint_sdOff : operatingPoint.sdOn = false := by decide

theorem operatingPoint_valid : operatingPoint.valid = true := by decide

end Pilot2

/- Pilot2's JSON-lines driver (controller mode for controller2.py's configurations).

   Run:  lean --run Pilot2.lean < in.jsonl > out.jsonl

   In:   {"config":{"name":"ident_k2_job_norm2","k":2,"pool":"job","detect":"norm2",
                    "family":"ident","sd":"none","R":0}}
         (a header with "sd" selects this mode; the earlier headers of Gate.lean keep theirs),
         then one line per observed step, trajectories contiguous, steps in order, every step of
         the trajectory as if the controller never stopped (the adapter does not know where Lean
         stops), each step with a gate call or a firing:
         {"id":..,"traj":String,"step":Nat,
          "call":{"left":Nat,"before":[Nat],"after":[Nat],"fresh":Bool,"finalOK":Bool} | null,
          "fired":"<rule name>" | null}
         `fired` must be null when sd = "none". The rule name is only echoed in the reason.
   Out:  a header {"config":..,"decider":..,"selected":Bool}, then one line per input line:
         {"id":..,"step":Nat,"stalls":Nat,"fires":Nat,"action":A,"reason":R,"gate":G}
         stalls / fires = the credits left and the firings counted before this step;
         A = "continueWork" | "explore" | "changePlan" | "done" (the gate, no firing),
             "warn" (a firing below the budget), "stop" (gate review or the R-th firing),
             or null (after the stop, or a step with neither a call nor a counted firing);
         R = "gate" | "gate_review" | "sd:<rule>" | null (controller2.py's reasons);
         G = the gate's answer at this step ("review" at a gate stop) or null.
         A header that is not a valid controller2.py configuration (k >= 1, pool "job",
         family "ident", detect "raw"|"norm2", sd "none" with R = 0 or "all"|"rae" with R >= 1, and
         the name controller2.py would give it) stops the run (exit 1), as does a trajectory that
         reappears after another one. A line that cannot be read gets "action":"stop" and an
         "error" field and the exit code is 1 (no row is dropped silently). -/
namespace Pilot2IO
open Lean

def detectStr : Pilot2.Detect → String
  | .raw => "raw"
  | .norm2 => "norm2"

def signalStr : Pilot2.Signal → String
  | .none => "none"
  | .all => "all"
  | .rae => "rae"

/-- controller2.py `Config2.name`. -/
def canonicalName (c : Pilot2.Config) : String :=
  let base := s!"ident_k{c.k}_job_{detectStr c.detect}"
  if c.sd == .none then base else base ++ s!"+sd_{signalStr c.sd}_R{c.R}"

def configJson (c : Pilot2.Config) : Json :=
  Json.mkObj [("name", toJson c.name), ("k", toJson c.k), ("pool", toJson "job"),
              ("detect", toJson (detectStr c.detect)), ("family", toJson "ident"),
              ("sd", toJson (signalStr c.sd)), ("R", toJson c.R)]

def parseConfig (j : Json) : Except String (Pilot2.Config) := do
  let c ← j.getObjVal? "config"
  let name ← c.getObjValAs? String "name"
  let k ← c.getObjValAs? Nat "k"
  let pool ← c.getObjValAs? String "pool"
  let family ← c.getObjValAs? String "family"
  let detectS ← c.getObjValAs? String "detect"
  let sdS ← c.getObjValAs? String "sd"
  let R ← c.getObjValAs? Nat "R"
  if pool != "job" then throw s!"pool {pool}: only \"job\" is ported"
  if family != "ident" then throw s!"family {family}: only \"ident\" is ported"
  let detect ← match detectS with
    | "raw" => pure Pilot2.Detect.raw
    | "norm2" => pure Pilot2.Detect.norm2
    | d => throw s!"detect {d}"
  let sd ← match sdS with
    | "none" => pure Pilot2.Signal.none
    | "all" => pure Pilot2.Signal.all
    | "rae" => pure Pilot2.Signal.rae
    | x => throw s!"sd {x}"
  let cfg : (Pilot2.Config) := { name, k, detect, sd, R }
  if !cfg.valid then throw s!"not a valid configuration (k >= 1; R = 0 iff sd = none): k {k} sd {sdS} R {R}"
  if name != canonicalName cfg then throw s!"name {name} != {canonicalName cfg}"
  pure cfg

structure Line where
  traj : String
  step : Nat
  obs : Pilot2.Obs
  rule : String

def parseCall (cj : Json) : Except String Pilot.Call := do
  let left ← cj.getObjValAs? Nat "left"
  let before ← cj.getObjValAs? (List Nat) "before"
  let after ← cj.getObjValAs? (List Nat) "after"
  let fresh ← cj.getObjValAs? Bool "fresh"
  let finalOK ← cj.getObjValAs? Bool "finalOK"
  pure { left, before, after, fresh, finalOK }

def parseLine (cfg : Pilot2.Config) (j : Json) : Except String Line := do
  let traj ← j.getObjValAs? String "traj"
  let step ← j.getObjValAs? Nat "step"
  let callJ ← j.getObjVal? "call"
  let call ← match callJ with
    | Json.null => pure none
    | cj => do let c ← parseCall cj; pure (some c)
  let firedJ ← j.getObjVal? "fired"
  let (fired, rule) ← match firedJ with
    | Json.null => pure (false, "")
    | Json.str r => pure (true, r)
    | _ => throw "fired: a rule name or null"
  if fired && !cfg.sdOn then throw "fired is given but the configuration has no StuckDetector signal"
  pure { traj, step, obs := { call, fired }, rule }

def gateJ : Option Ident.Action → Json
  | some a => toJson (Ident.actionStr a)
  | none => Json.null

/-- controller2.py's (action, reason, gate) for a verdict. -/
def verdictFields (v : Option Pilot2.Verdict) (rule : String) : List (String × Json) :=
  match v with
  | none => [("action", Json.null), ("reason", Json.null), ("gate", Json.null)]
  | some (.gate a) => [("action", toJson (Ident.actionStr a)), ("reason", toJson "gate"),
                       ("gate", toJson (Ident.actionStr a))]
  | some (.warn g) => [("action", toJson "warn"), ("reason", toJson ("sd:" ++ rule)), ("gate", gateJ g)]
  | some .stopGate => [("action", toJson "stop"), ("reason", toJson "gate_review"),
                       ("gate", toJson "review")]
  | some (.stopSignal g) => [("action", toJson "stop"), ("reason", toJson ("sd:" ++ rule)),
                             ("gate", gateJ g)]

def errorLine (idv : Json) (msg : String) : String :=
  (Json.mkObj [("id", idv), ("action", toJson "stop"), ("reason", toJson "input_error"),
               ("error", toJson msg)]).compress

/-- Runs `Pilot2.step` over the lines, one state per trajectory (the same fold as `Pilot2.run`).
    Returns the exit code: 0, or 1 after an unreadable line or a fatal input. -/
def loop (cfg : Pilot2.Config) (inp : IO.FS.Stream) (out : IO.FS.Stream) : IO UInt32 := do
  let mut cur : String := ""
  let mut started := false
  let mut seen : Std.HashSet String := {}
  let mut st := Pilot2.State.init cfg
  let mut errors := 0
  repeat
    let line ← inp.getLine
    if line.isEmpty then break
    let l := line.trim
    if l.isEmpty then continue
    match Json.parse l with
    | .error e =>
      errors := errors + 1
      out.putStrLn (errorLine Json.null ("parse_error: " ++ e))
    | .ok j =>
      let idv := (j.getObjVal? "id").toOption.getD Json.null
      match parseLine cfg j with
      | .error e =>
        errors := errors + 1
        out.putStrLn (errorLine idv ("input_error: " ++ e))
      | .ok c =>
        if !started || c.traj != cur then
          if seen.contains c.traj then
            out.putStrLn (errorLine idv ("fatal: trajectory reappears after another one: " ++ c.traj))
            return 1
          if started then seen := seen.insert cur
          cur := c.traj
          started := true
          st := Pilot2.State.init cfg
        let (v, st') := Pilot2.step cfg st c.obs
        out.putStrLn (Json.mkObj ([("id", idv), ("step", toJson c.step), ("stalls", toJson st.credits),
                                   ("fires", toJson st.fires)] ++ verdictFields v c.rule)).compress
        st := st'
  return (if errors == 0 then 0 else 1)

end Pilot2IO

def main : IO UInt32 := do
  let inp ← IO.getStdin
  let out ← IO.getStdout
  let mut first := ""
  repeat
    let line ← inp.getLine
    if line.isEmpty then break
    let l := line.trim
    if !l.isEmpty then
      first := l
      break
  if first.isEmpty then return 0
  let isHeader := match Lean.Json.parse first with
    | .ok j => (j.getObjVal? "config").toOption.isSome
    | .error _ => false
  if !isHeader then
    out.putStrLn (RepairIO.handleLine first)
    RepairIO.loop inp out
    return 0
  let j := (Lean.Json.parse first).toOption.getD Lean.Json.null
  -- controller2.py's configurations carry "sd"; the earlier headers (Gate.lean) do not.
  let isPilot2 := match j.getObjVal? "config" with
    | .ok c => (c.getObjVal? "sd").toOption.isSome
    | .error _ => false
  if isPilot2 then
    match Pilot2IO.parseConfig j with
    | .error e =>
      out.putStrLn (Lean.Json.mkObj [("error", Lean.toJson ("bad config header: " ++ e))]).compress
      return 1
    | .ok cfg =>
      out.putStrLn (Lean.Json.mkObj [("config", Pilot2IO.configJson cfg),
        ("decider", Lean.toJson "2b/lean/Pilot2.lean Pilot2.step (Ident.gate unchanged + StuckDetector budget)"),
        ("selected", Lean.toJson (cfg == Pilot2.operatingPoint))]).compress
      Pilot2IO.loop cfg inp out
  else
    match RepairIO.parseConfig j with
    | .error e =>
      out.putStrLn (Lean.Json.mkObj [("error", Lean.toJson ("bad config header: " ++ e))]).compress
      return 1
    | .ok cfg =>
      if cfg == Pilot.operatingPoint then
        out.putStrLn (Lean.Json.mkObj [("config", RepairIO.configJson cfg),
          ("decider", Lean.toJson "lean/Gate.lean Pilot.step (Repair.gate unchanged)")]).compress
        RepairIO.controllerLoop cfg Pilot.step RepairIO.actionStr inp out
      else if cfg == Ident.operatingPoint then
        out.putStrLn (Lean.Json.mkObj [("config", RepairIO.configJson cfg),
          ("decider", Lean.toJson "lean/Gate.lean Ident.step (Ident.gate, identical-only credits)")]).compress
        RepairIO.controllerLoop cfg Ident.step Ident.actionStr inp out
      else
        out.putStrLn (Lean.Json.mkObj [("error", Lean.toJson "config is not a ported operating point"),
          ("expected", Lean.Json.arr #[RepairIO.configJson Ident.operatingPoint,
                                       RepairIO.configJson Pilot.operatingPoint]),
          ("got", RepairIO.configJson cfg)]).compress
        return 1
