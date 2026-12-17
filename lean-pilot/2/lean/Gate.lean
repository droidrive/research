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
