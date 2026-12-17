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

#eval gate 8 1 [1,2,3,4,5] [1,2,3,4,5] true false
#eval gate 7 0 [1,2,3,4,5] [1,2,3,4,5] true false
#eval gate 7 0 [1,2,3,4,5] [2,4] true false
#eval gate 7 1 [1,2,3,4,5] [2,6] true false
#eval gate 7 1 [2,4] [] false true
#eval gate 7 1 [2,4] [] true true
#print axioms sound
#print axioms identical
#print axioms bounded
end Repair

