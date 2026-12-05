/-
  machine-checked core lemmas of the branch-and-bound lower bound, appendix a of the full report
  (validity of the branch-and-bound bound).

  model: the evaluation simulator's per-second point queue, `atsc/simulate.py`,
    q ← q + a;  q ← q - min(q, s) when green.
  vehicles are counted in units of 1/3600, so a saturation flow of s veh/h is an
  integer service of s units per second and the update is exact on `Nat`
  (truncated subtraction is the `min`).

  checked with lean 4 core only (no mathlib): `lean proofs/Bound.lean`.
-/

namespace Bound

/-- one second of a point queue: arrivals `a`, service `s` while green. -/
def step (q a s : Nat) (green : Bool) : Nat :=
  q + a - (if green then s else 0)

/-- queue trajectory from initial queue `q0` under green indicator `g`. -/
def queue (a : Nat → Nat) (s : Nat) (g : Nat → Bool) (q0 : Nat) : Nat → Nat
  | 0 => q0
  | t + 1 => step (queue a s g q0 t) (a t) s (g t)

/-- comparison lemma: a larger green window and a smaller initial queue give a
    queue that is no larger at every second. proposition 1 is `q0' = q0`. -/
theorem queue_mono (a : Nat → Nat) (s : Nat) (g g' : Nat → Bool) (q0 q0' : Nat)
    (hg : ∀ t, g t = true → g' t = true) (h0 : q0' ≤ q0) :
    ∀ t, queue a s g' q0' t ≤ queue a s g q0 t := by
  intro t
  induction t with
  | zero => exact h0
  | succ t ih =>
    simp only [queue, step]
    cases hgt : g t
    · cases g' t <;> simp <;> omega
    · simp [hg t hgt]
      omega

/-- delay over a horizon of `T` seconds: the queue integral. -/
def total (q : Nat → Nat) : Nat → Nat
  | 0 => 0
  | T + 1 => total q T + q T

theorem total_mono (q q' : Nat → Nat) (h : ∀ t, q' t ≤ q t) :
    ∀ T, total q' T ≤ total q T := by
  intro T
  induction T with
  | zero => exact Nat.le_refl 0
  | succ T ih => exact Nat.add_le_add ih (h T)

/-- worst of the first `n` approaches. -/
def worst (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => max (worst f n) (f n)

theorem worst_mono (f f' : Nat → Nat) (h : ∀ i, f' i ≤ f i) :
    ∀ n, worst f' n ≤ worst f n := by
  intro n
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [worst]
    have := h n
    omega

/-- a green window `[st, en)` of the cycle. -/
def window (st en : Nat) (t : Nat) : Bool :=
  decide (st ≤ t ∧ t < en)

/-- the hull of the windows a stage could still occupy contains each of them. -/
theorem hull_contains (st en hs he : Nat) (h1 : hs ≤ st) (h2 : en ≤ he) :
    ∀ t, window st en t = true → window hs he t = true := by
  intro t ht
  simp only [window, decide_eq_true_eq] at ht ⊢
  omega

/-- the queue terms of the objective (delay integral, residual queue at the
    horizon end, worst approach) with nonnegative integer weights. -/
def queueCost (wd wr wb T : Nat) (q : Nat → Nat) (app : Nat → Nat) (n : Nat) : Nat :=
  wd * total q T + wr * q T + wb * worst app n

/-- lower bound for one lane group: evaluating its queue under the hull of the
    windows its stage could occupy, from a queue no larger than the true one,
    never exceeds the cost of any completion. -/
theorem hull_bound (a : Nat → Nat) (s wd wr T : Nat) (st en hs he q0 q0' : Nat)
    (h1 : hs ≤ st) (h2 : en ≤ he) (h0 : q0' ≤ q0) :
    wd * total (queue a s (window hs he) q0') T + wr * queue a s (window hs he) q0' T
      ≤ wd * total (queue a s (window st en) q0) T + wr * queue a s (window st en) q0 T := by
  have hq := queue_mono a s (window st en) (window hs he) q0 q0' (hull_contains st en hs he h1 h2) h0
  exact Nat.add_le_add (Nat.mul_le_mul_left wd (total_mono _ _ hq T)) (Nat.mul_le_mul_left wr (hq T))

/-- the queue part of the objective is monotone: pointwise smaller queues on every
    lane group and smaller per-approach delays give a cost no larger. -/
theorem queueCost_mono (wd wr wb T n : Nat) (q q' app app' : Nat → Nat)
    (hq : ∀ t, q' t ≤ q t) (ha : ∀ i, app' i ≤ app i) :
    queueCost wd wr wb T q' app' n ≤ queueCost wd wr wb T q app n := by
  simp only [queueCost]
  exact Nat.add_le_add (Nat.add_le_add (Nat.mul_le_mul_left wd (total_mono q q' hq T))
    (Nat.mul_le_mul_left wr (hq T))) (Nat.mul_le_mul_left wb (worst_mono app app' ha n))

/-- change cost of the unassigned stages: if they share `r` seconds of green and
    had `p` in total in the previous cycle, they move at least `|r - p|`. -/
def sumG : List (Int × Int) → Int
  | [] => 0
  | x :: xs => x.1 + sumG xs

def sumP : List (Int × Int) → Int
  | [] => 0
  | x :: xs => x.2 + sumP xs

def moved : List (Int × Int) → Nat
  | [] => 0
  | x :: xs => (x.1 - x.2).natAbs + moved xs

theorem moved_ge (xs : List (Int × Int)) : (sumG xs - sumP xs).natAbs ≤ moved xs := by
  induction xs with
  | nil => simp [sumG, sumP, moved]
  | cons x xs ih =>
    simp only [sumG, sumP, moved]
    have e : x.1 + sumG xs - (x.2 + sumP xs) = (x.1 - x.2) + (sumG xs - sumP xs) := by omega
    rw [e]
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add_left ih _)

end Bound
