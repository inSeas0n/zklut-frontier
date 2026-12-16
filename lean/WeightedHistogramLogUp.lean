/-
  T2: Stage-Collapsed Weighted-Histogram LogUp (WH-LogUp) Completeness,
  Universal Partial-Fraction Residue Uniqueness, Out-of-Range Pole Detection,
  and Chunked Multiplicity Non-Wrap Guard.

  Lean 4.37.0 — Pure Init-only (0 Mathlib, 0 sorryAx, 0 native_decide, 0 grind).
-/

import KoalaBearAndK4

namespace ZKLUT.T2

open ZKLUT.T1

/-- Weighted index record (weight w = eq(r_i, i) * gamma_s, codeword index c in [0..255]). -/
structure BlockEntry where
  weight : Int
  code : Nat
  deriving Repr, DecidableEq

/-- Direct LUT evaluation sum over all committed block entries. -/
def directEval (T : Nat → Int) : List BlockEntry → Int
  | [] => 0
  | e :: rest => e.weight * T e.code + directEval T rest

/-- Stage-collapsed weighted histogram H[k] = sum_{e in L, e.code = k} e.weight. -/
def histWeight (L : List BlockEntry) (k : Nat) : Int :=
  match L with
  | [] => 0
  | e :: rest => (if e.code = k then e.weight else 0) + histWeight rest k

/-- Sum of f(k) over k = 0, 1, ..., m - 1. -/
def sumRange (m : Nat) (f : Nat → Int) : Int :=
  match m with
  | 0 => 0
  | n + 1 => sumRange n f + f n

theorem sumRange_eq_zero (m : Nat) (f : Nat → Int) (hf : ∀ k, k < m → f k = 0) :
    sumRange m f = 0 := by
  induction m with
  | zero => rfl
  | succ n ih =>
    simp only [sumRange]
    rw [ih (fun k hk => hf k (by omega)), hf n (by omega)]
    omega

theorem sumRange_add (m : Nat) (f g : Nat → Int) :
    sumRange m (fun k => f k + g k) = sumRange m f + sumRange m g := by
  induction m with
  | zero => simp [sumRange]
  | succ n ih =>
    simp only [sumRange, ih]
    omega

theorem sumRange_congr (m : Nat) (f g : Nat → Int) (h : ∀ k, k < m → f k = g k) :
    sumRange m f = sumRange m g := by
  induction m with
  | zero => rfl
  | succ n ih =>
    simp only [sumRange]
    rw [ih (fun k hk => h k (by omega)), h n (by omega)]

theorem sumRange_single (m c : Nat) (v : Int) (hc : c < m) :
    sumRange m (fun k => if c = k then v else 0) = v := by
  induction m with
  | zero => omega
  | succ n ih =>
    simp only [sumRange]
    by_cases hcn : c = n
    · subst hcn
      have hzero : sumRange c (fun k => if c = k then v else 0) = 0 :=
        sumRange_eq_zero c _ (fun k hk => by
          have hne : c ≠ k := by omega
          simp [hne])
      simp [hzero]
    · have hlt : c < n := by omega
      rw [ih hlt]
      simp [hcn]

/-- Universal Stage-Collapsed Signed-Histogram Identity:
    For ANY table size m (e.g. 256), ANY lookup table T, and ANY list of weighted block entries
    with codes < m, evaluating directEval T L equals dotting the collapsed histogram with T. -/
theorem stage_collapsed_histogram_identity
    (m : Nat) (T : Nat → Int) (L : List BlockEntry)
    (hbound : ∀ e, e ∈ L → e.code < m) :
    directEval T L = sumRange m (fun k => histWeight L k * T k) := by
  induction L with
  | nil =>
    simp only [directEval, histWeight]
    symm
    exact sumRange_eq_zero m _ (fun k _ => by simp)
  | cons e rest ih =>
    have he : e.code < m := hbound e (List.Mem.head rest)
    have hrest : ∀ x, x ∈ rest → x.code < m :=
      fun x hx => hbound x (List.Mem.tail e hx)
    simp only [directEval, histWeight]
    rw [ih hrest]
    have hsplit : sumRange m (fun k => ((if e.code = k then e.weight else 0) + histWeight rest k) * T k)
        = sumRange m (fun k => (if e.code = k then e.weight * T e.code else 0) + histWeight rest k * T k) := by
      apply sumRange_congr
      intro k _
      by_cases hck : e.code = k
      · subst hck; simp [Int.add_mul]
      · simp [hck]
    rw [hsplit, sumRange_add, sumRange_single m e.code (e.weight * T e.code) he]

/-- Product prod_{j < m} (z - j). -/
def prodAll (m : Nat) (z : Int) : Int :=
  match m with
  | 0 => 1
  | n + 1 => prodAll n z * (z - (n : Int))

/-- Product prod_{j < m, j ≠ k} (z - j). -/
def prodExcept (m k : Nat) (z : Int) : Int :=
  match m with
  | 0 => 1
  | n + 1 => prodExcept n k z * (if n = k then 1 else (z - (n : Int)))

/-- Cleared-denominator rational sum of histogram H over poles {0, ..., m - 1}. -/
def clearedHist (m : Nat) (H : Nat → Int) (z : Int) : Int :=
  sumRange m (fun k => H k * prodExcept m k z)

/-- Cleared-denominator rational sum of entry list L over poles {0, ..., m - 1}. -/
def clearedEntries (m : Nat) (L : List BlockEntry) (z : Int) : Int :=
  directEval (fun k => prodExcept m k z) L

/-- WH-LogUp Completeness: cleared-denominator rational sum over L equals clearedHist of histWeight L. -/
theorem wh_logup_cleared_completeness
    (m : Nat) (L : List BlockEntry) (z : Int)
    (hbound : ∀ e, e ∈ L → e.code < m) :
    clearedEntries m L z = clearedHist m (histWeight L) z :=
  stage_collapsed_histogram_identity m (fun k => prodExcept m k z) L hbound

theorem prodExcept_zero_at_other (m k j : Nat) (hj : j < m) (hne : j ≠ k) :
    prodExcept m k (j : Int) = 0 := by
  induction m with
  | zero => omega
  | succ n ih =>
    simp only [prodExcept]
    by_cases hjn : j = n
    · subst hjn
      simp [hne]
    · have hjlt : j < n := by omega
      rw [ih hjlt]
      simp

theorem prodExcept_nonzero_at_self (m k : Nat) :
    prodExcept m k (k : Int) ≠ 0 := by
  induction m with
  | zero =>
    simp [prodExcept]
  | succ n ih =>
    simp only [prodExcept]
    by_cases hnk : n = k
    · subst hnk
      simp only [↓reduceIte, Int.mul_one]
      exact ih
    · simp only [hnk, ↓reduceIte]
      have hdiff : (k : Int) - (n : Int) ≠ 0 := by omega
      exact Int.mul_ne_zero ih hdiff

/-- Exact Residue Extraction: evaluating clearedHist m H at pole k0 < m extracts H k0 * prodExcept m k0 k0. -/
theorem clearedHist_eval_at_pole (m k0 : Nat) (H : Nat → Int) (hk0 : k0 < m) :
    clearedHist m H (k0 : Int) = H k0 * prodExcept m k0 (k0 : Int) := by
  unfold clearedHist
  have hcongr : sumRange m (fun k => H k * prodExcept m k (k0 : Int))
      = sumRange m (fun k => if k0 = k then H k0 * prodExcept m k0 (k0 : Int) else 0) := by
    apply sumRange_congr
    intro k _
    by_cases hkk : k0 = k
    · subst hkk; simp
    · simp only [hkk, ↓reduceIte]
      rw [prodExcept_zero_at_other m k k0 hk0 hkk]
      simp
  rw [hcongr, sumRange_single m k0 _ hk0]

/-- Universal Partial-Fraction Residue Uniqueness (WH-LogUp Soundness):
    If two histogram functions H1, H2 produce identical cleared-denominator rational functions,
    then H1 k = H2 k for EVERY bin k < m. -/
theorem wh_logup_unique_residue_soundness
    (m : Nat) (H1 H2 : Nat → Int)
    (heq : ∀ z : Int, clearedHist m H1 z = clearedHist m H2 z) :
    ∀ k, k < m → H1 k = H2 k := by
  intro k hk
  have hpole := heq (k : Int)
  rw [clearedHist_eval_at_pole m k H1 hk, clearedHist_eval_at_pole m k H2 hk] at hpole
  have hnz := prodExcept_nonzero_at_self m k
  exact Int.eq_of_mul_eq_mul_right hnz hpole

theorem prodAll_nonzero_above (m c : Nat) (hc : m ≤ c) :
    prodAll m (c : Int) ≠ 0 := by
  induction m with
  | zero =>
    simp [prodAll]
  | succ n ih =>
    simp only [prodAll]
    have hlt : n ≤ c := by omega
    have hdiff : (c : Int) - (n : Int) ≠ 0 := by omega
    exact Int.mul_ne_zero (ih hlt) hdiff

/-- Universal Out-of-Range Pole Detection:
    An out-of-range entry (cStar >= m) with nonzero weight wStar != 0 CANNOT be matched
    by ANY in-range histogram H over {0, ..., m - 1}. -/
theorem wh_logup_oor_pole_detection
    (m cStar : Nat) (wStar : Int) (H : Nat → Int)
    (hc : m ≤ cStar) (hw : wStar ≠ 0) :
    wStar * prodAll m (cStar : Int) + ((cStar : Int) - (cStar : Int)) * clearedHist m H (cStar : Int) ≠ 0 := by
  simp only [Int.sub_self, Int.zero_mul, Int.add_zero]
  exact Int.mul_ne_zero hw (prodAll_nonzero_above m cStar hc)

/-- Chunked LogUp Multiplicity Guard: strictly bounded multiplicity 1 <= cnt < koalaBearP
    can never vanish modulo koalaBearP. -/
theorem logup_chunk_no_wrap (cnt : Nat) (hpos : 1 ≤ cnt) (hlt : cnt < koalaBearP) :
    cnt % koalaBearP ≠ 0 := by
  rw [Nat.mod_eq_of_lt hlt]
  omega

end ZKLUT.T2
