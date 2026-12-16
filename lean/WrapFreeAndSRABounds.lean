/-
  T3: Wrap-Free KoalaBear Accumulation Bounds & Shift-Tight Bounded-SRA Anti-Forgery Theorems
  (Formally closing Sable arXiv:2611.14083 Remark 1 left-shift forgery AND loose right-shift forgery).

  Lean 4.37.0 — Pure Init-only (0 Mathlib, 0 sorryAx, 0 native_decide, 0 grind).
-/

import KoalaBearAndK4

namespace ZKLUT.T3

open ZKLUT.T1

/-- Universal Wrap-Free Equivalence: if |a - b| < p and p | (a - b), then a = b over Int. -/
theorem mod_eq_implies_int_eq (p a b q : Int)
    (hp : p > 0)
    (hlo : -p < a - b)
    (hhi : a - b < p)
    (hdiv : a - b = q * p) :
    a = b := by
  have hq0 : q = 0 := by
    by_cases hq_pos : q ≥ 1
    · have h1 : (1 : Int) * p ≤ q * p := Int.mul_le_mul_of_nonneg_right hq_pos (by omega)
      omega
    · by_cases hq_neg : q ≤ -1
      · have h2 : q * p ≤ (-1 : Int) * p := Int.mul_le_mul_of_nonneg_right hq_neg (by omega)
        omega
      · omega
  subst hq0
  omega

/-- Generic Half-Modulus Wrap-Free Corollary: if |a| < p/2 and |b| < p/2 and p | (a - b), then a = b. -/
theorem half_range_wrap_free (p a b q : Int)
    (hp : p > 0)
    (ha_lo : -p / 2 < a) (ha_hi : a < p / 2)
    (hb_lo : -p / 2 < b) (hb_hi : b < p / 2)
    (hdiv : a - b = q * p) :
    a = b := by
  apply mod_eq_implies_int_eq p a b q hp _ _ hdiv
  · omega
  · omega

/-- Concrete Qwen2.5-7B MLP K(4) 8-bit-scaled accumulation headroom:
    3584 * 127 * 255 = 116,067,840 < koalaBearP / 2 = 1,065,353,216 (> 9.1x safety factor). -/
theorem qwen7b_mlp_k4_max_acc_lt_half_p :
    (3584 * 127 * 255 : Int) * 2 < (koalaBearP : Int) := by decide

theorem qwen7b_mlp_k4_wrap_free (a b q : Int)
    (ha_lo : -(3584 * 127 * 255) ≤ a) (ha_hi : a ≤ 3584 * 127 * 255)
    (hb_lo : -(3584 * 127 * 255) ≤ b) (hb_hi : b ≤ 3584 * 127 * 255)
    (hdiv : a - b = q * (koalaBearP : Int)) :
    a = b := by
  apply mod_eq_implies_int_eq (koalaBearP : Int) a b q (by decide) _ _ hdiv
  · change -(2130706433 : Int) < a - b; omega
  · change a - b < (2130706433 : Int); omega

/-- Closing Sable Remark 1 (Left-Shift Anti-Forgery Theorem):
    With A_max = 2^23 and shift multiplier S = 2^s (1 <= S <= 2^14), enforcing the SRA bound
    |acc| <= A_max / S and |c| <= A_max forces 2^s * acc = c over Int whenever congruent mod koalaBearP. -/
theorem sra_left_shift_sound (S acc c q : Int)
    (hS_lo : 1 ≤ S)
    (hacc_lo : -(8388608 : Int) ≤ S * acc)
    (hacc_hi : S * acc ≤ (8388608 : Int))
    (hc_lo : -(8388608 : Int) ≤ c)
    (hc_hi : c ≤ (8388608 : Int))
    (hdiv : S * acc - c = q * (koalaBearP : Int)) :
    S * acc = c := by
  have _ := hS_lo
  apply mod_eq_implies_int_eq (koalaBearP : Int) (S * acc) c q (by decide) _ _ hdiv
  · change -(2130706433 : Int) < S * acc - c; omega
  · change S * acc - c < (2130706433 : Int); omega

/-- Closing Loose Right-Shift Forgery (Z3-3a Catch):
    For right shift by k <= 14 (S = 2^k <= 16384), enforcing |acc| < 2^29,
    SHIFT-TIGHT |S * c| <= 2^29 (i.e. |c| <= 2^(29-k)), and 0 <= rem < S
    forces acc = S * c + rem identically over Int whenever congruent mod koalaBearP. -/
theorem sra_right_shift_tight_sound (S acc c rem q : Int)
    (hS_lo : 1 ≤ S) (hS_hi : S ≤ 16384)
    (hacc_lo : -(536870912 : Int) < acc) (hacc_hi : acc < 536870912)
    (hSc_lo : -(536870912 : Int) ≤ S * c) (hSc_hi : S * c ≤ 536870912)
    (hrem_lo : 0 ≤ rem) (hrem_hi : rem < S)
    (hdiv : acc - (S * c + rem) = q * (koalaBearP : Int)) :
    acc = S * c + rem := by
  have _ := hS_lo
  apply mod_eq_implies_int_eq (koalaBearP : Int) acc (S * c + rem) q (by decide) _ _ hdiv
  · change -(2130706433 : Int) < acc - (S * c + rem); omega
  · change acc - (S * c + rem) < (2130706433 : Int); omega

/-- Explicit Z3-witnessed proof that dropping the shift-tight right-shift bound ALLOWS forgery:
    at k = 14 (S = 16384), acc = -536870911, c = 97280 (|c| <= 2^23!), rem = 2,
    acc - (S * c + rem) = -1 * koalaBearP yet acc != S * c + rem! -/
theorem sra_right_shift_loose_forgery_exists :
    ∃ (acc c rem q : Int),
      -(536870912 : Int) < acc ∧ acc < 536870912 ∧
      -(8388608 : Int) ≤ c ∧ c ≤ 8388608 ∧
      0 ≤ rem ∧ rem < 16384 ∧
      acc - (16384 * c + rem) = q * (koalaBearP : Int) ∧
      acc ≠ 16384 * c + rem := by
  refine ⟨-536870911, 97280, 2, -1, ?_⟩
  decide

/-- Explicit Z3-witnessed proof that dropping the Sable Remark 1 left-shift bound ALLOWS forgery:
    at s = 8 (S = 256), acc = 8290305, c = -8388353 (|c| <= 2^23!),
    256 * acc - c = 1 * koalaBearP yet 256 * acc != c! -/
theorem sra_left_shift_unguarded_forgery_exists :
    ∃ (acc c q : Int),
      -(268435456 : Int) < acc ∧ acc < 268435456 ∧
      -(8388608 : Int) ≤ c ∧ c ≤ 8388608 ∧
      256 * acc - c = q * (koalaBearP : Int) ∧
      256 * acc ≠ c := by
  refine ⟨8290305, -8388353, 1, ?_⟩
  decide

end ZKLUT.T3
