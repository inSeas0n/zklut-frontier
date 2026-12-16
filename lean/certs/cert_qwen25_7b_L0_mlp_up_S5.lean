/-
  SPDX-License-Identifier: CC0-1.0
  Auto-emitted Pure Init-Only Lean 4.37.0 Layer Certificate for `qwen25_7b_L0_mlp_up_S5`.
  Parameters: m_out=18944, G=224, S=5,
              max_x=127, max_scale_gamma=255,
              shift_k=14 (2^k=16384).
  Zero Mathlib, zero sorryAx, zero native_decide, zero grind.
-/

namespace ZKLUT.Cert.qwen25_7b_L0_mlp_up_S5

def koalaBearP : Nat := 2130706433
def mOut : Nat := 18944
def gBlocks : Nat := 224
def nStages : Nat := 5
def maxAbsX : Nat := 127
def maxScaleGamma : Nat := 255
def maxAbsAcc : Nat := 16 * gBlocks * maxAbsX * maxScaleGamma
def shiftK : Nat := 14
def shiftMul : Int := 16384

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

/-- 1. Concrete Layer Wrap-Free Accumulation Margin: 2 * maxAbsAcc < koalaBearP. -/
theorem layer_max_acc_lt_half_p : 2 * maxAbsAcc < koalaBearP := by decide

/-- 2. Layer Accumulation Congruence Soundness over KoalaBear F_p. -/
theorem layer_acc_wrap_free (a b q : Int)
    (ha_lo : -(116067840 : Int) ≤ a) (ha_hi : a ≤ (116067840 : Int))
    (hb_lo : -(116067840 : Int) ≤ b) (hb_hi : b ≤ (116067840 : Int))
    (hdiv : a - b = q * (koalaBearP : Int)) :
    a = b := by
  apply mod_eq_implies_int_eq (koalaBearP : Int) a b q (by decide) _ _ hdiv
  · change -(2130706433 : Int) < a - b; omega
  · change a - b < (2130706433 : Int); omega

/-- 3. Stage-Collapsed LogUp Non-Wrap Entry Guard: M * G * S < koalaBearP. -/
theorem layer_logup_entries_lt_p : mOut * gBlocks * nStages < koalaBearP := by decide

theorem layer_logup_nonzero_cnt_no_wrap (cnt : Nat)
    (hpos : 1 ≤ cnt) (hle : cnt ≤ 21217280) :
    cnt % koalaBearP ≠ 0 := by
  have hlt : cnt < koalaBearP := by
    have hbound : 21217280 < koalaBearP := by decide
    omega
  rw [Nat.mod_eq_of_lt hlt]
  omega

/-- 4. Shift-Tight Right-Shift Anti-Forgery Theorem for shift_k=14 (closes Z3-3a). -/
theorem layer_sra_right_shift_tight_sound (acc c rem q : Int)
    (hacc_lo : -(536870912 : Int) < acc) (hacc_hi : acc < (536870912 : Int))
    (hSc_lo : -(536870912 : Int) ≤ shiftMul * c) (hSc_hi : shiftMul * c ≤ (536870912 : Int))
    (hrem_lo : 0 ≤ rem) (hrem_hi : rem < shiftMul)
    (hdiv : acc - (shiftMul * c + rem) = q * (koalaBearP : Int)) :
    acc = shiftMul * c + rem := by
  apply mod_eq_implies_int_eq (koalaBearP : Int) acc (shiftMul * c + rem) q (by decide) _ _ hdiv
  · change -(2130706433 : Int) < acc - ((16384 : Int) * c + rem)
    change -(536870912 : Int) ≤ (16384 : Int) * c at hSc_lo
    change (16384 : Int) * c ≤ (536870912 : Int) at hSc_hi
    change rem < (16384 : Int) at hrem_hi
    omega
  · change acc - ((16384 : Int) * c + rem) < (2130706433 : Int)
    change -(536870912 : Int) ≤ (16384 : Int) * c at hSc_lo
    change (16384 : Int) * c ≤ (536870912 : Int) at hSc_hi
    change rem < (16384 : Int) at hrem_hi
    omega

/-- 5. Guarded Left-Shift Anti-Forgery Theorem for shift_k=14 (closes Sable Remark 1). -/
theorem layer_sra_left_shift_sound (acc c q : Int)
    (hacc_lo : -(8388608 : Int) ≤ shiftMul * acc) (hacc_hi : shiftMul * acc ≤ (8388608 : Int))
    (hc_lo : -(8388608 : Int) ≤ c) (hc_hi : c ≤ (8388608 : Int))
    (hdiv : shiftMul * acc - c = q * (koalaBearP : Int)) :
    shiftMul * acc = c := by
  apply mod_eq_implies_int_eq (koalaBearP : Int) (shiftMul * acc) c q (by decide) _ _ hdiv
  · change -(2130706433 : Int) < (16384 : Int) * acc - c
    change -(8388608 : Int) ≤ (16384 : Int) * acc at hacc_lo
    change (16384 : Int) * acc ≤ (8388608 : Int) at hacc_hi
    omega
  · change (16384 : Int) * acc - c < (2130706433 : Int)
    change -(8388608 : Int) ≤ (16384 : Int) * acc at hacc_lo
    change (16384 : Int) * acc ≤ (8388608 : Int) at hacc_hi
    omega

#print axioms layer_max_acc_lt_half_p
#print axioms layer_acc_wrap_free
#print axioms layer_logup_entries_lt_p
#print axioms layer_logup_nonzero_cnt_no_wrap
#print axioms layer_sra_right_shift_tight_sound
#print axioms layer_sra_left_shift_sound

end ZKLUT.Cert.qwen25_7b_L0_mlp_up_S5
