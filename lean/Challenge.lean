import ZKLUTFrontier

/-!
# The Theorems of ZKLUT-Frontier, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`).
- Each theorem `example` restates all 24 audited headline theorems across the four core paper
  theorem families (`T1`–`T4`) with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Classical.choice, Quot.sound}` (`8` zero-axiom,
  `1` `[propext]`-only, `15` `[propext, Classical.choice, Quot.sound]`; `0` `sorryAx`,
  `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` custom axioms).
-/

open ZKLUT.T1
open ZKLUT.T2
open ZKLUT.T3
open ZKLUT.T4

namespace ZKLUT.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example : koalaBearP = 2130706433 := rfl

example : kMask 0 = 0x0000 ∧ kMask 1 = 0x6AC0 ∧ kMask 2 = 0xC6A0 ∧ kMask 3 = 0x24E8 ∧
    kMask 4 = 0x7228 ∧ kMask 5 = 0xB848 ∧ kMask 6 = 0x1E88 ∧ kMask 7 = 0x5C60 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

example (n : Nat) :
    parity4 n = (((n &&& 1) + ((n >>> 1) &&& 1) + ((n >>> 2) &&& 1) + ((n >>> 3) &&& 1)) &&& 1) :=
  rfl

example (c x : Nat) :
    k4Coord c x =
      if ((((c >>> 7) &&& 1) ^^^ (((kMask ((c >>> 4) &&& 7)) >>> x) &&& 1) ^^^ parity4 ((c &&& 15) &&& x)) &&& 1) == 1
      then -1 else 1 := rfl

example (h : Nat) (f : Nat → Int) (i : Nat) :
    fwhtStage h f i = if (i &&& h) == 0 then f i + f (i ||| h) else f (i ^^^ h) - f i := rfl

example (f : Nat → Int) :
    fwht16 f = fwhtStage 8 (fwhtStage 4 (fwhtStage 2 (fwhtStage 1 f))) := rfl

example (r : Nat) (f : Nat → Int) (idx : Nat) :
    bentTwist r f idx = if (((kMask r) >>> idx) &&& 1) == 1 then -(f idx) else f idx := rfl

example (f : Nat → Int) (c : Nat) :
    k4Lut256 f c =
      if ((c >>> 7) &&& 1) == 1 then
        -(fwht16 (bentTwist ((c >>> 4) &&& 7) f) (c &&& 15))
      else
        fwht16 (bentTwist ((c >>> 4) &&& 7) f) (c &&& 15) := rfl

example (j i : Nat) : basis16 j i = if i == j then 1 else 0 := rfl

example (a b : Nat → Int) : vecAdd a b = fun i => a i + b i := rfl
example (s : Int) (a : Nat → Int) : vecScale s a = fun i => s * a i := rfl
example : vecZero = fun (_ : Nat) => (0 : Int) := rfl

example : batchFold [] = vecZero := rfl
example (w : Int) (x : Nat → Int) (rest : List (Int × (Nat → Int))) :
    batchFold ((w, x) :: rest) = vecAdd (vecScale w x) (batchFold rest) := rfl

example (L : (Nat → Int) → Int) : weightedSum L [] = 0 := rfl
example (L : (Nat → Int) → Int) (w : Int) (x : Nat → Int) (rest : List (Int × (Nat → Int))) :
    weightedSum L ((w, x) :: rest) = w * L x + weightedSum L rest := rfl

example (T : Nat → Int) : directEval T [] = 0 := rfl
example (T : Nat → Int) (e : BlockEntry) (rest : List BlockEntry) :
    directEval T (e :: rest) = e.weight * T e.code + directEval T rest := rfl

example (k : Nat) : histWeight [] k = 0 := rfl
example (e : BlockEntry) (rest : List BlockEntry) (k : Nat) :
    histWeight (e :: rest) k = (if e.code = k then e.weight else 0) + histWeight rest k := rfl

example (f : Nat → Int) : sumRange 0 f = 0 := rfl
example (n : Nat) (f : Nat → Int) : sumRange (n + 1) f = sumRange n f + f n := rfl

example (z : Int) : prodAll 0 z = 1 := rfl
example (n : Nat) (z : Int) : prodAll (n + 1) z = prodAll n z * (z - (n : Int)) := rfl

example (k : Nat) (z : Int) : prodExcept 0 k z = 1 := rfl
example (n k : Nat) (z : Int) :
    prodExcept (n + 1) k z = prodExcept n k z * (if n = k then 1 else (z - (n : Int))) := rfl

example (m : Nat) (H : Nat → Int) (z : Int) :
    clearedHist m H z = sumRange m (fun k => H k * prodExcept m k z) := rfl

example (m : Nat) (L : List BlockEntry) (z : Int) :
    clearedEntries m L z = directEval (fun k => prodExcept m k z) L := rfl

example : q4 = koalaBearP ^ 4 := rfl
example : nRS = 2 ^ 24 := rfl

example : listSum [] = 0 := rfl
example (x : Int) (xs : List Int) : listSum (x :: xs) = x + listSum xs := rfl

example (rho : Int) (r : List Int) : maskTrace rho [] r = [] := rfl
example (rho : Int) (g : Int) (gs : List Int) (r : Int) (rs : List Int) :
    maskTrace rho (g :: gs) (r :: rs) = (g + rho * r) :: maskTrace rho gs rs := rfl

/-! ## Theorem Family T1: KoalaBear Prime, Exact K(4) FWHT16 & Batch-Commuting Linearity -/

example : koalaBearP = 2 ^ 31 - 2 ^ 24 + 1 :=
  koalaBearP_eq_formula

example : (koalaBearP - 1) % (2 ^ 24) = 0 ∧ (koalaBearP - 1) / (2 ^ 24) = 127 :=
  koalaBearP_two_adicity

example : checkK4FwhtBasisAll = true :=
  k4_fwht16_exact_on_all_16_basis_and_256_codewords

example (a b : Nat → Int) (c : Nat) :
    k4Lut256 (vecAdd a b) c = k4Lut256 a c + k4Lut256 b c :=
  k4Lut256_add a b c

example (s : Int) (a : Nat → Int) (c : Nat) :
    k4Lut256 (vecScale s a) c = s * k4Lut256 a c :=
  k4Lut256_scale s a c

example (L : (Nat → Int) → Int)
    (hL_zero : L vecZero = 0)
    (hL_add : ∀ a b, L (vecAdd a b) = L a + L b)
    (hL_scale : ∀ s a, L (vecScale s a) = s * L a)
    (batch : List (Int × (Nat → Int))) :
    weightedSum L batch = L (batchFold batch) :=
  batch_commuting_linearity L hL_zero hL_add hL_scale batch

example (c : Nat) (batch : List (Int × (Nat → Int))) :
    (weightedSum (fun x => k4Lut256 x c) batch) % (koalaBearP : Int) =
    (k4Lut256 (batchFold batch) c) % (koalaBearP : Int) :=
  batch_commuting_k4_fwht16_mod_koalaBear c batch

/-! ## Theorem Family T2: Stage-Collapsed Weighted-Histogram LogUp Completeness & Soundness -/

example (m : Nat) (T : Nat → Int) (L : List BlockEntry)
    (hbound : ∀ e, e ∈ L → e.code < m) :
    directEval T L = sumRange m (fun k => histWeight L k * T k) :=
  stage_collapsed_histogram_identity m T L hbound

example (m : Nat) (L : List BlockEntry) (z : Int)
    (hbound : ∀ e, e ∈ L → e.code < m) :
    clearedEntries m L z = clearedHist m (histWeight L) z :=
  wh_logup_cleared_completeness m L z hbound

example (m : Nat) (H1 H2 : Nat → Int)
    (heq : ∀ z : Int, clearedHist m H1 z = clearedHist m H2 z) :
    ∀ k, k < m → H1 k = H2 k :=
  wh_logup_unique_residue_soundness m H1 H2 heq

example (m cStar : Nat) (wStar : Int) (H : Nat → Int)
    (hc : m ≤ cStar) (hw : wStar ≠ 0) :
    wStar * prodAll m (cStar : Int) + ((cStar : Int) - (cStar : Int)) * clearedHist m H (cStar : Int) ≠ 0 :=
  wh_logup_oor_pole_detection m cStar wStar H hc hw

example (cnt : Nat) (hpos : 1 ≤ cnt) (hlt : cnt < koalaBearP) :
    cnt % koalaBearP ≠ 0 :=
  logup_chunk_no_wrap cnt hpos hlt

/-! ## Theorem Family T3: Wrap-Free KoalaBear Accumulation & Shift-Tight SRA Anti-Forgery -/

example (p a b q : Int)
    (hp : p > 0)
    (hlo : -p < a - b)
    (hhi : a - b < p)
    (hdiv : a - b = q * p) :
    a = b :=
  mod_eq_implies_int_eq p a b q hp hlo hhi hdiv

example (a b q : Int)
    (ha_lo : -(3584 * 127 * 255) ≤ a) (ha_hi : a ≤ 3584 * 127 * 255)
    (hb_lo : -(3584 * 127 * 255) ≤ b) (hb_hi : b ≤ 3584 * 127 * 255)
    (hdiv : a - b = q * (koalaBearP : Int)) :
    a = b :=
  qwen7b_mlp_k4_wrap_free a b q ha_lo ha_hi hb_lo hb_hi hdiv

example (S acc c q : Int)
    (hS_lo : 1 ≤ S)
    (hacc_lo : -(8388608 : Int) ≤ S * acc)
    (hacc_hi : S * acc ≤ (8388608 : Int))
    (hc_lo : -(8388608 : Int) ≤ c)
    (hc_hi : c ≤ (8388608 : Int))
    (hdiv : S * acc - c = q * (koalaBearP : Int)) :
    S * acc = c :=
  sra_left_shift_sound S acc c q hS_lo hacc_lo hacc_hi hc_lo hc_hi hdiv

example (S acc c rem q : Int)
    (hS_lo : 1 ≤ S) (hS_hi : S ≤ 16384)
    (hacc_lo : -(536870912 : Int) < acc) (hacc_hi : acc < 536870912)
    (hSc_lo : -(536870912 : Int) ≤ S * c) (hSc_hi : S * c ≤ 536870912)
    (hrem_lo : 0 ≤ rem) (hrem_hi : rem < S)
    (hdiv : acc - (S * c + rem) = q * (koalaBearP : Int)) :
    acc = S * c + rem :=
  sra_right_shift_tight_sound S acc c rem q hS_lo hS_hi hacc_lo hacc_hi hSc_lo hSc_hi hrem_lo hrem_hi hdiv

example :
    ∃ (acc c rem q : Int),
      -(536870912 : Int) < acc ∧ acc < 536870912 ∧
      -(8388608 : Int) ≤ c ∧ c ≤ 8388608 ∧
      0 ≤ rem ∧ rem < 16384 ∧
      acc - (16384 * c + rem) = q * (koalaBearP : Int) ∧
      acc ≠ 16384 * c + rem :=
  sra_right_shift_loose_forgery_exists

example :
    ∃ (acc c q : Int),
      -(268435456 : Int) < acc ∧ acc < 268435456 ∧
      -(8388608 : Int) ≤ c ∧ c ≤ 8388608 ∧
      256 * acc - c = q * (koalaBearP : Int) ∧
      256 * acc ≠ c :=
  sra_left_shift_unguarded_forgery_exists

/-! ## Theorem Family T4: F_{p^4} Affine-Combiner BaseFold >= 104-Bit PQ Soundness & ZK Masking -/

example : (2 ^ 116) * (200 * q4 + (2 ^ 17) * (nRS ^ 2) * (50 ^ 10)) < q4 ^ 2 :=
  affine_combiner_fp4_rho_half_lt_inv_2_116

example : (7272 ^ 162) * (2 ^ 74) < 10000 ^ 162 :=
  query_soundness_rho_half_q162_ge_104bit

example : (5301 ^ 81) * (2 ^ 74) < 10000 ^ 81 :=
  query_soundness_rho_quarter_q81_ge_104bit

example : q4 < (nRS ^ 2) * (2 ^ 76) :=
  scalar_fp4_breaks_100bit

example (rho : Int) :
    ∀ (g r : List Int), g.length = r.length →
      listSum (maskTrace rho g r) = listSum g + rho * listSum r :=
  zk_masked_sumcheck_completeness rho

example (rho : Int) (g r : List Int) (hlen : g.length = r.length) :
    (listSum (maskTrace rho g r)) % (koalaBearP : Int) =
    (listSum g + rho * listSum r) % (koalaBearP : Int) :=
  zk_masked_sumcheck_mod_koalaBear rho g r hlen

/-! ## Strict Exact Axiom Pinning (`⊆ {propext, Classical.choice, Quot.sound}`, `0 sorryAx`) -/

/-- info: 'ZKLUT.T1.koalaBearP_eq_formula' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T1.koalaBearP_eq_formula

/-- info: 'ZKLUT.T1.koalaBearP_two_adicity' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T1.koalaBearP_two_adicity

/-- info: 'ZKLUT.T1.k4_fwht16_exact_on_all_16_basis_and_256_codewords' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T1.k4_fwht16_exact_on_all_16_basis_and_256_codewords

/-- info: 'ZKLUT.T1.k4Lut256_add' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T1.k4Lut256_add

/-- info: 'ZKLUT.T1.k4Lut256_scale' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T1.k4Lut256_scale

/-- info: 'ZKLUT.T1.batch_commuting_linearity' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T1.batch_commuting_linearity

/-- info: 'ZKLUT.T1.batch_commuting_k4_fwht16_mod_koalaBear' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T1.batch_commuting_k4_fwht16_mod_koalaBear

/-- info: 'ZKLUT.T2.stage_collapsed_histogram_identity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T2.stage_collapsed_histogram_identity

/-- info: 'ZKLUT.T2.wh_logup_cleared_completeness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T2.wh_logup_cleared_completeness

/-- info: 'ZKLUT.T2.wh_logup_unique_residue_soundness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T2.wh_logup_unique_residue_soundness

/-- info: 'ZKLUT.T2.wh_logup_oor_pole_detection' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T2.wh_logup_oor_pole_detection

/-- info: 'ZKLUT.T2.logup_chunk_no_wrap' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T2.logup_chunk_no_wrap

/-- info: 'ZKLUT.T3.mod_eq_implies_int_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T3.mod_eq_implies_int_eq

/-- info: 'ZKLUT.T3.qwen7b_mlp_k4_wrap_free' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T3.qwen7b_mlp_k4_wrap_free

/-- info: 'ZKLUT.T3.sra_left_shift_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T3.sra_left_shift_sound

/-- info: 'ZKLUT.T3.sra_right_shift_tight_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T3.sra_right_shift_tight_sound

/-- info: 'ZKLUT.T3.sra_right_shift_loose_forgery_exists' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T3.sra_right_shift_loose_forgery_exists

/-- info: 'ZKLUT.T3.sra_left_shift_unguarded_forgery_exists' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T3.sra_left_shift_unguarded_forgery_exists

/-- info: 'ZKLUT.T4.affine_combiner_fp4_rho_half_lt_inv_2_116' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T4.affine_combiner_fp4_rho_half_lt_inv_2_116

/-- info: 'ZKLUT.T4.query_soundness_rho_half_q162_ge_104bit' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T4.query_soundness_rho_half_q162_ge_104bit

/-- info: 'ZKLUT.T4.query_soundness_rho_quarter_q81_ge_104bit' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T4.query_soundness_rho_quarter_q81_ge_104bit

/-- info: 'ZKLUT.T4.scalar_fp4_breaks_100bit' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T4.scalar_fp4_breaks_100bit

/-- info: 'ZKLUT.T4.zk_masked_sumcheck_completeness' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T4.zk_masked_sumcheck_completeness

/-- info: 'ZKLUT.T4.zk_masked_sumcheck_mod_koalaBear' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms ZKLUT.T4.zk_masked_sumcheck_mod_koalaBear

end ZKLUT.Challenge
