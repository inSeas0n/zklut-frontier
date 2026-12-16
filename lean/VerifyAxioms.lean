/-
  Automated #print axioms audit gate for ZKLUT-Frontier Phase-0 Lean 4.37.0 Tower (T1-T4).
  Every theorem must depend strictly on <= {propext, Classical.choice, Quot.sound} or empty.
-/

import KoalaBearAndK4
import WeightedHistogramLogUp
import WrapFreeAndSRABounds
import AffineBaseFoldSoundness

#print axioms ZKLUT.T1.koalaBearP_eq_formula
#print axioms ZKLUT.T1.koalaBearP_two_adicity
#print axioms ZKLUT.T1.k4_fwht16_exact_on_all_16_basis_and_256_codewords
#print axioms ZKLUT.T1.k4Lut256_add
#print axioms ZKLUT.T1.k4Lut256_scale
#print axioms ZKLUT.T1.batch_commuting_linearity
#print axioms ZKLUT.T1.batch_commuting_k4_fwht16_mod_koalaBear

#print axioms ZKLUT.T2.stage_collapsed_histogram_identity
#print axioms ZKLUT.T2.wh_logup_cleared_completeness
#print axioms ZKLUT.T2.wh_logup_unique_residue_soundness
#print axioms ZKLUT.T2.wh_logup_oor_pole_detection
#print axioms ZKLUT.T2.logup_chunk_no_wrap

#print axioms ZKLUT.T3.mod_eq_implies_int_eq
#print axioms ZKLUT.T3.qwen7b_mlp_k4_wrap_free
#print axioms ZKLUT.T3.sra_left_shift_sound
#print axioms ZKLUT.T3.sra_right_shift_tight_sound
#print axioms ZKLUT.T3.sra_right_shift_loose_forgery_exists
#print axioms ZKLUT.T3.sra_left_shift_unguarded_forgery_exists

#print axioms ZKLUT.T4.affine_combiner_fp4_rho_half_lt_inv_2_116
#print axioms ZKLUT.T4.query_soundness_rho_half_q162_ge_104bit
#print axioms ZKLUT.T4.query_soundness_rho_quarter_q81_ge_104bit
#print axioms ZKLUT.T4.scalar_fp4_breaks_100bit
#print axioms ZKLUT.T4.zk_masked_sumcheck_completeness
#print axioms ZKLUT.T4.zk_masked_sumcheck_mod_koalaBear
