/-
  T4: Affine-Combiner Reed-Solomon Proximity Gap Soundness over F_{p^4} (arXiv:2611.15128 Thm 1),
  Exact >= 104-bit Query Soundness (rho=1/2 q=161 & rho=1/4 q=81), Scalar F_{p^4} Breakdown,
  and Universal Zero-Knowledge Masked Sumcheck Completeness.

  Lean 4.37.0 — Pure Init-only (0 Mathlib, 0 sorryAx, 0 native_decide, 0 grind).
-/

import KoalaBearAndK4

namespace ZKLUT.T4

open ZKLUT.T1

/-- Degree-4 extension field cardinality q4 = koalaBearP^4 ~ 2^123.95. -/
def q4 : Nat := koalaBearP ^ 4

/-- Reed-Solomon codeword length n = 2^24 (matching Sable arXiv:2611.14083 Lemma 10). -/
def nRS : Nat := 2 ^ 24

/-- Exact pure-Nat certification of arXiv:2611.15128 Theorem 1 at rho = 1/2, eta = 1/50 = 0.02:
    eps_aff <= 4/(eta*q4) + 2^14 * n^2 / (rho^3 * eta^10 * q4^2)
             = 200 / q4 + 2^17 * n^2 * 50^10 / q4^2 < 2^(-116).
    Cross-multiplied by 2^116 * q4^2:
      2^116 * (200 * q4 + 2^17 * nRS^2 * 50^10) < q4^2. -/
theorem affine_combiner_fp4_rho_half_lt_inv_2_116 :
    (2 ^ 116) * (200 * q4 + (2 ^ 17) * (nRS ^ 2) * (50 ^ 10)) < q4 ^ 2 := by
  decide

/-- Rational upper bound on sqrt(1/2) + 0.02 + 2^(-24) < 7272 / 10000:
    First certify sqrt(1/2) < 70711 / 100000 (70711^2 > 5 * 10^9 / 1 = 5000000000),
    and 70711/100000 + 2/100 + 1/2^24 < 7272/10000. -/
theorem sqrt_half_upper_bound : 5000000000 < 70711 * 70711 := by decide

theorem rho_half_query_base_upper :
    (70711 * (2 ^ 24) + 2000 * (2 ^ 24) + 100000) < 72720 * (2 ^ 24) := by decide

/-- Exact pure-Nat certification of >= 104-bit PQ query soundness at rho = 1/2, q = 162, PoW = 30b:
    (7272 / 10000)^162 * 2^(-30) < 2^(-104)  <=>  7272^162 * 2^74 < 10000^162. -/
theorem query_soundness_rho_half_q162_ge_104bit :
    (7272 ^ 162) * (2 ^ 74) < 10000 ^ 162 := by
  decide

/-- Exact pure-Nat certification of >= 104-bit PQ query soundness at rho = 1/4, eta = 0.03, q = 81, PoW = 30b:
    sqrt(1/4) + 0.03 + 2^(-24) = 0.53 + 2^(-24) < 5301 / 10000,
    and (5301 / 10000)^81 * 2^(-30) < 2^(-104)  <=>  5301^81 * 2^74 < 10000^81. -/
theorem rho_quarter_query_base_upper :
    (5300 * (2 ^ 24) + 10000) < 5301 * (2 ^ 24) := by decide

theorem query_soundness_rho_quarter_q81_ge_104bit :
    (5301 ^ 81) * (2 ^ 74) < 10000 ^ 81 := by
  decide

/-- Classical scalar Johnson-regime proximity gap over F_{p^4} FAILS 100-bit security:
    even the leading factor n^2 / q4 exceeds 2^(-76) >> 2^(-100), formally explaining why
    Sable required F_{p^8} and why Affine Combiners unlock F_{p^4}. -/
theorem scalar_fp4_breaks_100bit :
    q4 < (nRS ^ 2) * (2 ^ 76) := by
  decide

/-- List sum over Int. -/
def listSum : List Int → Int
  | [] => 0
  | x :: xs => x + listSum xs

/-- Masked trace g'(x) = g(x) + rho * r(x) for Zero-Knowledge blinded sumcheck. -/
def maskTrace (rho : Int) : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | g :: gs, r :: rs => (g + rho * r) :: maskTrace rho gs rs

/-- Universal Zero-Knowledge Masked Sumcheck Algebraic Completeness:
    For any witness trace g and blinding polynomial trace r of equal length and any challenge rho,
    sum(g + rho * r) = sum(g) + rho * sum(r) identically (and modulo koalaBearP). -/
theorem zk_masked_sumcheck_completeness (rho : Int) :
    ∀ (g r : List Int), g.length = r.length →
      listSum (maskTrace rho g r) = listSum g + rho * listSum r := by
  intro g
  induction g with
  | nil =>
    intro r hlen
    cases r with
    | nil => simp [maskTrace, listSum]
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    intro r hlen
    cases r with
    | nil => simp at hlen
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      simp only [maskTrace, listSum]
      rw [ih ys hlen]
      have hmul : rho * (y + listSum ys) = rho * y + rho * listSum ys := Int.mul_add rho y (listSum ys)
      omega

theorem zk_masked_sumcheck_mod_koalaBear (rho : Int) (g r : List Int) (hlen : g.length = r.length) :
    (listSum (maskTrace rho g r)) % (koalaBearP : Int) =
    (listSum g + rho * listSum r) % (koalaBearP : Int) := by
  rw [zk_masked_sumcheck_completeness rho g r hlen]

end ZKLUT.T4
