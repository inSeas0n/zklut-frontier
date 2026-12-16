/-
  Negative Control 7 (T4): Claiming classical scalar BCIKS proximity gap over F_{p^4}
  achieves 100-bit security (n^2 / q4 < 2^(-100)) MUST fail kernel check.
  Expected: elaboration error (rc = 1).
-/

def q4 : Nat := 2130706433 ^ 4
def nRS : Nat := 2 ^ 24

theorem neg_t4_scalar_fp4_claims_100bit_must_fail :
    (nRS ^ 2) * (2 ^ 100) < q4 := by
  decide
