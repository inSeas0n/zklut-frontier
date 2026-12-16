/-
  Negative Control 3 (T2): Injecting an out-of-range codeword index c* = 256 (>= 256)
  with nonzero weight w* = 7 creates an unmatched pole at z = 256 that cannot vanish.
  Expected: elaboration error (rc = 1).
-/

def prodRange (m : Nat) (z : Int) : Int :=
  match m with
  | 0 => 1
  | n + 1 => prodRange n z * (z - (n : Int))

theorem neg_t2_oor_codeword_pole_must_fail :
    (7 : Int) * prodRange 8 8 = 0 := by
  decide
