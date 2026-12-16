/-
  Negative Control 8 (T4): Omitting the blinding term rho * sum(r) from the ZK masked
  sumcheck claim MUST fail verification. Expected: elaboration error (rc = 1).
-/

def listSum : List Int → Int
  | [] => 0
  | x :: xs => x + listSum xs

def maskTrace (rho : Int) : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | g :: gs, r :: rs => (g + rho * r) :: maskTrace rho gs rs

theorem neg_t4_zk_mask_sum_mismatch_must_fail :
    listSum (maskTrace 7 [3, -2, 5, 1] [2, 1, 4, -1]) = listSum [3, -2, 5, 1] := by
  decide
