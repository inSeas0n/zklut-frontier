/-
  Negative Control 6 (T3): Dropping the shift-tight right-shift output bound |c| <= 2^(29-k)
  (using loose |c| <= 2^23 at k=14) admits Z3-3a's exact forged witness
  (acc=-536870911, c=97280, rem=2, q=-1) where acc - (16384*c + rem) = -1 * koalaBearP
  yet acc != 16384*c + rem!
  Expected: elaboration error (rc = 1).
-/

def koalaBearP : Int := 2130706433

theorem neg_t3_rightshift_loose_c_forgery_must_fail :
    ((-536870911 : Int) - (16384 * 97280 + 2) = -1 * koalaBearP) →
    (-536870911 : Int) = 16384 * 97280 + 2 := by
  decide
