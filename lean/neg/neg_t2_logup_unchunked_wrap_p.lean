/-
  Negative Control 4 (T2): Dropping the chunk size guard N < koalaBearP allows a
  nonzero multiplicity cnt = koalaBearP to wrap to 0 mod koalaBearP (LogUp soundness break).
  Expected: elaboration error (rc = 1).
-/

def koalaBearP : Nat := 2130706433

theorem neg_t2_logup_unchunked_wrap_p_must_fail :
    ∀ cnt : Nat, 1 ≤ cnt → cnt ≤ koalaBearP → cnt % koalaBearP ≠ 0 := by
  intro cnt _ _
  have h : koalaBearP % koalaBearP ≠ 0 := by decide
  omega
