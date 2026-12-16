/-
  Negative Control 5 (T3): Dropping Sable Remark 1's left-shift SRA bound allows
  Z3's exact forged witness (s=8, acc=8290305, c=-8388353, q=1) where
  256 * acc - c = 1 * koalaBearP yet 256 * acc != c!
  Expected: elaboration error (rc = 1).
-/

def koalaBearP : Int := 2130706433

theorem neg_t3_sra_leftshift_forgery_must_fail :
    (256 : Int) * 8290305 - (-8388353) = 1 * koalaBearP →
    (256 : Int) * 8290305 = -8388353 := by
  decide
