/-
  Negative Control 2 (T2): Tampering a single histogram bin H[0] -> H[0] + 1
  MUST violate WH-LogUp cleared-denominator equality. Expected: elaboration error (rc = 1).
-/

def prodExcept4 (k : Nat) (z : Int) : Int :=
  match k with
  | 0 => (z - 1) * (z - 2) * (z - 3)
  | 1 => (z - 0) * (z - 2) * (z - 3)
  | 2 => (z - 0) * (z - 1) * (z - 3)
  | _ => (z - 0) * (z - 1) * (z - 2)

def evalCleared (h0 h1 h2 h3 z : Int) : Int :=
  h0 * prodExcept4 0 z + h1 * prodExcept4 1 z + h2 * prodExcept4 2 z + h3 * prodExcept4 3 z

theorem neg_t2_tampered_histogram_bin_must_fail :
    evalCleared 5 2 0 1 0 = evalCleared 6 2 0 1 0 := by
  decide
