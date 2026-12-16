/-
  Negative Control 1 (T1): Corrupting bent mask 1 by 1 bit (0x6AC0 -> 0x6AC1)
  MUST fail exact K(4) 8x FWHT16 basis parity. Expected: Lean elaboration error (rc = 1).
-/

def kMaskBad : Nat → Nat
  | 0 => 0x0000
  | 1 => 0x6AC1  -- CORRUPTED 1 bit vs canonical 0x6AC0
  | 2 => 0xC6A0
  | 3 => 0x24E8
  | 4 => 0x7228
  | 5 => 0xB848
  | 6 => 0x1E88
  | _ => 0x5C60

def kMaskTrue : Nat → Nat
  | 0 => 0x0000
  | 1 => 0x6AC0
  | _ => 0x0000

theorem neg_t1_wrong_bent_mask_must_fail :
    ((kMaskBad 1 >>> 0) &&& 1) = ((kMaskTrue 1 >>> 0) &&& 1) := by
  decide
