/-
  T1: KoalaBear Prime Arithmetic, Exact 8x FWHT16 Kerdock K(4) LUT Parity,
  and Universal Batch-Commuting Linear Transform Soundness.

  Lean 4.37.0 — Pure Init-only (0 Mathlib, 0 sorryAx, 0 native_decide, 0 grind).
-/

namespace ZKLUT.T1

/-- The 31-bit KoalaBear prime p = 2^31 - 2^24 + 1 = 2,130,706,433 (2-adicity 24). -/
def koalaBearP : Nat := 2130706433

theorem koalaBearP_eq_formula : koalaBearP = 2 ^ 31 - 2 ^ 24 + 1 := by decide

theorem koalaBearP_two_adicity :
    (koalaBearP - 1) % (2 ^ 24) = 0 ∧ (koalaBearP - 1) / (2 ^ 24) = 127 := by decide

theorem koalaBearP_odd_and_large : koalaBearP % 2 = 1 ∧ koalaBearP > 2 ^ 30 := by decide

/-- Exact 8 bent-function coset masks of Nordstrom-Robinson N_16 / Kerdock K(4). -/
def kMask : Nat → Nat
  | 0 => 0x0000
  | 1 => 0x6AC0
  | 2 => 0xC6A0
  | 3 => 0x24E8
  | 4 => 0x7228
  | 5 => 0xB848
  | 6 => 0x1E88
  | _ => 0x5C60

/-- Bit parity of a 4-bit integer n < 16. -/
def parity4 (n : Nat) : Nat :=
  ((n &&& 1) + ((n >>> 1) &&& 1) + ((n >>> 2) &&& 1) + ((n >>> 3) &&& 1)) &&& 1

/-- Raw bipolar coordinate in {-1, +1} of K(4) codeword c in [0..255] at lane x in [0..15]. -/
def k4Coord (c x : Nat) : Int :=
  if ((((c >>> 7) &&& 1) ^^^ (((kMask ((c >>> 4) &&& 7)) >>> x) &&& 1) ^^^ parity4 ((c &&& 15) &&& x)) &&& 1) == 1
  then -1 else 1

/-- Direct 16-lane inner product <w_c, f> for f : Nat -> Int. -/
def k4DirectDot (c : Nat) (f : Nat → Int) : Int :=
  let rec go (x : Nat) (acc : Int) : Int :=
    match x with
    | 0 => acc
    | k + 1 => go k (acc + k4Coord c k * f k)
  go 16 0

/-- Single butterfly stage of radix-2 FWHT at power-of-two stride h in {1, 2, 4, 8}. -/
def fwhtStage (h : Nat) (f : Nat → Int) (i : Nat) : Int :=
  if (i &&& h) == 0 then
    f i + f (i ||| h)
  else
    f (i ^^^ h) - f i

/-- Exact 16-point Fast Walsh-Hadamard Transform (4 butterfly stages, 0 multiplications). -/
def fwht16 (f : Nat → Int) : Nat → Int :=
  fwhtStage 8 (fwhtStage 4 (fwhtStage 2 (fwhtStage 1 f)))

/-- Sign-twist operator for bent coset r in [0..7]. -/
def bentTwist (r : Nat) (f : Nat → Int) (idx : Nat) : Int :=
  if (((kMask r) >>> idx) &&& 1) == 1 then -(f idx) else f idx

/-- Exact 256-entry signed K(4) LUT via 8x sign-twisted FWHT16: [T_0..127, -T_0..127]. -/
def k4Lut256 (f : Nat → Int) (c : Nat) : Int :=
  if ((c >>> 7) &&& 1) == 1 then
    -(fwht16 (bentTwist ((c >>> 4) &&& 7) f) (c &&& 15))
  else
    fwht16 (bentTwist ((c >>> 4) &&& 7) f) (c &&& 15)

/-- Standard basis vector e_j on lanes 0..15. -/
def basis16 (j i : Nat) : Int :=
  if i == j then 1 else 0

/-- Shallow-recursion verifier (max depth 16): checks all 16 basis x 2 signs x 8 cosets x 16 Walsh = 4,096 pairs. -/
def checkWalsh (basisIdx s r : Nat) : Bool :=
  let rec go : Nat → Bool
    | 0 => true
    | j + 1 =>
      let c := (s <<< 7) ||| (r <<< 4) ||| j
      (k4DirectDot c (basis16 basisIdx) == k4Lut256 (basis16 basisIdx) c) && go j
  go 16

def checkCosets (basisIdx s : Nat) : Bool :=
  let rec go : Nat → Bool
    | 0 => true
    | r + 1 => checkWalsh basisIdx s r && go r
  go 8

def checkBasis (basisIdx : Nat) : Bool :=
  checkCosets basisIdx 0 && checkCosets basisIdx 1

def checkK4FwhtBasisAll : Bool :=
  let rec go : Nat → Bool
    | 0 => true
    | b + 1 => checkBasis b && go b
  go 16

set_option maxHeartbeats 1600000 in
theorem k4_fwht16_exact_on_all_16_basis_and_256_codewords : checkK4FwhtBasisAll = true := by
  decide

/-- Vector addition and scalar multiplication on functional vectors Nat -> Int. -/
def vecAdd (a b : Nat → Int) : Nat → Int := fun i => a i + b i

def vecScale (s : Int) (a : Nat → Int) : Nat → Int := fun i => s * a i

def vecZero : Nat → Int := fun _ => 0

/-- Linear batch combination sum_t eq_t * x_t over an arbitrary batch of vectors. -/
def batchFold : List (Int × (Nat → Int)) → (Nat → Int)
  | [] => vecZero
  | (w, x) :: rest => vecAdd (vecScale w x) (batchFold rest)

/-- Scalar weighted sum sum_t eq_t * L(x_t). -/
def weightedSum (L : (Nat → Int) → Int) : List (Int × (Nat → Int)) → Int
  | [] => 0
  | (w, x) :: rest => w * L x + weightedSum L rest

/-- Linearity of bentTwist. -/
theorem bentTwist_zero (r idx : Nat) : bentTwist r vecZero idx = 0 := by
  unfold bentTwist vecZero
  split <;> rfl

theorem bentTwist_add (r : Nat) (a b : Nat → Int) (idx : Nat) :
    bentTwist r (vecAdd a b) idx = bentTwist r a idx + bentTwist r b idx := by
  unfold bentTwist vecAdd
  split <;> omega

theorem bentTwist_scale (r : Nat) (s : Int) (a : Nat → Int) (idx : Nat) :
    bentTwist r (vecScale s a) idx = s * bentTwist r a idx := by
  unfold bentTwist vecScale
  split
  · exact (Int.mul_neg s (a idx)).symm
  · rfl

/-- Linearity of a single FWHT butterfly stage. -/
theorem fwhtStage_zero (h i : Nat) : fwhtStage h vecZero i = 0 := by
  unfold fwhtStage vecZero
  split <;> decide

theorem fwhtStage_add (h : Nat) (a b : Nat → Int) (i : Nat) :
    fwhtStage h (vecAdd a b) i = fwhtStage h a i + fwhtStage h b i := by
  unfold fwhtStage vecAdd
  split <;> omega

theorem fwhtStage_scale (h : Nat) (s : Int) (a : Nat → Int) (i : Nat) :
    fwhtStage h (vecScale s a) i = s * fwhtStage h a i := by
  unfold fwhtStage vecScale
  split
  · exact (Int.mul_add s (a i) (a (i ||| h))).symm
  · exact (Int.mul_sub s (a (i ^^^ h)) (a i)).symm

/-- Universal Linearity of fwht16. -/
theorem fwht16_zero : fwht16 vecZero = vecZero := by
  unfold fwht16
  have h1 : fwhtStage 1 vecZero = vecZero := funext (fwhtStage_zero 1)
  have h2 : fwhtStage 2 vecZero = vecZero := funext (fwhtStage_zero 2)
  have h4 : fwhtStage 4 vecZero = vecZero := funext (fwhtStage_zero 4)
  have h8 : fwhtStage 8 vecZero = vecZero := funext (fwhtStage_zero 8)
  rw [h1, h2, h4, h8]

theorem fwht16_add (a b : Nat → Int) :
    fwht16 (vecAdd a b) = vecAdd (fwht16 a) (fwht16 b) := by
  unfold fwht16
  have h1 : ∀ u v, fwhtStage 1 (vecAdd u v) = vecAdd (fwhtStage 1 u) (fwhtStage 1 v) :=
    fun u v => funext (fwhtStage_add 1 u v)
  have h2 : ∀ u v, fwhtStage 2 (vecAdd u v) = vecAdd (fwhtStage 2 u) (fwhtStage 2 v) :=
    fun u v => funext (fwhtStage_add 2 u v)
  have h4 : ∀ u v, fwhtStage 4 (vecAdd u v) = vecAdd (fwhtStage 4 u) (fwhtStage 4 v) :=
    fun u v => funext (fwhtStage_add 4 u v)
  have h8 : ∀ u v, fwhtStage 8 (vecAdd u v) = vecAdd (fwhtStage 8 u) (fwhtStage 8 v) :=
    fun u v => funext (fwhtStage_add 8 u v)
  rw [h1, h2, h4, h8]

theorem fwht16_scale (s : Int) (a : Nat → Int) :
    fwht16 (vecScale s a) = vecScale s (fwht16 a) := by
  unfold fwht16
  have h1 : ∀ u, fwhtStage 1 (vecScale s u) = vecScale s (fwhtStage 1 u) :=
    fun u => funext (fwhtStage_scale 1 s u)
  have h2 : ∀ u, fwhtStage 2 (vecScale s u) = vecScale s (fwhtStage 2 u) :=
    fun u => funext (fwhtStage_scale 2 s u)
  have h4 : ∀ u, fwhtStage 4 (vecScale s u) = vecScale s (fwhtStage 4 u) :=
    fun u => funext (fwhtStage_scale 4 s u)
  have h8 : ∀ u, fwhtStage 8 (vecScale s u) = vecScale s (fwhtStage 8 u) :=
    fun u => funext (fwhtStage_scale 8 s u)
  rw [h1, h2, h4, h8]

/-- Universal Linearity of k4Lut256(·, c) for EVERY codeword c in [0..255]. -/
theorem k4Lut256_zero (c : Nat) : k4Lut256 vecZero c = 0 := by
  unfold k4Lut256
  have htw : bentTwist ((c >>> 4) &&& 7) vecZero = vecZero := funext (bentTwist_zero _)
  rw [htw, fwht16_zero]
  unfold vecZero
  split <;> rfl

theorem k4Lut256_add (a b : Nat → Int) (c : Nat) :
    k4Lut256 (vecAdd a b) c = k4Lut256 a c + k4Lut256 b c := by
  unfold k4Lut256
  have htw : bentTwist ((c >>> 4) &&& 7) (vecAdd a b) =
      vecAdd (bentTwist ((c >>> 4) &&& 7) a) (bentTwist ((c >>> 4) &&& 7) b) :=
    funext (bentTwist_add _ a b)
  rw [htw, fwht16_add]
  unfold vecAdd
  split <;> omega

theorem k4Lut256_scale (s : Int) (a : Nat → Int) (c : Nat) :
    k4Lut256 (vecScale s a) c = s * k4Lut256 a c := by
  unfold k4Lut256
  have htw : bentTwist ((c >>> 4) &&& 7) (vecScale s a) =
      vecScale s (bentTwist ((c >>> 4) &&& 7) a) :=
    funext (bentTwist_scale _ s a)
  rw [htw, fwht16_scale]
  unfold vecScale
  split
  · exact (Int.mul_neg s _).symm
  · rfl

/-- Universal Batch-Commuting Linearity Theorem:
    Any linear functional L commutes identically with the batch sumcheck fold eq(r_t, t). -/
theorem batch_commuting_linearity
    (L : (Nat → Int) → Int)
    (hL_zero : L vecZero = 0)
    (hL_add : ∀ a b, L (vecAdd a b) = L a + L b)
    (hL_scale : ∀ s a, L (vecScale s a) = s * L a)
    (batch : List (Int × (Nat → Int))) :
    weightedSum L batch = L (batchFold batch) := by
  induction batch with
  | nil =>
    simp [weightedSum, batchFold, hL_zero]
  | cons hd tl ih =>
    rcases hd with ⟨w, x⟩
    simp only [weightedSum, batchFold, hL_add, hL_scale, ih]

/-- Concrete Batch-Commuting K(4) FWHT16 Theorem over KoalaBear F_p:
    Folding B tokens FIRST and running ONE 8x FWHT16 pass equals folding B per-token K(4) LUTs! -/
theorem batch_commuting_k4_fwht16_mod_koalaBear
    (c : Nat) (batch : List (Int × (Nat → Int))) :
    (weightedSum (fun x => k4Lut256 x c) batch) % (koalaBearP : Int) =
    (k4Lut256 (batchFold batch) c) % (koalaBearP : Int) := by
  rw [batch_commuting_linearity (fun x => k4Lut256 x c)
        (k4Lut256_zero c) (fun a b => k4Lut256_add a b c) (fun s a => k4Lut256_scale s a c) batch]

end ZKLUT.T1
