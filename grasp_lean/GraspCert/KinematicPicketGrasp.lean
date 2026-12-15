import GraspCert.ICRStability
import GraspCert.GraspBenchmarks
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.FDeriv.Pow
import Mathlib.LinearAlgebra.Matrix.Adjugate
import Mathlib.Analysis.Calculus.MeanValue

/-!
# KinematicPicketGrasp: Synchronous 4-Jaw Square Chuck & Joint Kinematic + Closure Certificates

Ports the kinematic **transverse picket-fence contraction** framework from the author's companion
papers:
- *Inscribed Squares via Transverse Picket-Fence Contractions* (`Transverse-Picket-Fence-Contraction`:
  Prop. 1.2, Lemma 2.1, Thm. 3.1, Cor. 3.3 quartic shear `boss1Phi`), and
- *Similarity Rigidity, the Inverted 4D Picket-Fence, and Inscribed Rectangles on Non-Smooth Spirals*
  (`Similarity-Rigidity-Inscribed-Rectangles`: unified 1-parameter similarity obstruction
  `(1, 1, 1, 1) ∈ ker L(a Q + b Q^⊥)`),

and couples it directly with `GraspCert.ICRStability`:

1. **Synchronous 4-jaw square chuck operator** (`chuckOp : Quad2 →L[ℝ] Vec 4`, `norm_chuckOp_le`):
   1 aperture DOF + 3 planar pose DOFs `SE(2)` yield 4 linear contact constraints on 4 fingertip
   positions `P : Fin 4 → Pt2`.
2. **Exact `4 × 4` trigonometric Jacobian & Symmetry Obstructions**:
   - `det_chuckMatrix_trig`: exact formula for `det (chuckMatrix (r_k e_r(α_k)))`.
   - `det_chuck_radial_eq_zero`: purely radial picket fences on any square are singular
     (infinitesimal homothety `(1, 1, 1, 1) ∈ ker L`).
   - `det_chuck_coil_eq_zero`: purely concentric-circle tangent arcs on any square are singular
     (infinitesimal rotation `(1, 1, 1, 1) ∈ ker L`).
   - `det_chuck_similarity_eq_zero`: unified 1-parameter similarity obstruction for arbitrary
     combinations `c_k • (a • P_k + b • rot90(P_k))` (logarithmic-spiral tangent fields).
   - `norm_chuck_inv_le_cramer`: explicit Cramer operator-norm bound `192 B³ / |det L|`.
3. **Banach Four-Arc Contraction (`lemma_kinematic_picket_contraction`)**:
   Certifies existence and local uniqueness of a simultaneous 4-jaw square contact
   `chuckOp (fun k => C k (s* k)) = 0` inside `[-8 C_L η, 8 C_L η]⁴`.
4. **Joint Kinematic + Closure Theorems**:
   - `certified_kinematic_and_formClosure_grasp`: simultaneous exact 4-jaw square contact **and**
     strict frictionless form-closure + Ferrari–Canny `Q₁` lower bound.
   - `certified_kinematic_and_coulomb_grasp`: simultaneous exact 4-jaw square contact **and**
     exact quadratic Coulomb friction-cone force-closure (`HasForceClosure2D`).
   - `unitNormal_sub_le_of_tangent_sub`: exact `2 ‖v - u‖₂ / ‖u‖₂` perturbation bound coupling
     `C¹` curve tangents `C'` directly to their orthogonal unit inward normals.
5. **Area-Preserving Quartic Shears & Benchmark 5**:
   - `quarticShear c1 c2` (global polynomial inverse `quarticShearInv`, exact Fréchet derivative
     `hasFDerivAt_quarticShear`, fixes the unit square, breaks radial symmetry).
   - **Benchmark 5a (`benchmark5a_boss1_4jaw_picket_grasp`)**: exact `boss1Phi` (`c1 = 4, c2 = 1`,
     `det L₀ = -64`, exact `C_L = 499/64`), joint exact 4-jaw contact + frictionless form-closure.
   - **Benchmark 5b (`benchmark5b_pythShear_4jaw_unit_normal_grasp`)**: `(3, 4, 5)` Pythagorean
     quartic shear (`c1 = c2 = 2/3`, `det L₀ = -64/9`, `C_L = 147/64`) with **exact rational
     unit-norm** inward orthogonal flank normals (`C₀ = 269/144`, `lam_min = 1/16`, `Q₁ ≥ 9/1076`),
     plus **`benchmark5b_pythShear_C1_coupled_grasp`** coupling `C'` to the exact geometric inward
     unit normal `n_geom` (`⟨C', n_geom⟩ = 0`, `‖n_geom‖₂ = 1`) and proving square non-degeneracy
     (side length `≥ 1`).
   - **Benchmark 5c (`benchmark5c_pythShear_4jaw_coulomb_grasp`)**: `(3, 4, 5)` Pythagorean shear
     with exact 2D Coulomb friction (`μ ≥ 1/2`, alternating rays `s = (1, -1, 1, -1)`), lifting
     quality to `Q₁ ≥ 7/180` (`4.65×` gain) and ICR tolerance to `δ_p = δ_n = 1/400` (`5×` gain).
-/

namespace GraspCert

/-- Quadruple of planar fingertip positions / tangent directions equipped with product `ℓ∞` norm. -/
abbrev Quad2 := Fin 4 → Pt2

/-- Counterclockwise 90° planar rotation `(x, y) ↦ (-y, x)`. -/
def rot90 (p : Pt2) : Pt2 := (-p.2, p.1)

/-- Planar radial unit vector `e_r(θ) = (cos θ, sin θ)`. -/
noncomputable def polarEr (θ : ℝ) : Pt2 := (Real.cos θ, Real.sin θ)

lemma norm_pt2_eq (p : Pt2) : ‖p‖ = max |p.1| |p.2| := by
  simp [Prod.norm_def, Real.norm_eq_abs]

lemma abs_fst_le_norm_pt2 (p : Pt2) : |p.1| ≤ ‖p‖ := by
  rw [norm_pt2_eq]; exact le_max_left _ _

lemma abs_snd_le_norm_pt2 (p : Pt2) : |p.2| ≤ ‖p‖ := by
  rw [norm_pt2_eq]; exact le_max_right _ _

lemma sq_add_sq_le_two_norm_sq (p : Pt2) : p.1 ^ 2 + p.2 ^ 2 ≤ 2 * ‖p‖ ^ 2 := by
  have h1 : |p.1| ≤ ‖p‖ := abs_fst_le_norm_pt2 p
  have h2 : |p.2| ≤ ‖p‖ := abs_snd_le_norm_pt2 p
  have hs1 : p.1 ^ 2 ≤ ‖p‖ ^ 2 := by
    have := pow_le_pow_left₀ (abs_nonneg p.1) h1 2
    simpa [sq_abs] using this
  have hs2 : p.2 ^ 2 ≤ ‖p‖ ^ 2 := by
    have := pow_le_pow_left₀ (abs_nonneg p.2) h2 2
    simpa [sq_abs] using this
  linarith

/-! ### 1. Synchronous 4-Jaw Square Chuck Operator -/

/-- Raw linear constraint map `F : (ℝ²)⁴ → ℝ⁴` for a positively oriented 4-jaw square chuck. -/
def chuckFun (P : Quad2) : Vec 4 :=
  ![ (P 0).1 - (P 1).1 + (P 2).1 - (P 3).1,
     (P 0).2 - (P 1).2 + (P 2).2 - (P 3).2,
     ((P 3).1 - (P 0).1) + ((P 1).2 - (P 0).2),
     ((P 3).2 - (P 0).2) - ((P 1).1 - (P 0).1) ]

/-- `chuckFun` as an `ℝ`-linear map. -/
def chuckLinMap : Quad2 →ₗ[ℝ] Vec 4 where
  toFun := chuckFun
  map_add' P Q := by ext i; fin_cases i <;> simp [chuckFun] <;> ring
  map_smul' c P := by ext i; fin_cases i <;> simp [chuckFun] <;> ring

lemma norm_chuckLinMap_le (E : Quad2) : ‖chuckLinMap E‖ ≤ 4 * ‖E‖ := by
  rw [norm_vec_le_iff (by positivity)]
  intro i
  have h01 : |(E 0).1| ≤ ‖E‖ := (abs_fst_le_norm_pt2 (E 0)).trans (norm_le_pi_norm E 0)
  have h02 : |(E 0).2| ≤ ‖E‖ := (abs_snd_le_norm_pt2 (E 0)).trans (norm_le_pi_norm E 0)
  have h11 : |(E 1).1| ≤ ‖E‖ := (abs_fst_le_norm_pt2 (E 1)).trans (norm_le_pi_norm E 1)
  have h12 : |(E 1).2| ≤ ‖E‖ := (abs_snd_le_norm_pt2 (E 1)).trans (norm_le_pi_norm E 1)
  have h21 : |(E 2).1| ≤ ‖E‖ := (abs_fst_le_norm_pt2 (E 2)).trans (norm_le_pi_norm E 2)
  have h22 : |(E 2).2| ≤ ‖E‖ := (abs_snd_le_norm_pt2 (E 2)).trans (norm_le_pi_norm E 2)
  have h31 : |(E 3).1| ≤ ‖E‖ := (abs_fst_le_norm_pt2 (E 3)).trans (norm_le_pi_norm E 3)
  have h32 : |(E 3).2| ≤ ‖E‖ := (abs_snd_le_norm_pt2 (E 3)).trans (norm_le_pi_norm E 3)
  fin_cases i
  · change |(E 0).1 - (E 1).1 + (E 2).1 - (E 3).1| ≤ 4 * ‖E‖
    have h1 := abs_sub ((E 0).1 - (E 1).1 + (E 2).1) (E 3).1
    have h2 := abs_add_le ((E 0).1 - (E 1).1) (E 2).1
    have h3 := abs_sub (E 0).1 (E 1).1
    linarith
  · change |(E 0).2 - (E 1).2 + (E 2).2 - (E 3).2| ≤ 4 * ‖E‖
    have h1 := abs_sub ((E 0).2 - (E 1).2 + (E 2).2) (E 3).2
    have h2 := abs_add_le ((E 0).2 - (E 1).2) (E 2).2
    have h3 := abs_sub (E 0).2 (E 1).2
    linarith
  · change |((E 3).1 - (E 0).1) + ((E 1).2 - (E 0).2)| ≤ 4 * ‖E‖
    have h1 := abs_add_le ((E 3).1 - (E 0).1) ((E 1).2 - (E 0).2)
    have h2 := abs_sub (E 3).1 (E 0).1
    have h3 := abs_sub (E 1).2 (E 0).2
    linarith
  · change |((E 3).2 - (E 0).2) - ((E 1).1 - (E 0).1)| ≤ 4 * ‖E‖
    have h1 := abs_sub ((E 3).2 - (E 0).2) ((E 1).1 - (E 0).1)
    have h2 := abs_sub (E 3).2 (E 0).2
    have h3 := abs_sub (E 1).1 (E 0).1
    linarith

/-- Continuous linear 4-jaw square-chuck operator `chuckOp : (ℝ²)⁴ →L[ℝ] ℝ⁴`. -/
def chuckOp : Quad2 →L[ℝ] Vec 4 :=
  chuckLinMap.mkContinuous 4 norm_chuckLinMap_le

/-- Sharp `ℓ∞` bound `‖chuckOp E‖ ≤ 4 ‖E‖`. -/
theorem norm_chuckOp_le (E : Quad2) : ‖chuckOp E‖ ≤ 4 * ‖E‖ :=
  norm_chuckLinMap_le E

lemma norm_chuckOp_le_of_coord (E : Quad2) {δ : ℝ} (hδ : 0 ≤ δ) (hE : ∀ k, ‖E k‖ ≤ δ) :
    ‖chuckOp E‖ ≤ 4 * δ := by
  have hn : ‖E‖ ≤ δ := (pi_norm_le_iff_of_nonneg hδ).2 hE
  linarith [norm_chuckOp_le E]

/-- Predicate that `P : Fin 4 → Pt2` forms a (possibly degenerate) positively oriented square. -/
def IsSquareQuad (P : Quad2) : Prop := chuckOp P = 0

/-- Geometric equivalence: `chuckOp P = 0` iff parallelogram closure and `90°` adjacent edges. -/
theorem isSquareQuad_iff_geometry (P : Quad2) :
    IsSquareQuad P ↔ (P 2 - P 1 = P 3 - P 0 ∧ P 3 - P 0 = rot90 (P 1 - P 0)) := by
  constructor
  · intro h
    have h0 : (P 0).1 - (P 1).1 + (P 2).1 - (P 3).1 = 0 := by
      simpa [IsSquareQuad, chuckOp, chuckLinMap, chuckFun] using congrFun h 0
    have h1 : (P 0).2 - (P 1).2 + (P 2).2 - (P 3).2 = 0 := by
      simpa [IsSquareQuad, chuckOp, chuckLinMap, chuckFun] using congrFun h 1
    have h2 : ((P 3).1 - (P 0).1) + ((P 1).2 - (P 0).2) = 0 := by
      simpa [IsSquareQuad, chuckOp, chuckLinMap, chuckFun] using congrFun h 2
    have h3 : ((P 3).2 - (P 0).2) - ((P 1).1 - (P 0).1) = 0 := by
      simpa [IsSquareQuad, chuckOp, chuckLinMap, chuckFun] using congrFun h 3
    constructor <;> apply Prod.ext <;> simp [rot90] <;> linarith
  · rintro ⟨hpar, hrot⟩
    have hpar1 := congrArg Prod.fst hpar
    have hpar2 := congrArg Prod.snd hpar
    have hrot1 := congrArg Prod.fst hrot
    have hrot2 := congrArg Prod.snd hrot
    simp only [Prod.fst_sub, Prod.snd_sub, rot90] at hpar1 hpar2 hrot1 hrot2
    ext i
    fin_cases i
    · change (P 0).1 - (P 1).1 + (P 2).1 - (P 3).1 = 0; linarith
    · change (P 0).2 - (P 1).2 + (P 2).2 - (P 3).2 = 0; linarith
    · change ((P 3).1 - (P 0).1) + ((P 1).2 - (P 0).2) = 0; linarith
    · change ((P 3).2 - (P 0).2) - ((P 1).1 - (P 0).1) = 0; linarith

/-! ### 2. `4 × 4` Kinematic Jacobian, Trigonometric Determinant & Symmetry Obstructions -/

/-- `4 × 4` kinematic Jacobian matrix `L(u_0, u_1, u_2, u_3)` along 4 tooth flank tangents `u`. -/
def chuckMatrix (u : Quad2) : Matrix (Fin 4) (Fin 4) ℝ :=
  !![  (u 0).1,               -(u 1).1,  (u 2).1,  -(u 3).1;
       (u 0).2,               -(u 1).2,  (u 2).2,  -(u 3).2;
      -(u 0).1 - (u 0).2,      (u 1).2,  0,         (u 3).1;
       (u 0).1 - (u 0).2,     -(u 1).1,  0,         (u 3).2 ]

/-- Rational `4 × 4` square-chuck Jacobian matrix. -/
def chuckMatrixQ (u : Fin 4 → ℚ × ℚ) : Matrix (Fin 4) (Fin 4) ℚ :=
  !![  (u 0).1,               -(u 1).1,  (u 2).1,  -(u 3).1;
       (u 0).2,               -(u 1).2,  (u 2).2,  -(u 3).2;
      -(u 0).1 - (u 0).2,      (u 1).2,  0,         (u 3).1;
       (u 0).1 - (u 0).2,     -(u 1).1,  0,         (u 3).2 ]

/-- Rational square-chuck residual map `chuckFunQ : (ℚ × ℚ)⁴ → ℚ⁴`. -/
def chuckFunQ (P : Fin 4 → ℚ × ℚ) : Fin 4 → ℚ :=
  ![ (P 0).1 - (P 1).1 + (P 2).1 - (P 3).1,
     (P 0).2 - (P 1).2 + (P 2).2 - (P 3).2,
     ((P 3).1 - (P 0).1) + ((P 1).2 - (P 0).2),
     ((P 3).2 - (P 0).2) - ((P 1).1 - (P 0).1) ]

lemma chuckMatrixQ_cast (u : Fin 4 → ℚ × ℚ) :
    matQToR (chuckMatrixQ u) = chuckMatrix (fun k => ((u k).1, (u k).2)) := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [matQToR, chuckMatrixQ, chuckMatrix]

/-- `chuckOp (fun k => s k • u k)` equals `(chuckMatrix u).mulVec s`. -/
theorem chuckOp_smul_eq_mulVec (u : Quad2) (s : Vec 4) :
    chuckOp (fun k => s k • u k) = (chuckMatrix u).mulVec s := by
  ext i
  fin_cases i <;>
    simp [chuckOp, chuckLinMap, chuckFun, chuckMatrix, Matrix.mulVec, dotProduct,
      Fin.sum_univ_four] <;> ring

lemma det_chuckMatrix_formula (u : Quad2) :
    (chuckMatrix u).det =
      ((u 0).1 * (u 2).2 - (u 0).2 * (u 2).1) * ((u 1).1 * (u 3).2 - (u 1).2 * (u 3).1) +
      ((u 0).1 * (u 2).1 - (u 0).2 * (u 2).2) * (-(u 1).1 * (u 3).2 - (u 1).2 * (u 3).1) +
      ((u 0).1 * (u 2).2 + (u 0).2 * (u 2).1) * ((u 1).1 * (u 3).1 - (u 1).2 * (u 3).2) := by
  rw [Matrix.det_succ_row_zero, Fin.sum_univ_four]
  simp [Matrix.det_fin_three, Matrix.submatrix, chuckMatrix, Fin.succAbove]
  ring

/-- **Exact trigonometric Jacobian determinant identity** for a 4-jaw synchronous square chuck. -/
theorem det_chuckMatrix_trig (r α : Fin 4 → ℝ) :
    (chuckMatrix (fun k => r k • polarEr (α k))).det =
      (r 0 * r 1 * r 2 * r 3) *
        (Real.sin (α 0 - α 2) * Real.sin (α 1 - α 3) +
         Real.sin (α 0 + α 2 - α 1 - α 3)) := by
  rw [det_chuckMatrix_formula]
  simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul, polarEr]
  have hcomb : α 0 + α 2 - α 1 - α 3 = (α 0 + α 2) - (α 1 + α 3) := by ring
  rw [hcomb, Real.sin_sub (α 0) (α 2), Real.sin_sub (α 1) (α 3), Real.sin_sub,
    Real.sin_add, Real.cos_add, Real.sin_add, Real.cos_add]
  ring

lemma det_chuckMatrix_smul (c : Fin 4 → ℝ) (u : Quad2) :
    (chuckMatrix (fun k => c k • u k)).det =
      (c 0 * c 1 * c 2 * c 3) * (chuckMatrix u).det := by
  have hmat : chuckMatrix (fun k => c k • u k) = chuckMatrix u * Matrix.diagonal c := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [chuckMatrix, Matrix.mul_diagonal] <;> ring
  rw [hmat, Matrix.det_mul, Matrix.det_diagonal, Fin.prod_univ_four]
  ring

lemma det_eq_zero_of_mulVec_zero {M : Matrix (Fin 4) (Fin 4) ℝ} {v : Vec 4}
    (hv : v ≠ 0) (hMv : M.mulVec v = 0) : M.det = 0 := by
  by_contra hdet
  have hv0 : v = 0 := by
    calc v = (1 : Matrix (Fin 4) (Fin 4) ℝ).mulVec v := (Matrix.one_mulVec v).symm
      _ = (M⁻¹ * M).mulVec v := by rw [Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.2 hdet)]
      _ = M⁻¹.mulVec (M.mulVec v) := (Matrix.mulVec_mulVec v M⁻¹ M).symm
      _ = M⁻¹.mulVec 0 := by rw [hMv]
      _ = 0 := Matrix.mulVec_zero _
  exact hv hv0

/-- **Kinematic Homothety Obstruction**: purely radial pickets `c_k • P_k` on any square `P`
yield an identically singular `4 × 4` chuck Jacobian (`(1, 1, 1, 1) ∈ ker L`). -/
theorem det_chuck_radial_eq_zero (P : Quad2) (c : Fin 4 → ℝ) (hP : IsSquareQuad P) :
    (chuckMatrix (fun k => c k • P k)).det = 0 := by
  rw [det_chuckMatrix_smul]
  have hker : (chuckMatrix P).mulVec (fun _ => (1 : ℝ)) = 0 := by
    rw [← chuckOp_smul_eq_mulVec]
    simpa [IsSquareQuad] using hP
  have h0 : (chuckMatrix P).det = 0 :=
    det_eq_zero_of_mulVec_zero (fun h => one_ne_zero (congrFun h 0)) hker
  rw [h0, mul_zero]

lemma isSquareQuad_rot90 (P : Quad2) (hP : IsSquareQuad P) :
    IsSquareQuad (fun k => rot90 (P k)) := by
  rw [isSquareQuad_iff_geometry] at hP ⊢
  rcases hP with ⟨hpar, hrot⟩
  have hp1 := congrArg Prod.fst hpar; have hp2 := congrArg Prod.snd hpar
  have hr1 := congrArg Prod.fst hrot; have hr2 := congrArg Prod.snd hrot
  simp only [Prod.fst_sub, Prod.snd_sub, rot90] at hp1 hp2 hr1 hr2
  constructor <;> apply Prod.ext <;> simp [rot90] <;> linarith

/-- **Kinematic Rotation Obstruction**: purely concentric-circle tangents `c_k • rot90(P_k)` on
any square `P` yield an identically singular `4 × 4` chuck Jacobian. -/
theorem det_chuck_coil_eq_zero (P : Quad2) (c : Fin 4 → ℝ) (hP : IsSquareQuad P) :
    (chuckMatrix (fun k => c k • rot90 (P k))).det = 0 :=
  det_chuck_radial_eq_zero (fun k => rot90 (P k)) c (isSquareQuad_rot90 P hP)

/-- **Unified 1-Parameter Similarity Obstruction** (from *Similarity Rigidity, the Inverted 4D
Picket-Fence, and Inscribed Rectangles on Non-Smooth Spirals*): any tangent field of the form
`c_k • (a • P_k + b • rot90(P_k))` (radial homotheties `b = 0`, concentric rotations `a = 0`,
or logarithmic-spiral orbits `a, b ≠ 0`) on any square `P` has identically singular `4 × 4`
chuck Jacobian (`(1, 1, 1, 1) ∈ ker L`). -/
theorem det_chuck_similarity_eq_zero (P : Quad2) (c : Fin 4 → ℝ) (a b : ℝ) (hP : IsSquareQuad P) :
    (chuckMatrix (fun k => c k • (a • P k + b • rot90 (P k)))).det = 0 := by
  have hcomb : IsSquareQuad (fun k => a • P k + b • rot90 (P k)) := by
    have heq : (fun k => a • P k + b • rot90 (P k)) =
        a • P + b • (fun k => rot90 (P k)) := rfl
    unfold IsSquareQuad at hP ⊢
    rw [heq, map_add, map_smul, map_smul, hP, isSquareQuad_rot90 P hP, smul_zero, smul_zero,
      add_zero]
  exact det_chuck_radial_eq_zero (fun k => a • P k + b • rot90 (P k)) c hcomb

/-- Explicit Cramer operator-norm bound `‖matToCLM (chuckMatrix u)⁻¹‖ ≤ 192 B³ / |det L(u)|`. -/
theorem norm_chuck_inv_le_cramer (u : Quad2) (hdet : (chuckMatrix u).det ≠ 0)
    {B : ℝ} (hB : 0 ≤ B) (hu : ‖u‖ ≤ B) :
    ‖matToCLM (chuckMatrix u)⁻¹‖ ≤ 192 * B ^ 3 / |(chuckMatrix u).det| := by
  have hM : ∀ i j, |(chuckMatrix u) i j| ≤ 2 * B := by
    intro i j
    have h01 : |(u 0).1| ≤ B := (abs_fst_le_norm_pt2 (u 0)).trans ((norm_le_pi_norm u 0).trans hu)
    have h02 : |(u 0).2| ≤ B := (abs_snd_le_norm_pt2 (u 0)).trans ((norm_le_pi_norm u 0).trans hu)
    have h11 : |(u 1).1| ≤ B := (abs_fst_le_norm_pt2 (u 1)).trans ((norm_le_pi_norm u 1).trans hu)
    have h12 : |(u 1).2| ≤ B := (abs_snd_le_norm_pt2 (u 1)).trans ((norm_le_pi_norm u 1).trans hu)
    have h21 : |(u 2).1| ≤ B := (abs_fst_le_norm_pt2 (u 2)).trans ((norm_le_pi_norm u 2).trans hu)
    have h22 : |(u 2).2| ≤ B := (abs_snd_le_norm_pt2 (u 2)).trans ((norm_le_pi_norm u 2).trans hu)
    have h31 : |(u 3).1| ≤ B := (abs_fst_le_norm_pt2 (u 3)).trans ((norm_le_pi_norm u 3).trans hu)
    have h32 : |(u 3).2| ≤ B := (abs_snd_le_norm_pt2 (u 3)).trans ((norm_le_pi_norm u 3).trans hu)
    fin_cases i <;> fin_cases j <;> simp [chuckMatrix]
    all_goals first
      | linarith
      | (have := abs_sub (-(u 0).1) (u 0).2; rw [abs_neg] at this; linarith)
      | (have := abs_sub (u 0).1 (u 0).2; linarith)
  have hadj : ∀ i j, |(chuckMatrix u).adjugate i j| ≤ 6 * (2 * B) ^ 3 := by
    intro i j
    rw [Matrix.adjugate_apply, Matrix.det_apply]
    set N := (chuckMatrix u).updateRow j (Pi.single i 1)
    have hterm : ∀ σ : Equiv.Perm (Fin 4),
        |Equiv.Perm.sign σ • ∏ k : Fin 4, N (σ k) k| ≤
          if σ i = j then (2 * B) ^ 3 else 0 := by
      intro σ
      have hs : |Equiv.Perm.sign σ • ∏ k : Fin 4, N (σ k) k| = |∏ k : Fin 4, N (σ k) k| := by
        rcases Int.units_eq_one_or (Equiv.Perm.sign σ) with h | h <;> simp [h]
      rw [hs]
      by_cases hσ : σ i = j
      · rw [ite_eq_left_iff.2 (fun h => absurd hσ h), Finset.abs_prod,
          ← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
        have hi : |N (σ i) i| = 1 := by simp [N, hσ]
        rw [hi, one_mul]
        have hprod : ∏ k ∈ Finset.univ.erase i, |N (σ k) k| ≤
            ∏ _k ∈ Finset.univ.erase i, (2 * B) := by
          gcongr with k hk
          have hσk : σ k ≠ j := fun heq => Finset.ne_of_mem_erase hk (σ.injective (heq.trans hσ.symm))
          have hN : N (σ k) k = (chuckMatrix u) (σ k) k := by simp [N, Matrix.updateRow_ne hσk]
          rw [hN]; exact hM (σ k) k
        have hcard : (Finset.univ.erase i : Finset (Fin 4)).card = 3 := by simp
        simpa [Finset.prod_const, hcard] using hprod
      · rw [ite_eq_right_iff.2 (fun h => absurd h hσ)]
        have hzero : ∏ k : Fin 4, N (σ k) k = 0 := by
          apply Finset.prod_eq_zero (Finset.mem_univ (σ.symm j))
          have hneq : σ.symm j ≠ i := fun heq => hσ (by rw [← heq, Equiv.apply_symm_apply])
          simp [N, Pi.single_eq_of_ne hneq]
        simp [hzero]
    have hcount : (Finset.univ.filter (fun σ : Equiv.Perm (Fin 4) => σ i = j)).card = 6 := by
      fin_cases i <;> fin_cases j <;> decide
    calc |∑ σ : Equiv.Perm (Fin 4), Equiv.Perm.sign σ • ∏ k : Fin 4, N (σ k) k|
        ≤ ∑ σ : Equiv.Perm (Fin 4), |Equiv.Perm.sign σ • ∏ k : Fin 4, N (σ k) k| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ σ : Equiv.Perm (Fin 4), (if σ i = j then (2 * B) ^ 3 else 0) :=
          Finset.sum_le_sum (fun σ _ => hterm σ)
      _ = ((Finset.univ.filter (fun σ : Equiv.Perm (Fin 4) => σ i = j)).card : ℝ) * (2 * B) ^ 3 := by
          rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
      _ = 6 * (2 * B) ^ 3 := by rw [hcount]; norm_num
  refine opNorm_matToCLM_le _ (by positivity) (fun i => ?_)
  have hent : ∀ j, |(chuckMatrix u)⁻¹ i j| ≤ 48 * B ^ 3 / |(chuckMatrix u).det| := by
    intro j
    have heq : (chuckMatrix u)⁻¹ i j = (chuckMatrix u).det⁻¹ * (chuckMatrix u).adjugate i j := by
      rw [Matrix.inv_def, Matrix.smul_apply, smul_eq_mul, Ring.inverse_eq_inv']
    rw [heq, abs_mul, abs_inv, div_eq_inv_mul]
    have h48 : 6 * (2 * B) ^ 3 = 48 * B ^ 3 := by ring
    exact mul_le_mul_of_nonneg_left (h48 ▸ hadj i j) (inv_nonneg.2 (abs_nonneg _))
  calc ∑ j : Fin 4, |(chuckMatrix u)⁻¹ i j|
      ≤ ∑ _j : Fin 4, (48 * B ^ 3 / |(chuckMatrix u).det|) :=
        Finset.sum_le_sum (fun j _ => hent j)
    _ = 192 * B ^ 3 / |(chuckMatrix u).det| := by simp; ring

/-! ### 3. Transverse Four-Arc Banach Contraction for the 4-Jaw Square Chuck -/

/-- **Theorem 5.1 (Transverse Four-Arc Kinematic Picket-Fence Contraction)**:
Given a nominal square grasp `Q` (`chuckOp Q = 0`), four transverse tooth-flank directions `u`
whose `4 × 4` Jacobian `chuckMatrix u` admits an inverse `L_equiv` with `‖L_equiv.symm‖ ≤ C_L`,
and four rough flank arcs `C k : ℝ → Pt2` parameterized along `u k` with remainders
`E k s = C k s - Q k - s • u k` satisfying `‖E k 0‖ ≤ η` and `lam`-Lipschitz bound on `[-h, h]`:
if `4 C_L lam ≤ 1/2` and `8 C_L η ≤ h`, there is a **unique** `s* ∈ [-8 C_L η, 8 C_L η]⁴` such
that the 4 fingertips `C k (s* k)` form an exact positively oriented square (`chuckOp = 0`). -/
theorem lemma_kinematic_picket_contraction
    (Q u : Quad2) (hQ : IsSquareQuad Q)
    (L_equiv : Vec 4 ≃L[ℝ] Vec 4)
    (hL : (L_equiv : Vec 4 →L[ℝ] Vec 4) = matToCLM (chuckMatrix u))
    {C_L h η lam : ℝ} (hCL_nn : 0 ≤ C_L) (hη : 0 ≤ η) (hlam : 0 ≤ lam)
    (hCL : ‖(L_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ C_L)
    (C : Fin 4 → ℝ → Pt2)
    (hE0 : ∀ k, ‖C k 0 - Q k‖ ≤ η)
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-h) h, ∀ t ∈ Set.Icc (-h) h,
      ‖(C k s - Q k - s • u k) - (C k t - Q k - t • u k)‖ ≤ lam * |s - t|)
    (h_contr : 4 * C_L * lam ≤ 1 / 2)
    (h_rad : 8 * C_L * η ≤ h) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * C_L * η ∧ IsSquareQuad (fun k => C k (s k)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ h → IsSquareQuad (fun k => C k (t k)) → t = s) := by
  set ρ : ℝ := 8 * C_L * η
  have hρ_nn : 0 ≤ ρ := by positivity
  have hh_nn : 0 ≤ h := hρ_nn.trans h_rad
  set E : Fin 4 → ℝ → Pt2 := fun k s => C k s - Q k - s • u k
  set G : Vec 4 → Vec 4 := fun s => -(L_equiv.symm (chuckOp (fun k => E k (s k))))
  have hdecomp : ∀ s : Vec 4,
      chuckOp (fun k => C k (s k)) = matToCLM (chuckMatrix u) s + chuckOp (fun k => E k (s k)) := by
    intro s
    have hpt : (fun k => C k (s k)) = Q + (fun k => s k • u k) + (fun k => E k (s k)) := by
      ext k <;> simp [E]
    rw [hpt, map_add, map_add, show chuckOp Q = 0 from hQ, zero_add, matToCLM_apply,
      chuckOp_smul_eq_mulVec]
  have hfix_iff : ∀ s : Vec 4, G s = s ↔ IsSquareQuad (fun k => C k (s k)) := by
    intro s
    unfold IsSquareQuad
    constructor
    · intro hG
      have h1 : L_equiv s = -(chuckOp (fun k => E k (s k))) := by
        have := congrArg L_equiv hG
        simpa [G, map_neg] using this.symm
      have h2 : matToCLM (chuckMatrix u) s = -(chuckOp (fun k => E k (s k))) := by
        have : (L_equiv : Vec 4 →L[ℝ] Vec 4) s = matToCLM (chuckMatrix u) s := by rw [hL]
        exact this.symm.trans h1
      rw [hdecomp s, h2, neg_add_cancel]
    · intro hF
      rw [hdecomp s] at hF
      have h1 : chuckOp (fun k => E k (s k)) = -(L_equiv s) := by
        have : L_equiv s = matToCLM (chuckMatrix u) s := by
          change (L_equiv : Vec 4 →L[ℝ] Vec 4) s = _; rw [hL]
        rw [this]
        exact eq_neg_of_add_eq_zero_right hF
      simp [G, h1, map_neg]
  have hG_lip : ∀ s t : Vec 4, ‖s‖ ≤ h → ‖t‖ ≤ h →
      ‖G s - G t‖ ≤ (1 / 2 : ℝ) * ‖s - t‖ := by
    intro s t hs ht
    have hsub : G s - G t = -(L_equiv.symm (chuckOp (fun k => E k (s k) - E k (t k)))) := by
      simp only [G]
      have h1 : -(L_equiv.symm (chuckOp (fun k => E k (s k)))) -
          -(L_equiv.symm (chuckOp (fun k => E k (t k)))) =
          -(L_equiv.symm (chuckOp (fun k => E k (s k)) - chuckOp (fun k => E k (t k)))) := by
        rw [map_sub]; abel
      rw [h1, ← map_sub]; rfl
    rw [hsub, norm_neg]
    have hcoord : ∀ k, ‖E k (s k) - E k (t k)‖ ≤ lam * ‖s - t‖ := by
      intro k
      have hsk : s k ∈ Set.Icc (-h) h := abs_le.1 ((norm_vec_le_iff hh_nn).1 hs k)
      have htk : t k ∈ Set.Icc (-h) h := abs_le.1 ((norm_vec_le_iff hh_nn).1 ht k)
      have hst : |s k - t k| ≤ ‖s - t‖ := by
        simpa [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (s - t) k
      exact (hELip k (s k) hsk (t k) htk).trans (mul_le_mul_of_nonneg_left hst hlam)
    have hFb := norm_chuckOp_le_of_coord (fun k => E k (s k) - E k (t k)) (by positivity) hcoord
    calc ‖L_equiv.symm (chuckOp (fun k => E k (s k) - E k (t k)))‖
        ≤ ‖(L_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ * ‖chuckOp (fun k => E k (s k) - E k (t k))‖ :=
          ContinuousLinearMap.le_opNorm _ _
      _ ≤ C_L * (4 * (lam * ‖s - t‖)) := mul_le_mul hCL hFb (norm_nonneg _) hCL_nn
      _ = (4 * C_L * lam) * ‖s - t‖ := by ring
      _ ≤ (1 / 2 : ℝ) * ‖s - t‖ := mul_le_mul_of_nonneg_right h_contr (norm_nonneg _)
  have hG0 : ‖G 0‖ ≤ ρ / 2 := by
    simp only [G, norm_neg]
    have hFb := norm_chuckOp_le_of_coord (fun k => E k 0) hη (fun k => by simpa [E] using hE0 k)
    calc ‖L_equiv.symm (chuckOp (fun k => E k 0))‖
        ≤ ‖(L_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ * ‖chuckOp (fun k => E k 0)‖ :=
          ContinuousLinearMap.le_opNorm _ _
      _ ≤ C_L * (4 * η) := mul_le_mul hCL hFb (norm_nonneg _) hCL_nn
      _ = ρ / 2 := by ring
  have hG_mem : ∀ s : Vec 4, ‖s‖ ≤ ρ → ‖G s‖ ≤ ρ := by
    intro s hs
    have hdiff := hG_lip s 0 (hs.trans h_rad) (by simpa using hh_nn)
    simp only [sub_zero] at hdiff
    calc ‖G s‖ = ‖(G s - G 0) + G 0‖ := by abel_nf
      _ ≤ ‖G s - G 0‖ + ‖G 0‖ := norm_add_le _ _
      _ ≤ (1 / 2 : ℝ) * ‖s‖ + ρ / 2 := add_le_add hdiff hG0
      _ ≤ (1 / 2 : ℝ) * ρ + ρ / 2 := by linarith
      _ = ρ := by ring
  let Ball := Metric.closedBall (0 : Vec 4) ρ
  have : CompleteSpace Ball := Metric.isClosed_closedBall.completeSpace_coe
  have hB_mem : ∀ x : Ball, ‖x.1‖ ≤ ρ := fun x => by
    have hx : x.1 ∈ Metric.closedBall (0 : Vec 4) ρ := x.2
    rwa [Metric.mem_closedBall, dist_zero_right] at hx
  let GB : Ball → Ball := fun x =>
    ⟨G x.1, by
      change G x.1 ∈ Metric.closedBall (0 : Vec 4) ρ
      rw [Metric.mem_closedBall, dist_zero_right]
      exact hG_mem x.1 (hB_mem x)⟩
  let K : NNReal := ⟨1 / 2, by norm_num⟩
  have hGB_contr : ContractingWith K GB := by
    refine ⟨by change (1 / 2 : ℝ) < 1; norm_num, LipschitzWith.of_dist_le_mul (fun x y => ?_)⟩
    change dist (G x.1) (G y.1) ≤ (1 / 2 : ℝ) * dist x.1 y.1
    rw [dist_eq_norm, dist_eq_norm]
    exact hG_lip x.1 y.1 ((hB_mem x).trans h_rad) ((hB_mem y).trans h_rad)
  let x0 : Ball := ⟨0, by simp [Ball, Metric.mem_closedBall, hρ_nn]⟩
  have : Nonempty Ball := ⟨x0⟩
  obtain ⟨x_star, hx_fix, _, _⟩ := hGB_contr.exists_fixedPoint x0 (edist_ne_top _ _)
  have hx_eq : G x_star.1 = x_star.1 := congrArg Subtype.val hx_fix
  refine ⟨x_star.1, hB_mem x_star, (hfix_iff x_star.1).1 hx_eq, ?_⟩
  intro t ht hFt
  have ht_fix : G t = t := (hfix_iff t).2 hFt
  have hdist := hG_lip t x_star.1 ht ((hB_mem x_star).trans h_rad)
  rw [ht_fix, hx_eq] at hdist
  have hzero : ‖t - x_star.1‖ = 0 := le_antisymm (by linarith) (norm_nonneg _)
  exact sub_eq_zero.1 (norm_eq_zero.1 hzero)

/-- Helper converting `|s k| ≤ ρ ≤ h` and remainder bounds into an `ℓ∞` contact drift bound. -/
lemma picket_contact_drift_le
    {Q u : Pt2} {C : ℝ → Pt2} {M_u h η lam ρ s : ℝ}
    (hMu : ‖u‖ ≤ M_u) (hlam : 0 ≤ lam) (hρ : 0 ≤ ρ) (hρh : ρ ≤ h) (hs : |s| ≤ ρ)
    (hE0 : ‖C 0 - Q‖ ≤ η)
    (hELip : ∀ a ∈ Set.Icc (-h) h, ∀ b ∈ Set.Icc (-h) h,
      ‖(C a - Q - a • u) - (C b - Q - b • u)‖ ≤ lam * |a - b|) :
    ‖C s - Q‖ ≤ (M_u + lam) * ρ + η := by
  have hs_mem : s ∈ Set.Icc (-h) h := abs_le.1 (hs.trans hρh)
  have h0_mem : (0 : ℝ) ∈ Set.Icc (-h) h := by
    have hh : 0 ≤ h := hρ.trans hρh
    exact ⟨by linarith, hh⟩
  have hsplit : C s - Q = s • u + ((C s - Q - s • u) - (C 0 - Q - (0 : ℝ) • u)) + (C 0 - Q) := by
    simp; abel
  rw [hsplit]
  have h1 : ‖s • u‖ ≤ M_u * ρ := by
    rw [norm_smul, Real.norm_eq_abs]
    calc |s| * ‖u‖ ≤ ρ * M_u := mul_le_mul hs hMu (norm_nonneg _) hρ
      _ = M_u * ρ := mul_comm _ _
  have h2 : ‖(C s - Q - s • u) - (C 0 - Q - (0 : ℝ) • u)‖ ≤ lam * ρ := by
    have hl := hELip s hs_mem 0 h0_mem
    simp only [sub_zero] at hl
    exact hl.trans (mul_le_mul_of_nonneg_left hs hlam)
  calc ‖s • u + ((C s - Q - s • u) - (C 0 - Q - (0 : ℝ) • u)) + (C 0 - Q)‖
      ≤ ‖s • u + ((C s - Q - s • u) - (C 0 - Q - (0 : ℝ) • u))‖ + ‖C 0 - Q‖ := norm_add_le _ _
    _ ≤ (‖s • u‖ + ‖(C s - Q - s • u) - (C 0 - Q - (0 : ℝ) • u)‖) + ‖C 0 - Q‖ :=
        add_le_add (norm_add_le _ _) le_rfl
    _ ≤ (M_u * ρ + lam * ρ) + η := add_le_add (add_le_add h1 h2) hE0
    _ = (M_u + lam) * ρ + η := by ring

/-- Build a `ContinuousLinearEquiv` from right-inverse `A * B = 1` over `ℝ`. -/
lemma rightInv_to_leftInv {N : ℕ} {A B : Matrix (Fin N) (Fin N) ℝ} (hAB : A * B = 1) :
    B * A = 1 := by
  have hdet : IsUnit A.det := by
    refine isUnit_iff_ne_zero.2 (fun h0 => ?_)
    have h1 := congrArg Matrix.det hAB
    rw [Matrix.det_mul, h0, zero_mul, Matrix.det_one] at h1
    exact zero_ne_one h1
  have hB : B = A⁻¹ := by
    calc B = 1 * B := (one_mul B).symm
      _ = (A⁻¹ * A) * B := by rw [Matrix.nonsing_inv_mul _ hdet]
      _ = A⁻¹ * (A * B) := Matrix.mul_assoc _ _ _
      _ = A⁻¹ := by rw [hAB, mul_one]
  rw [hB]
  exact Matrix.nonsing_inv_mul _ hdet

/-! ### 4. Joint Kinematic + Form-Closure & Coulomb Force-Closure Theorems -/

/-- **Theorem 5.2 (Joint Certified 4-Jaw Square Contact + Frictionless Form-Closure)**:
Couples `lemma_kinematic_picket_contraction` with `icr_2D_position_normal`:
along 4 transverse micro-tooth flanks `(C k, n_arc k)`, yields a **unique** parameter vector
`s* ∈ [-8 C_L η, 8 C_L η]⁴` such that the 4 contacts `P* k = C k (s* k)` **simultaneously**:
1. form an exact synchronous 4-jaw square (`IsSquareQuad P*`),
2. lie within Euclidean radius `δ_p` of `Q`, and
3. achieve strict frictionless form-closure and Ferrari–Canny quality `Q₁ ≥ lam_min / (4 C₀)`. -/
theorem certified_kinematic_and_formClosure_grasp
    (Q u n₀ : Quad2) (hQ : IsSquareQuad Q)
    (B_L B_W : Matrix (Fin 4) (Fin 4) ℝ)
    (hLB : chuckMatrix u * B_L = 1)
    (hWB : augWrenchMat (fun j => wrench2D (Q j) (n₀ j)) * B_W = 1)
    {R M_u C_L h η lam C₀ lam_min δ_p δ_n : ℝ}
    (hR : 0 ≤ R) (hCL_nn : 0 ≤ C_L) (hη : 0 ≤ η) (hlam : 0 ≤ lam)
    (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min) (hδp : 0 ≤ δ_p) (hδn : 0 ≤ δ_n)
    (hQ_rad : ∀ j, (Q j).1 ^ 2 + (Q j).2 ^ 2 ≤ R ^ 2)
    (hu_bound : ∀ j, ‖u j‖ ≤ M_u)
    (hBL_norm : ∀ j, ∑ k, |B_L j k| ≤ C_L)
    (hBW_norm : ∀ j, ∑ k, |B_W j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B_W j (Fin.last 3))
    (h_contr : 4 * C_L * lam ≤ 1 / 2)
    (h_rad : 8 * C_L * η ≤ h)
    (h_drift : 2 * ((M_u + lam) * (8 * C_L * η) + η) ^ 2 ≤ δ_p ^ 2)
    (h_neumann : 4 * C₀ * max δ_n (R * δ_n + δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (4 * max δ_n (R * δ_n + δ_p)) ≤ lam_min / 2)
    (C n_arc : Fin 4 → ℝ → Pt2)
    (hE0 : ∀ k, ‖C k 0 - Q k‖ ≤ η)
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-h) h, ∀ t ∈ Set.Icc (-h) h,
      ‖(C k s - Q k - s • u k) - (C k t - Q k - t • u k)‖ ≤ lam * |s - t|)
    (hn_unit : ∀ k, ∀ s ∈ Set.Icc (-h) h, (n_arc k s).1 ^ 2 + (n_arc k s).2 ^ 2 ≤ 1)
    (hn_close : ∀ k, ∀ s ∈ Set.Icc (-h) h,
      ((n_arc k s).1 - (n₀ k).1) ^ 2 + ((n_arc k s).2 - (n₀ k).2) ^ 2 ≤ δ_n ^ 2) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * C_L * η ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ h → IsSquareQuad (fun k => C k (t k)) → t = s) ∧
      HasQualityQ1 (fun k => wrench2D (C k (s k)) (n_arc k (s k))) (lam_min / (4 * C₀)) ∧
      HasQualityQ1_L2 (fun k => wrench2D (C k (s k)) (n_arc k (s k))) (lam_min / (4 * C₀)) ∧
      HasFormClosure (fun k => wrench2D (C k (s k)) (n_arc k (s k))) := by
  let L_equiv : Vec 4 ≃L[ℝ] Vec 4 := matToCLE (chuckMatrix u) B_L hLB (rightInv_to_leftInv hLB)
  have hL_coe : (L_equiv : Vec 4 →L[ℝ] Vec 4) = matToCLM (chuckMatrix u) :=
    matToCLE_toCLM _ _ hLB _
  have hL_norm : ‖(L_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ C_L := by
    rw [matToCLE_symm_toCLM]
    exact opNorm_matToCLM_le B_L hCL_nn hBL_norm
  obtain ⟨s, hs_norm, hsq, huniq⟩ := lemma_kinematic_picket_contraction Q u hQ L_equiv hL_coe
    hCL_nn hη hlam hL_norm C hE0 hELip h_contr h_rad
  set ρ : ℝ := 8 * C_L * η
  have hρ_nn : 0 ≤ ρ := by positivity
  have hs_mem : ∀ k, s k ∈ Set.Icc (-h) h := fun k =>
    abs_le.1 (((norm_vec_le_iff hρ_nn).1 hs_norm k).trans h_rad)
  have hdp : ∀ k, ((C k (s k)).1 - (Q k).1) ^ 2 + ((C k (s k)).2 - (Q k).2) ^ 2 ≤ δ_p ^ 2 := by
    intro k
    have hd := picket_contact_drift_le (hu_bound k) hlam hρ_nn h_rad
      ((norm_vec_le_iff hρ_nn).1 hs_norm k) (hE0 k) (hELip k)
    have hsq2 := sq_add_sq_le_two_norm_sq (C k (s k) - Q k)
    have hpow : ‖C k (s k) - Q k‖ ^ 2 ≤ ((M_u + lam) * ρ + η) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hd 2
    simp only [Prod.fst_sub, Prod.snd_sub] at hsq2
    linarith
  have hfc := icr_2D_position_normal Q n₀ B_W hWB hR hC₀ hlam_pos hδp hδn hQ_rad hBW_norm hlam₀
    h_neumann h_bary (fun k => C k (s k)) (fun k => n_arc k (s k))
    (fun k => hn_unit k (s k) (hs_mem k)) hdp (fun k => hn_close k (s k) (hs_mem k))
  exact ⟨s, hs_norm, hsq, huniq, hfc.1, hfc.2.1, hfc.2.2⟩

/-- **Theorem 5.3 (Joint Certified 4-Jaw Square Contact + 2D Coulomb Force-Closure)**:
Couples `lemma_kinematic_picket_contraction` with `icr_coulomb_forceClosure_2D` for any friction
coefficient `μ ≥ μ_min`. -/
theorem certified_kinematic_and_coulomb_grasp
    (Q u n₀ : Quad2) (hQ : IsSquareQuad Q)
    (idx : Fin 4 → Fin 4) (ray_s : Fin 4 → ℝ) (hray_s : ∀ j, |ray_s j| ≤ 1)
    (B_L B_W : Matrix (Fin 4) (Fin 4) ℝ)
    (hLB : chuckMatrix u * B_L = 1)
    {R M_u C_L h η lam C₀ lam_min μ_min δ_p δ_n : ℝ}
    (hWB : augWrenchMat (fun j => wrench2D (Q (idx j)) (coneRay2D (n₀ (idx j)) (ray_s j) μ_min)) * B_W = 1)
    (hR : 0 ≤ R) (hCL_nn : 0 ≤ C_L) (hη : 0 ≤ η) (hlam : 0 ≤ lam)
    (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min) (hμ_min : 0 ≤ μ_min)
    (hδp : 0 ≤ δ_p) (hδn : 0 ≤ δ_n)
    (hQ_rad : ∀ j, (Q j).1 ^ 2 + (Q j).2 ^ 2 ≤ R ^ 2)
    (hu_bound : ∀ j, ‖u j‖ ≤ M_u)
    (hBL_norm : ∀ j, ∑ k, |B_L j k| ≤ C_L)
    (hBW_norm : ∀ j, ∑ k, |B_W j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B_W j (Fin.last 3))
    (h_contr : 4 * C_L * lam ≤ 1 / 2)
    (h_rad : 8 * C_L * η ≤ h)
    (h_drift : 2 * ((M_u + lam) * (8 * C_L * η) + η) ^ 2 ≤ δ_p ^ 2)
    (h_neumann : 4 * C₀ * max ((1 + μ_min) * δ_n)
      (R * ((1 + μ_min) * δ_n) + (1 + μ_min) * δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (4 * max ((1 + μ_min) * δ_n)
      (R * ((1 + μ_min) * δ_n) + (1 + μ_min) * δ_p)) ≤ lam_min / 2)
    (C n_arc : Fin 4 → ℝ → Pt2) {μ : ℝ} (hμ : μ_min ≤ μ)
    (hE0 : ∀ k, ‖C k 0 - Q k‖ ≤ η)
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-h) h, ∀ t ∈ Set.Icc (-h) h,
      ‖(C k s - Q k - s • u k) - (C k t - Q k - t • u k)‖ ≤ lam * |s - t|)
    (hn_unit : ∀ k, ∀ s ∈ Set.Icc (-h) h, (n_arc k s).1 ^ 2 + (n_arc k s).2 ^ 2 = 1)
    (hn_close : ∀ k, ∀ s ∈ Set.Icc (-h) h,
      ((n_arc k s).1 - (n₀ k).1) ^ 2 + ((n_arc k s).2 - (n₀ k).2) ^ 2 ≤ δ_n ^ 2) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * C_L * η ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ h → IsSquareQuad (fun k => C k (t k)) → t = s) ∧
      HasQualityQ1
        (fun j => wrench2D (C (idx j) (s (idx j))) (coneRay2D (n_arc (idx j) (s (idx j))) (ray_s j) μ_min))
        (lam_min / (4 * C₀)) ∧
      HasForceClosure2D (fun k => C k (s k)) (fun k => n_arc k (s k)) μ := by
  let L_equiv : Vec 4 ≃L[ℝ] Vec 4 := matToCLE (chuckMatrix u) B_L hLB (rightInv_to_leftInv hLB)
  have hL_coe : (L_equiv : Vec 4 →L[ℝ] Vec 4) = matToCLM (chuckMatrix u) :=
    matToCLE_toCLM _ _ hLB _
  have hL_norm : ‖(L_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ C_L := by
    rw [matToCLE_symm_toCLM]
    exact opNorm_matToCLM_le B_L hCL_nn hBL_norm
  obtain ⟨s, hs_norm, hsq, huniq⟩ := lemma_kinematic_picket_contraction Q u hQ L_equiv hL_coe
    hCL_nn hη hlam hL_norm C hE0 hELip h_contr h_rad
  set ρ : ℝ := 8 * C_L * η
  have hρ_nn : 0 ≤ ρ := by positivity
  have hs_mem : ∀ k, s k ∈ Set.Icc (-h) h := fun k =>
    abs_le.1 (((norm_vec_le_iff hρ_nn).1 hs_norm k).trans h_rad)
  have hdp : ∀ k, ((C k (s k)).1 - (Q k).1) ^ 2 + ((C k (s k)).2 - (Q k).2) ^ 2 ≤ δ_p ^ 2 := by
    intro k
    have hd := picket_contact_drift_le (hu_bound k) hlam hρ_nn h_rad
      ((norm_vec_le_iff hρ_nn).1 hs_norm k) (hE0 k) (hELip k)
    have hsq2 := sq_add_sq_le_two_norm_sq (C k (s k) - Q k)
    have hpow : ‖C k (s k) - Q k‖ ^ 2 ≤ ((M_u + lam) * ρ + η) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hd 2
    simp only [Prod.fst_sub, Prod.snd_sub] at hsq2
    linarith
  have hfc := icr_coulomb_forceClosure_2D Q n₀ idx ray_s hray_s hR hC₀ hlam_pos hμ_min hδp hδn
    hQ_rad B_W hWB hBW_norm hlam₀ h_neumann h_bary
    (fun k => C k (s k)) (fun k => n_arc k (s k)) hμ
    (fun k => hn_unit k (s k) (hs_mem k)) hdp (fun k => hn_close k (s k) (hs_mem k))
  exact ⟨s, hs_norm, hsq, huniq, hfc.1, hfc.2⟩

/-! ### 5. Area-Preserving Quartic Shears & Benchmark 5 -/

/-- Two-parameter global area-preserving polynomial quartic-shear diffeomorphism:
`u = x + c₁ (y⁴ - y²)`, `v = y + c₂ (u⁴ - u²)`.
Specializes to `boss1Phi` from `Transverse-Picket-Fence-Contraction` at `(c₁, c₂) = (4, 1)` and to
the exact `(3, 4, 5)` Pythagorean shear `pythShearPhi` at `(c₁, c₂) = (2/3, 2/3)`. -/
def quarticShear (c₁ c₂ : ℝ) (p : Pt2) : Pt2 :=
  let u := p.1 + c₁ * (p.2 ^ 4 - p.2 ^ 2)
  (u, p.2 + c₂ * (u ^ 4 - u ^ 2))

/-- Explicit global polynomial inverse of `quarticShear c₁ c₂`. -/
def quarticShearInv (c₁ c₂ : ℝ) (q : Pt2) : Pt2 :=
  let y := q.2 - c₂ * (q.1 ^ 4 - q.1 ^ 2)
  (q.1 - c₁ * (y ^ 4 - y ^ 2), y)

theorem quarticShear_left_inv (c₁ c₂ : ℝ) (p : Pt2) :
    quarticShearInv c₁ c₂ (quarticShear c₁ c₂ p) = p := by
  apply Prod.ext <;> dsimp [quarticShear, quarticShearInv] <;> ring

theorem quarticShear_right_inv (c₁ c₂ : ℝ) (q : Pt2) :
    quarticShear c₁ c₂ (quarticShearInv c₁ c₂ q) = q := by
  apply Prod.ext <;> dsimp [quarticShear, quarticShearInv] <;> ring

/-- Exact Fréchet derivative `d(quarticShear c₁ c₂)_p`. -/
noncomputable def quarticShearDPhi (c₁ c₂ : ℝ) (p : Pt2) : Pt2 →L[ℝ] Pt2 :=
  let u := p.1 + c₁ * (p.2 ^ 4 - p.2 ^ 2)
  let du : Pt2 →L[ℝ] ℝ :=
    ContinuousLinearMap.fst ℝ ℝ ℝ + (c₁ * (4 * p.2 ^ 3 - 2 * p.2)) • ContinuousLinearMap.snd ℝ ℝ ℝ
  let dv : Pt2 →L[ℝ] ℝ :=
    ContinuousLinearMap.snd ℝ ℝ ℝ + (c₂ * (4 * u ^ 3 - 2 * u)) • du
  du.prod dv

theorem hasFDerivAt_quarticShear (c₁ c₂ : ℝ) (p : Pt2) :
    HasFDerivAt (quarticShear c₁ c₂) (quarticShearDPhi c₁ c₂ p) p := by
  have h1 : HasFDerivAt (fun x : Pt2 => x.1) (ContinuousLinearMap.fst ℝ ℝ ℝ) p :=
    (ContinuousLinearMap.fst ℝ ℝ ℝ).hasFDerivAt
  have h2 : HasFDerivAt (fun x : Pt2 => x.2) (ContinuousLinearMap.snd ℝ ℝ ℝ) p :=
    (ContinuousLinearMap.snd ℝ ℝ ℝ).hasFDerivAt
  set u : ℝ := p.1 + c₁ * (p.2 ^ 4 - p.2 ^ 2)
  set du : Pt2 →L[ℝ] ℝ :=
    ContinuousLinearMap.fst ℝ ℝ ℝ + (c₁ * (4 * p.2 ^ 3 - 2 * p.2)) • ContinuousLinearMap.snd ℝ ℝ ℝ
  have hu : HasFDerivAt (fun x : Pt2 => x.1 + c₁ * (x.2 ^ 4 - x.2 ^ 2)) du p := by
    have hsub := ((h2.pow 4).sub (h2.pow 2)).const_mul c₁
    have hadd := h1.add hsub
    have hclm : ContinuousLinearMap.fst ℝ ℝ ℝ +
        c₁ • (((4 : ℕ) • p.2 ^ (4 - 1)) • ContinuousLinearMap.snd ℝ ℝ ℝ -
              ((2 : ℕ) • p.2 ^ (2 - 1)) • ContinuousLinearMap.snd ℝ ℝ ℝ) = du := by
      apply ContinuousLinearMap.ext; intro v; simp [du]; ring
    rw [hclm] at hadd; exact hadd
  set dv : Pt2 →L[ℝ] ℝ :=
    ContinuousLinearMap.snd ℝ ℝ ℝ + (c₂ * (4 * u ^ 3 - 2 * u)) • du
  have hv : HasFDerivAt
      (fun x : Pt2 => x.2 + c₂ * ((x.1 + c₁ * (x.2 ^ 4 - x.2 ^ 2)) ^ 4 -
        (x.1 + c₁ * (x.2 ^ 4 - x.2 ^ 2)) ^ 2)) dv p := by
    have hadd := h2.add (((hu.pow 4).sub (hu.pow 2)).const_mul c₂)
    have hclm : ContinuousLinearMap.snd ℝ ℝ ℝ +
        c₂ • (((4 : ℕ) • (p.1 + c₁ * (p.2 ^ 4 - p.2 ^ 2)) ^ (4 - 1)) • du -
              ((2 : ℕ) • (p.1 + c₁ * (p.2 ^ 4 - p.2 ^ 2)) ^ (2 - 1)) • du) = dv := by
      apply ContinuousLinearMap.ext; intro v; simp [dv, u]; ring
    rw [hclm] at hadd; exact hadd
  exact hu.prodMk hv

/-- Area preservation: the `2 × 2` Jacobian determinant of `quarticShearDPhi c₁ c₂ p` is identically `1`. -/
theorem det_quarticShearDPhi_eq_one (c₁ c₂ : ℝ) (p : Pt2) :
    let dΦ := quarticShearDPhi c₁ c₂ p
    (dΦ (1, 0)).1 * (dΦ (0, 1)).2 - (dΦ (0, 1)).1 * (dΦ (1, 0)).2 = 1 := by
  simp [quarticShearDPhi]
  ring

/-- Nominal unit-square 4-jaw vertices `(1, 0), (0, 1), (-1, 0), (0, -1)`. -/
def unitSquareQ : Quad2 := ![(1, 0), (0, 1), (-1, 0), (0, -1)]

lemma unitSquareQ_isSquare : IsSquareQuad unitSquareQ := by
  ext i; fin_cases i <;> simp [chuckOp, chuckLinMap, chuckFun, unitSquareQ]

/-- `quarticShear c₁ c₂` fixes every vertex of `unitSquareQ` for all `(c₁, c₂)`. -/
theorem quarticShear_fixes_unitSquare (c₁ c₂ : ℝ) (k : Fin 4) :
    quarticShear c₁ c₂ (unitSquareQ k) = unitSquareQ k := by
  fin_cases k <;> apply Prod.ext <;> dsimp [quarticShear, unitSquareQ] <;> norm_num

/-- Exact pushforward radial tangent vectors `d(quarticShear c₁ c₂)_{Q_k}(Q_k)`. -/
def quarticShearTangents (c₁ c₂ : ℝ) : Quad2 :=
  ![(1, 2 * c₂), (2 * c₁, 1), (-1, 2 * c₂), (2 * c₁, -1)]

theorem quarticShearDPhi_at_unitSquare (c₁ c₂ : ℝ) (k : Fin 4) :
    quarticShearDPhi c₁ c₂ (unitSquareQ k) (unitSquareQ k) = quarticShearTangents c₁ c₂ k := by
  fin_cases k
  · apply Prod.ext
    · simp [quarticShearDPhi, unitSquareQ, quarticShearTangents]
    · simp [quarticShearDPhi, unitSquareQ, quarticShearTangents]; ring
  · apply Prod.ext
    · simp [quarticShearDPhi, unitSquareQ, quarticShearTangents]; ring
    · simp [quarticShearDPhi, unitSquareQ, quarticShearTangents]
  · apply Prod.ext
    · simp [quarticShearDPhi, unitSquareQ, quarticShearTangents]
    · simp [quarticShearDPhi, unitSquareQ, quarticShearTangents]; ring
  · apply Prod.ext
    · simp [quarticShearDPhi, unitSquareQ, quarticShearTangents]; ring
    · simp [quarticShearDPhi, unitSquareQ, quarticShearTangents]; left; right; ring

/-- Closed-form determinant `det (chuckMatrix (quarticShearTangents c₁ c₂)) = -16 c₁ c₂`. -/
theorem det_quarticShearTangents (c₁ c₂ : ℝ) :
    (chuckMatrix (quarticShearTangents c₁ c₂)).det = -16 * c₁ * c₂ := by
  rw [det_chuckMatrix_formula]
  simp [quarticShearTangents]
  ring

/-! #### Benchmark 5a: Exact `boss1Phi` (`c₁ = 4, c₂ = 1`, `det L₀ = -64`) -/

def bm5a_uQ : Fin 4 → ℚ × ℚ := ![(1, 2), (8, 1), (-1, 2), (8, -1)]

def bm5a_BLQ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![  63 / 32,  63 / 64,  103 / 64, -121 / 64;
      -11 / 32, -11 / 64,  -19 / 64,   13 / 64;
      -81 / 32, -49 / 64, -137 / 64,  151 / 64;
       25 / 32,  25 / 64,   49 / 64,  -47 / 64 ]

/-- Exact inward orthogonal flank normals for `boss1Phi`, scaled by `1/9` to stay strictly
rational and sub-unit (`‖n₀ 0‖₂ = ‖n₀ 2‖₂ = √5 / 9 ≈ 0.2485`, `‖n₀ 1‖₂ = ‖n₀ 3‖₂ = √65 / 9 ≈ 0.8958`,
all `≤ 1`, so `HasFormClosure` is unchanged and `Q₁` is conservative). For exact **unit-norm**
rational normals, see Benchmark 5b (`bm5b_n0Q`). -/
def bm5a_n0Q : Fin 4 → ℚ × ℚ :=
  ![(-2 / 9, 1 / 9), (1 / 9, -8 / 9), (2 / 9, 1 / 9), (1 / 9, 8 / 9)]

def bm5a_BWQ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![ -81 / 20,   9 / 20, -18 / 5,  9 / 20;
       63 / 20, -27 / 20,  63 / 10, 3 / 20;
      -63 / 20,  27 / 20, -54 / 5,  7 / 20;
       81 / 20,  -9 / 20,  81 / 10, 1 / 20 ]

def unitSquareQQ : Fin 4 → ℚ × ℚ := ![(1, 0), (0, 1), (-1, 0), (0, -1)]

/-- Exact Boss #1 radial Jacobian determinant `det L₀ = -64` (matching Corollary 3.3). -/
theorem boss1_chuck_det : (chuckMatrix (quarticShearTangents 4 1)).det = -64 := by
  rw [det_quarticShearTangents]; norm_num

/-- **Benchmark 5a (Joint Kinematic + Form-Closure on `boss1Phi` Quartic Shear)**:
Along any 4 steep tooth flanks tangent to `d(boss1Phi)_{Q_k}(e_r(θ_k))` with offset
`η = 1 / 200_000_000`, lateral drift `lam = 1 / 100`, flank half-span `h = 1 / 100_000`, and
inward normals within `δ_n = 1 / 200_000` of the exact orthogonal flank normals `bm5a_n0Q`,
a synchronous 4-jaw square chuck achieves **unique** simultaneous square contact and strict
frictionless form-closure with `Q₁ ≥ 1 / 1252`. -/
theorem benchmark5a_boss1_4jaw_picket_grasp
    (C n_arc : Fin 4 → ℝ → Pt2)
    (hE0 : ∀ k, ‖C k 0 - unitSquareQ k‖ ≤ (1 / 200000000 : ℝ))
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-(1 / 100000 : ℝ)) (1 / 100000),
      ∀ t ∈ Set.Icc (-(1 / 100000 : ℝ)) (1 / 100000),
      ‖(C k s - unitSquareQ k - s • quarticShearTangents 4 1 k) -
       (C k t - unitSquareQ k - t • quarticShearTangents 4 1 k)‖ ≤ (1 / 100 : ℝ) * |s - t|)
    (hn_unit : ∀ k, ∀ s ∈ Set.Icc (-(1 / 100000 : ℝ)) (1 / 100000),
      (n_arc k s).1 ^ 2 + (n_arc k s).2 ^ 2 ≤ 1)
    (hn_close : ∀ k, ∀ s ∈ Set.Icc (-(1 / 100000 : ℝ)) (1 / 100000),
      ((n_arc k s).1 - (bm5a_n0Q k).1) ^ 2 + ((n_arc k s).2 - (bm5a_n0Q k).2) ^ 2 ≤
        (1 / 200000 : ℝ) ^ 2) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * (499 / 64 : ℝ) * (1 / 200000000) ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ (1 / 100000 : ℝ) →
        IsSquareQuad (fun k => C k (t k)) → t = s) ∧
      HasQualityQ1 (fun k => wrench2D (C k (s k)) (n_arc k (s k))) (1 / 1252) ∧
      HasQualityQ1_L2 (fun k => wrench2D (C k (s k)) (n_arc k (s k))) (1 / 1252) ∧
      HasFormClosure (fun k => wrench2D (C k (s k)) (n_arc k (s k))) := by
  have hu_eq : (fun k => (((bm5a_uQ k).1 : ℝ), ((bm5a_uQ k).2 : ℝ))) = quarticShearTangents 4 1 := by
    ext k <;> fin_cases k <;> simp [bm5a_uQ, quarticShearTangents] <;> norm_num
  have hLB : chuckMatrix (quarticShearTangents 4 1) * matQToR bm5a_BLQ = 1 := by
    have hq : chuckMatrixQ bm5a_uQ * bm5a_BLQ = 1 := by decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [chuckMatrixQ_cast, hu_eq] at hR
    exact hR
  have hWB : augWrenchMat (fun j => wrench2D (unitSquareQ j)
      ((bm5a_n0Q j).1, (bm5a_n0Q j).2)) * matQToR bm5a_BWQ = 1 := by
    have hq : augWrenchMatQ (fun j => wrench2DQ (unitSquareQQ j) (bm5a_n0Q j)) * bm5a_BWQ = 1 := by
      decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [augWrenchMatQ_cast] at hR
    have hweq : (fun j i => (wrench2DQ (unitSquareQQ j) (bm5a_n0Q j) i : ℝ)) =
        (fun j => wrench2D (unitSquareQ j) ((bm5a_n0Q j).1, (bm5a_n0Q j).2)) := by
      ext j i
      have hQeq : (((unitSquareQQ j).1 : ℝ), ((unitSquareQQ j).2 : ℝ)) = unitSquareQ j := by
        fin_cases j <;> simp [unitSquareQQ, unitSquareQ]
      rw [← hQeq]
      exact congrFun (wrench2DQ_cast (unitSquareQQ j) (bm5a_n0Q j)) i
    rwa [hweq] at hR
  have hBL_norm : ∀ j, ∑ k, |matQToR bm5a_BLQ j k| ≤ (499 / 64 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm5a_BLQ j k| ≤ 499 / 64 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hBW_norm : ∀ j, ∑ k, |matQToR bm5a_BWQ j k| ≤ (313 / 20 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm5a_BWQ j k| ≤ 313 / 20 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam₀ : ∀ j, (1 / 20 : ℝ) ≤ matQToR bm5a_BWQ j (Fin.last 3) := by
    have hq : ∀ j : Fin 4, (1 / 20 : ℚ) ≤ bm5a_BWQ j (Fin.last 3) := by decide +kernel
    intro j; simpa [matQToR] using (Rat.cast_le (K := ℝ)).2 (hq j)
  have hQ_rad : ∀ j, (unitSquareQ j).1 ^ 2 + (unitSquareQ j).2 ^ 2 ≤ (1 : ℝ) ^ 2 := by
    intro j; fin_cases j <;> simp [unitSquareQ]
  have hu_bound : ∀ j, ‖quarticShearTangents 4 1 j‖ ≤ (8 : ℝ) := by
    intro j; fin_cases j <;> simp [quarticShearTangents] <;> norm_num
  have hres := certified_kinematic_and_formClosure_grasp
    unitSquareQ (quarticShearTangents 4 1) (fun j => ((bm5a_n0Q j).1, (bm5a_n0Q j).2))
    unitSquareQ_isSquare (matQToR bm5a_BLQ) (matQToR bm5a_BWQ) hLB hWB
    (R := 1) (M_u := 8) (C_L := 499 / 64) (h := 1 / 100000) (η := 1 / 200000000)
    (lam := 1 / 100) (C₀ := 313 / 20) (lam_min := 1 / 20)
    (δ_p := 1 / 200000) (δ_n := 1 / 200000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hQ_rad hu_bound hBL_norm hBW_norm hlam₀
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    C n_arc hE0 hELip hn_unit hn_close
  have hq : ((1 : ℝ) / 20) / (4 * (313 / 20)) = 1 / 1252 := by norm_num
  rw [hq] at hres
  exact hres

/-! #### Benchmark 5b: `(3, 4, 5)` Pythagorean Quartic Shear (`c₁ = c₂ = 2/3`, exact unit normals) -/

def bm5b_uQ : Fin 4 → ℚ × ℚ := ![(1, 4 / 3), (4 / 3, 1), (-1, 4 / 3), (4 / 3, -1)]

def bm5b_BLQ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![   7 / 48,   7 / 64,  -47 / 192,  -79 / 192;
      -25 / 48, -25 / 64,  -79 / 192,  -47 / 192;
      -49 / 48,  -1 / 64, -103 / 192,  121 / 192;
       31 / 48,  31 / 64,  121 / 192, -103 / 192 ]

/-- Exact rational **unit-norm** inward orthogonal flank normals (`⟨u_k, n₀_k⟩ = 0`, `‖n₀_k‖₂ = 1`). -/
def bm5b_n0Q : Fin 4 → ℚ × ℚ :=
  ![(-4 / 5, 3 / 5), (3 / 5, -4 / 5), (4 / 5, 3 / 5), (3 / 5, 4 / 5)]

def bm5b_BWQ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![ -35 / 48,   5 / 48,  -5 / 36, 7 / 16;
        5 / 48, -35 / 48,   5 / 36, 7 / 16;
       -5 / 48,  35 / 48, -35 / 36, 1 / 16;
       35 / 48,  -5 / 48,  35 / 36, 1 / 16 ]

theorem pythShear_chuck_det : (chuckMatrix (quarticShearTangents (2 / 3) (2 / 3))).det = -64 / 9 := by
  rw [det_quarticShearTangents]; norm_num

theorem pythShear_normals_unit_and_orth :
    (∀ k : Fin 4, (bm5b_n0Q k).1 ^ 2 + (bm5b_n0Q k).2 ^ 2 = 1) ∧
    (∀ k : Fin 4, (bm5b_uQ k).1 * (bm5b_n0Q k).1 + (bm5b_uQ k).2 * (bm5b_n0Q k).2 = 0) := by
  decide +kernel

/-- **Benchmark 5b (Pythagorean `(3,4,5)` Quartic Shear with Exact Unit Inward Normals)**:
Simultaneous unique 4-jaw square contact (`C_L = 147/64`) and strict frictionless form-closure
with `Q₁ ≥ 9 / 1076` for `η = 1 / 100_000`, `lam = 1 / 100`, `h = 1 / 1_000`, `δ_n = 1 / 2_000`. -/
theorem benchmark5b_pythShear_4jaw_unit_normal_grasp
    (C n_arc : Fin 4 → ℝ → Pt2)
    (hE0 : ∀ k, ‖C k 0 - unitSquareQ k‖ ≤ (1 / 100000 : ℝ))
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      ∀ t ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      ‖(C k s - unitSquareQ k - s • quarticShearTangents (2 / 3) (2 / 3) k) -
       (C k t - unitSquareQ k - t • quarticShearTangents (2 / 3) (2 / 3) k)‖ ≤
        (1 / 100 : ℝ) * |s - t|)
    (hn_unit : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      (n_arc k s).1 ^ 2 + (n_arc k s).2 ^ 2 ≤ 1)
    (hn_close : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      ((n_arc k s).1 - (bm5b_n0Q k).1) ^ 2 + ((n_arc k s).2 - (bm5b_n0Q k).2) ^ 2 ≤
        (1 / 2000 : ℝ) ^ 2) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * (147 / 64 : ℝ) * (1 / 100000) ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ (1 / 1000 : ℝ) →
        IsSquareQuad (fun k => C k (t k)) → t = s) ∧
      HasQualityQ1 (fun k => wrench2D (C k (s k)) (n_arc k (s k))) (9 / 1076) ∧
      HasQualityQ1_L2 (fun k => wrench2D (C k (s k)) (n_arc k (s k))) (9 / 1076) ∧
      HasFormClosure (fun k => wrench2D (C k (s k)) (n_arc k (s k))) := by
  have hu_eq : (fun k => (((bm5b_uQ k).1 : ℝ), ((bm5b_uQ k).2 : ℝ))) =
      quarticShearTangents (2 / 3) (2 / 3) := by
    ext k <;> fin_cases k <;> simp [bm5b_uQ, quarticShearTangents] <;> norm_num
  have hLB : chuckMatrix (quarticShearTangents (2 / 3) (2 / 3)) * matQToR bm5b_BLQ = 1 := by
    have hq : chuckMatrixQ bm5b_uQ * bm5b_BLQ = 1 := by decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [chuckMatrixQ_cast, hu_eq] at hR
    exact hR
  have hWB : augWrenchMat (fun j => wrench2D (unitSquareQ j)
      ((bm5b_n0Q j).1, (bm5b_n0Q j).2)) * matQToR bm5b_BWQ = 1 := by
    have hq : augWrenchMatQ (fun j => wrench2DQ (unitSquareQQ j) (bm5b_n0Q j)) * bm5b_BWQ = 1 := by
      decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [augWrenchMatQ_cast] at hR
    have hweq : (fun j i => (wrench2DQ (unitSquareQQ j) (bm5b_n0Q j) i : ℝ)) =
        (fun j => wrench2D (unitSquareQ j) ((bm5b_n0Q j).1, (bm5b_n0Q j).2)) := by
      ext j i
      have hQeq : (((unitSquareQQ j).1 : ℝ), ((unitSquareQQ j).2 : ℝ)) = unitSquareQ j := by
        fin_cases j <;> simp [unitSquareQQ, unitSquareQ]
      rw [← hQeq]
      exact congrFun (wrench2DQ_cast (unitSquareQQ j) (bm5b_n0Q j)) i
    rwa [hweq] at hR
  have hBL_norm : ∀ j, ∑ k, |matQToR bm5b_BLQ j k| ≤ (147 / 64 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm5b_BLQ j k| ≤ 147 / 64 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hBW_norm : ∀ j, ∑ k, |matQToR bm5b_BWQ j k| ≤ (269 / 144 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm5b_BWQ j k| ≤ 269 / 144 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam₀ : ∀ j, (1 / 16 : ℝ) ≤ matQToR bm5b_BWQ j (Fin.last 3) := by
    have hq : ∀ j : Fin 4, (1 / 16 : ℚ) ≤ bm5b_BWQ j (Fin.last 3) := by decide +kernel
    intro j; simpa [matQToR] using (Rat.cast_le (K := ℝ)).2 (hq j)
  have hQ_rad : ∀ j, (unitSquareQ j).1 ^ 2 + (unitSquareQ j).2 ^ 2 ≤ (1 : ℝ) ^ 2 := by
    intro j; fin_cases j <;> simp [unitSquareQ]
  have hu_bound : ∀ j, ‖quarticShearTangents (2 / 3) (2 / 3) j‖ ≤ (4 / 3 : ℝ) := by
    intro j; fin_cases j <;> simp [quarticShearTangents] <;> norm_num
  have hres := certified_kinematic_and_formClosure_grasp
    unitSquareQ (quarticShearTangents (2 / 3) (2 / 3)) (fun j => ((bm5b_n0Q j).1, (bm5b_n0Q j).2))
    unitSquareQ_isSquare (matQToR bm5b_BLQ) (matQToR bm5b_BWQ) hLB hWB
    (R := 1) (M_u := 4 / 3) (C_L := 147 / 64) (h := 1 / 1000) (η := 1 / 100000)
    (lam := 1 / 100) (C₀ := 269 / 144) (lam_min := 1 / 16)
    (δ_p := 1 / 2000) (δ_n := 1 / 2000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hQ_rad hu_bound hBL_norm hBW_norm hlam₀
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    C n_arc hE0 hELip hn_unit hn_close
  have hq : ((1 : ℝ) / 16) / (4 * (269 / 144)) = 9 / 1076 := by norm_num
  rw [hq] at hres
  exact hres

/-! #### Coupled `C¹` Geometric Normal Bound & Non-Degenerate Benchmark 5b -/

/-- Exact planar unit-normal perturbation bound: if `‖v - u‖₂ ≤ δ < ‖u‖₂` (`σ² = 1`), then
the rotated unit normal `n(v) = σ • rot90(v) / ‖v‖₂` is unit-length, strictly orthogonal to `v`,
and satisfies `‖n(v) - σ • rot90(u) / ‖u‖₂‖₂ ≤ 2 δ / ‖u‖₂`. -/
theorem unitNormal_sub_le_of_tangent_sub (u v : Pt2) {σ δ : ℝ}
    (hσ : σ ^ 2 = 1) (hδ : 0 ≤ δ)
    (hu_pos : 0 < Real.sqrt (u.1 ^ 2 + u.2 ^ 2))
    (hdiff : (v.1 - u.1) ^ 2 + (v.2 - u.2) ^ 2 ≤ δ ^ 2)
    (hδ_lt : δ < Real.sqrt (u.1 ^ 2 + u.2 ^ 2)) :
    let nu := Real.sqrt (u.1 ^ 2 + u.2 ^ 2)
    let nv := Real.sqrt (v.1 ^ 2 + v.2 ^ 2)
    let n_u : Pt2 := (σ * (-u.2) / nu, σ * u.1 / nu)
    let n_v : Pt2 := (σ * (-v.2) / nv, σ * v.1 / nv)
    n_v.1 ^ 2 + n_v.2 ^ 2 = 1 ∧
      v.1 * n_v.1 + v.2 * n_v.2 = 0 ∧
      (n_v.1 - n_u.1) ^ 2 + (n_v.2 - n_u.2) ^ 2 ≤ (2 * δ / nu) ^ 2 := by
  intro nu nv n_u n_v
  have hnu_sq : nu ^ 2 = u.1 ^ 2 + u.2 ^ 2 := Real.sq_sqrt (by positivity)
  have hnv_sq : nv ^ 2 = v.1 ^ 2 + v.2 ^ 2 := Real.sq_sqrt (by positivity)
  have hnv_nn : 0 ≤ nv := Real.sqrt_nonneg _
  have hrev : |nv - nu| ≤ δ := by
    have hcs_sq : (v.1 * u.1 + v.2 * u.2) ^ 2 ≤ (nv * nu) ^ 2 := by
      have hid : (v.1 * u.1 + v.2 * u.2) ^ 2 + (v.1 * u.2 - v.2 * u.1) ^ 2 =
          (v.1 ^ 2 + v.2 ^ 2) * (u.1 ^ 2 + u.2 ^ 2) := by ring
      have hmul : (v.1 ^ 2 + v.2 ^ 2) * (u.1 ^ 2 + u.2 ^ 2) = (nv * nu) ^ 2 := by
        rw [← hnv_sq, ← hnu_sq]; ring
      nlinarith [sq_nonneg (v.1 * u.2 - v.2 * u.1)]
    have hcs : v.1 * u.1 + v.2 * u.2 ≤ nv * nu := by
      nlinarith [mul_nonneg hnv_nn (le_of_lt hu_pos)]
    have hsq : |nv - nu| ^ 2 ≤ δ ^ 2 := by
      rw [sq_abs]
      nlinarith [hnv_sq, hnu_sq, hdiff]
    nlinarith [abs_nonneg (nv - nu)]
  have hnv_pos : 0 < nv := by linarith [(abs_le.1 hrev).1]
  have hnu_ne : nu ≠ 0 := ne_of_gt hu_pos
  have hnv_ne : nv ≠ 0 := ne_of_gt hnv_pos
  have hunit : n_v.1 ^ 2 + n_v.2 ^ 2 = 1 := by
    simp only [n_v]
    have h1 : (σ * (-v.2) / nv) ^ 2 + (σ * v.1 / nv) ^ 2 =
        σ ^ 2 * (v.1 ^ 2 + v.2 ^ 2) / nv ^ 2 := by ring
    rw [h1, hσ, one_mul, ← hnv_sq, div_self (pow_ne_zero 2 hnv_ne)]
  have horth : v.1 * n_v.1 + v.2 * n_v.2 = 0 := by
    simp only [n_v]; ring
  refine ⟨hunit, horth, ?_⟩
  have hrot_eq : (n_v.1 - n_u.1) ^ 2 + (n_v.2 - n_u.2) ^ 2 =
      (v.1 / nv - u.1 / nu) ^ 2 + (v.2 / nv - u.2 / nu) ^ 2 := by
    simp only [n_v, n_u]
    calc (σ * -v.2 / nv - σ * -u.2 / nu) ^ 2 + (σ * v.1 / nv - σ * u.1 / nu) ^ 2
        = σ ^ 2 * ((v.1 / nv - u.1 / nu) ^ 2 + (v.2 / nv - u.2 / nu) ^ 2) := by ring
      _ = (v.1 / nv - u.1 / nu) ^ 2 + (v.2 / nv - u.2 / nu) ^ 2 := by rw [hσ, one_mul]
  rw [hrot_eq]
  -- `v/nv - u/nu = (v - u)/nu + ((nu - nv)/nu) * (v/nv)`
  let a : Fin 2 → ℝ := fun i => nu⁻¹ * (pt2ToFin2 v i - pt2ToFin2 u i)
  let b : Fin 2 → ℝ := fun i => ((nu - nv) / nu) * (nv⁻¹ * pt2ToFin2 v i)
  have hsplit : (fun i => nv⁻¹ * pt2ToFin2 v i - nu⁻¹ * pt2ToFin2 u i) = (fun i => a i + b i) := by
    ext i; simp only [a, b]; field_simp [hnu_ne, hnv_ne]; ring
  have ha_le : eucNorm a ≤ δ / nu := by
    rw [eucNorm_le_iff (div_nonneg hδ (le_of_lt hu_pos))]
    simp [a, eucNormSq, Fin.sum_univ_two, pt2ToFin2]
    have hlhs : (nu⁻¹ * (v.1 - u.1)) ^ 2 + (nu⁻¹ * (v.2 - u.2)) ^ 2 =
        nu⁻¹ ^ 2 * ((v.1 - u.1) ^ 2 + (v.2 - u.2) ^ 2) := by ring
    have hrhs : (δ / nu) ^ 2 = nu⁻¹ ^ 2 * δ ^ 2 := by field_simp [hnu_ne]
    rw [hlhs, hrhs]
    exact mul_le_mul_of_nonneg_left hdiff (sq_nonneg _)
  have hb_le : eucNorm b ≤ δ / nu := by
    rw [eucNorm_le_iff (div_nonneg hδ (le_of_lt hu_pos))]
    simp [b, eucNormSq, Fin.sum_univ_two, pt2ToFin2]
    have hlhs : ((nu - nv) / nu * (nv⁻¹ * v.1)) ^ 2 + ((nu - nv) / nu * (nv⁻¹ * v.2)) ^ 2 =
        ((nu - nv) / nu) ^ 2 * (nv⁻¹ ^ 2 * (v.1 ^ 2 + v.2 ^ 2)) := by ring
    have hv1 : nv⁻¹ ^ 2 * (v.1 ^ 2 + v.2 ^ 2) = 1 := by
      rw [← hnv_sq]; field_simp [hnv_ne]
    rw [hlhs, hv1, mul_one]
    have hnd : (nu - nv) ^ 2 ≤ δ ^ 2 := by
      have : |nv - nu| ^ 2 ≤ δ ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hrev 2
      rw [sq_abs] at this; linarith
    have hdiv : ((nu - nv) / nu) ^ 2 = (nu - nv) ^ 2 / nu ^ 2 := by ring
    have hdiv2 : (δ / nu) ^ 2 = δ ^ 2 / nu ^ 2 := by ring
    rw [hdiv, hdiv2]
    exact div_le_div_of_nonneg_right hnd (sq_nonneg _)
  have hsum : eucNorm (fun i => nv⁻¹ * pt2ToFin2 v i - nu⁻¹ * pt2ToFin2 u i) ≤ 2 * δ / nu := by
    rw [hsplit]
    calc eucNorm (fun i => a i + b i) ≤ eucNorm a + eucNorm b := eucNorm_add_le a b
      _ ≤ δ / nu + δ / nu := add_le_add ha_le hb_le
      _ = 2 * δ / nu := by ring
  have hsq := (eucNorm_le_iff (by positivity : 0 ≤ 2 * δ / nu)).1 hsum
  simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, div_eq_inv_mul] using hsq

/-- Scalar MVT Lipschitz helper on `[-h, h]`. -/
private lemma lip_of_hasDerivAt_Icc {f f' : ℝ → ℝ} {h L : ℝ} (_hL : 0 ≤ L)
    (hderiv : ∀ x ∈ Set.Icc (-h) h, HasDerivAt f (f' x) x)
    (hbound : ∀ x ∈ Set.Icc (-h) h, |f' x| ≤ L)
    {s t : ℝ} (hs : s ∈ Set.Icc (-h) h) (ht : t ∈ Set.Icc (-h) h) :
    |f s - f t| ≤ L * |s - t| := by
  have hord : ∀ a b : ℝ, a ∈ Set.Icc (-h) h → b ∈ Set.Icc (-h) h → a < b →
      |f b - f a| ≤ L * (b - a) := by
    intro a b ha hb hab
    have hsub : Set.Icc a b ⊆ Set.Icc (-h) h := Set.Icc_subset_Icc ha.1 hb.2
    have hcont : ContinuousOn f (Set.Icc a b) := fun x hx =>
      (hderiv x (hsub hx)).continuousAt.continuousWithinAt
    have hdiff : ∀ x ∈ Set.Ioo a b, HasDerivAt f (f' x) x := fun x hx =>
      hderiv x (hsub (Set.Ioo_subset_Icc_self hx))
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f f' hab hcont hdiff
    have hba_ne : b - a ≠ 0 := sub_ne_zero.2 (ne_of_gt hab)
    have hba_pos : 0 < b - a := sub_pos.2 hab
    have heq : f b - f a = f' c * (b - a) := by
      have := congrArg (fun z => z * (b - a)) hslope
      rw [div_mul_cancel₀ _ hba_ne] at this
      exact this.symm
    rw [heq, abs_mul, abs_of_pos hba_pos]
    exact mul_le_mul_of_nonneg_right (hbound c (hsub (Set.Ioo_subset_Icc_self hc))) (le_of_lt hba_pos)
  rcases lt_trichotomy s t with hlt | rfl | hgt
  · rw [abs_sub_comm (f s) (f t), abs_sub_comm s t, abs_of_pos (sub_pos.2 hlt)]
    exact hord s t hs ht hlt
  · simp
  · rw [abs_of_pos (sub_pos.2 hgt)]
    exact hord t s ht hs hgt

/-- **Benchmark 5b-coupled (`C¹` Geometric-Normal + Non-Degenerate 4-Jaw Grasp)**:
Closes the decoupling between curve `C` and normal `n_arc`: given 4 differentiable tooth flanks
`C k` with derivative `C' k` satisfying `‖C' k s - d(pythShearPhi)_{Q_k}(Q_k)‖₂ ≤ 1 / 2500` on
`[-1/1000, 1/1000]` and `‖C k 0 - Q_k‖_∞ ≤ 1 / 100000`, the **actual geometric inward unit
normal** `n_geom k s = σ_k • rot90(C' k s) / ‖C' k s‖₂` (`σ = (1, -1, -1, 1)`) is automatically
unit-length, strictly orthogonal to `C' k (s* k)`, and achieves:
1. unique simultaneous 4-jaw square contact `IsSquareQuad (fun k => C k (s* k))`,
2. strict **non-degeneracy** of the square (`‖C 1 (s* 1) - C 0 (s* 0)‖₂² ≥ 1`), and
3. strict frictionless form-closure with Ferrari–Canny quality `Q₁ ≥ 9 / 1076`. -/
theorem benchmark5b_pythShear_C1_coupled_grasp
    (C C' : Fin 4 → ℝ → Pt2)
    (hE0 : ∀ k, ‖C k 0 - unitSquareQ k‖ ≤ (1 / 100000 : ℝ))
    (hderiv : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      HasDerivAt (fun t => (C k t).1) (C' k s).1 s ∧
      HasDerivAt (fun t => (C k t).2) (C' k s).2 s)
    (htan : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      ((C' k s).1 - (quarticShearTangents (2 / 3) (2 / 3) k).1) ^ 2 +
      ((C' k s).2 - (quarticShearTangents (2 / 3) (2 / 3) k).2) ^ 2 ≤ (1 / 2500 : ℝ) ^ 2) :
    let σ : Fin 4 → ℝ := ![1, -1, -1, 1]
    let n_geom : Fin 4 → ℝ → Pt2 := fun k s =>
      let nv := Real.sqrt ((C' k s).1 ^ 2 + (C' k s).2 ^ 2)
      (σ k * (-(C' k s).2) / nv, σ k * (C' k s).1 / nv)
    ∃ s : Vec 4, ‖s‖ ≤ 8 * (147 / 64 : ℝ) * (1 / 100000) ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (1 : ℝ) ≤ ((C 1 (s 1)).1 - (C 0 (s 0)).1) ^ 2 + ((C 1 (s 1)).2 - (C 0 (s 0)).2) ^ 2 ∧
      (∀ t : Vec 4, ‖t‖ ≤ (1 / 1000 : ℝ) →
        IsSquareQuad (fun k => C k (t k)) → t = s) ∧
      (∀ k, (n_geom k (s k)).1 ^ 2 + (n_geom k (s k)).2 ^ 2 = 1) ∧
      (∀ k, (C' k (s k)).1 * (n_geom k (s k)).1 + (C' k (s k)).2 * (n_geom k (s k)).2 = 0) ∧
      HasQualityQ1 (fun k => wrench2D (C k (s k)) (n_geom k (s k))) (9 / 1076) ∧
      HasQualityQ1_L2 (fun k => wrench2D (C k (s k)) (n_geom k (s k))) (9 / 1076) ∧
      HasFormClosure (fun k => wrench2D (C k (s k)) (n_geom k (s k))) := by
  intro σ n_geom
  let u := quarticShearTangents (2 / 3) (2 / 3)
  have hu_norm : ∀ k : Fin 4, Real.sqrt ((u k).1 ^ 2 + (u k).2 ^ 2) = 5 / 3 := by
    intro k
    have hsq : (u k).1 ^ 2 + (u k).2 ^ 2 = (5 / 3 : ℝ) ^ 2 := by
      fin_cases k <;> simp [u, quarticShearTangents] <;> norm_num
    rw [hsq, Real.sqrt_sq (by norm_num)]
  have hELip : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      ∀ t ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      ‖(C k s - unitSquareQ k - s • u k) - (C k t - unitSquareQ k - t • u k)‖ ≤
        (1 / 100 : ℝ) * |s - t| := by
    intro k s hs t ht
    rw [norm_pt2_eq]
    have hfst : |((C k s - unitSquareQ k - s • u k) - (C k t - unitSquareQ k - t • u k)).1| ≤
        (1 / 2500 : ℝ) * |s - t| := by
      refine lip_of_hasDerivAt_Icc
        (f := fun r => (C k r).1 - (unitSquareQ k).1 - r * (u k).1)
        (f' := fun r => (C' k r).1 - (u k).1) (by norm_num) ?_ ?_ hs ht
      · intro x hx
        have h1 : HasDerivAt (fun r : ℝ => ((C k r).1 - (unitSquareQ k).1) - r * (u k).1)
            ((C' k x).1 - 1 * (u k).1) x :=
          ((hderiv k x hx).1.sub_const (unitSquareQ k).1).sub
            ((hasDerivAt_id x).mul_const (u k).1)
        exact h1.congr_deriv (by ring)
      · intro x hx
        have hx' := htan k x hx
        have : |(C' k x).1 - (u k).1| ^ 2 ≤ (1 / 2500 : ℝ) ^ 2 := by
          rw [sq_abs]; nlinarith [sq_nonneg ((C' k x).2 - (u k).2)]
        nlinarith [abs_nonneg ((C' k x).1 - (u k).1)]
    have hsnd : |((C k s - unitSquareQ k - s • u k) - (C k t - unitSquareQ k - t • u k)).2| ≤
        (1 / 2500 : ℝ) * |s - t| := by
      refine lip_of_hasDerivAt_Icc
        (f := fun r => (C k r).2 - (unitSquareQ k).2 - r * (u k).2)
        (f' := fun r => (C' k r).2 - (u k).2) (by norm_num) ?_ ?_ hs ht
      · intro x hx
        have h1 : HasDerivAt (fun r : ℝ => ((C k r).2 - (unitSquareQ k).2) - r * (u k).2)
            ((C' k x).2 - 1 * (u k).2) x :=
          ((hderiv k x hx).2.sub_const (unitSquareQ k).2).sub
            ((hasDerivAt_id x).mul_const (u k).2)
        exact h1.congr_deriv (by ring)
      · intro x hx
        have hx' := htan k x hx
        have : |(C' k x).2 - (u k).2| ^ 2 ≤ (1 / 2500 : ℝ) ^ 2 := by
          rw [sq_abs]; nlinarith [sq_nonneg ((C' k x).1 - (u k).1)]
        nlinarith [abs_nonneg ((C' k x).2 - (u k).2)]
    have hstep : (1 / 2500 : ℝ) * |s - t| ≤ (1 / 100 : ℝ) * |s - t| := by
      nlinarith [abs_nonneg (s - t)]
    exact max_le (hfst.trans hstep) (hsnd.trans hstep)
  have hnom : ∀ k : Fin 4,
      (σ k * (-(u k).2) / (5 / 3 : ℝ), σ k * (u k).1 / (5 / 3 : ℝ)) =
        (((bm5b_n0Q k).1 : ℝ), ((bm5b_n0Q k).2 : ℝ)) := by
    intro k
    fin_cases k <;> apply Prod.ext <;>
      simp [σ, u, quarticShearTangents, bm5b_n0Q] <;> norm_num
  have hgeom : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      (n_geom k s).1 ^ 2 + (n_geom k s).2 ^ 2 = 1 ∧
      (C' k s).1 * (n_geom k s).1 + (C' k s).2 * (n_geom k s).2 = 0 ∧
      ((n_geom k s).1 - (bm5b_n0Q k).1) ^ 2 + ((n_geom k s).2 - (bm5b_n0Q k).2) ^ 2 ≤
        (1 / 2000 : ℝ) ^ 2 := by
    intro k s hs
    have hσ_sq : (σ k) ^ 2 = 1 := by fin_cases k <;> simp [σ]
    have hnb := unitNormal_sub_le_of_tangent_sub (u k) (C' k s) hσ_sq
      (by norm_num : (0 : ℝ) ≤ 1 / 2500)
      (by rw [hu_norm k]; norm_num) (htan k s hs)
      (by rw [hu_norm k]; norm_num)
    refine ⟨hnb.1, hnb.2.1, ?_⟩
    have h3 := hnb.2.2
    rw [hu_norm k] at h3
    have h1 := congrArg Prod.fst (hnom k)
    have h2 := congrArg Prod.snd (hnom k)
    dsimp only at h1 h2 h3
    rw [h1, h2] at h3
    have hnum : (2 * (1 / 2500 : ℝ) / (5 / 3)) ^ 2 ≤ (1 / 2000 : ℝ) ^ 2 := by norm_num
    exact h3.trans hnum
  obtain ⟨s, hs_norm, hsq, huniq, hq1, hq2, hfc⟩ :=
    benchmark5b_pythShear_4jaw_unit_normal_grasp C n_geom hE0 hELip
      (fun k x hx => le_of_eq (hgeom k x hx).1)
      (fun k x hx => (hgeom k x hx).2.2)
  have hs_mem : ∀ k, s k ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000) := fun k =>
    abs_le.1 (((norm_vec_le_iff (by norm_num : (0 : ℝ) ≤ 8 * (147 / 64) * (1 / 100000))).1
      hs_norm k).trans (by norm_num))
  have hdrift_k : ∀ k : Fin 4, ‖C k (s k) - unitSquareQ k‖ ≤ (1 / 1000 : ℝ) := by
    intro k
    have hu_le : ‖u k‖ ≤ (4 / 3 : ℝ) := by
      fin_cases k <;> simp [u, quarticShearTangents] <;> norm_num
    have hd := picket_contact_drift_le hu_le (by norm_num : (0 : ℝ) ≤ 1 / 100)
      (by norm_num : (0 : ℝ) ≤ 8 * (147 / 64) * (1 / 100000)) (by norm_num)
      ((norm_vec_le_iff (by norm_num)).1 hs_norm k) (hE0 k) (hELip k)
    linarith
  have hnondeg : (1 : ℝ) ≤
      ((C 1 (s 1)).1 - (C 0 (s 0)).1) ^ 2 + ((C 1 (s 1)).2 - (C 0 (s 0)).2) ^ 2 := by
    have hd0x := (abs_le.1 ((abs_fst_le_norm_pt2 _).trans (hdrift_k 0)))
    have hd0y := (abs_le.1 ((abs_snd_le_norm_pt2 _).trans (hdrift_k 0)))
    have hd1x := (abs_le.1 ((abs_fst_le_norm_pt2 _).trans (hdrift_k 1)))
    have hd1y := (abs_le.1 ((abs_snd_le_norm_pt2 _).trans (hdrift_k 1)))
    simp only [Prod.fst_sub, Prod.snd_sub, unitSquareQ, Matrix.cons_val_zero,
      Matrix.cons_val_one] at hd0x hd0y hd1x hd1y
    nlinarith
  exact ⟨s, hs_norm, hsq, hnondeg, huniq,
    fun k => (hgeom k (s k) (hs_mem k)).1,
    fun k => (hgeom k (s k) (hs_mem k)).2.1,
    hq1, hq2, hfc⟩

/-! #### Benchmark 5c: `(3, 4, 5)` Pythagorean Quartic Shear + Exact 2D Coulomb Friction (`μ ≥ 1/2`) -/

def bm5c_idx : Fin 4 → Fin 4 := ![0, 1, 2, 3]
def bm5c_sQ : Fin 4 → ℚ := ![1, -1, 1, -1]

/-- Exact rational `4 × 4` inverse for Benchmark 5c (`μ_min = 1/2`, `C₀ = 135/112`,
`lam_min = 3/16`, `Q₁ ≥ 7/180`). -/
def bm5c_BWQ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![ -95 / 168,  25 / 168,   5 / 28, 5 / 16;
       25 / 168, -95 / 168,  -5 / 28, 5 / 16;
       23 / 168,  47 / 168, -13 / 28, 3 / 16;
       47 / 168,  23 / 168,  13 / 28, 3 / 16 ]

/-- **Benchmark 5c (Pythagorean `(3,4,5)` 4-Jaw Square Chuck + Exact 2D Coulomb Force-Closure)**:
Instantiates Theorem 5.3 (`certified_kinematic_and_coulomb_grasp`) at `μ ≥ 1/2` with alternating
Walsh–Hadamard friction-cone rays `s = (1, -1, 1, -1)` (one per jaw), lifting the certified
unit-normal-force quality from `9/1076 ≈ 0.00836` to **`7/180 ≈ 0.03889`** (`4.65×` improvement)
and expanding the certified tolerances `5×` (`η = 1/20000`, `δ_p = δ_n = 1/400`). -/
theorem benchmark5c_pythShear_4jaw_coulomb_grasp
    (C n_arc : Fin 4 → ℝ → Pt2) {μ : ℝ} (hμ : 1 / 2 ≤ μ)
    (hE0 : ∀ k, ‖C k 0 - unitSquareQ k‖ ≤ (1 / 20000 : ℝ))
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      ∀ t ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      ‖(C k s - unitSquareQ k - s • quarticShearTangents (2 / 3) (2 / 3) k) -
       (C k t - unitSquareQ k - t • quarticShearTangents (2 / 3) (2 / 3) k)‖ ≤
        (1 / 100 : ℝ) * |s - t|)
    (hn_unit : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      (n_arc k s).1 ^ 2 + (n_arc k s).2 ^ 2 = 1)
    (hn_close : ∀ k, ∀ s ∈ Set.Icc (-(1 / 1000 : ℝ)) (1 / 1000),
      ((n_arc k s).1 - (bm5b_n0Q k).1) ^ 2 + ((n_arc k s).2 - (bm5b_n0Q k).2) ^ 2 ≤
        (1 / 400 : ℝ) ^ 2) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * (147 / 64 : ℝ) * (1 / 20000) ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ (1 / 1000 : ℝ) →
        IsSquareQuad (fun k => C k (t k)) → t = s) ∧
      HasQualityQ1
        (fun j => wrench2D (C (bm5c_idx j) (s (bm5c_idx j)))
          (coneRay2D (n_arc (bm5c_idx j) (s (bm5c_idx j))) (bm5c_sQ j : ℝ) (1 / 2)))
        (7 / 180) ∧
      HasForceClosure2D (fun k => C k (s k)) (fun k => n_arc k (s k)) μ := by
  have hu_eq : (fun k => (((bm5b_uQ k).1 : ℝ), ((bm5b_uQ k).2 : ℝ))) =
      quarticShearTangents (2 / 3) (2 / 3) := by
    ext k <;> fin_cases k <;> simp [bm5b_uQ, quarticShearTangents] <;> norm_num
  have hLB : chuckMatrix (quarticShearTangents (2 / 3) (2 / 3)) * matQToR bm5b_BLQ = 1 := by
    have hq : chuckMatrixQ bm5b_uQ * bm5b_BLQ = 1 := by decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [chuckMatrixQ_cast, hu_eq] at hR
    exact hR
  have hWB : augWrenchMat (fun j => wrench2D (unitSquareQ (bm5c_idx j))
      (coneRay2D ((bm5b_n0Q (bm5c_idx j)).1, (bm5b_n0Q (bm5c_idx j)).2)
        (bm5c_sQ j : ℝ) (1 / 2))) * matQToR bm5c_BWQ = 1 := by
    have hq : augWrenchMatQ (fun j => wrench2DQ (unitSquareQQ (bm5c_idx j))
        (coneRay2DQ (bm5b_n0Q (bm5c_idx j)) (bm5c_sQ j) (1 / 2))) * bm5c_BWQ = 1 := by
      decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [augWrenchMatQ_cast] at hR
    have hweq : (fun j i => (wrench2DQ (unitSquareQQ (bm5c_idx j))
          (coneRay2DQ (bm5b_n0Q (bm5c_idx j)) (bm5c_sQ j) (1 / 2)) i : ℝ)) =
        (fun j => wrench2D (unitSquareQ (bm5c_idx j))
          (coneRay2D ((bm5b_n0Q (bm5c_idx j)).1, (bm5b_n0Q (bm5c_idx j)).2)
            (bm5c_sQ j : ℝ) (1 / 2))) := by
      ext j i
      have hQeq : (((unitSquareQQ (bm5c_idx j)).1 : ℝ), ((unitSquareQQ (bm5c_idx j)).2 : ℝ)) =
          unitSquareQ (bm5c_idx j) := by
        fin_cases j <;> simp [bm5c_idx, unitSquareQQ, unitSquareQ]
      have hc := congrFun (wrench2DQ_cast (unitSquareQQ (bm5c_idx j))
        (coneRay2DQ (bm5b_n0Q (bm5c_idx j)) (bm5c_sQ j) (1 / 2))) i
      rw [hQeq, coneRay2DQ_cast] at hc
      have hhalf : ((1 / 2 : ℚ) : ℝ) = (1 / 2 : ℝ) := by norm_num
      rwa [hhalf] at hc
    rwa [hweq] at hR
  have hBL_norm : ∀ j, ∑ k, |matQToR bm5b_BLQ j k| ≤ (147 / 64 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm5b_BLQ j k| ≤ 147 / 64 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hBW_norm : ∀ j, ∑ k, |matQToR bm5c_BWQ j k| ≤ (135 / 112 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm5c_BWQ j k| ≤ 135 / 112 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam₀ : ∀ j, (3 / 16 : ℝ) ≤ matQToR bm5c_BWQ j (Fin.last 3) := by
    have hq : ∀ j : Fin 4, (3 / 16 : ℚ) ≤ bm5c_BWQ j (Fin.last 3) := by decide +kernel
    intro j; simpa [matQToR] using (Rat.cast_le (K := ℝ)).2 (hq j)
  have hray_s : ∀ j : Fin 4, |(bm5c_sQ j : ℝ)| ≤ 1 := by
    intro j; fin_cases j <;> simp [bm5c_sQ]
  have hQ_rad : ∀ j, (unitSquareQ j).1 ^ 2 + (unitSquareQ j).2 ^ 2 ≤ (1 : ℝ) ^ 2 := by
    intro j; fin_cases j <;> simp [unitSquareQ]
  have hu_bound : ∀ j, ‖quarticShearTangents (2 / 3) (2 / 3) j‖ ≤ (4 / 3 : ℝ) := by
    intro j; fin_cases j <;> simp [quarticShearTangents] <;> norm_num
  have hres := certified_kinematic_and_coulomb_grasp
    unitSquareQ (quarticShearTangents (2 / 3) (2 / 3))
    (fun j => ((bm5b_n0Q j).1, (bm5b_n0Q j).2))
    unitSquareQ_isSquare bm5c_idx (fun j => (bm5c_sQ j : ℝ)) hray_s
    (matQToR bm5b_BLQ) (matQToR bm5c_BWQ) hLB hWB
    (R := 1) (M_u := 4 / 3) (C_L := 147 / 64) (h := 1 / 1000) (η := 1 / 20000)
    (lam := 1 / 100) (C₀ := 135 / 112) (lam_min := 3 / 16) (μ_min := 1 / 2)
    (δ_p := 1 / 400) (δ_n := 1 / 400)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hQ_rad hu_bound hBL_norm hBW_norm hlam₀
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    C n_arc hμ hE0 hELip hn_unit hn_close
  have hq : ((3 : ℝ) / 16) / (4 * (135 / 112)) = 7 / 180 := by norm_num
  rw [hq] at hres
  exact hres

/-! #### Benchmark 5b-concrete: Direct `C¹`-Coupled Instantiation on `quarticShear (2/3) (2/3)` -/

/-- Radial pushed-forward arcs of the Pythagorean quartic shear `Φ_{2/3, 2/3}((1 + s) Q_k)`. -/
noncomputable def pythShearArc (k : Fin 4) (s : ℝ) : Pt2 :=
  quarticShear (2 / 3) (2 / 3) ((1 + s) * (unitSquareQ k).1, (1 + s) * (unitSquareQ k).2)

/-- Exact analytic derivative `d/ds [pythShearArc k s]`. -/
noncomputable def pythShearArcDeriv (k : Fin 4) (s : ℝ) : Pt2 :=
  let u := (2 / 3 : ℝ) * ((1 + s) ^ 4 - (1 + s) ^ 2)
  let du := (2 / 3 : ℝ) * (4 * (1 + s) ^ 3 - 2 * (1 + s))
  let dv := (2 / 3 : ℝ) * (4 * u ^ 3 - 2 * u) * du
  match k with
  | ⟨0, _⟩ => (1, du)
  | ⟨1, _⟩ => (du, 1 + dv)
  | ⟨2, _⟩ => (-1, du)
  | ⟨3, _⟩ => (du, -1 + dv)

private lemma hasDerivAt_pythShearArc (k : Fin 4) (s : ℝ) :
    HasDerivAt (fun x => (pythShearArc k x).1) (pythShearArcDeriv k s).1 s ∧
    HasDerivAt (fun x => (pythShearArc k x).2) (pythShearArcDeriv k s).2 s := by
  have h1s : HasDerivAt (fun x : ℝ => 1 + x) 1 s := (hasDerivAt_id s).const_add (1 : ℝ)
  have hu : HasDerivAt (fun x : ℝ => (2 / 3 : ℝ) * ((1 + x) ^ 4 - (1 + x) ^ 2))
      ((2 / 3 : ℝ) * (4 * (1 + s) ^ 3 - 2 * (1 + s))) s := by
    have h := ((h1s.pow 4).sub (h1s.pow 2)).const_mul (2 / 3 : ℝ)
    convert h using 1
    ring
  fin_cases k <;> dsimp only
  · constructor
    · convert h1s using 1
      · ext x; simp [pythShearArc, quarticShear, unitSquareQ]
      · rfl
    · convert hu using 1
      · ext x; simp [pythShearArc, quarticShear, unitSquareQ]
      · rfl
  · constructor
    · convert hu using 1
      · ext x; simp [pythShearArc, quarticShear, unitSquareQ]
      · rfl
    · have hv := h1s.add (((hu.pow 4).sub (hu.pow 2)).const_mul (2 / 3 : ℝ))
      convert hv using 1
      · ext x; simp [pythShearArc, quarticShear, unitSquareQ]
      · dsimp [pythShearArcDeriv]; ring
  · constructor
    · convert h1s.neg using 1
      · ext x; simp [pythShearArc, quarticShear, unitSquareQ]
      · rfl
    · convert hu using 1
      · ext x; simp [pythShearArc, quarticShear, unitSquareQ]; ring
      · rfl
  · constructor
    · convert hu using 1
      · ext x; simp [pythShearArc, quarticShear, unitSquareQ]; ring
      · rfl
    · have hv := h1s.neg.add (((hu.pow 4).sub (hu.pow 2)).const_mul (2 / 3 : ℝ))
      convert hv using 1
      · ext x; simp [pythShearArc, quarticShear, unitSquareQ]; ring
      · dsimp [pythShearArcDeriv]; ring

private lemma pythShearArcDeriv_sub_le (k : Fin 4) (s : ℝ)
    (hs : s ∈ Set.Icc (-(1 / 50000 : ℝ)) (1 / 50000)) :
    ((pythShearArcDeriv k s).1 - (quarticShearTangents (2 / 3) (2 / 3) k).1) ^ 2 +
    ((pythShearArcDeriv k s).2 - (quarticShearTangents (2 / 3) (2 / 3) k).2) ^ 2 ≤
      (1 / 5000 : ℝ) ^ 2 := by
  have hs1 : -(1 / 50000 : ℝ) ≤ s := hs.1
  have hs2 : s ≤ 1 / 50000 := hs.2
  set uval : ℝ := (2 / 3 : ℝ) * ((1 + s) ^ 4 - (1 + s) ^ 2)
  set duval : ℝ := (2 / 3 : ℝ) * (4 * (1 + s) ^ 3 - 2 * (1 + s))
  have hdu_diff : |duval - 4 / 3| ≤ 1 / 7000 := by
    have hfac : duval - 4 / 3 = (2 / 3 : ℝ) * s * (10 + 12 * s + 4 * s ^ 2) := by
      dsimp only [duval]; ring
    rw [hfac, abs_le]
    have hs_sq : 0 ≤ s ^ 2 := sq_nonneg s
    have hs_sq_le : s ^ 2 ≤ (1 / 50000 : ℝ) ^ 2 := by nlinarith
    constructor <;> nlinarith
  have hdu_abs : |duval| ≤ 3 / 2 := by
    have h1 := abs_le.1 hdu_diff; rw [abs_le]; constructor <;> linarith
  have hu_abs : |uval| ≤ 1 / 25000 := by
    have hfac : uval = (2 / 3 : ℝ) * s * (1 + s) ^ 2 * (2 + s) := by
      dsimp only [uval]; ring
    rw [hfac, abs_le]
    have h1s_sq : (1 + s) ^ 2 ≤ (50001 / 50000 : ℝ) ^ 2 := by nlinarith
    have h1s_lo : (49999 / 50000 : ℝ) ^ 2 ≤ (1 + s) ^ 2 := by nlinarith
    constructor <;> nlinarith
  have hdv_abs : |(2 / 3 : ℝ) * (4 * uval ^ 3 - 2 * uval) * duval| ≤ 1 / 10000 := by
    have hu1 := abs_le.1 hu_abs
    have hu_sq : uval ^ 2 ≤ (1 / 25000 : ℝ) ^ 2 := by nlinarith
    have hpoly : |4 * uval ^ 3 - 2 * uval| ≤ 1 / 10000 := by
      have hfac : 4 * uval ^ 3 - 2 * uval = uval * (4 * uval ^ 2 - 2) := by ring
      rw [hfac, abs_mul]
      have h2 : |4 * uval ^ 2 - 2| ≤ 2 := by
        rw [abs_le]; constructor <;> nlinarith [sq_nonneg uval]
      calc |uval| * |4 * uval ^ 2 - 2| ≤ (1 / 25000) * 2 :=
            mul_le_mul hu_abs h2 (abs_nonneg _) (by norm_num)
        _ ≤ 1 / 10000 := by norm_num
    rw [abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2 / 3)]
    calc (2 / 3 : ℝ) * |4 * uval ^ 3 - 2 * uval| * |duval|
        ≤ (2 / 3 : ℝ) * (1 / 10000) * (3 / 2) :=
          mul_le_mul (mul_le_mul_of_nonneg_left hpoly (by norm_num)) hdu_abs (abs_nonneg _) (by norm_num)
      _ = 1 / 10000 := by norm_num
  have hdu_sq : (duval - 4 / 3) ^ 2 ≤ (1 / 7000 : ℝ) ^ 2 := by
    rw [← sq_abs (duval - 4 / 3)]
    exact pow_le_pow_left₀ (abs_nonneg _) hdu_diff 2
  have hdv_sq : ((2 / 3 : ℝ) * (4 * uval ^ 3 - 2 * uval) * duval) ^ 2 ≤ (1 / 10000 : ℝ) ^ 2 := by
    rw [← sq_abs ((2 / 3 : ℝ) * (4 * uval ^ 3 - 2 * uval) * duval)]
    exact pow_le_pow_left₀ (abs_nonneg _) hdv_abs 2
  fin_cases k
  · change (1 - 1) ^ 2 + (duval - 2 * (2 / 3)) ^ 2 ≤ (1 / 5000 : ℝ) ^ 2
    have h1 : duval - 2 * (2 / 3) = duval - 4 / 3 := by ring
    rw [h1]; nlinarith
  · change (duval - 2 * (2 / 3)) ^ 2 + (1 + (2 / 3) * (4 * uval ^ 3 - 2 * uval) * duval - 1) ^ 2 ≤
      (1 / 5000 : ℝ) ^ 2
    have h1 : duval - 2 * (2 / 3) = duval - 4 / 3 := by ring
    have h2 : 1 + (2 / 3) * (4 * uval ^ 3 - 2 * uval) * duval - 1 =
        (2 / 3) * (4 * uval ^ 3 - 2 * uval) * duval := by ring
    rw [h1, h2]; nlinarith
  · change (-1 - -1) ^ 2 + (duval - 2 * (2 / 3)) ^ 2 ≤ (1 / 5000 : ℝ) ^ 2
    have h1 : duval - 2 * (2 / 3) = duval - 4 / 3 := by ring
    rw [h1]; nlinarith
  · change (duval - 2 * (2 / 3)) ^ 2 + (-1 + (2 / 3) * (4 * uval ^ 3 - 2 * uval) * duval - -1) ^ 2 ≤
      (1 / 5000 : ℝ) ^ 2
    have h1 : duval - 2 * (2 / 3) = duval - 4 / 3 := by ring
    have h2 : -1 + (2 / 3) * (4 * uval ^ 3 - 2 * uval) * duval - -1 =
        (2 / 3) * (4 * uval ^ 3 - 2 * uval) * duval := by ring
    rw [h1, h2]; nlinarith

/-- **Benchmark 5b-concrete (Direct `C¹`-Coupled Form-Closure on `quarticShear (2/3) (2/3)` + `δC`)**:
Unlike the abstract `C¹` wrapper `benchmark5b_pythShear_C1_coupled_grasp` (whose `[-1/1000, 1/1000]`
interval is wider than `quarticShear`'s own curvature drift), this theorem instantiates the **actual**
pushed-forward Pythagorean quartic-shear curves `C k s = pythShearArc k s + δC k s` on
`[-1/50000, 1/50000]` for **ANY** `C¹` perturbation `(δC, δC')` with `‖δC k 0‖ ≤ 1/10⁶` and
`‖δC' k s‖₂ ≤ 1/5000` (in particular `δC = 0`!), proving unique non-degenerate 4-jaw square contact,
exact orthogonality of the geometric unit normal to `C'`, and strict frictionless form-closure
with `Q₁ ≥ 9/1076`. -/
theorem benchmark5b_quarticShear_concrete_C1_grasp
    (δC δC' : Fin 4 → ℝ → Pt2)
    (hδ0 : ∀ k, ‖δC k 0‖ ≤ (1 / 1000000 : ℝ))
    (hδderiv : ∀ k, ∀ s ∈ Set.Icc (-(1 / 50000 : ℝ)) (1 / 50000),
      HasDerivAt (fun x => (δC k x).1) (δC' k s).1 s ∧
      HasDerivAt (fun x => (δC k x).2) (δC' k s).2 s)
    (hδtan : ∀ k, ∀ s ∈ Set.Icc (-(1 / 50000 : ℝ)) (1 / 50000),
      (δC' k s).1 ^ 2 + (δC' k s).2 ^ 2 ≤ (1 / 5000 : ℝ) ^ 2) :
    let C : Fin 4 → ℝ → Pt2 := fun k s =>
      ((pythShearArc k s).1 + (δC k s).1, (pythShearArc k s).2 + (δC k s).2)
    let C' : Fin 4 → ℝ → Pt2 := fun k s =>
      ((pythShearArcDeriv k s).1 + (δC' k s).1, (pythShearArcDeriv k s).2 + (δC' k s).2)
    let σ : Fin 4 → ℝ := ![1, -1, -1, 1]
    let n_geom : Fin 4 → ℝ → Pt2 := fun k s =>
      let r := Real.sqrt ((C' k s).1 ^ 2 + (C' k s).2 ^ 2)
      (σ k * (-(C' k s).2) / r, σ k * (C' k s).1 / r)
    ∃ s : Vec 4, ‖s‖ ≤ 8 * (147 / 64 : ℝ) * (1 / 1000000) ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (1 : ℝ) ≤ ((C 1 (s 1)).1 - (C 0 (s 0)).1) ^ 2 + ((C 1 (s 1)).2 - (C 0 (s 0)).2) ^ 2 ∧
      (∀ t : Vec 4, ‖t‖ ≤ (1 / 50000 : ℝ) →
        IsSquareQuad (fun k => C k (t k)) → t = s) ∧
      (∀ k, (n_geom k (s k)).1 ^ 2 + (n_geom k (s k)).2 ^ 2 = 1) ∧
      (∀ k, (C' k (s k)).1 * (n_geom k (s k)).1 + (C' k (s k)).2 * (n_geom k (s k)).2 = 0) ∧
      HasQualityQ1 (fun k => wrench2D (C k (s k)) (n_geom k (s k))) (9 / 1076) ∧
      HasQualityQ1_L2 (fun k => wrench2D (C k (s k)) (n_geom k (s k))) (9 / 1076) ∧
      HasFormClosure (fun k => wrench2D (C k (s k)) (n_geom k (s k))) := by
  intro C C' σ n_geom
  let u : Quad2 := quarticShearTangents (2 / 3) (2 / 3)
  have hu_norm : ∀ k, (u k).1 ^ 2 + (u k).2 ^ 2 = (5 / 3 : ℝ) ^ 2 := by
    intro k; fin_cases k <;> simp [u, quarticShearTangents] <;> norm_num
  have hshear0 : ∀ k : Fin 4, pythShearArc k 0 = unitSquareQ k := by
    intro k
    have h := quarticShear_fixes_unitSquare (2 / 3) (2 / 3) k
    simpa [pythShearArc] using h
  have hE0 : ∀ k, ‖C k 0 - unitSquareQ k‖ ≤ (1 / 1000000 : ℝ) := by
    intro k
    have hsub : C k 0 - unitSquareQ k = δC k 0 := by
      have h0 := hshear0 k
      apply Prod.ext
      · change (pythShearArc k 0).1 + (δC k 0).1 - (unitSquareQ k).1 = (δC k 0).1
        rw [h0]; ring
      · change (pythShearArc k 0).2 + (δC k 0).2 - (unitSquareQ k).2 = (δC k 0).2
        rw [h0]; ring
    rw [hsub]; exact hδ0 k
  -- Combine `pythShearArcDeriv_sub_le` (`≤ 1/5000`) and `hδtan` (`≤ 1/5000`) into `‖C' - u‖₂ ≤ 1/2500`
  have htan : ∀ k, ∀ s ∈ Set.Icc (-(1 / 50000 : ℝ)) (1 / 50000),
      ((C' k s).1 - (u k).1) ^ 2 + ((C' k s).2 - (u k).2) ^ 2 ≤ (1 / 2500 : ℝ) ^ 2 := by
    intro k s hs
    have h1 := pythShearArcDeriv_sub_le k s hs
    have h2 := hδtan k s hs
    have hsplit1 : (C' k s).1 - (u k).1 = ((pythShearArcDeriv k s).1 - (u k).1) + (δC' k s).1 := by
      dsimp only [C']; ring
    have hsplit2 : (C' k s).2 - (u k).2 = ((pythShearArcDeriv k s).2 - (u k).2) + (δC' k s).2 := by
      dsimp only [C']; ring
    rw [hsplit1, hsplit2]
    nlinarith [sq_nonneg (((pythShearArcDeriv k s).1 - (u k).1) - (δC' k s).1),
      sq_nonneg (((pythShearArcDeriv k s).2 - (u k).2) - (δC' k s).2)]
  have hderiv : ∀ k, ∀ s ∈ Set.Icc (-(1 / 50000 : ℝ)) (1 / 50000),
      HasDerivAt (fun x => (C k x).1) (C' k s).1 s ∧
      HasDerivAt (fun x => (C k x).2) (C' k s).2 s := fun k s hs =>
    ⟨(hasDerivAt_pythShearArc k s).1.add (hδderiv k s hs).1,
     (hasDerivAt_pythShearArc k s).2.add (hδderiv k s hs).2⟩
  have hELip : ∀ k, ∀ s ∈ Set.Icc (-(1 / 50000 : ℝ)) (1 / 50000),
      ∀ t ∈ Set.Icc (-(1 / 50000 : ℝ)) (1 / 50000),
      ‖(C k s - unitSquareQ k - s • u k) - (C k t - unitSquareQ k - t • u k)‖ ≤
        (1 / 100 : ℝ) * |s - t| := by
    intro k s hs t ht
    rw [norm_pt2_eq]
    have hfst : |((C k s - unitSquareQ k - s • u k) - (C k t - unitSquareQ k - t • u k)).1| ≤
        (1 / 2500 : ℝ) * |s - t| := by
      refine lip_of_hasDerivAt_Icc
        (f := fun r => (C k r).1 - (unitSquareQ k).1 - r * (u k).1)
        (f' := fun r => (C' k r).1 - (u k).1) (by norm_num) ?_ ?_ hs ht
      · intro x hx
        have h1 : HasDerivAt (fun r : ℝ => ((C k r).1 - (unitSquareQ k).1) - r * (u k).1)
            ((C' k x).1 - 1 * (u k).1) x :=
          ((hderiv k x hx).1.sub_const (unitSquareQ k).1).sub
            ((hasDerivAt_id x).mul_const (u k).1)
        exact h1.congr_deriv (by ring)
      · intro x hx
        have hx' := htan k x hx
        have : |(C' k x).1 - (u k).1| ^ 2 ≤ (1 / 2500 : ℝ) ^ 2 := by
          rw [sq_abs]; nlinarith [sq_nonneg ((C' k x).2 - (u k).2)]
        nlinarith [abs_nonneg ((C' k x).1 - (u k).1)]
    have hsnd : |((C k s - unitSquareQ k - s • u k) - (C k t - unitSquareQ k - t • u k)).2| ≤
        (1 / 2500 : ℝ) * |s - t| := by
      refine lip_of_hasDerivAt_Icc
        (f := fun r => (C k r).2 - (unitSquareQ k).2 - r * (u k).2)
        (f' := fun r => (C' k r).2 - (u k).2) (by norm_num) ?_ ?_ hs ht
      · intro x hx
        have h1 : HasDerivAt (fun r : ℝ => ((C k r).2 - (unitSquareQ k).2) - r * (u k).2)
            ((C' k x).2 - 1 * (u k).2) x :=
          ((hderiv k x hx).2.sub_const (unitSquareQ k).2).sub
            ((hasDerivAt_id x).mul_const (u k).2)
        exact h1.congr_deriv (by ring)
      · intro x hx
        have hx' := htan k x hx
        have : |(C' k x).2 - (u k).2| ^ 2 ≤ (1 / 2500 : ℝ) ^ 2 := by
          rw [sq_abs]; nlinarith [sq_nonneg ((C' k x).1 - (u k).1)]
        nlinarith [abs_nonneg ((C' k x).2 - (u k).2)]
    have hstep : (1 / 2500 : ℝ) * |s - t| ≤ (1 / 100 : ℝ) * |s - t| := by
      nlinarith [abs_nonneg (s - t)]
    exact max_le (hfst.trans hstep) (hsnd.trans hstep)
  have hnom : ∀ k : Fin 4,
      (σ k * (-(u k).2) / (5 / 3 : ℝ), σ k * (u k).1 / (5 / 3 : ℝ)) =
        (((bm5b_n0Q k).1 : ℝ), ((bm5b_n0Q k).2 : ℝ)) := by
    intro k; fin_cases k <;> apply Prod.ext <;>
      simp [σ, u, quarticShearTangents, bm5b_n0Q] <;> norm_num
  have hgeom : ∀ k, ∀ s ∈ Set.Icc (-(1 / 50000 : ℝ)) (1 / 50000),
      (n_geom k s).1 ^ 2 + (n_geom k s).2 ^ 2 = 1 ∧
      (C' k s).1 * (n_geom k s).1 + (C' k s).2 * (n_geom k s).2 = 0 ∧
      ((n_geom k s).1 - (bm5b_n0Q k).1) ^ 2 + ((n_geom k s).2 - (bm5b_n0Q k).2) ^ 2 ≤
        (1 / 2000 : ℝ) ^ 2 := by
    intro k s hs
    have hσ_sq : (σ k) ^ 2 = 1 := by fin_cases k <;> simp [σ]
    have hnb := unitNormal_sub_le_of_tangent_sub (u k) (C' k s) hσ_sq
      (by norm_num : (0 : ℝ) ≤ 1 / 2500)
      (by rw [hu_norm k]; norm_num) (htan k s hs)
      (by rw [hu_norm k]; norm_num)
    refine ⟨hnb.1, hnb.2.1, ?_⟩
    have h3 := hnb.2.2
    rw [hu_norm k, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 5 / 3)] at h3
    have h1 := congrArg Prod.fst (hnom k)
    have h2 := congrArg Prod.snd (hnom k)
    dsimp only at h1 h2 h3
    rw [h1, h2] at h3
    have hnum : (2 * (1 / 2500 : ℝ) / (5 / 3)) ^ 2 ≤ (1 / 2000 : ℝ) ^ 2 := by norm_num
    exact h3.trans hnum
  have hu_eq : (fun k => (((bm5b_uQ k).1 : ℝ), ((bm5b_uQ k).2 : ℝ))) = u := by
    ext k <;> fin_cases k <;> simp [bm5b_uQ, u, quarticShearTangents] <;> norm_num
  have hLB : chuckMatrix u * matQToR bm5b_BLQ = 1 := by
    have hq : chuckMatrixQ bm5b_uQ * bm5b_BLQ = 1 := by decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [chuckMatrixQ_cast, hu_eq] at hR; exact hR
  have hWB : augWrenchMat (fun j => wrench2D (unitSquareQ j)
      ((bm5b_n0Q j).1, (bm5b_n0Q j).2)) * matQToR bm5b_BWQ = 1 := by
    have hq : augWrenchMatQ (fun j => wrench2DQ (unitSquareQQ j) (bm5b_n0Q j)) * bm5b_BWQ = 1 := by
      decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [augWrenchMatQ_cast] at hR
    have hweq : (fun j i => (wrench2DQ (unitSquareQQ j) (bm5b_n0Q j) i : ℝ)) =
        (fun j => wrench2D (unitSquareQ j) ((bm5b_n0Q j).1, (bm5b_n0Q j).2)) := by
      ext j i
      have hQeq : (((unitSquareQQ j).1 : ℝ), ((unitSquareQQ j).2 : ℝ)) = unitSquareQ j := by
        fin_cases j <;> simp [unitSquareQQ, unitSquareQ]
      rw [← hQeq]
      exact congrFun (wrench2DQ_cast (unitSquareQQ j) (bm5b_n0Q j)) i
    rwa [hweq] at hR
  have hBL_norm : ∀ j, ∑ k, |matQToR bm5b_BLQ j k| ≤ (147 / 64 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm5b_BLQ j k| ≤ 147 / 64 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hBW_norm : ∀ j, ∑ k, |matQToR bm5b_BWQ j k| ≤ (269 / 144 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm5b_BWQ j k| ≤ 269 / 144 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam₀ : ∀ j, (1 / 16 : ℝ) ≤ matQToR bm5b_BWQ j (Fin.last 3) := by
    have hq : ∀ j : Fin 4, (1 / 16 : ℚ) ≤ bm5b_BWQ j (Fin.last 3) := by decide +kernel
    intro j; simpa [matQToR] using (Rat.cast_le (K := ℝ)).2 (hq j)
  have hQ_rad : ∀ j, (unitSquareQ j).1 ^ 2 + (unitSquareQ j).2 ^ 2 ≤ (1 : ℝ) ^ 2 := by
    intro j; fin_cases j <;> simp [unitSquareQ]
  have hu_bound : ∀ j, ‖u j‖ ≤ (4 / 3 : ℝ) := by
    intro j; fin_cases j <;> simp [u, quarticShearTangents] <;> norm_num
  have hres := certified_kinematic_and_formClosure_grasp
    unitSquareQ u (fun j => ((bm5b_n0Q j).1, (bm5b_n0Q j).2))
    unitSquareQ_isSquare (matQToR bm5b_BLQ) (matQToR bm5b_BWQ) hLB hWB
    (R := 1) (M_u := 4 / 3) (C_L := 147 / 64) (h := 1 / 50000) (η := 1 / 1000000)
    (lam := 1 / 100) (C₀ := 269 / 144) (lam_min := 1 / 16)
    (δ_p := 1 / 2000) (δ_n := 1 / 2000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hQ_rad hu_bound hBL_norm hBW_norm hlam₀
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    C n_geom hE0 hELip (fun k x hx => le_of_eq (hgeom k x hx).1) (fun k x hx => (hgeom k x hx).2.2)
  have hq : ((1 : ℝ) / 16) / (4 * (269 / 144)) = 9 / 1076 := by norm_num
  rw [hq] at hres
  obtain ⟨s, hs_norm, hsq, huniq, hq1, hq2, hfc⟩ := hres
  have hs_mem : ∀ k, s k ∈ Set.Icc (-(1 / 50000 : ℝ)) (1 / 50000) := fun k =>
    abs_le.1 (((norm_vec_le_iff (by norm_num : (0 : ℝ) ≤ 8 * (147 / 64) * (1 / 1000000))).1
      hs_norm k).trans (by norm_num))
  have hdrift_k : ∀ k : Fin 4, ‖C k (s k) - unitSquareQ k‖ ≤ (1 / 1000 : ℝ) := by
    intro k
    have hd := picket_contact_drift_le (h := 1 / 50000) (hu_bound k)
      (by norm_num : (0 : ℝ) ≤ 1 / 100)
      (by norm_num : (0 : ℝ) ≤ 8 * (147 / 64) * (1 / 1000000)) (by norm_num)
      ((norm_vec_le_iff (by norm_num : (0 : ℝ) ≤ 8 * (147 / 64) * (1 / 1000000))).1 hs_norm k)
      (hE0 k) (hELip k)
    linarith
  have hnondeg : (1 : ℝ) ≤
      ((C 1 (s 1)).1 - (C 0 (s 0)).1) ^ 2 + ((C 1 (s 1)).2 - (C 0 (s 0)).2) ^ 2 := by
    have hd0x := (abs_le.1 ((abs_fst_le_norm_pt2 _).trans (hdrift_k 0)))
    have hd0y := (abs_le.1 ((abs_snd_le_norm_pt2 _).trans (hdrift_k 0)))
    have hd1x := (abs_le.1 ((abs_fst_le_norm_pt2 _).trans (hdrift_k 1)))
    have hd1y := (abs_le.1 ((abs_snd_le_norm_pt2 _).trans (hdrift_k 1)))
    simp only [Prod.fst_sub, Prod.snd_sub, unitSquareQ, Matrix.cons_val_zero,
      Matrix.cons_val_one] at hd0x hd0y hd1x hd1y
    nlinarith
  exact ⟨s, hs_norm, hsq, hnondeg, huniq,
    fun k => (hgeom k (s k) (hs_mem k)).1,
    fun k => (hgeom k (s k) (hs_mem k)).2.1,
    hq1, hq2, hfc⟩

end GraspCert
