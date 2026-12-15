import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.Normed.Operator.Basic
import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Tactic

/-!
# GraspBasic: Exact 2D & 3D Wrench Geometry, Form-Closure, Ferrari–Canny `Q₁`, and Symmetry Obstruction

This module formalizes the geometric foundation of rigid-body grasping in arbitrary wrench dimension
`d` (specializing to `d = 3` for planar `se(2)` grasping with 4 frictionless contacts and `d = 6`
for spatial `se(3)` grasping with 7 frictionless contacts):

1. **Planar and spatial wrenches** (`wrench2D`, `wrench3D`) and the `(d+1) × (d+1)` augmented
   wrench matrix `augWrenchMat`.
2. **Exact operator norm equivalence** between row-sum `ℓ∞` matrix bounds and Mathlib's
   `ContinuousLinearMap` operator norm on `Fin N → ℝ`.
3. **Theorem 1.1 (`formClosure_and_Q1_of_augInv`)**: Any invertible augmented wrench matrix
   `augWrenchMat w * B = 1` with row-sum bound `C > 0` and positive barycentric margin
   `λ_min ≤ B j (Fin.last d)` certifies both strict `Q₁` quality (`HasQualityQ1 w (λ_min / C)` and
   Euclidean `HasQualityQ1_L2 w (λ_min / C)`) and strict first-order form-closure (`HasFormClosure w`).
4. **Theorem 1.2 (Symmetry Obstruction)**: Any frictionless grasp on a 2D circle (or concurrent
   contact lines) or 3D sphere has identically vanishing augmented determinant (`det = 0`) and
   fails form-closure for *any* number `m` of fingers (`not_hasFormClosure_circle`,
   `not_hasFormClosure_sphere`).
-/

namespace GraspCert

/-- `d`-dimensional real vector space equipped with the sup (`ℓ∞`) norm from Mathlib's Pi instance. -/
abbrev Vec (d : ℕ) := Fin d → ℝ

/-- Planar point / normal vector in `ℝ²`. -/
abbrev Pt2 := ℝ × ℝ

/-- Spatial point / normal vector in `ℝ³`. -/
abbrev Pt3 := Fin 3 → ℝ

/-- Planar (`2D`) contact wrench `w(p, n) = (n_x, n_y, p_x n_y - p_y n_x) ∈ ℝ³`. -/
def wrench2D (p n : Pt2) : Vec 3 :=
  ![n.1, n.2, p.1 * n.2 - p.2 * n.1]

/-- Spatial (`3D`) contact wrench `w(p, n) = (n, p × n) ∈ ℝ⁶`. -/
def wrench3D (p n : Pt3) : Vec 6 :=
  ![n 0, n 1, n 2,
    p 1 * n 2 - p 2 * n 1,
    p 2 * n 0 - p 0 * n 2,
    p 0 * n 1 - p 1 * n 0]

/-- Augmented `(d + 1) × (d + 1)` wrench matrix whose columns are `(w j, 1)ᵀ`. -/
def augWrenchMat {d : ℕ} (w : Fin (d + 1) → Vec d) :
    Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ :=
  fun i j => Fin.lastCases (1 : ℝ) (fun i' => w j i') i

@[simp]
lemma augWrenchMat_castSucc {d : ℕ} (w : Fin (d + 1) → Vec d) (i : Fin d) (j : Fin (d + 1)) :
    augWrenchMat w i.castSucc j = w j i := by
  simp [augWrenchMat]

@[simp]
lemma augWrenchMat_last {d : ℕ} (w : Fin (d + 1) → Vec d) (j : Fin (d + 1)) :
    augWrenchMat w (Fin.last d) j = 1 := by
  simp [augWrenchMat]

/-! ### Convex Hull, Positive Span, Form-Closure, and Ferrari–Canny `Q₁` Quality -/

/-- `f ∈ conv{w_0, ..., w_{m-1}}`. -/
def InConvHull {d m : ℕ} (w : Fin m → Vec d) (f : Vec d) : Prop :=
  ∃ μ : Fin m → ℝ, (∀ j, 0 ≤ μ j) ∧ (∑ j, μ j = 1) ∧ (∀ i, ∑ j, μ j * w j i = f i)

/-- `f ∈ pos{w_0, ..., w_{m-1}}` (non-negative conic combination of wrenches). -/
def InPosCone {d m : ℕ} (w : Fin m → Vec d) (f : Vec d) : Prop :=
  ∃ α : Fin m → ℝ, (∀ j, 0 ≤ α j) ∧ (∀ i, ∑ j, α j * w j i = f i)

/-- First-order form-closure: the wrenches positively span all of `ℝ^d`. -/
def HasFormClosure {d m : ℕ} (w : Fin m → Vec d) : Prop :=
  ∀ f : Vec d, InPosCone w f

/-- Certified `ℓ∞` Ferrari–Canny `Q₁` quality radius: the cube `[-r, r]^d` lies in `conv(w)`. -/
def HasQualityQ1 {d m : ℕ} (w : Fin m → Vec d) (r : ℝ) : Prop :=
  0 < r ∧ ∀ f : Vec d, (∀ i, |f i| ≤ r) → InConvHull w f

/-- Certified Euclidean (`ℓ²`) Ferrari–Canny `Q₁` quality radius: the `ℓ²`-ball of radius `r`
lies in `conv(w)`. -/
def HasQualityQ1_L2 {d m : ℕ} (w : Fin m → Vec d) (r : ℝ) : Prop :=
  0 < r ∧ ∀ f : Vec d, (∑ i, (f i) ^ 2) ≤ r ^ 2 → InConvHull w f

/-- Since the Euclidean ball of radius `r` is contained in the `ℓ∞`-box `[-r, r]^d`,
`HasQualityQ1 w r` directly implies `HasQualityQ1_L2 w r` with zero dimensional loss. -/
theorem hasQualityQ1_L2_of_hasQualityQ1 {d m : ℕ} {w : Fin m → Vec d} {r : ℝ}
    (hq : HasQualityQ1 w r) : HasQualityQ1_L2 w r := by
  refine ⟨hq.1, fun f hf => hq.2 f (fun i => ?_)⟩
  have hsq : (f i) ^ 2 ≤ r ^ 2 := by
    have hle : (f i) ^ 2 ≤ ∑ k : Fin d, (f k) ^ 2 :=
      Finset.single_le_sum (fun k _ => sq_nonneg (f k)) (Finset.mem_univ i)
    exact hle.trans hf
  have habs_sq : |f i| ^ 2 ≤ r ^ 2 := by simpa [sq_abs] using hsq
  nlinarith [abs_nonneg (f i), hq.1]

/-- Any grasp with strictly positive `Q₁` quality satisfies first-order form-closure. -/
theorem hasFormClosure_of_hasQualityQ1 {d m : ℕ} {w : Fin m → Vec d} {r : ℝ}
    (hq : HasQualityQ1 w r) : HasFormClosure w := by
  intro f
  set M : ℝ := 1 + ∑ i : Fin d, |f i|
  have hM_pos : 0 < M := by
    have hsum : 0 ≤ ∑ i : Fin d, |f i| := Finset.sum_nonneg (fun i _ => abs_nonneg _)
    linarith
  have hM_ge : ∀ i : Fin d, |f i| ≤ M := by
    intro i
    have hle : |f i| ≤ ∑ k : Fin d, |f k| :=
      Finset.single_le_sum (fun k _ => abs_nonneg (f k)) (Finset.mem_univ i)
    linarith
  let f' : Vec d := fun i => (r / M) * f i
  have hf'_bound : ∀ i, |f' i| ≤ r := by
    intro i
    have hrM_nonneg : 0 ≤ r / M := div_nonneg (le_of_lt hq.1) (le_of_lt hM_pos)
    calc |f' i| = |r / M| * |f i| := abs_mul _ _
      _ = (r / M) * |f i| := by rw [abs_of_nonneg hrM_nonneg]
      _ ≤ (r / M) * M := mul_le_mul_of_nonneg_left (hM_ge i) hrM_nonneg
      _ = r := div_mul_cancel₀ r (ne_of_gt hM_pos)
  obtain ⟨μ, hμ_nonneg, _, hμ_eq⟩ := hq.2 f' hf'_bound
  refine ⟨fun j => (M / r) * μ j, ?_, ?_⟩
  · intro j
    exact mul_nonneg (div_nonneg (le_of_lt hM_pos) (le_of_lt hq.1)) (hμ_nonneg j)
  · intro i
    calc ∑ j, (M / r) * μ j * w j i
        = (M / r) * ∑ j, μ j * w j i := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          ring
      _ = (M / r) * ((r / M) * f i) := by rw [hμ_eq i]
      _ = f i := by
          have hr0 : r ≠ 0 := ne_of_gt hq.1
          have hM0 : M ≠ 0 := ne_of_gt hM_pos
          field_simp

/-! ### Exact `ℓ∞` Matrix Operator Norm on `Vec N` -/

/-- Coordinatewise characterization of the `ℓ∞` norm on `Vec N`. -/
lemma norm_vec_le_iff {N : ℕ} {x : Vec N} {r : ℝ} (hr : 0 ≤ r) :
    ‖x‖ ≤ r ↔ ∀ i : Fin N, |x i| ≤ r := by
  rw [pi_norm_le_iff_of_nonneg hr]
  simp [Real.norm_eq_abs]

/-- Row-sum upper bound on `‖A.mulVec x‖`. -/
lemma norm_mulVec_le_of_rowSum {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) {C : ℝ} (hC : 0 ≤ C)
    (hrow : ∀ i, ∑ j, |A i j| ≤ C) (x : Vec N) :
    ‖A.mulVec x‖ ≤ C * ‖x‖ := by
  rw [norm_vec_le_iff (mul_nonneg hC (norm_nonneg x))]
  intro i
  calc |(A.mulVec x) i|
      = |∑ j, A i j * x j| := by simp [Matrix.mulVec, dotProduct]
    _ ≤ ∑ j, |A i j * x j| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j, |A i j| * |x j| := by
        refine Finset.sum_congr rfl (fun j _ => abs_mul _ _)
    _ ≤ ∑ j, |A i j| * ‖x‖ := by
        refine Finset.sum_le_sum (fun j _ => ?_)
        have hxj : |x j| ≤ ‖x‖ := by
          simpa [Real.norm_eq_abs] using norm_le_pi_norm x j
        exact mul_le_mul_of_nonneg_left hxj (abs_nonneg _)
    _ = (∑ j, |A i j|) * ‖x‖ := by rw [Finset.sum_mul]
    _ ≤ C * ‖x‖ := mul_le_mul_of_nonneg_right (hrow i) (norm_nonneg x)

/-- Convert a real `N × N` matrix into a continuous linear map on `Vec N = Fin N → ℝ`. -/
noncomputable def matToCLM {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) : Vec N →L[ℝ] Vec N :=
  (Matrix.toLin' A).mkContinuous (∑ i : Fin N, ∑ j : Fin N, |A i j|) (fun x =>
    norm_mulVec_le_of_rowSum A
      (Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => abs_nonneg _)))
      (fun i => Finset.single_le_sum (f := fun k => ∑ j : Fin N, |A k j|)
        (fun _k _ => Finset.sum_nonneg (fun _ _ => abs_nonneg _)) (Finset.mem_univ i)) x)

@[simp]
lemma matToCLM_apply {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) (x : Vec N) :
    matToCLM A x = A.mulVec x := rfl

lemma matToCLM_sub {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℝ) :
    matToCLM (A - B) = matToCLM A - matToCLM B := by
  ext x i
  simp [matToCLM_apply, Matrix.sub_mulVec]

lemma matToCLM_comp {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℝ) :
    (matToCLM A).comp (matToCLM B) = matToCLM (A * B) := by
  ext x i
  simp [matToCLM_apply, Matrix.mulVec_mulVec]

/-- Upper bound on the operator norm `‖matToCLM A‖` from row `ℓ¹`-sums. -/
lemma opNorm_matToCLM_le {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) {C : ℝ} (hC : 0 ≤ C)
    (hrow : ∀ i, ∑ j, |A i j| ≤ C) :
    ‖matToCLM A‖ ≤ C := by
  refine ContinuousLinearMap.opNorm_le_bound _ hC (fun x => ?_)
  simpa [matToCLM_apply] using norm_mulVec_le_of_rowSum A hC hrow x

/-- Exact sharpness: every row `ℓ¹`-sum of `A` is bounded above by `‖matToCLM A‖`. -/
lemma rowSum_le_opNorm_matToCLM {N : ℕ} (A : Matrix (Fin N) (Fin N) ℝ) (i : Fin N) :
    ∑ j, |A i j| ≤ ‖matToCLM A‖ := by
  let x : Vec N := fun j => if 0 ≤ A i j then 1 else -1
  have hx_norm : ‖x‖ ≤ 1 := by
    rw [norm_vec_le_iff (by norm_num : (0 : ℝ) ≤ 1)]
    intro j
    by_cases h : 0 ≤ A i j
    · simp [x, h]
    · simp [x, h]
  have hval : (A.mulVec x) i = ∑ j, |A i j| := by
    simp only [Matrix.mulVec, dotProduct]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    by_cases h : 0 ≤ A i j
    · simp [x, h, abs_of_nonneg h]
    · have hlt : A i j < 0 := lt_of_not_ge h
      simp [x, h, abs_of_neg hlt]
  have hsum_nonneg : 0 ≤ ∑ j, |A i j| := Finset.sum_nonneg (fun j _ => abs_nonneg _)
  calc ∑ j, |A i j|
      = |(A.mulVec x) i| := by rw [hval, abs_of_nonneg hsum_nonneg]
    _ ≤ ‖A.mulVec x‖ := by simpa [Real.norm_eq_abs] using norm_le_pi_norm (A.mulVec x) i
    _ = ‖matToCLM A x‖ := rfl
    _ ≤ ‖matToCLM A‖ * ‖x‖ := ContinuousLinearMap.le_opNorm _ _
    _ ≤ ‖matToCLM A‖ * 1 := mul_le_mul_of_nonneg_left hx_norm (norm_nonneg _)
    _ = ‖matToCLM A‖ := mul_one _

/-- Build a `ContinuousLinearEquiv` from two mutually inverse matrices `A * B = 1` and `B * A = 1`. -/
noncomputable def matToCLE {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℝ)
    (hAB : A * B = 1) (hBA : B * A = 1) : Vec N ≃L[ℝ] Vec N where
  toLinearEquiv :=
    { toFun := A.mulVec
      invFun := B.mulVec
      map_add' := fun x y => Matrix.mulVec_add A x y
      map_smul' := fun c x => Matrix.mulVec_smul A c x
      left_inv := fun x => by
        change B.mulVec (A.mulVec x) = x
        rw [Matrix.mulVec_mulVec, hBA, Matrix.one_mulVec]
      right_inv := fun x => by
        change A.mulVec (B.mulVec x) = x
        rw [Matrix.mulVec_mulVec, hAB, Matrix.one_mulVec] }
  continuous_toFun := (matToCLM A).continuous
  continuous_invFun := (matToCLM B).continuous

lemma matToCLE_toCLM {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℝ)
    (hAB : A * B = 1) (hBA : B * A = 1) :
    ((matToCLE A B hAB hBA : Vec N ≃L[ℝ] Vec N) : Vec N →L[ℝ] Vec N) = matToCLM A := by
  ext x i
  rfl

lemma matToCLE_symm_toCLM {N : ℕ} (A B : Matrix (Fin N) (Fin N) ℝ)
    (hAB : A * B = 1) (hBA : B * A = 1) :
    (((matToCLE A B hAB hBA).symm : Vec N ≃L[ℝ] Vec N) : Vec N →L[ℝ] Vec N) = matToCLM B := by
  ext x i
  rfl

/-! ### Theorem 1.1: Exact Form-Closure & Ferrari–Canny `Q₁` Certificate -/

/-- **Theorem 1.1 (Exact Form-Closure & Ferrari–Canny `Q₁` Certificate)**:
Suppose `augWrenchMat w * B = 1` with row-sum bound `∀ j, ∑ k, |B j k| ≤ C` (`C > 0`) and
strictly positive barycentric coordinates `∀ j, lam_min ≤ B j (Fin.last d)` (`lam_min > 0`).
Then:
1. `HasQualityQ1 w (lam_min / C)` (the wrench-space `ℓ∞`-box of radius `lam_min / C` lies inside
   `conv(w)`),
2. `HasQualityQ1_L2 w (lam_min / C)` (the wrench-space Euclidean ball of radius `lam_min / C` lies
   inside `conv(w)`), and
3. `HasFormClosure w` (strict first-order form-closure in `ℝ^d`). -/
theorem formClosure_and_Q1_of_augInv {d : ℕ}
    (w : Fin (d + 1) → Vec d)
    (B : Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ)
    (hWB : augWrenchMat w * B = 1)
    {C lam_min : ℝ} (hC : 0 < C) (hlam_pos : 0 < lam_min)
    (hB_norm : ∀ j, ∑ k, |B j k| ≤ C)
    (hlam : ∀ j, lam_min ≤ B j (Fin.last d)) :
    HasQualityQ1 w (lam_min / C) ∧
      HasQualityQ1_L2 w (lam_min / C) ∧
      HasFormClosure w := by
  have hQ1 : HasQualityQ1 w (lam_min / C) := by
    refine ⟨div_pos hlam_pos hC, fun f hf => ?_⟩
    let rhs : Vec (d + 1) := Fin.snoc f 1
    let μ : Vec (d + 1) := B.mulVec rhs
    have hmul : (augWrenchMat w).mulVec μ = rhs := by
      simp only [μ]
      rw [Matrix.mulVec_mulVec, hWB, Matrix.one_mulVec]
    refine ⟨μ, ?_, ?_, ?_⟩
    · intro j
      have hdecomp : μ j = (∑ k : Fin d, B j k.castSucc * f k) + B j (Fin.last d) := by
        simp only [μ, Matrix.mulVec, dotProduct, Fin.sum_univ_castSucc, rhs,
          Fin.snoc_castSucc, Fin.snoc_last, mul_one]
      have hpert : |∑ k : Fin d, B j k.castSucc * f k| ≤ lam_min := by
        have hpart_le : ∑ k : Fin d, |B j k.castSucc| ≤ C := by
          have hsplit : ∑ k : Fin (d + 1), |B j k| =
              (∑ k : Fin d, |B j k.castSucc|) + |B j (Fin.last d)| :=
            Fin.sum_univ_castSucc _
          have hlast_nonneg : 0 ≤ |B j (Fin.last d)| := abs_nonneg _
          linarith [hB_norm j]
        calc |∑ k : Fin d, B j k.castSucc * f k|
            ≤ ∑ k : Fin d, |B j k.castSucc * f k| := Finset.abs_sum_le_sum_abs _ _
          _ = ∑ k : Fin d, |B j k.castSucc| * |f k| := by
              refine Finset.sum_congr rfl (fun k _ => abs_mul _ _)
          _ ≤ ∑ k : Fin d, |B j k.castSucc| * (lam_min / C) := by
              refine Finset.sum_le_sum (fun k _ =>
                mul_le_mul_of_nonneg_left (hf k) (abs_nonneg _))
          _ = (∑ k : Fin d, |B j k.castSucc|) * (lam_min / C) := by rw [Finset.sum_mul]
          _ ≤ C * (lam_min / C) :=
              mul_le_mul_of_nonneg_right hpart_le (div_nonneg (le_of_lt hlam_pos) (le_of_lt hC))
          _ = lam_min := mul_div_cancel₀ lam_min (ne_of_gt hC)
      have hneg : -lam_min ≤ ∑ k : Fin d, B j k.castSucc * f k := (abs_le.1 hpert).1
      linarith [hlam j]
    · have hlast := congrFun hmul (Fin.last d)
      simpa [Matrix.mulVec, dotProduct, rhs, Fin.snoc_last] using hlast
    · intro i
      have hrow := congrFun hmul i.castSucc
      simp only [Matrix.mulVec, dotProduct, augWrenchMat_castSucc, rhs, Fin.snoc_castSucc] at hrow
      calc ∑ j, μ j * w j i = ∑ j, w j i * μ j :=
            Finset.sum_congr rfl (fun j _ => mul_comm _ _)
        _ = f i := hrow
  exact ⟨hQ1, hasQualityQ1_L2_of_hasQualityQ1 hQ1, hasFormClosure_of_hasQualityQ1 hQ1⟩

/-- Variant of Theorem 1.1 expressed directly via a `ContinuousLinearEquiv` inverse `W_equiv` of
`matToCLM (augWrenchMat w)` with operator norm bound `‖W_equiv.symm‖ ≤ C`. -/
theorem formClosure_and_Q1_of_CLE {d : ℕ}
    (w : Fin (d + 1) → Vec d)
    (W_equiv : Vec (d + 1) ≃L[ℝ] Vec (d + 1))
    (hW : (W_equiv : Vec (d + 1) →L[ℝ] Vec (d + 1)) = matToCLM (augWrenchMat w))
    {C lam_min : ℝ} (hC : 0 < C) (hlam_pos : 0 < lam_min)
    (hC_bound : ‖(W_equiv.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ ≤ C)
    (hlam : ∀ j, lam_min ≤ W_equiv.symm (Fin.snoc (0 : Vec d) 1) j) :
    HasQualityQ1 w (lam_min / C) ∧
      HasQualityQ1_L2 w (lam_min / C) ∧
      HasFormClosure w := by
  have hQ1 : HasQualityQ1 w (lam_min / C) := by
    refine ⟨div_pos hlam_pos hC, fun f hf => ?_⟩
    let eLast : Vec (d + 1) := Fin.snoc (0 : Vec d) 1
    let f0 : Vec (d + 1) := Fin.snoc f 0
    have hsplit : Fin.snoc f (1 : ℝ) = eLast + f0 := by
      ext k
      refine Fin.lastCases ?_ ?_ k
      · simp [eLast, f0]
      · intro i; simp [eLast, f0]
    let μ : Vec (d + 1) := W_equiv.symm (Fin.snoc f 1)
    have hmul : (augWrenchMat w).mulVec μ = Fin.snoc f 1 := by
      have h1 : W_equiv μ = Fin.snoc f 1 := W_equiv.apply_symm_apply _
      have h2 : W_equiv μ = (augWrenchMat w).mulVec μ := by
        change (W_equiv : Vec (d + 1) →L[ℝ] Vec (d + 1)) μ = matToCLM (augWrenchMat w) μ
        rw [hW]
      rw [← h2, h1]
    have hf0_norm : ‖f0‖ ≤ lam_min / C := by
      rw [norm_vec_le_iff (div_nonneg (le_of_lt hlam_pos) (le_of_lt hC))]
      intro k
      refine Fin.lastCases ?_ ?_ k
      · simp [f0, div_nonneg (le_of_lt hlam_pos) (le_of_lt hC)]
      · intro i
        simpa [f0] using hf i
    have hpert : ‖W_equiv.symm f0‖ ≤ lam_min := by
      calc ‖W_equiv.symm f0‖
          ≤ ‖(W_equiv.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ * ‖f0‖ :=
            ContinuousLinearMap.le_opNorm _ _
        _ ≤ C * (lam_min / C) :=
            mul_le_mul hC_bound hf0_norm (norm_nonneg _) (le_of_lt hC)
        _ = lam_min := mul_div_cancel₀ lam_min (ne_of_gt hC)
    refine ⟨μ, ?_, ?_, ?_⟩
    · intro j
      have hμj : μ j = W_equiv.symm eLast j + W_equiv.symm f0 j := by
        simp [μ, hsplit, map_add]
      have habs : |W_equiv.symm f0 j| ≤ lam_min := by
        have hle : |W_equiv.symm f0 j| ≤ ‖W_equiv.symm f0‖ := by
          simpa [Real.norm_eq_abs] using norm_le_pi_norm (W_equiv.symm f0) j
        exact hle.trans hpert
      linarith [hlam j, (abs_le.1 habs).1]
    · have hlast := congrFun hmul (Fin.last d)
      simpa [Matrix.mulVec, dotProduct, Fin.snoc_last] using hlast
    · intro i
      have hrow := congrFun hmul i.castSucc
      simp only [Matrix.mulVec, dotProduct, augWrenchMat_castSucc, Fin.snoc_castSucc] at hrow
      calc ∑ j, μ j * w j i = ∑ j, w j i * μ j :=
            Finset.sum_congr rfl (fun j _ => mul_comm _ _)
        _ = f i := hrow
  exact ⟨hQ1, hasQualityQ1_L2_of_hasQualityQ1 hQ1, hasFormClosure_of_hasQualityQ1 hQ1⟩

/-! ### Theorem 1.2: Symmetry Obstruction (2D Circle & 3D Sphere) -/

/-- Left-kernel determinant vanishing helper: if `u ≠ 0` and `u ᵥ* A = 0`, then `A.det = 0`. -/
lemma det_eq_zero_of_vecMul_eq_zero {N : ℕ} {A : Matrix (Fin N) (Fin N) ℝ}
    {u : Fin N → ℝ} (hu : u ≠ 0) (hker : Matrix.vecMul u A = 0) :
    A.det = 0 := by
  by_contra hdet
  have hunit : IsUnit A.det := isUnit_iff_ne_zero.2 hdet
  have hzero : u = 0 := by
    calc u = Matrix.vecMul u (1 : Matrix (Fin N) (Fin N) ℝ) := by simp
      _ = Matrix.vecMul u (A * A⁻¹) := by rw [Matrix.mul_nonsing_inv A hunit]
      _ = Matrix.vecMul (Matrix.vecMul u A) A⁻¹ := by rw [Matrix.vecMul_vecMul]
      _ = Matrix.vecMul 0 A⁻¹ := by rw [hker]
      _ = 0 := by simp
  exact hu hzero

/-- **Theorem 1.2a (2D Circle Symmetry Obstruction — Determinant)**:
If every contact line passes through a common center `c ∈ ℝ²` (in particular, any 4 frictionless
contacts on a circle centered at `c`), then `det (augWrenchMat w) = 0` identically. -/
theorem det_augWrenchMat_circle_eq_zero
    (c : Pt2) (p n : Fin 4 → Pt2)
    (hradial : ∀ j : Fin 4, ∃ α : ℝ,
      (n j).1 = α * (c.1 - (p j).1) ∧ (n j).2 = α * (c.2 - (p j).2)) :
    (augWrenchMat (fun j => wrench2D (p j) (n j))).det = 0 := by
  let u : Fin 4 → ℝ := ![c.2, -c.1, 1, 0]
  have hu : u ≠ 0 := by
    intro h
    have h2 : u 2 = 0 := by simpa using congrFun h 2
    norm_num [u] at h2
  refine det_eq_zero_of_vecMul_eq_zero hu ?_
  ext j
  obtain ⟨α, hα1, hα2⟩ := hradial j
  simp only [Matrix.vecMul, dotProduct, Pi.zero_apply]
  rw [Fin.sum_univ_castSucc, Fin.sum_univ_three]
  simp only [augWrenchMat_last, augWrenchMat_castSucc, wrench2D, u]
  change (c.2 * (n j).1 + -c.1 * (n j).2 + 1 * ((p j).1 * (n j).2 - (p j).2 * (n j).1)) +
    0 * 1 = 0
  rw [hα1, hα2]
  ring

/-- **Theorem 1.2b (2D Circle Obstruction for Arbitrary Finger Count)**:
No number `m` of frictionless contacts whose normals pass through a common center `c ∈ ℝ²`
(e.g. any circular object) can ever achieve form-closure. -/
theorem not_hasFormClosure_circle {m : ℕ}
    (c : Pt2) (p n : Fin m → Pt2)
    (hradial : ∀ j : Fin m, ∃ α : ℝ,
      (n j).1 = α * (c.1 - (p j).1) ∧ (n j).2 = α * (c.2 - (p j).2)) :
    ¬ HasFormClosure (fun j => wrench2D (p j) (n j)) := by
  intro hfc
  obtain ⟨α, _, hα_eq⟩ := hfc ![0, 0, 1]
  have h0 := hα_eq 0
  have h1 := hα_eq 1
  have h2 := hα_eq 2
  have hcomb :
      c.2 * (∑ j, α j * wrench2D (p j) (n j) 0) -
      c.1 * (∑ j, α j * wrench2D (p j) (n j) 1) +
      (∑ j, α j * wrench2D (p j) (n j) 2) = 0 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_eq_zero (fun j _ => ?_)
    obtain ⟨t, ht1, ht2⟩ := hradial j
    simp only [wrench2D, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    rw [ht1, ht2]
    ring
  rw [h0, h1, h2] at hcomb
  norm_num at hcomb

/-- **Theorem 1.2c (3D Sphere Symmetry Obstruction — Determinant)**:
If every spatial contact line passes through a common center `c ∈ ℝ³` (in particular, any 7
frictionless contacts on a sphere centered at `c`), then `det (augWrenchMat w) = 0` identically. -/
theorem det_augWrenchMat_sphere_eq_zero
    (c : Pt3) (p n : Fin 7 → Pt3)
    (hradial : ∀ j : Fin 7, ∃ α : ℝ, ∀ k : Fin 3, n j k = α * (c k - p j k)) :
    (augWrenchMat (fun j => wrench3D (p j) (n j))).det = 0 := by
  let u : Fin 7 → ℝ := ![0, c 2, -c 1, 1, 0, 0, 0]
  have hu : u ≠ 0 := by
    intro h
    have h3 : u 3 = 0 := by simpa using congrFun h 3
    norm_num [u] at h3
  refine det_eq_zero_of_vecMul_eq_zero hu ?_
  ext j
  obtain ⟨α, hα⟩ := hradial j
  simp only [Matrix.vecMul, dotProduct, Pi.zero_apply]
  rw [Fin.sum_univ_castSucc, Fin.sum_univ_six]
  simp only [augWrenchMat_last, augWrenchMat_castSucc, wrench3D, u]
  change (0 * (n j 0) + c 2 * (n j 1) + -c 1 * (n j 2) +
    1 * (p j 1 * n j 2 - p j 2 * n j 1) +
    0 * (p j 2 * n j 0 - p j 0 * n j 2) +
    0 * (p j 0 * n j 1 - p j 1 * n j 0)) + 0 * 1 = 0
  rw [hα 1, hα 2]
  ring

/-- **Theorem 1.2d (3D Sphere Obstruction for Arbitrary Finger Count)**:
No number `m` of frictionless contacts on a 3D sphere centered at `c ∈ ℝ³` can achieve
spatial form-closure. -/
theorem not_hasFormClosure_sphere {m : ℕ}
    (c : Pt3) (p n : Fin m → Pt3)
    (hradial : ∀ j : Fin m, ∃ α : ℝ, ∀ k : Fin 3, n j k = α * (c k - p j k)) :
    ¬ HasFormClosure (fun j => wrench3D (p j) (n j)) := by
  intro hfc
  obtain ⟨α, _, hα_eq⟩ := hfc ![0, 0, 0, 1, 0, 0]
  have h1 := hα_eq 1
  have h2 := hα_eq 2
  have h3 := hα_eq 3
  have hcomb :
      c 2 * (∑ j, α j * wrench3D (p j) (n j) 1) -
      c 1 * (∑ j, α j * wrench3D (p j) (n j) 2) +
      (∑ j, α j * wrench3D (p j) (n j) 3) = 0 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_eq_zero (fun j _ => ?_)
    obtain ⟨t, ht⟩ := hradial j
    simp only [wrench3D, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    rw [ht 1, ht 2]
    ring
  rw [h1, h2, h3] at hcomb
  norm_num at hcomb

end GraspCert
