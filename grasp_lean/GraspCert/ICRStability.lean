import GraspCert.GraspBasic
import Mathlib.Topology.MetricSpace.Contracting

/-!
# ICRStability: General Neumann-Series Stability, 2D/3D ICR Radii, and Coulomb Force-Closure

This module lifts the Neumann-series inverse-perturbation framework to arbitrary `(d + 1) × (d + 1)`
wrench matrices and derives explicit, machine-certified Independent Contact Region (ICR) theorems:

1. **General Neumann-Series Stability (`neumann_inv_bound`)**: For any `N : ℕ`, if `L₀ : Vec N ≃L[ℝ] Vec N`
   has `‖L₀.symm‖ ≤ C₀` and `‖L - L₀‖ * C₀ ≤ 1/2`, then `L` is invertible as a `ContinuousLinearEquiv`
   with `‖L⁻¹‖ ≤ 2 * C₀` and `‖L⁻¹ - L₀⁻¹‖ ≤ 2 * C₀² * ‖L - L₀‖`.
2. **Theorem 2.1 (`icr_formClosure_stability`)**: Unified wrench-space ICR stability for arbitrary
   dimension `d` (`d = 3` for 2D, `d = 6` for 3D), preserving form-closure and certifying
   `Q₁(w) ≥ lam_min / (4 * C₀)` and `Q₁_L2(w) ≥ lam_min / (4 * C₀)`.
3. **Theorem 2.2 (`icr_2D_position_normal`, `icr_3D_position_normal`)**: Sharp Cauchy–Schwarz
   wrench perturbation bounds `|w_i - w_{0,i}| ≤ max δ_n (R * δ_n + δ_p)` translating wrench
   tolerance `ε` into explicit position and normal-cone ICR radii `(δ_p, δ_n)`.
4. **Theorem 2.3 (`icr_coulomb_forceClosure_2D`, `icr_coulomb_forceClosure_3D`)**: Exact quadratic
   Coulomb friction-cone force-closure ICRs for arbitrary finger counts `m` (e.g., 2–3 fingers in 2D,
   3–4 fingers in 3D) under simultaneous position error `δ_p`, normal error `δ_n`, and friction
   coefficient `μ ≥ μ_min`.
-/

namespace GraspCert

/-! ### General Neumann-Series Operator Perturbation on `Vec N` -/

/-- **General Neumann-series stability & inverse-perturbation theorem** on `Vec N`:
If `L₀ : Vec N ≃L[ℝ] Vec N` satisfies `‖L₀.symm‖ ≤ C₀` and `‖L - L₀‖ * C₀ ≤ 1/2`, then
`L` is invertible as a `ContinuousLinearEquiv` `L_equiv` with:
1. `(L_equiv : Vec N →L[ℝ] Vec N) = L`,
2. `‖L_equiv.symm‖ ≤ 2 * C₀`, and
3. `‖L_equiv.symm - L₀.symm‖ ≤ 2 * C₀ ^ 2 * ‖L - L₀‖`. -/
theorem neumann_inv_bound {N : ℕ}
    (L₀ : Vec N ≃L[ℝ] Vec N) (L : Vec N →L[ℝ] Vec N)
    {C₀ : ℝ} (hC₀ : 0 ≤ C₀)
    (hL₀ : ‖(L₀.symm : Vec N →L[ℝ] Vec N)‖ ≤ C₀)
    (hdiff : ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ * C₀ ≤ 1 / 2) :
    ∃ L_equiv : Vec N ≃L[ℝ] Vec N,
      (L_equiv : Vec N →L[ℝ] Vec N) = L ∧
      ‖(L_equiv.symm : Vec N →L[ℝ] Vec N)‖ ≤ 2 * C₀ ∧
      ‖(L_equiv.symm : Vec N →L[ℝ] Vec N) - (L₀.symm : Vec N →L[ℝ] Vec N)‖ ≤
        2 * C₀ ^ 2 * ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ := by
  set A : Vec N →L[ℝ] Vec N := (L₀.symm : Vec N →L[ℝ] Vec N).comp ((L₀ : Vec N →L[ℝ] Vec N) - L)
  have hA_norm : ‖A‖ ≤ 1 / 2 := by
    have hnorm_sub : ‖(L₀ : Vec N →L[ℝ] Vec N) - L‖ = ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ :=
      norm_sub_rev _ _
    calc ‖A‖ ≤ ‖(L₀.symm : Vec N →L[ℝ] Vec N)‖ * ‖(L₀ : Vec N →L[ℝ] Vec N) - L‖ :=
          ContinuousLinearMap.opNorm_comp_le _ _
      _ ≤ C₀ * ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ := by
          rw [hnorm_sub]
          exact mul_le_mul_of_nonneg_right hL₀ (norm_nonneg _)
      _ = ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ * C₀ := mul_comm _ _
      _ ≤ 1 / 2 := hdiff
  let K : NNReal := ⟨1 / 2, by norm_num⟩
  have hK_lt : K < 1 := by
    change (1 / 2 : ℝ) < 1
    norm_num
  have hT_contr : ∀ y : Vec N, ContractingWith K (fun x : Vec N => L₀.symm y + A x) := by
    intro y
    refine ⟨hK_lt, LipschitzWith.of_dist_le_mul (fun x₁ x₂ => ?_)⟩
    rw [dist_eq_norm, dist_eq_norm]
    have hsub : (L₀.symm y + A x₁) - (L₀.symm y + A x₂) = A (x₁ - x₂) := by
      rw [map_sub]; abel
    rw [hsub]
    calc ‖A (x₁ - x₂)‖ ≤ ‖A‖ * ‖x₁ - x₂‖ := ContinuousLinearMap.le_opNorm _ _
      _ ≤ (1 / 2 : ℝ) * ‖x₁ - x₂‖ := mul_le_mul_of_nonneg_right hA_norm (norm_nonneg _)
  have hsol_iff : ∀ y x : Vec N, L₀.symm y + A x = x ↔ L x = y := by
    intro y x
    have hAx : A x = x - L₀.symm (L x) := by
      simp [A]
    constructor
    · intro h
      rw [hAx] at h
      have h1 : L₀.symm y = L₀.symm (L x) := by
        have hsub : L₀.symm y - L₀.symm (L x) = 0 := by
          calc L₀.symm y - L₀.symm (L x)
              = (L₀.symm y + (x - L₀.symm (L x))) - x := by abel
            _ = x - x := by rw [h]
            _ = 0 := sub_self x
        exact sub_eq_zero.1 hsub
      exact (L₀.symm.injective h1).symm
    · intro h
      rw [hAx, h]
      abel
  have hex : ∀ y : Vec N, ∃ x : Vec N, L x = y := by
    intro y
    obtain ⟨x, hx, _, _⟩ := (hT_contr y).exists_fixedPoint 0 (edist_ne_top _ _)
    exact ⟨x, (hsol_iff y x).1 hx⟩
  have hunique : ∀ y x₁ x₂ : Vec N, L x₁ = y → L x₂ = y → x₁ = x₂ := by
    intro y x₁ x₂ h1 h2
    exact ((hT_contr y).fixedPoint_unique ((hsol_iff y x₁).2 h1)).trans
      ((hT_contr y).fixedPoint_unique ((hsol_iff y x₂).2 h2)).symm
  choose invFun hinv_right using hex
  have hinv_left : ∀ x : Vec N, invFun (L x) = x := fun x =>
    hunique (L x) (invFun (L x)) x (hinv_right (L x)) rfl
  have hinv_norm : ∀ y : Vec N, ‖invFun y‖ ≤ (2 * C₀) * ‖y‖ := by
    intro y
    have hfix : invFun y = L₀.symm y + A (invFun y) := ((hsol_iff y (invFun y)).2 (hinv_right y)).symm
    have h1 : ‖invFun y‖ ≤ ‖L₀.symm y‖ + ‖A (invFun y)‖ := by
      calc ‖invFun y‖ = ‖L₀.symm y + A (invFun y)‖ := congrArg norm hfix
        _ ≤ ‖L₀.symm y‖ + ‖A (invFun y)‖ := norm_add_le _ _
    have h2 : ‖L₀.symm y‖ ≤ C₀ * ‖y‖ :=
      (ContinuousLinearMap.le_opNorm _ _).trans (mul_le_mul_of_nonneg_right hL₀ (norm_nonneg _))
    have h3 : ‖A (invFun y)‖ ≤ (1 / 2 : ℝ) * ‖invFun y‖ :=
      (ContinuousLinearMap.le_opNorm _ _).trans (mul_le_mul_of_nonneg_right hA_norm (norm_nonneg _))
    linarith
  let invLin : Vec N →ₗ[ℝ] Vec N :=
    { toFun := invFun
      map_add' := fun y₁ y₂ => by
        apply hunique (y₁ + y₂) _ _ (hinv_right (y₁ + y₂))
        rw [map_add, hinv_right y₁, hinv_right y₂]
      map_smul' := fun c y => by
        apply hunique (c • y) _ _ (hinv_right (c • y))
        simp [map_smul, hinv_right y] }
  let invCLM : Vec N →L[ℝ] Vec N :=
    invLin.mkContinuous (2 * C₀) (fun y => hinv_norm y)
  let L_equiv : Vec N ≃L[ℝ] Vec N :=
    { toLinearEquiv :=
        { toFun := L
          invFun := invFun
          map_add' := L.map_add'
          map_smul' := L.map_smul'
          left_inv := hinv_left
          right_inv := hinv_right }
      continuous_toFun := L.continuous
      continuous_invFun := invCLM.continuous }
  have hLeq : (L_equiv : Vec N →L[ℝ] Vec N) = L := by
    ext x; rfl
  have hsymm_norm : ‖(L_equiv.symm : Vec N →L[ℝ] Vec N)‖ ≤ 2 * C₀ := by
    refine ContinuousLinearMap.opNorm_le_bound _ (by positivity) (fun y => ?_)
    exact hinv_norm y
  have hsub_id :
      (L_equiv.symm : Vec N →L[ℝ] Vec N) - (L₀.symm : Vec N →L[ℝ] Vec N) =
      (L_equiv.symm : Vec N →L[ℝ] Vec N).comp
        (((L₀ : Vec N →L[ℝ] Vec N) - L).comp (L₀.symm : Vec N →L[ℝ] Vec N)) := by
    ext y i
    simp only [sub_apply, ContinuousLinearMap.comp_apply,
      ContinuousLinearEquiv.coe_coe]
    have h1 : L_equiv.symm ((L₀ : Vec N →L[ℝ] Vec N) (L₀.symm y) - L (L₀.symm y)) =
        L_equiv.symm y - L₀.symm y := by
      have hL0y : (L₀ : Vec N →L[ℝ] Vec N) (L₀.symm y) = y := L₀.apply_symm_apply y
      have hLy : L_equiv.symm (L (L₀.symm y)) = L₀.symm y := hinv_left (L₀.symm y)
      rw [hL0y, map_sub, hLy]
    exact (congrFun h1 i).symm
  have hsub_norm :
      ‖(L_equiv.symm : Vec N →L[ℝ] Vec N) - (L₀.symm : Vec N →L[ℝ] Vec N)‖ ≤
        2 * C₀ ^ 2 * ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ := by
    rw [hsub_id]
    have hnorm_rev : ‖(L₀ : Vec N →L[ℝ] Vec N) - L‖ = ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ :=
      norm_sub_rev _ _
    have hcomp1 : ‖((L₀ : Vec N →L[ℝ] Vec N) - L).comp (L₀.symm : Vec N →L[ℝ] Vec N)‖ ≤
        ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ * C₀ := by
      calc ‖((L₀ : Vec N →L[ℝ] Vec N) - L).comp (L₀.symm : Vec N →L[ℝ] Vec N)‖
          ≤ ‖(L₀ : Vec N →L[ℝ] Vec N) - L‖ * ‖(L₀.symm : Vec N →L[ℝ] Vec N)‖ :=
            ContinuousLinearMap.opNorm_comp_le _ _
        _ ≤ ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ * C₀ := by
            rw [hnorm_rev]
            exact mul_le_mul_of_nonneg_left hL₀ (norm_nonneg _)
    calc ‖(L_equiv.symm : Vec N →L[ℝ] Vec N).comp
            (((L₀ : Vec N →L[ℝ] Vec N) - L).comp (L₀.symm : Vec N →L[ℝ] Vec N))‖
        ≤ ‖(L_equiv.symm : Vec N →L[ℝ] Vec N)‖ *
          ‖((L₀ : Vec N →L[ℝ] Vec N) - L).comp (L₀.symm : Vec N →L[ℝ] Vec N)‖ :=
          ContinuousLinearMap.opNorm_comp_le _ _
      _ ≤ (2 * C₀) * (‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ * C₀) :=
          mul_le_mul hsymm_norm hcomp1 (norm_nonneg _) (by positivity)
      _ = 2 * C₀ ^ 2 * ‖L - (L₀ : Vec N →L[ℝ] Vec N)‖ := by ring
  exact ⟨L_equiv, hLeq, hsymm_norm, hsub_norm⟩

/-! ### Theorem 2.1: Unified Wrench-Space ICR Stability Theorem -/

/-- Operator norm bound on the difference of two augmented wrench matrices. -/
lemma opNorm_augWrenchMat_sub_le {d : ℕ}
    (w w₀ : Fin (d + 1) → Vec d) {ε : ℝ} (hε : 0 ≤ ε)
    (hw : ∀ j i, |w j i - w₀ j i| ≤ ε) :
    ‖matToCLM (augWrenchMat w) - matToCLM (augWrenchMat w₀)‖ ≤ ((d + 1 : ℕ) : ℝ) * ε := by
  rw [← matToCLM_sub]
  refine opNorm_matToCLM_le _ (by positivity) (fun i => ?_)
  refine Fin.lastCases ?_ ?_ i
  · simp only [Matrix.sub_apply, augWrenchMat_last, sub_self, abs_zero, Finset.sum_const_zero]
    positivity
  · intro i'
    calc ∑ j : Fin (d + 1), |(augWrenchMat w - augWrenchMat w₀) i'.castSucc j|
        = ∑ j : Fin (d + 1), |w j i' - w₀ j i'| := by
          refine Finset.sum_congr rfl (fun j _ => by simp)
      _ ≤ ∑ _j : Fin (d + 1), ε := Finset.sum_le_sum (fun j _ => hw j i')
      _ = ((d + 1 : ℕ) : ℝ) * ε := by simp

/-- **Theorem 2.1 (Unified Certified ICR Stability Theorem in Arbitrary Dimension `d`)**:
Given nominal wrenches `w₀ : Fin (d + 1) → Vec d` with augmented inverse `augWrenchMat w₀ * B₀ = 1`,
row-sum norm `∀ j, ∑ k, |B₀ j k| ≤ C₀` (`C₀ > 0`), and positive barycentric margin
`∀ j, lam_min ≤ B₀ j (Fin.last d)` (`lam_min > 0`), let `ε ≥ 0` satisfy:
- `((d + 1 : ℕ) : ℝ) * C₀ * ε ≤ 1 / 2`, and
- `2 * C₀ ^ 2 * (((d + 1 : ℕ) : ℝ) * ε) ≤ lam_min / 2`.

Then for EVERY perturbed wrench family `w` with `∀ j i, |w j i - w₀ j i| ≤ ε`:
1. `HasQualityQ1 w (lam_min / (4 * C₀))` (`ℓ∞`-ball of radius `lam_min / (4 * C₀)` inside `conv(w)`),
2. `HasQualityQ1_L2 w (lam_min / (4 * C₀))` (Euclidean ball of radius `lam_min / (4 * C₀)` inside `conv(w)`),
3. `HasFormClosure w` (strict first-order form-closure). -/
theorem icr_formClosure_stability {d : ℕ}
    (w₀ : Fin (d + 1) → Vec d)
    (B₀ : Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ)
    (hWB₀ : augWrenchMat w₀ * B₀ = 1)
    {C₀ lam_min ε : ℝ} (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min) (hε : 0 ≤ ε)
    (hB₀_norm : ∀ j, ∑ k, |B₀ j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B₀ j (Fin.last d))
    (h_neumann : ((d + 1 : ℕ) : ℝ) * C₀ * ε ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (((d + 1 : ℕ) : ℝ) * ε) ≤ lam_min / 2)
    (w : Fin (d + 1) → Vec d)
    (hw : ∀ j i, |w j i - w₀ j i| ≤ ε) :
    (∃ B : Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ,
      augWrenchMat w * B = 1 ∧
      (∀ r, ∑ k, |B r k| ≤ 2 * C₀) ∧
      (∀ r, lam_min / 2 ≤ B r (Fin.last d))) ∧
    HasQualityQ1 w (lam_min / (4 * C₀)) ∧
      HasQualityQ1_L2 w (lam_min / (4 * C₀)) ∧
      HasFormClosure w := by
  have hBW₀ : B₀ * augWrenchMat w₀ = 1 := by
    have hdet : IsUnit (augWrenchMat w₀).det := by
      refine isUnit_iff_ne_zero.2 (fun h0 => ?_)
      have h1 := congrArg Matrix.det hWB₀
      rw [Matrix.det_mul, h0, zero_mul, Matrix.det_one] at h1
      exact zero_ne_one h1
    have hB : B₀ = (augWrenchMat w₀)⁻¹ := by
      calc B₀ = 1 * B₀ := (one_mul B₀).symm
        _ = ((augWrenchMat w₀)⁻¹ * augWrenchMat w₀) * B₀ := by
            rw [Matrix.nonsing_inv_mul _ hdet]
        _ = (augWrenchMat w₀)⁻¹ * (augWrenchMat w₀ * B₀) := Matrix.mul_assoc _ _ _
        _ = (augWrenchMat w₀)⁻¹ := by rw [hWB₀, mul_one]
    rw [hB]
    exact Matrix.nonsing_inv_mul _ hdet
  let L₀ : Vec (d + 1) ≃L[ℝ] Vec (d + 1) := matToCLE (augWrenchMat w₀) B₀ hWB₀ hBW₀
  have hL₀_coe : (L₀ : Vec (d + 1) →L[ℝ] Vec (d + 1)) = matToCLM (augWrenchMat w₀) :=
    matToCLE_toCLM _ _ hWB₀ hBW₀
  have hL₀_symm_coe : (L₀.symm : Vec (d + 1) →L[ℝ] Vec (d + 1)) = matToCLM B₀ :=
    matToCLE_symm_toCLM _ _ hWB₀ hBW₀
  have hL₀_norm : ‖(L₀.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ ≤ C₀ := by
    rw [hL₀_symm_coe]
    exact opNorm_matToCLM_le B₀ (le_of_lt hC₀) hB₀_norm
  have hdiff_le :
      ‖matToCLM (augWrenchMat w) - (L₀ : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ ≤
        ((d + 1 : ℕ) : ℝ) * ε := by
    rw [hL₀_coe]
    exact opNorm_augWrenchMat_sub_le w w₀ hε hw
  have hdiff_mul :
      ‖matToCLM (augWrenchMat w) - (L₀ : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ * C₀ ≤ 1 / 2 := by
    calc ‖matToCLM (augWrenchMat w) - (L₀ : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ * C₀
        ≤ (((d + 1 : ℕ) : ℝ) * ε) * C₀ := mul_le_mul_of_nonneg_right hdiff_le (le_of_lt hC₀)
      _ = ((d + 1 : ℕ) : ℝ) * C₀ * ε := by ring
      _ ≤ 1 / 2 := h_neumann
  obtain ⟨W_equiv, hW_coe, hW_norm, hW_sub⟩ :=
    neumann_inv_bound L₀ (matToCLM (augWrenchMat w)) (le_of_lt hC₀) hL₀_norm hdiff_mul
  let eLast : Vec (d + 1) := Fin.snoc (0 : Vec d) (1 : ℝ)
  have heLast_norm : ‖eLast‖ ≤ 1 := by
    rw [norm_vec_le_iff (by norm_num : (0 : ℝ) ≤ 1)]
    intro k
    refine Fin.lastCases ?_ ?_ k
    · simp [eLast]
    · intro i; simp [eLast]
  have hlam_pert : ∀ j, lam_min / 2 ≤ W_equiv.symm eLast j := by
    intro j
    have hL0_eLast : L₀.symm eLast j = B₀ j (Fin.last d) := by
      change (B₀.mulVec eLast) j = B₀ j (Fin.last d)
      simp [Matrix.mulVec, dotProduct, Fin.sum_univ_castSucc, eLast]
    have hdiff_j : |W_equiv.symm eLast j - L₀.symm eLast j| ≤ lam_min / 2 := by
      have h1 : |W_equiv.symm eLast j - L₀.symm eLast j| ≤
          ‖((W_equiv.symm : Vec (d + 1) →L[ℝ] Vec (d + 1)) -
            (L₀.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))) eLast‖ := by
        simpa [Real.norm_eq_abs, sub_apply] using
          norm_le_pi_norm (((W_equiv.symm : Vec (d + 1) →L[ℝ] Vec (d + 1)) -
            (L₀.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))) eLast) j
      calc |W_equiv.symm eLast j - L₀.symm eLast j|
          ≤ ‖(W_equiv.symm : Vec (d + 1) →L[ℝ] Vec (d + 1)) -
              (L₀.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ * ‖eLast‖ :=
            h1.trans (ContinuousLinearMap.le_opNorm _ _)
        _ ≤ ‖(W_equiv.symm : Vec (d + 1) →L[ℝ] Vec (d + 1)) -
              (L₀.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ * 1 :=
            mul_le_mul_of_nonneg_left heLast_norm (norm_nonneg _)
        _ = ‖(W_equiv.symm : Vec (d + 1) →L[ℝ] Vec (d + 1)) -
              (L₀.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ := mul_one _
        _ ≤ 2 * C₀ ^ 2 * ‖matToCLM (augWrenchMat w) - (L₀ : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ :=
            hW_sub
        _ ≤ 2 * C₀ ^ 2 * (((d + 1 : ℕ) : ℝ) * ε) :=
            mul_le_mul_of_nonneg_left hdiff_le (by positivity)
        _ ≤ lam_min / 2 := h_bary
    have hlow := (abs_le.1 hdiff_j).1
    rw [hL0_eLast] at hlow
    linarith [hlam₀ j]
  let eBasis : Fin (d + 1) → Vec (d + 1) := fun k i => if i = k then 1 else 0
  let B : Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ := fun r k => W_equiv.symm (eBasis k) r
  have hB_mulVec : ∀ y : Vec (d + 1), B.mulVec y = W_equiv.symm y := by
    intro y
    have hy : y = ∑ k : Fin (d + 1), y k • eBasis k := by
      ext i; simp [eBasis]
    have hleft : B.mulVec y = ∑ k, y k • W_equiv.symm (eBasis k) := by
      ext r
      simp only [Matrix.mulVec, dotProduct, B, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
      refine Finset.sum_congr rfl (fun k _ => by ring)
    rw [hleft]
    conv_rhs => rw [hy]
    rw [map_sum]
    refine Finset.sum_congr rfl (fun k _ => by rw [map_smul])
  have hAB : augWrenchMat w * B = 1 := by
    ext i k
    have h1 : (augWrenchMat w * B).mulVec (eBasis k) i = (1 : Matrix _ _ ℝ).mulVec (eBasis k) i := by
      have hmv : (augWrenchMat w * B).mulVec (eBasis k) = (1 : Matrix _ _ ℝ).mulVec (eBasis k) := by
        calc (augWrenchMat w * B).mulVec (eBasis k)
            = (augWrenchMat w).mulVec (B.mulVec (eBasis k)) := (Matrix.mulVec_mulVec _ _ _).symm
          _ = (augWrenchMat w).mulVec (W_equiv.symm (eBasis k)) := by rw [hB_mulVec]
          _ = (matToCLM (augWrenchMat w)) (W_equiv.symm (eBasis k)) := rfl
          _ = W_equiv (W_equiv.symm (eBasis k)) := by rw [← hW_coe]; rfl
          _ = eBasis k := W_equiv.apply_symm_apply _
          _ = (1 : Matrix _ _ ℝ).mulVec (eBasis k) := (Matrix.one_mulVec _).symm
      exact congrFun hmv i
    simpa [Matrix.mulVec, dotProduct, eBasis] using h1
  have hB_clm : matToCLM B = (W_equiv.symm : Vec (d + 1) →L[ℝ] Vec (d + 1)) := by
    ext y i
    exact congrFun (hB_mulVec y) i
  have hB_row : ∀ r, ∑ k, |B r k| ≤ 2 * C₀ := fun r => by
    have h1 := rowSum_le_opNorm_matToCLM B r
    rw [hB_clm] at h1
    exact h1.trans hW_norm
  have heBasis_last : eBasis (Fin.last d) = eLast := by
    ext i
    refine Fin.lastCases ?_ ?_ i
    · simp [eBasis, eLast]
    · intro i'; simp [eBasis, eLast, Fin.castSucc_ne_last]
  have hB_bary : ∀ r, lam_min / 2 ≤ B r (Fin.last d) := fun r => by
    simpa [B, heBasis_last] using hlam_pert r
  have hres := formClosure_and_Q1_of_CLE w W_equiv hW_coe (by positivity : 0 < 2 * C₀)
    (by positivity : 0 < lam_min / 2) hW_norm hlam_pert
  have hdiv : (lam_min / 2) / (2 * C₀) = lam_min / (4 * C₀) := by ring
  refine ⟨⟨B, hAB, hB_row, hB_bary⟩, ?_⟩
  simpa [hdiv] using hres

/-! ### Theorem 2.2: Sharp 2D & 3D Position/Normal ICR Radii -/

/-- Elementary 2D Cauchy–Schwarz bound for antisymmetric bilinear form `a * d - b * c`. -/
lemma abs_cross2_le {a b c d A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hab : a ^ 2 + b ^ 2 ≤ A ^ 2) (hcd : c ^ 2 + d ^ 2 ≤ B ^ 2) :
    |a * d - b * c| ≤ A * B := by
  have hsq : (a * d - b * c) ^ 2 ≤ (A * B) ^ 2 := by
    have hid : (a * d - b * c) ^ 2 + (a * c + b * d) ^ 2 = (a ^ 2 + b ^ 2) * (c ^ 2 + d ^ 2) := by
      ring
    have hmul : (a ^ 2 + b ^ 2) * (c ^ 2 + d ^ 2) ≤ A ^ 2 * B ^ 2 :=
      mul_le_mul hab hcd (by positivity) (by positivity)
    nlinarith [sq_nonneg (a * c + b * d)]
  have habs_sq : |a * d - b * c| ^ 2 ≤ (A * B) ^ 2 := by simpa [sq_abs] using hsq
  nlinarith [abs_nonneg (a * d - b * c), mul_nonneg hA hB]

/-- Sharp 2D wrench Lipschitz perturbation bound in Euclidean position and normal norms. -/
theorem wrench2D_sub_le {p p₀ n n₀ : Pt2} {R M δ_p δ_n : ℝ}
    (hR : 0 ≤ R) (hM : 0 ≤ M) (hδp : 0 ≤ δ_p) (hδn : 0 ≤ δ_n)
    (hp₀ : p₀.1 ^ 2 + p₀.2 ^ 2 ≤ R ^ 2)
    (hn : n.1 ^ 2 + n.2 ^ 2 ≤ M ^ 2)
    (hdp : (p.1 - p₀.1) ^ 2 + (p.2 - p₀.2) ^ 2 ≤ δ_p ^ 2)
    (hdn : (n.1 - n₀.1) ^ 2 + (n.2 - n₀.2) ^ 2 ≤ δ_n ^ 2) :
    ∀ i : Fin 3, |wrench2D p n i - wrench2D p₀ n₀ i| ≤ max δ_n (R * δ_n + M * δ_p) := by
  intro i
  fin_cases i
  · change |n.1 - n₀.1| ≤ max δ_n (R * δ_n + M * δ_p)
    have h1 : |n.1 - n₀.1| ≤ δ_n := by
      have hsq : |n.1 - n₀.1| ^ 2 ≤ δ_n ^ 2 := by
        rw [sq_abs]; nlinarith [sq_nonneg (n.2 - n₀.2)]
      nlinarith [abs_nonneg (n.1 - n₀.1)]
    exact h1.trans (le_max_left _ _)
  · change |n.2 - n₀.2| ≤ max δ_n (R * δ_n + M * δ_p)
    have h2 : |n.2 - n₀.2| ≤ δ_n := by
      have hsq : |n.2 - n₀.2| ^ 2 ≤ δ_n ^ 2 := by
        rw [sq_abs]; nlinarith [sq_nonneg (n.1 - n₀.1)]
      nlinarith [abs_nonneg (n.2 - n₀.2)]
    exact h2.trans (le_max_left _ _)
  · change |(p.1 * n.2 - p.2 * n.1) - (p₀.1 * n₀.2 - p₀.2 * n₀.1)| ≤
      max δ_n (R * δ_n + M * δ_p)
    have hdecomp :
        (p.1 * n.2 - p.2 * n.1) - (p₀.1 * n₀.2 - p₀.2 * n₀.1) =
        (p₀.1 * (n.2 - n₀.2) - p₀.2 * (n.1 - n₀.1)) +
        ((p.1 - p₀.1) * n.2 - (p.2 - p₀.2) * n.1) := by ring
    rw [hdecomp]
    have h1 : |p₀.1 * (n.2 - n₀.2) - p₀.2 * (n.1 - n₀.1)| ≤ R * δ_n :=
      abs_cross2_le hR hδn hp₀ hdn
    have h2 : |(p.1 - p₀.1) * n.2 - (p.2 - p₀.2) * n.1| ≤ δ_p * M :=
      abs_cross2_le hδp hM hdp hn
    have htri := abs_add_le (p₀.1 * (n.2 - n₀.2) - p₀.2 * (n.1 - n₀.1))
      ((p.1 - p₀.1) * n.2 - (p.2 - p₀.2) * n.1)
    have h3 : |(p₀.1 * (n.2 - n₀.2) - p₀.2 * (n.1 - n₀.1)) +
        ((p.1 - p₀.1) * n.2 - (p.2 - p₀.2) * n.1)| ≤ R * δ_n + M * δ_p := by
      linarith
    exact h3.trans (le_max_right _ _)

/-- Sharp 3D wrench Lipschitz perturbation bound in Euclidean position and normal norms. -/
theorem wrench3D_sub_le {p p₀ n n₀ : Pt3} {R M δ_p δ_n : ℝ}
    (hR : 0 ≤ R) (hM : 0 ≤ M) (hδp : 0 ≤ δ_p) (hδn : 0 ≤ δ_n)
    (hp₀ : ∑ k : Fin 3, (p₀ k) ^ 2 ≤ R ^ 2)
    (hn : ∑ k : Fin 3, (n k) ^ 2 ≤ M ^ 2)
    (hdp : ∑ k : Fin 3, (p k - p₀ k) ^ 2 ≤ δ_p ^ 2)
    (hdn : ∑ k : Fin 3, (n k - n₀ k) ^ 2 ≤ δ_n ^ 2) :
    ∀ i : Fin 6, |wrench3D p n i - wrench3D p₀ n₀ i| ≤ max δ_n (R * δ_n + M * δ_p) := by
  have hp₀' : p₀ 0 ^ 2 + p₀ 1 ^ 2 + p₀ 2 ^ 2 ≤ R ^ 2 := by
    simpa [Fin.sum_univ_three] using hp₀
  have hn' : n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2 ≤ M ^ 2 := by
    simpa [Fin.sum_univ_three] using hn
  have hdp' : (p 0 - p₀ 0) ^ 2 + (p 1 - p₀ 1) ^ 2 + (p 2 - p₀ 2) ^ 2 ≤ δ_p ^ 2 := by
    simpa [Fin.sum_univ_three] using hdp
  have hdn' : (n 0 - n₀ 0) ^ 2 + (n 1 - n₀ 1) ^ 2 + (n 2 - n₀ 2) ^ 2 ≤ δ_n ^ 2 := by
    simpa [Fin.sum_univ_three] using hdn
  have hcomp_n : ∀ k : Fin 3, |n k - n₀ k| ≤ δ_n := by
    intro k
    have hsq : |n k - n₀ k| ^ 2 ≤ δ_n ^ 2 := by
      rw [sq_abs]
      have hle : (n k - n₀ k) ^ 2 ≤ ∑ m : Fin 3, (n m - n₀ m) ^ 2 :=
        Finset.single_le_sum (f := fun m => (n m - n₀ m) ^ 2) (fun m _ => sq_nonneg _)
          (Finset.mem_univ k)
      exact hle.trans hdn
    nlinarith [abs_nonneg (n k - n₀ k)]
  have htorque : ∀ a b : Fin 3, a ≠ b →
      |(p a * n b - p b * n a) - (p₀ a * n₀ b - p₀ b * n₀ a)| ≤ R * δ_n + M * δ_p := by
    intro a b hab
    have hdecomp :
        (p a * n b - p b * n a) - (p₀ a * n₀ b - p₀ b * n₀ a) =
        (p₀ a * (n b - n₀ b) - p₀ b * (n a - n₀ a)) +
        ((p a - p₀ a) * n b - (p b - p₀ b) * n a) := by ring
    rw [hdecomp]
    have hpair : ∀ (v : Pt3) (B : ℝ), (∑ k : Fin 3, (v k) ^ 2 ≤ B ^ 2) →
        (v a) ^ 2 + (v b) ^ 2 ≤ B ^ 2 := by
      intro v B hv
      have hsub : ({a, b} : Finset (Fin 3)) ⊆ Finset.univ := Finset.subset_univ _
      have hsum := Finset.sum_le_sum_of_subset_of_nonneg (f := fun k => (v k) ^ 2)
        hsub (fun _ _ _ => sq_nonneg _)
      rw [Finset.sum_pair hab] at hsum
      exact hsum.trans hv
    have h1 : |p₀ a * (n b - n₀ b) - p₀ b * (n a - n₀ a)| ≤ R * δ_n :=
      abs_cross2_le hR hδn (hpair p₀ R hp₀) (hpair (fun k => n k - n₀ k) δ_n hdn)
    have h2 : |(p a - p₀ a) * n b - (p b - p₀ b) * n a| ≤ δ_p * M :=
      abs_cross2_le hδp hM (hpair (fun k => p k - p₀ k) δ_p hdp) (hpair n M hn)
    have htri := abs_add_le (p₀ a * (n b - n₀ b) - p₀ b * (n a - n₀ a))
      ((p a - p₀ a) * n b - (p b - p₀ b) * n a)
    linarith
  intro i
  fin_cases i
  · exact (hcomp_n 0).trans (le_max_left _ _)
  · exact (hcomp_n 1).trans (le_max_left _ _)
  · exact (hcomp_n 2).trans (le_max_left _ _)
  · exact (htorque 1 2 (by decide)).trans (le_max_right _ _)
  · exact (htorque 2 0 (by decide)).trans (le_max_right _ _)
  · exact (htorque 0 1 (by decide)).trans (le_max_right _ _)

/-- **Theorem 2.2a (2D Position + Normal-Cone Certified ICR)**:
Given 4 nominal planar contacts `(p₀, n₀)` with `‖p₀ j‖₂ ≤ R`, augmented inverse `B₀`,
row-sum bound `C₀`, and barycentric margin `lam_min`, any perturbed contacts `(p, n)` with
`‖n j‖₂ ≤ 1`, `‖p j - p₀ j‖₂ ≤ δ_p`, and `‖n j - n₀ j‖₂ ≤ δ_n` preserve form-closure and
`Q₁ ≥ lam_min / (4 * C₀)` whenever `ε := max δ_n (R * δ_n + δ_p)` satisfies the Neumann margin. -/
theorem icr_2D_position_normal
    (p₀ n₀ : Fin 4 → Pt2)
    (B₀ : Matrix (Fin 4) (Fin 4) ℝ)
    (hWB₀ : augWrenchMat (fun j => wrench2D (p₀ j) (n₀ j)) * B₀ = 1)
    {R C₀ lam_min δ_p δ_n : ℝ}
    (hR : 0 ≤ R) (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min) (hδp : 0 ≤ δ_p) (hδn : 0 ≤ δ_n)
    (hp₀ : ∀ j, (p₀ j).1 ^ 2 + (p₀ j).2 ^ 2 ≤ R ^ 2)
    (hB₀_norm : ∀ j, ∑ k, |B₀ j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B₀ j (Fin.last 3))
    (h_neumann : 4 * C₀ * max δ_n (R * δ_n + δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (4 * max δ_n (R * δ_n + δ_p)) ≤ lam_min / 2)
    (p n : Fin 4 → Pt2)
    (hn : ∀ j, (n j).1 ^ 2 + (n j).2 ^ 2 ≤ 1)
    (hdp : ∀ j, ((p j).1 - (p₀ j).1) ^ 2 + ((p j).2 - (p₀ j).2) ^ 2 ≤ δ_p ^ 2)
    (hdn : ∀ j, ((n j).1 - (n₀ j).1) ^ 2 + ((n j).2 - (n₀ j).2) ^ 2 ≤ δ_n ^ 2) :
    HasQualityQ1 (fun j => wrench2D (p j) (n j)) (lam_min / (4 * C₀)) ∧
      HasQualityQ1_L2 (fun j => wrench2D (p j) (n j)) (lam_min / (4 * C₀)) ∧
      HasFormClosure (fun j => wrench2D (p j) (n j)) := by
  refine (icr_formClosure_stability (fun j => wrench2D (p₀ j) (n₀ j)) B₀ hWB₀ hC₀ hlam_pos
    (le_trans hδn (le_max_left _ _)) hB₀_norm hlam₀ (by simpa using h_neumann) (by simpa using h_bary)
    (fun j => wrench2D (p j) (n j)) (fun j i => ?_)).2
  have h1 := wrench2D_sub_le hR (by norm_num : (0 : ℝ) ≤ 1) hδp hδn (hp₀ j)
    (by simpa using hn j) (hdp j) (hdn j) i
  simpa [one_mul] using h1

/-- **Theorem 2.2b (3D Spatial Position + Normal-Cone Certified ICR)**:
Given 7 nominal spatial contacts `(p₀, n₀)` with `‖p₀ j‖₂ ≤ R`, augmented inverse `B₀`,
row-sum bound `C₀`, and barycentric margin `lam_min`, any perturbed 3D contacts `(p, n)` with
`‖n j‖₂ ≤ 1`, `‖p j - p₀ j‖₂ ≤ δ_p`, and `‖n j - n₀ j‖₂ ≤ δ_n` preserve spatial form-closure
and `Q₁ ≥ lam_min / (4 * C₀)` whenever `ε := max δ_n (R * δ_n + δ_p)` satisfies the Neumann margin. -/
theorem icr_3D_position_normal
    (p₀ n₀ : Fin 7 → Pt3)
    (B₀ : Matrix (Fin 7) (Fin 7) ℝ)
    (hWB₀ : augWrenchMat (fun j => wrench3D (p₀ j) (n₀ j)) * B₀ = 1)
    {R C₀ lam_min δ_p δ_n : ℝ}
    (hR : 0 ≤ R) (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min) (hδp : 0 ≤ δ_p) (hδn : 0 ≤ δ_n)
    (hp₀ : ∀ j, ∑ k : Fin 3, (p₀ j k) ^ 2 ≤ R ^ 2)
    (hB₀_norm : ∀ j, ∑ k, |B₀ j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B₀ j (Fin.last 6))
    (h_neumann : 7 * C₀ * max δ_n (R * δ_n + δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (7 * max δ_n (R * δ_n + δ_p)) ≤ lam_min / 2)
    (p n : Fin 7 → Pt3)
    (hn : ∀ j, ∑ k : Fin 3, (n j k) ^ 2 ≤ 1)
    (hdp : ∀ j, ∑ k : Fin 3, (p j k - p₀ j k) ^ 2 ≤ δ_p ^ 2)
    (hdn : ∀ j, ∑ k : Fin 3, (n j k - n₀ j k) ^ 2 ≤ δ_n ^ 2) :
    HasQualityQ1 (fun j => wrench3D (p j) (n j)) (lam_min / (4 * C₀)) ∧
      HasQualityQ1_L2 (fun j => wrench3D (p j) (n j)) (lam_min / (4 * C₀)) ∧
      HasFormClosure (fun j => wrench3D (p j) (n j)) := by
  refine (icr_formClosure_stability (fun j => wrench3D (p₀ j) (n₀ j)) B₀ hWB₀ hC₀ hlam_pos
    (le_trans hδn (le_max_left _ _)) hB₀_norm hlam₀ (by simpa using h_neumann) (by simpa using h_bary)
    (fun j => wrench3D (p j) (n j)) (fun j i => ?_)).2
  have h1 := wrench3D_sub_le hR (by norm_num : (0 : ℝ) ≤ 1) hδp hδn (hp₀ j)
    (by simpa using hn j) (hdp j) (hdn j) i
  simpa [one_mul] using h1

/-! ### Theorem 2.3: Exact Quadratic Coulomb Friction-Cone Force-Closure ICR (2D & 3D) -/

/-- Exact 2D Coulomb friction cone at unit inward normal `n` with coefficient `μ`:
normal component `f_n = ⟨f, n⟩ ≥ 0` and tangential component `|f_t| ≤ μ f_n`. -/
def InFrictionCone2D (n : Pt2) (μ : ℝ) (f : Pt2) : Prop :=
  0 ≤ f.1 * n.1 + f.2 * n.2 ∧
  |-f.1 * n.2 + f.2 * n.1| ≤ μ * (f.1 * n.1 + f.2 * n.2)

/-- Exact 2D `m`-finger frictional force-closure: every external wrench `w_ext ∈ ℝ³` is generated
by contact forces lying in the Coulomb friction cones `InFrictionCone2D (n j) μ`. -/
def HasForceClosure2D {m : ℕ} (p n : Fin m → Pt2) (μ : ℝ) : Prop :=
  ∀ w_ext : Vec 3, ∃ f : Fin m → Pt2,
    (∀ j, InFrictionCone2D (n j) μ (f j)) ∧
    (∀ i, ∑ j, wrench2D (p j) (f j) i = w_ext i)

/-- Primitive 2D friction-cone ray `d(n, s, μ) = n + (s * μ) t(n)` where `t(n) = (-n.2, n.1)`. -/
def coneRay2D (n : Pt2) (s μ : ℝ) : Pt2 :=
  (n.1 - s * μ * n.2, n.2 + s * μ * n.1)

lemma inFrictionCone2D_zero (n : Pt2) (μ : ℝ) : InFrictionCone2D n μ (0, 0) := by
  simp [InFrictionCone2D]

lemma inFrictionCone2D_add {n : Pt2} {μ : ℝ} {f₁ f₂ : Pt2}
    (h1 : InFrictionCone2D n μ f₁) (h2 : InFrictionCone2D n μ f₂) :
    InFrictionCone2D n μ (f₁.1 + f₂.1, f₁.2 + f₂.2) := by
  refine ⟨by linarith [h1.1, h2.1], ?_⟩
  have heq : -(f₁.1 + f₂.1) * n.2 + (f₁.2 + f₂.2) * n.1 =
      (-f₁.1 * n.2 + f₁.2 * n.1) + (-f₂.1 * n.2 + f₂.2 * n.1) := by ring
  rw [heq]
  calc |(-f₁.1 * n.2 + f₁.2 * n.1) + (-f₂.1 * n.2 + f₂.2 * n.1)|
      ≤ |-f₁.1 * n.2 + f₁.2 * n.1| + |-f₂.1 * n.2 + f₂.2 * n.1| := abs_add_le _ _
    _ ≤ μ * (f₁.1 * n.1 + f₁.2 * n.2) + μ * (f₂.1 * n.1 + f₂.2 * n.2) := add_le_add h1.2 h2.2
    _ = μ * ((f₁.1 + f₂.1) * n.1 + (f₁.2 + f₂.2) * n.2) := by ring

lemma inFrictionCone2D_smul {n : Pt2} {μ c : ℝ} {f : Pt2} (hc : 0 ≤ c)
    (hf : InFrictionCone2D n μ f) :
    InFrictionCone2D n μ (c * f.1, c * f.2) := by
  refine ⟨?_, ?_⟩
  · have : c * f.1 * n.1 + c * f.2 * n.2 = c * (f.1 * n.1 + f.2 * n.2) := by ring
    rw [this]; exact mul_nonneg hc hf.1
  · have h1 : -(c * f.1) * n.2 + c * f.2 * n.1 = c * (-f.1 * n.2 + f.2 * n.1) := by ring
    have h2 : μ * (c * f.1 * n.1 + c * f.2 * n.2) = c * (μ * (f.1 * n.1 + f.2 * n.2)) := by ring
    rw [h1, h2, abs_mul, abs_of_nonneg hc]
    exact mul_le_mul_of_nonneg_left hf.2 hc

lemma coneRay2D_mem_cone {n : Pt2} {s μ_min μ : ℝ}
    (hn : n.1 ^ 2 + n.2 ^ 2 = 1) (hμ_min : 0 ≤ μ_min) (hμ : μ_min ≤ μ) (hs : |s| ≤ 1) :
    InFrictionCone2D n μ (coneRay2D n s μ_min) := by
  unfold InFrictionCone2D coneRay2D
  have hfn : (n.1 - s * μ_min * n.2) * n.1 + (n.2 + s * μ_min * n.1) * n.2 = 1 := by
    calc (n.1 - s * μ_min * n.2) * n.1 + (n.2 + s * μ_min * n.1) * n.2
        = n.1 ^ 2 + n.2 ^ 2 := by ring
      _ = 1 := hn
  have hft : -(n.1 - s * μ_min * n.2) * n.2 + (n.2 + s * μ_min * n.1) * n.1 = s * μ_min := by
    calc -(n.1 - s * μ_min * n.2) * n.2 + (n.2 + s * μ_min * n.1) * n.1
        = s * μ_min * (n.1 ^ 2 + n.2 ^ 2) := by ring
      _ = s * μ_min := by rw [hn, mul_one]
  rw [hfn, hft, mul_one]
  refine ⟨by norm_num, ?_⟩
  rw [abs_mul, abs_of_nonneg hμ_min]
  nlinarith

/-- **Theorem 2.3a (2D Certified Coulomb Force-Closure ICR)**:
Given `m` fingers with nominal contacts `(p₀, n₀)` (`‖p₀ k‖₂ ≤ R`) and 4 selected primitive
friction-cone rays `(idx j, s j)` (`|s j| ≤ 1`) at minimum friction `μ_min ≥ 0` whose augmented
wrench matrix has inverse `B₀`, row-sum bound `C₀`, and barycentric margin `lam_min`, EVERY
perturbed configuration `(p, n, μ)` with unit normals `‖n k‖₂ = 1`, `‖p k - p₀ k‖₂ ≤ δ_p`,
`‖n k - n₀ k‖₂ ≤ δ_n`, and `μ ≥ μ_min` achieves exact Coulomb force-closure `HasForceClosure2D p n μ`
and certified primitive-cone quality `Q₁ ≥ lam_min / (4 * C₀)`. -/
theorem icr_coulomb_forceClosure_2D {m : ℕ}
    (p₀ n₀ : Fin m → Pt2) (idx : Fin 4 → Fin m) (s : Fin 4 → ℝ)
    (hs : ∀ j, |s j| ≤ 1)
    {R C₀ lam_min μ_min δ_p δ_n : ℝ}
    (hR : 0 ≤ R) (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min) (hμ_min : 0 ≤ μ_min)
    (hδp : 0 ≤ δ_p) (hδn : 0 ≤ δ_n)
    (hp₀ : ∀ k, (p₀ k).1 ^ 2 + (p₀ k).2 ^ 2 ≤ R ^ 2)
    (B₀ : Matrix (Fin 4) (Fin 4) ℝ)
    (hWB₀ : augWrenchMat (fun j => wrench2D (p₀ (idx j)) (coneRay2D (n₀ (idx j)) (s j) μ_min)) * B₀ = 1)
    (hB₀_norm : ∀ j, ∑ k, |B₀ j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B₀ j (Fin.last 3))
    (h_neumann : 4 * C₀ * max ((1 + μ_min) * δ_n) (R * ((1 + μ_min) * δ_n) + (1 + μ_min) * δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (4 * max ((1 + μ_min) * δ_n) (R * ((1 + μ_min) * δ_n) + (1 + μ_min) * δ_p)) ≤ lam_min / 2)
    (p n : Fin m → Pt2) {μ : ℝ} (hμ : μ_min ≤ μ)
    (hn : ∀ k, (n k).1 ^ 2 + (n k).2 ^ 2 = 1)
    (hdp : ∀ k, ((p k).1 - (p₀ k).1) ^ 2 + ((p k).2 - (p₀ k).2) ^ 2 ≤ δ_p ^ 2)
    (hdn : ∀ k, ((n k).1 - (n₀ k).1) ^ 2 + ((n k).2 - (n₀ k).2) ^ 2 ≤ δ_n ^ 2) :
    HasQualityQ1 (fun j => wrench2D (p (idx j)) (coneRay2D (n (idx j)) (s j) μ_min)) (lam_min / (4 * C₀)) ∧
      HasForceClosure2D p n μ := by
  let w0 : Fin 4 → Vec 3 := fun j => wrench2D (p₀ (idx j)) (coneRay2D (n₀ (idx j)) (s j) μ_min)
  let w : Fin 4 → Vec 3 := fun j => wrench2D (p (idx j)) (coneRay2D (n (idx j)) (s j) μ_min)
  let M : ℝ := 1 + μ_min
  have hM : 0 ≤ M := by positivity
  let ε : ℝ := max (M * δ_n) (R * (M * δ_n) + M * δ_p)
  have hε : 0 ≤ ε := le_trans (mul_nonneg hM hδn) (le_max_left _ _)
  have hray_norm : ∀ j, (coneRay2D (n (idx j)) (s j) μ_min).1 ^ 2 +
      (coneRay2D (n (idx j)) (s j) μ_min).2 ^ 2 ≤ M ^ 2 := by
    intro j
    have hs2 : (s j) ^ 2 ≤ 1 := by
      have : |s j| ^ 2 ≤ 1 ^ 2 := by nlinarith [hs j, abs_nonneg (s j)]
      simpa [sq_abs] using this
    unfold coneRay2D
    have hcalc : ((n (idx j)).1 - s j * μ_min * (n (idx j)).2) ^ 2 +
        ((n (idx j)).2 + s j * μ_min * (n (idx j)).1) ^ 2 =
        (1 + (s j) ^ 2 * μ_min ^ 2) * ((n (idx j)).1 ^ 2 + (n (idx j)).2 ^ 2) := by ring
    rw [hcalc, hn (idx j), mul_one]
    have hmul : (s j) ^ 2 * μ_min ^ 2 ≤ 1 * μ_min ^ 2 :=
      mul_le_mul_of_nonneg_right hs2 (sq_nonneg μ_min)
    nlinarith [hμ_min]
  have hray_diff : ∀ j,
      ((coneRay2D (n (idx j)) (s j) μ_min).1 - (coneRay2D (n₀ (idx j)) (s j) μ_min).1) ^ 2 +
      ((coneRay2D (n (idx j)) (s j) μ_min).2 - (coneRay2D (n₀ (idx j)) (s j) μ_min).2) ^ 2 ≤
      (M * δ_n) ^ 2 := by
    intro j
    have hs2 : (s j) ^ 2 ≤ 1 := by
      have : |s j| ^ 2 ≤ 1 ^ 2 := by nlinarith [hs j, abs_nonneg (s j)]
      simpa [sq_abs] using this
    unfold coneRay2D
    have hcalc :
        (((n (idx j)).1 - s j * μ_min * (n (idx j)).2) -
          ((n₀ (idx j)).1 - s j * μ_min * (n₀ (idx j)).2)) ^ 2 +
        (((n (idx j)).2 + s j * μ_min * (n (idx j)).1) -
          ((n₀ (idx j)).2 + s j * μ_min * (n₀ (idx j)).1)) ^ 2 =
        (1 + (s j) ^ 2 * μ_min ^ 2) *
          (((n (idx j)).1 - (n₀ (idx j)).1) ^ 2 + ((n (idx j)).2 - (n₀ (idx j)).2) ^ 2) := by ring
    rw [hcalc]
    have h1 : 1 + (s j) ^ 2 * μ_min ^ 2 ≤ M ^ 2 := by
      have hmul : (s j) ^ 2 * μ_min ^ 2 ≤ 1 * μ_min ^ 2 :=
        mul_le_mul_of_nonneg_right hs2 (sq_nonneg μ_min)
      nlinarith [hμ_min]
    calc (1 + (s j) ^ 2 * μ_min ^ 2) *
          (((n (idx j)).1 - (n₀ (idx j)).1) ^ 2 + ((n (idx j)).2 - (n₀ (idx j)).2) ^ 2)
        ≤ M ^ 2 * δ_n ^ 2 := mul_le_mul h1 (hdn (idx j)) (by positivity) (by positivity)
      _ = (M * δ_n) ^ 2 := by ring
  have hstab := (icr_formClosure_stability w0 B₀ hWB₀ hC₀ hlam_pos hε hB₀_norm hlam₀
    (by simpa [M, ε] using h_neumann) (by simpa [M, ε] using h_bary) w (fun j i =>
      wrench2D_sub_le hR hM hδp (mul_nonneg hM hδn) (hp₀ (idx j)) (hray_norm j)
        (hdp (idx j)) (hray_diff j) i)).2
  refine ⟨hstab.1, fun w_ext => ?_⟩
  obtain ⟨α, hα_nonneg, hα_eq⟩ := hstab.2.2 w_ext
  -- Aggregate primitive ray contributions per finger `k : Fin m`.
  let f : Fin m → Pt2 := fun k =>
    (∑ j : Fin 4, if idx j = k then α j * (coneRay2D (n k) (s j) μ_min).1 else 0,
     ∑ j : Fin 4, if idx j = k then α j * (coneRay2D (n k) (s j) μ_min).2 else 0)
  refine ⟨f, ?_, ?_⟩
  · intro k
    -- Sum of elements in a convex cone remains in the cone.
    have hsum_cone : ∀ S : Finset (Fin 4),
        InFrictionCone2D (n k) μ
          (∑ j ∈ S, if idx j = k then α j * (coneRay2D (n k) (s j) μ_min).1 else 0,
           ∑ j ∈ S, if idx j = k then α j * (coneRay2D (n k) (s j) μ_min).2 else 0) := by
      intro S
      induction S using Finset.induction_on with
      | empty => simpa using inFrictionCone2D_zero (n k) μ
      | @insert a S ha ih =>
        rw [Finset.sum_insert ha, Finset.sum_insert ha]
        by_cases hidx : idx a = k
        · simp only [hidx, ↓reduceIte]
          exact inFrictionCone2D_add
            (inFrictionCone2D_smul (hα_nonneg a)
              (coneRay2D_mem_cone (hn k) hμ_min hμ (hs a))) ih
        · simp only [hidx, ↓reduceIte, zero_add]
          exact ih
    exact hsum_cone Finset.univ
  · intro i
    -- Linearity of `wrench2D (p k)` in the force argument + reindexing the double sum.
    have hlin : ∀ k, wrench2D (p k) (f k) i =
        ∑ j : Fin 4, if idx j = k then α j * w j i else 0 := by
      intro k
      fin_cases i
      · change (f k).1 = ∑ j : Fin 4, if idx j = k then α j * (coneRay2D (n (idx j)) (s j) μ_min).1 else 0
        simp only [f]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hidx : idx j = k <;> simp [hidx]
      · change (f k).2 = ∑ j : Fin 4, if idx j = k then α j * (coneRay2D (n (idx j)) (s j) μ_min).2 else 0
        simp only [f]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hidx : idx j = k <;> simp [hidx]
      · change (p k).1 * (f k).2 - (p k).2 * (f k).1 =
          ∑ j : Fin 4, if idx j = k then α j * ((p (idx j)).1 * (coneRay2D (n (idx j)) (s j) μ_min).2 -
            (p (idx j)).2 * (coneRay2D (n (idx j)) (s j) μ_min).1) else 0
        simp only [f]
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hidx : idx j = k
        · simp only [hidx, ↓reduceIte]; ring
        · simp [hidx]
    calc ∑ k : Fin m, wrench2D (p k) (f k) i
        = ∑ k : Fin m, ∑ j : Fin 4, if idx j = k then α j * w j i else 0 :=
          Finset.sum_congr rfl (fun k _ => hlin k)
      _ = ∑ j : Fin 4, ∑ k : Fin m, if idx j = k then α j * w j i else 0 := Finset.sum_comm
      _ = ∑ j : Fin 4, α j * w j i := by
          refine Finset.sum_congr rfl (fun j _ => by simp)
      _ = w_ext i := hα_eq i

/-! #### Exact 3D Circular Coulomb Friction Cone -/

/-- Exact 3D circular Coulomb friction cone at unit inward normal `n` with coefficient `μ`:
normal force `f_n = ⟨f, n⟩ ≥ 0` and tangential force norm `‖f - f_n n‖₂ ≤ μ f_n`. -/
def InFrictionCone3D (n : Pt3) (μ : ℝ) (f : Pt3) : Prop :=
  0 ≤ (∑ k : Fin 3, f k * n k) ∧
  (∑ k : Fin 3, (f k - (∑ m : Fin 3, f m * n m) * n k) ^ 2) ≤
    (μ * (∑ k : Fin 3, f k * n k)) ^ 2

/-- Exact 3D `m`-finger frictional force-closure: every external spatial wrench `w_ext ∈ ℝ⁶`
is generated by contact forces in the 3D circular Coulomb friction cones. -/
def HasForceClosure3D {m : ℕ} (p n : Fin m → Pt3) (μ : ℝ) : Prop :=
  ∀ w_ext : Vec 6, ∃ f : Fin m → Pt3,
    (∀ j, InFrictionCone3D (n j) μ (f j)) ∧
    (∀ i, ∑ j, wrench3D (p j) (f j) i = w_ext i)

/-- Singularity-free tangential projection of a reference vector `t` onto `n^⊥` and resulting
3D Coulomb friction-cone ray `coneRay3D n t μ_min = n + μ_min (t - ⟨t, n⟩ n)`. -/
def coneRay3D (n t : Pt3) (μ_min : ℝ) : Pt3 :=
  fun k => n k + μ_min * (t k - (∑ m : Fin 3, t m * n m) * n k)

/-- Elementary 3D Cauchy–Schwarz inequality `(∑ a_k b_k)² ≤ (∑ a_k²)(∑ b_k²)`. -/
lemma dot3_sq_le (a b : Pt3) :
    (∑ k : Fin 3, a k * b k) ^ 2 ≤ (∑ k : Fin 3, (a k) ^ 2) * (∑ k : Fin 3, (b k) ^ 2) := by
  simp only [Fin.sum_univ_three]
  nlinarith [sq_nonneg (a 0 * b 1 - a 1 * b 0),
    sq_nonneg (a 1 * b 2 - a 2 * b 1),
    sq_nonneg (a 2 * b 0 - a 0 * b 2)]

/-- Pythagorean identity for normal-tangential decomposition when `‖n‖₂² = 1`. -/
lemma norm3_tang_sq {n f : Pt3} (hn : ∑ k : Fin 3, (n k) ^ 2 = 1) :
    (∑ k : Fin 3, (f k - (∑ m : Fin 3, f m * n m) * n k) ^ 2) =
      (∑ k : Fin 3, (f k) ^ 2) - (∑ k : Fin 3, f k * n k) ^ 2 := by
  simp only [Fin.sum_univ_three] at hn ⊢
  set fn := f 0 * n 0 + f 1 * n 1 + f 2 * n 2
  have h1 : (f 0 - fn * n 0) ^ 2 + (f 1 - fn * n 1) ^ 2 + (f 2 - fn * n 2) ^ 2 =
      (f 0 ^ 2 + f 1 ^ 2 + f 2 ^ 2) - 2 * fn * (f 0 * n 0 + f 1 * n 1 + f 2 * n 2) +
      fn ^ 2 * (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2) := by ring
  rw [h1, hn]
  ring

lemma inFrictionCone3D_zero (n : Pt3) (μ : ℝ) : InFrictionCone3D n μ 0 := by
  simp [InFrictionCone3D]

lemma inFrictionCone3D_smul {n : Pt3} {μ c : ℝ} {f : Pt3} (hc : 0 ≤ c)
    (hf : InFrictionCone3D n μ f) :
    InFrictionCone3D n μ (fun k => c * f k) := by
  have hdot : ∑ k : Fin 3, (c * f k) * n k = c * ∑ k : Fin 3, f k * n k := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun k _ => by ring)
  refine ⟨by rw [hdot]; exact mul_nonneg hc hf.1, ?_⟩
  rw [hdot]
  have hsum : ∀ (S : ℝ), ∑ k : Fin 3, (c * f k - c * S * n k) ^ 2 =
      c ^ 2 * ∑ k : Fin 3, (f k - S * n k) ^ 2 := by
    intro S
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun k _ => by ring)
  rw [hsum (∑ m : Fin 3, f m * n m)]
  have hrhs : (μ * (c * ∑ k : Fin 3, f k * n k)) ^ 2 =
      c ^ 2 * (μ * ∑ k : Fin 3, f k * n k) ^ 2 := by ring
  rw [hrhs]
  exact mul_le_mul_of_nonneg_left hf.2 (sq_nonneg c)

lemma inFrictionCone3D_add {n : Pt3} {μ : ℝ} {f₁ f₂ : Pt3}
    (hn : ∑ k : Fin 3, (n k) ^ 2 = 1)
    (h1 : InFrictionCone3D n μ f₁) (h2 : InFrictionCone3D n μ f₂) :
    InFrictionCone3D n μ (fun k => f₁ k + f₂ k) := by
  set fn1 := ∑ k : Fin 3, f₁ k * n k
  set fn2 := ∑ k : Fin 3, f₂ k * n k
  have hdot : ∑ k : Fin 3, (f₁ k + f₂ k) * n k = fn1 + fn2 := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl (fun k _ => by ring)
  refine ⟨by rw [hdot]; linarith [h1.1, h2.1], ?_⟩
  rw [norm3_tang_sq hn, hdot]
  have h1' : ∑ k : Fin 3, (f₁ k) ^ 2 ≤ (1 + μ ^ 2) * fn1 ^ 2 := by
    have := h1.2
    rw [norm3_tang_sq hn] at this
    nlinarith
  have h2' : ∑ k : Fin 3, (f₂ k) ^ 2 ≤ (1 + μ ^ 2) * fn2 ^ 2 := by
    have := h2.2
    rw [norm3_tang_sq hn] at this
    nlinarith
  have hcs := dot3_sq_le f₁ f₂
  have hprod : (∑ k : Fin 3, f₁ k * f₂ k) ^ 2 ≤ ((1 + μ ^ 2) * fn1 * fn2) ^ 2 := by
    calc (∑ k : Fin 3, f₁ k * f₂ k) ^ 2
        ≤ (∑ k : Fin 3, (f₁ k) ^ 2) * (∑ k : Fin 3, (f₂ k) ^ 2) := hcs
      _ ≤ ((1 + μ ^ 2) * fn1 ^ 2) * ((1 + μ ^ 2) * fn2 ^ 2) :=
          mul_le_mul h1' h2' (Finset.sum_nonneg (fun _ _ => sq_nonneg _)) (by positivity)
      _ = ((1 + μ ^ 2) * fn1 * fn2) ^ 2 := by ring
  have hcross : ∑ k : Fin 3, f₁ k * f₂ k ≤ (1 + μ ^ 2) * fn1 * fn2 := by
    have hnn : 0 ≤ (1 + μ ^ 2) * fn1 * fn2 := by
      have h12 : 0 ≤ fn1 * fn2 := mul_nonneg h1.1 h2.1
      nlinarith [sq_nonneg μ]
    nlinarith
  have hexp : ∑ k : Fin 3, (f₁ k + f₂ k) ^ 2 =
      (∑ k : Fin 3, (f₁ k) ^ 2) + 2 * (∑ k : Fin 3, f₁ k * f₂ k) + (∑ k : Fin 3, (f₂ k) ^ 2) := by
    simp only [Fin.sum_univ_three]; ring
  rw [hexp]
  nlinarith

lemma coneRay3D_mem_cone {n t : Pt3} {μ_min μ : ℝ}
    (hn : ∑ k : Fin 3, (n k) ^ 2 = 1) (ht : ∑ k : Fin 3, (t k) ^ 2 ≤ 1)
    (hμ_min : 0 ≤ μ_min) (hμ : μ_min ≤ μ) :
    InFrictionCone3D n μ (coneRay3D n t μ_min) := by
  have hdot : ∑ k : Fin 3, coneRay3D n t μ_min k * n k = 1 := by
    simp only [coneRay3D, Fin.sum_univ_three] at hn ⊢
    set d := t 0 * n 0 + t 1 * n 1 + t 2 * n 2
    calc (n 0 + μ_min * (t 0 - d * n 0)) * n 0 +
         (n 1 + μ_min * (t 1 - d * n 1)) * n 1 +
         (n 2 + μ_min * (t 2 - d * n 2)) * n 2
        = (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2) +
          μ_min * (d - d * (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2)) := by ring
      _ = 1 := by rw [hn]; ring
  refine ⟨by rw [hdot]; norm_num, ?_⟩
  rw [hdot, mul_one]
  have htang : ∑ k : Fin 3, (coneRay3D n t μ_min k - 1 * n k) ^ 2 =
      μ_min ^ 2 * ∑ k : Fin 3, (t k - (∑ m : Fin 3, t m * n m) * n k) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun k _ => by simp only [coneRay3D]; ring)
  rw [htang, norm3_tang_sq hn]
  have hproj_le : (∑ k : Fin 3, (t k) ^ 2) - (∑ k : Fin 3, t k * n k) ^ 2 ≤ 1 := by
    nlinarith [sq_nonneg (∑ k : Fin 3, t k * n k)]
  have hμ_sq : μ_min ^ 2 ≤ μ ^ 2 := by nlinarith
  nlinarith [sq_nonneg μ_min]

lemma coneRay3D_norm_sq_le {n t : Pt3} {μ_min : ℝ}
    (hn : ∑ k : Fin 3, (n k) ^ 2 = 1) (ht : ∑ k : Fin 3, (t k) ^ 2 ≤ 1) (hμ_min : 0 ≤ μ_min) :
    ∑ k : Fin 3, (coneRay3D n t μ_min k) ^ 2 ≤ (1 + μ_min) ^ 2 := by
  have hmem := coneRay3D_mem_cone hn ht hμ_min (le_refl μ_min)
  have hdot : ∑ k : Fin 3, coneRay3D n t μ_min k * n k = 1 := by
    simp only [coneRay3D, Fin.sum_univ_three] at hn ⊢
    set d := t 0 * n 0 + t 1 * n 1 + t 2 * n 2
    calc (n 0 + μ_min * (t 0 - d * n 0)) * n 0 +
         (n 1 + μ_min * (t 1 - d * n 1)) * n 1 +
         (n 2 + μ_min * (t 2 - d * n 2)) * n 2
        = (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2) +
          μ_min * (d - d * (n 0 ^ 2 + n 1 ^ 2 + n 2 ^ 2)) := by ring
      _ = 1 := by rw [hn]; ring
  have h2 := hmem.2
  rw [norm3_tang_sq hn, hdot] at h2
  nlinarith

lemma coneRay3D_sub_norm_sq_le {n n₀ t : Pt3} {μ_min δ_n : ℝ}
    (hn : ∑ k : Fin 3, (n k) ^ 2 = 1) (hn₀ : ∑ k : Fin 3, (n₀ k) ^ 2 = 1)
    (ht : ∑ k : Fin 3, (t k) ^ 2 ≤ 1) (hμ_min : 0 ≤ μ_min) (hδn : 0 ≤ δ_n)
    (hdn : ∑ k : Fin 3, (n k - n₀ k) ^ 2 ≤ δ_n ^ 2) :
    ∑ k : Fin 3, (coneRay3D n t μ_min k - coneRay3D n₀ t μ_min k) ^ 2 ≤
      ((1 + 2 * μ_min) * δ_n) ^ 2 := by
  set c0 := ∑ m : Fin 3, t m * n₀ m
  set dc := ∑ m : Fin 3, t m * (n m - n₀ m)
  have hc0_sq : c0 ^ 2 ≤ 1 := by
    calc c0 ^ 2 ≤ (∑ m : Fin 3, (t m) ^ 2) * (∑ m : Fin 3, (n₀ m) ^ 2) := dot3_sq_le t n₀
      _ ≤ 1 * 1 := by rw [hn₀]; linarith
      _ = 1 := one_mul 1
  have hdc_sq : dc ^ 2 ≤ δ_n ^ 2 := by
    calc dc ^ 2 ≤ (∑ m : Fin 3, (t m) ^ 2) * (∑ m : Fin 3, (n m - n₀ m) ^ 2) :=
          dot3_sq_le t (fun m => n m - n₀ m)
      _ ≤ 1 * δ_n ^ 2 := mul_le_mul ht hdn (Finset.sum_nonneg (fun _ _ => sq_nonneg _)) (by norm_num)
      _ = δ_n ^ 2 := one_mul _
  -- Decompose `Δray = (1 - μ_min * c0) * Δn - (μ_min * dc) * n`.
  set α : ℝ := 1 - μ_min * c0
  set β : ℝ := -(μ_min * dc)
  have hdecomp : ∀ k : Fin 3,
      coneRay3D n t μ_min k - coneRay3D n₀ t μ_min k = α * (n k - n₀ k) + β * n k := by
    intro k
    have hsum_eq : ∑ m : Fin 3, t m * n m = c0 + dc := by
      simp only [c0, dc, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun m _ => by ring)
    simp only [coneRay3D, hsum_eq, α, β]
    ring
  have hα_abs : |α| ≤ 1 + μ_min := by
    have hc0_abs : |c0| ≤ 1 := by
      have : |c0| ^ 2 ≤ 1 ^ 2 := by simpa [sq_abs] using hc0_sq
      nlinarith [abs_nonneg c0]
    have h1 : |μ_min * c0| ≤ μ_min := by
      rw [abs_mul, abs_of_nonneg hμ_min]; nlinarith
    have := abs_sub (1 : ℝ) (μ_min * c0)
    have htri : |1 - μ_min * c0| ≤ |1| + |μ_min * c0| := abs_sub _ _
    simp only [abs_one] at htri
    linarith
  have hβ_abs : |β| ≤ μ_min * δ_n := by
    have hdc_abs : |dc| ≤ δ_n := by
      have : |dc| ^ 2 ≤ δ_n ^ 2 := by simpa [sq_abs] using hdc_sq
      nlinarith [abs_nonneg dc]
    calc |β| = |μ_min * dc| := abs_neg _
      _ = μ_min * |dc| := by rw [abs_mul, abs_of_nonneg hμ_min]
      _ ≤ μ_min * δ_n := mul_le_mul_of_nonneg_left hdc_abs hμ_min
  -- Expand norm squared using Cauchy–Schwarz on `⟨Δn, n⟩`.
  have hcs_cross : (∑ k : Fin 3, (n k - n₀ k) * n k) ^ 2 ≤ δ_n ^ 2 := by
    calc (∑ k : Fin 3, (n k - n₀ k) * n k) ^ 2
        ≤ (∑ k : Fin 3, (n k - n₀ k) ^ 2) * (∑ k : Fin 3, (n k) ^ 2) :=
          dot3_sq_le (fun k => n k - n₀ k) n
      _ = (∑ k : Fin 3, (n k - n₀ k) ^ 2) * 1 := by rw [hn]
      _ ≤ δ_n ^ 2 := by linarith
  have hcross_abs : |∑ k : Fin 3, (n k - n₀ k) * n k| ≤ δ_n := by
    have : |∑ k : Fin 3, (n k - n₀ k) * n k| ^ 2 ≤ δ_n ^ 2 := by
      simpa [sq_abs] using hcs_cross
    nlinarith [abs_nonneg (∑ k : Fin 3, (n k - n₀ k) * n k)]
  have hexp : ∑ k : Fin 3, (coneRay3D n t μ_min k - coneRay3D n₀ t μ_min k) ^ 2 =
      α ^ 2 * (∑ k : Fin 3, (n k - n₀ k) ^ 2) +
      2 * α * β * (∑ k : Fin 3, (n k - n₀ k) * n k) +
      β ^ 2 * (∑ k : Fin 3, (n k) ^ 2) := by
    simp only [hdecomp, Fin.sum_univ_three]; ring
  rw [hexp, hn, mul_one]
  have hterm1 : α ^ 2 * (∑ k : Fin 3, (n k - n₀ k) ^ 2) ≤ (1 + μ_min) ^ 2 * δ_n ^ 2 := by
    have hα2 : α ^ 2 ≤ (1 + μ_min) ^ 2 := by
      have : |α| ^ 2 ≤ (1 + μ_min) ^ 2 := by nlinarith [abs_nonneg α]
      simpa [sq_abs] using this
    exact mul_le_mul hα2 hdn (Finset.sum_nonneg (fun _ _ => sq_nonneg _)) (by positivity)
  have hterm2 : 2 * α * β * (∑ k : Fin 3, (n k - n₀ k) * n k) ≤
      2 * (1 + μ_min) * (μ_min * δ_n) * δ_n := by
    have habs : |2 * α * β * (∑ k : Fin 3, (n k - n₀ k) * n k)| ≤
        2 * (1 + μ_min) * (μ_min * δ_n) * δ_n := by
      rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
      have h1 : |α| * |β| ≤ (1 + μ_min) * (μ_min * δ_n) :=
        mul_le_mul hα_abs hβ_abs (abs_nonneg β) (by positivity)
      have h2 : 2 * |α| * |β| ≤ 2 * (1 + μ_min) * (μ_min * δ_n) := by linarith
      exact mul_le_mul h2 hcross_abs (abs_nonneg _) (by positivity)
    exact (le_abs_self _).trans habs
  have hterm3 : β ^ 2 ≤ (μ_min * δ_n) ^ 2 := by
    have : |β| ^ 2 ≤ (μ_min * δ_n) ^ 2 := by nlinarith [abs_nonneg β, mul_nonneg hμ_min hδn]
    simpa [sq_abs] using this
  nlinarith

/-- **Theorem 2.3b (3D Certified Spatial Coulomb Force-Closure ICR)**:
Given `m` spatial fingers (e.g., `m = 3` or `4`) with nominal contacts `(p₀, n₀)` (`‖p₀ k‖₂ ≤ R`,
`‖n₀ k‖₂ = 1`) and 7 selected primitive rays `(idx j, t j)` (`‖t j‖₂ ≤ 1`) at minimum friction
`μ_min ≥ 0` whose augmented `7 × 7` wrench matrix has inverse `B₀`, row-sum bound `C₀`, and
barycentric margin `lam_min`, EVERY perturbed 3D configuration `(p, n, μ)` with unit normals
`‖n k‖₂ = 1`, `‖p k - p₀ k‖₂ ≤ δ_p`, `‖n k - n₀ k‖₂ ≤ δ_n`, and `μ ≥ μ_min` achieves exact
circular Coulomb force-closure `HasForceClosure3D p n μ` and certified quality `Q₁ ≥ lam_min / (4 * C₀)`. -/
theorem icr_coulomb_forceClosure_3D {m : ℕ}
    (p₀ n₀ : Fin m → Pt3) (idx : Fin 7 → Fin m) (t : Fin 7 → Pt3)
    (ht : ∀ j, ∑ k : Fin 3, (t j k) ^ 2 ≤ 1)
    {R C₀ lam_min μ_min δ_p δ_n : ℝ}
    (hR : 0 ≤ R) (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min) (hμ_min : 0 ≤ μ_min)
    (hδp : 0 ≤ δ_p) (hδn : 0 ≤ δ_n)
    (hp₀ : ∀ k, ∑ c : Fin 3, (p₀ k c) ^ 2 ≤ R ^ 2)
    (hn₀ : ∀ k, ∑ c : Fin 3, (n₀ k c) ^ 2 = 1)
    (B₀ : Matrix (Fin 7) (Fin 7) ℝ)
    (hWB₀ : augWrenchMat (fun j => wrench3D (p₀ (idx j)) (coneRay3D (n₀ (idx j)) (t j) μ_min)) * B₀ = 1)
    (hB₀_norm : ∀ j, ∑ k, |B₀ j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B₀ j (Fin.last 6))
    (h_neumann : 7 * C₀ * max ((1 + 2 * μ_min) * δ_n)
      (R * ((1 + 2 * μ_min) * δ_n) + (1 + μ_min) * δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (7 * max ((1 + 2 * μ_min) * δ_n)
      (R * ((1 + 2 * μ_min) * δ_n) + (1 + μ_min) * δ_p)) ≤ lam_min / 2)
    (p n : Fin m → Pt3) {μ : ℝ} (hμ : μ_min ≤ μ)
    (hn : ∀ k, ∑ c : Fin 3, (n k c) ^ 2 = 1)
    (hdp : ∀ k, ∑ c : Fin 3, (p k c - p₀ k c) ^ 2 ≤ δ_p ^ 2)
    (hdn : ∀ k, ∑ c : Fin 3, (n k c - n₀ k c) ^ 2 ≤ δ_n ^ 2) :
    HasQualityQ1 (fun j => wrench3D (p (idx j)) (coneRay3D (n (idx j)) (t j) μ_min)) (lam_min / (4 * C₀)) ∧
      HasForceClosure3D p n μ := by
  let w0 : Fin 7 → Vec 6 := fun j => wrench3D (p₀ (idx j)) (coneRay3D (n₀ (idx j)) (t j) μ_min)
  let w : Fin 7 → Vec 6 := fun j => wrench3D (p (idx j)) (coneRay3D (n (idx j)) (t j) μ_min)
  let M : ℝ := 1 + μ_min
  let L_n : ℝ := 1 + 2 * μ_min
  have hM : 0 ≤ M := by positivity
  have hLn : 0 ≤ L_n := by positivity
  let ε : ℝ := max (L_n * δ_n) (R * (L_n * δ_n) + M * δ_p)
  have hε : 0 ≤ ε := le_trans (mul_nonneg hLn hδn) (le_max_left _ _)
  have hstab := (icr_formClosure_stability w0 B₀ hWB₀ hC₀ hlam_pos hε hB₀_norm hlam₀
    (by simpa [M, L_n, ε] using h_neumann) (by simpa [M, L_n, ε] using h_bary) w (fun j i =>
      wrench3D_sub_le hR hM hδp (mul_nonneg hLn hδn) (hp₀ (idx j))
        (coneRay3D_norm_sq_le (hn (idx j)) (ht j) hμ_min)
        (hdp (idx j))
        (coneRay3D_sub_norm_sq_le (hn (idx j)) (hn₀ (idx j)) (ht j) hμ_min hδn (hdn (idx j))) i)).2
  refine ⟨hstab.1, fun w_ext => ?_⟩
  obtain ⟨α, hα_nonneg, hα_eq⟩ := hstab.2.2 w_ext
  let f : Fin m → Pt3 := fun k c =>
    ∑ j : Fin 7, if idx j = k then α j * coneRay3D (n k) (t j) μ_min c else 0
  refine ⟨f, ?_, ?_⟩
  · intro k
    have hsum_cone : ∀ S : Finset (Fin 7),
        InFrictionCone3D (n k) μ (fun c =>
          ∑ j ∈ S, if idx j = k then α j * coneRay3D (n k) (t j) μ_min c else 0) := by
      intro S
      induction S using Finset.induction_on with
      | empty =>
        simp only [Finset.sum_empty]
        exact inFrictionCone3D_zero (n k) μ
      | @insert a S ha ih =>
        have hfun : (fun c => ∑ j ∈ insert a S,
            if idx j = k then α j * coneRay3D (n k) (t j) μ_min c else 0) =
            (fun c => (if idx a = k then α a * coneRay3D (n k) (t a) μ_min c else 0) +
              (∑ j ∈ S, if idx j = k then α j * coneRay3D (n k) (t j) μ_min c else 0)) := by
          ext c; exact Finset.sum_insert ha
        rw [hfun]
        by_cases hidx : idx a = k
        · simp only [hidx, ↓reduceIte]
          exact inFrictionCone3D_add (hn k)
            (inFrictionCone3D_smul (hα_nonneg a)
              (coneRay3D_mem_cone (hn k) (ht a) hμ_min hμ)) ih
        · simp only [hidx, ↓reduceIte, zero_add]
          exact ih
    exact hsum_cone Finset.univ
  · intro i
    have hlin : ∀ k, wrench3D (p k) (f k) i =
        ∑ j : Fin 7, if idx j = k then α j * w j i else 0 := by
      intro k
      fin_cases i
      · change f k 0 = ∑ j : Fin 7, if idx j = k then α j * coneRay3D (n (idx j)) (t j) μ_min 0 else 0
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hidx : idx j = k <;> simp [hidx]
      · change f k 1 = ∑ j : Fin 7, if idx j = k then α j * coneRay3D (n (idx j)) (t j) μ_min 1 else 0
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hidx : idx j = k <;> simp [hidx]
      · change f k 2 = ∑ j : Fin 7, if idx j = k then α j * coneRay3D (n (idx j)) (t j) μ_min 2 else 0
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hidx : idx j = k <;> simp [hidx]
      · change p k 1 * f k 2 - p k 2 * f k 1 =
          ∑ j : Fin 7, if idx j = k then α j * (p (idx j) 1 * coneRay3D (n (idx j)) (t j) μ_min 2 -
            p (idx j) 2 * coneRay3D (n (idx j)) (t j) μ_min 1) else 0
        simp only [f]
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hidx : idx j = k
        · simp only [hidx, ↓reduceIte]; ring
        · simp [hidx]
      · change p k 2 * f k 0 - p k 0 * f k 2 =
          ∑ j : Fin 7, if idx j = k then α j * (p (idx j) 2 * coneRay3D (n (idx j)) (t j) μ_min 0 -
            p (idx j) 0 * coneRay3D (n (idx j)) (t j) μ_min 2) else 0
        simp only [f]
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hidx : idx j = k
        · simp only [hidx, ↓reduceIte]; ring
        · simp [hidx]
      · change p k 0 * f k 1 - p k 1 * f k 0 =
          ∑ j : Fin 7, if idx j = k then α j * (p (idx j) 0 * coneRay3D (n (idx j)) (t j) μ_min 1 -
            p (idx j) 1 * coneRay3D (n (idx j)) (t j) μ_min 0) else 0
        simp only [f]
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hidx : idx j = k
        · simp only [hidx, ↓reduceIte]; ring
        · simp [hidx]
    calc ∑ k : Fin m, wrench3D (p k) (f k) i
        = ∑ k : Fin m, ∑ j : Fin 7, if idx j = k then α j * w j i else 0 :=
          Finset.sum_congr rfl (fun k _ => hlin k)
      _ = ∑ j : Fin 7, ∑ k : Fin m, if idx j = k then α j * w j i else 0 := Finset.sum_comm
      _ = ∑ j : Fin 7, α j * w j i := by
          refine Finset.sum_congr rfl (fun j _ => by simp)
      _ = w_ext i := hα_eq i

end GraspCert
