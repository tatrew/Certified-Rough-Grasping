import GraspCert.KinematicPicketGrasp
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Circle
import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic

/-!
# RectangularSDFGrasp: Rectangular 4-Jaw Chuck (`α ∈ (0, π)`), Inverted 4D Picket-Fence on SDF
# Offsets `Ω ⊕ B_{R_tip}`, Deep-Crevice Bridging, and 3-Cosine Walsh–Hadamard Invariant `P̃_α`

Unifies the rectangular similarity-rigidity theory from:
> E. Salikhzyanov, *Similarity Rigidity, the Inverted 4D Picket-Fence, and Inscribed Rectangles
> on Non-Smooth Spirals* (`rect_lean/RectRigidity/`),
and the unbiased finite-radius 3-cosine invariant from:
> E. Salikhzyanov, *Calibration-Free Similarity-Rigidity Invariants for Excitable Chemical and
> Cardiac Wave Media: Nonlinear Dye Invariance, Unconditional Zero-Bias Noise Laws, and
> Anisotropy Recovery* (`Spiral-Wave-Rigidity-Prototype/theory/applied_theory.tex`, Theorems 1–2),

for **macro-rough 4-finger grasping**:
1. **Arbitrary aspect-ratio 4-jaw chuck (`rectChuckOp`, `rectQuadPos`, `rectChuckMat`)**:
   Generalizes the square chuck (`α = π/2`) to arbitrary diagonal angle `α ∈ (0, π)` (aspect ratio
   `tan(α / 2)`), with exact trigonometric determinant identity `det_rectChuckMat_trig` and unified
   1-parameter similarity obstruction `det_rectChuckMat_similarity_obstruction`.
2. **Exact Finite-Radius Duality & Fréchet Bridge (`det_sdfGradJac_eq_R_mul_det_rectChuckMat`)**:
   `det DΨ_α(c, R, a) = R · det L_α(∇u(P_k))`.
3. **Non-$C^1$ Angular Macro-Facet Witness (`linf_macro_facet_nondegenerate`)**:
   Proves `det DΨ_α = 2 sin²(α / 2) > 0` on the sharp-cornered `ℓ∞` distance `u(x,y) = max(|x|,|y|)`
   for EVERY `α ∈ (0, π)`!
4. **Inverted 4D Picket-Fence on SDF Offsets (`sdf_open_cube_covering`,
   `sdf_inverted_picket_perturbed`)**:
   Directly solves `u(Q*_k) = R_tip` (all 4 spherical fingertip centers simultaneously lying on
   the morphological Minkowski offset `∂(Ω ⊕ B_{R_tip})`), stable under **arbitrary
   nowhere-differentiable Lipschitz** perturbations `ũ = u + δu`!
5. **Deep Narrow-Crevice Bridging Lemma (`minkowski_valley_bridging`)**:
   Any cavity of mouth width `w < 2 R_tip` and **ARBITRARY depth `D ∈ (0, ∞)`** below the sagitta
   `s_sag = R_tip - √(R_tip² - (w/2)²)` is **100% invisible** to a rigid ball `B_{R_tip}(c)`!
6. **3-Cosine Walsh–Hadamard Rigidity Identity (`walsh_hadamard_three_cosine_P_alpha`) &
   Sharp Global Bound (`abs_walshPTilde_le_16`)**:
   Connects directly to the unbiased 2.5D depth-scan grasp preselector in `rough_grasp/macro_rough.py`.
7. **Benchmark 10 (`benchmark10_rect_sdf_offset_grasp`, `benchmark10_sdf_exact_hit`,
   `benchmark10_linf_perturbed_exact_hit`, `benchmark10c_linf_constant_offset_Rtip`)**:
   Packages both local non-constant target covering on East/North facets (`α = π/2`) and a
   concrete 4-facet Pythagorean instantiation (`benchmark10c_linf_constant_offset_Rtip`,
   `cos α = 24/25, sin α = 7/25`) directly invoking `sdf_inverted_picket_perturbed` to hit the
   constant offset level `ũ(Q*_k) = R_tip = 1/2` on `linfNorm + δu`!
-/

namespace GraspCert

/-! ### 1. Rectangular 4-Jaw Operator `F_α`, Constructor `rectQuadPos`, & Determinant Identity -/

/-- Linear 4D rectangular 4-jaw chuck operator `rectChuckOp α : (ℝ²)⁴ → ℝ⁴` encoding
`P₀ - P₁ + P₂ - P₃ = 0` and `(P₂ - P₀) - R_α (P₃ - P₁) = 0` (aspect ratio `tan(α / 2)`). -/
noncomputable def rectChuckOp (α : ℝ) (P : Quad2) : Vec 4 :=
  ![ (P 0).1 - (P 1).1 + (P 2).1 - (P 3).1,
     (P 0).2 - (P 1).2 + (P 2).2 - (P 3).2,
     ((P 2).1 - (P 0).1) - (Real.cos α * ((P 3).1 - (P 1).1) - Real.sin α * ((P 3).2 - (P 1).2)),
     ((P 2).2 - (P 0).2) - (Real.sin α * ((P 3).1 - (P 1).1) + Real.cos α * ((P 3).2 - (P 1).2)) ]

/-- Explicit circumcenter-radius-angle rectangle constructor `q = (cx, cy, R, a)`. -/
noncomputable def rectQuadPos (α cx cy R a : ℝ) : Quad2 :=
  ![ (cx + R * Real.cos a, cy + R * Real.sin a),
     (cx + R * Real.cos (a - α), cy + R * Real.sin (a - α)),
     (cx - R * Real.cos a, cy - R * Real.sin a),
     (cx - R * Real.cos (a - α), cy - R * Real.sin (a - α)) ]

/-- Evaluate a planar SDF / foliation `u : Pt2 → ℝ` at the 4 vertices of `rectQuadPos α q`. -/
noncomputable def evalSDFOnRect (α : ℝ) (u : Pt2 → ℝ) (q : Vec 4) : Vec 4 :=
  fun k => u (rectQuadPos α (q 0) (q 1) (q 2) (q 3) k)

lemma rectChuckOp_rectQuadPos (α cx cy R a : ℝ) :
    rectChuckOp α (rectQuadPos α cx cy R a) = 0 := by
  ext i; fin_cases i
  · change (cx + R * Real.cos a) - (cx + R * Real.cos (a - α)) +
      (cx - R * Real.cos a) - (cx - R * Real.cos (a - α)) = 0; ring
  · change (cy + R * Real.sin a) - (cy + R * Real.sin (a - α)) +
      (cy - R * Real.sin a) - (cy - R * Real.sin (a - α)) = 0; ring
  · change ((cx - R * Real.cos a) - (cx + R * Real.cos a)) -
      (Real.cos α * ((cx - R * Real.cos (a - α)) - (cx + R * Real.cos (a - α))) -
       Real.sin α * ((cy - R * Real.sin (a - α)) - (cy + R * Real.sin (a - α)))) = 0
    rw [Real.cos_sub, Real.sin_sub]
    linear_combination 2 * R * Real.cos a * Real.cos_sq_add_sin_sq α
  · change ((cy - R * Real.sin a) - (cy + R * Real.sin a)) -
      (Real.sin α * ((cx - R * Real.cos (a - α)) - (cx + R * Real.cos (a - α))) +
       Real.cos α * ((cy - R * Real.sin (a - α)) - (cy + R * Real.sin (a - α)))) = 0
    rw [Real.cos_sub, Real.sin_sub]
    linear_combination 2 * R * Real.sin a * Real.cos_sq_add_sin_sq α

/-- Non-degeneracy: for `R > 0` and `α ∈ (0, π)`, all 4 jaw centers are pairwise distinct. -/
theorem rectQuadPos_injective {α cx cy R a : ℝ}
    (hR : 0 < R) (hα0 : 0 < α) (hαpi : α < Real.pi) :
    Function.Injective (rectQuadPos α cx cy R a) := by
  have hsin_pos : 0 < Real.sin α := Real.sin_pos_of_pos_of_lt_pi hα0 hαpi
  have hR_ne : R ≠ 0 := ne_of_gt hR
  have hdiff_unit : ∀ (s1 s2 : ℝ), s1 ^ 2 = 1 → s2 ^ 2 = 1 →
      (s1 * Real.cos a = s2 * Real.cos (a - α) ∧ s1 * Real.sin a = s2 * Real.sin (a - α)) →
      False := by
    intro s1 s2 hs1 hs2 ⟨hc, hs⟩
    have hcross : s1 * s2 * Real.sin α = 0 := by
      have h1 : Real.sin α = Real.sin (a - (a - α)) := by ring_nf
      rw [h1, Real.sin_sub]
      linear_combination s2 * Real.cos (a - α) * hs - s2 * Real.sin (a - α) * hc
    have hs1_ne : s1 ≠ 0 := fun h => by rw [h] at hs1; norm_num at hs1
    have hs2_ne : s2 ≠ 0 := fun h => by rw [h] at hs2; norm_num at hs2
    exact mul_ne_zero (mul_ne_zero hs1_ne hs2_ne) (ne_of_gt hsin_pos) hcross
  have hanti : ∀ (t : ℝ), (Real.cos t = -Real.cos t ∧ Real.sin t = -Real.sin t) → False := by
    intro t ⟨hc, hs⟩
    have h1 := Real.cos_sq_add_sin_sq t
    rw [show Real.cos t = 0 by linarith, show Real.sin t = 0 by linarith] at h1
    norm_num at h1
  intro i j hij
  have hx := congrArg Prod.fst hij
  have hy := congrArg Prod.snd hij
  fin_cases i <;> fin_cases j <;> try rfl
  all_goals exfalso
  · exact hdiff_unit 1 1 (by norm_num) (by norm_num)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hanti a
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hdiff_unit 1 (-1) (by norm_num) (by norm_num)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hdiff_unit 1 1 (by norm_num) (by norm_num)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hdiff_unit (-1) 1 (by norm_num) (by norm_num)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hanti (a - α)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hanti a
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hdiff_unit (-1) 1 (by norm_num) (by norm_num)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hdiff_unit (-1) (-1) (by norm_num) (by norm_num)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hdiff_unit 1 (-1) (by norm_num) (by norm_num)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hanti (a - α)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩
  · exact hdiff_unit (-1) (-1) (by norm_num) (by norm_num)
      ⟨mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hx; linarith),
       mul_left_cancel₀ hR_ne (by dsimp [rectQuadPos] at hy; linarith)⟩

/-- `4 × 4` Jacobian matrix `L_α(u)` of the rectangular 4-jaw operator. -/
noncomputable def rectChuckMat (α : ℝ) (u : Quad2) : Matrix (Fin 4) (Fin 4) ℝ :=
  let c := Real.cos α
  let s := Real.sin α
  !![  (u 0).1, -(u 1).1,  (u 2).1, -(u 3).1;
       (u 0).2, -(u 1).2,  (u 2).2, -(u 3).2;
      -(u 0).1, c * (u 1).1 - s * (u 1).2, (u 2).1, -(c * (u 3).1 - s * (u 3).2);
      -(u 0).2, s * (u 1).1 + c * (u 1).2, (u 2).2, -(s * (u 3).1 + c * (u 3).2) ]

private lemma det_fin4_rect (M : Matrix (Fin 4) (Fin 4) ℝ) :
    M.det =
      M 0 0 * (M 1 1 * (M 2 2 * M 3 3 - M 2 3 * M 3 2) -
               M 1 2 * (M 2 1 * M 3 3 - M 2 3 * M 3 1) +
               M 1 3 * (M 2 1 * M 3 2 - M 2 2 * M 3 1)) -
      M 0 1 * (M 1 0 * (M 2 2 * M 3 3 - M 2 3 * M 3 2) -
               M 1 2 * (M 2 0 * M 3 3 - M 2 3 * M 3 0) +
               M 1 3 * (M 2 0 * M 3 2 - M 2 2 * M 3 0)) +
      M 0 2 * (M 1 0 * (M 2 1 * M 3 3 - M 2 3 * M 3 1) -
               M 1 1 * (M 2 0 * M 3 3 - M 2 3 * M 3 0) +
               M 1 3 * (M 2 0 * M 3 1 - M 2 1 * M 3 0)) -
      M 0 3 * (M 1 0 * (M 2 1 * M 3 2 - M 2 2 * M 3 1) -
               M 1 1 * (M 2 0 * M 3 2 - M 2 2 * M 3 0) +
               M 1 2 * (M 2 0 * M 3 1 - M 2 1 * M 3 0)) := by
  rw [Matrix.det_succ_row_zero, Fin.sum_univ_four]
  simp [Matrix.det_fin_three, Matrix.submatrix, Fin.succAbove]
  ring

/-- **Theorem 9.1a (Exact Trigonometric Determinant Identity for Rectangular 4-Jaw Chuck)**. -/
theorem det_rectChuckMat_trig (α : ℝ) (r a : Fin 4 → ℝ) :
    (rectChuckMat α (fun k => (r k * Real.cos (a k), r k * Real.sin (a k)))).det =
      2 * (r 0 * r 1 * r 2 * r 3) *
        (Real.sin (a 0 - a 2) * Real.sin (a 1 - a 3) +
         Real.cos (a 0 - a 2) * Real.cos (a 1 - a 3) * Real.cos α -
         Real.cos (a 0 + a 2 - a 1 - a 3 - α)) := by
  have hdet :
      (rectChuckMat α (fun k => (r k * Real.cos (a k), r k * Real.sin (a k)))).det =
      (r 0 * r 1 * r 2 * r 3) *
        (rectChuckMat α (fun k => (Real.cos (a k), Real.sin (a k)))).det := by
    rw [det_fin4_rect, det_fin4_rect]
    simp only [rectChuckMat, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
      Matrix.cons_val_fin_one, Matrix.cons_val_one, Matrix.cons_val]
    ring
  rw [hdet]
  have hunit :
      (rectChuckMat α (fun k => (Real.cos (a k), Real.sin (a k)))).det =
      2 * (Real.sin (a 0 - a 2) * Real.sin (a 1 - a 3) +
           Real.cos (a 0 - a 2) * Real.cos (a 1 - a 3) * Real.cos α -
           Real.cos (a 0 + a 2 - a 1 - a 3 - α)) := by
    rw [det_fin4_rect]
    simp only [rectChuckMat, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
      Matrix.cons_val_fin_one, Matrix.cons_val_one, Matrix.cons_val]
    have hsplit : a 0 + a 2 - a 1 - a 3 - α = (a 0 + a 2) - (a 1 + a 3) - α := by ring
    rw [hsplit, Real.sin_sub, Real.sin_sub, Real.cos_sub, Real.cos_sub,
      Real.cos_sub, Real.cos_sub, Real.sin_sub,
      Real.cos_add, Real.cos_add, Real.sin_add, Real.sin_add]
    have hc := Real.cos_sq_add_sin_sq α
    set c0 := Real.cos (a 0); set s0 := Real.sin (a 0)
    set c1 := Real.cos (a 1); set s1 := Real.sin (a 1)
    set c2 := Real.cos (a 2); set s2 := Real.sin (a 2)
    set c3 := Real.cos (a 3); set s3 := Real.sin (a 3)
    linear_combination (c0 * s2 - s0 * c2) * (c1 * s3 - s1 * c3) * hc
  rw [hunit]; ring

/-- **Theorem 9.1b (Unified 1-Parameter Similarity Obstruction for ALL Aspect Ratios `α`)**. -/
theorem det_rectChuckMat_similarity_obstruction (α a b : ℝ) (Q : Quad2)
    (hQ : rectChuckOp α Q = 0) :
    (rectChuckMat α (fun k => (a * (Q k).1 - b * (Q k).2, a * (Q k).2 + b * (Q k).1))).det = 0 := by
  have h0 : (Q 0).1 - (Q 1).1 + (Q 2).1 - (Q 3).1 = 0 := by
    simpa [rectChuckOp] using congrFun hQ 0
  have h1 : (Q 0).2 - (Q 1).2 + (Q 2).2 - (Q 3).2 = 0 := by
    simpa [rectChuckOp] using congrFun hQ 1
  have h2 : ((Q 2).1 - (Q 0).1) -
      (Real.cos α * ((Q 3).1 - (Q 1).1) - Real.sin α * ((Q 3).2 - (Q 1).2)) = 0 := by
    simpa [rectChuckOp] using congrFun hQ 2
  have h3 : ((Q 2).2 - (Q 0).2) -
      (Real.sin α * ((Q 3).1 - (Q 1).1) + Real.cos α * ((Q 3).2 - (Q 1).2)) = 0 := by
    simpa [rectChuckOp] using congrFun hQ 3
  let M := rectChuckMat α (fun k => (a * (Q k).1 - b * (Q k).2, a * (Q k).2 + b * (Q k).1))
  let v : Vec 4 := fun _ => 1
  have hker : M.mulVec v = 0 := by
    ext i; fin_cases i
    · simp [M, v, rectChuckMat, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
      linear_combination a * h0 - b * h1
    · simp [M, v, rectChuckMat, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
      linear_combination b * h0 + a * h1
    · simp [M, v, rectChuckMat, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
      linear_combination a * h2 - b * h3
    · simp [M, v, rectChuckMat, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
      linear_combination b * h2 + a * h3
  by_contra hdet
  have hunit : IsUnit M.det := isUnit_iff_ne_zero.2 hdet
  have hv0 : v = 0 := by
    calc v = (1 : Matrix (Fin 4) (Fin 4) ℝ).mulVec v := by simp
      _ = (M⁻¹ * M).mulVec v := by rw [Matrix.nonsing_inv_mul M hunit]
      _ = M⁻¹.mulVec (M.mulVec v) := (Matrix.mulVec_mulVec _ _ _).symm
      _ = 0 := by rw [hker, Matrix.mulVec_zero]
  have := congrFun hv0 0; norm_num [v] at this

/-! ### 2. Exact Finite-Radius Duality `det DΨ_α = R det L_α(∇u)` & Non-$C^1$ `ℓ∞` Witness -/

/-- Non-Euclidean sharp-cornered `ℓ∞` distance `u(x, y) = max(|x|, |y|)`. -/
def linfNorm (p : Pt2) : ℝ := max |p.1| |p.2|

/-- Linear functional `v ↦ ⟨g, v⟩` representing the Fréchet derivative of a scalar field with gradient `g`. -/
noncomputable def pt2GradCLM (g : Pt2) : Pt2 →L[ℝ] ℝ :=
  g.1 • ContinuousLinearMap.fst ℝ ℝ ℝ + g.2 • ContinuousLinearMap.snd ℝ ℝ ℝ

/-- `4 × 4` Jacobian matrix `DΨ_α(c, R, a)` of `evalSDFOnRect α u` from vertex gradients `g`. -/
noncomputable def sdfGradJac (α a R : ℝ) (g : Quad2) : Matrix (Fin 4) (Fin 4) ℝ :=
  let c0 := Real.cos a; let s0 := Real.sin a
  let c1 := Real.cos (a - α); let s1 := Real.sin (a - α)
  !![ (g 0).1, (g 0).2,  c0 * (g 0).1 + s0 * (g 0).2,  R * (-s0 * (g 0).1 + c0 * (g 0).2);
      (g 1).1, (g 1).2,  c1 * (g 1).1 + s1 * (g 1).2,  R * (-s1 * (g 1).1 + c1 * (g 1).2);
      (g 2).1, (g 2).2, -c0 * (g 2).1 - s0 * (g 2).2,  R * ( s0 * (g 2).1 - c0 * (g 2).2);
      (g 3).1, (g 3).2, -c1 * (g 3).1 - s1 * (g 3).2,  R * ( s1 * (g 3).1 - c1 * (g 3).2) ]

private lemma hasFDerivAt_u_comp_rectVertex (u : Pt2 → ℝ) (q : Vec 4) (g : Pt2) (sgn sh : ℝ)
    (hu : HasFDerivAt u (pt2GradCLM g)
      (q 0 + sgn * (q 2 * Real.cos (q 3 - sh)), q 1 + sgn * (q 2 * Real.sin (q 3 - sh)))) :
    HasFDerivAt
      (fun x : Vec 4 => u (x 0 + sgn * (x 2 * Real.cos (x 3 - sh)),
                           x 1 + sgn * (x 2 * Real.sin (x 3 - sh))))
      (g.1 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 0 +
       g.2 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 1 +
       (sgn * (Real.cos (q 3 - sh) * g.1 + Real.sin (q 3 - sh) * g.2)) •
         ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 2 +
       (q 2 * sgn * (-Real.sin (q 3 - sh) * g.1 + Real.cos (q 3 - sh) * g.2)) •
         ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 3) q := by
  let p0 : Vec 4 →L[ℝ] ℝ := ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 0
  let p1 : Vec 4 →L[ℝ] ℝ := ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 1
  let p2 : Vec 4 →L[ℝ] ℝ := ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 2
  let p3 : Vec 4 →L[ℝ] ℝ := ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 3
  have hsub : HasFDerivAt (fun x : Vec 4 => x 3 - sh) p3 q := p3.hasFDerivAt.sub_const sh
  have hcos : HasFDerivAt (fun x : Vec 4 => Real.cos (x 3 - sh)) ((-Real.sin (q 3 - sh)) • p3) q := by
    refine ((Real.hasDerivAt_cos (q 3 - sh)).comp_hasFDerivAt q hsub).congr_fderiv ?_
    apply ContinuousLinearMap.ext; intro v; simp
  have hsin : HasFDerivAt (fun x : Vec 4 => Real.sin (x 3 - sh)) ((Real.cos (q 3 - sh)) • p3) q := by
    refine ((Real.hasDerivAt_sin (q 3 - sh)).comp_hasFDerivAt q hsub).congr_fderiv ?_
    apply ContinuousLinearMap.ext; intro v; simp
  have hx := p0.hasFDerivAt.add ((p2.hasFDerivAt.mul hcos).const_mul sgn)
  have hy := p1.hasFDerivAt.add ((p2.hasFDerivAt.mul hsin).const_mul sgn)
  refine (hu.comp q (hx.prodMk hy)).congr_fderiv ?_
  apply ContinuousLinearMap.ext; intro v
  simp [pt2GradCLM, p0, p1, p2, p3]
  ring

/-- **Fréchet Chain Rule for `evalSDFOnRect`**: whenever `u` is Fréchet differentiable at all four
rectangle vertices with gradients `g 0, ..., g 3`, the actual Fréchet derivative `DΨ_α(q)` of
`evalSDFOnRect α u` at `q = (cx, cy, R, a)` equals `matToCLM (sdfGradJac α a R g)`. -/
theorem hasFDerivAt_evalSDFOnRect (α : ℝ) (u : Pt2 → ℝ) (q : Vec 4) (g : Quad2)
    (hu : ∀ k : Fin 4,
      HasFDerivAt u (pt2GradCLM (g k)) (rectQuadPos α (q 0) (q 1) (q 2) (q 3) k)) :
    HasFDerivAt (evalSDFOnRect α u) (matToCLM (sdfGradJac α (q 3) (q 2) g)) q := by
  let J := sdfGradJac α (q 3) (q 2) g
  let rowCLM : Fin 4 → (Vec 4 →L[ℝ] ℝ) := fun k =>
    J k 0 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 0 +
    J k 1 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 1 +
    J k 2 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 2 +
    J k 3 • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 3
  have hpi : HasFDerivAt (fun x : Vec 4 => fun k : Fin 4 => evalSDFOnRect α u x k)
      (ContinuousLinearMap.pi rowCLM) q := by
    refine hasFDerivAt_pi.2 (fun k => ?_)
    fin_cases k
    · have h0 := hasFDerivAt_u_comp_rectVertex u q (g 0) 1 0 (by simpa [rectQuadPos] using hu 0)
      refine (h0.congr_of_eventuallyEq (Filter.Eventually.of_forall fun x => ?_)).congr_fderiv ?_
      · simp [evalSDFOnRect, rectQuadPos]
      · apply ContinuousLinearMap.ext; intro v
        simp [rowCLM, J, sdfGradJac]
    · have h1 := hasFDerivAt_u_comp_rectVertex u q (g 1) 1 α (by simpa [rectQuadPos] using hu 1)
      refine (h1.congr_of_eventuallyEq (Filter.Eventually.of_forall fun x => ?_)).congr_fderiv ?_
      · simp [evalSDFOnRect, rectQuadPos]
      · apply ContinuousLinearMap.ext; intro v
        simp [rowCLM, J, sdfGradJac]
    · have h2 := hasFDerivAt_u_comp_rectVertex u q (g 2) (-1) 0 (by
        simpa [rectQuadPos, sub_eq_add_neg] using hu 2)
      refine (h2.congr_of_eventuallyEq (Filter.Eventually.of_forall fun x => ?_)).congr_fderiv ?_
      · simp [evalSDFOnRect, rectQuadPos, sub_eq_add_neg]
      · apply ContinuousLinearMap.ext; intro v
        simp [rowCLM, J, sdfGradJac]; ring
    · have h3 := hasFDerivAt_u_comp_rectVertex u q (g 3) (-1) α (by
        simpa [rectQuadPos, sub_eq_add_neg] using hu 3)
      refine (h3.congr_of_eventuallyEq (Filter.Eventually.of_forall fun x => ?_)).congr_fderiv ?_
      · simp [evalSDFOnRect, rectQuadPos, sub_eq_add_neg]
      · apply ContinuousLinearMap.ext; intro v
        simp [rowCLM, J, sdfGradJac]; ring
  refine hpi.congr_fderiv ?_
  apply ContinuousLinearMap.ext; intro v; ext k
  simp [rowCLM, J, matToCLM_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_four]

lemma hasFDerivAt_linfNorm_east {p : Pt2} (hp : |p.2| < p.1) :
    HasFDerivAt linfNorm (pt2GradCLM (1, 0)) p := by
  have hopen : IsOpen {x : Pt2 | |x.2| < x.1} :=
    isOpen_lt (continuous_abs.comp continuous_snd) continuous_fst
  have heq : linfNorm =ᶠ[nhds p] Prod.fst := by
    refine Filter.eventuallyEq_of_mem (hopen.mem_nhds hp) (fun x hx => ?_)
    have hx' : |x.2| < x.1 := hx
    have hx_pos : 0 < x.1 := lt_of_le_of_lt (abs_nonneg x.2) hx'
    simp only [linfNorm, abs_of_pos hx_pos, max_eq_left (le_of_lt hx')]
  have hf : HasFDerivAt Prod.fst (pt2GradCLM (1, 0)) p := by
    refine (ContinuousLinearMap.fst ℝ ℝ ℝ).hasFDerivAt.congr_fderiv ?_
    apply ContinuousLinearMap.ext; intro v; simp [pt2GradCLM]
  exact hf.congr_of_eventuallyEq heq

lemma hasFDerivAt_linfNorm_north {p : Pt2} (hp : |p.1| < p.2) :
    HasFDerivAt linfNorm (pt2GradCLM (0, 1)) p := by
  have hopen : IsOpen {x : Pt2 | |x.1| < x.2} :=
    isOpen_lt (continuous_abs.comp continuous_fst) continuous_snd
  have heq : linfNorm =ᶠ[nhds p] Prod.snd := by
    refine Filter.eventuallyEq_of_mem (hopen.mem_nhds hp) (fun x hx => ?_)
    have hx' : |x.1| < x.2 := hx
    have hx_pos : 0 < x.2 := lt_of_le_of_lt (abs_nonneg x.1) hx'
    simp only [linfNorm, abs_of_pos hx_pos, max_eq_right (le_of_lt hx')]
  have hf : HasFDerivAt Prod.snd (pt2GradCLM (0, 1)) p := by
    refine (ContinuousLinearMap.snd ℝ ℝ ℝ).hasFDerivAt.congr_fderiv ?_
    apply ContinuousLinearMap.ext; intro v; simp [pt2GradCLM]
  exact hf.congr_of_eventuallyEq heq

/-- **Theorem 9.2a (Exact Finite-Radius Duality Identity)**: `det DΨ_α = R · det L_α(g)`. -/
theorem det_sdfGradJac_eq_R_mul_det_rectChuckMat (α a R : ℝ) (g : Quad2) :
    (sdfGradJac α a R g).det = R * (rectChuckMat α g).det := by
  let D : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![1, -1, 1, -1]
  let B : Matrix (Fin 4) (Fin 4) ℝ :=
    !![ 1, 0,  0,                0;
        0, 1,  0,                0;
        0, 0, -Real.cos a,       R * Real.sin a;
        0, 0, -Real.sin a,      -R * Real.cos a ]
  have hfac : sdfGradJac α a R g = D * (rectChuckMat α g).transpose * B := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [sdfGradJac, D, B, rectChuckMat, Matrix.mul_apply, Matrix.diagonal, Matrix.transpose,
        Fin.sum_univ_four, Real.cos_sub, Real.sin_sub] <;> ring
  have hdetD : D.det = 1 := by
    simp [D, Matrix.det_diagonal, Fin.prod_univ_four]
  have hdetB : B.det = R := by
    rw [det_fin4_rect]
    simp only [B, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
      Matrix.cons_val_fin_one, Matrix.cons_val_one, Matrix.cons_val]
    linear_combination R * Real.cos_sq_add_sin_sq a
  rw [hfac, Matrix.det_mul, Matrix.det_mul, Matrix.det_transpose, hdetD, hdetB]; ring

/-- **Theorem 9.2b (Non-$C^1$ Angular Macro-Facet Witness on `linfNorm(x,y) = max(|x|, |y|)`)**:
For **EVERY** diagonal angle `α ∈ (0, π)`, at `q₀ = (1, 1, 1/2, -π/4 + α/2)`, all 4 jaw centers
sit strictly inside open flat facets of the sharp-cornered `ℓ∞` distance (`P₀, P₁` in East facet,
`P₂, P₃` in North facet), `evalSDFOnRect α linfNorm` has exact Fréchet derivative
`matToCLM (sdfGradJac α (-π/4 + α/2) (1/2) ![(1, 0), (1, 0), (0, 1), (0, 1)])`, and its Jacobian
determinant is **`2 sin²(α / 2) > 0`**! -/
theorem linf_macro_facet_nondegenerate {α : ℝ} (hα0 : 0 < α) (hαpi : α < Real.pi) :
    let Q := rectQuadPos α 1 1 (1 / 2) (-Real.pi / 4 + α / 2)
    (|(Q 0).2| < (Q 0).1 ∧ |(Q 1).2| < (Q 1).1) ∧
    (|(Q 2).1| < (Q 2).2 ∧ |(Q 3).1| < (Q 3).2) ∧
    HasFDerivAt (evalSDFOnRect α linfNorm)
      (matToCLM (sdfGradJac α (-Real.pi / 4 + α / 2) (1 / 2) ![(1, 0), (1, 0), (0, 1), (0, 1)]))
      ![1, 1, 1 / 2, -Real.pi / 4 + α / 2] ∧
    (sdfGradJac α (-Real.pi / 4 + α / 2) (1 / 2) ![(1, 0), (1, 0), (0, 1), (0, 1)]).det =
      2 * Real.sin (α / 2) ^ 2 ∧
    0 < 2 * Real.sin (α / 2) ^ 2 := by
  intro Q
  have hcos_pos : 0 < Real.cos (α / 2) := Real.cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩
  have hsin_pos : 0 < Real.sin (α / 2) := Real.sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  have hsin_le : Real.sin (α / 2) ≤ 1 := Real.sin_le_one _
  have hsqrt2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.2 (by norm_num)
  have hsqrt2_lt : Real.sqrt 2 < 2 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
  have hca : Real.cos (-Real.pi / 4 + α / 2) =
      (Real.sqrt 2 / 2) * (Real.cos (α / 2) + Real.sin (α / 2)) := by
    rw [show -Real.pi / 4 + α / 2 = α / 2 - Real.pi / 4 by ring,
      Real.cos_sub, Real.cos_pi_div_four, Real.sin_pi_div_four]; ring
  have hsa : Real.sin (-Real.pi / 4 + α / 2) =
      (Real.sqrt 2 / 2) * (Real.sin (α / 2) - Real.cos (α / 2)) := by
    rw [show -Real.pi / 4 + α / 2 = α / 2 - Real.pi / 4 by ring,
      Real.sin_sub, Real.cos_pi_div_four, Real.sin_pi_div_four]; ring
  have hca1 : Real.cos (-Real.pi / 4 + α / 2 - α) =
      (Real.sqrt 2 / 2) * (Real.cos (α / 2) - Real.sin (α / 2)) := by
    rw [show -Real.pi / 4 + α / 2 - α = -(α / 2 + Real.pi / 4) by ring,
      Real.cos_neg, Real.cos_add, Real.cos_pi_div_four, Real.sin_pi_div_four]; ring
  have hsa1 : Real.sin (-Real.pi / 4 + α / 2 - α) =
      -(Real.sqrt 2 / 2) * (Real.sin (α / 2) + Real.cos (α / 2)) := by
    rw [show -Real.pi / 4 + α / 2 - α = -(α / 2 + Real.pi / 4) by ring,
      Real.sin_neg, Real.sin_add, Real.cos_pi_div_four, Real.sin_pi_div_four]; ring
  have hdet :
      (sdfGradJac α (-Real.pi / 4 + α / 2) (1 / 2) ![(1, 0), (1, 0), (0, 1), (0, 1)]).det =
        2 * Real.sin (α / 2) ^ 2 := by
    rw [det_sdfGradJac_eq_R_mul_det_rectChuckMat]
    have hgrad : (![(1, 0), (1, 0), (0, 1), (0, 1)] : Quad2) =
        fun k => ((1 : ℝ) * Real.cos (![0, 0, Real.pi / 2, Real.pi / 2] k),
                  (1 : ℝ) * Real.sin (![0, 0, Real.pi / 2, Real.pi / 2] k)) := by
      ext k <;> fin_cases k <;> simp
    rw [hgrad, det_rectChuckMat_trig]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    rw [show (0 : ℝ) - Real.pi / 2 = -(Real.pi / 2) by ring,
        show (0 : ℝ) + Real.pi / 2 - 0 - Real.pi / 2 - α = -α by ring,
        Real.sin_neg, Real.cos_neg, Real.cos_neg, Real.sin_pi_div_two, Real.cos_pi_div_two]
    have hcd : Real.cos α = 1 - 2 * Real.sin (α / 2) ^ 2 := by
      have := Real.cos_two_mul (α / 2)
      rw [show 2 * (α / 2) = α by ring] at this
      linarith [Real.cos_sq_add_sin_sq (α / 2)]
    linarith
  have hQ0 : |(Q 0).2| < (Q 0).1 := by
    rw [abs_lt]; dsimp [Q, rectQuadPos]; rw [hca, hsa]; constructor <;> nlinarith
  have hQ1 : |(Q 1).2| < (Q 1).1 := by
    rw [abs_lt]; dsimp [Q, rectQuadPos]; rw [hca1, hsa1]; constructor <;> nlinarith
  have hQ2 : |(Q 2).1| < (Q 2).2 := by
    rw [abs_lt]; dsimp [Q, rectQuadPos]; rw [hca, hsa]; constructor <;> nlinarith
  have hQ3 : |(Q 3).1| < (Q 3).2 := by
    rw [abs_lt]; dsimp [Q, rectQuadPos]; rw [hca1, hsa1]; constructor <;> nlinarith
  have hfderiv : HasFDerivAt (evalSDFOnRect α linfNorm)
      (matToCLM (sdfGradJac α (-Real.pi / 4 + α / 2) (1 / 2) ![(1, 0), (1, 0), (0, 1), (0, 1)]))
      ![1, 1, 1 / 2, -Real.pi / 4 + α / 2] := by
    have h := hasFDerivAt_evalSDFOnRect α linfNorm ![1, 1, 1 / 2, -Real.pi / 4 + α / 2]
      ![(1, 0), (1, 0), (0, 1), (0, 1)] (fun k => by
        fin_cases k
        · exact hasFDerivAt_linfNorm_east hQ0
        · exact hasFDerivAt_linfNorm_east hQ1
        · exact hasFDerivAt_linfNorm_north hQ2
        · exact hasFDerivAt_linfNorm_north hQ3)
    simpa using h
  exact ⟨⟨hQ0, hQ1⟩, ⟨hQ2, hQ3⟩, hfderiv, hdet, by positivity⟩

/-! ### 3. Inverted 4D Picket-Fence on Minkowski / SDF Offset Levels `u(c) = R_tip` -/

/-- **Theorem 9.3a (Quantitative Banach Open-Cube Covering on `ℝ⁴`)**:
From `InvertedPicket.lean` Theorem 4.1 (`banach_surjective_open_cube`): covers every target `y`
with `2 C₀ ‖y - Ψ q₀‖ ≤ r₀`. -/
theorem sdf_open_cube_covering
    (Ψ : Vec 4 → Vec 4) (q₀ : Vec 4) (L : Vec 4 ≃L[ℝ] Vec 4)
    {C₀ r₀ lam : ℝ} (hC₀_nn : 0 ≤ C₀) (hr₀_nn : 0 ≤ r₀) (_hlam_nn : 0 ≤ lam)
    (hC₀ : ‖(L.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ C₀)
    (hLip : ∀ x y : Vec 4, ‖x‖ ≤ r₀ → ‖y‖ ≤ r₀ →
      ‖(Ψ (q₀ + x) - Ψ q₀ - L x) - (Ψ (q₀ + y) - Ψ q₀ - L y)‖ ≤ lam * ‖x - y‖)
    (h_contr : C₀ * lam ≤ 1 / 2)
    (y : Vec 4) (hy : 2 * C₀ * ‖y - Ψ q₀‖ ≤ r₀) :
    ∃ x : Vec 4, ‖x‖ ≤ 2 * C₀ * ‖y - Ψ q₀‖ ∧ Ψ (q₀ + x) = y ∧
      (∀ x' : Vec 4, ‖x'‖ ≤ r₀ → Ψ (q₀ + x') = y → x' = x) := by
  let E : Vec 4 → Vec 4 := fun x => Ψ (q₀ + x) - Ψ q₀ - L x
  have hE0 : E 0 = 0 := by simp [E]
  let G : Vec 4 → Vec 4 := fun x => L.symm ((y - Ψ q₀) - E x)
  have hfix_iff : ∀ x : Vec 4, G x = x ↔ Ψ (q₀ + x) = y := by
    intro x; constructor
    · intro hG
      have h1 : L x = (y - Ψ q₀) - E x := by simpa [G] using (congrArg L hG).symm
      have h2 : Ψ (q₀ + x) - Ψ q₀ = y - Ψ q₀ := by
        have hs : L x + E x = Ψ (q₀ + x) - Ψ q₀ := by simp only [E]; abel
        exact hs.symm.trans (eq_sub_iff_add_eq.1 h1)
      exact sub_left_inj.1 h2
    · intro hΨ
      change L.symm ((y - Ψ q₀) - E x) = x
      rw [show (y - Ψ q₀) - E x = L x by simp only [E, hΨ]; abel, L.symm_apply_apply]
  have hG_lip : ∀ x₁ x₂ : Vec 4, ‖x₁‖ ≤ r₀ → ‖x₂‖ ≤ r₀ →
      ‖G x₁ - G x₂‖ ≤ (1 / 2 : ℝ) * ‖x₁ - x₂‖ := by
    intro x₁ x₂ hx₁ hx₂
    have hsub : G x₁ - G x₂ = -(L.symm (E x₁ - E x₂)) := by
      simp only [G]; rw [← map_sub, ← map_neg]; congr 1; abel
    rw [hsub, norm_neg]
    calc ‖L.symm (E x₁ - E x₂)‖
        ≤ ‖(L.symm : Vec 4 →L[ℝ] Vec 4)‖ * ‖E x₁ - E x₂‖ := ContinuousLinearMap.le_opNorm _ _
      _ ≤ C₀ * (lam * ‖x₁ - x₂‖) :=
          mul_le_mul hC₀ (hLip x₁ x₂ hx₁ hx₂) (norm_nonneg _) hC₀_nn
      _ = (C₀ * lam) * ‖x₁ - x₂‖ := by ring
      _ ≤ (1 / 2 : ℝ) * ‖x₁ - x₂‖ := mul_le_mul_of_nonneg_right h_contr (norm_nonneg _)
  have hG0 : ‖G 0‖ ≤ C₀ * ‖y - Ψ q₀‖ := by
    simp only [G, hE0, sub_zero]
    exact (ContinuousLinearMap.le_opNorm _ _).trans
      (mul_le_mul_of_nonneg_right hC₀ (norm_nonneg _))
  have hG_mem : ∀ x : Vec 4, ‖x‖ ≤ r₀ → ‖G x‖ ≤ (1 / 2 : ℝ) * ‖x‖ + C₀ * ‖y - Ψ q₀‖ := by
    intro x hx
    have hdiff := hG_lip x 0 hx (by simpa using hr₀_nn)
    simp only [sub_zero] at hdiff
    calc ‖G x‖ = ‖(G x - G 0) + G 0‖ := by abel_nf
      _ ≤ ‖G x - G 0‖ + ‖G 0‖ := norm_add_le _ _
      _ ≤ (1 / 2 : ℝ) * ‖x‖ + C₀ * ‖y - Ψ q₀‖ := add_le_add hdiff hG0
  have hG_maps : ∀ x : Vec 4, ‖x‖ ≤ r₀ → ‖G x‖ ≤ r₀ := fun x hx => by
    linarith [hG_mem x hx]
  let Ball := Metric.closedBall (0 : Vec 4) r₀
  have : CompleteSpace Ball := Metric.isClosed_closedBall.completeSpace_coe
  have hB_mem : ∀ u : Ball, ‖u.1‖ ≤ r₀ := fun u => by
    have hu : u.1 ∈ Metric.closedBall (0 : Vec 4) r₀ := u.2
    rwa [Metric.mem_closedBall, dist_zero_right] at hu
  let GB : Ball → Ball := fun u => ⟨G u.1, by
    change G u.1 ∈ Metric.closedBall (0 : Vec 4) r₀
    rw [Metric.mem_closedBall, dist_zero_right]
    exact hG_maps u.1 (hB_mem u)⟩
  let K : NNReal := ⟨1 / 2, by norm_num⟩
  have hGB_contr : ContractingWith K GB := by
    refine ⟨by change (1 / 2 : ℝ) < 1; norm_num, LipschitzWith.of_dist_le_mul (fun u v => ?_)⟩
    change dist (G u.1) (G v.1) ≤ (1 / 2 : ℝ) * dist u.1 v.1
    rw [dist_eq_norm, dist_eq_norm]
    exact hG_lip u.1 v.1 (hB_mem u) (hB_mem v)
  let u0 : Ball := ⟨0, by simp [Ball, Metric.mem_closedBall, hr₀_nn]⟩
  have : Nonempty Ball := ⟨u0⟩
  obtain ⟨u_star, hu_fix, _, _⟩ := hGB_contr.exists_fixedPoint u0 (edist_ne_top _ _)
  have hx_eq : G u_star.1 = u_star.1 := congrArg Subtype.val hu_fix
  have hnorm_u : ‖u_star.1‖ ≤ 2 * C₀ * ‖y - Ψ q₀‖ := by
    have hm := hG_mem u_star.1 (hB_mem u_star)
    rw [hx_eq] at hm; linarith
  refine ⟨u_star.1, hnorm_u, (hfix_iff u_star.1).1 hx_eq, ?_⟩
  intro x' hx' hΨx'
  let ux' : Ball := ⟨x', by
    change x' ∈ Metric.closedBall (0 : Vec 4) r₀
    rwa [Metric.mem_closedBall, dist_zero_right]⟩
  have hux'_fix : Function.IsFixedPt GB ux' := Subtype.ext ((hfix_iff x').2 hΨx')
  exact congrArg Subtype.val
    ((hGB_contr.fixedPoint_unique hux'_fix).trans (hGB_contr.fixedPoint_unique hu_fix).symm)

/-- **Theorem 9.3b (Non-Smooth Perturbed Rectangular 4-Jaw SDF Offset Grasp)**:
Given a nominal SDF `u : Pt2 → ℝ` and ANY **possibly nowhere-differentiable Lipschitz**
perturbation `ũ = u + δu` (`‖Ψ_ũ(q₀) - Ψ_u(q₀)‖ ≤ η₀`, remainder Lipschitz `lam_δ`), solves
`ũ(Q*_k) = R_tip` simultaneously for all 4 centers of a non-degenerate rectangular 4-jaw gripper
(`rectChuckOp α Q* = 0`, all 4 centers pairwise distinct for `α ∈ (0, π)`!)! -/
theorem sdf_inverted_picket_perturbed
    (α R_tip : ℝ) (u u_tilde : Pt2 → ℝ) (q₀ : Vec 4) (L : Vec 4 ≃L[ℝ] Vec 4)
    {C₀ r₀ lam lam_δ η₀ : ℝ}
    (hC₀_nn : 0 ≤ C₀) (hr₀_nn : 0 ≤ r₀) (hlam_nn : 0 ≤ lam) (hlamδ_nn : 0 ≤ lam_δ)
    (hR₀ : r₀ < q₀ 2)
    (hC₀ : ‖(L.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ C₀)
    (hLip : ∀ x y : Vec 4, ‖x‖ ≤ r₀ → ‖y‖ ≤ r₀ →
      ‖(evalSDFOnRect α u (q₀ + x) - evalSDFOnRect α u q₀ - L x) -
       (evalSDFOnRect α u (q₀ + y) - evalSDFOnRect α u q₀ - L y)‖ ≤ lam * ‖x - y‖)
    (hδ0 : ‖evalSDFOnRect α u_tilde q₀ - evalSDFOnRect α u q₀‖ ≤ η₀)
    (hδLip : ∀ x y : Vec 4, ‖x‖ ≤ r₀ → ‖y‖ ≤ r₀ →
      ‖(evalSDFOnRect α u_tilde (q₀ + x) - evalSDFOnRect α u (q₀ + x)) -
       (evalSDFOnRect α u_tilde (q₀ + y) - evalSDFOnRect α u (q₀ + y))‖ ≤ lam_δ * ‖x - y‖)
    (h_contr : C₀ * (lam + lam_δ) ≤ 1 / 2)
    (htarget : 2 * C₀ * (‖(fun _ : Fin 4 => R_tip) - evalSDFOnRect α u q₀‖ + η₀) ≤ r₀) :
    ∃ q : Vec 4,
      ‖q - q₀‖ ≤ r₀ ∧
      0 < q 2 ∧
      rectChuckOp α (rectQuadPos α (q 0) (q 1) (q 2) (q 3)) = 0 ∧
      ((0 < α ∧ α < Real.pi) → Function.Injective (rectQuadPos α (q 0) (q 1) (q 2) (q 3))) ∧
      (∀ k : Fin 4, u_tilde (rectQuadPos α (q 0) (q 1) (q 2) (q 3) k) = R_tip) ∧
      (∀ q' : Vec 4, ‖q' - q₀‖ ≤ r₀ →
        (∀ k : Fin 4, u_tilde (rectQuadPos α (q' 0) (q' 1) (q' 2) (q' 3) k) = R_tip) →
        q' = q) := by
  have hLip_t : ∀ x y : Vec 4, ‖x‖ ≤ r₀ → ‖y‖ ≤ r₀ →
      ‖(evalSDFOnRect α u_tilde (q₀ + x) - evalSDFOnRect α u_tilde q₀ - L x) -
       (evalSDFOnRect α u_tilde (q₀ + y) - evalSDFOnRect α u_tilde q₀ - L y)‖ ≤
        (lam + lam_δ) * ‖x - y‖ := by
    intro x y hx hy
    have hsplit :
        (evalSDFOnRect α u_tilde (q₀ + x) - evalSDFOnRect α u_tilde q₀ - L x) -
        (evalSDFOnRect α u_tilde (q₀ + y) - evalSDFOnRect α u_tilde q₀ - L y) =
        ((evalSDFOnRect α u (q₀ + x) - evalSDFOnRect α u q₀ - L x) -
         (evalSDFOnRect α u (q₀ + y) - evalSDFOnRect α u q₀ - L y)) +
        ((evalSDFOnRect α u_tilde (q₀ + x) - evalSDFOnRect α u (q₀ + x)) -
         (evalSDFOnRect α u_tilde (q₀ + y) - evalSDFOnRect α u (q₀ + y))) := by abel
    rw [hsplit]
    calc ‖_ + _‖ ≤ ‖_‖ + ‖_‖ := norm_add_le _ _
      _ ≤ lam * ‖x - y‖ + lam_δ * ‖x - y‖ := add_le_add (hLip x y hx hy) (hδLip x y hx hy)
      _ = (lam + lam_δ) * ‖x - y‖ := by ring
  have hy_t : 2 * C₀ * ‖(fun _ : Fin 4 => R_tip) - evalSDFOnRect α u_tilde q₀‖ ≤ r₀ := by
    have htri : ‖(fun _ : Fin 4 => R_tip) - evalSDFOnRect α u_tilde q₀‖ ≤
        ‖(fun _ : Fin 4 => R_tip) - evalSDFOnRect α u q₀‖ + η₀ := by
      have heq : (fun _ : Fin 4 => R_tip) - evalSDFOnRect α u_tilde q₀ =
          ((fun _ : Fin 4 => R_tip) - evalSDFOnRect α u q₀) -
          (evalSDFOnRect α u_tilde q₀ - evalSDFOnRect α u q₀) := by abel
      rw [heq]; exact (norm_sub_le _ _).trans (add_le_add le_rfl hδ0)
    exact (mul_le_mul_of_nonneg_left htri (by positivity)).trans htarget
  obtain ⟨x, hx_norm, hx_sol, hx_uniq⟩ := sdf_open_cube_covering (evalSDFOnRect α u_tilde) q₀ L
    hC₀_nn hr₀_nn (add_nonneg hlam_nn hlamδ_nn) hC₀ hLip_t h_contr (fun _ => R_tip) hy_t
  have hx_le : ‖x‖ ≤ r₀ := hx_norm.trans hy_t
  have hq2 : 0 < (q₀ + x) 2 := by
    have : |x 2| ≤ r₀ := by simpa [Real.norm_eq_abs] using (norm_le_pi_norm x 2).trans hx_le
    simp only [Pi.add_apply]; linarith [(abs_le.1 this).1]
  refine ⟨q₀ + x, by rw [add_sub_cancel_left]; exact hx_le, hq2,
    rectChuckOp_rectQuadPos α _ _ _ _,
    fun ⟨h0, hp⟩ => rectQuadPos_injective hq2 h0 hp,
    fun k => congrFun hx_sol k, ?_⟩
  intro q' hq' hsol'
  have hx' : q' - q₀ = x := hx_uniq (q' - q₀) hq' (by
    ext k; simpa [evalSDFOnRect, add_sub_cancel] using hsol' k)
  calc q' = q₀ + (q' - q₀) := (add_sub_cancel q₀ q').symm
    _ = q₀ + x := by rw [hx']

/-! ### 4. Deep Narrow-Crevice Minkowski Bridging Lemma -/

/-- **Theorem 9.4 (Deep Narrow-Crevice Bridging by `B_{R_tip}`)**:
Let a flat baseline wall `{ (x, 0) : |x| ≥ w/2 }` have a crevice/cavity of mouth width
`0 ≤ w < 2 R_tip` and **ARBITRARY depth `D ∈ (0, ∞)`** (e.g., `D = 0.40` or `D = 1000`!).
For EVERY ball center `c = (c_x, c_y)` above the baseline (`c_y ≥ 0`) that avoids the exterior
wall `{ (x, 0) : |x| ≥ w/2 }`, EVERY point `q = (q_x, q_y)` deeper than the sagitta
`s_sag = R_tip - √(R_tip² - (w/2)²)` (`q_y < -s_sag`) satisfies **`‖c - q‖₂² > R_tip²`**.
Hence modifying/carving arbitrarily rough geometry below depth `s_sag` leaves the outer Minkowski
non-penetration set `{ c : c_y ≥ 0 ∧ ∀ q ∈ Ω, ‖c - q‖₂ ≥ R_tip }` **identically unchanged**! -/
theorem minkowski_valley_bridging
    {R_tip w : ℝ} (hRtip : 0 < R_tip) (hw0 : 0 ≤ w) (hw : w < 2 * R_tip)
    {c q : Pt2} (hcy : 0 ≤ c.2)
    (hwall : ∀ x : ℝ, w / 2 ≤ |x| → R_tip ^ 2 ≤ (c.1 - x) ^ 2 + c.2 ^ 2)
    (hdeep : q.2 < -(R_tip - Real.sqrt (R_tip ^ 2 - (w / 2) ^ 2))) :
    R_tip ^ 2 < (c.1 - q.1) ^ 2 + (c.2 - q.2) ^ 2 := by
  have hrad_pos : 0 < R_tip ^ 2 - (w / 2) ^ 2 := by nlinarith
  have hsqrt_nn : 0 ≤ Real.sqrt (R_tip ^ 2 - (w / 2) ^ 2) := Real.sqrt_nonneg _
  have hcy_ge : Real.sqrt (R_tip ^ 2 - (w / 2) ^ 2) ≤ c.2 := by
    by_cases hmid : |c.1| ≤ w / 2
    · have hrim : R_tip ^ 2 - (w / 2) ^ 2 ≤ c.2 ^ 2 := by
        by_cases hpos : 0 ≤ c.1
        · have hb := hwall (w / 2) (by rw [abs_of_nonneg (by linarith)])
          have h1 : (c.1 - w / 2) ^ 2 ≤ (w / 2) ^ 2 := by
            have := (abs_le.1 hmid).2; nlinarith
          linarith
        · have ha := hwall (-(w / 2)) (by rw [abs_neg, abs_of_nonneg (by linarith)])
          have h1 : (c.1 - (-(w / 2))) ^ 2 ≤ (w / 2) ^ 2 := by
            have := (abs_le.1 hmid).1; nlinarith
          linarith
      exact Real.sqrt_le_iff.2 ⟨hcy, hrim⟩
    · have hge := hwall c.1 (le_of_not_ge hmid)
      have hc2 : R_tip ^ 2 ≤ c.2 ^ 2 := by linarith
      have hcyR : R_tip ≤ c.2 := by nlinarith
      have hsle : Real.sqrt (R_tip ^ 2 - (w / 2) ^ 2) ≤ R_tip :=
        Real.sqrt_le_iff.2 ⟨le_of_lt hRtip, by nlinarith⟩
      exact hsle.trans hcyR
  have hdy : R_tip < c.2 - q.2 := by linarith
  nlinarith [sq_nonneg (c.1 - q.1)]

/-! ### 5. Exact 3-Cosine Walsh–Hadamard Rigidity Identity (Theorem 2 of Spiral-Wave Paper) -/

/-- Complex bilinear finite-radius rigidity polynomial `P_α(w₀, w₁, w₂, w₃)` in double-angle
directors `w_k = e^{2iθ_k}` (`A = e^{iα}`). -/
noncomputable def polyRigidityRect (α : ℝ) (w : Fin 4 → ℂ) : ℂ :=
  let A : ℂ := Complex.exp (Complex.I * (α : ℂ))
  (A - 1) ^ 2 * (w 0 * w 1 + w 2 * w 3) +
  (A + 1) ^ 2 * (w 0 * w 3 + w 1 * w 2) -
  4 * (w 0 * w 2 + A ^ 2 * w 1 * w 3)

/-- Real balanced 3-cosine Walsh–Hadamard invariant `P̃_α(θ)`. -/
noncomputable def walshPTilde (α : ℝ) (θ : Fin 4 → ℝ) : ℝ :=
  8 * Real.cos (α / 2) ^ 2 * Real.cos (θ 0 - θ 1 - θ 2 + θ 3) -
  8 * Real.sin (α / 2) ^ 2 * Real.cos (θ 0 + θ 1 - θ 2 - θ 3) -
  8 * Real.cos (θ 0 - θ 1 + θ 2 - θ 3 - α)

/-- **Theorem 9.5a (Exact 3-Cosine Walsh–Hadamard Identity)**:
`e^{-i(θ₀+θ₁+θ₂+θ₃+α)} P_α(e^{2iθ₀}, ..., e^{2iθ₃}) = P̃_α(θ) ∈ ℝ`!
Because each cosine carries a balanced sign pattern `±1 ±1 ±1 ±1` with sum `0`, ANY i.i.d.
angular noise `δ_k ~ μ` (even skewed or heavy-tailed Cauchy!) preserves the expectation up to the
positive damping factor `|φ_μ(1)|⁴` (Theorem 2 of `Spiral-Wave-Rigidity-Prototype`). -/
theorem walsh_hadamard_three_cosine_P_alpha (α : ℝ) (θ : Fin 4 → ℝ) :
    Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 + α : ℝ) : ℂ))) *
      polyRigidityRect α (fun k => Complex.exp (2 * Complex.I * (θ k : ℂ))) =
      (walshPTilde α θ : ℂ) := by
  have hcos : ∀ x : ℝ, (Real.cos x : ℂ) =
      (Complex.exp (Complex.I * (x : ℂ)) + Complex.exp (-(Complex.I * (x : ℂ)))) / 2 := by
    intro x
    rw [Complex.ofReal_cos, Complex.cos]
    exact congrArg (· / 2) (congrArg₂ (· + ·)
      (congrArg Complex.exp (by ring)) (congrArg Complex.exp (by ring)))
  have hsin : ∀ x : ℝ, (Real.sin x : ℂ) =
      (Complex.exp (Complex.I * (x : ℂ)) - Complex.exp (-(Complex.I * (x : ℂ)))) / (2 * Complex.I) := by
    intro x
    rw [Complex.ofReal_sin, Complex.sin]
    have h1 : (x : ℂ) * Complex.I = Complex.I * (x : ℂ) := mul_comm _ _
    have h2 : -(x : ℂ) * Complex.I = -(Complex.I * (x : ℂ)) := by ring
    rw [h1, h2]
    field_simp [Complex.I_ne_zero]
    rw [show Complex.I ^ 2 = -1 from Complex.I_sq]; ring
  have hhalf_c : (4 * (Real.cos (α / 2) : ℂ) ^ 2) =
      (Complex.exp (Complex.I * (α : ℂ)) + 1) ^ 2 *
        Complex.exp (-(Complex.I * (α : ℂ))) := by
    rw [hcos (α / 2)]
    set eh := Complex.exp (Complex.I * ((α / 2 : ℝ) : ℂ))
    have hA : Complex.exp (Complex.I * (α : ℂ)) = eh * eh := by
      rw [← Complex.exp_add]; exact congrArg Complex.exp (by push_cast; ring)
    have hAm : Complex.exp (-(Complex.I * (α : ℂ))) = (eh * eh)⁻¹ := by
      rw [Complex.exp_neg, hA]
    have hem : Complex.exp (-(Complex.I * ((α / 2 : ℝ) : ℂ))) = eh⁻¹ := Complex.exp_neg _
    rw [hA, hAm, hem]
    have heh : eh ≠ 0 := Complex.exp_ne_zero _
    field_simp [heh]; ring
  have hhalf_s : -(4 * (Real.sin (α / 2) : ℂ) ^ 2) =
      (Complex.exp (Complex.I * (α : ℂ)) - 1) ^ 2 *
        Complex.exp (-(Complex.I * (α : ℂ))) := by
    rw [hsin (α / 2)]
    set eh := Complex.exp (Complex.I * ((α / 2 : ℝ) : ℂ))
    have hA : Complex.exp (Complex.I * (α : ℂ)) = eh * eh := by
      rw [← Complex.exp_add]; exact congrArg Complex.exp (by push_cast; ring)
    have hAm : Complex.exp (-(Complex.I * (α : ℂ))) = (eh * eh)⁻¹ := by
      rw [Complex.exp_neg, hA]
    have hem : Complex.exp (-(Complex.I * ((α / 2 : ℝ) : ℂ))) = eh⁻¹ := Complex.exp_neg _
    rw [hA, hAm, hem]
    have heh : eh ≠ 0 := Complex.exp_ne_zero _
    field_simp [heh, Complex.I_ne_zero]
    rw [show Complex.I ^ 2 = -1 from Complex.I_sq]; ring
  have hsplit : Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 + α : ℝ) : ℂ))) =
      Complex.exp (-(Complex.I * (α : ℂ))) *
      Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 : ℝ) : ℂ))) := by
    rw [← Complex.exp_add]; exact congrArg Complex.exp (by push_cast; ring)
  have hterm1 :
      Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 + α : ℝ) : ℂ))) *
        ((Complex.exp (Complex.I * (α : ℂ)) - 1) ^ 2 *
          (Complex.exp (2 * Complex.I * (θ 0 : ℂ)) * Complex.exp (2 * Complex.I * (θ 1 : ℂ)) +
           Complex.exp (2 * Complex.I * (θ 2 : ℂ)) * Complex.exp (2 * Complex.I * (θ 3 : ℂ)))) =
      -(8 * (Real.sin (α / 2) : ℂ) ^ 2 * (Real.cos (θ 0 + θ 1 - θ 2 - θ 3) : ℂ)) := by
    have hsum : Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 : ℝ) : ℂ))) *
        (Complex.exp (2 * Complex.I * (θ 0 : ℂ)) * Complex.exp (2 * Complex.I * (θ 1 : ℂ)) +
         Complex.exp (2 * Complex.I * (θ 2 : ℂ)) * Complex.exp (2 * Complex.I * (θ 3 : ℂ))) =
        2 * (Real.cos (θ 0 + θ 1 - θ 2 - θ 3) : ℂ) := by
      rw [hcos, mul_div_cancel₀ _ (by norm_num : (2 : ℂ) ≠ 0), mul_add]
      refine congrArg₂ (· + ·) ?_ ?_
      · rw [← Complex.exp_add, ← Complex.exp_add]; exact congrArg Complex.exp (by push_cast; ring)
      · rw [← Complex.exp_add, ← Complex.exp_add]; exact congrArg Complex.exp (by push_cast; ring)
    calc _ = ((Complex.exp (Complex.I * (α : ℂ)) - 1) ^ 2 * Complex.exp (-(Complex.I * (α : ℂ)))) *
              (Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 : ℝ) : ℂ))) *
                (Complex.exp (2 * Complex.I * (θ 0 : ℂ)) * Complex.exp (2 * Complex.I * (θ 1 : ℂ)) +
                 Complex.exp (2 * Complex.I * (θ 2 : ℂ)) * Complex.exp (2 * Complex.I * (θ 3 : ℂ)))) := by
            rw [hsplit]; ring
      _ = -(4 * (Real.sin (α / 2) : ℂ) ^ 2) * (2 * (Real.cos (θ 0 + θ 1 - θ 2 - θ 3) : ℂ)) := by
            rw [← hhalf_s, hsum]
      _ = _ := by ring
  have hterm2 :
      Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 + α : ℝ) : ℂ))) *
        ((Complex.exp (Complex.I * (α : ℂ)) + 1) ^ 2 *
          (Complex.exp (2 * Complex.I * (θ 0 : ℂ)) * Complex.exp (2 * Complex.I * (θ 3 : ℂ)) +
           Complex.exp (2 * Complex.I * (θ 1 : ℂ)) * Complex.exp (2 * Complex.I * (θ 2 : ℂ)))) =
      8 * (Real.cos (α / 2) : ℂ) ^ 2 * (Real.cos (θ 0 - θ 1 - θ 2 + θ 3) : ℂ) := by
    have hsum : Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 : ℝ) : ℂ))) *
        (Complex.exp (2 * Complex.I * (θ 0 : ℂ)) * Complex.exp (2 * Complex.I * (θ 3 : ℂ)) +
         Complex.exp (2 * Complex.I * (θ 1 : ℂ)) * Complex.exp (2 * Complex.I * (θ 2 : ℂ))) =
        2 * (Real.cos (θ 0 - θ 1 - θ 2 + θ 3) : ℂ) := by
      rw [hcos, mul_div_cancel₀ _ (by norm_num : (2 : ℂ) ≠ 0), mul_add]
      refine congrArg₂ (· + ·) ?_ ?_
      · rw [← Complex.exp_add, ← Complex.exp_add]; exact congrArg Complex.exp (by push_cast; ring)
      · rw [← Complex.exp_add, ← Complex.exp_add]; exact congrArg Complex.exp (by push_cast; ring)
    calc _ = ((Complex.exp (Complex.I * (α : ℂ)) + 1) ^ 2 * Complex.exp (-(Complex.I * (α : ℂ)))) *
              (Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 : ℝ) : ℂ))) *
                (Complex.exp (2 * Complex.I * (θ 0 : ℂ)) * Complex.exp (2 * Complex.I * (θ 3 : ℂ)) +
                 Complex.exp (2 * Complex.I * (θ 1 : ℂ)) * Complex.exp (2 * Complex.I * (θ 2 : ℂ)))) := by
            rw [hsplit]; ring
      _ = (4 * (Real.cos (α / 2) : ℂ) ^ 2) * (2 * (Real.cos (θ 0 - θ 1 - θ 2 + θ 3) : ℂ)) := by
            rw [← hhalf_c, hsum]
      _ = _ := by ring
  have hterm3 :
      Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 + α : ℝ) : ℂ))) *
        (4 * (Complex.exp (2 * Complex.I * (θ 0 : ℂ)) * Complex.exp (2 * Complex.I * (θ 2 : ℂ)) +
          Complex.exp (Complex.I * (α : ℂ)) ^ 2 *
            Complex.exp (2 * Complex.I * (θ 1 : ℂ)) * Complex.exp (2 * Complex.I * (θ 3 : ℂ)))) =
      8 * (Real.cos (θ 0 - θ 1 + θ 2 - θ 3 - α) : ℂ) := by
    rw [hcos]
    have hsum :
        Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 + α : ℝ) : ℂ))) *
          (Complex.exp (2 * Complex.I * (θ 0 : ℂ)) * Complex.exp (2 * Complex.I * (θ 2 : ℂ)) +
           Complex.exp (Complex.I * (α : ℂ)) ^ 2 *
             Complex.exp (2 * Complex.I * (θ 1 : ℂ)) * Complex.exp (2 * Complex.I * (θ 3 : ℂ))) =
        Complex.exp (Complex.I * ((θ 0 - θ 1 + θ 2 - θ 3 - α : ℝ) : ℂ)) +
        Complex.exp (-(Complex.I * ((θ 0 - θ 1 + θ 2 - θ 3 - α : ℝ) : ℂ))) := by
      rw [mul_add, sq]
      refine congrArg₂ (· + ·) ?_ ?_
      · rw [← Complex.exp_add, ← Complex.exp_add]; exact congrArg Complex.exp (by push_cast; ring)
      · rw [← Complex.exp_add, ← Complex.exp_add, ← Complex.exp_add, ← Complex.exp_add]
        exact congrArg Complex.exp (by push_cast; ring)
    calc _ = 4 * (Complex.exp (-(Complex.I * ((θ 0 + θ 1 + θ 2 + θ 3 + α : ℝ) : ℂ))) *
                (Complex.exp (2 * Complex.I * (θ 0 : ℂ)) * Complex.exp (2 * Complex.I * (θ 2 : ℂ)) +
                 Complex.exp (Complex.I * (α : ℂ)) ^ 2 *
                   Complex.exp (2 * Complex.I * (θ 1 : ℂ)) * Complex.exp (2 * Complex.I * (θ 3 : ℂ)))) := by ring
      _ = 4 * (Complex.exp (Complex.I * ((θ 0 - θ 1 + θ 2 - θ 3 - α : ℝ) : ℂ)) +
               Complex.exp (-(Complex.I * ((θ 0 - θ 1 + θ 2 - θ 3 - α : ℝ) : ℂ)))) := by rw [hsum]
      _ = _ := by ring
  unfold polyRigidityRect walshPTilde
  dsimp only
  rw [mul_sub, mul_add, hterm1, hterm2, hterm3]
  simp only [Complex.ofReal_sub, Complex.ofReal_mul, Complex.ofReal_pow, Complex.ofReal_ofNat]
  ring

/-- **Theorem 9.5b (Sharp Global Boundedness `|P̃_α(θ)| ≤ 16`)**:
Unlike curvature `|κ| → ∞` at sharp corners or zero-gradient ridges, `P̃_α` is globally bounded
by `16` across all `α, θ`! -/
theorem abs_walshPTilde_le_16 (α : ℝ) (θ : Fin 4 → ℝ) :
    |walshPTilde α θ| ≤ 16 := by
  unfold walshPTilde
  have h1 := Real.abs_cos_le_one (θ 0 - θ 1 - θ 2 + θ 3)
  have h2 := Real.abs_cos_le_one (θ 0 + θ 1 - θ 2 - θ 3)
  have h3 := Real.abs_cos_le_one (θ 0 - θ 1 + θ 2 - θ 3 - α)
  have hc := Real.cos_sq_add_sin_sq (α / 2)
  have ha1 : |8 * Real.cos (α / 2) ^ 2 * Real.cos (θ 0 - θ 1 - θ 2 + θ 3)| ≤
      8 * Real.cos (α / 2) ^ 2 := by
    rw [abs_mul, abs_of_nonneg (by positivity)]
    exact mul_le_of_le_one_right (by positivity) h1
  have ha2 : |8 * Real.sin (α / 2) ^ 2 * Real.cos (θ 0 + θ 1 - θ 2 - θ 3)| ≤
      8 * Real.sin (α / 2) ^ 2 := by
    rw [abs_mul, abs_of_nonneg (by positivity)]
    exact mul_le_of_le_one_right (by positivity) h2
  have ha3 : |8 * Real.cos (θ 0 - θ 1 + θ 2 - θ 3 - α)| ≤ 8 := by
    rw [abs_mul, abs_of_nonneg (by norm_num)]
    exact mul_le_of_le_one_right (by norm_num) h3
  have ht1 := abs_sub
    (8 * Real.cos (α / 2) ^ 2 * Real.cos (θ 0 - θ 1 - θ 2 + θ 3) -
     8 * Real.sin (α / 2) ^ 2 * Real.cos (θ 0 + θ 1 - θ 2 - θ 3))
    (8 * Real.cos (θ 0 - θ 1 + θ 2 - θ 3 - α))
  have ht2 := abs_sub
    (8 * Real.cos (α / 2) ^ 2 * Real.cos (θ 0 - θ 1 - θ 2 + θ 3))
    (8 * Real.sin (α / 2) ^ 2 * Real.cos (θ 0 + θ 1 - θ 2 - θ 3))
  linarith

/-- Sharpness of Theorem 9.5b: `|walshPTilde α θ| = 16` is attained at `α = 0, θ = (0, π/2, 0, π/2)`. -/
theorem walshPTilde_sharp :
    walshPTilde 0 ![0, Real.pi / 2, 0, Real.pi / 2] = 16 := by
  unfold walshPTilde
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val,
    zero_div, Real.cos_zero, Real.sin_zero]
  rw [show (0 : ℝ) - Real.pi / 2 - 0 + Real.pi / 2 = 0 by ring,
      show (0 : ℝ) - Real.pi / 2 + 0 - Real.pi / 2 - 0 = -Real.pi by ring,
      Real.cos_zero, Real.cos_neg, Real.cos_pi]
  norm_num

/-! ### 6. Benchmark 10: Rectangular 4-Jaw SDF Offset Grasp on Perturbed Non-$C^1$ `ℓ∞` Facets -/

/-- Exact rational Jacobian matrix of `evalSDFOnRect (π/2) linfNorm` at
`q₀ = (1, 1, 1/2, 0)` where `P₀ = (3/2, 1), P₁ = (1, 1/2), P₂ = (1/2, 1), P₃ = (1, 3/2)` lie
strictly inside open `ℓ∞` facets (`g = [(1,0), (1,0), (0,1), (0,1)]`), with `det = 1`! -/
def bm10_JQ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![ 1, 0,  1,  0;
      1, 0,  0,  1 / 2;
      0, 1,  0, -1 / 2;
      0, 1,  1,  0 ]

/-- Exact inverse `bm10_BQ` (`bm10_JQ * bm10_BQ = 1`, `‖bm10_BQ‖_∞ = 4`!). -/
def bm10_BQ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![ 1 / 2,  1 / 2,  1 / 2, -1 / 2;
     -1 / 2,  1 / 2,  1 / 2,  1 / 2;
      1 / 2, -1 / 2, -1 / 2,  1 / 2;
     -1,      1,     -1,      1 ]

/-- **Benchmark 10 (Certified Non-$C^1$ `ℓ∞` Facet Jacobian & Exact Rational Inverse)**:
Packages exact matrix inversion (`bm10_JQ * bm10_BQ = 1`), exact determinant (`det bm10_JQ = 1`),
exact operator norm (`‖bm10_BQ‖_∞ = 4`), the Fréchet derivative of `evalSDFOnRect (π/2) linfNorm`
at `q₀ = (1, 1, 1/2, 0)` (where `evalSDFOnRect = (3/2, 1, 1, 3/2)`), and strict `ℓ∞`-facet
Fréchet differentiability and Jacobian positivity `det DΨ_α > 0` across all `α ∈ (0, π)`. -/
theorem benchmark10_rect_sdf_offset_grasp :
    bm10_JQ * bm10_BQ = 1 ∧
    bm10_BQ * bm10_JQ = 1 ∧
    bm10_JQ.det = 1 ∧
    (∀ r : Fin 4, ∑ k : Fin 4, |bm10_BQ r k| ≤ 4) ∧
    (∃ r : Fin 4, ∑ k : Fin 4, |bm10_BQ r k| = 4) ∧
    bm10_JQ.map (Rat.cast : ℚ → ℝ) =
      sdfGradJac (Real.pi / 2) 0 (1 / 2) ![(1, 0), (1, 0), (0, 1), (0, 1)] ∧
    HasFDerivAt (evalSDFOnRect (Real.pi / 2) linfNorm)
      (matToCLM (bm10_JQ.map (Rat.cast : ℚ → ℝ))) ![1, 1, 1 / 2, 0] ∧
    evalSDFOnRect (Real.pi / 2) linfNorm ![1, 1, 1 / 2, 0] = ![3 / 2, 1, 1, 3 / 2] ∧
    (∀ {α : ℝ}, 0 < α → α < Real.pi →
      HasFDerivAt (evalSDFOnRect α linfNorm)
        (matToCLM (sdfGradJac α (-Real.pi / 4 + α / 2) (1 / 2) ![(1, 0), (1, 0), (0, 1), (0, 1)]))
        ![1, 1, 1 / 2, -Real.pi / 4 + α / 2] ∧
      0 < (sdfGradJac α (-Real.pi / 4 + α / 2) (1 / 2)
        ![(1, 0), (1, 0), (0, 1), (0, 1)]).det) := by
  have hJQ_eq : bm10_JQ.map (Rat.cast : ℚ → ℝ) =
      sdfGradJac (Real.pi / 2) 0 (1 / 2) ![(1, 0), (1, 0), (0, 1), (0, 1)] := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [bm10_JQ, sdfGradJac, Real.cos_zero, Real.sin_zero, Real.cos_neg, Real.sin_neg,
        Real.cos_pi_div_two, Real.sin_pi_div_two, neg_div, one_div]
  have hpi2 : (0 : ℝ) < Real.pi / 2 ∧ Real.pi / 2 < Real.pi := by
    constructor <;> linarith [Real.pi_pos]
  have hfd_pi2 : HasFDerivAt (evalSDFOnRect (Real.pi / 2) linfNorm)
      (matToCLM (bm10_JQ.map (Rat.cast : ℚ → ℝ))) ![1, 1, 1 / 2, 0] := by
    have h := (linf_macro_facet_nondegenerate hpi2.1 hpi2.2).2.2.1
    have hzero : -Real.pi / 4 + Real.pi / 2 / 2 = 0 := by ring
    rw [hzero, ← hJQ_eq] at h
    exact h
  have heval_pi2 : evalSDFOnRect (Real.pi / 2) linfNorm ![1, 1, 1 / 2, 0] = ![3 / 2, 1, 1, 3 / 2] := by
    ext k
    fin_cases k <;>
      simp [evalSDFOnRect, rectQuadPos, linfNorm, Real.cos_zero, Real.sin_zero,
        Real.cos_neg, Real.sin_neg, Real.cos_pi_div_two, Real.sin_pi_div_two] <;>
      norm_num
  have hdet_q : bm10_JQ.det = 1 := by
    rw [Matrix.det_succ_row_zero, Fin.sum_univ_four]
    simp [Matrix.det_fin_three, Matrix.submatrix, Fin.succAbove, bm10_JQ]
    norm_num
  refine ⟨by decide +kernel, by decide +kernel, hdet_q, by decide +kernel,
    ⟨3, by decide +kernel⟩, hJQ_eq, hfd_pi2, heval_pi2, ?_⟩
  intro α h0 hp
  have h := linf_macro_facet_nondegenerate h0 hp
  refine ⟨h.2.2.1, ?_⟩
  rw [h.2.2.2.1]; exact h.2.2.2.2

/-- Explicit non-smooth inverse-function theorem instantiation for `bm10_JQ` at any target offset
vector `y` (`8 * ‖y - Ψ_{π/2}(ũ)(q₀)‖ ≤ r₀`) and arbitrary non-smooth Lipschitz remainder `lam`,
proving existence and local uniqueness on `‖q - q₀‖ ≤ r₀`. -/
theorem benchmark10_sdf_exact_hit
    (u_tilde : Pt2 → ℝ) (y : Vec 4) {r₀ lam : ℝ}
    (hr₀ : 0 ≤ r₀) (hr₀_lt : r₀ < 1 / 2) (hlam : 0 ≤ lam)
    (hcontr : 4 * lam ≤ 1 / 2)
    (hLip : ∀ x₁ x₂ : Vec 4, ‖x₁‖ ≤ r₀ → ‖x₂‖ ≤ r₀ →
      ‖(evalSDFOnRect (Real.pi / 2) u_tilde (![1, 1, 1 / 2, 0] + x₁) -
          evalSDFOnRect (Real.pi / 2) u_tilde ![1, 1, 1 / 2, 0] -
          (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₁) -
       (evalSDFOnRect (Real.pi / 2) u_tilde (![1, 1, 1 / 2, 0] + x₂) -
          evalSDFOnRect (Real.pi / 2) u_tilde ![1, 1, 1 / 2, 0] -
          (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₂)‖ ≤ lam * ‖x₁ - x₂‖)
    (hy : 8 * ‖y - evalSDFOnRect (Real.pi / 2) u_tilde ![1, 1, 1 / 2, 0]‖ ≤ r₀) :
    ∃ q : Vec 4,
      ‖q - ![1, 1, 1 / 2, 0]‖ ≤ r₀ ∧
      0 < q 2 ∧
      rectChuckOp (Real.pi / 2) (rectQuadPos (Real.pi / 2) (q 0) (q 1) (q 2) (q 3)) = 0 ∧
      Function.Injective (rectQuadPos (Real.pi / 2) (q 0) (q 1) (q 2) (q 3)) ∧
      evalSDFOnRect (Real.pi / 2) u_tilde q = y ∧
      (∀ q' : Vec 4, ‖q' - ![1, 1, 1 / 2, 0]‖ ≤ r₀ →
        evalSDFOnRect (Real.pi / 2) u_tilde q' = y → q' = q) := by
  let JR : Matrix (Fin 4) (Fin 4) ℝ := bm10_JQ.map Rat.cast
  let BR : Matrix (Fin 4) (Fin 4) ℝ := bm10_BQ.map Rat.cast
  have hJB : JR * BR = 1 := by
    have hq : bm10_JQ * bm10_BQ = 1 := by decide +kernel
    ext i j
    have hij := congrArg (fun q : ℚ => (q : ℝ)) (congrFun (congrFun hq i) j)
    simpa [JR, BR, Matrix.mul_apply, Matrix.one_apply, apply_ite] using hij
  have hBJ : BR * JR = 1 := by
    have hq : bm10_BQ * bm10_JQ = 1 := by decide +kernel
    ext i j
    have hij := congrArg (fun q : ℚ => (q : ℝ)) (congrFun (congrFun hq i) j)
    simpa [JR, BR, Matrix.mul_apply, Matrix.one_apply, apply_ite] using hij
  let L : Vec 4 ≃L[ℝ] Vec 4 := matToCLE JR BR hJB hBJ
  have hL_norm : ‖(L.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ 4 := by
    rw [matToCLE_symm_toCLM]
    refine opNorm_matToCLM_le BR (by norm_num) (fun r => ?_)
    have hq : ∑ k : Fin 4, |bm10_BQ r k| ≤ 4 := by
      have hall : ∀ i : Fin 4, ∑ k : Fin 4, |bm10_BQ i k| ≤ 4 := by decide +kernel
      exact hall r
    have hR := (Rat.cast_le (K := ℝ)).2 hq
    simpa [BR, Rat.cast_sum, Rat.cast_abs] using hR
  obtain ⟨x, hx_norm, hx_sol, hx_uniq⟩ := sdf_open_cube_covering
    (evalSDFOnRect (Real.pi / 2) u_tilde) ![1, 1, 1 / 2, 0] L
    (by norm_num) hr₀ hlam hL_norm hLip hcontr y (by linarith)
  have hx_le : ‖x‖ ≤ r₀ := hx_norm.trans (by linarith)
  have hq2 : 0 < (![1, 1, 1 / 2, 0] + x : Vec 4) 2 := by
    have : |x 2| ≤ r₀ := by simpa [Real.norm_eq_abs] using (norm_le_pi_norm x 2).trans hx_le
    simp only [Pi.add_apply, Matrix.cons_val]
    linarith [(abs_le.1 this).1]
  refine ⟨![1, 1, 1 / 2, 0] + x, by rw [add_sub_cancel_left]; exact hx_le, hq2,
    rectChuckOp_rectQuadPos _ _ _ _ _,
    rectQuadPos_injective hq2 (by positivity) (by linarith [Real.pi_pos]),
    hx_sol, ?_⟩
  intro q' hq' hsol'
  have hx' : q' - ![1, 1, 1 / 2, 0] = x := hx_uniq (q' - ![1, 1, 1 / 2, 0]) hq' (by
    rw [add_sub_cancel]; exact hsol')
  calc q' = ![1, 1, 1 / 2, 0] + (q' - ![1, 1, 1 / 2, 0]) := (add_sub_cancel _ _).symm
    _ = ![1, 1, 1 / 2, 0] + x := by rw [hx']

private lemma abs_cos_sub_one_le (t : ℝ) : |Real.cos t - 1| ≤ t ^ 2 / 2 := by
  have h1 : 1 - Real.cos t = 2 * Real.sin (t / 2) ^ 2 := by
    have hc := Real.cos_two_mul (t / 2)
    rw [show 2 * (t / 2) = t by ring] at hc
    linarith [Real.cos_sq_add_sin_sq (t / 2)]
  have hnonpos : Real.cos t - 1 ≤ 0 := by linarith [sq_nonneg (Real.sin (t / 2))]
  rw [abs_of_nonpos hnonpos, neg_sub, h1]
  have hs : |Real.sin (t / 2)| ^ 2 ≤ |t / 2| ^ 2 :=
    pow_le_pow_left₀ (abs_nonneg _) (Real.abs_sin_le_abs) 2
  rw [sq_abs, sq_abs] at hs
  nlinarith

private lemma abs_cos_sub_cos_le_of_bound {a b M : ℝ} (ha : |a| ≤ M) (hb : |b| ≤ M) :
    |Real.cos a - Real.cos b| ≤ M * |a - b| := by
  have hid : Real.cos a - Real.cos b = -2 * Real.sin ((a + b) / 2) * Real.sin ((a - b) / 2) := by
    linarith [Real.cos_sub_cos a b]
  rw [hid, abs_mul, abs_mul, abs_neg, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
  have hs1 : |Real.sin ((a + b) / 2)| ≤ M := by
    have h1 : |Real.sin ((a + b) / 2)| ≤ |(a + b) / 2| := Real.abs_sin_le_abs
    have h2 : |(a + b) / 2| ≤ M := by
      rw [abs_div, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
      linarith [abs_add_le a b]
    exact h1.trans h2
  have hs2 : |Real.sin ((a - b) / 2)| ≤ |a - b| / 2 := by
    have h1 : |Real.sin ((a - b) / 2)| ≤ |(a - b) / 2| := Real.abs_sin_le_abs
    simpa [abs_div, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)] using h1
  have hM : 0 ≤ M := (abs_nonneg a).trans ha
  nlinarith [abs_nonneg (Real.sin ((a + b) / 2)), abs_nonneg (Real.sin ((a - b) / 2)), abs_nonneg (a - b)]

private lemma abs_sin_sub_sin_le_abs (a b : ℝ) : |Real.sin a - Real.sin b| ≤ |a - b| := by
  have hid : Real.sin a - Real.sin b = 2 * Real.cos ((a + b) / 2) * Real.sin ((a - b) / 2) := by
    linarith [Real.sin_sub_sin a b]
  rw [hid, abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
  have hc : |Real.cos ((a + b) / 2)| ≤ 1 := Real.abs_cos_le_one _
  have hs : |Real.sin ((a - b) / 2)| ≤ |a - b| / 2 := by
    have h1 : |Real.sin ((a - b) / 2)| ≤ |(a - b) / 2| := Real.abs_sin_le_abs
    simpa [abs_div, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)] using h1
  nlinarith [abs_nonneg (Real.cos ((a + b) / 2)), abs_nonneg (Real.sin ((a - b) / 2)), abs_nonneg (a - b)]

private lemma abs_sin_sub_id_lip {a b : ℝ} (ha : |a| ≤ 1 / 20) (hb : |b| ≤ 1 / 20) :
    |(Real.sin a - a) - (Real.sin b - b)| ≤ (1 / 800 : ℝ) * |a - b| := by
  have hord : ∀ s t : ℝ, |s| ≤ 1 / 20 → |t| ≤ 1 / 20 → s < t →
      |(Real.sin t - t) - (Real.sin s - s)| ≤ (1 / 800 : ℝ) * (t - s) := by
    intro s t hs ht hst
    have hcont : ContinuousOn (fun x => Real.sin x - x) (Set.Icc s t) :=
      (Real.continuous_sin.sub continuous_id).continuousOn
    have hdiff : ∀ x ∈ Set.Ioo s t, HasDerivAt (fun x => Real.sin x - x) (Real.cos x - 1) x :=
      fun x _ => (Real.hasDerivAt_sin x).sub (hasDerivAt_id x)
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (fun x => Real.sin x - x)
      (fun x => Real.cos x - 1) hst hcont hdiff
    have hts_pos : 0 < t - s := sub_pos.2 hst
    have heq : (Real.sin t - t) - (Real.sin s - s) = (Real.cos c - 1) * (t - s) := by
      have := congrArg (fun z => z * (t - s)) hslope
      rw [div_mul_cancel₀ _ (ne_of_gt hts_pos)] at this
      exact this.symm
    have hc_abs : |c| ≤ 1 / 20 := by
      have hs' := abs_le.1 hs; have ht' := abs_le.1 ht
      exact abs_le.2 ⟨by linarith [hc.1], by linarith [hc.2]⟩
    have hc_sq : c ^ 2 / 2 ≤ 1 / 800 := by
      have : |c| ^ 2 ≤ (1 / 20 : ℝ) ^ 2 := pow_le_pow_left₀ (abs_nonneg c) hc_abs 2
      rw [sq_abs] at this; linarith
    rw [heq, abs_mul, abs_of_pos hts_pos]
    exact mul_le_mul_of_nonneg_right ((abs_cos_sub_one_le c).trans hc_sq) (le_of_lt hts_pos)
  rcases lt_trichotomy a b with hlt | rfl | hgt
  · rw [abs_sub_comm (Real.sin a - a), abs_sub_comm a b, abs_of_pos (sub_pos.2 hlt)]
    exact hord a b ha hb hlt
  · simp
  · rw [abs_of_pos (sub_pos.2 hgt)]
    exact hord b a hb ha hgt

/-- **Benchmark 10b (Concrete Non-$C^1$ `linfNorm + δu` Perturbed Exact Hit, Zero Abstract `hLip` on `u`)**:
Evaluates the concrete sharp-cornered `ℓ∞` distance `linfNorm(x, y) = max(|x|, |y|)` plus **ANY**
(possibly nowhere-differentiable!) Lipschitz perturbation `δu` of remainder constant `1 / 100` on
the cube `‖q - (1, 1, 1/2, 0)‖_∞ ≤ 1 / 20`. Derives the `11 / 100` remainder Lipschitz bound of
`evalSDFOnRect (π/2) linfNorm` directly from the open-facet identities and proves that every
target `y` within `8 * ‖y - Ψ_{π/2}(linfNorm + δu)(q₀)‖_∞ ≤ 1 / 20` is hit **exactly and uniquely**
by a non-degenerate 4-jaw square `rectQuadPos (π/2) q`. -/
theorem benchmark10_linf_perturbed_exact_hit
    (δu : Pt2 → ℝ) (y : Vec 4)
    (hδLip : ∀ x₁ x₂ : Vec 4, ‖x₁‖ ≤ (1 / 20 : ℝ) → ‖x₂‖ ≤ (1 / 20 : ℝ) →
      ‖evalSDFOnRect (Real.pi / 2) δu (![1, 1, 1 / 2, 0] + x₁) -
       evalSDFOnRect (Real.pi / 2) δu (![1, 1, 1 / 2, 0] + x₂)‖ ≤ (1 / 100 : ℝ) * ‖x₁ - x₂‖)
    (hy : 8 * ‖y - evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) ![1, 1, 1 / 2, 0]‖ ≤
      (1 / 20 : ℝ)) :
    ∃ q : Vec 4,
      ‖q - ![1, 1, 1 / 2, 0]‖ ≤ (1 / 20 : ℝ) ∧
      0 < q 2 ∧
      rectChuckOp (Real.pi / 2) (rectQuadPos (Real.pi / 2) (q 0) (q 1) (q 2) (q 3)) = 0 ∧
      Function.Injective (rectQuadPos (Real.pi / 2) (q 0) (q 1) (q 2) (q 3)) ∧
      evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) q = y ∧
      (∀ q' : Vec 4, ‖q' - ![1, 1, 1 / 2, 0]‖ ≤ (1 / 20 : ℝ) →
        evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) q' = y → q' = q) := by
  let q₀ : Vec 4 := ![1, 1, 1 / 2, 0]
  have hcos_shift : ∀ a : ℝ, Real.cos (a - Real.pi / 2) = Real.sin a := fun a => by
    rw [Real.cos_sub, Real.cos_pi_div_two, Real.sin_pi_div_two]; ring
  have hsin_shift : ∀ a : ℝ, Real.sin (a - Real.pi / 2) = -Real.cos a := fun a => by
    rw [Real.sin_sub, Real.cos_pi_div_two, Real.sin_pi_div_two]; ring
  -- Closed form of the `linfNorm` remainder on `‖x‖ ≤ 1/20` (all 4 vertices stay inside open facets)
  have hrem_u : ∀ x : Vec 4, ‖x‖ ≤ (1 / 20 : ℝ) →
      evalSDFOnRect (Real.pi / 2) linfNorm (q₀ + x) - evalSDFOnRect (Real.pi / 2) linfNorm q₀ -
        (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x =
      ![ (1 / 2 + x 2) * (Real.cos (x 3) - 1),
         x 2 * Real.sin (x 3) + (1 / 2) * (Real.sin (x 3) - x 3),
         -(x 2 * Real.sin (x 3) + (1 / 2) * (Real.sin (x 3) - x 3)),
         (1 / 2 + x 2) * (Real.cos (x 3) - 1) ] := by
    intro x hx
    have hx_i : ∀ i : Fin 4, |x i| ≤ 1 / 20 := (norm_vec_le_iff (by norm_num)).1 hx
    have hx0 := abs_le.1 (hx_i 0)
    have hx1 := abs_le.1 (hx_i 1)
    have hx2 := abs_le.1 (hx_i 2)
    have hx3 := abs_le.1 (hx_i 3)
    have hcos_ge : (199 / 200 : ℝ) ≤ Real.cos (x 3) := by
      have hc1 := abs_cos_sub_one_le (x 3)
      have hsq : x 3 ^ 2 / 2 ≤ 1 / 800 := by
        have : |x 3| ^ 2 ≤ (1 / 20 : ℝ) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hx_i 3) 2
        rw [sq_abs] at this; linarith
      linarith [(abs_le.1 (hc1.trans hsq)).1]
    have hcos_le : Real.cos (x 3) ≤ 1 := Real.cos_le_one _
    have hsin_abs : |Real.sin (x 3)| ≤ 1 / 20 := Real.abs_sin_le_abs.trans (hx_i 3)
    have hsin_b := abs_le.1 hsin_abs
    have heval0 : evalSDFOnRect (Real.pi / 2) linfNorm q₀ = ![3 / 2, 1, 1, 3 / 2] :=
      benchmark10_rect_sdf_offset_grasp.2.2.2.2.2.2.2.1
    rw [heval0]
    ext k
    fin_cases k
    · change linfNorm (rectQuadPos (Real.pi / 2) (1 + x 0) (1 + x 1) (1 / 2 + x 2) (0 + x 3) 0) -
        3 / 2 - ((bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x) 0 = (1 / 2 + x 2) * (Real.cos (x 3) - 1)
      simp only [rectQuadPos, linfNorm, zero_add, Matrix.cons_val_zero, Matrix.mulVec, dotProduct,
        Fin.sum_univ_four, bm10_JQ, Matrix.map_apply]
      have hpos : 0 ≤ 1 + x 0 + (1 / 2 + x 2) * Real.cos (x 3) := by nlinarith
      have hgt : |1 + x 1 + (1 / 2 + x 2) * Real.sin (x 3)| ≤
          1 + x 0 + (1 / 2 + x 2) * Real.cos (x 3) :=
        abs_le.2 ⟨by nlinarith, by nlinarith⟩
      rw [abs_of_nonneg hpos, max_eq_left hgt]; norm_num; ring
    · change linfNorm (rectQuadPos (Real.pi / 2) (1 + x 0) (1 + x 1) (1 / 2 + x 2) (0 + x 3) 1) -
        1 - ((bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x) 1 =
        x 2 * Real.sin (x 3) + (1 / 2) * (Real.sin (x 3) - x 3)
      simp only [rectQuadPos, linfNorm, zero_add, hcos_shift, hsin_shift, Matrix.cons_val_one,
        Matrix.cons_val_zero, Matrix.mulVec, dotProduct, Fin.sum_univ_four, bm10_JQ, Matrix.map_apply]
      have hpos : 0 ≤ 1 + x 0 + (1 / 2 + x 2) * Real.sin (x 3) := by nlinarith
      have hgt : |1 + x 1 + (1 / 2 + x 2) * -Real.cos (x 3)| ≤
          1 + x 0 + (1 / 2 + x 2) * Real.sin (x 3) :=
        abs_le.2 ⟨by nlinarith, by nlinarith⟩
      rw [abs_of_nonneg hpos, max_eq_left hgt]; norm_num; ring
    · change linfNorm (rectQuadPos (Real.pi / 2) (1 + x 0) (1 + x 1) (1 / 2 + x 2) (0 + x 3) 2) -
        1 - ((bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x) 2 =
        -(x 2 * Real.sin (x 3) + (1 / 2) * (Real.sin (x 3) - x 3))
      simp only [rectQuadPos, linfNorm, zero_add, Matrix.cons_val, Matrix.mulVec, dotProduct,
        Fin.sum_univ_four, bm10_JQ, Matrix.map_apply]
      have hpos : 0 ≤ 1 + x 1 - (1 / 2 + x 2) * Real.sin (x 3) := by nlinarith
      have hgt : |1 + x 0 - (1 / 2 + x 2) * Real.cos (x 3)| ≤
          1 + x 1 - (1 / 2 + x 2) * Real.sin (x 3) :=
        abs_le.2 ⟨by nlinarith, by nlinarith⟩
      rw [abs_of_nonneg hpos, max_eq_right hgt]; norm_num; ring
    · change linfNorm (rectQuadPos (Real.pi / 2) (1 + x 0) (1 + x 1) (1 / 2 + x 2) (0 + x 3) 3) -
        3 / 2 - ((bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x) 3 = (1 / 2 + x 2) * (Real.cos (x 3) - 1)
      simp only [rectQuadPos, linfNorm, zero_add, hcos_shift, hsin_shift, Matrix.cons_val,
        Matrix.mulVec, dotProduct, Fin.sum_univ_four, bm10_JQ, Matrix.map_apply]
      have hpos : 0 ≤ 1 + x 1 - (1 / 2 + x 2) * -Real.cos (x 3) := by nlinarith
      have hgt : |1 + x 0 - (1 / 2 + x 2) * Real.sin (x 3)| ≤
          1 + x 1 - (1 / 2 + x 2) * -Real.cos (x 3) :=
        abs_le.2 ⟨by nlinarith, by nlinarith⟩
      rw [abs_of_nonneg hpos, max_eq_right hgt]; norm_num; ring
  have hLip_u : ∀ x₁ x₂ : Vec 4, ‖x₁‖ ≤ (1 / 20 : ℝ) → ‖x₂‖ ≤ (1 / 20 : ℝ) →
      ‖(evalSDFOnRect (Real.pi / 2) linfNorm (q₀ + x₁) - evalSDFOnRect (Real.pi / 2) linfNorm q₀ -
          (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₁) -
       (evalSDFOnRect (Real.pi / 2) linfNorm (q₀ + x₂) - evalSDFOnRect (Real.pi / 2) linfNorm q₀ -
          (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₂)‖ ≤ (11 / 100 : ℝ) * ‖x₁ - x₂‖ := by
    intro x₁ x₂ hx₁ hx₂
    rw [hrem_u x₁ hx₁, hrem_u x₂ hx₂, norm_vec_le_iff (by positivity)]
    have hx1_2 : |x₁ 2| ≤ 1 / 20 := (norm_vec_le_iff (by norm_num)).1 hx₁ 2
    have hx1_3 : |x₁ 3| ≤ 1 / 20 := (norm_vec_le_iff (by norm_num)).1 hx₁ 3
    have hx2_2 : |x₂ 2| ≤ 1 / 20 := (norm_vec_le_iff (by norm_num)).1 hx₂ 2
    have hx2_3 : |x₂ 3| ≤ 1 / 20 := (norm_vec_le_iff (by norm_num)).1 hx₂ 3
    have hd2 : |x₁ 2 - x₂ 2| ≤ ‖x₁ - x₂‖ := by
      simpa [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (x₁ - x₂) 2
    have hd3 : |x₁ 3 - x₂ 3| ≤ ‖x₁ - x₂‖ := by
      simpa [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (x₁ - x₂) 3
    have hE0 : |(1 / 2 + x₁ 2) * (Real.cos (x₁ 3) - 1) -
        (1 / 2 + x₂ 2) * (Real.cos (x₂ 3) - 1)| ≤ (11 / 100 : ℝ) * ‖x₁ - x₂‖ := by
      have hsplit : (1 / 2 + x₁ 2) * (Real.cos (x₁ 3) - 1) -
          (1 / 2 + x₂ 2) * (Real.cos (x₂ 3) - 1) =
          (x₁ 2 - x₂ 2) * (Real.cos (x₁ 3) - 1) +
          (1 / 2 + x₂ 2) * (Real.cos (x₁ 3) - Real.cos (x₂ 3)) := by ring
      rw [hsplit]
      have h1 : |Real.cos (x₁ 3) - 1| ≤ 1 / 800 := by
        have hsq : x₁ 3 ^ 2 / 2 ≤ 1 / 800 := by
          have : |x₁ 3| ^ 2 ≤ (1 / 20 : ℝ) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hx1_3 2
          rw [sq_abs] at this; linarith
        exact (abs_cos_sub_one_le (x₁ 3)).trans hsq
      have h2 : |1 / 2 + x₂ 2| ≤ 11 / 20 := by
        have := abs_le.1 hx2_2; exact abs_le.2 ⟨by linarith, by linarith⟩
      have h3 := abs_cos_sub_cos_le_of_bound hx1_3 hx2_3
      have htri := abs_add_le ((x₁ 2 - x₂ 2) * (Real.cos (x₁ 3) - 1))
        ((1 / 2 + x₂ 2) * (Real.cos (x₁ 3) - Real.cos (x₂ 3)))
      rw [abs_mul, abs_mul] at htri
      have hm1 : |x₁ 2 - x₂ 2| * |Real.cos (x₁ 3) - 1| ≤ ‖x₁ - x₂‖ * (1 / 800) :=
        mul_le_mul hd2 h1 (abs_nonneg _) (norm_nonneg _)
      have hm2 : |1 / 2 + x₂ 2| * |Real.cos (x₁ 3) - Real.cos (x₂ 3)| ≤
          (11 / 20) * ((1 / 20) * ‖x₁ - x₂‖) :=
        mul_le_mul h2 (h3.trans (mul_le_mul_of_nonneg_left hd3 (by norm_num)))
          (abs_nonneg _) (by norm_num)
      linarith [norm_nonneg (x₁ - x₂)]
    have hE1 : |(x₁ 2 * Real.sin (x₁ 3) + (1 / 2) * (Real.sin (x₁ 3) - x₁ 3)) -
        (x₂ 2 * Real.sin (x₂ 3) + (1 / 2) * (Real.sin (x₂ 3) - x₂ 3))| ≤
        (11 / 100 : ℝ) * ‖x₁ - x₂‖ := by
      have hsplit : (x₁ 2 * Real.sin (x₁ 3) + (1 / 2) * (Real.sin (x₁ 3) - x₁ 3)) -
          (x₂ 2 * Real.sin (x₂ 3) + (1 / 2) * (Real.sin (x₂ 3) - x₂ 3)) =
          ((x₁ 2 - x₂ 2) * Real.sin (x₁ 3) + x₂ 2 * (Real.sin (x₁ 3) - Real.sin (x₂ 3))) +
          (1 / 2) * ((Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3)) := by ring
      rw [hsplit]
      have ht1 := abs_add_le
        ((x₁ 2 - x₂ 2) * Real.sin (x₁ 3) + x₂ 2 * (Real.sin (x₁ 3) - Real.sin (x₂ 3)))
        ((1 / 2) * ((Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3)))
      have ht2 := abs_add_le ((x₁ 2 - x₂ 2) * Real.sin (x₁ 3))
        (x₂ 2 * (Real.sin (x₁ 3) - Real.sin (x₂ 3)))
      rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2)] at ht1
      rw [abs_mul, abs_mul] at ht2
      have hm1 : |x₁ 2 - x₂ 2| * |Real.sin (x₁ 3)| ≤ ‖x₁ - x₂‖ * (1 / 20) :=
        mul_le_mul hd2 (Real.abs_sin_le_abs.trans hx1_3) (abs_nonneg _) (norm_nonneg _)
      have hm2 : |x₂ 2| * |Real.sin (x₁ 3) - Real.sin (x₂ 3)| ≤ (1 / 20) * ‖x₁ - x₂‖ :=
        mul_le_mul hx2_2 ((abs_sin_sub_sin_le_abs (x₁ 3) (x₂ 3)).trans hd3)
          (abs_nonneg _) (by norm_num)
      have hm3 : |(Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3)| ≤ (1 / 800) * ‖x₁ - x₂‖ :=
        (abs_sin_sub_id_lip hx1_3 hx2_3).trans (mul_le_mul_of_nonneg_left hd3 (by norm_num))
      linarith [norm_nonneg (x₁ - x₂)]
    intro k
    fin_cases k
    · simpa using hE0
    · simpa using hE1
    · change |-(x₁ 2 * Real.sin (x₁ 3) + (1 / 2) * (Real.sin (x₁ 3) - x₁ 3)) -
          -(x₂ 2 * Real.sin (x₂ 3) + (1 / 2) * (Real.sin (x₂ 3) - x₂ 3))| ≤
          (11 / 100 : ℝ) * ‖x₁ - x₂‖
      have hneg : |-(x₁ 2 * Real.sin (x₁ 3) + (1 / 2) * (Real.sin (x₁ 3) - x₁ 3)) -
          -(x₂ 2 * Real.sin (x₂ 3) + (1 / 2) * (Real.sin (x₂ 3) - x₂ 3))| =
          |(x₁ 2 * Real.sin (x₁ 3) + (1 / 2) * (Real.sin (x₁ 3) - x₁ 3)) -
          (x₂ 2 * Real.sin (x₂ 3) + (1 / 2) * (Real.sin (x₂ 3) - x₂ 3))| := by
        rw [← abs_neg]; congr 1; ring
      rw [hneg]; exact hE1
    · simpa using hE0
  have hLip_tot : ∀ x₁ x₂ : Vec 4, ‖x₁‖ ≤ (1 / 20 : ℝ) → ‖x₂‖ ≤ (1 / 20 : ℝ) →
      ‖(evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) (q₀ + x₁) -
          evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) q₀ -
          (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₁) -
       (evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) (q₀ + x₂) -
          evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) q₀ -
          (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₂)‖ ≤ (12 / 100 : ℝ) * ‖x₁ - x₂‖ := by
    intro x₁ x₂ hx₁ hx₂
    have hsplit :
        (evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) (q₀ + x₁) -
          evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) q₀ -
          (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₁) -
        (evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) (q₀ + x₂) -
          evalSDFOnRect (Real.pi / 2) (fun p => linfNorm p + δu p) q₀ -
          (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₂) =
        ((evalSDFOnRect (Real.pi / 2) linfNorm (q₀ + x₁) - evalSDFOnRect (Real.pi / 2) linfNorm q₀ -
            (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₁) -
         (evalSDFOnRect (Real.pi / 2) linfNorm (q₀ + x₂) - evalSDFOnRect (Real.pi / 2) linfNorm q₀ -
            (bm10_JQ.map (Rat.cast : ℚ → ℝ)).mulVec x₂)) +
        (evalSDFOnRect (Real.pi / 2) δu (q₀ + x₁) - evalSDFOnRect (Real.pi / 2) δu (q₀ + x₂)) := by
      ext k; simp only [Pi.sub_apply, Pi.add_apply, evalSDFOnRect]; ring
    rw [hsplit]
    calc ‖_ + _‖ ≤ ‖_‖ + ‖_‖ := norm_add_le _ _
      _ ≤ (11 / 100 : ℝ) * ‖x₁ - x₂‖ + (1 / 100 : ℝ) * ‖x₁ - x₂‖ :=
          add_le_add (hLip_u x₁ x₂ hx₁ hx₂) (hδLip x₁ x₂ hx₁ hx₂)
      _ = (12 / 100 : ℝ) * ‖x₁ - x₂‖ := by ring
  exact benchmark10_sdf_exact_hit (fun p => linfNorm p + δu p) y
    (r₀ := 1 / 20) (lam := 12 / 100) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hLip_tot hy

/-! #### Benchmark 10c: Concrete 4-Facet Pythagorean `linfNorm` Constant-Level `R_tip = 1/2` Hit -/

/-- Exact rational Jacobian `sdfGradJac α a₀ (5/8) ![(1, 0), (0, -1), (-1, 0), (0, 1)]` at
`α = arcsin(7/25)` (`cos α = 24/25, sin α = 7/25`) and `a₀ = -arcsin(3/5)`
(`cos a₀ = 4/5, sin a₀ = -3/5`), with `det = 12/5 > 0`. -/
def bm10c_JQ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![  1,  0, 4 / 5,  3 / 8;
       0, -1, 4 / 5, -3 / 8;
      -1,  0, 4 / 5,  3 / 8;
       0,  1, 4 / 5, -3 / 8 ]

/-- Exact rational inverse of `bm10c_JQ`, with exact operator norm `‖bm10c_BQ‖_∞ = 8/3`. -/
def bm10c_BQ : Matrix (Fin 4) (Fin 4) ℚ :=
  !![  1 / 2,      0, -1 / 2,      0;
           0, -1 / 2,      0,  1 / 2;
      5 / 16, 5 / 16, 5 / 16, 5 / 16;
       2 / 3, -2 / 3,  2 / 3, -2 / 3 ]

private lemma bm10c_trig_lip (x₁ x₂ : Vec 4) (hx₁ : ‖x₁‖ ≤ (1 / 50 : ℝ)) (hx₂ : ‖x₂‖ ≤ (1 / 50 : ℝ)) :
    let r : Vec 4 → Vec 4 := fun x =>
      ![ (4 / 5) * (5 / 8 + x 2) * (Real.cos (x 3) - 1) + (3 / 5) * x 2 * Real.sin (x 3) +
            (3 / 8) * (Real.sin (x 3) - x 3),
         (4 / 5) * (5 / 8 + x 2) * (Real.cos (x 3) - 1) - (3 / 5) * x 2 * Real.sin (x 3) -
            (3 / 8) * (Real.sin (x 3) - x 3),
         (4 / 5) * (5 / 8 + x 2) * (Real.cos (x 3) - 1) + (3 / 5) * x 2 * Real.sin (x 3) +
            (3 / 8) * (Real.sin (x 3) - x 3),
         (4 / 5) * (5 / 8 + x 2) * (Real.cos (x 3) - 1) - (3 / 5) * x 2 * Real.sin (x 3) -
            (3 / 8) * (Real.sin (x 3) - x 3) ]
    ‖r x₁ - r x₂‖ ≤ (1 / 10 : ℝ) * ‖x₁ - x₂‖ := by
  intro r
  rw [norm_vec_le_iff (by positivity)]
  have hx1_2 : |x₁ 2| ≤ 1 / 50 := (norm_vec_le_iff (by norm_num)).1 hx₁ 2
  have hx2_2 : |x₂ 2| ≤ 1 / 50 := (norm_vec_le_iff (by norm_num)).1 hx₂ 2
  have hx1_3 : |x₁ 3| ≤ 1 / 50 := (norm_vec_le_iff (by norm_num)).1 hx₁ 3
  have hx2_3 : |x₂ 3| ≤ 1 / 50 := (norm_vec_le_iff (by norm_num)).1 hx₂ 3
  have hd2 : |x₁ 2 - x₂ 2| ≤ ‖x₁ - x₂‖ := by
    simpa [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (x₁ - x₂) 2
  have hd3 : |x₁ 3 - x₂ 3| ≤ ‖x₁ - x₂‖ := by
    simpa [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (x₁ - x₂) 3
  have hA : |((5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1)) -
      ((5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1))| ≤ (1 / 50 : ℝ) * ‖x₁ - x₂‖ := by
    have hsplit : ((5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1)) -
        ((5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1)) =
        (x₁ 2 - x₂ 2) * (Real.cos (x₁ 3) - 1) +
        (5 / 8 + x₂ 2) * (Real.cos (x₁ 3) - Real.cos (x₂ 3)) := by ring
    rw [hsplit]
    have htri := abs_add_le ((x₁ 2 - x₂ 2) * (Real.cos (x₁ 3) - 1))
      ((5 / 8 + x₂ 2) * (Real.cos (x₁ 3) - Real.cos (x₂ 3)))
    rw [abs_mul, abs_mul] at htri
    have hc1 : |Real.cos (x₁ 3) - 1| ≤ 1 / 5000 := by
      have hsq : x₁ 3 ^ 2 / 2 ≤ 1 / 5000 := by
        have : |x₁ 3| ^ 2 ≤ (1 / 50 : ℝ) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hx1_3 2
        rw [sq_abs] at this; linarith
      exact (abs_cos_sub_one_le _).trans hsq
    have hr2 : |5 / 8 + x₂ 2| ≤ 13 / 20 := by
      have := abs_le.1 hx2_2; rw [abs_le]; constructor <;> linarith
    have hc2 : |Real.cos (x₁ 3) - Real.cos (x₂ 3)| ≤ (1 / 50) * ‖x₁ - x₂‖ :=
      (abs_cos_sub_cos_le_of_bound hx1_3 hx2_3).trans (mul_le_mul_of_nonneg_left hd3 (by norm_num))
    have hm1 : |x₁ 2 - x₂ 2| * |Real.cos (x₁ 3) - 1| ≤ ‖x₁ - x₂‖ * (1 / 5000) :=
      mul_le_mul hd2 hc1 (abs_nonneg _) (norm_nonneg _)
    have hm2 : |5 / 8 + x₂ 2| * |Real.cos (x₁ 3) - Real.cos (x₂ 3)| ≤
        (13 / 20) * ((1 / 50) * ‖x₁ - x₂‖) :=
      mul_le_mul hr2 hc2 (abs_nonneg _) (by norm_num)
    linarith [norm_nonneg (x₁ - x₂)]
  have hB : |(x₁ 2 * Real.sin (x₁ 3)) - (x₂ 2 * Real.sin (x₂ 3))| ≤ (1 / 25 : ℝ) * ‖x₁ - x₂‖ := by
    have hsplit : x₁ 2 * Real.sin (x₁ 3) - x₂ 2 * Real.sin (x₂ 3) =
        (x₁ 2 - x₂ 2) * Real.sin (x₁ 3) + x₂ 2 * (Real.sin (x₁ 3) - Real.sin (x₂ 3)) := by ring
    rw [hsplit]
    have htri := abs_add_le ((x₁ 2 - x₂ 2) * Real.sin (x₁ 3))
      (x₂ 2 * (Real.sin (x₁ 3) - Real.sin (x₂ 3)))
    rw [abs_mul, abs_mul] at htri
    have hm1 : |x₁ 2 - x₂ 2| * |Real.sin (x₁ 3)| ≤ ‖x₁ - x₂‖ * (1 / 50) :=
      mul_le_mul hd2 (Real.abs_sin_le_abs.trans hx1_3) (abs_nonneg _) (norm_nonneg _)
    have hm2 : |x₂ 2| * |Real.sin (x₁ 3) - Real.sin (x₂ 3)| ≤ (1 / 50) * ‖x₁ - x₂‖ :=
      mul_le_mul hx2_2 ((abs_sin_sub_sin_le_abs (x₁ 3) (x₂ 3)).trans hd3)
        (abs_nonneg _) (by norm_num)
    linarith [norm_nonneg (x₁ - x₂)]
  have hC : |(Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3)| ≤ (1 / 800 : ℝ) * ‖x₁ - x₂‖ :=
    (abs_sin_sub_id_lip (hx1_3.trans (by norm_num)) (hx2_3.trans (by norm_num))).trans
      (mul_le_mul_of_nonneg_left hd3 (by norm_num))
  have hcomb_pos :
      |((4 / 5) * (5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1) + (3 / 5) * x₁ 2 * Real.sin (x₁ 3) +
          (3 / 8) * (Real.sin (x₁ 3) - x₁ 3)) -
       ((4 / 5) * (5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1) + (3 / 5) * x₂ 2 * Real.sin (x₂ 3) +
          (3 / 8) * (Real.sin (x₂ 3) - x₂ 3))| ≤ (1 / 10 : ℝ) * ‖x₁ - x₂‖ := by
    have hsplit :
        ((4 / 5) * (5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1) + (3 / 5) * x₁ 2 * Real.sin (x₁ 3) +
            (3 / 8) * (Real.sin (x₁ 3) - x₁ 3)) -
        ((4 / 5) * (5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1) + (3 / 5) * x₂ 2 * Real.sin (x₂ 3) +
            (3 / 8) * (Real.sin (x₂ 3) - x₂ 3)) =
        (4 / 5) * (((5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1)) - ((5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1))) +
        ((3 / 5) * (x₁ 2 * Real.sin (x₁ 3) - x₂ 2 * Real.sin (x₂ 3)) +
         (3 / 8) * ((Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3))) := by ring
    rw [hsplit]
    have ht1 := abs_add_le
      ((4 / 5) * (((5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1)) - ((5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1))))
      ((3 / 5) * (x₁ 2 * Real.sin (x₁ 3) - x₂ 2 * Real.sin (x₂ 3)) +
       (3 / 8) * ((Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3)))
    have ht2 := abs_add_le
      ((3 / 5) * (x₁ 2 * Real.sin (x₁ 3) - x₂ 2 * Real.sin (x₂ 3)))
      ((3 / 8) * ((Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3)))
    rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 4 / 5)] at ht1
    rw [abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 5),
        abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 8)] at ht2
    linarith [norm_nonneg (x₁ - x₂)]
  have hcomb_neg :
      |((4 / 5) * (5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1) - (3 / 5) * x₁ 2 * Real.sin (x₁ 3) -
          (3 / 8) * (Real.sin (x₁ 3) - x₁ 3)) -
       ((4 / 5) * (5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1) - (3 / 5) * x₂ 2 * Real.sin (x₂ 3) -
          (3 / 8) * (Real.sin (x₂ 3) - x₂ 3))| ≤ (1 / 10 : ℝ) * ‖x₁ - x₂‖ := by
    have hsplit :
        ((4 / 5) * (5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1) - (3 / 5) * x₁ 2 * Real.sin (x₁ 3) -
            (3 / 8) * (Real.sin (x₁ 3) - x₁ 3)) -
        ((4 / 5) * (5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1) - (3 / 5) * x₂ 2 * Real.sin (x₂ 3) -
            (3 / 8) * (Real.sin (x₂ 3) - x₂ 3)) =
        (4 / 5) * (((5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1)) - ((5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1))) +
        ((-(3 / 5)) * (x₁ 2 * Real.sin (x₁ 3) - x₂ 2 * Real.sin (x₂ 3)) +
         (-(3 / 8)) * ((Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3))) := by ring
    rw [hsplit]
    have ht1 := abs_add_le
      ((4 / 5) * (((5 / 8 + x₁ 2) * (Real.cos (x₁ 3) - 1)) - ((5 / 8 + x₂ 2) * (Real.cos (x₂ 3) - 1))))
      ((-(3 / 5)) * (x₁ 2 * Real.sin (x₁ 3) - x₂ 2 * Real.sin (x₂ 3)) +
       (-(3 / 8)) * ((Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3)))
    have ht2 := abs_add_le
      ((-(3 / 5)) * (x₁ 2 * Real.sin (x₁ 3) - x₂ 2 * Real.sin (x₂ 3)))
      ((-(3 / 8)) * ((Real.sin (x₁ 3) - x₁ 3) - (Real.sin (x₂ 3) - x₂ 3)))
    rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 4 / 5)] at ht1
    rw [abs_mul, abs_mul, abs_neg, abs_neg, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 5),
        abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 3 / 8)] at ht2
    linarith [norm_nonneg (x₁ - x₂)]
  intro k
  fin_cases k
  · simpa [r] using hcomb_pos
  · simpa [r] using hcomb_neg
  · simpa [r] using hcomb_pos
  · simpa [r] using hcomb_neg

/-- **Benchmark 10c (Concrete Constant-Level `ũ(Q*_k) = R_tip = 1/2` Hit on `linfNorm + δu`)**:
Places one vertex on each of the four open facets `{East, South, West, North}` of `linfNorm`
at `c = (0, 0)`, `R₀ = 5/8`, `a₀ = -arcsin(3/5)`, `α = arcsin(7/25) ∈ (0, π)` (`cos α = 24/25`),
where `evalSDFOnRect α linfNorm q₀ = ![1/2, 1/2, 1/2, 1/2]` identically and `det DΨ_α = 12/5 > 0`.
Directly instantiates `sdf_inverted_picket_perturbed` for **ANY** (possibly nowhere-differentiable)
perturbation `δu` with `‖Ψ_α(δu)(q₀)‖_∞ ≤ 3/800` and remainder Lipschitz `1/20` on
`‖q - q₀‖_∞ ≤ 1/50`, solving `∀ k, (linfNorm + δu)(Q*_k) = 1/2` uniquely with four pairwise
distinct rectangular jaw centers! -/
theorem benchmark10c_linf_constant_offset_Rtip
    (δu : Pt2 → ℝ)
    (hδ0 : ‖evalSDFOnRect (Real.arcsin (7 / 25)) δu ![0, 0, 5 / 8, -Real.arcsin (3 / 5)]‖ ≤
      (3 / 800 : ℝ))
    (hδLip : ∀ x₁ x₂ : Vec 4, ‖x₁‖ ≤ (1 / 50 : ℝ) → ‖x₂‖ ≤ (1 / 50 : ℝ) →
      ‖evalSDFOnRect (Real.arcsin (7 / 25)) δu (![0, 0, 5 / 8, -Real.arcsin (3 / 5)] + x₁) -
       evalSDFOnRect (Real.arcsin (7 / 25)) δu (![0, 0, 5 / 8, -Real.arcsin (3 / 5)] + x₂)‖ ≤
        (1 / 20 : ℝ) * ‖x₁ - x₂‖) :
    let α := Real.arcsin (7 / 25)
    let q₀ : Vec 4 := ![0, 0, 5 / 8, -Real.arcsin (3 / 5)]
    ∃ q : Vec 4,
      ‖q - q₀‖ ≤ (1 / 50 : ℝ) ∧
      0 < q 2 ∧
      rectChuckOp α (rectQuadPos α (q 0) (q 1) (q 2) (q 3)) = 0 ∧
      Function.Injective (rectQuadPos α (q 0) (q 1) (q 2) (q 3)) ∧
      (∀ k : Fin 4, (linfNorm (rectQuadPos α (q 0) (q 1) (q 2) (q 3) k) +
        δu (rectQuadPos α (q 0) (q 1) (q 2) (q 3) k)) = (1 / 2 : ℝ)) ∧
      (∀ q' : Vec 4, ‖q' - q₀‖ ≤ (1 / 50 : ℝ) →
        (∀ k : Fin 4, (linfNorm (rectQuadPos α (q' 0) (q' 1) (q' 2) (q' 3) k) +
          δu (rectQuadPos α (q' 0) (q' 1) (q' 2) (q' 3) k)) = (1 / 2 : ℝ)) →
        q' = q) := by
  intro α q₀
  have hα_pos : 0 < α := Real.arcsin_pos.2 (by norm_num)
  have hα_lt_pi : α < Real.pi :=
    lt_of_le_of_lt (Real.arcsin_le_pi_div_two _) (by linarith [Real.pi_pos])
  have hsin_α : Real.sin α = 7 / 25 := Real.sin_arcsin (by norm_num) (by norm_num)
  have hcos_α : Real.cos α = 24 / 25 := by
    rw [Real.cos_arcsin]
    have : (1 : ℝ) - (7 / 25) ^ 2 = (24 / 25) ^ 2 := by norm_num
    rw [this, Real.sqrt_sq (by norm_num)]
  set a₀ : ℝ := -Real.arcsin (3 / 5)
  have hsin_a0 : Real.sin a₀ = -(3 / 5) := by
    simp only [a₀, Real.sin_neg, Real.sin_arcsin (by norm_num : -(1 : ℝ) ≤ 3 / 5)
      (by norm_num : (3 / 5 : ℝ) ≤ 1)]
  have hcos_a0 : Real.cos a₀ = 4 / 5 := by
    simp only [a₀, Real.cos_neg, Real.cos_arcsin]
    have : (1 : ℝ) - (3 / 5) ^ 2 = (4 / 5) ^ 2 := by norm_num
    rw [this, Real.sqrt_sq (by norm_num)]
  have hcos_a1 : Real.cos (a₀ - α) = 3 / 5 := by
    rw [Real.cos_sub, hcos_a0, hcos_α, hsin_a0, hsin_α]; norm_num
  have hsin_a1 : Real.sin (a₀ - α) = -(4 / 5) := by
    rw [Real.sin_sub, hsin_a0, hcos_α, hcos_a0, hsin_α]; norm_num
  have hcos_shift0 : ∀ t : ℝ, Real.cos (a₀ + t) = (4 / 5) * Real.cos t + (3 / 5) * Real.sin t := by
    intro t; rw [Real.cos_add, hcos_a0, hsin_a0]; ring
  have hsin_shift0 : ∀ t : ℝ, Real.sin (a₀ + t) = -(3 / 5) * Real.cos t + (4 / 5) * Real.sin t := by
    intro t; rw [Real.sin_add, hsin_a0, hcos_a0]
  have hcos_shift1 : ∀ t : ℝ, Real.cos (a₀ + t - α) = (3 / 5) * Real.cos t + (4 / 5) * Real.sin t := by
    intro t
    rw [show a₀ + t - α = (a₀ - α) + t by ring, Real.cos_add, hcos_a1, hsin_a1]; ring
  have hsin_shift1 : ∀ t : ℝ, Real.sin (a₀ + t - α) = -(4 / 5) * Real.cos t + (3 / 5) * Real.sin t := by
    intro t
    rw [show a₀ + t - α = (a₀ - α) + t by ring, Real.sin_add, hsin_a1, hcos_a1]
  -- Nominal evaluation hits `1/2` identically on all 4 vertices
  have heval0 : evalSDFOnRect α linfNorm q₀ = fun _ : Fin 4 => (1 / 2 : ℝ) := by
    ext k; fin_cases k
    · change max |0 + (5 / 8 : ℝ) * Real.cos a₀| |0 + (5 / 8 : ℝ) * Real.sin a₀| = 1 / 2
      rw [hcos_a0, hsin_a0]; norm_num
    · change max |0 + (5 / 8 : ℝ) * Real.cos (a₀ - α)| |0 + (5 / 8 : ℝ) * Real.sin (a₀ - α)| = 1 / 2
      rw [hcos_a1, hsin_a1]; norm_num
    · change max |0 - (5 / 8 : ℝ) * Real.cos a₀| |0 - (5 / 8 : ℝ) * Real.sin a₀| = 1 / 2
      rw [hcos_a0, hsin_a0]; norm_num
    · change max |0 - (5 / 8 : ℝ) * Real.cos (a₀ - α)| |0 - (5 / 8 : ℝ) * Real.sin (a₀ - α)| = 1 / 2
      rw [hcos_a1, hsin_a1]; norm_num
  -- Exact rational Jacobian CLE with `‖L.symm‖ ≤ 8/3`
  let JR : Matrix (Fin 4) (Fin 4) ℝ := bm10c_JQ.map Rat.cast
  let BR : Matrix (Fin 4) (Fin 4) ℝ := bm10c_BQ.map Rat.cast
  have hJB : JR * BR = 1 := by
    have hq : bm10c_JQ * bm10c_BQ = 1 := by decide +kernel
    ext i j
    have hij := congrArg (fun q : ℚ => (q : ℝ)) (congrFun (congrFun hq i) j)
    simpa [JR, BR, Matrix.mul_apply, Matrix.one_apply, apply_ite] using hij
  have hBJ : BR * JR = 1 := by
    have hq : bm10c_BQ * bm10c_JQ = 1 := by decide +kernel
    ext i j
    have hij := congrArg (fun q : ℚ => (q : ℝ)) (congrFun (congrFun hq i) j)
    simpa [JR, BR, Matrix.mul_apply, Matrix.one_apply, apply_ite] using hij
  let L : Vec 4 ≃L[ℝ] Vec 4 := matToCLE JR BR hJB hBJ
  have hL_norm : ‖(L.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ (8 / 3 : ℝ) := by
    rw [matToCLE_symm_toCLM]
    refine opNorm_matToCLM_le BR (by norm_num) (fun r => ?_)
    have hq : ∀ i : Fin 4, ∑ k : Fin 4, |bm10c_BQ i k| ≤ 8 / 3 := by decide +kernel
    have hR := (Rat.cast_le (K := ℝ)).2 (hq r)
    simpa [BR, Rat.cast_sum, Rat.cast_abs] using hR
  -- Closed-form remainder of `evalSDFOnRect α linfNorm` on `‖x‖ ≤ 1/50` (all 4 vertices stay strictly in open facets)
  have hrem_u : ∀ x : Vec 4, ‖x‖ ≤ (1 / 50 : ℝ) →
      evalSDFOnRect α linfNorm (q₀ + x) - evalSDFOnRect α linfNorm q₀ - L x =
      ![ (4 / 5) * (5 / 8 + x 2) * (Real.cos (x 3) - 1) + (3 / 5) * x 2 * Real.sin (x 3) +
            (3 / 8) * (Real.sin (x 3) - x 3),
         (4 / 5) * (5 / 8 + x 2) * (Real.cos (x 3) - 1) - (3 / 5) * x 2 * Real.sin (x 3) -
            (3 / 8) * (Real.sin (x 3) - x 3),
         (4 / 5) * (5 / 8 + x 2) * (Real.cos (x 3) - 1) + (3 / 5) * x 2 * Real.sin (x 3) +
            (3 / 8) * (Real.sin (x 3) - x 3),
         (4 / 5) * (5 / 8 + x 2) * (Real.cos (x 3) - 1) - (3 / 5) * x 2 * Real.sin (x 3) -
            (3 / 8) * (Real.sin (x 3) - x 3) ] := by
    intro x hx
    have hx_i : ∀ i : Fin 4, |x i| ≤ 1 / 50 := (norm_vec_le_iff (by norm_num)).1 hx
    have hx0 := abs_le.1 (hx_i 0)
    have hx1 := abs_le.1 (hx_i 1)
    have hx2 := abs_le.1 (hx_i 2)
    have hx3 := abs_le.1 (hx_i 3)
    have hcos_ge : (4999 / 5000 : ℝ) ≤ Real.cos (x 3) := by
      have hc1 := abs_cos_sub_one_le (x 3)
      have hsq : x 3 ^ 2 / 2 ≤ 1 / 5000 := by
        have : |x 3| ^ 2 ≤ (1 / 50 : ℝ) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hx_i 3) 2
        rw [sq_abs] at this; linarith
      linarith [(abs_le.1 (hc1.trans hsq)).1]
    have hcos_le : Real.cos (x 3) ≤ 1 := Real.cos_le_one _
    have hsin_abs : |Real.sin (x 3)| ≤ 1 / 50 := Real.abs_sin_le_abs.trans (hx_i 3)
    have hsin_b := abs_le.1 hsin_abs
    rw [heval0]
    ext k
    fin_cases k
    · -- East facet: `x_coord > |y_coord|`
      have hpx : (0 : ℝ) < (0 + x 0) + (5 / 8 + x 2) * Real.cos (a₀ + x 3) := by
        rw [hcos_shift0]; nlinarith
      have hdom : |(0 + x 1) + (5 / 8 + x 2) * Real.sin (a₀ + x 3)| ≤
          (0 + x 0) + (5 / 8 + x 2) * Real.cos (a₀ + x 3) := by
        rw [abs_le, hcos_shift0, hsin_shift0]; constructor <;> nlinarith
      change max |(0 + x 0) + (5 / 8 + x 2) * Real.cos (a₀ + x 3)|
            |(0 + x 1) + (5 / 8 + x 2) * Real.sin (a₀ + x 3)| - 1 / 2 - (JR.mulVec x) 0 = _
      rw [abs_of_pos hpx, max_eq_left hdom, hcos_shift0]
      simp [JR, bm10c_JQ, Matrix.mulVec, dotProduct, Fin.sum_univ_four]; ring
    · -- South facet: `-y_coord > |x_coord|`
      have hpy : (0 + x 1) + (5 / 8 + x 2) * Real.sin (a₀ + x 3 - α) < 0 := by
        rw [hsin_shift1]; nlinarith
      have hdom : |(0 + x 0) + (5 / 8 + x 2) * Real.cos (a₀ + x 3 - α)| ≤
          -((0 + x 1) + (5 / 8 + x 2) * Real.sin (a₀ + x 3 - α)) := by
        rw [abs_le, hcos_shift1, hsin_shift1]; constructor <;> nlinarith
      change max |(0 + x 0) + (5 / 8 + x 2) * Real.cos (a₀ + x 3 - α)|
            |(0 + x 1) + (5 / 8 + x 2) * Real.sin (a₀ + x 3 - α)| - 1 / 2 - (JR.mulVec x) 1 = _
      rw [abs_of_neg hpy, max_eq_right hdom, hsin_shift1]
      simp [JR, bm10c_JQ, Matrix.mulVec, dotProduct, Fin.sum_univ_four]; ring
    · -- West facet: `-x_coord > |y_coord|`
      have hpx : (0 + x 0) - (5 / 8 + x 2) * Real.cos (a₀ + x 3) < 0 := by
        rw [hcos_shift0]; nlinarith
      have hdom : |(0 + x 1) - (5 / 8 + x 2) * Real.sin (a₀ + x 3)| ≤
          -((0 + x 0) - (5 / 8 + x 2) * Real.cos (a₀ + x 3)) := by
        rw [abs_le, hcos_shift0, hsin_shift0]; constructor <;> nlinarith
      change max |(0 + x 0) - (5 / 8 + x 2) * Real.cos (a₀ + x 3)|
            |(0 + x 1) - (5 / 8 + x 2) * Real.sin (a₀ + x 3)| - 1 / 2 - (JR.mulVec x) 2 = _
      rw [abs_of_neg hpx, max_eq_left hdom, hcos_shift0]
      simp [JR, bm10c_JQ, Matrix.mulVec, dotProduct, Fin.sum_univ_four]; ring
    · -- North facet: `y_coord > |x_coord|`
      have hpy : (0 : ℝ) < (0 + x 1) - (5 / 8 + x 2) * Real.sin (a₀ + x 3 - α) := by
        rw [hsin_shift1]; nlinarith
      have hdom : |(0 + x 0) - (5 / 8 + x 2) * Real.cos (a₀ + x 3 - α)| ≤
          (0 + x 1) - (5 / 8 + x 2) * Real.sin (a₀ + x 3 - α) := by
        rw [abs_le, hcos_shift1, hsin_shift1]; constructor <;> nlinarith
      change max |(0 + x 0) - (5 / 8 + x 2) * Real.cos (a₀ + x 3 - α)|
            |(0 + x 1) - (5 / 8 + x 2) * Real.sin (a₀ + x 3 - α)| - 1 / 2 - (JR.mulVec x) 3 = _
      rw [abs_of_pos hpy, max_eq_right hdom, hsin_shift1]
      simp [JR, bm10c_JQ, Matrix.mulVec, dotProduct, Fin.sum_univ_four]; ring
  -- Remainder Lipschitz bound `lam = 1/10` on `‖x‖ ≤ 1/50`
  have hLip_u : ∀ x₁ x₂ : Vec 4, ‖x₁‖ ≤ (1 / 50 : ℝ) → ‖x₂‖ ≤ (1 / 50 : ℝ) →
      ‖(evalSDFOnRect α linfNorm (q₀ + x₁) - evalSDFOnRect α linfNorm q₀ - L x₁) -
       (evalSDFOnRect α linfNorm (q₀ + x₂) - evalSDFOnRect α linfNorm q₀ - L x₂)‖ ≤
        (1 / 10 : ℝ) * ‖x₁ - x₂‖ := fun x₁ x₂ hx₁ hx₂ => by
    rw [hrem_u x₁ hx₁, hrem_u x₂ hx₂]
    exact bm10c_trig_lip x₁ x₂ hx₁ hx₂
  -- Directly invoke `sdf_inverted_picket_perturbed` on `u = linfNorm`, `u_tilde = linfNorm + δu`!
  have hδ0' : ‖evalSDFOnRect α (fun p => linfNorm p + δu p) q₀ - evalSDFOnRect α linfNorm q₀‖ ≤
      (3 / 800 : ℝ) := by
    have heq : evalSDFOnRect α (fun p => linfNorm p + δu p) q₀ - evalSDFOnRect α linfNorm q₀ =
        evalSDFOnRect α δu q₀ := by
      ext k; simp [evalSDFOnRect]
    rw [heq]; exact hδ0
  have hδLip' : ∀ x₁ x₂ : Vec 4, ‖x₁‖ ≤ (1 / 50 : ℝ) → ‖x₂‖ ≤ (1 / 50 : ℝ) →
      ‖(evalSDFOnRect α (fun p => linfNorm p + δu p) (q₀ + x₁) - evalSDFOnRect α linfNorm (q₀ + x₁)) -
       (evalSDFOnRect α (fun p => linfNorm p + δu p) (q₀ + x₂) - evalSDFOnRect α linfNorm (q₀ + x₂))‖ ≤
        (1 / 20 : ℝ) * ‖x₁ - x₂‖ := by
    intro x₁ x₂ hx₁ hx₂
    have heq : (evalSDFOnRect α (fun p => linfNorm p + δu p) (q₀ + x₁) - evalSDFOnRect α linfNorm (q₀ + x₁)) -
        (evalSDFOnRect α (fun p => linfNorm p + δu p) (q₀ + x₂) - evalSDFOnRect α linfNorm (q₀ + x₂)) =
        evalSDFOnRect α δu (q₀ + x₁) - evalSDFOnRect α δu (q₀ + x₂) := by
      ext k; simp [evalSDFOnRect]
    rw [heq]; exact hδLip x₁ x₂ hx₁ hx₂
  have htarget : 2 * (8 / 3 : ℝ) * (‖(fun _ : Fin 4 => (1 / 2 : ℝ)) - evalSDFOnRect α linfNorm q₀‖ +
      (3 / 800 : ℝ)) ≤ (1 / 50 : ℝ) := by
    rw [heval0, sub_self, norm_zero]; norm_num
  have hq0_2 : (1 / 50 : ℝ) < q₀ 2 := by simp [q₀]; norm_num
  obtain ⟨q, hq_norm, hq2, hchuck, hinj, hhit, huniq⟩ :=
    sdf_inverted_picket_perturbed α (1 / 2) linfNorm (fun p => linfNorm p + δu p) q₀ L
      (C₀ := 8 / 3) (r₀ := 1 / 50) (lam := 1 / 10) (lam_δ := 1 / 20) (η₀ := 3 / 800)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      hq0_2 hL_norm hLip_u hδ0' hδLip' (by norm_num) htarget
  exact ⟨q, hq_norm, hq2, hchuck, hinj ⟨hα_pos, hα_lt_pi⟩, hhit, huniq⟩

end GraspCert
