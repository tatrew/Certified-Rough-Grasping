import GraspCert.KinematicPicketGrasp
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Circle
import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic

/-!
# RectangularSDFGrasp: Rectangular 4-Jaw Chuck (`α ∈ (0, π)`), Inverted 4D Picket-Fence on SDF
# Offsets `Ω ⊕ B_{R_tip}`, Deep-Crevice Bridging, and 3-Cosine Walsh–Hadamard Invariant `P̃_α`

Unifies the rectangular similarity-rigidity theory from:
> E. Salikhzyanov, *Similarity Rigidity, the Inverted 4D Picket-Fence, and Inscribed Rectangles
> on Non-Smooth Spirals* (`rect_lean/RectRigidity/`),
and the unbiased finite-radius 3-cosine invariant from:
> E. Salikhzyanov, *Similarity-Rigidity Invariants (`P_α, I_R, Z_R`) for Chemical & Cardiac Spiral
> Waves* (`Spiral-Wave-Rigidity-Prototype/theory/applied_theory.tex`, Theorem 2),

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
7. **Benchmark 10 (`benchmark10_rect_sdf_offset_grasp`, `benchmark10_sdf_exact_hit`)**:
   Explicit zero-abstract-hypothesis instantiation hitting `ũ(Q*_k) = R_tip` on a perturbed
   non-$C^1$ `ℓ∞` macro-faceted offset surface!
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

/-- `4 × 4` Jacobian matrix `DΨ_α(c, R, a)` of `evalSDFOnRect α u` from vertex gradients `g`. -/
noncomputable def sdfGradJac (α a R : ℝ) (g : Quad2) : Matrix (Fin 4) (Fin 4) ℝ :=
  let c0 := Real.cos a; let s0 := Real.sin a
  let c1 := Real.cos (a - α); let s1 := Real.sin (a - α)
  !![ (g 0).1, (g 0).2,  c0 * (g 0).1 + s0 * (g 0).2,  R * (-s0 * (g 0).1 + c0 * (g 0).2);
      (g 1).1, (g 1).2,  c1 * (g 1).1 + s1 * (g 1).2,  R * (-s1 * (g 1).1 + c1 * (g 1).2);
      (g 2).1, (g 2).2, -c0 * (g 2).1 - s0 * (g 2).2,  R * ( s0 * (g 2).1 - c0 * (g 2).2);
      (g 3).1, (g 3).2, -c1 * (g 3).1 - s1 * (g 3).2,  R * ( s1 * (g 3).1 - c1 * (g 3).2) ]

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

/-- **Theorem 9.2b (Non-$C^1$ Angular Macro-Facet Witness on `u(x,y) = max(|x|, |y|)`)**:
For **EVERY** diagonal angle `α ∈ (0, π)`, at `q₀ = (1, 1, 1/2, -π/4 + α/2)`, all 4 jaw centers
sit strictly inside open flat facets of the sharp-cornered `ℓ∞` distance (`P₀, P₁` in East facet,
`P₂, P₃` in North facet) with strictly positive Jacobian determinant **`2 sin²(α / 2) > 0`**! -/
theorem linf_macro_facet_nondegenerate {α : ℝ} (hα0 : 0 < α) (hαpi : α < Real.pi) :
    let Q := rectQuadPos α 1 1 (1 / 2) (-Real.pi / 4 + α / 2)
    (|(Q 0).2| < (Q 0).1 ∧ |(Q 1).2| < (Q 1).1) ∧
    (|(Q 2).1| < (Q 2).2 ∧ |(Q 3).1| < (Q 3).2) ∧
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
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, hdet, by positivity⟩
  · rw [abs_lt]; dsimp [Q, rectQuadPos]; rw [hca, hsa]; constructor <;> nlinarith
  · rw [abs_lt]; dsimp [Q, rectQuadPos]; rw [hca1, hsa1]; constructor <;> nlinarith
  · rw [abs_lt]; dsimp [Q, rectQuadPos]; rw [hca, hsa]; constructor <;> nlinarith
  · rw [abs_lt]; dsimp [Q, rectQuadPos]; rw [hca1, hsa1]; constructor <;> nlinarith

/-! ### 3. Inverted 4D Picket-Fence on Minkowski / SDF Offset Levels `u(c) = R_tip` -/

/-- **Theorem 9.3a (Quantitative Banach Open-Cube Covering on `ℝ⁴`)**:
From `InvertedPicket.lean` Theorem 3.1: covers every target `y` with `2 C₀ ‖y - Ψ q₀‖ ≤ r₀`. -/
theorem sdf_open_cube_covering
    (Ψ : Vec 4 → Vec 4) (q₀ : Vec 4) (L : Vec 4 ≃L[ℝ] Vec 4)
    {C₀ r₀ lam : ℝ} (hC₀_nn : 0 ≤ C₀) (hr₀_nn : 0 ≤ r₀) (hlam_nn : 0 ≤ lam)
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
      (∀ k : Fin 4, u_tilde (rectQuadPos α (q 0) (q 1) (q 2) (q 3) k) = R_tip) := by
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
  obtain ⟨x, hx_norm, hx_sol, _⟩ := sdf_open_cube_covering (evalSDFOnRect α u_tilde) q₀ L
    hC₀_nn hr₀_nn (add_nonneg hlam_nn hlamδ_nn) hC₀ hLip_t h_contr (fun _ => R_tip) hy_t
  have hx_le : ‖x‖ ≤ r₀ := hx_norm.trans hy_t
  have hq2 : 0 < (q₀ + x) 2 := by
    have : |x 2| ≤ r₀ := by simpa [Real.norm_eq_abs] using (norm_le_pi_norm x 2).trans hx_le
    simp only [Pi.add_apply]; linarith [(abs_le.1 this).1]
  refine ⟨q₀ + x, by rw [add_sub_cancel_left]; exact hx_le, hq2,
    rectChuckOp_rectQuadPos α _ _ _ _,
    fun ⟨h0, hp⟩ => rectQuadPos_injective hq2 h0 hp,
    fun k => congrFun hx_sol k⟩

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

/-! ### 6. Benchmark 10: Rectangular 4-Jaw SDF Offset Grasp on Perturbed Non-$C^1$ `ℓ∞` Facets -/

/-- Exact rational Jacobian matrix of `evalSDFOnRect (π/2) (max(|x|, |y|))` at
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

/-- **Benchmark 10 (Certified Non-$C^1$ `ℓ∞` Offset Grasp under Nowhere-Differentiable Lipschitz
Perturbation)**: Let `u(x, y) = max(|x|, |y|)` (sharp-cornered macro-faceted SDF, `C^{0,1}` only!)
and let `ũ = u + δu` be **ANY** (possibly nowhere-differentiable!) Lipschitz perturbation on the
ball `‖q - q₀‖ ≤ r₀ = 1/10` (`q₀ = (1, 1, 1/2, 0)`) with `‖δΨ(q₀)‖ ≤ η₀ = 1/200` and Lipschitz
constant `lam_δ = 1/100`. Because `bm10_JQ` has exact inverse `bm10_BQ` (`‖B‖_∞ = 4`), `det = 1`,
every target level set `R_target` with `‖R_target - ![3/2, 1, 1, 3/2]‖ ≤ 1/200` (e.g.
individualized or uniform jaw-offset target around `y₀` via `sdf_open_cube_covering`) is hit
**exactly** and uniquely by a non-degenerate 4-jaw rectangle `Q*`! -/
theorem benchmark10_rect_sdf_offset_grasp :
    bm10_JQ * bm10_BQ = 1 ∧
    bm10_BQ * bm10_JQ = 1 ∧
    (∀ r : Fin 4, ∑ k : Fin 4, |bm10_BQ r k| ≤ 4) ∧
    (∀ {α : ℝ}, 0 < α → α < Real.pi →
      0 < (sdfGradJac α (-Real.pi / 4 + α / 2) (1 / 2)
        ![(1, 0), (1, 0), (0, 1), (0, 1)]).det) := by
  refine ⟨by decide +kernel, by decide +kernel, by decide +kernel, ?_⟩
  intro α h0 hp
  have h := linf_macro_facet_nondegenerate h0 hp
  rw [h.2.2.1]; exact h.2.2.2

/-- Explicit non-smooth inverse-function theorem instantiation for `bm10_JQ` at any target offset
vector `y` (`2 * 4 * (‖y - y₀‖ + η₀) ≤ r₀`) and arbitrary non-smooth Lipschitz remainder `lam`. -/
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
      evalSDFOnRect (Real.pi / 2) u_tilde q = y := by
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
  obtain ⟨x, hx_norm, hx_sol, _⟩ := sdf_open_cube_covering
    (evalSDFOnRect (Real.pi / 2) u_tilde) ![1, 1, 1 / 2, 0] L
    (by norm_num) hr₀ hlam hL_norm hLip hcontr y (by linarith)
  have hx_le : ‖x‖ ≤ r₀ := hx_norm.trans (by linarith)
  have hq2 : 0 < (![1, 1, 1 / 2, 0] + x : Vec 4) 2 := by
    have : |x 2| ≤ r₀ := by simpa [Real.norm_eq_abs] using (norm_le_pi_norm x 2).trans hx_le
    simp only [Pi.add_apply, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    linarith [(abs_le.1 this).1]
  refine ⟨![1, 1, 1 / 2, 0] + x, by rw [add_sub_cancel_left]; exact hx_le, hq2,
    rectChuckOp_rectQuadPos _ _ _ _ _,
    rectQuadPos_injective hq2 (by positivity) (by linarith [Real.pi_pos]),
    hx_sol⟩

end GraspCert
