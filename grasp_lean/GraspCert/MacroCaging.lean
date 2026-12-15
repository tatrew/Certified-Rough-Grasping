import GraspCert.FiniteTipFilter
import Mathlib.Topology.Order.Basic
import Mathlib.Topology.MetricSpace.Basic

/-!
# MacroCaging: 2D & 3D Sandwich Caging Theorems for Large-Amplitude Roughness (`η ~ 0.05..0.35`)

When roughness amplitude `η` becomes comparable to the fingertip radius `R_tip` or object size,
first-order instantaneous form-closure can fail due to local normal flips (as seen in Sim 1 at
`η ≈ 0.023`). **Caging** (topological entrapment) remains strictly valid with **zero**
differentiability, **zero** surface normals, and **zero** friction (`μ = 0`)!

This module formalizes:
1. **Universal Simplex Gap-Blocking Lemma (`simplex_gap_blocking`)**:
   For ANY finite set of finger centers `v : Fin k → Fin n → ℝ` enclosed in a ball of radius
   `R_cov` around `o` (edge midpoint in 2D; face circumcenter/centroid in 3D — handles acute,
   right, AND obtuse triangles uniformly!), every convex combination `q = ∑ λ_i v_i` satisfies
   `∑ λ_i ‖q - v_i‖₂² = ∑ λ_i ‖v_i - o‖₂² - ‖q - o‖₂² ≤ R_cov²`, so `∃ i, ‖q - v_i‖₂ ≤ R_cov`.
2. **Dimension-Independent First-Exit Sandwich Caging (`sandwich_caging_polytope`)**:
   If a body `Ω ⊆ ℝⁿ` (arbitrarily rough, fractal, or even non-rectifiable!) contains the inner
   ball `B_{r_in}(0)` and every boundary face of a convex cage `P = {x | ∀ f, ⟨x, ν_f⟩ ≤ β_f}`
   (`0 ∈ int P`) is covered by the strict inflated balls `⋃_j B_{R_tip + r_in}(c_j)`, then EVERY
   continuous rigid-body escape trajectory `(x(t), Q(t))` (`x(0) = 0`, `x(1) ∉ int P`, `Q(t) ∈ O(n)`)
   must strictly penetrate some fingertip ball `B_{R_tip}(c_j)` at the first exit time `t*`.
3. **Concrete 2D (`sandwich_caging_2D`) and 3D (`sandwich_caging_3D`) 4-Finger Specializations**.
4. **Macro-Caging Benchmarks**:
   * **BM8a** (`benchmark8a_bm1_caging_eta_005`): Current BM1 4-finger square strictly cages every
     rough square up to **`η = 1/20 = 0.05`** (`17,500 ×` above BM1's `1/350000`).
   * **BM8b** (`benchmark8b_balanced_caging_eta_016`, `benchmark8b_symmetric_caging_eta_025`):
     Balanced (`offset = 1/5`, retaining form-closure!) cages up to **`η = 1/6 ≈ 0.167`**;
     symmetric diamond cages up to **`η = 1/4 = 0.25`** (quarter of body half-width!).
   * **BM8c** (`benchmark8c_3D_4sphere_tetra_caging`, `_rtip2`): 3D **4-finger tetrahedral**
     caging of ANY rough/fractal body inside `[1 - η, 1 + η]` for **`η = 1/20 = 0.05`**
     (`R_tip = 1`) and **`η = 1/12 ≈ 0.083`** (`R_tip = 2`).
-/

namespace GraspCert

/-! ### 1. Universal Simplex Gap-Blocking Identity (Arbitrary Dimension) -/

/-- Exact variance / parallel-axis identity for any convex combination `q = ∑ λ_i v_i`. -/
lemma convex_comb_sq_dist_identity {n k : ℕ}
    (v : Fin k → Fin n → ℝ) (o : Fin n → ℝ) (lam : Fin k → ℝ)
    (hsum : ∑ i : Fin k, lam i = 1) :
    let q : Fin n → ℝ := fun c => ∑ i : Fin k, lam i * v i c
    ∑ i : Fin k, lam i * eucNormSq (fun c => q c - v i c) =
      (∑ i : Fin k, lam i * eucNormSq (fun c => v i c - o c)) -
        eucNormSq (fun c => q c - o c) := by
  intro q
  have hcoord : ∀ c : Fin n,
      ∑ i : Fin k, lam i * (q c - v i c) ^ 2 =
        (∑ i : Fin k, lam i * (v i c - o c) ^ 2) - (q c - o c) ^ 2 := by
    intro c
    have hq_o : ∑ i : Fin k, lam i * (v i c - o c) = q c - o c := by
      have h1 : ∑ i : Fin k, lam i * (v i c - o c) =
          (∑ i : Fin k, lam i * v i c) - (∑ i : Fin k, lam i) * o c := by
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [h1, hsum, one_mul]
    calc ∑ i : Fin k, lam i * (q c - v i c) ^ 2
        = ∑ i : Fin k, lam i * ((v i c - o c) ^ 2 -
            2 * (q c - o c) * (v i c - o c) + (q c - o c) ^ 2) := by
          refine Finset.sum_congr rfl (fun i _ => by ring)
      _ = (∑ i : Fin k, lam i * (v i c - o c) ^ 2) -
          2 * (q c - o c) * (∑ i : Fin k, lam i * (v i c - o c)) +
          (∑ i : Fin k, lam i) * (q c - o c) ^ 2 := by
          simp only [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib,
            ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun i _ => by ring)
      _ = (∑ i : Fin k, lam i * (v i c - o c) ^ 2) - (q c - o c) ^ 2 := by
          rw [hq_o, hsum]; ring
  simp only [eucNormSq, Finset.mul_sum]
  rw [Finset.sum_comm]
  conv_rhs =>
    rw [Finset.sum_comm, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl (fun c _ => hcoord c)

/-- **Theorem 7.1 (Universal Simplex Gap-Blocking Lemma)**:
If vertices `v : Fin k → Fin n → ℝ` all satisfy `‖v_i - o‖₂² < R²` around any point `o`
(e.g., edge midpoint in 2D, face circumcenter in 3D), then EVERY point `q` in `conv{v_i}`
satisfies `∃ i, ‖q - v_i‖₂² < R²` (hence strictly `< R` for `R > 0`). Works identically for
edges, acute triangles, AND obtuse triangles! -/
theorem simplex_gap_blocking {n k : ℕ}
    (v : Fin k → Fin n → ℝ) (o : Fin n → ℝ) (lam : Fin k → ℝ) {R_sq : ℝ}
    (hnn : ∀ i, 0 ≤ lam i) (hsum : ∑ i : Fin k, lam i = 1)
    (hcov : ∀ i, eucNormSq (fun c => v i c - o c) < R_sq) :
    ∃ i : Fin k, eucNormSq (fun c => (∑ j, lam j * v j c) - v i c) < R_sq := by
  by_contra hall
  push Not at hall
  have hge : R_sq ≤ ∑ i : Fin k, lam i *
      eucNormSq (fun c => (∑ j, lam j * v j c) - v i c) := by
    calc R_sq = (∑ i : Fin k, lam i) * R_sq := by rw [hsum, one_mul]
      _ = ∑ i : Fin k, lam i * R_sq := Finset.sum_mul _ _ _
      _ ≤ ∑ i : Fin k, lam i * eucNormSq (fun c => (∑ j, lam j * v j c) - v i c) :=
          Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (hall i) (hnn i))
  have hid := convex_comb_sq_dist_identity v o lam hsum
  have hne : ∃ i₀ : Fin k, 0 < lam i₀ := by
    by_contra h0; push Not at h0
    have : ∑ i : Fin k, lam i ≤ 0 := Finset.sum_nonpos (fun i _ => h0 i)
    linarith
  obtain ⟨i₀, hi₀⟩ := hne
  have hlt : ∑ i : Fin k, lam i * eucNormSq (fun c => v i c - o c) < R_sq := by
    have hsum_lt : ∑ i : Fin k, lam i * eucNormSq (fun c => v i c - o c) <
        ∑ i : Fin k, lam i * R_sq := by
      refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (le_of_lt (hcov i)) (hnn i))
        ⟨i₀, Finset.mem_univ i₀, mul_lt_mul_of_pos_left (hcov i₀) hi₀⟩
    rwa [← Finset.sum_mul, hsum, one_mul] at hsum_lt
  linarith [eucNormSq_nonneg (fun c => (∑ j, lam j * v j c) - o c)]

/-- 2-vertex edge specialization: if `‖a - b‖₂² < 4 R²`, every point on segment `[a, b]` lies
strictly within distance `R` of either `a` or `b`. -/
theorem edge_gap_blocking {n : ℕ} (a b : Fin n → ℝ) {t R : ℝ}
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1) (hR : 0 < R)
    (hgap : eucNormSq (fun c => a c - b c) < (2 * R) ^ 2) :
    let q : Fin n → ℝ := fun c => (1 - t) * a c + t * b c
    eucNorm (fun c => q c - a c) < R ∨ eucNorm (fun c => q c - b c) < R := by
  intro q
  by_cases h : t ≤ 1 / 2
  · left
    have hsq : eucNormSq (fun c => q c - a c) = t ^ 2 * eucNormSq (fun c => a c - b c) := by
      simp only [eucNormSq, q, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun c _ => by ring)
    have hlt : eucNormSq (fun c => q c - a c) < R ^ 2 := by
      rw [hsq]
      have ht2 : t ^ 2 ≤ 1 / 4 := by nlinarith
      nlinarith [eucNormSq_nonneg (fun c => a c - b c)]
    unfold eucNorm; rwa [Real.sqrt_lt' hR]
  · right
    have hsq : eucNormSq (fun c => q c - b c) = (1 - t) ^ 2 * eucNormSq (fun c => a c - b c) := by
      simp only [eucNormSq, q, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun c _ => by ring)
    have hlt : eucNormSq (fun c => q c - b c) < R ^ 2 := by
      rw [hsq]
      have ht2 : (1 - t) ^ 2 ≤ 1 / 4 := by nlinarith
      nlinarith [eucNormSq_nonneg (fun c => a c - b c)]
    unfold eucNorm; rwa [Real.sqrt_lt' hR]

/-! ### 2. Dimension-Independent First-Exit Sandwich Caging Theorem -/

/-- **Theorem 7.2 (General Continuous Rigid-Body Sandwich Caging on `ℝⁿ`)**:
Let `Ω ⊆ Fin n → ℝ` be **ANY** body containing the closed inner ball `B_{r_in}(0)` (arbitrarily
rough, non-smooth, fractal, or even disconnected boundary!). Let `c : Fin m → Fin n → ℝ` be rigid
spherical fingertips of radius `R_tip > 0`, and let `P = {x | ∀ f, ⟨x, ν f⟩ ≤ β f}` be a convex
cage around `0` (`0 < β f`) such that every point `x` on any boundary face `{x ∈ P | ⟨x, ν f⟩ = β f}`
satisfies `∃ j, ‖x - c j‖₂ < R_tip + r_in`.

Then for EVERY continuous translation trajectory `x : ℝ → Fin n → ℝ` on `[0, 1]` starting at
`x 0 = 0` and escaping the strict interior (`∃ f, β f ≤ ⟨x 1, ν f⟩`), and ANY family of
orthogonal rotations `Q : ℝ → (Fin n → ℝ) → (Fin n → ℝ)`, there exist a collision time
`t* ∈ [0, 1]`, a fingertip `j`, and a material point `p ∈ Ω` strictly penetrating `B_{R_tip}(c j)`. -/
theorem sandwich_caging_polytope {n m F : ℕ}
    (Ω : Set (Fin n → ℝ)) (c : Fin m → Fin n → ℝ)
    (ν : Fin F → Fin n → ℝ) (β : Fin F → ℝ)
    {R_tip r_in : ℝ} (hRtip : 0 < R_tip) (hrin : 0 < r_in)
    (hinner_ball : ∀ p : Fin n → ℝ, eucNorm p ≤ r_in → p ∈ Ω)
    (hβ_pos : ∀ f : Fin F, 0 < β f)
    (hface_blocked : ∀ (x : Fin n → ℝ) (f : Fin F),
      (∀ f', eucDot x (ν f') ≤ β f') → eucDot x (ν f) = β f →
      ∃ j : Fin m, eucNorm (fun i => x i - c j i) < R_tip + r_in)
    (x : ℝ → Fin n → ℝ) (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0) (hx1 : ∃ f : Fin F, β f ≤ eucDot (x 1) (ν f))
    (Q : ℝ → (Fin n → ℝ) → (Fin n → ℝ))
    (hQ_iso : ∀ t p, eucNormSq (Q t p) = eucNormSq p)
    (hQ_surj : ∀ t, Function.Surjective (Q t)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin m, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + Q t p i) - c j i) < R_tip := by
  let S : Set ℝ := {t ∈ Set.Icc (0 : ℝ) 1 | ∃ f : Fin F, β f ≤ eucDot (x t) (ν f)}
  have hS_ne : S.Nonempty := ⟨1, ⟨⟨by norm_num, le_rfl⟩, hx1⟩⟩
  have hS_bdd : BddBelow S := ⟨0, fun t ht => ht.1.1⟩
  have hdot_cont : ∀ f : Fin F, ContinuousOn (fun t => eucDot (x t) (ν f)) (Set.Icc 0 1) := by
    intro f
    unfold eucDot
    have hsum : ∀ S : Finset (Fin n),
        ContinuousOn (fun t => ∑ i ∈ S, x t i * ν f i) (Set.Icc 0 1) := fun S => by
      induction S using Finset.induction_on with
      | empty => simpa using continuousOn_const
      | @insert a s ha ih =>
        have : (fun t => ∑ i ∈ insert a s, x t i * ν f i) =
            fun t => x t a * ν f a + ∑ i ∈ s, x t i * ν f i := by
          ext t; exact Finset.sum_insert ha
        rw [this]
        exact (((continuous_apply a).comp_continuousOn hx_cont).mul continuousOn_const).add ih
    exact hsum Finset.univ
  have hS_closed : IsClosed S := by
    have hEq : S = ⋃ f : Fin F, {t ∈ Set.Icc (0 : ℝ) 1 | β f ≤ eucDot (x t) (ν f)} := by
      ext t; simp [S]
    rw [hEq]
    refine isClosed_iUnion_of_finite (fun f => ?_)
    exact (hdot_cont f).preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici
  set tstar := sInf S
  have htstar_mem : tstar ∈ S := hS_closed.csInf_mem hS_ne hS_bdd
  have htstar_Icc : tstar ∈ Set.Icc (0 : ℝ) 1 := htstar_mem.1
  have htstar_pos : 0 < tstar := by
    rcases eq_or_lt_of_le htstar_Icc.1 with h0 | hpos
    · exfalso
      rcases htstar_mem.2 with ⟨f, hf⟩
      rw [← h0, hx0] at hf
      have hz : eucDot (0 : Fin n → ℝ) (ν f) = 0 := by simp [eucDot]
      linarith [hβ_pos f]
    · exact hpos
  -- For every `f'`, `⟨x t*, ν f'⟩ ≤ β f'` (otherwise strictly `>` on `(t* - δ, t*]`, contradicting `sInf`)
  have hle_all : ∀ f' : Fin F, eucDot (x tstar) (ν f') ≤ β f' := by
    intro f'
    by_contra hgt
    push Not at hgt
    have hcont_at := (hdot_cont f').continuousWithinAt htstar_Icc
    rw [Metric.continuousWithinAt_iff] at hcont_at
    obtain ⟨δ, hδ_pos, hδ⟩ := hcont_at (eucDot (x tstar) (ν f') - β f') (by linarith)
    set t' := max 0 (tstar - δ / 2)
    have ht'_Icc : t' ∈ Set.Icc (0 : ℝ) 1 := ⟨le_max_left _ _, by
      exact max_le (by norm_num) (by linarith [htstar_Icc.2])⟩
    have ht'_lt : t' < tstar := max_lt htstar_pos (by linarith)
    have hdist : dist t' tstar < δ := by
      rw [Real.dist_eq, abs_of_neg (by linarith)]
      have : tstar - δ / 2 ≤ t' := le_max_right _ _
      linarith
    have hval := hδ ht'_Icc hdist
    rw [Real.dist_eq] at hval
    have hmem : t' ∈ S := ⟨ht'_Icc, ⟨f', by linarith [(abs_lt.1 hval).1]⟩⟩
    exact not_lt_of_ge (csInf_le hS_bdd hmem) ht'_lt
  obtain ⟨f_hit, hf_ge⟩ := htstar_mem.2
  have hf_eq : eucDot (x tstar) (ν f_hit) = β f_hit := le_antisymm (hle_all f_hit) hf_ge
  obtain ⟨j, hj⟩ := hface_blocked (x tstar) f_hit hle_all hf_eq
  -- Pull back point `w` of norm `≤ r_in` pointing from `x t*` directly toward finger center `c j`
  set d_vec : Fin n → ℝ := fun i => c j i - x tstar i
  have hd_eq : eucNorm d_vec = eucNorm (fun i => x tstar i - c j i) := by
    unfold eucNorm eucNormSq d_vec
    congr 1; exact Finset.sum_congr rfl (fun i _ => by ring)
  set d := eucNorm d_vec
  have hd_lt : d < R_tip + r_in := by rw [← hd_eq] at hj; exact hj
  by_cases hd0 : d = 0
  · obtain ⟨p, hp_eq⟩ := hQ_surj tstar 0
    have hp_norm : eucNorm p ≤ r_in := by
      have hsq : eucNormSq p = 0 := by rw [← hQ_iso tstar p, hp_eq]; simp [eucNormSq]
      unfold eucNorm; rw [hsq, Real.sqrt_zero]; exact le_of_lt hrin
    refine ⟨tstar, htstar_Icc, j, p, hinner_ball p hp_norm, ?_⟩
    have : eucNorm (fun i => (x tstar i + Q tstar p i) - c j i) = d := by
      rw [hp_eq]; simp only [Pi.zero_apply, add_zero]; exact hd_eq.symm
    linarith
  · have hd_pos : 0 < d := lt_of_le_of_ne (eucNorm_nonneg _) (Ne.symm hd0)
    set s := min r_in d / d
    have hs_nn : 0 ≤ s := by positivity
    have hs_le1 : s ≤ 1 := (div_le_one hd_pos).2 (min_le_right _ _)
    let w : Fin n → ℝ := fun i => s * d_vec i
    obtain ⟨p, hp_eq⟩ := hQ_surj tstar w
    have hp_norm : eucNorm p ≤ r_in := by
      have : eucNorm p = eucNorm w := by unfold eucNorm; rw [← hQ_iso tstar p, hp_eq]
      rw [this]
      change eucNorm (fun i => s * d_vec i) ≤ r_in
      rw [eucNorm_smul, abs_of_nonneg hs_nn]
      have : s * d = min r_in d := by dsimp only [s]; field_simp [ne_of_gt hd_pos]
      rw [this]; exact min_le_left _ _
    refine ⟨tstar, htstar_Icc, j, p, hinner_ball p hp_norm, ?_⟩
    have hrem : (fun i => (x tstar i + Q tstar p i) - c j i) =
        fun i => -(1 - s) * d_vec i := by
      ext i; rw [hp_eq]; dsimp only [w, d_vec]; ring
    rw [hrem, eucNorm_smul, abs_neg, abs_of_nonneg (by linarith)]
    have hcalc : (1 - s) * d = d - min r_in d := by
      dsimp only [s]; field_simp [ne_of_gt hd_pos]
    rw [hcalc]
    by_cases hmd : r_in ≤ d
    · rw [min_eq_left hmd]; linarith
    · rw [min_eq_right (le_of_not_ge hmd)]; linarith

/-! ### 3. Standard Orthogonal Group Helpers & 2D / 3D Specializations -/

/-- Planar rotation `R(θ)` preserves Euclidean norm squared and is surjective. -/
noncomputable def rot2Fin (θ : ℝ) (p : Fin 2 → ℝ) : Fin 2 → ℝ :=
  ![Real.cos θ * p 0 - Real.sin θ * p 1, Real.sin θ * p 0 + Real.cos θ * p 1]

lemma rot2Fin_iso (θ : ℝ) (p : Fin 2 → ℝ) : eucNormSq (rot2Fin θ p) = eucNormSq p := by
  simp only [eucNormSq, rot2Fin, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_fin_one]
  have hc := Real.cos_sq_add_sin_sq θ
  linear_combination (p 0 ^ 2 + p 1 ^ 2) * hc

lemma rot2Fin_surj (θ : ℝ) : Function.Surjective (rot2Fin θ) := fun y =>
  ⟨rot2Fin (-θ) y, by
    ext i; fin_cases i
    · change Real.cos θ * (Real.cos (-θ) * y 0 - Real.sin (-θ) * y 1) -
          Real.sin θ * (Real.sin (-θ) * y 0 + Real.cos (-θ) * y 1) = y 0
      rw [Real.cos_neg, Real.sin_neg]
      linear_combination y 0 * Real.cos_sq_add_sin_sq θ
    · change Real.sin θ * (Real.cos (-θ) * y 0 - Real.sin (-θ) * y 1) +
          Real.cos θ * (Real.sin (-θ) * y 0 + Real.cos (-θ) * y 1) = y 1
      rw [Real.cos_neg, Real.sin_neg]
      linear_combination y 1 * Real.cos_sq_add_sin_sq θ⟩

/-- **Theorem 7.3a (2D 4-Finger Convex Quadrilateral Sandwich Caging)**:
Any 4 circular fingertips of radius `R_tip > 0` forming a convex quadrilateral
`c₀, c₁, c₂, c₃` (cyclic CCW order around `0`, outward edge normals `ν_j = (c_{j+1} - c_j)^⊥_R`,
strictly positive support offsets `β_j = ⟨c_j, ν_j⟩ > 0`) strictly cage **every** planar body
`Ω ⊇ B_{r_in}(0)` whenever all 4 edge lengths satisfy `‖c_{j+1} - c_j‖₂² < 4 (R_tip + r_in)²`. -/
theorem sandwich_caging_2D
    (Ω : Set (Fin 2 → ℝ)) (c : Fin 4 → Fin 2 → ℝ)
    {R_tip r_in : ℝ} (hRtip : 0 < R_tip) (hrin : 0 < r_in)
    (hinner : ∀ p, eucNorm p ≤ r_in → p ∈ Ω)
    (next : Fin 4 → Fin 4 := ![1, 2, 3, 0])
    (ν : Fin 4 → Fin 2 → ℝ := fun j =>
      ![c (next j) 1 - c j 1, -(c (next j) 0 - c j 0)])
    (β : Fin 4 → ℝ := fun j => eucDot (c j) (ν j))
    (hβ_pos : ∀ j, 0 < β j)
    (hseg : ∀ (x : Fin 2 → ℝ) (j : Fin 4),
      (∀ k, eucDot x (ν k) ≤ β k) → eucDot x (ν j) = β j →
      ∃ t ∈ Set.Icc (0 : ℝ) 1, x = fun i => (1 - t) * c j i + t * c (next j) i)
    (hgap : ∀ j, eucNormSq (fun i => c j i - c (next j) i) < (2 * (R_tip + r_in)) ^ 2)
    (x : ℝ → Fin 2 → ℝ) (θ : ℝ → ℝ)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0) (hx1 : ∃ j, β j ≤ eucDot (x 1) (ν j)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + rot2Fin (θ t) p i) - c j i) < R_tip := by
  refine sandwich_caging_polytope Ω c ν β hRtip hrin hinner hβ_pos ?_
    x hx_cont hx0 hx1 (fun t => rot2Fin (θ t)) (fun t => rot2Fin_iso (θ t))
    (fun t => rot2Fin_surj (θ t))
  intro y j hall heq
  obtain ⟨t, ht, hy⟩ := hseg y j hall heq
  rw [hy]
  rcases edge_gap_blocking (c j) (c (next j)) ht.1 ht.2 (by linarith) (hgap j) with h1 | h2
  · exact ⟨j, h1⟩
  · exact ⟨next j, h2⟩

/-- Helper for 3D orthogonal matrices `Qᵀ * Q = 1`: preserves `eucNormSq` and is surjective. -/
lemma ortho3_iso (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQ : Q.transpose * Q = 1) (p : Fin 3 → ℝ) :
    eucNormSq (Q.mulVec p) = eucNormSq p := by
  have h1 : dotProduct (Q.mulVec p) (Q.mulVec p) = dotProduct p (Q.transpose.mulVec (Q.mulVec p)) := by
    rw [dotProduct_comm, Matrix.dotProduct_mulVec]
    simp only [Matrix.mulVec_transpose]
    rw [dotProduct_comm]
  rw [Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec] at h1
  simpa [eucNormSq, dotProduct, sq] using h1

lemma ortho3_surj (Q : Matrix (Fin 3) (Fin 3) ℝ) (hQ : Q.transpose * Q = 1) :
    Function.Surjective Q.mulVec := fun y =>
  ⟨Q.transpose.mulVec y, by
    have hdet : IsUnit Q.det := by
      have hd := congrArg Matrix.det hQ
      rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at hd
      exact isUnit_iff_ne_zero.2 (fun h0 => by rw [h0] at hd; norm_num at hd)
    have hright : Q * Q.transpose = 1 := by
      have heq : Q.transpose = Q⁻¹ := by
        calc Q.transpose = Q.transpose * (Q * Q⁻¹) := by rw [Matrix.mul_nonsing_inv Q hdet, Matrix.mul_one]
          _ = (Q.transpose * Q) * Q⁻¹ := (Matrix.mul_assoc _ _ _).symm
          _ = Q⁻¹ := by rw [hQ, Matrix.one_mul]
      rw [heq, Matrix.mul_nonsing_inv Q hdet]
    rw [Matrix.mulVec_mulVec, hright, Matrix.one_mulVec]⟩

/-- **Theorem 7.3b (3D 4-Finger Tetrahedral Sandwich Caging)**:
Any 4 spherical fingertips `B_{R_tip}(c_0), ..., B_{R_tip}(c_3)` in `ℝ³` forming a tetrahedron
around `0` (`c` invertible affine simplex) strictly cage **EVERY** 3D rough/fractal body
`Ω ⊇ B_{r_in}(0)` whenever each triangular face `{c_j : j ≠ f}` fits inside a ball of radius
`< R_tip + r_in` around a face center `o_f` (verified via `simplex_gap_blocking`!). -/
theorem sandwich_caging_3D
    (Ω : Set (Fin 3 → ℝ)) (c : Fin 4 → Fin 3 → ℝ)
    (o : Fin 4 → Fin 3 → ℝ)
    (ν : Fin 4 → Fin 3 → ℝ) (β : Fin 4 → ℝ)
    {R_tip r_in : ℝ} (hRtip : 0 < R_tip) (hrin : 0 < r_in)
    (hinner : ∀ p, eucNorm p ≤ r_in → p ∈ Ω)
    (hβ_pos : ∀ f : Fin 4, 0 < β f)
    (hface_conv : ∀ (x : Fin 3 → ℝ) (f : Fin 4),
      (∀ k, eucDot x (ν k) ≤ β k) → eucDot x (ν f) = β f →
      ∃ lam : Fin 3 → ℝ, (∀ a, 0 ≤ lam a) ∧ ∑ a, lam a = 1 ∧
        x = fun i => ∑ a : Fin 3, lam a * c (f.succAbove a) i)
    (hface_cov : ∀ (f : Fin 4) (a : Fin 3),
      eucNormSq (fun i => c (f.succAbove a) i - o f i) < (R_tip + r_in) ^ 2)
    (x : ℝ → Fin 3 → ℝ) (Q : ℝ → Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : ∀ t, (Q t).transpose * Q t = 1)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0) (hx1 : ∃ f, β f ≤ eucDot (x 1) (ν f)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + (Q t).mulVec p i) - c j i) < R_tip := by
  refine sandwich_caging_polytope Ω c ν β hRtip hrin hinner hβ_pos ?_
    x hx_cont hx0 hx1 (fun t => (Q t).mulVec) (fun t => ortho3_iso (Q t) (hQ t))
    (fun t => ortho3_surj (Q t) (hQ t))
  intro y f hall heq
  obtain ⟨lam, hnn, hsum, hy⟩ := hface_conv y f hall heq
  obtain ⟨a, ha⟩ := simplex_gap_blocking (fun a => c (f.succAbove a)) (o f) lam hnn hsum (hface_cov f)
  refine ⟨f.succAbove a, ?_⟩
  rw [hy]; unfold eucNorm; exact (Real.sqrt_lt' (by linarith)).2 ha

/-! ### 4. Algebraic Face-Segment Helper for 4-Finger Asymmetric Diamond/Square Cages -/

/-- Exact 4-finger cyclic cage `c(d, s) = [(d, s), (s, d), (-d, -s), (-s, -d)]` (`0 ≤ s < d`),
covering BM1 (`s = 1/2`), balanced (`s = 1/5`), and symmetric (`s = 0`) uniformly! -/
def quadCage (d s : ℝ) : Fin 4 → Fin 2 → ℝ :=
  ![ ![ d,  s],
     ![ s,  d],
     ![-d, -s],
     ![-s, -d] ]

/-- Outward edge normals of `quadCage d s` (45° diagonals: `(1, 1), (-1, 1), (-1, -1), (1, -1)`!). -/
def quadCageNu : Fin 4 → Fin 2 → ℝ :=
  ![ ![ 1,  1],
     ![-1,  1],
     ![-1, -1],
     ![ 1, -1] ]

def quadCageBeta (d s : ℝ) : Fin 4 → ℝ :=
  ![ d + s, d - s, d + s, d - s ]

/-- Any point on a boundary face of `quadCage d s` lies on the corresponding edge segment. -/
lemma quadCage_face_seg {d s : ℝ} (hs : 0 ≤ s) (hsd : s < d)
    (x : Fin 2 → ℝ) (j : Fin 4)
    (hall : ∀ k, eucDot x (quadCageNu k) ≤ quadCageBeta d s k)
    (heq : eucDot x (quadCageNu j) = quadCageBeta d s j) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1,
      x = fun i => (1 - t) * quadCage d s j i +
        t * quadCage d s ((![1, 2, 3, 0] : Fin 4 → Fin 4) j) i := by
  have h0 : x 0 + x 1 ≤ d + s := by
    have := hall 0; simp [eucDot, quadCageNu, quadCageBeta, Fin.sum_univ_two] at this; linarith
  have h1 : -x 0 + x 1 ≤ d - s := by
    have := hall 1; simp [eucDot, quadCageNu, quadCageBeta, Fin.sum_univ_two] at this; linarith
  have h2 : -x 0 - x 1 ≤ d + s := by
    have := hall 2; simp [eucDot, quadCageNu, quadCageBeta, Fin.sum_univ_two] at this; linarith
  have h3 : x 0 - x 1 ≤ d - s := by
    have := hall 3; simp [eucDot, quadCageNu, quadCageBeta, Fin.sum_univ_two] at this; linarith
  fin_cases j
  · have hj : x 0 + x 1 = d + s := by
      simp [eucDot, quadCageNu, quadCageBeta, Fin.sum_univ_two] at heq; linarith
    refine ⟨(d - x 0) / (d - s), ⟨div_nonneg (by linarith) (by linarith),
      (div_le_one (by linarith)).2 (by linarith)⟩, ?_⟩
    ext i; fin_cases i <;>
    · simp [quadCage]; field_simp [ne_of_gt (sub_pos.2 hsd)]; nlinarith
  · have hj : -x 0 + x 1 = d - s := by
      simp [eucDot, quadCageNu, quadCageBeta, Fin.sum_univ_two] at heq; linarith
    refine ⟨(s - x 0) / (d + s), ⟨div_nonneg (by linarith) (by linarith),
      (div_le_one (by linarith)).2 (by linarith)⟩, ?_⟩
    ext i; fin_cases i <;>
    · simp [quadCage]; field_simp [ne_of_gt (by linarith : 0 < d + s)]; nlinarith
  · have hj : -x 0 - x 1 = d + s := by
      simp [eucDot, quadCageNu, quadCageBeta, Fin.sum_univ_two] at heq; linarith
    refine ⟨(x 0 + d) / (d - s), ⟨div_nonneg (by linarith) (by linarith),
      (div_le_one (by linarith)).2 (by linarith)⟩, ?_⟩
    ext i; fin_cases i <;>
    · simp [quadCage]; field_simp [ne_of_gt (sub_pos.2 hsd)]; nlinarith
  · have hj : x 0 - x 1 = d - s := by
      simp [eucDot, quadCageNu, quadCageBeta, Fin.sum_univ_two] at heq; linarith
    refine ⟨(x 0 + s) / (d + s), ⟨div_nonneg (by linarith) (by linarith),
      (div_le_one (by linarith)).2 (by linarith)⟩, ?_⟩
    ext i; fin_cases i <;>
    · simp [quadCage]; field_simp [ne_of_gt (by linarith : 0 < d + s)]; nlinarith

/-- Master 2D `quadCage` caging theorem: requires only `2 (d + s)² < 4 (R_tip + r_in)²`. -/
theorem quadCage_caging_2D (Ω : Set (Fin 2 → ℝ)) {d s R_tip r_in : ℝ}
    (hs : 0 ≤ s) (hsd : s < d) (hRtip : 0 < R_tip) (hrin : 0 < r_in)
    (hinner : ∀ p, eucNorm p ≤ r_in → p ∈ Ω)
    (hlong : 2 * (d + s) ^ 2 < (2 * (R_tip + r_in)) ^ 2)
    (x : ℝ → Fin 2 → ℝ) (θ : ℝ → ℝ)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0) (hx1 : ∃ j, quadCageBeta d s j ≤ eucDot (x 1) (quadCageNu j)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + rot2Fin (θ t) p i) - quadCage d s j i) < R_tip := by
  refine sandwich_caging_polytope Ω (quadCage d s) quadCageNu (quadCageBeta d s)
    hRtip hrin hinner (fun j => by fin_cases j <;> simp [quadCageBeta] <;> linarith) ?_
    x hx_cont hx0 hx1 (fun t => rot2Fin (θ t)) (fun t => rot2Fin_iso (θ t))
    (fun t => rot2Fin_surj (θ t))
  intro y j hall heq
  obtain ⟨t, ht, hy⟩ := quadCage_face_seg hs hsd y j hall heq
  rw [hy]
  have hgap : eucNormSq (fun i => quadCage d s j i -
      quadCage d s ((![1, 2, 3, 0] : Fin 4 → Fin 4) j) i) < (2 * (R_tip + r_in)) ^ 2 := by
    fin_cases j <;> (simp [eucNormSq, quadCage, Fin.sum_univ_two]; nlinarith)
  rcases edge_gap_blocking _ _ ht.1 ht.2 (by linarith) hgap with h1 | h2
  · exact ⟨j, h1⟩
  · exact ⟨(![1, 2, 3, 0] : Fin 4 → Fin 4) j, h2⟩

/-! ### 5. Regular 3D Tetrahedron 4-Sphere Cage -/

/-- Vertices of a regular 3D tetrahedron scaled by `a > 0` (`‖v_k‖₂ = a √3`). -/
def regTetraVerts (a : ℝ) : Fin 4 → Fin 3 → ℝ :=
  ![ ![ a,  a,  a],
     ![ a, -a, -a],
     ![-a,  a, -a],
     ![-a, -a,  a] ]

/-- Outward face normals opposite each vertex (`ν_f = -v_f / a`). -/
def regTetraNu : Fin 4 → Fin 3 → ℝ :=
  ![ ![-1, -1, -1],
     ![-1,  1,  1],
     ![ 1, -1,  1],
     ![ 1,  1, -1] ]

/-- Face circumcenters (centroids) `o_f = -v_f / 3` (`‖v_k - o_f‖₂² = (8/3) a²` for all `k ≠ f`). -/
noncomputable def regTetraFaceCenter (a : ℝ) : Fin 4 → Fin 3 → ℝ :=
  fun f i => -(regTetraVerts a f i) / 3

/-- Every point on face `f` of `regTetraVerts a` is a convex combination of the 3 face vertices. -/
lemma regTetra_face_conv {a : ℝ} (ha : 0 < a) (x : Fin 3 → ℝ) (f : Fin 4)
    (hall : ∀ k, eucDot x (regTetraNu k) ≤ a) (heq : eucDot x (regTetraNu f) = a) :
    ∃ lam : Fin 3 → ℝ, (∀ b, 0 ≤ lam b) ∧ ∑ b, lam b = 1 ∧
      x = fun i => ∑ b : Fin 3, lam b * regTetraVerts a (f.succAbove b) i := by
  let bcoef : Fin 4 → ℝ := fun k => (a - eucDot x (regTetraNu k)) / (4 * a)
  refine ⟨fun b => bcoef (f.succAbove b), ?_, ?_, ?_⟩
  · intro b; exact div_nonneg (sub_nonneg.2 (hall _)) (by linarith)
  · fin_cases f <;>
    · simp [bcoef, eucDot, regTetraNu, Fin.sum_univ_three, Fin.succAbove] at heq ⊢
      field_simp [ne_of_gt ha]; linarith
  · ext i
    fin_cases f <;> fin_cases i <;>
    · simp [bcoef, eucDot, regTetraNu, regTetraVerts, Fin.sum_univ_three, Fin.succAbove] at heq ⊢
      field_simp [ne_of_gt ha]; linarith

/-- Master 3D 4-sphere tetrahedral caging theorem: `8/3 * a² < (R_tip + r_in)²`.
In terms of vertex radius `D = a √3`, this is `(8/9) D² < (R_tip + r_in)²`. -/
theorem regTetra_caging_3D (Ω : Set (Fin 3 → ℝ)) {a R_tip r_in : ℝ}
    (ha : 0 < a) (hRtip : 0 < R_tip) (hrin : 0 < r_in)
    (hinner : ∀ p, eucNorm p ≤ r_in → p ∈ Ω)
    (hcov : 8 * a ^ 2 < 3 * (R_tip + r_in) ^ 2)
    (x : ℝ → Fin 3 → ℝ) (Q : ℝ → Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : ∀ t, (Q t).transpose * Q t = 1)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0) (hx1 : ∃ f, a ≤ eucDot (x 1) (regTetraNu f)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + (Q t).mulVec p i) - regTetraVerts a j i) < R_tip := by
  refine sandwich_caging_3D Ω (regTetraVerts a) (regTetraFaceCenter a) regTetraNu (fun _ => a)
    hRtip hrin hinner (fun _ => ha) (regTetra_face_conv ha) ?_ x Q hQ hx_cont hx0 hx1
  intro f b
  have hsq : eucNormSq (fun i => regTetraVerts a (f.succAbove b) i - regTetraFaceCenter a f i) =
      8 / 3 * a ^ 2 := by
    fin_cases f <;> fin_cases b <;>
    · simp [eucNormSq, regTetraVerts, regTetraFaceCenter, Fin.sum_univ_three, Fin.succAbove]
      ring
  linarith

/-! ### 6. Initial Non-Penetration Helpers & Concrete Two-Sided Sandwich Caging Benchmarks (BM8a–c) -/

/-- Any 2D set `Ω ⊆ [-r_out, r_out]²` (in particular, any `Ω ⊆ B_{r_out}(0)`) lies outside the open
fingertip disks `B_{R_tip}(quadCage d s j)` at `t = 0` whenever `r_out + R_tip ≤ d`. -/
private lemma quadCage_init_clear {Ω : Set (Fin 2 → ℝ)} {d s R_tip r_out : ℝ}
    (hRtip : 0 < R_tip) (hclear : r_out + R_tip ≤ d)
    (houter : ∀ p ∈ Ω, |p 0| ≤ r_out ∧ |p 1| ≤ r_out)
    (j : Fin 4) (p : Fin 2 → ℝ) (hp : p ∈ Ω) :
    R_tip ≤ eucNorm (fun i => p i - quadCage d s j i) := by
  obtain ⟨hx, hy⟩ := houter p hp
  have hx' := abs_le.1 hx
  have hy' := abs_le.1 hy
  rw [← Real.sqrt_sq (le_of_lt hRtip)]
  apply Real.sqrt_le_sqrt
  fin_cases j <;> (simp [eucNormSq, quadCage, Fin.sum_univ_two]; nlinarith)

/-- Any 3D set `Ω ⊆ B_{r_out}(0)` lies outside the open fingertip spheres
`B_{R_tip}(regTetraVerts (D / √3) j)` at `t = 0` whenever `r_out + R_tip ≤ D`. -/
private lemma regTetra_init_clear {Ω : Set (Fin 3 → ℝ)} {D R_tip r_out : ℝ}
    (hD : 0 ≤ D) (hclear : r_out + R_tip ≤ D)
    (houter : ∀ p ∈ Ω, eucNorm p ≤ r_out)
    (j : Fin 4) (p : Fin 3 → ℝ) (hp : p ∈ Ω) :
    R_tip ≤ eucNorm (fun i => p i - regTetraVerts (D / Real.sqrt 3) j i) := by
  have hcj_sq : eucNormSq (regTetraVerts (D / Real.sqrt 3) j) = D ^ 2 := by
    have ha_sq : (D / Real.sqrt 3) ^ 2 = D ^ 2 / 3 := by
      rw [div_pow, Real.sq_sqrt (by norm_num)]
    fin_cases j <;> (simp [eucNormSq, regTetraVerts, Fin.sum_univ_three]; linarith)
  have hcj : eucNorm (regTetraVerts (D / Real.sqrt 3) j) = D := by
    unfold eucNorm; rw [hcj_sq, Real.sqrt_sq hD]
  have htri := eucNorm_add_le p (fun i => regTetraVerts (D / Real.sqrt 3) j i - p i)
  have hsum : (fun i => p i + (regTetraVerts (D / Real.sqrt 3) j i - p i)) =
      regTetraVerts (D / Real.sqrt 3) j := by
    ext i; ring
  have hsym : eucNorm (fun i => regTetraVerts (D / Real.sqrt 3) j i - p i) =
      eucNorm (fun i => p i - regTetraVerts (D / Real.sqrt 3) j i) := by
    unfold eucNorm eucNormSq; congr 1; exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [hsum, hcj, hsym] at htri
  linarith [houter p hp]

/-- Helper: `rot2Fin 0 p = p`. -/
private lemma rot2Fin_zero (p : Fin 2 → ℝ) : rot2Fin 0 p = p := by
  ext i; fin_cases i <;> simp [rot2Fin]

/-- **Benchmark 8a**: Current BM1 4-finger square (`s = 1/2`, `R_tip = 1/2`, `d = 1 + η + 1/2`)
strictly cages **ANY** rough/fractal square `B_{1 - η}(0) ⊆ Ω ⊆ [-1 - η, 1 + η]²` at
**`η = 1/20 = 0.05`**, proving both initial non-penetration of `(x 0, θ 0) = (0, 0)` at `t = 0`
and strict escape collision along every continuous escape path. -/
theorem benchmark8a_bm1_caging_eta_005 (Ω : Set (Fin 2 → ℝ))
    (hinner : ∀ p, eucNorm p ≤ 1 - 1 / 20 → p ∈ Ω)
    (houter : ∀ p ∈ Ω, |p 0| ≤ 1 + 1 / 20 ∧ |p 1| ≤ 1 + 1 / 20)
    (x : ℝ → Fin 2 → ℝ) (θ : ℝ → ℝ) (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0) (hθ0 : θ 0 = 0)
    (hx1 : ∃ j, quadCageBeta (31 / 20) (1 / 2) j ≤ eucDot (x 1) (quadCageNu j)) :
    (∀ j : Fin 4, ∀ p ∈ Ω,
      (1 / 2 : ℝ) ≤ eucNorm (fun i => (x 0 i + rot2Fin (θ 0) p i) - quadCage (31 / 20) (1 / 2) j i)) ∧
    (∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + rot2Fin (θ t) p i) - quadCage (31 / 20) (1 / 2) j i) < 1 / 2) :=
  ⟨fun j p hp => by
      simpa [hx0, hθ0, rot2Fin_zero] using quadCage_init_clear (by norm_num) (by norm_num) houter j p hp,
   quadCage_caging_2D Ω (d := 31 / 20) (s := 1 / 2) (R_tip := 1 / 2) (r_in := 19 / 20)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun p hp => hinner p (by linarith)) (by norm_num) x θ hx_cont hx0 hx1⟩

/-- **Benchmark 8b (Balanced, `s = 1/5`, retains form-closure asymmetry)**: strictly cages ANY
`B_{1 - η}(0) ⊆ Ω ⊆ [-1 - η, 1 + η]²` up to **`η = 1/6 ≈ 0.167`** (`R_tip = 1/2`, `d = 5/3`),
including initial non-penetration of `(x 0, θ 0) = (0, 0)` at `t = 0`. -/
theorem benchmark8b_balanced_caging_eta_016 (Ω : Set (Fin 2 → ℝ))
    (hinner : ∀ p, eucNorm p ≤ 1 - 1 / 6 → p ∈ Ω)
    (houter : ∀ p ∈ Ω, |p 0| ≤ 1 + 1 / 6 ∧ |p 1| ≤ 1 + 1 / 6)
    (x : ℝ → Fin 2 → ℝ) (θ : ℝ → ℝ) (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0) (hθ0 : θ 0 = 0)
    (hx1 : ∃ j, quadCageBeta (5 / 3) (1 / 5) j ≤ eucDot (x 1) (quadCageNu j)) :
    (∀ j : Fin 4, ∀ p ∈ Ω,
      (1 / 2 : ℝ) ≤ eucNorm (fun i => (x 0 i + rot2Fin (θ 0) p i) - quadCage (5 / 3) (1 / 5) j i)) ∧
    (∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + rot2Fin (θ t) p i) - quadCage (5 / 3) (1 / 5) j i) < 1 / 2) :=
  ⟨fun j p hp => by
      simpa [hx0, hθ0, rot2Fin_zero] using quadCage_init_clear (by norm_num) (by norm_num) houter j p hp,
   quadCage_caging_2D Ω (d := 5 / 3) (s := 1 / 5) (R_tip := 1 / 2) (r_in := 5 / 6)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun p hp => hinner p (by linarith)) (by norm_num) x θ hx_cont hx0 hx1⟩

/-- **Benchmark 8b-sym (Symmetric diamond, `s = 0`)**: strictly cages ANY rough/fractal body
`B_{3/4}(0) ⊆ Ω ⊆ [-5/4, 5/4]²` at **`η = 1/4 = 0.25`**, including initial non-penetration of
`(x 0, θ 0) = (0, 0)` at `t = 0`. -/
theorem benchmark8b_symmetric_caging_eta_025 (Ω : Set (Fin 2 → ℝ))
    (hinner : ∀ p, eucNorm p ≤ 3 / 4 → p ∈ Ω)
    (houter : ∀ p ∈ Ω, |p 0| ≤ 5 / 4 ∧ |p 1| ≤ 5 / 4)
    (x : ℝ → Fin 2 → ℝ) (θ : ℝ → ℝ) (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0) (hθ0 : θ 0 = 0)
    (hx1 : ∃ j, quadCageBeta (7 / 4) 0 j ≤ eucDot (x 1) (quadCageNu j)) :
    (∀ j : Fin 4, ∀ p ∈ Ω,
      (1 / 2 : ℝ) ≤ eucNorm (fun i => (x 0 i + rot2Fin (θ 0) p i) - quadCage (7 / 4) 0 j i)) ∧
    (∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + rot2Fin (θ t) p i) - quadCage (7 / 4) 0 j i) < 1 / 2) :=
  ⟨fun j p hp => by
      simpa [hx0, hθ0, rot2Fin_zero] using quadCage_init_clear (by norm_num) (by norm_num) houter j p hp,
   quadCage_caging_2D Ω (d := 7 / 4) (s := 0) (R_tip := 1 / 2) (r_in := 3 / 4)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hinner (by norm_num) x θ hx_cont hx0 hx1⟩

/-- **Benchmark 8c (3D 4-Sphere Tetrahedral Caging — `η = 1/20 = 0.05`, `R_tip = 1`)**:
Four spherical fingertips of radius `1` centered at distance `D = 41/20` strictly cage ANY
rough/fractal 3D body `B_{19/20}(0) ⊆ Ω ⊆ B_{21/20}(0)` with **zero friction** (`μ = 0`),
proving both initial non-penetration at `t = 0` and strict escape collision. -/
theorem benchmark8c_3D_4sphere_tetra_caging (Ω : Set (Fin 3 → ℝ))
    (hinner : ∀ p, eucNorm p ≤ 19 / 20 → p ∈ Ω)
    (houter : ∀ p ∈ Ω, eucNorm p ≤ 21 / 20)
    (x : ℝ → Fin 3 → ℝ) (Q : ℝ → Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : ∀ t, (Q t).transpose * Q t = 1)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0)
    (hx1 : ∃ f, (41 / 20) / Real.sqrt 3 ≤ eucDot (x 1) (regTetraNu f)) :
    (∀ j : Fin 4, ∀ p ∈ Ω,
      (1 : ℝ) ≤ eucNorm (fun i => p i - regTetraVerts ((41 / 20) / Real.sqrt 3) j i)) ∧
    (∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + (Q t).mulVec p i) -
        regTetraVerts ((41 / 20) / Real.sqrt 3) j i) < 1) := by
  refine ⟨regTetra_init_clear (by norm_num) (by norm_num) houter, ?_⟩
  have hs3 : 0 < Real.sqrt 3 := Real.sqrt_pos.2 (by norm_num)
  refine regTetra_caging_3D Ω (a := (41 / 20) / Real.sqrt 3) (R_tip := 1) (r_in := 19 / 20)
    (by positivity) (by norm_num) (by norm_num) hinner ?_ x Q hQ hx_cont hx0 hx1
  have hsq : ((41 / 20 : ℝ) / Real.sqrt 3) ^ 2 = (41 / 20) ^ 2 / 3 := by
    rw [div_pow, Real.sq_sqrt (by norm_num)]
  rw [hsq]; norm_num

/-- **Benchmark 8c-wide (`R_tip = 2`, `η = 1/12 ≈ 0.083`)**: wider 3D tetrahedral 4-sphere cage
for ANY `B_{11/12}(0) ⊆ Ω ⊆ B_{13/12}(0)`, including initial non-penetration at `t = 0`. -/
theorem benchmark8c_3D_4sphere_tetra_caging_rtip2 (Ω : Set (Fin 3 → ℝ))
    (hinner : ∀ p, eucNorm p ≤ 11 / 12 → p ∈ Ω)
    (houter : ∀ p ∈ Ω, eucNorm p ≤ 13 / 12)
    (x : ℝ → Fin 3 → ℝ) (Q : ℝ → Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : ∀ t, (Q t).transpose * Q t = 1)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0)
    (hx1 : ∃ f, (37 / 12) / Real.sqrt 3 ≤ eucDot (x 1) (regTetraNu f)) :
    (∀ j : Fin 4, ∀ p ∈ Ω,
      (2 : ℝ) ≤ eucNorm (fun i => p i - regTetraVerts ((37 / 12) / Real.sqrt 3) j i)) ∧
    (∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + (Q t).mulVec p i) -
        regTetraVerts ((37 / 12) / Real.sqrt 3) j i) < 2) := by
  refine ⟨regTetra_init_clear (by norm_num) (by norm_num) houter, ?_⟩
  have hs3 : 0 < Real.sqrt 3 := Real.sqrt_pos.2 (by norm_num)
  refine regTetra_caging_3D Ω (a := (37 / 12) / Real.sqrt 3) (R_tip := 2) (r_in := 11 / 12)
    (by positivity) (by norm_num) (by norm_num) hinner ?_ x Q hQ hx_cont hx0 hx1
  have hsq : ((37 / 12 : ℝ) / Real.sqrt 3) ^ 2 = (37 / 12) ^ 2 / 3 := by
    rw [div_pow, Real.sq_sqrt (by norm_num)]
  rw [hsq]; norm_num

end GraspCert
