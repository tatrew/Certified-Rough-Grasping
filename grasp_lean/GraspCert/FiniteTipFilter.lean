import GraspCert.ICRStability
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# FiniteTipFilter: Geometric Low-Pass Filtering for Arbitrarily Rough & Fractal Surfaces

When a prosthetic or robotic fingertip of radius `R_tip > 0` contacts an arbitrary rough, noisy,
or nowhere-differentiable object `Ω` lying within Hausdorff distance `η` of a smooth nominal
body `Ω₀`, classical surface normals may fail to exist anywhere on `∂Ω`. However, the contact
between the rigid ball `B_{R_tip}(c)` and `∂Ω` at any touching point `p ∈ ∂Ω ∩ ∂B_{R_tip}(c)`
defines a well-posed **proximal inward contact normal** `n_eff = R_tip⁻¹ • (p - c)`.

This module proves:
1. **Half-space inner & outer radius bounds (`inner_bound_of_halfspace`,
   `outer_bound_of_halfspace`)**: For any local supporting half-space at `p₀` with unit inward
   normal `n₀` and reference center `o₀ = p₀ + R₀ • n₀` (`R₀ > 0`), `t ≤ ⟨q - p₀, -n₀⟩` implies
   `R₀ + t ≤ ‖q - o₀‖₂`, while `⟨p - p₀, -n₀⟩ ≤ η` and `‖p - p₀‖₂ ≤ δ_p` imply
   `‖p - o₀‖₂ ≤ R₀ + η + δ_p² / (2 R₀)` with zero approximation loss. (On a flat face of a
   polyhedron, `B_{R₀}(o₀)` need only hold *locally* around the contact cap, not globally.)
2. **Theorem 3.1 (`finite_tip_normal_filter`)**: Dimension-independent (`Fin n → ℝ`) exact
   Law-of-Cosines bound on `‖n_eff - n₀‖₂` across the two-sided shell `[R₀ - η, R₀ + η + β]`
   requiring **zero differentiability** on `∂Ω`:
   `‖n_eff - n₀‖₂ ≤ √((2η + β)(2 R_tip + 2 R₀ + β) / (R_tip (R₀ - η))) + (δ_p + η + β) / (R₀ - η)`.
3. **Theorem 3.2 (`certified_rough_icr_2D`, `certified_rough_icr_3D`)**: Composes Theorem 3.1
   with Theorem 2.2 to yield certified frictionless form-closure ICRs (4 fingers in 2D, 7 in 3D)
   and Ferrari–Canny `Q₁` lower bounds on arbitrarily rough/fractal bodies.
4. **Theorem 3.3 (`certified_rough_coulomb_icr_2D`, `certified_rough_coulomb_icr_3D`)**: Composes
   Theorem 3.1 with Theorem 2.3 to yield certified exact Coulomb force-closure ICRs (e.g., 3–4
   fingers in 2D and **4 fingers in 3D**) on arbitrarily rough/fractal bodies for all `μ ≥ μ_min`.
-/

namespace GraspCert

/-! ### Dimension-Independent Euclidean Dot Product & Norm Helpers on `Fin n → ℝ` -/

/-- Standard Euclidean inner product on `Fin n → ℝ`. -/
def eucDot {n : ℕ} (x y : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, x i * y i

/-- Squared Euclidean norm on `Fin n → ℝ`. -/
def eucNormSq {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, (x i) ^ 2

/-- Euclidean norm `‖x‖₂ = √(∑ i, (x i)²)` on `Fin n → ℝ`. -/
noncomputable def eucNorm {n : ℕ} (x : Fin n → ℝ) : ℝ :=
  Real.sqrt (eucNormSq x)

lemma eucNormSq_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ eucNormSq x :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

lemma eucNorm_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ eucNorm x :=
  Real.sqrt_nonneg _

lemma eucNorm_sq {n : ℕ} (x : Fin n → ℝ) : (eucNorm x) ^ 2 = eucNormSq x :=
  Real.sq_sqrt (eucNormSq_nonneg x)

lemma eucNorm_le_iff {n : ℕ} {x : Fin n → ℝ} {r : ℝ} (hr : 0 ≤ r) :
    eucNorm x ≤ r ↔ eucNormSq x ≤ r ^ 2 := by
  constructor
  · intro h
    rw [← eucNorm_sq x]
    exact pow_le_pow_left₀ (eucNorm_nonneg x) h 2
  · intro h
    unfold eucNorm
    exact Real.sqrt_le_iff.2 ⟨hr, h⟩

lemma eucNormSq_add {n : ℕ} (x y : Fin n → ℝ) :
    eucNormSq (fun i => x i + y i) = eucNormSq x + 2 * eucDot x y + eucNormSq y := by
  simp only [eucNormSq, eucDot, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun i _ => by ring)

lemma eucNormSq_sub {n : ℕ} (x y : Fin n → ℝ) :
    eucNormSq (fun i => x i - y i) = eucNormSq x - 2 * eucDot x y + eucNormSq y := by
  simp only [eucNormSq, eucDot, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun i _ => by ring)

lemma eucNormSq_smul {n : ℕ} (c : ℝ) (x : Fin n → ℝ) :
    eucNormSq (fun i => c * x i) = c ^ 2 * eucNormSq x := by
  simp only [eucNormSq, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun i _ => by ring)

lemma eucNorm_smul {n : ℕ} (c : ℝ) (x : Fin n → ℝ) :
    eucNorm (fun i => c * x i) = |c| * eucNorm x := by
  unfold eucNorm
  rw [eucNormSq_smul, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

/-- Dimension-independent Cauchy–Schwarz inequality on `Fin n → ℝ`. -/
lemma eucDot_sq_le {n : ℕ} (x y : Fin n → ℝ) :
    (eucDot x y) ^ 2 ≤ eucNormSq x * eucNormSq y := by
  have hquad : ∀ t : ℝ, 0 ≤ eucNormSq x * t ^ 2 + 2 * eucDot x y * t + eucNormSq y := by
    intro t
    have h1 : eucNormSq (fun i => t * x i + y i) =
        eucNormSq x * t ^ 2 + 2 * eucDot x y * t + eucNormSq y := by
      simp only [eucNormSq, eucDot, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [← h1]
    exact eucNormSq_nonneg _
  by_cases hx : eucNormSq x = 0
  · have hlin : ∀ t : ℝ, 0 ≤ 2 * eucDot x y * t + eucNormSq y := by
      intro t; simpa [hx] using hquad t
    have hdot0 : eucDot x y = 0 := by
      by_contra hne
      have hbad := hlin (-(eucNormSq y + 1) / (2 * eucDot x y))
      have h2ne : 2 * eucDot x y ≠ 0 := mul_ne_zero (by norm_num) hne
      have hsimp : 2 * eucDot x y * (-(eucNormSq y + 1) / (2 * eucDot x y)) + eucNormSq y = -1 := by
        field_simp [h2ne]; ring
      linarith
    simp [hx, hdot0]
  · have hx_pos : 0 < eucNormSq x := lt_of_le_of_ne (eucNormSq_nonneg x) (Ne.symm hx)
    have hmin := hquad (-(eucDot x y) / eucNormSq x)
    have hsimp : eucNormSq x * (-(eucDot x y) / eucNormSq x) ^ 2 +
        2 * eucDot x y * (-(eucDot x y) / eucNormSq x) + eucNormSq y =
        (eucNormSq x * eucNormSq y - (eucDot x y) ^ 2) / eucNormSq x := by
      field_simp [hx]; ring
    rw [hsimp] at hmin
    have hnum := (div_nonneg_iff.1 hmin).resolve_right (fun h => by linarith)
    linarith [hnum.1]

/-- Euclidean triangle inequality on `Fin n → ℝ`. -/
lemma eucNorm_add_le {n : ℕ} (x y : Fin n → ℝ) :
    eucNorm (fun i => x i + y i) ≤ eucNorm x + eucNorm y := by
  rw [eucNorm_le_iff (add_nonneg (eucNorm_nonneg x) (eucNorm_nonneg y))]
  rw [eucNormSq_add]
  have hcs : eucDot x y ≤ eucNorm x * eucNorm y := by
    have hsq : (eucDot x y) ^ 2 ≤ (eucNorm x * eucNorm y) ^ 2 := by
      calc (eucDot x y) ^ 2 ≤ eucNormSq x * eucNormSq y := eucDot_sq_le x y
        _ = (eucNorm x) ^ 2 * (eucNorm y) ^ 2 := by rw [eucNorm_sq, eucNorm_sq]
        _ = (eucNorm x * eucNorm y) ^ 2 := by ring
    nlinarith [mul_nonneg (eucNorm_nonneg x) (eucNorm_nonneg y)]
  have hsqx := eucNorm_sq x
  have hsqy := eucNorm_sq y
  nlinarith

/-- Euclidean triangle inequality for `a - c = (a - b) + (b - c)`. -/
lemma eucNorm_sub_le_add {n : ℕ} (a b c : Fin n → ℝ) :
    eucNorm (fun i => a i - c i) ≤
      eucNorm (fun i => a i - b i) + eucNorm (fun i => b i - c i) := by
  have heq : (fun i => a i - c i) = (fun i => (a i - b i) + (b i - c i)) := by
    ext i; ring
  rw [heq]
  exact eucNorm_add_le _ _

/-! ### Half-Space Outer Radius Bound -/

/-- **Outer radius bound from a local supporting half-space**:
Let `o₀ = p₀ + R₀ • n₀` be the center of an interior osculating ball of radius `R₀ > 0`
tangent at `p₀` with unit inward normal `n₀`. If a rough-boundary contact point `p` satisfies
`⟨p - p₀, -n₀⟩ ≤ η` (i.e., `p` protrudes at most `η` beyond the tangent hyperplane) and
`‖p - p₀‖₂ ≤ δ_p`, then
`‖p - o₀‖₂ ≤ R₀ + η + δ_p² / (2 R₀)`. -/
theorem outer_bound_of_halfspace {n : ℕ}
    (p₀ n₀ p : Fin n → ℝ) {R₀ η δ_p : ℝ}
    (hR₀ : 0 < R₀) (hη : 0 ≤ η) (_hδp : 0 ≤ δ_p)
    (hn₀ : eucNormSq n₀ = 1)
    (hdp : eucNormSq (fun i => p i - p₀ i) ≤ δ_p ^ 2)
    (hhalf : eucDot (fun i => p i - p₀ i) (fun i => -n₀ i) ≤ η) :
    eucNorm (fun i => p i - (p₀ i + R₀ * n₀ i)) ≤ R₀ + η + δ_p ^ 2 / (2 * R₀) := by
  have hrhs_nonneg : 0 ≤ R₀ + η + δ_p ^ 2 / (2 * R₀) := by positivity
  rw [eucNorm_le_iff hrhs_nonneg]
  have hdecomp : (fun i => p i - (p₀ i + R₀ * n₀ i)) =
      (fun i => (p i - p₀ i) + R₀ * (-n₀ i)) := by
    ext i; ring
  rw [hdecomp, eucNormSq_add]
  have hdot : eucDot (fun i => p i - p₀ i) (fun i => R₀ * (-n₀ i)) =
      R₀ * eucDot (fun i => p i - p₀ i) (fun i => -n₀ i) := by
    simp only [eucDot, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => by ring)
  have hnsq : eucNormSq (fun i => R₀ * (-n₀ i)) = R₀ ^ 2 := by
    rw [eucNormSq_smul]
    have hneg : eucNormSq (fun i => -n₀ i) = eucNormSq n₀ := by
      simp only [eucNormSq]; refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hneg, hn₀, mul_one]
  rw [hdot, hnsq]
  have hlin : 2 * (R₀ * eucDot (fun i => p i - p₀ i) (fun i => -n₀ i)) ≤ 2 * R₀ * η := by
    nlinarith
  have hsq_rhs : (R₀ + η + δ_p ^ 2 / (2 * R₀)) ^ 2 =
      R₀ ^ 2 + 2 * R₀ * η + δ_p ^ 2 + (η + δ_p ^ 2 / (2 * R₀)) ^ 2 := by
    field_simp [ne_of_gt hR₀]
    ring
  rw [hsq_rhs]
  nlinarith [sq_nonneg (η + δ_p ^ 2 / (2 * R₀))]

/-- **Inner radius bound from a local supporting half-space**:
For any `q ∈ ℝⁿ` with outward signed height `t ≤ ⟨q - p₀, -n₀⟩` (`R₀ + t ≥ 0`) relative to a
local supporting hyperplane at `p₀` with unit inward normal `n₀`, the distance to the reference
center `o₀ = p₀ + R₀ • n₀` satisfies `R₀ + t ≤ ‖q - o₀‖₂`.
Instantiating `t = -η` bounds rough-surface contact points `p`, and `t = R_tip - η` bounds
non-penetrating fingertip centers `c`. -/
theorem inner_bound_of_halfspace {n : ℕ}
    (p₀ n₀ q : Fin n → ℝ) {R₀ t : ℝ}
    (ht : 0 ≤ R₀ + t)
    (hn₀ : eucNormSq n₀ = 1)
    (hhalf : t ≤ eucDot (fun i => q i - p₀ i) (fun i => -n₀ i)) :
    R₀ + t ≤ eucNorm (fun i => q i - (p₀ i + R₀ * n₀ i)) := by
  let v : Fin n → ℝ := fun i => q i - (p₀ i + R₀ * n₀ i)
  let u : Fin n → ℝ := fun i => -n₀ i
  have hu : eucNormSq u = 1 := by
    have : eucNormSq u = eucNormSq n₀ := by
      simp only [u, eucNormSq]; refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [this, hn₀]
  have hdot : eucDot v u = eucDot (fun i => q i - p₀ i) u + R₀ := by
    have hcalc : eucDot v u = eucDot (fun i => q i - p₀ i) u + R₀ * eucNormSq n₀ := by
      simp only [v, u, eucDot, eucNormSq, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hcalc, hn₀, mul_one]
  have hge : R₀ + t ≤ eucDot v u := by rw [hdot]; linarith
  have hcs : (eucDot v u) ^ 2 ≤ eucNormSq v * eucNormSq u := eucDot_sq_le v u
  rw [hu, mul_one, ← eucNorm_sq v] at hcs
  have hsq : (R₀ + t) ^ 2 ≤ (eucDot v u) ^ 2 := pow_le_pow_left₀ ht hge 2
  nlinarith [eucNorm_nonneg v]

/-! ### Theorem 3.1: Exact Dimension-Independent Finite-Radius Fingertip Low-Pass Filter -/

/-- Closed-form finite-radius fingertip normal filter bound:
`√((2η + β)(2 R_tip + 2 R₀ + β) / (R_tip (R₀ - η))) + (δ_p + η + β) / (R₀ - η)`. -/
noncomputable def tipNormalBound (R_tip R₀ η β δ_p : ℝ) : ℝ :=
  Real.sqrt ((2 * η + β) * (2 * R_tip + 2 * R₀ + β) / (R_tip * (R₀ - η))) +
    (δ_p + η + β) / (R₀ - η)

lemma tipNormalBound_nonneg {R_tip R₀ η β δ_p : ℝ}
    (hR₀ : η < R₀) (hη : 0 ≤ η) (hβ : 0 ≤ β) (hδp : 0 ≤ δ_p) :
    0 ≤ tipNormalBound R_tip R₀ η β δ_p := by
  unfold tipNormalBound
  exact add_nonneg (Real.sqrt_nonneg _) (div_nonneg (by linarith) (by linarith))

/-- **Theorem 3.1 (Exact Geometric Low-Pass Filtering Bound in Arbitrary Dimension `n`)**:
Let `p₀ ∈ ℝⁿ` be a nominal contact point with unit inward normal `n₀` (`‖n₀‖₂ = 1`) and interior
osculating ball center `o₀ = p₀ + R₀ • n₀` (`R₀ > η ≥ 0`). Let a spherical fingertip of radius
`R_tip > 0` centered at `c` contact an arbitrary (possibly nowhere-differentiable / fractal)
boundary at `p` such that:
1. `‖c - p‖₂ = R_tip` (touching the fingertip sphere),
2. `‖c - o₀‖₂ ≥ R_tip + R₀ - η` (the open fingertip does not penetrate the inner ball `B_{R₀ - η}(o₀)`),
3. `R₀ - η ≤ ‖p - o₀‖₂ ≤ R₀ + η + β` (rough boundary shell with outer curvature excess `β ≥ 0`),
4. `‖p - p₀‖₂ ≤ δ_p` (contact lies within positioning tolerance `δ_p ≥ 0`).

Then the proximal inward contact normal `n_eff := R_tip⁻¹ • (p - c)` is a unit vector satisfying:
`‖n_eff - n₀‖₂ ≤ √((2η + β)(2 R_tip + 2 R₀ + β) / (R_tip (R₀ - η))) + (δ_p + η + β) / (R₀ - η)`. -/
theorem finite_tip_normal_filter {n : ℕ}
    (p₀ n₀ p c : Fin n → ℝ) {R_tip R₀ η β δ_p : ℝ}
    (hRtip : 0 < R_tip) (hη : 0 ≤ η) (hβ : 0 ≤ β) (hδp : 0 ≤ δ_p) (hR₀_gt : η < R₀)
    (hn₀ : eucNormSq n₀ = 1)
    (hcp : eucNorm (fun i => c i - p i) = R_tip)
    (hco : R_tip + R₀ - η ≤ eucNorm (fun i => c i - (p₀ i + R₀ * n₀ i)))
    (hpo_lo : R₀ - η ≤ eucNorm (fun i => p i - (p₀ i + R₀ * n₀ i)))
    (hpo_hi : eucNorm (fun i => p i - (p₀ i + R₀ * n₀ i)) ≤ R₀ + η + β)
    (hdp : eucNorm (fun i => p i - p₀ i) ≤ δ_p) :
    let n_eff : Fin n → ℝ := fun i => R_tip⁻¹ * (p i - c i)
    eucNormSq n_eff = 1 ∧
      eucNorm (fun i => n_eff i - n₀ i) ≤ tipNormalBound R_tip R₀ η β δ_p := by
  intro n_eff
  let o₀ : Fin n → ℝ := fun i => p₀ i + R₀ * n₀ i
  set a : ℝ := eucNorm (fun i => p i - o₀ i)
  set d : ℝ := eucNorm (fun i => c i - o₀ i)
  have ha_pos : 0 < a := lt_of_lt_of_le (by linarith) hpo_lo
  have hRtip_ne : R_tip ≠ 0 := ne_of_gt hRtip
  have ha_ne : a ≠ 0 := ne_of_gt ha_pos
  have hneff_sq : eucNormSq n_eff = 1 := by
    have hcp_sq : eucNormSq (fun i => p i - c i) = R_tip ^ 2 := by
      have hneg : eucNormSq (fun i => p i - c i) = eucNormSq (fun i => c i - p i) := by
        simp only [eucNormSq]; refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [hneg, ← eucNorm_sq, hcp]
    simp only [n_eff, eucNormSq_smul, hcp_sq]
    field_simp [hRtip_ne]
  refine ⟨hneff_sq, ?_⟩
  let u_p : Fin n → ℝ := fun i => a⁻¹ * (o₀ i - p i)
  have hup_sq : eucNormSq u_p = 1 := by
    have hpo_sq : eucNormSq (fun i => o₀ i - p i) = a ^ 2 := by
      have hneg : eucNormSq (fun i => o₀ i - p i) = eucNormSq (fun i => p i - o₀ i) := by
        simp only [eucNormSq]; refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [hneg, ← eucNorm_sq]
    simp only [u_p, eucNormSq_smul, hpo_sq]
    field_simp [ha_ne]
  -- Step 1: Exact Law of Cosines on triangle `(o₀, p, c)` for `‖n_eff - u_p‖₂`.
  have hpart1 : eucNorm (fun i => n_eff i - u_p i) ≤
      Real.sqrt ((2 * η + β) * (2 * R_tip + 2 * R₀ + β) / (R_tip * (R₀ - η))) := by
    have hvec : (fun i => c i - o₀ i) = (fun i => (-R_tip) * n_eff i + (-a) * u_p i) := by
      ext i
      simp only [n_eff, u_p]
      field_simp [hRtip_ne, ha_ne]
      ring
    have hd_sq : d ^ 2 = R_tip ^ 2 + a ^ 2 + 2 * R_tip * a * eucDot n_eff u_p := by
      have h1 : d ^ 2 = eucNormSq (fun i => c i - o₀ i) := eucNorm_sq _
      have hn1 : eucNormSq (fun i => (-R_tip) * n_eff i) = R_tip ^ 2 := by
        calc eucNormSq (fun i => (-R_tip) * n_eff i)
            = (-R_tip) ^ 2 * eucNormSq n_eff := eucNormSq_smul (-R_tip) n_eff
          _ = R_tip ^ 2 := by rw [hneff_sq]; ring
      have hn2 : eucNormSq (fun i => (-a) * u_p i) = a ^ 2 := by
        calc eucNormSq (fun i => (-a) * u_p i)
            = (-a) ^ 2 * eucNormSq u_p := eucNormSq_smul (-a) u_p
          _ = a ^ 2 := by rw [hup_sq]; ring
      have hdot : eucDot (fun i => (-R_tip) * n_eff i) (fun i => (-a) * u_p i) =
          R_tip * a * eucDot n_eff u_p := by
        simp only [eucDot, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [h1, hvec, eucNormSq_add, hn1, hn2, hdot]; ring
    have hdiff_sq : eucNormSq (fun i => n_eff i - u_p i) = 2 - 2 * eucDot n_eff u_p := by
      rw [eucNormSq_sub, hneff_sq, hup_sq]; ring
    have hcos_id : R_tip * a * eucNormSq (fun i => n_eff i - u_p i) = (R_tip + a) ^ 2 - d ^ 2 := by
      rw [hdiff_sq, hd_sq]; ring
    have hnum_le : (R_tip + a) ^ 2 - d ^ 2 ≤ (2 * η + β) * (2 * R_tip + 2 * R₀ + β) := by
      have ha_upper : R_tip + a ≤ R_tip + R₀ + η + β := by linarith
      have hd_lower : R_tip + R₀ - η ≤ d := hco
      have h1 : (R_tip + a) ^ 2 ≤ (R_tip + R₀ + η + β) ^ 2 :=
        pow_le_pow_left₀ (by linarith) ha_upper 2
      have h2 : (R_tip + R₀ - η) ^ 2 ≤ d ^ 2 :=
        pow_le_pow_left₀ (by linarith) hd_lower 2
      have hfac : (R_tip + R₀ + η + β) ^ 2 - (R_tip + R₀ - η) ^ 2 =
          (2 * η + β) * (2 * R_tip + 2 * R₀ + β) := by ring
      linarith
    have hden_ge : R_tip * (R₀ - η) ≤ R_tip * a :=
      mul_le_mul_of_nonneg_left hpo_lo (le_of_lt hRtip)
    have hden_pos : 0 < R_tip * (R₀ - η) := mul_pos hRtip (by linarith)
    have hRa_pos : 0 < R_tip * a := mul_pos hRtip ha_pos
    have hR₀_pos : 0 < R₀ := by linarith
    have hsq_bound : eucNormSq (fun i => n_eff i - u_p i) ≤
        (2 * η + β) * (2 * R_tip + 2 * R₀ + β) / (R_tip * (R₀ - η)) := by
      have hfrac1 : eucNormSq (fun i => n_eff i - u_p i) = ((R_tip + a) ^ 2 - d ^ 2) / (R_tip * a) := by
        rw [← hcos_id, mul_div_cancel_left₀ _ (ne_of_gt hRa_pos)]
      rw [hfrac1]
      calc ((R_tip + a) ^ 2 - d ^ 2) / (R_tip * a)
          ≤ ((2 * η + β) * (2 * R_tip + 2 * R₀ + β)) / (R_tip * a) :=
            div_le_div_of_nonneg_right hnum_le (le_of_lt hRa_pos)
        _ ≤ ((2 * η + β) * (2 * R_tip + 2 * R₀ + β)) / (R_tip * (R₀ - η)) :=
            div_le_div_of_nonneg_left (by positivity) hden_pos hden_ge
    unfold eucNorm
    exact Real.sqrt_le_sqrt hsq_bound
  -- Step 2: Geodesic shift bound on `‖u_p - n₀‖₂`.
  have hpart2 : eucNorm (fun i => u_p i - n₀ i) ≤ (δ_p + η + β) / (R₀ - η) := by
    have hdecomp : (fun i => u_p i - n₀ i) =
        (fun i => a⁻¹ * (p₀ i - p i) + ((R₀ - a) / a) * n₀ i) := by
      ext i
      simp only [u_p, o₀]
      field_simp [ha_ne]
      ring
    rw [hdecomp]
    have htri := eucNorm_add_le (fun i => a⁻¹ * (p₀ i - p i)) (fun i => ((R₀ - a) / a) * n₀ i)
    have h1 : eucNorm (fun i => a⁻¹ * (p₀ i - p i)) ≤ δ_p / a := by
      rw [eucNorm_smul, abs_of_pos (inv_pos.2 ha_pos)]
      have hsym : eucNorm (fun i => p₀ i - p i) = eucNorm (fun i => p i - p₀ i) := by
        unfold eucNorm eucNormSq
        congr 1; refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [hsym, inv_mul_eq_div]
      exact div_le_div_of_nonneg_right hdp (le_of_lt ha_pos)
    have h2 : eucNorm (fun i => ((R₀ - a) / a) * n₀ i) ≤ (η + β) / a := by
      rw [eucNorm_smul]
      have hn0_norm : eucNorm n₀ = 1 := by unfold eucNorm; rw [hn₀, Real.sqrt_one]
      rw [hn0_norm, mul_one, abs_div, abs_of_pos ha_pos]
      have habs : |R₀ - a| ≤ η + β := abs_le.2 ⟨by linarith, by linarith⟩
      exact div_le_div_of_nonneg_right habs (le_of_lt ha_pos)
    have hsum : (δ_p + η + β) / a ≤ (δ_p + η + β) / (R₀ - η) :=
      div_le_div_of_nonneg_left (by linarith) (by linarith) hpo_lo
    calc eucNorm (fun i => a⁻¹ * (p₀ i - p i) + ((R₀ - a) / a) * n₀ i)
        ≤ eucNorm (fun i => a⁻¹ * (p₀ i - p i)) + eucNorm (fun i => ((R₀ - a) / a) * n₀ i) := htri
      _ ≤ δ_p / a + (η + β) / a := add_le_add h1 h2
      _ = (δ_p + η + β) / a := by ring
      _ ≤ (δ_p + η + β) / (R₀ - η) := hsum
  calc eucNorm (fun i => n_eff i - n₀ i)
      ≤ eucNorm (fun i => n_eff i - u_p i) + eucNorm (fun i => u_p i - n₀ i) :=
        eucNorm_sub_le_add n_eff u_p n₀
    _ ≤ tipNormalBound R_tip R₀ η β δ_p := add_le_add hpart1 hpart2

/-! ### Theorem 3.2: Certified Rough & Fractal Prosthetic ICRs in 2D and 3D -/

/-- Convert `Pt2 = ℝ × ℝ` to `Fin 2 → ℝ`. -/
def pt2ToFin2 (x : Pt2) : Fin 2 → ℝ := ![x.1, x.2]

/-- Convert `Fin 2 → ℝ` to `Pt2 = ℝ × ℝ`. -/
def fin2ToPt2 (x : Fin 2 → ℝ) : Pt2 := (x 0, x 1)

lemma eucNormSq_pt2 (x : Pt2) : eucNormSq (pt2ToFin2 x) = x.1 ^ 2 + x.2 ^ 2 := by
  simp [eucNormSq, pt2ToFin2, Fin.sum_univ_two]

/-- **Theorem 3.2a (Certified 2D Finite-Tip Rough/Fractal ICR)**:
Given 4 nominal planar contacts `(p₀, n₀)` (`‖p₀ j‖₂ ≤ R`, `‖n₀ j‖₂ = 1`) with interior osculating
ball radius `R₀ > η ≥ 0`, augmented wrench inverse `B₀`, row-sum bound `C₀`, and barycentric margin
`lam_min`, suppose a circular fingertip of radius `R_tip > 0` contacts an arbitrary rough or
nowhere-differentiable 2D boundary at 4 points `p j` with centers `c j` satisfying the inner/outer
Hausdorff shell conditions (`η`, `β`) and positioning error `δ_p`.
If `δ_n := tipNormalBound R_tip R₀ η β δ_p` satisfies the Neumann ICR budget, then the resulting
proximal contact wrenches `wrench2D (p j) (n_eff j)` achieve strict form-closure and certified
Ferrari–Canny quality `Q₁ ≥ lam_min / (4 * C₀)` (with **zero differentiability** on `∂Ω`). -/
theorem certified_rough_icr_2D
    (p₀ n₀ : Fin 4 → Pt2)
    (B₀ : Matrix (Fin 4) (Fin 4) ℝ)
    (hWB₀ : augWrenchMat (fun j => wrench2D (p₀ j) (n₀ j)) * B₀ = 1)
    {R C₀ lam_min R_tip R₀ η β δ_p : ℝ}
    (hR : 0 ≤ R) (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min)
    (hRtip : 0 < R_tip) (hη : 0 ≤ η) (hβ : 0 ≤ β) (hδp : 0 ≤ δ_p) (hR₀_gt : η < R₀)
    (hp₀ : ∀ j, (p₀ j).1 ^ 2 + (p₀ j).2 ^ 2 ≤ R ^ 2)
    (hn₀ : ∀ j, (n₀ j).1 ^ 2 + (n₀ j).2 ^ 2 = 1)
    (hB₀_norm : ∀ j, ∑ k, |B₀ j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B₀ j (Fin.last 3))
    (h_neumann : 4 * C₀ * max (tipNormalBound R_tip R₀ η β δ_p)
      (R * tipNormalBound R_tip R₀ η β δ_p + δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (4 * max (tipNormalBound R_tip R₀ η β δ_p)
      (R * tipNormalBound R_tip R₀ η β δ_p + δ_p)) ≤ lam_min / 2)
    (p c : Fin 4 → Pt2)
    (hcp : ∀ j, eucNorm (fun i => pt2ToFin2 (c j) i - pt2ToFin2 (p j) i) = R_tip)
    (hco : ∀ j, R_tip + R₀ - η ≤
      eucNorm (fun i => pt2ToFin2 (c j) i - (pt2ToFin2 (p₀ j) i + R₀ * pt2ToFin2 (n₀ j) i)))
    (hpo_lo : ∀ j, R₀ - η ≤
      eucNorm (fun i => pt2ToFin2 (p j) i - (pt2ToFin2 (p₀ j) i + R₀ * pt2ToFin2 (n₀ j) i)))
    (hpo_hi : ∀ j,
      eucNorm (fun i => pt2ToFin2 (p j) i - (pt2ToFin2 (p₀ j) i + R₀ * pt2ToFin2 (n₀ j) i)) ≤
        R₀ + η + β)
    (hdp : ∀ j, eucNorm (fun i => pt2ToFin2 (p j) i - pt2ToFin2 (p₀ j) i) ≤ δ_p) :
    let n_eff : Fin 4 → Pt2 := fun j => (R_tip⁻¹ * ((p j).1 - (c j).1), R_tip⁻¹ * ((p j).2 - (c j).2))
    HasQualityQ1 (fun j => wrench2D (p j) (n_eff j)) (lam_min / (4 * C₀)) ∧
      HasQualityQ1_L2 (fun j => wrench2D (p j) (n_eff j)) (lam_min / (4 * C₀)) ∧
      HasFormClosure (fun j => wrench2D (p j) (n_eff j)) := by
  intro n_eff
  have hδn_nn : 0 ≤ tipNormalBound R_tip R₀ η β δ_p := tipNormalBound_nonneg hR₀_gt hη hβ hδp
  have hfilt : ∀ j,
      (n_eff j).1 ^ 2 + (n_eff j).2 ^ 2 = 1 ∧
      ((n_eff j).1 - (n₀ j).1) ^ 2 + ((n_eff j).2 - (n₀ j).2) ^ 2 ≤
        (tipNormalBound R_tip R₀ η β δ_p) ^ 2 := by
    intro j
    have hn0j : eucNormSq (pt2ToFin2 (n₀ j)) = 1 := by rw [eucNormSq_pt2]; exact hn₀ j
    have hf := finite_tip_normal_filter (pt2ToFin2 (p₀ j)) (pt2ToFin2 (n₀ j))
      (pt2ToFin2 (p j)) (pt2ToFin2 (c j)) hRtip hη hβ hδp hR₀_gt hn0j
      (hcp j) (hco j) (hpo_lo j) (hpo_hi j) (hdp j)
    refine ⟨?_, ?_⟩
    · simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, n_eff] using hf.1
    · have hsq := (eucNorm_le_iff hδn_nn).1 hf.2
      simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, n_eff] using hsq
  have hdp_sq : ∀ j, ((p j).1 - (p₀ j).1) ^ 2 + ((p j).2 - (p₀ j).2) ^ 2 ≤ δ_p ^ 2 := by
    intro j
    have hsq := (eucNorm_le_iff hδp).1 (hdp j)
    simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using hsq
  exact icr_2D_position_normal p₀ n₀ B₀ hWB₀ hR hC₀ hlam_pos hδp hδn_nn hp₀ hB₀_norm hlam₀
    h_neumann h_bary p n_eff (fun j => le_of_eq (hfilt j).1) hdp_sq (fun j => (hfilt j).2)

/-- **Theorem 3.2b (Certified 3D Spatial Finite-Tip Rough/Fractal ICR)**:
Given 7 nominal spatial contacts `(p₀, n₀)` (`‖p₀ j‖₂ ≤ R`, `‖n₀ j‖₂ = 1`) with interior osculating
ball radius `R₀ > η ≥ 0`, augmented `7 × 7` wrench inverse `B₀`, row-sum bound `C₀`, and
barycentric margin `lam_min`, suppose spherical fingertips of radius `R_tip > 0` contact an
arbitrary rough or nowhere-differentiable 3D surface at 7 points `p j` with centers `c j`
satisfying the inner/outer Hausdorff shell conditions (`η`, `β`) and positioning error `δ_p`.
If `δ_n := tipNormalBound R_tip R₀ η β δ_p` satisfies the 3D Neumann ICR budget, then the
proximal wrenches achieve spatial form-closure and `Q₁ ≥ lam_min / (4 * C₀)`. -/
theorem certified_rough_icr_3D
    (p₀ n₀ : Fin 7 → Pt3)
    (B₀ : Matrix (Fin 7) (Fin 7) ℝ)
    (hWB₀ : augWrenchMat (fun j => wrench3D (p₀ j) (n₀ j)) * B₀ = 1)
    {R C₀ lam_min R_tip R₀ η β δ_p : ℝ}
    (hR : 0 ≤ R) (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min)
    (hRtip : 0 < R_tip) (hη : 0 ≤ η) (hβ : 0 ≤ β) (hδp : 0 ≤ δ_p) (hR₀_gt : η < R₀)
    (hp₀ : ∀ j, ∑ k : Fin 3, (p₀ j k) ^ 2 ≤ R ^ 2)
    (hn₀ : ∀ j, ∑ k : Fin 3, (n₀ j k) ^ 2 = 1)
    (hB₀_norm : ∀ j, ∑ k, |B₀ j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B₀ j (Fin.last 6))
    (h_neumann : 7 * C₀ * max (tipNormalBound R_tip R₀ η β δ_p)
      (R * tipNormalBound R_tip R₀ η β δ_p + δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (7 * max (tipNormalBound R_tip R₀ η β δ_p)
      (R * tipNormalBound R_tip R₀ η β δ_p + δ_p)) ≤ lam_min / 2)
    (p c : Fin 7 → Pt3)
    (hcp : ∀ j, eucNorm (fun i => c j i - p j i) = R_tip)
    (hco : ∀ j, R_tip + R₀ - η ≤
      eucNorm (fun i => c j i - (p₀ j i + R₀ * n₀ j i)))
    (hpo_lo : ∀ j, R₀ - η ≤
      eucNorm (fun i => p j i - (p₀ j i + R₀ * n₀ j i)))
    (hpo_hi : ∀ j,
      eucNorm (fun i => p j i - (p₀ j i + R₀ * n₀ j i)) ≤ R₀ + η + β)
    (hdp : ∀ j, eucNorm (fun i => p j i - p₀ j i) ≤ δ_p) :
    let n_eff : Fin 7 → Pt3 := fun j i => R_tip⁻¹ * (p j i - c j i)
    HasQualityQ1 (fun j => wrench3D (p j) (n_eff j)) (lam_min / (4 * C₀)) ∧
      HasQualityQ1_L2 (fun j => wrench3D (p j) (n_eff j)) (lam_min / (4 * C₀)) ∧
      HasFormClosure (fun j => wrench3D (p j) (n_eff j)) := by
  intro n_eff
  have hδn_nn : 0 ≤ tipNormalBound R_tip R₀ η β δ_p := tipNormalBound_nonneg hR₀_gt hη hβ hδp
  have hfilt : ∀ j,
      (∑ k : Fin 3, (n_eff j k) ^ 2 = 1) ∧
      (∑ k : Fin 3, (n_eff j k - n₀ j k) ^ 2 ≤ (tipNormalBound R_tip R₀ η β δ_p) ^ 2) := by
    intro j
    have hf := finite_tip_normal_filter (p₀ j) (n₀ j) (p j) (c j) hRtip hη hβ hδp hR₀_gt
      (hn₀ j) (hcp j) (hco j) (hpo_lo j) (hpo_hi j) (hdp j)
    exact ⟨hf.1, (eucNorm_le_iff hδn_nn).1 hf.2⟩
  have hdp_sq : ∀ j, ∑ k : Fin 3, (p j k - p₀ j k) ^ 2 ≤ δ_p ^ 2 := fun j =>
    (eucNorm_le_iff hδp).1 (hdp j)
  exact icr_3D_position_normal p₀ n₀ B₀ hWB₀ hR hC₀ hlam_pos hδp hδn_nn hp₀ hB₀_norm hlam₀
    h_neumann h_bary p n_eff (fun j => le_of_eq (hfilt j).1) hdp_sq (fun j => (hfilt j).2)

/-! ### Theorem 3.3: Certified Rough & Fractal Coulomb Force-Closure ICRs (2D & 3D) -/

/-- **Theorem 3.3a (Certified 2D Finite-Tip Rough/Fractal Coulomb Force-Closure ICR)**:
Composes `finite_tip_normal_filter` (Theorem 3.1) with `icr_coulomb_forceClosure_2D`
(Theorem 2.3a) for arbitrary finger count `m` (e.g., `m = 3` or `m = 4`) on an arbitrarily
rough or nowhere-differentiable 2D boundary under exact Coulomb friction `μ ≥ μ_min`.
The quality `Q₁` is normalized under unit total normal force (`⟨coneRay2D, n_eff⟩ = 1`). -/
theorem certified_rough_coulomb_icr_2D {m : ℕ}
    (p₀ n₀ : Fin m → Pt2) (idx : Fin 4 → Fin m) (s : Fin 4 → ℝ)
    (hs : ∀ j, |s j| ≤ 1)
    (B₀ : Matrix (Fin 4) (Fin 4) ℝ)
    {R C₀ lam_min μ_min R_tip R₀ η β δ_p : ℝ}
    (hWB₀ : augWrenchMat (fun j => wrench2D (p₀ (idx j)) (coneRay2D (n₀ (idx j)) (s j) μ_min)) * B₀ = 1)
    (hR : 0 ≤ R) (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min) (hμ_min : 0 ≤ μ_min)
    (hRtip : 0 < R_tip) (hη : 0 ≤ η) (hβ : 0 ≤ β) (hδp : 0 ≤ δ_p) (hR₀_gt : η < R₀)
    (hp₀ : ∀ k, (p₀ k).1 ^ 2 + (p₀ k).2 ^ 2 ≤ R ^ 2)
    (hn₀ : ∀ k, (n₀ k).1 ^ 2 + (n₀ k).2 ^ 2 = 1)
    (hB₀_norm : ∀ j, ∑ k, |B₀ j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B₀ j (Fin.last 3))
    (h_neumann : 4 * C₀ * max ((1 + μ_min) * tipNormalBound R_tip R₀ η β δ_p)
      (R * ((1 + μ_min) * tipNormalBound R_tip R₀ η β δ_p) + (1 + μ_min) * δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (4 * max ((1 + μ_min) * tipNormalBound R_tip R₀ η β δ_p)
      (R * ((1 + μ_min) * tipNormalBound R_tip R₀ η β δ_p) + (1 + μ_min) * δ_p)) ≤ lam_min / 2)
    (p c : Fin m → Pt2) {μ : ℝ} (hμ : μ_min ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => pt2ToFin2 (c k) i - pt2ToFin2 (p k) i) = R_tip)
    (hco : ∀ k, R_tip + R₀ - η ≤
      eucNorm (fun i => pt2ToFin2 (c k) i - (pt2ToFin2 (p₀ k) i + R₀ * pt2ToFin2 (n₀ k) i)))
    (hpo_lo : ∀ k, R₀ - η ≤
      eucNorm (fun i => pt2ToFin2 (p k) i - (pt2ToFin2 (p₀ k) i + R₀ * pt2ToFin2 (n₀ k) i)))
    (hpo_hi : ∀ k,
      eucNorm (fun i => pt2ToFin2 (p k) i - (pt2ToFin2 (p₀ k) i + R₀ * pt2ToFin2 (n₀ k) i)) ≤
        R₀ + η + β)
    (hdp : ∀ k, eucNorm (fun i => pt2ToFin2 (p k) i - pt2ToFin2 (p₀ k) i) ≤ δ_p) :
    let n_eff : Fin m → Pt2 := fun k => (R_tip⁻¹ * ((p k).1 - (c k).1), R_tip⁻¹ * ((p k).2 - (c k).2))
    HasQualityQ1 (fun j => wrench2D (p (idx j)) (coneRay2D (n_eff (idx j)) (s j) μ_min))
        (lam_min / (4 * C₀)) ∧
      HasForceClosure2D p n_eff μ := by
  intro n_eff
  have hδn_nn : 0 ≤ tipNormalBound R_tip R₀ η β δ_p := tipNormalBound_nonneg hR₀_gt hη hβ hδp
  have hfilt : ∀ k,
      (n_eff k).1 ^ 2 + (n_eff k).2 ^ 2 = 1 ∧
      ((n_eff k).1 - (n₀ k).1) ^ 2 + ((n_eff k).2 - (n₀ k).2) ^ 2 ≤
        (tipNormalBound R_tip R₀ η β δ_p) ^ 2 := by
    intro k
    have hn0k : eucNormSq (pt2ToFin2 (n₀ k)) = 1 := by rw [eucNormSq_pt2]; exact hn₀ k
    have hf := finite_tip_normal_filter (pt2ToFin2 (p₀ k)) (pt2ToFin2 (n₀ k))
      (pt2ToFin2 (p k)) (pt2ToFin2 (c k)) hRtip hη hβ hδp hR₀_gt hn0k
      (hcp k) (hco k) (hpo_lo k) (hpo_hi k) (hdp k)
    refine ⟨?_, ?_⟩
    · simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, n_eff] using hf.1
    · have hsq := (eucNorm_le_iff hδn_nn).1 hf.2
      simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, n_eff] using hsq
  have hdp_sq : ∀ k, ((p k).1 - (p₀ k).1) ^ 2 + ((p k).2 - (p₀ k).2) ^ 2 ≤ δ_p ^ 2 := by
    intro k
    simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using (eucNorm_le_iff hδp).1 (hdp k)
  exact icr_coulomb_forceClosure_2D p₀ n₀ idx s hs hR hC₀ hlam_pos hμ_min hδp hδn_nn hp₀
    B₀ hWB₀ hB₀_norm hlam₀ h_neumann h_bary p n_eff hμ
    (fun k => (hfilt k).1) hdp_sq (fun k => (hfilt k).2)

/-- **Theorem 3.3b (Certified 3D Finite-Tip Rough/Fractal Coulomb Force-Closure ICR)**:
Composes `finite_tip_normal_filter` (Theorem 3.1) with `icr_coulomb_forceClosure_3D`
(Theorem 2.3b) for arbitrary finger count `m` — in particular **`m = 4` spatial fingers** — on
any arbitrarily rough or nowhere-differentiable 3D surface under exact circular Coulomb friction
`μ ≥ μ_min` around the unit proximal inward normal `n_eff = R_tip⁻¹ (p - c)` (the outward normal
of the smooth rigid fingertip sphere is `-n_eff`). -/
theorem certified_rough_coulomb_icr_3D {m : ℕ}
    (p₀ n₀ : Fin m → Pt3) (idx : Fin 7 → Fin m) (t : Fin 7 → Pt3)
    (ht : ∀ j, ∑ k : Fin 3, (t j k) ^ 2 ≤ 1)
    (B₀ : Matrix (Fin 7) (Fin 7) ℝ)
    {R C₀ lam_min μ_min R_tip R₀ η β δ_p : ℝ}
    (hWB₀ : augWrenchMat (fun j => wrench3D (p₀ (idx j)) (coneRay3D (n₀ (idx j)) (t j) μ_min)) * B₀ = 1)
    (hR : 0 ≤ R) (hC₀ : 0 < C₀) (hlam_pos : 0 < lam_min) (hμ_min : 0 ≤ μ_min)
    (hRtip : 0 < R_tip) (hη : 0 ≤ η) (hβ : 0 ≤ β) (hδp : 0 ≤ δ_p) (hR₀_gt : η < R₀)
    (hp₀ : ∀ k, ∑ c : Fin 3, (p₀ k c) ^ 2 ≤ R ^ 2)
    (hn₀ : ∀ k, ∑ c : Fin 3, (n₀ k c) ^ 2 = 1)
    (hB₀_norm : ∀ j, ∑ k, |B₀ j k| ≤ C₀)
    (hlam₀ : ∀ j, lam_min ≤ B₀ j (Fin.last 6))
    (h_neumann : 7 * C₀ * max ((1 + 2 * μ_min) * tipNormalBound R_tip R₀ η β δ_p)
      (R * ((1 + 2 * μ_min) * tipNormalBound R_tip R₀ η β δ_p) + (1 + μ_min) * δ_p) ≤ 1 / 2)
    (h_bary : 2 * C₀ ^ 2 * (7 * max ((1 + 2 * μ_min) * tipNormalBound R_tip R₀ η β δ_p)
      (R * ((1 + 2 * μ_min) * tipNormalBound R_tip R₀ η β δ_p) + (1 + μ_min) * δ_p)) ≤ lam_min / 2)
    (p c : Fin m → Pt3) {μ : ℝ} (hμ : μ_min ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => c k i - p k i) = R_tip)
    (hco : ∀ k, R_tip + R₀ - η ≤
      eucNorm (fun i => c k i - (p₀ k i + R₀ * n₀ k i)))
    (hpo_lo : ∀ k, R₀ - η ≤
      eucNorm (fun i => p k i - (p₀ k i + R₀ * n₀ k i)))
    (hpo_hi : ∀ k,
      eucNorm (fun i => p k i - (p₀ k i + R₀ * n₀ k i)) ≤ R₀ + η + β)
    (hdp : ∀ k, eucNorm (fun i => p k i - p₀ k i) ≤ δ_p) :
    let n_eff : Fin m → Pt3 := fun k i => R_tip⁻¹ * (p k i - c k i)
    HasQualityQ1 (fun j => wrench3D (p (idx j)) (coneRay3D (n_eff (idx j)) (t j) μ_min))
        (lam_min / (4 * C₀)) ∧
      HasForceClosure3D p n_eff μ := by
  intro n_eff
  have hδn_nn : 0 ≤ tipNormalBound R_tip R₀ η β δ_p := tipNormalBound_nonneg hR₀_gt hη hβ hδp
  have hfilt : ∀ k,
      (∑ i : Fin 3, (n_eff k i) ^ 2 = 1) ∧
      (∑ i : Fin 3, (n_eff k i - n₀ k i) ^ 2 ≤ (tipNormalBound R_tip R₀ η β δ_p) ^ 2) := by
    intro k
    have hf := finite_tip_normal_filter (p₀ k) (n₀ k) (p k) (c k) hRtip hη hβ hδp hR₀_gt
      (hn₀ k) (hcp k) (hco k) (hpo_lo k) (hpo_hi k) (hdp k)
    exact ⟨hf.1, (eucNorm_le_iff hδn_nn).1 hf.2⟩
  have hdp_sq : ∀ k, ∑ i : Fin 3, (p k i - p₀ k i) ^ 2 ≤ δ_p ^ 2 := fun k =>
    (eucNorm_le_iff hδp).1 (hdp k)
  exact icr_coulomb_forceClosure_3D p₀ n₀ idx t ht hR hC₀ hlam_pos hμ_min hδp hδn_nn hp₀ hn₀
    B₀ hWB₀ hB₀_norm hlam₀ h_neumann h_bary p n_eff hμ
    (fun k => (hfilt k).1) hdp_sq (fun k => (hfilt k).2)

end GraspCert
