import GraspCert.GraspBenchmarks

/-!
# MesoRoughGrasp: Flat Half-Space Filter, Cone-Shrinking Lemma, Componentwise Stability, & V-Grooves

Extends `Certified-Rough-Grasping` from micro/fractal roughness (`η ~ 10⁻¹⁰..10⁻⁶`) into the
**meso-roughness regime** (`η ~ 10⁻⁵..10⁻²`, and `η = 0.15` for frictionless V-groove interlocking):

1. **Exact Flat Half-Space Filter (`flat_tip_normal_filter`, `flat_tip_lateral_shift_bound`)**:
   The `R₀ → ∞` limit of Theorem 3.1 for flat rough faces:
   `⟨n_eff, n₀⟩ ≥ 1 - 2η / R_tip` and `‖n_eff - n₀‖₂ ≤ √(4η / R_tip)` with **zero** `δ_p` term
   and factor `4` instead of `6`, plus the exact Pythagorean lateral contact-shift bound
   `‖p_lat‖₂ ≤ δ_c + √(4η R_tip - 4η²)` linking approach-axis accuracy `δ_c` to contact drift `δ_p`.
2. **Trigonometry-Free Cone-Shrinking Lemma (`cone_shrinking_general`, `_2D`, `_3D`)**:
   Whenever `⟨n_eff, n₀⟩ ≥ c_α > 0`, `1 - c_α² ≤ s_α²`, `s_α ≤ μ c_α`, and
   `μ_eff (c_α + μ s_α) ≤ μ c_α - s_α` (i.e. `μ_eff ≤ (μ - tan α)/(1 + μ tan α)`), the entire
   nominal Coulomb cone of coefficient `μ_eff` around `n₀` lies inside the perturbed Coulomb cone
   of coefficient `μ` around `n_eff`: `C_{μ_eff}(n₀) ⊆ C_μ(n_eff)`. This **eliminates normal
   perturbation `δ_n` completely** from the Neumann wrench-matrix bound!
3. **Componentwise Neumann Stability (`componentwise_formClosure_stability`)**:
   Exploits the exact identity `∑ j, B₀ j (last) = 1` (zero `C₀ * (d+1)` bloat on the barycentric
   column!) and zero perturbation on force rows when `δ_n` is absorbed into the friction cone.
4. **2-Point Valley Seating / V-Groove Interlocking (`vgroove_effective_cone_2D`)**:
   Proves that a single rigid circular fingertip seated in a deep macro-valley (`μ = 0` frictionless)
   generates the entire 2D force cone `InFrictionCone2D n_mid (√((1 - c)/(1 + c)))` around the
   bisector `n_mid`, plus exact-moment form-closure (`benchmark7_vgroove_macro_locking`, `η = 0.15`).
5. **Meso-Rough Benchmarks (BM6a, BM6a-spike, BM6b-flat, BM6b-coulomb, BM7)**:
   * **BM6a** (3D 4-finger Coulomb, `μ ≥ 1`, `μ_eff = 1/2`, `R_tip = 1/2`): **`η = 1/80 = 0.0125`**
     (`1.25 × 10⁸ ×` larger than BM4b-rough!), `δ_p = 1/100`.
   * **BM6a-spike** (worst-case isolated 3D spike): **`η = 1/25000 = 4 × 10⁻⁵`** with full lateral
     shift `√(4η R_tip) ≤ 1/110` (`4 × 10⁵ ×` larger than BM4b-rough!).
   * **BM6b-flat** (2D 4-finger frictionless, `μ = 0`): **`η = 1/5000 = 2 × 10⁻⁴`** (`70 ×` larger
     than BM1's `1/350000`!).
   * **BM6b-coulomb** (2D 4-finger Coulomb, `μ ≥ 1`): **`η = 1/80 = 0.0125`**.
   * **BM7** (2D 4-finger frictionless V-groove locking around a circle): **`η = 3/20 = 0.15`**.
-/

namespace GraspCert

/-! ### 1. Exact Flat Half-Space Finite-Tip Filter (`R₀ = ∞`) -/

/-- **Theorem 6.1a (Exact Flat Half-Space Finite-Tip Normal Filter, arbitrary dimension)**:
If a rigid ball `B_{R_tip}(c)` touches a rough surface at `p` (`‖c - p‖₂ = R_tip`) above a flat
inner half-space (`⟨c - p₀, -n₀⟩ ≥ R_tip - η`) and below a flat outer cap (`⟨p - p₀, -n₀⟩ ≤ η`),
then the proximal inward unit normal `n_eff = R_tip⁻¹ (p - c)` satisfies:
1. `‖n_eff‖₂² = 1`,
2. `⟨n_eff, n₀⟩ ≥ 1 - 2η / R_tip`,
3. `‖n_eff - n₀‖₂² ≤ 4η / R_tip`,
4. `‖n_eff - n₀‖₂ ≤ √(4η / R_tip)`.
Requires **zero** differentiability, **zero** `R₀`, and has **zero** `δ_p` dependence. -/
theorem flat_tip_normal_filter {n : ℕ}
    (p₀ n₀ p c : Fin n → ℝ) {R_tip η : ℝ}
    (hRtip : 0 < R_tip) (_hη : 0 ≤ η)
    (hn₀ : eucNormSq n₀ = 1)
    (hcp : eucNorm (fun i => c i - p i) = R_tip)
    (hinner : R_tip - η ≤ ∑ i : Fin n, (c i - p₀ i) * (-n₀ i))
    (houter : ∑ i : Fin n, (p i - p₀ i) * (-n₀ i) ≤ η) :
    let n_eff : Fin n → ℝ := fun i => R_tip⁻¹ * (p i - c i)
    eucNormSq n_eff = 1 ∧
    1 - 2 * η / R_tip ≤ eucDot n_eff n₀ ∧
    eucNormSq (fun i => n_eff i - n₀ i) ≤ 4 * η / R_tip ∧
    eucNorm (fun i => n_eff i - n₀ i) ≤ Real.sqrt (4 * η / R_tip) := by
  intro n_eff
  have hR_ne : R_tip ≠ 0 := ne_of_gt hRtip
  have hcp_sq : eucNormSq (fun i => p i - c i) = R_tip ^ 2 := by
    have h1 : eucNormSq (fun i => c i - p i) = R_tip ^ 2 := by
      rw [← eucNorm_sq, hcp]
    have h2 : eucNormSq (fun i => p i - c i) = eucNormSq (fun i => c i - p i) := by
      simp only [eucNormSq]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    exact h2.trans h1
  have hunit : eucNormSq n_eff = 1 := by
    change eucNormSq (fun i => R_tip⁻¹ * (p i - c i)) = 1
    rw [eucNormSq_smul, hcp_sq]
    field_simp [hR_ne]
  have hdiff_dot : R_tip - 2 * η ≤ eucDot (fun i => p i - c i) n₀ := by
    have heq : eucDot (fun i => p i - c i) n₀ =
        (∑ i : Fin n, (c i - p₀ i) * (-n₀ i)) - (∑ i : Fin n, (p i - p₀ i) * (-n₀ i)) := by
      unfold eucDot
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    linarith
  have hdot : 1 - 2 * η / R_tip ≤ eucDot n_eff n₀ := by
    have heq : eucDot n_eff n₀ = R_tip⁻¹ * eucDot (fun i => p i - c i) n₀ := by
      simp only [eucDot, n_eff, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [heq]
    have hmul := mul_le_mul_of_nonneg_left hdiff_dot (inv_nonneg.2 (le_of_lt hRtip))
    have hlhs : R_tip⁻¹ * (R_tip - 2 * η) = 1 - 2 * η / R_tip := by field_simp [hR_ne]
    linarith
  have hsq : eucNormSq (fun i => n_eff i - n₀ i) ≤ 4 * η / R_tip := by
    rw [eucNormSq_sub, hunit, hn₀]
    have h2 : 2 * (2 * η / R_tip) = 4 * η / R_tip := by ring
    linarith
  have hnorm : eucNorm (fun i => n_eff i - n₀ i) ≤ Real.sqrt (4 * η / R_tip) := by
    unfold eucNorm
    exact Real.sqrt_le_sqrt hsq
  exact ⟨hunit, hdot, hsq, hnorm⟩

/-- **Theorem 6.1b (Exact Pythagorean Lateral Contact-Shift Bound)**:
When a ball of radius `R_tip` approaches a flat rough face (`|⟨p - p₀, -n₀⟩| ≤ η`, `2η ≤ R_tip`)
with center lateral offset `‖c_lat‖₂ ≤ δ_c`, the actual first-touch contact point `p` satisfies:
`‖p - p₀‖₂² ≤ (δ_c + √(4η R_tip - 4η²))² + η²`.
This quantitatively separates approach-axis accuracy `δ_c` from worst-case isolated-spike
contact-point shift `√(4η R_tip - 4η²)`. -/
theorem flat_tip_lateral_shift_bound {n : ℕ}
    (p₀ n₀ p c : Fin n → ℝ) {R_tip η δ_c : ℝ}
    (hRtip : 0 < R_tip) (hη : 0 ≤ η) (h2η : 2 * η ≤ R_tip) (hδc : 0 ≤ δ_c)
    (hn₀ : eucNormSq n₀ = 1)
    (hcp : eucNorm (fun i => c i - p i) = R_tip)
    (hinner : R_tip - η ≤ ∑ i : Fin n, (c i - p₀ i) * (-n₀ i))
    (hp_band : |∑ i : Fin n, (p i - p₀ i) * (-n₀ i)| ≤ η)
    (hc_lat : eucNorm (fun i => (c i - p₀ i) - eucDot (fun k => c k - p₀ k) n₀ * n₀ i) ≤ δ_c) :
    eucNormSq (fun i => p i - p₀ i) ≤
      (δ_c + Real.sqrt (4 * η * R_tip - 4 * η ^ 2)) ^ 2 + η ^ 2 := by
  have hpyth : ∀ v : Fin n → ℝ,
      eucNormSq v =
        eucNormSq (fun i => v i - eucDot v n₀ * n₀ i) + (eucDot v n₀) ^ 2 := by
    intro v
    set d := eucDot v n₀
    have h1 : eucNormSq (fun i => v i - d * n₀ i) =
        eucNormSq v - 2 * d * eucDot v n₀ + d ^ 2 * eucNormSq n₀ := by
      simp only [eucNormSq, eucDot, Finset.mul_sum, ← Finset.sum_sub_distrib,
        ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [h1, hn₀]
    dsimp only [d]; ring
  set pc : Fin n → ℝ := fun i => p i - c i
  set p_lat : Fin n → ℝ := fun i => (p i - p₀ i) - eucDot (fun k => p k - p₀ k) n₀ * n₀ i
  set c_lat : Fin n → ℝ := fun i => (c i - p₀ i) - eucDot (fun k => c k - p₀ k) n₀ * n₀ i
  set pc_lat : Fin n → ℝ := fun i => pc i - eucDot pc n₀ * n₀ i
  have hpc_sq : eucNormSq pc = R_tip ^ 2 := by
    have h1 : eucNormSq (fun i => c i - p i) = R_tip ^ 2 := by rw [← eucNorm_sq, hcp]
    have h2 : eucNormSq pc = eucNormSq (fun i => c i - p i) := by
      simp only [eucNormSq, pc]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    exact h2.trans h1
  have hp_hi : ∑ i : Fin n, (p i - p₀ i) * (-n₀ i) ≤ η := (abs_le.1 hp_band).2
  have hpc_dot : R_tip - 2 * η ≤ eucDot pc n₀ := by
    have heq : eucDot pc n₀ =
        (∑ i : Fin n, (c i - p₀ i) * (-n₀ i)) - (∑ i : Fin n, (p i - p₀ i) * (-n₀ i)) := by
      unfold eucDot pc
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    linarith
  have hpc_lat_sq : eucNormSq pc_lat ≤ 4 * η * R_tip - 4 * η ^ 2 := by
    have hp := hpyth pc
    have hsq_dot : (R_tip - 2 * η) ^ 2 ≤ (eucDot pc n₀) ^ 2 := by nlinarith
    linarith
  have hrad_nn : 0 ≤ 4 * η * R_tip - 4 * η ^ 2 := by nlinarith
  have hpc_lat_le : eucNorm pc_lat ≤ Real.sqrt (4 * η * R_tip - 4 * η ^ 2) :=
    Real.sqrt_le_sqrt hpc_lat_sq
  have hp_lat_eq : p_lat = fun i => c_lat i + pc_lat i := by
    ext i
    have hdot_add : eucDot (fun k => p k - p₀ k) n₀ =
        eucDot (fun k => c k - p₀ k) n₀ + eucDot pc n₀ := by
      unfold eucDot pc
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun k _ => by ring)
    dsimp only [p_lat, c_lat, pc_lat, pc]
    rw [hdot_add]; ring
  have hp_lat_norm : eucNorm p_lat ≤ δ_c + Real.sqrt (4 * η * R_tip - 4 * η ^ 2) := by
    rw [hp_lat_eq]
    exact (eucNorm_add_le c_lat pc_lat).trans (add_le_add hc_lat hpc_lat_le)
  have hp_lat_sq : eucNormSq p_lat ≤ (δ_c + Real.sqrt (4 * η * R_tip - 4 * η ^ 2)) ^ 2 :=
    (eucNorm_le_iff (by positivity)).1 hp_lat_norm
  have hp_dot_sq : (eucDot (fun i => p i - p₀ i) n₀) ^ 2 ≤ η ^ 2 := by
    have hneg : eucDot (fun i => p i - p₀ i) n₀ = -(∑ i : Fin n, (p i - p₀ i) * (-n₀ i)) := by
      unfold eucDot
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hneg, neg_sq]
    have h1 := abs_le.1 hp_band
    nlinarith
  have hfinal := hpyth (fun i => p i - p₀ i)
  linarith

/-! ### 2. Trigonometry-Free Dimension-Independent Cone-Shrinking Lemma -/

/-- **Theorem 6.2 (Trigonometry-Free Cone-Shrinking Lemma on `Fin n → ℝ`)**:
Let `n₀, n_eff` be unit vectors with `⟨n_eff, n₀⟩ ≥ c_α > 0` and rational/real sine upper bound
`1 - c_α² ≤ s_α²` (`s_α ≥ 0`). If `μ_eff ≥ 0` satisfies the exact rational inequality
`s_α ≤ μ * c_α` and `μ_eff * (c_α + μ * s_α) ≤ μ * c_α - s_α`, then EVERY force `f` inside the
nominal quadratic Coulomb cone of coefficient `μ_eff` around `n₀` automatically lies inside the
true quadratic Coulomb cone of coefficient `μ` around `n_eff`. -/
theorem cone_shrinking_general {n : ℕ}
    {n₀ n_eff f : Fin n → ℝ} {c_α s_α μ μ_eff : ℝ}
    (hn₀ : eucNormSq n₀ = 1) (hneff : eucNormSq n_eff = 1)
    (hc_pos : 0 < c_α) (hs_nn : 0 ≤ s_α) (hs_ge : 1 - c_α ^ 2 ≤ s_α ^ 2)
    (hdot : c_α ≤ eucDot n_eff n₀)
    (hμ : 0 ≤ μ) (hμ_eff : 0 ≤ μ_eff)
    (hs_cone : s_α ≤ μ * c_α)
    (hshrink : μ_eff * (c_α + μ * s_α) ≤ μ * c_α - s_α)
    (hf_n : 0 ≤ eucDot f n₀)
    (hf_t : eucNormSq (fun i => f i - eucDot f n₀ * n₀ i) ≤ (μ_eff * eucDot f n₀) ^ 2) :
    0 ≤ eucDot f n_eff ∧
    eucNormSq (fun i => f i - eucDot f n_eff * n_eff i) ≤ (μ * eucDot f n_eff) ^ 2 := by
  set c := eucDot n_eff n₀
  set f₀ := eucDot f n₀
  set u_perp : Fin n → ℝ := fun i => n_eff i - c * n₀ i
  set f_perp : Fin n → ℝ := fun i => f i - f₀ * n₀ i
  have hpyth_u : eucNormSq u_perp = 1 - c ^ 2 := by
    have h1 : eucNormSq u_perp = eucNormSq n_eff - 2 * c * eucDot n_eff n₀ + c ^ 2 * eucNormSq n₀ := by
      simp only [eucNormSq, eucDot, u_perp, Finset.mul_sum, ← Finset.sum_sub_distrib,
        ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [h1, hneff, hn₀]; dsimp only [c]; ring
  have hc_le_one : c ^ 2 ≤ 1 := by linarith [eucNormSq_nonneg u_perp]
  have hu_sq_le : eucNormSq u_perp ≤ s_α ^ 2 := by
    rw [hpyth_u]; nlinarith
  have hc_α_le_one : c_α ^ 2 ≤ 1 := by nlinarith
  set s_t := Real.sqrt (1 - c_α ^ 2)
  have hst_nn : 0 ≤ s_t := Real.sqrt_nonneg _
  have hst_sq : s_t ^ 2 = 1 - c_α ^ 2 := Real.sq_sqrt (by linarith)
  have hst_le : s_t ≤ s_α := by
    unfold s_t; exact Real.sqrt_le_iff.2 ⟨hs_nn, hs_ge⟩
  have hshrink_t : μ_eff * (c_α + μ * s_t) ≤ μ * c_α - s_t := by
    nlinarith [mul_nonneg hμ hμ_eff]
  have hst_cone : s_t ≤ μ * c_α := hst_le.trans hs_cone
  -- Lower bound `⟨f, n_eff⟩ ≥ (c_α - μ_eff * s_t) * f₀`
  have hdecomp : eucDot f n_eff = c * f₀ + eucDot f_perp u_perp := by
    have horth : eucDot f_perp n₀ = 0 := by
      have h1 : eucDot f_perp n₀ = eucDot f n₀ - f₀ * eucNormSq n₀ := by
        simp only [eucDot, eucNormSq, f_perp, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [h1, hn₀]; dsimp only [f₀]; ring
    have horth2 : eucDot n₀ u_perp = 0 := by
      have h1 : eucDot n₀ u_perp = eucDot n_eff n₀ - c * eucNormSq n₀ := by
        simp only [eucDot, eucNormSq, u_perp, Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun i _ => by ring)
      rw [h1, hn₀]; dsimp only [c]; ring
    have hsum : eucDot f n_eff =
        eucDot (fun i => f₀ * n₀ i + f_perp i) (fun i => c * n₀ i + u_perp i) := by
      refine Finset.sum_congr rfl (fun i _ => by simp only [f_perp, u_perp]; ring)
    have hexp : eucDot (fun i => f₀ * n₀ i + f_perp i) (fun i => c * n₀ i + u_perp i) =
        f₀ * c * eucNormSq n₀ + f₀ * eucDot n₀ u_perp + c * eucDot f_perp n₀ +
        eucDot f_perp u_perp := by
      simp only [eucDot, eucNormSq, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hsum, hexp, hn₀, horth, horth2]; ring
  have hu_sq_st : eucNormSq u_perp ≤ s_t ^ 2 := by rw [hpyth_u, hst_sq]; nlinarith
  have hcross_sq : (eucDot f_perp u_perp) ^ 2 ≤ (μ_eff * f₀ * s_t) ^ 2 := by
    calc (eucDot f_perp u_perp) ^ 2
        ≤ eucNormSq f_perp * eucNormSq u_perp := eucDot_sq_le f_perp u_perp
      _ ≤ (μ_eff * f₀) ^ 2 * s_t ^ 2 :=
          mul_le_mul hf_t hu_sq_st (eucNormSq_nonneg _) (by positivity)
      _ = (μ_eff * f₀ * s_t) ^ 2 := by ring
  have hcross_ge : -(μ_eff * f₀ * s_t) ≤ eucDot f_perp u_perp := by
    have hnn : 0 ≤ μ_eff * f₀ * s_t := by positivity
    nlinarith [sq_nonneg (eucDot f_perp u_perp + μ_eff * f₀ * s_t)]
  have hcoef_pos : 0 < c_α - μ_eff * s_t := by
    have hdenom : 0 < c_α + μ * s_t := by positivity
    have h1 : (c_α + μ * s_t) * (c_α - μ_eff * s_t) ≥ c_α ^ 2 + s_t ^ 2 := by
      nlinarith [mul_le_mul_of_nonneg_right hshrink_t hst_nn]
    have h2 : c_α ^ 2 + s_t ^ 2 = 1 := by linarith
    nlinarith
  have hf_neff_ge : (c_α - μ_eff * s_t) * f₀ ≤ eucDot f n_eff := by
    rw [hdecomp]; nlinarith
  have hf_neff_nn : 0 ≤ eucDot f n_eff := le_trans (by positivity) hf_neff_ge
  refine ⟨hf_neff_nn, ?_⟩
  -- Exact zero-trigonometry polynomial factorization for the cone inequality
  have hpyth_f0 : eucNormSq f = eucNormSq f_perp + f₀ ^ 2 := by
    have h1 : eucNormSq f_perp = eucNormSq f - 2 * f₀ * eucDot f n₀ + f₀ ^ 2 * eucNormSq n₀ := by
      simp only [eucNormSq, eucDot, f_perp, Finset.mul_sum, ← Finset.sum_sub_distrib,
        ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [h1, hn₀]; dsimp only [f₀]; ring
  have hpyth_fe : eucNormSq (fun i => f i - eucDot f n_eff * n_eff i) =
      eucNormSq f - (eucDot f n_eff) ^ 2 := by
    set d := eucDot f n_eff
    have h1 : eucNormSq (fun i => f i - d * n_eff i) =
        eucNormSq f - 2 * d * eucDot f n_eff + d ^ 2 * eucNormSq n_eff := by
      simp only [eucNormSq, eucDot, Finset.mul_sum, ← Finset.sum_sub_distrib,
        ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [h1, hneff]; dsimp only [d]; ring
  have hf_sq : eucNormSq f ≤ (1 + μ_eff ^ 2) * f₀ ^ 2 := by linarith
  have hpoly :
      (1 + μ ^ 2) * (c_α - μ_eff * s_t) ^ 2 - (1 + μ_eff ^ 2) * (c_α ^ 2 + s_t ^ 2) =
        (μ * c_α - s_t - μ_eff * (c_α + μ * s_t)) *
        (μ * (c_α - μ_eff * s_t) + (s_t + μ_eff * c_α)) := by ring
  have hfac1 : 0 ≤ μ * c_α - s_t - μ_eff * (c_α + μ * s_t) := by linarith
  have hfac2 : 0 ≤ μ * (c_α - μ_eff * s_t) + (s_t + μ_eff * c_α) := by positivity
  have hkey : 1 + μ_eff ^ 2 ≤ (1 + μ ^ 2) * (c_α - μ_eff * s_t) ^ 2 := by
    have hunit_cs : c_α ^ 2 + s_t ^ 2 = 1 := by linarith
    have hprod := mul_nonneg hfac1 hfac2
    rw [← hpoly, hunit_cs, mul_one] at hprod
    linarith
  have hfn_sq : ((c_α - μ_eff * s_t) * f₀) ^ 2 ≤ (eucDot f n_eff) ^ 2 := by
    nlinarith [mul_nonneg (le_of_lt hcoef_pos) hf_n]
  rw [hpyth_fe]
  have hstep : (1 + μ_eff ^ 2) * f₀ ^ 2 ≤ (1 + μ ^ 2) * (eucDot f n_eff) ^ 2 := by
    calc (1 + μ_eff ^ 2) * f₀ ^ 2
        ≤ ((1 + μ ^ 2) * (c_α - μ_eff * s_t) ^ 2) * f₀ ^ 2 :=
          mul_le_mul_of_nonneg_right hkey (sq_nonneg f₀)
      _ = (1 + μ ^ 2) * ((c_α - μ_eff * s_t) * f₀) ^ 2 := by ring
      _ ≤ (1 + μ ^ 2) * (eucDot f n_eff) ^ 2 :=
          mul_le_mul_of_nonneg_left hfn_sq (by positivity)
  linarith

/-- 2D specialization of `cone_shrinking_general`: `InFrictionCone2D n₀ μ_eff ⊆ InFrictionCone2D n_eff μ`. -/
theorem cone_shrinking_2D
    {n₀ n_eff f : Pt2} {c_α s_α μ μ_eff : ℝ}
    (hn₀ : n₀.1 ^ 2 + n₀.2 ^ 2 = 1) (hneff : n_eff.1 ^ 2 + n_eff.2 ^ 2 = 1)
    (hc_pos : 0 < c_α) (hs_nn : 0 ≤ s_α) (hs_ge : 1 - c_α ^ 2 ≤ s_α ^ 2)
    (hdot : c_α ≤ n_eff.1 * n₀.1 + n_eff.2 * n₀.2)
    (hμ : 0 ≤ μ) (hμ_eff : 0 ≤ μ_eff)
    (hs_cone : s_α ≤ μ * c_α)
    (hshrink : μ_eff * (c_α + μ * s_α) ≤ μ * c_α - s_α)
    (hf : InFrictionCone2D n₀ μ_eff f) :
    InFrictionCone2D n_eff μ f := by
  have hfn0 : 0 ≤ eucDot (pt2ToFin2 f) (pt2ToFin2 n₀) := by
    simpa [eucDot, Fin.sum_univ_two, pt2ToFin2] using hf.1
  have hft0 : eucNormSq (fun i => pt2ToFin2 f i -
      eucDot (pt2ToFin2 f) (pt2ToFin2 n₀) * pt2ToFin2 n₀ i) ≤
      (μ_eff * eucDot (pt2ToFin2 f) (pt2ToFin2 n₀)) ^ 2 := by
    have hlag : (f.1 - (f.1 * n₀.1 + f.2 * n₀.2) * n₀.1) ^ 2 +
        (f.2 - (f.1 * n₀.1 + f.2 * n₀.2) * n₀.2) ^ 2 =
        (-f.1 * n₀.2 + f.2 * n₀.1) ^ 2 := by
      have h1 : (f.1 - (f.1 * n₀.1 + f.2 * n₀.2) * n₀.1) ^ 2 +
          (f.2 - (f.1 * n₀.1 + f.2 * n₀.2) * n₀.2) ^ 2 -
          (-f.1 * n₀.2 + f.2 * n₀.1) ^ 2 =
          (n₀.1 ^ 2 + n₀.2 ^ 2 - 1) *
            ((f.1 * n₀.1 + f.2 * n₀.2) ^ 2 - (f.1 ^ 2 + f.2 ^ 2)) := by ring
      rw [hn₀] at h1; linarith
    simp [eucNormSq, eucDot, Fin.sum_univ_two, pt2ToFin2]
    rw [hlag]
    have h2 : |-f.1 * n₀.2 + f.2 * n₀.1| ≤ μ_eff * (f.1 * n₀.1 + f.2 * n₀.2) := hf.2
    have h3 : |-f.1 * n₀.2 + f.2 * n₀.1| ^ 2 ≤ (μ_eff * (f.1 * n₀.1 + f.2 * n₀.2)) ^ 2 :=
      pow_le_pow_left₀ (abs_nonneg _) h2 2
    simpa [sq_abs] using h3
  have hgen := cone_shrinking_general
    (n₀ := pt2ToFin2 n₀) (n_eff := pt2ToFin2 n_eff) (f := pt2ToFin2 f)
    (by simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using hn₀)
    (by simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using hneff)
    hc_pos hs_nn hs_ge
    (by simpa [eucDot, Fin.sum_univ_two, pt2ToFin2] using hdot)
    hμ hμ_eff hs_cone hshrink hfn0 hft0
  refine ⟨by simpa [eucDot, Fin.sum_univ_two, pt2ToFin2] using hgen.1, ?_⟩
  have hlag2 : (f.1 - (f.1 * n_eff.1 + f.2 * n_eff.2) * n_eff.1) ^ 2 +
      (f.2 - (f.1 * n_eff.1 + f.2 * n_eff.2) * n_eff.2) ^ 2 =
      (-f.1 * n_eff.2 + f.2 * n_eff.1) ^ 2 := by
    have h1 : (f.1 - (f.1 * n_eff.1 + f.2 * n_eff.2) * n_eff.1) ^ 2 +
        (f.2 - (f.1 * n_eff.1 + f.2 * n_eff.2) * n_eff.2) ^ 2 -
        (-f.1 * n_eff.2 + f.2 * n_eff.1) ^ 2 =
        (n_eff.1 ^ 2 + n_eff.2 ^ 2 - 1) *
          ((f.1 * n_eff.1 + f.2 * n_eff.2) ^ 2 - (f.1 ^ 2 + f.2 ^ 2)) := by ring
    rw [hneff] at h1; linarith
  have hsq2 : (-f.1 * n_eff.2 + f.2 * n_eff.1) ^ 2 ≤ (μ * (f.1 * n_eff.1 + f.2 * n_eff.2)) ^ 2 := by
    have := hgen.2
    simp [eucNormSq, eucDot, Fin.sum_univ_two, pt2ToFin2] at this
    linarith
  have hrhs_nn : 0 ≤ μ * (f.1 * n_eff.1 + f.2 * n_eff.2) := by
    have hfn : 0 ≤ f.1 * n_eff.1 + f.2 * n_eff.2 := by
      simpa [eucDot, Fin.sum_univ_two, pt2ToFin2] using hgen.1
    exact mul_nonneg hμ hfn
  nlinarith [sq_abs (-f.1 * n_eff.2 + f.2 * n_eff.1), abs_nonneg (-f.1 * n_eff.2 + f.2 * n_eff.1)]

/-- 3D specialization of `cone_shrinking_general`: `InFrictionCone3D n₀ μ_eff ⊆ InFrictionCone3D n_eff μ`. -/
theorem cone_shrinking_3D
    {n₀ n_eff f : Pt3} {c_α s_α μ μ_eff : ℝ}
    (hn₀ : ∑ k : Fin 3, (n₀ k) ^ 2 = 1) (hneff : ∑ k : Fin 3, (n_eff k) ^ 2 = 1)
    (hc_pos : 0 < c_α) (hs_nn : 0 ≤ s_α) (hs_ge : 1 - c_α ^ 2 ≤ s_α ^ 2)
    (hdot : c_α ≤ ∑ k : Fin 3, n_eff k * n₀ k)
    (hμ : 0 ≤ μ) (hμ_eff : 0 ≤ μ_eff)
    (hs_cone : s_α ≤ μ * c_α)
    (hshrink : μ_eff * (c_α + μ * s_α) ≤ μ * c_α - s_α)
    (hf : InFrictionCone3D n₀ μ_eff f) :
    InFrictionCone3D n_eff μ f :=
  cone_shrinking_general hn₀ hneff hc_pos hs_nn hs_ge hdot hμ hμ_eff hs_cone hshrink hf.1 hf.2

/-! ### 3. Tight Componentwise Neumann Form-Closure Stability -/

/-- Invert `I + M` on `Vec N` whenever `‖matToCLM M‖ ≤ θ < 1`, giving exact inverse norm `1 / (1 - θ)`. -/
lemma neumann_id_add_inv {N : ℕ} (M : Matrix (Fin N) (Fin N) ℝ) {θ : ℝ}
    (hθ_nn : 0 ≤ θ) (hθ_lt : θ < 1) (hM : ‖matToCLM M‖ ≤ θ) :
    ∃ S : Vec N ≃L[ℝ] Vec N,
      (S : Vec N →L[ℝ] Vec N) = matToCLM (1 + M) ∧
      ‖(S.symm : Vec N →L[ℝ] Vec N)‖ ≤ (1 - θ)⁻¹ := by
  have h1m_pos : 0 < 1 - θ := by linarith
  let K : NNReal := ⟨θ, hθ_nn⟩
  let T : Vec N → Vec N → Vec N := fun y x => y - M.mulVec x
  have hT_contr : ∀ y : Vec N, ContractingWith K (T y) := by
    intro y
    refine ⟨hθ_lt, LipschitzWith.of_dist_le_mul (fun x₁ x₂ => ?_)⟩
    rw [dist_eq_norm, dist_eq_norm]
    have hsub : T y x₁ - T y x₂ = -(matToCLM M (x₁ - x₂)) := by
      simp only [T, matToCLM_apply, Matrix.mulVec_sub]; abel
    rw [hsub, norm_neg]
    exact (ContinuousLinearMap.le_opNorm _ _).trans
      (mul_le_mul_of_nonneg_right hM (norm_nonneg _))
  have hsol_iff : ∀ y x : Vec N, T y x = x ↔ (1 + M).mulVec x = y := by
    intro y x
    rw [Matrix.add_mulVec, Matrix.one_mulVec]
    constructor
    · intro h
      have h' : y - M.mulVec x = x := h
      calc x + M.mulVec x = (y - M.mulVec x) + M.mulVec x := by rw [h']
        _ = y := sub_add_cancel y (M.mulVec x)
    · intro h
      change y - M.mulVec x = x
      rw [← h]; exact add_sub_cancel_right x (M.mulVec x)
  have hex : ∀ y : Vec N, ∃ x : Vec N, (1 + M).mulVec x = y := fun y => by
    obtain ⟨x, hx, _, _⟩ := (hT_contr y).exists_fixedPoint 0 (edist_ne_top _ _)
    exact ⟨x, (hsol_iff y x).1 hx⟩
  have hunique : ∀ y x₁ x₂ : Vec N,
      (1 + M).mulVec x₁ = y → (1 + M).mulVec x₂ = y → x₁ = x₂ := fun y x₁ x₂ h1 h2 =>
    ((hT_contr y).fixedPoint_unique ((hsol_iff y x₁).2 h1)).trans
      ((hT_contr y).fixedPoint_unique ((hsol_iff y x₂).2 h2)).symm
  choose invFun hinv_right using hex
  have hinv_left : ∀ x : Vec N, invFun ((1 + M).mulVec x) = x := fun x =>
    hunique _ _ x (hinv_right _) rfl
  have hinv_norm : ∀ y : Vec N, ‖invFun y‖ ≤ (1 - θ)⁻¹ * ‖y‖ := by
    intro y
    have hfix : invFun y = y - matToCLM M (invFun y) := ((hsol_iff y _).2 (hinv_right y)).symm
    have h1 : ‖invFun y‖ ≤ ‖y‖ + ‖matToCLM M (invFun y)‖ := by
      calc ‖invFun y‖ = ‖y - matToCLM M (invFun y)‖ := congrArg norm hfix
        _ ≤ ‖y‖ + ‖matToCLM M (invFun y)‖ := norm_sub_le _ _
    have h2 : ‖matToCLM M (invFun y)‖ ≤ θ * ‖invFun y‖ :=
      (ContinuousLinearMap.le_opNorm _ _).trans (mul_le_mul_of_nonneg_right hM (norm_nonneg _))
    have h3 : (1 - θ) * ‖invFun y‖ ≤ ‖y‖ := by linarith
    have h4 := mul_le_mul_of_nonneg_left h3 (inv_nonneg.2 (le_of_lt h1m_pos))
    have hlhs : (1 - θ)⁻¹ * ((1 - θ) * ‖invFun y‖) = ‖invFun y‖ := by
      field_simp [ne_of_gt h1m_pos]
    linarith
  let invLin : Vec N →ₗ[ℝ] Vec N :=
    { toFun := invFun
      map_add' := fun y₁ y₂ => by
        apply hunique (y₁ + y₂) _ _ (hinv_right _)
        rw [Matrix.mulVec_add, hinv_right, hinv_right]
      map_smul' := fun c y => by
        apply hunique (c • y) _ _ (hinv_right _)
        simp [Matrix.mulVec_smul, hinv_right] }
  let invCLM : Vec N →L[ℝ] Vec N := invLin.mkContinuous (1 - θ)⁻¹ hinv_norm
  let S : Vec N ≃L[ℝ] Vec N :=
    { toLinearEquiv :=
        { toFun := (1 + M).mulVec
          invFun := invFun
          map_add' := fun x y => Matrix.mulVec_add _ x y
          map_smul' := fun c x => Matrix.mulVec_smul _ c x
          left_inv := hinv_left
          right_inv := hinv_right }
      continuous_toFun := (matToCLM (1 + M)).continuous
      continuous_invFun := invCLM.continuous }
  refine ⟨S, by ext x i; rfl, ContinuousLinearMap.opNorm_le_bound _ (by positivity) hinv_norm⟩

/-- **Theorem 6.3 (Componentwise Neumann Form-Closure Stability)**:
Given nominal wrenches `w₀` with `augWrenchMat w₀ * B₀ = 1` and componentwise perturbation bounds
`|w j i - w₀ j i| ≤ Δ i j` (`i < d`), exploits the exact identity `∑ j, B₀ j (last) = 1`
(saving up to `(d + 1) * C₀ ×` on the barycentric perturbation bound!) and vanishing `Δ i j = 0`
on unperturbed rows (such as force rows after `cone_shrinking`). -/
theorem componentwise_formClosure_stability {d : ℕ}
    (w₀ : Fin (d + 1) → Vec d)
    (B₀ : Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ)
    (Δ : Fin d → Fin (d + 1) → ℝ)
    {C₀ θ δ_b lam_eff : ℝ}
    (hWB₀ : augWrenchMat w₀ * B₀ = 1)
    (hC₀ : 0 < C₀) (hθ_nn : 0 ≤ θ) (hθ_lt : θ < 1) (hδb_nn : 0 ≤ δ_b) (hlam_pos : 0 < lam_eff)
    (hB₀_norm : ∀ r, ∑ k, |B₀ r k| ≤ C₀)
    (hθ : ∀ r, ∑ i : Fin d, |B₀ r i.castSucc| * (∑ j : Fin (d + 1), Δ i j) ≤ θ)
    (hδb : ∀ r, ∑ i : Fin d, |B₀ r i.castSucc| *
      (∑ j : Fin (d + 1), Δ i j * |B₀ j (Fin.last d)|) ≤ δ_b)
    (hlam : ∀ r, lam_eff ≤ B₀ r (Fin.last d) - δ_b / (1 - θ))
    (w : Fin (d + 1) → Vec d)
    (hw : ∀ j i, |w j i - w₀ j i| ≤ Δ i j) :
    HasQualityQ1 w (lam_eff * (1 - θ) / C₀) ∧
    HasQualityQ1_L2 w (lam_eff * (1 - θ) / C₀) ∧
    HasFormClosure w := by
  have h1m_pos : 0 < 1 - θ := by linarith
  set A₀ := augWrenchMat w₀
  set A := augWrenchMat w
  set E := A - A₀
  set M := B₀ * E
  have hE_last : ∀ j : Fin (d + 1), E (Fin.last d) j = 0 := fun j => by
    simp [E, A, A₀, augWrenchMat]
  have hE_cast : ∀ (i : Fin d) (j : Fin (d + 1)), |E i.castSucc j| ≤ Δ i j := fun i j => by
    simpa [E, A, A₀, augWrenchMat] using hw j i
  have hM_mul_bound : ∀ (x : Vec (d + 1)) (r : Fin (d + 1)),
      |(M.mulVec x) r| ≤
        ∑ i : Fin d, |B₀ r i.castSucc| * (∑ j : Fin (d + 1), Δ i j * |x j|) := by
    intro x r
    have h1 : (M.mulVec x) r =
        ∑ i : Fin d, B₀ r i.castSucc * (∑ j : Fin (d + 1), E i.castSucc j * x j) := by
      have hmv : M.mulVec x = B₀.mulVec (E.mulVec x) := by
        dsimp only [M]; exact (Matrix.mulVec_mulVec x B₀ E).symm
      rw [hmv]
      simp only [Matrix.mulVec, dotProduct]
      rw [Fin.sum_univ_castSucc]
      have hlast : B₀ r (Fin.last d) * (∑ j, E (Fin.last d) j * x j) = 0 := by
        simp [hE_last]
      rw [hlast, add_zero]
    rw [h1]
    calc |∑ i : Fin d, B₀ r i.castSucc * (∑ j, E i.castSucc j * x j)|
        ≤ ∑ i : Fin d, |B₀ r i.castSucc * (∑ j, E i.castSucc j * x j)| :=
          Finset.abs_sum_le_sum_abs _ _
      _ = ∑ i : Fin d, |B₀ r i.castSucc| * |∑ j, E i.castSucc j * x j| := by
          refine Finset.sum_congr rfl (fun i _ => abs_mul _ _)
      _ ≤ ∑ i : Fin d, |B₀ r i.castSucc| * (∑ j, Δ i j * |x j|) := by
          refine Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left ?_ (abs_nonneg _))
          calc |∑ j, E i.castSucc j * x j|
              ≤ ∑ j, |E i.castSucc j * x j| := Finset.abs_sum_le_sum_abs _ _
            _ = ∑ j, |E i.castSucc j| * |x j| :=
                Finset.sum_congr rfl (fun j _ => abs_mul _ _)
            _ ≤ ∑ j, Δ i j * |x j| :=
                Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_right (hE_cast i j) (abs_nonneg _))
  have hM_norm : ‖matToCLM M‖ ≤ θ := by
    refine ContinuousLinearMap.opNorm_le_bound _ hθ_nn (fun x => ?_)
    rw [norm_vec_le_iff (mul_nonneg hθ_nn (norm_nonneg x))]
    intro r
    calc |(M.mulVec x) r|
        ≤ ∑ i : Fin d, |B₀ r i.castSucc| * (∑ j, Δ i j * |x j|) := hM_mul_bound x r
      _ ≤ ∑ i : Fin d, |B₀ r i.castSucc| * ((∑ j, Δ i j) * ‖x‖) := by
          refine Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left ?_ (abs_nonneg _))
          rw [Finset.sum_mul]
          refine Finset.sum_le_sum (fun j _ => mul_le_mul_of_nonneg_left ?_
            (le_trans (abs_nonneg _) (hE_cast i j)))
          simpa [Real.norm_eq_abs] using norm_le_pi_norm x j
      _ = (∑ i : Fin d, |B₀ r i.castSucc| * (∑ j, Δ i j)) * ‖x‖ := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl (fun i _ => by ring)
      _ ≤ θ * ‖x‖ := mul_le_mul_of_nonneg_right (hθ r) (norm_nonneg x)
  obtain ⟨S, hS_eq, hS_norm⟩ := neumann_id_add_inv M hθ_nn hθ_lt hM_norm
  -- Construct exact inverse matrix `B` of `A = A₀ * (1 + M)`
  let eBasis : Fin (d + 1) → Vec (d + 1) := fun k i => if i = k then 1 else 0
  let B : Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ := fun r k => S.symm (B₀.mulVec (eBasis k)) r
  have hA_fac : A = A₀ * (1 + M) := by
    rw [Matrix.mul_add, Matrix.mul_one]
    have h1 : A₀ * M = E := by
      simp only [M, ← Matrix.mul_assoc, hWB₀, Matrix.one_mul]
    rw [h1]; simp [E]
  have hB_mulVec : ∀ y : Vec (d + 1), B.mulVec y = S.symm (B₀.mulVec y) := by
    intro y
    have hy : y = ∑ k : Fin (d + 1), y k • eBasis k := by
      ext i; simp [eBasis]
    have hleft : B.mulVec y = ∑ k, y k • S.symm (B₀.mulVec (eBasis k)) := by
      ext r
      simp only [Matrix.mulVec, dotProduct, B, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
      refine Finset.sum_congr rfl (fun k _ => by ring)
    rw [hleft]
    conv_rhs => rw [hy]
    have hlin_B0 : B₀.mulVec (∑ k : Fin (d + 1), y k • eBasis k) =
        ∑ k : Fin (d + 1), y k • B₀.mulVec (eBasis k) := by
      change matToCLM B₀ (∑ k : Fin (d + 1), y k • eBasis k) = _
      rw [map_sum]
      refine Finset.sum_congr rfl (fun k _ => by rw [map_smul]; rfl)
    rw [hlin_B0, map_sum]
    refine Finset.sum_congr rfl (fun k _ => by rw [map_smul])
  have hS_apply : ∀ v : Vec (d + 1), S v = (1 + M).mulVec v := fun v => by
    have := congrArg (fun f : Vec (d + 1) →L[ℝ] Vec (d + 1) => f v) hS_eq
    simpa [matToCLM_apply] using this
  have hAB : A * B = 1 := by
    ext i k
    have h1 : (A * B).mulVec (eBasis k) i = (1 : Matrix _ _ ℝ).mulVec (eBasis k) i := by
      have hmv : (A * B).mulVec (eBasis k) = (1 : Matrix _ _ ℝ).mulVec (eBasis k) := by
        calc (A * B).mulVec (eBasis k)
            = A.mulVec (B.mulVec (eBasis k)) := (Matrix.mulVec_mulVec _ _ _).symm
          _ = A.mulVec (S.symm (B₀.mulVec (eBasis k))) := by rw [hB_mulVec]
          _ = (A₀ * (1 + M)).mulVec (S.symm (B₀.mulVec (eBasis k))) := by rw [hA_fac]
          _ = A₀.mulVec ((1 + M).mulVec (S.symm (B₀.mulVec (eBasis k)))) :=
              (Matrix.mulVec_mulVec _ _ _).symm
          _ = A₀.mulVec (B₀.mulVec (eBasis k)) := by
              rw [← hS_apply, S.apply_symm_apply]
          _ = (A₀ * B₀).mulVec (eBasis k) := Matrix.mulVec_mulVec _ _ _
          _ = (1 : Matrix _ _ ℝ).mulVec (eBasis k) := by rw [hWB₀]
      exact congrFun hmv i
    simpa [Matrix.mulVec, dotProduct, eBasis] using h1
  have hB₀_op : ‖matToCLM B₀‖ ≤ C₀ := opNorm_matToCLM_le B₀ (le_of_lt hC₀) hB₀_norm
  have hB_op : ‖matToCLM B‖ ≤ C₀ / (1 - θ) := by
    refine ContinuousLinearMap.opNorm_le_bound _ (by positivity) (fun y => ?_)
    change ‖B.mulVec y‖ ≤ _
    rw [hB_mulVec]
    calc ‖S.symm (B₀.mulVec y)‖
        ≤ ‖(S.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ * ‖B₀.mulVec y‖ :=
          ContinuousLinearMap.le_opNorm _ _
      _ ≤ (1 - θ)⁻¹ * (C₀ * ‖y‖) :=
          mul_le_mul hS_norm ((ContinuousLinearMap.le_opNorm (matToCLM B₀) y).trans
            (mul_le_mul_of_nonneg_right hB₀_op (norm_nonneg y))) (norm_nonneg _) (by positivity)
      _ = (C₀ / (1 - θ)) * ‖y‖ := by rw [div_eq_mul_inv]; ring
  have hB_row : ∀ r, ∑ k, |B r k| ≤ C₀ / (1 - θ) := fun r =>
    (rowSum_le_opNorm_matToCLM B r).trans hB_op
  -- Tight barycentric column bound via `b - b₀ = -S.symm (M * b₀)`
  set b₀ : Vec (d + 1) := B₀.mulVec (eBasis (Fin.last d))
  have hb₀_eq : ∀ j, b₀ j = B₀ j (Fin.last d) := fun j => by
    simp [b₀, Matrix.mulVec, dotProduct, eBasis]
  have hMb₀_norm : ‖M.mulVec b₀‖ ≤ δ_b := by
    rw [norm_vec_le_iff hδb_nn]
    intro r
    calc |(M.mulVec b₀) r|
        ≤ ∑ i : Fin d, |B₀ r i.castSucc| * (∑ j, Δ i j * |b₀ j|) := hM_mul_bound b₀ r
      _ = ∑ i : Fin d, |B₀ r i.castSucc| * (∑ j, Δ i j * |B₀ j (Fin.last d)|) := by
          simp only [hb₀_eq]
      _ ≤ δ_b := hδb r
  have hb_diff : S.symm b₀ - b₀ = -(S.symm (M.mulVec b₀)) := by
    apply S.injective
    rw [map_sub, map_neg, S.apply_symm_apply, S.apply_symm_apply, hS_apply]
    rw [Matrix.add_mulVec, Matrix.one_mulVec]; abel
  have hb_diff_norm : ‖S.symm b₀ - b₀‖ ≤ δ_b / (1 - θ) := by
    rw [hb_diff, norm_neg]
    calc ‖S.symm (M.mulVec b₀)‖
        ≤ ‖(S.symm : Vec (d + 1) →L[ℝ] Vec (d + 1))‖ * ‖M.mulVec b₀‖ :=
          ContinuousLinearMap.le_opNorm _ _
      _ ≤ (1 - θ)⁻¹ * δ_b := mul_le_mul hS_norm hMb₀_norm (norm_nonneg _) (by positivity)
      _ = δ_b / (1 - θ) := by rw [div_eq_mul_inv, mul_comm]
  have hB_bary : ∀ r, lam_eff ≤ B r (Fin.last d) := by
    intro r
    have hdiff_r : |B r (Fin.last d) - B₀ r (Fin.last d)| ≤ δ_b / (1 - θ) := by
      have h1 : |S.symm b₀ r - b₀ r| ≤ ‖S.symm b₀ - b₀‖ := by
        simpa [Real.norm_eq_abs] using norm_le_pi_norm (S.symm b₀ - b₀) r
      simpa [B, b₀, hb₀_eq] using h1.trans hb_diff_norm
    linarith [(abs_le.1 hdiff_r).1, hlam r]
  have hres := formClosure_and_Q1_of_augInv w B hAB (by positivity) hlam_pos hB_row hB_bary
  have hq : lam_eff / (C₀ / (1 - θ)) = lam_eff * (1 - θ) / C₀ := by
    field_simp [ne_of_gt hC₀, ne_of_gt h1m_pos]
  rwa [hq] at hres

/-! ### 4. Meso-Rough Coulomb Force-Closure Theorems (2D & 3D, Normal Tilt Absorbed!) -/

/-- Auxiliary 2D wrench difference with fixed force ray `f`: zero force error, torque error `≤ δ_p ‖f‖₂`. -/
lemma wrench2D_pos_diff_le {p p₀ f : Pt2} {δ_p M_f : ℝ}
    (hδp : 0 ≤ δ_p) (hMf : 0 ≤ M_f)
    (hp : (p.1 - p₀.1) ^ 2 + (p.2 - p₀.2) ^ 2 ≤ δ_p ^ 2)
    (hf : f.1 ^ 2 + f.2 ^ 2 ≤ M_f ^ 2) :
    |wrench2D p f 0 - wrench2D p₀ f 0| = 0 ∧
    |wrench2D p f 1 - wrench2D p₀ f 1| = 0 ∧
    |wrench2D p f 2 - wrench2D p₀ f 2| ≤ δ_p * M_f := by
  refine ⟨by simp [wrench2D], by simp [wrench2D], ?_⟩
  change |(p.1 * f.2 - p.2 * f.1) - (p₀.1 * f.2 - p₀.2 * f.1)| ≤ δ_p * M_f
  have hcs : ((p.1 - p₀.1) * f.2 - (p.2 - p₀.2) * f.1) ^ 2 ≤
      ((p.1 - p₀.1) ^ 2 + (p.2 - p₀.2) ^ 2) * (f.1 ^ 2 + f.2 ^ 2) := by
    nlinarith [sq_nonneg ((p.1 - p₀.1) * f.1 + (p.2 - p₀.2) * f.2)]
  have hsq : ((p.1 * f.2 - p.2 * f.1) - (p₀.1 * f.2 - p₀.2 * f.1)) ^ 2 ≤ (δ_p * M_f) ^ 2 := by
    have heq : (p.1 * f.2 - p.2 * f.1) - (p₀.1 * f.2 - p₀.2 * f.1) =
        (p.1 - p₀.1) * f.2 - (p.2 - p₀.2) * f.1 := by ring
    rw [heq]
    calc ((p.1 - p₀.1) * f.2 - (p.2 - p₀.2) * f.1) ^ 2
        ≤ ((p.1 - p₀.1) ^ 2 + (p.2 - p₀.2) ^ 2) * (f.1 ^ 2 + f.2 ^ 2) := hcs
      _ ≤ δ_p ^ 2 * M_f ^ 2 := mul_le_mul hp hf (by positivity) (by positivity)
      _ = (δ_p * M_f) ^ 2 := by ring
  nlinarith [sq_abs ((p.1 * f.2 - p.2 * f.1) - (p₀.1 * f.2 - p₀.2 * f.1)),
    abs_nonneg ((p.1 * f.2 - p.2 * f.1) - (p₀.1 * f.2 - p₀.2 * f.1)), mul_nonneg hδp hMf]

/-- Auxiliary 3D wrench difference with fixed force ray `f`: zero force error, each torque error `≤ δ_p ‖f‖₂`. -/
lemma wrench3D_pos_diff_le {p p₀ f : Pt3} {δ_p M_f : ℝ}
    (hδp : 0 ≤ δ_p) (hMf : 0 ≤ M_f)
    (hp : ∑ c : Fin 3, (p c - p₀ c) ^ 2 ≤ δ_p ^ 2)
    (hf : ∑ c : Fin 3, (f c) ^ 2 ≤ M_f ^ 2) (i : Fin 6) :
    |wrench3D p f i - wrench3D p₀ f i| ≤ if i.val < 3 then 0 else δ_p * M_f := by
  have hpair : ∀ (a b : Fin 3), a ≠ b →
      |(p a - p₀ a) * f b - (p b - p₀ b) * f a| ≤ δ_p * M_f := by
    intro a b hab
    have hcs : ((p a - p₀ a) * f b - (p b - p₀ b) * f a) ^ 2 ≤
        ((p a - p₀ a) ^ 2 + (p b - p₀ b) ^ 2) * (f a ^ 2 + f b ^ 2) := by
      nlinarith [sq_nonneg ((p a - p₀ a) * f a + (p b - p₀ b) * f b)]
    have hp2 : (p a - p₀ a) ^ 2 + (p b - p₀ b) ^ 2 ≤ δ_p ^ 2 := by
      fin_cases a <;> fin_cases b <;> simp_all [Fin.sum_univ_three] <;> nlinarith [sq_nonneg (p 0 - p₀ 0),
        sq_nonneg (p 1 - p₀ 1), sq_nonneg (p 2 - p₀ 2)]
    have hf2 : f a ^ 2 + f b ^ 2 ≤ M_f ^ 2 := by
      fin_cases a <;> fin_cases b <;> simp_all [Fin.sum_univ_three] <;> nlinarith [sq_nonneg (f 0),
        sq_nonneg (f 1), sq_nonneg (f 2)]
    have hsq : ((p a - p₀ a) * f b - (p b - p₀ b) * f a) ^ 2 ≤ (δ_p * M_f) ^ 2 := by
      calc ((p a - p₀ a) * f b - (p b - p₀ b) * f a) ^ 2
          ≤ ((p a - p₀ a) ^ 2 + (p b - p₀ b) ^ 2) * (f a ^ 2 + f b ^ 2) := hcs
        _ ≤ δ_p ^ 2 * M_f ^ 2 := mul_le_mul hp2 hf2 (by positivity) (by positivity)
        _ = (δ_p * M_f) ^ 2 := by ring
    nlinarith [sq_abs ((p a - p₀ a) * f b - (p b - p₀ b) * f a),
      abs_nonneg ((p a - p₀ a) * f b - (p b - p₀ b) * f a), mul_nonneg hδp hMf]
  fin_cases i
  · simp [wrench3D]
  · simp [wrench3D]
  · simp [wrench3D]
  · change |(p 1 * f 2 - p 2 * f 1) - (p₀ 1 * f 2 - p₀ 2 * f 1)| ≤ δ_p * M_f
    rw [show (p 1 * f 2 - p 2 * f 1) - (p₀ 1 * f 2 - p₀ 2 * f 1) =
        (p 1 - p₀ 1) * f 2 - (p 2 - p₀ 2) * f 1 by ring]
    exact hpair 1 2 (by decide)
  · change |(p 2 * f 0 - p 0 * f 2) - (p₀ 2 * f 0 - p₀ 0 * f 2)| ≤ δ_p * M_f
    rw [show (p 2 * f 0 - p 0 * f 2) - (p₀ 2 * f 0 - p₀ 0 * f 2) =
        (p 2 - p₀ 2) * f 0 - (p 0 - p₀ 0) * f 2 by ring]
    exact hpair 2 0 (by decide)
  · change |(p 0 * f 1 - p 1 * f 0) - (p₀ 0 * f 1 - p₀ 1 * f 0)| ≤ δ_p * M_f
    rw [show (p 0 * f 1 - p 1 * f 0) - (p₀ 0 * f 1 - p₀ 1 * f 0) =
        (p 0 - p₀ 0) * f 1 - (p 1 - p₀ 1) * f 0 by ring]
    exact hpair 0 1 (by decide)

/-- **Theorem 6.4a (2D Meso-Rough Coulomb Force-Closure via Cone-Shrinking + Flat Filter)**:
Normal tilt from roughness `η` (`c_α = 1 - 2η/R_tip`) is absorbed **entirely** into the friction
margin `μ_min → μ_eff`; the componentwise Neumann check involves **only** torque drift
`δ_τ = (1 + μ_eff) * δ_p` (zero force-row perturbation, zero `δ_n` term!). -/
theorem meso_rough_coulomb_icr_2D {m : ℕ}
    (p₀ n₀ : Fin m → Pt2) (idx : Fin 4 → Fin m) (s : Fin 4 → ℝ)
    (hs : ∀ j, |s j| ≤ 1)
    (hn₀ : ∀ k, (n₀ k).1 ^ 2 + (n₀ k).2 ^ 2 = 1)
    (B₀ : Matrix (Fin 4) (Fin 4) ℝ)
    {C₀ θ δ_b lam_eff μ_min μ_eff R_tip η s_α δ_p : ℝ}
    (hWB₀ : augWrenchMat (fun j => wrench2D (p₀ (idx j)) (coneRay2D (n₀ (idx j)) (s j) μ_eff)) * B₀ = 1)
    (hC₀ : 0 < C₀) (hθ_nn : 0 ≤ θ) (hθ_lt : θ < 1) (hδb_nn : 0 ≤ δ_b) (hlam_pos : 0 < lam_eff)
    (hμ_min : 0 ≤ μ_min) (hμ_eff : 0 ≤ μ_eff)
    (hRtip : 0 < R_tip) (hη : 0 ≤ η) (h2η : 2 * η < R_tip) (hs_nn : 0 ≤ s_α) (hδp : 0 ≤ δ_p)
    (hs_ge : 1 - (1 - 2 * η / R_tip) ^ 2 ≤ s_α ^ 2)
    (hs_cone : s_α ≤ μ_min * (1 - 2 * η / R_tip))
    (hshrink : μ_eff * ((1 - 2 * η / R_tip) + μ_min * s_α) ≤ μ_min * (1 - 2 * η / R_tip) - s_α)
    (hB₀_norm : ∀ r, ∑ k, |B₀ r k| ≤ C₀)
    (hθ : ∀ r, |B₀ r (2 : Fin 3).castSucc| * (4 * ((1 + μ_eff) * δ_p)) ≤ θ)
    (hδb : ∀ r, |B₀ r (2 : Fin 3).castSucc| *
      ((1 + μ_eff) * δ_p * ∑ j : Fin 4, |B₀ j (Fin.last 3)|) ≤ δ_b)
    (hlam : ∀ r, lam_eff ≤ B₀ r (Fin.last 3) - δ_b / (1 - θ))
    (p c : Fin m → Pt2) {μ : ℝ} (hμ : μ_min ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => pt2ToFin2 (c k) i - pt2ToFin2 (p k) i) = R_tip)
    (hinner : ∀ k, R_tip - η ≤
      ∑ i : Fin 2, (pt2ToFin2 (c k) i - pt2ToFin2 (p₀ k) i) * (-pt2ToFin2 (n₀ k) i))
    (houter : ∀ k,
      ∑ i : Fin 2, (pt2ToFin2 (p k) i - pt2ToFin2 (p₀ k) i) * (-pt2ToFin2 (n₀ k) i) ≤ η)
    (hdp : ∀ k, ((p k).1 - (p₀ k).1) ^ 2 + ((p k).2 - (p₀ k).2) ^ 2 ≤ δ_p ^ 2) :
    let n_eff : Fin m → Pt2 := fun k => (R_tip⁻¹ * ((p k).1 - (c k).1), R_tip⁻¹ * ((p k).2 - (c k).2))
    HasQualityQ1 (fun j => wrench2D (p (idx j)) (coneRay2D (n₀ (idx j)) (s j) μ_eff))
        (lam_eff * (1 - θ) / C₀) ∧
      HasForceClosure2D p n_eff μ := by
  intro n_eff
  set c_α := 1 - 2 * η / R_tip
  have hc_pos : 0 < c_α := by
    have : 2 * η / R_tip < 1 := (div_lt_one hRtip).2 h2η
    linarith
  set w₀ : Fin 4 → Vec 3 := fun j => wrench2D (p₀ (idx j)) (coneRay2D (n₀ (idx j)) (s j) μ_eff)
  set w : Fin 4 → Vec 3 := fun j => wrench2D (p (idx j)) (coneRay2D (n₀ (idx j)) (s j) μ_eff)
  set Δ : Fin 3 → Fin 4 → ℝ := fun i _ => if i = 2 then (1 + μ_eff) * δ_p else 0
  have hθ' : ∀ r, ∑ i : Fin 3, |B₀ r i.castSucc| * (∑ j : Fin 4, Δ i j) ≤ θ := by
    intro r
    have heq : ∑ i : Fin 3, |B₀ r i.castSucc| * (∑ j : Fin 4, Δ i j) =
        |B₀ r (2 : Fin 3).castSucc| * (4 * ((1 + μ_eff) * δ_p)) := by
      simp [Δ]
    rw [heq]; exact hθ r
  have hδb' : ∀ r, ∑ i : Fin 3, |B₀ r i.castSucc| *
      (∑ j : Fin 4, Δ i j * |B₀ j (Fin.last 3)|) ≤ δ_b := by
    intro r
    have heq : ∑ i : Fin 3, |B₀ r i.castSucc| * (∑ j : Fin 4, Δ i j * |B₀ j (Fin.last 3)|) =
        |B₀ r (2 : Fin 3).castSucc| * ((1 + μ_eff) * δ_p * ∑ j : Fin 4, |B₀ j (Fin.last 3)|) := by
      simp [Δ, ← Finset.mul_sum]
    rw [heq]; exact hδb r
  have hray_norm : ∀ j, (coneRay2D (n₀ (idx j)) (s j) μ_eff).1 ^ 2 +
      (coneRay2D (n₀ (idx j)) (s j) μ_eff).2 ^ 2 ≤ (1 + μ_eff) ^ 2 := by
    intro j
    have hs2 : (s j) ^ 2 ≤ 1 := by
      have : |s j| ^ 2 ≤ 1 ^ 2 := by nlinarith [hs j, abs_nonneg (s j)]
      simpa [sq_abs] using this
    unfold coneRay2D
    have hcalc : ((n₀ (idx j)).1 - s j * μ_eff * (n₀ (idx j)).2) ^ 2 +
        ((n₀ (idx j)).2 + s j * μ_eff * (n₀ (idx j)).1) ^ 2 =
        (1 + (s j) ^ 2 * μ_eff ^ 2) * ((n₀ (idx j)).1 ^ 2 + (n₀ (idx j)).2 ^ 2) := by ring
    rw [hcalc, hn₀ (idx j), mul_one]
    nlinarith [mul_le_mul_of_nonneg_right hs2 (sq_nonneg μ_eff), hμ_eff]
  have hw_le : ∀ j i, |w j i - w₀ j i| ≤ Δ i j := by
    intro j i
    have hd := wrench2D_pos_diff_le hδp (by positivity) (hdp (idx j)) (hray_norm j)
    fin_cases i
    · simp [Δ, w, w₀, hd.1]
    · simp [Δ, w, w₀, hd.2.1]
    · simpa [Δ, w, w₀, mul_comm] using hd.2.2
  have hstab := componentwise_formClosure_stability w₀ B₀ Δ hWB₀ hC₀ hθ_nn hθ_lt hδb_nn hlam_pos
    hB₀_norm hθ' hδb' hlam w hw_le
  refine ⟨hstab.1, fun w_ext => ?_⟩
  obtain ⟨α, hα_nn, hα_eq⟩ := hstab.2.2 w_ext
  have hfilt : ∀ k, (n_eff k).1 ^ 2 + (n_eff k).2 ^ 2 = 1 ∧
      c_α ≤ (n_eff k).1 * (n₀ k).1 + (n_eff k).2 * (n₀ k).2 := by
    intro k
    have hf := flat_tip_normal_filter (pt2ToFin2 (p₀ k)) (pt2ToFin2 (n₀ k))
      (pt2ToFin2 (p k)) (pt2ToFin2 (c k)) hRtip hη
      (by simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using hn₀ k)
      (hcp k) (hinner k) (houter k)
    exact ⟨by simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, n_eff] using hf.1,
           by simpa [eucDot, Fin.sum_univ_two, pt2ToFin2, n_eff, c_α] using hf.2.1⟩
  have hshrink_μ : μ_eff * (c_α + μ * s_α) ≤ μ * c_α - s_α := by
    nlinarith [mul_nonneg (sub_nonneg.2 hμ) (le_of_lt hc_pos), hshrink,
      show μ_eff ≤ 1 ∨ 1 ≤ μ_eff from le_total _ _,
      show μ_eff * s_α ≤ c_α by
        have h1 : (c_α + μ_min * s_α) * (c_α - μ_eff * s_α) ≥ c_α ^ 2 + s_α ^ 2 := by
          nlinarith [mul_le_mul_of_nonneg_right hshrink hs_nn]
        nlinarith [show 0 < c_α + μ_min * s_α by positivity]]
  have hs_cone_μ : s_α ≤ μ * c_α := hs_cone.trans (mul_le_mul_of_nonneg_right hμ (le_of_lt hc_pos))
  let f : Fin m → Pt2 := fun k =>
    (∑ j : Fin 4, if idx j = k then α j * (coneRay2D (n₀ k) (s j) μ_eff).1 else 0,
     ∑ j : Fin 4, if idx j = k then α j * (coneRay2D (n₀ k) (s j) μ_eff).2 else 0)
  refine ⟨f, ?_, ?_⟩
  · intro k
    refine cone_shrinking_2D (hn₀ k) (hfilt k).1 hc_pos hs_nn hs_ge (hfilt k).2
      (hμ_min.trans hμ) hμ_eff hs_cone_μ hshrink_μ ?_
    have hsum_cone : ∀ S : Finset (Fin 4),
        InFrictionCone2D (n₀ k) μ_eff
          (∑ j ∈ S, if idx j = k then α j * (coneRay2D (n₀ k) (s j) μ_eff).1 else 0,
           ∑ j ∈ S, if idx j = k then α j * (coneRay2D (n₀ k) (s j) μ_eff).2 else 0) := by
      intro S
      induction S using Finset.induction_on with
      | empty => simpa using inFrictionCone2D_zero (n₀ k) μ_eff
      | @insert a S ha ih =>
        rw [Finset.sum_insert ha, Finset.sum_insert ha]
        by_cases hidx : idx a = k
        · simp only [hidx, ↓reduceIte]
          exact inFrictionCone2D_add
            (inFrictionCone2D_smul (hα_nn a) (coneRay2D_mem_cone (hn₀ k) hμ_eff le_rfl (hs a))) ih
        · simp only [hidx, ↓reduceIte, zero_add]; exact ih
    exact hsum_cone Finset.univ
  · intro i
    have hlin : ∀ k, wrench2D (p k) (f k) i =
        ∑ j : Fin 4, if idx j = k then α j * w j i else 0 := by
      intro k; fin_cases i
      · change (f k).1 = _
        dsimp only [f]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases h : idx j = k
        · simp only [h, ↓reduceIte, w, wrench2D]; rfl
        · simp [h]
      · change (f k).2 = _
        dsimp only [f]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases h : idx j = k
        · simp only [h, ↓reduceIte, w, wrench2D]; rfl
        · simp [h]
      · change (p k).1 * (f k).2 - (p k).2 * (f k).1 = _
        dsimp only [f]
        simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases h : idx j = k
        · simp only [h, ↓reduceIte]
          have hw2 : w j ⟨2, by decide⟩ =
              (p k).1 * (coneRay2D (n₀ k) (s j) μ_eff).2 -
              (p k).2 * (coneRay2D (n₀ k) (s j) μ_eff).1 := by
            simp only [w, h]; rfl
          change (p k).1 * (α j * (coneRay2D (n₀ k) (s j) μ_eff).2) -
            (p k).2 * (α j * (coneRay2D (n₀ k) (s j) μ_eff).1) = α j * w j ⟨2, by decide⟩
          rw [hw2]; ring
        · simp [h]
    calc ∑ k : Fin m, wrench2D (p k) (f k) i
        = ∑ k : Fin m, ∑ j : Fin 4, if idx j = k then α j * w j i else 0 :=
          Finset.sum_congr rfl (fun k _ => hlin k)
      _ = ∑ j : Fin 4, ∑ k : Fin m, if idx j = k then α j * w j i else 0 := Finset.sum_comm
      _ = ∑ j : Fin 4, α j * w j i := Finset.sum_congr rfl (fun j _ => by simp)
      _ = w_ext i := hα_eq i

/-- **Theorem 6.4b (3D Meso-Rough Coulomb Force-Closure via Cone-Shrinking + Flat Filter)**:
Supports **`m = 4` spatial fingers** with exact circular 3D Coulomb cones! Absorbs up to tens of
degrees of roughness normal tilt into `μ_min → μ_eff`, raising certifiable 3D roughness `η` by
`5–8` orders of magnitude over `certified_rough_coulomb_icr_3D`. -/
theorem meso_rough_coulomb_icr_3D {m : ℕ}
    (p₀ n₀ : Fin m → Pt3) (idx : Fin 7 → Fin m) (t : Fin 7 → Pt3)
    (ht : ∀ j, ∑ k : Fin 3, (t j k) ^ 2 ≤ 1)
    (hn₀ : ∀ k, ∑ c : Fin 3, (n₀ k c) ^ 2 = 1)
    (B₀ : Matrix (Fin 7) (Fin 7) ℝ)
    {C₀ θ δ_b lam_eff μ_min μ_eff R_tip η s_α δ_p : ℝ}
    (hWB₀ : augWrenchMat (fun j => wrench3D (p₀ (idx j)) (coneRay3D (n₀ (idx j)) (t j) μ_eff)) * B₀ = 1)
    (hC₀ : 0 < C₀) (hθ_nn : 0 ≤ θ) (hθ_lt : θ < 1) (hδb_nn : 0 ≤ δ_b) (hlam_pos : 0 < lam_eff)
    (hμ_min : 0 ≤ μ_min) (hμ_eff : 0 ≤ μ_eff)
    (hRtip : 0 < R_tip) (hη : 0 ≤ η) (h2η : 2 * η < R_tip) (hs_nn : 0 ≤ s_α) (hδp : 0 ≤ δ_p)
    (hs_ge : 1 - (1 - 2 * η / R_tip) ^ 2 ≤ s_α ^ 2)
    (hs_cone : s_α ≤ μ_min * (1 - 2 * η / R_tip))
    (hshrink : μ_eff * ((1 - 2 * η / R_tip) + μ_min * s_α) ≤ μ_min * (1 - 2 * η / R_tip) - s_α)
    (hB₀_norm : ∀ r, ∑ k, |B₀ r k| ≤ C₀)
    (hθ : ∀ r, (|B₀ r (3 : Fin 6).castSucc| + |B₀ r (4 : Fin 6).castSucc| +
      |B₀ r (5 : Fin 6).castSucc|) * (7 * ((1 + μ_eff) * δ_p)) ≤ θ)
    (hδb : ∀ r, (|B₀ r (3 : Fin 6).castSucc| + |B₀ r (4 : Fin 6).castSucc| +
      |B₀ r (5 : Fin 6).castSucc|) *
      ((1 + μ_eff) * δ_p * ∑ j : Fin 7, |B₀ j (Fin.last 6)|) ≤ δ_b)
    (hlam : ∀ r, lam_eff ≤ B₀ r (Fin.last 6) - δ_b / (1 - θ))
    (p c : Fin m → Pt3) {μ : ℝ} (hμ : μ_min ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => c k i - p k i) = R_tip)
    (hinner : ∀ k, R_tip - η ≤ ∑ i : Fin 3, (c k i - p₀ k i) * (-n₀ k i))
    (houter : ∀ k, ∑ i : Fin 3, (p k i - p₀ k i) * (-n₀ k i) ≤ η)
    (hdp : ∀ k, ∑ i : Fin 3, (p k i - p₀ k i) ^ 2 ≤ δ_p ^ 2) :
    let n_eff : Fin m → Pt3 := fun k i => R_tip⁻¹ * (p k i - c k i)
    HasQualityQ1 (fun j => wrench3D (p (idx j)) (coneRay3D (n₀ (idx j)) (t j) μ_eff))
        (lam_eff * (1 - θ) / C₀) ∧
      HasForceClosure3D p n_eff μ := by
  intro n_eff
  set c_α := 1 - 2 * η / R_tip
  have hc_pos : 0 < c_α := by
    have : 2 * η / R_tip < 1 := (div_lt_one hRtip).2 h2η
    linarith
  set w₀ : Fin 7 → Vec 6 := fun j => wrench3D (p₀ (idx j)) (coneRay3D (n₀ (idx j)) (t j) μ_eff)
  set w : Fin 7 → Vec 6 := fun j => wrench3D (p (idx j)) (coneRay3D (n₀ (idx j)) (t j) μ_eff)
  set Δ : Fin 6 → Fin 7 → ℝ := fun i _ => if i.val < 3 then 0 else (1 + μ_eff) * δ_p
  have hθ' : ∀ r, ∑ i : Fin 6, |B₀ r i.castSucc| * (∑ j : Fin 7, Δ i j) ≤ θ := by
    intro r
    have heq : ∑ i : Fin 6, |B₀ r i.castSucc| * (∑ j : Fin 7, Δ i j) =
        (|B₀ r (3 : Fin 6).castSucc| + |B₀ r (4 : Fin 6).castSucc| +
         |B₀ r (5 : Fin 6).castSucc|) * (7 * ((1 + μ_eff) * δ_p)) := by
      simp [Δ, Fin.sum_univ_six]; ring
    rw [heq]; exact hθ r
  have hδb' : ∀ r, ∑ i : Fin 6, |B₀ r i.castSucc| *
      (∑ j : Fin 7, Δ i j * |B₀ j (Fin.last 6)|) ≤ δ_b := by
    intro r
    have heq : ∑ i : Fin 6, |B₀ r i.castSucc| * (∑ j : Fin 7, Δ i j * |B₀ j (Fin.last 6)|) =
        (|B₀ r (3 : Fin 6).castSucc| + |B₀ r (4 : Fin 6).castSucc| +
         |B₀ r (5 : Fin 6).castSucc|) *
        ((1 + μ_eff) * δ_p * ∑ j : Fin 7, |B₀ j (Fin.last 6)|) := by
      simp [Δ, Fin.sum_univ_six, ← Finset.mul_sum]; ring
    rw [heq]; exact hδb r
  have hray_norm : ∀ j, ∑ q : Fin 3, (coneRay3D (n₀ (idx j)) (t j) μ_eff q) ^ 2 ≤
      (1 + μ_eff) ^ 2 := by
    intro j
    have hmem := coneRay3D_mem_cone (hn₀ (idx j)) (ht j) hμ_eff le_rfl
    have hpy := norm3_tang_sq (hn₀ (idx j)) (f := coneRay3D (n₀ (idx j)) (t j) μ_eff)
    have hdot1 : ∑ q : Fin 3, coneRay3D (n₀ (idx j)) (t j) μ_eff q * n₀ (idx j) q = 1 := by
      simp only [coneRay3D, Fin.sum_univ_three]
      have hn := hn₀ (idx j); simp only [Fin.sum_univ_three] at hn
      set d := t j 0 * n₀ (idx j) 0 + t j 1 * n₀ (idx j) 1 + t j 2 * n₀ (idx j) 2
      linear_combination (1 - μ_eff * d) * hn
    have h2 := hmem.2
    rw [hpy, hdot1] at h2
    nlinarith [hμ_eff]
  have hw_le : ∀ j i, |w j i - w₀ j i| ≤ Δ i j := by
    intro j i
    have hd := wrench3D_pos_diff_le hδp (by positivity) (hdp (idx j)) (hray_norm j) i
    simpa [Δ, w, w₀, mul_comm] using hd
  have hstab := componentwise_formClosure_stability w₀ B₀ Δ hWB₀ hC₀ hθ_nn hθ_lt hδb_nn hlam_pos
    hB₀_norm hθ' hδb' hlam w hw_le
  refine ⟨hstab.1, fun w_ext => ?_⟩
  obtain ⟨α, hα_nn, hα_eq⟩ := hstab.2.2 w_ext
  have hfilt : ∀ k, ∑ q : Fin 3, (n_eff k q) ^ 2 = 1 ∧
      c_α ≤ ∑ q : Fin 3, n_eff k q * n₀ k q := by
    intro k
    have hf := flat_tip_normal_filter (p₀ k) (n₀ k) (p k) (c k) hRtip hη
      (hn₀ k) (hcp k) (hinner k) (houter k)
    exact ⟨hf.1, hf.2.1⟩
  have hshrink_μ : μ_eff * (c_α + μ * s_α) ≤ μ * c_α - s_α := by
    have hms : μ_eff * s_α ≤ c_α := by
      have h1 : (c_α + μ_min * s_α) * (c_α - μ_eff * s_α) ≥ c_α ^ 2 + s_α ^ 2 := by
        nlinarith [mul_le_mul_of_nonneg_right hshrink hs_nn]
      nlinarith [show 0 < c_α + μ_min * s_α by positivity]
    nlinarith [mul_nonneg (sub_nonneg.2 hμ) (sub_nonneg.2 hms), hshrink]
  have hs_cone_μ : s_α ≤ μ * c_α := hs_cone.trans (mul_le_mul_of_nonneg_right hμ (le_of_lt hc_pos))
  let f : Fin m → Pt3 := fun k q =>
    ∑ j : Fin 7, if idx j = k then α j * coneRay3D (n₀ k) (t j) μ_eff q else 0
  refine ⟨f, ?_, ?_⟩
  · intro k
    refine cone_shrinking_3D (hn₀ k) (hfilt k).1 hc_pos hs_nn hs_ge (hfilt k).2
      (hμ_min.trans hμ) hμ_eff hs_cone_μ hshrink_μ ?_
    have hsum_cone : ∀ S : Finset (Fin 7),
        InFrictionCone3D (n₀ k) μ_eff
          (fun q => ∑ j ∈ S, if idx j = k then α j * coneRay3D (n₀ k) (t j) μ_eff q else 0) := by
      intro S
      induction S using Finset.induction_on with
      | empty =>
        simp only [Finset.sum_empty]
        exact inFrictionCone3D_zero (n₀ k) μ_eff
      | @insert a S ha ih =>
        have hfun : (fun q => ∑ j ∈ insert a S,
            if idx j = k then α j * coneRay3D (n₀ k) (t j) μ_eff q else 0) =
            fun q => (if idx a = k then α a * coneRay3D (n₀ k) (t a) μ_eff q else 0) +
              (∑ j ∈ S, if idx j = k then α j * coneRay3D (n₀ k) (t j) μ_eff q else 0) := by
          ext q; exact Finset.sum_insert ha
        rw [hfun]
        by_cases hidx : idx a = k
        · simp only [hidx, ↓reduceIte]
          exact inFrictionCone3D_add (hn₀ k)
            (inFrictionCone3D_smul (hα_nn a) (coneRay3D_mem_cone (hn₀ k) (ht a) hμ_eff le_rfl)) ih
        · simp only [hidx, ↓reduceIte, zero_add]; exact ih
    exact hsum_cone Finset.univ
  · intro i
    have hlin : ∀ k, wrench3D (p k) (f k) i =
        ∑ j : Fin 7, if idx j = k then α j * w j i else 0 := by
      intro k
      fin_cases i
      · change f k 0 = _
        dsimp only [f]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases h : idx j = k
        · simp only [h, ↓reduceIte, w, wrench3D]; rfl
        · simp [h]
      · change f k 1 = _
        dsimp only [f]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases h : idx j = k
        · simp only [h, ↓reduceIte, w, wrench3D]; rfl
        · simp [h]
      · change f k 2 = _
        dsimp only [f]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases h : idx j = k
        · simp only [h, ↓reduceIte, w, wrench3D]; rfl
        · simp [h]
      · change p k 1 * f k 2 - p k 2 * f k 1 = _
        dsimp only [f]; simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases h : idx j = k
        · simp only [h, ↓reduceIte]
          have hw3 : w j ⟨3, by decide⟩ =
              p k 1 * coneRay3D (n₀ k) (t j) μ_eff 2 - p k 2 * coneRay3D (n₀ k) (t j) μ_eff 1 := by
            simp only [w, h]; rfl
          change p k 1 * (α j * coneRay3D (n₀ k) (t j) μ_eff 2) -
            p k 2 * (α j * coneRay3D (n₀ k) (t j) μ_eff 1) = α j * w j ⟨3, by decide⟩
          rw [hw3]; ring
        · simp [h]
      · change p k 2 * f k 0 - p k 0 * f k 2 = _
        dsimp only [f]; simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases h : idx j = k
        · simp only [h, ↓reduceIte]
          have hw4 : w j ⟨4, by decide⟩ =
              p k 2 * coneRay3D (n₀ k) (t j) μ_eff 0 - p k 0 * coneRay3D (n₀ k) (t j) μ_eff 2 := by
            simp only [w, h]; rfl
          change p k 2 * (α j * coneRay3D (n₀ k) (t j) μ_eff 0) -
            p k 0 * (α j * coneRay3D (n₀ k) (t j) μ_eff 2) = α j * w j ⟨4, by decide⟩
          rw [hw4]; ring
        · simp [h]
      · change p k 0 * f k 1 - p k 1 * f k 0 = _
        dsimp only [f]; simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases h : idx j = k
        · simp only [h, ↓reduceIte]
          have hw5 : w j ⟨5, by decide⟩ =
              p k 0 * coneRay3D (n₀ k) (t j) μ_eff 1 - p k 1 * coneRay3D (n₀ k) (t j) μ_eff 0 := by
            simp only [w, h]; rfl
          change p k 0 * (α j * coneRay3D (n₀ k) (t j) μ_eff 1) -
            p k 1 * (α j * coneRay3D (n₀ k) (t j) μ_eff 0) = α j * w j ⟨5, by decide⟩
          rw [hw5]; ring
        · simp [h]
    calc ∑ k : Fin m, wrench3D (p k) (f k) i
        = ∑ k : Fin m, ∑ j : Fin 7, if idx j = k then α j * w j i else 0 :=
          Finset.sum_congr rfl (fun k _ => hlin k)
      _ = ∑ j : Fin 7, ∑ k : Fin m, if idx j = k then α j * w j i else 0 := Finset.sum_comm
      _ = ∑ j : Fin 7, α j * w j i := Finset.sum_congr rfl (fun j _ => by simp)
      _ = w_ext i := hα_eq i

/-! ### 5. 2-Point Valley Seating / V-Groove Frictionless Interlocking (`μ = 0`) -/

/-- **Theorem 6.5 (2-Point V-Groove Geometric Friction Cone at `μ = 0`)**:
A single frictionless circular fingertip seated in a macro-rough valley contacts two opposing
asperities with unit inward normals `n₁, n₂ : Pt2` separated by dot product `c = ⟨n₁, n₂⟩ ∈ (-1, 1)`
(`s = n₁.1 n₂.2 - n₁.2 n₂.1 ≠ 0`, `c² + s² = 1`). Around the unit bisector
`n_mid = (n₁ + n₂) / √(2(1 + c))`, non-negative **purely normal** forces `α₁ n₁ + α₂ n₂`
(`α₁, α₂ ≥ 0`, zero physical friction `μ = 0`!) exactly fill the 2D Coulomb cone with geometric
friction coefficient `μ_geom = √((1 - c) / (1 + c)) = tan(γ)`. -/
theorem vgroove_effective_cone_2D
    (n₁ n₂ f : Pt2)
    (hn₁ : n₁.1 ^ 2 + n₁.2 ^ 2 = 1) (hn₂ : n₂.1 ^ 2 + n₂.2 ^ 2 = 1)
    (hc_gt : -1 < n₁.1 * n₂.1 + n₁.2 * n₂.2)
    (hc_lt : n₁.1 * n₂.1 + n₁.2 * n₂.2 < 1) :
    let c := n₁.1 * n₂.1 + n₁.2 * n₂.2
    let norm_m := Real.sqrt (2 * (1 + c))
    let n_mid : Pt2 := ((n₁.1 + n₂.1) / norm_m, (n₁.2 + n₂.2) / norm_m)
    let μ_geom := Real.sqrt ((1 - c) / (1 + c))
    n_mid.1 ^ 2 + n_mid.2 ^ 2 = 1 ∧
    (InFrictionCone2D n_mid μ_geom f ↔
      ∃ α₁ α₂ : ℝ, 0 ≤ α₁ ∧ 0 ≤ α₂ ∧
        α₁ * n₁.1 + α₂ * n₂.1 = f.1 ∧ α₁ * n₁.2 + α₂ * n₂.2 = f.2) := by
  intro c norm_m n_mid μ_geom
  set s := n₁.1 * n₂.2 - n₁.2 * n₂.1
  have hcs : c ^ 2 + s ^ 2 = 1 := by
    have h1 : (n₁.1 * n₂.1 + n₁.2 * n₂.2) ^ 2 + (n₁.1 * n₂.2 - n₁.2 * n₂.1) ^ 2 =
        (n₁.1 ^ 2 + n₁.2 ^ 2) * (n₂.1 ^ 2 + n₂.2 ^ 2) := by ring
    rw [hn₁, hn₂, mul_one] at h1; exact h1
  have hs_ne : s ≠ 0 := by
    intro h0; rw [h0] at hcs; nlinarith
  have h1pc : 0 < 1 + c := by linarith
  have h1mc : 0 < 1 - c := by linarith
  have hnm_pos : 0 < norm_m := Real.sqrt_pos.2 (by linarith)
  have hnm_sq : norm_m ^ 2 = 2 * (1 + c) := Real.sq_sqrt (by linarith)
  have hμ_nn : 0 ≤ μ_geom := Real.sqrt_nonneg _
  have hμ_sq : μ_geom ^ 2 = (1 - c) / (1 + c) := Real.sq_sqrt (by positivity)
  have hunit_mid : n_mid.1 ^ 2 + n_mid.2 ^ 2 = 1 := by
    dsimp only [n_mid]
    have hnum : (n₁.1 + n₂.1) ^ 2 + (n₁.2 + n₂.2) ^ 2 = 2 * (1 + c) := by
      have : (n₁.1 + n₂.1) ^ 2 + (n₁.2 + n₂.2) ^ 2 =
          (n₁.1 ^ 2 + n₁.2 ^ 2) + (n₂.1 ^ 2 + n₂.2 ^ 2) + 2 * (n₁.1 * n₂.1 + n₁.2 * n₂.2) := by ring
      rw [this, hn₁, hn₂]; dsimp only [c]; ring
    have hdiv : ((n₁.1 + n₂.1) / norm_m) ^ 2 + ((n₁.2 + n₂.2) / norm_m) ^ 2 =
        ((n₁.1 + n₂.1) ^ 2 + (n₁.2 + n₂.2) ^ 2) / norm_m ^ 2 := by ring
    rw [hdiv, hnum, hnm_sq, div_self (by linarith)]
  refine ⟨hunit_mid, ?_⟩
  have hfn_of : ∀ α₁ α₂ : ℝ, α₁ * n₁.1 + α₂ * n₂.1 = f.1 → α₁ * n₁.2 + α₂ * n₂.2 = f.2 →
      f.1 * n_mid.1 + f.2 * n_mid.2 = (α₁ + α₂) * ((1 + c) / norm_m) := by
    intro α₁ α₂ h1 h2
    rw [← h1, ← h2]
    dsimp only [n_mid, c]
    have hsum : (α₁ * n₁.1 + α₂ * n₂.1) * (n₁.1 + n₂.1) +
        (α₁ * n₁.2 + α₂ * n₂.2) * (n₁.2 + n₂.2) =
        α₁ * (n₁.1 ^ 2 + n₁.2 ^ 2) + α₂ * (n₂.1 ^ 2 + n₂.2 ^ 2) +
        (α₁ + α₂) * (n₁.1 * n₂.1 + n₁.2 * n₂.2) := by ring
    field_simp [ne_of_gt hnm_pos]
    rw [hsum, hn₁, hn₂]; ring
  have hft_of : ∀ α₁ α₂ : ℝ, α₁ * n₁.1 + α₂ * n₂.1 = f.1 → α₁ * n₁.2 + α₂ * n₂.2 = f.2 →
      -f.1 * n_mid.2 + f.2 * n_mid.1 = (α₂ - α₁) * (s / norm_m) := by
    intro α₁ α₂ h1 h2
    rw [← h1, ← h2]
    dsimp only [n_mid, s]
    field_simp [ne_of_gt hnm_pos]; ring
  have hlhs_sq : ∀ α₁ α₂ : ℝ, ((α₂ - α₁) * (s / norm_m)) ^ 2 = (α₂ - α₁) ^ 2 * ((1 - c) / 2) := by
    intro α₁ α₂
    have hs2 : s ^ 2 = (1 - c) * (1 + c) := by linarith
    field_simp [ne_of_gt hnm_pos]
    rw [hs2, hnm_sq]; ring
  have hrhs_sq : ∀ α₁ α₂ : ℝ, (μ_geom * ((α₁ + α₂) * ((1 + c) / norm_m))) ^ 2 =
      (α₁ + α₂) ^ 2 * ((1 - c) / 2) := by
    intro α₁ α₂
    have : (μ_geom * ((α₁ + α₂) * ((1 + c) / norm_m))) ^ 2 =
        μ_geom ^ 2 * (α₁ + α₂) ^ 2 * (1 + c) ^ 2 / norm_m ^ 2 := by ring
    rw [this, hμ_sq, hnm_sq]
    field_simp [ne_of_gt h1pc]
  constructor
  · intro hf
    let α₁ := (f.1 * n₂.2 - f.2 * n₂.1) / s
    let α₂ := (n₁.1 * f.2 - n₁.2 * f.1) / s
    have hsol1 : α₁ * n₁.1 + α₂ * n₂.1 = f.1 := by
      dsimp only [α₁, α₂]; field_simp [hs_ne]; dsimp only [s]; ring
    have hsol2 : α₁ * n₁.2 + α₂ * n₂.2 = f.2 := by
      dsimp only [α₁, α₂]; field_simp [hs_ne]; dsimp only [s]; ring
    have hfn := hfn_of α₁ α₂ hsol1 hsol2
    have hft := hft_of α₁ α₂ hsol1 hsol2
    have hsum_nn : 0 ≤ α₁ + α₂ := by
      have h1 := hf.1; rw [hfn] at h1
      exact nonneg_of_mul_nonneg_left h1 (by positivity)
    have hdiff_sq : (α₂ - α₁) ^ 2 ≤ (α₁ + α₂) ^ 2 := by
      have h2 : |-f.1 * n_mid.2 + f.2 * n_mid.1| ^ 2 ≤
          (μ_geom * (f.1 * n_mid.1 + f.2 * n_mid.2)) ^ 2 :=
        pow_le_pow_left₀ (abs_nonneg _) hf.2 2
      rw [sq_abs, hft, hfn, hlhs_sq, hrhs_sq] at h2
      nlinarith
    have hprod_nn : 0 ≤ α₁ * α₂ := by nlinarith
    exact ⟨α₁, α₂, by nlinarith, by nlinarith, hsol1, hsol2⟩
  · rintro ⟨α₁, α₂, hα₁, hα₂, hsol1, hsol2⟩
    have hfn := hfn_of α₁ α₂ hsol1 hsol2
    have hft := hft_of α₁ α₂ hsol1 hsol2
    have hfn_nn : 0 ≤ f.1 * n_mid.1 + f.2 * n_mid.2 := by
      rw [hfn]; positivity
    refine ⟨hfn_nn, ?_⟩
    have hsq : |-f.1 * n_mid.2 + f.2 * n_mid.1| ^ 2 ≤
        (μ_geom * (f.1 * n_mid.1 + f.2 * n_mid.2)) ^ 2 := by
      rw [sq_abs, hft, hfn, hlhs_sq, hrhs_sq]
      have hprod_nn : 0 ≤ α₁ * α₂ := mul_nonneg hα₁ hα₂
      nlinarith
    have hrhs_nn : 0 ≤ μ_geom * (f.1 * n_mid.1 + f.2 * n_mid.2) := mul_nonneg hμ_nn hfn_nn
    nlinarith [abs_nonneg (-f.1 * n_mid.2 + f.2 * n_mid.1)]

/-! ### 6. Concrete Meso-Rough & V-Groove Benchmarks (BM6a, BM6a-spike, BM6b, BM7) -/

/-- Exact rational `Q₁` lower bound helper for BM4b inverse matrix `bm4b_B0Q`. -/
lemma bm4b_aug_inv_R_meso :
    augWrenchMat (fun j => wrench3D
      (fun c => (bm4b_p0Q (bm4b_idx j) c : ℝ))
      (coneRay3D (fun c => (bm4b_n0Q (bm4b_idx j) c : ℝ))
        (fun c => (bm4b_tQ j c : ℝ)) (1 / 2))) *
      matQToR bm4b_B0Q = 1 := by
  have hq : augWrenchMatQ (fun j => wrench3DQ (bm4b_p0Q (bm4b_idx j))
      (coneRay3DQ (bm4b_n0Q (bm4b_idx j)) (bm4b_tQ j) (1 / 2))) * bm4b_B0Q = 1 := by
    decide +kernel
  have hR := matQToR_mul_eq_one hq
  rw [augWrenchMatQ_cast] at hR
  have hweq : (fun j i => (wrench3DQ (bm4b_p0Q (bm4b_idx j))
        (coneRay3DQ (bm4b_n0Q (bm4b_idx j)) (bm4b_tQ j) (1 / 2)) i : ℝ)) =
      (fun j => wrench3D (fun c => (bm4b_p0Q (bm4b_idx j) c : ℝ))
        (coneRay3D (fun c => (bm4b_n0Q (bm4b_idx j) c : ℝ))
          (fun c => (bm4b_tQ j c : ℝ)) (1 / 2))) := by
    ext j i
    have hc := congrFun (wrench3DQ_cast (bm4b_p0Q (bm4b_idx j))
      (coneRay3DQ (bm4b_n0Q (bm4b_idx j)) (bm4b_tQ j) (1 / 2))) i
    have hray := coneRay3DQ_cast (bm4b_n0Q (bm4b_idx j)) (bm4b_tQ j) (1 / 2)
    rw [hray] at hc
    have hhalf : ((1 / 2 : ℚ) : ℝ) = (1 / 2 : ℝ) := by norm_num
    rwa [hhalf] at hc
  rwa [hweq] at hR

/-- **Benchmark 6a (3D 4-Finger Meso-Rough Coulomb Sphenoid — `η = 1/80 = 0.0125`!)**:
With `μ ≥ 1` (e.g. rubber fingertip) and `R_tip = 1/2`, absorbing the roughness normal tilt
(`α ≤ 18.2°`, `1 - 2η/R_tip = 19/20`, `s_α = 19/60`) into `μ_eff = 1/2` raises certifiable 3D
4-finger roughness from **`10⁻¹⁰` (BM4b-rough) to `1/80 = 0.0125` (`1.25 × 10⁸ ×` improvement!)**
with `δ_p = 1/100` (2000× larger position tolerance!) and exact circular Coulomb cones! -/
theorem benchmark6a_3D_4finger_meso_rough_coulomb
    (p c : Fin 4 → Pt3) {μ : ℝ} (hμ : 1 ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => c k i - p k i) = 1 / 2)
    (hinner : ∀ k, (1 / 2 : ℝ) - 1 / 80 ≤
      ∑ i : Fin 3, (c k i - (bm4b_p0Q k i : ℝ)) * (-(bm4b_n0Q k i : ℝ)))
    (houter : ∀ k,
      ∑ i : Fin 3, (p k i - (bm4b_p0Q k i : ℝ)) * (-(bm4b_n0Q k i : ℝ)) ≤ 1 / 80)
    (hdp : ∀ k, ∑ i : Fin 3, (p k i - (bm4b_p0Q k i : ℝ)) ^ 2 ≤ (1 / 100 : ℝ) ^ 2) :
    let n_eff : Fin 4 → Pt3 := fun k i => (1 / 2 : ℝ)⁻¹ * (p k i - c k i)
    HasQualityQ1
      (fun j => wrench3D (p (bm4b_idx j))
        (coneRay3D (fun q => (bm4b_n0Q (bm4b_idx j) q : ℝ))
          (fun q => (bm4b_tQ j q : ℝ)) (1 / 2)))
      (1 / 200) ∧
    HasForceClosure3D p n_eff μ := by
  have ht : ∀ j : Fin 7, ∑ k : Fin 3, ((bm4b_tQ j k : ℝ)) ^ 2 ≤ 1 := by
    have hq : ∀ j : Fin 7, ∑ k : Fin 3, (bm4b_tQ j k) ^ 2 ≤ 1 := by decide +kernel
    intro j
    simpa [Fin.sum_univ_three] using (Rat.cast_le (K := ℝ)).2 (hq j)
  have hn0 : ∀ k : Fin 4, ∑ q : Fin 3, ((bm4b_n0Q k q : ℝ)) ^ 2 = 1 := by
    intro k; fin_cases k <;> simp [bm4b_n0Q, Fin.sum_univ_three] <;> norm_num
  have hnorm_B : ∀ r, ∑ k, |matQToR bm4b_B0Q r k| ≤ (13 / 4 : ℝ) := by
    have hq : ∀ r : Fin 7, ∑ k : Fin 7, |bm4b_B0Q r k| ≤ 13 / 4 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have htr_q : ∀ r : Fin 7,
      |bm4b_B0Q r (3 : Fin 6).castSucc| + |bm4b_B0Q r (4 : Fin 6).castSucc| +
      |bm4b_B0Q r (5 : Fin 6).castSucc| ≤ 71 / 36 := by decide +kernel
  have htr : ∀ r : Fin 7,
      |matQToR bm4b_B0Q r (3 : Fin 6).castSucc| + |matQToR bm4b_B0Q r (4 : Fin 6).castSucc| +
      |matQToR bm4b_B0Q r (5 : Fin 6).castSucc| ≤ (71 / 36 : ℝ) := fun r => by
    have := (Rat.cast_le (K := ℝ)).2 (htr_q r)
    simpa [matQToR] using this
  have hbary_sum_q : ∑ j : Fin 7, |bm4b_B0Q j (Fin.last 6)| = 1 := by decide +kernel
  have hbary_sum : ∑ j : Fin 7, |matQToR bm4b_B0Q j (Fin.last 6)| = 1 := by
    have := congrArg (fun q : ℚ => (q : ℝ)) hbary_sum_q
    simpa [matQToR] using this
  have hlam_q : ∀ r : Fin 7, (5 / 72 : ℚ) ≤ bm4b_B0Q r (Fin.last 6) := by decide +kernel
  have hlam_B : ∀ r, (5 / 72 : ℝ) ≤ matQToR bm4b_B0Q r (Fin.last 6) := fun r => by
    have := (Rat.cast_le (K := ℝ)).2 (hlam_q r); simpa [matQToR] using this
  have hres := meso_rough_coulomb_icr_3D
    (fun k q => (bm4b_p0Q k q : ℝ)) (fun k q => (bm4b_n0Q k q : ℝ))
    bm4b_idx (fun j q => (bm4b_tQ j q : ℝ)) ht hn0 (matQToR bm4b_B0Q)
    bm4b_aug_inv_R_meso
    (C₀ := 13 / 4) (θ := 1 / 4) (δ_b := 3 / 100) (lam_eff := 1 / 40)
    (μ_min := 1) (μ_eff := 1 / 2) (R_tip := 1 / 2) (η := 1 / 80) (s_α := 19 / 60) (δ_p := 1 / 100)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hnorm_B
    (fun r => by linarith [htr r])
    (fun r => by rw [hbary_sum]; linarith [htr r])
    (fun r => by linarith [hlam_B r])
    p c hμ hcp hinner houter hdp
  refine ⟨⟨by norm_num, fun f hf => hres.1.2 f (fun i => le_trans (hf i) (by norm_num))⟩, hres.2⟩

/-- **Benchmark 6a-spike (3D 4-Finger Worst-Case Isolated Spike — `η = 1/25000 = 4 × 10⁻⁵`!)**:
Takes ONLY an **approach-axis** tolerance `δ_c = 1/1000` (NOT a contact-point assumption!) and
automatically derives `‖p - p₀‖₂ ≤ 1/100` via `flat_tip_lateral_shift_bound` even for a single
worst-case adversarial spike at the edge of the spherical footprint (`4 × 10⁵ ×` larger than
BM4b-rough!). -/
theorem benchmark6a_spike_3D_4finger_meso_rough
    (p c : Fin 4 → Pt3) {μ : ℝ} (hμ : 1 ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => c k i - p k i) = 1 / 2)
    (hinner : ∀ k, (1 / 2 : ℝ) - 1 / 25000 ≤
      ∑ i : Fin 3, (c k i - (bm4b_p0Q k i : ℝ)) * (-(bm4b_n0Q k i : ℝ)))
    (hp_band : ∀ k,
      |∑ i : Fin 3, (p k i - (bm4b_p0Q k i : ℝ)) * (-(bm4b_n0Q k i : ℝ))| ≤ 1 / 25000)
    (hc_lat : ∀ k, eucNorm (fun i =>
      (c k i - (bm4b_p0Q k i : ℝ)) -
        eucDot (fun q => c k q - (bm4b_p0Q k q : ℝ)) (fun q => (bm4b_n0Q k q : ℝ)) *
          (bm4b_n0Q k i : ℝ)) ≤ 1 / 1000) :
    let n_eff : Fin 4 → Pt3 := fun k i => (1 / 2 : ℝ)⁻¹ * (p k i - c k i)
    (∀ k, ∑ i : Fin 3, (p k i - (bm4b_p0Q k i : ℝ)) ^ 2 ≤ (1 / 100 : ℝ) ^ 2) ∧
    HasQualityQ1
      (fun j => wrench3D (p (bm4b_idx j))
        (coneRay3D (fun q => (bm4b_n0Q (bm4b_idx j) q : ℝ))
          (fun q => (bm4b_tQ j q : ℝ)) (1 / 2)))
      (1 / 200) ∧
    HasForceClosure3D p n_eff μ := by
  have hn0 : ∀ k : Fin 4, eucNormSq (fun q => (bm4b_n0Q k q : ℝ)) = 1 := by
    intro k; fin_cases k <;> simp [eucNormSq, bm4b_n0Q, Fin.sum_univ_three] <;> norm_num
  have hdp : ∀ k, ∑ i : Fin 3, (p k i - (bm4b_p0Q k i : ℝ)) ^ 2 ≤ (1 / 100 : ℝ) ^ 2 := by
    intro k
    have hlat := flat_tip_lateral_shift_bound
      (fun q => (bm4b_p0Q k q : ℝ)) (fun q => (bm4b_n0Q k q : ℝ)) (p k) (c k)
      (R_tip := 1 / 2) (η := 1 / 25000) (δ_c := 1 / 1000)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (hn0 k) (hcp k) (hinner k) (hp_band k) (hc_lat k)
    have hsqrt : Real.sqrt (4 * (1 / 25000 : ℝ) * (1 / 2) - 4 * (1 / 25000) ^ 2) ≤ 895 / 100000 := by
      rw [Real.sqrt_le_iff]; constructor <;> norm_num
    have hsq_le : (1 / 1000 + Real.sqrt (4 * (1 / 25000 : ℝ) * (1 / 2) - 4 * (1 / 25000) ^ 2)) ^ 2 +
        (1 / 25000 : ℝ) ^ 2 ≤ (1 / 100 : ℝ) ^ 2 := by
      have hnn : 0 ≤ Real.sqrt (4 * (1 / 25000 : ℝ) * (1 / 2) - 4 * (1 / 25000) ^ 2) :=
        Real.sqrt_nonneg _
      nlinarith
    exact hlat.trans hsq_le
  exact ⟨hdp, benchmark6a_3D_4finger_meso_rough_coulomb p c hμ hcp
    (fun k => by linarith [hinner k])
    (fun k => by linarith [(abs_le.1 (hp_band k)).2])
    hdp⟩

/-- **Benchmark 6b-flat (2D 4-Finger Frictionless Square, Flat Filter — `η = 1/5000 = 2 × 10⁻⁴`)**:
Zero friction (`μ = 0`), `R_tip = 1/2`, `δ_p = 1/100`: combining `flat_tip_normal_filter` with
`componentwise_formClosure_stability` raises frictionless BM1 roughness from `1/350000` to
**`1/5000` (`70 ×` larger!)** with `Q₁ ≥ 1 / 20`. -/
theorem benchmark6b_2D_4finger_flat_frictionless
    (p c : Fin 4 → Pt2)
    (hcp : ∀ k, eucNorm (fun i => pt2ToFin2 (c k) i - pt2ToFin2 (p k) i) = 1 / 2)
    (hinner : ∀ k, (1 / 2 : ℝ) - 1 / 5000 ≤
      ∑ i : Fin 2, (pt2ToFin2 (c k) i - pt2ToFin2 ((bm1_p0Q k).1, (bm1_p0Q k).2) i) *
        (-pt2ToFin2 ((bm1_n0Q k).1, (bm1_n0Q k).2) i))
    (houter : ∀ k,
      ∑ i : Fin 2, (pt2ToFin2 (p k) i - pt2ToFin2 ((bm1_p0Q k).1, (bm1_p0Q k).2) i) *
        (-pt2ToFin2 ((bm1_n0Q k).1, (bm1_n0Q k).2) i) ≤ 1 / 5000)
    (hdp : ∀ k, ((p k).1 - (bm1_p0Q k).1) ^ 2 + ((p k).2 - (bm1_p0Q k).2) ^ 2 ≤
      (1 / 100 : ℝ) ^ 2) :
    let n_eff : Fin 4 → Pt2 := fun k => (2 * ((p k).1 - (c k).1), 2 * ((p k).2 - (c k).2))
    HasQualityQ1 (fun j => wrench2D (p j) (n_eff j)) (1 / 20) ∧
    HasFormClosure (fun j => wrench2D (p j) (n_eff j)) := by
  intro n_eff
  have hWB : augWrenchMat (fun j => wrench2D ((bm1_p0Q j).1, (bm1_p0Q j).2)
      ((bm1_n0Q j).1, (bm1_n0Q j).2)) * matQToR bm1_B0Q = 1 := by
    have hq : augWrenchMatQ (fun j => wrench2DQ (bm1_p0Q j) (bm1_n0Q j)) * bm1_B0Q = 1 := by
      decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [augWrenchMatQ_cast] at hR
    have heq : (fun j i => (wrench2DQ (bm1_p0Q j) (bm1_n0Q j) i : ℝ)) =
        (fun j => wrench2D ((bm1_p0Q j).1, (bm1_p0Q j).2) ((bm1_n0Q j).1, (bm1_n0Q j).2)) := by
      ext j i; exact congrFun (wrench2DQ_cast (bm1_p0Q j) (bm1_n0Q j)) i
    rwa [heq] at hR
  have hnorm_B : ∀ r, ∑ k, |matQToR bm1_B0Q r k| ≤ (5 / 4 : ℝ) := by
    have hq : ∀ r : Fin 4, ∑ k : Fin 4, |bm1_B0Q r k| ≤ 5 / 4 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hrow3_q : ∀ r : Fin 4,
      ∑ i : Fin 3, |bm1_B0Q r i.castSucc| = 1 := by decide +kernel
  have hrow3 : ∀ r : Fin 4, ∑ i : Fin 3, |matQToR bm1_B0Q r i.castSucc| = 1 := fun r => by
    have := congrArg (fun q : ℚ => (q : ℝ)) (hrow3_q r)
    simpa [matQToR] using this
  have hbary_q : ∀ r : Fin 4, bm1_B0Q r (Fin.last 3) = 1 / 4 := by decide +kernel
  have hbary : ∀ r : Fin 4, matQToR bm1_B0Q r (Fin.last 3) = 1 / 4 := fun r => by
    have := congrArg (fun q : ℚ => (q : ℝ)) (hbary_q r)
    simpa [matQToR] using this
  have hfilt : ∀ k, (n_eff k).1 ^ 2 + (n_eff k).2 ^ 2 = 1 ∧
      ((n_eff k).1 - (bm1_n0Q k).1) ^ 2 + ((n_eff k).2 - (bm1_n0Q k).2) ^ 2 ≤
        (1 / 25 : ℝ) ^ 2 := by
    intro k
    have hn0k : eucNormSq (pt2ToFin2 ((bm1_n0Q k).1, (bm1_n0Q k).2)) = 1 := by
      fin_cases k <;> simp [eucNormSq, bm1_n0Q, Fin.sum_univ_two, pt2ToFin2]
    have hf := flat_tip_normal_filter
      (pt2ToFin2 ((bm1_p0Q k).1, (bm1_p0Q k).2))
      (pt2ToFin2 ((bm1_n0Q k).1, (bm1_n0Q k).2))
      (pt2ToFin2 (p k)) (pt2ToFin2 (c k))
      (R_tip := 1 / 2) (η := 1 / 5000) (by norm_num) (by norm_num)
      hn0k (hcp k) (hinner k) (houter k)
    refine ⟨?_, ?_⟩
    · have hu := hf.1
      simp [eucNormSq, Fin.sum_univ_two, pt2ToFin2] at hu
      exact hu
    · have hsq := hf.2.2.1
      simp [eucNormSq, Fin.sum_univ_two, pt2ToFin2] at hsq
      have hnum : 4 * (1 / 5000 : ℝ) / (1 / 2) = (1 / 25 : ℝ) ^ 2 := by norm_num
      dsimp only [n_eff]
      linarith
  have hp0 : ∀ k : Fin 4, ((bm1_p0Q k).1 : ℝ) ^ 2 + ((bm1_p0Q k).2 : ℝ) ^ 2 ≤ (6 / 5 : ℝ) ^ 2 := by
    intro k; fin_cases k <;> simp [bm1_p0Q] <;> norm_num
  set Δ : Fin 3 → Fin 4 → ℝ := fun _ _ => 3 / 50
  have hw_le : ∀ j i,
      |wrench2D (p j) (n_eff j) i -
        wrench2D ((bm1_p0Q j).1, (bm1_p0Q j).2) ((bm1_n0Q j).1, (bm1_n0Q j).2) i| ≤ Δ i j := by
    intro j i
    have hnj : (n_eff j).1 ^ 2 + (n_eff j).2 ^ 2 ≤ (1 : ℝ) ^ 2 := by
      rw [(hfilt j).1]; norm_num
    have hp0j : (((bm1_p0Q j).1 : ℝ), ((bm1_p0Q j).2 : ℝ)).1 ^ 2 +
        (((bm1_p0Q j).1 : ℝ), ((bm1_p0Q j).2 : ℝ)).2 ^ 2 ≤ (6 / 5 : ℝ) ^ 2 := hp0 j
    have hdpj : ((p j).1 - (((bm1_p0Q j).1 : ℝ), ((bm1_p0Q j).2 : ℝ)).1) ^ 2 +
        ((p j).2 - (((bm1_p0Q j).1 : ℝ), ((bm1_p0Q j).2 : ℝ)).2) ^ 2 ≤ (1 / 100 : ℝ) ^ 2 := hdp j
    have hdnj : ((n_eff j).1 - (((bm1_n0Q j).1 : ℝ), ((bm1_n0Q j).2 : ℝ)).1) ^ 2 +
        ((n_eff j).2 - (((bm1_n0Q j).1 : ℝ), ((bm1_n0Q j).2 : ℝ)).2) ^ 2 ≤ (1 / 25 : ℝ) ^ 2 :=
      (hfilt j).2
    have hsub := @wrench2D_sub_le (p j) ((bm1_p0Q j).1, (bm1_p0Q j).2) (n_eff j)
      ((bm1_n0Q j).1, (bm1_n0Q j).2) (6 / 5) 1 (1 / 100) (1 / 25)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      hp0j hnj hdpj hdnj i
    have hbound : max (1 / 25 : ℝ) (6 / 5 * (1 / 25) + 1 * (1 / 100)) ≤ 3 / 50 := by norm_num
    exact hsub.trans hbound
  have hstab := componentwise_formClosure_stability
    (fun j => wrench2D ((bm1_p0Q j).1, (bm1_p0Q j).2) ((bm1_n0Q j).1, (bm1_n0Q j).2))
    (matQToR bm1_B0Q) Δ hWB
    (C₀ := 5 / 4) (θ := 1 / 4) (δ_b := 3 / 50) (lam_eff := 17 / 100)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hnorm_B
    (fun r => by
      have : ∑ i : Fin 3, |matQToR bm1_B0Q r i.castSucc| * (∑ j : Fin 4, Δ i j) =
          (∑ i : Fin 3, |matQToR bm1_B0Q r i.castSucc|) * (4 * (3 / 50)) := by
        simp [Δ, Finset.sum_mul]
      rw [this, hrow3 r]; norm_num)
    (fun r => by
      have : ∑ i : Fin 3, |matQToR bm1_B0Q r i.castSucc| *
          (∑ j : Fin 4, Δ i j * |matQToR bm1_B0Q j (Fin.last 3)|) =
          (∑ i : Fin 3, |matQToR bm1_B0Q r i.castSucc|) * (3 / 50) := by
        simp only [Δ, hbary, Fin.sum_univ_four, Finset.sum_mul]; norm_num
      rw [this, hrow3 r]; norm_num)
    (fun r => by rw [hbary r]; norm_num)
    (fun j => wrench2D (p j) (n_eff j)) hw_le
  exact ⟨⟨by norm_num, fun f hf => hstab.1.2 f (fun i => le_trans (hf i) (by norm_num))⟩, hstab.2.2⟩

/-- **Benchmark 6b-coulomb (2D 4-Finger Meso-Rough Square, `μ ≥ 1`, `η = 1/80 = 0.0125`!)**:
Uses `bm1` nominal square with `μ_eff = 1/2`, `R_tip = 1/2`, `η = 1/80`, `δ_p = 1/10`, `Q₁ ≥ 1/20`. -/
def bm6b_coul_idx : Fin 4 → Fin 4 := ![0, 1, 2, 3]
def bm6b_coul_sQ : Fin 4 → ℚ := ![0, 0, 0, 0]

theorem benchmark6b_2D_4finger_meso_rough_coulomb
    (p c : Fin 4 → Pt2) {μ : ℝ} (hμ : 1 ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => pt2ToFin2 (c k) i - pt2ToFin2 (p k) i) = 1 / 2)
    (hinner : ∀ k, (1 / 2 : ℝ) - 1 / 80 ≤
      ∑ i : Fin 2, (pt2ToFin2 (c k) i - pt2ToFin2 ((bm1_p0Q k).1, (bm1_p0Q k).2) i) *
        (-pt2ToFin2 ((bm1_n0Q k).1, (bm1_n0Q k).2) i))
    (houter : ∀ k,
      ∑ i : Fin 2, (pt2ToFin2 (p k) i - pt2ToFin2 ((bm1_p0Q k).1, (bm1_p0Q k).2) i) *
        (-pt2ToFin2 ((bm1_n0Q k).1, (bm1_n0Q k).2) i) ≤ 1 / 80)
    (hdp : ∀ k, ((p k).1 - (bm1_p0Q k).1) ^ 2 + ((p k).2 - (bm1_p0Q k).2) ^ 2 ≤
      (1 / 10 : ℝ) ^ 2) :
    let n_eff : Fin 4 → Pt2 := fun k => ((1 / 2 : ℝ)⁻¹ * ((p k).1 - (c k).1),
      (1 / 2 : ℝ)⁻¹ * ((p k).2 - (c k).2))
    HasQualityQ1 (fun j => wrench2D (p j) ((bm1_n0Q j).1, (bm1_n0Q j).2)) (1 / 20) ∧
    HasForceClosure2D p n_eff μ := by
  have hWB : augWrenchMat (fun j => wrench2D ((bm1_p0Q (bm6b_coul_idx j)).1,
      (bm1_p0Q (bm6b_coul_idx j)).2)
      (coneRay2D ((bm1_n0Q (bm6b_coul_idx j)).1, (bm1_n0Q (bm6b_coul_idx j)).2)
        (bm6b_coul_sQ j : ℝ) (1 / 2))) * matQToR bm1_B0Q = 1 := by
    have hq : augWrenchMatQ (fun j => wrench2DQ (bm1_p0Q j) (bm1_n0Q j)) * bm1_B0Q = 1 := by
      decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [augWrenchMatQ_cast] at hR
    have heq : (fun j i => (wrench2DQ (bm1_p0Q j) (bm1_n0Q j) i : ℝ)) =
        (fun j => wrench2D ((bm1_p0Q (bm6b_coul_idx j)).1, (bm1_p0Q (bm6b_coul_idx j)).2)
          (coneRay2D ((bm1_n0Q (bm6b_coul_idx j)).1, (bm1_n0Q (bm6b_coul_idx j)).2)
            (bm6b_coul_sQ j : ℝ) (1 / 2))) := by
      ext j i
      rw [congrFun (wrench2DQ_cast (bm1_p0Q j) (bm1_n0Q j)) i]
      have hidx : bm6b_coul_idx j = j := by fin_cases j <;> rfl
      have hs0 : (bm6b_coul_sQ j : ℝ) = 0 := by fin_cases j <;> simp [bm6b_coul_sQ]
      rw [hidx, hs0]; simp [coneRay2D]
    rwa [heq] at hR
  have hnorm_B : ∀ r, ∑ k, |matQToR bm1_B0Q r k| ≤ (5 / 4 : ℝ) := by
    have hq : ∀ r : Fin 4, ∑ k : Fin 4, |bm1_B0Q r k| ≤ 5 / 4 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have htorq_q : ∀ r : Fin 4, |bm1_B0Q r (2 : Fin 3).castSucc| = 1 / 2 := by decide +kernel
  have htorq : ∀ r : Fin 4, |matQToR bm1_B0Q r (2 : Fin 3).castSucc| = 1 / 2 := fun r => by
    have := congrArg (fun q : ℚ => (q : ℝ)) (htorq_q r); simpa [matQToR] using this
  have hbary_q : ∀ r : Fin 4, bm1_B0Q r (Fin.last 3) = 1 / 4 := by decide +kernel
  have hbary : ∀ r : Fin 4, matQToR bm1_B0Q r (Fin.last 3) = 1 / 4 := fun r => by
    have := congrArg (fun q : ℚ => (q : ℝ)) (hbary_q r); simpa [matQToR] using this
  have hres := meso_rough_coulomb_icr_2D
    (fun k => ((bm1_p0Q k).1, (bm1_p0Q k).2)) (fun k => ((bm1_n0Q k).1, (bm1_n0Q k).2))
    bm6b_coul_idx (fun j => (bm6b_coul_sQ j : ℝ))
    (fun j => by fin_cases j <;> simp [bm6b_coul_sQ])
    (fun k => by fin_cases k <;> simp [bm1_n0Q])
    (matQToR bm1_B0Q) hWB
    (C₀ := 5 / 4) (θ := 3 / 10) (δ_b := 3 / 40) (lam_eff := 1 / 8)
    (μ_min := 1) (μ_eff := 1 / 2) (R_tip := 1 / 2) (η := 1 / 80) (s_α := 19 / 60) (δ_p := 1 / 10)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hnorm_B
    (fun r => by rw [htorq r]; norm_num)
    (fun r => by rw [htorq r]; simp only [hbary, Fin.sum_univ_four]; norm_num)
    (fun r => by rw [hbary r]; norm_num)
    p c hμ hcp hinner houter hdp
  have heq_w : (fun j => wrench2D (p (bm6b_coul_idx j))
        (coneRay2D ((bm1_n0Q (bm6b_coul_idx j)).1, (bm1_n0Q (bm6b_coul_idx j)).2)
          (bm6b_coul_sQ j : ℝ) (1 / 2))) =
      (fun j => wrench2D (p j) ((bm1_n0Q j).1, (bm1_n0Q j).2)) := by
    ext j i; fin_cases j <;> simp [bm6b_coul_idx, bm6b_coul_sQ, coneRay2D]
  rw [heq_w] at hres
  exact ⟨⟨by norm_num, fun f hf => hres.1.2 f (fun i => le_trans (hf i) (by norm_num))⟩, hres.2⟩

/-- **Benchmark 7 (Macro V-Groove 2-Point Frictionless Interlocking around a Unit Disk, `η = 3/20`)**:
Four circular fingertips of radius `R_tip = 1/4` seat into four deep V-grooves of depth
`η = 3/20 = 0.15` placed at `0, π/2, π, 3π/2` around a disk (nominal radius `1`).
Even with **zero physical friction (`μ = 0`)**, the 4 opposing groove flanks (from the 8 two-point
contacts `(p_j^+, n_j^+), (p_j^-, n_j^-)` with exact flank offset `R_tip * (5/13) = 5/52` and exact
`(5, 12, 13)` proximal normals `n_j = (p_j - c_j) / R_tip`!) yield strict `HasFormClosure` and
`HasQualityQ1 ≥ 1 / 8` (using the exact un-merged flank contact points, zero moment error!). -/
def bm7_centersQ : Fin 4 → ℚ × ℚ :=
  ![ (11 / 10, 0), (0, 11 / 10), (-11 / 10, 0), (0, -11 / 10) ]

def bm7_flank_nQ : Fin 4 → ℚ × ℚ :=
  ![ (-12 / 13,  5 / 13),
     (  5 / 13, -12 / 13),
     ( 12 / 13, -5 / 13),
     ( -5 / 13,  12 / 13) ]

/-- Opposing `(5, 12, 13)` valley flank inward normals paired with `bm7_flank_nQ`. -/
def bm7_flank_opp_nQ : Fin 4 → ℚ × ℚ :=
  ![ (-12 / 13, -5 / 13),
     ( -5 / 13, -12 / 13),
     ( 12 / 13,  5 / 13),
     (  5 / 13,  12 / 13) ]

/-- Nominal radial inward bisectors of the four Benchmark 7 V-groove valleys. -/
def bm7_bisectorQ : Fin 4 → ℚ × ℚ :=
  ![ (-1, 0), (0, -1), (1, 0), (0, 1) ]

/-- Exact proximal touching point `p_j = c_j + R_tip * n_j` (`R_tip = 1/4`, radial depth `≈ 0.875 ∈ (1 - 0.15, 1 + 0.15)`). -/
def bm7_flank_pQ : Fin 4 → ℚ × ℚ :=
  fun j => ((bm7_centersQ j).1 + (1 / 4) * (bm7_flank_nQ j).1,
            (bm7_centersQ j).2 + (1 / 4) * (bm7_flank_nQ j).2)

/-- Exact rational inverse of `augWrenchMat(bm7_flank_pQ, bm7_flank_nQ)` (row-sum `C₀ = 545 / 308 < 2`). -/
def bm7_B0Q : Matrix (Fin 4) (Fin 4) ℚ :=
  !![ -78 / 119, -65 / 238,  13 / 22, 1 / 4;
      -65 / 238, -78 / 119, -13 / 22, 1 / 4;
       78 / 119,  65 / 238,  13 / 22, 1 / 4;
       65 / 238,  78 / 119, -13 / 22, 1 / 4 ]

theorem benchmark7_vgroove_macro_locking :
    (∀ j : Fin 4, ((bm7_flank_nQ j).1 : ℝ) ^ 2 + ((bm7_flank_nQ j).2 : ℝ) ^ 2 = 1) ∧
    (∀ j : Fin 4, ((bm7_flank_pQ j).1 - (bm7_centersQ j).1 : ℝ) ^ 2 +
      ((bm7_flank_pQ j).2 - (bm7_centersQ j).2 : ℝ) ^ 2 = (1 / 4 : ℝ) ^ 2) ∧
    (∀ j : Fin 4, (1 - 3 / 20 : ℝ) ^ 2 <
      ((bm7_flank_pQ j).1 : ℝ) ^ 2 + ((bm7_flank_pQ j).2 : ℝ) ^ 2 ∧
      ((bm7_flank_pQ j).1 : ℝ) ^ 2 + ((bm7_flank_pQ j).2 : ℝ) ^ 2 < (1 + 3 / 20 : ℝ) ^ 2) ∧
    (∀ r : Fin 4, ∑ k : Fin 4, |bm7_B0Q r k| = 545 / 308) ∧
    (∀ j : Fin 4, ∀ f : Pt2,
      InFrictionCone2D ((bm7_bisectorQ j).1, (bm7_bisectorQ j).2) (5 / 12) f ↔
        ∃ α₁ α₂ : ℝ, 0 ≤ α₁ ∧ 0 ≤ α₂ ∧
          α₁ * (bm7_flank_nQ j).1 + α₂ * (bm7_flank_opp_nQ j).1 = f.1 ∧
          α₁ * (bm7_flank_nQ j).2 + α₂ * (bm7_flank_opp_nQ j).2 = f.2) ∧
    HasQualityQ1
      (fun j => wrench2D ((bm7_flank_pQ j).1, (bm7_flank_pQ j).2)
        ((bm7_flank_nQ j).1, (bm7_flank_nQ j).2)) (1 / 8) ∧
    HasQualityQ1_L2
      (fun j => wrench2D ((bm7_flank_pQ j).1, (bm7_flank_pQ j).2)
        ((bm7_flank_nQ j).1, (bm7_flank_nQ j).2)) (1 / 8) ∧
    HasFormClosure
      (fun j => wrench2D ((bm7_flank_pQ j).1, (bm7_flank_pQ j).2)
        ((bm7_flank_nQ j).1, (bm7_flank_nQ j).2)) := by
  have hunit : ∀ j : Fin 4, ((bm7_flank_nQ j).1 : ℝ) ^ 2 + ((bm7_flank_nQ j).2 : ℝ) ^ 2 = 1 := by
    intro j; fin_cases j <;> simp [bm7_flank_nQ] <;> norm_num
  have hunit_opp : ∀ j : Fin 4,
      ((bm7_flank_opp_nQ j).1 : ℝ) ^ 2 + ((bm7_flank_opp_nQ j).2 : ℝ) ^ 2 = 1 := by
    intro j; fin_cases j <;> simp [bm7_flank_opp_nQ] <;> norm_num
  have hball : ∀ j : Fin 4, ((bm7_flank_pQ j).1 - (bm7_centersQ j).1 : ℝ) ^ 2 +
      ((bm7_flank_pQ j).2 - (bm7_centersQ j).2 : ℝ) ^ 2 = (1 / 4 : ℝ) ^ 2 := by
    intro j; fin_cases j <;> simp [bm7_flank_pQ, bm7_centersQ, bm7_flank_nQ] <;> norm_num
  have hshell : ∀ j : Fin 4, (1 - 3 / 20 : ℝ) ^ 2 <
      ((bm7_flank_pQ j).1 : ℝ) ^ 2 + ((bm7_flank_pQ j).2 : ℝ) ^ 2 ∧
      ((bm7_flank_pQ j).1 : ℝ) ^ 2 + ((bm7_flank_pQ j).2 : ℝ) ^ 2 < (1 + 3 / 20 : ℝ) ^ 2 := by
    intro j; fin_cases j <;> simp [bm7_flank_pQ, bm7_centersQ, bm7_flank_nQ] <;> constructor <;> norm_num
  have hrow_exact : ∀ r : Fin 4, ∑ k : Fin 4, |bm7_B0Q r k| = 545 / 308 := by
    decide +kernel
  have hcone : ∀ j : Fin 4, ∀ f : Pt2,
      InFrictionCone2D ((bm7_bisectorQ j).1, (bm7_bisectorQ j).2) (5 / 12) f ↔
        ∃ α₁ α₂ : ℝ, 0 ≤ α₁ ∧ 0 ≤ α₂ ∧
          α₁ * (bm7_flank_nQ j).1 + α₂ * (bm7_flank_opp_nQ j).1 = f.1 ∧
          α₁ * (bm7_flank_nQ j).2 + α₂ * (bm7_flank_opp_nQ j).2 = f.2 := by
    intro j f
    have hdot : ((bm7_flank_nQ j).1 : ℝ) * (bm7_flank_opp_nQ j).1 +
        ((bm7_flank_nQ j).2 : ℝ) * (bm7_flank_opp_nQ j).2 = 119 / 169 := by
      fin_cases j <;> simp [bm7_flank_nQ, bm7_flank_opp_nQ] <;> norm_num
    have hv := (vgroove_effective_cone_2D
      (((bm7_flank_nQ j).1 : ℝ), ((bm7_flank_nQ j).2 : ℝ))
      (((bm7_flank_opp_nQ j).1 : ℝ), ((bm7_flank_opp_nQ j).2 : ℝ))
      f (hunit j) (hunit_opp j) (by rw [hdot]; norm_num) (by rw [hdot]; norm_num)).2
    have hnm : Real.sqrt (2 * (1 + (119 / 169 : ℝ))) = 24 / 13 := by
      rw [show (2 : ℝ) * (1 + 119 / 169) = (24 / 13) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    have hmu : Real.sqrt ((1 - (119 / 169 : ℝ)) / (1 + 119 / 169)) = 5 / 12 := by
      rw [show (1 - (119 / 169 : ℝ)) / (1 + 119 / 169) = (5 / 12) ^ 2 by norm_num,
        Real.sqrt_sq (by norm_num)]
    have hmid : ((((bm7_flank_nQ j).1 : ℝ) + (bm7_flank_opp_nQ j).1) / (24 / 13),
        (((bm7_flank_nQ j).2 : ℝ) + (bm7_flank_opp_nQ j).2) / (24 / 13)) =
        (((bm7_bisectorQ j).1 : ℝ), ((bm7_bisectorQ j).2 : ℝ)) := by
      fin_cases j <;> apply Prod.ext <;> simp [bm7_flank_nQ, bm7_flank_opp_nQ, bm7_bisectorQ] <;> norm_num
    simpa [hdot, hnm, hmu, hmid] using hv
  have hWB : augWrenchMat (fun j => wrench2D ((bm7_flank_pQ j).1, (bm7_flank_pQ j).2)
      ((bm7_flank_nQ j).1, (bm7_flank_nQ j).2)) * matQToR bm7_B0Q = 1 := by
    have hq : augWrenchMatQ (fun j => wrench2DQ (bm7_flank_pQ j) (bm7_flank_nQ j)) * bm7_B0Q = 1 := by
      decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [augWrenchMatQ_cast] at hR
    have heq : (fun j i => (wrench2DQ (bm7_flank_pQ j) (bm7_flank_nQ j) i : ℝ)) =
        (fun j => wrench2D ((bm7_flank_pQ j).1, (bm7_flank_pQ j).2)
          ((bm7_flank_nQ j).1, (bm7_flank_nQ j).2)) := by
      ext j i; exact congrFun (wrench2DQ_cast (bm7_flank_pQ j) (bm7_flank_nQ j)) i
    rwa [heq] at hR
  have hrow : ∀ r, ∑ k, |matQToR bm7_B0Q r k| ≤ (2 : ℝ) := by
    have hq : ∀ r : Fin 4, ∑ k : Fin 4, |bm7_B0Q r k| ≤ 2 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam : ∀ r, (1 / 4 : ℝ) ≤ matQToR bm7_B0Q r (Fin.last 3) := by
    have hq : ∀ r : Fin 4, (1 / 4 : ℚ) ≤ bm7_B0Q r (Fin.last 3) := by decide +kernel
    intro r; simpa [matQToR] using (Rat.cast_le (K := ℝ)).2 (hq r)
  have hfc := formClosure_and_Q1_of_augInv _ (matQToR bm7_B0Q) hWB
    (by norm_num) (by norm_num) hrow hlam
  have hq1 : ((1 : ℝ) / 4) / 2 = 1 / 8 := by norm_num
  rw [hq1] at hfc
  exact ⟨hunit, hball, hshell, hrow_exact, hcone, hfc.1, hfc.2.1, hfc.2.2⟩

end GraspCert
