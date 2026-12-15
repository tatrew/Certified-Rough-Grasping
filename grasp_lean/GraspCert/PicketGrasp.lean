import GraspCert.ICRStability
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Topology.Order.IntermediateValue

/-!
# PicketGrasp: Transverse Picket-Fence Micro-Locking on Knurled Contours

By Theorem 1.2 (`det_augWrenchMat_circle_eq_zero`, `not_hasFormClosure_circle`), a smooth circle
`r(θ) ≡ 1` admits **zero** frictionless form-closure grasps regardless of finger count.

This module proves that arbitrarily shallow periodic micro-knurling
`r(θ) = 1 + a cos(ω θ)` (`a ≪ 1`, groove slope `a ω ≥ 1`) breaks the rotational symmetry
obstruction completely via transverse picket-fence micro-locking:

1. **Exact smooth polar geometry** (`knurlPoint`, `knurlNormal`, `hasDerivAt_knurlPoint`,
   `knurlNormal_perp_tangent`): certifies that `knurlNormal a ω θ` is the exact unit inward
   normal orthogonal to the derivative `γ'(θ)`.
2. **Closed-form Walsh–Hadamard inverse** (`whWrench`, `whInv`, `whWrench_mul_whInv`): exact
   analytic inverse of the 4-finger alternating-tilt augmented wrench matrix with uniform
   barycentric load `λ = (1/4, 1/4, 1/4, 1/4)` and `‖B₀‖_∞ = 64/35` at `(c₀, s₀) = (12/13, 5/13)`.
3. **Theorem 4.1 (`knurled_circle_picket_formClosure` & `knurled_circle_picket_formClosure_mult4`)**:
   Uses IVT on the micro-grooves + Theorem 2.1 (Neumann ICR stability) to prove existence of a
   4-finger frictionless form-closure grasp with certified `Q₁ ≥ 35 / 1024 > 0` for arbitrarily
   small amplitude `a > 0` whenever `a ω ≥ 1` and `ω` is sufficiently large.
4. **Theorem 4.2 (`picket_equilibrium_contraction`)**: Uses Banach's contraction mapping theorem
   (`ContractingWith.exists_fixedPoint` on `Vec 4`) along 4 transverse groove flanks to establish
   constructive existence and local uniqueness of an exact equal-load equilibrium grasp
   `∑ k, w k (s* k) = 0`.
-/

namespace GraspCert

/-! ### Exact Geometry of the Micro-Knurled Unit Circle -/

/-- Radius function of a micro-knurled unit circle `r(θ) = 1 + a cos(ω θ)`. -/
noncomputable def knurlRadius (a ω θ : ℝ) : ℝ :=
  1 + a * Real.cos (ω * θ)

/-- Exact derivative `r'(θ) = -a ω sin(ω θ)`. -/
noncomputable def knurlRadiusDeriv (a ω θ : ℝ) : ℝ :=
  -(a * ω * Real.sin (ω * θ))

/-- Point `γ(θ) = (r(θ) cos θ, r(θ) sin θ)` on the knurled circle. -/
noncomputable def knurlPoint (a ω θ : ℝ) : Pt2 :=
  (knurlRadius a ω θ * Real.cos θ, knurlRadius a ω θ * Real.sin θ)

/-- Exact unit inward normal `n(θ) = (-r e_r + r' e_θ) / √(r² + (r')²)` of the knurled circle. -/
noncomputable def knurlNormal (a ω θ : ℝ) : Pt2 :=
  let r := knurlRadius a ω θ
  let r' := knurlRadiusDeriv a ω θ
  let L := Real.sqrt (r ^ 2 + r' ^ 2)
  ((-r * Real.cos θ - r' * Real.sin θ) / L,
   (-r * Real.sin θ + r' * Real.cos θ) / L)

/-- Exact planar contact wrench on the knurled circle at angle `θ`. -/
noncomputable def knurlWrench (a ω θ : ℝ) : Vec 3 :=
  wrench2D (knurlPoint a ω θ) (knurlNormal a ω θ)

lemma knurlRadius_pos {a ω θ : ℝ} (ha : |a| < 1) : 0 < knurlRadius a ω θ := by
  unfold knurlRadius
  have hcos : |Real.cos (ω * θ)| ≤ 1 := Real.abs_cos_le_one _
  have habs : |a * Real.cos (ω * θ)| ≤ |a| := by
    rw [abs_mul]
    nlinarith [abs_nonneg a]
  linarith [(abs_le.1 habs).1]

lemma hasDerivAt_knurlRadius (a ω θ : ℝ) :
    HasDerivAt (knurlRadius a ω) (knurlRadiusDeriv a ω θ) θ := by
  unfold knurlRadius knurlRadiusDeriv
  have h1 : HasDerivAt (fun t => ω * t) ω θ := by
    simpa using (hasDerivAt_id θ).const_mul ω
  have h2 : HasDerivAt (fun t => Real.cos (ω * t)) (-Real.sin (ω * θ) * ω) θ :=
    (Real.hasDerivAt_cos (ω * θ)).comp θ h1
  have h3 : HasDerivAt (fun t => a * Real.cos (ω * t)) (a * (-Real.sin (ω * θ) * ω)) θ :=
    h2.const_mul a
  have h4 : HasDerivAt (fun t => 1 + a * Real.cos (ω * t)) (0 + a * (-Real.sin (ω * θ) * ω)) θ :=
    (hasDerivAt_const θ (1 : ℝ)).add h3
  convert h4 using 1
  ring

/-- Exact derivative of the knurled contour `θ ↦ knurlPoint a ω θ`. -/
theorem hasDerivAt_knurlPoint (a ω θ : ℝ) :
    HasDerivAt (fun t => (knurlPoint a ω t).1)
      (knurlRadiusDeriv a ω θ * Real.cos θ - knurlRadius a ω θ * Real.sin θ) θ ∧
    HasDerivAt (fun t => (knurlPoint a ω t).2)
      (knurlRadiusDeriv a ω θ * Real.sin θ + knurlRadius a ω θ * Real.cos θ) θ := by
  have hr := hasDerivAt_knurlRadius a ω θ
  unfold knurlPoint
  constructor
  · have h : HasDerivAt (fun t => knurlRadius a ω t * Real.cos t)
        (knurlRadiusDeriv a ω θ * Real.cos θ + knurlRadius a ω θ * -Real.sin θ) θ :=
      hr.mul (Real.hasDerivAt_cos θ)
    convert h using 1
    ring
  · exact hr.mul (Real.hasDerivAt_sin θ)

/-- `knurlNormal a ω θ` is strictly orthogonal to the curve tangent `γ'(θ)`. -/
theorem knurlNormal_perp_tangent (a ω θ : ℝ) :
    (knurlRadiusDeriv a ω θ * Real.cos θ - knurlRadius a ω θ * Real.sin θ) *
      (knurlNormal a ω θ).1 +
    (knurlRadiusDeriv a ω θ * Real.sin θ + knurlRadius a ω θ * Real.cos θ) *
      (knurlNormal a ω θ).2 = 0 := by
  unfold knurlNormal
  ring

/-- `knurlNormal a ω θ` has unit Euclidean norm whenever `r(θ) > 0`. -/
lemma knurlNormal_unit {a ω θ : ℝ} (hr : 0 < knurlRadius a ω θ) :
    (knurlNormal a ω θ).1 ^ 2 + (knurlNormal a ω θ).2 ^ 2 = 1 := by
  unfold knurlNormal
  set r := knurlRadius a ω θ
  set r' := knurlRadiusDeriv a ω θ
  set L := Real.sqrt (r ^ 2 + r' ^ 2)
  have hsq_pos : 0 < r ^ 2 + r' ^ 2 := by positivity
  have hL_sq : L ^ 2 = r ^ 2 + r' ^ 2 := Real.sq_sqrt (le_of_lt hsq_pos)
  have hL_ne : L ≠ 0 := ne_of_gt (Real.sqrt_pos.2 hsq_pos)
  have htrig : Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1 := Real.cos_sq_add_sin_sq θ
  calc ((-r * Real.cos θ - r' * Real.sin θ) / L) ^ 2 +
       ((-r * Real.sin θ + r' * Real.cos θ) / L) ^ 2
      = ((r ^ 2 + r' ^ 2) * (Real.cos θ ^ 2 + Real.sin θ ^ 2)) / L ^ 2 := by ring
    _ = (r ^ 2 + r' ^ 2) / (r ^ 2 + r' ^ 2) := by rw [htrig, mul_one, hL_sq]
    _ = 1 := div_self (ne_of_gt hsq_pos)

/-- Exact closed-form torque of `knurlWrench a ω θ`: `r r' / √(r² + (r')²)`. -/
lemma knurlWrench_torque (a ω θ : ℝ) :
    knurlWrench a ω θ 2 =
      knurlRadius a ω θ * knurlRadiusDeriv a ω θ /
        Real.sqrt (knurlRadius a ω θ ^ 2 + knurlRadiusDeriv a ω θ ^ 2) := by
  unfold knurlWrench wrench2D knurlPoint knurlNormal
  set r := knurlRadius a ω θ
  set r' := knurlRadiusDeriv a ω θ
  set L := Real.sqrt (r ^ 2 + r' ^ 2)
  change (r * Real.cos θ) * ((-r * Real.sin θ + r' * Real.cos θ) / L) -
      (r * Real.sin θ) * ((-r * Real.cos θ - r' * Real.sin θ) / L) = r * r' / L
  have htrig : Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1 := Real.cos_sq_add_sin_sq θ
  calc (r * Real.cos θ) * ((-r * Real.sin θ + r' * Real.cos θ) / L) -
       (r * Real.sin θ) * ((-r * Real.cos θ - r' * Real.sin θ) / L)
      = r * r' * (Real.cos θ ^ 2 + Real.sin θ ^ 2) / L := by ring
    _ = r * r' / L := by rw [htrig, mul_one]

/-! ### Ideal Walsh–Hadamard Tilted 4-Finger Reference Grasp -/

/-- Nominal alternating-tilt 4-finger wrenches on the unit circle at `(0, π/2, π, 3π/2)`. -/
def whWrench (c₀ s₀ : ℝ) : Fin 4 → Vec 3 :=
  ![ ![-c₀,  s₀,  s₀],
     ![ s₀, -c₀, -s₀],
     ![ c₀, -s₀,  s₀],
     ![-s₀,  c₀, -s₀] ]

/-- Closed-form inverse of `augWrenchMat (whWrench c₀ s₀)` for `s₀ ≠ 0`, `c₀² - s₀² ≠ 0`. -/
noncomputable def whInv (c₀ s₀ : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  let Δ := c₀ ^ 2 - s₀ ^ 2
  !![ -c₀ / (2 * Δ), -s₀ / (2 * Δ),  1 / (4 * s₀), 1 / 4;
      -s₀ / (2 * Δ), -c₀ / (2 * Δ), -1 / (4 * s₀), 1 / 4;
       c₀ / (2 * Δ),  s₀ / (2 * Δ),  1 / (4 * s₀), 1 / 4;
       s₀ / (2 * Δ),  c₀ / (2 * Δ), -1 / (4 * s₀), 1 / 4 ]

/-- Exact algebraic inverse identity `augWrenchMat (whWrench c₀ s₀) * whInv c₀ s₀ = 1`. -/
theorem whWrench_mul_whInv {c₀ s₀ : ℝ} (hs₀ : s₀ ≠ 0) (hΔ : c₀ ^ 2 - s₀ ^ 2 ≠ 0) :
    augWrenchMat (whWrench c₀ s₀) * whInv c₀ s₀ = 1 := by
  ext i j
  rw [Matrix.mul_apply, Matrix.one_apply, Fin.sum_univ_castSucc, Fin.sum_univ_three]
  refine Fin.lastCases ?_ (fun i' => ?_) i
  · simp only [augWrenchMat_last]
    fin_cases j <;> simp [whInv] <;> field_simp [hs₀, hΔ] <;> ring
  · simp only [augWrenchMat_castSucc]
    fin_cases i' <;> fin_cases j <;> simp [whWrench, whInv] <;> field_simp [hs₀, hΔ] <;> ring

/-- Specialized `(12/13, 5/13)` inverse row-sum norm: every row has exact `ℓ¹`-sum `64 / 35`. -/
lemma whInv_125_rowSum (j : Fin 4) :
    ∑ k : Fin 4, |whInv (12 / 13) (5 / 13) j k| ≤ (64 : ℝ) / 35 := by
  fin_cases j <;>
    simp only [Fin.sum_univ_four, whInv, Matrix.of_apply, Matrix.cons_val',
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] <;>
    norm_num

/-- Specialized `(12/13, 5/13)` barycentric coordinates: uniform `1 / 4` on all 4 fingers. -/
lemma whInv_125_bary (j : Fin 4) :
    (1 : ℝ) / 4 ≤ whInv (12 / 13) (5 / 13) j (Fin.last 3) := by
  fin_cases j <;>
    simp only [whInv, Fin.last, Matrix.of_apply, Matrix.cons_val'] <;>
    norm_num

/-! ### Micro-Groove Exact Tilt-Matching via Intermediate Value Theorem -/

/-- Exact cosine/sine chord length bound: `(cos θ - cos θ₀)² + (sin θ - sin θ₀)² ≤ (θ - θ₀)²`. -/
lemma cos_sin_chord_sq_le (θ θ₀ : ℝ) :
    (Real.cos θ - Real.cos θ₀) ^ 2 + (Real.sin θ - Real.sin θ₀) ^ 2 ≤ (θ - θ₀) ^ 2 := by
  have hcos : Real.cos θ - Real.cos θ₀ =
      -2 * Real.sin ((θ + θ₀) / 2) * Real.sin ((θ - θ₀) / 2) := by
    have := Real.cos_sub_cos θ θ₀
    linarith
  have hsin : Real.sin θ - Real.sin θ₀ =
      2 * Real.cos ((θ + θ₀) / 2) * Real.sin ((θ - θ₀) / 2) := by
    have := Real.sin_sub_sin θ θ₀
    linarith
  rw [hcos, hsin]
  have hid : (-2 * Real.sin ((θ + θ₀) / 2) * Real.sin ((θ - θ₀) / 2)) ^ 2 +
      (2 * Real.cos ((θ + θ₀) / 2) * Real.sin ((θ - θ₀) / 2)) ^ 2 =
      4 * (Real.sin ((θ + θ₀) / 2) ^ 2 + Real.cos ((θ + θ₀) / 2) ^ 2) *
        Real.sin ((θ - θ₀) / 2) ^ 2 := by ring
  rw [hid, Real.sin_sq_add_cos_sq, mul_one]
  have hsin_le : |Real.sin ((θ - θ₀) / 2)| ≤ |(θ - θ₀) / 2| := Real.abs_sin_le_abs
  have hsq : Real.sin ((θ - θ₀) / 2) ^ 2 ≤ ((θ - θ₀) / 2) ^ 2 := by
    have h1 : |Real.sin ((θ - θ₀) / 2)| ^ 2 ≤ |(θ - θ₀) / 2| ^ 2 :=
      pow_le_pow_left₀ (abs_nonneg _) hsin_le 2
    simpa [sq_abs] using h1
  linarith

/-- If `r'/r = σ * (5/12)` with `r > 0` and `σ² = 1`, then the exact knurled wrench is within
`max |θ - θ_ref| ((5/13) * a)` of the ideal tilted wrench at `θ_ref`. -/
lemma knurlWrench_sub_ideal_le {a ω θ θ_ref σ : ℝ}
    (ha_pos : 0 ≤ a) (hr : 0 < knurlRadius a ω θ) (hσ : σ ^ 2 = 1)
    (htilt : knurlRadiusDeriv a ω θ = σ * (5 / 12) * knurlRadius a ω θ) :
    let w_ref : Vec 3 :=
      ![ -(12 / 13) * Real.cos θ_ref - σ * (5 / 13) * Real.sin θ_ref,
         -(12 / 13) * Real.sin θ_ref + σ * (5 / 13) * Real.cos θ_ref,
          σ * (5 / 13) ]
    ∀ i : Fin 3, |knurlWrench a ω θ i - w_ref i| ≤ max |θ - θ_ref| ((5 / 13) * a) := by
  intro w_ref
  set r := knurlRadius a ω θ
  set r' := knurlRadiusDeriv a ω θ
  set L := Real.sqrt (r ^ 2 + r' ^ 2)
  have hL_eq : L = (13 / 12) * r := by
    have hrad : r ^ 2 + r' ^ 2 = ((13 / 12) * r) ^ 2 := by
      rw [htilt]
      have : (σ * (5 / 12) * r) ^ 2 = σ ^ 2 * ((5 / 12) * r) ^ 2 := by ring
      rw [this, hσ, one_mul]
      ring
    unfold L
    rw [hrad, Real.sqrt_sq (by linarith)]
  have hr_ne : r ≠ 0 := ne_of_gt hr
  have hcos_ratio : r / L = 12 / 13 := by
    rw [hL_eq]; field_simp [hr_ne]
  have hsin_ratio : r' / L = σ * (5 / 13) := by
    rw [htilt, hL_eq]; field_simp [hr_ne]
  have hchord := cos_sin_chord_sq_le θ θ_ref
  have hunit_cs : (-(12 / 13 : ℝ)) ^ 2 + (-(σ * (5 / 13))) ^ 2 = 1 := by
    have : (-(σ * (5 / 13))) ^ 2 = σ ^ 2 * (5 / 13) ^ 2 := by ring
    rw [this, hσ]; norm_num
  have hunit_cs2 : (-(12 / 13 : ℝ)) ^ 2 + (σ * (5 / 13)) ^ 2 = 1 := by
    have : (σ * (5 / 13)) ^ 2 = σ ^ 2 * (5 / 13) ^ 2 := by ring
    rw [this, hσ]; norm_num
  intro i
  fin_cases i
  · -- `x`-force component
    change |knurlWrench a ω θ 0 - w_ref 0| ≤ max |θ - θ_ref| ((5 / 13) * a)
    have hval : knurlWrench a ω θ 0 =
        -(12 / 13) * Real.cos θ - σ * (5 / 13) * Real.sin θ := by
      unfold knurlWrench wrench2D knurlNormal
      change (-r * Real.cos θ - r' * Real.sin θ) / L = _
      have : (-r * Real.cos θ - r' * Real.sin θ) / L =
          -(r / L) * Real.cos θ - (r' / L) * Real.sin θ := by ring
      rw [this, hcos_ratio, hsin_ratio]
    rw [hval]
    change |(-(12 / 13) * Real.cos θ - σ * (5 / 13) * Real.sin θ) -
      (-(12 / 13) * Real.cos θ_ref - σ * (5 / 13) * Real.sin θ_ref)| ≤ _
    have hdiff : (-(12 / 13) * Real.cos θ - σ * (5 / 13) * Real.sin θ) -
        (-(12 / 13) * Real.cos θ_ref - σ * (5 / 13) * Real.sin θ_ref) =
        (-(12 / 13)) * (Real.cos θ - Real.cos θ_ref) -
        (σ * (5 / 13)) * (Real.sin θ - Real.sin θ_ref) := by ring
    rw [hdiff]
    have hcs := abs_cross2_le (by norm_num : (0 : ℝ) ≤ 1) (abs_nonneg (θ - θ_ref))
      (by linarith [hunit_cs2] : (-(12 / 13 : ℝ)) ^ 2 + (σ * (5 / 13)) ^ 2 ≤ 1 ^ 2)
      (by simpa [sq_abs] using (by linarith :
        (Real.sin θ - Real.sin θ_ref) ^ 2 + (Real.cos θ - Real.cos θ_ref) ^ 2 ≤ (θ - θ_ref) ^ 2))
    have hbound : |(-(12 / 13)) * (Real.cos θ - Real.cos θ_ref) -
        (σ * (5 / 13)) * (Real.sin θ - Real.sin θ_ref)| ≤ |θ - θ_ref| := by
      simpa [one_mul] using hcs
    exact hbound.trans (le_max_left _ _)
  · -- `y`-force component
    change |knurlWrench a ω θ 1 - w_ref 1| ≤ max |θ - θ_ref| ((5 / 13) * a)
    have hval : knurlWrench a ω θ 1 =
        -(12 / 13) * Real.sin θ + σ * (5 / 13) * Real.cos θ := by
      unfold knurlWrench wrench2D knurlNormal
      change (-r * Real.sin θ + r' * Real.cos θ) / L = _
      have : (-r * Real.sin θ + r' * Real.cos θ) / L =
          -(r / L) * Real.sin θ + (r' / L) * Real.cos θ := by ring
      rw [this, hcos_ratio, hsin_ratio]
    rw [hval]
    change |(-(12 / 13) * Real.sin θ + σ * (5 / 13) * Real.cos θ) -
      (-(12 / 13) * Real.sin θ_ref + σ * (5 / 13) * Real.cos θ_ref)| ≤ _
    have hdiff : (-(12 / 13) * Real.sin θ + σ * (5 / 13) * Real.cos θ) -
        (-(12 / 13) * Real.sin θ_ref + σ * (5 / 13) * Real.cos θ_ref) =
        (-(12 / 13)) * (Real.sin θ - Real.sin θ_ref) -
        (-(σ * (5 / 13))) * (Real.cos θ - Real.cos θ_ref) := by ring
    rw [hdiff]
    have hcs := abs_cross2_le (by norm_num : (0 : ℝ) ≤ 1) (abs_nonneg (θ - θ_ref))
      (by linarith [hunit_cs] : (-(12 / 13 : ℝ)) ^ 2 + (-(σ * (5 / 13))) ^ 2 ≤ 1 ^ 2)
      (by simpa [sq_abs] using hchord)
    have hbound : |(-(12 / 13)) * (Real.sin θ - Real.sin θ_ref) -
        (-(σ * (5 / 13))) * (Real.cos θ - Real.cos θ_ref)| ≤ |θ - θ_ref| := by
      simpa [one_mul] using hcs
    exact hbound.trans (le_max_left _ _)
  · -- Torque component
    change |knurlWrench a ω θ 2 - w_ref 2| ≤ max |θ - θ_ref| ((5 / 13) * a)
    have hval : knurlWrench a ω θ 2 = r * (σ * (5 / 13)) := by
      rw [knurlWrench_torque]
      have : r * r' / L = r * (r' / L) := by ring
      rw [this, hsin_ratio]
    rw [hval]
    change |r * (σ * (5 / 13)) - σ * (5 / 13)| ≤ _
    have hdiff : r * (σ * (5 / 13)) - σ * (5 / 13) =
        σ * ((5 / 13) * a) * Real.cos (ω * θ) := by
      simp only [r, knurlRadius]; ring
    rw [hdiff, abs_mul, abs_mul]
    have hσ_abs : |σ| = 1 := by
      have : |σ| ^ 2 = 1 ^ 2 := by simpa [sq_abs] using hσ
      nlinarith [abs_nonneg σ]
    have hcos_le : |Real.cos (ω * θ)| ≤ 1 := Real.abs_cos_le_one _
    rw [hσ_abs, one_mul, abs_of_nonneg (by positivity : 0 ≤ (5 / 13 : ℝ) * a)]
    have hbound : (5 / 13 : ℝ) * a * |Real.cos (ω * θ)| ≤ (5 / 13) * a := by
      nlinarith
    exact hbound.trans (le_max_right _ _)

/-- IVT groove-flank tilt matching inside any interval `[u₀, u₁]` (or `[u₁, u₀]`) where
`sin(ω u₀) = 0` and `sin(ω u₁) = -σ`, `cos(ω u₁) = 0`. -/
lemma exists_tilt_between {a ω σ u₀ u₁ : ℝ}
    (ha_lt : |a| < 1) (hslope : 1 ≤ a * ω) (hσ : σ = 1 ∨ σ = -1)
    (hu0_sin : Real.sin (ω * u₀) = 0)
    (hu1_sin : Real.sin (ω * u₁) = -σ) (hu1_cos : Real.cos (ω * u₁) = 0) :
    ∃ θ ∈ Set.uIcc u₀ u₁,
      knurlRadiusDeriv a ω θ = σ * (5 / 12) * knurlRadius a ω θ := by
  let g : ℝ → ℝ := fun θ => knurlRadiusDeriv a ω θ - σ * (5 / 12) * knurlRadius a ω θ
  have hg_cont : Continuous g := by
    unfold g knurlRadiusDeriv knurlRadius
    fun_prop
  have hr0 : 0 < knurlRadius a ω u₀ := knurlRadius_pos ha_lt
  have hg0 : g u₀ = -(σ * (5 / 12) * knurlRadius a ω u₀) := by
    simp [g, knurlRadiusDeriv, hu0_sin]
  have hg1 : g u₁ = σ * (a * ω - 5 / 12) := by
    simp only [g, knurlRadiusDeriv, knurlRadius, hu1_sin, hu1_cos, mul_zero, add_zero]
    ring
  have hzero_mem : (0 : ℝ) ∈ Set.uIcc (g u₀) (g u₁) := by
    rcases hσ with rfl | rfl
    · rw [Set.mem_uIcc]
      left
      constructor <;> linarith
    · rw [Set.mem_uIcc]
      right
      constructor <;> linarith
  have h0 := intermediate_value_uIcc hg_cont.continuousOn hzero_mem
  obtain ⟨θ, hθ_mem, hθ_eq⟩ := h0
  exact ⟨θ, hθ_mem, sub_eq_zero.1 hθ_eq⟩

/-- General micro-groove matching within `2π / ω` of ANY reference angle `θ_ref`. -/
lemma exists_knurl_tilt_near {a ω θ_ref σ : ℝ}
    (ha_lt : |a| < 1) (hω : 0 < ω) (hslope : 1 ≤ a * ω) (hσ : σ = 1 ∨ σ = -1) :
    ∃ θ : ℝ, |θ - θ_ref| ≤ 2 * Real.pi / ω ∧
      knurlRadiusDeriv a ω θ = σ * (5 / 12) * knurlRadius a ω θ := by
  let k : ℤ := ⌊ω * θ_ref / (2 * Real.pi)⌋
  have h2pi_pos : 0 < 2 * Real.pi := by positivity
  have hk_lo : (k : ℝ) ≤ ω * θ_ref / (2 * Real.pi) := Int.floor_le _
  have hk_hi : ω * θ_ref / (2 * Real.pi) < (k : ℝ) + 1 := Int.lt_floor_add_one _
  have hlo : 2 * Real.pi * (k : ℝ) ≤ ω * θ_ref := by
    have := (le_div_iff₀ h2pi_pos).1 hk_lo; linarith
  have hhi : ω * θ_ref ≤ 2 * Real.pi * ((k : ℝ) + 1) := by
    have := (div_lt_iff₀ h2pi_pos).1 hk_hi; linarith
  rcases hσ with rfl | rfl
  · -- `σ = 1`: use `u₀ = (2π k + π) / ω` (`sin = 0`) and `u₁ = (2π k + 3π/2) / ω` (`sin = -1, cos = 0`).
    let u₀ : ℝ := (2 * Real.pi * (k : ℝ) + Real.pi) / ω
    let u₁ : ℝ := (2 * Real.pi * (k : ℝ) + 3 * Real.pi / 2) / ω
    have hu0_arg : ω * u₀ = Real.pi + (k : ℝ) * (2 * Real.pi) := by
      simp only [u₀]; field_simp [ne_of_gt hω]; ring
    have hu1_arg : ω * u₁ = (Real.pi / 2 + Real.pi) + (k : ℝ) * (2 * Real.pi) := by
      simp only [u₁]; field_simp [ne_of_gt hω]; ring
    have hu0_sin : Real.sin (ω * u₀) = 0 := by
      rw [hu0_arg, Real.sin_add_int_mul_two_pi, Real.sin_pi]
    have hu1_sin : Real.sin (ω * u₁) = -1 := by
      rw [hu1_arg, Real.sin_add_int_mul_two_pi, Real.sin_add_pi, Real.sin_pi_div_two]
    have hu1_cos : Real.cos (ω * u₁) = 0 := by
      rw [hu1_arg, Real.cos_add_int_mul_two_pi, Real.cos_add_pi, Real.cos_pi_div_two, neg_zero]
    obtain ⟨θ, hθ_mem, hθ_tilt⟩ := exists_tilt_between ha_lt hslope (Or.inl rfl)
      hu0_sin hu1_sin hu1_cos
    have hu0_le_u1 : u₀ ≤ u₁ := by
      apply div_le_div_of_nonneg_right _ (le_of_lt hω)
      linarith [Real.pi_pos]
    rw [Set.uIcc_of_le hu0_le_u1] at hθ_mem
    refine ⟨θ, ?_, hθ_tilt⟩
    have hθ_lo : 2 * Real.pi * (k : ℝ) / ω ≤ θ := by
      have : 2 * Real.pi * (k : ℝ) / ω ≤ u₀ :=
        div_le_div_of_nonneg_right (by linarith [Real.pi_pos]) (le_of_lt hω)
      linarith [hθ_mem.1]
    have hθ_hi : θ ≤ 2 * Real.pi * ((k : ℝ) + 1) / ω := by
      have : u₁ ≤ 2 * Real.pi * ((k : ℝ) + 1) / ω :=
        div_le_div_of_nonneg_right (by linarith [Real.pi_pos]) (le_of_lt hω)
      linarith [hθ_mem.2]
    have href_lo : 2 * Real.pi * (k : ℝ) / ω ≤ θ_ref := by
      rw [div_le_iff₀ hω]; linarith
    have href_hi : θ_ref ≤ 2 * Real.pi * ((k : ℝ) + 1) / ω := by
      rw [le_div_iff₀ hω]; linarith
    have hspan : 2 * Real.pi * ((k : ℝ) + 1) / ω - 2 * Real.pi * (k : ℝ) / ω = 2 * Real.pi / ω := by
      ring
    exact abs_le.2 ⟨by linarith, by linarith⟩
  · -- `σ = -1`: use `u₀ = (2π k) / ω` (`sin = 0`) and `u₁ = (2π k + π/2) / ω` (`sin = 1, cos = 0`).
    let u₀ : ℝ := (2 * Real.pi * (k : ℝ)) / ω
    let u₁ : ℝ := (2 * Real.pi * (k : ℝ) + Real.pi / 2) / ω
    have hu0_arg : ω * u₀ = 0 + (k : ℝ) * (2 * Real.pi) := by
      simp only [u₀]; field_simp [ne_of_gt hω]; ring
    have hu1_arg : ω * u₁ = Real.pi / 2 + (k : ℝ) * (2 * Real.pi) := by
      simp only [u₁]; field_simp [ne_of_gt hω]; ring
    have hu0_sin : Real.sin (ω * u₀) = 0 := by
      rw [hu0_arg, Real.sin_add_int_mul_two_pi, Real.sin_zero]
    have hu1_sin : Real.sin (ω * u₁) = -(-1) := by
      rw [hu1_arg, Real.sin_add_int_mul_two_pi, Real.sin_pi_div_two]; norm_num
    have hu1_cos : Real.cos (ω * u₁) = 0 := by
      rw [hu1_arg, Real.cos_add_int_mul_two_pi, Real.cos_pi_div_two]
    obtain ⟨θ, hθ_mem, hθ_tilt⟩ := exists_tilt_between ha_lt hslope (Or.inr rfl)
      hu0_sin hu1_sin hu1_cos
    have hu0_le_u1 : u₀ ≤ u₁ := by
      apply div_le_div_of_nonneg_right _ (le_of_lt hω)
      linarith [Real.pi_pos]
    rw [Set.uIcc_of_le hu0_le_u1] at hθ_mem
    refine ⟨θ, ?_, hθ_tilt⟩
    have hθ_lo : 2 * Real.pi * (k : ℝ) / ω ≤ θ := hθ_mem.1
    have hθ_hi : θ ≤ 2 * Real.pi * ((k : ℝ) + 1) / ω := by
      have : u₁ ≤ 2 * Real.pi * ((k : ℝ) + 1) / ω :=
        div_le_div_of_nonneg_right (by linarith [Real.pi_pos]) (le_of_lt hω)
      linarith [hθ_mem.2]
    have href_lo : 2 * Real.pi * (k : ℝ) / ω ≤ θ_ref := by
      rw [div_le_iff₀ hω]; linarith
    have href_hi : θ_ref ≤ 2 * Real.pi * ((k : ℝ) + 1) / ω := by
      rw [le_div_iff₀ hω]; linarith
    have hspan : 2 * Real.pi * ((k : ℝ) + 1) / ω - 2 * Real.pi * (k : ℝ) / ω = 2 * Real.pi / ω := by
      ring
    exact abs_le.2 ⟨by linarith, by linarith⟩

/-- Tighter matching within `π / (2 ω)` when `ω * θ_ref` is an exact integer multiple of `2π`. -/
lemma exists_knurl_tilt_aligned {a ω θ_ref σ : ℝ} {m : ℤ}
    (ha_lt : |a| < 1) (hω : 0 < ω) (hslope : 1 ≤ a * ω) (hσ : σ = 1 ∨ σ = -1)
    (halign : ω * θ_ref = (m : ℝ) * (2 * Real.pi)) :
    ∃ θ : ℝ, |θ - θ_ref| ≤ Real.pi / (2 * ω) ∧
      knurlRadiusDeriv a ω θ = σ * (5 / 12) * knurlRadius a ω θ := by
  let u₁ : ℝ := θ_ref - σ * (Real.pi / (2 * ω))
  have hu0_sin : Real.sin (ω * θ_ref) = 0 := by
    rw [halign, ← zero_add ((m : ℝ) * (2 * Real.pi)), Real.sin_add_int_mul_two_pi, Real.sin_zero]
  have hu1_arg : ω * u₁ = (-σ * (Real.pi / 2)) + (m : ℝ) * (2 * Real.pi) := by
    simp only [u₁]
    have h1 : ω * (θ_ref - σ * (Real.pi / (2 * ω))) = ω * θ_ref - σ * (Real.pi / 2) := by
      field_simp [ne_of_gt hω]
    rw [h1, halign]; ring
  have hu1_sin : Real.sin (ω * u₁) = -σ := by
    rw [hu1_arg, Real.sin_add_int_mul_two_pi]
    rcases hσ with rfl | rfl
    · simp [Real.sin_pi_div_two]
    · simp [Real.sin_pi_div_two]
  have hu1_cos : Real.cos (ω * u₁) = 0 := by
    rw [hu1_arg, Real.cos_add_int_mul_two_pi]
    rcases hσ with rfl | rfl
    · simp [Real.cos_pi_div_two]
    · simp [Real.cos_pi_div_two]
  obtain ⟨θ, hθ_mem, hθ_tilt⟩ := exists_tilt_between ha_lt hslope hσ hu0_sin hu1_sin hu1_cos
  refine ⟨θ, ?_, hθ_tilt⟩
  rcases hσ with rfl | rfl
  · have hle : u₁ ≤ θ_ref := by
      simp only [u₁, one_mul]
      have : 0 ≤ Real.pi / (2 * ω) := by positivity
      linarith
    rw [Set.uIcc_comm, Set.uIcc_of_le hle] at hθ_mem
    have h1 : θ_ref - Real.pi / (2 * ω) ≤ θ := by simpa [u₁] using hθ_mem.1
    exact abs_le.2 ⟨by linarith, by linarith [hθ_mem.2, (by positivity : 0 ≤ Real.pi / (2 * ω))]⟩
  · have hle : θ_ref ≤ u₁ := by
      simp only [u₁, neg_mul, one_mul, sub_neg_eq_add]
      have : 0 ≤ Real.pi / (2 * ω) := by positivity
      linarith
    rw [Set.uIcc_of_le hle] at hθ_mem
    have h2 : θ ≤ θ_ref + Real.pi / (2 * ω) := by
      simpa [u₁, neg_mul, one_mul, sub_neg_eq_add] using hθ_mem.2
    exact abs_le.2 ⟨by linarith [hθ_mem.1, (by positivity : 0 ≤ Real.pi / (2 * ω))], by linarith⟩

/-- Evaluate the ideal tilted wrench at the 4 cardinal angles `(0, π/2, π, 3π/2)`. -/
lemma ideal_wrench_eq_whWrench (j : Fin 4) :
    let θ_ref : Fin 4 → ℝ := ![0, Real.pi / 2, Real.pi, 3 * Real.pi / 2]
    let σ : Fin 4 → ℝ := ![1, -1, 1, -1]
    (![ -(12 / 13) * Real.cos (θ_ref j) - σ j * (5 / 13) * Real.sin (θ_ref j),
        -(12 / 13) * Real.sin (θ_ref j) + σ j * (5 / 13) * Real.cos (θ_ref j),
         σ j * (5 / 13) ] : Vec 3) = whWrench (12 / 13) (5 / 13) j := by
  have hcos3 : Real.cos (3 * Real.pi / 2) = 0 := by
    have : (3 * Real.pi / 2 : ℝ) = Real.pi / 2 + Real.pi := by ring
    rw [this, Real.cos_add_pi, Real.cos_pi_div_two, neg_zero]
  have hsin3 : Real.sin (3 * Real.pi / 2) = -1 := by
    have : (3 * Real.pi / 2 : ℝ) = Real.pi / 2 + Real.pi := by ring
    rw [this, Real.sin_add_pi, Real.sin_pi_div_two]
  fin_cases j <;>
    (ext i; fin_cases i <;>
      simp [whWrench, Real.cos_zero, Real.sin_zero, Real.cos_pi_div_two, Real.sin_pi_div_two,
        Real.cos_pi, Real.sin_pi, hcos3, hsin3])

/-- Any 4 angles within `1 / 250` rad of the 4 cardinal angles `(0, π/2, π, 3π/2)` yield
pairwise distinct 2D contact points on `knurlPoint a ω` (for `|a| < 1`). -/
lemma knurlPoint_distinct_of_near_cardinal {a ω : ℝ} (ha_lt : |a| < 1) (θ : Fin 4 → ℝ)
    (hnear : ∀ j : Fin 4,
      |θ j - (![0, Real.pi / 2, Real.pi, 3 * Real.pi / 2] : Fin 4 → ℝ) j| ≤ 1 / 250) :
    Pairwise (fun i j => knurlPoint a ω (θ i) ≠ knurlPoint a ω (θ j)) := by
  have hcos_sin : ∀ x y : ℝ, |x - y| ≤ 1 / 250 →
      |Real.cos x - Real.cos y| ≤ 1 / 250 ∧ |Real.sin x - Real.sin y| ≤ 1 / 250 := by
    intro x y hxy
    have hc := cos_sin_chord_sq_le x y
    have hsq : (x - y) ^ 2 ≤ (1 / 250 : ℝ) ^ 2 := by
      have := pow_le_pow_left₀ (abs_nonneg _) hxy 2
      simpa [sq_abs] using this
    constructor
    · have : |Real.cos x - Real.cos y| ^ 2 ≤ (1 / 250 : ℝ) ^ 2 := by
        rw [sq_abs]; nlinarith [sq_nonneg (Real.sin x - Real.sin y)]
      nlinarith [abs_nonneg (Real.cos x - Real.cos y)]
    · have : |Real.sin x - Real.sin y| ^ 2 ≤ (1 / 250 : ℝ) ^ 2 := by
        rw [sq_abs]; nlinarith [sq_nonneg (Real.cos x - Real.cos y)]
      nlinarith [abs_nonneg (Real.sin x - Real.sin y)]
  have hcos3 : Real.cos (3 * Real.pi / 2) = 0 := by
    have : (3 * Real.pi / 2 : ℝ) = Real.pi / 2 + Real.pi := by ring
    rw [this, Real.cos_add_pi, Real.cos_pi_div_two, neg_zero]
  have hsin3 : Real.sin (3 * Real.pi / 2) = -1 := by
    have : (3 * Real.pi / 2 : ℝ) = Real.pi / 2 + Real.pi := by ring
    rw [this, Real.sin_add_pi, Real.sin_pi_div_two]
  have h0 := hcos_sin (θ 0) 0 (by simpa using hnear 0)
  have h1 := hcos_sin (θ 1) (Real.pi / 2) (by simpa using hnear 1)
  have h2 := hcos_sin (θ 2) Real.pi (by simpa using hnear 2)
  have h3 := hcos_sin (θ 3) (3 * Real.pi / 2) (by simpa using hnear 3)
  simp only [Real.cos_zero, Real.sin_zero, sub_zero] at h0
  simp only [Real.cos_pi_div_two, Real.sin_pi_div_two, sub_zero] at h1
  simp only [Real.cos_pi, Real.sin_pi, sub_zero] at h2
  simp only [hcos3, hsin3, sub_zero] at h3
  have hr : ∀ j : Fin 4, 0 < knurlRadius a ω (θ j) := fun j => knurlRadius_pos ha_lt
  have hq0 : |(knurlPoint a ω (θ 0)).2| < (knurlPoint a ω (θ 0)).1 := by
    simp only [knurlPoint]
    have h0c := (abs_le.1 h0.1).1
    have h0s := abs_le.1 h0.2
    rw [abs_lt]; constructor <;> nlinarith [hr 0]
  have hq1 : |(knurlPoint a ω (θ 1)).1| < (knurlPoint a ω (θ 1)).2 := by
    simp only [knurlPoint]
    have h1c := abs_le.1 h1.1
    have h1s := (abs_le.1 h1.2).1
    rw [abs_lt]; constructor <;> nlinarith [hr 1]
  have hq2 : |(knurlPoint a ω (θ 2)).2| < -(knurlPoint a ω (θ 2)).1 := by
    simp only [knurlPoint]
    have h2c := (abs_le.1 h2.1).2
    have h2s := abs_le.1 h2.2
    rw [abs_lt]; constructor <;> nlinarith [hr 2]
  have hq3 : |(knurlPoint a ω (θ 3)).1| < -(knurlPoint a ω (θ 3)).2 := by
    simp only [knurlPoint]
    have h3c := abs_le.1 h3.1
    have h3s := (abs_le.1 h3.2).2
    rw [abs_lt]; constructor <;> nlinarith [hr 3]
  obtain ⟨h0l, h0r⟩ := abs_lt.1 hq0
  obtain ⟨h1l, h1r⟩ := abs_lt.1 hq1
  obtain ⟨h2l, h2r⟩ := abs_lt.1 hq2
  obtain ⟨h3l, h3r⟩ := abs_lt.1 hq3
  intro i j hij heq
  have hx := congrArg Prod.fst heq
  have hy := congrArg Prod.snd heq
  rcases i with ⟨iv, hiv⟩
  rcases j with ⟨jv, hjv⟩
  have hmk : ∀ (k : Fin 4) (n : ℕ) (hn : n < 4), k.val = n → (⟨n, hn⟩ : Fin 4) = k :=
    fun k n hn h => Fin.ext h.symm
  interval_cases iv <;> interval_cases jv
  all_goals first
    | exact hij rfl
    | (try rw [hmk 0 0 (by omega) rfl] at hx hy
       try rw [hmk 1 1 (by omega) rfl] at hx hy
       try rw [hmk 2 2 (by omega) rfl] at hx hy
       try rw [hmk 3 3 (by omega) rfl] at hx hy
       linarith)

/-! ### Theorem 4.1: Picket-Fence Micro-Locking Escapes the Smooth Circle Obstruction -/

/-- **Theorem 4.1a (General Knurled Circle Picket-Fence Form-Closure)**:
For ANY micro-knurled unit circle `r(θ) = 1 + a cos(ω θ)` with amplitude `0 < a ≤ 1 / 100`,
spatial frequency `ω ≥ 1600`, and groove slope `a * ω ≥ 1`, there exist 4 contact angles
`θ : Fin 4 → ℝ` yielding **pairwise distinct** 2D point contacts whose exact frictionless contact
wrenches achieve:
1. `HasQualityQ1 w (35 / 1024)` (and Euclidean `HasQualityQ1_L2 w (35 / 1024)`),
2. `HasFormClosure w` — strictly breaking the smooth circle impossibility (Theorem 1.2)
   for arbitrarily small groove depth `a → 0`.
(Point-contact model; for finite-radius tips, `R_tip` must be smaller than the tooth clearance.) -/
theorem knurled_circle_picket_formClosure {a ω : ℝ}
    (ha_pos : 0 < a) (ha_le : a ≤ 1 / 100) (hω : 1600 ≤ ω) (hslope : 1 ≤ a * ω) :
    ∃ θ : Fin 4 → ℝ,
      Pairwise (fun i j => knurlPoint a ω (θ i) ≠ knurlPoint a ω (θ j)) ∧
      HasQualityQ1 (fun j => knurlWrench a ω (θ j)) (35 / 1024) ∧
      HasQualityQ1_L2 (fun j => knurlWrench a ω (θ j)) (35 / 1024) ∧
      HasFormClosure (fun j => knurlWrench a ω (θ j)) := by
  let θ_ref : Fin 4 → ℝ := ![0, Real.pi / 2, Real.pi, 3 * Real.pi / 2]
  let σ : Fin 4 → ℝ := ![1, -1, 1, -1]
  have ha_lt : |a| < 1 := by rw [abs_of_pos ha_pos]; linarith
  have hω_pos : 0 < ω := by linarith
  have hex : ∀ j : Fin 4, ∃ θ : ℝ, |θ - θ_ref j| ≤ 2 * Real.pi / ω ∧
      knurlRadiusDeriv a ω θ = σ j * (5 / 12) * knurlRadius a ω θ := by
    intro j
    have hσj : σ j = 1 ∨ σ j = -1 := by fin_cases j <;> simp [σ]
    exact exists_knurl_tilt_near ha_lt hω_pos hslope hσj
  choose θ hθ_dist hθ_tilt using hex
  have hWB₀ : augWrenchMat (whWrench (12 / 13) (5 / 13)) * whInv (12 / 13) (5 / 13) = 1 :=
    whWrench_mul_whInv (by norm_num) (by norm_num)
  have hε_bound : max (2 * Real.pi / ω) ((5 / 13) * a) ≤ (1 : ℝ) / 250 := by
    refine max_le ?_ ?_
    · have hpi : Real.pi < 3.15 := Real.pi_lt_d2
      rw [div_le_iff₀ hω_pos]
      nlinarith
    · linarith
  have hdist : Pairwise (fun i j => knurlPoint a ω (θ i) ≠ knurlPoint a ω (θ j)) :=
    knurlPoint_distinct_of_near_cardinal ha_lt θ (fun j =>
      (hθ_dist j).trans ((le_max_left _ _).trans hε_bound))
  have hw_close : ∀ (j : Fin 4) (i : Fin 3),
      |knurlWrench a ω (θ j) i - whWrench (12 / 13) (5 / 13) j i| ≤ (1 : ℝ) / 250 := by
    intro j i
    have hσ_sq : (σ j) ^ 2 = 1 := by fin_cases j <;> simp [σ]
    have h1 := knurlWrench_sub_ideal_le (θ_ref := θ_ref j) (le_of_lt ha_pos) (knurlRadius_pos ha_lt)
      hσ_sq (hθ_tilt j) i
    have hid : (![ -(12 / 13) * Real.cos (θ_ref j) - σ j * (5 / 13) * Real.sin (θ_ref j),
        -(12 / 13) * Real.sin (θ_ref j) + σ j * (5 / 13) * Real.cos (θ_ref j),
         σ j * (5 / 13) ] : Vec 3) i = whWrench (12 / 13) (5 / 13) j i :=
      congrFun (ideal_wrench_eq_whWrench j) i
    rw [← hid]
    have h2 : max |θ j - θ_ref j| ((5 / 13) * a) ≤ max (2 * Real.pi / ω) ((5 / 13) * a) :=
      max_le_max (hθ_dist j) (le_refl _)
    exact h1.trans (h2.trans hε_bound)
  have hres := (icr_formClosure_stability (whWrench (12 / 13) (5 / 13)) (whInv (12 / 13) (5 / 13))
    hWB₀ (C₀ := 64 / 35) (lam_min := 1 / 4) (ε := 1 / 250)
    (by norm_num) (by norm_num) (by norm_num)
    whInv_125_rowSum whInv_125_bary (by norm_num) (by norm_num)
    (fun j => knurlWrench a ω (θ j)) hw_close).2
  have hq : ((1 : ℝ) / 4) / (4 * (64 / 35)) = 35 / 1024 := by norm_num
  rw [hq] at hres
  exact ⟨θ, hdist, hres.1, hres.2.1, hres.2.2⟩

/-- **Theorem 4.1b (4-Harmonic Aligned Knurled Circle Form-Closure)**:
When `ω = 4 * N` (`N ≥ 100`, so `ω ≥ 400`), `0 < a ≤ 1 / 100`, and `a * ω ≥ 1` (e.g., `a = 1/200`,
`ω = 400`), the groove flanks align directly with the 4 cardinal macro-angles and yield
4 **pairwise distinct** point contacts with certified form-closure and `Q₁ ≥ 35 / 1024`. -/
theorem knurled_circle_picket_formClosure_mult4 {a : ℝ} {N : ℕ}
    (ha_pos : 0 < a) (ha_le : a ≤ 1 / 100) (hN : 100 ≤ N)
    (hslope : 1 ≤ a * ((4 * N : ℕ) : ℝ)) :
    ∃ θ : Fin 4 → ℝ,
      Pairwise (fun i j =>
        knurlPoint a ((4 * N : ℕ) : ℝ) (θ i) ≠ knurlPoint a ((4 * N : ℕ) : ℝ) (θ j)) ∧
      HasQualityQ1 (fun j => knurlWrench a ((4 * N : ℕ) : ℝ) (θ j)) (35 / 1024) ∧
      HasQualityQ1_L2 (fun j => knurlWrench a ((4 * N : ℕ) : ℝ) (θ j)) (35 / 1024) ∧
      HasFormClosure (fun j => knurlWrench a ((4 * N : ℕ) : ℝ) (θ j)) := by
  set ω : ℝ := ((4 * N : ℕ) : ℝ)
  let θ_ref : Fin 4 → ℝ := ![0, Real.pi / 2, Real.pi, 3 * Real.pi / 2]
  let σ : Fin 4 → ℝ := ![1, -1, 1, -1]
  have ha_lt : |a| < 1 := by rw [abs_of_pos ha_pos]; linarith
  have hω_ge : (400 : ℝ) ≤ ω := by
    have hnat : (400 : ℕ) ≤ 4 * N := by omega
    simpa [ω] using (Nat.cast_le (α := ℝ)).2 hnat
  have hω_pos : 0 < ω := by linarith
  have hex : ∀ j : Fin 4, ∃ θ : ℝ, |θ - θ_ref j| ≤ Real.pi / (2 * ω) ∧
      knurlRadiusDeriv a ω θ = σ j * (5 / 12) * knurlRadius a ω θ := by
    intro j
    have hσj : σ j = 1 ∨ σ j = -1 := by fin_cases j <;> simp [σ]
    have halign : ∃ m : ℤ, ω * θ_ref j = (m : ℝ) * (2 * Real.pi) := by
      fin_cases j
      · exact ⟨0, by simp [θ_ref]⟩
      · exact ⟨(N : ℤ), by simp [ω, θ_ref]; ring⟩
      · exact ⟨(2 * N : ℤ), by simp [ω, θ_ref]; ring⟩
      · exact ⟨(3 * N : ℤ), by simp [ω, θ_ref]; ring⟩
    obtain ⟨m, hm⟩ := halign
    exact exists_knurl_tilt_aligned ha_lt hω_pos hslope hσj hm
  choose θ hθ_dist hθ_tilt using hex
  have hWB₀ : augWrenchMat (whWrench (12 / 13) (5 / 13)) * whInv (12 / 13) (5 / 13) = 1 :=
    whWrench_mul_whInv (by norm_num) (by norm_num)
  have hε_bound : max (Real.pi / (2 * ω)) ((5 / 13) * a) ≤ (1 : ℝ) / 250 := by
    refine max_le ?_ ?_
    · have hpi : Real.pi < 3.15 := Real.pi_lt_d2
      rw [div_le_iff₀ (by positivity : 0 < 2 * ω)]
      nlinarith
    · linarith
  have hdist : Pairwise (fun i j => knurlPoint a ω (θ i) ≠ knurlPoint a ω (θ j)) :=
    knurlPoint_distinct_of_near_cardinal ha_lt θ (fun j =>
      (hθ_dist j).trans ((le_max_left _ _).trans hε_bound))
  have hw_close : ∀ (j : Fin 4) (i : Fin 3),
      |knurlWrench a ω (θ j) i - whWrench (12 / 13) (5 / 13) j i| ≤ (1 : ℝ) / 250 := by
    intro j i
    have hσ_sq : (σ j) ^ 2 = 1 := by fin_cases j <;> simp [σ]
    have h1 := knurlWrench_sub_ideal_le (θ_ref := θ_ref j) (le_of_lt ha_pos) (knurlRadius_pos ha_lt)
      hσ_sq (hθ_tilt j) i
    have hid : (![ -(12 / 13) * Real.cos (θ_ref j) - σ j * (5 / 13) * Real.sin (θ_ref j),
        -(12 / 13) * Real.sin (θ_ref j) + σ j * (5 / 13) * Real.cos (θ_ref j),
         σ j * (5 / 13) ] : Vec 3) i = whWrench (12 / 13) (5 / 13) j i :=
      congrFun (ideal_wrench_eq_whWrench j) i
    rw [← hid]
    have h2 : max |θ j - θ_ref j| ((5 / 13) * a) ≤ max (Real.pi / (2 * ω)) ((5 / 13) * a) :=
      max_le_max (hθ_dist j) (le_refl _)
    exact h1.trans (h2.trans hε_bound)
  have hres := (icr_formClosure_stability (whWrench (12 / 13) (5 / 13)) (whInv (12 / 13) (5 / 13))
    hWB₀ (C₀ := 64 / 35) (lam_min := 1 / 4) (ε := 1 / 250)
    (by norm_num) (by norm_num) (by norm_num)
    whInv_125_rowSum whInv_125_bary (by norm_num) (by norm_num)
    (fun j => knurlWrench a ω (θ j)) hw_close).2
  have hq : ((1 : ℝ) / 4) / (4 * (64 / 35)) = 35 / 1024 := by norm_num
  rw [hq] at hres
  exact ⟨θ, hdist, hres.1, hres.2.1, hres.2.2⟩

/-! ### Theorem 4.2: Banach Contraction for Exact Equal-Load Equilibrium Grasp -/

/-- Auxiliary 4-component equilibrium + torque-gauge residual map for 4 wrench curves
`w : Fin 4 → ℝ → Vec 3` and gauge weights `g : Fin 4 → ℝ`. -/
def eqGaugeMap (w : Fin 4 → ℝ → Vec 3) (g : Fin 4 → ℝ) (target : ℝ) (s : Vec 4) : Vec 4 :=
  ![ ∑ k : Fin 4, w k (s k) 0,
     ∑ k : Fin 4, w k (s k) 1,
     ∑ k : Fin 4, w k (s k) 2,
     (∑ k : Fin 4, g k * w k (s k) 2) - target ]

/-- Linearized `4 × 4` Jacobian operator of `eqGaugeMap` from first-order wrench slopes
`u : Fin 4 → Vec 3` and gauge weights `g : Fin 4 → ℝ`. -/
def eqGaugeJacMat (u : Fin 4 → Vec 3) (g : Fin 4 → ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  fun i k =>
    Fin.lastCases (g k * u k 2) (fun i' => u k i') i

/-- **Theorem 4.2 (Banach Contraction for Exact Equal-Load Micro-Groove Equilibrium)**:
Let `w : Fin 4 → ℝ → Vec 3` be 4 contact-wrench curves along micro-groove flanks parameterized
by `s k ∈ [-h, h]`, linearized at `0` by nominal wrenches `w₀ k` (satisfying exact nominal
equilibrium `∑ k, w₀ k = 0` and gauge `∑ k, g k * w₀ k 2 = target`) and first-order wrench
tangent slopes `u : Fin 4 → Vec 3`. Suppose `|g k| ≤ 1`, the `4 × 4` Jacobian matrix
`eqGaugeJacMat u g` is invertible via `J_equiv` with `‖J_equiv.symm‖ ≤ C_J`, and the
nonlinear remainders `E k s := w k s - w₀ k - s • u k` satisfy:
- initial offset `∀ k i, |E k 0 i| ≤ η`, and
- Lipschitz bound `∀ k s t ∈ [-h, h], ∀ i, |E k s i - E k t i| ≤ lam * |s - t|`.

If `4 * C_J * lam ≤ 1 / 2` and `8 * C_J * η ≤ h`, then by Banach's fixed-point theorem
(`ContractingWith.exists_fixedPoint`) there exists a **unique** micro-adjustment
`s* ∈ [-h, h]⁴` (with sharp drift bound `‖s*‖ ≤ 8 * C_J * η`) achieving:
1. **Exact equal-load 2D force and torque equilibrium**: `∀ i : Fin 3, ∑ k, w k (s* k) i = 0`,
2. **Exact torque-gauge target**: `∑ k, g k * w k (s* k) 2 = target`. -/
theorem picket_equilibrium_contraction
    (w : Fin 4 → ℝ → Vec 3) (w₀ u : Fin 4 → Vec 3) (g : Fin 4 → ℝ) (target : ℝ)
    (hg : ∀ k, |g k| ≤ 1)
    (hw₀_eq : ∀ i : Fin 3, ∑ k : Fin 4, w₀ k i = 0)
    (hw₀_gauge : ∑ k : Fin 4, g k * w₀ k 2 = target)
    (J_equiv : Vec 4 ≃L[ℝ] Vec 4)
    (hJ : (J_equiv : Vec 4 →L[ℝ] Vec 4) = matToCLM (eqGaugeJacMat u g))
    {C_J h η lam : ℝ} (hCJ_nn : 0 ≤ C_J) (hη : 0 ≤ η) (hlam : 0 ≤ lam)
    (hCJ : ‖(J_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ C_J)
    (hE0 : ∀ k i, |w k 0 i - w₀ k i| ≤ η)
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-h) h, ∀ t ∈ Set.Icc (-h) h, ∀ i : Fin 3,
      |(w k s i - w₀ k i - s * u k i) - (w k t i - w₀ k i - t * u k i)| ≤ lam * |s - t|)
    (h_contr : 4 * C_J * lam ≤ 1 / 2)
    (h_rad : 8 * C_J * η ≤ h) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * C_J * η ∧
      (∀ i : Fin 3, ∑ k : Fin 4, w k (s k) i = 0) ∧
      (∑ k : Fin 4, g k * w k (s k) 2 = target) ∧
      (∀ t : Vec 4, ‖t‖ ≤ h →
        (∀ i : Fin 3, ∑ k : Fin 4, w k (t k) i = 0) →
        (∑ k : Fin 4, g k * w k (t k) 2 = target) → t = s) := by
  set ρ : ℝ := 8 * C_J * η
  have hρ_nn : 0 ≤ ρ := by positivity
  have hh_nn : 0 ≤ h := hρ_nn.trans h_rad
  let E : Fin 4 → ℝ → Vec 3 := fun k x i => w k x i - w₀ k i - x * u k i
  let F_E : (Fin 4 → Vec 3) → Vec 4 := fun v =>
    ![ ∑ k : Fin 4, v k 0,
       ∑ k : Fin 4, v k 1,
       ∑ k : Fin 4, v k 2,
       ∑ k : Fin 4, g k * v k 2 ]
  have hFE_norm : ∀ (v : Fin 4 → Vec 3) {M : ℝ}, 0 ≤ M → (∀ k i, |v k i| ≤ M) →
      ‖F_E v‖ ≤ 4 * M := by
    intro v M hM hv
    rw [norm_vec_le_iff (by positivity)]
    intro r
    fin_cases r
    · change |∑ k : Fin 4, v k 0| ≤ 4 * M
      calc |∑ k : Fin 4, v k 0| ≤ ∑ k : Fin 4, |v k 0| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ _k : Fin 4, M := Finset.sum_le_sum (fun k _ => hv k 0)
        _ = 4 * M := by norm_num
    · change |∑ k : Fin 4, v k 1| ≤ 4 * M
      calc |∑ k : Fin 4, v k 1| ≤ ∑ k : Fin 4, |v k 1| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ _k : Fin 4, M := Finset.sum_le_sum (fun k _ => hv k 1)
        _ = 4 * M := by norm_num
    · change |∑ k : Fin 4, v k 2| ≤ 4 * M
      calc |∑ k : Fin 4, v k 2| ≤ ∑ k : Fin 4, |v k 2| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ _k : Fin 4, M := Finset.sum_le_sum (fun k _ => hv k 2)
        _ = 4 * M := by norm_num
    · change |∑ k : Fin 4, g k * v k 2| ≤ 4 * M
      calc |∑ k : Fin 4, g k * v k 2|
          ≤ ∑ k : Fin 4, |g k * v k 2| := Finset.abs_sum_le_sum_abs _ _
        _ = ∑ k : Fin 4, |g k| * |v k 2| := Finset.sum_congr rfl (fun k _ => abs_mul _ _)
        _ ≤ ∑ _k : Fin 4, 1 * M := Finset.sum_le_sum (fun k _ =>
            mul_le_mul (hg k) (hv k 2) (abs_nonneg _) (by norm_num))
        _ = 4 * M := by norm_num
  have hdecomp : ∀ s : Vec 4,
      eqGaugeMap w g target s = matToCLM (eqGaugeJacMat u g) s + F_E (fun k => E k (s k)) := by
    intro s
    ext r
    fin_cases r
    · simp only [eqGaugeMap, matToCLM_apply, Matrix.mulVec, dotProduct, eqGaugeJacMat, F_E, E,
        Pi.add_apply]
      change ∑ k : Fin 4, w k (s k) 0 =
        (∑ k : Fin 4, u k 0 * s k) + ∑ k : Fin 4, (w k (s k) 0 - w₀ k 0 - s k * u k 0)
      rw [← Finset.sum_add_distrib]
      have h0 := hw₀_eq 0
      calc ∑ k : Fin 4, w k (s k) 0 = (∑ k : Fin 4, w k (s k) 0) - (∑ k : Fin 4, w₀ k 0) := by
            rw [h0, sub_zero]
        _ = ∑ k : Fin 4, (w k (s k) 0 - w₀ k 0) := (Finset.sum_sub_distrib _ _).symm
        _ = ∑ k : Fin 4, (u k 0 * s k + (w k (s k) 0 - w₀ k 0 - s k * u k 0)) :=
            Finset.sum_congr rfl (fun k _ => by ring)
    · simp only [eqGaugeMap, matToCLM_apply, Matrix.mulVec, dotProduct, eqGaugeJacMat, F_E, E,
        Pi.add_apply]
      change ∑ k : Fin 4, w k (s k) 1 =
        (∑ k : Fin 4, u k 1 * s k) + ∑ k : Fin 4, (w k (s k) 1 - w₀ k 1 - s k * u k 1)
      rw [← Finset.sum_add_distrib]
      have h1 := hw₀_eq 1
      calc ∑ k : Fin 4, w k (s k) 1 = (∑ k : Fin 4, w k (s k) 1) - (∑ k : Fin 4, w₀ k 1) := by
            rw [h1, sub_zero]
        _ = ∑ k : Fin 4, (w k (s k) 1 - w₀ k 1) := (Finset.sum_sub_distrib _ _).symm
        _ = ∑ k : Fin 4, (u k 1 * s k + (w k (s k) 1 - w₀ k 1 - s k * u k 1)) :=
            Finset.sum_congr rfl (fun k _ => by ring)
    · simp only [eqGaugeMap, matToCLM_apply, Matrix.mulVec, dotProduct, eqGaugeJacMat, F_E, E,
        Pi.add_apply]
      change ∑ k : Fin 4, w k (s k) 2 =
        (∑ k : Fin 4, u k 2 * s k) + ∑ k : Fin 4, (w k (s k) 2 - w₀ k 2 - s k * u k 2)
      rw [← Finset.sum_add_distrib]
      have h2 := hw₀_eq 2
      calc ∑ k : Fin 4, w k (s k) 2 = (∑ k : Fin 4, w k (s k) 2) - (∑ k : Fin 4, w₀ k 2) := by
            rw [h2, sub_zero]
        _ = ∑ k : Fin 4, (w k (s k) 2 - w₀ k 2) := (Finset.sum_sub_distrib _ _).symm
        _ = ∑ k : Fin 4, (u k 2 * s k + (w k (s k) 2 - w₀ k 2 - s k * u k 2)) :=
            Finset.sum_congr rfl (fun k _ => by ring)
    · simp only [eqGaugeMap, matToCLM_apply, Matrix.mulVec, dotProduct, eqGaugeJacMat, F_E, E,
        Pi.add_apply]
      change (∑ k : Fin 4, g k * w k (s k) 2) - target =
        (∑ k : Fin 4, g k * u k 2 * s k) +
          ∑ k : Fin 4, g k * (w k (s k) 2 - w₀ k 2 - s k * u k 2)
      rw [← hw₀_gauge, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun k _ => by ring)
  set G : Vec 4 → Vec 4 := fun s => -(J_equiv.symm (F_E (fun k => E k (s k))))
  have hfix_iff : ∀ s : Vec 4, G s = s ↔ eqGaugeMap w g target s = 0 := by
    intro s
    constructor
    · intro hG
      have h1 : J_equiv s = -(F_E (fun k => E k (s k))) := by
        have := congrArg J_equiv hG
        simpa [G, map_neg] using this.symm
      have h2 : matToCLM (eqGaugeJacMat u g) s = -(F_E (fun k => E k (s k))) := by
        have : (J_equiv : Vec 4 →L[ℝ] Vec 4) s = matToCLM (eqGaugeJacMat u g) s := by rw [hJ]
        exact this.symm.trans h1
      rw [hdecomp s, h2, neg_add_cancel]
    · intro hF
      rw [hdecomp s] at hF
      have h1 : F_E (fun k => E k (s k)) = -(J_equiv s) := by
        have : J_equiv s = matToCLM (eqGaugeJacMat u g) s := by
          change (J_equiv : Vec 4 →L[ℝ] Vec 4) s = _; rw [hJ]
        rw [this]
        exact eq_neg_of_add_eq_zero_right hF
      simp [G, h1, map_neg]
  have hFE_sub : ∀ s t : Vec 4,
      F_E (fun k => E k (s k)) - F_E (fun k => E k (t k)) =
        F_E (fun k i => E k (s k) i - E k (t k) i) := by
    intro s t
    ext r
    fin_cases r
    · change (∑ k : Fin 4, E k (s k) 0) - (∑ k : Fin 4, E k (t k) 0) =
        ∑ k : Fin 4, (E k (s k) 0 - E k (t k) 0)
      exact (Finset.sum_sub_distrib _ _).symm
    · change (∑ k : Fin 4, E k (s k) 1) - (∑ k : Fin 4, E k (t k) 1) =
        ∑ k : Fin 4, (E k (s k) 1 - E k (t k) 1)
      exact (Finset.sum_sub_distrib _ _).symm
    · change (∑ k : Fin 4, E k (s k) 2) - (∑ k : Fin 4, E k (t k) 2) =
        ∑ k : Fin 4, (E k (s k) 2 - E k (t k) 2)
      exact (Finset.sum_sub_distrib _ _).symm
    · change (∑ k : Fin 4, g k * E k (s k) 2) - (∑ k : Fin 4, g k * E k (t k) 2) =
        ∑ k : Fin 4, g k * (E k (s k) 2 - E k (t k) 2)
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun k _ => by ring)
  have hG_lip : ∀ s t : Vec 4, ‖s‖ ≤ h → ‖t‖ ≤ h →
      ‖G s - G t‖ ≤ (1 / 2 : ℝ) * ‖s - t‖ := by
    intro s t hs ht
    have hsub : G s - G t = -(J_equiv.symm (F_E (fun k i => E k (s k) i - E k (t k) i))) := by
      simp only [G]
      rw [← hFE_sub s t, map_sub]
      abel
    rw [hsub, norm_neg]
    have hcoord : ∀ k i, |E k (s k) i - E k (t k) i| ≤ lam * ‖s - t‖ := by
      intro k i
      have hsk : s k ∈ Set.Icc (-h) h := abs_le.1 ((norm_vec_le_iff hh_nn).1 hs k)
      have htk : t k ∈ Set.Icc (-h) h := abs_le.1 ((norm_vec_le_iff hh_nn).1 ht k)
      have hst : |s k - t k| ≤ ‖s - t‖ := by
        simpa [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (s - t) k
      exact (hELip k (s k) hsk (t k) htk i).trans (mul_le_mul_of_nonneg_left hst hlam)
    have hFb := hFE_norm (fun k i => E k (s k) i - E k (t k) i) (by positivity) hcoord
    calc ‖J_equiv.symm (F_E (fun k i => E k (s k) i - E k (t k) i))‖
        ≤ ‖(J_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ * ‖F_E (fun k i => E k (s k) i - E k (t k) i)‖ :=
          ContinuousLinearMap.le_opNorm _ _
      _ ≤ C_J * (4 * (lam * ‖s - t‖)) := mul_le_mul hCJ hFb (norm_nonneg _) hCJ_nn
      _ = (4 * C_J * lam) * ‖s - t‖ := by ring
      _ ≤ (1 / 2 : ℝ) * ‖s - t‖ := mul_le_mul_of_nonneg_right h_contr (norm_nonneg _)
  have hG0 : ‖G 0‖ ≤ ρ / 2 := by
    simp only [G, norm_neg]
    have hFb := hFE_norm (fun k => E k 0) hη (fun k i => by simpa [E] using hE0 k i)
    calc ‖J_equiv.symm (F_E (fun k => E k 0))‖
        ≤ ‖(J_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ * ‖F_E (fun k => E k 0)‖ :=
          ContinuousLinearMap.le_opNorm _ _
      _ ≤ C_J * (4 * η) := mul_le_mul hCJ hFb (norm_nonneg _) hCJ_nn
      _ = ρ / 2 := by ring
  have hG_mem : ∀ s : Vec 4, ‖s‖ ≤ ρ → ‖G s‖ ≤ ρ := by
    intro s hs
    have h0 : ‖(0 : Vec 4)‖ ≤ h := by simpa using hh_nn
    have hdiff := hG_lip s 0 (hs.trans h_rad) h0
    simp only [sub_zero] at hdiff
    calc ‖G s‖ = ‖(G s - G 0) + G 0‖ := by abel_nf
      _ ≤ ‖G s - G 0‖ + ‖G 0‖ := norm_add_le _ _
      _ ≤ (1 / 2 : ℝ) * ‖s‖ + ρ / 2 := add_le_add hdiff hG0
      _ ≤ (1 / 2 : ℝ) * ρ + ρ / 2 := by linarith
      _ = ρ := by ring
  let B := Metric.closedBall (0 : Vec 4) ρ
  have : CompleteSpace B := Metric.isClosed_closedBall.completeSpace_coe
  have hB_mem : ∀ x : B, ‖x.1‖ ≤ ρ := fun x => by
    have hx : x.1 ∈ Metric.closedBall (0 : Vec 4) ρ := x.2
    rwa [Metric.mem_closedBall, dist_zero_right] at hx
  let GB : B → B := fun x =>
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
  let x0 : B := ⟨0, by
    change (0 : Vec 4) ∈ Metric.closedBall (0 : Vec 4) ρ
    simp [Metric.mem_closedBall, hρ_nn]⟩
  have : Nonempty B := ⟨x0⟩
  obtain ⟨x_star, hx_fix, _, _⟩ := hGB_contr.exists_fixedPoint x0 (edist_ne_top _ _)
  have hzero : eqGaugeMap w g target x_star.1 = 0 :=
    (hfix_iff x_star.1).1 (congrArg Subtype.val hx_fix)
  have hunpack : ∀ s : Vec 4,
      eqGaugeMap w g target s = 0 ↔
        (∀ i : Fin 3, ∑ k : Fin 4, w k (s k) i = 0) ∧
        (∑ k : Fin 4, g k * w k (s k) 2 = target) := by
    intro s
    constructor
    · intro h0
      refine ⟨fun i => ?_, ?_⟩
      · fin_cases i
        · simpa [eqGaugeMap] using congrFun h0 0
        · simpa [eqGaugeMap] using congrFun h0 1
        · simpa [eqGaugeMap] using congrFun h0 2
      · have h3 : (∑ k : Fin 4, g k * w k (s k) 2) - target = 0 := by
          simpa [eqGaugeMap] using congrFun h0 3
        exact sub_eq_zero.1 h3
    · rintro ⟨heq, hgauge⟩
      ext r
      fin_cases r
      · simpa [eqGaugeMap] using heq 0
      · simpa [eqGaugeMap] using heq 1
      · simpa [eqGaugeMap] using heq 2
      · simpa [eqGaugeMap, sub_eq_zero] using hgauge
  refine ⟨x_star.1, hB_mem x_star, ((hunpack x_star.1).1 hzero).1,
    ((hunpack x_star.1).1 hzero).2, ?_⟩
  intro t ht ht_eq ht_gauge
  have hGt : G t = t := (hfix_iff t).2 ((hunpack t).2 ⟨ht_eq, ht_gauge⟩)
  have hGx : G x_star.1 = x_star.1 := congrArg Subtype.val hx_fix
  have hdist : ‖t - x_star.1‖ ≤ (1 / 2 : ℝ) * ‖t - x_star.1‖ := by
    calc ‖t - x_star.1‖ = ‖G t - G x_star.1‖ := by rw [hGt, hGx]
      _ ≤ (1 / 2 : ℝ) * ‖t - x_star.1‖ := hG_lip t x_star.1 ht ((hB_mem x_star).trans h_rad)
  have hnorm0 : ‖t - x_star.1‖ = 0 := le_antisymm (by linarith) (norm_nonneg _)
  exact sub_eq_zero.1 (norm_eq_zero.1 hnorm0)

/-- Concrete exact-rational instantiation of `picket_equilibrium_contraction` around the
Walsh–Hadamard `(12/13, 5/13)` knurled-shaft nominal wrenches `w₀ = whWrench (12/13) (5/13)`
with alternating gauge `g = (1, -1, 1, -1)`, target `20/13`, exact inverse norm `C_J = 1`,
`h = 1/10`, `η = 1/100`, `lam = 1/8`. Demonstrates non-vacuity and full-cube uniqueness. -/
theorem benchmark2_picket_equilibrium_instantiation
    (w : Fin 4 → ℝ → Vec 3)
    (hE0 : ∀ k i, |w k 0 i - whWrench (12 / 13) (5 / 13) k i| ≤ (1 / 100 : ℝ))
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-(1 / 10 : ℝ)) (1 / 10),
      ∀ t ∈ Set.Icc (-(1 / 10 : ℝ)) (1 / 10), ∀ i : Fin 3,
      |(w k s i - whWrench (12 / 13) (5 / 13) k i -
          s * (![ ![1, 0, 1], ![0, 1, -1], ![-1, 0, 1], ![0, -1, -1] ] : Fin 4 → Vec 3) k i) -
       (w k t i - whWrench (12 / 13) (5 / 13) k i -
          t * (![ ![1, 0, 1], ![0, 1, -1], ![-1, 0, 1], ![0, -1, -1] ] : Fin 4 → Vec 3) k i)| ≤
        (1 / 8 : ℝ) * |s - t|) :
    ∃ s : Vec 4, ‖s‖ ≤ (2 / 25 : ℝ) ∧
      (∀ i : Fin 3, ∑ k : Fin 4, w k (s k) i = 0) ∧
      (∑ k : Fin 4, (![1, -1, 1, -1] : Fin 4 → ℝ) k * w k (s k) 2 = (20 / 13 : ℝ)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ (1 / 10 : ℝ) →
        (∀ i : Fin 3, ∑ k : Fin 4, w k (t k) i = 0) →
        (∑ k : Fin 4, (![1, -1, 1, -1] : Fin 4 → ℝ) k * w k (t k) 2 = (20 / 13 : ℝ)) →
        t = s) := by
  let u : Fin 4 → Vec 3 := ![ ![1, 0, 1], ![0, 1, -1], ![-1, 0, 1], ![0, -1, -1] ]
  let g : Fin 4 → ℝ := ![1, -1, 1, -1]
  let B : Matrix (Fin 4) (Fin 4) ℝ :=
    !![  1 / 2,      0,  1 / 4, 1 / 4;
             0,  1 / 2, -1 / 4, 1 / 4;
        -1 / 2,      0,  1 / 4, 1 / 4;
             0, -1 / 2, -1 / 4, 1 / 4 ]
  let Jmat : Matrix (Fin 4) (Fin 4) ℝ :=
    !![ 1,  0, -1,  0;
        0,  1,  0, -1;
        1, -1,  1, -1;
        1,  1,  1,  1 ]
  have hJ_eq : eqGaugeJacMat u g = Jmat := by
    ext i k
    refine Fin.lastCases ?_ (fun i' => ?_) i
    · simp only [eqGaugeJacMat, Fin.lastCases_last]
      fin_cases k <;> dsimp [Jmat, u, g] <;> norm_num
    · simp only [eqGaugeJacMat, Fin.lastCases_castSucc]
      fin_cases i' <;> fin_cases k <;> dsimp [Jmat, u] <;> norm_num
  have hJB : eqGaugeJacMat u g * B = 1 := by
    rw [hJ_eq]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Jmat, B, Matrix.mul_apply, Fin.sum_univ_four] <;> norm_num
  have hBJ : B * eqGaugeJacMat u g = 1 := by
    rw [hJ_eq]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Jmat, B, Matrix.mul_apply, Fin.sum_univ_four] <;> norm_num
  let J_equiv : Vec 4 ≃L[ℝ] Vec 4 := matToCLE (eqGaugeJacMat u g) B hJB hBJ
  have hJ : (J_equiv : Vec 4 →L[ℝ] Vec 4) = matToCLM (eqGaugeJacMat u g) :=
    matToCLE_toCLM _ _ hJB hBJ
  have hCJ : ‖(J_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ 1 := by
    rw [matToCLE_symm_toCLM]
    refine opNorm_matToCLM_le B (by norm_num) (fun r => ?_)
    fin_cases r <;> simp [B, Fin.sum_univ_four] <;> norm_num
  have hg : ∀ k, |g k| ≤ 1 := fun k => by fin_cases k <;> simp [g]
  have hw0_eq : ∀ i : Fin 3, ∑ k : Fin 4, whWrench (12 / 13) (5 / 13) k i = 0 := by
    intro i; fin_cases i <;> simp [whWrench, Fin.sum_univ_four]
  have hw0_gauge : ∑ k : Fin 4, g k * whWrench (12 / 13) (5 / 13) k 2 = (20 / 13 : ℝ) := by
    simp [g, whWrench, Fin.sum_univ_four]; norm_num
  have hres := picket_equilibrium_contraction w (whWrench (12 / 13) (5 / 13)) u g (20 / 13)
    hg hw0_eq hw0_gauge J_equiv hJ (C_J := 1) (h := 1 / 10) (η := 1 / 100) (lam := 1 / 8)
    (by norm_num) (by norm_num) (by norm_num) hCJ hE0 hELip (by norm_num) (by norm_num)
  obtain ⟨s, hs, heq, hgauge, huniq⟩ := hres
  exact ⟨s, by linarith, heq, hgauge, huniq⟩

end GraspCert
