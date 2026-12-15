import GraspCert.FiniteTipFilter
import GraspCert.PicketGrasp
import Mathlib.Analysis.SpecificLimits.Basic

/-!
# GraspBenchmarks: Machine-Verified 2D/3D Benchmarks & Sound Executable Rational Verifier

This module provides:
1. **Executable Sound Rational Verifier (`verifyFormClosureICR` & `verifyFormClosureICR_sound`)**:
   A computable Boolean checker over exact rational arithmetic `ℚ` proved formally sound against
   Theorem 2.1 (`icr_formClosure_stability`), plus pure kernel `decide` executions on both 2D
   4-finger and 3D 7-finger grasps (zero `native_decide`, zero floating-point rounding).
2. **Benchmark 1 (`benchmark1_2D_superWeierstrass_rough_icr` &
   `benchmark1_2D_superWeierstrass_domain_icr`)**:
   Certified 4-finger finite-tip (`R_tip = 1/2`) ICR on `[-1, 1]²` perturbed by the explicit
   infinite-series lacunary Super-Weierstrass fractal roughness profile
   `∑' n, 3^{-(n+12)} cos(2^{(n+12)²} t)` — including the end-to-end global non-penetration
   theorem directly on `superWeierstrassSquare`.
3. **Benchmark 2 (`benchmark2_knurled_shaft_breaks_circle_obstruction`)**:
   Concrete micro-knurled circular shaft (`a = 1/200`, `ω = 400`, `0.5%` groove depth) achieving
   4 pairwise-distinct frictionless point contacts with form-closure (`Q₁ ≥ 35/1024`), directly
   juxtaposed with the smooth-circle impossibility theorem (`¬ HasFormClosure` for all `m`).
4. **Benchmark 3 (`benchmark3_3D_7finger_icr` & `benchmark3_3D_7finger_rough_icr`)**:
   Explicit 3D 7-finger spatial handle on `[-1, 1]³` with exact rational `7 × 7` inverse
   (`C₀ = 2`, `lam_min = 1/12`, `Q₁ ≥ 1/96`), certified 3D position/normal ICR
   (`δ_p = 1/5000`, `δ_n = 1/2500`), and certified 3D finite-tip rough-surface ICR
   (`R_tip = 1/2`, `η = 10⁻⁸`, local supporting cap `R₀ = 1`).
5. **Benchmark 4 (`benchmark4a_2D_3finger_coulomb_icr`, `benchmark4b_3D_4finger_coulomb_icr`, &
   `benchmark4b_3D_4finger_rough_coulomb_icr`)**:
   Concrete 2D 3-finger (`C₀ = 13/8`, `Q₁ ≥ 3/104`) and 3D **4-finger** (`C₀ = 13/4`,
   `Q₁ ≥ 5/936`, coplanar equatorial positions with disphenoidal tilted normals) grasps certified
   under exact quadratic Coulomb friction cones for all `μ ≥ 1/2`, plus the 3D **4-finger**
   finite-tip rough/fractal Coulomb force-closure theorem (`R_tip = 1/2`, `η = 10⁻¹⁰`).
-/

namespace GraspCert

/-! ### Part 1: Executable Sound Rational ICR Certificate Verifier -/

/-- Rational `(d + 1) × (d + 1)` augmented wrench matrix. -/
def augWrenchMatQ {d : ℕ} (w : Fin (d + 1) → Fin d → ℚ) :
    Matrix (Fin (d + 1)) (Fin (d + 1)) ℚ :=
  fun i j => Fin.lastCases (1 : ℚ) (fun i' => w j i') i

/-- Rational planar wrench helper. -/
def wrench2DQ (p n : ℚ × ℚ) : Fin 3 → ℚ :=
  ![n.1, n.2, p.1 * n.2 - p.2 * n.1]

/-- Rational spatial wrench helper. -/
def wrench3DQ (p n : Fin 3 → ℚ) : Fin 6 → ℚ :=
  ![n 0, n 1, n 2,
    p 1 * n 2 - p 2 * n 1,
    p 2 * n 0 - p 0 * n 2,
    p 0 * n 1 - p 1 * n 0]

/-- Rational 2D friction-cone ray helper. -/
def coneRay2DQ (n : ℚ × ℚ) (s μ : ℚ) : ℚ × ℚ :=
  (n.1 - s * μ * n.2, n.2 + s * μ * n.1)

/-- Rational 3D friction-cone ray helper. -/
def coneRay3DQ (n t : Fin 3 → ℚ) (μ : ℚ) : Fin 3 → ℚ :=
  fun k => n k + μ * (t k - (∑ m : Fin 3, t m * n m) * n k)

/-- Cast a rational matrix to a real matrix entrywise. -/
def matQToR {N : ℕ} (A : Matrix (Fin N) (Fin N) ℚ) : Matrix (Fin N) (Fin N) ℝ :=
  fun i j => (A i j : ℝ)

lemma augWrenchMatQ_cast {d : ℕ} (w : Fin (d + 1) → Fin d → ℚ) :
    matQToR (augWrenchMatQ w) = augWrenchMat (fun j i => (w j i : ℝ)) := by
  ext i j
  refine Fin.lastCases ?_ ?_ i
  · simp [matQToR, augWrenchMatQ, augWrenchMat]
  · intro i'; simp [matQToR, augWrenchMatQ, augWrenchMat]

lemma matQToR_mul_eq_one {N : ℕ} {A B : Matrix (Fin N) (Fin N) ℚ} (h : A * B = 1) :
    matQToR A * matQToR B = 1 := by
  ext i j
  have hij := congrFun (congrFun h i) j
  simp only [Matrix.mul_apply, Matrix.one_apply] at hij ⊢
  have hcast := congrArg (Rat.cast (K := ℝ)) hij
  rw [Rat.cast_sum] at hcast
  simp only [Rat.cast_mul, matQToR] at hcast ⊢
  by_cases hEq : i = j <;> simp [hEq] at hcast ⊢ <;> exact hcast

lemma matQToR_rowSum_le {N : ℕ} {B : Matrix (Fin N) (Fin N) ℚ} {C : ℚ}
    (h : ∀ j, ∑ k : Fin N, |B j k| ≤ C) (j : Fin N) :
    ∑ k : Fin N, |matQToR B j k| ≤ (C : ℝ) := by
  have hcast : ((∑ k : Fin N, |B j k| : ℚ) : ℝ) ≤ (C : ℝ) := by exact_mod_cast h j
  rw [Rat.cast_sum] at hcast
  simpa [matQToR, Rat.cast_abs] using hcast

lemma wrench2DQ_cast (p n : ℚ × ℚ) :
    (fun i => (wrench2DQ p n i : ℝ)) = wrench2D (p.1, p.2) (n.1, n.2) := by
  ext i
  fin_cases i <;> simp [wrench2DQ, wrench2D]

lemma wrench3DQ_cast (p n : Fin 3 → ℚ) :
    (fun i => (wrench3DQ p n i : ℝ)) = wrench3D (fun k => (p k : ℝ)) (fun k => (n k : ℝ)) := by
  ext i
  fin_cases i <;> simp [wrench3DQ, wrench3D]

lemma coneRay2DQ_cast (n : ℚ × ℚ) (s μ : ℚ) :
    (((coneRay2DQ n s μ).1 : ℝ), ((coneRay2DQ n s μ).2 : ℝ)) =
      (coneRay2D ((n.1 : ℝ), (n.2 : ℝ)) (s : ℝ) (μ : ℝ) : Pt2) := by
  ext <;> simp [coneRay2DQ, coneRay2D]

lemma coneRay3DQ_cast (n t : Fin 3 → ℚ) (μ : ℚ) :
    (fun k => (coneRay3DQ n t μ k : ℝ)) =
      coneRay3D (fun k => (n k : ℝ)) (fun k => (t k : ℝ)) (μ : ℝ) := by
  ext k
  simp [coneRay3DQ, coneRay3D, Fin.sum_univ_three]

/-- **Computable Exact-Rational ICR Certificate Checker**:
Checks all sufficient algebraic and Neumann-stability conditions of Theorem 2.1 over `ℚ`. -/
def verifyFormClosureICR {d : ℕ}
    (w₀ : Fin (d + 1) → Fin d → ℚ)
    (B₀ : Matrix (Fin (d + 1)) (Fin (d + 1)) ℚ)
    (C₀ lam_min ε : ℚ) : Bool :=
  decide (0 < C₀) &&
  decide (0 < lam_min) &&
  decide (0 ≤ ε) &&
  decide (augWrenchMatQ w₀ * B₀ = 1) &&
  decide (∀ j : Fin (d + 1), ∑ k : Fin (d + 1), |B₀ j k| ≤ C₀) &&
  decide (∀ j : Fin (d + 1), lam_min ≤ B₀ j (Fin.last d)) &&
  decide (((d + 1 : ℕ) : ℚ) * C₀ * ε ≤ 1 / 2) &&
  decide (2 * C₀ ^ 2 * (((d + 1 : ℕ) : ℚ) * ε) ≤ lam_min / 2)

/-- **Soundness Theorem for `verifyFormClosureICR`**:
Whenever the executable rational checker returns `true`, EVERY real wrench tuple `w` within
coordinatewise tolerance `ε` of `w₀` is mathematically guaranteed to achieve strict form-closure
and Ferrari–Canny quality `Q₁ ≥ lam_min / (4 * C₀)` (both `ℓ∞` and Euclidean `ℓ²`). -/
theorem verifyFormClosureICR_sound {d : ℕ}
    (w₀ : Fin (d + 1) → Fin d → ℚ)
    (B₀ : Matrix (Fin (d + 1)) (Fin (d + 1)) ℚ)
    (C₀ lam_min ε : ℚ)
    (hcert : verifyFormClosureICR w₀ B₀ C₀ lam_min ε = true)
    (w : Fin (d + 1) → Vec d)
    (hw : ∀ j i, |w j i - (w₀ j i : ℝ)| ≤ (ε : ℝ)) :
    HasQualityQ1 w ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasQualityQ1_L2 w ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasFormClosure w := by
  unfold verifyFormClosureICR at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨⟨⟨⟨hC₀, hlam_pos⟩, hε⟩, hWB⟩, hnorm⟩, hlam⟩, hneum⟩, hbary⟩
  have hWB_R : augWrenchMat (fun j i => (w₀ j i : ℝ)) * matQToR B₀ = 1 := by
    rw [← augWrenchMatQ_cast]
    exact matQToR_mul_eq_one hWB
  have hC₀_R : (0 : ℝ) < (C₀ : ℝ) := by exact_mod_cast hC₀
  have hlam_R : (0 : ℝ) < (lam_min : ℝ) := by exact_mod_cast hlam_pos
  have hε_R : (0 : ℝ) ≤ (ε : ℝ) := by exact_mod_cast hε
  have hnorm_R : ∀ j, ∑ k, |matQToR B₀ j k| ≤ (C₀ : ℝ) := matQToR_rowSum_le hnorm
  have hlam₀_R : ∀ j, (lam_min : ℝ) ≤ matQToR B₀ j (Fin.last d) := fun j => by
    change (lam_min : ℝ) ≤ (B₀ j (Fin.last d) : ℝ)
    exact_mod_cast hlam j
  have hneum_R : ((d + 1 : ℕ) : ℝ) * (C₀ : ℝ) * (ε : ℝ) ≤ 1 / 2 := by
    have := (Rat.cast_le (K := ℝ)).2 hneum
    simpa using this
  have hbary_R : 2 * (C₀ : ℝ) ^ 2 * (((d + 1 : ℕ) : ℝ) * (ε : ℝ)) ≤ (lam_min : ℝ) / 2 := by
    have := (Rat.cast_le (K := ℝ)).2 hbary
    simpa using this
  exact (icr_formClosure_stability (fun j i => (w₀ j i : ℝ)) (matQToR B₀) hWB_R
    hC₀_R hlam_R hε_R hnorm_R hlam₀_R hneum_R hbary_R w hw).2

/-! ### Part 2: Benchmark 1 — 2D Nowhere-Differentiable Super-Weierstrass Fractal Object -/

/-- Nominal 2D 4-finger asymmetric-offset contact positions on `[-1, 1]²`. -/
def bm1_p0Q : Fin 4 → ℚ × ℚ :=
  ![ (1, 1 / 2), (1 / 2, 1), (-1, -1 / 2), (-1 / 2, -1) ]

/-- Nominal 2D 4-finger inward unit normals. -/
def bm1_n0Q : Fin 4 → ℚ × ℚ :=
  ![ (-1, 0), (0, -1), (1, 0), (0, 1) ]

/-- Exact rational `4 × 4` inverse of the nominal Benchmark 1 augmented wrench matrix
(`C₀ = 5/4`, `lam_min = 1/4`, `Q₁ = 1/20`). -/
def bm1_B0Q : Matrix (Fin 4) (Fin 4) ℚ :=
  !![ -1 / 2,      0,  1 / 2, 1 / 4;
           0, -1 / 2, -1 / 2, 1 / 4;
       1 / 2,      0,  1 / 2, 1 / 4;
           0,  1 / 2, -1 / 2, 1 / 4 ]

/-- Pure kernel verification of Benchmark 1 via the executable rational checker (`ε = 1/100`). -/
theorem bm1_cert_valid :
    verifyFormClosureICR (fun j => wrench2DQ (bm1_p0Q j) (bm1_n0Q j))
      bm1_B0Q (5 / 4) (1 / 4) (1 / 100) = true := by
  decide +kernel

/-- Lacunary Super-Weierstrass fractal roughness profile
`W(t) = ∑_{n=0}^∞ 3^{-(n+12)} cos(2^{(n+12)²} t)`. -/
noncomputable def superWeierstrass (t : ℝ) : ℝ :=
  ∑' n : ℕ, ((1 : ℝ) / 3) ^ (n + 12) * Real.cos ((2 : ℝ) ^ ((n + 12) ^ 2) * t)

/-- Uniform Hausdorff amplitude bound `|superWeierstrass t| ≤ 1 / 350000`. -/
theorem superWeierstrass_abs_le (t : ℝ) : |superWeierstrass t| ≤ 1 / 350000 := by
  unfold superWeierstrass
  have hgeom_sum : Summable (fun n : ℕ => ((1 : ℝ) / 3) ^ (n + 12)) := by
    have h1 : Summable (fun n : ℕ => ((1 : ℝ) / 3) ^ n) :=
      summable_geometric_of_lt_one (by norm_num) (by norm_num)
    have h2 : (fun n : ℕ => ((1 : ℝ) / 3) ^ (n + 12)) =
        (fun n : ℕ => ((1 : ℝ) / 3) ^ 12 * ((1 : ℝ) / 3) ^ n) := by
      ext n; rw [pow_add, mul_comm]
    rw [h2]
    exact h1.mul_left _
  have hterm_le : ∀ n : ℕ,
      ‖((1 : ℝ) / 3) ^ (n + 12) * Real.cos ((2 : ℝ) ^ ((n + 12) ^ 2) * t)‖ ≤
        ((1 : ℝ) / 3) ^ (n + 12) := by
    intro n
    rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (by positivity)]
    have hcos : |Real.cos ((2 : ℝ) ^ ((n + 12) ^ 2) * t)| ≤ 1 := Real.abs_cos_le_one _
    nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 3) (n + 12)]
  have hnorm_summ : Summable
      (fun n : ℕ => ‖((1 : ℝ) / 3) ^ (n + 12) * Real.cos ((2 : ℝ) ^ ((n + 12) ^ 2) * t)‖) :=
    hgeom_sum.of_nonneg_of_le (fun _ => norm_nonneg _) hterm_le
  have hnorm_le : |∑' n : ℕ, ((1 : ℝ) / 3) ^ (n + 12) * Real.cos ((2 : ℝ) ^ ((n + 12) ^ 2) * t)| ≤
      ∑' n : ℕ, ((1 : ℝ) / 3) ^ (n + 12) := by
    calc |∑' n : ℕ, ((1 : ℝ) / 3) ^ (n + 12) * Real.cos ((2 : ℝ) ^ ((n + 12) ^ 2) * t)|
        = ‖∑' n : ℕ, ((1 : ℝ) / 3) ^ (n + 12) * Real.cos ((2 : ℝ) ^ ((n + 12) ^ 2) * t)‖ :=
          (Real.norm_eq_abs _).symm
      _ ≤ ∑' n : ℕ, ‖((1 : ℝ) / 3) ^ (n + 12) * Real.cos ((2 : ℝ) ^ ((n + 12) ^ 2) * t)‖ :=
          norm_tsum_le_tsum_norm hnorm_summ
      _ ≤ ∑' n : ℕ, ((1 : ℝ) / 3) ^ (n + 12) :=
          hnorm_summ.tsum_le_tsum hterm_le hgeom_sum
  have htsum_eq : ∑' n : ℕ, ((1 : ℝ) / 3) ^ (n + 12) = (3 : ℝ) / 2 * ((1 : ℝ) / 3) ^ 12 := by
    have h2 : (fun n : ℕ => ((1 : ℝ) / 3) ^ (n + 12)) =
        (fun n : ℕ => ((1 : ℝ) / 3) ^ 12 * ((1 : ℝ) / 3) ^ n) := by
      ext n; rw [pow_add, mul_comm]
    rw [h2, tsum_mul_left, tsum_geometric_of_lt_one (by norm_num) (by norm_num)]
    ring
  rw [htsum_eq] at hnorm_le
  have hnum : (3 : ℝ) / 2 * ((1 : ℝ) / 3) ^ 12 ≤ 1 / 350000 := by norm_num
  exact hnorm_le.trans hnum

/-- **Benchmark 1 (2D Super-Weierstrass Fractal Finite-Tip ICR)**:
For a prosthetic fingertip of radius `R_tip = 1/2` contacting ANY rough/fractal 2D object
within Hausdorff distance `η = 1/350000` (which strictly bounds `|superWeierstrass t|` for all `t`)
of the nominal Benchmark 1 body (`R₀ = 1`, positioning tolerance `δ_p = 1/1000`, outer curvature
excess `β = δ_p² / (2 R₀) = 1/2000000`), the proximal contact wrenches achieve certified
form-closure and Ferrari–Canny quality `Q₁ ≥ 1 / 20`. -/
theorem benchmark1_2D_superWeierstrass_rough_icr
    (p c : Fin 4 → Pt2)
    (hcp : ∀ j, eucNorm (fun i => pt2ToFin2 (c j) i - pt2ToFin2 (p j) i) = 1 / 2)
    (hco : ∀ j, (1 / 2 : ℝ) + 1 - 1 / 350000 ≤
      eucNorm (fun i => pt2ToFin2 (c j) i -
        (pt2ToFin2 ((bm1_p0Q j).1, (bm1_p0Q j).2) i +
          1 * pt2ToFin2 ((bm1_n0Q j).1, (bm1_n0Q j).2) i)))
    (hpo_lo : ∀ j, (1 : ℝ) - 1 / 350000 ≤
      eucNorm (fun i => pt2ToFin2 (p j) i -
        (pt2ToFin2 ((bm1_p0Q j).1, (bm1_p0Q j).2) i +
          1 * pt2ToFin2 ((bm1_n0Q j).1, (bm1_n0Q j).2) i)))
    (hpo_hi : ∀ j,
      eucNorm (fun i => pt2ToFin2 (p j) i -
        (pt2ToFin2 ((bm1_p0Q j).1, (bm1_p0Q j).2) i +
          1 * pt2ToFin2 ((bm1_n0Q j).1, (bm1_n0Q j).2) i)) ≤
        1 + 1 / 350000 + 1 / 2000000)
    (hdp : ∀ j, eucNorm (fun i => pt2ToFin2 (p j) i -
      pt2ToFin2 ((bm1_p0Q j).1, (bm1_p0Q j).2) i) ≤ 1 / 1000) :
    let n_eff : Fin 4 → Pt2 := fun j =>
      (((1 / 2 : ℝ)⁻¹) * ((p j).1 - (c j).1), ((1 / 2 : ℝ)⁻¹) * ((p j).2 - (c j).2))
    HasQualityQ1 (fun j => wrench2D (p j) (n_eff j)) (1 / 20) ∧
      HasQualityQ1_L2 (fun j => wrench2D (p j) (n_eff j)) (1 / 20) ∧
      HasFormClosure (fun j => wrench2D (p j) (n_eff j)) := by
  have hWB : augWrenchMat (fun j => wrench2D ((bm1_p0Q j).1, (bm1_p0Q j).2)
      ((bm1_n0Q j).1, (bm1_n0Q j).2)) * matQToR bm1_B0Q = 1 := by
    have hq : augWrenchMatQ (fun j => wrench2DQ (bm1_p0Q j) (bm1_n0Q j)) * bm1_B0Q = 1 := by
      decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [augWrenchMatQ_cast] at hR
    have hweq : (fun j i => (wrench2DQ (bm1_p0Q j) (bm1_n0Q j) i : ℝ)) =
        (fun j => wrench2D ((bm1_p0Q j).1, (bm1_p0Q j).2) ((bm1_n0Q j).1, (bm1_n0Q j).2)) := by
      ext j i; exact congrFun (wrench2DQ_cast (bm1_p0Q j) (bm1_n0Q j)) i
    rwa [hweq] at hR
  have htip : tipNormalBound (1 / 2) 1 (1 / 350000) (1 / 2000000) (1 / 1000) ≤ 73 / 10000 := by
    unfold tipNormalBound
    have hsq : Real.sqrt ((2 * (1 / 350000 : ℝ) + 1 / 2000000) *
        (2 * (1 / 2) + 2 * 1 + 1 / 2000000) / ((1 / 2) * (1 - 1 / 350000))) ≤ 62 / 10000 := by
      rw [Real.sqrt_le_iff]
      norm_num
    have hlin : ((1 / 1000 : ℝ) + 1 / 350000 + 1 / 2000000) / (1 - 1 / 350000) ≤ 11 / 10000 := by
      norm_num
    linarith
  have hmax : max (tipNormalBound (1 / 2) 1 (1 / 350000) (1 / 2000000) (1 / 1000))
      ((6 / 5) * tipNormalBound (1 / 2) 1 (1 / 350000) (1 / 2000000) (1 / 1000) + 1 / 1000) ≤
      1 / 100 := by
    refine max_le (by linarith) (by linarith)
  have hnorm_B : ∀ j, ∑ k, |matQToR bm1_B0Q j k| ≤ (5 / 4 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm1_B0Q j k| ≤ 5 / 4 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam_B : ∀ j, (1 / 4 : ℝ) ≤ matQToR bm1_B0Q j (Fin.last 3) := by
    have hq : ∀ j : Fin 4, (1 / 4 : ℚ) ≤ bm1_B0Q j (Fin.last 3) := by decide +kernel
    intro j
    have h := (Rat.cast_le (K := ℝ)).2 (hq j)
    simpa [matQToR] using h
  have hp0 : ∀ j : Fin 4, ((bm1_p0Q j).1 : ℝ) ^ 2 + ((bm1_p0Q j).2 : ℝ) ^ 2 ≤ (6 / 5 : ℝ) ^ 2 := by
    intro j; fin_cases j <;> simp [bm1_p0Q] <;> norm_num
  have hn0 : ∀ j : Fin 4, ((bm1_n0Q j).1 : ℝ) ^ 2 + ((bm1_n0Q j).2 : ℝ) ^ 2 = 1 := by
    intro j; fin_cases j <;> simp [bm1_n0Q]
  have hres := certified_rough_icr_2D
    (fun j => ((bm1_p0Q j).1, (bm1_p0Q j).2)) (fun j => ((bm1_n0Q j).1, (bm1_n0Q j).2))
    (matQToR bm1_B0Q) hWB
    (R := 6 / 5) (C₀ := 5 / 4) (lam_min := 1 / 4) (R_tip := 1 / 2) (R₀ := 1)
    (η := 1 / 350000) (β := 1 / 2000000) (δ_p := 1 / 1000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) hp0 hn0 hnorm_B hlam_B
    (by linarith) (by linarith) p c hcp hco hpo_lo hpo_hi hdp
  have hq : ((1 : ℝ) / 4) / (4 * (5 / 4)) = 1 / 20 := by norm_num
  rw [hq] at hres
  exact hres

/-- Explicit 2D unit square `[-1, 1]²` perturbed on all four faces by the infinite lacunary
Super-Weierstrass fractal profile `superWeierstrass` (`|W(t)| ≤ 1 / 350000`). -/
def superWeierstrassSquare : Set Pt2 :=
  { q : Pt2 | |q.1| ≤ 1 + superWeierstrass q.2 ∧ |q.2| ≤ 1 + superWeierstrass q.1 }

/-- Helper: a rigid circular fingertip of radius `1/2` touching a rough face `|p_u - 1| ≤ η`,
`|p_v - 1/2| ≤ 1/1000` (`η = 1/350000`) without penetrating the inner core `[-1 + η, 1 - η]²`
necessarily satisfies `c_u ≥ 1 - η + 1/2` (it cannot wrap past the corner at `v = 1 - η`). -/
private lemma bm1_face_clearance {pu pv cu cv : ℝ}
    (hpu : |pu - 1| ≤ (1 / 350000 : ℝ))
    (hpv : |pv - 1 / 2| ≤ (1 / 1000 : ℝ))
    (hcp : (cu - pu) ^ 2 + (cv - pv) ^ 2 = (1 / 2 : ℝ) ^ 2)
    (hcore : ∀ qu qv : ℝ, |qu| ≤ 1 - (1 / 350000 : ℝ) → |qv| ≤ 1 - (1 / 350000 : ℝ) →
      (1 / 2 : ℝ) ^ 2 ≤ (cu - qu) ^ 2 + (cv - qv) ^ 2) :
    1 - (1 / 350000 : ℝ) + 1 / 2 ≤ cu := by
  have hpu' := abs_le.1 hpu
  have hpv' := abs_le.1 hpv
  have hcv_diff : |cv - pv| ≤ 1 / 2 := by
    have : |cv - pv| ^ 2 ≤ (1 / 2 : ℝ) ^ 2 := by
      rw [sq_abs]; nlinarith [sq_nonneg (cu - pu)]
    nlinarith [abs_nonneg (cv - pv)]
  have hcu_diff : |cu - pu| ≤ 1 / 2 := by
    have : |cu - pu| ^ 2 ≤ (1 / 2 : ℝ) ^ 2 := by
      rw [sq_abs]; nlinarith [sq_nonneg (cv - pv)]
    nlinarith [abs_nonneg (cu - pu)]
  have hcv_lo : -(1 - (1 / 350000 : ℝ)) ≤ cv := by linarith [(abs_le.1 hcv_diff).1]
  have hcu_lo : -(1 - (1 / 350000 : ℝ)) ≤ cu := by linarith [(abs_le.1 hcu_diff).1]
  have hone_abs : |(1 : ℝ) - 1 / 350000| ≤ 1 - 1 / 350000 := by
    rw [abs_of_nonneg (by norm_num)]
  by_cases hcv_hi : cv ≤ 1 - (1 / 350000 : ℝ)
  · have hcv_abs : |cv| ≤ 1 - (1 / 350000 : ℝ) := abs_le.2 ⟨hcv_lo, hcv_hi⟩
    by_cases hcu_hi : cu ≤ 1 - (1 / 350000 : ℝ)
    · have hbad := hcore cu cv (abs_le.2 ⟨hcu_lo, hcu_hi⟩) hcv_abs
      nlinarith
    · push Not at hcu_hi
      have hwall := hcore (1 - 1 / 350000) cv hone_abs hcv_abs
      nlinarith
  · push Not at hcv_hi
    have hcorner := hcore (1 - 1 / 350000) (1 - 1 / 350000) hone_abs hone_abs
    have hcv_ub : cv ≤ 1 / 2 + 1 / 1000 + 1 / 2 := by linarith [(abs_le.1 hcv_diff).2]
    have hdv_pos : (499 / 1000 : ℝ) - 1 / 350000 < cv - pv := by linarith
    have hcu_sq : (cu - pu) ^ 2 ≤ (1 / 2 : ℝ) ^ 2 - (499 / 1000 - 1 / 350000) ^ 2 := by
      have : ((499 / 1000 : ℝ) - 1 / 350000) ^ 2 ≤ (cv - pv) ^ 2 := by nlinarith
      linarith
    have hcu_corner :
        (cu - (1 - 1 / 350000)) ^ 2 ≤ 2 * (cu - pu) ^ 2 + 2 * (pu - (1 - 1 / 350000)) ^ 2 := by
      nlinarith [sq_nonneg ((cu - pu) - (pu - (1 - 1 / 350000)))]
    have hpu_b : (pu - (1 - (1 / 350000 : ℝ))) ^ 2 ≤ (2 / 350000 : ℝ) ^ 2 := by nlinarith
    have hcv_corner : (cv - (1 - (1 / 350000 : ℝ))) ^ 2 ≤ (1 / 1000 + 1 / 350000 : ℝ) ^ 2 := by
      nlinarith
    nlinarith

/-- **Benchmark 1b (End-to-End 2D Super-Weierstrass Fractal Domain Non-Penetration Theorem)**:
Directly links the explicit infinite series `superWeierstrass` and domain `superWeierstrassSquare`
to 4-finger frictionless form-closure and `Q₁ ≥ 1 / 20`, without abstract shell hypotheses:
if four rigid circular fingertips `B_{1/2}(c j)` are globally non-penetrating on
`superWeierstrassSquare` and touch the four fractal faces within `δ_p = 1/1000` of `bm1_p0Q`,
then the proximal inward contact wrenches achieve strict form-closure and `Q₁ ≥ 1 / 20`
(automatically justifying the local `R₀ = 1` supporting cap even though the full disk `B_1(o₀)`
extends beyond `[-1, 1]²`). -/
theorem benchmark1_2D_superWeierstrass_domain_icr
    (p c : Fin 4 → Pt2)
    (hcp : ∀ j, eucNorm (fun i => pt2ToFin2 (c j) i - pt2ToFin2 (p j) i) = 1 / 2)
    (hnonpen : ∀ j, ∀ q ∈ superWeierstrassSquare,
      (1 / 2 : ℝ) ≤ eucNorm (fun i => pt2ToFin2 (c j) i - pt2ToFin2 q i))
    (hface0 : (p 0).1 = 1 + superWeierstrass (p 0).2)
    (hface1 : (p 1).2 = 1 + superWeierstrass (p 1).1)
    (hface2 : (p 2).1 = -(1 + superWeierstrass (p 2).2))
    (hface3 : (p 3).2 = -(1 + superWeierstrass (p 3).1))
    (hdp : ∀ j, eucNorm (fun i => pt2ToFin2 (p j) i -
      pt2ToFin2 ((bm1_p0Q j).1, (bm1_p0Q j).2) i) ≤ 1 / 1000) :
    let n_eff : Fin 4 → Pt2 := fun j =>
      (((1 / 2 : ℝ)⁻¹) * ((p j).1 - (c j).1), ((1 / 2 : ℝ)⁻¹) * ((p j).2 - (c j).2))
    HasQualityQ1 (fun j => wrench2D (p j) (n_eff j)) (1 / 20) ∧
      HasQualityQ1_L2 (fun j => wrench2D (p j) (n_eff j)) (1 / 20) ∧
      HasFormClosure (fun j => wrench2D (p j) (n_eff j)) := by
  have hcore_mem : ∀ q : Pt2, |q.1| ≤ 1 - 1 / 350000 → |q.2| ≤ 1 - 1 / 350000 →
      q ∈ superWeierstrassSquare := by
    intro q hq1 hq2
    exact ⟨by linarith [(abs_le.1 (superWeierstrass_abs_le q.2)).1],
           by linarith [(abs_le.1 (superWeierstrass_abs_le q.1)).1]⟩
  have hcore_sq : ∀ j (q : Pt2), |q.1| ≤ 1 - 1 / 350000 → |q.2| ≤ 1 - 1 / 350000 →
      (1 / 2 : ℝ) ^ 2 ≤ ((c j).1 - q.1) ^ 2 + ((c j).2 - q.2) ^ 2 := by
    intro j q hq1 hq2
    have h := hnonpen j q (hcore_mem q hq1 hq2)
    have hsq : (1 / 2 : ℝ) ^ 2 ≤ (eucNorm (fun i => pt2ToFin2 (c j) i - pt2ToFin2 q i)) ^ 2 :=
      pow_le_pow_left₀ (by norm_num) h 2
    rw [eucNorm_sq] at hsq
    simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using hsq
  have hcp_sq : ∀ j, ((c j).1 - (p j).1) ^ 2 + ((c j).2 - (p j).2) ^ 2 = (1 / 2 : ℝ) ^ 2 := by
    intro j
    have h := congrArg (fun x => x ^ 2) (hcp j)
    rw [eucNorm_sq] at h
    simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using h
  have hdp_sq : ∀ j, ((p j).1 - (bm1_p0Q j).1) ^ 2 + ((p j).2 - (bm1_p0Q j).2) ^ 2 ≤
      (1 / 1000 : ℝ) ^ 2 := by
    intro j
    have h := (eucNorm_le_iff (by norm_num : (0 : ℝ) ≤ 1 / 1000)).1 (hdp j)
    simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using h
  have hn0 : ∀ j, eucNormSq (pt2ToFin2 (((bm1_n0Q j).1 : ℝ), ((bm1_n0Q j).2 : ℝ))) = 1 := by
    intro j; fin_cases j <;> simp [eucNormSq_pt2, bm1_n0Q]
  have hdot_p : ∀ j, |eucDot
      (fun i => pt2ToFin2 (p j) i - pt2ToFin2 (((bm1_p0Q j).1 : ℝ), ((bm1_p0Q j).2 : ℝ)) i)
      (fun i => -pt2ToFin2 (((bm1_n0Q j).1 : ℝ), ((bm1_n0Q j).2 : ℝ)) i)| ≤ 1 / 350000 := by
    intro j
    fin_cases j
    · have h := superWeierstrass_abs_le (p 0).2
      have heq : eucDot
          (fun i => pt2ToFin2 (p 0) i - pt2ToFin2 (((bm1_p0Q 0).1 : ℝ), ((bm1_p0Q 0).2 : ℝ)) i)
          (fun i => -pt2ToFin2 (((bm1_n0Q 0).1 : ℝ), ((bm1_n0Q 0).2 : ℝ)) i) =
          superWeierstrass (p 0).2 := by
        simp [eucDot, Fin.sum_univ_two, pt2ToFin2, bm1_p0Q, bm1_n0Q, hface0]
      exact (congrArg abs heq).symm ▸ h
    · have h := superWeierstrass_abs_le (p 1).1
      have heq : eucDot
          (fun i => pt2ToFin2 (p 1) i - pt2ToFin2 (((bm1_p0Q 1).1 : ℝ), ((bm1_p0Q 1).2 : ℝ)) i)
          (fun i => -pt2ToFin2 (((bm1_n0Q 1).1 : ℝ), ((bm1_n0Q 1).2 : ℝ)) i) =
          superWeierstrass (p 1).1 := by
        simp [eucDot, Fin.sum_univ_two, pt2ToFin2, bm1_p0Q, bm1_n0Q, hface1]
      exact (congrArg abs heq).symm ▸ h
    · have h := superWeierstrass_abs_le (p 2).2
      have heq : eucDot
          (fun i => pt2ToFin2 (p 2) i - pt2ToFin2 (((bm1_p0Q 2).1 : ℝ), ((bm1_p0Q 2).2 : ℝ)) i)
          (fun i => -pt2ToFin2 (((bm1_n0Q 2).1 : ℝ), ((bm1_n0Q 2).2 : ℝ)) i) =
          superWeierstrass (p 2).2 := by
        simp [eucDot, Fin.sum_univ_two, pt2ToFin2, bm1_p0Q, bm1_n0Q]; linarith [hface2]
      exact (congrArg abs heq).symm ▸ h
    · have h := superWeierstrass_abs_le (p 3).1
      have heq : eucDot
          (fun i => pt2ToFin2 (p 3) i - pt2ToFin2 (((bm1_p0Q 3).1 : ℝ), ((bm1_p0Q 3).2 : ℝ)) i)
          (fun i => -pt2ToFin2 (((bm1_n0Q 3).1 : ℝ), ((bm1_n0Q 3).2 : ℝ)) i) =
          superWeierstrass (p 3).1 := by
        simp [eucDot, Fin.sum_univ_two, pt2ToFin2, bm1_p0Q, bm1_n0Q]; linarith [hface3]
      exact (congrArg abs heq).symm ▸ h
  have hdot_c : ∀ j, (1 / 2 : ℝ) - 1 / 350000 ≤ eucDot
      (fun i => pt2ToFin2 (c j) i - pt2ToFin2 (((bm1_p0Q j).1 : ℝ), ((bm1_p0Q j).2 : ℝ)) i)
      (fun i => -pt2ToFin2 (((bm1_n0Q j).1 : ℝ), ((bm1_n0Q j).2 : ℝ)) i) := by
    intro j
    fin_cases j
    · have hd := hdp_sq 0; simp [bm1_p0Q] at hd
      have hpv : |(p 0).2 - 1 / 2| ≤ 1 / 1000 := by
        have : |(p 0).2 - 1 / 2| ^ 2 ≤ (1 / 1000 : ℝ) ^ 2 := by
          rw [sq_abs]; nlinarith [sq_nonneg ((p 0).1 - 1)]
        nlinarith [abs_nonneg ((p 0).2 - 1 / 2)]
      have hpu : |(p 0).1 - 1| ≤ 1 / 350000 := by
        simpa [hface0] using superWeierstrass_abs_le (p 0).2
      have hcl := bm1_face_clearance (pu := (p 0).1) (pv := (p 0).2) (cu := (c 0).1) (cv := (c 0).2)
        hpu hpv (hcp_sq 0) (fun qu qv h1 h2 => hcore_sq 0 (qu, qv) h1 h2)
      change (1 / 2 : ℝ) - 1 / 350000 ≤
        eucDot (fun i => pt2ToFin2 (c 0) i - pt2ToFin2 (((bm1_p0Q 0).1 : ℝ), ((bm1_p0Q 0).2 : ℝ)) i)
          (fun i => -pt2ToFin2 (((bm1_n0Q 0).1 : ℝ), ((bm1_n0Q 0).2 : ℝ)) i)
      simp [eucDot, Fin.sum_univ_two, pt2ToFin2, bm1_p0Q, bm1_n0Q]; linarith
    · have hd := hdp_sq 1; simp [bm1_p0Q] at hd
      have hpv : |(p 1).1 - 1 / 2| ≤ 1 / 1000 := by
        have : |(p 1).1 - 1 / 2| ^ 2 ≤ (1 / 1000 : ℝ) ^ 2 := by
          rw [sq_abs]; nlinarith [sq_nonneg ((p 1).2 - 1)]
        nlinarith [abs_nonneg ((p 1).1 - 1 / 2)]
      have hpu : |(p 1).2 - 1| ≤ 1 / 350000 := by
        simpa [hface1] using superWeierstrass_abs_le (p 1).1
      have hcl := bm1_face_clearance (pu := (p 1).2) (pv := (p 1).1) (cu := (c 1).2) (cv := (c 1).1)
        hpu hpv (by linarith [hcp_sq 1])
        (fun qu qv h1 h2 => by linarith [hcore_sq 1 (qv, qu) h2 h1])
      change (1 / 2 : ℝ) - 1 / 350000 ≤
        eucDot (fun i => pt2ToFin2 (c 1) i - pt2ToFin2 (((bm1_p0Q 1).1 : ℝ), ((bm1_p0Q 1).2 : ℝ)) i)
          (fun i => -pt2ToFin2 (((bm1_n0Q 1).1 : ℝ), ((bm1_n0Q 1).2 : ℝ)) i)
      simp [eucDot, Fin.sum_univ_two, pt2ToFin2, bm1_p0Q, bm1_n0Q]; linarith
    · have hd := hdp_sq 2; simp [bm1_p0Q] at hd
      have hpv : |-(p 2).2 - 1 / 2| ≤ 1 / 1000 := by
        have : |-(p 2).2 - 1 / 2| ^ 2 ≤ (1 / 1000 : ℝ) ^ 2 := by
          rw [sq_abs]; nlinarith [sq_nonneg ((p 2).1 + 1)]
        nlinarith [abs_nonneg (-(p 2).2 - 1 / 2)]
      have hpu : |-(p 2).1 - 1| ≤ 1 / 350000 := by
        have : -(p 2).1 - 1 = superWeierstrass (p 2).2 := by linarith [hface2]
        rw [this]; exact superWeierstrass_abs_le (p 2).2
      have hcl := bm1_face_clearance (pu := -(p 2).1) (pv := -(p 2).2) (cu := -(c 2).1) (cv := -(c 2).2)
        hpu hpv (by nlinarith [hcp_sq 2])
        (fun qu qv h1 h2 => by
          have := hcore_sq 2 (-qu, -qv) (by simpa using h1) (by simpa using h2)
          nlinarith)
      change (1 / 2 : ℝ) - 1 / 350000 ≤
        eucDot (fun i => pt2ToFin2 (c 2) i - pt2ToFin2 (((bm1_p0Q 2).1 : ℝ), ((bm1_p0Q 2).2 : ℝ)) i)
          (fun i => -pt2ToFin2 (((bm1_n0Q 2).1 : ℝ), ((bm1_n0Q 2).2 : ℝ)) i)
      simp [eucDot, Fin.sum_univ_two, pt2ToFin2, bm1_p0Q, bm1_n0Q]; linarith
    · have hd := hdp_sq 3; simp [bm1_p0Q] at hd
      have hpv : |-(p 3).1 - 1 / 2| ≤ 1 / 1000 := by
        have : |-(p 3).1 - 1 / 2| ^ 2 ≤ (1 / 1000 : ℝ) ^ 2 := by
          rw [sq_abs]; nlinarith [sq_nonneg ((p 3).2 + 1)]
        nlinarith [abs_nonneg (-(p 3).1 - 1 / 2)]
      have hpu : |-(p 3).2 - 1| ≤ 1 / 350000 := by
        have : -(p 3).2 - 1 = superWeierstrass (p 3).1 := by linarith [hface3]
        rw [this]; exact superWeierstrass_abs_le (p 3).1
      have hcl := bm1_face_clearance (pu := -(p 3).2) (pv := -(p 3).1) (cu := -(c 3).2) (cv := -(c 3).1)
        hpu hpv (by nlinarith [hcp_sq 3])
        (fun qu qv h1 h2 => by
          have := hcore_sq 3 (-qv, -qu) (by simpa using h2) (by simpa using h1)
          nlinarith)
      change (1 / 2 : ℝ) - 1 / 350000 ≤
        eucDot (fun i => pt2ToFin2 (c 3) i - pt2ToFin2 (((bm1_p0Q 3).1 : ℝ), ((bm1_p0Q 3).2 : ℝ)) i)
          (fun i => -pt2ToFin2 (((bm1_n0Q 3).1 : ℝ), ((bm1_n0Q 3).2 : ℝ)) i)
      simp [eucDot, Fin.sum_univ_two, pt2ToFin2, bm1_p0Q, bm1_n0Q]; linarith
  refine benchmark1_2D_superWeierstrass_rough_icr p c hcp ?_ ?_ ?_ hdp
  · intro j
    have h := inner_bound_of_halfspace (pt2ToFin2 ((bm1_p0Q j).1, (bm1_p0Q j).2))
      (pt2ToFin2 ((bm1_n0Q j).1, (bm1_n0Q j).2)) (pt2ToFin2 (c j))
      (R₀ := 1) (t := 1 / 2 - 1 / 350000) (by norm_num) (hn0 j) (hdot_c j)
    linarith
  · intro j
    have h := inner_bound_of_halfspace (pt2ToFin2 ((bm1_p0Q j).1, (bm1_p0Q j).2))
      (pt2ToFin2 ((bm1_n0Q j).1, (bm1_n0Q j).2)) (pt2ToFin2 (p j))
      (R₀ := 1) (t := -(1 / 350000)) (by norm_num) (hn0 j) (abs_le.1 (hdot_p j)).1
    linarith
  · intro j
    have h := outer_bound_of_halfspace (pt2ToFin2 ((bm1_p0Q j).1, (bm1_p0Q j).2))
      (pt2ToFin2 ((bm1_n0Q j).1, (bm1_n0Q j).2)) (pt2ToFin2 (p j))
      (R₀ := 1) (η := 1 / 350000) (δ_p := 1 / 1000)
      (by norm_num) (by norm_num) (by norm_num) (hn0 j)
      ((eucNorm_le_iff (by norm_num : (0 : ℝ) ≤ 1 / 1000)).1 (hdp j))
      (abs_le.1 (hdot_p j)).2
    have hnum : (1 : ℝ) + 1 / 350000 + (1 / 1000) ^ 2 / (2 * 1) =
        1 + 1 / 350000 + 1 / 2000000 := by norm_num
    linarith

/-! ### Part 3: Benchmark 2 — Knurled Circular Shaft Breaks Smooth Circle Obstruction -/

/-- **Benchmark 2 (Knurled Circular Shaft vs. Smooth Circle)**:
1. On a smooth unit circle (`a = 0`), NO number `m` of frictionless contacts achieves form-closure.
2. On the 0.5%-depth micro-knurled circular shaft `r(θ) = 1 + (1/200) cos(400 θ)` (`a ω = 2`),
   there exist 4 **pairwise distinct** frictionless point contacts achieving strict form-closure
   and `Q₁ ≥ 35 / 1024`. -/
theorem benchmark2_knurled_shaft_breaks_circle_obstruction :
    (∀ (m : ℕ) (p n : Fin m → Pt2),
      (∀ j, ∃ α : ℝ, (n j).1 = α * (0 - (p j).1) ∧ (n j).2 = α * (0 - (p j).2)) →
      ¬ HasFormClosure (fun j => wrench2D (p j) (n j))) ∧
    (∃ θ : Fin 4 → ℝ,
      Pairwise (fun i j => knurlPoint (1 / 200) 400 (θ i) ≠ knurlPoint (1 / 200) 400 (θ j)) ∧
      HasQualityQ1 (fun j => knurlWrench (1 / 200) 400 (θ j)) (35 / 1024) ∧
      HasQualityQ1_L2 (fun j => knurlWrench (1 / 200) 400 (θ j)) (35 / 1024) ∧
      HasFormClosure (fun j => knurlWrench (1 / 200) 400 (θ j))) := by
  refine ⟨fun m p n hr => not_hasFormClosure_circle (0, 0) p n hr, ?_⟩
  have h := knurled_circle_picket_formClosure_mult4 (a := 1 / 200) (N := 100)
    (by norm_num) (by norm_num) (by omega) (by norm_num)
  simpa using h

/-! ### Part 4: Benchmark 3 — 3D 7-Finger Spatial Prosthetic Handle (Exact `7 × 7` Rational Inverse) -/

/-- 7 nominal spatial contact points on a 3D prosthetic handle `[-1, 1]³`. -/
def bm3_p0Q : Fin 7 → Fin 3 → ℚ :=
  ![ ![ 1,  1 / 2, -1 / 2],
     ![ 1, -1 / 2,  1 / 2],
     ![-1,      0, -1 / 2],
     ![ 1 / 2,  1,  1 / 2],
     ![-1 / 2, -1, -1 / 2],
     ![ 1 / 2,  1 / 2,  1],
     ![-1 / 2, -1 / 2, -1] ]

/-- 7 nominal spatial inward unit normals on the 6 faces of the 3D handle. -/
def bm3_n0Q : Fin 7 → Fin 3 → ℚ :=
  ![ ![-1,  0,  0],
     ![-1,  0,  0],
     ![ 1,  0,  0],
     ![ 0, -1,  0],
     ![ 0,  1,  0],
     ![ 0,  0, -1],
     ![ 0,  0,  1] ]

/-- Exact rational `7 × 7` inverse of the Benchmark 3 augmented spatial wrench matrix
(`C₀ = 2`, `lam_min = 1/12`, `Q₁ = 1/96`, `max_eps = 1/1344`). -/
def bm3_B0Q : Matrix (Fin 7) (Fin 7) ℚ :=
  !![ -1 / 4,       0,       0,  1 / 2,       0,       1,  1 / 4;
      -5 / 12,      0,       0, -1 / 2, -2 / 3, -1 / 3, 1 / 12;
       1 / 3,       0,       0,      0, -2 / 3,  2 / 3,  1 / 3;
       1 / 12, -1 / 2,       0,  1 / 2,  1 / 3, -1 / 3, 1 / 12;
       1 / 12,  1 / 2,       0,  1 / 2,  1 / 3, -1 / 3, 1 / 12;
       1 / 12,      0, -1 / 2, -1 / 2,  1 / 3, -1 / 3, 1 / 12;
       1 / 12,      0,  1 / 2, -1 / 2,  1 / 3, -1 / 3, 1 / 12 ]

/-- Pure kernel verification of the 3D 7-finger grasp via `verifyFormClosureICR` (`ε = 1/1344`). -/
theorem bm3_cert_valid :
    verifyFormClosureICR (fun j => wrench3DQ (bm3_p0Q j) (bm3_n0Q j))
      bm3_B0Q 2 (1 / 12) (1 / 1344) = true := by
  decide +kernel

lemma bm3_aug_inv_R :
    augWrenchMat (fun j => wrench3D (fun k => (bm3_p0Q j k : ℝ)) (fun k => (bm3_n0Q j k : ℝ))) *
      matQToR bm3_B0Q = 1 := by
  have hq : augWrenchMatQ (fun j => wrench3DQ (bm3_p0Q j) (bm3_n0Q j)) * bm3_B0Q = 1 := by
    decide +kernel
  have hR := matQToR_mul_eq_one hq
  rw [augWrenchMatQ_cast] at hR
  have hweq : (fun j i => (wrench3DQ (bm3_p0Q j) (bm3_n0Q j) i : ℝ)) =
      (fun j => wrench3D (fun k => (bm3_p0Q j k : ℝ)) (fun k => (bm3_n0Q j k : ℝ))) := by
    ext j i; exact congrFun (wrench3DQ_cast (bm3_p0Q j) (bm3_n0Q j)) i
  rwa [hweq] at hR

/-- **Benchmark 3a (3D 7-Finger Certified Position + Normal ICR)**:
Every 7-finger 3D grasp within Euclidean position error `δ_p = 1/5000` and normal-cone error
`δ_n = 1/2500` of Benchmark 3 achieves strict spatial form-closure and `Q₁ ≥ 1 / 96`. -/
theorem benchmark3_3D_7finger_icr
    (p n : Fin 7 → Pt3)
    (hn : ∀ j, ∑ k : Fin 3, (n j k) ^ 2 ≤ 1)
    (hdp : ∀ j, ∑ k : Fin 3, (p j k - (bm3_p0Q j k : ℝ)) ^ 2 ≤ (1 / 5000 : ℝ) ^ 2)
    (hdn : ∀ j, ∑ k : Fin 3, (n j k - (bm3_n0Q j k : ℝ)) ^ 2 ≤ (1 / 2500 : ℝ) ^ 2) :
    HasQualityQ1 (fun j => wrench3D (p j) (n j)) (1 / 96) ∧
      HasQualityQ1_L2 (fun j => wrench3D (p j) (n j)) (1 / 96) ∧
      HasFormClosure (fun j => wrench3D (p j) (n j)) := by
  have hp0 : ∀ j : Fin 7, ∑ k : Fin 3, ((bm3_p0Q j k : ℝ)) ^ 2 ≤ (13 / 10 : ℝ) ^ 2 := by
    have hq : ∀ j : Fin 7, ∑ k : Fin 3, (bm3_p0Q j k) ^ 2 ≤ (13 / 10 : ℚ) ^ 2 := by decide +kernel
    intro j
    have := (Rat.cast_le (K := ℝ)).2 (hq j)
    simpa [Rat.cast_sum] using this
  have hnorm_B : ∀ j, ∑ k, |matQToR bm3_B0Q j k| ≤ (2 : ℝ) := by
    have hq : ∀ j : Fin 7, ∑ k : Fin 7, |bm3_B0Q j k| ≤ 2 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam_B : ∀ j, (1 / 12 : ℝ) ≤ matQToR bm3_B0Q j (Fin.last 6) := by
    have hq : ∀ j : Fin 7, (1 / 12 : ℚ) ≤ bm3_B0Q j (Fin.last 6) := by decide +kernel
    intro j
    have h := (Rat.cast_le (K := ℝ)).2 (hq j)
    simpa [matQToR] using h
  have hres := icr_3D_position_normal
    (fun j k => (bm3_p0Q j k : ℝ)) (fun j k => (bm3_n0Q j k : ℝ))
    (matQToR bm3_B0Q) bm3_aug_inv_R
    (R := 13 / 10) (C₀ := 2) (lam_min := 1 / 12) (δ_p := 1 / 5000) (δ_n := 1 / 2500)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hp0 hnorm_B hlam_B (by norm_num) (by norm_num) p n hn hdp hdn
  have hq : ((1 : ℝ) / 12) / (4 * 2) = 1 / 96 := by norm_num
  rw [hq] at hres
  exact hres

/-- **Benchmark 3b (3D 7-Finger Finite-Tip Rough/Fractal Surface ICR)**:
With spherical prosthetic fingertips of radius `R_tip = 1/2` contacting ANY rough or
nowhere-differentiable 3D surface within Hausdorff distance `η = 10⁻⁸` of Benchmark 3
(`R₀ = 1`, `δ_p = 1/20000`, `β = 1/800000000`), the proximal 3D contact wrenches achieve
spatial form-closure and `Q₁ ≥ 1 / 96`. -/
theorem benchmark3_3D_7finger_rough_icr
    (p c : Fin 7 → Pt3)
    (hcp : ∀ j, eucNorm (fun i => c j i - p j i) = 1 / 2)
    (hco : ∀ j, (1 / 2 : ℝ) + 1 - 1 / 100000000 ≤
      eucNorm (fun i => c j i - ((bm3_p0Q j i : ℝ) + 1 * (bm3_n0Q j i : ℝ))))
    (hpo_lo : ∀ j, (1 : ℝ) - 1 / 100000000 ≤
      eucNorm (fun i => p j i - ((bm3_p0Q j i : ℝ) + 1 * (bm3_n0Q j i : ℝ))))
    (hpo_hi : ∀ j,
      eucNorm (fun i => p j i - ((bm3_p0Q j i : ℝ) + 1 * (bm3_n0Q j i : ℝ))) ≤
        1 + 1 / 100000000 + 1 / 800000000)
    (hdp : ∀ j, eucNorm (fun i => p j i - (bm3_p0Q j i : ℝ)) ≤ 1 / 20000) :
    let n_eff : Fin 7 → Pt3 := fun j i => ((1 / 2 : ℝ)⁻¹) * (p j i - c j i)
    HasQualityQ1 (fun j => wrench3D (p j) (n_eff j)) (1 / 96) ∧
      HasQualityQ1_L2 (fun j => wrench3D (p j) (n_eff j)) (1 / 96) ∧
      HasFormClosure (fun j => wrench3D (p j) (n_eff j)) := by
  have hp0 : ∀ j : Fin 7, ∑ k : Fin 3, ((bm3_p0Q j k : ℝ)) ^ 2 ≤ (13 / 10 : ℝ) ^ 2 := by
    have hq : ∀ j : Fin 7, ∑ k : Fin 3, (bm3_p0Q j k) ^ 2 ≤ (13 / 10 : ℚ) ^ 2 := by decide +kernel
    intro j
    have := (Rat.cast_le (K := ℝ)).2 (hq j)
    simpa [Rat.cast_sum] using this
  have hn0 : ∀ j : Fin 7, ∑ k : Fin 3, ((bm3_n0Q j k : ℝ)) ^ 2 = 1 := by
    have hq : ∀ j : Fin 7, ∑ k : Fin 3, (bm3_n0Q j k) ^ 2 = 1 := by decide +kernel
    intro j
    have := congrArg (Rat.cast : ℚ → ℝ) (hq j)
    simpa [Rat.cast_sum] using this
  have hnorm_B : ∀ j, ∑ k, |matQToR bm3_B0Q j k| ≤ (2 : ℝ) := by
    have hq : ∀ j : Fin 7, ∑ k : Fin 7, |bm3_B0Q j k| ≤ 2 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam_B : ∀ j, (1 / 12 : ℝ) ≤ matQToR bm3_B0Q j (Fin.last 6) := by
    have hq : ∀ j : Fin 7, (1 / 12 : ℚ) ≤ bm3_B0Q j (Fin.last 6) := by decide +kernel
    intro j
    have h := (Rat.cast_le (K := ℝ)).2 (hq j)
    simpa [matQToR] using h
  have htip : tipNormalBound (1 / 2) 1 (1 / 100000000) (1 / 800000000) (1 / 20000) ≤
      42 / 100000 := by
    unfold tipNormalBound
    have hsq : Real.sqrt ((2 * (1 / 100000000 : ℝ) + 1 / 800000000) *
        (2 * (1 / 2) + 2 * 1 + 1 / 800000000) / ((1 / 2) * (1 - 1 / 100000000))) ≤
        36 / 100000 := by
      rw [Real.sqrt_le_iff]
      norm_num
    have hlin : ((1 / 20000 : ℝ) + 1 / 100000000 + 1 / 800000000) / (1 - 1 / 100000000) ≤
        6 / 100000 := by
      norm_num
    linarith
  have hmax : max (tipNormalBound (1 / 2) 1 (1 / 100000000) (1 / 800000000) (1 / 20000))
      ((13 / 10) * tipNormalBound (1 / 2) 1 (1 / 100000000) (1 / 800000000) (1 / 20000) +
        1 / 20000) ≤ 1 / 1344 := by
    refine max_le (by linarith) (by linarith)
  have hres := certified_rough_icr_3D
    (fun j k => (bm3_p0Q j k : ℝ)) (fun j k => (bm3_n0Q j k : ℝ))
    (matQToR bm3_B0Q) bm3_aug_inv_R
    (R := 13 / 10) (C₀ := 2) (lam_min := 1 / 12) (R_tip := 1 / 2) (R₀ := 1)
    (η := 1 / 100000000) (β := 1 / 800000000) (δ_p := 1 / 20000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) hp0 hn0 hnorm_B hlam_B
    (by linarith) (by linarith) p c hcp hco hpo_lo hpo_hi hdp
  have hq : ((1 : ℝ) / 12) / (4 * 2) = 1 / 96 := by norm_num
  rw [hq] at hres
  exact hres

/-! ### Part 5: Benchmark 4 — Frictional Coulomb Force-Closure ICRs (2D 3-Finger & 3D 4-Finger) -/

/-- Nominal 2D 3-finger contact points. -/
def bm4a_p0Q : Fin 3 → ℚ × ℚ :=
  ![ (1, 0), (-1, 1), (-1, -1) ]

/-- Nominal 2D 3-finger unit inward normals. -/
def bm4a_n0Q : Fin 3 → ℚ × ℚ :=
  ![ (-1, 0), (3 / 5, -4 / 5), (3 / 5, 4 / 5) ]

/-- Primitive ray assignment (4 rays across 3 fingers). -/
def bm4a_idx : Fin 4 → Fin 3 := ![0, 0, 1, 2]
def bm4a_sQ : Fin 4 → ℚ := ![1, -1, 0, 0]

/-- Exact rational `4 × 4` inverse for Benchmark 4a (`μ_min = 1/2`, `C₀ = 13/8`, `lam_min = 3/16`). -/
def bm4a_B0Q : Matrix (Fin 4) (Fin 4) ℚ :=
  !![ -5 / 16, -1 / 5, -4 / 5, 3 / 16;
      -5 / 16,  1 / 5,  4 / 5, 3 / 16;
       5 / 16, -1 / 2,  1 / 2, 5 / 16;
       5 / 16,  1 / 2, -1 / 2, 5 / 16 ]

/-- **Benchmark 4a (2D 3-Finger Frictional Coulomb Force-Closure ICR)**:
Certified exact 2D Coulomb force-closure for ALL `μ ≥ 1/2`, `‖p k - p₀ k‖₂ ≤ 1/1000`,
and `‖n k - n₀ k‖₂ ≤ 1/1000` with primitive-cone quality `Q₁ ≥ 3 / 104`. -/
theorem benchmark4a_2D_3finger_coulomb_icr
    (p n : Fin 3 → Pt2) {μ : ℝ} (hμ : 1 / 2 ≤ μ)
    (hn : ∀ k, (n k).1 ^ 2 + (n k).2 ^ 2 = 1)
    (hdp : ∀ k, ((p k).1 - (bm4a_p0Q k).1) ^ 2 + ((p k).2 - (bm4a_p0Q k).2) ^ 2 ≤
      (1 / 1000 : ℝ) ^ 2)
    (hdn : ∀ k, ((n k).1 - (bm4a_n0Q k).1) ^ 2 + ((n k).2 - (bm4a_n0Q k).2) ^ 2 ≤
      (1 / 1000 : ℝ) ^ 2) :
    HasQualityQ1
      (fun j => wrench2D (p (bm4a_idx j)) (coneRay2D (n (bm4a_idx j)) (bm4a_sQ j : ℝ) (1 / 2)))
      (3 / 104) ∧
    HasForceClosure2D p n μ := by
  have hWB : augWrenchMat (fun j => wrench2D
      ((bm4a_p0Q (bm4a_idx j)).1, (bm4a_p0Q (bm4a_idx j)).2)
      (coneRay2D ((bm4a_n0Q (bm4a_idx j)).1, (bm4a_n0Q (bm4a_idx j)).2) (bm4a_sQ j : ℝ) (1 / 2))) *
      matQToR bm4a_B0Q = 1 := by
    have hq : augWrenchMatQ (fun j => wrench2DQ (bm4a_p0Q (bm4a_idx j))
        (coneRay2DQ (bm4a_n0Q (bm4a_idx j)) (bm4a_sQ j) (1 / 2))) * bm4a_B0Q = 1 := by
      decide +kernel
    have hR := matQToR_mul_eq_one hq
    rw [augWrenchMatQ_cast] at hR
    have hweq : (fun j i => (wrench2DQ (bm4a_p0Q (bm4a_idx j))
          (coneRay2DQ (bm4a_n0Q (bm4a_idx j)) (bm4a_sQ j) (1 / 2)) i : ℝ)) =
        (fun j => wrench2D ((bm4a_p0Q (bm4a_idx j)).1, (bm4a_p0Q (bm4a_idx j)).2)
          (coneRay2D ((bm4a_n0Q (bm4a_idx j)).1, (bm4a_n0Q (bm4a_idx j)).2)
            (bm4a_sQ j : ℝ) (1 / 2))) := by
      ext j i
      have hc := congrFun (wrench2DQ_cast (bm4a_p0Q (bm4a_idx j))
        (coneRay2DQ (bm4a_n0Q (bm4a_idx j)) (bm4a_sQ j) (1 / 2))) i
      have hray := coneRay2DQ_cast (bm4a_n0Q (bm4a_idx j)) (bm4a_sQ j) (1 / 2)
      rw [hray] at hc
      have hhalf : ((1 / 2 : ℚ) : ℝ) = (1 / 2 : ℝ) := by norm_num
      rwa [hhalf] at hc
    rwa [hweq] at hR
  have hnorm_B : ∀ j, ∑ k, |matQToR bm4a_B0Q j k| ≤ (13 / 8 : ℝ) := by
    have hq : ∀ j : Fin 4, ∑ k : Fin 4, |bm4a_B0Q j k| ≤ 13 / 8 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam_B : ∀ j, (3 / 16 : ℝ) ≤ matQToR bm4a_B0Q j (Fin.last 3) := by
    have hq : ∀ j : Fin 4, (3 / 16 : ℚ) ≤ bm4a_B0Q j (Fin.last 3) := by decide +kernel
    intro j
    have h := (Rat.cast_le (K := ℝ)).2 (hq j)
    simpa [matQToR] using h
  have hs : ∀ j : Fin 4, |(bm4a_sQ j : ℝ)| ≤ 1 := by
    intro j; fin_cases j <;> simp [bm4a_sQ]
  have hp0 : ∀ k : Fin 3, ((bm4a_p0Q k).1 : ℝ) ^ 2 + ((bm4a_p0Q k).2 : ℝ) ^ 2 ≤ (3 / 2 : ℝ) ^ 2 := by
    intro k; fin_cases k <;> simp [bm4a_p0Q] <;> norm_num
  have hres := icr_coulomb_forceClosure_2D
    (fun k => ((bm4a_p0Q k).1, (bm4a_p0Q k).2)) (fun k => ((bm4a_n0Q k).1, (bm4a_n0Q k).2))
    bm4a_idx (fun j => (bm4a_sQ j : ℝ)) hs
    (R := 3 / 2) (C₀ := 13 / 8) (lam_min := 3 / 16) (μ_min := 1 / 2)
    (δ_p := 1 / 1000) (δ_n := 1 / 1000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hp0 (matQToR bm4a_B0Q) hWB hnorm_B hlam_B (by norm_num) (by norm_num)
    p n hμ hn hdp hdn
  have hq : ((3 : ℝ) / 16) / (4 * (13 / 8)) = 3 / 104 := by norm_num
  rw [hq] at hres
  exact hres

/-- Nominal 3D 4-finger contact positions forming a coplanar equatorial square on `z = 0`
(radius `R = 1`). Paired with the tilted disphenoidal normals `bm4b_n0Q`, these realize a
convex 3D sphenoid/polyhedron (not a sphere). -/
def bm4b_p0Q : Fin 4 → Fin 3 → ℚ :=
  ![ ![ 1,  0, 0],
     ![-1,  0, 0],
     ![ 0,  1, 0],
     ![ 0, -1, 0] ]

/-- Nominal 3D 4-finger disphenoidal (tetrahedron-like) unit inward normals
(`(±4/5)² + (±3/5)² = 1`). -/
def bm4b_n0Q : Fin 4 → Fin 3 → ℚ :=
  ![ ![-4 / 5,      0, -3 / 5],
     ![ 4 / 5,      0, -3 / 5],
     ![     0, -4 / 5,  3 / 5],
     ![     0,  4 / 5,  3 / 5] ]

/-- 7 primitive ray finger assignments & unit tangent reference vectors across 4 spatial fingers. -/
def bm4b_idx : Fin 7 → Fin 4 := ![0, 0, 1, 1, 2, 2, 3]

def bm4b_tQ : Fin 7 → Fin 3 → ℚ :=
  ![ ![ 0,  1, 0],
     ![ 0, -1, 0],
     ![ 0,  1, 0],
     ![ 0, -1, 0],
     ![ 1,  0, 0],
     ![-1,  0, 0],
     ![ 0, -3 / 5, 4 / 5] ]

/-- Exact rational `7 × 7` inverse for Benchmark 4b (`μ_min = 1/2`, `C₀ = 13/4`, `lam_min = 5/72`). -/
def bm4b_B0Q : Matrix (Fin 7) (Fin 7) ℚ :=
  !![  1 / 2,  1 / 2,   -5 / 72,   7 / 18,  13 / 12,  1 / 2, 5 / 24;
      -1 / 2, -1 / 2, -65 / 216, -13 / 27,   -1 / 4, -1 / 2, 5 / 72;
      -1 / 2,  1 / 2,   -5 / 72,   7 / 18, -13 / 12, -1 / 2, 5 / 24;
       1 / 2, -1 / 2, -65 / 216, -13 / 27,    1 / 4,  1 / 2, 5 / 72;
           1,      0,  25 / 108,  10 / 27,    4 / 3,      0, 5 / 36;
          -1,      0,  25 / 108,  10 / 27,   -4 / 3,      0, 5 / 36;
           0,      0,    5 / 18,   -5 / 9,        0,      0,  1 / 6 ]

/-- **Benchmark 4b (3D 4-Finger Frictional Coulomb Force-Closure ICR)**:
Certified exact 3D circular Coulomb force-closure for ALL `μ ≥ 1/2`,
`‖p k - p₀ k‖₂ ≤ 1/20000`, and `‖n k - n₀ k‖₂ ≤ 1/20000` with unit-normal-force quality
`Q₁ ≥ 5 / 936`. -/
theorem benchmark4b_3D_4finger_coulomb_icr
    (p n : Fin 4 → Pt3) {μ : ℝ} (hμ : 1 / 2 ≤ μ)
    (hn : ∀ k, ∑ c : Fin 3, (n k c) ^ 2 = 1)
    (hdp : ∀ k, ∑ c : Fin 3, (p k c - (bm4b_p0Q k c : ℝ)) ^ 2 ≤ (1 / 20000 : ℝ) ^ 2)
    (hdn : ∀ k, ∑ c : Fin 3, (n k c - (bm4b_n0Q k c : ℝ)) ^ 2 ≤ (1 / 20000 : ℝ) ^ 2) :
    HasQualityQ1
      (fun j => wrench3D (p (bm4b_idx j))
        (coneRay3D (n (bm4b_idx j)) (fun c => (bm4b_tQ j c : ℝ)) (1 / 2)))
      (5 / 936) ∧
    HasForceClosure3D p n μ := by
  have hWB : augWrenchMat (fun j => wrench3D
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
  have ht : ∀ j : Fin 7, ∑ k : Fin 3, ((bm4b_tQ j k : ℝ)) ^ 2 ≤ 1 := by
    have hq : ∀ j : Fin 7, ∑ k : Fin 3, (bm4b_tQ j k) ^ 2 ≤ 1 := by decide +kernel
    intro j
    have := (Rat.cast_le (K := ℝ)).2 (hq j)
    simpa [Rat.cast_sum] using this
  have hp0 : ∀ k : Fin 4, ∑ c : Fin 3, ((bm4b_p0Q k c : ℝ)) ^ 2 ≤ (1 : ℝ) ^ 2 := by
    have hq : ∀ k : Fin 4, ∑ c : Fin 3, (bm4b_p0Q k c) ^ 2 ≤ 1 := by decide +kernel
    intro k
    have := (Rat.cast_le (K := ℝ)).2 (hq k)
    simpa [Rat.cast_sum] using this
  have hn0 : ∀ k : Fin 4, ∑ c : Fin 3, ((bm4b_n0Q k c : ℝ)) ^ 2 = 1 := by
    have hq : ∀ k : Fin 4, ∑ c : Fin 3, (bm4b_n0Q k c) ^ 2 = 1 := by decide +kernel
    intro k
    have := congrArg (Rat.cast : ℚ → ℝ) (hq k)
    simpa [Rat.cast_sum] using this
  have hnorm_B : ∀ j, ∑ k, |matQToR bm4b_B0Q j k| ≤ (13 / 4 : ℝ) := by
    have hq : ∀ j : Fin 7, ∑ k : Fin 7, |bm4b_B0Q j k| ≤ 13 / 4 := by decide +kernel
    simpa using matQToR_rowSum_le hq
  have hlam_B : ∀ j, (5 / 72 : ℝ) ≤ matQToR bm4b_B0Q j (Fin.last 6) := by
    have hq : ∀ j : Fin 7, (5 / 72 : ℚ) ≤ bm4b_B0Q j (Fin.last 6) := by decide +kernel
    intro j
    have h := (Rat.cast_le (K := ℝ)).2 (hq j)
    simpa [matQToR] using h
  have hres := icr_coulomb_forceClosure_3D
    (fun k c => (bm4b_p0Q k c : ℝ)) (fun k c => (bm4b_n0Q k c : ℝ))
    bm4b_idx (fun j c => (bm4b_tQ j c : ℝ)) ht
    (R := 1) (C₀ := 13 / 4) (lam_min := 5 / 72) (μ_min := 1 / 2)
    (δ_p := 1 / 20000) (δ_n := 1 / 20000)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hp0 hn0 (matQToR bm4b_B0Q) hWB hnorm_B hlam_B (by norm_num) (by norm_num)
    p n hμ hn hdp hdn
  have hq : ((5 : ℝ) / 72) / (4 * (13 / 4)) = 5 / 936 := by norm_num
  rw [hq] at hres
  exact hres

/-- **Benchmark 4b-rough (3D 4-Finger Finite-Tip Rough/Fractal Coulomb Force-Closure ICR)**:
Composes the rigid spherical fingertip filter (`R_tip = 1/2`, local supporting radius `R₀ = 1`,
Hausdorff roughness `η = 10⁻¹⁰`, positioning tolerance `δ_p = 1/200000`, half-space curvature
excess `β = δ_p² / (2 R₀) = 1/80000000000`) directly with Benchmark 4b to certify **4-finger 3D**
exact circular Coulomb force-closure (`μ ≥ 1/2`, `Q₁ ≥ 5 / 936`) on arbitrarily rough or
nowhere-differentiable 3D surfaces. -/
theorem benchmark4b_3D_4finger_rough_coulomb_icr
    (p c : Fin 4 → Pt3) {μ : ℝ} (hμ : 1 / 2 ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => c k i - p k i) = 1 / 2)
    (hco : ∀ k, (1 / 2 : ℝ) + 1 - 1 / 10000000000 ≤
      eucNorm (fun i => c k i - ((bm4b_p0Q k i : ℝ) + 1 * (bm4b_n0Q k i : ℝ))))
    (hpo_lo : ∀ k, (1 : ℝ) - 1 / 10000000000 ≤
      eucNorm (fun i => p k i - ((bm4b_p0Q k i : ℝ) + 1 * (bm4b_n0Q k i : ℝ))))
    (hpo_hi : ∀ k,
      eucNorm (fun i => p k i - ((bm4b_p0Q k i : ℝ) + 1 * (bm4b_n0Q k i : ℝ))) ≤
        1 + 1 / 10000000000 + 1 / 80000000000)
    (hdp : ∀ k, eucNorm (fun i => p k i - (bm4b_p0Q k i : ℝ)) ≤ 1 / 200000) :
    let n_eff : Fin 4 → Pt3 := fun k i => ((1 / 2 : ℝ)⁻¹) * (p k i - c k i)
    HasQualityQ1
      (fun j => wrench3D (p (bm4b_idx j))
        (coneRay3D (n_eff (bm4b_idx j)) (fun i => (bm4b_tQ j i : ℝ)) (1 / 2)))
      (5 / 936) ∧
    HasForceClosure3D p n_eff μ := by
  intro n_eff
  have hn0 : ∀ k : Fin 4, eucNormSq (fun i => (bm4b_n0Q k i : ℝ)) = 1 := by
    have hq : ∀ k : Fin 4, ∑ i : Fin 3, (bm4b_n0Q k i) ^ 2 = 1 := by decide +kernel
    intro k
    simpa [eucNormSq, Rat.cast_sum] using congrArg (Rat.cast : ℚ → ℝ) (hq k)
  have htip : tipNormalBound (1 / 2) 1 (1 / 10000000000) (1 / 80000000000) (1 / 200000) ≤
      1 / 20000 := by
    unfold tipNormalBound
    have hsq : Real.sqrt ((2 * (1 / 10000000000 : ℝ) + 1 / 80000000000) *
        (2 * (1 / 2) + 2 * 1 + 1 / 80000000000) / ((1 / 2) * (1 - 1 / 10000000000))) ≤
        36 / 1000000 := by
      rw [Real.sqrt_le_iff]; norm_num
    have hlin : ((1 / 200000 : ℝ) + 1 / 10000000000 + 1 / 80000000000) /
        (1 - 1 / 10000000000) ≤ 6 / 1000000 := by
      norm_num
    linarith
  have hfilt : ∀ k,
      (∑ i : Fin 3, (n_eff k i) ^ 2 = 1) ∧
      (∑ i : Fin 3, (n_eff k i - (bm4b_n0Q k i : ℝ)) ^ 2 ≤ (1 / 20000 : ℝ) ^ 2) := by
    intro k
    have hf := finite_tip_normal_filter (fun i => (bm4b_p0Q k i : ℝ))
      (fun i => (bm4b_n0Q k i : ℝ)) (p k) (c k)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (hn0 k) (hcp k) (hco k) (hpo_lo k) (hpo_hi k) (hdp k)
    exact ⟨hf.1, (eucNorm_le_iff (by norm_num : (0 : ℝ) ≤ 1 / 20000)).1 (hf.2.trans htip)⟩
  have hdp_sq : ∀ k, ∑ i : Fin 3, (p k i - (bm4b_p0Q k i : ℝ)) ^ 2 ≤ (1 / 20000 : ℝ) ^ 2 := by
    intro k
    have hle : eucNorm (fun i => p k i - (bm4b_p0Q k i : ℝ)) ≤ 1 / 20000 :=
      (hdp k).trans (by norm_num)
    exact (eucNorm_le_iff (by norm_num : (0 : ℝ) ≤ 1 / 20000)).1 hle
  exact benchmark4b_3D_4finger_coulomb_icr p n_eff hμ
    (fun k => (hfilt k).1) hdp_sq (fun k => (hfilt k).2)

end GraspCert
