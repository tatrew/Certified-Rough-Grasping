import GraspCert.KinematicPicketGrasp
import GraspCert.MesoRoughGrasp
import GraspCert.MacroCaging

/-!
# RationalVerifiers: Sound Executable Checkers over Exact Rational Arithmetic `ℚ`

Extends `verifyFormClosureICR` (`GraspBenchmarks.lean`) to every major theorem in `GraspCert`,
using **zero floating-point arithmetic** and **zero `Real.sqrt` evaluation** inside the computable
`Bool` functions (square roots in `tipNormalBound`, `flat_tip_normal_filter`, and
`cone_shrinking_general` are certified via explicit rational upper-bound witnesses):

1. `verifyPosNormalICR2D` / `verifyPosNormalICR2D_sound` (Theorem 2.2a)
2. `verifyPosNormalICR3D` / `verifyPosNormalICR3D_sound` (Theorem 2.2b)
3. `verifyRoughICR2D` / `verifyRoughICR2D_sound` (Theorem 3.2a)
4. `verifyRoughICR3D` / `verifyRoughICR3D_sound` (Theorem 3.2b)
5. `verifyCoulombICR2D` / `verifyCoulombICR2D_sound` (Theorem 2.3a, including exact `‖n₀‖₂ = 1`)
6. `verifyCoulombICR3D` / `verifyCoulombICR3D_sound` (Theorem 2.3b)
7. `verifyRoughCoulombICR2D` / `verifyRoughCoulombICR2D_sound` (Theorem 3.3a)
8. `verifyRoughCoulombICR3D` / `verifyRoughCoulombICR3D_sound` (Theorem 3.3b — 3D 4-finger rough)
9. `verifyKinematicPicket` / `verifyKinematicPicket_sound` (Theorem 5.1)
10. `verifyJointKinematicFormClosure` / `verifyJointKinematicFormClosure_sound` (Theorem 5.2)
11. `verifyJointKinematicCoulomb` / `verifyJointKinematicCoulomb_sound` (Theorem 5.3)
12. `verifyComponentwiseICR` / `verifyComponentwiseICR_sound` (Theorem 6.3)
13. `verifyFlatRoughICR2D` / `verifyFlatRoughICR2D_sound` (Theorem 6.1a + 6.3)
14. `verifyMesoRoughCoulombICR2D` / `verifyMesoRoughCoulombICR2D_sound` (Theorem 6.4a)
15. `verifyMesoRoughCoulombICR3D` / `verifyMesoRoughCoulombICR3D_sound` (Theorem 6.4b)
16. `verifyQuadCage2D` / `verifyQuadCage2D_sound` (Theorem 7.3a — 2D 4-finger caging)
17. `verifyRegTetraCage3D` / `verifyRegTetraCage3D_sound` (Theorem 7.3b — 3D 4-sphere caging)
-/

namespace GraspCert

/-! ### 1. Exact Rational Position + Normal ICR Verifiers (2D & 3D) -/

/-- Computable exact-rational checker for Theorem 2.2a (2D position + normal-cone ICR). -/
def verifyPosNormalICR2D
    (p₀ n₀ : Fin 4 → ℚ × ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ lam_min δ_p δ_n : ℚ) : Bool :=
  let ε : ℚ := max δ_n (R * δ_n + δ_p)
  decide (0 ≤ R) &&
  decide (0 ≤ δ_p) &&
  decide (0 ≤ δ_n) &&
  decide (∀ j : Fin 4, (p₀ j).1 ^ 2 + (p₀ j).2 ^ 2 ≤ R ^ 2) &&
  verifyFormClosureICR (fun j => wrench2DQ (p₀ j) (n₀ j)) B₀ C₀ lam_min ε

theorem verifyPosNormalICR2D_sound
    (p₀ n₀ : Fin 4 → ℚ × ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ lam_min δ_p δ_n : ℚ)
    (hcert : verifyPosNormalICR2D p₀ n₀ B₀ R C₀ lam_min δ_p δ_n = true)
    (p n : Fin 4 → Pt2)
    (hn : ∀ j, (n j).1 ^ 2 + (n j).2 ^ 2 ≤ 1)
    (hdp : ∀ j, ((p j).1 - (p₀ j).1) ^ 2 + ((p j).2 - (p₀ j).2) ^ 2 ≤ (δ_p : ℝ) ^ 2)
    (hdn : ∀ j, ((n j).1 - (n₀ j).1) ^ 2 + ((n j).2 - (n₀ j).2) ^ 2 ≤ (δ_n : ℝ) ^ 2) :
    HasQualityQ1 (fun j => wrench2D (p j) (n j)) ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasQualityQ1_L2 (fun j => wrench2D (p j) (n j)) ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasFormClosure (fun j => wrench2D (p j) (n j)) := by
  unfold verifyPosNormalICR2D at hcert
  dsimp only at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨hR, hδp⟩, hδn⟩, hp₀⟩, hbase⟩
  have hR_R : (0 : ℝ) ≤ R := by exact_mod_cast hR
  have hδp_R : (0 : ℝ) ≤ δ_p := by exact_mod_cast hδp
  have hδn_R : (0 : ℝ) ≤ δ_n := by exact_mod_cast hδn
  refine verifyFormClosureICR_sound (fun j => wrench2DQ (p₀ j) (n₀ j)) B₀ C₀ lam_min
    (max δ_n (R * δ_n + δ_p)) hbase (fun j => wrench2D (p j) (n j)) (fun j i => ?_)
  have hpj : ((p₀ j).1 : ℝ) ^ 2 + ((p₀ j).2 : ℝ) ^ 2 ≤ (R : ℝ) ^ 2 := by
    simpa using (Rat.cast_le (K := ℝ)).2 (hp₀ j)
  have hw := wrench2D_sub_le (p := p j) (p₀ := ((p₀ j).1, (p₀ j).2))
    (n := n j) (n₀ := ((n₀ j).1, (n₀ j).2))
    hR_R (by norm_num : (0 : ℝ) ≤ 1) hδp_R hδn_R hpj
    (by simpa using hn j) (hdp j) (hdn j) i
  have hcast_w : (wrench2DQ (p₀ j) (n₀ j) i : ℝ) =
      wrench2D ((p₀ j).1, (p₀ j).2) ((n₀ j).1, (n₀ j).2) i :=
    congrFun (wrench2DQ_cast (p₀ j) (n₀ j)) i
  rw [hcast_w]
  have hmax : max (δ_n : ℝ) ((R : ℝ) * (δ_n : ℝ) + 1 * (δ_p : ℝ)) =
      ((max δ_n (R * δ_n + δ_p) : ℚ) : ℝ) := by
    simp [Rat.cast_max, Rat.cast_add, Rat.cast_mul]
  rw [← hmax]; exact hw

/-- Computable exact-rational checker for Theorem 2.2b (3D 7-finger position + normal-cone ICR). -/
def verifyPosNormalICR3D
    (p₀ n₀ : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (R C₀ lam_min δ_p δ_n : ℚ) : Bool :=
  let ε : ℚ := max δ_n (R * δ_n + δ_p)
  decide (0 ≤ R) &&
  decide (0 ≤ δ_p) &&
  decide (0 ≤ δ_n) &&
  decide (∀ j : Fin 7, ∑ k : Fin 3, (p₀ j k) ^ 2 ≤ R ^ 2) &&
  verifyFormClosureICR (fun j => wrench3DQ (p₀ j) (n₀ j)) B₀ C₀ lam_min ε

theorem verifyPosNormalICR3D_sound
    (p₀ n₀ : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (R C₀ lam_min δ_p δ_n : ℚ)
    (hcert : verifyPosNormalICR3D p₀ n₀ B₀ R C₀ lam_min δ_p δ_n = true)
    (p n : Fin 7 → Pt3)
    (hn : ∀ j, ∑ k : Fin 3, (n j k) ^ 2 ≤ 1)
    (hdp : ∀ j, ∑ k : Fin 3, (p j k - (p₀ j k : ℝ)) ^ 2 ≤ (δ_p : ℝ) ^ 2)
    (hdn : ∀ j, ∑ k : Fin 3, (n j k - (n₀ j k : ℝ)) ^ 2 ≤ (δ_n : ℝ) ^ 2) :
    HasQualityQ1 (fun j => wrench3D (p j) (n j)) ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasQualityQ1_L2 (fun j => wrench3D (p j) (n j)) ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasFormClosure (fun j => wrench3D (p j) (n j)) := by
  unfold verifyPosNormalICR3D at hcert
  dsimp only at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨hR, hδp⟩, hδn⟩, hp₀⟩, hbase⟩
  have hR_R : (0 : ℝ) ≤ R := by exact_mod_cast hR
  have hδp_R : (0 : ℝ) ≤ δ_p := by exact_mod_cast hδp
  have hδn_R : (0 : ℝ) ≤ δ_n := by exact_mod_cast hδn
  refine verifyFormClosureICR_sound (fun j => wrench3DQ (p₀ j) (n₀ j)) B₀ C₀ lam_min
    (max δ_n (R * δ_n + δ_p)) hbase (fun j => wrench3D (p j) (n j)) (fun j i => ?_)
  have hpj : ∑ k : Fin 3, ((p₀ j k : ℝ)) ^ 2 ≤ (R : ℝ) ^ 2 := by
    have := (Rat.cast_le (K := ℝ)).2 (hp₀ j)
    simpa [Rat.cast_sum] using this
  have hw := wrench3D_sub_le hR_R (by norm_num : (0 : ℝ) ≤ 1) hδp_R hδn_R hpj
    (by simpa using hn j) (hdp j) (hdn j) i
  have hcast_w : (wrench3DQ (p₀ j) (n₀ j) i : ℝ) =
      wrench3D (fun k => (p₀ j k : ℝ)) (fun k => (n₀ j k : ℝ)) i :=
    congrFun (wrench3DQ_cast (p₀ j) (n₀ j)) i
  rw [hcast_w]
  have hmax : max (δ_n : ℝ) ((R : ℝ) * (δ_n : ℝ) + 1 * (δ_p : ℝ)) =
      ((max δ_n (R * δ_n + δ_p) : ℚ) : ℝ) := by
    simp [Rat.cast_max, Rat.cast_add, Rat.cast_mul]
  rw [← hmax]; exact hw

/-! ### 2. Exact Rational Finite-Tip Rough-Surface ICR Verifiers (2D & 3D) -/

/-- Exact rational witness check proving `tipNormalBound R_tip R₀ η β δ_p ≤ δ_n_hi`. -/
def checkTipNormalWitnessQ (R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ) : Bool :=
  decide (0 < R_tip) &&
  decide (0 ≤ η) &&
  decide (0 ≤ β) &&
  decide (0 ≤ δ_p) &&
  decide (η < R₀) &&
  decide (0 ≤ s_hi) &&
  decide ((2 * η + β) * (2 * R_tip + 2 * R₀ + β) ≤ s_hi ^ 2 * (R_tip * (R₀ - η))) &&
  decide (s_hi + (δ_p + η + β) / (R₀ - η) ≤ δ_n_hi)

lemma tipNormalBound_le_of_witnessQ {R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ}
    (hw : checkTipNormalWitnessQ R_tip R₀ η β δ_p s_hi δ_n_hi = true) :
    (0 : ℝ) < R_tip ∧ (0 : ℝ) ≤ η ∧ (0 : ℝ) ≤ β ∧ (0 : ℝ) ≤ δ_p ∧ (η : ℝ) < R₀ ∧
      tipNormalBound R_tip R₀ η β δ_p ≤ (δ_n_hi : ℝ) := by
  unfold checkTipNormalWitnessQ at hw
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hw
  rcases hw with ⟨⟨⟨⟨⟨⟨⟨hRt, hη⟩, hβ⟩, hδp⟩, hR0⟩, hshi⟩, hsq⟩, hsum⟩
  have hRt_R : (0 : ℝ) < R_tip := by exact_mod_cast hRt
  have hη_R : (0 : ℝ) ≤ η := by exact_mod_cast hη
  have hβ_R : (0 : ℝ) ≤ β := by exact_mod_cast hβ
  have hδp_R : (0 : ℝ) ≤ δ_p := by exact_mod_cast hδp
  have hR0_R : (η : ℝ) < R₀ := by exact_mod_cast hR0
  have hshi_R : (0 : ℝ) ≤ s_hi := by exact_mod_cast hshi
  have hden_pos : (0 : ℝ) < (R_tip : ℝ) * ((R₀ : ℝ) - (η : ℝ)) :=
    mul_pos hRt_R (by linarith)
  have hsq_R : (2 * (η : ℝ) + β) * (2 * R_tip + 2 * R₀ + β) ≤
      (s_hi : ℝ) ^ 2 * ((R_tip : ℝ) * ((R₀ : ℝ) - η)) := by
    have := (Rat.cast_le (K := ℝ)).2 hsq
    simpa using this
  have hsqrt : Real.sqrt ((2 * (η : ℝ) + β) * (2 * R_tip + 2 * R₀ + β) /
      ((R_tip : ℝ) * ((R₀ : ℝ) - η))) ≤ (s_hi : ℝ) := by
    rw [Real.sqrt_le_iff]
    exact ⟨hshi_R, (div_le_iff₀ hden_pos).2 hsq_R⟩
  have hsum_R : (s_hi : ℝ) + ((δ_p : ℝ) + η + β) / ((R₀ : ℝ) - η) ≤ (δ_n_hi : ℝ) := by
    have := (Rat.cast_le (K := ℝ)).2 hsum
    simpa using this
  exact ⟨hRt_R, hη_R, hβ_R, hδp_R, hR0_R, by unfold tipNormalBound; linarith⟩

/-- Computable exact-rational checker for Theorem 3.2a (2D finite-tip rough/fractal ICR). -/
def verifyRoughICR2D
    (p₀ n₀ : Fin 4 → ℚ × ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ lam_min R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ) : Bool :=
  decide (∀ j : Fin 4, (n₀ j).1 ^ 2 + (n₀ j).2 ^ 2 = 1) &&
  checkTipNormalWitnessQ R_tip R₀ η β δ_p s_hi δ_n_hi &&
  verifyPosNormalICR2D p₀ n₀ B₀ R C₀ lam_min δ_p δ_n_hi

theorem verifyRoughICR2D_sound
    (p₀ n₀ : Fin 4 → ℚ × ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ lam_min R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ)
    (hcert : verifyRoughICR2D p₀ n₀ B₀ R C₀ lam_min R_tip R₀ η β δ_p s_hi δ_n_hi = true)
    (p c : Fin 4 → Pt2)
    (hcp : ∀ j, eucNorm (fun i => pt2ToFin2 (c j) i - pt2ToFin2 (p j) i) = (R_tip : ℝ))
    (hco : ∀ j, (R_tip : ℝ) + R₀ - η ≤
      eucNorm (fun i => pt2ToFin2 (c j) i -
        (pt2ToFin2 ((p₀ j).1, (p₀ j).2) i + (R₀ : ℝ) * pt2ToFin2 ((n₀ j).1, (n₀ j).2) i)))
    (hpo_lo : ∀ j, (R₀ : ℝ) - η ≤
      eucNorm (fun i => pt2ToFin2 (p j) i -
        (pt2ToFin2 ((p₀ j).1, (p₀ j).2) i + (R₀ : ℝ) * pt2ToFin2 ((n₀ j).1, (n₀ j).2) i)))
    (hpo_hi : ∀ j,
      eucNorm (fun i => pt2ToFin2 (p j) i -
        (pt2ToFin2 ((p₀ j).1, (p₀ j).2) i + (R₀ : ℝ) * pt2ToFin2 ((n₀ j).1, (n₀ j).2) i)) ≤
        (R₀ : ℝ) + η + β)
    (hdp : ∀ j, eucNorm (fun i => pt2ToFin2 (p j) i - pt2ToFin2 ((p₀ j).1, (p₀ j).2) i) ≤
      (δ_p : ℝ)) :
    let n_eff : Fin 4 → Pt2 := fun j =>
      ((R_tip : ℝ)⁻¹ * ((p j).1 - (c j).1), (R_tip : ℝ)⁻¹ * ((p j).2 - (c j).2))
    HasQualityQ1 (fun j => wrench2D (p j) (n_eff j)) ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasQualityQ1_L2 (fun j => wrench2D (p j) (n_eff j)) ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasFormClosure (fun j => wrench2D (p j) (n_eff j)) := by
  intro n_eff
  unfold verifyRoughICR2D at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨hn₀, hwit⟩, hpos⟩
  obtain ⟨hRt_R, hη_R, hβ_R, hδp_R, hR0_R, htip_le⟩ := tipNormalBound_le_of_witnessQ hwit
  have hδn_nn : (0 : ℝ) ≤ δ_n_hi :=
    (tipNormalBound_nonneg hR0_R hη_R hβ_R hδp_R).trans htip_le
  have hfilt : ∀ j,
      (n_eff j).1 ^ 2 + (n_eff j).2 ^ 2 = 1 ∧
      ((n_eff j).1 - (n₀ j).1) ^ 2 + ((n_eff j).2 - (n₀ j).2) ^ 2 ≤ (δ_n_hi : ℝ) ^ 2 := by
    intro j
    have hn0j : eucNormSq (pt2ToFin2 ((n₀ j).1, (n₀ j).2)) = 1 := by
      simpa [eucNormSq_pt2] using congrArg (Rat.cast (K := ℝ)) (hn₀ j)
    have hf := finite_tip_normal_filter
      (pt2ToFin2 ((p₀ j).1, (p₀ j).2)) (pt2ToFin2 ((n₀ j).1, (n₀ j).2))
      (pt2ToFin2 (p j)) (pt2ToFin2 (c j)) hRt_R hη_R hβ_R hδp_R hR0_R hn0j
      (hcp j) (hco j) (hpo_lo j) (hpo_hi j) (hdp j)
    refine ⟨?_, ?_⟩
    · simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, n_eff] using hf.1
    · have hsq := (eucNorm_le_iff hδn_nn).1 (hf.2.trans htip_le)
      simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, n_eff] using hsq
  have hdp_sq : ∀ j, ((p j).1 - (p₀ j).1) ^ 2 + ((p j).2 - (p₀ j).2) ^ 2 ≤ (δ_p : ℝ) ^ 2 := by
    intro j
    simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using (eucNorm_le_iff hδp_R).1 (hdp j)
  exact verifyPosNormalICR2D_sound p₀ n₀ B₀ R C₀ lam_min δ_p δ_n_hi hpos p n_eff
    (fun j => le_of_eq (hfilt j).1) hdp_sq (fun j => (hfilt j).2)

/-- Computable exact-rational checker for Theorem 3.2b (3D 7-finger finite-tip rough ICR). -/
def verifyRoughICR3D
    (p₀ n₀ : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (R C₀ lam_min R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ) : Bool :=
  decide (∀ j : Fin 7, ∑ k : Fin 3, (n₀ j k) ^ 2 = 1) &&
  checkTipNormalWitnessQ R_tip R₀ η β δ_p s_hi δ_n_hi &&
  verifyPosNormalICR3D p₀ n₀ B₀ R C₀ lam_min δ_p δ_n_hi

theorem verifyRoughICR3D_sound
    (p₀ n₀ : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (R C₀ lam_min R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ)
    (hcert : verifyRoughICR3D p₀ n₀ B₀ R C₀ lam_min R_tip R₀ η β δ_p s_hi δ_n_hi = true)
    (p c : Fin 7 → Pt3)
    (hcp : ∀ j, eucNorm (fun i => c j i - p j i) = (R_tip : ℝ))
    (hco : ∀ j, (R_tip : ℝ) + R₀ - η ≤
      eucNorm (fun i => c j i - ((p₀ j i : ℝ) + (R₀ : ℝ) * (n₀ j i : ℝ))))
    (hpo_lo : ∀ j, (R₀ : ℝ) - η ≤
      eucNorm (fun i => p j i - ((p₀ j i : ℝ) + (R₀ : ℝ) * (n₀ j i : ℝ))))
    (hpo_hi : ∀ j,
      eucNorm (fun i => p j i - ((p₀ j i : ℝ) + (R₀ : ℝ) * (n₀ j i : ℝ))) ≤
        (R₀ : ℝ) + η + β)
    (hdp : ∀ j, eucNorm (fun i => p j i - (p₀ j i : ℝ)) ≤ (δ_p : ℝ)) :
    let n_eff : Fin 7 → Pt3 := fun j i => (R_tip : ℝ)⁻¹ * (p j i - c j i)
    HasQualityQ1 (fun j => wrench3D (p j) (n_eff j)) ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasQualityQ1_L2 (fun j => wrench3D (p j) (n_eff j)) ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasFormClosure (fun j => wrench3D (p j) (n_eff j)) := by
  intro n_eff
  unfold verifyRoughICR3D at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨hn₀, hwit⟩, hpos⟩
  obtain ⟨hRt_R, hη_R, hβ_R, hδp_R, hR0_R, htip_le⟩ := tipNormalBound_le_of_witnessQ hwit
  have hδn_nn : (0 : ℝ) ≤ δ_n_hi :=
    (tipNormalBound_nonneg hR0_R hη_R hβ_R hδp_R).trans htip_le
  have hfilt : ∀ j,
      (∑ k : Fin 3, (n_eff j k) ^ 2 = 1) ∧
      (∑ k : Fin 3, (n_eff j k - (n₀ j k : ℝ)) ^ 2 ≤ (δ_n_hi : ℝ) ^ 2) := by
    intro j
    have hn0j : eucNormSq (fun k => (n₀ j k : ℝ)) = 1 := by
      have := congrArg (Rat.cast : ℚ → ℝ) (hn₀ j)
      simpa [eucNormSq, Rat.cast_sum] using this
    have hf := finite_tip_normal_filter (fun k => (p₀ j k : ℝ)) (fun k => (n₀ j k : ℝ))
      (p j) (c j) hRt_R hη_R hβ_R hδp_R hR0_R hn0j (hcp j) (hco j) (hpo_lo j) (hpo_hi j) (hdp j)
    exact ⟨hf.1, (eucNorm_le_iff hδn_nn).1 (hf.2.trans htip_le)⟩
  have hdp_sq : ∀ j, ∑ k : Fin 3, (p j k - (p₀ j k : ℝ)) ^ 2 ≤ (δ_p : ℝ) ^ 2 := fun j =>
    (eucNorm_le_iff hδp_R).1 (hdp j)
  exact verifyPosNormalICR3D_sound p₀ n₀ B₀ R C₀ lam_min δ_p δ_n_hi hpos p n_eff
    (fun j => le_of_eq (hfilt j).1) hdp_sq (fun j => (hfilt j).2)

/-! ### 3. Exact Rational Coulomb Friction-Cone ICR Verifiers (2D & 3D) -/

/-- Computable exact-rational checker for Theorem 2.3a (2D Coulomb force-closure ICR). -/
def verifyCoulombICR2D {m : ℕ}
    (p₀ n₀ : Fin m → ℚ × ℚ) (idx : Fin 4 → Fin m) (s : Fin 4 → ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ lam_min μ_min δ_p δ_n : ℚ) : Bool :=
  let M : ℚ := 1 + μ_min
  let ε : ℚ := max (M * δ_n) (R * (M * δ_n) + M * δ_p)
  decide (0 ≤ R) &&
  decide (0 ≤ μ_min) &&
  decide (0 ≤ δ_p) &&
  decide (0 ≤ δ_n) &&
  decide (∀ j : Fin 4, |s j| ≤ 1) &&
  decide (∀ k : Fin m, (p₀ k).1 ^ 2 + (p₀ k).2 ^ 2 ≤ R ^ 2) &&
  decide (∀ k : Fin m, (n₀ k).1 ^ 2 + (n₀ k).2 ^ 2 = 1) &&
  verifyFormClosureICR
    (fun j => wrench2DQ (p₀ (idx j)) (coneRay2DQ (n₀ (idx j)) (s j) μ_min))
    B₀ C₀ lam_min ε

theorem verifyCoulombICR2D_sound {m : ℕ}
    (p₀ n₀ : Fin m → ℚ × ℚ) (idx : Fin 4 → Fin m) (s : Fin 4 → ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ lam_min μ_min δ_p δ_n : ℚ)
    (hcert : verifyCoulombICR2D p₀ n₀ idx s B₀ R C₀ lam_min μ_min δ_p δ_n = true)
    (p n : Fin m → Pt2) {μ : ℝ} (hμ : (μ_min : ℝ) ≤ μ)
    (hn : ∀ k, (n k).1 ^ 2 + (n k).2 ^ 2 = 1)
    (hdp : ∀ k, ((p k).1 - (p₀ k).1) ^ 2 + ((p k).2 - (p₀ k).2) ^ 2 ≤ (δ_p : ℝ) ^ 2)
    (hdn : ∀ k, ((n k).1 - (n₀ k).1) ^ 2 + ((n k).2 - (n₀ k).2) ^ 2 ≤ (δ_n : ℝ) ^ 2) :
    HasQualityQ1
      (fun j => wrench2D (p (idx j)) (coneRay2D (n (idx j)) (s j : ℝ) (μ_min : ℝ)))
      ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasForceClosure2D p n μ := by
  unfold verifyCoulombICR2D verifyFormClosureICR at hcert
  dsimp only at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨⟨⟨⟨hR, hμm⟩, hδp⟩, hδn⟩, hs⟩, hp₀⟩, _hn₀⟩,
    ⟨⟨⟨⟨⟨⟨⟨hC₀, hlam_pos⟩, _⟩, hWB⟩, hnorm⟩, hlam⟩, hneum⟩, hbary⟩⟩
  have hWB_R : augWrenchMat (fun j => wrench2D ((p₀ (idx j)).1, (p₀ (idx j)).2)
      (coneRay2D ((n₀ (idx j)).1, (n₀ (idx j)).2) (s j : ℝ) (μ_min : ℝ))) *
      matQToR B₀ = 1 := by
    have hRmat := matQToR_mul_eq_one hWB
    rw [augWrenchMatQ_cast] at hRmat
    have hweq : (fun j i => (wrench2DQ (p₀ (idx j)) (coneRay2DQ (n₀ (idx j)) (s j) μ_min) i : ℝ)) =
        (fun j => wrench2D ((p₀ (idx j)).1, (p₀ (idx j)).2)
          (coneRay2D ((n₀ (idx j)).1, (n₀ (idx j)).2) (s j : ℝ) (μ_min : ℝ))) := by
      ext j i
      have hc := congrFun (wrench2DQ_cast (p₀ (idx j)) (coneRay2DQ (n₀ (idx j)) (s j) μ_min)) i
      have hray := coneRay2DQ_cast (n₀ (idx j)) (s j) μ_min
      rw [hray] at hc
      exact hc
    rwa [hweq] at hRmat
  have hneum_R : 4 * (C₀ : ℝ) * max ((1 + (μ_min : ℝ)) * δ_n)
      ((R : ℝ) * ((1 + (μ_min : ℝ)) * δ_n) + (1 + (μ_min : ℝ)) * δ_p) ≤ 1 / 2 := by
    have := (Rat.cast_le (K := ℝ)).2 hneum
    push_cast at this; simpa using this
  have hbary_R : 2 * (C₀ : ℝ) ^ 2 * (4 * max ((1 + (μ_min : ℝ)) * δ_n)
      ((R : ℝ) * ((1 + (μ_min : ℝ)) * δ_n) + (1 + (μ_min : ℝ)) * δ_p)) ≤ (lam_min : ℝ) / 2 := by
    have := (Rat.cast_le (K := ℝ)).2 hbary
    push_cast at this; simpa using this
  exact icr_coulomb_forceClosure_2D
    (fun k => ((p₀ k).1, (p₀ k).2)) (fun k => ((n₀ k).1, (n₀ k).2))
    idx (fun j => (s j : ℝ)) (fun j => by exact_mod_cast hs j)
    (by exact_mod_cast hR) (by exact_mod_cast hC₀) (by exact_mod_cast hlam_pos)
    (by exact_mod_cast hμm) (by exact_mod_cast hδp) (by exact_mod_cast hδn)
    (fun k => by simpa using (Rat.cast_le (K := ℝ)).2 (hp₀ k)) (matQToR B₀) hWB_R
    (matQToR_rowSum_le hnorm)
    (fun j => by change (lam_min : ℝ) ≤ (B₀ j (Fin.last 3) : ℝ); exact_mod_cast hlam j)
    hneum_R hbary_R p n hμ hn hdp hdn

/-- Computable exact-rational checker for Theorem 2.3b (3D circular Coulomb force-closure ICR). -/
def verifyCoulombICR3D {m : ℕ}
    (p₀ n₀ : Fin m → Fin 3 → ℚ) (idx : Fin 7 → Fin m) (t : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (R C₀ lam_min μ_min δ_p δ_n : ℚ) : Bool :=
  let M : ℚ := 1 + μ_min
  let Ln : ℚ := 1 + 2 * μ_min
  let ε : ℚ := max (Ln * δ_n) (R * (Ln * δ_n) + M * δ_p)
  decide (0 ≤ R) &&
  decide (0 ≤ μ_min) &&
  decide (0 ≤ δ_p) &&
  decide (0 ≤ δ_n) &&
  decide (∀ j : Fin 7, ∑ k : Fin 3, (t j k) ^ 2 ≤ 1) &&
  decide (∀ k : Fin m, ∑ c : Fin 3, (p₀ k c) ^ 2 ≤ R ^ 2) &&
  decide (∀ k : Fin m, ∑ c : Fin 3, (n₀ k c) ^ 2 = 1) &&
  verifyFormClosureICR
    (fun j => wrench3DQ (p₀ (idx j)) (coneRay3DQ (n₀ (idx j)) (t j) μ_min))
    B₀ C₀ lam_min ε

theorem verifyCoulombICR3D_sound {m : ℕ}
    (p₀ n₀ : Fin m → Fin 3 → ℚ) (idx : Fin 7 → Fin m) (t : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (R C₀ lam_min μ_min δ_p δ_n : ℚ)
    (hcert : verifyCoulombICR3D p₀ n₀ idx t B₀ R C₀ lam_min μ_min δ_p δ_n = true)
    (p n : Fin m → Pt3) {μ : ℝ} (hμ : (μ_min : ℝ) ≤ μ)
    (hn : ∀ k, ∑ c : Fin 3, (n k c) ^ 2 = 1)
    (hdp : ∀ k, ∑ c : Fin 3, (p k c - (p₀ k c : ℝ)) ^ 2 ≤ (δ_p : ℝ) ^ 2)
    (hdn : ∀ k, ∑ c : Fin 3, (n k c - (n₀ k c : ℝ)) ^ 2 ≤ (δ_n : ℝ) ^ 2) :
    HasQualityQ1
      (fun j => wrench3D (p (idx j))
        (coneRay3D (n (idx j)) (fun c => (t j c : ℝ)) (μ_min : ℝ)))
      ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasForceClosure3D p n μ := by
  unfold verifyCoulombICR3D verifyFormClosureICR at hcert
  dsimp only at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨⟨⟨⟨hR, hμm⟩, hδp⟩, hδn⟩, ht⟩, hp₀⟩, hn₀⟩,
    ⟨⟨⟨⟨⟨⟨⟨hC₀, hlam_pos⟩, _⟩, hWB⟩, hnorm⟩, hlam⟩, hneum⟩, hbary⟩⟩
  have hWB_R : augWrenchMat (fun j => wrench3D (fun c => (p₀ (idx j) c : ℝ))
      (coneRay3D (fun c => (n₀ (idx j) c : ℝ)) (fun c => (t j c : ℝ)) (μ_min : ℝ))) *
      matQToR B₀ = 1 := by
    have hRmat := matQToR_mul_eq_one hWB
    rw [augWrenchMatQ_cast] at hRmat
    have hweq : (fun j i => (wrench3DQ (p₀ (idx j)) (coneRay3DQ (n₀ (idx j)) (t j) μ_min) i : ℝ)) =
        (fun j => wrench3D (fun c => (p₀ (idx j) c : ℝ))
          (coneRay3D (fun c => (n₀ (idx j) c : ℝ)) (fun c => (t j c : ℝ)) (μ_min : ℝ))) := by
      ext j i
      have hc := congrFun (wrench3DQ_cast (p₀ (idx j)) (coneRay3DQ (n₀ (idx j)) (t j) μ_min)) i
      have hray := coneRay3DQ_cast (n₀ (idx j)) (t j) μ_min
      rw [hray] at hc
      exact hc
    rwa [hweq] at hRmat
  have hneum_R : 7 * (C₀ : ℝ) * max ((1 + 2 * (μ_min : ℝ)) * δ_n)
      ((R : ℝ) * ((1 + 2 * (μ_min : ℝ)) * δ_n) + (1 + (μ_min : ℝ)) * δ_p) ≤ 1 / 2 := by
    have := (Rat.cast_le (K := ℝ)).2 hneum
    push_cast at this; simpa using this
  have hbary_R : 2 * (C₀ : ℝ) ^ 2 * (7 * max ((1 + 2 * (μ_min : ℝ)) * δ_n)
      ((R : ℝ) * ((1 + 2 * (μ_min : ℝ)) * δ_n) + (1 + (μ_min : ℝ)) * δ_p)) ≤ (lam_min : ℝ) / 2 := by
    have := (Rat.cast_le (K := ℝ)).2 hbary
    push_cast at this; simpa using this
  exact icr_coulomb_forceClosure_3D
    (fun k c => (p₀ k c : ℝ)) (fun k c => (n₀ k c : ℝ))
    idx (fun j c => (t j c : ℝ))
    (fun j => by have := (Rat.cast_le (K := ℝ)).2 (ht j); simpa [Rat.cast_sum] using this)
    (by exact_mod_cast hR) (by exact_mod_cast hC₀) (by exact_mod_cast hlam_pos)
    (by exact_mod_cast hμm) (by exact_mod_cast hδp) (by exact_mod_cast hδn)
    (fun k => by have := (Rat.cast_le (K := ℝ)).2 (hp₀ k); simpa [Rat.cast_sum] using this)
    (fun k => by have := congrArg (Rat.cast : ℚ → ℝ) (hn₀ k); simpa [Rat.cast_sum] using this)
    (matQToR B₀) hWB_R (matQToR_rowSum_le hnorm)
    (fun j => by change (lam_min : ℝ) ≤ (B₀ j (Fin.last 6) : ℝ); exact_mod_cast hlam j)
    hneum_R hbary_R p n hμ hn hdp hdn

/-! ### 4. Exact Rational Kinematic 4-Jaw Picket-Fence Verifier -/

/-- Computable exact-rational checker for Theorem 5.1 (`lemma_kinematic_picket_contraction`). -/
def verifyKinematicPicket
    (Q u : Fin 4 → ℚ × ℚ)
    (B_L : Matrix (Fin 4) (Fin 4) ℚ)
    (C_L h η lam : ℚ) : Bool :=
  decide (∀ i : Fin 4, chuckFunQ Q i = 0) &&
  decide (0 ≤ C_L) &&
  decide (0 ≤ η) &&
  decide (0 ≤ lam) &&
  decide (chuckMatrixQ u * B_L = 1) &&
  decide (∀ j : Fin 4, ∑ k : Fin 4, |B_L j k| ≤ C_L) &&
  decide (4 * C_L * lam ≤ 1 / 2) &&
  decide (8 * C_L * η ≤ h)

theorem verifyKinematicPicket_sound
    (Q u : Fin 4 → ℚ × ℚ)
    (B_L : Matrix (Fin 4) (Fin 4) ℚ)
    (C_L h η lam : ℚ)
    (hcert : verifyKinematicPicket Q u B_L C_L h η lam = true)
    (C : Fin 4 → ℝ → Pt2)
    (hE0 : ∀ k, ‖C k 0 - (((Q k).1 : ℝ), ((Q k).2 : ℝ))‖ ≤ (η : ℝ))
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-(h : ℝ)) h, ∀ t ∈ Set.Icc (-(h : ℝ)) h,
      ‖(C k s - (((Q k).1 : ℝ), ((Q k).2 : ℝ)) - s • (((u k).1 : ℝ), ((u k).2 : ℝ))) -
       (C k t - (((Q k).1 : ℝ), ((Q k).2 : ℝ)) - t • (((u k).1 : ℝ), ((u k).2 : ℝ)))‖ ≤
        (lam : ℝ) * |s - t|) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * (C_L : ℝ) * η ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ (h : ℝ) → IsSquareQuad (fun k => C k (t k)) → t = s) := by
  unfold verifyKinematicPicket at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨⟨⟨⟨hQ, hCL⟩, hη⟩, hlam⟩, hLB⟩, hnorm⟩, hcontr⟩, hrad⟩
  have hQ_R : IsSquareQuad (fun k => ((Q k).1, (Q k).2)) := by
    ext i
    have hi := congrArg (Rat.cast : ℚ → ℝ) (hQ i)
    fin_cases i <;>
      simpa [IsSquareQuad, chuckOp, chuckLinMap, chuckFun, chuckFunQ] using hi
  have hLB_R : chuckMatrix (fun k => ((u k).1, (u k).2)) * matQToR B_L = 1 := by
    rw [← chuckMatrixQ_cast]
    exact matQToR_mul_eq_one hLB
  let L_equiv := matToCLE (chuckMatrix (fun k => ((u k).1, (u k).2))) (matQToR B_L)
    hLB_R (rightInv_to_leftInv hLB_R)
  have hCL_R : (0 : ℝ) ≤ C_L := by exact_mod_cast hCL
  have hL_norm : ‖(L_equiv.symm : Vec 4 →L[ℝ] Vec 4)‖ ≤ (C_L : ℝ) := by
    rw [matToCLE_symm_toCLM]
    exact opNorm_matToCLM_le (matQToR B_L) hCL_R (matQToR_rowSum_le hnorm)
  have hcontr_R : 4 * (C_L : ℝ) * (lam : ℝ) ≤ 1 / 2 := by
    have := (Rat.cast_le (K := ℝ)).2 hcontr; push_cast at this; exact this
  have hrad_R : 8 * (C_L : ℝ) * (η : ℝ) ≤ (h : ℝ) := by
    have := (Rat.cast_le (K := ℝ)).2 hrad; push_cast at this; exact this
  exact lemma_kinematic_picket_contraction
    (fun k => ((Q k).1, (Q k).2)) (fun k => ((u k).1, (u k).2)) hQ_R
    L_equiv (matToCLE_toCLM _ _ hLB_R _) hCL_R (by exact_mod_cast hη) (by exact_mod_cast hlam)
    hL_norm C hE0 hELip hcontr_R hrad_R

/-! ### 5. Pure Kernel `decide +kernel` Smoke Checks for the Extended Checkers -/

theorem bm1_rough_cert_valid :
    verifyRoughICR2D bm1_p0Q bm1_n0Q bm1_B0Q
      (6 / 5) (5 / 4) (1 / 4) (1 / 2) 1 (1 / 350000) (1 / 2000000) (1 / 1000)
      (62 / 10000) (73 / 10000) = true := by
  decide +kernel

theorem bm4a_coulomb_cert_valid :
    verifyCoulombICR2D bm4a_p0Q bm4a_n0Q bm4a_idx bm4a_sQ bm4a_B0Q
      (3 / 2) (13 / 8) (3 / 16) (1 / 2) (1 / 1000) (1 / 1000) = true := by
  decide +kernel

theorem bm5a_kinematic_cert_valid :
    verifyKinematicPicket unitSquareQQ bm5a_uQ bm5a_BLQ
      (499 / 64) (1 / 100000) (1 / 200000000) (1 / 100) = true := by
  decide +kernel

theorem bm5b_kinematic_cert_valid :
    verifyKinematicPicket unitSquareQQ bm5b_uQ bm5b_BLQ
      (147 / 64) (1 / 1000) (1 / 100000) (1 / 100) = true := by
  decide +kernel

/-! ### 6. Exact Rational Rough Coulomb ICR (2D & 3D) and Joint Kinematic+Closure Verifiers -/

/-- Computable exact-rational checker for Theorem 3.3a (2D finite-tip rough Coulomb ICR). -/
def verifyRoughCoulombICR2D {m : ℕ}
    (p₀ n₀ : Fin m → ℚ × ℚ) (idx : Fin 4 → Fin m) (s : Fin 4 → ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ lam_min μ_min R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ) : Bool :=
  decide (∀ k : Fin m, (n₀ k).1 ^ 2 + (n₀ k).2 ^ 2 = 1) &&
  checkTipNormalWitnessQ R_tip R₀ η β δ_p s_hi δ_n_hi &&
  verifyCoulombICR2D p₀ n₀ idx s B₀ R C₀ lam_min μ_min δ_p δ_n_hi

theorem verifyRoughCoulombICR2D_sound {m : ℕ}
    (p₀ n₀ : Fin m → ℚ × ℚ) (idx : Fin 4 → Fin m) (s : Fin 4 → ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ lam_min μ_min R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ)
    (hcert : verifyRoughCoulombICR2D p₀ n₀ idx s B₀ R C₀ lam_min μ_min
      R_tip R₀ η β δ_p s_hi δ_n_hi = true)
    (p c : Fin m → Pt2) {μ : ℝ} (hμ : (μ_min : ℝ) ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => pt2ToFin2 (c k) i - pt2ToFin2 (p k) i) = (R_tip : ℝ))
    (hco : ∀ k, (R_tip : ℝ) + R₀ - η ≤
      eucNorm (fun i => pt2ToFin2 (c k) i -
        (pt2ToFin2 ((p₀ k).1, (p₀ k).2) i + (R₀ : ℝ) * pt2ToFin2 ((n₀ k).1, (n₀ k).2) i)))
    (hpo_lo : ∀ k, (R₀ : ℝ) - η ≤
      eucNorm (fun i => pt2ToFin2 (p k) i -
        (pt2ToFin2 ((p₀ k).1, (p₀ k).2) i + (R₀ : ℝ) * pt2ToFin2 ((n₀ k).1, (n₀ k).2) i)))
    (hpo_hi : ∀ k,
      eucNorm (fun i => pt2ToFin2 (p k) i -
        (pt2ToFin2 ((p₀ k).1, (p₀ k).2) i + (R₀ : ℝ) * pt2ToFin2 ((n₀ k).1, (n₀ k).2) i)) ≤
        (R₀ : ℝ) + η + β)
    (hdp : ∀ k, eucNorm (fun i => pt2ToFin2 (p k) i - pt2ToFin2 ((p₀ k).1, (p₀ k).2) i) ≤
      (δ_p : ℝ)) :
    let n_eff : Fin m → Pt2 := fun k =>
      ((R_tip : ℝ)⁻¹ * ((p k).1 - (c k).1), (R_tip : ℝ)⁻¹ * ((p k).2 - (c k).2))
    HasQualityQ1
      (fun j => wrench2D (p (idx j)) (coneRay2D (n_eff (idx j)) (s j : ℝ) (μ_min : ℝ)))
      ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasForceClosure2D p n_eff μ := by
  intro n_eff
  unfold verifyRoughCoulombICR2D at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨hn₀, hwit⟩, hcoul⟩
  obtain ⟨hRt_R, hη_R, hβ_R, hδp_R, hR0_R, htip_le⟩ := tipNormalBound_le_of_witnessQ hwit
  have hδn_nn : (0 : ℝ) ≤ δ_n_hi :=
    (tipNormalBound_nonneg hR0_R hη_R hβ_R hδp_R).trans htip_le
  have hfilt : ∀ k,
      (n_eff k).1 ^ 2 + (n_eff k).2 ^ 2 = 1 ∧
      ((n_eff k).1 - (n₀ k).1) ^ 2 + ((n_eff k).2 - (n₀ k).2) ^ 2 ≤ (δ_n_hi : ℝ) ^ 2 := by
    intro k
    have hn0k : eucNormSq (pt2ToFin2 ((n₀ k).1, (n₀ k).2)) = 1 := by
      simpa [eucNormSq_pt2] using congrArg (Rat.cast (K := ℝ)) (hn₀ k)
    have hf := finite_tip_normal_filter
      (pt2ToFin2 ((p₀ k).1, (p₀ k).2)) (pt2ToFin2 ((n₀ k).1, (n₀ k).2))
      (pt2ToFin2 (p k)) (pt2ToFin2 (c k)) hRt_R hη_R hβ_R hδp_R hR0_R hn0k
      (hcp k) (hco k) (hpo_lo k) (hpo_hi k) (hdp k)
    refine ⟨?_, ?_⟩
    · simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, n_eff] using hf.1
    · simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2, n_eff] using
        (eucNorm_le_iff hδn_nn).1 (hf.2.trans htip_le)
  have hdp_sq : ∀ k, ((p k).1 - (p₀ k).1) ^ 2 + ((p k).2 - (p₀ k).2) ^ 2 ≤ (δ_p : ℝ) ^ 2 := fun k => by
    simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using (eucNorm_le_iff hδp_R).1 (hdp k)
  exact verifyCoulombICR2D_sound p₀ n₀ idx s B₀ R C₀ lam_min μ_min δ_p δ_n_hi hcoul
    p n_eff hμ (fun k => (hfilt k).1) hdp_sq (fun k => (hfilt k).2)

/-- Computable exact-rational checker for Theorem 3.3b (3D finite-tip rough Coulomb ICR, e.g.,
`m = 4` spatial fingers). -/
def verifyRoughCoulombICR3D {m : ℕ}
    (p₀ n₀ : Fin m → Fin 3 → ℚ) (idx : Fin 7 → Fin m) (t : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (R C₀ lam_min μ_min R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ) : Bool :=
  decide (∀ k : Fin m, ∑ c : Fin 3, (n₀ k c) ^ 2 = 1) &&
  checkTipNormalWitnessQ R_tip R₀ η β δ_p s_hi δ_n_hi &&
  verifyCoulombICR3D p₀ n₀ idx t B₀ R C₀ lam_min μ_min δ_p δ_n_hi

theorem verifyRoughCoulombICR3D_sound {m : ℕ}
    (p₀ n₀ : Fin m → Fin 3 → ℚ) (idx : Fin 7 → Fin m) (t : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (R C₀ lam_min μ_min R_tip R₀ η β δ_p s_hi δ_n_hi : ℚ)
    (hcert : verifyRoughCoulombICR3D p₀ n₀ idx t B₀ R C₀ lam_min μ_min
      R_tip R₀ η β δ_p s_hi δ_n_hi = true)
    (p c : Fin m → Pt3) {μ : ℝ} (hμ : (μ_min : ℝ) ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => c k i - p k i) = (R_tip : ℝ))
    (hco : ∀ k, (R_tip : ℝ) + R₀ - η ≤
      eucNorm (fun i => c k i - ((p₀ k i : ℝ) + (R₀ : ℝ) * (n₀ k i : ℝ))))
    (hpo_lo : ∀ k, (R₀ : ℝ) - η ≤
      eucNorm (fun i => p k i - ((p₀ k i : ℝ) + (R₀ : ℝ) * (n₀ k i : ℝ))))
    (hpo_hi : ∀ k,
      eucNorm (fun i => p k i - ((p₀ k i : ℝ) + (R₀ : ℝ) * (n₀ k i : ℝ))) ≤
        (R₀ : ℝ) + η + β)
    (hdp : ∀ k, eucNorm (fun i => p k i - (p₀ k i : ℝ)) ≤ (δ_p : ℝ)) :
    let n_eff : Fin m → Pt3 := fun k i => (R_tip : ℝ)⁻¹ * (p k i - c k i)
    HasQualityQ1
      (fun j => wrench3D (p (idx j))
        (coneRay3D (n_eff (idx j)) (fun i => (t j i : ℝ)) (μ_min : ℝ)))
      ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasForceClosure3D p n_eff μ := by
  intro n_eff
  unfold verifyRoughCoulombICR3D at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨hn₀, hwit⟩, hcoul⟩
  obtain ⟨hRt_R, hη_R, hβ_R, hδp_R, hR0_R, htip_le⟩ := tipNormalBound_le_of_witnessQ hwit
  have hδn_nn : (0 : ℝ) ≤ δ_n_hi :=
    (tipNormalBound_nonneg hR0_R hη_R hβ_R hδp_R).trans htip_le
  have hfilt : ∀ k,
      (∑ i : Fin 3, (n_eff k i) ^ 2 = 1) ∧
      (∑ i : Fin 3, (n_eff k i - (n₀ k i : ℝ)) ^ 2 ≤ (δ_n_hi : ℝ) ^ 2) := by
    intro k
    have hn0k : eucNormSq (fun i => (n₀ k i : ℝ)) = 1 := by
      have := congrArg (Rat.cast : ℚ → ℝ) (hn₀ k)
      simpa [eucNormSq, Rat.cast_sum] using this
    have hf := finite_tip_normal_filter (fun i => (p₀ k i : ℝ)) (fun i => (n₀ k i : ℝ))
      (p k) (c k) hRt_R hη_R hβ_R hδp_R hR0_R hn0k (hcp k) (hco k) (hpo_lo k) (hpo_hi k) (hdp k)
    exact ⟨hf.1, (eucNorm_le_iff hδn_nn).1 (hf.2.trans htip_le)⟩
  have hdp_sq : ∀ k, ∑ i : Fin 3, (p k i - (p₀ k i : ℝ)) ^ 2 ≤ (δ_p : ℝ) ^ 2 := fun k =>
    (eucNorm_le_iff hδp_R).1 (hdp k)
  exact verifyCoulombICR3D_sound p₀ n₀ idx t B₀ R C₀ lam_min μ_min δ_p δ_n_hi hcoul
    p n_eff hμ (fun k => (hfilt k).1) hdp_sq (fun k => (hfilt k).2)

/-- Computable exact-rational checker for Theorem 5.2 (joint 4-jaw square chuck kinematic
contraction + drift coupling `2 ((M_u + lam) · 8 C_L η + η)² ≤ δ_p²` + form-closure ICR). -/
def verifyJointKinematicFormClosure
    (Q u n₀ : Fin 4 → ℚ × ℚ)
    (B_L B_W : Matrix (Fin 4) (Fin 4) ℚ)
    (R M_u C_L h η lam C₀ lam_min δ_p δ_n : ℚ) : Bool :=
  decide (∀ j : Fin 4, max |(u j).1| |(u j).2| ≤ M_u) &&
  decide (2 * ((M_u + lam) * (8 * C_L * η) + η) ^ 2 ≤ δ_p ^ 2) &&
  verifyKinematicPicket Q u B_L C_L h η lam &&
  verifyPosNormalICR2D Q n₀ B_W R C₀ lam_min δ_p δ_n

theorem verifyJointKinematicFormClosure_sound
    (Q u n₀ : Fin 4 → ℚ × ℚ)
    (B_L B_W : Matrix (Fin 4) (Fin 4) ℚ)
    (R M_u C_L h η lam C₀ lam_min δ_p δ_n : ℚ)
    (hcert : verifyJointKinematicFormClosure Q u n₀ B_L B_W
      R M_u C_L h η lam C₀ lam_min δ_p δ_n = true)
    (C n_arc : Fin 4 → ℝ → Pt2)
    (hE0 : ∀ k, ‖C k 0 - (((Q k).1 : ℝ), ((Q k).2 : ℝ))‖ ≤ (η : ℝ))
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-(h : ℝ)) h, ∀ t ∈ Set.Icc (-(h : ℝ)) h,
      ‖(C k s - (((Q k).1 : ℝ), ((Q k).2 : ℝ)) - s • (((u k).1 : ℝ), ((u k).2 : ℝ))) -
       (C k t - (((Q k).1 : ℝ), ((Q k).2 : ℝ)) - t • (((u k).1 : ℝ), ((u k).2 : ℝ)))‖ ≤
        (lam : ℝ) * |s - t|)
    (hn_unit : ∀ k, ∀ s ∈ Set.Icc (-(h : ℝ)) h, (n_arc k s).1 ^ 2 + (n_arc k s).2 ^ 2 ≤ 1)
    (hn_close : ∀ k, ∀ s ∈ Set.Icc (-(h : ℝ)) h,
      ((n_arc k s).1 - (n₀ k).1) ^ 2 + ((n_arc k s).2 - (n₀ k).2) ^ 2 ≤ (δ_n : ℝ) ^ 2) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * (C_L : ℝ) * η ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ (h : ℝ) → IsSquareQuad (fun k => C k (t k)) → t = s) ∧
      HasQualityQ1 (fun k => wrench2D (C k (s k)) (n_arc k (s k)))
        ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasQualityQ1_L2 (fun k => wrench2D (C k (s k)) (n_arc k (s k)))
        ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasFormClosure (fun k => wrench2D (C k (s k)) (n_arc k (s k))) := by
  unfold verifyJointKinematicFormClosure at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨hu, hdrift⟩, hkin⟩, hpos⟩
  obtain ⟨s, hs_norm, hsq, huniq⟩ :=
    verifyKinematicPicket_sound Q u B_L C_L h η lam hkin C hE0 hELip
  unfold verifyKinematicPicket at hkin
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hkin
  rcases hkin with ⟨⟨⟨⟨⟨⟨⟨_, hCL⟩, hη⟩, hlam⟩, _⟩, _⟩, _⟩, hrad⟩
  have hCL_R : (0 : ℝ) ≤ C_L := by exact_mod_cast hCL
  have hη_R : (0 : ℝ) ≤ η := by exact_mod_cast hη
  have hlam_R : (0 : ℝ) ≤ lam := by exact_mod_cast hlam
  have hrad_R : 8 * (C_L : ℝ) * (η : ℝ) ≤ (h : ℝ) := by
    have := (Rat.cast_le (K := ℝ)).2 hrad; push_cast at this; exact this
  have hdrift_R : 2 * (((M_u : ℝ) + lam) * (8 * C_L * η) + η) ^ 2 ≤ (δ_p : ℝ) ^ 2 := by
    have := (Rat.cast_le (K := ℝ)).2 hdrift; push_cast at this; exact this
  have hρ_nn : 0 ≤ 8 * (C_L : ℝ) * η := by positivity
  have hs_mem : ∀ k, s k ∈ Set.Icc (-(h : ℝ)) h := fun k =>
    abs_le.1 (((norm_vec_le_iff hρ_nn).1 hs_norm k).trans hrad_R)
  have hu_R : ∀ k : Fin 4, ‖(((u k).1 : ℝ), ((u k).2 : ℝ))‖ ≤ (M_u : ℝ) := fun k => by
    rw [norm_pt2_eq]
    have := (Rat.cast_le (K := ℝ)).2 (hu k)
    simpa [Rat.cast_max, Rat.cast_abs] using this
  have hdp : ∀ k, ((C k (s k)).1 - (Q k).1) ^ 2 + ((C k (s k)).2 - (Q k).2) ^ 2 ≤ (δ_p : ℝ) ^ 2 := by
    intro k
    have hd := picket_contact_drift_le (hu_R k) hlam_R hρ_nn hrad_R
      ((norm_vec_le_iff hρ_nn).1 hs_norm k) (hE0 k) (hELip k)
    have hsq2 := sq_add_sq_le_two_norm_sq (C k (s k) - (((Q k).1 : ℝ), ((Q k).2 : ℝ)))
    have hpow := pow_le_pow_left₀ (norm_nonneg _) hd 2
    simp only [Prod.fst_sub, Prod.snd_sub] at hsq2
    linarith
  have hfc := verifyPosNormalICR2D_sound Q n₀ B_W R C₀ lam_min δ_p δ_n hpos
    (fun k => C k (s k)) (fun k => n_arc k (s k))
    (fun k => hn_unit k (s k) (hs_mem k)) hdp (fun k => hn_close k (s k) (hs_mem k))
  exact ⟨s, hs_norm, hsq, huniq, hfc.1, hfc.2.1, hfc.2.2⟩

/-- Computable exact-rational checker for Theorem 5.3 (joint 4-jaw square chuck kinematic
contraction + drift coupling + exact 2D Coulomb force-closure ICR). -/
def verifyJointKinematicCoulomb
    (Q u n₀ : Fin 4 → ℚ × ℚ)
    (idx : Fin 4 → Fin 4) (ray_s : Fin 4 → ℚ)
    (B_L B_W : Matrix (Fin 4) (Fin 4) ℚ)
    (R M_u C_L h η lam C₀ lam_min μ_min δ_p δ_n : ℚ) : Bool :=
  decide (∀ j : Fin 4, max |(u j).1| |(u j).2| ≤ M_u) &&
  decide (2 * ((M_u + lam) * (8 * C_L * η) + η) ^ 2 ≤ δ_p ^ 2) &&
  verifyKinematicPicket Q u B_L C_L h η lam &&
  verifyCoulombICR2D Q n₀ idx ray_s B_W R C₀ lam_min μ_min δ_p δ_n

theorem verifyJointKinematicCoulomb_sound
    (Q u n₀ : Fin 4 → ℚ × ℚ)
    (idx : Fin 4 → Fin 4) (ray_s : Fin 4 → ℚ)
    (B_L B_W : Matrix (Fin 4) (Fin 4) ℚ)
    (R M_u C_L h η lam C₀ lam_min μ_min δ_p δ_n : ℚ)
    (hcert : verifyJointKinematicCoulomb Q u n₀ idx ray_s B_L B_W
      R M_u C_L h η lam C₀ lam_min μ_min δ_p δ_n = true)
    (C n_arc : Fin 4 → ℝ → Pt2) {μ : ℝ} (hμ : (μ_min : ℝ) ≤ μ)
    (hE0 : ∀ k, ‖C k 0 - (((Q k).1 : ℝ), ((Q k).2 : ℝ))‖ ≤ (η : ℝ))
    (hELip : ∀ k, ∀ s ∈ Set.Icc (-(h : ℝ)) h, ∀ t ∈ Set.Icc (-(h : ℝ)) h,
      ‖(C k s - (((Q k).1 : ℝ), ((Q k).2 : ℝ)) - s • (((u k).1 : ℝ), ((u k).2 : ℝ))) -
       (C k t - (((Q k).1 : ℝ), ((Q k).2 : ℝ)) - t • (((u k).1 : ℝ), ((u k).2 : ℝ)))‖ ≤
        (lam : ℝ) * |s - t|)
    (hn_unit : ∀ k, ∀ s ∈ Set.Icc (-(h : ℝ)) h, (n_arc k s).1 ^ 2 + (n_arc k s).2 ^ 2 = 1)
    (hn_close : ∀ k, ∀ s ∈ Set.Icc (-(h : ℝ)) h,
      ((n_arc k s).1 - (n₀ k).1) ^ 2 + ((n_arc k s).2 - (n₀ k).2) ^ 2 ≤ (δ_n : ℝ) ^ 2) :
    ∃ s : Vec 4, ‖s‖ ≤ 8 * (C_L : ℝ) * η ∧
      IsSquareQuad (fun k => C k (s k)) ∧
      (∀ t : Vec 4, ‖t‖ ≤ (h : ℝ) → IsSquareQuad (fun k => C k (t k)) → t = s) ∧
      HasQualityQ1
        (fun j => wrench2D (C (idx j) (s (idx j)))
          (coneRay2D (n_arc (idx j) (s (idx j))) (ray_s j : ℝ) (μ_min : ℝ)))
        ((lam_min : ℝ) / (4 * (C₀ : ℝ))) ∧
      HasForceClosure2D (fun k => C k (s k)) (fun k => n_arc k (s k)) μ := by
  unfold verifyJointKinematicCoulomb at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨hu, hdrift⟩, hkin⟩, hcoul⟩
  obtain ⟨s, hs_norm, hsq, huniq⟩ :=
    verifyKinematicPicket_sound Q u B_L C_L h η lam hkin C hE0 hELip
  unfold verifyKinematicPicket at hkin
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hkin
  rcases hkin with ⟨⟨⟨⟨⟨⟨⟨_, hCL⟩, hη⟩, hlam⟩, _⟩, _⟩, _⟩, hrad⟩
  have hCL_R : (0 : ℝ) ≤ C_L := by exact_mod_cast hCL
  have hη_R : (0 : ℝ) ≤ η := by exact_mod_cast hη
  have hlam_R : (0 : ℝ) ≤ lam := by exact_mod_cast hlam
  have hrad_R : 8 * (C_L : ℝ) * (η : ℝ) ≤ (h : ℝ) := by
    have := (Rat.cast_le (K := ℝ)).2 hrad; push_cast at this; exact this
  have hdrift_R : 2 * (((M_u : ℝ) + lam) * (8 * C_L * η) + η) ^ 2 ≤ (δ_p : ℝ) ^ 2 := by
    have := (Rat.cast_le (K := ℝ)).2 hdrift; push_cast at this; exact this
  have hρ_nn : 0 ≤ 8 * (C_L : ℝ) * η := by positivity
  have hs_mem : ∀ k, s k ∈ Set.Icc (-(h : ℝ)) h := fun k =>
    abs_le.1 (((norm_vec_le_iff hρ_nn).1 hs_norm k).trans hrad_R)
  have hu_R : ∀ k : Fin 4, ‖(((u k).1 : ℝ), ((u k).2 : ℝ))‖ ≤ (M_u : ℝ) := fun k => by
    rw [norm_pt2_eq]
    have := (Rat.cast_le (K := ℝ)).2 (hu k)
    simpa [Rat.cast_max, Rat.cast_abs] using this
  have hdp : ∀ k, ((C k (s k)).1 - (Q k).1) ^ 2 + ((C k (s k)).2 - (Q k).2) ^ 2 ≤ (δ_p : ℝ) ^ 2 := by
    intro k
    have hd := picket_contact_drift_le (hu_R k) hlam_R hρ_nn hrad_R
      ((norm_vec_le_iff hρ_nn).1 hs_norm k) (hE0 k) (hELip k)
    have hsq2 := sq_add_sq_le_two_norm_sq (C k (s k) - (((Q k).1 : ℝ), ((Q k).2 : ℝ)))
    have hpow := pow_le_pow_left₀ (norm_nonneg _) hd 2
    simp only [Prod.fst_sub, Prod.snd_sub] at hsq2
    linarith
  have hfc := verifyCoulombICR2D_sound Q n₀ idx ray_s B_W R C₀ lam_min μ_min δ_p δ_n hcoul
    (fun k => C k (s k)) (fun k => n_arc k (s k)) hμ
    (fun k => hn_unit k (s k) (hs_mem k)) hdp (fun k => hn_close k (s k) (hs_mem k))
  exact ⟨s, hs_norm, hsq, huniq, hfc.1, hfc.2⟩

theorem bm4b_rough_coulomb_cert_valid :
    verifyRoughCoulombICR3D bm4b_p0Q bm4b_n0Q bm4b_idx bm4b_tQ bm4b_B0Q
      1 (13 / 4) (5 / 72) (1 / 2) (1 / 2) 1 (1 / 10000000000) (1 / 80000000000)
      (1 / 200000) (36 / 1000000) (42 / 1000000) = true := by
  decide +kernel

theorem bm5a_joint_cert_valid :
    verifyJointKinematicFormClosure unitSquareQQ bm5a_uQ bm5a_n0Q bm5a_BLQ bm5a_BWQ
      1 8 (499 / 64) (1 / 100000) (1 / 200000000) (1 / 100) (313 / 20) (1 / 20)
      (1 / 200000) (1 / 200000) = true := by
  decide +kernel

theorem bm5b_joint_cert_valid :
    verifyJointKinematicFormClosure unitSquareQQ bm5b_uQ bm5b_n0Q bm5b_BLQ bm5b_BWQ
      1 (4 / 3) (147 / 64) (1 / 1000) (1 / 100000) (1 / 100) (269 / 144) (1 / 16)
      (1 / 2000) (1 / 2000) = true := by
  decide +kernel

theorem bm5c_joint_coulomb_cert_valid :
    verifyJointKinematicCoulomb unitSquareQQ bm5b_uQ bm5b_n0Q bm5c_idx bm5c_sQ bm5b_BLQ bm5c_BWQ
      1 (4 / 3) (147 / 64) (1 / 1000) (1 / 20000) (1 / 100) (135 / 112) (3 / 16) (1 / 2)
      (1 / 400) (1 / 400) = true := by
  decide +kernel

/-! ### 7. Exact Rational Meso-Rough & Macro-Caging Verifiers (Theorems 6.1–6.4, 7.3) -/

/-- Computable exact-rational checker for Theorem 6.3 (`componentwise_formClosure_stability`). -/
def verifyComponentwiseICR {d : ℕ}
    (w₀ : Fin (d + 1) → Fin d → ℚ)
    (B₀ : Matrix (Fin (d + 1)) (Fin (d + 1)) ℚ)
    (Δ : Fin d → Fin (d + 1) → ℚ)
    (C₀ θ δ_b lam_eff : ℚ) : Bool :=
  decide (0 < C₀) &&
  decide (0 ≤ θ) &&
  decide (θ < 1) &&
  decide (0 ≤ δ_b) &&
  decide (0 < lam_eff) &&
  decide (∀ i : Fin d, ∀ j : Fin (d + 1), 0 ≤ Δ i j) &&
  decide (augWrenchMatQ w₀ * B₀ = 1) &&
  decide (∀ r : Fin (d + 1), ∑ k : Fin (d + 1), |B₀ r k| ≤ C₀) &&
  decide (∀ r : Fin (d + 1),
    ∑ i : Fin d, |B₀ r i.castSucc| * (∑ j : Fin (d + 1), Δ i j) ≤ θ) &&
  decide (∀ r : Fin (d + 1),
    ∑ i : Fin d, |B₀ r i.castSucc| * (∑ j : Fin (d + 1), Δ i j * |B₀ j (Fin.last d)|) ≤ δ_b) &&
  decide (∀ r : Fin (d + 1), δ_b ≤ (1 - θ) * (B₀ r (Fin.last d) - lam_eff))

theorem verifyComponentwiseICR_sound {d : ℕ}
    (w₀ : Fin (d + 1) → Fin d → ℚ)
    (B₀ : Matrix (Fin (d + 1)) (Fin (d + 1)) ℚ)
    (Δ : Fin d → Fin (d + 1) → ℚ)
    (C₀ θ δ_b lam_eff : ℚ)
    (hcert : verifyComponentwiseICR w₀ B₀ Δ C₀ θ δ_b lam_eff = true)
    (w : Fin (d + 1) → Vec d)
    (hw : ∀ j i, |w j i - (w₀ j i : ℝ)| ≤ (Δ i j : ℝ)) :
    HasQualityQ1 w ((lam_eff : ℝ) * (1 - (θ : ℝ)) / (C₀ : ℝ)) ∧
      HasQualityQ1_L2 w ((lam_eff : ℝ) * (1 - (θ : ℝ)) / (C₀ : ℝ)) ∧
      HasFormClosure w := by
  unfold verifyComponentwiseICR at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hC₀, hθ_nn⟩, hθ_lt⟩, hδb_nn⟩, hlam_pos⟩, _hΔ_nn⟩, hWB⟩, hnorm⟩, hθ⟩, hδb⟩, hlam⟩
  have hWB_R : augWrenchMat (fun j i => (w₀ j i : ℝ)) * matQToR B₀ = 1 := by
    have hR := matQToR_mul_eq_one hWB
    rwa [augWrenchMatQ_cast] at hR
  have hθ_lt_R : (θ : ℝ) < 1 := by exact_mod_cast hθ_lt
  have h1m_pos : (0 : ℝ) < 1 - (θ : ℝ) := by linarith
  refine componentwise_formClosure_stability
    (fun j i => (w₀ j i : ℝ)) (matQToR B₀) (fun i j => (Δ i j : ℝ))
    (C₀ := (C₀ : ℝ)) (θ := (θ : ℝ)) (δ_b := (δ_b : ℝ)) (lam_eff := (lam_eff : ℝ))
    hWB_R (by exact_mod_cast hC₀) (by exact_mod_cast hθ_nn) hθ_lt_R
    (by exact_mod_cast hδb_nn) (by exact_mod_cast hlam_pos)
    (matQToR_rowSum_le hnorm) ?_ ?_ ?_ w hw
  · intro r
    have := (Rat.cast_le (K := ℝ)).2 (hθ r)
    simpa [matQToR, Rat.cast_sum, Rat.cast_mul, Rat.cast_abs] using this
  · intro r
    have := (Rat.cast_le (K := ℝ)).2 (hδb r)
    simpa [matQToR, Rat.cast_sum, Rat.cast_mul, Rat.cast_abs] using this
  · intro r
    have hq := (Rat.cast_le (K := ℝ)).2 (hlam r)
    push_cast at hq
    have hdiv : (δ_b : ℝ) / (1 - (θ : ℝ)) ≤ (B₀ r (Fin.last d) : ℝ) - (lam_eff : ℝ) :=
      (div_le_iff₀ h1m_pos).2 (by nlinarith)
    change (lam_eff : ℝ) ≤ (B₀ r (Fin.last d) : ℝ) - (δ_b : ℝ) / (1 - (θ : ℝ))
    linarith

/-- Computable exact-rational checker for 2D frictionless flat-face rough grasping
(`flat_tip_normal_filter` + `componentwise_formClosure_stability`, zero `Real.sqrt`). -/
def verifyFlatRoughICR2D
    (p₀ n₀ : Fin 4 → ℚ × ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ θ δ_b lam_eff R_tip η δ_p δ_n_hi : ℚ) : Bool :=
  let ε : ℚ := max δ_n_hi (R * δ_n_hi + δ_p)
  decide (0 ≤ R) &&
  decide (0 < R_tip) &&
  decide (0 ≤ η) &&
  decide (0 ≤ δ_p) &&
  decide (0 ≤ δ_n_hi) &&
  decide (∀ j : Fin 4, (p₀ j).1 ^ 2 + (p₀ j).2 ^ 2 ≤ R ^ 2) &&
  decide (∀ j : Fin 4, (n₀ j).1 ^ 2 + (n₀ j).2 ^ 2 = 1) &&
  decide (4 * η ≤ R_tip * δ_n_hi ^ 2) &&
  verifyComponentwiseICR (fun j => wrench2DQ (p₀ j) (n₀ j)) B₀ (fun _ _ => ε) C₀ θ δ_b lam_eff

theorem verifyFlatRoughICR2D_sound
    (p₀ n₀ : Fin 4 → ℚ × ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (R C₀ θ δ_b lam_eff R_tip η δ_p δ_n_hi : ℚ)
    (hcert : verifyFlatRoughICR2D p₀ n₀ B₀ R C₀ θ δ_b lam_eff R_tip η δ_p δ_n_hi = true)
    (p c : Fin 4 → Pt2)
    (hcp : ∀ k, eucNorm (fun i => pt2ToFin2 (c k) i - pt2ToFin2 (p k) i) = (R_tip : ℝ))
    (hinner : ∀ k, (R_tip : ℝ) - (η : ℝ) ≤
      ∑ i : Fin 2, (pt2ToFin2 (c k) i - pt2ToFin2 ((p₀ k).1, (p₀ k).2) i) *
        (-pt2ToFin2 ((n₀ k).1, (n₀ k).2) i))
    (houter : ∀ k,
      ∑ i : Fin 2, (pt2ToFin2 (p k) i - pt2ToFin2 ((p₀ k).1, (p₀ k).2) i) *
        (-pt2ToFin2 ((n₀ k).1, (n₀ k).2) i) ≤ (η : ℝ))
    (hdp : ∀ k, ((p k).1 - (p₀ k).1) ^ 2 + ((p k).2 - (p₀ k).2) ^ 2 ≤ (δ_p : ℝ) ^ 2) :
    let n_eff : Fin 4 → Pt2 := fun k =>
      ((R_tip : ℝ)⁻¹ * ((p k).1 - (c k).1), (R_tip : ℝ)⁻¹ * ((p k).2 - (c k).2))
    HasQualityQ1 (fun j => wrench2D (p j) (n_eff j))
        ((lam_eff : ℝ) * (1 - (θ : ℝ)) / (C₀ : ℝ)) ∧
      HasQualityQ1_L2 (fun j => wrench2D (p j) (n_eff j))
        ((lam_eff : ℝ) * (1 - (θ : ℝ)) / (C₀ : ℝ)) ∧
      HasFormClosure (fun j => wrench2D (p j) (n_eff j)) := by
  intro n_eff
  unfold verifyFlatRoughICR2D at hcert
  dsimp only at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨⟨⟨⟨⟨hR, hRtip⟩, hη⟩, hδp⟩, hδn⟩, hp₀⟩, hn₀⟩, hwit⟩, hcw⟩
  have hR_R : (0 : ℝ) ≤ R := by exact_mod_cast hR
  have hRt_R : (0 : ℝ) < R_tip := by exact_mod_cast hRtip
  have hη_R : (0 : ℝ) ≤ η := by exact_mod_cast hη
  have hδp_R : (0 : ℝ) ≤ δ_p := by exact_mod_cast hδp
  have hδn_R : (0 : ℝ) ≤ δ_n_hi := by exact_mod_cast hδn
  have hwit_R : 4 * (η : ℝ) / (R_tip : ℝ) ≤ (δ_n_hi : ℝ) ^ 2 := by
    have hq := (Rat.cast_le (K := ℝ)).2 hwit; push_cast at hq
    exact (div_le_iff₀ hRt_R).2 (by linarith)
  refine verifyComponentwiseICR_sound (fun j => wrench2DQ (p₀ j) (n₀ j)) B₀
    (fun _ _ => max δ_n_hi (R * δ_n_hi + δ_p)) C₀ θ δ_b lam_eff hcw
    (fun j => wrench2D (p j) (n_eff j)) (fun j i => ?_)
  have hn0j : eucNormSq (pt2ToFin2 ((n₀ j).1, (n₀ j).2)) = 1 := by
    have := congrArg (Rat.cast (K := ℝ)) (hn₀ j)
    simpa [eucNormSq, Fin.sum_univ_two, pt2ToFin2] using this
  have hf := flat_tip_normal_filter
    (pt2ToFin2 ((p₀ j).1, (p₀ j).2)) (pt2ToFin2 ((n₀ j).1, (n₀ j).2))
    (pt2ToFin2 (p j)) (pt2ToFin2 (c j)) hRt_R hη_R hn0j (hcp j) (hinner j) (houter j)
  have hunit : (n_eff j).1 ^ 2 + (n_eff j).2 ^ 2 ≤ (1 : ℝ) ^ 2 := by
    have hu := hf.1
    simp [eucNormSq, Fin.sum_univ_two, pt2ToFin2] at hu
    change ((R_tip : ℝ)⁻¹ * ((p j).1 - (c j).1)) ^ 2 +
      ((R_tip : ℝ)⁻¹ * ((p j).2 - (c j).2)) ^ 2 ≤ 1 ^ 2
    linarith
  have hdn : ((n_eff j).1 - (n₀ j).1) ^ 2 + ((n_eff j).2 - (n₀ j).2) ^ 2 ≤ (δ_n_hi : ℝ) ^ 2 := by
    have hsq := hf.2.2.1
    simp [eucNormSq, Fin.sum_univ_two, pt2ToFin2] at hsq
    change ((R_tip : ℝ)⁻¹ * ((p j).1 - (c j).1) - (n₀ j).1) ^ 2 +
      ((R_tip : ℝ)⁻¹ * ((p j).2 - (c j).2) - (n₀ j).2) ^ 2 ≤ (δ_n_hi : ℝ) ^ 2
    linarith
  have hp0j : ((p₀ j).1 : ℝ) ^ 2 + ((p₀ j).2 : ℝ) ^ 2 ≤ (R : ℝ) ^ 2 := by
    simpa using (Rat.cast_le (K := ℝ)).2 (hp₀ j)
  have hw := @wrench2D_sub_le (p j) ((p₀ j).1, (p₀ j).2) (n_eff j) ((n₀ j).1, (n₀ j).2)
    (R : ℝ) 1 (δ_p : ℝ) (δ_n_hi : ℝ) hR_R (by norm_num) hδp_R hδn_R hp0j hunit (hdp j) hdn i
  rw [congrFun (wrench2DQ_cast (p₀ j) (n₀ j)) i]
  have hmax : max (δ_n_hi : ℝ) ((R : ℝ) * (δ_n_hi : ℝ) + 1 * (δ_p : ℝ)) =
      ((max δ_n_hi (R * δ_n_hi + δ_p) : ℚ) : ℝ) := by
    simp [Rat.cast_max, Rat.cast_add, Rat.cast_mul]
  rw [← hmax]; exact hw

/-- Computable exact-rational checker for Theorem 6.4a (`meso_rough_coulomb_icr_2D`). -/
def verifyMesoRoughCoulombICR2D {m : ℕ}
    (p₀ n₀ : Fin m → ℚ × ℚ) (idx : Fin 4 → Fin m) (s : Fin 4 → ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (C₀ θ δ_b lam_eff μ_min μ_eff R_tip η s_α δ_p : ℚ) : Bool :=
  let c_α : ℚ := 1 - 2 * η / R_tip
  decide (0 < C₀) &&
  decide (0 ≤ θ) &&
  decide (θ < 1) &&
  decide (0 ≤ δ_b) &&
  decide (0 < lam_eff) &&
  decide (0 ≤ μ_min) &&
  decide (0 ≤ μ_eff) &&
  decide (0 < R_tip) &&
  decide (0 ≤ η) &&
  decide (2 * η < R_tip) &&
  decide (0 ≤ s_α) &&
  decide (0 ≤ δ_p) &&
  decide (∀ j : Fin 4, |s j| ≤ 1) &&
  decide (∀ k : Fin m, (n₀ k).1 ^ 2 + (n₀ k).2 ^ 2 = 1) &&
  decide (1 - c_α ^ 2 ≤ s_α ^ 2) &&
  decide (s_α ≤ μ_min * c_α) &&
  decide (μ_eff * (c_α + μ_min * s_α) ≤ μ_min * c_α - s_α) &&
  decide (augWrenchMatQ (fun j => wrench2DQ (p₀ (idx j)) (coneRay2DQ (n₀ (idx j)) (s j) μ_eff)) *
    B₀ = 1) &&
  decide (∀ r : Fin 4, ∑ k : Fin 4, |B₀ r k| ≤ C₀) &&
  decide (∀ r : Fin 4, |B₀ r (2 : Fin 3).castSucc| * (4 * ((1 + μ_eff) * δ_p)) ≤ θ) &&
  decide (∀ r : Fin 4, |B₀ r (2 : Fin 3).castSucc| *
    ((1 + μ_eff) * δ_p * ∑ j : Fin 4, |B₀ j (Fin.last 3)|) ≤ δ_b) &&
  decide (∀ r : Fin 4, δ_b ≤ (1 - θ) * (B₀ r (Fin.last 3) - lam_eff))

theorem verifyMesoRoughCoulombICR2D_sound {m : ℕ}
    (p₀ n₀ : Fin m → ℚ × ℚ) (idx : Fin 4 → Fin m) (s : Fin 4 → ℚ)
    (B₀ : Matrix (Fin 4) (Fin 4) ℚ)
    (C₀ θ δ_b lam_eff μ_min μ_eff R_tip η s_α δ_p : ℚ)
    (hcert : verifyMesoRoughCoulombICR2D p₀ n₀ idx s B₀
      C₀ θ δ_b lam_eff μ_min μ_eff R_tip η s_α δ_p = true)
    (p c : Fin m → Pt2) {μ : ℝ} (hμ : (μ_min : ℝ) ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => pt2ToFin2 (c k) i - pt2ToFin2 (p k) i) = (R_tip : ℝ))
    (hinner : ∀ k, (R_tip : ℝ) - (η : ℝ) ≤
      ∑ i : Fin 2, (pt2ToFin2 (c k) i - pt2ToFin2 ((p₀ k).1, (p₀ k).2) i) *
        (-pt2ToFin2 ((n₀ k).1, (n₀ k).2) i))
    (houter : ∀ k,
      ∑ i : Fin 2, (pt2ToFin2 (p k) i - pt2ToFin2 ((p₀ k).1, (p₀ k).2) i) *
        (-pt2ToFin2 ((n₀ k).1, (n₀ k).2) i) ≤ (η : ℝ))
    (hdp : ∀ k, ((p k).1 - (p₀ k).1) ^ 2 + ((p k).2 - (p₀ k).2) ^ 2 ≤ (δ_p : ℝ) ^ 2) :
    let n_eff : Fin m → Pt2 := fun k =>
      ((R_tip : ℝ)⁻¹ * ((p k).1 - (c k).1), (R_tip : ℝ)⁻¹ * ((p k).2 - (c k).2))
    HasQualityQ1
      (fun j => wrench2D (p (idx j)) (coneRay2D ((n₀ (idx j)).1, (n₀ (idx j)).2) (s j : ℝ) (μ_eff : ℝ)))
      ((lam_eff : ℝ) * (1 - (θ : ℝ)) / (C₀ : ℝ)) ∧
      HasForceClosure2D p n_eff μ := by
  unfold verifyMesoRoughCoulombICR2D at hcert
  dsimp only at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hC₀, hθ_nn⟩, hθ_lt⟩, hδb_nn⟩, hlam_pos⟩,
    hμm⟩, hμe⟩, hRt⟩, hη⟩, h2η⟩, hs_nn⟩, hδp⟩, hs⟩, hn₀⟩, hs_ge⟩, hs_cone⟩,
    hshrink⟩, hWB⟩, hnorm⟩, hθ⟩, hδb⟩, hlam⟩
  have hWB_R : augWrenchMat (fun j => wrench2D ((p₀ (idx j)).1, (p₀ (idx j)).2)
      (coneRay2D ((n₀ (idx j)).1, (n₀ (idx j)).2) (s j : ℝ) (μ_eff : ℝ))) *
      matQToR B₀ = 1 := by
    have hRmat := matQToR_mul_eq_one hWB
    rw [augWrenchMatQ_cast] at hRmat
    have hweq : (fun j i => (wrench2DQ (p₀ (idx j)) (coneRay2DQ (n₀ (idx j)) (s j) μ_eff) i : ℝ)) =
        (fun j => wrench2D ((p₀ (idx j)).1, (p₀ (idx j)).2)
          (coneRay2D ((n₀ (idx j)).1, (n₀ (idx j)).2) (s j : ℝ) (μ_eff : ℝ))) := by
      ext j i
      have hc := congrFun (wrench2DQ_cast (p₀ (idx j)) (coneRay2DQ (n₀ (idx j)) (s j) μ_eff)) i
      rw [coneRay2DQ_cast] at hc; exact hc
    rwa [hweq] at hRmat
  have hθ_lt_R : (θ : ℝ) < 1 := by exact_mod_cast hθ_lt
  have h1m_pos : (0 : ℝ) < 1 - (θ : ℝ) := by linarith
  exact meso_rough_coulomb_icr_2D
    (fun k => ((p₀ k).1, (p₀ k).2)) (fun k => ((n₀ k).1, (n₀ k).2))
    idx (fun j => (s j : ℝ))
    (fun j => by simpa [Rat.cast_abs] using (Rat.cast_le (K := ℝ)).2 (hs j))
    (fun k => by simpa using congrArg (Rat.cast (K := ℝ)) (hn₀ k))
    (matQToR B₀)
    (C₀ := (C₀ : ℝ)) (θ := (θ : ℝ)) (δ_b := (δ_b : ℝ)) (lam_eff := (lam_eff : ℝ))
    (μ_min := (μ_min : ℝ)) (μ_eff := (μ_eff : ℝ)) (R_tip := (R_tip : ℝ))
    (η := (η : ℝ)) (s_α := (s_α : ℝ)) (δ_p := (δ_p : ℝ))
    hWB_R
    (by exact_mod_cast hC₀) (by exact_mod_cast hθ_nn) hθ_lt_R
    (by exact_mod_cast hδb_nn) (by exact_mod_cast hlam_pos)
    (by exact_mod_cast hμm) (by exact_mod_cast hμe)
    (by exact_mod_cast hRt) (by exact_mod_cast hη)
    (by have := (Rat.cast_lt (K := ℝ)).2 h2η; push_cast at this; exact this)
    (by exact_mod_cast hs_nn) (by exact_mod_cast hδp)
    (by have := (Rat.cast_le (K := ℝ)).2 hs_ge; push_cast at this; exact this)
    (by have := (Rat.cast_le (K := ℝ)).2 hs_cone; push_cast at this; exact this)
    (by have := (Rat.cast_le (K := ℝ)).2 hshrink; push_cast at this; exact this)
    (matQToR_rowSum_le hnorm)
    (fun r => by have := (Rat.cast_le (K := ℝ)).2 (hθ r); simpa [matQToR] using this)
    (fun r => by have := (Rat.cast_le (K := ℝ)).2 (hδb r); simpa [matQToR, Rat.cast_sum] using this)
    (fun r => by
      have hq := (Rat.cast_le (K := ℝ)).2 (hlam r); push_cast at hq
      have hdiv : (δ_b : ℝ) / (1 - (θ : ℝ)) ≤ (B₀ r (Fin.last 3) : ℝ) - (lam_eff : ℝ) :=
        (div_le_iff₀ h1m_pos).2 (by rw [mul_comm]; simpa using hq)
      change (lam_eff : ℝ) ≤ (B₀ r (Fin.last 3) : ℝ) - (δ_b : ℝ) / (1 - (θ : ℝ)); linarith)
    p c hμ hcp hinner houter hdp

/-- Computable exact-rational checker for Theorem 6.4b (`meso_rough_coulomb_icr_3D`, incl. `m = 4`
spatial fingers). -/
def verifyMesoRoughCoulombICR3D {m : ℕ}
    (p₀ n₀ : Fin m → Fin 3 → ℚ) (idx : Fin 7 → Fin m) (t : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (C₀ θ δ_b lam_eff μ_min μ_eff R_tip η s_α δ_p : ℚ) : Bool :=
  let c_α : ℚ := 1 - 2 * η / R_tip
  decide (0 < C₀) &&
  decide (0 ≤ θ) &&
  decide (θ < 1) &&
  decide (0 ≤ δ_b) &&
  decide (0 < lam_eff) &&
  decide (0 ≤ μ_min) &&
  decide (0 ≤ μ_eff) &&
  decide (0 < R_tip) &&
  decide (0 ≤ η) &&
  decide (2 * η < R_tip) &&
  decide (0 ≤ s_α) &&
  decide (0 ≤ δ_p) &&
  decide (∀ j : Fin 7, ∑ k : Fin 3, (t j k) ^ 2 ≤ 1) &&
  decide (∀ k : Fin m, ∑ c : Fin 3, (n₀ k c) ^ 2 = 1) &&
  decide (1 - c_α ^ 2 ≤ s_α ^ 2) &&
  decide (s_α ≤ μ_min * c_α) &&
  decide (μ_eff * (c_α + μ_min * s_α) ≤ μ_min * c_α - s_α) &&
  decide (augWrenchMatQ (fun j => wrench3DQ (p₀ (idx j)) (coneRay3DQ (n₀ (idx j)) (t j) μ_eff)) *
    B₀ = 1) &&
  decide (∀ r : Fin 7, ∑ k : Fin 7, |B₀ r k| ≤ C₀) &&
  decide (∀ r : Fin 7,
    (|B₀ r (3 : Fin 6).castSucc| + |B₀ r (4 : Fin 6).castSucc| + |B₀ r (5 : Fin 6).castSucc|) *
      (7 * ((1 + μ_eff) * δ_p)) ≤ θ) &&
  decide (∀ r : Fin 7,
    (|B₀ r (3 : Fin 6).castSucc| + |B₀ r (4 : Fin 6).castSucc| + |B₀ r (5 : Fin 6).castSucc|) *
      ((1 + μ_eff) * δ_p * ∑ j : Fin 7, |B₀ j (Fin.last 6)|) ≤ δ_b) &&
  decide (∀ r : Fin 7, δ_b ≤ (1 - θ) * (B₀ r (Fin.last 6) - lam_eff))

theorem verifyMesoRoughCoulombICR3D_sound {m : ℕ}
    (p₀ n₀ : Fin m → Fin 3 → ℚ) (idx : Fin 7 → Fin m) (t : Fin 7 → Fin 3 → ℚ)
    (B₀ : Matrix (Fin 7) (Fin 7) ℚ)
    (C₀ θ δ_b lam_eff μ_min μ_eff R_tip η s_α δ_p : ℚ)
    (hcert : verifyMesoRoughCoulombICR3D p₀ n₀ idx t B₀
      C₀ θ δ_b lam_eff μ_min μ_eff R_tip η s_α δ_p = true)
    (p c : Fin m → Pt3) {μ : ℝ} (hμ : (μ_min : ℝ) ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => c k i - p k i) = (R_tip : ℝ))
    (hinner : ∀ k, (R_tip : ℝ) - (η : ℝ) ≤
      ∑ i : Fin 3, (c k i - (p₀ k i : ℝ)) * (-(n₀ k i : ℝ)))
    (houter : ∀ k,
      ∑ i : Fin 3, (p k i - (p₀ k i : ℝ)) * (-(n₀ k i : ℝ)) ≤ (η : ℝ))
    (hdp : ∀ k, ∑ i : Fin 3, (p k i - (p₀ k i : ℝ)) ^ 2 ≤ (δ_p : ℝ) ^ 2) :
    let n_eff : Fin m → Pt3 := fun k i => (R_tip : ℝ)⁻¹ * (p k i - c k i)
    HasQualityQ1
      (fun j => wrench3D (p (idx j))
        (coneRay3D (fun q => (n₀ (idx j) q : ℝ)) (fun q => (t j q : ℝ)) (μ_eff : ℝ)))
      ((lam_eff : ℝ) * (1 - (θ : ℝ)) / (C₀ : ℝ)) ∧
      HasForceClosure3D p n_eff μ := by
  unfold verifyMesoRoughCoulombICR3D at hcert
  dsimp only at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hC₀, hθ_nn⟩, hθ_lt⟩, hδb_nn⟩, hlam_pos⟩,
    hμm⟩, hμe⟩, hRt⟩, hη⟩, h2η⟩, hs_nn⟩, hδp⟩, ht⟩, hn₀⟩, hs_ge⟩, hs_cone⟩,
    hshrink⟩, hWB⟩, hnorm⟩, hθ⟩, hδb⟩, hlam⟩
  have hWB_R : augWrenchMat (fun j => wrench3D (fun q => (p₀ (idx j) q : ℝ))
      (coneRay3D (fun q => (n₀ (idx j) q : ℝ)) (fun q => (t j q : ℝ)) (μ_eff : ℝ))) *
      matQToR B₀ = 1 := by
    have hRmat := matQToR_mul_eq_one hWB
    rw [augWrenchMatQ_cast] at hRmat
    have hweq : (fun j i => (wrench3DQ (p₀ (idx j)) (coneRay3DQ (n₀ (idx j)) (t j) μ_eff) i : ℝ)) =
        (fun j => wrench3D (fun q => (p₀ (idx j) q : ℝ))
          (coneRay3D (fun q => (n₀ (idx j) q : ℝ)) (fun q => (t j q : ℝ)) (μ_eff : ℝ))) := by
      ext j i
      have hc := congrFun (wrench3DQ_cast (p₀ (idx j)) (coneRay3DQ (n₀ (idx j)) (t j) μ_eff)) i
      rw [coneRay3DQ_cast] at hc; exact hc
    rwa [hweq] at hRmat
  have hθ_lt_R : (θ : ℝ) < 1 := by exact_mod_cast hθ_lt
  have h1m_pos : (0 : ℝ) < 1 - (θ : ℝ) := by linarith
  exact meso_rough_coulomb_icr_3D
    (fun k q => (p₀ k q : ℝ)) (fun k q => (n₀ k q : ℝ))
    idx (fun j q => (t j q : ℝ))
    (fun j => by simpa [Rat.cast_sum] using (Rat.cast_le (K := ℝ)).2 (ht j))
    (fun k => by simpa [Rat.cast_sum] using congrArg (Rat.cast (K := ℝ)) (hn₀ k))
    (matQToR B₀)
    (C₀ := (C₀ : ℝ)) (θ := (θ : ℝ)) (δ_b := (δ_b : ℝ)) (lam_eff := (lam_eff : ℝ))
    (μ_min := (μ_min : ℝ)) (μ_eff := (μ_eff : ℝ)) (R_tip := (R_tip : ℝ))
    (η := (η : ℝ)) (s_α := (s_α : ℝ)) (δ_p := (δ_p : ℝ))
    hWB_R
    (by exact_mod_cast hC₀) (by exact_mod_cast hθ_nn) hθ_lt_R
    (by exact_mod_cast hδb_nn) (by exact_mod_cast hlam_pos)
    (by exact_mod_cast hμm) (by exact_mod_cast hμe)
    (by exact_mod_cast hRt) (by exact_mod_cast hη)
    (by have := (Rat.cast_lt (K := ℝ)).2 h2η; push_cast at this; exact this)
    (by exact_mod_cast hs_nn) (by exact_mod_cast hδp)
    (by have := (Rat.cast_le (K := ℝ)).2 hs_ge; push_cast at this; exact this)
    (by have := (Rat.cast_le (K := ℝ)).2 hs_cone; push_cast at this; exact this)
    (by have := (Rat.cast_le (K := ℝ)).2 hshrink; push_cast at this; exact this)
    (matQToR_rowSum_le hnorm)
    (fun r => by have := (Rat.cast_le (K := ℝ)).2 (hθ r); simpa [matQToR] using this)
    (fun r => by have := (Rat.cast_le (K := ℝ)).2 (hδb r); simpa [matQToR, Rat.cast_sum] using this)
    (fun r => by
      have hq := (Rat.cast_le (K := ℝ)).2 (hlam r); push_cast at hq
      have hdiv : (δ_b : ℝ) / (1 - (θ : ℝ)) ≤ (B₀ r (Fin.last 6) : ℝ) - (lam_eff : ℝ) :=
        (div_le_iff₀ h1m_pos).2 (by rw [mul_comm]; simpa using hq)
      change (lam_eff : ℝ) ≤ (B₀ r (Fin.last 6) : ℝ) - (δ_b : ℝ) / (1 - (θ : ℝ)); linarith)
    p c hμ hcp hinner houter hdp

/-- Computable exact-rational checker for 2D 4-finger sandwich caging (`quadCage_caging_2D`). -/
def verifyQuadCage2D (d s R_tip r_in : ℚ) : Bool :=
  decide (0 ≤ s) &&
  decide (s < d) &&
  decide (0 < R_tip) &&
  decide (0 < r_in) &&
  decide (2 * (d + s) ^ 2 < 4 * (R_tip + r_in) ^ 2)

theorem verifyQuadCage2D_sound (d s R_tip r_in : ℚ)
    (hcert : verifyQuadCage2D d s R_tip r_in = true)
    (Ω : Set (Fin 2 → ℝ))
    (hinner : ∀ p, eucNorm p ≤ (r_in : ℝ) → p ∈ Ω)
    (x : ℝ → Fin 2 → ℝ) (θ : ℝ → ℝ)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0)
    (hx1 : ∃ j, quadCageBeta (d : ℝ) (s : ℝ) j ≤ eucDot (x 1) (quadCageNu j)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + rot2Fin (θ t) p i) - quadCage (d : ℝ) (s : ℝ) j i) <
        (R_tip : ℝ) := by
  unfold verifyQuadCage2D at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨⟨hs, hsd⟩, hRt⟩, hri⟩, hgap⟩
  have hgap_R : 2 * ((d : ℝ) + (s : ℝ)) ^ 2 < (2 * ((R_tip : ℝ) + (r_in : ℝ))) ^ 2 := by
    have := (Rat.cast_lt (K := ℝ)).2 hgap; push_cast at this; linarith
  exact quadCage_caging_2D Ω (by exact_mod_cast hs) (by exact_mod_cast hsd)
    (by exact_mod_cast hRt) (by exact_mod_cast hri) hinner hgap_R x θ hx_cont hx0 hx1

/-- Computable exact-rational checker for 3D 4-sphere tetrahedral caging (`regTetra_caging_3D`):
checks `(8 / 9) * D_sq < (R_tip + r_in)²` where `D_sq = 3 a²` is squared vertex radius. -/
def verifyRegTetraCage3D (D_sq R_tip r_in : ℚ) : Bool :=
  decide (0 < D_sq) &&
  decide (0 < R_tip) &&
  decide (0 < r_in) &&
  decide (8 * D_sq < 9 * (R_tip + r_in) ^ 2)

theorem verifyRegTetraCage3D_sound (D_sq R_tip r_in : ℚ)
    (hcert : verifyRegTetraCage3D D_sq R_tip r_in = true)
    (Ω : Set (Fin 3 → ℝ))
    (hinner : ∀ p, eucNorm p ≤ (r_in : ℝ) → p ∈ Ω)
    (x : ℝ → Fin 3 → ℝ) (Q : ℝ → Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : ∀ t, (Q t).transpose * Q t = 1)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0)
    (hx1 : ∃ f, Real.sqrt ((D_sq : ℝ) / 3) ≤ eucDot (x 1) (regTetraNu f)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + (Q t).mulVec p i) -
        regTetraVerts (Real.sqrt ((D_sq : ℝ) / 3)) j i) < (R_tip : ℝ) := by
  unfold verifyRegTetraCage3D at hcert
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hcert
  rcases hcert with ⟨⟨⟨hD, hRt⟩, hri⟩, hgap⟩
  have hD_R : (0 : ℝ) < D_sq := by exact_mod_cast hD
  have ha_pos : 0 < Real.sqrt ((D_sq : ℝ) / 3) := Real.sqrt_pos.2 (by linarith)
  have ha_sq : Real.sqrt ((D_sq : ℝ) / 3) ^ 2 = (D_sq : ℝ) / 3 :=
    Real.sq_sqrt (by linarith)
  have hcov : 8 * Real.sqrt ((D_sq : ℝ) / 3) ^ 2 < 3 * ((R_tip : ℝ) + (r_in : ℝ)) ^ 2 := by
    have := (Rat.cast_lt (K := ℝ)).2 hgap; push_cast at this; rw [ha_sq]; linarith
  exact regTetra_caging_3D Ω ha_pos (by exact_mod_cast hRt) (by exact_mod_cast hri)
    hinner hcov x Q hQ hx_cont hx0 hx1

/-! ### 8. Pure Kernel `decide +kernel` Certificates for Benchmarks BM6–BM8 -/

theorem bm6a_meso_coulomb_cert_valid :
    verifyMesoRoughCoulombICR3D bm4b_p0Q bm4b_n0Q bm4b_idx bm4b_tQ bm4b_B0Q
      (13 / 4) (1 / 4) (3 / 100) (1 / 40) 1 (1 / 2) (1 / 2) (1 / 80) (19 / 60) (1 / 100) = true := by
  decide +kernel

theorem bm6b_flat_cert_valid :
    verifyFlatRoughICR2D bm1_p0Q bm1_n0Q bm1_B0Q
      (6 / 5) (5 / 4) (1 / 4) (3 / 50) (17 / 100) (1 / 2) (1 / 5000) (1 / 100) (1 / 25) = true := by
  decide +kernel

theorem bm6b_meso_coulomb_cert_valid :
    verifyMesoRoughCoulombICR2D bm1_p0Q bm1_n0Q bm6b_coul_idx bm6b_coul_sQ bm1_B0Q
      (5 / 4) (3 / 10) (3 / 40) (1 / 8) 1 (1 / 2) (1 / 2) (1 / 80) (19 / 60) (1 / 10) = true := by
  decide +kernel

theorem bm7_vgroove_cert_valid :
    verifyComponentwiseICR (fun j => wrench2DQ (bm7_flank_pQ j) (bm7_flank_nQ j))
      bm7_B0Q (fun _ _ => 0) 2 0 0 (1 / 4) = true := by
  decide +kernel

theorem bm8a_caging_cert_valid :
    verifyQuadCage2D (31 / 20) (1 / 2) (1 / 2) (19 / 20) = true := by
  decide +kernel

theorem bm8b_caging_cert_valid :
    verifyQuadCage2D (5 / 3) (1 / 5) (1 / 2) (5 / 6) = true := by
  decide +kernel

theorem bm8b_sym_caging_cert_valid :
    verifyQuadCage2D (7 / 4) 0 (1 / 2) (3 / 4) = true := by
  decide +kernel

theorem bm8c_tetra_caging_cert_valid :
    verifyRegTetraCage3D ((41 / 20) ^ 2) 1 (19 / 20) = true := by
  decide +kernel

theorem bm8c_wide_tetra_caging_cert_valid :
    verifyRegTetraCage3D ((37 / 12) ^ 2) 2 (11 / 12) = true := by
  decide +kernel

end GraspCert
