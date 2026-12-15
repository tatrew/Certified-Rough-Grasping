# Certified Rough Grasping via Transverse Picket-Fence Contractions

[![Lean 4 Verification](https://github.com/tatrew/Certified-Rough-Grasping/actions/workflows/lean.yml/badge.svg)](https://github.com/tatrew/Certified-Rough-Grasping/actions/workflows/lean.yml)

**Author:** Elmir Salikhzyanov — QAIRU (Qazaq AI Research University)

Complete **Lean 4 (`v4.37.0-rc1`) + Mathlib4** formalization and companion **Python (`rough_grasp`)** exact-rational verifier, grasp synthesizer, physics simulator, unbiased 2.5D perception preselector, and certificate exporter for *certified rough grasping* across **10 orders of magnitude of roughness amplitude** ($\eta \in [10^{-10}, 0.30]$ relative to unit object radius) on micro-fractal, meso-rough, macro-wavy, deep-crevice, and micro-knurled 2D & 3D objects.

Bridges three companion works by the author into certified robotic manipulation (with self-contained Lean 4 ports in `grasp_lean/`):
- [*Inscribed Squares via Transverse Picket-Fence Contractions*](https://github.com/tatrew/Transverse-Picket-Fence-Contraction) (Toeplitz's inscribed square problem: Prop. 1.2, Lemma 2.1, Thm. 3.1, Cor. 3.3 quartic shear $\Phi_{\mathrm{B1}}$),
- [*Similarity Rigidity, the Inverted 4D Picket-Fence, and Inscribed Rectangles on Non-Smooth Spirals*](https://github.com/tatrew/Similarity-Rigidity-Inscribed-Rectangles) (unified 1-parameter similarity obstruction, arbitrary-aspect rectangular operator `rectChuckOp`, inverted 4D SDF picket-fence, and Gale–Hex dual-triangulation `plane_crossing_common_zero` from `SquareSpiralTheorem.lean`), and
- [*Spiral-Wave Rigidity Prototype*](https://github.com/tatrew/Spiral-Wave-Rigidity-Prototype) (exact 3-cosine Walsh–Hadamard invariant $\widetilde{\mathcal{P}}_\alpha(\theta)$, $|\widetilde{\mathcal{P}}_\alpha| \le 16$, and unconditional zero-bias noise theorem for 2.5D height-map perception).

- **Lean 4 Project:** [`grasp_lean/`](grasp_lean/) — **12,064 lines** (`11,684` across 11 library modules + `GraspCert.lean`, `Main.lean`, `AuditAxioms.lean`), **148 audited declarations** (82 general and supporting theorems/lemmas, 29 benchmark instantiations, 18 verifier `_sound` proofs, 19 `decide +kernel` certificates), **0 `sorry`**, **0 custom axioms**, **0 `native_decide`**, **0 `unsafe`/`implemented_by`/`extern`**, plus standalone CLI binary `grasp_cert_cli` (**24/24** exact-rational self-test certificates).
- **Python Toolkit:** [`rough_grasp/`](rough_grasp/) + [`tests/`](tests/) (+ [`examples/`](examples/)) — **12,661 lines** (`11,637` across 13 `rough_grasp` modules + `1,024` across 2 test files; `12,837` including `examples/generate_sample_scans.py`), configured via [`pyproject.toml`](pyproject.toml), exact `fractions.Fraction` 1-to-1 mirrors of all **18** Lean rational verifiers (`17` in `RationalVerifiers.lean` + `verifyFormClosureICR`), 2D/3D rigid ball-drop & V-groove simulators, 2D/3D rigid-projection sandwich caging escape simulator, micro-knurled shaft IVT/Banach solvers, multiscale 4-jaw Banach cascade solver, Gale–Hex continuous plane-crossing solver, arbitrary-aspect rectangular SDF offset solver + coarse-to-fine macro/micro synthesizer, energy/coherency-gated noise-attenuated 2.5D $S_\alpha$ preselector (plus `rotation_invariant_rigidity_map_25d`), 3D/2.5D scan ingestion & planning (`scan_io.py`, `scan_planner.py`), optional MuJoCo 4.1.0 dynamic rollout & MJCF bridge (`mujoco_bridge.py`), `.lean` proof export (`by decide +kernel`), CLI (`benchmarks`, `verify`, `synthesize`, `simulate`, `scan`), and `pytest` suite (**27** unit & end-to-end tests: 18 core + 9 scan/MuJoCo).
- **Verification Figures & Scan Artifacts:** [`results/`](results/) — **12 Matplotlib plots** (4 benchmark figures + 5 numerical simulation figures for `Sim 1`–`Sim 10`, `10/10 PASS` + 3 real-scan verification plots `scan_meso3d.png`, `scan_cage3d.png`, `scan_depth25d.png`), plus exported sample scan JSON reports, MJCF `.xml` scenes, and `.stl` meshes.
- **Manuscript (`paper/`):** [`certified_rough_grasping.tex`](paper/certified_rough_grasping.tex) & compiled 27-page PDF [`certified_rough_grasping.pdf`](paper/certified_rough_grasping.pdf) (built cleanly via `tectonic 0.17.0`, `0` LaTeX warnings, `0` overfull boxes; covers proofs/statements for `BM1`–`BM10c`, `Sim 1`–`Sim 10`, real 3D/2.5D scan & MuJoCo 4.1.0 validation, Trusted Computing Base breakdown, 7 embedded figures, 27 references, and 1-to-1 Lean 4 traceability table covering all 148 audited declarations).

---

## Three-Regime Roughness Scale Coverage ($\eta \in [10^{-10}, 0.30]$)

| Regime | Amplitude $\eta$ ($R \approx 1$) | Benchmarks | Primary Mathematical Mechanism | Friction $\mu$ | Surface Smoothness |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **Micro-rough** | $10^{-10} \text{–} 3\times 10^{-6}$ | `BM1`, `BM3b`, `BM4b-rough` | Curved supporting shell $[R_0-\eta, R_0+\eta+\beta]$ + uniform Neumann ICR | $0$ / $\ge 0.5$ | Arbitrary $C^0$ (fractal) |
| **Micro-knurled & Warped Chuck** | $5\times 10^{-9} \text{–} 5\times 10^{-3}$ | `BM2`, `BM5a`, `BM5b`, `BM5c` | Walsh–Hadamard flank locking + transverse 4-jaw Banach picket-fence | $0$ / $\ge 0.5$ | $C^1$ / piecewise-$C^1$ / multiscale |
| **Meso-rough (Flat + Cone-Shrinking)** | $4\times 10^{-5} \text{–} 0.0125$ | `BM6a`, `BM6a-spike`, `BM6b-flat`, `BM6b-coulomb` | Flat half-space filter ($R_0 \to \infty$), zero-trig friction-cone shrinking $\mu_{\min}\to\mu_{\mathrm{eff}}$, componentwise Neumann (`×1.25e8` over `BM4b-rough`) | $0$ / $\ge 1.0$ | Arbitrary $C^0$ |
| **Macro-rough Interlocking** | $0.15$ | `BM7` | 2-point V-groove valley seating ($\mu_{\mathrm{geom}} = \tan\gamma = 5/12$, un-merged flank points) | **$0$** | Piecewise / jagged flanks |
| **Macro-rough Sandwich Caging** | $0.05 \text{–} 0.25$ | `BM8a`, `BM8b`, `BM8b-sym`, `BM8c`, `BM8c-wide` | Inner core $B_{r_{\mathrm{in}}}(0)\subseteq \Omega$ + polytope exit blocking (2D quad & 3D tetrahedron, zero normals!) | **$0$** | Arbitrary set $\Omega$ |
| **Macro-rough Topological & SDF** | up to $0.30$ (crevices $D \to \infty$) | `BM9`, `BM10`, `BM10c` | Gale–Hex dual-triangulation `plane_crossing_common_zero`; arbitrary-aspect rect SDF offset + exact crevice bridging | --- | Continuous $C^0$ / Lipschitz $C^{0,1}$ |

---

## Core Mathematical & Algorithmic Contributions

1. **Augmented-Wrench Form Closure & Symmetry Obstructions ([`GraspBasic.lean`](grasp_lean/GraspCert/GraspBasic.lean)):**
   Characterizes strict $d$-dimensional first-order form closure and Ferrari–Canny $Q_1$ quality ($\ell^\infty$ and $\ell^2$, unit characteristic length) via $A(w) = \begin{bmatrix} w \\ \mathbf{1}^\top \end{bmatrix}$ and $B_0 = A(w_0)^{-1}$. Proves exact zero-determinant obstructions ruling out frictionless form closure on smooth 2D circles ($d=3$, minimum $4$ fingers) and 3D spheres ($d=6$, minimum $7$ frictionless fingers) for *any* finger count $m$.
2. **Independent Contact Region (ICR) Stability via Neumann Series ([`ICRStability.lean`](grasp_lean/GraspCert/ICRStability.lean)):**
   Quantitative perturbation radii $\varepsilon \le \min\bigl(\tfrac{1}{2(d+1)C_0}, \tfrac{\lambda_{\min}}{4(d+1)C_0^2}\bigr)$ constructing $B = A(w)^{-1}$ with $\|B\|_{\mathrm{op}} \le 2C_0$, $B_{r,d} \ge \lambda_{\min}/2$, and $Q_1 \ge \tfrac{\lambda_{\min}}{4 C_0}$ for 2D/3D frictionless form closure and exact quadratic/circular Coulomb friction force closure ($\mu \ge \mu_{\min}$).
3. **Finite-Tip Geometric Low-Pass Filter ([`FiniteTipFilter.lean`](grasp_lean/GraspCert/FiniteTipFilter.lean)):**
   Rigid spherical fingertip of radius $R_{\mathrm{tip}} > 0$ across a two-sided $C^0$ Hausdorff shell $[R_0 - \eta, R_0 + \eta + \beta]$, composing directly with frictionless and exact Coulomb force closure (`BM1`, `BM3b`, `BM4b-rough`). In [`GraspBenchmarks.lean`](grasp_lean/GraspCert/GraspBenchmarks.lean), `benchmark1_2D_superWeierstrass_domain_icr` connects global non-penetration of `superWeierstrassSquare` directly to 4-finger form closure ($Q_1 \ge 1/20$).
4. **Micro-Knurled Shaft Locking ([`PicketGrasp.lean`](grasp_lean/GraspCert/PicketGrasp.lean)):**
   High-frequency sinusoidal micro-knurling ($r(\theta) = 1 + a \cos(\omega\theta)$, $a\omega \ge 1$) breaks the smooth circle obstruction via Walsh–Hadamard alternating flank normals (`BM2`: $Q_1 \ge 35/1024$, 4 pairwise distinct contacts) and equal-load Banach equilibrium contraction (with full-cube uniqueness on $\|t\| \le h$ and exact rational instantiation `benchmark2_picket_equilibrium_instantiation`).
5. **Kinematic 4-Jaw Square Chuck Picket-Fence Contraction ([`KinematicPicketGrasp.lean`](grasp_lean/GraspCert/KinematicPicketGrasp.lean)):**
   Inscribed-square operator `chuckOp`, sharp bound $\|F(E)\|_\infty \le 4\max_k\|E_k\|_\infty$, trigonometric determinant `det_chuckMatrix_trig`, radial/coil/unified similarity obstructions (`det_chuck_similarity_eq_zero`), Cramer's-rule inverse bound, Banach four-arc contraction (with full-cube uniqueness on $[-h, h]^4$), area-preserving quartic shear ($\det D\Phi \equiv 1$, `det_quarticShearDPhi_eq_one`), $C^1$ tangent-to-normal coupling, and Benchmarks `BM5a` (Boss #1 shear), `BM5b` ($(3,4,5)$ Pythagorean unit normals, abstract $C^1$-coupled non-degeneracy, and concrete pushed-forward `benchmark5b_quarticShear_concrete_C1_grasp` on $\Phi_{2/3,2/3} + \delta C$), and `BM5c` (Coulomb $\mu \ge 1/2$, $Q_1 \ge 7/180$).
6. **Meso-Rough Flat Filter, Friction-Cone Shrinking, Componentwise Neumann & V-Grooves ([`MesoRoughGrasp.lean`](grasp_lean/GraspCert/MesoRoughGrasp.lean)):**
   - Exact flat half-space filter `flat_tip_normal_filter` ($\langle n_{\mathrm{eff}}, n_0\rangle \ge 1 - 2\eta/R_{\mathrm{tip}}$, $\|n_{\mathrm{eff}}-n_0\|_2 \le \sqrt{4\eta/R_{\mathrm{tip}}}$) and exact Pythagorean lateral shift bound `flat_tip_lateral_shift_bound` separating approach-axis accuracy $\delta_c$ from isolated-spike shift $\sqrt{4\eta R_{\mathrm{tip}} - 4\eta^2}$.
   - Zero-trigonometry polynomial cone-shrinking inclusion `cone_shrinking_general` (`2D`/`3D`): $\mathcal{C}(n_0, \mu_{\mathrm{eff}}) \subseteq \mathcal{C}(n_{\mathrm{eff}}, \mu)$ whenever $\mu_{\mathrm{eff}}(c_\alpha + \mu s_\alpha) \le \mu c_\alpha - s_\alpha$ and $1 - c_\alpha^2 \le s_\alpha^2$.
   - Tight `componentwise_formClosure_stability` exploiting $\sum_j |B_{0,j,\text{last}}| = 1$ and $\Delta = 0$ on force rows — raising certified 3D 4-finger roughness **$\times 1.25\times 10^8$** (`BM6a`: $\eta = 1/80 = 0.0125$, $\mu \ge 1 \to \mu_{\mathrm{eff}} = 1/2$, $Q_1 \ge 1/200$), `BM6a-spike` ($\eta = 1/25000$, approach drift $\delta_c = 1/1000 \implies \delta_p \le 1/100$), `BM6b-flat` ($\mu = 0, \eta = 1/5000$, $70\times$ above `BM1`), `BM6b-coulomb` ($\eta = 1/80$), and bi-directional frictionless V-groove valley interlocking `vgroove_effective_cone_2D` + `BM7` ($\eta = 3/20 = 0.15, \mu = 0, \mu_{\mathrm{geom}} = 5/12, Q_1 \ge 1/8$).
7. **Macro-Rough 2D & 3D Rigid-Motion Sandwich Caging ([`MacroCaging.lean`](grasp_lean/GraspCert/MacroCaging.lean)):**
   Zero-normal, zero-friction ($\mu = 0$), zero-smoothness topological escape impossibility for **any** rigid object $\Omega \supseteq B_{r_{\mathrm{in}}}(0)$ under continuous `SE(2)` / `SE(3)` motions (`sandwich_caging_polytope`, `quadCage_caging_2D`, `regTetra_caging_3D`): `BM8a` ($\eta = 0.05$), `BM8b` ($\eta = 1/6 \approx 0.167$, retains form closure), `BM8b-sym` ($\eta = 0.25$), `BM8c` (3D 4-sphere tetrahedron, $R_{\mathrm{tip}} = 1, \eta = 0.05$), `BM8c-wide` ($R_{\mathrm{tip}} = 2, \eta = 1/12$).
8. **Topological Gale–Hex Non-Smooth Macro-Wave Contact-Radius Existence ([`TopologicalGrasp.lean`](grasp_lean/GraspCert/TopologicalGrasp.lean)):**
   Self-contained port of the discrete Gale–Hex dual-triangulation parity argument and Bolzano–Poincaré–Miranda `plane_crossing_common_zero` (`SquareSpiralTheorem.lean`), yielding `topological_2param_grasp_equilibrium` and `BM9` (guaranteed kinematic contact-radius coincidence at total roughness $\eta_{\mathrm{total}} = 0.30$ for arbitrary continuous non-differentiable fluctuations $|\delta_1|,|\delta_2| \le 1/20$ and cross-coupling $|\kappa| \le 1/10$, requiring *zero* Lipschitz or Jacobian conditions).
9. **Arbitrary-Aspect Rectangular 4-Jaw SDF Offset Grasping, Crevice Bridging & Unbiased 2.5D Invariant ([`RectangularSDFGrasp.lean`](grasp_lean/GraspCert/RectangularSDFGrasp.lean)):**
   Generalizes the square chuck to arbitrary aspect angle $\alpha \in (0, \pi)$ (`rectChuckOp`, `det_rectChuckMat_trig`, `det_rectChuckMat_similarity_obstruction`), proves the Fréchet chain rule (`hasFDerivAt_evalSDFOnRect`) and exact finite-radius duality $\det D\Psi_\alpha = R \det L_\alpha(\nabla u)$, quantitative Banach open-cube covering with local uniqueness on non-$C^1$ Minkowski/SDF offset levels `u(c) = R_tip` (`sdf_open_cube_covering`, `sdf_inverted_picket_perturbed`, `BM10` incl. `benchmark10_linf_perturbed_exact_hit` and constant-offset `benchmark10c_linf_constant_offset_Rtip` hitting $\tilde{u}(Q^\star_k) = R_{\mathrm{tip}} = 1/2$ across all four open facets of `linfNorm + δu`), exact morphological crevice-bridging invariance (`minkowski_valley_bridging` — arbitrary crevice depth $D$ invisible to $R_{\mathrm{tip}}$ outside the chord sagitta), and the exact complex-to-real **3-cosine Walsh–Hadamard identity** `walsh_hadamard_three_cosine_P_alpha` + global sharp bound `abs_walshPTilde_le_16` / `walshPTilde_sharp` ($|\widetilde{\mathcal{P}}_\alpha(\theta)| \le 16$, attained at $16$).
10. **Sound Computable Exact-Rational Verifiers ([`RationalVerifiers.lean`](grasp_lean/GraspCert/RationalVerifiers.lean)):**
    **17** executable `Bool` checkers over `ℚ` (zero floating-point, zero `Real.sqrt` — all roots certified by polynomial rational witnesses), paired with 17 soundness theorems and 17 `decide +kernel` benchmark certificates (zero `native_decide`).

---

## Formally Verified Theorems (148/148 in Lean 4)

Every theorem in [`AuditAxioms.lean`](grasp_lean/AuditAxioms.lean) compiles with **0 `sorry`**, **0 custom axioms**, **0 `admit`**, **0 `native_decide`**, and **0 `unsafe`/`implemented_by`/`extern`**, depending exclusively on Lean's standard axioms `[propext, Classical.choice, Quot.sound]`.

| Module | Lines | Count | Key Theorem Identifiers |
| :--- | ---: | ---: | :--- |
| [`GraspBasic.lean`](grasp_lean/GraspCert/GraspBasic.lean) | 489 | 8 | `hasQualityQ1_L2_of_hasQualityQ1`, `hasFormClosure_of_hasQualityQ1`, `formClosure_and_Q1_of_augInv`, `formClosure_and_Q1_of_CLE`, `det_augWrenchMat_circle_eq_zero`, `not_hasFormClosure_circle`, `det_augWrenchMat_sphere_eq_zero`, `not_hasFormClosure_sphere` |
| [`ICRStability.lean`](grasp_lean/GraspCert/ICRStability.lean) | 1,048 | 8 | `neumann_inv_bound`, `icr_formClosure_stability`, `wrench2D_sub_le`, `wrench3D_sub_le`, `icr_2D_position_normal`, `icr_3D_position_normal`, `icr_coulomb_forceClosure_2D`, `icr_coulomb_forceClosure_3D` |
| [`FiniteTipFilter.lean`](grasp_lean/GraspCert/FiniteTipFilter.lean) | 592 | 7 | `outer_bound_of_halfspace`, `inner_bound_of_halfspace`, `finite_tip_normal_filter`, `certified_rough_icr_2D`, `certified_rough_icr_3D`, `certified_rough_coulomb_icr_2D`, `certified_rough_coulomb_icr_3D` |
| [`PicketGrasp.lean`](grasp_lean/GraspCert/PicketGrasp.lean) | 1,029 | 7 | `hasDerivAt_knurlPoint`, `knurlNormal_perp_tangent`, `whWrench_mul_whInv`, `knurled_circle_picket_formClosure`, `knurled_circle_picket_formClosure_mult4`, `picket_equilibrium_contraction`, `benchmark2_picket_equilibrium_instantiation` |
| [`GraspBenchmarks.lean`](grasp_lean/GraspCert/GraspBenchmarks.lean) | 951 | 12 | `verifyFormClosureICR_sound`, `bm1_cert_valid`, `superWeierstrass_abs_le`, `benchmark1_2D_superWeierstrass_rough_icr`, `benchmark1_2D_superWeierstrass_domain_icr`, `benchmark2_knurled_shaft_breaks_circle_obstruction`, `bm3_cert_valid`, `benchmark3_3D_7finger_icr`, `benchmark3_3D_7finger_rough_icr`, `benchmark4a_2D_3finger_coulomb_icr`, `benchmark4b_3D_4finger_coulomb_icr`, `benchmark4b_3D_4finger_rough_coulomb_icr` |
| [`KinematicPicketGrasp.lean`](grasp_lean/GraspCert/KinematicPicketGrasp.lean) | 1,679 | 27 | `norm_chuckOp_le`, `isSquareQuad_iff_geometry`, `det_chuckMatrix_trig`, `det_chuck_radial_eq_zero`, `det_chuck_coil_eq_zero`, `det_chuck_similarity_eq_zero`, `lemma_kinematic_picket_contraction`, `certified_kinematic_and_formClosure_grasp`, `certified_kinematic_and_coulomb_grasp`, `det_quarticShearDPhi_eq_one`, `benchmark5a_boss1_4jaw_picket_grasp`, `benchmark5b_pythShear_4jaw_unit_normal_grasp`, `benchmark5b_pythShear_C1_coupled_grasp`, `benchmark5b_quarticShear_concrete_C1_grasp`, `benchmark5c_pythShear_4jaw_coulomb_grasp` (+ 12 structural lemmas/theorems) |
| [`MesoRoughGrasp.lean`](grasp_lean/GraspCert/MesoRoughGrasp.lean) | 1,562 | 14 | `flat_tip_normal_filter`, `flat_tip_lateral_shift_bound`, `cone_shrinking_general`, `cone_shrinking_2D`, `cone_shrinking_3D`, `componentwise_formClosure_stability`, `meso_rough_coulomb_icr_2D`, `meso_rough_coulomb_icr_3D`, `vgroove_effective_cone_2D`, `benchmark6a_3D_4finger_meso_rough_coulomb`, `benchmark6a_spike_3D_4finger_meso_rough`, `benchmark6b_2D_4finger_flat_frictionless`, `benchmark6b_2D_4finger_meso_rough_coulomb`, `benchmark7_vgroove_macro_locking` |
| [`MacroCaging.lean`](grasp_lean/GraspCert/MacroCaging.lean) | 673 | 12 | `simplex_gap_blocking`, `edge_gap_blocking`, `sandwich_caging_polytope`, `sandwich_caging_2D`, `sandwich_caging_3D`, `quadCage_caging_2D`, `regTetra_caging_3D`, `benchmark8a_bm1_caging_eta_005`, `benchmark8b_balanced_caging_eta_016`, `benchmark8b_symmetric_caging_eta_025`, `benchmark8c_3D_4sphere_tetra_caging`, `benchmark8c_3D_4sphere_tetra_caging_rtip2` (incl. posed `t = 0` clearance) |
| [`TopologicalGrasp.lean`](grasp_lean/GraspCert/TopologicalGrasp.lean) | 835 | 3 | `plane_crossing_common_zero`, `topological_2param_grasp_equilibrium`, `benchmark9_macro_wave_topological_grasp` |
| [`RectangularSDFGrasp.lean`](grasp_lean/GraspCert/RectangularSDFGrasp.lean) | 1,594 | 16 | `rectQuadPos_injective`, `det_rectChuckMat_trig`, `det_rectChuckMat_similarity_obstruction`, `hasFDerivAt_evalSDFOnRect`, `det_sdfGradJac_eq_R_mul_det_rectChuckMat`, `linf_macro_facet_nondegenerate`, `sdf_open_cube_covering`, `sdf_inverted_picket_perturbed`, `minkowski_valley_bridging`, `walsh_hadamard_three_cosine_P_alpha`, `abs_walshPTilde_le_16`, `walshPTilde_sharp`, `benchmark10_rect_sdf_offset_grasp`, `benchmark10_sdf_exact_hit`, `benchmark10_linf_perturbed_exact_hit`, `benchmark10c_linf_constant_offset_Rtip` |
| [`RationalVerifiers.lean`](grasp_lean/GraspCert/RationalVerifiers.lean) | 1,232 | 34 | 17 `_sound` theorems (`verifyPosNormalICR2D/3D`, `verifyRoughICR2D/3D`, `verifyCoulombICR2D/3D`, `verifyRoughCoulombICR2D/3D`, `verifyKinematicPicket`, `verifyJointKinematicFormClosure/Coulomb`, `verifyComponentwiseICR`, `verifyFlatRoughICR2D`, `verifyMesoRoughCoulombICR2D/3D`, `verifyQuadCage2D`, `verifyRegTetraCage3D`) + 17 `decide +kernel` certificates (`bm1`–`bm8c-wide`) |

Support files: [`GraspCert.lean`](grasp_lean/GraspCert.lean) (11 lines), [`Main.lean`](grasp_lean/Main.lean) (198 lines, 24 self-tests), [`AuditAxioms.lean`](grasp_lean/AuditAxioms.lean) (171 lines, 148 `#print axioms`).

---

## Certified Benchmarks Summary (`BM1`–`BM10c`)

| Benchmark | Dim / Contacts | Regime | Key Exact Parameters | Certified Quality / Margin |
| :--- | :--- | :--- | :--- | :--- |
| **BM1** | 2D, 4-finger | Super-Weierstrass rough finite-tip ICR + domain theorem | $C_0 = 5/4,\ \lambda_{\min} = 1/4,\ R_{\mathrm{tip}} = 1/2,\ \eta = 1/350000$ | $Q_1 \ge 1/20 = 0.05000$ |
| **BM2** | 2D, 4-finger | Micro-knurled shaft ($1 + a\cos\omega\theta$, pairwise distinct) + equilibrium contraction | $a = 1/200,\ \omega = 400$ (Walsh–Hadamard flanks); $h = 1/10, \eta = 1/100$ | $Q_1 \ge 35/1024 \approx 0.03418$ |
| **BM3a / 3b** | 3D, 7-finger | Smooth & rough finite-tip form-closure ICR | $C_0 = 2,\ \lambda_{\min} = 1/12,\ \eta = 10^{-8},\ \delta_p = 1/20000$ | $Q_1 \ge 1/96 \approx 0.01042$ |
| **BM4a** | 2D, 3-finger | Exact Coulomb force-closure ICR | $\mu \ge 1/2,\ C_0 = 13/8,\ \lambda_{\min} = 3/16$ | $Q_1 \ge 3/104 \approx 0.02885$ |
| **BM4b / rough** | 3D, 4-finger | Exact circular Coulomb ICR (micro-rough) | $\mu \ge 1/2,\ C_0 = 13/4,\ \lambda_{\min} = 5/72,\ \eta = 10^{-10}$ | $Q_1 \ge 5/936 \approx 0.00534$ |
| **BM5a** | 2D, 4-jaw | Boss #1 quartic shear (`c₁=4, c₂=1`) joint kinematic + FC | $\det L_0 = -64,\ C_L = 499/64,\ C_0 = 313/20$ | $Q_1 \ge 1/1252 \approx 0.00080$ |
| **BM5b / 5c** | 2D, 4-jaw | Pythagorean shear (`c₁=c₂=2/3`), concrete $C^1$ pushed-forward + Coulomb | $\det L_0 = -64/9,\ C_L = 147/64,\ \mu=0$ vs $\mu \ge 1/2$ | $Q_1 \ge 9/1076$ (`5b`) / $7/180$ (`5c`) |
| **BM6a** | 3D, 4-finger | **Meso-rough** circular Coulomb (cone shrinking + comp. Neumann) | $\mu \ge 1 \to 1/2,\ R_{\mathrm{tip}} = 1/2,\ \eta = 1/80 = 0.0125,\ \delta_p = 1/100$ | $Q_1 \ge 1/200 = 0.00500$ |
| **BM6a-spike** | 3D, 4-finger | Isolated worst-case spike drift decomposition | $\mu \ge 1 \to 1/2,\ R_{\mathrm{tip}} = 1/2,\ \delta_c = 1/1000,\ \eta = 1/25000$ | $\delta_p \le 1/100,\ Q_1 \ge 1/200$ |
| **BM6b-flat** | 2D, 4-finger | Frictionless flat-filter ($R_0 = \infty$, $70\times$ above `BM1`) | $\mu = 0,\ R_{\mathrm{tip}} = 1/2,\ \eta = 1/5000,\ \delta_p = 1/100$ | $Q_1 \ge 1/20 = 0.05000$ |
| **BM6b-coul** | 2D, 4-finger | Meso-rough Coulomb square (normal tilt absorbed) | $\mu \ge 1 \to 1/2,\ R_{\mathrm{tip}} = 1/2,\ \eta = 1/80,\ \delta_p = 1/10$ | $Q_1 \ge 1/20 = 0.05000$ |
| **BM7** | 2D, 4-finger | Frictionless 2-point V-groove valley interlocking | $\mu = 0,\ R_{\mathrm{tip}} = 1/4,\ \eta = 3/20 = 0.15,\ (5,12,13)$ flanks | $\mu_{\mathrm{geom}} = 5/12,\ Q_1 \ge 1/8$ |
| **BM8a / 8b / 8b-sym** | 2D, 4-finger | Rigid `SE(2)` sandwich caging (zero normals, $\mu = 0$) | $R_{\mathrm{tip}} = 1/2,\ s \in \{1/2, 1/5, 0\},\ \eta \in \{0.05, 1/6, 0.25\}$ | Strict escape blocking (`0/100` esc) |
| **BM8c / 8c-wide** | 3D, 4-sphere | Rigid `SE(3)` tetrahedral caging (zero normals, $\mu = 0$) | $R_{\mathrm{tip}} \in \{1, 2\},\ \eta \in \{0.05, 1/12\}$ | Strict escape blocking (`0/100` esc) |
| **BM9** | 2D, 2-param | Topological Gale–Hex non-smooth macro-wave contact-radius hit | $\eta_{\mathrm{total}} = 3/10 = 0.30,\ |\delta_i|\le 1/20,\ |\kappa|\le 1/10$ | Exact $C^0$ common zero |
| **BM10 / 10c** | 2D, 4-jaw | Non-$C^1$ $\ell^\infty$ rectangular SDF offset ($\tilde{u}(Q^\star_k) = R_{\mathrm{tip}}$) + crevice bridging | $\alpha = \arcsin(7/25),\ R_0 = 5/8,\ R_{\mathrm{tip}} = 1/2,\ \det J_Q = 12/5,\ \|B_Q\|_\infty = 8/3$ | Exact unique hit ($\text{diff}=0$) |

---

## Python Package Architecture (`rough_grasp/`)

| File | Lines | Purpose |
| :--- | ---: | :--- |
| [`rough_grasp/__init__.py`](rough_grasp/__init__.py) | 287 | Public package exports |
| [`rough_grasp/__main__.py`](rough_grasp/__main__.py) | 7 | `python3 -m rough_grasp` entry point |
| [`rough_grasp/core.py`](rough_grasp/core.py) | 952 | Exact dyadic `Fraction` wrenches, directional rounding (`to_fraction_ceil`/`floor`), Gauss–Jordan inverse/determinant, 1-to-1 mirrors of Lean verifiers 1–11 (plus `verifyFormClosureICR`) |
| [`rough_grasp/finite_tip.py`](rough_grasp/finite_tip.py) | 332 | `tip_normal_bound`, integer-`isqrt` rational witnesses, Super-Weierstrass evaluator & tail bound, 2D/3D ball-drop simulators |
| [`rough_grasp/picket_fence.py`](rough_grasp/picket_fence.py) | 669 | Micro-knurled circle geometry, Walsh–Hadamard `wh_wrench`/`wh_inv`, IVT/Banach equilibrium & 4-jaw contraction solvers, multiscale cascade |
| [`rough_grasp/macro_rough.py`](rough_grasp/macro_rough.py) | 1,228 | Exact `Fraction` mirrors of verifiers 12–17 (`componentwise`, `flat_rough_2d`, `meso_rough_coulomb_2d/3d`, `caging_2d/3d`), V-groove solver, Gale–Hex `solve_plane_crossing_2d`, arbitrary-aspect rectangular SDF chuck & crevice sagitta, coarse-to-fine synthesizer, energy/coherency-gated 2.5D $S_\alpha$ preselector (`walsh_hadamard_p_tilde`, `rigidity_map_25d`, `rotation_invariant_rigidity_map_25d`, `propose_grasps_25d`) |
| [`rough_grasp/synthesizer.py`](rough_grasp/synthesizer.py) | 802 | 2D/3D stereographic exact-unit rationalizers, grasp synthesis with original-input coverage checks, `.lean` proof exporter (`by decide +kernel`, incl. scan certificates), `lake env lean` wrapper |
| [`rough_grasp/scan_io.py`](rough_grasp/scan_io.py) | 917 | Loaders/writers for `.ply` (ASCII/binary), `.obj`, `.stl` (ASCII/binary), `.xyz`/`.pts`/`.csv`/`.npy`, coherent inward-normal orientation, and 16-bit depth/height images (`.png`/`.tif`, `realsense-d435`, `gelsight-mini`, orthographic) |
| [`rough_grasp/scan_planner.py`](rough_grasp/scan_planner.py) | 1,743 | End-to-end certified 4-finger planner on real 3D/2.5D scans (`meso3d`, `cage3d`, `depth25d`) with exact-rational witnesses, winding-number interior constraint, energy/coherency-gated $S_\alpha$ proposals, `spike_covered` reporting, and diagnostic plots |
| [`rough_grasp/mujoco_bridge.py`](rough_grasp/mujoco_bridge.py) | 534 | MJCF `.xml` scene exporter and optional MuJoCo 6-DOF dynamic disturbance-wrench rollout verifier (with exact tetrahedral escape threshold $D/\sqrt{3}$ and 4-finger contact gate) |
| [`rough_grasp/benchmarks.py`](rough_grasp/benchmarks.py) | 713 | Exact rational BM1–BM5c benchmark runner, certified 3-level BM5b cascade, adversarial Monte Carlo validator, 4 benchmark Matplotlib plots |
| [`rough_grasp/simulations.py`](rough_grasp/simulations.py) | 2,689 | Full 10-simulation physical validation suite (`Sim 1`–`Sim 10`): dynamics, failure boundaries, rigid-projection caging escape, deep-crevice SDF bridging, Cauchy/skewed zero-bias MC, monotone height-warp invariance, and 5 publication plots |
| [`rough_grasp/cli.py`](rough_grasp/cli.py) | 764 | CLI subcommands: `benchmarks`, `verify` (all 18 exact-rational kinds + `ScanGraspPlan` JSON reports), `synthesize`, `simulate`, `scan` (`--invert-depth`/`--no-invert-depth`, `--require-spike-covered`) |
| [`tests/test_rough_grasp.py`](tests/test_rough_grasp.py) | 729 | 18 core unit & integration tests including negative/boundary rejections, all `macro_rough` verifiers/solvers, full `Sim 1`–`Sim 10` suite, and live `Python → .lean → lake env lean` kernel verification |
| [`tests/test_scan_mujoco.py`](tests/test_scan_mujoco.py) | 295 | 9 tests covering 3D stereographic unit rationalization, scan I/O round-trips, RealSense/GelSight depth loading, `meso3d`/`cage3d`/`depth25d` planning + negative rejections, live Lean 4 scan kernel checks, and MuJoCo dynamic rollouts |
| [`examples/generate_sample_scans.py`](examples/generate_sample_scans.py) | 176 | Reproducible generator for sample scans under `examples/scans/` (`rough_stone_block.ply`, `rough_cobble_cage.obj`, `realsense_part_depth.png`) |

### Verification & Physical Simulation Plots (`results/`)

| Super-Weierstrass Finite-Tip Filter (BM1) | Micro-Knurled Shaft Locking (BM2) |
| :---: | :---: |
| ![BM1 Super-Weierstrass Finite-Tip Filter](results/bm1_super_weierstrass_tip.png) | ![BM2 Micro-Knurled Shaft Locking](results/bm2_knurled_shaft_locking.png) |

| Warped 4-Jaw Kinematic Contraction (BM5) | ICR Stability Phase Diagram & Monte Carlo |
| :---: | :---: |
| ![BM5 Warped 4-Jaw Contraction](results/bm5_warped_4jaw_contraction.png) | ![ICR Phase Diagram and Monte Carlo](results/icr_phase_and_mc.png) |

| Meso/Macro Scale, V-Groove & Sandwich Caging (`Sim 7–8`) | Rectangular SDF Crevice Bridging & Unbiased 2.5D $S_\alpha$ (`Sim 9–10`) |
| :---: | :---: |
| ![Meso and Macro Caging](results/sim_meso_macro_caging.png) | ![SDF Crevices and 2.5D Perception](results/sim_sdf_topo_25d.png) |

Additional dynamics, synthesis, and real-scan plots: [`sim_bm1_bm2_dynamics.png`](results/sim_bm1_bm2_dynamics.png), [`sim_bm4b_3d_coulomb.png`](results/sim_bm4b_3d_coulomb.png), [`sim_bm5_chuck_and_synthesis.png`](results/sim_bm5_chuck_and_synthesis.png), [`scan_meso3d.png`](results/scan_meso3d.png), [`scan_cage3d.png`](results/scan_cage3d.png), [`scan_depth25d.png`](results/scan_depth25d.png).

---

## Reproducing Locally

### 1. Lean 4 Proofs, Axiom Audit, and Standalone Verifier CLI

Requires [elan](https://github.com/leanprover/elan) (automatically selects `leanprover/lean4:v4.37.0-rc1` from [`grasp_lean/lean-toolchain`](grasp_lean/lean-toolchain)):

```bash
cd grasp_lean
lake exe cache get
lake build GraspCert
lake build grasp_cert_cli
lake exe grasp_cert_cli --self-test
lake env lean AuditAxioms.lean
```

To verify an external exact-rational certificate file (`icr <d>` format, documented in [`grasp_lean/README.md`](grasp_lean/README.md)):

```bash
lake exe grasp_cert_cli --check path/to/certificate.cert
```

### 2. Python Benchmarks, Physical Simulations, and End-to-End Tests

Requires Python 3.10+ with `numpy`, `matplotlib`, and `pytest`:

```bash
# Run core exact rational benchmark certificates & adversarial MC (4 plots)
python3 -m rough_grasp benchmarks --mc 1000 --plots results/

# Run all 10 physical & macro-roughness simulations (5 plots)
python3 -m rough_grasp simulate --plots results/

# Verify any JSON certificate (supports all 18 exact-rational kinds + ScanGraspPlan JSON reports)
python3 -m rough_grasp verify cert.json

# Synthesize a certified grasp and verify its exported proof in the Lean 4 kernel
python3 -m rough_grasp synthesize contacts.json --mode form --export-lean out.lean --lean-check

# Run full pytest suite (27 tests, incl. live Python -> .lean -> lake env lean & MuJoCo checks;
# bare `pytest -v` also works out of the box via pyproject.toml)
pytest -v
```

### 3. Real 3D / 2.5D Scans & Optional MuJoCo Verification

Zero heavy dependencies are required to load `.ply` (ASCII / binary LE & BE), `.obj`, `.stl` (binary / ASCII), `.xyz`/`.pts`/`.csv`/`.npy`, or 16-bit depth/height images (`.png`/`.tif`, with presets `realsense-d435`, `gelsight-mini`, or orthographic `--depth-preset none --pixel-size-mm <mm>`) or to export MJCF `.xml` scenes (`numpy`, `matplotlib`, and `Pillow` suffice). Install `pip install mujoco` to execute live 6-DOF dynamic wrench rollouts:

```bash
# Generate reproducible ~100 mm sample scans under examples/scans/
python3 examples/generate_sample_scans.py

# 3D 4-finger meso-rough Coulomb certificate (verifyMesoRoughCoulombICR3D) + Lean 4 + MuJoCo
python3 -m rough_grasp scan examples/scans/rough_stone_block.ply \
  --mode meso3d --mu 0.8 --export-lean /tmp/stone_cert.lean --lean-check \
  --export-mjcf results/stone_scene.xml --mujoco --plot results/scan_meso3d.png

# Frictionless (mu = 0) 3D 4-sphere tetrahedral cage (verifyRegTetraCage3D) + Lean 4 + MuJoCo
python3 -m rough_grasp scan examples/scans/rough_cobble_cage.obj \
  --mode cage3d --export-lean /tmp/cobble_cert.lean --lean-check \
  --export-mjcf results/cobble_scene.xml --mujoco --plot results/scan_cage3d.png

# 2.5D Intel RealSense D435 16-bit depth PNG (S_alpha selector + verifyMesoRoughCoulombICR2D)
python3 -m rough_grasp scan examples/scans/realsense_part_depth.png \
  --mode depth25d --depth-preset realsense-d435 --mu 0.85 \
  --export-lean /tmp/depth_cert.lean --lean-check --plot results/scan_depth25d.png
```

Add `--sensor-noise <meters>` to inflate every patch slab (or shrink the inscribed cage ball) conservatively for real sensor noise and inter-sample spacing, `--invert-depth` / `--no-invert-depth` to control 2.5D height polarity explicitly, or `--require-spike-covered` to enforce the stricter worst-case isolated-spike lateral-shift bound $\sqrt{4\eta R_{\mathrm{tip}} - 4\eta^2} \le \delta_p$ on meso plans. The interactive viewer opens any exported scene via `python3 -m mujoco.viewer --mjcf results/stone_scene.xml`.

### 4. Rebuilding the LaTeX Manuscript (`paper/`)

```bash
tectonic -X compile paper/certified_rough_grasping.tex
# or: pdflatex -output-directory=paper paper/certified_rough_grasping.tex (2 passes)
```

---

## Declaration of AI Assistance

The core mathematical ideas, geometric constructions, and overall research direction were conceived and directed by the author. AI coding assistants were used to help author and debug the Lean 4 / Mathlib4 formalization, exact-rational verifiers, Python synthesis/simulation toolkit, and Matplotlib verification figures. Every one of the 148 formal theorems is independently verified by the Lean 4 kernel (`0 sorry`, `0 native_decide`, standard axioms only), and the author takes full responsibility for all mathematical claims and code.

## License

MIT — see [`LICENSE`](LICENSE).
