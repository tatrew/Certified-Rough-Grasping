# `grasp_lean` — Certified Rough Grasping Formalization (Lean 4 + Mathlib4)

Self-contained machine-checked **Lean 4 (`v4.37.0-rc1`) + Mathlib4** formalization and standalone exact-rational CLI verifier covering micro-, meso-, and macro-roughness ($\eta \in [10^{-10}, 0.30]$) for 2D & 3D 4-finger and spatial 7-finger grasps.

Bridges three companion works by the author (with self-contained ports, zero sibling path dependencies):
- *Inscribed Squares via Transverse Picket-Fence Contractions* (`Transverse-Picket-Fence-Contraction`),
- *Similarity Rigidity, the Inverted 4D Picket-Fence, and Inscribed Rectangles on Non-Smooth Spirals* (`Similarity-Rigidity-Inscribed-Rectangles`), and
- *Spiral-Wave Rigidity Prototype* (`Spiral-Wave-Rigidity-Prototype`).

## Modules (`10,341` library lines / `10,710` total Lean lines, `141` audited theorems)

- **`GraspCert/GraspBasic.lean`** (489 lines, 8 theorems): $d$-dimensional augmented wrench matrix $A(w)$, strict form closure, Ferrari–Canny $Q_1$ ($\ell^\infty$ and $\ell^2$) quality certificates from $B_0 = A(w_0)^{-1}$, and zero-determinant symmetry obstructions ruling out frictionless form closure on smooth 2D circles and 3D spheres.
- **`GraspCert/ICRStability.lean`** (1,002 lines, 8 theorems): Neumann-series inverse stability (`neumann_inv_bound`), general wrench-space ICR stability (`icr_formClosure_stability`), Lipschitz wrench bounds (`wrench2D_sub_le`, `wrench3D_sub_le`), coupled position/normal 2D & 3D frictionless ICR, and exact circular/quadratic Coulomb friction force-closure ICR.
- **`GraspCert/FiniteTipFilter.lean`** (592 lines, 7 theorems): rigid spherical fingertip geometric low-pass filter across a two-sided $C^0$ Hausdorff shell $[R_0 - \eta, R_0 + \eta + \beta]$, composing directly with frictionless and exact Coulomb rough-surface ICR (`certified_rough_icr_2D/3D`, `certified_rough_coulomb_icr_2D/3D`).
- **`GraspCert/PicketGrasp.lean`** (967 lines, 6 theorems): sinusoidal micro-knurled circular shaft geometry $r(\theta) = 1 + a \cos(\omega\theta)$, exact Walsh–Hadamard wrench inverse (`whWrench_mul_whInv`), 4-finger pairwise-distinct frictionless picket-fence form closure (target flank slope `5/12`) breaking the circle obstruction, and equal-load Banach equilibrium contraction.
- **`GraspCert/GraspBenchmarks.lean`** (951 lines, 12 theorems): exact rational checker `verifyFormClosureICR` + soundness, Super-Weierstrass exact envelope, and kernel-checked Benchmarks `BM1`–`BM4b-rough` (incl. global domain non-penetration `benchmark1_2D_superWeierstrass_domain_icr`).
- **`GraspCert/KinematicPicketGrasp.lean`** (1,332 lines, 25 theorems): inscribed-square 4-jaw chuck operator `chuckOp`, exact trigonometric determinant `det_chuckMatrix_trig`, radial/coil/unified similarity obstructions (`det_chuck_similarity_eq_zero`), Cramer's-rule bound, Banach four-arc contraction, joint kinematic + form-closure/Coulomb theorems, quartic shears `quarticShear`, coupled $C^1$ tangent-to-normal bound, and Benchmarks `BM5a`, `BM5b` (unit $(3,4,5)$ + $C^1$-coupled non-degeneracy), and `BM5c`.
- **`GraspCert/MesoRoughGrasp.lean`** (1,485 lines, 14 theorems): flat half-space filter (`flat_tip_normal_filter`, $R_0 \to \infty$), exact Pythagorean lateral shift decomposition (`flat_tip_lateral_shift_bound`), zero-trig polynomial friction-cone shrinking (`cone_shrinking_general`, `2D`, `3D`), tight componentwise Neumann stability (`componentwise_formClosure_stability`), meso-rough Coulomb ICR (`meso_rough_coulomb_icr_2D/3D`), frictionless 2-point V-groove geometric friction cone (`vgroove_effective_cone_2D`), and Benchmarks `BM6a` (3D 4-finger, $\eta = 1/80$), `BM6a-spike`, `BM6b-flat` ($\mu = 0, \eta = 1/5000$), `BM6b-coulomb` ($\eta = 1/80$), and `BM7` (frictionless V-groove, $\eta = 3/20 = 0.15$).
- **`GraspCert/MacroCaging.lean`** (661 lines, 12 theorems): simplex & edge gap blocking (`simplex_gap_blocking`, `edge_gap_blocking`), general rigid-motion escape-impossibility sandwich caging (`sandwich_caging_polytope`, `2D` `SE(2)`, `3D` `SE(3)` — zero normals, zero friction, zero smoothness), 2D `quadCage_caging_2D`, 3D 4-sphere `regTetra_caging_3D`, and two-sided Benchmarks `BM8a` ($\eta = 0.05$), `BM8b` ($\eta = 1/6$), `BM8b-sym` ($\eta = 0.25$), `BM8c` ($\eta = 0.05$), `BM8c-wide` ($\eta = 1/12$) proving both initial non-penetration at $t=0$ and strict collision on escape.
- **`GraspCert/TopologicalGrasp.lean`** (833 lines, 3 theorems): self-contained port of the Gale–Hex dual-triangulation parity argument and Bolzano–Poincaré–Miranda common-zero theorem (`plane_crossing_common_zero`), `topological_2param_grasp_equilibrium`, and `BM9` (non-smooth macro-wave equilibrium at $\eta_{\mathrm{total}} = 0.30$).
- **`GraspCert/RectangularSDFGrasp.lean`** (798 lines, 12 theorems): arbitrary-aspect rectangular 4-jaw chuck `rectChuckOp`, `rectQuadPos_injective`, `det_rectChuckMat_trig`, unified similarity obstruction `det_rectChuckMat_similarity_obstruction`, exact duality $\det D\Psi_\alpha = R\det L_\alpha(\nabla u)$, sharp-cornered $\ell^\infty$ non-degeneracy, quantitative Banach open-cube covering on SDF offset levels (`sdf_open_cube_covering`, `sdf_inverted_picket_perturbed`), morphological crevice bridging (`minkowski_valley_bridging`), exact 3-cosine Walsh–Hadamard identity (`walsh_hadamard_three_cosine_P_alpha`) + sharp bound `abs_walshPTilde_le_16`, and `BM10` (`benchmark10_rect_sdf_offset_grasp`, `benchmark10_sdf_exact_hit`).
- **`GraspCert/RationalVerifiers.lean`** (1,231 lines, 34 theorems): **17** computable exact-rational checkers over `ℚ` (zero floats, zero `Real.sqrt`) — the original 11 plus `verifyComponentwiseICR`, `verifyFlatRoughICR2D`, `verifyMesoRoughCoulombICR2D/3D`, `verifyQuadCage2D`, and `verifyRegTetraCage3D` — paired with 17 soundness theorems and 17 `decide +kernel` benchmark certificates.
- **`GraspCert.lean`** (11 lines): root library import file.
- **`Main.lean`** (194 lines): standalone CLI executable `grasp_cert_cli` (**24** built-in exact rational self-tests covering `BM1`–`BM8c-wide`).
- **`AuditAxioms.lean`** (164 lines): `#print axioms` audit across all **141 theorems**.

## Build, Self-Test & Axiom Audit

```bash
lake exe cache get
lake build GraspCert
lake build grasp_cert_cli
lake exe grasp_cert_cli --self-test
lake env lean AuditAxioms.lean
```

All rational reflection proofs use `decide +kernel` (never `native_decide`), and zero `sorry`, `axiom`, `admit`, `unsafe`, `implemented_by`, or `extern` tokens exist anywhere in executable/proof Lean code. Every theorem in `AuditAxioms.lean` depends exclusively on Lean's standard axioms `[propext, Classical.choice, Quot.sound]`.

## External Certificate File Format (`--check`)

`grasp_cert_cli --check <path>` parses whitespace/comma-separated exact integers or fractions `p/q` (`q ≠ 0`), ignoring `#` line comments:

```text
# Header: wrench dimension d (number of contacts is n = d + 1)
icr <d>
<C0> <lam_min> <eps>
<w0_{0,0}> ... <w0_{0,d-1}>
...
<w0_{d,0}> ... <w0_{d,d-1}>
<B0_{0,0}> ... <B0_{0,d}>
...
<B0_{d,0}> ... <B0_{d,d}>
```

Example (2D 4-finger BM1, `d = 3`):

```text
icr 3
5/4 1/4 1/100
-1 0 1/2
0 -1 -1/2
1 0 1/2
0 1 -1/2
-1/2 0 1/2 1/4
0 -1/2 -1/2 1/4
1/2 0 1/2 1/4
0 1/2 -1/2 1/4
```
