"""Command-line interface for ``rough_grasp``.

Subcommands:
  * ``benchmarks`` — run all exact rational certificates, solvers, MC stress tests,
    and optionally write plots to ``--plots <dir>``.
  * ``simulate`` — run all 10 end-to-end physical & failure-boundary simulations
    (micro-rough ball-drop, meso cone-shrinking, V-groove seating, 2D/3D macro caging,
    Gale–Hex equilibria, rectangular SDF crevice bridging, and 2.5D S_alpha perception).
  * ``scan`` — load a 3D mesh/point cloud (.ply/.obj/.stl/.xyz/.npy) or 2.5D depth image
    (RealSense/GelSight PNG/TIFF), synthesize 4 certified grasp coordinates, optionally
    export & kernel-check a Lean 4 certificate, and test dynamics in MuJoCo.
  * ``verify`` — verify a JSON grasp certificate file in exact rational arithmetic.
  * ``synthesize`` — synthesize a certified 2D/3D grasp from JSON candidate contacts
    and optionally export & kernel-check a ``.lean`` certificate.
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import numpy as np

from .benchmarks import generate_plots, run_all_benchmarks
from .macro_rough import (
    verify_caging_2d,
    verify_caging_3d,
    verify_componentwise_icr,
    verify_flat_rough_icr_2d,
    verify_meso_rough_coulomb_2d,
    verify_meso_rough_coulomb_3d,
)
from .simulations import generate_simulation_plots, run_all_simulations
from .core import (
    verify_coulomb_icr_2d,
    verify_coulomb_icr_3d,
    verify_form_closure_icr,
    verify_joint_kinematic_coulomb,
    verify_joint_kinematic_form_closure,
    verify_kinematic_picket,
    verify_pos_normal_icr_2d,
    verify_pos_normal_icr_3d,
    verify_rough_coulomb_icr_2d,
    verify_rough_coulomb_icr_3d,
    verify_rough_icr_2d,
    verify_rough_icr_3d,
)
from .synthesizer import (
    export_lean_certificate,
    lean_check_file,
    synthesize_coulomb_2d,
    synthesize_form_closure_2d,
    synthesize_form_closure_3d,
)


def _cmd_benchmarks(args: argparse.Namespace) -> int:
    summary = run_all_benchmarks(n_mc=args.mc, seed=args.seed)
    print("=== Exact Rational Certificates (Q) ===")
    all_ok = True
    for key, res in summary["certificates"].items():
        status = "PASS" if res.valid else "FAIL"
        if not res.valid:
            all_ok = False
        q1_s = f"Q1 >= {res.q1_lower} ({float(res.q1_lower):.5f})" if res.q1_lower else f"rho = {res.epsilon}"
        print(f"  [{status}] {key:20s}  {q1_s}")

    print("\n=== Symmetry Obstructions ===")
    print(f"  2D smooth circle aug det      : {summary['circle_det']}")
    print(f"  4-jaw radial chuck det        : {summary['radial_chuck_det']:.1f}")

    bm2 = summary["bm2_solution"]
    bm2_eq = summary["bm2_equilibrium"]
    print("\n=== Benchmark 2: Micro-Knurled Shaft (a=1/200, omega=400) ===")
    print(f"  Theorem 4.1 applies           : {bm2.theorem_4_1_applies}")
    print(f"  Max wrench deviation          : {bm2.max_wrench_dev:.6e}  (budget 1/250 = 4.000e-3)")
    print(f"  Certified Q1 lower bound      : {bm2.certified_q1:.6f}  (35/1024)")
    print(
        f"  Equal-load Banach final res   : {bm2_eq.residuals[-1]:.3e} in "
        f"{len(bm2_eq.step_norms)} iters (certified={bm2_eq.certified})"
    )

    print("\n=== Benchmark 5b: Multiscale Lacunary 4-Jaw Cascade ===")
    for lvl in summary["bm5b_cascade"]:
        if not lvl.contraction.certified:
            all_ok = False
        print(
            f"  Level {lvl.level}: a={lvl.amplitude:.1e}, omega={lvl.frequency:9d} | "
            f"||F(Q*)||_inf={lvl.residual_inf:.2e} | side={lvl.side_length:.6f} | "
            f"min_bary={float(np.min(lvl.barycentric)):.4f} | "
            f"4*C_L*lam={lvl.contraction.contraction_const:.3f} | cert={lvl.contraction.certified}"
        )

    sim = summary["ball_sim_2d"]
    print("\n=== Benchmark 1: 2D Super-Weierstrass Ball-Drop Check ===")
    print(f"  Exact envelope |W(t)| <=      : {summary['sw_envelope']} ({float(summary['sw_envelope']):.3e})")
    print(f"  Empirical ||n_eff - n0||_2    : {sim.normal_error:.3e}")
    print(f"  Certified tipNormalBound      : {sim.certified_normal_bound:.3e}  (shell_ok={sim.shell_ok})")

    print("\n=== Adversarial Monte Carlo Stress Tests ===")
    for m in summary["monte_carlo"]:
        if m.violations > 0:
            all_ok = False
        print(
            f"  {m.name:25s}: n={m.n_samples:4d} | cert Q1={m.certified_q1:.5f} | "
            f"min exact Q1={m.min_empirical_q1:.5f} | violations={m.violations}"
        )

    if args.plots:
        paths = generate_plots(args.plots, summary=summary)
        print(f"\nSaved {len(paths)} plots to {Path(args.plots).resolve()}:")
        for p in paths:
            print(f"  - {p.name}")

    return 0 if all_ok else 1


def _normalize_verify_payload(raw: dict) -> dict:
    """Normalize either a direct ``kind`` JSON certificate or a ``ScanGraspPlan`` JSON report."""
    if "kind" in raw:
        return raw
    payload = raw.get("cert_payload_q", raw)
    verifier = payload.get("verifier")
    if verifier == "verifyMesoRoughCoulombICR3D":
        return {
            "kind": "meso_rough_coulomb_icr_3d",
            "p0": payload["p0_q"],
            "n0": payload["n0_q"],
            "idx": payload["idx"],
            "t": payload["t_q"],
            "B0": payload["B0_q"],
            "C0": payload["C0_q"],
            "theta": payload["theta_q"],
            "delta_b": payload["delta_b_q"],
            "lam_eff": payload["lam_eff_q"],
            "mu_min": payload["mu_min_q"],
            "mu_eff": payload["mu_eff_q"],
            "R_tip": payload["R_tip_q"],
            "eta": payload["eta_q"],
            "s_alpha": payload["s_alpha_q"],
            "delta_p": payload["delta_p_q"],
        }
    if verifier == "verifyMesoRoughCoulombICR2D":
        return {
            "kind": "meso_rough_coulomb_icr_2d",
            "p0": payload["p0_q"],
            "n0": payload["n0_q"],
            "idx": payload["idx"],
            "s": payload["s_q"],
            "B0": payload["B0_q"],
            "C0": payload["C0_q"],
            "theta": payload["theta_q"],
            "delta_b": payload["delta_b_q"],
            "lam_eff": payload["lam_eff_q"],
            "mu_min": payload["mu_min_q"],
            "mu_eff": payload["mu_eff_q"],
            "R_tip": payload["R_tip_q"],
            "eta": payload["eta_q"],
            "s_alpha": payload["s_alpha_q"],
            "delta_p": payload["delta_p_q"],
        }
    if verifier == "verifyRegTetraCage3D":
        return {
            "kind": "caging_3d",
            "D_sq": payload["D_sq_q"],
            "R_tip": payload["R_tip_q"],
            "r_in": payload["r_in_q"],
        }
    if verifier == "verifyQuadCage2D":
        return {
            "kind": "caging_2d",
            "d": payload["d_q"],
            "s": payload["s_q"],
            "R_tip": payload["R_tip_q"],
            "r_in": payload["r_in_q"],
        }
    return raw


def _cmd_verify(args: argparse.Namespace) -> int:
    raw_data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    data = _normalize_verify_payload(raw_data)
    kind = data.get("kind")
    if not kind:
        print("JSON certificate must contain 'kind' or a supported 'cert_payload_q.verifier'.", file=sys.stderr)
        return 2
    if kind == "form_closure_icr":
        res = verify_form_closure_icr(data["w0"], data["B0"], data["C0"], data["lam_min"], data["eps"])
    elif kind == "pos_normal_icr_2d":
        res = verify_pos_normal_icr_2d(
            data["p0"], data["n0"], data["B0"], data["R"], data["C0"], data["lam_min"],
            data["delta_p"], data["delta_n"],
        )
    elif kind == "pos_normal_icr_3d":
        res = verify_pos_normal_icr_3d(
            data["p0"], data["n0"], data["B0"], data["R"], data["C0"], data["lam_min"],
            data["delta_p"], data["delta_n"],
        )
    elif kind == "rough_icr_2d":
        res = verify_rough_icr_2d(
            data["p0"], data["n0"], data["B0"], data["R"], data["C0"], data["lam_min"],
            data["R_tip"], data["R0"], data["eta"], data["beta"], data["delta_p"],
            data["s_hi"], data["delta_n_hi"],
        )
    elif kind == "rough_icr_3d":
        res = verify_rough_icr_3d(
            data["p0"], data["n0"], data["B0"], data["R"], data["C0"], data["lam_min"],
            data["R_tip"], data["R0"], data["eta"], data["beta"], data["delta_p"],
            data["s_hi"], data["delta_n_hi"],
        )
    elif kind == "coulomb_icr_2d":
        res = verify_coulomb_icr_2d(
            data["p0"], data["n0"], data["idx"], data["s"], data["B0"], data["R"],
            data["C0"], data["lam_min"], data["mu_min"], data["delta_p"], data["delta_n"],
        )
    elif kind == "coulomb_icr_3d":
        res = verify_coulomb_icr_3d(
            data["p0"], data["n0"], data["idx"], data["t"], data["B0"], data["R"],
            data["C0"], data["lam_min"], data["mu_min"], data["delta_p"], data["delta_n"],
        )
    elif kind == "rough_coulomb_icr_2d":
        res = verify_rough_coulomb_icr_2d(
            data["p0"], data["n0"], data["idx"], data["s"], data["B0"], data["R"],
            data["C0"], data["lam_min"], data["mu_min"], data["R_tip"], data["R0"],
            data["eta"], data["beta"], data["delta_p"], data["s_hi"], data["delta_n_hi"],
        )
    elif kind == "rough_coulomb_icr_3d":
        res = verify_rough_coulomb_icr_3d(
            data["p0"], data["n0"], data["idx"], data["t"], data["B0"], data["R"],
            data["C0"], data["lam_min"], data["mu_min"], data["R_tip"], data["R0"],
            data["eta"], data["beta"], data["delta_p"], data["s_hi"], data["delta_n_hi"],
        )
    elif kind == "kinematic_picket":
        res = verify_kinematic_picket(
            data["Q"], data["u"], data["B_L"], data["C_L"], data["h"], data["eta"], data["lam"]
        )
    elif kind == "joint_kinematic_form_closure":
        res = verify_joint_kinematic_form_closure(
            data["Q"], data["u"], data["n0"], data["B_L"], data["B_W"], data["R"], data["M_u"],
            data["C_L"], data["h"], data["eta"], data["lam"], data["C0"], data["lam_min"],
            data["delta_p"], data["delta_n"],
        )
    elif kind == "joint_kinematic_coulomb":
        res = verify_joint_kinematic_coulomb(
            data["Q"], data["u"], data["n0"], data["idx"], data["ray_s"], data["B_L"],
            data["B_W"], data["R"], data["M_u"], data["C_L"], data["h"], data["eta"],
            data["lam"], data["C0"], data["lam_min"], data["mu_min"], data["delta_p"],
            data["delta_n"],
        )
    elif kind == "componentwise_icr":
        res = verify_componentwise_icr(
            data["w0"], data["B0"], data["delta_mat"], data["C0"],
            data["theta"], data["delta_b"], data["lam_eff"],
        )
    elif kind == "flat_rough_icr_2d":
        res = verify_flat_rough_icr_2d(
            data["p0"], data["n0"], data["B0"], data["R"], data["C0"],
            data["theta"], data["delta_b"], data["lam_eff"], data["R_tip"],
            data["eta"], data["delta_p"], data["delta_n_hi"],
        )
    elif kind == "meso_rough_coulomb_icr_2d":
        res = verify_meso_rough_coulomb_2d(
            data["p0"], data["n0"], data["idx"], data["s"], data["B0"],
            data["C0"], data["theta"], data["delta_b"], data["lam_eff"],
            data["mu_min"], data["mu_eff"], data["R_tip"], data["eta"],
            data["s_alpha"], data["delta_p"],
        )
    elif kind == "meso_rough_coulomb_icr_3d":
        res = verify_meso_rough_coulomb_3d(
            data["p0"], data["n0"], data["idx"], data["t"], data["B0"],
            data["C0"], data["theta"], data["delta_b"], data["lam_eff"],
            data["mu_min"], data["mu_eff"], data["R_tip"], data["eta"],
            data["s_alpha"], data["delta_p"],
        )
    elif kind == "caging_2d":
        res = verify_caging_2d(data["d"], data["s"], data["R_tip"], data["r_in"])
    elif kind == "caging_3d":
        res = verify_caging_3d(data["D_sq"], data["R_tip"], data["r_in"])
    else:
        print(f"Unknown certificate kind: {kind}", file=sys.stderr)
        return 2

    print(f"Certificate ({res.kind}): {'VALID' if res.valid else 'INVALID'}")
    if res.q1_lower is not None:
        print(f"  Q1 >= {res.q1_lower} ({float(res.q1_lower):.6f})")
    if not res.valid:
        print(f"  Failed checks: {', '.join(res.failed_checks())}")
    return 0 if res.valid else 1


def _cmd_synthesize(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    pts = np.asarray(data["points"], dtype=float)
    nms = np.asarray(data["normals"], dtype=float)
    dim = pts.shape[1]
    if args.mode == "coulomb":
        if dim != 2:
            print("Coulomb synthesis CLI currently supports 2D contacts.", file=sys.stderr)
            return 2
        cert = synthesize_coulomb_2d(pts, nms, mu_min=Fraction(args.mu), max_den=args.max_den)
    elif dim == 2:
        cert = synthesize_form_closure_2d(pts, nms, max_den=args.max_den)
    elif dim == 3:
        cert = synthesize_form_closure_3d(pts, nms, max_den=args.max_den)
    else:
        print(f"Unsupported contact dimension: {dim}", file=sys.stderr)
        return 2

    print(f"Synthesized {cert.dim}D {cert.mode} certificate (indices={cert.indices}):")
    print(f"  C0      = {cert.C0_q} ({float(cert.C0_q):.5f})")
    print(f"  lam_min = {cert.lam_min_q} ({float(cert.lam_min_q):.5f})")
    print(f"  eps     = {cert.eps_q} ({float(cert.eps_q):.6e})")
    print(f"  Q1 >=   = {cert.q1_q} ({float(cert.q1_q):.6f})")

    if args.export_lean:
        out_path = Path(args.export_lean)
        export_lean_certificate(cert, name=args.name, out_path=out_path)
        print(f"  Wrote Lean 4 certificate: {out_path}")
        if args.lean_check:
            proc = lean_check_file(out_path)
            if proc.returncode == 0:
                print("  Lean 4 kernel check: PASSED")
                if proc.stdout.strip():
                    print(proc.stdout.strip())
            else:
                print("  Lean 4 kernel check: FAILED", file=sys.stderr)
                print(proc.stdout + proc.stderr, file=sys.stderr)
                return 1
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    res = run_all_simulations(
        seed=args.seed, n_chuck_trials=args.chuck_trials, n_polygons=args.polygons
    )
    s1 = res["sim1_bm1_fractal_square"]
    s2 = res["sim2_bm2_knurled_shaft"]
    s3 = res["sim3_bm4b_3d_coulomb"]
    s4 = res["sim4_bm5_4jaw_chuck"]
    s5 = res["sim5_bm3b_3d_cube"]
    s6 = res["sim6_random_polygons"]

    def _tag(ok: bool) -> str:
        return "PASS" if ok else "FAIL"

    print(f"=== Sim 1 [{_tag(s1.passed)}]: BM1 2D 4-Finger Fractal Square (R_tip=0.5, eta=1/350000) ===")
    for fam, st in s1.family_stats.items():
        print(
            f"  {fam:18s}: max|dp|={st['max_pos_err']:.2e} | max|dn|={st['max_norm_err']:.2e} "
            f"<= {st['max_cert_bound']:.2e} | min Q1={st['min_q1']:.5f} (cert {s1.certified_q1:.5f}) | "
            f"held={st['wrenches_held']}/{st['wrenches_tested']}"
        )
    print(
        f"  Global core gap={s1.min_global_clearance:.3e} | finger-pair gap={s1.min_finger_pair_gap:.4f} | "
        f"face_clear={s1.face_clearance_ok} | twist block margin={s1.min_twist_block_margin:.4f}"
    )
    print(
        f"  Dynamics max|theta|: cert={float(np.max(np.abs(s1.dyn_theta_cert))):.3e} rad vs "
        f"broken(eta={s1.dyn_broken_eta})={float(np.max(np.abs(s1.dyn_theta_broken))):.3e} rad | "
        f"spike Q1<=0 at eta~{s1.spike_break_eta:.4f}"
    )

    print(f"\n=== Sim 2 [{_tag(s2.passed)}]: BM2 2D 4-Finger Frictionless Knurled Shaft (mu=0) ===")
    print(
        f"  Empirical Q1={s2.empirical_q1:.5f} (cert {s2.certified_q1:.5f}) | "
        f"wrenches held={s2.wrenches_held}/{s2.wrenches_tested}"
    )
    print(
        f"  Dynamics (tau=+-{s2.test_torque}): smooth final |theta|={s2.final_theta_smooth:.5f} rad vs "
        f"knurled max |theta|={s2.max_abs_theta_knurled:.3e} rad (x{s2.spin_suppression_ratio:.0f} locked)"
    )
    print(
        f"  Local convex R_curv={s2.local_curv_radius:.5f} | "
        f"max collision-free external R_tip={s2.r_tip_max_collision_free:.5f} | "
        f"slope thresh={s2.slope_threshold:.5f}"
    )

    print(f"\n=== Sim 3 [{_tag(s3.passed)}]: BM4b-rough 3D 4-Finger Coulomb Sphenoid (mu=0.5) ===")
    print(
        f"  Convex margin={s3.convexity_min_margin:.3f} | finger-pair gap={s3.min_finger_pair_gap:.4f} | "
        f"dense max|dp|={s3.max_pos_err:.2e} (cert 5.00e-06) | spike|dp|={s3.spike_pos_err:.2e} "
        f"(sqrt(4*eta*R_tip)={s3.footprint_radius:.2e})"
    )
    print(
        f"  max|dn|={s3.max_norm_err:.2e} <= {s3.certified_norm_bound:.2e} | "
        f"worst Q1={s3.empirical_q1:.5f} (cert {s3.certified_q1:.5f}) | "
        f"held={s3.wrenches_held}/{s3.wrenches_tested} | max eq res={s3.max_eq_residual:.2e}"
    )
    print(
        f"  Min normal force={s3.min_normal_force:.5f} | max ||f_t||_2/f_n={s3.max_friction_ratio:.6f} <= 0.500000 | "
        f"nominal mu_crit~{s3.mu_crit_nominal:.3f} (mu=0 Q1={s3.q1_phase[0, 0]:.1f})"
    )

    print(f"\n=== Sim 4 [{_tag(s4.passed)}]: BM5b/c 4-Jaw Square Chuck ({s4.n_phase_trials} random 3-scale phases) ===")
    print(
        f"  det L0: radial={s4.radial_det:.1f} (singular) vs pythShear={s4.pyth_shear_det:.4f} (-64/9) | "
        f"phase-uniform (80k,8M,800M) all cert={s4.all_levels_certified} | "
        f"default (40k,4M,400M) cert={s4.default_freq_cert_trials}/{s4.n_phase_trials} | "
        f"max ||F||_inf={s4.max_square_residual:.2e}"
    )
    print(
        f"  Level-3 max drift: pos={s4.max_pos_drift_l3:.3e}, norm={s4.max_norm_drift_l3:.3e} "
        f"(BM5b ICR {s4.bm5b_icr_radius:.1e}, BM5c ICR {s4.bm5c_icr_radius:.1e})"
    )
    print(
        f"  BM5b min Q1={float(np.min(s4.q1_bm5b_trials)):.5f} (cert {s4.bm5b_cert_q1:.5f}, held {s4.wrenches_held_bm5b[0]}/{s4.wrenches_held_bm5b[1]}) | "
        f"BM5c min Q1={float(np.min(s4.q1_bm5c_trials)):.5f} (cert {s4.bm5c_cert_q1:.5f}, held {s4.wrenches_held_bm5c[0]}/{s4.wrenches_held_bm5c[1]}, x{s4.coulomb_gain_ratio:.2f})"
    )

    print(f"\n=== Sim 5 [{_tag(s5.passed)}]: BM3b 3D 7-Finger Frictionless Rough Cube (eta=1e-8) ===")
    print(
        f"  max|dp|={s5.max_pos_err:.2e} | max|dn|={s5.max_norm_err:.2e} <= {s5.certified_norm_bound:.2e} | "
        f"pair gap={s5.min_finger_pair_gap:.4f} | core gap={s5.min_core_clearance:.3e}"
    )
    print(
        f"  Empirical Q1={s5.empirical_q1:.5f} (cert {s5.certified_q1:.5f}) | "
        f"held={s5.wrenches_held}/{s5.wrenches_tested}"
    )

    print(f"\n=== Sim 6 [{_tag(s6.passed)}]: End-to-End Synthesis on {s6.n_objects} Random Rough Polygons ===")
    print(
        f"  4-finger FC     : {s6.n_fc_certified}/{s6.n_objects} Q-certified, "
        f"{s6.n_fc_ball_held}/{s6.n_objects} ball-drop & wrench-box held"
    )
    print(
        f"  Coulomb (mu=0.5): {s6.n_coulomb_certified}/{s6.n_objects} Q-certified, "
        f"{s6.n_coulomb_ball_held}/{s6.n_objects} ball-drop & wrench-box held"
    )

    s7 = res["sim7_meso_vgroove"]
    s8 = res["sim8_macro_caging"]
    s9 = res["sim9_topo_sdf_c2f"]
    s10 = res["sim10_unbiased_25d"]

    print(f"\n=== Sim 7 [{_tag(s7.passed)}]: Meso-Rough Cone-Shrinking (BM6a/b) & V-Groove (BM7) ===")
    print(
        f"  BM6a (3D 4f, mu>=1->0.5): valid={s7.bm6a_cert_valid} | eta={s7.bm6a_eta:.4f} "
        f"(x{s7.bm6a_gain_vs_bm4b_rough:.2e} vs BM4b-rough) | held={s7.bm6a_wrenches_held}/{s7.bm6a_wrenches_tested} | "
        f"max true ||f_t||/f_n={s7.bm6a_max_true_friction_ratio:.5f} <= 1.0"
    )
    print(
        f"  BM6a-spike drift={s7.bm6a_spike_shift:.5f}<=0.01 ({s7.bm6a_spike_ok}) | "
        f"BM6b-flat(eta=1/5000, mu=0)={s7.bm6b_flat_valid} | BM6b-coulomb(eta=1/80)={s7.bm6b_coulomb_valid}"
    )
    print(
        f"  BM7 V-groove (eta=0.15, mu=0): mu_geom={s7.vgroove_mu_geom:.5f} | "
        f"Q1={s7.bm7_empirical_q1:.5f} | held={s7.bm7_wrenches_held}/{s7.bm7_wrenches_tested} | "
        f"x{s7.vg_suppression_ratio:.0f} locked"
    )

    print(f"\n=== Sim 8 [{_tag(s8.passed)}]: Macro-Rough Sandwich Caging 2D & 3D (BM8a/b/c, mu=0) ===")
    print(
        f"  Q-certs: BM8a(0.05)={s8.bm8a_valid}, BM8b(1/6)={s8.bm8b_valid}, BM8b-sym(0.25)={s8.bm8b_sym_valid}, "
        f"BM8c-3D(0.05)={s8.bm8c_valid}, BM8c-wide(1/12)={s8.bm8c_wide_valid}, wide_rej={s8.wide_uncertified_rejected}"
    )
    print(
        f"  2D escapes (eta=1/6) : cert={s8.escapes_2d_certified}/{s8.n_trials_2d} vs wide={s8.escapes_2d_wide}/{s8.n_trials_2d} | "
        f"3D escapes (eta=0.05): cert={s8.escapes_3d_certified}/{s8.n_trials_3d} vs wide={s8.escapes_3d_wide}/{s8.n_trials_3d}"
    )

    print(f"\n=== Sim 9 [{_tag(s9.passed)}]: Gale-Hex (BM9), Rect SDF & Crevices (BM10), Coarse-to-Fine ===")
    print(
        f"  BM9 (eta=0.30 non-smooth): bdry_cert={s9.bm9_boundary_cert} | res={s9.bm9_residual:.2e} | r*={s9.bm9_radius:.5f}"
    )
    print(
        f"  Crevice bridging (D=0.40, sag={s9.crevice_sagitta_val:.4f}): max SDF diff={s9.crevice_max_sdf_diff:.2e} | "
        f"5 rect alphas max res={float(np.max(s9.rect_residuals)):.2e} | rock res={s9.rock_level_res:.2e}"
    )
    print(
        f"  Coarse-to-Fine: macro_amp={s9.c2f_macro_amp:.3f}, micro_eta={s9.c2f_micro_eta:.4f}, "
        f"mu_eff={s9.c2f_mu_eff:.2f}, valid={s9.c2f_cert_valid}, Q1>={s9.c2f_q1:.5f}"
    )

    print(f"\n=== Sim 10 [{_tag(s10.passed)}]: Unbiased 2.5D Rigidity Preselector (S_alpha) ===")
    print(
        f"  Zero-bias MC (true={s10.p_tilde_true:.3f}): Gauss={s10.gauss_emp:.3f} (th {s10.gauss_theory:.3f}) | "
        f"Skew={s10.skew_emp:.3f} (th {s10.skew_theory:.3f}) | Cauchy={s10.cauchy_emp:.3f} (th {s10.cauchy_theory:.3f})"
    )
    print(
        f"  Warp inv (Hill): S_alpha err={s10.warp_hill_s_err*100:.2f}% vs Lap={s10.warp_hill_lap_err*100:.1f}% | "
        f"(Inv exp): S_alpha={s10.warp_inv_s_err*100:.2f}% vs Lap={s10.warp_inv_lap_err*100:.1f}%"
    )
    print(
        f"  Noisy 2.5D -> Q-cert: proposals={s10.proposed_count}, valid={s10.synthesized_cert_valid}, Q1>={s10.synthesized_q1:.5f}"
    )

    if args.plots:
        paths = generate_simulation_plots(args.plots, results=res)
        print(f"\nSaved {len(paths)} simulation plots to {Path(args.plots).resolve()}:")
        for p in paths:
            print(f"  - {p.name}")

    print(f"\nOVERALL SIMULATION SUITE: {'ALL 10/10 PASSED' if res['all_passed'] else 'FAILURES DETECTED'}")
    return 0 if res["all_passed"] else 1


def _cmd_scan(args: argparse.Namespace) -> int:
    from .mujoco_bridge import build_mjcf_scene, run_mujoco_grasp_test
    from .scan_io import is_depth_file, load_depth_scan, load_scan_cloud
    from .scan_planner import plan_grasp_on_scan, save_scan_plot
    from .synthesizer import export_scan_lean_certificate

    path = Path(args.file)
    treat_as_depth = (
        args.mode == "depth25d"
        or args.depth_preset != "none"
        or args.pixel_size_mm is not None
        or is_depth_file(path)
    )
    if treat_as_depth:
        scan = load_depth_scan(
            path,
            preset=args.depth_preset,
            fx=args.fx,
            fy=args.fy,
            cx=args.cx,
            cy=args.cy,
            depth_scale=args.depth_scale,
            pixel_size_mm=args.pixel_size_mm,
            z_min=args.z_min,
            z_max=args.z_max,
            invert_depth=args.invert_depth,
        )
        print(
            f"Loaded 2.5D depth scan: {path} | shape={scan.height_map.shape} | "
            f"sensor={scan.sensor} | valid={scan.cloud.metadata['valid_fraction'] * 100:.1f}%"
        )
    else:
        scan = load_scan_cloud(path, unit=args.unit)
        ext_mm = scan.extents * 1000.0
        print(
            f"Loaded 3D scan: {path} | points={scan.n_points} | faces={scan.metadata['n_faces']} | "
            f"unit={scan.metadata['detected_unit']} | normals={scan.metadata['normal_source']} | "
            f"extents=({ext_mm[0]:.1f}, {ext_mm[1]:.1f}, {ext_mm[2]:.1f}) mm"
        )

    plan = plan_grasp_on_scan(
        scan,
        mode=args.mode,
        r_tip_m=args.r_tip,
        mu_min=args.mu,
        sensor_noise_m=args.sensor_noise,
        max_den=args.max_den,
        require_spike_covered=args.require_spike_covered,
        seed=args.seed,
    )

    tag = "VALID" if plan.valid else "INVALID"
    print(f"\n=== Certified 4-Finger Scan Grasp [{tag}] (mode={plan.mode}) ===")
    print(f"  {plan.message}")
    if plan.valid:
        print(
            f"  R_tip = {plan.r_tip_m * 1000.0:.2f} mm | scale_R = {plan.scale_r_m * 1000.0:.2f} mm | "
            f"mu_min = {plan.mu_min:.3f} | mu_eff = {plan.mu_eff if plan.mu_eff is not None else 0.0:.3f} | "
            f"sensor_noise = {plan.sensor_noise_m * 1000.0:.3f} mm"
        )
        if plan.eta_cert_m is not None:
            dp_s = f"{plan.delta_p_cert_m * 1000.0:.3f} mm" if plan.delta_p_cert_m is not None else "n/a (caging)"
            q1_s = f"{plan.q1_lower:.5f}" if plan.q1_lower is not None else "n/a (caging)"
            print(
                f"  eta_cert = {plan.eta_cert_m * 1000.0:.3f} mm | delta_p_cert = {dp_s} | "
                f"Q1 >= {q1_s} | min finger-pair gap = {plan.min_tip_clearance_m * 1000.0:.2f} mm"
            )
            if plan.spike_chord_m is not None:
                print(
                    f"  Pythagorean worst-case spike chord = {plan.spike_chord_m * 1000.0:.3f} mm "
                    f"(covered by delta_p: {plan.spike_covered})"
                )
        print("\n  Finger contacts in world frame (mm) and unit inward approach normals:")
        for k in range(4):
            pm = plan.points_world[k] * 1000.0
            nm = plan.normals_world[k]
            cm = plan.tip_centers_world[k] * 1000.0
            print(
                f"    F{k + 1}: p=({pm[0]:+7.2f}, {pm[1]:+7.2f}, {pm[2]:+7.2f}) mm | "
                f"n_in=({nm[0]:+6.3f}, {nm[1]:+6.3f}, {nm[2]:+6.3f}) | "
                f"tip_c=({cm[0]:+7.2f}, {cm[1]:+7.2f}, {cm[2]:+7.2f}) mm | "
                f"eta={plan.patch_eta_m[k] * 1000.0:.3f} mm (n={plan.patch_counts[k]})"
            )

    exit_code = 0 if plan.valid else 1
    lean_ok: bool | None = None
    if args.export_lean and plan.valid:
        export_scan_lean_certificate(plan, name=args.name, out_path=args.export_lean)
        print(f"\nExported Lean 4 certificate to {args.export_lean}")
        if args.lean_check:
            proc = lean_check_file(args.export_lean)
            lean_ok = proc.returncode == 0
            print(f"Lean 4 kernel check: {'PASS' if lean_ok else 'FAIL'} (exit={proc.returncode})")
            if proc.stdout.strip():
                print(proc.stdout.strip())
            if proc.stderr.strip():
                print(proc.stderr.strip(), file=sys.stderr)
            if not lean_ok:
                exit_code = 1
    elif args.lean_check and plan.valid:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".lean", delete=False) as tf:
            tmp_lean = Path(tf.name)
        try:
            export_scan_lean_certificate(plan, name=args.name, out_path=tmp_lean)
            proc = lean_check_file(tmp_lean)
            lean_ok = proc.returncode == 0
            print(f"\nLean 4 kernel check: {'PASS' if lean_ok else 'FAIL'} (exit={proc.returncode})")
            if proc.stdout.strip():
                print(proc.stdout.strip())
            if proc.stderr.strip():
                print(proc.stderr.strip(), file=sys.stderr)
            if not lean_ok:
                exit_code = 1
        finally:
            tmp_lean.unlink(missing_ok=True)

    mj_res = None
    if args.mujoco and plan.valid:
        mj_res = run_mujoco_grasp_test(
            scan,
            plan,
            collision=args.collision,
            mu=None if plan.mode == "cage3d" else args.mu,
            mass_kg=args.mass,
            squeeze_force_n=args.squeeze_force,
            disturbance_force_n=args.wrench_force,
            gravity_mps2=args.gravity,
            export_xml=args.export_mjcf,
        )
        mtag = "PASS" if mj_res.passed else "FAIL"
        print(f"\n=== MuJoCo {mj_res.mujoco_version} Dynamic Verification [{mtag}] ===")
        print(
            f"  collision={mj_res.collision} | mu={mj_res.mu_sim:.2f} | squeeze={mj_res.squeeze_force_n:.1f} N | "
            f"dist=+-{mj_res.disturbance_force_n:.2f} N / +-{mj_res.disturbance_torque_nm * 1e3:.1f} mN*m | "
            f"g={mj_res.gravity_mps2:.2f} m/s^2"
        )
        print(
            f"  settled contacts={mj_res.settled_active_fingers}/4 | settled drift={mj_res.settled_disp_mm:.2f} mm | "
            f"held={mj_res.wrenches_held}/{mj_res.wrenches_tested} | "
            f"max disp={mj_res.max_disp_mm:.2f}/{mj_res.disp_limit_mm:.1f} mm | "
            f"max rot={mj_res.max_rot_deg:.2f} deg | max ||f_t||/f_n={mj_res.max_friction_ratio:.4f}"
        )
        if mj_res.notes:
            print(f"  Note: {mj_res.notes}")
        if mj_res.xml_path:
            print(f"  Exported MJCF scene: {mj_res.xml_path}")
        if not mj_res.passed:
            exit_code = 1
    elif args.export_mjcf and plan.valid:
        xml_p = build_mjcf_scene(
            scan,
            plan,
            args.export_mjcf,
            collision=args.collision,
            mu=None if plan.mode == "cage3d" else args.mu,
            mass_kg=args.mass,
            squeeze_force_n=args.squeeze_force,
            gravity_mps2=args.gravity,
        )
        print(f"\nExported MJCF scene to {xml_p.resolve()}")

    if args.plot:
        out_img = save_scan_plot(scan, plan, args.plot, mj_result=mj_res)
        print(f"Saved plot to {out_img.resolve()}")

    if args.json_out:
        payload = plan.to_json_dict()
        if lean_ok is not None:
            payload["lean_kernel_passed"] = lean_ok
        if mj_res is not None:
            payload["mujoco"] = mj_res.to_json_dict()
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON report to {jp.resolve()}")

    return exit_code


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rough_grasp", description="Certified Rough Grasping CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pb = sub.add_parser("benchmarks", help="Run all verified benchmarks and Monte Carlo tests")
    pb.add_argument("--mc", type=int, default=600, help="Monte Carlo samples per benchmark")
    pb.add_argument("--seed", type=int, default=2026, help="Random seed")
    pb.add_argument("--plots", type=str, default=None, help="Directory to save matplotlib PNG plots")
    pb.set_defaults(func=_cmd_benchmarks)

    psim = sub.add_parser("simulate", help="Run all 10 end-to-end physical & failure-boundary simulations")
    psim.add_argument("--seed", type=int, default=2026, help="Random seed")
    psim.add_argument("--chuck-trials", type=int, default=25, help="Random phase trials for 4-jaw cascade")
    psim.add_argument("--polygons", type=int, default=20, help="Number of random rough polygons to synthesize")
    psim.add_argument("--plots", type=str, default=None, help="Directory to save simulation PNG plots")
    psim.set_defaults(func=_cmd_simulate)

    pscan = sub.add_parser(
        "scan",
        help="Synthesize & certify a 4-finger grasp on a 3D mesh/cloud (.ply/.obj/.stl/.xyz/.npy) or depth PNG",
    )
    pscan.add_argument("file", type=str, help="Path to 3D scan or 2.5D depth/height image")
    pscan.add_argument("--mode", choices=["auto", "meso3d", "cage3d", "depth25d"], default="auto")
    pscan.add_argument("--unit", choices=["auto", "m", "mm"], default="auto", help="Input length units for 3D scans")
    pscan.add_argument("--r-tip", type=float, default=None, help="Spherical fingertip pad radius in meters")
    pscan.add_argument("--mu", type=float, default=0.8, help="Guaranteed minimum Coulomb friction coefficient")
    pscan.add_argument("--sensor-noise", type=float, default=0.0, help="Additive conservative slab safety margin (meters)")
    pscan.add_argument("--max-den", type=int, default=8, help="Max denominator for exact rational coordinates/normals")
    pscan.add_argument("--seed", type=int, default=2026, help="Random seed for candidate sampling")
    pscan.add_argument("--depth-preset", choices=["none", "realsense-d435", "gelsight-mini"], default="none")
    pscan.add_argument("--fx", type=float, default=None, help="Pinhole focal length fx (pixels)")
    pscan.add_argument("--fy", type=float, default=None, help="Pinhole focal length fy (pixels)")
    pscan.add_argument("--cx", type=float, default=None, help="Pinhole principal point cx (pixels)")
    pscan.add_argument("--cy", type=float, default=None, help="Pinhole principal point cy (pixels)")
    pscan.add_argument("--depth-scale", type=float, default=None, help="Meters per raw depth/height count")
    pscan.add_argument("--pixel-size-mm", type=float, default=None, help="Orthographic lateral pixel pitch (mm/px)")
    pscan.add_argument("--z-min", type=float, default=None, help="Minimum valid depth value (meters)")
    pscan.add_argument("--z-max", type=float, default=None, help="Maximum valid depth value (meters)")
    pscan.add_argument(
        "--invert-depth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override depth inversion (smaller values = higher protrusion); defaults by preset/projection",
    )
    pscan.add_argument(
        "--require-spike-covered",
        action="store_true",
        help="Reject meso3d/depth25d certificates whose certified delta_p is smaller than sqrt(4*eta*R_tip)",
    )
    pscan.add_argument("--name", type=str, default="scanned_grasp", help="Lean theorem identifier prefix")
    pscan.add_argument("--export-lean", type=str, default=None, help="Write standalone Lean 4 certificate .lean file")
    pscan.add_argument("--lean-check", action="store_true", help="Verify exported certificate via `lake env lean`")
    pscan.add_argument("--export-mjcf", type=str, default=None, help="Write standalone MuJoCo MJCF .xml scene")
    pscan.add_argument("--mujoco", action="store_true", help="Run 12-direction 6-DOF wrench test in MuJoCo")
    pscan.add_argument("--collision", choices=["spheres", "mesh", "hfield"], default="spheres")
    pscan.add_argument("--mass", type=float, default=0.25, help="Simulated object mass in kg")
    pscan.add_argument("--squeeze-force", type=float, default=20.0, help="Per-finger actuator force cap (N)")
    pscan.add_argument("--wrench-force", type=float, default=None, help="External test disturbance force (N)")
    pscan.add_argument("--gravity", type=float, default=0.0, help="Gravity magnitude along -z (m/s^2)")
    pscan.add_argument("--plot", type=str, default=None, help="Save matplotlib summary PNG")
    pscan.add_argument("--json-out", type=str, default=None, help="Save JSON coordinates, certificate, and telemetry")
    pscan.set_defaults(func=_cmd_scan)

    pv = sub.add_parser("verify", help="Verify an exact rational JSON grasp certificate")
    pv.add_argument("file", type=str, help="Path to JSON certificate")
    pv.set_defaults(func=_cmd_verify)

    ps = sub.add_parser("synthesize", help="Synthesize exact rational grasp and export Lean 4 proof")
    ps.add_argument("file", type=str, help="JSON file with 'points' and 'normals' arrays")
    ps.add_argument("--mode", choices=["form", "coulomb"], default="form")
    ps.add_argument("--mu", type=str, default="1/2", help="Minimum friction for Coulomb mode")
    ps.add_argument("--max-den", type=int, default=50, help="Max denominator for rationalization")
    ps.add_argument("--name", type=str, default="custom_grasp", help="Lean identifier prefix")
    ps.add_argument("--export-lean", type=str, default=None, help="Output .lean certificate path")
    ps.add_argument("--lean-check", action="store_true", help="Invoke `lake env lean` on output")
    ps.set_defaults(func=_cmd_synthesize)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))
