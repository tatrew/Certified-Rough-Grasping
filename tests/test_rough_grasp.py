"""Comprehensive unit and end-to-end tests for ``rough_grasp`` and Lean 4 bridge."""

from __future__ import annotations

import json
import math
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from rough_grasp import (
    aug_wrench_mat_q,
    boss1_dphi,
    boss1_phi,
    boss1_phi_inv,
    chuck_det_trig,
    chuck_matrix,
    chuck_op,
    exact_det_q,
    exact_inv_q,
    export_lean_certificate,
    knurl_normal,
    knurl_point,
    knurl_radius,
    knurl_radius_deriv,
    lean_check_file,
    max_icr_epsilon_q,
    outer_bound_of_halfspace,
    pyth_shear_dphi,
    pyth_shear_phi,
    pyth_shear_phi_inv,
    rational_sqrt_upper,
    rationalize_unit_normal_2d,
    row_sum_inf_norm_q,
    simulate_ball_contact_2d,
    simulate_ball_contact_3d,
    solve_equilibrium_contraction,
    solve_kinematic_picket_contraction,
    solve_knurled_circle_grasp,
    solve_multiscale_weierstrass_chuck,
    super_weierstrass,
    super_weierstrass_tail_bound,
    synthesize_coulomb_2d,
    synthesize_form_closure_2d,
    synthesize_form_closure_3d,
    tip_normal_bound,
    tip_normal_bound_q_witness,
    verify_coulomb_icr_2d,
    verify_form_closure_icr,
    verify_joint_kinematic_form_closure,
    verify_kinematic_picket,
    wh_inv,
    wh_wrench,
    wrench_2d_q,
    wrench_3d_q,
)
from rough_grasp.benchmarks import (
    BM1_B0,
    BM1_N0,
    BM1_P0,
    BM3_B0,
    BM3_N0,
    BM3_P0,
    BM4A_B0,
    BM4A_IDX,
    BM4A_N0,
    BM4A_P0,
    BM4A_S,
    BM5A_BL,
    BM5A_U,
    BM5B_BL,
    BM5B_BW,
    BM5B_N0,
    BM5B_U,
    UNIT_SQUARE_Q,
    generate_plots,
    run_all_benchmarks,
)
from rough_grasp.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent
GRASP_LEAN_DIR = REPO_ROOT / "grasp_lean"


def _has_lake() -> bool:
    return shutil.which("lake") is not None or (Path.home() / ".elan" / "bin" / "lake").exists()


def test_all_exact_rational_benchmarks_pass():
    summary = run_all_benchmarks(n_mc=250, seed=123)
    assert len(summary["certificates"]) == 15
    for name, res in summary["certificates"].items():
        assert res.valid, f"Benchmark {name} failed: {res.failed_checks()}"
    assert summary["certificates"]["bm1_icr"].q1_lower == Fraction(1, 20)
    assert summary["certificates"]["bm3a_icr"].q1_lower == Fraction(1, 96)
    assert summary["certificates"]["bm4a_coulomb"].q1_lower == Fraction(3, 104)
    assert summary["certificates"]["bm4b_coulomb"].q1_lower == Fraction(5, 936)
    assert summary["certificates"]["bm4b_rough_coulomb"].q1_lower == Fraction(5, 936)
    assert summary["certificates"]["bm5a_closure"].q1_lower == Fraction(1, 1252)
    assert summary["certificates"]["bm5a_joint"].q1_lower == Fraction(1, 1252)
    assert summary["certificates"]["bm5b_closure"].q1_lower == Fraction(9, 1076)
    assert summary["certificates"]["bm5b_joint"].q1_lower == Fraction(9, 1076)
    assert summary["certificates"]["bm5c_joint_coulomb"].q1_lower == Fraction(7, 180)
    assert summary["bm2_equilibrium"].certified
    for m in summary["monte_carlo"]:
        assert m.violations == 0, f"Monte Carlo violation in {m.name}"


def test_negative_boundary_cases_rejected():
    w0 = [wrench_2d_q(BM1_P0[j], BM1_N0[j]) for j in range(4)]
    eps_max = max_icr_epsilon_q(3, Fraction(5, 4), Fraction(1, 4))
    assert verify_form_closure_icr(w0, BM1_B0, Fraction(5, 4), Fraction(1, 4), eps_max).valid
    bad = verify_form_closure_icr(
        w0, BM1_B0, Fraction(5, 4), Fraction(1, 4), eps_max + Fraction(1, 10**9)
    )
    assert not bad.valid
    assert "bary_stability" in bad.failed_checks()

    # Corrupt inverse matrix entry
    B_bad = [row[:] for row in BM1_B0]
    B_bad[0][0] += Fraction(1, 1000)
    res_bad = verify_form_closure_icr(w0, B_bad, Fraction(5, 4), Fraction(1, 4), Fraction(1, 100))
    assert not res_bad.valid
    assert "aug_inv_exact" in res_bad.failed_checks()

    # Corrupt kinematic square Q
    Q_bad = list(UNIT_SQUARE_Q)
    Q_bad[0] = (Fraction(101, 100), Fraction(0))
    k_bad = verify_kinematic_picket(Q_bad, BM5B_U, BM5B_BL, Fraction(147, 64), Fraction(1, 1000), Fraction(1, 100000), Fraction(1, 100))
    assert not k_bad.valid
    assert "Q_is_square" in k_bad.failed_checks()

    # Reject non-unit nominal normal in verify_coulomb_icr_2d (prevents vacuous certificates)
    n_bad = list(BM4A_N0)
    n_bad[0] = (Fraction(-101, 100), Fraction(0))
    c_bad = verify_coulomb_icr_2d(
        BM4A_P0, n_bad, BM4A_IDX, BM4A_S, BM4A_B0,
        Fraction(3, 2), Fraction(13, 8), Fraction(3, 16), Fraction(1, 2),
        Fraction(1, 1000), Fraction(1, 1000),
    )
    assert not c_bad.valid
    assert "n0_unit" in c_bad.failed_checks()

    # Reject joint kinematic certificate when drift coupling delta_p is too tight
    j_bad = verify_joint_kinematic_form_closure(
        UNIT_SQUARE_Q, BM5B_U, BM5B_N0, BM5B_BL, BM5B_BW,
        Fraction(1), Fraction(4, 3), Fraction(147, 64), Fraction(1, 1000),
        Fraction(1, 100000), Fraction(1, 100), Fraction(269, 144), Fraction(1, 16),
        Fraction(1, 10000), Fraction(1, 2000),
    )
    assert not j_bad.valid
    assert "drift_coupling" in j_bad.failed_checks()


def test_symmetry_obstructions_circle_sphere_and_chuck():
    # 2D circle: arbitrary 4 rational points on unit circle centered at (0, 0)
    pts2 = [(1, 0), (Fraction(3, 5), Fraction(4, 5)), (Fraction(-5, 13), Fraction(12, 13)), (0, -1)]
    w2 = [wrench_2d_q(p, (-p[0], -p[1])) for p in pts2]
    assert exact_det_q(aug_wrench_mat_q(w2)) == 0

    # 3D sphere: 7 rational points with radial normals passing through c = (1, -2, 3)
    c = (Fraction(1), Fraction(-2), Fraction(3))
    pts3 = [
        (2, -2, 3), (0, -2, 3), (1, -1, 3), (1, -3, 3),
        (1, -2, 4), (1, -2, 2), (Fraction(8, 5), Fraction(-6, 5), Fraction(3)),
    ]
    w3 = [wrench_3d_q(p, [c[k] - p[k] for k in range(3)]) for p in pts3]
    assert exact_det_q(aug_wrench_mat_q(w3)) == 0

    # Kinematic square chuck: radial, tangential, AND unified 1-parameter similarity field a*Q + b*rot90(Q)
    phi = 0.73
    R = 2.4
    Q = np.array([[R * math.cos(phi + k * math.pi / 2), R * math.sin(phi + k * math.pi / 2)] for k in range(4)])
    assert np.max(np.abs(chuck_op(Q))) < 1e-13
    assert abs(np.linalg.det(chuck_matrix(Q))) < 1e-11
    Q_rot = np.column_stack([-Q[:, 1], Q[:, 0]])
    assert abs(np.linalg.det(chuck_matrix(Q_rot))) < 1e-11
    weights = np.array([1.3, -0.7, 2.1, 0.5])[:, None]
    Q_sim = weights * (1.7 * Q - 0.9 * Q_rot)
    assert abs(np.linalg.det(chuck_matrix(Q_sim))) < 1e-10


def test_trigonometric_det_identity_and_quartic_shears():
    rng = np.random.default_rng(99)
    for _ in range(20):
        r = rng.uniform(0.3, 3.0, size=4)
        a = rng.uniform(-math.pi, math.pi, size=4)
        u = np.column_stack([r * np.cos(a), r * np.sin(a)])
        assert math.isclose(float(np.linalg.det(chuck_matrix(u))), chuck_det_trig(r, a), rel_tol=1e-11, abs_tol=1e-11)

    # Exact polynomial invertibility & area preservation det(dPhi) == 1
    pts = rng.uniform(-1.5, 1.5, size=(15, 2))
    assert np.allclose(boss1_phi_inv(boss1_phi(pts)), pts, atol=1e-10)
    assert np.allclose(boss1_phi(boss1_phi_inv(pts)), pts, atol=1e-10)
    assert np.allclose(pyth_shear_phi_inv(pyth_shear_phi(pts)), pts, atol=1e-12)
    for pt in pts:
        assert math.isclose(float(np.linalg.det(boss1_dphi(pt))), 1.0, abs_tol=1e-10)
        assert math.isclose(float(np.linalg.det(pyth_shear_dphi(pt))), 1.0, abs_tol=1e-12)

    # Exact unit & orthogonal normals for Benchmark 5b
    for k in range(4):
        nx, ny = BM5B_N0[k]
        ux, uy = BM5B_U[k]
        assert nx * nx + ny * ny == 1
        assert ux * nx + uy * ny == 0


def test_finite_tip_filter_2d_and_3d():
    # Exact rational sqrt upper bound witness
    for q in [Fraction(0), Fraction(1, 4), Fraction(2), Fraction(7, 13), Fraction(1, 10**8)]:
        s = rational_sqrt_upper(q, denom_scale=10**5)
        assert s >= 0 and s * s >= q
        assert float(s) - math.sqrt(float(q)) <= 1e-5 + 1e-12

    s_hi, dn_hi = tip_normal_bound_q_witness(
        Fraction(1, 2), Fraction(1), Fraction(1, 350000), Fraction(1, 2000000), Fraction(1, 1000)
    )
    assert float(dn_hi) >= tip_normal_bound(0.5, 1.0, 1 / 350000, 1 / 2000000, 1 / 1000)
    assert dn_hi <= Fraction(73, 10000)

    assert super_weierstrass_tail_bound(12) <= Fraction(1, 350000)
    assert outer_bound_of_halfspace(1.0, 0.001, 0.01) == pytest.approx(1.00105)

    sim2 = simulate_ball_contact_2d(
        p0=np.array([1.0, 0.0]), n0=np.array([-1.0, 0.0]), R0=1.0, R_tip=0.5,
        roughness_fn=lambda phi: super_weierstrass(phi, start_k=6, n_terms=5),
        eta=float(super_weierstrass_tail_bound(6)),
        lateral_offset=1e-3,
    )
    assert sim2.shell_ok
    assert sim2.normal_error <= sim2.certified_normal_bound

    sim3 = simulate_ball_contact_3d(
        p0=np.array([0.0, 0.0, 1.0]), n0=np.array([0.0, 0.0, -1.0]), R0=1.0, R_tip=0.5,
        roughness_fn=lambda u, v: 2e-4 * np.cos(400 * u) * np.sin(500 * v),
        eta=2e-4,
        lateral_offset=(2e-4, -1e-4),
    )
    assert sim3.shell_ok
    assert sim3.normal_error <= sim3.certified_normal_bound


def test_knurled_circle_and_walsh_hadamard():
    W = np.vstack([wh_wrench(12 / 13, 5 / 13).T, np.ones(4)])
    B = wh_inv(12 / 13, 5 / 13)
    assert np.allclose(W @ B, np.eye(4), atol=1e-12)
    assert math.isclose(float(np.max(np.sum(np.abs(B), axis=1))), 64.0 / 35.0, rel_tol=1e-12)

    for th in [0.1, 1.23, 2.7, 5.1]:
        r = knurl_radius(0.005, 400.0, th)
        rp = knurl_radius_deriv(0.005, 400.0, th)
        tang = np.array([rp * math.cos(th) - r * math.sin(th), rp * math.sin(th) + r * math.cos(th)])
        n = knurl_normal(0.005, 400.0, th)
        assert abs(float(np.dot(tang, n))) < 1e-12
        assert math.isclose(float(np.linalg.norm(n)), 1.0, abs_tol=1e-12)

    # Aligned (omega = 400) and non-aligned (omega = 1603)
    s_aligned = solve_knurled_circle_grasp(1 / 200, 400.0)
    assert s_aligned.theorem_4_1_applies
    assert s_aligned.max_wrench_dev <= 1 / 250
    assert np.all(s_aligned.empirical_barycentric > 0.125)

    s_gen = solve_knurled_circle_grasp(1 / 500, 1603.0)
    assert s_gen.theorem_4_1_applies
    assert s_gen.max_wrench_dev <= 1 / 250


def test_multiscale_weierstrass_4jaw_cascade():
    cascade = solve_multiscale_weierstrass_chuck(
        pyth_shear_phi,
        pyth_shear_dphi,
        amplitudes=[1e-3, 5e-5, 2.5e-6],
        frequencies=[40000, 4000000, 400000000],
        flank_signs=(1, -1, -1, 1),
    )
    assert len(cascade) == 3
    for lvl in cascade:
        assert lvl.contraction.certified, f"Level {lvl.level} failed Banach contraction criterion"
        assert lvl.contraction.contraction_const <= 0.5
        assert lvl.contraction.converged
        assert lvl.residual_inf < 1e-11
        assert lvl.side_length > 1.0
        assert np.all(lvl.barycentric > 0.0)
    # Level 3 lies strictly inside the Lean-certified BM5b ICR ball (delta_p = delta_n = 1/2000)
    Q0 = np.array([[float(x) for x in p] for p in UNIT_SQUARE_Q])
    n5b = np.array([[float(x) for x in n] for n in BM5B_N0])
    assert float(np.max(np.linalg.norm(cascade[-1].points - Q0, axis=1))) <= 1 / 2000
    assert float(np.max(np.linalg.norm(cascade[-1].normals - n5b, axis=1))) <= 1 / 2000


def test_stereographic_normals_and_nonvacuous_synthesis():
    for ang in [0.0, 0.3, math.pi / 4, math.pi / 2, 2.4, math.pi, 4.5, -1.1]:
        nq = rationalize_unit_normal_2d([math.cos(ang), math.sin(ang)], max_den=40)
        assert nq[0] * nq[0] + nq[1] * nq[1] == 1
    # Exact Pythagorean triples preserved even with tiny max_den
    assert rationalize_unit_normal_2d([0.6, -0.8], max_den=5) == [Fraction(3, 5), Fraction(-4, 5)]
    assert rationalize_unit_normal_2d([-1.0, 0.0], max_den=5) == [Fraction(-1, 1), Fraction(0, 1)]

    # Irrational circle contacts: coarse max_den rejected when original lies outside ICR
    angs = np.array([0.3, 2.4, 4.5])
    pts_irr = np.column_stack([np.cos(angs), np.sin(angs)])
    nms_irr = -pts_irr
    with pytest.raises(RuntimeError, match="Rationalization drift"):
        synthesize_coulomb_2d(pts_irr, nms_irr, mu_min=Fraction(1, 2), max_den=10)
    # Sufficient max_den yields exact unit rational normals AND covers the original contacts
    cc_ok = synthesize_coulomb_2d(pts_irr, nms_irr, mu_min=Fraction(1, 2), max_den=200)
    assert cc_ok.result.valid
    assert all(nm[0] * nm[0] + nm[1] * nm[1] == 1 for nm in cc_ok.n0_q)

    # Irrational 2D form closure: coarse max_den rejected if original wrench falls outside eps
    pts2_irr = np.array([[1.0, 0.37], [0.41, 1.0], [-1.0, -0.39], [-0.43, -1.0]])
    nms2_irr = np.array([[-1.0, 0.13], [-0.11, -1.0], [1.0, -0.17], [0.19, 1.0]])
    nms2_irr /= np.linalg.norm(nms2_irr, axis=1, keepdims=True)
    with pytest.raises(RuntimeError, match="Rationalization error"):
        synthesize_form_closure_2d(pts2_irr, nms2_irr, max_den=10)
    fc_ok = synthesize_form_closure_2d(pts2_irr, nms2_irr, max_den=200)
    assert fc_ok.result.valid
    assert all(nm[0] * nm[0] + nm[1] * nm[1] == 1 for nm in fc_ok.n0_q)


def test_synthesizer_and_cli_and_plots(tmp_path: Path):
    # 2D asymmetric polygon candidates
    pts2 = np.array([[1.0, 0.4], [0.4, 1.0], [-1.0, -0.4], [-0.4, -1.0], [1.0, -0.6], [-1.0, 0.6]])
    nms2 = np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]])
    c2 = synthesize_form_closure_2d(pts2, nms2, max_den=20)
    assert c2.result.valid and c2.q1_q > 0

    # 2D Coulomb synthesis (3 fingers)
    p3f = np.array([[1.0, 0.0], [-1.0, 1.0], [-1.0, -1.0]])
    n3f = np.array([[-1.0, 0.0], [0.6, -0.8], [0.6, 0.8]])
    cc = synthesize_coulomb_2d(p3f, n3f, mu_min=Fraction(1, 2), max_den=20)
    assert cc.result.valid and cc.q1_q > 0

    # 3D 7-finger synthesis
    pts3 = np.array([[float(x) for x in p] for p in BM3_P0])
    nms3 = np.array([[float(x) for x in n] for n in BM3_N0])
    c3 = synthesize_form_closure_3d(pts3, nms3, max_den=10)
    assert c3.result.valid and c3.q1_q > 0

    # Verify CLI subcommand on JSON certificate
    cert_json = tmp_path / "bm1.json"
    cert_json.write_text(json.dumps({
        "kind": "pos_normal_icr_2d",
        "p0": [[str(x) for x in p] for p in BM1_P0],
        "n0": [[str(x) for x in n] for n in BM1_N0],
        "B0": [[str(x) for x in row] for row in BM1_B0],
        "R": "6/5",
        "C0": "5/4",
        "lam_min": "1/4",
        "delta_p": "1/1000",
        "delta_n": "73/10000",
    }), encoding="utf-8")
    assert cli_main(["verify", str(cert_json)]) == 0

    # Plots smoke test
    plots = generate_plots(tmp_path / "figs", summary=run_all_benchmarks(n_mc=40))
    assert len(plots) == 4
    assert all(p.exists() and p.stat().st_size > 10_000 for p in plots)


@pytest.mark.skipif(not _has_lake(), reason="Lean 4 lake toolchain not installed")
def test_end_to_end_python_to_lean_kernel_check(tmp_path: Path):
    """Synthesize a novel 2D grasp + 2D Coulomb grasp in Python and check inside Lean 4 kernel."""
    pts2 = np.array([[1.0, 0.5], [0.5, 1.0], [-1.0, -0.5], [-0.5, -1.0]])
    nms2 = np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    cert = synthesize_form_closure_2d(pts2, nms2, max_den=10)
    lean_f = tmp_path / "AutoCert2D.lean"
    export_lean_certificate(cert, name="auto2d", out_path=lean_f)
    proc = lean_check_file(lean_f, grasp_lean_dir=GRASP_LEAN_DIR)
    assert proc.returncode == 0, f"Lean rejected certificate:\n{proc.stdout}\n{proc.stderr}"
    assert "sorryAx" not in proc.stdout

    # Also test Coulomb 2D certificate export -> Lean kernel
    p3f = np.array([[1.0, 0.0], [-1.0, 1.0], [-1.0, -1.0]])
    n3f = np.array([[-1.0, 0.0], [0.6, -0.8], [0.6, 0.8]])
    cc = synthesize_coulomb_2d(p3f, n3f, mu_min=Fraction(1, 2), max_den=10)
    lean_c = tmp_path / "AutoCoulomb2D.lean"
    export_lean_certificate(cc, name="autocoulomb2d", out_path=lean_c)
    proc_c = lean_check_file(lean_c, grasp_lean_dir=GRASP_LEAN_DIR)
    assert proc_c.returncode == 0, f"Lean rejected Coulomb cert:\n{proc_c.stdout}\n{proc_c.stderr}"
    assert "sorryAx" not in proc_c.stdout


def test_physical_simulations_suite(tmp_path: Path):
    """Run all 10 end-to-end physical & failure-boundary simulations and check CLI + plots."""
    from rough_grasp import generate_simulation_plots, run_all_simulations

    res = run_all_simulations(seed=2026, n_chuck_trials=6, n_polygons=6)
    assert res["all_passed"]
    assert res["sim1_bm1_fractal_square"].spike_break_eta < 0.05
    assert res["sim2_bm2_knurled_shaft"].spin_suppression_ratio > 1000.0
    assert res["sim3_bm4b_3d_coulomb"].max_friction_ratio <= 0.5 + 1e-12
    assert res["sim3_bm4b_3d_coulomb"].q1_phase[0, 0] == 0.0
    assert res["sim4_bm5_4jaw_chuck"].all_levels_certified
    assert res["sim5_bm3b_3d_cube"].wrenches_held == res["sim5_bm3b_3d_cube"].wrenches_tested
    assert res["sim6_random_polygons"].n_fc_ball_held == 6
    assert res["sim6_random_polygons"].n_coulomb_ball_held == 6
    assert res["sim7_meso_vgroove"].passed
    assert res["sim8_macro_caging"].passed
    assert res["sim9_topo_sdf_c2f"].passed
    assert res["sim10_unbiased_25d"].passed

    plots = generate_simulation_plots(tmp_path / "sim_figs", results=res)
    assert len(plots) == 5
    assert all(p.exists() and p.stat().st_size > 15_000 for p in plots)
    assert cli_main(["simulate", "--chuck-trials", "3", "--polygons", "3"]) == 0


def test_meso_rough_verifiers_and_negative_cases(tmp_path: Path):
    """Exact Q verifiers for BM6a, BM6b-flat, BM6b-coulomb, componentwise ICR & rejections."""
    from rough_grasp import (
        effective_mu_q,
        flat_tip_lateral_shift,
        flat_tip_normal_bound,
        verify_componentwise_icr,
        verify_flat_rough_icr_2d,
        verify_meso_rough_coulomb_2d,
        verify_meso_rough_coulomb_3d,
    )
    from rough_grasp.benchmarks import BM4B_B0, BM4B_IDX, BM4B_N0, BM4B_P0, BM4B_T

    # Flat-tip filter bounds
    assert math.isclose(flat_tip_normal_bound(0.5, 1 / 5000), 1 / 25, rel_tol=1e-12)
    assert flat_tip_lateral_shift(0.5, 1 / 25000, delta_c=1 / 1000) <= 0.01

    # Rational effective friction witness satisfies exact polynomial cone-shrinking inequality
    c_a, s_a, mu_eff = effective_mu_q(Fraction(1), Fraction(1, 2), Fraction(1, 80))
    assert c_a == Fraction(19, 20)
    assert Fraction(1) - c_a * c_a <= s_a * s_a
    assert mu_eff >= Fraction(1, 2)
    assert mu_eff * (c_a + s_a) <= c_a - s_a

    # BM6b-flat (2D 4-finger frictionless, mu=0, eta=1/5000)
    bm6b_flat = verify_flat_rough_icr_2d(
        BM1_P0, BM1_N0, BM1_B0,
        Fraction(6, 5), Fraction(5, 4), Fraction(1, 4), Fraction(3, 50), Fraction(17, 100),
        Fraction(1, 2), Fraction(1, 5000), Fraction(1, 100), Fraction(1, 25),
    )
    assert bm6b_flat.valid and bm6b_flat.q1_lower >= Fraction(1, 20)
    # Negative: bump eta beyond flat_sqrt_witness
    bad_flat = verify_flat_rough_icr_2d(
        BM1_P0, BM1_N0, BM1_B0,
        Fraction(6, 5), Fraction(5, 4), Fraction(1, 4), Fraction(3, 50), Fraction(17, 100),
        Fraction(1, 2), Fraction(1, 4999), Fraction(1, 100), Fraction(1, 25),
    )
    assert not bad_flat.valid and "flat_sqrt_witness" in bad_flat.failed_checks()

    # BM6b-coulomb (2D 4-finger Coulomb, mu>=1 -> mu_eff=1/2, eta=1/80)
    bm6b_c = verify_meso_rough_coulomb_2d(
        BM1_P0, BM1_N0, [0, 1, 2, 3], [0, 0, 0, 0], BM1_B0,
        Fraction(5, 4), Fraction(3, 10), Fraction(3, 40), Fraction(1, 8),
        Fraction(1), Fraction(1, 2), Fraction(1, 2), Fraction(1, 80),
        Fraction(19, 60), Fraction(1, 10),
    )
    assert bm6b_c.valid and bm6b_c.q1_lower >= Fraction(1, 20)

    # BM6a (3D 4-finger meso-rough Coulomb, eta=1/80 = 0.0125, Q1 >= 1/200)
    bm6a = verify_meso_rough_coulomb_3d(
        BM4B_P0, BM4B_N0, BM4B_IDX, BM4B_T, BM4B_B0,
        Fraction(13, 4), Fraction(1, 4), Fraction(3, 100), Fraction(1, 40),
        Fraction(1), Fraction(1, 2), Fraction(1, 2), Fraction(1, 80),
        Fraction(19, 60), Fraction(1, 100),
    )
    assert bm6a.valid and bm6a.q1_lower >= Fraction(1, 200)
    # Negative: mu_min too low for s_alpha=19/60 -> mu_eff=1/2
    bad_cone = verify_meso_rough_coulomb_3d(
        BM4B_P0, BM4B_N0, BM4B_IDX, BM4B_T, BM4B_B0,
        Fraction(13, 4), Fraction(1, 4), Fraction(3, 100), Fraction(1, 40),
        Fraction(3, 4), Fraction(1, 2), Fraction(1, 2), Fraction(1, 80),
        Fraction(19, 60), Fraction(1, 100),
    )
    assert not bad_cone.valid and "cone_shrink" in bad_cone.failed_checks()

    # Componentwise ICR negative test (theta >= 1 rejected)
    w0 = [wrench_2d_q(BM1_P0[j], BM1_N0[j]) for j in range(4)]
    bad_cw = verify_componentwise_icr(
        w0, BM1_B0, [[Fraction(1, 2)] * 4 for _ in range(3)],
        Fraction(5, 4), Fraction(1), Fraction(1, 10), Fraction(1, 20),
    )
    assert not bad_cw.valid and "theta_range" in bad_cw.failed_checks()

    # CLI verify on flat_rough_icr_2d and caging_2d/3d
    f_json = tmp_path / "bm6b_flat.json"
    f_json.write_text(json.dumps({
        "kind": "flat_rough_icr_2d",
        "p0": [[str(x) for x in p] for p in BM1_P0],
        "n0": [[str(x) for x in n] for n in BM1_N0],
        "B0": [[str(x) for x in row] for row in BM1_B0],
        "R": "6/5", "C0": "5/4", "theta": "1/4", "delta_b": "3/50", "lam_eff": "17/100",
        "R_tip": "1/2", "eta": "1/5000", "delta_p": "1/100", "delta_n_hi": "1/25",
    }), encoding="utf-8")
    assert cli_main(["verify", str(f_json)]) == 0


def test_macro_caging_verifiers_2d_and_3d(tmp_path: Path):
    """Exact Q sandwich caging certificates for BM8a, BM8b, BM8b-sym, BM8c, BM8c-wide + rejections."""
    from rough_grasp import verify_caging_2d, verify_caging_3d

    assert verify_caging_2d(Fraction(31, 20), Fraction(1, 2), Fraction(1, 2), Fraction(19, 20)).valid
    assert verify_caging_2d(Fraction(5, 3), Fraction(1, 5), Fraction(1, 2), Fraction(5, 6)).valid
    assert verify_caging_2d(Fraction(7, 4), Fraction(0), Fraction(1, 2), Fraction(3, 4)).valid
    bad2 = verify_caging_2d(Fraction(24, 10), Fraction(1, 5), Fraction(1, 2), Fraction(5, 6))
    assert not bad2.valid and "long_edge_blocked" in bad2.failed_checks()

    assert verify_caging_3d(Fraction(41, 20) ** 2, Fraction(1), Fraction(19, 20)).valid
    assert verify_caging_3d(Fraction(37, 12) ** 2, Fraction(2), Fraction(11, 12)).valid
    bad3 = verify_caging_3d(Fraction(53, 20) ** 2, Fraction(1), Fraction(19, 20))
    assert not bad3.valid and "tetra_face_blocked" in bad3.failed_checks()

    c2_json = tmp_path / "cage2.json"
    c2_json.write_text(json.dumps({
        "kind": "caging_2d", "d": "5/3", "s": "1/5", "R_tip": "1/2", "r_in": "5/6"
    }), encoding="utf-8")
    assert cli_main(["verify", str(c2_json)]) == 0

    c3_json = tmp_path / "cage3.json"
    c3_json.write_text(json.dumps({
        "kind": "caging_3d", "D_sq": "1681/400", "R_tip": "1", "r_in": "19/20"
    }), encoding="utf-8")
    assert cli_main(["verify", str(c3_json)]) == 0


def test_topological_gale_hex_and_vgroove_solvers():
    """Verify V-groove geometric friction cone and Gale-Hex continuous plane-crossing solver."""
    from rough_grasp import solve_plane_crossing_2d, solve_vgroove_contact_2d, vgroove_effective_mu

    n1 = np.array([-12.0 / 13.0, 5.0 / 13.0])
    n2 = np.array([-12.0 / 13.0, -5.0 / 13.0])
    n_mid, mu_g = vgroove_effective_mu(n1, n2)
    assert np.allclose(n_mid, [-1.0, 0.0], atol=1e-12)
    assert math.isclose(mu_g, 5.0 / 12.0, rel_tol=1e-12)

    p1, gn1, p2, gn2, mu_out = solve_vgroove_contact_2d(
        np.array([1.1, 0.0]), 0.25, np.array([-1.0, 0.0]), math.atan2(5.0, 12.0)
    )
    assert math.isclose(float(np.linalg.norm(p1 - np.array([1.1, 0.0]))), 0.25, rel_tol=1e-12)
    assert math.isclose(float(np.linalg.norm(p2 - np.array([1.1, 0.0]))), 0.25, rel_tol=1e-12)
    assert math.isclose(mu_out, 5.0 / 12.0, rel_tol=1e-12)
    assert (np.allclose(gn1, n1, atol=1e-12) and np.allclose(gn2, n2, atol=1e-12)) or (
        np.allclose(gn1, n2, atol=1e-12) and np.allclose(gn2, n1, atol=1e-12)
    )

    # BM9 non-smooth macro-wave equilibrium (eta_total = 0.30, |k| <= 0.10)
    f = lambda x, y: y + 0.15 * abs(y - 0.1) + 0.08 * math.sin(11.0 * x) - 0.04
    g = lambda x, y: -x + 0.12 * abs(x + 0.2) + 0.07 * math.cos(13.0 * y) + 0.05
    sol = solve_plane_crossing_2d(f, g, (-1.0, 1.0, -1.0, 1.0), n_grid=60, rounds=4)
    assert sol.boundary_certified
    assert max(abs(sol.f_val), abs(sol.g_val)) < 2e-3


def test_rect_sdf_chuck_crevice_bridging_and_coarse_to_fine():
    """Verify arbitrary-aspect rectChuckOp, similarity obstruction, crevice sagitta, and C2F."""
    from rough_grasp import (
        crevice_sagitta,
        rect_chuck_mat,
        rect_chuck_op,
        rect_quad_pos,
        solve_rect_sdf_chuck,
        synthesize_coarse_to_fine_2d,
    )

    for alpha in [0.55, 1.05, math.pi / 2, 2.1, 2.65]:
        P = rect_quad_pos(alpha, 0.3, -0.4, 1.2, 0.7)
        assert float(np.max(np.abs(rect_chuck_op(alpha, P)))) < 1e-12
        # Unified 1-parameter similarity obstruction for EVERY aspect angle alpha
        P_rot = np.column_stack([-P[:, 1], P[:, 0]])
        u_sim = 1.4 * P - 0.8 * P_rot
        assert abs(float(np.linalg.det(rect_chuck_mat(alpha, u_sim)))) < 1e-11

    # Exact sagitta formula: a^2 + (R_tip - h_sag)^2 = R_tip^2
    R_tip, W = 0.5, 0.4
    h_sag = crevice_sagitta(R_tip, W)
    assert math.isclose((W / 2) ** 2 + (R_tip - h_sag) ** 2, R_tip ** 2, rel_tol=1e-12)
    assert h_sag <= (W / 2) ** 2 / R_tip + 1e-12

    # Exact SDF hit on non-C1 l_inf box for alpha != pi/2
    u_linf = lambda pts: np.max(np.abs(pts), axis=-1)
    alpha = 1.15
    target = np.array([1.3, 1.0, 1.0, 1.3])
    res = solve_rect_sdf_chuck(u_linf, target, alpha, q0=[1.0, 1.0, 0.5, -math.pi / 4 + alpha / 2])
    assert res.converged and res.level_residual_inf < 1e-10 and res.rect_residual_inf < 1e-13
    assert float(np.max(np.abs(rect_chuck_op(alpha, res.centers)))) < 1e-13

    # Coarse-to-fine decomposition on macro-wavy + micro-rough polar body
    r_mac = lambda th: 1.0 + 0.22 * np.cos(2 * th) + 0.11 * np.sin(3 * th - 0.4)
    dr_mac = lambda th: -0.44 * np.sin(2 * th) + 0.33 * np.cos(3 * th - 0.4)
    r_full = lambda th: r_mac(th) + 0.0025 * np.cos(97 * th + 0.3)
    c2f = synthesize_coarse_to_fine_2d(r_mac, dr_mac, r_full, R_tip=0.5, mu_min=Fraction(1))
    assert c2f.meso_cert.valid and c2f.meso_cert.q1_lower > 0
    assert c2f.macro_amplitude > 0.25 and c2f.micro_eta < 0.005


def test_walsh_hadamard_three_cosine_and_25d_perception():
    """Verify exact complex->real 3-cosine Walsh-Hadamard identity, |P~|<=16, and warp invariance."""
    from rough_grasp import rigidity_map_25d, walsh_hadamard_p_tilde

    rng = np.random.default_rng(7)
    for _ in range(30):
        alpha = float(rng.uniform(0.1, math.pi - 0.1))
        th = rng.uniform(-math.pi, math.pi, size=4)
        A = np.exp(1j * alpha)
        w = np.exp(2j * th)
        P_c = (
            (A - 1) ** 2 * (w[0] * w[1] + w[2] * w[3])
            + (A + 1) ** 2 * (w[0] * w[3] + w[1] * w[2])
            - 4.0 * (w[0] * w[2] + (A ** 2) * w[1] * w[3])
        )
        phase = np.exp(-1j * (np.sum(th) + alpha))
        val_c = phase * P_c
        val_r = float(walsh_hadamard_p_tilde(alpha, th))
        assert abs(val_c.imag) < 1e-13
        assert math.isclose(val_c.real, val_r, abs_tol=1e-13)
        assert abs(val_r) <= 16.0 + 1e-13

    # Decreasing monotone height warp invariance (Phi'(h) < 0)
    xs = np.linspace(-2.0, 2.0, 64)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    h = np.exp(-0.35 * (X ** 2 + 2.2 * Y ** 2)) + 0.25
    h_inv = np.exp(-2.0 * h)
    s1, _ = rigidity_map_25d(h, radius_px=7.0, alpha=1.2, sigma_int=0.6)
    s2, _ = rigidity_map_25d(h_inv, radius_px=7.0, alpha=1.2, sigma_int=0.6)
    sl = slice(12, -12)
    rel_err = float(np.linalg.norm(s1[sl, sl] - s2[sl, sl]) / np.linalg.norm(s1[sl, sl]))
    assert rel_err < 0.02


def test_verifier_shape_validation_and_exact_rationals():
    """Verify strict shape/index/dimension rejection and exact (unrounded) float-to-Fraction conversion."""
    from rough_grasp import (
        exact_det_q,
        exact_inv_q,
        simulate_ball_contact_2d,
        to_fraction,
        to_fraction_ceil,
        to_fraction_floor,
        verify_coulomb_icr_2d,
        verify_flat_rough_icr_2d,
        verify_meso_rough_coulomb_2d,
        verify_meso_rough_coulomb_3d,
        verify_pos_normal_icr_2d,
        vgroove_effective_mu,
    )

    # Exact dyadic float conversion must NOT round small floats to 0
    tiny = 1e-12
    assert to_fraction(tiny) == Fraction(tiny)
    assert to_fraction(tiny) > 0
    assert to_fraction_ceil(tiny, denom=10**6) >= Fraction(tiny)
    assert to_fraction_floor(tiny, denom=10**6) <= Fraction(tiny)
    with pytest.raises(ValueError):
        to_fraction(float("nan"))
    with pytest.raises(TypeError):
        to_fraction(True)  # type: ignore[arg-type]

    # Non-square matrices must be rejected by exact_inv_q / exact_det_q
    with pytest.raises(ValueError):
        exact_inv_q([[1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError):
        exact_det_q([[1, 0, 0], [0, 1, 0]])

    # 3D vectors passed into 2D verifiers must be rejected cleanly (never silently truncated!)
    pts_3d = [[1, 0, 9], [0, 1, 9], [-1, 0, 9], [0, -1, 9]]
    nms_3d = [[-1, 0, 5], [0, -1, 5], [1, 0, 5], [0, 1, 5]]
    I4 = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    assert not verify_pos_normal_icr_2d(pts_3d, nms_3d, I4, 2, 1, "1/4", "1/100", "1/100").valid
    assert not verify_flat_rough_icr_2d(pts_3d, nms_3d, I4, 2, 1, "1/4", "1/20", "1/10", "1/2", "1/1000", "1/100", "1/10").valid

    # Negative Python ray index must be rejected (never wrap around with idx=-1!)
    p2 = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    n2 = [[-1, 0], [0, -1], [1, 0], [0, 1]]
    assert not verify_coulomb_icr_2d(p2, n2, [0, 1, 2, -1], [0, 0, 0, 0], I4, 2, 1, "1/4", 1, "1/100", "1/100").valid
    assert not verify_meso_rough_coulomb_2d(
        p2, n2, [0, 1, 2, -1], [0, 0, 0, 0], I4, 1, "1/4", "1/20", "1/10", 1, "1/2", "1/2", "1/100", "1/3", "1/100"
    ).valid
    assert not verify_meso_rough_coulomb_3d(
        pts_3d, nms_3d, [0, 1, 2, 3, 0, 1, -1], [[1, 0, 0]] * 7,
        [[1 if i == j else 0 for j in range(7)] for i in range(7)],
        1, "1/4", "1/20", "1/10", 1, "1/2", "1/2", "1/100", "1/3", "1/100",
    ).valid

    # Antipodal normals in vgroove_effective_mu must raise ValueError instead of NaN
    with pytest.raises(ValueError):
        vgroove_effective_mu(np.array([1.0, 0.0]), np.array([-1.0, 0.0]))

    # Finite-tip simulator must NOT silently overwrite an exceeded eta bound
    sim = simulate_ball_contact_2d(
        p0=np.array([1.0, 0.0]),
        n0=np.array([-1.0, 0.0]),
        R0=10.0,
        R_tip=0.5,
        roughness_fn=lambda phi: 0.05 * np.cos(10.0 * phi),
        eta=0.001,
    )
    assert sim.outer_excess_beta > 0.0
    assert sim.shell_ok is False


def test_25d_perception_signed_dy_and_gating():
    """Verify dy < 0 world-frame orientation consistency and background noise gating."""
    from rough_grasp import propose_grasps_25d, rigidity_map_25d, rotation_invariant_rigidity_map_25d

    N = 64
    xs = np.linspace(-2.0, 2.0, N)
    ys_pos = np.linspace(-2.0, 2.0, N)
    ys_neg = ys_pos[::-1].copy()  # top-down image raster (dy < 0)
    X, Y = np.meshgrid(xs, ys_pos, indexing="xy")
    h_pos = np.exp(-0.35 * (((X - 0.27) + 0.15 * (Y + 0.19)) ** 2 + 2.4 * (Y + 0.19) ** 2 + 0.2 * (X - 0.27) * (Y + 0.19) ** 2)) + 0.1
    h_neg = h_pos[::-1, :].copy()

    dx = float(xs[1] - xs[0])
    dy = float(ys_pos[1] - ys_pos[0])
    s_pos, _ = rigidity_map_25d(h_pos, radius_px=8.0, alpha=1.2, orient=0.35, sigma_int=1.0, dx=dx, dy=dy)
    s_neg, _ = rigidity_map_25d(h_neg, radius_px=8.0, alpha=1.2, orient=0.35, sigma_int=1.0, dx=dx, dy=-dy)
    assert np.allclose(s_pos, s_neg[::-1, :], atol=1e-11)

    abs_rot, _, _ = rotation_invariant_rigidity_map_25d(h_neg, radius_px=8.0, dx=dx, dy=-dy, energy_rel=0.05, min_coherency=0.2)
    assert float(np.max(abs_rot)) > 0.0

    p_pos = propose_grasps_25d(h_pos, xs, ys_pos, radius_px=8.0, alpha=1.2, orient=0.35, sigma_int=1.0, top_k=1)
    p_neg = propose_grasps_25d(h_neg, xs, ys_neg, radius_px=8.0, alpha=1.2, orient=0.35, sigma_int=1.0, top_k=1)
    assert len(p_pos) == 1 and len(p_neg) == 1
    assert np.allclose(p_pos[0]["center"], p_neg[0]["center"], atol=1e-10)
    assert math.isclose(p_pos[0]["s_alpha"], p_neg[0]["s_alpha"], rel_tol=1e-10)



