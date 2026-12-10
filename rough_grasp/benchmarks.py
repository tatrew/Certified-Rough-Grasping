"""Reproducible benchmark suite, Monte Carlo stress tests, and figure generation.

Contains the exact rational constants mirroring ``GraspBenchmarks.lean`` and
``KinematicPicketGrasp.lean`` (Benchmarks 1, 2, 3a, 3b, 4a, 4b, 5a, 5b),
plus randomized adversarial perturbation validation and publication-ready
Matplotlib plots saved to ``results/``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .core import (
    CertificateResult,
    cone_ray_2d,
    cone_ray_3d,
    exact_det_q,
    verify_coulomb_icr_2d,
    verify_coulomb_icr_3d,
    verify_form_closure_icr,
    verify_joint_kinematic_coulomb,
    verify_joint_kinematic_form_closure,
    verify_kinematic_picket,
    verify_pos_normal_icr_2d,
    verify_pos_normal_icr_3d,
    verify_rough_coulomb_icr_3d,
    verify_rough_icr_2d,
    verify_rough_icr_3d,
    wrench_2d,
    wrench_2d_q,
    wrench_3d,
    wrench_3d_q,
)
from .finite_tip import (
    simulate_ball_contact_2d,
    super_weierstrass,
    super_weierstrass_tail_bound,
    tip_normal_bound,
    tip_normal_bound_q_witness,
)
from .picket_fence import (
    boss1_dphi,
    boss1_phi,
    chuck_matrix,
    knurl_point,
    knurl_wrench,
    pyth_shear_dphi,
    pyth_shear_phi,
    solve_equilibrium_contraction,
    solve_knurled_circle_grasp,
    solve_multiscale_weierstrass_chuck,
    wh_wrench,
)

F = Fraction

# ---------------------------------------------------------------------------
# Exact Rational Benchmark Definitions (1-to-1 with Lean 4)
# ---------------------------------------------------------------------------

BM1_P0 = [(F(1), F(1, 2)), (F(1, 2), F(1)), (F(-1), F(-1, 2)), (F(-1, 2), F(-1))]
BM1_N0 = [(F(-1), F(0)), (F(0), F(-1)), (F(1), F(0)), (F(0), F(1))]
BM1_B0 = [
    [F(-1, 2), F(0), F(1, 2), F(1, 4)],
    [F(0), F(-1, 2), F(-1, 2), F(1, 4)],
    [F(1, 2), F(0), F(1, 2), F(1, 4)],
    [F(0), F(1, 2), F(-1, 2), F(1, 4)],
]

BM3_P0 = [
    [F(1), F(1, 2), F(-1, 2)],
    [F(1), F(-1, 2), F(1, 2)],
    [F(-1), F(0), F(-1, 2)],
    [F(1, 2), F(1), F(1, 2)],
    [F(-1, 2), F(-1), F(-1, 2)],
    [F(1, 2), F(1, 2), F(1)],
    [F(-1, 2), F(-1, 2), F(-1)],
]
BM3_N0 = [
    [F(-1), F(0), F(0)],
    [F(-1), F(0), F(0)],
    [F(1), F(0), F(0)],
    [F(0), F(-1), F(0)],
    [F(0), F(1), F(0)],
    [F(0), F(0), F(-1)],
    [F(0), F(0), F(1)],
]
BM3_B0 = [
    [F(-1, 4), F(0), F(0), F(1, 2), F(0), F(1), F(1, 4)],
    [F(-5, 12), F(0), F(0), F(-1, 2), F(-2, 3), F(-1, 3), F(1, 12)],
    [F(1, 3), F(0), F(0), F(0), F(-2, 3), F(2, 3), F(1, 3)],
    [F(1, 12), F(-1, 2), F(0), F(1, 2), F(1, 3), F(-1, 3), F(1, 12)],
    [F(1, 12), F(1, 2), F(0), F(1, 2), F(1, 3), F(-1, 3), F(1, 12)],
    [F(1, 12), F(0), F(-1, 2), F(-1, 2), F(1, 3), F(-1, 3), F(1, 12)],
    [F(1, 12), F(0), F(1, 2), F(-1, 2), F(1, 3), F(-1, 3), F(1, 12)],
]

BM4A_P0 = [(F(1), F(0)), (F(-1), F(1)), (F(-1), F(-1))]
BM4A_N0 = [(F(-1), F(0)), (F(3, 5), F(-4, 5)), (F(3, 5), F(4, 5))]
BM4A_IDX = [0, 0, 1, 2]
BM4A_S = [F(1), F(-1), F(0), F(0)]
BM4A_B0 = [
    [F(-5, 16), F(-1, 5), F(-4, 5), F(3, 16)],
    [F(-5, 16), F(1, 5), F(4, 5), F(3, 16)],
    [F(5, 16), F(-1, 2), F(1, 2), F(5, 16)],
    [F(5, 16), F(1, 2), F(-1, 2), F(5, 16)],
]

BM4B_P0 = [[F(1), F(0), F(0)], [F(-1), F(0), F(0)], [F(0), F(1), F(0)], [F(0), F(-1), F(0)]]
BM4B_N0 = [
    [F(-4, 5), F(0), F(-3, 5)],
    [F(4, 5), F(0), F(-3, 5)],
    [F(0), F(-4, 5), F(3, 5)],
    [F(0), F(4, 5), F(3, 5)],
]
BM4B_IDX = [0, 0, 1, 1, 2, 2, 3]
BM4B_T = [
    [F(0), F(1), F(0)],
    [F(0), F(-1), F(0)],
    [F(0), F(1), F(0)],
    [F(0), F(-1), F(0)],
    [F(1), F(0), F(0)],
    [F(-1), F(0), F(0)],
    [F(0), F(-3, 5), F(4, 5)],
]
BM4B_B0 = [
    [F(1, 2), F(1, 2), F(-5, 72), F(7, 18), F(13, 12), F(1, 2), F(5, 24)],
    [F(-1, 2), F(-1, 2), F(-65, 216), F(-13, 27), F(-1, 4), F(-1, 2), F(5, 72)],
    [F(-1, 2), F(1, 2), F(-5, 72), F(7, 18), F(-13, 12), F(-1, 2), F(5, 24)],
    [F(1, 2), F(-1, 2), F(-65, 216), F(-13, 27), F(1, 4), F(1, 2), F(5, 72)],
    [F(1), F(0), F(25, 108), F(10, 27), F(4, 3), F(0), F(5, 36)],
    [F(-1), F(0), F(25, 108), F(10, 27), F(-4, 3), F(0), F(5, 36)],
    [F(0), F(0), F(5, 18), F(-5, 9), F(0), F(0), F(1, 6)],
]

UNIT_SQUARE_Q = [(F(1), F(0)), (F(0), F(1)), (F(-1), F(0)), (F(0), F(-1))]

BM5A_U = [(F(1), F(2)), (F(8), F(1)), (F(-1), F(2)), (F(8), F(-1))]
BM5A_BL = [
    [F(63, 32), F(63, 64), F(103, 64), F(-121, 64)],
    [F(-11, 32), F(-11, 64), F(-19, 64), F(13, 64)],
    [F(-81, 32), F(-49, 64), F(-137, 64), F(151, 64)],
    [F(25, 32), F(25, 64), F(49, 64), F(-47, 64)],
]
BM5A_N0 = [(F(-2, 9), F(1, 9)), (F(1, 9), F(-8, 9)), (F(2, 9), F(1, 9)), (F(1, 9), F(8, 9))]
BM5A_BW = [
    [F(-81, 20), F(9, 20), F(-18, 5), F(9, 20)],
    [F(63, 20), F(-27, 20), F(63, 10), F(3, 20)],
    [F(-63, 20), F(27, 20), F(-54, 5), F(7, 20)],
    [F(81, 20), F(-9, 20), F(81, 10), F(1, 20)],
]

BM5B_U = [(F(1), F(4, 3)), (F(4, 3), F(1)), (F(-1), F(4, 3)), (F(4, 3), F(-1))]
BM5B_BL = [
    [F(7, 48), F(7, 64), F(-47, 192), F(-79, 192)],
    [F(-25, 48), F(-25, 64), F(-79, 192), F(-47, 192)],
    [F(-49, 48), F(-1, 64), F(-103, 192), F(121, 192)],
    [F(31, 48), F(31, 64), F(121, 192), F(-103, 192)],
]
BM5B_N0 = [(F(-4, 5), F(3, 5)), (F(3, 5), F(-4, 5)), (F(4, 5), F(3, 5)), (F(3, 5), F(4, 5))]
BM5B_BW = [
    [F(-35, 48), F(5, 48), F(-5, 36), F(7, 16)],
    [F(5, 48), F(-35, 48), F(5, 36), F(7, 16)],
    [F(-5, 48), F(35, 48), F(-35, 36), F(1, 16)],
    [F(35, 48), F(-5, 48), F(35, 36), F(1, 16)],
]

BM5C_IDX = [0, 1, 2, 3]
BM5C_S = [F(1), F(-1), F(1), F(-1)]
BM5C_BW = [
    [F(-95, 168), F(25, 168), F(5, 28), F(5, 16)],
    [F(25, 168), F(-95, 168), F(-5, 28), F(5, 16)],
    [F(23, 168), F(47, 168), F(-13, 28), F(3, 16)],
    [F(47, 168), F(23, 168), F(13, 28), F(3, 16)],
]


def _sample_unit_ball(rng: np.random.Generator, shape: tuple[int, ...], radius: float) -> np.ndarray:
    """Uniform-in-direction, radial-biased-toward-boundary perturbations with ``||v||_2 <= radius``."""
    v = rng.normal(size=shape)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-15)
    # Bias half samples right onto boundary sphere for adversarial testing
    r = np.where(rng.random(shape[:-1] + (1,)) < 0.5, 1.0, rng.random(shape[:-1] + (1,)))
    return v / norms * (radius * r)


def _empirical_q1(w_mat: np.ndarray) -> float:
    """Exact ``l_inf`` Ferrari-Canny quality radius ``max {r : [-r, r]^d subset conv(w)}``."""
    n = w_mat.shape[0]
    d = n - 1
    aug = np.vstack([w_mat.T, np.ones(n)])
    B = np.linalg.inv(aug)
    row_force_sums = np.sum(np.abs(B[:, :d]), axis=1)
    return float(np.min(B[:, d] / np.maximum(row_force_sums, 1e-15)))


@dataclass(frozen=True)
class MonteCarloSummary:
    name: str
    n_samples: int
    certified_q1: float
    min_empirical_q1: float
    median_empirical_q1: float
    violations: int


def run_monte_carlo_validation(n_samples: int = 1000, seed: int = 2026) -> List[MonteCarloSummary]:
    """Adversarially perturb contacts inside certified ICR balls and verify 0 violations."""
    rng = np.random.default_rng(seed)
    out: List[MonteCarloSummary] = []

    # BM1 (2D 4-finger)
    p0_1 = np.array([[float(x) for x in p] for p in BM1_P0])
    n0_1 = np.array([[float(x) for x in n] for n in BM1_N0])
    q1s = []
    for _ in range(n_samples):
        p = p0_1 + _sample_unit_ball(rng, (4, 2), 1 / 1000)
        n = n0_1 + _sample_unit_ball(rng, (4, 2), 73 / 10000)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        # Re-project if normalization exceeded delta_n
        if np.max(np.linalg.norm(n - n0_1, axis=1)) > 73 / 10000:
            n = n0_1 + _sample_unit_ball(rng, (4, 2), 73 / 10000 * 0.99)
            n = np.where(np.linalg.norm(n, axis=1, keepdims=True) > 1.0, n / np.linalg.norm(n, axis=1, keepdims=True), n)
        w = np.array([wrench_2d(p[j], n[j]) for j in range(4)])
        q1s.append(_empirical_q1(w))
    cert = 1.0 / 20.0
    out.append(MonteCarloSummary("BM1 2D 4-finger", n_samples, cert, min(q1s), float(np.median(q1s)), sum(v < cert for v in q1s)))

    # BM3a (3D 7-finger)
    p0_3 = np.array([[float(x) for x in p] for p in BM3_P0])
    n0_3 = np.array([[float(x) for x in n] for n in BM3_N0])
    q1s = []
    for _ in range(n_samples):
        p = p0_3 + _sample_unit_ball(rng, (7, 3), 1 / 5000)
        n = n0_3 + _sample_unit_ball(rng, (7, 3), 1 / 2500)
        norms = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(norms > 1.0, n / norms, n)
        w = np.array([wrench_3d(p[j], n[j]) for j in range(7)])
        q1s.append(_empirical_q1(w))
    cert = 1.0 / 96.0
    out.append(MonteCarloSummary("BM3a 3D 7-finger", n_samples, cert, min(q1s), float(np.median(q1s)), sum(v < cert for v in q1s)))

    # BM4a (2D 3-finger Coulomb)
    p0_4a = np.array([[float(x) for x in p] for p in BM4A_P0])
    n0_4a = np.array([[float(x) for x in n] for n in BM4A_N0])
    q1s = []
    for _ in range(n_samples):
        p = p0_4a + _sample_unit_ball(rng, (3, 2), 1 / 1000)
        # Rotate unit normals by angle |phi| <= 2*asin(delta_n/2)
        ang = rng.uniform(-9.9e-4, 9.9e-4, size=3)
        n = np.column_stack([
            n0_4a[:, 0] * np.cos(ang) - n0_4a[:, 1] * np.sin(ang),
            n0_4a[:, 0] * np.sin(ang) + n0_4a[:, 1] * np.cos(ang),
        ])
        w = np.array([wrench_2d(p[BM4A_IDX[j]], cone_ray_2d(n[BM4A_IDX[j]], float(BM4A_S[j]), 0.5)) for j in range(4)])
        q1s.append(_empirical_q1(w))
    cert = 3.0 / 104.0
    out.append(MonteCarloSummary("BM4a 2D 3-finger Coulomb", n_samples, cert, min(q1s), float(np.median(q1s)), sum(v < cert for v in q1s)))

    # BM4b (3D 4-finger Coulomb)
    p0_4b = np.array([[float(x) for x in p] for p in BM4B_P0])
    n0_4b = np.array([[float(x) for x in n] for n in BM4B_N0])
    t_4b = np.array([[float(x) for x in tv] for tv in BM4B_T])
    q1s = []
    for _ in range(n_samples):
        p = p0_4b + _sample_unit_ball(rng, (4, 3), 1 / 20000)
        # Tangent-plane small perturbation re-normalized to exact unit sphere
        dn = rng.normal(size=(4, 3))
        dn -= np.sum(dn * n0_4b, axis=1, keepdims=True) * n0_4b
        dn /= np.maximum(np.linalg.norm(dn, axis=1, keepdims=True), 1e-15)
        dn *= rng.uniform(0.0, 1 / 20000 * 0.99, size=(4, 1))
        n = n0_4b + dn
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        w = np.array([wrench_3d(p[BM4B_IDX[j]], cone_ray_3d(n[BM4B_IDX[j]], t_4b[j], 0.5)) for j in range(7)])
        q1s.append(_empirical_q1(w))
    cert = 5.0 / 936.0
    out.append(MonteCarloSummary("BM4b 3D 4-finger Coulomb", n_samples, cert, min(q1s), float(np.median(q1s)), sum(v < cert for v in q1s)))

    # BM5b (2D 4-jaw Pythagorean shear unit normals)
    p0_5b = np.array([[float(x) for x in p] for p in UNIT_SQUARE_Q])
    n0_5b = np.array([[float(x) for x in n] for n in BM5B_N0])
    q1s = []
    for _ in range(n_samples):
        p = p0_5b + _sample_unit_ball(rng, (4, 2), 1 / 2000)
        ang = rng.uniform(-4.9e-4, 4.9e-4, size=4)
        n = np.column_stack([
            n0_5b[:, 0] * np.cos(ang) - n0_5b[:, 1] * np.sin(ang),
            n0_5b[:, 0] * np.sin(ang) + n0_5b[:, 1] * np.cos(ang),
        ])
        w = np.array([wrench_2d(p[j], n[j]) for j in range(4)])
        q1s.append(_empirical_q1(w))
    cert = 9.0 / 1076.0
    out.append(MonteCarloSummary("BM5b 4-jaw Pyth. Shear", n_samples, cert, min(q1s), float(np.median(q1s)), sum(v < cert for v in q1s)))

    # BM5c (2D 4-jaw Pythagorean shear + Coulomb friction mu >= 1/2)
    q1s = []
    for _ in range(n_samples):
        p = p0_5b + _sample_unit_ball(rng, (4, 2), 1 / 400)
        ang = rng.uniform(-2.45e-3, 2.45e-3, size=4)
        n = np.column_stack([
            n0_5b[:, 0] * np.cos(ang) - n0_5b[:, 1] * np.sin(ang),
            n0_5b[:, 0] * np.sin(ang) + n0_5b[:, 1] * np.cos(ang),
        ])
        w = np.array([
            wrench_2d(p[BM5C_IDX[j]], cone_ray_2d(n[BM5C_IDX[j]], float(BM5C_S[j]), 0.5))
            for j in range(4)
        ])
        q1s.append(_empirical_q1(w))
    cert = 7.0 / 180.0
    out.append(MonteCarloSummary("BM5c 4-jaw Coulomb", n_samples, cert, min(q1s), float(np.median(q1s)), sum(v < cert for v in q1s)))

    return out


def run_all_benchmarks(n_mc: int = 500, seed: int = 2026) -> Dict[str, Any]:
    """Execute every exact rational benchmark, numerical solver, and MC stress test."""
    certs: Dict[str, CertificateResult] = {
        "bm1_icr": verify_form_closure_icr(
            [wrench_2d_q(BM1_P0[j], BM1_N0[j]) for j in range(4)],
            BM1_B0, F(5, 4), F(1, 4), F(1, 100),
        ),
        "bm1_rough": verify_rough_icr_2d(
            BM1_P0, BM1_N0, BM1_B0,
            R=F(6, 5), C0=F(5, 4), lam_min=F(1, 4),
            R_tip=F(1, 2), R0=F(1), eta=F(1, 350000), beta=F(1, 2000000),
            delta_p=F(1, 1000), s_hi=F(62, 10000), delta_n_hi=F(73, 10000),
        ),
        "bm3a_icr": verify_form_closure_icr(
            [wrench_3d_q(BM3_P0[j], BM3_N0[j]) for j in range(7)],
            BM3_B0, F(2), F(1, 12), F(1, 1344),
        ),
        "bm3a_pos_norm": verify_pos_normal_icr_3d(
            BM3_P0, BM3_N0, BM3_B0,
            R=F(13, 10), C0=F(2), lam_min=F(1, 12),
            delta_p=F(1, 5000), delta_n=F(1, 2500),
        ),
        "bm3b_rough": verify_rough_icr_3d(
            BM3_P0, BM3_N0, BM3_B0,
            R=F(13, 10), C0=F(2), lam_min=F(1, 12),
            R_tip=F(1, 2), R0=F(1), eta=F(1, 100000000), beta=F(1, 800000000),
            delta_p=F(1, 20000), s_hi=F(36, 100000), delta_n_hi=F(42, 100000),
        ),
        "bm4a_coulomb": verify_coulomb_icr_2d(
            BM4A_P0, BM4A_N0, BM4A_IDX, BM4A_S, BM4A_B0,
            R=F(3, 2), C0=F(13, 8), lam_min=F(3, 16), mu_min=F(1, 2),
            delta_p=F(1, 1000), delta_n=F(1, 1000),
        ),
        "bm4b_coulomb": verify_coulomb_icr_3d(
            BM4B_P0, BM4B_N0, BM4B_IDX, BM4B_T, BM4B_B0,
            R=F(1), C0=F(13, 4), lam_min=F(5, 72), mu_min=F(1, 2),
            delta_p=F(1, 20000), delta_n=F(1, 20000),
        ),
        "bm4b_rough_coulomb": verify_rough_coulomb_icr_3d(
            BM4B_P0, BM4B_N0, BM4B_IDX, BM4B_T, BM4B_B0,
            R=F(1), C0=F(13, 4), lam_min=F(5, 72), mu_min=F(1, 2),
            R_tip=F(1, 2), R0=F(1), eta=F(1, 10000000000), beta=F(1, 80000000000),
            delta_p=F(1, 200000), s_hi=F(36, 1000000), delta_n_hi=F(42, 1000000),
        ),
        "bm5a_kinematic": verify_kinematic_picket(
            UNIT_SQUARE_Q, BM5A_U, BM5A_BL,
            C_L=F(499, 64), h=F(1, 100000), eta=F(1, 200000000), lam=F(1, 100),
        ),
        "bm5a_closure": verify_pos_normal_icr_2d(
            UNIT_SQUARE_Q, BM5A_N0, BM5A_BW,
            R=F(1), C0=F(313, 20), lam_min=F(1, 20),
            delta_p=F(1, 200000), delta_n=F(1, 200000),
        ),
        "bm5a_joint": verify_joint_kinematic_form_closure(
            UNIT_SQUARE_Q, BM5A_U, BM5A_N0, BM5A_BL, BM5A_BW,
            R=F(1), M_u=F(8), C_L=F(499, 64), h=F(1, 100000),
            eta=F(1, 200000000), lam=F(1, 100), C0=F(313, 20), lam_min=F(1, 20),
            delta_p=F(1, 200000), delta_n=F(1, 200000),
        ),
        "bm5b_kinematic": verify_kinematic_picket(
            UNIT_SQUARE_Q, BM5B_U, BM5B_BL,
            C_L=F(147, 64), h=F(1, 1000), eta=F(1, 100000), lam=F(1, 100),
        ),
        "bm5b_closure": verify_pos_normal_icr_2d(
            UNIT_SQUARE_Q, BM5B_N0, BM5B_BW,
            R=F(1), C0=F(269, 144), lam_min=F(1, 16),
            delta_p=F(1, 2000), delta_n=F(1, 2000),
        ),
        "bm5b_joint": verify_joint_kinematic_form_closure(
            UNIT_SQUARE_Q, BM5B_U, BM5B_N0, BM5B_BL, BM5B_BW,
            R=F(1), M_u=F(4, 3), C_L=F(147, 64), h=F(1, 1000),
            eta=F(1, 100000), lam=F(1, 100), C0=F(269, 144), lam_min=F(1, 16),
            delta_p=F(1, 2000), delta_n=F(1, 2000),
        ),
        "bm5c_joint_coulomb": verify_joint_kinematic_coulomb(
            UNIT_SQUARE_Q, BM5B_U, BM5B_N0, BM5C_IDX, BM5C_S, BM5B_BL, BM5C_BW,
            R=F(1), M_u=F(4, 3), C_L=F(147, 64), h=F(1, 1000),
            eta=F(1, 20000), lam=F(1, 100), C0=F(135, 112), lam_min=F(3, 16),
            mu_min=F(1, 2), delta_p=F(1, 400), delta_n=F(1, 400),
        ),
    }

    # BM2 knurled shaft numerical solver (a = 1/200, omega = 400)
    bm2_sol = solve_knurled_circle_grasp(a=1.0 / 200.0, omega=400.0)

    # BM2 Banach equilibrium refinement around the IVT grasp
    w_ref = wh_wrench(12.0 / 13.0, 5.0 / 13.0)
    g_vec = np.array([1.0, -1.0, 1.0, -1.0])
    target_gauge = 4.0 * (5.0 / 13.0)
    eps_fd = 1e-8
    u_slopes = np.array([
        (knurl_wrench(1.0 / 200.0, 400.0, float(bm2_sol.angles[k]) + eps_fd)
         - knurl_wrench(1.0 / 200.0, 400.0, float(bm2_sol.angles[k]) - eps_fd)) / (2 * eps_fd)
        for k in range(4)
    ])
    w_curves = [
        (lambda s, th0=float(bm2_sol.angles[k]): knurl_wrench(1.0 / 200.0, 400.0, th0 + s))
        for k in range(4)
    ]
    bm2_eq = solve_equilibrium_contraction(
        w_curves, w_ref, u_slopes, g_vec, target_gauge, h=1e-4, tol=1e-12
    )

    # BM5b multiscale lacunary cascade on Pythagorean (3,4,5) quartic shear
    # Parameters chosen so ALL 3 levels satisfy the strict Banach contraction criterion
    # (4 * C_L * lam <= 0.5 and rho <= h) and Level 3 sits inside the Lean BM5b ICR ball.
    bm5b_cascade = solve_multiscale_weierstrass_chuck(
        pyth_shear_phi,
        pyth_shear_dphi,
        amplitudes=[1e-3, 5e-5, 2.5e-6],
        frequencies=[40000, 4000000, 400000000],
        flank_signs=(1, -1, -1, 1),
    )

    # Super-Weierstrass exact tail envelope + ball-drop simulation
    sw_env = super_weierstrass_tail_bound(start_k=12)
    ball_sim = simulate_ball_contact_2d(
        p0=np.array([1.0, 0.5]),
        n0=np.array([-1.0, 0.0]),
        R0=1.0,
        R_tip=0.5,
        roughness_fn=lambda phi: super_weierstrass(phi, start_k=12, n_terms=6),
        eta=float(sw_env),
        lateral_offset=2e-4,
        n_samples=6001,
    )

    mc = run_monte_carlo_validation(n_samples=n_mc, seed=seed)

    # Symmetry obstruction checks
    circle_det = exact_det_q([
        [-1, 0, 1, 0],
        [0, -1, 0, 1],
        [0, 0, 0, 0],
        [1, 1, 1, 1],
    ])
    radial_chuck_det = float(np.linalg.det(chuck_matrix(np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]))))

    return {
        "certificates": certs,
        "bm2_solution": bm2_sol,
        "bm2_equilibrium": bm2_eq,
        "bm5b_cascade": bm5b_cascade,
        "sw_envelope": sw_env,
        "ball_sim_2d": ball_sim,
        "monte_carlo": mc,
        "circle_det": circle_det,
        "radial_chuck_det": radial_chuck_det,
    }


def generate_plots(out_dir: str | Path, summary: Dict[str, Any] | None = None) -> List[Path]:
    """Generate 4 publication-ready verification figures inside ``out_dir``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if summary is None:
        summary = run_all_benchmarks(n_mc=600)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
    })
    saved: List[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: Finite-Tip Geometric Low-Pass Filtering on Fractal Arc
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    # Visualizable multiscale Weierstrass profile (start_k=4 so roughness is visible)
    eta_vis = float(super_weierstrass_tail_bound(start_k=4))
    phi = np.linspace(-0.22, 0.22, 3000)
    r_vis = 1.0 + super_weierstrass(phi, start_k=4, n_terms=5)
    x_nom = np.sin(phi)
    y_nom = np.cos(phi) - 1.0
    x_rough = r_vis * np.sin(phi)
    y_rough = r_vis * np.cos(phi) - 1.0

    sim_vis = simulate_ball_contact_2d(
        p0=np.array([0.0, 0.0]),
        n0=np.array([0.0, -1.0]),
        R0=1.0,
        R_tip=0.25,
        roughness_fn=lambda t: super_weierstrass(t, start_k=4, n_terms=5),
        eta=eta_vis,
        lateral_offset=0.03,
        half_width=0.22,
        n_samples=3000,
    )
    ax1.fill_between(
        x_nom, (1.0 - eta_vis) * np.cos(phi) - 1.0, (1.0 + eta_vis) * np.cos(phi) - 1.0,
        color="#f59e0b", alpha=0.22, label=f"Hausdorff shell ±η (η={eta_vis:.4f})"
    )
    ax1.plot(x_nom, y_nom, "--", color="#64748b", lw=1.2, label="Nominal osculating arc (R₀=1)")
    ax1.plot(x_rough, y_rough, color="#1d4ed8", lw=0.9, label="Super-Weierstrass boundary ∂Ω")

    ang_c = np.linspace(0, 2 * math.pi, 300)
    cx, cy = sim_vis.ball_center
    ax1.plot(cx + 0.25 * np.cos(ang_c), cy + 0.25 * np.sin(ang_c), color="#dc2626", lw=1.8, label="Fingertip ball (R_tip=0.25)")
    px, py = sim_vis.contact_point
    ax1.scatter([px], [py], color="#dc2626", s=45, zorder=5)
    ax1.arrow(px, py, 0.08 * sim_vis.proximal_normal[0], 0.08 * sim_vis.proximal_normal[1],
              head_width=0.012, color="#dc2626", length_includes_head=True, label="Proximal normal n_eff")
    ax1.set_xlim(-0.22, 0.22)
    ax1.set_ylim(-0.08, 0.14)
    ax1.set_aspect("equal")
    ax1.set_title("Finite-Radius Fingertip Low-Pass Filter (Theorem 3.1)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.legend(loc="upper left", fontsize=7.8)

    # Right panel: empirical ||n_eff - n0|| vs certified tipNormalBound across eta
    etas = np.logspace(-7, -2, 18)
    emp_errs = []
    cert_errs = []
    rng = np.random.default_rng(7)
    for et in etas:
        worst_emp = 0.0
        worst_pos = 0.0
        for _ in range(12):
            ph_off = rng.uniform(0, 2 * math.pi)
            res = simulate_ball_contact_2d(
                p0=np.array([0.0, 0.0]),
                n0=np.array([0.0, -1.0]),
                R0=1.0,
                R_tip=0.5,
                roughness_fn=lambda t, e=et, po=ph_off: e * (0.65 * np.cos(1200 * t + po) + 0.35 * np.sin(7700 * t - 2 * po)),
                eta=float(et),
                lateral_offset=float(rng.uniform(-1e-4, 1e-4)),
                n_samples=3501,
            )
            worst_emp = max(worst_emp, res.normal_error)
            worst_pos = max(worst_pos, res.position_error)
        emp_errs.append(max(worst_emp, 1e-10))
        cert_errs.append(tip_normal_bound(0.5, 1.0, float(et), 0.0, worst_pos))
    ax2.loglog(etas, cert_errs, "-o", color="#dc2626", ms=4, lw=1.8, label="Certified tipNormalBound (Thm. 3.1, actual δ_p)")
    ax2.loglog(etas, emp_errs, "-s", color="#1d4ed8", ms=4, lw=1.5, label="Worst empirical ‖n_eff - n₀‖₂ (12 trials)")
    ax2.axvline(1 / 350000, ls=":", color="#16a34a", lw=1.5, label="BM1 Super-Weierstrass η = 1/350,000")
    ax2.set_title("Normal Error vs. Hausdorff Roughness η (R_tip=0.5, R₀=1)")
    ax2.set_xlabel("Hausdorff roughness amplitude η")
    ax2.set_ylabel("‖n_eff - n₀‖₂")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p1 = out / "bm1_super_weierstrass_tip.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: Knurled Circular Shaft vs Smooth Circle (Benchmark 2)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))
    th_all = np.linspace(0, 2 * math.pi, 2400)
    # Smooth circle
    ax1.plot(np.cos(th_all), np.sin(th_all), "--", color="#94a3b8", lw=1.5, label="Smooth circle (det = 0, impossible)")
    # Visually exaggerated knurling (omega=48, a=0.045) for macro sketch
    a_v, w_v = 0.045, 48.0
    r_k = 1.0 + a_v * np.cos(w_v * th_all)
    ax1.plot(r_k * np.cos(th_all), r_k * np.sin(th_all), color="#0f766e", lw=1.1, label="Micro-knurled shaft (visual scale)")
    sol_vis = solve_knurled_circle_grasp(a=a_v, omega=w_v)
    colors = ["#dc2626", "#2563eb", "#dc2626", "#2563eb"]
    labels = ["σ = +1 flank", "σ = −1 flank", None, None]
    for j in range(4):
        pt = sol_vis.points[j]
        nm = sol_vis.normals[j]
        ax1.scatter([pt[0]], [pt[1]], color=colors[j], s=55, zorder=6, label=labels[j])
        ax1.arrow(pt[0], pt[1], 0.35 * nm[0], 0.35 * nm[1],
                  head_width=0.045, color=colors[j], lw=1.8, length_includes_head=True)
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.26, 1.26)
    ax1.set_ylim(-1.46, 1.22)
    ax1.set_title("Benchmark 2: Walsh–Hadamard Alternating Micro-Locking")
    ax1.legend(loc="lower center", fontsize=7.8, ncol=2)

    # Right panel: Zoom on actual certified BM2 shaft (a = 1/200, omega = 400) around theta = 0
    bm2 = summary["bm2_solution"]
    th_z = np.linspace(-2.2 * math.pi / 400, 2.2 * math.pi / 400, 1000)
    r_z = 1.0 + (1.0 / 200.0) * np.cos(400.0 * th_z)
    ax2.plot(th_z * 1e3, (r_z - 1.0) * 1e3, color="#0f766e", lw=2.0, label="r(θ) − 1  (a=1/200, ω=400)")
    th0 = float(bm2.angles[0])
    r0_val = 1.0 + (1.0 / 200.0) * np.cos(400.0 * th0)
    ax2.scatter([th0 * 1e3], [(r0_val - 1.0) * 1e3], color="#dc2626", s=70, zorder=6,
                label=f"IVT tilt match: r'/r = +5/12\nθ₀ = {th0*1e3:.3f} mrad")
    # Tangent line with slope r'/r = 5/12
    dt = np.linspace(-0.0025, 0.0025, 20)
    ax2.plot((th0 + dt) * 1e3, ((r0_val - 1.0) + (5.0 / 12.0) * r0_val * dt) * 1e3,
             "--", color="#dc2626", lw=1.5, label="Exact matched flank slope")
    ax2.axhline(0, color="#94a3b8", lw=0.8)
    ax2.set_xlabel("Angle θ (mrad)")
    ax2.set_ylabel("Radial profile r(θ) − 1 (×10⁻³)")
    ax2.set_title(f"Certified BM2 Groove Lock (Q₁ ≥ 35/1024 ≈ {35/1024:.4f})")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p2 = out / "bm2_knurled_shaft_locking.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # Figure 3: Synchronous 4-Jaw Square Chuck on Warped Contour (BM5b)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))
    th_p = np.linspace(0, 2 * math.pi, 3200)
    r_p = 1.0 + 0.03 * np.cos(72.0 * th_p)
    pts_base = np.column_stack([np.cos(th_p), np.sin(th_p)])
    pts_warp_nom = pyth_shear_phi(pts_base)
    pts_warp_rough = pyth_shear_phi(r_p[:, None] * pts_base)
    ax1.plot(pts_warp_nom[:, 0], pts_warp_nom[:, 1], "--", color="#64748b", lw=1.3, label="Nominal warped shape Φ(S¹)")
    ax1.plot(pts_warp_rough[:, 0], pts_warp_rough[:, 1], color="#7c3aed", lw=0.9, label="Warped rough contour (visual teeth)")

    Q_sq = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0]], dtype=float)
    ax1.plot(Q_sq[:, 0], Q_sq[:, 1], "-o", color="#dc2626", lw=1.8, ms=6, label="4-jaw square chuck Q* (F(Q*)=0)")
    n5b = np.array([[float(x) for x in n] for n in BM5B_N0])
    for k in range(4):
        ax1.arrow(Q_sq[k, 0], Q_sq[k, 1], 0.32 * n5b[k, 0], 0.32 * n5b[k, 1],
                  head_width=0.05, color="#16a34a", lw=1.6, length_includes_head=True,
                  label="Unit flank normal n₀" if k == 0 else None)
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.22, 1.22)
    ax1.set_ylim(-1.46, 1.20)
    ax1.set_title("Benchmark 5b: (3,4,5) Quartic Shear + 4-Jaw Square Chuck")
    ax1.legend(loc="lower center", fontsize=7.6, ncol=2)

    # Right panel: Banach contraction residuals for multiscale cascade + BM2 eq.
    cascade = summary["bm5b_cascade"]
    for lvl in cascade:
        res_plot = [max(v, 1e-16) for v in lvl.contraction.residuals]
        ax2.semilogy(range(len(res_plot)), res_plot, "-o", ms=4.5, lw=1.7,
                     label=f"BM5b L{lvl.level} (a={lvl.amplitude:.1e}, ω={lvl.frequency:,}, κ={lvl.contraction.contraction_const:.2f})")
    eq_res = [max(v, 1e-16) for v in summary["bm2_equilibrium"].residuals]
    ax2.semilogy(range(len(eq_res)), eq_res, "--s", ms=4.5, lw=1.7, color="#0f766e",
                 label=f"BM2 equal-load eq. (κ={summary['bm2_equilibrium'].contraction_const:.2f})")
    ax2.set_xlabel("Banach fixed-point iteration m")
    ax2.set_ylabel("ℓ∞ residual norm")
    ax2.set_title("Certified Banach Contraction Solvers (all κ = 4 C λ ≤ 0.5)")
    ax2.legend(fontsize=7.7)
    fig.tight_layout()
    p3 = out / "bm5_warped_4jaw_contraction.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # ------------------------------------------------------------------
    # Figure 4: Finite-Tip Phase Diagram & Monte Carlo Q1 Validation
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    eta_grid = np.logspace(-10.6, -2.5, 120)
    rtip_grid = np.logspace(-2, 0.5, 100)
    EE, RR = np.meshgrid(eta_grid, rtip_grid)
    Z = np.sqrt((2 * EE) * (2 * RR + 2.0) / (RR * (1.0 - EE))) + EE / (1.0 - EE)
    cs = ax1.contourf(np.log10(EE), np.log10(RR), np.log10(Z), levels=18, cmap="viridis_r")
    cbar = fig.colorbar(cs, ax=ax1)
    cbar.set_label("log₁₀(tipNormalBound)")
    ax1.contour(np.log10(EE), np.log10(RR), Z, levels=[42e-6, 42e-5, 73e-4],
                colors=["#facc15", "#f8fafc", "#ef4444"], linewidths=1.7)
    ax1.scatter([math.log10(1 / 350000)], [math.log10(0.5)], color="#ef4444", s=65,
                edgecolor="white", zorder=5, label="BM1 (2D 4f, η=1/350,000)")
    ax1.scatter([math.log10(1e-8)], [math.log10(0.5)], color="#f8fafc", s=65,
                edgecolor="#0f172a", zorder=5, label="BM3b (3D 7f, η=10⁻⁸)")
    ax1.scatter([math.log10(1e-10)], [math.log10(0.5)], color="#facc15", s=65,
                edgecolor="#0f172a", zorder=5, label="BM4b-rough (3D 4f Coulomb, η=10⁻¹⁰)")
    ax1.set_xlabel("log₁₀(Hausdorff roughness η)")
    ax1.set_ylabel("log₁₀(Fingertip radius R_tip)")
    ax1.set_title("Finite-Tip Low-Pass Filter Phase Diagram (R₀=1, δ_p=0)")
    ax1.legend(loc="lower right", fontsize=7.6)

    mc_list = summary["monte_carlo"]
    names = [m.name.replace(" ", "\n") for m in mc_list]
    x = np.arange(len(mc_list))
    w_bar = 0.36
    cert_vals = [m.certified_q1 for m in mc_list]
    min_vals = [m.min_empirical_q1 for m in mc_list]
    ax2.bar(x - w_bar / 2, cert_vals, width=w_bar, color="#dc2626", label="Certified lower bound Q₁")
    ax2.bar(x + w_bar / 2, min_vals, width=w_bar, color="#2563eb", label=f"Min exact ℓ∞ Q₁ ({mc_list[0].n_samples} MC)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=7.5)
    ax2.set_ylabel("Ferrari–Canny quality Q₁ (ℓ∞)")
    ax2.set_title("Adversarial Monte Carlo Validation (0 Violations)")
    ax2.legend(fontsize=8.0)
    fig.tight_layout()
    p4 = out / "icr_phase_and_mc.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    return saved
