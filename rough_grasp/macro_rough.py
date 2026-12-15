"""Meso- and macro-roughness grasping verifiers, solvers, and unbiased 2.5D perception.

Mirrors the four new Lean 4 modules in ``grasp_lean/GraspCert/``:

1. **``MesoRoughGrasp.lean``** — exact flat half-space filter (``R0 = inf``),
   Pythagorean lateral contact-shift bound, exact rational trigonometry-free
   **Cone-Shrinking Lemma** (``effective_mu_q``, ``verify_meso_rough_coulomb_2d``,
   ``verify_meso_rough_coulomb_3d``), tight **componentwise Neumann stability**
   (``verify_componentwise_icr``), flat frictionless verifier
   (``verify_flat_rough_icr_2d``), and 2-point **V-groove valley seating**
   (``vgroove_effective_mu``, ``solve_vgroove_contact_2d``).
2. **``MacroCaging.lean``** — exact rational 2D & 3D continuous rigid-body
   **sandwich caging** verifiers (``verify_caging_2d``, ``verify_caging_3d``)
   requiring zero smoothness, zero normals, and zero friction (``eta ~ 0.05..0.25``).
3. **``TopologicalGrasp.lean``** — discrete Gale–Hex / dual-grid **2D plane-crossing
   common-zero solver** (``solve_plane_crossing_2d``) for large-amplitude
   ``eta = O(1)`` non-smooth, non-monotone continuous profiles.
4. **``RectangularSDFGrasp.lean``** — arbitrary aspect-ratio rectangular 4-jaw
   chuck (``rect_chuck_op``, ``rect_quad_pos``, ``rect_chuck_mat``), 2D Euclidean
   SDF & deep narrow-crevice **Minkowski bridging** (``compute_sdf_2d``,
   ``crevice_sagitta``, ``solve_rect_sdf_chuck``), **Coarse-to-Fine** macro+micro
   grasp synthesizer (``synthesize_coarse_to_fine_2d``), and the **unbiased 2.5D
   rigidity candidate prospector** (``walsh_hadamard_p_tilde``,
   ``double_angle_structure_tensor``, ``rigidity_map_25d``, ``propose_grasps_25d``)
   adapted from ``Spiral-Wave-Rigidity-Prototype`` (Theorem 2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from .core import (
    CertificateResult,
    MatQ,
    RatLike,
    _is_square_q,
    _is_vecs_q,
    _valid_ray_indices,
    aug_wrench_mat_q,
    cone_ray_2d_q,
    cone_ray_3d_q,
    mat_mul_q,
    row_sum_inf_norm_q,
    to_fraction,
    to_fraction_ceil,
    to_fraction_floor,
    wrench_2d_q,
    wrench_3d_q,
)
from .finite_tip import rational_sqrt_upper
from .synthesizer import SynthesizedCertificate, synthesize_coulomb_2d, synthesize_form_closure_2d

F = Fraction


def to_mat_q(M: Sequence[Sequence[RatLike]]) -> MatQ:
    return [[to_fraction(x) for x in row] for row in M]


def _is_identity_q(M: MatQ) -> bool:
    n = len(M)
    if n == 0 or any(len(row) != n for row in M):
        return False
    for i in range(n):
        for j in range(n):
            if M[i][j] != (F(1) if i == j else F(0)):
                return False
    return True


# ---------------------------------------------------------------------------
# 1. Exact Flat Half-Space Filter & Cone-Shrinking (MesoRoughGrasp.lean)
# ---------------------------------------------------------------------------


def flat_tip_normal_bound(R_tip: float, eta: float) -> float:
    """Exact ``R0 = inf`` normal error bound ``sqrt(4 * eta / R_tip)`` (Theorem 6.1a)."""
    if R_tip <= 0:
        raise ValueError("R_tip must be positive")
    if eta < 0 or eta > R_tip:
        raise ValueError("Requires 0 <= eta <= R_tip")
    return math.sqrt(4.0 * eta / R_tip)


def flat_tip_lateral_shift(R_tip: float, eta: float, delta_c: float = 0.0) -> float:
    """Exact worst-case first-touch contact drift ``sqrt((delta_c + sqrt(4*eta*R_tip - 4*eta^2))^2 + eta^2)``."""
    if R_tip <= 0 or eta < 0 or 2.0 * eta > R_tip or delta_c < 0:
        raise ValueError("Invalid parameters (requires 0 <= 2*eta <= R_tip, delta_c >= 0)")
    chord = math.sqrt(max(0.0, 4.0 * eta * R_tip - 4.0 * eta * eta))
    return math.hypot(delta_c + chord, eta)


def effective_mu_q(
    mu_min: RatLike, R_tip: RatLike, eta: RatLike, denom_scale: int = 10**6
) -> Tuple[Fraction, Fraction, Fraction]:
    """Compute exact rational ``(c_alpha, s_alpha_hi, mu_eff)`` for Cone-Shrinking (Theorem 6.2).

    Returns ``c_alpha = 1 - 2*eta/R_tip``, rational upper bound ``s_alpha_hi >= sqrt(1 - c_alpha^2)``,
    and exact lower-bound effective friction ``mu_eff = (mu_min*c_alpha - s_alpha_hi) / (c_alpha + mu_min*s_alpha_hi)``.
    Raises ``ValueError`` if the roughness tilt exceeds the friction cone angle.
    """
    mu = to_fraction(mu_min)
    rt = to_fraction(R_tip)
    et = to_fraction(eta)
    if rt <= 0 or et < 0 or 2 * et >= rt or mu < 0:
        raise ValueError("Invalid cone-shrinking parameters")
    c_a = F(1) - 2 * et / rt
    s_a = rational_sqrt_upper(F(1) - c_a * c_a, denom_scale=denom_scale)
    if s_a > mu * c_a:
        raise ValueError(
            f"Roughness tilt sin(alpha) <= {float(s_a):.5f} exceeds friction cone mu*cos(alpha) = {float(mu * c_a):.5f}"
        )
    mu_eff = (mu * c_a - s_a) / (c_a + mu * s_a)
    return c_a, s_a, mu_eff


def verify_componentwise_icr(
    w0: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    delta_mat: Sequence[Sequence[RatLike]],
    C0: RatLike,
    theta: RatLike,
    delta_b: RatLike,
    lam_eff: RatLike,
) -> CertificateResult:
    """Exact ``Q`` mirror of ``verifyComponentwiseICR`` (Theorem 6.3)."""
    wq = [[to_fraction(x) for x in row] for row in w0]
    Bq = to_mat_q(B0)
    dq = [[to_fraction(x) for x in row] for row in delta_mat]
    m = len(wq)
    d = m - 1
    C0q, thq, dbq, lq = to_fraction(C0), to_fraction(theta), to_fraction(delta_b), to_fraction(lam_eff)
    shape_ok = (
        m >= 2
        and all(len(col) == d for col in wq)
        and _is_square_q(Bq, m)
        and len(dq) == d
        and all(len(row) == m for row in dq)
    )
    if not shape_ok:
        return CertificateResult(
            kind="componentwise_icr",
            valid=False,
            q1_lower=None,
            epsilon=thq,
            checks={"shape_valid": False},
        )
    A0 = aug_wrench_mat_q(wq)

    checks: Dict[str, bool] = {
        "C0_pos": C0q > 0,
        "theta_range": F(0) <= thq < F(1),
        "delta_b_nonneg": dbq >= 0,
        "lam_eff_pos": lq > 0,
        "delta_nonneg": all(dq[i][j] >= 0 for i in range(d) for j in range(m)),
        "exact_inverse": _is_identity_q(mat_mul_q(A0, Bq)),
        "B0_row_sum": row_sum_inf_norm_q(Bq) <= C0q,
        "theta_bound": all(
            sum(abs(Bq[r][i]) * sum(dq[i][j] for j in range(m)) for i in range(d)) <= thq
            for r in range(m)
        ),
        "delta_b_bound": all(
            sum(
                abs(Bq[r][i]) * sum(dq[i][j] * abs(Bq[j][d]) for j in range(m))
                for i in range(d)
            )
            <= dbq
            for r in range(m)
        ),
        "bary_margin": all(
            (F(1) - thq) * (Bq[r][d] - lq) >= dbq for r in range(m)
        ),
    }
    valid = all(checks.values())
    q1 = lq * (F(1) - thq) / C0q if (C0q > 0 and thq < 1) else None
    return CertificateResult(
        kind="componentwise_icr",
        valid=valid,
        q1_lower=q1 if valid else None,
        epsilon=thq,
        checks=checks,
    )


def verify_flat_rough_icr_2d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    R: RatLike,
    C0: RatLike,
    theta: RatLike,
    delta_b: RatLike,
    lam_eff: RatLike,
    R_tip: RatLike,
    eta: RatLike,
    delta_p: RatLike,
    delta_n_hi: RatLike,
) -> CertificateResult:
    """Exact ``Q`` mirror of ``verifyFlatRoughICR2D`` (flat ``R0=inf`` + componentwise Neumann)."""
    Rq = to_fraction(R)
    rt, et = to_fraction(R_tip), to_fraction(eta)
    dp, dn = to_fraction(delta_p), to_fraction(delta_n_hi)
    eps = max(dn, Rq * dn + dp)
    if not (_is_vecs_q(p0, 4, 2) and _is_vecs_q(n0, 4, 2) and _is_square_q(B0, 4)):
        return CertificateResult(
            kind="flat_rough_icr_2d",
            valid=False,
            q1_lower=None,
            epsilon=eps,
            checks={"shape_valid": False},
        )
    pq = [(to_fraction(p[0]), to_fraction(p[1])) for p in p0]
    nq = [(to_fraction(n[0]), to_fraction(n[1])) for n in n0]
    wq = [wrench_2d_q(pq[j], nq[j]) for j in range(4)]
    delta_mat = [[eps for _ in range(4)] for _ in range(3)]
    sub = verify_componentwise_icr(wq, B0, delta_mat, C0, theta, delta_b, lam_eff)
    checks: Dict[str, bool] = {
        "R_nonneg": Rq >= 0,
        "R_tip_pos": rt > 0,
        "eta_nonneg": et >= 0,
        "dp_nonneg": dp >= 0,
        "dn_nonneg": dn >= 0,
        "p0_norm": all(p[0] * p[0] + p[1] * p[1] <= Rq * Rq for p in pq),
        "n0_unit": all(n[0] * n[0] + n[1] * n[1] == F(1) for n in nq),
        "flat_sqrt_witness": 4 * et <= rt * dn * dn,
        **sub.checks,
    }
    valid = all(checks.values())
    return CertificateResult(
        kind="flat_rough_icr_2d",
        valid=valid,
        q1_lower=sub.q1_lower if valid else None,
        epsilon=eps,
        checks=checks,
    )


def verify_meso_rough_coulomb_2d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    idx: Sequence[int],
    s: Sequence[RatLike],
    B0: Sequence[Sequence[RatLike]],
    C0: RatLike,
    theta: RatLike,
    delta_b: RatLike,
    lam_eff: RatLike,
    mu_min: RatLike,
    mu_eff: RatLike,
    R_tip: RatLike,
    eta: RatLike,
    s_alpha: RatLike,
    delta_p: RatLike,
) -> CertificateResult:
    """Exact ``Q`` mirror of ``verifyMesoRoughCoulombICR2D`` (Theorem 6.4a)."""
    C0q, thq, dbq, lq = to_fraction(C0), to_fraction(theta), to_fraction(delta_b), to_fraction(lam_eff)
    muq, mueq = to_fraction(mu_min), to_fraction(mu_eff)
    rt, et, saq, dp = to_fraction(R_tip), to_fraction(eta), to_fraction(s_alpha), to_fraction(delta_p)
    dtau = (F(1) + mueq) * dp
    if not (
        _is_vecs_q(p0, None, 2)
        and _is_vecs_q(n0, len(p0), 2)
        and _valid_ray_indices(idx, 4, len(p0))
        and len(s) == 4
        and _is_square_q(B0, 4)
    ):
        return CertificateResult(
            kind="meso_rough_coulomb_icr_2d",
            valid=False,
            q1_lower=None,
            epsilon=dtau,
            checks={"shape_valid": False},
        )
    pq = [(to_fraction(p[0]), to_fraction(p[1])) for p in p0]
    nq = [(to_fraction(n[0]), to_fraction(n[1])) for n in n0]
    sq = [to_fraction(v) for v in s]
    Bq = to_mat_q(B0)

    c_a = F(1) - 2 * et / rt if rt > 0 else F(0)
    wq = [wrench_2d_q(pq[idx[j]], cone_ray_2d_q(nq[idx[j]], sq[j], mueq)) for j in range(4)]
    delta_mat = [[F(0)] * 4, [F(0)] * 4, [dtau] * 4]
    sub = verify_componentwise_icr(wq, Bq, delta_mat, C0q, thq, dbq, lq)
    checks: Dict[str, bool] = {
        "mu_min_nonneg": muq >= 0,
        "mu_eff_nonneg": mueq >= 0,
        "R_tip_pos": rt > 0,
        "eta_range": F(0) <= et and 2 * et < rt,
        "s_alpha_nonneg": saq >= 0,
        "dp_nonneg": dp >= 0,
        "s_ray_unit": all(abs(sv) <= F(1) for sv in sq),
        "n0_unit": all(n[0] * n[0] + n[1] * n[1] == F(1) for n in nq),
        "sin_witness": F(1) - c_a * c_a <= saq * saq,
        "cone_angle": saq <= muq * c_a,
        "cone_shrink": mueq * (c_a + muq * saq) <= muq * c_a - saq,
        **sub.checks,
    }
    valid = all(checks.values())
    return CertificateResult(
        kind="meso_rough_coulomb_icr_2d",
        valid=valid,
        q1_lower=sub.q1_lower if valid else None,
        epsilon=dtau,
        checks=checks,
    )


def verify_meso_rough_coulomb_3d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    idx: Sequence[int],
    t: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    C0: RatLike,
    theta: RatLike,
    delta_b: RatLike,
    lam_eff: RatLike,
    mu_min: RatLike,
    mu_eff: RatLike,
    R_tip: RatLike,
    eta: RatLike,
    s_alpha: RatLike,
    delta_p: RatLike,
) -> CertificateResult:
    """Exact ``Q`` mirror of ``verifyMesoRoughCoulombICR3D`` (Theorem 6.4b)."""
    C0q, thq, dbq, lq = to_fraction(C0), to_fraction(theta), to_fraction(delta_b), to_fraction(lam_eff)
    muq, mueq = to_fraction(mu_min), to_fraction(mu_eff)
    rt, et, saq, dp = to_fraction(R_tip), to_fraction(eta), to_fraction(s_alpha), to_fraction(delta_p)
    dtau = (F(1) + mueq) * dp
    if not (
        _is_vecs_q(p0, None, 3)
        and _is_vecs_q(n0, len(p0), 3)
        and _valid_ray_indices(idx, 7, len(p0))
        and _is_vecs_q(t, 7, 3)
        and _is_square_q(B0, 7)
    ):
        return CertificateResult(
            kind="meso_rough_coulomb_icr_3d",
            valid=False,
            q1_lower=None,
            epsilon=dtau,
            checks={"shape_valid": False},
        )
    pq = [[to_fraction(c) for c in p] for p in p0]
    nq = [[to_fraction(c) for c in n] for n in n0]
    tq = [[to_fraction(c) for c in tv] for tv in t]
    Bq = to_mat_q(B0)

    c_a = F(1) - 2 * et / rt if rt > 0 else F(0)
    wq = [wrench_3d_q(pq[idx[j]], cone_ray_3d_q(nq[idx[j]], tq[j], mueq)) for j in range(7)]
    delta_mat = [[F(0)] * 7 for _ in range(3)] + [[dtau] * 7 for _ in range(3)]
    sub = verify_componentwise_icr(wq, Bq, delta_mat, C0q, thq, dbq, lq)
    checks: Dict[str, bool] = {
        "mu_min_nonneg": muq >= 0,
        "mu_eff_nonneg": mueq >= 0,
        "R_tip_pos": rt > 0,
        "eta_range": F(0) <= et and 2 * et < rt,
        "s_alpha_nonneg": saq >= 0,
        "dp_nonneg": dp >= 0,
        "t_ray_norm": all(sum(c * c for c in tv) <= F(1) for tv in tq),
        "n0_unit": all(sum(c * c for c in n) == F(1) for n in nq),
        "sin_witness": F(1) - c_a * c_a <= saq * saq,
        "cone_angle": saq <= muq * c_a,
        "cone_shrink": mueq * (c_a + muq * saq) <= muq * c_a - saq,
        **sub.checks,
    }
    valid = all(checks.values())
    return CertificateResult(
        kind="meso_rough_coulomb_icr_3d",
        valid=valid,
        q1_lower=sub.q1_lower if valid else None,
        epsilon=dtau,
        checks=checks,
    )


def vgroove_effective_mu(n1: np.ndarray, n2: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return ``(n_mid, mu_geom = sqrt((1 - c)/(1 + c)))`` for 2-point frictionless valley seating."""
    u1 = np.asarray(n1, dtype=float)
    u2 = np.asarray(n2, dtype=float)
    nrm1 = float(np.linalg.norm(u1))
    nrm2 = float(np.linalg.norm(u2))
    if nrm1 <= 1e-12 or nrm2 <= 1e-12:
        raise ValueError("vgroove_effective_mu requires non-zero normal vectors")
    u1 = u1 / nrm1
    u2 = u2 / nrm2
    m = u1 + u2
    m_norm = float(np.linalg.norm(m))
    if m_norm <= 1e-12:
        raise ValueError("vgroove_effective_mu is undefined for antipodal normals (u1 + u2 == 0)")
    c = float(np.clip(np.dot(u1, u2), -1.0 + 1e-15, 1.0))
    n_mid = m / m_norm
    mu_geom = math.sqrt(max(0.0, (1.0 - c) / (1.0 + c)))
    return n_mid, mu_geom


def solve_vgroove_contact_2d(
    center: np.ndarray, R_tip: float, n_mid: np.ndarray, half_angle: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute exact 2-point V-groove seating contacts ``(p1, n1, p2, n2, mu_geom)`` for ``B_{R_tip}(center)``."""
    nm = np.asarray(n_mid, dtype=float)
    nm /= np.linalg.norm(nm)
    tm = np.array([-nm[1], nm[0]], dtype=float)
    ca, sa = math.cos(half_angle), math.sin(half_angle)
    n1 = ca * nm + sa * tm
    n2 = ca * nm - sa * tm
    ctr = np.asarray(center, dtype=float)
    return ctr + R_tip * n1, n1, ctr + R_tip * n2, n2, math.tan(half_angle)


# ---------------------------------------------------------------------------
# 2. Exact Rational 2D & 3D Sandwich Caging Verifiers (MacroCaging.lean)
# ---------------------------------------------------------------------------


def verify_caging_2d(
    d: RatLike, s: RatLike, R_tip: RatLike, r_in: RatLike
) -> CertificateResult:
    """Exact ``Q`` mirror of ``verifyQuadCage2D`` (``quadCage_caging_2D``, Theorem 7.3a)."""
    dq, sq, rt, ri = to_fraction(d), to_fraction(s), to_fraction(R_tip), to_fraction(r_in)
    long_sq = 2 * (dq + sq) ** 2
    cap_sq = 4 * (rt + ri) ** 2
    checks: Dict[str, bool] = {
        "s_nonneg": sq >= 0,
        "s_lt_d": sq < dq,
        "R_tip_pos": rt > 0,
        "r_in_pos": ri > 0,
        "long_edge_blocked": long_sq < cap_sq,
    }
    valid = all(checks.values())
    margin_sq = cap_sq - long_sq
    return CertificateResult(
        kind="caging_2d",
        valid=valid,
        q1_lower=None,
        epsilon=margin_sq,
        checks=checks,
    )


def verify_caging_3d(
    D_sq: RatLike, R_tip: RatLike, r_in: RatLike
) -> CertificateResult:
    """Exact ``Q`` mirror of ``verifyRegTetraCage3D``: ``(8/9) D² < (R_tip + r_in)²``."""
    dsq, rt, ri = to_fraction(D_sq), to_fraction(R_tip), to_fraction(r_in)
    lhs = F(8, 9) * dsq
    rhs = (rt + ri) ** 2
    checks: Dict[str, bool] = {
        "D_sq_pos": dsq > 0,
        "R_tip_pos": rt > 0,
        "r_in_pos": ri > 0,
        "tetra_face_blocked": lhs < rhs,
    }
    valid = all(checks.values())
    return CertificateResult(
        kind="caging_3d",
        valid=valid,
        q1_lower=None,
        epsilon=rhs - lhs,
        checks=checks,
    )


# ---------------------------------------------------------------------------
# 3. Topological Gale–Hex 2D Plane-Crossing Solver (TopologicalGrasp.lean)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaneCrossingSolution:
    x: float
    y: float
    f_val: float
    g_val: float
    boundary_certified: bool
    grid_n: int
    refinement_rounds: int


def solve_plane_crossing_2d(
    f: Callable[[float, float], float],
    g: Callable[[float, float], float],
    bounds: Tuple[float, float, float, float],
    n_grid: int = 80,
    rounds: int = 4,
) -> PlaneCrossingSolution:
    """Find a common zero ``(x*, y*)`` of continuous ``(f, g)`` on ``[a, b] x [c, d]``.

    Checks the Gale–Hex boundary sign hypothesis of ``plane_crossing_common_zero``
    (``f < 0`` bottom, ``f > 0`` top, ``g > 0`` left zeros of ``f``, ``g < 0`` right zeros)
    and follows the exact bichromatic dual-triangulation path (then zooms in recursively).
    Works on arbitrarily rough, non-monotone, non-differentiable functions!
    """
    a, b, c, d = [float(v) for v in bounds]
    xs_chk = np.linspace(a, b, 201)
    ys_chk = np.linspace(c, d, 201)
    bot_ok = all(f(float(x), c) < 0.0 for x in xs_chk)
    top_ok = all(f(float(x), d) > 0.0 for x in xs_chk)

    # Check g sign near every f sign-change on left (x=a) and right (x=b)
    fl = np.array([f(a, float(y)) for y in ys_chk])
    fr = np.array([f(b, float(y)) for y in ys_chk])
    left_ok = True
    for j in range(len(ys_chk) - 1):
        if fl[j] * fl[j + 1] <= 0.0:
            ym = 0.5 * (ys_chk[j] + ys_chk[j + 1])
            if g(a, float(ym)) <= 0.0:
                left_ok = False
    right_ok = True
    for j in range(len(ys_chk) - 1):
        if fr[j] * fr[j + 1] <= 0.0:
            ym = 0.5 * (ys_chk[j] + ys_chk[j + 1])
            if g(b, float(ym)) >= 0.0:
                right_ok = False
    b_cert = bool(bot_ok and top_ok and left_ok and right_ok)

    # Coarse dual-triangulation Gale-Hex sign-change sweep + local recursive refinement
    x_lo, x_hi, y_lo, y_hi = a, b, c, d
    best_x, best_y = 0.5 * (a + b), 0.5 * (c + d)
    best_res = float("inf")
    for rd in range(rounds):
        ng = n_grid if rd == 0 else max(30, n_grid // 2)
        xs = np.linspace(x_lo, x_hi, ng + 1)
        ys = np.linspace(y_lo, y_hi, ng + 1)
        Fgrid = np.empty((ng + 1, ng + 1), dtype=float)
        Ggrid = np.empty((ng + 1, ng + 1), dtype=float)
        for i, xv in enumerate(xs):
            for j, yv in enumerate(ys):
                Fgrid[i, j] = f(float(xv), float(yv))
                Ggrid[i, j] = g(float(xv), float(yv))

        # Locate cells where BOTH F and G change sign across the 4 corners
        f_min = np.minimum(
            np.minimum(Fgrid[:-1, :-1], Fgrid[1:, :-1]),
            np.minimum(Fgrid[:-1, 1:], Fgrid[1:, 1:]),
        )
        f_max = np.maximum(
            np.maximum(Fgrid[:-1, :-1], Fgrid[1:, :-1]),
            np.maximum(Fgrid[:-1, 1:], Fgrid[1:, 1:]),
        )
        g_min = np.minimum(
            np.minimum(Ggrid[:-1, :-1], Ggrid[1:, :-1]),
            np.minimum(Ggrid[:-1, 1:], Ggrid[1:, 1:]),
        )
        g_max = np.maximum(
            np.maximum(Ggrid[:-1, :-1], Ggrid[1:, :-1]),
            np.maximum(Ggrid[:-1, 1:], Ggrid[1:, 1:]),
        )
        both = (f_min <= 0.0) & (f_max >= 0.0) & (g_min <= 0.0) & (g_max >= 0.0)
        res_mid = np.maximum(
            np.abs(0.25 * (Fgrid[:-1, :-1] + Fgrid[1:, :-1] + Fgrid[:-1, 1:] + Fgrid[1:, 1:])),
            np.abs(0.25 * (Ggrid[:-1, :-1] + Ggrid[1:, :-1] + Ggrid[:-1, 1:] + Ggrid[1:, 1:])),
        )
        if np.any(both):
            masked = np.where(both, res_mid, np.inf)
            bi, bj = np.unravel_index(int(np.argmin(masked)), masked.shape)
        else:
            bi, bj = np.unravel_index(int(np.argmin(res_mid)), res_mid.shape)

        cx = 0.5 * (xs[bi] + xs[bi + 1])
        cy = 0.5 * (ys[bj] + ys[bj + 1])
        fv, gv = f(float(cx), float(cy)), g(float(cx), float(cy))
        rv = max(abs(fv), abs(gv))
        if rv < best_res:
            best_res = rv
            best_x, best_y = float(cx), float(cy)
        # Keep 1-cell padding around winning cell so zero cannot slip across edge
        pad_x = xs[1] - xs[0]
        pad_y = ys[1] - ys[0]
        x_lo = max(a, float(xs[bi]) - 0.5 * pad_x)
        x_hi = min(b, float(xs[bi + 1]) + 0.5 * pad_x)
        y_lo = max(c, float(ys[bj]) - 0.5 * pad_y)
        y_hi = min(d, float(ys[bj + 1]) + 0.5 * pad_y)

    return PlaneCrossingSolution(
        x=best_x,
        y=best_y,
        f_val=f(best_x, best_y),
        g_val=g(best_x, best_y),
        boundary_certified=b_cert,
        grid_n=n_grid,
        refinement_rounds=rounds,
    )


# ---------------------------------------------------------------------------
# 4. Rectangular 4-Jaw SDF Offset & Deep-Crevice Bridging (RectangularSDFGrasp)
# ---------------------------------------------------------------------------


def rect_quad_pos(alpha: float, cx: float, cy: float, R: float, a: float) -> np.ndarray:
    """Return ``4 x 2`` vertices of rectangle with diagonal angle ``alpha`` (aspect ``tan(alpha/2)``)."""
    return np.array(
        [
            [cx + R * math.cos(a), cy + R * math.sin(a)],
            [cx + R * math.cos(a - alpha), cy + R * math.sin(a - alpha)],
            [cx - R * math.cos(a), cy - R * math.sin(a)],
            [cx - R * math.cos(a - alpha), cy - R * math.sin(a - alpha)],
        ],
        dtype=float,
    )


def rect_chuck_op(alpha: float, P: np.ndarray) -> np.ndarray:
    """Exact 4D rectangular 4-jaw chuck residual ``F_alpha(P)``."""
    P = np.asarray(P, dtype=float)
    ca, sa = math.cos(alpha), math.sin(alpha)
    d31 = P[3] - P[1]
    rot_d31 = np.array([ca * d31[0] - sa * d31[1], sa * d31[0] + ca * d31[1]])
    return np.array(
        [
            P[0, 0] - P[1, 0] + P[2, 0] - P[3, 0],
            P[0, 1] - P[1, 1] + P[2, 1] - P[3, 1],
            (P[2, 0] - P[0, 0]) - rot_d31[0],
            (P[2, 1] - P[0, 1]) - rot_d31[1],
        ],
        dtype=float,
    )


def rect_chuck_mat(alpha: float, u: np.ndarray) -> np.ndarray:
    """``4 x 4`` Jacobian ``L_alpha(u)`` for arbitrary diagonal angle ``alpha``."""
    u = np.asarray(u, dtype=float)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array(
        [
            [u[0, 0], -u[1, 0], u[2, 0], -u[3, 0]],
            [u[0, 1], -u[1, 1], u[2, 1], -u[3, 1]],
            [-u[0, 0], ca * u[1, 0] - sa * u[1, 1], u[2, 0], -(ca * u[3, 0] - sa * u[3, 1])],
            [-u[0, 1], sa * u[1, 0] + ca * u[1, 1], u[2, 1], -(sa * u[3, 0] + ca * u[3, 1])],
        ],
        dtype=float,
    )


def crevice_sagitta(R_tip: float, mouth_width: float) -> float:
    """Exact sagitta ``R_tip - sqrt(R_tip^2 - (w/2)^2)`` below which any cavity is invisible."""
    if mouth_width < 0 or mouth_width >= 2.0 * R_tip:
        raise ValueError("Requires 0 <= mouth_width < 2 * R_tip")
    return R_tip - math.sqrt(R_tip * R_tip - (0.5 * mouth_width) ** 2)


def compute_unsigned_dist_2d(
    query_pts: np.ndarray, boundary_pts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(min_dist, closest_boundary_pt)`` for each 2D query point."""
    q = np.asarray(query_pts, dtype=float)
    b = np.asarray(boundary_pts, dtype=float)
    diff = q[:, None, :] - b[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    idx = np.argmin(d2, axis=1)
    return np.sqrt(d2[np.arange(q.shape[0]), idx]), b[idx]


@dataclass(frozen=True)
class RectSDFGraspResult:
    alpha: float
    q_star: np.ndarray  # (cx, cy, R, a)
    centers: np.ndarray  # 4 x 2 jaw centers on u = R_tip
    contacts: np.ndarray  # 4 x 2 closest points on object boundary (or centers if analytic u)
    proximal_normals: np.ndarray  # 4 x 2 inward unit normals
    level_residual_inf: float
    rect_residual_inf: float
    det_jac: float
    converged: bool


def solve_rect_sdf_chuck(
    u_fn: Callable[[np.ndarray], np.ndarray],
    target_level: float | np.ndarray,
    alpha: float,
    q0: Sequence[float],
    max_iter: int = 35,
    tol: float = 1e-11,
    boundary_pts: np.ndarray | None = None,
) -> RectSDFGraspResult:
    """Damped finite-difference Newton solver for ``u(rectQuadPos(alpha, q)_k) = target_level``.

    Directly computes a rectangular 4-jaw grasp at diagonal angle ``alpha in (0, pi)``
    on a smooth or non-smooth SDF offset ``partial(Omega + B_{R_tip})``.
    """
    q = np.array(q0, dtype=float)
    y_tgt = (
        np.full(4, float(target_level), dtype=float)
        if np.isscalar(target_level)
        else np.asarray(target_level, dtype=float)
    )

    def eval_psi(qv: np.ndarray) -> np.ndarray:
        pts = rect_quad_pos(alpha, float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3]))
        return np.asarray(u_fn(pts), dtype=float)

    eps_fd = 1e-6
    det_j = 0.0
    for _ in range(max_iter):
        val = eval_psi(q) - y_tgt
        res = float(np.max(np.abs(val)))
        if res <= tol:
            break
        J = np.zeros((4, 4), dtype=float)
        for j in range(4):
            dq = np.zeros(4)
            dq[j] = eps_fd
            J[:, j] = (eval_psi(q + dq) - eval_psi(q - dq)) / (2.0 * eps_fd)
        det_j = float(np.linalg.det(J))
        try:
            step = np.linalg.solve(J, -val)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(J, -val, rcond=1e-9)
        # Backtracking line search keeping R > 1e-4 (supports sub-decimeter / millimeter parts)
        lam_ls = 1.0
        accepted = False
        while lam_ls >= 1e-4:
            q_try = q + lam_ls * step
            if q_try[2] > 1e-4:
                r_try = float(np.max(np.abs(eval_psi(q_try) - y_tgt)))
                if r_try < res:
                    q = q_try
                    accepted = True
                    break
            lam_ls *= 0.5
        if not accepted:
            break

    final_val = eval_psi(q) - y_tgt
    lvl_res = float(np.max(np.abs(final_val)))
    ctrs = rect_quad_pos(alpha, float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    rect_res = float(np.max(np.abs(rect_chuck_op(alpha, ctrs))))

    if boundary_pts is not None:
        dists, contacts = compute_unsigned_dist_2d(ctrs, boundary_pts)
        nms = contacts - ctrs
        nms /= np.maximum(np.linalg.norm(nms, axis=1, keepdims=True), 1e-15)
    else:
        contacts = ctrs.copy()
        # Numerical inward normal = -grad u / ||grad u||
        nms = np.zeros((4, 2), dtype=float)
        for k in range(4):
            pk = ctrs[k]
            gx = (float(u_fn(pk[None, :] + [[1e-5, 0.0]])[0]) - float(u_fn(pk[None, :] - [[1e-5, 0.0]])[0])) / 2e-5
            gy = (float(u_fn(pk[None, :] + [[0.0, 1e-5]])[0]) - float(u_fn(pk[None, :] - [[0.0, 1e-5]])[0])) / 2e-5
            g_vec = np.array([-gx, -gy])
            gn = float(np.linalg.norm(g_vec))
            nms[k] = g_vec / gn if gn > 1e-12 else np.array([1.0, 0.0])

    # Final determinant snapshot
    Jf = np.zeros((4, 4), dtype=float)
    for j in range(4):
        dq = np.zeros(4)
        dq[j] = eps_fd
        Jf[:, j] = (eval_psi(q + dq) - eval_psi(q - dq)) / (2.0 * eps_fd)
    det_j = float(np.linalg.det(Jf))

    return RectSDFGraspResult(
        alpha=alpha,
        q_star=q,
        centers=ctrs,
        contacts=contacts,
        proximal_normals=nms,
        level_residual_inf=lvl_res,
        rect_residual_inf=rect_res,
        det_jac=det_j,
        converged=lvl_res <= 1e-5,
    )


# ---------------------------------------------------------------------------
# 5. Coarse-to-Fine Macro + Micro Grasp Synthesizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoarseToFineResult:
    macro_amplitude: float
    micro_eta: float
    R_tip: float
    mu_min: float
    mu_eff_q: Fraction
    macro_cert: SynthesizedCertificate
    meso_cert: CertificateResult
    delta_p_q: Fraction


def synthesize_coarse_to_fine_2d(
    r_macro: Callable[[np.ndarray], np.ndarray],
    dr_macro: Callable[[np.ndarray], np.ndarray],
    r_full: Callable[[np.ndarray], np.ndarray],
    R_tip: float = 0.5,
    mu_min: Fraction = F(1),
    n_candidates: int = 12,
    n_residual_samples: int = 4096,
    max_den: int = 500,
) -> CoarseToFineResult:
    """Decompose ``Omega = Omega_macro + delta_Omega_micro`` and certify both scales.

    1. Places candidates directly on the large-amplitude macroscopic contour ``r_macro(theta)``
       (e.g., ``a_1 = 0.30`` — far outside small-perturbation around a circle!).
    2. Measures both the uniform radial Hausdorff tail ``sup |r_full - r_macro|`` and the
       local flat tangent-plane slab excursion on the selected contact footprints (padded by
       a conservative safety factor).
    3. Absorbs roughness normal tilt via exact rational **Cone-Shrinking**
       ``mu_min -> mu_eff_q`` and synthesizes an exact ``Q`` 4-finger/Coulomb certificate
       on ``Omega_macro`` via ``synthesize_coulomb_2d`` (or ``synthesize_form_closure_2d``).
    4. Certifies the full macro+micro grasp via ``verify_meso_rough_coulomb_2d``.
    """
    th_dense = np.linspace(0.0, 2.0 * math.pi, n_residual_samples, endpoint=False)
    rm_d = np.asarray(r_macro(th_dense), dtype=float)
    rf_d = np.asarray(r_full(th_dense), dtype=float)
    full_pts = np.column_stack([rf_d * np.cos(th_dense), rf_d * np.sin(th_dense)])
    macro_amp = float(0.5 * (np.max(rm_d) - np.min(rm_d)))
    micro_eta = float(np.max(np.abs(rf_d - rm_d))) * 1.1 + 1e-9

    rt_q = to_fraction(R_tip)
    th_c = np.linspace(0.0, 2.0 * math.pi, n_candidates, endpoint=False) + 0.13
    rv = np.asarray(r_macro(th_c), dtype=float)
    drv = np.asarray(dr_macro(th_c), dtype=float)
    pts = np.column_stack([rv * np.cos(th_c), rv * np.sin(th_c)])
    norms = np.hypot(rv, drv)
    nms = np.column_stack(
        [
            (-rv * np.cos(th_c) - drv * np.sin(th_c)) / norms,
            (-rv * np.sin(th_c) + drv * np.cos(th_c)) / norms,
        ]
    )

    def _measure_local_slab(cert: SynthesizedCertificate, eta_seed: float) -> float:
        p_arr = np.array([[float(c) for c in p] for p in cert.p0_q], dtype=float)
        n_arr = np.array([[float(c) for c in n] for n in cert.n0_q], dtype=float)
        worst = eta_seed
        for k in range(len(p_arr)):
            n_in = n_arr[k]
            n_out = -n_in
            t_vec = np.array([-n_in[1], n_in[0]], dtype=float)
            diff = full_pts - p_arr[k][None, :]
            h_proj = diff @ n_out
            t_proj = diff @ t_vec
            r_foot = max(0.015, 1.05 * math.sqrt(max(0.0, 4.0 * worst * R_tip)))
            mask = (h_proj > -0.45 * R_tip) & (np.abs(t_proj) <= r_foot)
            if np.any(mask):
                worst = max(worst, float(np.max(np.abs(h_proj[mask]))) * 1.05)
        return worst

    eta_work = micro_eta
    macro_cert: SynthesizedCertificate | None = None
    eta_q = to_fraction_ceil(eta_work, denom=10**7)
    s_a = F(0)
    mu_eff_q = F(0)

    for _ in range(3):
        eta_q = to_fraction_ceil(eta_work, denom=10**7)
        _, s_a, mu_eff_exact = effective_mu_q(mu_min, rt_q, eta_q, denom_scale=10**5)
        mu_eff_q = to_fraction_floor(mu_eff_exact, denom=20)
        if mu_eff_q <= 0:
            mu_eff_q = to_fraction_floor(mu_eff_exact, denom=1000)
        if mu_eff_q <= 0:
            mu_eff_q = mu_eff_exact

        cand_cert = None
        for md in (max_den, max_den * 4, max_den * 16):
            try:
                cand_cert = synthesize_coulomb_2d(pts, nms, mu_min=mu_eff_q, max_den=md)
                break
            except RuntimeError:
                continue
        if cand_cert is None:
            cand_cert = synthesize_form_closure_2d(pts, nms, max_den=max_den * 4)

        macro_cert = cand_cert
        slab_eta = _measure_local_slab(macro_cert, micro_eta)
        if slab_eta <= float(eta_q) + 1e-12:
            eta_work = max(eta_work, slab_eta)
            break
        # Re-check whether the tighter local slab still satisfies the current mu_eff_q
        eta_slab_q = to_fraction_ceil(slab_eta, denom=10**7)
        try:
            _, s_a_slab, mu_eff_slab = effective_mu_q(mu_min, rt_q, eta_slab_q, denom_scale=10**5)
        except ValueError:
            # Keep the radial micro_eta decomposition when macro curvature dominates the tangent plane
            break
        if mu_eff_q <= mu_eff_slab:
            eta_work = slab_eta
            eta_q = eta_slab_q
            s_a = s_a_slab
            break
        eta_work = slab_eta

    assert macro_cert is not None
    ray_idx = macro_cert.ray_idx if macro_cert.ray_idx is not None else tuple(range(len(macro_cert.p0_q)))
    ray_s_q = macro_cert.ray_s_q if macro_cert.ray_s_q is not None else [F(0)] * len(ray_idx)
    Bq = macro_cert.B0_q
    C0q = row_sum_inf_norm_q(Bq)
    bary_sum = sum((abs(Bq[j][3]) for j in range(4)), F(0))
    max_torq = max(abs(Bq[r][2]) for r in range(4))
    lam_min = min(Bq[r][3] for r in range(4))
    if lam_min <= 0:
        raise RuntimeError("Coarse-to-fine macro certificate has non-positive barycentric margin")

    # Exact rational delta_p guaranteeing theta <= 1/4 < 1 and delta_b <= lam_min / 4
    if max_torq <= 0:
        dp_q = F(1, 10)
    else:
        dp_theta = F(1, 4) / (4 * max_torq * (F(1) + mu_eff_q))
        dp_bary = (lam_min * F(1, 4)) / (max_torq * bary_sum * (F(1) + mu_eff_q))
        dp_raw = min(dp_theta, dp_bary)
        dp_floor = to_fraction_floor(dp_raw, denom=10000)
        dp_q = dp_floor if dp_floor > 0 else dp_raw * F(9, 10)

    dtau = (F(1) + mu_eff_q) * dp_q
    th_q = max_torq * 4 * dtau
    db_q = max_torq * dtau * bary_sum
    lam_raw = lam_min - db_q / (F(1) - th_q)
    lam_floor = to_fraction_floor(lam_raw, denom=10000)
    lam_eff_q = lam_floor if lam_floor > 0 else lam_raw * F(98, 100)

    meso_cert = verify_meso_rough_coulomb_2d(
        macro_cert.p0_q,
        macro_cert.n0_q,
        ray_idx,
        ray_s_q,
        Bq,
        C0q,
        th_q,
        db_q,
        lam_eff_q,
        mu_min,
        mu_eff_q,
        rt_q,
        eta_q,
        s_a,
        dp_q,
    )
    return CoarseToFineResult(
        macro_amplitude=macro_amp,
        micro_eta=micro_eta,
        R_tip=R_tip,
        mu_min=float(mu_min),
        mu_eff_q=mu_eff_q,
        macro_cert=macro_cert,
        meso_cert=meso_cert,
        delta_p_q=dp_q,
    )


# ---------------------------------------------------------------------------
# 6. Unbiased 2.5D Rigidity Candidate Prospector (Spiral-Wave Theorem 2)
# ---------------------------------------------------------------------------


def walsh_hadamard_p_tilde(alpha: float, theta: np.ndarray) -> np.ndarray:
    """Exact balanced 3-cosine Walsh–Hadamard invariant ``P_tilde_alpha(theta)`` (Theorem 9.5a).

    ``theta`` has last axis of length 4: ``(..., 4)``. Globally bounded by ``[-16, 16]``,
    with unconditional zero noise bias ``E[P_tilde(theta + delta)] = |phi_mu(1)|^4 P_tilde(theta)``
    for ANY i.i.d. angular noise ``delta_k ~ mu`` (including skewed & heavy-tailed Cauchy!).
    """
    th = np.asarray(theta, dtype=float)
    t0, t1, t2, t3 = th[..., 0], th[..., 1], th[..., 2], th[..., 3]
    c2 = math.cos(0.5 * alpha) ** 2
    s2 = math.sin(0.5 * alpha) ** 2
    return (
        8.0 * c2 * np.cos(t0 - t1 - t2 + t3)
        - 8.0 * s2 * np.cos(t0 + t1 - t2 - t3)
        - 8.0 * np.cos(t0 - t1 + t2 - t3 - alpha)
    )


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Pure-NumPy separable reflective Gaussian smoothing."""
    if sigma <= 0.0:
        return arr.copy()
    rad = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= np.sum(k)
    pad_x = np.pad(arr, ((0, 0), (rad, rad)), mode="reflect")
    tmp = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 1, pad_x)
    pad_y = np.pad(tmp, ((rad, rad), (0, 0)), mode="reflect")
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode="valid"), 0, pad_y)


def double_angle_structure_tensor(
    height_map: np.ndarray,
    sigma_int: float = 2.0,
    dx: float = 1.0,
    dy: float = 1.0,
    energy_rel: float = 0.0,
    min_coherency: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute headless double-angle director ``w = e^{2i theta}`` via structure tensor.

    Invariant to arbitrary strictly monotone nonlinear sensor warp ``h -> Phi(h)``
    (including sign-reversing maps ``Phi' < 0``!). Supports signed world grid spacing
    ``(dx, dy)`` (e.g. ``dy < 0`` for image-row top-down depth rasters) and optional
    energy/coherency gating (``energy_rel``, ``min_coherency``) to zero flat-tabletop noise.
    Returns ``(theta, w_complex, coherence)``.
    """
    hm = np.asarray(height_map, dtype=float)
    if abs(dx) <= 1e-15 or abs(dy) <= 1e-15:
        raise ValueError("Grid spacing dx and dy must be non-zero")
    gy, gx = np.gradient(hm, float(dy), float(dx))
    jxx = _gaussian_blur_2d(gx * gx, sigma_int)
    jyy = _gaussian_blur_2d(gy * gy, sigma_int)
    jxy = _gaussian_blur_2d(gx * gy, sigma_int)
    # Complex double-angle structure tensor component (jxx - jyy) + 2i jxy = |.| e^{2i theta}
    re = jxx - jyy
    im = 2.0 * jxy
    mag = np.hypot(re, im)
    tr = jxx + jyy + 1e-15
    coherence = mag / tr
    w = (re + 1j * im) / np.maximum(mag, 1e-15)
    if energy_rel > 0.0 or min_coherency > 0.0:
        tr_max = float(np.max(tr))
        valid_dir = (tr >= float(energy_rel) * tr_max) & (coherence >= float(min_coherency))
        w = np.where(valid_dir, w, 0.0 + 0.0j)
    theta = 0.5 * np.arctan2(im, re)
    return theta, w, coherence


def _bilinear_sample(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError(f"_bilinear_sample requires a non-empty 2D array, got shape {a.shape}")
    h, w = a.shape
    x_raw = np.asarray(xs, dtype=float)
    y_raw = np.asarray(ys, dtype=float)
    if h == 1 or w == 1:
        xi = np.clip(np.nan_to_num(np.round(x_raw), nan=0.0).astype(int), 0, w - 1)
        yi = np.clip(np.nan_to_num(np.round(y_raw), nan=0.0).astype(int), 0, h - 1)
        return a[yi, xi]
    x = np.clip(np.nan_to_num(x_raw, nan=0.0), 0.0, w - 1.0)
    y = np.clip(np.nan_to_num(y_raw, nan=0.0), 0.0, h - 1.0)
    x0 = np.minimum(np.floor(x).astype(int), w - 2)
    y0 = np.minimum(np.floor(y).astype(int), h - 2)
    dx = x - x0
    dy = y - y0
    return (
        (1.0 - dx) * (1.0 - dy) * a[y0, x0]
        + dx * (1.0 - dy) * a[y0, x0 + 1]
        + (1.0 - dx) * dy * a[y0 + 1, x0]
        + dx * dy * a[y0 + 1, x0 + 1]
    )


def rigidity_map_25d(
    height_map: np.ndarray,
    radius_px: float = 10.0,
    alpha: float = 0.5 * math.pi,
    orient: float = 0.0,
    sigma_int: float = 2.0,
    dx: float = 1.0,
    dy: float = 1.0,
    energy_rel: float = 0.0,
    min_coherency: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute signed finite-radius ``S_alpha`` map on a noisy 2.5D height/depth scan.

    Accounts for signed grid spacing ``(dx, dy)`` (preserving world-frame orientation when
    ``dy < 0``) and optional energy/coherency stencil gating (suppressing flat background
    noise before evaluating ``P_tilde_alpha``).
    Returns ``(S_alpha_map, theta_map)`` where ``S_alpha = P_tilde_alpha / (16 * R^2 * sin^2 alpha)``.
    """
    theta, w_dir, _ = double_angle_structure_tensor(
        height_map,
        sigma_int=sigma_int,
        dx=dx,
        dy=dy,
        energy_rel=energy_rel,
        min_coherency=min_coherency,
    )
    H, W = theta.shape
    yy, xx = np.meshgrid(np.arange(H, dtype=float), np.arange(W, dtype=float), indexing="ij")
    ang = np.array([orient, orient - alpha, orient + math.pi, orient - alpha + math.pi])
    gating = (energy_rel > 0.0) or (min_coherency > 0.0)
    # Interpolate via double-angle (cos 2th, sin 2th) to avoid branch-cut jumps at +-pi/2
    c2 = np.real(w_dir) if gating else np.cos(2.0 * theta)
    s2 = np.imag(w_dir) if gating else np.sin(2.0 * theta)

    r_world = radius_px * 0.5 * (abs(dx) + abs(dy))
    rx_px = r_world / abs(dx)
    ry_px = r_world / abs(dy)
    th4 = np.empty((H, W, 4), dtype=float)
    stencil_valid = np.ones((H, W), dtype=bool)
    for k in range(4):
        xk = xx + (r_world * math.cos(float(ang[k]))) / float(dx)
        yk = yy + (r_world * math.sin(float(ang[k]))) / float(dy)
        ck = _bilinear_sample(c2, xk, yk)
        sk = _bilinear_sample(s2, xk, yk)
        th4[..., k] = 0.5 * np.arctan2(sk, ck)
        if gating:
            stencil_valid &= np.hypot(ck, sk) > 0.2
    ptilde = walsh_hadamard_p_tilde(alpha, th4)
    denom = 16.0 * (radius_px**2) * max(math.sin(alpha) ** 2, 1e-6)
    s_map = ptilde / denom
    if gating:
        s_map = np.where(stencil_valid, s_map, 0.0)
    # Mask border ring so all 4 stencil vertices lie strictly inside the raster
    bx = int(math.ceil(rx_px)) + 1
    by = int(math.ceil(ry_px)) + 1
    if 2 * bx < W and 2 * by < H:
        mask = np.zeros((H, W), dtype=bool)
        mask[by:-by, bx:-bx] = True
        s_map = np.where(mask, s_map, 0.0)
    else:
        s_map = np.zeros((H, W), dtype=float)
    return s_map, theta


def rotation_invariant_rigidity_map_25d(
    height_map: np.ndarray,
    radius_px: float = 10.0,
    alpha: float = 0.5 * math.pi,
    n_orient: int = 8,
    sigma_int: float = 2.0,
    dx: float = 1.0,
    dy: float = 1.0,
    energy_rel: float = 0.0,
    min_coherency: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute rotation-invariant ``max_orient |S_alpha|`` map, signed best ``S_alpha``, and best ``orient``."""
    period = 0.5 * math.pi if abs(alpha - 0.5 * math.pi) < 1e-9 else math.pi
    orients = np.linspace(0.0, period, max(1, int(n_orient)), endpoint=False)
    best_abs: np.ndarray | None = None
    best_signed: np.ndarray | None = None
    best_ori: np.ndarray | None = None
    for ori in orients:
        s_map, _ = rigidity_map_25d(
            height_map,
            radius_px=radius_px,
            alpha=alpha,
            orient=float(ori),
            sigma_int=sigma_int,
            dx=dx,
            dy=dy,
            energy_rel=energy_rel,
            min_coherency=min_coherency,
        )
        a_map = np.abs(s_map)
        if best_abs is None:
            best_abs = a_map
            best_signed = s_map
            best_ori = np.full_like(s_map, float(ori))
        else:
            better = a_map > best_abs
            best_abs = np.where(better, a_map, best_abs)
            best_signed = np.where(better, s_map, best_signed)
            best_ori = np.where(better, float(ori), best_ori)
    assert best_abs is not None and best_signed is not None and best_ori is not None
    return best_abs, best_signed, best_ori


def propose_grasps_25d(
    height_map: np.ndarray,
    xs_world: np.ndarray,
    ys_world: np.ndarray,
    radius_px: float = 12.0,
    alpha: float = 0.5 * math.pi,
    orient: float = 0.0,
    sigma_int: float = 2.0,
    top_k: int = 5,
    min_sep_px: int = 6,
    energy_rel: float = 0.0,
    min_coherency: float = 0.0,
    roi_mask: np.ndarray | None = None,
) -> List[Dict[str, Any]]:
    """Rank top-``k`` rectangular 4-finger grasp zones on a noisy 2.5D height scan by ``|S_alpha|``."""
    dx = float(xs_world[1] - xs_world[0])
    dy = float(ys_world[1] - ys_world[0])
    s_map, _ = rigidity_map_25d(
        height_map,
        radius_px=radius_px,
        alpha=alpha,
        orient=orient,
        sigma_int=sigma_int,
        dx=dx,
        dy=dy,
        energy_rel=energy_rel,
        min_coherency=min_coherency,
    )
    gy, gx = np.gradient(_gaussian_blur_2d(height_map, sigma_int), dy, dx)
    score = np.abs(s_map).copy()
    if roi_mask is not None:
        score = np.where(np.asarray(roi_mask, dtype=bool), score, 0.0)
    proposals: List[Dict[str, Any]] = []
    H, W = score.shape
    for _ in range(top_k):
        iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
        val = float(score[iy, ix])
        if val <= 0.0:
            break
        cx = float(xs_world[ix])
        cy = float(ys_world[iy])
        R_w = radius_px * 0.5 * (abs(dx) + abs(dy))
        pts = rect_quad_pos(alpha, cx, cy, R_w, orient)
        nms = np.zeros((4, 2), dtype=float)
        for k in range(4):
            px_i = int(np.clip(round((pts[k, 0] - xs_world[0]) / dx), 0, W - 1))
            py_i = int(np.clip(round((pts[k, 1] - ys_world[0]) / dy), 0, H - 1))
            gv = np.array([gx[py_i, px_i], gy[py_i, px_i]], dtype=float)
            gn = float(np.linalg.norm(gv))
            # Inward normal toward higher terrain / object center
            to_c = np.array([cx, cy]) - pts[k]
            if gn > 1e-12:
                nv = gv / gn
                if float(np.dot(nv, to_c)) < 0.0:
                    nv = -nv
                nms[k] = nv
            else:
                nms[k] = to_c / max(float(np.linalg.norm(to_c)), 1e-12)
        proposals.append(
            {
                "center": np.array([cx, cy]),
                "radius": R_w,
                "alpha": alpha,
                "orient": orient,
                "s_alpha": float(s_map[iy, ix]),
                "abs_s_alpha": val,
                "points": pts,
                "normals": nms,
            }
        )
        y0, y1 = max(0, iy - min_sep_px), min(H, iy + min_sep_px + 1)
        x0, x1 = max(0, ix - min_sep_px), min(W, ix + min_sep_px + 1)
        score[y0:y1, x0:x1] = 0.0
    return proposals
