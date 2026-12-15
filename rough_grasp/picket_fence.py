"""Transverse picket-fence micro-locking and Banach contraction solvers.

Implements:
1. Smooth micro-knurled unit circle geometry (``r(theta) = 1 + a cos(omega theta)``)
   and closed-form Walsh-Hadamard alternating-tilt reference grasp (``PicketGrasp.lean``).
2. IVT/bisection solver for Theorem 4.1 (``solve_knurled_circle_grasp``).
3. Banach fixed-point solver for Theorem 4.2 exact equal-load equilibrium
   (``solve_equilibrium_contraction``).
4. Synchronous 4-jaw square chuck operator ``chuck_op``, Jacobian ``chuck_matrix``,
   trigonometric determinant identity ``chuck_det_trig``, area-preserving quartic
   shears ``boss1_phi`` (from ``Transverse-Picket-Fence-Contraction``, ``det L0 = -64``)
   and ``pyth_shear_phi`` (``(3,4,5)`` exact unit-normal shear, ``det L0 = -64/9``),
   single-step Banach solver ``solve_kinematic_picket_contraction``, and multiscale
   lacunary cascade ``solve_multiscale_weierstrass_chuck``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, List, Sequence, Tuple

import numpy as np

from .core import MatQ, RatLike, to_fraction, wrench_2d


# ---------------------------------------------------------------------------
# Micro-Knurled Unit Circle & Walsh-Hadamard Reference (PicketGrasp.lean)
# ---------------------------------------------------------------------------


def knurl_radius(a: float, omega: float, theta: float | np.ndarray) -> float | np.ndarray:
    return 1.0 + a * np.cos(omega * theta)


def knurl_radius_deriv(a: float, omega: float, theta: float | np.ndarray) -> float | np.ndarray:
    return -a * omega * np.sin(omega * theta)


def knurl_point(a: float, omega: float, theta: float) -> np.ndarray:
    r = float(knurl_radius(a, omega, theta))
    return np.array([r * math.cos(theta), r * math.sin(theta)], dtype=float)


def knurl_normal(a: float, omega: float, theta: float) -> np.ndarray:
    """Exact unit inward normal orthogonal to ``gamma'(theta)``."""
    r = float(knurl_radius(a, omega, theta))
    rp = float(knurl_radius_deriv(a, omega, theta))
    norm = math.hypot(r, rp)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([(-r * c - rp * s) / norm, (-r * s + rp * c) / norm], dtype=float)


def knurl_wrench(a: float, omega: float, theta: float) -> np.ndarray:
    return wrench_2d(knurl_point(a, omega, theta), knurl_normal(a, omega, theta))


def wh_wrench(c0: float = 12.0 / 13.0, s0: float = 5.0 / 13.0) -> np.ndarray:
    """4x3 array of nominal alternating-tilt Walsh-Hadamard wrenches."""
    return np.array(
        [
            [-c0, s0, s0],
            [s0, -c0, -s0],
            [c0, -s0, s0],
            [-s0, c0, -s0],
        ],
        dtype=float,
    )


def wh_inv(c0: float = 12.0 / 13.0, s0: float = 5.0 / 13.0) -> np.ndarray:
    """Closed-form inverse of ``augWrenchMat(whWrench c0 s0)``."""
    delta = c0 * c0 - s0 * s0
    return np.array(
        [
            [-c0 / (2 * delta), -s0 / (2 * delta), 1.0 / (4 * s0), 0.25],
            [-s0 / (2 * delta), -c0 / (2 * delta), -1.0 / (4 * s0), 0.25],
            [c0 / (2 * delta), s0 / (2 * delta), 1.0 / (4 * s0), 0.25],
            [s0 / (2 * delta), c0 / (2 * delta), -1.0 / (4 * s0), 0.25],
        ],
        dtype=float,
    )


def _bisect_root(
    fn: Callable[[float], float], lo: float, hi: float, iters: int = 80
) -> float:
    flo, fhi = fn(lo), fn(hi)
    if flo == 0.0:
        return lo
    if fhi == 0.0:
        return hi
    if flo * fhi > 0:
        raise ValueError(f"Root not bracketed: f({lo})={flo}, f({hi})={fhi}")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = fn(mid)
        if fm == 0.0:
            return mid
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class KnurledGraspSolution:
    a: float
    omega: float
    angles: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    wrenches: np.ndarray
    max_wrench_dev: float
    max_angle_dev: float
    certified_q1: float
    empirical_barycentric: np.ndarray
    theorem_4_1_applies: bool


def solve_knurled_circle_grasp(
    a: float,
    omega: float,
    target_slope: float = 5.0 / 12.0,
) -> KnurledGraspSolution:
    """Find 4 exact alternating-tilt micro-groove contacts on ``r(theta)=1+a cos(omega theta)``.

    Mirrors ``knurled_circle_picket_formClosure`` (general ``omega``) and
    ``knurled_circle_picket_formClosure_mult4`` (when ``omega`` is an integer
    multiple of 4).
    """
    if not (0.0 < a < 1.0):
        raise ValueError("Requires 0 < a < 1")
    if target_slope <= 0.0:
        raise ValueError("Requires target_slope > 0")
    if omega <= 0.0 or a * omega < target_slope * (1.0 + a):
        raise ValueError("Groove slope a*omega is too small to hit target tilt")

    theta_ref = np.array([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi])
    sigma = np.array([1.0, -1.0, 1.0, -1.0])
    is_mult4 = abs(omega - round(omega)) < 1e-12 and int(round(omega)) % 4 == 0

    angles = np.zeros(4, dtype=float)
    for j in range(4):
        tr = float(theta_ref[j])
        sg = float(sigma[j])

        def g(th: float) -> float:
            return float(knurl_radius_deriv(a, omega, th) - sg * target_slope * knurl_radius(a, omega, th))

        if is_mult4:
            u0 = tr
            u1 = tr - sg * (math.pi / (2.0 * omega))
            lo, hi = (u0, u1) if u0 <= u1 else (u1, u0)
        else:
            k = math.floor(omega * tr / (2.0 * math.pi))
            if sg > 0:
                lo = (2.0 * math.pi * k + math.pi) / omega
                hi = (2.0 * math.pi * k + 1.5 * math.pi) / omega
            else:
                lo = (2.0 * math.pi * k) / omega
                hi = (2.0 * math.pi * k + 0.5 * math.pi) / omega
        angles[j] = _bisect_root(g, lo, hi)

    points = np.array([knurl_point(a, omega, float(th)) for th in angles])
    normals = np.array([knurl_normal(a, omega, float(th)) for th in angles])
    wrenches = np.array([knurl_wrench(a, omega, float(th)) for th in angles])

    c0 = 1.0 / math.hypot(1.0, target_slope)
    s0 = target_slope * c0
    w_ref = wh_wrench(c0, s0)
    max_w_dev = float(np.max(np.abs(wrenches - w_ref)))
    max_a_dev = float(np.max(np.abs(angles - theta_ref)))

    aug = np.vstack([wrenches.T, np.ones(4)])
    bary = np.linalg.solve(aug, np.array([0.0, 0.0, 0.0, 1.0]))

    applies = (
        abs(target_slope - 5.0 / 12.0) < 1e-12
        and a <= 0.01
        and a * omega >= 1.0
        and (omega >= 1600.0 or (is_mult4 and omega >= 400.0))
    )
    cert_q1 = 35.0 / 1024.0 if applies else 0.0

    return KnurledGraspSolution(
        a=a,
        omega=omega,
        angles=angles,
        points=points,
        normals=normals,
        wrenches=wrenches,
        max_wrench_dev=max_w_dev,
        max_angle_dev=max_a_dev,
        certified_q1=cert_q1,
        empirical_barycentric=bary,
        theorem_4_1_applies=applies,
    )


# ---------------------------------------------------------------------------
# Theorem 4.2: Banach Contraction for Exact Equal-Load Equilibrium
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractionResult:
    s_star: np.ndarray
    residuals: List[float]
    step_norms: List[float]
    C_inv: float
    rho_bound: float
    contraction_const: float
    certified: bool
    converged: bool


def solve_equilibrium_contraction(
    w_curves: Sequence[Callable[[float], np.ndarray]],
    w0: np.ndarray,
    u: np.ndarray,
    g: np.ndarray,
    target: float,
    h: float,
    eta: float | None = None,
    lam: float | None = None,
    max_iter: int = 80,
    tol: float = 1e-14,
) -> ContractionResult:
    """Banach fixed-point iteration mirroring ``picket_equilibrium_contraction``.

    Solves ``sum_k w_k(s_k) = 0`` (in ``R^3``) and ``sum_k g_k w_k(s_k)_2 = target``.
    """
    w0 = np.asarray(w0, dtype=float)
    u = np.asarray(u, dtype=float)
    g = np.asarray(g, dtype=float)
    J = np.zeros((4, 4), dtype=float)
    J[:3, :] = u.T
    J[3, :] = g * u[:, 2]
    J_inv = np.linalg.inv(J)
    C_J = float(np.max(np.sum(np.abs(J_inv), axis=1)))

    def eval_E(s: np.ndarray) -> np.ndarray:
        return np.array(
            [w_curves[k](float(s[k])) - w0[k] - s[k] * u[k] for k in range(4)],
            dtype=float,
        )

    def eval_FE(E: np.ndarray) -> np.ndarray:
        return np.array(
            [
                np.sum(E[:, 0]),
                np.sum(E[:, 1]),
                np.sum(E[:, 2]),
                np.sum(g * E[:, 2]),
            ],
            dtype=float,
        )

    def eval_res(s: np.ndarray) -> np.ndarray:
        ws = np.array([w_curves[k](float(s[k])) for k in range(4)], dtype=float)
        return np.array(
            [
                np.sum(ws[:, 0]),
                np.sum(ws[:, 1]),
                np.sum(ws[:, 2]),
                np.sum(g * ws[:, 2]) - target,
            ],
            dtype=float,
        )

    if eta is None:
        eta = float(np.max(np.abs(eval_E(np.zeros(4)))))
    if lam is None:
        # Estimate Lipschitz constant of E_k on [-h, h]
        grid = np.linspace(-h, h, 41)
        lam_est = 0.0
        for k in range(4):
            vals = np.array([w_curves[k](float(t)) - w0[k] - t * u[k] for t in grid])
            diffs = np.max(np.abs(np.diff(vals, axis=0)), axis=1) / np.diff(grid)
            lam_est = max(lam_est, float(np.max(diffs)))
        lam = lam_est

    nominal_eq_err = float(np.max(np.abs(np.sum(w0, axis=0))))
    nominal_gauge_err = abs(float(np.sum(g * w0[:, 2])) - float(target))
    nominal_ok = (nominal_eq_err <= 1e-9) and (nominal_gauge_err <= 1e-9)
    rho = 8.0 * C_J * eta
    contr = 4.0 * C_J * lam

    s = np.zeros(4, dtype=float)
    residuals = [float(np.max(np.abs(eval_res(s))))]
    steps: List[float] = []
    for _ in range(max_iter):
        s_next = -J_inv @ eval_FE(eval_E(s))
        step = float(np.max(np.abs(s_next - s)))
        steps.append(step)
        s = s_next
        res = float(np.max(np.abs(eval_res(s))))
        residuals.append(res)
        if step <= tol and res <= tol:
            break

    converged = bool(residuals[-1] <= max(tol * 100, 1e-11))
    certified = bool(
        nominal_ok
        and np.all(np.abs(g) <= 1.0 + 1e-15)
        and contr <= 0.5
        and rho <= h
        and converged
    )

    return ContractionResult(
        s_star=s,
        residuals=residuals,
        step_norms=steps,
        C_inv=C_J,
        rho_bound=rho,
        contraction_const=contr,
        certified=certified,
        converged=converged,
    )


# ---------------------------------------------------------------------------
# Synchronous 4-Jaw Square Chuck & Area-Preserving Quartic Shears
# (ported from Transverse-Picket-Fence-Contraction & KinematicPicketGrasp.lean)
# ---------------------------------------------------------------------------


def chuck_op(P: np.ndarray) -> np.ndarray:
    """Linear square-formation constraint operator ``F : (R^2)^4 -> R^4``."""
    P = np.asarray(P, dtype=float)
    return np.array(
        [
            P[0, 0] - P[1, 0] + P[2, 0] - P[3, 0],
            P[0, 1] - P[1, 1] + P[2, 1] - P[3, 1],
            (P[3, 0] - P[0, 0]) + (P[1, 1] - P[0, 1]),
            (P[3, 1] - P[0, 1]) - (P[1, 0] - P[0, 0]),
        ],
        dtype=float,
    )


def chuck_matrix(u: np.ndarray) -> np.ndarray:
    """``4 x 4`` kinematic Jacobian matrix ``L(u_0, u_1, u_2, u_3)``."""
    u = np.asarray(u, dtype=float)
    return np.array(
        [
            [u[0, 0], -u[1, 0], u[2, 0], -u[3, 0]],
            [u[0, 1], -u[1, 1], u[2, 1], -u[3, 1]],
            [-u[0, 0] - u[0, 1], u[1, 1], 0.0, u[3, 0]],
            [u[0, 0] - u[0, 1], -u[1, 0], 0.0, u[3, 1]],
        ],
        dtype=float,
    )


def chuck_matrix_q(u: Sequence[Sequence[RatLike]]) -> MatQ:
    """Exact rational ``4 x 4`` square-chuck Jacobian matrix."""
    uq = [[to_fraction(v) for v in vec] for vec in u]
    return [
        [uq[0][0], -uq[1][0], uq[2][0], -uq[3][0]],
        [uq[0][1], -uq[1][1], uq[2][1], -uq[3][1]],
        [-uq[0][0] - uq[0][1], uq[1][1], Fraction(0, 1), uq[3][0]],
        [uq[0][0] - uq[0][1], -uq[1][0], Fraction(0, 1), uq[3][1]],
    ]


def chuck_det_trig(r: Sequence[float], alpha: Sequence[float]) -> float:
    """Exact trigonometric identity ``det L(r_k e_r(alpha_k))`` (Prop. 1.2)."""
    prod = r[0] * r[1] * r[2] * r[3]
    return prod * (
        math.sin(alpha[0] - alpha[2]) * math.sin(alpha[1] - alpha[3])
        + math.sin(alpha[0] + alpha[2] - alpha[1] - alpha[3])
    )


def _quartic_shear(p: np.ndarray, c1: float, c2: float) -> np.ndarray:
    x, y = p[..., 0], p[..., 1]
    u = x + c1 * (y**4 - y**2)
    v = y + c2 * (u**4 - u**2)
    return np.stack([u, v], axis=-1)


def _quartic_shear_inv(q: np.ndarray, c1: float, c2: float) -> np.ndarray:
    u, v = q[..., 0], q[..., 1]
    y = v - c2 * (u**4 - u**2)
    x = u - c1 * (y**4 - y**2)
    return np.stack([x, y], axis=-1)


def _quartic_shear_jac(p: np.ndarray, c1: float, c2: float) -> np.ndarray:
    x, y = float(p[0]), float(p[1])
    u = x + c1 * (y**4 - y**2)
    dudy = c1 * (4.0 * y**3 - 2.0 * y)
    dvdu = c2 * (4.0 * u**3 - 2.0 * u)
    return np.array(
        [
            [1.0, dudy],
            [dvdu, 1.0 + dvdu * dudy],
        ],
        dtype=float,
    )


def boss1_phi(p: np.ndarray) -> np.ndarray:
    """Area-preserving quartic shear ``Phi_B1`` (``c1=4, c2=1``, ``det L0 = -64``)."""
    return _quartic_shear(np.asarray(p, dtype=float), 4.0, 1.0)


def boss1_phi_inv(q: np.ndarray) -> np.ndarray:
    return _quartic_shear_inv(np.asarray(q, dtype=float), 4.0, 1.0)


def boss1_dphi(p: np.ndarray) -> np.ndarray:
    return _quartic_shear_jac(np.asarray(p, dtype=float), 4.0, 1.0)


def pyth_shear_phi(p: np.ndarray) -> np.ndarray:
    """Pythagorean ``(3,4,5)`` quartic shear (``c1=c2=2/3``, ``det L0 = -64/9``).

    Fixes the 4 unit-square vertices ``(1,0),(0,1),(-1,0),(0,-1)`` with exact
    radial tangents ``(1, 4/3), (4/3, 1), (-1, 4/3), (4/3, -1)`` whose exact
    orthogonal inward unit normals are ``(-4/5, 3/5), (3/5, -4/5), (4/5, 3/5), (3/5, 4/5)``.
    """
    return _quartic_shear(np.asarray(p, dtype=float), 2.0 / 3.0, 2.0 / 3.0)


def pyth_shear_phi_inv(q: np.ndarray) -> np.ndarray:
    return _quartic_shear_inv(np.asarray(q, dtype=float), 2.0 / 3.0, 2.0 / 3.0)


def pyth_shear_dphi(p: np.ndarray) -> np.ndarray:
    return _quartic_shear_jac(np.asarray(p, dtype=float), 2.0 / 3.0, 2.0 / 3.0)


def solve_kinematic_picket_contraction(
    Q: np.ndarray,
    u: np.ndarray,
    arcs: Sequence[Callable[[float], np.ndarray]],
    h: float,
    eta: float | None = None,
    lam: float | None = None,
    max_iter: int = 80,
    tol: float = 1e-14,
) -> ContractionResult:
    """Banach fixed-point iteration mirroring ``lemma_kinematic_picket_contraction``.

    Finds the unique ``s* in [-rho, rho]^4`` solving ``chuck_op(arcs(s*)) = 0``.
    """
    Q = np.asarray(Q, dtype=float)
    u = np.asarray(u, dtype=float)
    L = chuck_matrix(u)
    L_inv = np.linalg.inv(L)
    C_L = float(np.max(np.sum(np.abs(L_inv), axis=1)))

    def eval_E(s: np.ndarray) -> np.ndarray:
        return np.array([arcs[k](float(s[k])) - Q[k] - s[k] * u[k] for k in range(4)], dtype=float)

    def eval_P(s: np.ndarray) -> np.ndarray:
        return np.array([arcs[k](float(s[k])) for k in range(4)], dtype=float)

    if eta is None:
        eta = float(np.max(np.abs(eval_E(np.zeros(4)))))
    if lam is None:
        grid = np.linspace(-h, h, 41)
        lam_est = 0.0
        for k in range(4):
            vals = np.array([arcs[k](float(t)) - Q[k] - t * u[k] for t in grid])
            diffs = np.max(np.abs(np.diff(vals, axis=0)), axis=1) / np.diff(grid)
            lam_est = max(lam_est, float(np.max(diffs)))
        lam = lam_est

    rho = 8.0 * C_L * eta
    contr = 4.0 * C_L * lam
    certified = bool(contr <= 0.5 and rho <= h)

    s = np.zeros(4, dtype=float)
    residuals = [float(np.max(np.abs(chuck_op(eval_P(s)))))]
    steps: List[float] = []
    for _ in range(max_iter):
        s_next = -L_inv @ chuck_op(eval_E(s))
        step = float(np.max(np.abs(s_next - s)))
        steps.append(step)
        s = s_next
        res = float(np.max(np.abs(chuck_op(eval_P(s)))))
        residuals.append(res)
        if step <= tol and res <= tol:
            break

    return ContractionResult(
        s_star=s,
        residuals=residuals,
        step_norms=steps,
        C_inv=C_L,
        rho_bound=rho,
        contraction_const=contr,
        certified=certified,
        converged=residuals[-1] <= max(tol * 100, 1e-11),
    )


@dataclass(frozen=True)
class MultiscaleLevelResult:
    level: int
    amplitude: float
    frequency: int
    thetas: np.ndarray
    radii: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    residual_inf: float
    side_length: float
    barycentric: np.ndarray
    contraction: ContractionResult


def solve_multiscale_weierstrass_chuck(
    phi: Callable[[np.ndarray], np.ndarray],
    dphi: Callable[[np.ndarray], np.ndarray],
    amplitudes: Sequence[float],
    frequencies: Sequence[int],
    flank_signs: Sequence[int] = (1, -1, -1, 1),
    phases: Sequence[float] | None = None,
) -> List[MultiscaleLevelResult]:
    """Run the Boss #1 radial picket-fence cascade ``Q^(0) -> Q^(1) -> ... -> Q^(N)``.

    At each scale ``n``, adds ``a_n cos(omega_n theta + phase_n)`` to the polar
    radius ``r_{n-1}(theta)``. For each vertex ``k in {0,1,2,3}``, locates the
    nearest monotone tooth flank near ``theta_k^(n-1)`` with chosen slope sign
    ``flank_signs[k] in {+1, -1}`` (matching alternating form-closure flank
    normals), reparameterizes the arc by the radial displacement ``s_k`` across
    that flank, and applies ``solve_kinematic_picket_contraction``.
    """
    n_levels = len(amplitudes)
    if phases is None:
        phases = [0.0] * n_levels

    thetas = np.array([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], dtype=float)
    radii = np.ones(4, dtype=float)
    Q = np.array(
        [phi(radii[k] * np.array([math.cos(thetas[k]), math.sin(thetas[k])])) for k in range(4)],
        dtype=float,
    )

    results: List[MultiscaleLevelResult] = []
    for lvl in range(n_levels):
        a_n = float(amplitudes[lvl])
        w_n = int(frequencies[lvl])
        ph_n = float(phases[lvl])

        def r_prev(th: float, _lvl: int = lvl) -> float:
            val = 1.0
            for j in range(_lvl):
                val += float(amplitudes[j]) * math.cos(float(frequencies[j]) * th + float(phases[j]))
            return val

        def r_curr(th: float, _lvl: int = lvl) -> float:
            val = 1.0
            for j in range(_lvl + 1):
                val += float(amplitudes[j]) * math.cos(float(frequencies[j]) * th + float(phases[j]))
            return val

        def r_curr_deriv(th: float, _lvl: int = lvl) -> float:
            val = 0.0
            for j in range(_lvl + 1):
                val -= float(amplitudes[j]) * float(frequencies[j]) * math.sin(
                    float(frequencies[j]) * th + float(phases[j])
                )
            return val

        # Tangent u_k = dPhi_{r_k e_r(th_k)}(e_r(th_k))
        u = np.zeros((4, 2), dtype=float)
        # Bracket a rising (sin < 0) or falling (sin > 0) tooth flank closest to theta_k
        flank_centers = np.zeros(4, dtype=float)
        half_span = 0.44 * math.pi / w_n  # strictly inside monotone half-wave
        margins: List[float] = []
        for k in range(4):
            er = np.array([math.cos(thetas[k]), math.sin(thetas[k])])
            u[k] = dphi(radii[k] * er) @ er
            # For cos(w_n * th + ph_n) = 0 with slope -a_n w_n sin(w_n th + ph_n):
            # sign = +1 => dr/dth > 0 => sin = -1 => w_n th + ph_n = 3pi/2 + 2pi m
            # sign = -1 => dr/dth < 0 => sin = +1 => w_n th + ph_n =  pi/2 + 2pi m
            target_phase = 1.5 * math.pi if flank_signs[k] > 0 else 0.5 * math.pi
            m = round((w_n * thetas[k] + ph_n - target_phase) / (2.0 * math.pi))
            th_c = (target_phase + 2.0 * math.pi * m - ph_n) / w_n
            flank_centers[k] = th_c
            v_lo = r_curr(th_c - half_span)
            v_hi = r_curr(th_c + half_span)
            lo_v, hi_v = (v_lo, v_hi) if v_lo <= v_hi else (v_hi, v_lo)
            margin_k = min(hi_v - float(radii[k]), float(radii[k]) - lo_v)
            if margin_k <= 0:
                raise ValueError(
                    f"Level {lvl + 1} tooth {k} does not bracket r_prev={radii[k]:.6f}; "
                    f"increase frequency omega_{lvl + 1} for lacunarity (a_n * omega_n >> M_{{n-1}})."
                )
            margins.append(margin_k)

        h = 0.85 * min(margins)

        def make_arc(k: int) -> Callable[[float], np.ndarray]:
            th_c = float(flank_centers[k])
            r_target_0 = float(radii[k])
            lo_th = th_c - half_span
            hi_th = th_c + half_span

            def arc(s: float) -> np.ndarray:
                target_r = r_target_0 + s
                th_star = _bisect_root(lambda t: r_curr(t) - target_r, lo_th, hi_th, iters=70)
                er = np.array([math.cos(th_star), math.sin(th_star)])
                return phi(target_r * er)

            return arc

        arcs = [make_arc(k) for k in range(4)]
        contr = solve_kinematic_picket_contraction(Q, u, arcs, h=h)

        new_thetas = np.zeros(4, dtype=float)
        new_radii = np.zeros(4, dtype=float)
        new_pts = np.zeros((4, 2), dtype=float)
        new_normals = np.zeros((4, 2), dtype=float)
        for k in range(4):
            th_c = float(flank_centers[k])
            target_r = float(radii[k] + contr.s_star[k])
            th_star = _bisect_root(
                lambda t: r_curr(t) - target_r, th_c - half_span, th_c + half_span, iters=70
            )
            new_thetas[k] = th_star
            new_radii[k] = target_r
            er = np.array([math.cos(th_star), math.sin(th_star)])
            et = np.array([-math.sin(th_star), math.cos(th_star)])
            new_pts[k] = phi(target_r * er)
            # Curve tangent gamma'(theta) = dPhi(r' e_r + r e_theta)
            gam_p = dphi(target_r * er) @ (r_curr_deriv(th_star) * er + target_r * et)
            # Inward normal = left rotation (-gam_p.y, gam_p.x) / ||gam_p||
            n_in = np.array([-gam_p[1], gam_p[0]], dtype=float)
            n_in /= np.linalg.norm(n_in)
            new_normals[k] = n_in

        wrenches = np.array([wrench_2d(new_pts[k], new_normals[k]) for k in range(4)])
        aug = np.vstack([wrenches.T, np.ones(4)])
        try:
            bary = np.linalg.solve(aug, np.array([0.0, 0.0, 0.0, 1.0]))
        except np.linalg.LinAlgError:
            bary = np.full(4, np.nan)

        side = float(np.linalg.norm(new_pts[1] - new_pts[0]))
        res_inf = float(np.max(np.abs(chuck_op(new_pts))))
        results.append(
            MultiscaleLevelResult(
                level=lvl + 1,
                amplitude=a_n,
                frequency=w_n,
                thetas=new_thetas,
                radii=new_radii,
                points=new_pts,
                normals=new_normals,
                residual_inf=res_inf,
                side_length=side,
                barycentric=bary,
                contraction=contr,
            )
        )
        thetas, radii, Q = new_thetas, new_radii, new_pts

    return results
