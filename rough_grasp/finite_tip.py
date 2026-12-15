"""Finite-radius fingertip geometric low-pass filter and rough-surface simulation.

Mirrors ``GraspCert/FiniteTipFilter.lean``:

* ``outer_bound_of_halfspace``: exact outer radius bound from local supporting
  half-space ``R0 + eta + delta_p^2 / (2 R0)``.
* ``tip_normal_bound``: dimension-independent Law-of-Cosines bound on
  ``||n_eff - n0||_2`` requiring **zero differentiability** on ``dOmega``.
* ``rational_sqrt_upper`` / ``tip_normal_bound_q_witness``: exact integer-``isqrt``
  rational upper bounds certifying ``sqrt(A) <= s_hi`` strictly over ``Q``.
* ``simulate_ball_contact_2d`` / ``simulate_ball_contact_3d``: numerical contact
  simulators dropping a rigid ball of radius ``R_tip`` onto rough / fractal
  surfaces (including lacunary Super-Weierstrass profiles) to compute proximal
  inward contact normals ``n_eff = (p - c) / R_tip``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Tuple

import numpy as np

from .core import RatLike, to_fraction


def outer_bound_of_halfspace(R0: float, eta: float, delta_p: float) -> float:
    """Exact outer radius ``R0 + eta + delta_p^2 / (2 * R0)`` (Lemma in FiniteTipFilter)."""
    if R0 <= 0:
        raise ValueError("R0 must be strictly positive")
    return R0 + eta + (delta_p * delta_p) / (2.0 * R0)


def tip_normal_bound(
    R_tip: float, R0: float, eta: float, beta: float, delta_p: float
) -> float:
    """Exact dimension-independent bound on ``||n_eff - n0||_2`` (Theorem 3.1).

    ``sqrt((2*eta + beta)*(2*R_tip + 2*R0 + beta) / (R_tip * (R0 - eta)))
      + (delta_p + eta + beta) / (R0 - eta)``
    """
    if R_tip <= 0:
        raise ValueError("R_tip must be positive")
    if eta >= R0:
        raise ValueError("Requires eta < R0")
    if eta < 0 or beta < 0 or delta_p < 0:
        raise ValueError("eta, beta, delta_p must be non-negative")
    radicand = (2.0 * eta + beta) * (2.0 * R_tip + 2.0 * R0 + beta) / (R_tip * (R0 - eta))
    return math.sqrt(radicand) + (delta_p + eta + beta) / (R0 - eta)


def rational_sqrt_upper(q: RatLike, denom_scale: int = 10**6) -> Fraction:
    """Return an exact rational ``s_hi >= 0`` proving ``q <= s_hi^2``.

    Uses exact integer ``math.isqrt`` (zero floating-point rounding):
    with ``D = denom_scale``, find the smallest integer ``k >= 0`` such that
    ``q.numerator * D^2 <= k^2 * q.denominator``.
    """
    qq = to_fraction(q)
    if qq < 0:
        raise ValueError("Cannot take square root of negative rational")
    if qq == 0:
        return Fraction(0, 1)
    if denom_scale < 1:
        raise ValueError("denom_scale must be >= 1")
    num_scaled = qq.numerator * denom_scale * denom_scale
    # ceil(num_scaled / qq.denominator)
    quot = (num_scaled + qq.denominator - 1) // qq.denominator
    k = math.isqrt(quot)
    while k * k * qq.denominator < num_scaled:
        k += 1
    out = Fraction(k, denom_scale)
    assert out * out >= qq
    return out


def tip_normal_bound_q_witness(
    R_tip: RatLike,
    R0: RatLike,
    eta: RatLike,
    beta: RatLike,
    delta_p: RatLike,
    denom_scale: int = 10**6,
) -> Tuple[Fraction, Fraction]:
    """Compute exact rational witnesses ``(s_hi, delta_n_hi)`` for Theorem 3.1.

    Guarantees:
      1. ``((2*eta + beta)*(2*R_tip + 2*R0 + beta)) / (R_tip*(R0 - eta)) <= s_hi^2``,
      2. ``tipNormalBound(R_tip, R0, eta, beta, delta_p) <= s_hi + (delta_p+eta+beta)/(R0-eta) == delta_n_hi``.
    """
    rt, r0 = to_fraction(R_tip), to_fraction(R0)
    et, bt, dp = to_fraction(eta), to_fraction(beta), to_fraction(delta_p)
    if rt <= 0 or et >= r0 or et < 0 or bt < 0 or dp < 0:
        raise ValueError("Invalid finite-tip parameters")
    radicand = (2 * et + bt) * (2 * rt + 2 * r0 + bt) / (rt * (r0 - et))
    s_hi = rational_sqrt_upper(radicand, denom_scale=denom_scale)
    delta_n_hi = s_hi + (dp + et + bt) / (r0 - et)
    return s_hi, delta_n_hi


# ---------------------------------------------------------------------------
# Super-Weierstrass Lacunary Fractal Roughness (matches GraspBenchmarks.lean)
# ---------------------------------------------------------------------------


def super_weierstrass(
    t: np.ndarray | float,
    start_k: int = 12,
    n_terms: int = 8,
    base_amp: float = 1.0 / 3.0,
) -> np.ndarray:
    """Evaluate truncated lacunary Super-Weierstrass profile.

    ``W_N(t) = sum_{n=0}^{n_terms-1} base_amp^(n+start_k) * cos(2^((n+start_k)^2) * t)``.

    Note: for ``k = n + start_k <= 7``, evaluates the exact frequency
    ``2^(k^2)``. For ``k >= 8``, ``2^(k^2)`` exceeds IEEE-754 float64 integer
    precision (``> 2^53``), so for numerical plotting and ball-drop testing this
    function substitutes a deterministic high-frequency surrogate
    ``2^((k^2 mod 28) + 14)`` with golden-ratio phase while preserving the exact
    term amplitude ``base_amp^k`` (use ``super_weierstrass_tail_bound`` for the
    exact analytic envelope of the true infinite series).
    """
    arr = np.asarray(t, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    two_pi = 2.0 * math.pi
    for n in range(n_terms):
        k = n + start_k
        amp = base_amp**k
        if k <= 7:
            freq = float(1 << (k * k))
            out = out + amp * np.cos(freq * arr)
        else:
            # Deterministic high-frequency pseudo-phase preserving exact amplitude envelope
            # when 2^(k^2) exceeds float64 integer precision (> 2^53).
            exp_mod = (k * k) % 28 + 14
            freq = float(1 << exp_mod)
            phase = (k * 1.618033988749895) % two_pi
            out = out + amp * np.cos(freq * arr + phase)
    return out


def super_weierstrass_tail_bound(start_k: int = 12, n_terms: int = 0) -> Fraction:
    """Exact geometric envelope ``(3/2) * 3^(-(start_k + n_terms))`` for ``|W(t)|``."""
    return Fraction(3, 2) * Fraction(1, 3) ** (start_k + n_terms)


# ---------------------------------------------------------------------------
# Rigid Spherical Fingertip Contact Simulators (2D and 3D)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BallContactResult:
    """Result of dropping a ball ``B_{R_tip}(c)`` onto a rough surface."""

    contact_point: np.ndarray
    ball_center: np.ndarray
    proximal_normal: np.ndarray  # n_eff = (p - c) / R_tip (unit inward)
    normal_error: float  # ||n_eff - n0||_2
    position_error: float  # ||p - p0||_2
    certified_normal_bound: float
    outer_excess_beta: float
    shell_ok: bool


def simulate_ball_contact_2d(
    p0: np.ndarray,
    n0: np.ndarray,
    R0: float,
    R_tip: float,
    roughness_fn: Callable[[np.ndarray], np.ndarray],
    eta: float,
    lateral_offset: float = 0.0,
    half_width: float | None = None,
    n_samples: int = 4001,
) -> BallContactResult:
    """Drop a circular fingertip of radius ``R_tip`` along ``n0`` onto a rough 2D arc.

    The nominal boundary is the osculating circle of radius ``R0`` centered at
    ``o0 = p0 + R0 * n0`` (so ``p0`` sits at ``angle = 0`` with inward normal ``n0``).
    The rough boundary is parameterized radially around ``o0`` as
    ``r(phi) = R0 + roughness_fn(phi)`` where ``|roughness_fn(phi)| <= eta``.
    """
    p0 = np.asarray(p0, dtype=float)
    n0 = np.asarray(n0, dtype=float)
    n0 = n0 / np.linalg.norm(n0)
    t0 = np.array([-n0[1], n0[0]], dtype=float)
    o0 = p0 + R0 * n0

    if half_width is None:
        half_width = min(0.5, 4.0 * math.sqrt(max(eta, 1e-12) * R_tip) + abs(lateral_offset) + 0.05)

    phi = np.linspace(-half_width / R0, half_width / R0, n_samples)
    delta_r = np.asarray(roughness_fn(phi), dtype=float)
    eta_within_bound = float(np.max(np.abs(delta_r))) <= eta + 1e-12

    radii = R0 + delta_r
    # Outward unit vector from o0 at angle phi: -cos(phi) n0 + sin(phi) t0
    pts = o0[None, :] + radii[:, None] * (
        -np.cos(phi)[:, None] * n0[None, :] + np.sin(phi)[:, None] * t0[None, :]
    )

    # Approach line: c(s) = p0 + lateral_offset * t0 - s * n0 (decreasing s from +inf)
    # Touch occurs at largest s such that ||c(s) - p||_2 = R_tip
    rel = pts - (p0 + lateral_offset * t0)[None, :]
    lat_dist = rel @ t0
    out_coord = -(rel @ n0)  # height along -n0
    mask = np.abs(lat_dist) <= R_tip
    if not np.any(mask):
        raise RuntimeError("Fingertip missed sampled surface patch; increase half_width")

    s_vals = out_coord[mask] + np.sqrt(np.maximum(0.0, R_tip * R_tip - lat_dist[mask] ** 2))
    idx_local = int(np.argmax(s_vals))
    s_star = float(s_vals[idx_local])
    p_hit = pts[mask][idx_local]
    c_star = p0 + lateral_offset * t0 - s_star * n0
    n_eff = (p_hit - c_star) / R_tip
    n_eff = n_eff / np.linalg.norm(n_eff)

    pos_err = float(np.linalg.norm(p_hit - p0))
    norm_err = float(np.linalg.norm(n_eff - n0))
    dist_po = float(np.linalg.norm(p_hit - o0))
    dist_co = float(np.linalg.norm(c_star - o0))
    beta = max(0.0, dist_po - (R0 + eta))
    cert = tip_normal_bound(R_tip, R0, eta, beta, pos_err)
    shell_ok = (
        eta_within_bound
        and abs(float(np.linalg.norm(c_star - p_hit)) - R_tip) <= 1e-9
        and dist_co >= R_tip + R0 - eta - 1e-12
        and dist_po >= R0 - eta - 1e-12
        and dist_po <= R0 + eta + beta + 1e-12
        and norm_err <= cert + 1e-12
    )
    return BallContactResult(
        contact_point=p_hit,
        ball_center=c_star,
        proximal_normal=n_eff,
        normal_error=norm_err,
        position_error=pos_err,
        certified_normal_bound=cert,
        outer_excess_beta=beta,
        shell_ok=shell_ok,
    )


def simulate_ball_contact_3d(
    p0: np.ndarray,
    n0: np.ndarray,
    R0: float,
    R_tip: float,
    roughness_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    eta: float,
    lateral_offset: Tuple[float, float] = (0.0, 0.0),
    half_width: float | None = None,
    grid_n: int = 121,
) -> BallContactResult:
    """Drop a spherical 3D fingertip of radius ``R_tip`` onto a rough spherical cap."""
    p0 = np.asarray(p0, dtype=float)
    n0 = np.asarray(n0, dtype=float)
    n0 = n0 / np.linalg.norm(n0)
    # Build orthonormal tangent frame (t1, t2) orthogonal to n0
    ref = np.array([1.0, 0.0, 0.0]) if abs(n0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n0, ref)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n0, t1)
    o0 = p0 + R0 * n0

    ox, oy = lateral_offset
    if half_width is None:
        half_width = min(
            0.45 * R0,
            4.0 * math.sqrt(max(eta, 1e-12) * R_tip) + math.hypot(ox, oy) + 0.02,
        )

    u = np.linspace(-half_width, half_width, grid_n)
    uu, vv = np.meshgrid(u, u, indexing="ij")
    rr_sq = uu * uu + vv * vv
    valid = rr_sq < (0.9 * R0) ** 2
    uu, vv = uu[valid], vv[valid]
    zz = np.sqrt(R0 * R0 - uu * uu - vv * vv)
    out_dir = (
        -zz[:, None] * n0[None, :] + uu[:, None] * t1[None, :] + vv[:, None] * t2[None, :]
    ) / R0
    delta_r = np.asarray(roughness_fn(uu, vv), dtype=float)
    eta_within_bound = float(np.max(np.abs(delta_r))) <= eta + 1e-12
    pts = o0[None, :] + (R0 + delta_r)[:, None] * out_dir

    base = p0 + ox * t1 + oy * t2
    rel = pts - base[None, :]
    d1 = rel @ t1
    d2 = rel @ t2
    lat_sq = d1 * d1 + d2 * d2
    out_coord = -(rel @ n0)
    mask = lat_sq <= R_tip * R_tip
    if not np.any(mask):
        raise RuntimeError("3D fingertip missed sampled surface patch")

    s_vals = out_coord[mask] + np.sqrt(np.maximum(0.0, R_tip * R_tip - lat_sq[mask]))
    idx_local = int(np.argmax(s_vals))
    s_star = float(s_vals[idx_local])
    p_hit = pts[mask][idx_local]
    c_star = base - s_star * n0
    n_eff = (p_hit - c_star) / R_tip
    n_eff /= np.linalg.norm(n_eff)

    pos_err = float(np.linalg.norm(p_hit - p0))
    norm_err = float(np.linalg.norm(n_eff - n0))
    dist_po = float(np.linalg.norm(p_hit - o0))
    dist_co = float(np.linalg.norm(c_star - o0))
    beta = max(0.0, dist_po - (R0 + eta))
    cert = tip_normal_bound(R_tip, R0, eta, beta, pos_err)
    shell_ok = (
        eta_within_bound
        and abs(float(np.linalg.norm(c_star - p_hit)) - R_tip) <= 1e-9
        and dist_co >= R_tip + R0 - eta - 1e-12
        and dist_po >= R0 - eta - 1e-12
        and dist_po <= R0 + eta + beta + 1e-12
        and norm_err <= cert + 1e-12
    )
    return BallContactResult(
        contact_point=p_hit,
        ball_center=c_star,
        proximal_normal=n_eff,
        normal_error=norm_err,
        position_error=pos_err,
        certified_normal_bound=cert,
        outer_excess_beta=beta,
        shell_ok=shell_ok,
    )
