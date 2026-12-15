"""Exact rational wrench geometry and sound ICR certificate verifiers.

Every ``verify_*`` function in this module executes purely in exact arbitrary-
precision rational arithmetic (:class:`fractions.Fraction`) and mirrors the
corresponding Lean 4 computable checker in ``GraspCert/GraspBenchmarks.lean``
and ``GraspCert/RationalVerifiers.lean``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

RatLike = Union[int, str, float, Fraction]
MatQ = List[List[Fraction]]


import math


def to_fraction(x: RatLike, max_denominator: int | None = None) -> Fraction:
    """Convert a scalar to an exact :class:`~fractions.Fraction`.

    When ``max_denominator`` is ``None`` (the default), conversion is **exact**:
    ``Fraction`` values are returned unchanged and IEEE-754 ``float`` values are
    converted to their exact dyadic rational ``Fraction(x)`` without rounding
    (preserving one-sided inequalities). Pass an explicit ``max_denominator``
    only when intentional rational approximation is desired.
    """
    if isinstance(x, Fraction):
        return x.limit_denominator(max_denominator) if max_denominator is not None else x
    if isinstance(x, bool):
        raise TypeError("Boolean value cannot be converted to a rational scalar")
    if isinstance(x, int):
        return Fraction(x, 1)
    if isinstance(x, str):
        f = Fraction(x.strip())
        return f.limit_denominator(max_denominator) if max_denominator is not None else f
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError(f"Non-finite float cannot be converted to Fraction: {x!r}")
        f = Fraction(x)
        return f.limit_denominator(max_denominator) if max_denominator is not None else f
    f = Fraction(str(x))
    return f.limit_denominator(max_denominator) if max_denominator is not None else f


def to_fraction_ceil(x: RatLike, denom: int = 10**6) -> Fraction:
    """Return an exact rational ``q >= x`` with denominator dividing ``denom``."""
    if denom < 1:
        raise ValueError("denom must be >= 1")
    fx = to_fraction(x)
    num = fx.numerator * denom
    q_num = -((-num) // fx.denominator)  # exact integer ceil
    out = Fraction(q_num, denom)
    assert out >= fx
    return out


def to_fraction_floor(x: RatLike, denom: int = 10**6) -> Fraction:
    """Return an exact rational ``q <= x`` with denominator dividing ``denom``."""
    if denom < 1:
        raise ValueError("denom must be >= 1")
    fx = to_fraction(x)
    q_num = (fx.numerator * denom) // fx.denominator  # exact integer floor
    out = Fraction(q_num, denom)
    assert out <= fx
    return out


def format_q(q: Fraction) -> str:
    """Render a :class:`Fraction` as a Lean-compatible rational literal."""
    if q.denominator == 1:
        return str(q.numerator)
    return f"({q.numerator} / {q.denominator})"


@dataclass(frozen=True)
class CertificateResult:
    """Structured outcome of an exact rational certificate check."""

    valid: bool
    kind: str
    checks: Dict[str, bool] = field(default_factory=dict)
    q1_lower: Fraction | None = None
    epsilon: Fraction | None = None
    details: Dict[str, str] = field(default_factory=dict)

    def failed_checks(self) -> List[str]:
        return [name for name, ok in self.checks.items() if not ok]


# ---------------------------------------------------------------------------
# Wrench & Friction-Cone Primitives (float / numpy and exact Q)
# ---------------------------------------------------------------------------


def wrench_2d(p: Sequence[float], n: Sequence[float]) -> np.ndarray:
    """Planar wrench ``(n_x, n_y, p_x n_y - p_y n_x)`` in ``R^3``."""
    return np.array([n[0], n[1], p[0] * n[1] - p[1] * n[0]], dtype=float)


def wrench_3d(p: Sequence[float], n: Sequence[float]) -> np.ndarray:
    """Spatial wrench ``(n, p x n)`` in ``R^6``."""
    return np.array(
        [
            n[0],
            n[1],
            n[2],
            p[1] * n[2] - p[2] * n[1],
            p[2] * n[0] - p[0] * n[2],
            p[0] * n[1] - p[1] * n[0],
        ],
        dtype=float,
    )


def wrench_2d_q(p: Sequence[RatLike], n: Sequence[RatLike]) -> List[Fraction]:
    """Exact rational planar wrench mirroring ``GraspCert.wrench2DQ``."""
    px, py = to_fraction(p[0]), to_fraction(p[1])
    nx, ny = to_fraction(n[0]), to_fraction(n[1])
    return [nx, ny, px * ny - py * nx]


def wrench_3d_q(p: Sequence[RatLike], n: Sequence[RatLike]) -> List[Fraction]:
    """Exact rational spatial wrench mirroring ``GraspCert.wrench3DQ``."""
    px, py, pz = to_fraction(p[0]), to_fraction(p[1]), to_fraction(p[2])
    nx, ny, nz = to_fraction(n[0]), to_fraction(n[1]), to_fraction(n[2])
    return [
        nx,
        ny,
        nz,
        py * nz - pz * ny,
        pz * nx - px * nz,
        px * ny - py * nx,
    ]


def cone_ray_2d(n: Sequence[float], s: float, mu: float) -> np.ndarray:
    """2D primitive Coulomb friction-cone ray ``n + s * mu * (-n_y, n_x)``."""
    return np.array([n[0] - s * mu * n[1], n[1] + s * mu * n[0]], dtype=float)


def cone_ray_2d_q(
    n: Sequence[RatLike], s: RatLike, mu: RatLike
) -> Tuple[Fraction, Fraction]:
    """Exact rational 2D cone ray mirroring ``GraspCert.coneRay2DQ``."""
    nx, ny = to_fraction(n[0]), to_fraction(n[1])
    sq, muq = to_fraction(s), to_fraction(mu)
    return (nx - sq * muq * ny, ny + sq * muq * nx)


def cone_ray_3d(n: Sequence[float], t: Sequence[float], mu: float) -> np.ndarray:
    """3D singularity-free Coulomb cone ray ``n + mu * (t - <t, n> n)``."""
    nv = np.asarray(n, dtype=float)
    tv = np.asarray(t, dtype=float)
    return nv + mu * (tv - float(np.dot(tv, nv)) * nv)


def cone_ray_3d_q(
    n: Sequence[RatLike], t: Sequence[RatLike], mu: RatLike
) -> List[Fraction]:
    """Exact rational 3D cone ray mirroring ``GraspCert.coneRay3DQ``."""
    nv = [to_fraction(v) for v in n]
    tv = [to_fraction(v) for v in t]
    muq = to_fraction(mu)
    dot = sum(tv[k] * nv[k] for k in range(3))
    return [nv[k] + muq * (tv[k] - dot * nv[k]) for k in range(3)]


# ---------------------------------------------------------------------------
# Exact Matrix Arithmetic over Q
# ---------------------------------------------------------------------------


def aug_wrench_mat(w: Sequence[Sequence[float]]) -> np.ndarray:
    """Floating-point augmented ``(d+1) x (d+1)`` wrench matrix."""
    arr = np.asarray(w, dtype=float)  # shape (d+1, d)
    m, d = arr.shape
    if m != d + 1:
        raise ValueError(f"Expected {d + 1} wrenches of dimension {d}, got shape {arr.shape}")
    out = np.ones((d + 1, d + 1), dtype=float)
    out[:d, :] = arr.T
    return out


def aug_wrench_mat_q(w: Sequence[Sequence[RatLike]]) -> MatQ:
    """Exact rational augmented matrix mirroring ``GraspCert.augWrenchMatQ``."""
    wq = [[to_fraction(v) for v in col] for col in w]
    m = len(wq)
    if m == 0:
        raise ValueError("Wrench list must be non-empty")
    d = len(wq[0])
    if m != d + 1 or any(len(col) != d for col in wq):
        raise ValueError(f"Expected {d + 1} wrenches of length {d}")
    rows: MatQ = [[wq[j][i] for j in range(d + 1)] for i in range(d)]
    rows.append([Fraction(1, 1) for _ in range(d + 1)])
    return rows


def mat_mul_q(A: MatQ, B: MatQ) -> MatQ:
    """Exact rational matrix product ``A * B``."""
    n = len(A)
    k = len(A[0])
    m = len(B[0])
    if len(B) != k:
        raise ValueError(f"Incompatible shapes ({n}x{k}) and ({len(B)}x{m})")
    return [
        [sum((A[i][r] * B[r][j] for r in range(k)), Fraction(0, 1)) for j in range(m)]
        for i in range(n)
    ]


def is_identity_q(M: MatQ) -> bool:
    """Return ``True`` iff ``M`` is the exact identity matrix over ``Q``."""
    n = len(M)
    return all(
        len(M[i]) == n and all(M[i][j] == (1 if i == j else 0) for j in range(n))
        for i in range(n)
    )


def exact_inv_q(A: Sequence[Sequence[RatLike]]) -> MatQ:
    """Exact Gauss-Jordan matrix inversion over ``Q``.

    Raises :class:`ValueError` if ``A`` is empty or non-square, and
    :class:`ZeroDivisionError` if ``A`` is singular.
    """
    n = len(A)
    if n == 0 or any(len(row) != n for row in A):
        raise ValueError(f"exact_inv_q requires a non-empty square matrix, got rows={n}")
    aug = [
        [to_fraction(A[i][j]) for j in range(n)]
        + [Fraction(1 if i == j else 0, 1) for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if aug[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise ZeroDivisionError(f"Matrix is singular (column {col})")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        aug[col] = [val / pv for val in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def exact_det_q(A: Sequence[Sequence[RatLike]]) -> Fraction:
    """Exact rational determinant via fraction-free / Gauss elimination."""
    n = len(A)
    if n == 0 or any(len(row) != n for row in A):
        raise ValueError(f"exact_det_q requires a non-empty square matrix, got rows={n}")
    M = [[to_fraction(A[i][j]) for j in range(n)] for i in range(n)]
    det = Fraction(1, 1)
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if M[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return Fraction(0, 1)
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
            det = -det
        pv = M[col][col]
        det *= pv
        for r in range(col + 1, n):
            if M[r][col] != 0:
                factor = M[r][col] / pv
                for c in range(col, n):
                    M[r][c] -= factor * M[col][c]
    return det


def row_sum_inf_norm_q(B: Sequence[Sequence[RatLike]]) -> Fraction:
    """Exact matrix ``l_inf`` operator norm ``max_j sum_k |B_{j,k}|``."""
    return max(
        sum((abs(to_fraction(val)) for val in row), Fraction(0, 1)) for row in B
    )


def min_barycentric_q(B: Sequence[Sequence[RatLike]]) -> Fraction:
    """Minimum entry of the last column of ``B = augWrenchMat(w0)^{-1}``."""
    return min(to_fraction(row[-1]) for row in B)


def max_icr_epsilon_q(d: int, C0: RatLike, lam_min: RatLike) -> Fraction:
    """Exact maximum wrench tolerance ``eps`` satisfying Theorem 2.1.

    Both ``(d + 1) * C0 * eps <= 1/2`` and
    ``2 * C0^2 * ((d + 1) * eps) <= lam_min / 2`` hold iff
    ``eps <= max_icr_epsilon_q(d, C0, lam_min)``.
    """
    c = to_fraction(C0)
    lm = to_fraction(lam_min)
    if c <= 0 or lm <= 0:
        return Fraction(0, 1)
    n = Fraction(d + 1, 1)
    eps_neumann = Fraction(1, 2) / (n * c)
    eps_bary = (lm / 2) / (2 * c * c * n)
    return min(eps_neumann, eps_bary)


def _norm_sq_q(v: Sequence[Fraction]) -> Fraction:
    return sum((x * x for x in v), Fraction(0, 1))


def _is_square_q(M: Sequence[Sequence[object]], n: int) -> bool:
    return len(M) == n and all(len(row) == n for row in M)


def _is_vecs_q(vecs: Sequence[Sequence[object]], count: int | None, dim: int) -> bool:
    if count is not None and len(vecs) != count:
        return False
    return len(vecs) > 0 and all(len(v) == dim for v in vecs)


def _valid_ray_indices(idx: Sequence[int], n_rays: int, n_contacts: int) -> bool:
    return (
        len(idx) == n_rays
        and n_contacts > 0
        and all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n_contacts for i in idx)
    )


# ---------------------------------------------------------------------------
# Exact Rational Verifiers (1-to-1 mirrors of Lean 4 GraspCert checkers)
# ---------------------------------------------------------------------------


def verify_form_closure_icr(
    w0: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    C0: RatLike,
    lam_min: RatLike,
    eps: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyFormClosureICR`` (Theorem 2.1)."""
    n = len(w0)
    d = n - 1
    c = to_fraction(C0)
    lm = to_fraction(lam_min)
    eq = to_fraction(eps)
    Bq = [[to_fraction(v) for v in row] for row in B0]
    shape_ok = n >= 2 and all(len(col) == d for col in w0) and _is_square_q(Bq, n)
    if not shape_ok:
        return CertificateResult(
            valid=False,
            kind=f"form_closure_icr_d{max(d, 0)}",
            checks={"shape_valid": False},
            q1_lower=None,
            epsilon=eq,
            details={"C0": str(c), "lam_min": str(lm), "Q1": "None"},
        )
    W = aug_wrench_mat_q(w0)

    checks = {
        "shape_valid": True,
        "C0_pos": c > 0,
        "lam_min_pos": lm > 0,
        "eps_nonneg": eq >= 0,
        "aug_inv_exact": is_identity_q(mat_mul_q(W, Bq)),
        "row_sum_bound": all(
            sum((abs(Bq[j][k]) for k in range(n)), Fraction(0, 1)) <= c for j in range(n)
        ),
        "bary_margin": all(Bq[j][d] >= lm for j in range(n)),
        "neumann_half": Fraction(n, 1) * c * eq <= Fraction(1, 2),
        "bary_stability": 2 * c * c * (Fraction(n, 1) * eq) <= lm / 2,
    }
    ok = all(checks.values())
    q1 = lm / (4 * c) if c > 0 and lm > 0 else None
    return CertificateResult(
        valid=ok,
        kind=f"form_closure_icr_d{d}",
        checks=checks,
        q1_lower=q1 if ok else None,
        epsilon=eq,
        details={"C0": str(c), "lam_min": str(lm), "Q1": str(q1)},
    )


def verify_pos_normal_icr_2d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    R: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    delta_p: RatLike,
    delta_n: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyPosNormalICR2D`` (Theorem 2.2a)."""
    pq = [[to_fraction(v) for v in pt] for pt in p0]
    nq = [[to_fraction(v) for v in nm] for nm in n0]
    Rq, dp, dn = to_fraction(R), to_fraction(delta_p), to_fraction(delta_n)
    eps = max(dn, Rq * dn + dp)
    if not (_is_vecs_q(pq, 4, 2) and _is_vecs_q(nq, 4, 2)):
        return CertificateResult(
            valid=False,
            kind="pos_normal_icr_2d",
            checks={"shape_valid": False},
            q1_lower=None,
            epsilon=eps,
            details={"R": str(Rq), "delta_p": str(dp), "delta_n": str(dn)},
        )
    w0 = [wrench_2d_q(pq[j], nq[j]) for j in range(4)]
    base = verify_form_closure_icr(w0, B0, C0, lam_min, eps)
    checks = {
        "R_nonneg": Rq >= 0,
        "delta_p_nonneg": dp >= 0,
        "delta_n_nonneg": dn >= 0,
        "p0_in_disk_R": all(_norm_sq_q(pt) <= Rq * Rq for pt in pq),
        **base.checks,
    }
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="pos_normal_icr_2d",
        checks=checks,
        q1_lower=base.q1_lower if ok else None,
        epsilon=eps,
        details={**base.details, "R": str(Rq), "delta_p": str(dp), "delta_n": str(dn)},
    )


def verify_pos_normal_icr_3d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    R: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    delta_p: RatLike,
    delta_n: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyPosNormalICR3D`` (Theorem 2.2b)."""
    pq = [[to_fraction(v) for v in pt] for pt in p0]
    nq = [[to_fraction(v) for v in nm] for nm in n0]
    Rq, dp, dn = to_fraction(R), to_fraction(delta_p), to_fraction(delta_n)
    eps = max(dn, Rq * dn + dp)
    if not (_is_vecs_q(pq, 7, 3) and _is_vecs_q(nq, 7, 3)):
        return CertificateResult(
            valid=False,
            kind="pos_normal_icr_3d",
            checks={"shape_valid": False},
            q1_lower=None,
            epsilon=eps,
            details={"R": str(Rq), "delta_p": str(dp), "delta_n": str(dn)},
        )
    w0 = [wrench_3d_q(pq[j], nq[j]) for j in range(7)]
    base = verify_form_closure_icr(w0, B0, C0, lam_min, eps)
    checks = {
        "R_nonneg": Rq >= 0,
        "delta_p_nonneg": dp >= 0,
        "delta_n_nonneg": dn >= 0,
        "p0_in_ball_R": all(_norm_sq_q(pt) <= Rq * Rq for pt in pq),
        **base.checks,
    }
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="pos_normal_icr_3d",
        checks=checks,
        q1_lower=base.q1_lower if ok else None,
        epsilon=eps,
        details={**base.details, "R": str(Rq), "delta_p": str(dp), "delta_n": str(dn)},
    )


def _check_tip_witness_q(
    R_tip: Fraction,
    R0: Fraction,
    eta: Fraction,
    beta: Fraction,
    delta_p: Fraction,
    s_hi: Fraction,
    delta_n_hi: Fraction,
) -> Dict[str, bool]:
    denom = R_tip * (R0 - eta)
    num = (2 * eta + beta) * (2 * R_tip + 2 * R0 + beta)
    ok_den = R_tip > 0 and R0 > eta
    return {
        "R_tip_pos": R_tip > 0,
        "eta_nonneg": eta >= 0,
        "beta_nonneg": beta >= 0,
        "delta_p_nonneg": delta_p >= 0,
        "eta_lt_R0": eta < R0,
        "s_hi_nonneg": s_hi >= 0,
        "sqrt_witness_valid": ok_den and (num <= s_hi * s_hi * denom),
        "tip_bound_le_delta_n": ok_den
        and (s_hi + (delta_p + eta + beta) / (R0 - eta) <= delta_n_hi),
    }


def verify_rough_icr_2d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    R: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    R_tip: RatLike,
    R0: RatLike,
    eta: RatLike,
    beta: RatLike,
    delta_p: RatLike,
    s_hi: RatLike,
    delta_n_hi: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyRoughICR2D`` (Theorem 3.2a)."""
    nq = [[to_fraction(v) for v in nm] for nm in n0]
    rt, r0 = to_fraction(R_tip), to_fraction(R0)
    et, bt, dp = to_fraction(eta), to_fraction(beta), to_fraction(delta_p)
    sh, dnh = to_fraction(s_hi), to_fraction(delta_n_hi)

    tip_checks = _check_tip_witness_q(rt, r0, et, bt, dp, sh, dnh)
    unit_ok = _is_vecs_q(nq, 4, 2) and all(_norm_sq_q(nm) == 1 for nm in nq)
    pos_res = verify_pos_normal_icr_2d(p0, n0, B0, R, C0, lam_min, dp, dnh)
    checks = {"n0_unit": unit_ok, **tip_checks, **pos_res.checks}
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="rough_icr_2d",
        checks=checks,
        q1_lower=pos_res.q1_lower if ok else None,
        epsilon=pos_res.epsilon,
        details={
            **pos_res.details,
            "R_tip": str(rt),
            "R0": str(r0),
            "eta": str(et),
            "beta": str(bt),
            "s_hi": str(sh),
            "delta_n_hi": str(dnh),
        },
    )


def verify_rough_icr_3d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    R: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    R_tip: RatLike,
    R0: RatLike,
    eta: RatLike,
    beta: RatLike,
    delta_p: RatLike,
    s_hi: RatLike,
    delta_n_hi: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyRoughICR3D`` (Theorem 3.2b)."""
    nq = [[to_fraction(v) for v in nm] for nm in n0]
    rt, r0 = to_fraction(R_tip), to_fraction(R0)
    et, bt, dp = to_fraction(eta), to_fraction(beta), to_fraction(delta_p)
    sh, dnh = to_fraction(s_hi), to_fraction(delta_n_hi)

    tip_checks = _check_tip_witness_q(rt, r0, et, bt, dp, sh, dnh)
    unit_ok = _is_vecs_q(nq, 7, 3) and all(_norm_sq_q(nm) == 1 for nm in nq)
    pos_res = verify_pos_normal_icr_3d(p0, n0, B0, R, C0, lam_min, dp, dnh)
    checks = {"n0_unit": unit_ok, **tip_checks, **pos_res.checks}
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="rough_icr_3d",
        checks=checks,
        q1_lower=pos_res.q1_lower if ok else None,
        epsilon=pos_res.epsilon,
        details={
            **pos_res.details,
            "R_tip": str(rt),
            "R0": str(r0),
            "eta": str(et),
            "beta": str(bt),
            "s_hi": str(sh),
            "delta_n_hi": str(dnh),
        },
    )


def verify_coulomb_icr_2d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    idx: Sequence[int],
    s: Sequence[RatLike],
    B0: Sequence[Sequence[RatLike]],
    R: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    mu_min: RatLike,
    delta_p: RatLike,
    delta_n: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyCoulombICR2D`` (Theorem 2.3a)."""
    pq = [[to_fraction(v) for v in pt] for pt in p0]
    nq = [[to_fraction(v) for v in nm] for nm in n0]
    sq = [to_fraction(v) for v in s]
    Rq, muq = to_fraction(R), to_fraction(mu_min)
    dp, dn = to_fraction(delta_p), to_fraction(delta_n)
    M = 1 + muq
    eps = max(M * dn, Rq * (M * dn) + M * dp)
    if not (
        _is_vecs_q(pq, None, 2)
        and _is_vecs_q(nq, len(pq), 2)
        and _valid_ray_indices(idx, 4, len(pq))
        and len(sq) == 4
    ):
        return CertificateResult(
            valid=False,
            kind="coulomb_icr_2d",
            checks={"shape_valid": False},
            q1_lower=None,
            epsilon=eps,
            details={"mu_min": str(muq), "delta_p": str(dp), "delta_n": str(dn)},
        )
    w0 = [wrench_2d_q(pq[idx[j]], cone_ray_2d_q(nq[idx[j]], sq[j], muq)) for j in range(4)]
    base = verify_form_closure_icr(w0, B0, C0, lam_min, eps)
    checks = {
        "R_nonneg": Rq >= 0,
        "mu_min_nonneg": muq >= 0,
        "delta_p_nonneg": dp >= 0,
        "delta_n_nonneg": dn >= 0,
        "s_in_unit": all(abs(v) <= 1 for v in sq),
        "p0_in_disk_R": all(_norm_sq_q(pt) <= Rq * Rq for pt in pq),
        "n0_unit": all(_norm_sq_q(nm) == 1 for nm in nq),
        **base.checks,
    }
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="coulomb_icr_2d",
        checks=checks,
        q1_lower=base.q1_lower if ok else None,
        epsilon=eps,
        details={**base.details, "mu_min": str(muq), "delta_p": str(dp), "delta_n": str(dn)},
    )


def verify_coulomb_icr_3d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    idx: Sequence[int],
    t: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    R: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    mu_min: RatLike,
    delta_p: RatLike,
    delta_n: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyCoulombICR3D`` (Theorem 2.3b)."""
    pq = [[to_fraction(v) for v in pt] for pt in p0]
    nq = [[to_fraction(v) for v in nm] for nm in n0]
    tq = [[to_fraction(v) for v in tv] for tv in t]
    Rq, muq = to_fraction(R), to_fraction(mu_min)
    dp, dn = to_fraction(delta_p), to_fraction(delta_n)
    M = 1 + muq
    Ln = 1 + 2 * muq
    eps = max(Ln * dn, Rq * (Ln * dn) + M * dp)
    if not (
        _is_vecs_q(pq, None, 3)
        and _is_vecs_q(nq, len(pq), 3)
        and _valid_ray_indices(idx, 7, len(pq))
        and _is_vecs_q(tq, 7, 3)
    ):
        return CertificateResult(
            valid=False,
            kind="coulomb_icr_3d",
            checks={"shape_valid": False},
            q1_lower=None,
            epsilon=eps,
            details={"mu_min": str(muq), "delta_p": str(dp), "delta_n": str(dn)},
        )
    w0 = [wrench_3d_q(pq[idx[j]], cone_ray_3d_q(nq[idx[j]], tq[j], muq)) for j in range(7)]
    base = verify_form_closure_icr(w0, B0, C0, lam_min, eps)
    checks = {
        "R_nonneg": Rq >= 0,
        "mu_min_nonneg": muq >= 0,
        "delta_p_nonneg": dp >= 0,
        "delta_n_nonneg": dn >= 0,
        "t_norm_le_1": all(_norm_sq_q(tv) <= 1 for tv in tq),
        "p0_in_ball_R": all(_norm_sq_q(pt) <= Rq * Rq for pt in pq),
        "n0_unit": all(_norm_sq_q(nm) == 1 for nm in nq),
        **base.checks,
    }
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="coulomb_icr_3d",
        checks=checks,
        q1_lower=base.q1_lower if ok else None,
        epsilon=eps,
        details={**base.details, "mu_min": str(muq), "delta_p": str(dp), "delta_n": str(dn)},
    )


def verify_kinematic_picket(
    Q: Sequence[Sequence[RatLike]],
    u: Sequence[Sequence[RatLike]],
    B_L: Sequence[Sequence[RatLike]],
    C_L: RatLike,
    h: RatLike,
    eta: RatLike,
    lam: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyKinematicPicket`` (4-jaw square chuck)."""
    Qq = [[to_fraction(v) for v in pt] for pt in Q]
    uq = [[to_fraction(v) for v in vec] for vec in u]
    Bq = [[to_fraction(v) for v in row] for row in B_L]
    cl, hq, eq, lq = to_fraction(C_L), to_fraction(h), to_fraction(eta), to_fraction(lam)
    rho = 8 * cl * eq
    if not (_is_vecs_q(Qq, 4, 2) and _is_vecs_q(uq, 4, 2) and _is_square_q(Bq, 4)):
        return CertificateResult(
            valid=False,
            kind="kinematic_picket_4jaw",
            checks={"shape_valid": False},
            epsilon=rho,
            details={"C_L": str(cl), "rho": str(rho), "h": str(hq), "contraction": str(4 * cl * lq)},
        )

    f_res = [
        Qq[0][0] - Qq[1][0] + Qq[2][0] - Qq[3][0],
        Qq[0][1] - Qq[1][1] + Qq[2][1] - Qq[3][1],
        (Qq[3][0] - Qq[0][0]) + (Qq[1][1] - Qq[0][1]),
        (Qq[3][1] - Qq[0][1]) - (Qq[1][0] - Qq[0][0]),
    ]
    L: MatQ = [
        [uq[0][0], -uq[1][0], uq[2][0], -uq[3][0]],
        [uq[0][1], -uq[1][1], uq[2][1], -uq[3][1]],
        [-uq[0][0] - uq[0][1], uq[1][1], Fraction(0, 1), uq[3][0]],
        [uq[0][0] - uq[0][1], -uq[1][0], Fraction(0, 1), uq[3][1]],
    ]
    checks = {
        "shape_valid": True,
        "Q_is_square": all(r == 0 for r in f_res),
        "C_L_nonneg": cl >= 0,
        "eta_nonneg": eq >= 0,
        "lam_nonneg": lq >= 0,
        "L_inv_exact": is_identity_q(mat_mul_q(L, Bq)),
        "row_sum_bound": all(
            sum((abs(Bq[j][k]) for k in range(4)), Fraction(0, 1)) <= cl for j in range(4)
        ),
        "contraction_half": 4 * cl * lq <= Fraction(1, 2),
        "radius_in_box": rho <= hq,
    }
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="kinematic_picket_4jaw",
        checks=checks,
        epsilon=rho,
        details={"C_L": str(cl), "rho": str(rho), "h": str(hq), "contraction": str(4 * cl * lq)},
    )


def verify_rough_coulomb_icr_2d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    idx: Sequence[int],
    s: Sequence[RatLike],
    B0: Sequence[Sequence[RatLike]],
    R: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    mu_min: RatLike,
    R_tip: RatLike,
    R0: RatLike,
    eta: RatLike,
    beta: RatLike,
    delta_p: RatLike,
    s_hi: RatLike,
    delta_n_hi: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyRoughCoulombICR2D`` (Theorem 3.3a)."""
    nq = [[to_fraction(v) for v in nm] for nm in n0]
    rt, r0 = to_fraction(R_tip), to_fraction(R0)
    et, bt, dp = to_fraction(eta), to_fraction(beta), to_fraction(delta_p)
    sh, dnh = to_fraction(s_hi), to_fraction(delta_n_hi)

    tip_checks = _check_tip_witness_q(rt, r0, et, bt, dp, sh, dnh)
    unit_ok = _is_vecs_q(nq, None, 2) and all(_norm_sq_q(nm) == 1 for nm in nq)
    coul = verify_coulomb_icr_2d(p0, n0, idx, s, B0, R, C0, lam_min, mu_min, dp, dnh)
    checks = {"n0_unit": unit_ok, **tip_checks, **coul.checks}
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="rough_coulomb_icr_2d",
        checks=checks,
        q1_lower=coul.q1_lower if ok else None,
        epsilon=coul.epsilon,
        details={
            **coul.details,
            "R_tip": str(rt),
            "R0": str(r0),
            "eta": str(et),
            "beta": str(bt),
            "s_hi": str(sh),
            "delta_n_hi": str(dnh),
        },
    )


def verify_rough_coulomb_icr_3d(
    p0: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    idx: Sequence[int],
    t: Sequence[Sequence[RatLike]],
    B0: Sequence[Sequence[RatLike]],
    R: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    mu_min: RatLike,
    R_tip: RatLike,
    R0: RatLike,
    eta: RatLike,
    beta: RatLike,
    delta_p: RatLike,
    s_hi: RatLike,
    delta_n_hi: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyRoughCoulombICR3D`` (Theorem 3.3b, e.g., 3D 4-finger rough)."""
    nq = [[to_fraction(v) for v in nm] for nm in n0]
    rt, r0 = to_fraction(R_tip), to_fraction(R0)
    et, bt, dp = to_fraction(eta), to_fraction(beta), to_fraction(delta_p)
    sh, dnh = to_fraction(s_hi), to_fraction(delta_n_hi)

    tip_checks = _check_tip_witness_q(rt, r0, et, bt, dp, sh, dnh)
    unit_ok = _is_vecs_q(nq, None, 3) and all(_norm_sq_q(nm) == 1 for nm in nq)
    coul = verify_coulomb_icr_3d(p0, n0, idx, t, B0, R, C0, lam_min, mu_min, dp, dnh)
    checks = {"n0_unit": unit_ok, **tip_checks, **coul.checks}
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="rough_coulomb_icr_3d",
        checks=checks,
        q1_lower=coul.q1_lower if ok else None,
        epsilon=coul.epsilon,
        details={
            **coul.details,
            "R_tip": str(rt),
            "R0": str(r0),
            "eta": str(et),
            "beta": str(bt),
            "s_hi": str(sh),
            "delta_n_hi": str(dnh),
        },
    )


def verify_joint_kinematic_form_closure(
    Q: Sequence[Sequence[RatLike]],
    u: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    B_L: Sequence[Sequence[RatLike]],
    B_W: Sequence[Sequence[RatLike]],
    R: RatLike,
    M_u: RatLike,
    C_L: RatLike,
    h: RatLike,
    eta: RatLike,
    lam: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    delta_p: RatLike,
    delta_n: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyJointKinematicFormClosure`` (Theorem 5.2)."""
    uq = [[to_fraction(v) for v in vec] for vec in u]
    mu_q = to_fraction(M_u)
    cl, eq, lq = to_fraction(C_L), to_fraction(eta), to_fraction(lam)
    dp = to_fraction(delta_p)

    kin = verify_kinematic_picket(Q, u, B_L, cl, h, eq, lq)
    pos = verify_pos_normal_icr_2d(Q, n0, B_W, R, C0, lam_min, dp, delta_n)
    drift_expr = (mu_q + lq) * (8 * cl * eq) + eq
    checks = {
        "u_inf_bound": _is_vecs_q(uq, 4, 2) and all(max(abs(v[0]), abs(v[1])) <= mu_q for v in uq),
        "drift_coupling": 2 * drift_expr * drift_expr <= dp * dp,
        **{f"kin_{k}": v for k, v in kin.checks.items()},
        **{f"icr_{k}": v for k, v in pos.checks.items()},
    }
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="joint_kinematic_form_closure",
        checks=checks,
        q1_lower=pos.q1_lower if ok else None,
        epsilon=kin.epsilon,
        details={**kin.details, **pos.details, "M_u": str(mu_q)},
    )


def verify_joint_kinematic_coulomb(
    Q: Sequence[Sequence[RatLike]],
    u: Sequence[Sequence[RatLike]],
    n0: Sequence[Sequence[RatLike]],
    idx: Sequence[int],
    ray_s: Sequence[RatLike],
    B_L: Sequence[Sequence[RatLike]],
    B_W: Sequence[Sequence[RatLike]],
    R: RatLike,
    M_u: RatLike,
    C_L: RatLike,
    h: RatLike,
    eta: RatLike,
    lam: RatLike,
    C0: RatLike,
    lam_min: RatLike,
    mu_min: RatLike,
    delta_p: RatLike,
    delta_n: RatLike,
) -> CertificateResult:
    """Mirror of ``GraspCert.verifyJointKinematicCoulomb`` (Theorem 5.3)."""
    uq = [[to_fraction(v) for v in vec] for vec in u]
    mu_q = to_fraction(M_u)
    cl, eq, lq = to_fraction(C_L), to_fraction(eta), to_fraction(lam)
    dp = to_fraction(delta_p)

    kin = verify_kinematic_picket(Q, u, B_L, cl, h, eq, lq)
    coul = verify_coulomb_icr_2d(Q, n0, idx, ray_s, B_W, R, C0, lam_min, mu_min, dp, delta_n)
    drift_expr = (mu_q + lq) * (8 * cl * eq) + eq
    checks = {
        "u_inf_bound": _is_vecs_q(uq, 4, 2) and all(max(abs(v[0]), abs(v[1])) <= mu_q for v in uq),
        "idx_in_4jaw": _valid_ray_indices(idx, 4, 4),
        "drift_coupling": 2 * drift_expr * drift_expr <= dp * dp,
        **{f"kin_{k}": v for k, v in kin.checks.items()},
        **{f"icr_{k}": v for k, v in coul.checks.items()},
    }
    ok = all(checks.values())
    return CertificateResult(
        valid=ok,
        kind="joint_kinematic_coulomb",
        checks=checks,
        q1_lower=coul.q1_lower if ok else None,
        epsilon=kin.epsilon,
        details={**kin.details, **coul.details, "M_u": str(mu_q)},
    )
