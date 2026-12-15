"""Exact rational grasp synthesizer and Lean 4 certificate exporter.

Given candidate 2D or 3D contact points and inward normals (floating-point
arrays from a contour sampler, point cloud, or mesh), searches for a
well-conditioned subset maximizing the certified Neumann ICR budget ``eps_max``
(or ``Q1``), rationalizes the nominal contacts, computes the **exact** inverse
``B0 = augWrenchMat(w0)^{-1}`` over ``Q``, validates it via the rational
checker, and emits a self-contained ``.lean`` file that proves
``HasQualityQ1 ... ∧ HasFormClosure ...`` (or ``HasForceClosure2D``) directly
inside the Lean 4 kernel via ``by decide`` + the formally verified soundness
theorems in ``GraspCert``.
"""

from __future__ import annotations

import itertools
import os
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from .core import (
    CertificateResult,
    MatQ,
    aug_wrench_mat_q,
    cone_ray_2d_q,
    exact_inv_q,
    format_q,
    max_icr_epsilon_q,
    min_barycentric_q,
    row_sum_inf_norm_q,
    to_fraction,
    verify_coulomb_icr_2d,
    verify_form_closure_icr,
    wrench_2d_q,
    wrench_3d_q,
)


@dataclass(frozen=True)
class SynthesizedCertificate:
    dim: int  # 2 or 3
    mode: str  # "form_closure" or "coulomb_2d"
    indices: Tuple[int, ...]
    p0_q: List[List[Fraction]]
    n0_q: List[List[Fraction]]
    w0_q: List[List[Fraction]]
    B0_q: MatQ
    C0_q: Fraction
    lam_min_q: Fraction
    eps_q: Fraction
    q1_q: Fraction
    result: CertificateResult
    ray_idx: Tuple[int, ...] | None = None
    ray_s_q: List[Fraction] | None = None
    mu_min_q: Fraction | None = None
    R_q: Fraction | None = None
    delta_p_q: Fraction | None = None
    delta_n_q: Fraction | None = None


def _rationalize_vec(v: Sequence[float], max_den: int) -> List[Fraction]:
    return [to_fraction(float(x), max_denominator=max_den) for x in v]


def rationalize_unit_normal_2d(v: Sequence[float], max_den: int = 50) -> List[Fraction]:
    """Rationalize a 2D vector to an **exact** unit-norm rational vector ``nx^2 + ny^2 == 1``.

    Uses stereographic projection ``t -> ((1 - t^2)/(1 + t^2), 2t/(1 + t^2))`` with
    sign reflection so ``|t| <= 1`` (preserving exact Pythagorean triples such as
    ``(±3/5, ±4/5)`` and ``(±1, 0)``, and preventing vacuous Coulomb certificates).
    """
    vx, vy = float(v[0]), float(v[1])
    norm = float(np.hypot(vx, vy))
    if norm <= 0.0:
        raise ValueError("Cannot normalize zero 2D normal vector")
    vx /= norm
    vy /= norm
    flip = vx < 0.0
    ux = -vx if flip else vx
    t = vy / (1.0 + ux)
    tq = to_fraction(t, max_denominator=max_den)
    den = 1 + tq * tq
    nx = (1 - tq * tq) / den
    ny = (2 * tq) / den
    if flip:
        nx = -nx
    assert nx * nx + ny * ny == 1
    return [nx, ny]


def rationalize_unit_normal_3d(v: Sequence[float], max_den: int = 12) -> List[Fraction]:
    """Rationalize a 3D vector to an **exact** unit-norm rational vector ``nx^2 + ny^2 + nz^2 == 1``.

    Permutes and sign-flips the axis of largest magnitude onto ``+z`` so the inverse
    stereographic coordinates ``(s, t) = (ux / (1 + uz), uy / (1 + uz))`` satisfy
    ``|s|, |t| <= 1``, rounds ``s`` and ``t`` to rationals with denominator ``<= max_den``,
    and maps back via the exact Pythagorean quadruple
    ``(2s, 2t, 1 - s^2 - t^2) / (1 + s^2 + t^2)``.
    """
    arr = np.asarray(v, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"Expected 3D vector, got shape {arr.shape}")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError("Cannot normalize zero 3D normal vector")
    u = arr / norm
    axis = int(np.argmax(np.abs(u)))
    sign = -1 if u[axis] < 0.0 else 1
    others = [i for i in range(3) if i != axis]
    ux = float(u[others[0]])
    uy = float(u[others[1]])
    uz = float(abs(u[axis]))
    s = to_fraction(ux / (1.0 + uz), max_denominator=max_den)
    t = to_fraction(uy / (1.0 + uz), max_denominator=max_den)
    den = 1 + s * s + t * t
    qx = (2 * s) / den
    qy = (2 * t) / den
    qz = (1 - s * s - t * t) / den
    out = [Fraction(0, 1)] * 3
    out[others[0]] = qx
    out[others[1]] = qy
    out[axis] = sign * qz
    assert out[0] * out[0] + out[1] * out[1] + out[2] * out[2] == 1
    return out


def _score_augmented_float(w_mat: np.ndarray) -> float:
    """Fast floating-point heuristic score = max Neumann ICR epsilon."""
    n = w_mat.shape[0]
    aug = np.vstack([w_mat.T, np.ones(n)])
    if abs(np.linalg.det(aug)) < 1e-10:
        return -1.0
    try:
        B = np.linalg.inv(aug)
    except np.linalg.LinAlgError:
        return -1.0
    lmin = float(np.min(B[:, -1]))
    if lmin <= 1e-9:
        return -1.0
    C0 = float(np.max(np.sum(np.abs(B), axis=1)))
    return min(0.5 / (n * C0), (0.5 * lmin) / (2.0 * C0 * C0 * n))


def _shrink_nice_rational(q: Fraction, safety: Fraction = Fraction(99, 100)) -> Fraction:
    """Return a compact positive rational ``<= safety * q`` for fast Lean ``decide``."""
    target = q * safety
    if target <= 0:
        return Fraction(0, 1)
    # Find power-of-10 or small denominator floor
    den = 1
    while target * den < 10 and den < 10**12:
        den *= 10
    num = int(target.numerator * den // target.denominator)
    if num <= 0:
        return q
    out = Fraction(num, den)
    return out if out <= q else q


def synthesize_form_closure_2d(
    points: np.ndarray,
    normals: np.ndarray,
    max_den: int = 100,
    max_candidates: int = 24,
    objective: str = "eps",
    require_original_covered: bool = True,
) -> SynthesizedCertificate:
    """Select 4 planar contacts with highest certified ICR margin (or ``Q1``).

    When ``require_original_covered=True`` (default), also verifies that the
    original floating-point wrenches lie within ``eps_q`` (in ``l_inf``) of the
    rationalized nominal wrenches ``w0_q``, preventing a coarse ``max_den`` from
    certifying only a shifted proxy grasp.
    """
    pts = np.asarray(points, dtype=float)
    nms = np.asarray(normals, dtype=float)
    nms = nms / np.linalg.norm(nms, axis=1, keepdims=True)
    m = len(pts)
    if m < 4:
        raise ValueError("Need at least 4 candidate 2D contacts")

    if m > max_candidates:
        sel = np.linspace(0, m - 1, max_candidates, dtype=int)
    else:
        sel = np.arange(m)

    wrenches = np.column_stack([nms[:, 0], nms[:, 1], pts[:, 0] * nms[:, 1] - pts[:, 1] * nms[:, 0]])

    best_score = -1.0
    best_tuple: Tuple[int, ...] | None = None
    for comb in itertools.combinations(sel.tolist(), 4):
        idx = list(comb)
        w_sub = wrenches[idx]
        sc = _score_augmented_float(w_sub)
        if sc <= 0:
            continue
        if objective == "q1":
            aug = np.vstack([w_sub.T, np.ones(4)])
            B = np.linalg.inv(aug)
            sc = float(np.min(B[:, -1])) / (4.0 * float(np.max(np.sum(np.abs(B), axis=1))))
        if sc > best_score:
            best_score = sc
            best_tuple = tuple(idx)

    if best_tuple is None:
        raise RuntimeError("No frictionless 4-finger form-closure grasp found among candidates")

    p0_q = [_rationalize_vec(pts[i], max_den) for i in best_tuple]
    n0_q = [rationalize_unit_normal_2d(nms[i], max_den) for i in best_tuple]
    w0_q = [wrench_2d_q(p0_q[j], n0_q[j]) for j in range(4)]
    B0_q = exact_inv_q(aug_wrench_mat_q(w0_q))
    C0_q = row_sum_inf_norm_q(B0_q)
    lam_min_q = min_barycentric_q(B0_q)
    if lam_min_q <= 0:
        raise RuntimeError("Rationalization lost strict positive barycentric margin; increase max_den")
    eps_exact = max_icr_epsilon_q(3, C0_q, lam_min_q)
    eps_q = _shrink_nice_rational(eps_exact)
    res = verify_form_closure_icr(w0_q, B0_q, C0_q, lam_min_q, eps_q)
    if not res.valid:
        raise RuntimeError(f"Exact rational verification failed: {res.failed_checks()}")

    if require_original_covered:
        w_orig = wrenches[list(best_tuple)]
        w_rat = np.array([[float(x) for x in col] for col in w0_q], dtype=float)
        drift = float(np.max(np.abs(w_orig - w_rat)))
        if drift > float(eps_q):
            raise RuntimeError(
                f"Rationalization error ({drift:.3e}) exceeds certified eps ({float(eps_q):.3e}); "
                f"increase max_den (currently {max_den})."
            )

    return SynthesizedCertificate(
        dim=2,
        mode="form_closure",
        indices=best_tuple,
        p0_q=p0_q,
        n0_q=n0_q,
        w0_q=w0_q,
        B0_q=B0_q,
        C0_q=C0_q,
        lam_min_q=lam_min_q,
        eps_q=eps_q,
        q1_q=lam_min_q / (4 * C0_q),
        result=res,
    )


def synthesize_form_closure_3d(
    points: np.ndarray,
    normals: np.ndarray,
    max_den: int = 50,
    n_trials: int = 4000,
    seed: int = 42,
    require_original_covered: bool = True,
) -> SynthesizedCertificate:
    """Select 7 spatial contacts with certified exact ``7x7`` rational inverse."""
    pts = np.asarray(points, dtype=float)
    nms = np.asarray(normals, dtype=float)
    nms = nms / np.linalg.norm(nms, axis=1, keepdims=True)
    m = len(pts)
    if m < 7:
        raise ValueError("Need at least 7 candidate 3D contacts")

    torques = np.cross(pts, nms)
    wrenches = np.hstack([nms, torques])

    best_score = -1.0
    best_tuple: Tuple[int, ...] | None = None
    if m <= 12:
        iterator = itertools.combinations(range(m), 7)
    else:
        rng = np.random.default_rng(seed)
        iterator = (tuple(sorted(rng.choice(m, size=7, replace=False).tolist())) for _ in range(n_trials))

    for comb in iterator:
        sc = _score_augmented_float(wrenches[list(comb)])
        if sc > best_score:
            best_score = sc
            best_tuple = comb

    if best_tuple is None:
        raise RuntimeError("No frictionless 7-finger 3D form-closure grasp found")

    p0_q = [_rationalize_vec(pts[i], max_den) for i in best_tuple]
    n0_q = [rationalize_unit_normal_3d(nms[i], max_den=max_den) for i in best_tuple]
    w0_q = [wrench_3d_q(p0_q[j], n0_q[j]) for j in range(7)]
    B0_q = exact_inv_q(aug_wrench_mat_q(w0_q))
    C0_q = row_sum_inf_norm_q(B0_q)
    lam_min_q = min_barycentric_q(B0_q)
    if lam_min_q <= 0:
        raise RuntimeError("Rationalization lost positive barycentric margin; increase max_den")
    eps_exact = max_icr_epsilon_q(6, C0_q, lam_min_q)
    eps_q = _shrink_nice_rational(eps_exact)
    res = verify_form_closure_icr(w0_q, B0_q, C0_q, lam_min_q, eps_q)
    if not res.valid:
        raise RuntimeError(f"Exact 3D verification failed: {res.failed_checks()}")

    if require_original_covered:
        w_orig = wrenches[list(best_tuple)]
        w_rat = np.array([[float(x) for x in col] for col in w0_q], dtype=float)
        drift = float(np.max(np.abs(w_orig - w_rat)))
        if drift > float(eps_q):
            raise RuntimeError(
                f"Rationalization error ({drift:.3e}) exceeds certified eps ({float(eps_q):.3e}); "
                f"increase max_den (currently {max_den})."
            )

    return SynthesizedCertificate(
        dim=3,
        mode="form_closure",
        indices=best_tuple,
        p0_q=p0_q,
        n0_q=n0_q,
        w0_q=w0_q,
        B0_q=B0_q,
        C0_q=C0_q,
        lam_min_q=lam_min_q,
        eps_q=eps_q,
        q1_q=lam_min_q / (4 * C0_q),
        result=res,
    )


def synthesize_coulomb_2d(
    points: np.ndarray,
    normals: np.ndarray,
    mu_min: float | Fraction = Fraction(1, 2),
    max_den: int = 50,
    require_original_covered: bool = True,
) -> SynthesizedCertificate:
    """Given ``m`` planar contacts (e.g. 2, 3, or 4 fingers), choose 4 primitive friction-cone rays.

    Rationalizes nominal normals via exact stereographic projection
    (:func:`rationalize_unit_normal_2d`) so ``||n0_q[k]||_2 == 1`` identically in ``Q``,
    matching ``GraspCert.verifyCoulombICR2D`` and guaranteeing non-vacuous exported theorems.
    """
    pts = np.asarray(points, dtype=float)
    nms = np.asarray(normals, dtype=float)
    nms = nms / np.linalg.norm(nms, axis=1, keepdims=True)
    m = len(pts)
    mu_q = to_fraction(mu_min)
    mu_f = float(mu_q)

    # Candidate rays: (finger_idx, s in {-1, 0, 1})
    rays = [(k, s) for k in range(m) for s in (-1, 0, 1)]
    ray_w = []
    for k, s in rays:
        d = np.array([nms[k, 0] - s * mu_f * nms[k, 1], nms[k, 1] + s * mu_f * nms[k, 0]])
        ray_w.append([d[0], d[1], pts[k, 0] * d[1] - pts[k, 1] * d[0]])
    ray_w_arr = np.asarray(ray_w, dtype=float)

    best_score = -1.0
    best_rays: Tuple[Tuple[int, int], ...] | None = None
    for comb in itertools.combinations(range(len(rays)), 4):
        sc = _score_augmented_float(ray_w_arr[list(comb)])
        if sc > best_score:
            best_score = sc
            best_rays = tuple(rays[i] for i in comb)

    if best_rays is None:
        raise RuntimeError("No 2D Coulomb force-closure ray subset found")

    p0_q = [_rationalize_vec(pts[k], max_den) for k in range(m)]
    n0_q = [rationalize_unit_normal_2d(nms[k], max_den) for k in range(m)]
    ray_idx = tuple(r[0] for r in best_rays)
    ray_s_q = [Fraction(r[1], 1) for r in best_rays]
    w0_q = [wrench_2d_q(p0_q[ray_idx[j]], cone_ray_2d_q(n0_q[ray_idx[j]], ray_s_q[j], mu_q)) for j in range(4)]
    B0_q = exact_inv_q(aug_wrench_mat_q(w0_q))
    C0_q = row_sum_inf_norm_q(B0_q)
    lam_min_q = min_barycentric_q(B0_q)
    if lam_min_q <= 0:
        raise RuntimeError("Rationalization lost strict positive barycentric margin; increase max_den")
    eps_exact = max_icr_epsilon_q(3, C0_q, lam_min_q)
    eps_q = _shrink_nice_rational(eps_exact)

    max_r_sq = max(pt[0] * pt[0] + pt[1] * pt[1] for pt in p0_q)
    R_num = int(np.ceil(float(np.sqrt(float(max_r_sq))) * 10))
    R_q = Fraction(max(R_num, 1), 10)
    while R_q * R_q < max_r_sq:
        R_q += Fraction(1, 10)
    M = 1 + mu_q
    # Equal split delta_p = delta_n = delta
    delta_raw = eps_q / max(M, M * (R_q + 1))
    delta_q = _shrink_nice_rational(delta_raw)

    res = verify_coulomb_icr_2d(
        p0_q, n0_q, ray_idx, ray_s_q, B0_q, R_q, C0_q, lam_min_q, mu_q, delta_q, delta_q
    )
    if not res.valid:
        raise RuntimeError(f"Coulomb 2D verification failed: {res.failed_checks()}")

    if require_original_covered:
        p_rat = np.array([[float(x) for x in pt] for pt in p0_q], dtype=float)
        n_rat = np.array([[float(x) for x in nm] for nm in n0_q], dtype=float)
        dp_err = float(np.max(np.linalg.norm(pts - p_rat, axis=1)))
        dn_err = float(np.max(np.linalg.norm(nms - n_rat, axis=1)))
        if dp_err > float(delta_q) or dn_err > float(delta_q):
            raise RuntimeError(
                f"Rationalization drift (dp={dp_err:.3e}, dn={dn_err:.3e}) exceeds certified "
                f"radius delta={float(delta_q):.3e}; increase max_den (currently {max_den})."
            )

    return SynthesizedCertificate(
        dim=2,
        mode="coulomb_2d",
        indices=tuple(range(m)),
        p0_q=p0_q,
        n0_q=n0_q,
        w0_q=w0_q,
        B0_q=B0_q,
        C0_q=C0_q,
        lam_min_q=lam_min_q,
        eps_q=eps_q,
        q1_q=lam_min_q / (4 * C0_q),
        result=res,
        ray_idx=ray_idx,
        ray_s_q=ray_s_q,
        mu_min_q=mu_q,
        R_q=R_q,
        delta_p_q=delta_q,
        delta_n_q=delta_q,
    )


def _format_mat_lean(M: MatQ, indent: str = "    ") -> str:
    rows = []
    for row in M:
        rows.append(", ".join(format_q(v) for v in row))
    return "!![ " + f";\n{indent}".join(rows) + " ]"


def export_lean_certificate(
    cert: SynthesizedCertificate,
    name: str = "exported_grasp",
    out_path: str | Path | None = None,
) -> str:
    """Emit a self-contained Lean 4 file kernel-verifying ``cert`` via ``by decide +kernel``.

    The generated theorem invokes ``GraspCert.verifyFormClosureICR_sound`` (for
    ``mode == "form_closure"``) or ``GraspCert.verifyCoulombICR2D_sound`` (for
    ``mode == "coulomb_2d"``).
    """
    if cert.mode == "form_closure":
        d = 3 if cert.dim == 2 else 6
        n = d + 1
        w_rows = ",\n     ".join(
            "![" + ", ".join(format_q(x) for x in col) + "]" for col in cert.w0_q
        )
        code = f"""import GraspCert

/-! Auto-generated exact rational grasp certificate `{name}` ({cert.dim}D form-closure). -/

namespace GraspCert.Exported

def {name}_w0Q : Fin {n} → Fin {d} → ℚ :=
  ![ {w_rows} ]

def {name}_B0Q : Matrix (Fin {n}) (Fin {n}) ℚ :=
  {_format_mat_lean(cert.B0_q)}

theorem {name}_check :
    verifyFormClosureICR {name}_w0Q {name}_B0Q
      {format_q(cert.C0_q)} {format_q(cert.lam_min_q)} {format_q(cert.eps_q)} = true := by
  decide +kernel

theorem {name}_certified (w : Fin {n} → Vec {d})
    (hw : ∀ j i, |w j i - ({name}_w0Q j i : ℝ)| ≤ ({format_q(cert.eps_q)} : ℝ)) :
    HasQualityQ1 w (({format_q(cert.lam_min_q)} : ℝ) / (4 * ({format_q(cert.C0_q)} : ℝ))) ∧
      HasQualityQ1_L2 w (({format_q(cert.lam_min_q)} : ℝ) / (4 * ({format_q(cert.C0_q)} : ℝ))) ∧
      HasFormClosure w := by
  have h := verifyFormClosureICR_sound {name}_w0Q {name}_B0Q
    {format_q(cert.C0_q)} {format_q(cert.lam_min_q)} {format_q(cert.eps_q)} {name}_check w
    (fun j i => by push_cast; exact hw j i)
  push_cast at h
  exact h

#print axioms {name}_certified

end GraspCert.Exported
"""
    elif cert.mode == "coulomb_2d":
        assert cert.ray_idx is not None and cert.ray_s_q is not None
        assert cert.mu_min_q is not None and cert.R_q is not None
        assert cert.delta_p_q is not None and cert.delta_n_q is not None
        m = len(cert.p0_q)
        p_rows = ", ".join(f"({format_q(pt[0])}, {format_q(pt[1])})" for pt in cert.p0_q)
        n_rows = ", ".join(f"({format_q(nm[0])}, {format_q(nm[1])})" for nm in cert.n0_q)
        idx_rows = ", ".join(str(i) for i in cert.ray_idx)
        s_rows = ", ".join(format_q(v) for v in cert.ray_s_q)
        code = f"""import GraspCert

/-! Auto-generated exact rational 2D Coulomb force-closure certificate `{name}`. -/

namespace GraspCert.Exported

def {name}_p0Q : Fin {m} → ℚ × ℚ := ![ {p_rows} ]
def {name}_n0Q : Fin {m} → ℚ × ℚ := ![ {n_rows} ]
def {name}_idx : Fin 4 → Fin {m} := ![ {idx_rows} ]
def {name}_sQ : Fin 4 → ℚ := ![ {s_rows} ]

def {name}_B0Q : Matrix (Fin 4) (Fin 4) ℚ :=
  {_format_mat_lean(cert.B0_q)}

theorem {name}_check :
    verifyCoulombICR2D {name}_p0Q {name}_n0Q {name}_idx {name}_sQ {name}_B0Q
      {format_q(cert.R_q)} {format_q(cert.C0_q)} {format_q(cert.lam_min_q)}
      {format_q(cert.mu_min_q)} {format_q(cert.delta_p_q)} {format_q(cert.delta_n_q)} = true := by
  decide +kernel

theorem {name}_certified (p n : Fin {m} → Pt2) {{μ : ℝ}}
    (hμ : ({format_q(cert.mu_min_q)} : ℝ) ≤ μ)
    (hn : ∀ k, (n k).1 ^ 2 + (n k).2 ^ 2 = 1)
    (hdp : ∀ k, ((p k).1 - ({name}_p0Q k).1) ^ 2 + ((p k).2 - ({name}_p0Q k).2) ^ 2 ≤
      ({format_q(cert.delta_p_q)} : ℝ) ^ 2)
    (hdn : ∀ k, ((n k).1 - ({name}_n0Q k).1) ^ 2 + ((n k).2 - ({name}_n0Q k).2) ^ 2 ≤
      ({format_q(cert.delta_n_q)} : ℝ) ^ 2) :
    HasQualityQ1
      (fun j => wrench2D (p ({name}_idx j))
        (coneRay2D (n ({name}_idx j)) ({name}_sQ j : ℝ) ({format_q(cert.mu_min_q)} : ℝ)))
      (({format_q(cert.lam_min_q)} : ℝ) / (4 * ({format_q(cert.C0_q)} : ℝ))) ∧
      HasForceClosure2D p n μ := by
  have h := verifyCoulombICR2D_sound {name}_p0Q {name}_n0Q {name}_idx {name}_sQ {name}_B0Q
    {format_q(cert.R_q)} {format_q(cert.C0_q)} {format_q(cert.lam_min_q)}
    {format_q(cert.mu_min_q)} {format_q(cert.delta_p_q)} {format_q(cert.delta_n_q)}
    {name}_check p n
    (by push_cast; exact hμ) hn
    (fun k => by push_cast; exact hdp k)
    (fun k => by push_cast; exact hdn k)
  push_cast at h
  exact h

#print axioms {name}_certified

end GraspCert.Exported
"""
    else:
        raise ValueError(f"Unsupported certificate mode: {cert.mode}")

    if out_path is not None:
        Path(out_path).write_text(code, encoding="utf-8")
    return code


def export_scan_lean_certificate(
    plan: object,
    name: str = "scanned_grasp",
    out_path: str | Path | None = None,
) -> str:
    """Emit a self-contained Lean 4 kernel certificate for a valid :class:`ScanGraspPlan`.

    Supports ``verifyMesoRoughCoulombICR3D`` (``meso3d``),
    ``verifyMesoRoughCoulombICR2D`` (``depth25d``),
    ``verifyRegTetraCage3D`` (``cage3d``), and ``verifyQuadCage2D`` (``cage2d``) using
    ``by decide +kernel`` and the soundness theorems in ``GraspCert``.
    """
    valid = getattr(plan, "valid", False)
    payload = getattr(plan, "cert_payload", None)
    if not valid or not isinstance(payload, dict) or "verifier" not in payload:
        raise ValueError("Cannot export Lean 4 certificate from an invalid scan grasp plan.")

    verifier = payload["verifier"]
    if verifier == "verifyMesoRoughCoulombICR3D":
        p0_q = payload["p0_q"]
        n0_q = payload["n0_q"]
        idx = payload["idx"]
        t_q = payload["t_q"]
        B0_q = payload["B0_q"]
        m = len(p0_q)
        p_rows = ",\n     ".join("![" + ", ".join(format_q(c) for c in pt) + "]" for pt in p0_q)
        n_rows = ",\n     ".join("![" + ", ".join(format_q(c) for c in nm) + "]" for nm in n0_q)
        t_rows = ",\n     ".join("![" + ", ".join(format_q(c) for c in tv) + "]" for tv in t_q)
        idx_rows = ", ".join(str(i) for i in idx)
        code = f"""import GraspCert

/-! Auto-generated exact rational 3D meso-rough Coulomb certificate `{name}` (Theorem 6.4b). -/

namespace GraspCert.Exported

def {name}_p0Q : Fin {m} → Fin 3 → ℚ :=
  ![ {p_rows} ]

def {name}_n0Q : Fin {m} → Fin 3 → ℚ :=
  ![ {n_rows} ]

def {name}_idx : Fin 7 → Fin {m} := ![ {idx_rows} ]

def {name}_tQ : Fin 7 → Fin 3 → ℚ :=
  ![ {t_rows} ]

def {name}_B0Q : Matrix (Fin 7) (Fin 7) ℚ :=
  {_format_mat_lean(B0_q)}

def {name}_C0 : ℚ := {format_q(payload["C0_q"])}
def {name}_theta : ℚ := {format_q(payload["theta_q"])}
def {name}_delta_b : ℚ := {format_q(payload["delta_b_q"])}
def {name}_lam_eff : ℚ := {format_q(payload["lam_eff_q"])}
def {name}_mu_min : ℚ := {format_q(payload["mu_min_q"])}
def {name}_mu_eff : ℚ := {format_q(payload["mu_eff_q"])}
def {name}_R_tip : ℚ := {format_q(payload["R_tip_q"])}
def {name}_eta : ℚ := {format_q(payload["eta_q"])}
def {name}_s_alpha : ℚ := {format_q(payload["s_alpha_q"])}
def {name}_delta_p : ℚ := {format_q(payload["delta_p_q"])}

theorem {name}_check :
    verifyMesoRoughCoulombICR3D {name}_p0Q {name}_n0Q {name}_idx {name}_tQ {name}_B0Q
      {name}_C0 {name}_theta {name}_delta_b {name}_lam_eff
      {name}_mu_min {name}_mu_eff {name}_R_tip {name}_eta {name}_s_alpha {name}_delta_p = true := by
  decide +kernel

theorem {name}_certified (p c : Fin {m} → Pt3) {{μ : ℝ}}
    (hμ : ({name}_mu_min : ℝ) ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => c k i - p k i) = ({name}_R_tip : ℝ))
    (hinner : ∀ k, ({name}_R_tip : ℝ) - ({name}_eta : ℝ) ≤
      ∑ i : Fin 3, (c k i - ({name}_p0Q k i : ℝ)) * (-({name}_n0Q k i : ℝ)))
    (houter : ∀ k,
      ∑ i : Fin 3, (p k i - ({name}_p0Q k i : ℝ)) * (-({name}_n0Q k i : ℝ)) ≤ ({name}_eta : ℝ))
    (hdp : ∀ k, ∑ i : Fin 3, (p k i - ({name}_p0Q k i : ℝ)) ^ 2 ≤ ({name}_delta_p : ℝ) ^ 2) :
    let n_eff : Fin {m} → Pt3 := fun k i => ({name}_R_tip : ℝ)⁻¹ * (p k i - c k i)
    HasQualityQ1
      (fun j => wrench3D (p ({name}_idx j))
        (coneRay3D (fun q => ({name}_n0Q ({name}_idx j) q : ℝ))
          (fun q => ({name}_tQ j q : ℝ)) ({name}_mu_eff : ℝ)))
      (({name}_lam_eff : ℝ) * (1 - ({name}_theta : ℝ)) / ({name}_C0 : ℝ)) ∧
      HasForceClosure3D p n_eff μ :=
  verifyMesoRoughCoulombICR3D_sound {name}_p0Q {name}_n0Q {name}_idx {name}_tQ {name}_B0Q
    {name}_C0 {name}_theta {name}_delta_b {name}_lam_eff
    {name}_mu_min {name}_mu_eff {name}_R_tip {name}_eta {name}_s_alpha {name}_delta_p
    {name}_check p c hμ hcp hinner houter hdp

#print axioms {name}_certified

end GraspCert.Exported
"""
    elif verifier == "verifyMesoRoughCoulombICR2D":
        p0_q = payload["p0_q"]
        n0_q = payload["n0_q"]
        idx = payload["idx"]
        s_q = payload["s_q"]
        B0_q = payload["B0_q"]
        m = len(p0_q)
        p_rows = ", ".join(f"({format_q(pt[0])}, {format_q(pt[1])})" for pt in p0_q)
        n_rows = ", ".join(f"({format_q(nm[0])}, {format_q(nm[1])})" for nm in n0_q)
        idx_rows = ", ".join(str(i) for i in idx)
        s_rows = ", ".join(format_q(v) for v in s_q)
        code = f"""import GraspCert

/-! Auto-generated exact rational 2D meso-rough Coulomb certificate `{name}` (Theorem 6.4a). -/

namespace GraspCert.Exported

def {name}_p0Q : Fin {m} → ℚ × ℚ := ![ {p_rows} ]
def {name}_n0Q : Fin {m} → ℚ × ℚ := ![ {n_rows} ]
def {name}_idx : Fin 4 → Fin {m} := ![ {idx_rows} ]
def {name}_sQ : Fin 4 → ℚ := ![ {s_rows} ]

def {name}_B0Q : Matrix (Fin 4) (Fin 4) ℚ :=
  {_format_mat_lean(B0_q)}

def {name}_C0 : ℚ := {format_q(payload["C0_q"])}
def {name}_theta : ℚ := {format_q(payload["theta_q"])}
def {name}_delta_b : ℚ := {format_q(payload["delta_b_q"])}
def {name}_lam_eff : ℚ := {format_q(payload["lam_eff_q"])}
def {name}_mu_min : ℚ := {format_q(payload["mu_min_q"])}
def {name}_mu_eff : ℚ := {format_q(payload["mu_eff_q"])}
def {name}_R_tip : ℚ := {format_q(payload["R_tip_q"])}
def {name}_eta : ℚ := {format_q(payload["eta_q"])}
def {name}_s_alpha : ℚ := {format_q(payload["s_alpha_q"])}
def {name}_delta_p : ℚ := {format_q(payload["delta_p_q"])}

theorem {name}_check :
    verifyMesoRoughCoulombICR2D {name}_p0Q {name}_n0Q {name}_idx {name}_sQ {name}_B0Q
      {name}_C0 {name}_theta {name}_delta_b {name}_lam_eff
      {name}_mu_min {name}_mu_eff {name}_R_tip {name}_eta {name}_s_alpha {name}_delta_p = true := by
  decide +kernel

theorem {name}_certified (p c : Fin {m} → Pt2) {{μ : ℝ}}
    (hμ : ({name}_mu_min : ℝ) ≤ μ)
    (hcp : ∀ k, eucNorm (fun i => pt2ToFin2 (c k) i - pt2ToFin2 (p k) i) = ({name}_R_tip : ℝ))
    (hinner : ∀ k, ({name}_R_tip : ℝ) - ({name}_eta : ℝ) ≤
      ∑ i : Fin 2, (pt2ToFin2 (c k) i - pt2ToFin2 (({name}_p0Q k).1, ({name}_p0Q k).2) i) *
        (-pt2ToFin2 (({name}_n0Q k).1, ({name}_n0Q k).2) i))
    (houter : ∀ k,
      ∑ i : Fin 2, (pt2ToFin2 (p k) i - pt2ToFin2 (({name}_p0Q k).1, ({name}_p0Q k).2) i) *
        (-pt2ToFin2 (({name}_n0Q k).1, ({name}_n0Q k).2) i) ≤ ({name}_eta : ℝ))
    (hdp : ∀ k, ((p k).1 - ({name}_p0Q k).1) ^ 2 + ((p k).2 - ({name}_p0Q k).2) ^ 2 ≤
      ({name}_delta_p : ℝ) ^ 2) :
    let n_eff : Fin {m} → Pt2 := fun k =>
      (({name}_R_tip : ℝ)⁻¹ * ((p k).1 - (c k).1), ({name}_R_tip : ℝ)⁻¹ * ((p k).2 - (c k).2))
    HasQualityQ1
      (fun j => wrench2D (p ({name}_idx j))
        (coneRay2D (({name}_n0Q ({name}_idx j)).1, ({name}_n0Q ({name}_idx j)).2)
          ({name}_sQ j : ℝ) ({name}_mu_eff : ℝ)))
      (({name}_lam_eff : ℝ) * (1 - ({name}_theta : ℝ)) / ({name}_C0 : ℝ)) ∧
      HasForceClosure2D p n_eff μ :=
  verifyMesoRoughCoulombICR2D_sound {name}_p0Q {name}_n0Q {name}_idx {name}_sQ {name}_B0Q
    {name}_C0 {name}_theta {name}_delta_b {name}_lam_eff
    {name}_mu_min {name}_mu_eff {name}_R_tip {name}_eta {name}_s_alpha {name}_delta_p
    {name}_check p c hμ hcp hinner houter hdp

#print axioms {name}_certified

end GraspCert.Exported
"""
    elif verifier == "verifyRegTetraCage3D":
        code = f"""import GraspCert

/-! Auto-generated exact rational frictionless 3D 4-sphere caging certificate `{name}` (Theorem 7.3b). -/

namespace GraspCert.Exported

def {name}_D_sq : ℚ := {format_q(payload["D_sq_q"])}
def {name}_R_tip : ℚ := {format_q(payload["R_tip_q"])}
def {name}_r_in : ℚ := {format_q(payload["r_in_q"])}

theorem {name}_check :
    verifyRegTetraCage3D {name}_D_sq {name}_R_tip {name}_r_in = true := by
  decide +kernel

theorem {name}_certified (Ω : Set (Fin 3 → ℝ))
    (hinner : ∀ p, eucNorm p ≤ ({name}_r_in : ℝ) → p ∈ Ω)
    (x : ℝ → Fin 3 → ℝ) (Q : ℝ → Matrix (Fin 3) (Fin 3) ℝ)
    (hQ : ∀ t, (Q t).transpose * Q t = 1)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0)
    (hx1 : ∃ f, Real.sqrt (({name}_D_sq : ℝ) / 3) ≤ eucDot (x 1) (regTetraNu f)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + (Q t).mulVec p i) -
        regTetraVerts (Real.sqrt (({name}_D_sq : ℝ) / 3)) j i) < ({name}_R_tip : ℝ) :=
  verifyRegTetraCage3D_sound {name}_D_sq {name}_R_tip {name}_r_in {name}_check
    Ω hinner x Q hQ hx_cont hx0 hx1

#print axioms {name}_certified

end GraspCert.Exported
"""
    elif verifier == "verifyQuadCage2D":
        code = f"""import GraspCert

/-! Auto-generated exact rational frictionless 2D 4-finger caging certificate `{name}` (Theorem 7.3a). -/

namespace GraspCert.Exported

def {name}_d : ℚ := {format_q(payload["d_q"])}
def {name}_s : ℚ := {format_q(payload["s_q"])}
def {name}_R_tip : ℚ := {format_q(payload["R_tip_q"])}
def {name}_r_in : ℚ := {format_q(payload["r_in_q"])}

theorem {name}_check :
    verifyQuadCage2D {name}_d {name}_s {name}_R_tip {name}_r_in = true := by
  decide +kernel

theorem {name}_certified (Ω : Set (Fin 2 → ℝ))
    (hinner : ∀ p, eucNorm p ≤ ({name}_r_in : ℝ) → p ∈ Ω)
    (x : ℝ → Fin 2 → ℝ) (θ : ℝ → ℝ)
    (hx_cont : ContinuousOn x (Set.Icc 0 1))
    (hx0 : x 0 = 0)
    (hx1 : ∃ j, quadCageBeta ({name}_d : ℝ) ({name}_s : ℝ) j ≤ eucDot (x 1) (quadCageNu j)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ j : Fin 4, ∃ p ∈ Ω,
      eucNorm (fun i => (x t i + rot2Fin (θ t) p i) -
        quadCage ({name}_d : ℝ) ({name}_s : ℝ) j i) < ({name}_R_tip : ℝ) :=
  verifyQuadCage2D_sound {name}_d {name}_s {name}_R_tip {name}_r_in {name}_check
    Ω hinner x θ hx_cont hx0 hx1

#print axioms {name}_certified

end GraspCert.Exported
"""
    else:
        raise ValueError(f"Unsupported scan verifier for Lean export: {verifier}")

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(code, encoding="utf-8")
    return code


def lean_check_file(
    lean_file: str | Path,
    grasp_lean_dir: str | Path | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    """Invoke ``lake env lean <lean_file>`` against the built ``GraspCert`` project."""
    if grasp_lean_dir is None:
        grasp_lean_dir = Path(__file__).resolve().parent.parent / "grasp_lean"
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    if elan_bin not in env.get("PATH", ""):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return subprocess.run(
        ["lake", "env", "lean", str(Path(lean_file).resolve())],
        cwd=str(Path(grasp_lean_dir).resolve()),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
