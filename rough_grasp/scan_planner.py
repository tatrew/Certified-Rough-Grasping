"""Certified 4-finger grasp planning directly on 3D and 2.5D surface scans.

Consumes :class:`~rough_grasp.scan_io.ScanCloud` or :class:`~rough_grasp.scan_io.DepthScan`
objects (loaded from ``.ply``, ``.obj``, ``.stl``, ``.xyz``, ``.npy``, or 16-bit RealSense /
GelSight depth images) and produces:

* Four world-frame metric contact coordinates, inward approach normals, spherical fingertip
  centers, and pre-grasp standoff poses.
* An exact rational ``ℚ`` certificate checked against the exact mirrors of the Lean 4 kernel
  verifiers in ``grasp_lean/GraspCert/RationalVerifiers.lean``:

  - ``meso3d`` — 4 spatial fingers with exact Pythagorean-quadruple normals
    (``nx² + ny² + nz² = 1`` in ``ℚ``) and conservative patch-slab roughness ``η`` measured
    directly relative to the *rationalized* planes, verified via
    :func:`~rough_grasp.macro_rough.verify_meso_rough_coulomb_3d`.
  - ``cage3d`` — 4 frictionless (``μ = 0``), normal-free spherical fingers forming a rotated
    regular tetrahedron strictly outside the scan, verified via
    :func:`~rough_grasp.macro_rough.verify_caging_3d` (with exact point-to-triangle inscribed
    radius when mesh faces are present).
  - ``depth25d`` — unbiased, monotone-warp-invariant ``S_α`` candidate ranking via
    :func:`~rough_grasp.macro_rough.propose_grasps_25d`, followed by conservative horizontal
    patch-slab certification via :func:`~rough_grasp.macro_rough.verify_meso_rough_coulomb_2d`
    (and optional ``verify_caging_2d`` diagnostic), lifted back into 3D metric coordinates.
  - ``auto`` — dispatches ``depth25d`` for 2.5D depth rasters; for 3D clouds runs ``meso3d``
    and falls back to ``cage3d`` if Coulomb meso-certification is infeasible.

**Scope of guarantee (honesty note):** because a scan is a discrete sample, ``eta_scan_m``
bounds the deviation of *recorded scan points* inside each expanded contact footprint
``r >= sqrt(4 * eta * R_tip)`` plus the user-supplied ``sensor_noise_m`` margin. The
resulting Lean 4 proof holds unconditionally for every continuous surface lying inside the
certified slab (or containing the inscribed core ball for ``cage3d``) with ``μ >= μ_min``.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np

from .core import (
    CertificateResult,
    MatQ,
    aug_wrench_mat_q,
    cone_ray_2d_q,
    cone_ray_3d_q,
    exact_inv_q,
    row_sum_inf_norm_q,
    to_fraction,
    wrench_2d_q,
    wrench_3d_q,
)
from .macro_rough import (
    effective_mu_q,
    propose_grasps_25d,
    verify_caging_2d,
    verify_caging_3d,
    verify_meso_rough_coulomb_2d,
    verify_meso_rough_coulomb_3d,
)
from .scan_io import DepthScan, ScanCloud
from .synthesizer import (
    _score_augmented_float,
    _shrink_nice_rational,
    rationalize_unit_normal_2d,
    rationalize_unit_normal_3d,
)

F = Fraction
PlanMode = Literal["auto", "meso3d", "cage3d", "depth25d"]

# Compact exact unit-or-sub-unit 3D tangent generators (keep Lean `decide +kernel` fast)
_TANGENT_DIRS_3D_Q: List[Tuple[Fraction, Fraction, Fraction]] = [
    (F(1), F(0), F(0)),
    (F(-1), F(0), F(0)),
    (F(0), F(1), F(0)),
    (F(0), F(-1), F(0)),
    (F(0), F(0), F(1)),
    (F(0), F(0), F(-1)),
]

# Canonical regular tetrahedron unit vertices matching `regTetraVerts` in MacroCaging.lean
_TETRA_DIRS: np.ndarray = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ],
    dtype=np.float64,
) / math.sqrt(3.0)


@dataclass(frozen=True)
class ScanGraspPlan:
    """Result of certified 4-finger grasp synthesis on a 3D or 2.5D scan."""

    mode: Literal["meso3d", "cage3d", "depth25d"]
    valid: bool
    message: str
    points_world: np.ndarray  # (4, 3) meters — nominal contact points on surface
    normals_world: np.ndarray  # (4, 3) unit inward approach normals
    tip_centers_world: np.ndarray  # (4, 3) meters — spherical fingertip centers at grasp
    pregrasp_centers_world: np.ndarray  # (4, 3) meters — standoff centers before closing
    center_world: np.ndarray  # (3,) meters — normalization origin
    scale_r_m: float  # meters — characteristic normalization radius
    r_tip_m: float  # meters — fingertip spherical radius
    mu_min: float
    mu_eff: float | None
    sensor_noise_m: float
    patch_eta_m: np.ndarray  # (4,) meters — measured scan half-width per finger (or radial slack)
    patch_counts: Tuple[int, int, int, int]
    eta_cert_m: float | None
    delta_p_cert_m: float | None
    spike_chord_m: float | None
    spike_covered: bool
    q1_lower: float | None
    min_tip_clearance_m: float  # min_{i<j} ||c_i - c_j|| - 2 * r_tip_m
    result: CertificateResult | None
    cert_payload: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> Dict[str, Any]:
        """Serialize world coordinates, diagnostics, and exact ``ℚ`` certificate fractions."""

        def _conv(obj: Any) -> Any:
            if isinstance(obj, Fraction):
                return f"{obj.numerator}/{obj.denominator}" if obj.denominator != 1 else str(obj.numerator)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.floating, np.integer)):
                return obj.item()
            if isinstance(obj, (list, tuple)):
                return [_conv(x) for x in obj]
            if isinstance(obj, dict):
                return {str(k): _conv(v) for k, v in obj.items()}
            return obj

        return _conv(
            {
                "mode": self.mode,
                "status": "VALID" if self.valid else "INVALID",
                "valid": self.valid,
                "message": self.message,
                "units": "meters",
                "points_world_m": self.points_world,
                "points_world_mm": self.points_world * 1000.0,
                "normals_inward": self.normals_world,
                "tip_centers_world_m": self.tip_centers_world,
                "tip_centers_world_mm": self.tip_centers_world * 1000.0,
                "pregrasp_centers_world_m": self.pregrasp_centers_world,
                "center_world_m": self.center_world,
                "scale_r_m": self.scale_r_m,
                "r_tip_m": self.r_tip_m,
                "mu_min": self.mu_min,
                "mu_eff": self.mu_eff,
                "sensor_noise_m": self.sensor_noise_m,
                "patch_eta_m": self.patch_eta_m,
                "patch_counts": list(self.patch_counts),
                "eta_cert_m": self.eta_cert_m,
                "delta_p_cert_m": self.delta_p_cert_m,
                "spike_chord_m": self.spike_chord_m,
                "spike_covered": self.spike_covered,
                "q1_lower": self.q1_lower,
                "min_tip_clearance_m": self.min_tip_clearance_m,
                "checks": None if self.result is None else dict(self.result.checks),
                "cert_payload_q": self.cert_payload,
                "diagnostics": self.diagnostics,
            }
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_json_dict(), indent=2) + "\n", encoding="utf-8")
        return p


def _ceil_nice_rational(x: float, dens: Sequence[int] = (100, 200, 400, 500, 1000, 2000, 5000, 10000, 100000)) -> Fraction:
    """Return a compact rational strictly ``>= x`` (with small floating rounding guard)."""
    if x <= 0.0:
        return F(0, 1)
    x_guard = x * (1.0 + 1e-12)
    for d in dens:
        n = int(math.ceil(x_guard * d))
        if n >= 1 and (n / d - x) <= max(0.05 * x, 2.0 / dens[-1]):
            return F(n, d)
    d = dens[-1]
    return F(int(math.ceil(x_guard * d)), d)


def _floor_nice_rational(x: float, dens: Sequence[int] = (100, 200, 400, 500, 1000, 2000, 5000, 10000, 100000)) -> Fraction:
    """Return a compact positive rational ``<= x`` (or 0 if ``x <= 0``)."""
    if x <= 0.0:
        return F(0, 1)
    x_guard = x * (1.0 - 1e-12)
    for d in dens:
        n = int(math.floor(x_guard * d))
        if n >= 1 and (x - n / d) <= max(0.03 * x, 2.0 / dens[-1]):
            return F(n, d)
    d = dens[-1]
    return F(max(0, int(math.floor(x_guard * d))), d)


def _farthest_point_indices(pts: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Deterministic greedy farthest-point sampling indices."""
    n = len(pts)
    if k >= n:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, n))
    chosen = np.empty(k, dtype=int)
    chosen[0] = first
    min_d2 = np.sum((pts - pts[first]) ** 2, axis=1)
    for i in range(1, k):
        nxt = int(np.argmax(min_d2))
        chosen[i] = nxt
        d2 = np.sum((pts - pts[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return chosen


def _estimate_spacing(pts: np.ndarray, sample_n: int = 256) -> float:
    n = len(pts)
    if n < 2:
        return 0.05
    sub = pts[np.linspace(0, n - 1, min(n, sample_n), dtype=int)]
    d2 = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=2)
    np.fill_diagonal(d2, np.inf)
    return float(np.median(np.sqrt(np.min(d2, axis=1))))


def _min_pair_clearance(centers: np.ndarray, r_tip: float) -> float:
    m = len(centers)
    if m < 2:
        return math.inf
    best = math.inf
    for i in range(m):
        for j in range(i + 1, m):
            gap = float(np.linalg.norm(centers[i] - centers[j])) - 2.0 * r_tip
            if gap < best:
                best = gap
    return best


def _invalid_plan(
    mode: Literal["meso3d", "cage3d", "depth25d"],
    message: str,
    center: np.ndarray,
    scale_r: float,
    r_tip: float,
    mu_min: float,
    sensor_noise: float,
    diagnostics: Dict[str, Any] | None = None,
) -> ScanGraspPlan:
    zeros = np.zeros((4, 3), dtype=np.float64)
    return ScanGraspPlan(
        mode=mode,
        valid=False,
        message=message,
        points_world=zeros,
        normals_world=zeros,
        tip_centers_world=zeros,
        pregrasp_centers_world=zeros,
        center_world=center.copy(),
        scale_r_m=float(scale_r),
        r_tip_m=float(r_tip),
        mu_min=float(mu_min),
        mu_eff=None,
        sensor_noise_m=float(sensor_noise),
        patch_eta_m=np.full(4, np.nan, dtype=np.float64),
        patch_counts=(0, 0, 0, 0),
        eta_cert_m=None,
        delta_p_cert_m=None,
        spike_chord_m=None,
        spike_covered=False,
        q1_lower=None,
        min_tip_clearance_m=math.nan,
        result=None,
        cert_payload={},
        diagnostics=diagnostics or {},
    )


def _measure_patch_slab_3d(
    pts: np.ndarray,
    nms: np.ndarray,
    p0: np.ndarray,
    n_in: np.ndarray,
    r_tip: float,
    noise_norm: float,
    r_min: float,
    recenter: bool = True,
) -> Tuple[np.ndarray, float, int, bool]:
    """Conservatively measure local slab half-width ``eta`` for a 3D ball pad at ``(p0, n_in)``.

    Expands the footprint disk iteratively so its radius covers ``1.05 * sqrt(4 * (eta + noise) * r_tip)``.
    Returns ``(p_ref, eta_scan, n_patch_pts, globally_clear)``.
    """
    n_out = -n_in
    diff_all = pts - p0[None, :]
    h_all = diff_all @ n_out
    tang_all = diff_all - h_all[:, None] * n_out[None, :]
    rho2_all = np.sum(tang_all * tang_all, axis=1)
    # Retain all facing-side points (do not drop steep spikes/asperities by normal angle)
    front = h_all > -0.45

    r_foot = r_min
    eta = 0.0
    p_ref = p0.copy()
    count = 0
    for _ in range(6):
        mask = front & (rho2_all <= r_foot * r_foot)
        count = int(np.sum(mask))
        if count < 4:
            # Widen slightly to guarantee a non-degenerate sample
            cand_idx = np.where(front)[0]
            if len(cand_idx) < 4:
                return p_ref, math.inf, count, False
            nearest = cand_idx[np.argpartition(rho2_all[cand_idx], kth=3)[:4]]
            hs = h_all[nearest]
            count = 4
        else:
            hs = h_all[mask]

        h_max = float(np.max(hs))
        h_min = float(np.min(hs))
        if recenter:
            h_mid = 0.5 * (h_max + h_min)
            eta_new = 0.5 * (h_max - h_min)
            p_ref = p0 + h_mid * n_out
        else:
            eta_new = max(abs(h_max), abs(h_min))
            p_ref = p0.copy()

        eta_tot = eta_new + noise_norm
        if 2.0 * eta_tot >= r_tip:
            return p_ref, eta_new, count, False
        r_needed = max(r_min, 1.05 * math.sqrt(max(0.0, 4.0 * eta_tot * r_tip)))
        if r_needed <= r_foot * 1.02 + 1e-9:
            eta = eta_new
            break
        eta = eta_new
        r_foot = r_needed

    # Check global accessibility of a sphere parked at inner support p_ref + (r_tip - eta_tot) * n_out
    # outside the patch footprint (must clear all outside-patch points by full radius r_tip).
    eta_tot = eta + noise_norm
    c_inner = p_ref + (r_tip - eta_tot) * n_out
    d_c = np.linalg.norm(pts - c_inner[None, :], axis=1)
    outside_patch = ~(front & (rho2_all <= (1.15 * r_foot) ** 2))
    clear = bool(not np.any(d_c[outside_patch] < r_tip - 1e-6))
    return p_ref, eta, count, clear


def _componentwise_margin_q(
    B0_q: MatQ,
    torque_rows: Sequence[int],
    n_rays: int,
    mu_eff_q: Fraction,
) -> Tuple[Fraction, Fraction, Fraction, Fraction, Fraction] | None:
    """Compute exact tight ``(C0_q, theta_q, delta_b_q, lam_eff_q, delta_p_q)`` maximizing ``delta_p``."""
    C0_exact = row_sum_inf_norm_q(B0_q)
    C0_q = _ceil_nice_rational(float(C0_exact), dens=(10, 20, 50, 100, 500, 1000, 10000))
    if C0_q < C0_exact:
        C0_q = C0_exact

    last = n_rays - 1
    b_col = [B0_q[r][last] for r in range(n_rays)]
    lam_min = min(b_col)
    if lam_min <= 0:
        return None
    b_l1 = sum(abs(v) for v in b_col)
    t_row_sums = [sum(abs(B0_q[r][i]) for i in torque_rows) for r in range(n_rays)]
    max_t = max(t_row_sums)
    if max_t <= 0:
        # Degenerate zero sensitivity (practically impossible for full-rank grasp)
        dp_q = F(1, 10)
    else:
        scale_t = n_rays * (1 + mu_eff_q)
        scale_b = (1 + mu_eff_q) * b_l1
        # Target theta <= 1/2 and lam_eff >= (1/2) * lam_min => delta_b <= (1/4) * lam_min
        dp_theta = F(1, 2) / (max_t * scale_t)
        dp_bary = min(
            (F(1, 4) * b_col[r]) / (t_row_sums[r] * scale_b)
            for r in range(n_rays)
            if t_row_sums[r] > 0
        )
        dp_raw = min(dp_theta, dp_bary)
        dp_q = _shrink_nice_rational(dp_raw, safety=F(95, 100))
        if dp_q <= 0:
            dp_q = dp_raw * F(9, 10)

    dtau = (1 + mu_eff_q) * dp_q
    theta_exact = max_t * (n_rays * dtau)
    db_exact = max_t * (dtau * b_l1)
    if theta_exact >= 1:
        return None
    theta_q = _ceil_nice_rational(float(theta_exact), dens=(20, 50, 100, 200, 500, 1000, 10000))
    if theta_q < theta_exact or theta_q >= 1:
        theta_q = theta_exact
    db_q = _ceil_nice_rational(float(db_exact), dens=(20, 50, 100, 200, 500, 1000, 10000))
    if db_q < db_exact:
        db_q = db_exact
    lam_raw = min(b_col[r] - db_q / (1 - theta_q) for r in range(n_rays))
    if lam_raw <= 0:
        return None
    lam_eff_q = _shrink_nice_rational(lam_raw, safety=F(98, 100))
    if lam_eff_q <= 0 or any(db_q > (1 - theta_q) * (b_col[r] - lam_eff_q) for r in range(n_rays)):
        lam_eff_q = lam_raw
    return C0_q, theta_q, db_q, lam_eff_q, dp_q


def _pick_7_rays_3d(
    pts4: np.ndarray,
    nms4: np.ndarray,
    mu_eff: float,
    rng: np.random.Generator,
    n_samples: int = 240,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], float] | None:
    """Pick 7 Coulomb primitive rays spanning **all 4** fingers with maximal float ICR score."""
    cand_f: List[int] = []
    cand_t: List[int] = []
    cand_w: List[np.ndarray] = []
    t_arr = np.asarray([[float(c) for c in tv] for tv in _TANGENT_DIRS_3D_Q], dtype=np.float64)
    for k in range(4):
        nk = nms4[k]
        pk = pts4[k]
        # Keep the 4 tangent generators most orthogonal to nk (avoid nearly collinear rays)
        proj = t_arr - (t_arr @ nk)[:, None] * nk[None, :]
        pnorm = np.linalg.norm(proj, axis=1)
        order = np.argsort(-pnorm)[:4]
        for ti in order:
            if pnorm[ti] < 0.25:
                continue
            d = nk + mu_eff * proj[ti]
            w = np.concatenate([d, np.cross(pk, d)])
            cand_f.append(k)
            cand_t.append(int(ti))
            cand_w.append(w)

    if len(cand_w) < 7:
        return None
    W = np.asarray(cand_w, dtype=np.float64)
    by_finger: List[List[int]] = [[i for i, f in enumerate(cand_f) if f == k] for k in range(4)]
    if any(len(g) < 1 for g in by_finger):
        return None

    best_score = -1.0
    best_sel: List[int] | None = None
    all_idx = list(range(len(cand_w)))
    for _ in range(n_samples):
        # Guarantee every finger contributes at least 1 ray (4 forced + 3 additional)
        base = [g[int(rng.integers(0, len(g)))] for g in by_finger]
        rem = [i for i in all_idx if i not in base]
        extra = rng.choice(rem, size=3, replace=False).tolist()
        sel = base + extra
        sc = _score_augmented_float(W[sel])
        if sc > best_score:
            best_score = sc
            best_sel = sel

    if best_sel is None or best_score <= 0.0:
        return None
    return (
        tuple(cand_f[i] for i in best_sel),
        tuple(cand_t[i] for i in best_sel),
        best_score,
    )


def plan_meso_3d(
    cloud: ScanCloud,
    r_tip_m: float | None = None,
    mu_min: float = 0.8,
    sensor_noise_m: float = 0.0,
    max_den: int = 8,
    n_candidates: int = 40,
    n_quad_trials: int = 320,
    allow_crowned_pads: bool = True,
    require_spike_covered: bool = False,
    seed: int = 2026,
) -> ScanGraspPlan:
    """Synthesize an exact ``ℚ``-certified 4-finger meso-rough 3D Coulomb grasp (Theorem 6.4b)."""
    center = 0.5 * (cloud.bbox_min + cloud.bbox_max)
    pts_rel = cloud.points - center[None, :]
    scale_r = float(np.max(np.linalg.norm(pts_rel, axis=1)))
    if scale_r <= 1e-12:
        return _invalid_plan("meso3d", "Degenerate scan with zero spatial extent.", center, 0.0, 0.0, mu_min, sensor_noise_m)

    pts = pts_rel / scale_r
    nms = cloud.normals
    r_tip_val = (0.45 * scale_r) if r_tip_m is None else float(r_tip_m)
    r_tip_norm = r_tip_val / scale_r
    r_tip_q = to_fraction(r_tip_norm, max_denominator=100)
    if r_tip_q <= 0:
        return _invalid_plan("meso3d", "Fingertip radius r_tip must be positive.", center, scale_r, r_tip_val, mu_min, sensor_noise_m)
    r_tip_norm_f = float(r_tip_q)
    noise_norm = max(0.0, float(sensor_noise_m)) / scale_r
    mu_q = to_fraction(mu_min, max_denominator=100)
    mu_f = float(mu_q)

    # Max tilt angle permitted by friction cone: sin(alpha) < mu / sqrt(1 + mu^2)
    sin_max = mu_f / math.hypot(1.0, mu_f) if mu_f > 0 else 0.0
    cos_min = math.sqrt(max(0.0, 1.0 - sin_max * sin_max))
    eta_limit = 0.5 * r_tip_norm_f * (1.0 - cos_min)

    spacing = _estimate_spacing(pts)
    r_min = max(0.06, min(0.22, 2.2 * spacing))
    pool_idx = _farthest_point_indices(pts, min(len(pts), max(n_candidates * 2, 64)), seed=seed)

    # Score candidate patches by measured flatness eta_scan
    good_cands: List[Tuple[float, np.ndarray, np.ndarray, int]] = []
    min_seen_eta = math.inf
    for idx in pool_idx:
        p_ref, eta_s, cnt, clear = _measure_patch_slab_3d(
            pts, nms, pts[idx], nms[idx], r_tip_norm_f, noise_norm, r_min, recenter=True
        )
        if clear:
            min_seen_eta = min(min_seen_eta, eta_s)
        if clear and (eta_s + noise_norm) < 0.88 * eta_limit:
            good_cands.append((eta_s, p_ref, nms[idx], cnt))

    if len(good_cands) < 4:
        need_rtip = math.inf
        if math.isfinite(min_seen_eta) and (1.0 - cos_min) > 1e-9:
            need_rtip = 2.0 * (min_seen_eta + noise_norm) / (0.8 * (1.0 - cos_min)) * scale_r
        msg = (
            f"Only {len(good_cands)}/4 accessible low-roughness patches found "
            f"(eta_limit={eta_limit * scale_r * 1e3:.2f} mm for R_tip={r_tip_val * 1e3:.1f} mm, mu={mu_f:.2f}; "
            f"flattest patch eta={min_seen_eta * scale_r * 1e3:.2f} mm, sensor_noise={sensor_noise_m * 1e3:.2f} mm)."
        )
        if math.isfinite(need_rtip):
            msg += f" Try --r-tip >= {need_rtip:.4f} m, higher --mu, or --mode cage3d."
        return _invalid_plan(
            "meso3d",
            msg,
            center,
            scale_r,
            r_tip_val,
            mu_f,
            sensor_noise_m,
            diagnostics={"n_flat_candidates": len(good_cands), "eta_limit_m": eta_limit * scale_r, "min_patch_eta_m": min_seen_eta * scale_r},
        )

    good_cands.sort(key=lambda item: item[0])
    good_cands = good_cands[:n_candidates]
    c_eta = np.array([g[0] for g in good_cands], dtype=np.float64)
    c_pts = np.array([g[1] for g in good_cands], dtype=np.float64)
    c_nms = np.array([g[2] for g in good_cands], dtype=np.float64)

    rng = np.random.default_rng(seed)
    m = len(good_cands)
    ranked_quads: List[Tuple[float, Tuple[int, int, int, int], float]] = []
    # Mix farthest/spread normal coverage with random sampling
    n_iter = min(n_quad_trials * 4, math.comb(m, 4))
    seen_quads = set()
    for _ in range(n_iter):
        q = tuple(sorted(rng.choice(m, size=4, replace=False).tolist()))
        if q in seen_quads:
            continue
        seen_quads.add(q)
        ql = list(q)
        # Prefer well-separated normals spanning 3D positively (tetrahedral-like normal volume)
        n4 = c_nms[ql]
        aug_n = np.vstack([n4.T, np.ones(4)])
        vol = abs(float(np.linalg.det(aug_n)))
        if vol < 0.25:
            continue
        p4 = c_pts[ql]
        p_gap = _min_pair_clearance(p4, 0.12)
        if p_gap < 0.0:
            continue
        eta_max = float(np.max(c_eta[ql])) + noise_norm
        ca = 1.0 - 2.0 * eta_max / r_tip_norm_f
        sa = math.sqrt(max(0.0, 1.0 - ca * ca))
        if sa >= 0.94 * mu_f * ca:
            continue
        mu_eff_est = (mu_f * ca - sa) / (ca + mu_f * sa)
        if mu_eff_est < 0.08:
            continue
        tip4 = p4 - r_tip_norm_f * n4
        clearance = _min_pair_clearance(tip4, r_tip_norm_f)
        if (not allow_crowned_pads) and clearance <= 0.0:
            continue
        bonus = 1.5 if clearance > 0.0 else 0.7
        score = bonus * vol * mu_eff_est
        ranked_quads.append((score, q, mu_eff_est))

    if not ranked_quads:
        return _invalid_plan(
            "meso3d",
            "Could not find 4 spatially opposing low-roughness faces spanning 3D force-closure. Try --mode cage3d or higher --mu.",
            center,
            scale_r,
            r_tip_val,
            mu_f,
            sensor_noise_m,
            diagnostics={"n_flat_candidates": m},
        )

    ranked_quads.sort(key=lambda item: -item[0])
    best_plan: ScanGraspPlan | None = None
    best_obj = -1.0
    last_failure = "Ray selection or rational cone-shrinking failed."

    for _, q, mu_eff_est in ranked_quads[:28]:
        ql = list(q)
        for den_try in (max_den, max(max_den * 2, 16)):
            p0_q = [[to_fraction(float(x), max_denominator=den_try) for x in c_pts[i]] for i in ql]
            n0_q = [rationalize_unit_normal_3d(c_nms[i], max_den=den_try) for i in ql]
            p0_f = np.array([[float(x) for x in pt] for pt in p0_q], dtype=np.float64)
            n0_f = np.array([[float(x) for x in nm] for nm in n0_q], dtype=np.float64)

            # Re-measure local roughness directly relative to the EXACT rationalized (p0_q, n0_q)!
            etas_rat: List[float] = []
            counts_rat: List[int] = []
            all_clear = True
            for k in range(4):
                _, ek, cnt, clr = _measure_patch_slab_3d(
                    pts, nms, p0_f[k], n0_f[k], r_tip_norm_f, noise_norm, r_min, recenter=False
                )
                etas_rat.append(ek)
                counts_rat.append(cnt)
                all_clear &= clr
            if not all_clear or not all(math.isfinite(e) for e in etas_rat):
                last_failure = "Rationalized patch lost accessibility clearance."
                continue

            eta_req = max(etas_rat) + noise_norm
            eta_q = _ceil_nice_rational(eta_req)
            try:
                _, s_alpha_q, mu_eff_exact = effective_mu_q(mu_q, r_tip_q, eta_q, denom_scale=2000)
            except ValueError as exc:
                last_failure = str(exc)
                continue
            if mu_eff_exact <= F(1, 20):
                last_failure = f"Effective friction after cone-shrinking too small ({float(mu_eff_exact):.4f})."
                continue
            mu_eff_q = _floor_nice_rational(float(mu_eff_exact), dens=(10, 20, 40, 50, 100, 200, 500))
            if mu_eff_q <= 0:
                mu_eff_q = mu_eff_exact
            # Ensure s_alpha_q also stays compact while satisfying 1 - c_a^2 <= s_a^2 and shrink inequality
            c_a_q = F(1) - 2 * eta_q / r_tip_q
            s_compact = _ceil_nice_rational(float(s_alpha_q), dens=(50, 100, 200, 400, 500, 1000, 2000))
            if (
                F(1) - c_a_q * c_a_q <= s_compact * s_compact
                and s_compact <= mu_q * c_a_q
                and mu_eff_q * (c_a_q + mu_q * s_compact) <= mu_q * c_a_q - s_compact
            ):
                s_alpha_q = s_compact

            picked = _pick_7_rays_3d(p0_f, n0_f, float(mu_eff_q), rng)
            if picked is None:
                last_failure = "No full-rank 7-ray Coulomb subset spanning all 4 fingers."
                continue
            ray_idx, ray_tid, _ = picked
            t_q = [list(_TANGENT_DIRS_3D_Q[ti]) for ti in ray_tid]
            w0_q = [wrench_3d_q(p0_q[ray_idx[j]], cone_ray_3d_q(n0_q[ray_idx[j]], t_q[j], mu_eff_q)) for j in range(7)]
            try:
                B0_q = exact_inv_q(aug_wrench_mat_q(w0_q))
            except (ValueError, ZeroDivisionError):
                last_failure = "Rationalized augmented 7x7 wrench matrix became singular."
                continue

            margins = _componentwise_margin_q(B0_q, torque_rows=(3, 4, 5), n_rays=7, mu_eff_q=mu_eff_q)
            if margins is None:
                last_failure = "Positive barycentric margin lost after rationalization."
                continue
            C0_q, theta_q, db_q, lam_eff_q, dp_q = margins

            cert = verify_meso_rough_coulomb_3d(
                p0_q, n0_q, ray_idx, t_q, B0_q,
                C0_q, theta_q, db_q, lam_eff_q,
                mu_q, mu_eff_q, r_tip_q, eta_q, s_alpha_q, dp_q,
            )
            if not cert.valid:
                last_failure = f"Verifier rejected candidate: {cert.failed_checks()}"
                continue

            p_world = center[None, :] + scale_r * p0_f
            n_world = n0_f
            r_tip_world = float(r_tip_q) * scale_r
            tip_world = p_world - r_tip_world * n_world
            standoff = max(0.008, 0.22 * scale_r)
            pre_world = tip_world - standoff * n_world
            clearance_m = _min_pair_clearance(tip_world, r_tip_world)
            eta_cert_m = float(eta_q) * scale_r
            dp_cert_m = float(dp_q) * scale_r
            chord_m = math.sqrt(max(0.0, 4.0 * eta_cert_m * r_tip_world))
            spike_cov = bool(dp_cert_m >= chord_m)
            if require_spike_covered and not spike_cov:
                last_failure = (
                    f"Worst-case lateral spike chord ({chord_m * 1e3:.3f} mm) exceeds "
                    f"certified delta_p ({dp_cert_m * 1e3:.3f} mm)."
                )
                continue
            q1_val = float(cert.q1_lower) if cert.q1_lower is not None else 0.0
            obj = q1_val * (1.5 if clearance_m > 0.0 else 0.6) * (1.0 + 0.15 * (max_den / den_try))

            if obj > best_obj:
                best_obj = obj
                pad_note = "" if clearance_m > 0.0 else " (full spheres overlap; implies finite-aperture crowned pads)"
                spike_note = (
                    f" [spike_covered=True, chord={chord_m * 1e3:.2f} mm]"
                    if spike_cov
                    else f" [spike_covered=False: chord={chord_m * 1e3:.2f} mm > delta_p={dp_cert_m * 1e3:.2f} mm]"
                )
                best_plan = ScanGraspPlan(
                    mode="meso3d",
                    valid=True,
                    message=(
                        f"Certified 3D 4-finger meso-rough Coulomb grasp (verifyMesoRoughCoulombICR3D): "
                        f"Q1 >= {q1_val:.5f}, mu_eff = {float(mu_eff_q):.3f}, eta_cert = {eta_cert_m * 1e3:.3f} mm, "
                        f"delta_p = {dp_cert_m * 1e3:.3f} mm{pad_note}{spike_note}."
                    ),
                    points_world=p_world,
                    normals_world=n_world,
                    tip_centers_world=tip_world,
                    pregrasp_centers_world=pre_world,
                    center_world=center.copy(),
                    scale_r_m=scale_r,
                    r_tip_m=r_tip_world,
                    mu_min=float(mu_q),
                    mu_eff=float(mu_eff_q),
                    sensor_noise_m=float(sensor_noise_m),
                    patch_eta_m=np.asarray(etas_rat, dtype=np.float64) * scale_r,
                    patch_counts=(counts_rat[0], counts_rat[1], counts_rat[2], counts_rat[3]),
                    eta_cert_m=eta_cert_m,
                    delta_p_cert_m=dp_cert_m,
                    spike_chord_m=chord_m,
                    spike_covered=bool(dp_cert_m >= chord_m),
                    q1_lower=q1_val,
                    min_tip_clearance_m=clearance_m,
                    result=cert,
                    cert_payload={
                        "verifier": "verifyMesoRoughCoulombICR3D",
                        "p0_q": p0_q,
                        "n0_q": n0_q,
                        "idx": list(ray_idx),
                        "t_q": t_q,
                        "B0_q": B0_q,
                        "C0_q": C0_q,
                        "theta_q": theta_q,
                        "delta_b_q": db_q,
                        "lam_eff_q": lam_eff_q,
                        "mu_min_q": mu_q,
                        "mu_eff_q": mu_eff_q,
                        "R_tip_q": r_tip_q,
                        "eta_q": eta_q,
                        "s_alpha_q": s_alpha_q,
                        "delta_p_q": dp_q,
                        "max_den_used": den_try,
                    },
                    diagnostics={
                        "n_flat_candidates": m,
                        "quads_ranked": len(ranked_quads),
                        "eta_limit_m": eta_limit * scale_r,
                        "footprint_radius_m": max(r_min * scale_r, chord_m),
                        "normal_unit_exact": all(sum(c * c for c in nm) == 1 for nm in n0_q),
                    },
                )
            # Prefer keeping the compact `max_den` once a strong collision-free solution is found
            if best_plan is not None and den_try == max_den and best_plan.min_tip_clearance_m > 0.0 and q1_val >= 0.01:
                break
        if best_plan is not None and best_plan.min_tip_clearance_m > 0.0 and (best_plan.q1_lower or 0.0) >= 0.02:
            break

    if best_plan is not None:
        return best_plan
    return _invalid_plan(
        "meso3d",
        f"Exact rational 3D meso-certification failed across top candidates: {last_failure}",
        center,
        scale_r,
        r_tip_val,
        mu_f,
        sensor_noise_m,
        diagnostics={"n_flat_candidates": m, "quads_ranked": len(ranked_quads)},
    )


def _point_to_triangles_min_dist(point: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> float:
    """Exact minimum Euclidean distance from ``point`` to a collection of 3D triangles (Ericson)."""
    a = verts[faces[:, 0]] - point[None, :]
    b = verts[faces[:, 1]] - point[None, :]
    c = verts[faces[:, 2]] - point[None, :]
    ab = b - a
    ac = c - a
    ap = -a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = -b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = -c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom_safe = lambda x: np.where(np.abs(x) > 1e-18, x, 1.0)
    # Default interior face projection
    denom = denom_safe(va + vb + vc)
    v = vb / denom
    w = vc / denom
    closest = a + ab * v[:, None] + ac * w[:, None]

    # Edge regions
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        t = d1[m_ab] / denom_safe(d1[m_ab] - d3[m_ab])
        closest[m_ab] = a[m_ab] + ab[m_ab] * t[:, None]
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        t = d2[m_ac] / denom_safe(d2[m_ac] - d6[m_ac])
        closest[m_ac] = a[m_ac] + ac[m_ac] * t[:, None]
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        t = (d4[m_bc] - d3[m_bc]) / denom_safe((d4[m_bc] - d3[m_bc]) + (d5[m_bc] - d6[m_bc]))
        closest[m_bc] = b[m_bc] + (c[m_bc] - b[m_bc]) * t[:, None]

    # Vertex regions
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest[m_a] = a[m_a]
    m_b = (d3 >= 0.0) & (d4 <= d3)
    closest[m_b] = b[m_b]
    m_c = (d6 >= 0.0) & (d5 <= d6)
    closest[m_c] = c[m_c]

    return float(np.sqrt(np.min(np.sum(closest * closest, axis=1))))


def _min_clear_tetra_radius(pts: np.ndarray, dirs: np.ndarray, r_sphere: float) -> float:
    """Smallest distance ``D >= 0`` so each sphere ``B_{r_sphere}(D * dirs[j])`` misses all ``pts``."""
    d_req = 0.0
    r2 = r_sphere * r_sphere
    for j in range(4):
        u = dirs[j]
        proj = pts @ u
        perp2 = np.sum(pts * pts, axis=1) - proj * proj
        hit = perp2 < r2
        if np.any(hit):
            cand = proj[hit] + np.sqrt(np.maximum(0.0, r2 - perp2[hit]))
            d_req = max(d_req, float(np.max(cand)))
    return d_req


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Uniform random proper rotation ``R in SO(3)`` via normalized Gaussian quaternion."""
    q = rng.normal(size=4)
    q /= float(np.linalg.norm(q))
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mesh_abs_winding(point: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> float:
    """Exact generalized solid-angle winding number |W(point)| via Van Oosterom–Strackee."""
    a = verts[faces[:, 0]] - point[None, :]
    b = verts[faces[:, 1]] - point[None, :]
    c = verts[faces[:, 2]] - point[None, :]
    la = np.linalg.norm(a, axis=1)
    lb = np.linalg.norm(b, axis=1)
    lc = np.linalg.norm(c, axis=1)
    if np.any((la < 1e-12) | (lb < 1e-12) | (lc < 1e-12)):
        return 0.0
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (
        la * lb * lc
        + np.einsum("ij,ij->i", a, b) * lc
        + np.einsum("ij,ij->i", b, c) * la
        + np.einsum("ij,ij->i", c, a) * lb
    )
    omega = 2.0 * np.arctan2(num, den)
    return abs(float(np.sum(omega))) / (4.0 * math.pi)


def plan_cage_3d(
    cloud: ScanCloud,
    r_tip_m: float | None = None,
    sensor_noise_m: float = 0.0,
    n_rotations: int = 240,
    seed: int = 2026,
) -> ScanGraspPlan:
    """Synthesize a frictionless (``μ = 0``) 4-sphere tetrahedral 3D cage (Theorem 7.3b)."""
    pts_raw = cloud.points
    faces = cloud.faces
    bmin, bmax = cloud.bbox_min, cloud.bbox_max
    center = 0.5 * (bmin + bmax)
    step = 0.08 * float(np.max(cloud.extents))

    has_closed_mesh = False
    if faces is not None and len(faces) > 0:
        # Check if the mesh encloses positive/negative volume around the bbox center
        has_closed_mesh = _mesh_abs_winding(center, pts_raw, faces) >= 0.5

    def _is_interior(c: np.ndarray) -> bool:
        if np.any(c <= bmin) or np.any(c >= bmax):
            return False
        if has_closed_mesh and faces is not None:
            return _mesh_abs_winding(c, pts_raw, faces) >= 0.5
        # For open meshes / point clouds, require majority inward-normal agreement
        return float(np.mean(np.sum((c[None, :] - pts_raw) * cloud.normals, axis=1) >= 0.0)) >= 0.55

    def _inscribed(c: np.ndarray) -> float:
        if not _is_interior(c):
            return -1.0
        if faces is not None and len(faces) > 0:
            return _point_to_triangles_min_dist(c, pts_raw, faces)
        return float(np.min(np.linalg.norm(pts_raw - c[None, :], axis=1)))

    r_in_raw = _inscribed(center)
    if r_in_raw < 0.0:
        # Fallback to centroid if bbox center lies in a concavity
        ctr_c = cloud.centroid
        rc = _inscribed(ctr_c)
        if rc >= 0.0:
            center, r_in_raw = ctr_c, rc
        else:
            r_in_raw = (
                _point_to_triangles_min_dist(center, pts_raw, faces)
                if (faces is not None and len(faces) > 0)
                else float(np.min(np.linalg.norm(pts_raw - center[None, :], axis=1)))
            )
    # Local pattern search constrained strictly inside the object to maximize inscribed ball
    axes = np.vstack([np.eye(3), -np.eye(3)])
    for _ in range(10):
        improved = False
        for ax in axes:
            cand = center + step * ax
            rv = _inscribed(cand)
            if rv > r_in_raw:
                center = cand
                r_in_raw = rv
                improved = True
        if not improved:
            step *= 0.5

    pts_rel = pts_raw - center[None, :]
    r_out_raw = float(np.max(np.linalg.norm(pts_rel, axis=1)))
    if r_out_raw <= 1e-12:
        return _invalid_plan("cage3d", "Degenerate scan with zero spatial extent.", center, 0.0, 0.0, 0.0, sensor_noise_m)

    scale_r = r_out_raw
    pts = pts_rel / scale_r
    noise_norm = max(0.0, float(sensor_noise_m)) / scale_r
    r_in_norm = r_in_raw / scale_r - noise_norm
    if r_in_norm <= 0.0:
        return _invalid_plan(
            "cage3d",
            f"Conservative inscribed radius is non-positive (r_in={r_in_raw * 1e3:.2f} mm <= sensor_noise={sensor_noise_m * 1e3:.2f} mm).",
            center,
            scale_r,
            (1.1 * scale_r) if r_tip_m is None else float(r_tip_m),
            0.0,
            sensor_noise_m,
        )

    r_tip_val = (1.15 * scale_r) if r_tip_m is None else float(r_tip_m)
    r_tip_q = to_fraction(r_tip_val / scale_r, max_denominator=100)
    if r_tip_q <= 0:
        return _invalid_plan("cage3d", "Fingertip radius r_tip must be positive.", center, scale_r, r_tip_val, 0.0, sensor_noise_m)
    r_tip_norm = float(r_tip_q)
    r_tip_world = r_tip_norm * scale_r

    rng = np.random.default_rng(seed)
    best_rot = np.eye(3, dtype=np.float64)
    best_d = _min_clear_tetra_radius(pts, _TETRA_DIRS, r_tip_norm + noise_norm)
    for _ in range(n_rotations):
        rot = _random_rotation_matrix(rng)
        d_val = _min_clear_tetra_radius(pts, _TETRA_DIRS @ rot.T, r_tip_norm + noise_norm)
        if d_val < best_d:
            best_d = d_val
            best_rot = rot

    # When mesh faces exist, bump D so every sphere clears all triangle interiors (not just vertices)
    if faces is not None and len(faces) > 0:
        dirs_best = _TETRA_DIRS @ best_rot.T
        req_clear = r_tip_norm + noise_norm
        for _ in range(32):
            min_face_d = min(_point_to_triangles_min_dist(best_d * dirs_best[j], pts, faces) for j in range(4))
            if min_face_d >= req_clear:
                break
            best_d += (req_clear - min_face_d) + 1e-4
        final_face_d = min(_point_to_triangles_min_dist(best_d * dirs_best[j], pts, faces) for j in range(4))
        if final_face_d < req_clear - 1e-6:
            return _invalid_plan(
                "cage3d",
                f"Tetrahedral cage spheres could not clear mesh triangles (min dist {final_face_d * scale_r * 1e3:.2f} mm < {req_clear * scale_r * 1e3:.2f} mm).",
                center,
                scale_r,
                r_tip_world,
                0.0,
                sensor_noise_m,
            )

    # Slight clearance buffer so floating discretization stays strictly outside all scan points
    d_clear = best_d + 1e-3
    r_in_q = _floor_nice_rational(r_in_norm)
    d_sq_q = _ceil_nice_rational(d_clear * d_clear)
    cert = verify_caging_3d(d_sq_q, r_tip_q, r_in_q)

    d_cert_norm = math.sqrt(float(d_sq_q))
    dirs_world = _TETRA_DIRS @ best_rot.T
    tip_world = center[None, :] + (d_cert_norm * scale_r) * dirs_world
    normals_world = -dirs_world  # pointing straight inward toward cage center
    # Nearest scan surface point to each cage sphere (informative anchor)
    pts_world = np.empty((4, 3), dtype=np.float64)
    for j in range(4):
        idx = int(np.argmin(np.linalg.norm(cloud.points - tip_world[j][None, :], axis=1)))
        pts_world[j] = cloud.points[idx]
    standoff = max(0.01, 0.25 * scale_r)
    pre_world = tip_world + standoff * dirs_world
    clearance_m = _min_pair_clearance(tip_world, r_tip_world)

    c_sqrt = math.sqrt(8.0 / 9.0)
    # Conservative analytic estimate using D <= 1 + R_tip
    min_rtip_est_m = ((c_sqrt * (1.0 + noise_norm) - r_in_norm) / (1.0 - c_sqrt)) * scale_r
    gap_ratio = (float(r_tip_q + r_in_q) ** 2) - (8.0 / 9.0) * float(d_sq_q)
    radial_slack = np.full(4, (r_out_raw - r_in_raw) * 0.5, dtype=np.float64)

    if not cert.valid:
        return ScanGraspPlan(
            mode="cage3d",
            valid=False,
            message=(
                f"3D tetrahedral cage INVALID for R_tip={r_tip_world * 1e3:.1f} mm: "
                f"r_in={float(r_in_q) * scale_r * 1e3:.2f} mm, r_out={r_out_raw * 1e3:.2f} mm, "
                f"D_cert={d_cert_norm * scale_r * 1e3:.2f} mm (fails (8/9) D^2 < (R_tip + r_in)^2). "
                f"Increase --r-tip to ~{max(r_tip_world * 1.2, min_rtip_est_m):.4f} m."
            ),
            points_world=pts_world,
            normals_world=normals_world,
            tip_centers_world=tip_world,
            pregrasp_centers_world=pre_world,
            center_world=center.copy(),
            scale_r_m=scale_r,
            r_tip_m=r_tip_world,
            mu_min=0.0,
            mu_eff=0.0,
            sensor_noise_m=float(sensor_noise_m),
            patch_eta_m=radial_slack,
            patch_counts=(cloud.n_points, cloud.n_points, cloud.n_points, cloud.n_points),
            eta_cert_m=float(r_out_raw - float(r_in_q) * scale_r) * 0.5,
            delta_p_cert_m=None,
            spike_chord_m=None,
            spike_covered=True,
            q1_lower=None,
            min_tip_clearance_m=clearance_m,
            result=cert,
            cert_payload={"verifier": "verifyRegTetraCage3D", "D_sq_q": d_sq_q, "R_tip_q": r_tip_q, "r_in_q": r_in_q},
            diagnostics={
                "r_in_m": float(r_in_q) * scale_r,
                "r_out_m": r_out_raw,
                "D_cert_m": d_cert_norm * scale_r,
                "aspect_ratio_rin_rout": r_in_raw / r_out_raw,
                "estimated_min_r_tip_m": min_rtip_est_m,
            },
        )

    if clearance_m <= 0.0:
        return _invalid_plan(
            "cage3d",
            f"Cage spheres interpenetrate (clearance={clearance_m * 1e3:.2f} mm); object aspect ratio is too extreme for 4-sphere tetrahedral caging.",
            center,
            scale_r,
            r_tip_world,
            0.0,
            sensor_noise_m,
            diagnostics={"r_in_m": r_in_raw, "r_out_m": r_out_raw, "min_tip_clearance_m": clearance_m},
        )

    return ScanGraspPlan(
        mode="cage3d",
        valid=True,
        message=(
            f"Certified frictionless (mu=0) 3D 4-sphere tetrahedral cage (verifyRegTetraCage3D): "
            f"r_in = {float(r_in_q) * scale_r * 1e3:.2f} mm, r_out = {r_out_raw * 1e3:.2f} mm, "
            f"D = {d_cert_norm * scale_r * 1e3:.2f} mm, R_tip = {r_tip_world * 1e3:.1f} mm, "
            f"margin = {gap_ratio:.4f} (normalized)."
        ),
        points_world=pts_world,
        normals_world=normals_world,
        tip_centers_world=tip_world,
        pregrasp_centers_world=pre_world,
        center_world=center.copy(),
        scale_r_m=scale_r,
        r_tip_m=r_tip_world,
        mu_min=0.0,
        mu_eff=0.0,
        sensor_noise_m=float(sensor_noise_m),
        patch_eta_m=radial_slack,
        patch_counts=(cloud.n_points, cloud.n_points, cloud.n_points, cloud.n_points),
        eta_cert_m=0.5 * (r_out_raw - float(r_in_q) * scale_r),
        delta_p_cert_m=None,
        spike_chord_m=None,
        spike_covered=True,
        q1_lower=None,
        min_tip_clearance_m=clearance_m,
        result=cert,
        cert_payload={
            "verifier": "verifyRegTetraCage3D",
            "D_sq_q": d_sq_q,
            "R_tip_q": r_tip_q,
            "r_in_q": r_in_q,
            "rotation_matrix": best_rot.tolist(),
        },
        diagnostics={
            "r_in_m": float(r_in_q) * scale_r,
            "r_out_m": r_out_raw,
            "D_cert_m": d_cert_norm * scale_r,
            "aspect_ratio_rin_rout": r_in_raw / r_out_raw,
            "inscribed_source": "mesh_triangles" if (faces is not None and len(faces) > 0) else "cloud_points",
            "tetra_gap_margin_norm_sq": gap_ratio,
            "escape_radius_m": d_cert_norm * scale_r / math.sqrt(3.0),
        },
    )


def _extract_contour_2d(depth: DepthScan, level_frac: float = 0.5) -> Tuple[np.ndarray, float]:
    """Extract metric ``(x, y)`` edge pixels sitting on the mid-height silhouette of a 2.5D part."""
    hm = depth.height_map
    h_vals = hm[depth.valid_mask]
    h_lo = float(np.percentile(h_vals, 10.0))
    h_hi = float(np.percentile(h_vals, 98.0))
    level = h_lo + level_frac * (h_hi - h_lo)
    inside = depth.valid_mask & (hm >= level)
    eroded = inside.copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        eroded &= np.roll(inside, shift=(dy, dx), axis=(0, 1))
    eroded[0, :] = False
    eroded[-1, :] = False
    eroded[:, 0] = False
    eroded[:, -1] = False
    edge = inside & (~eroded)
    ey, ex = np.where(edge)
    if len(ex) < 8:
        return np.empty((0, 2), dtype=np.float64), level
    pts2 = np.column_stack([depth.xs[ex], depth.ys[ey]])
    return pts2, level


def _measure_patch_slab_2d(
    contour: np.ndarray,
    p0: np.ndarray,
    n_in: np.ndarray,
    r_tip: float,
    noise_norm: float,
    r_min: float,
) -> Tuple[float, int, bool]:
    """Conservatively measure 2D silhouette slab half-width ``eta`` and global clearance around exact ``(p0, n_in)``."""
    n_out = -n_in
    diff = contour - p0[None, :]
    h = diff @ n_out
    t = diff @ np.array([-n_in[1], n_in[0]])
    front = h > -0.45
    r_foot = r_min
    eta = 0.0
    count = 0
    for _ in range(5):
        mask = front & (np.abs(t) <= r_foot)
        count = int(np.sum(mask))
        if count < 3:
            idx = np.where(front)[0]
            if len(idx) < 3:
                return math.inf, count, False
            near = idx[np.argpartition(np.abs(t[idx]), kth=2)[:3]]
            hs = h[near]
            count = 3
        else:
            hs = h[mask]
        eta_new = float(np.max(np.abs(hs)))
        eta_tot = eta_new + noise_norm
        if 2.0 * eta_tot >= r_tip:
            return eta_new, count, False
        r_needed = max(r_min, 1.05 * math.sqrt(max(0.0, 4.0 * eta_tot * r_tip)))
        eta = eta_new
        if r_needed <= r_foot * 1.02 + 1e-9:
            break
        r_foot = r_needed
    eta_tot = eta + noise_norm
    c_inner = p0 + (r_tip - eta_tot) * n_out
    d_c = np.linalg.norm(contour - c_inner[None, :], axis=1)
    outside_patch = ~(front & (np.abs(t) <= 1.15 * r_foot))
    clear = bool(not np.any(d_c[outside_patch] < r_tip - 1e-6))
    return eta, count, clear


def _pick_4_rays_2d(
    pts4: np.ndarray,
    nms4: np.ndarray,
    mu_eff: float,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], float] | None:
    """Pick 4 2D Coulomb rays (at least 1 or spread across fingers) with maximal float ICR score."""
    rays = [(k, s) for k in range(4) for s in (-1, 0, 1)]
    rw = []
    for k, s in rays:
        d = np.array([nms4[k, 0] - s * mu_eff * nms4[k, 1], nms4[k, 1] + s * mu_eff * nms4[k, 0]])
        rw.append([d[0], d[1], pts4[k, 0] * d[1] - pts4[k, 1] * d[0]])
    W = np.asarray(rw, dtype=np.float64)
    best_sc = -1.0
    best_comb: Tuple[Tuple[int, int], ...] | None = None
    # Prefer subsets utilizing all 4 distinct fingers first
    for s_tuple in itertools.product((-1, 0, 1), repeat=4):
        idx = [k * 3 + (s_tuple[k] + 1) for k in range(4)]
        sc = _score_augmented_float(W[idx])
        if sc > best_sc:
            best_sc = sc
            best_comb = tuple((k, s_tuple[k]) for k in range(4))
    if best_comb is None:
        for comb in itertools.combinations(range(len(rays)), 4):
            sc = _score_augmented_float(W[list(comb)])
            if sc > best_sc:
                best_sc = sc
                best_comb = tuple(rays[i] for i in comb)
    if best_comb is None or best_sc <= 0.0:
        return None
    return tuple(r[0] for r in best_comb), tuple(r[1] for r in best_comb), best_sc


def plan_depth_25d(
    depth: DepthScan,
    r_tip_m: float | None = None,
    mu_min: float = 0.8,
    sensor_noise_m: float = 0.0,
    max_den: int = 12,
    sigma_int: float = 1.6,
    require_spike_covered: bool = False,
) -> ScanGraspPlan:
    """Rank grasp zones on a 2.5D RealSense/GelSight raster with ``S_α`` and certify in 2D ``ℚ``."""
    contour, z_level = _extract_contour_2d(depth, level_frac=0.45)
    H, W = depth.height_map.shape
    dx = float(abs(depth.xs[1] - depth.xs[0])) if W > 1 else 1e-3
    dy = float(abs(depth.ys[1] - depth.ys[0])) if H > 1 else 1e-3
    pitch = 0.5 * (dx + dy)

    if len(contour) < 12:
        ctr3 = np.array([float(np.mean(depth.xs)), float(np.mean(depth.ys)), z_level])
        return _invalid_plan(
            "depth25d",
            "Could not extract a raised object silhouette contour from the depth map.",
            ctr3,
            max(dx * W, dy * H) * 0.5,
            (5.0 * pitch) if r_tip_m is None else float(r_tip_m),
            mu_min,
            sensor_noise_m,
        )

    ctr2 = 0.5 * (np.min(contour, axis=0) + np.max(contour, axis=0))
    rel2 = contour - ctr2[None, :]
    scale_r = float(np.max(np.linalg.norm(rel2, axis=1)))
    ctr3 = np.array([ctr2[0], ctr2[1], z_level], dtype=np.float64)
    if scale_r <= 1e-12:
        return _invalid_plan(
            "depth25d",
            "Degenerate 2.5D contour with zero spatial extent.",
            ctr3,
            0.0,
            0.0 if r_tip_m is None else float(r_tip_m),
            mu_min,
            sensor_noise_m,
        )
    r_tip_val = (0.45 * scale_r) if r_tip_m is None else float(r_tip_m)
    r_tip_q = to_fraction(r_tip_val / scale_r, max_denominator=100)
    if r_tip_q <= 0:
        return _invalid_plan(
            "depth25d",
            "Fingertip radius r_tip must be positive.",
            ctr3,
            scale_r,
            r_tip_val,
            mu_min,
            sensor_noise_m,
        )
    r_tip_norm = float(r_tip_q)
    r_tip_world = r_tip_norm * scale_r
    noise_norm = max(0.0, float(sensor_noise_m)) / scale_r
    mu_q = to_fraction(mu_min, max_denominator=100)
    c_norm = rel2 / scale_r
    r_min = max(0.07, 2.5 * pitch / scale_r)

    # 1) Propose candidate rectangular grasp frames using energy/coherency-gated S_alpha inside object ROI
    xx_w, yy_w = np.meshgrid(depth.xs, depth.ys, indexing="xy")
    roi_mask = depth.valid_mask & (((xx_w - ctr2[0]) ** 2 + (yy_w - ctr2[1]) ** 2) <= (0.45 * scale_r) ** 2)
    r_est_px = max(4.0, scale_r / pitch)
    radii = sorted({max(4.0, min(0.42 * min(H, W), f * r_est_px)) for f in (0.72, 0.80, 0.88, 0.96)})
    orients = np.linspace(0.0, 0.5 * math.pi, 8, endpoint=False)
    proposals: List[Dict[str, Any]] = []
    for e_rel, min_coh in ((0.05, 0.25), (0.01, 0.10)):
        for rad in radii:
            for ori in orients:
                props = propose_grasps_25d(
                    depth.height_map,
                    depth.xs,
                    depth.ys,
                    radius_px=float(rad),
                    alpha=0.5 * math.pi,
                    orient=float(ori),
                    sigma_int=sigma_int,
                    top_k=3,
                    min_sep_px=max(4, int(rad * 0.3)),
                    energy_rel=e_rel,
                    min_coherency=min_coh,
                    roi_mask=roi_mask,
                )
                for pr in props:
                    c_dist = float(np.linalg.norm(pr["center"] - ctr2))
                    if c_dist <= 0.45 * scale_r:
                        proposals.append(pr)
        if proposals:
            break

    proposals.sort(key=lambda pr: -float(pr["abs_s_alpha"]))
    # Build snapped 4-point contour sets from top S_alpha proposals (plus orientation-sweep backup)
    candidate_sets: List[Tuple[float, np.ndarray, np.ndarray]] = []
    for pr in proposals[:24]:
        snapped = np.empty((4, 2), dtype=np.float64)
        sn_n = np.empty((4, 2), dtype=np.float64)
        ok = True
        for k in range(4):
            pk = (pr["points"][k] - ctr2) / scale_r
            idx = int(np.argmin(np.sum((c_norm - pk[None, :]) ** 2, axis=1)))
            sp = c_norm[idx]
            snapped[k] = sp
            # Local PCA tangent on contour neighborhood around snapped point
            d2 = np.sum((c_norm - sp[None, :]) ** 2, axis=1)
            nb = c_norm[d2 <= (max(r_min, 0.12)) ** 2]
            if len(nb) < 3:
                ok = False
                break
            diff = nb - np.mean(nb, axis=0, keepdims=True)
            _, evecs = np.linalg.eigh(diff.T @ diff)
            nv = evecs[:, 0]
            if float(np.dot(nv, -sp)) < 0.0:
                nv = -nv
            sn_n[k] = nv / max(float(np.linalg.norm(nv)), 1e-12)
        if ok and _min_pair_clearance(snapped, 0.18) > 0.0:
            candidate_sets.append((float(pr["s_alpha"]), snapped, sn_n))

    best_s_alpha = float(proposals[0]["s_alpha"]) if proposals else 0.0
    # Add orientation sweep snapped along mid-height rays in case S_alpha peaked slightly rotated
    angles = np.arctan2(c_norm[:, 1], c_norm[:, 0])
    for phi in np.linspace(0.0, 0.5 * math.pi, 12, endpoint=False):
        snapped = np.empty((4, 2), dtype=np.float64)
        sn_n = np.empty((4, 2), dtype=np.float64)
        ok = True
        for k in range(4):
            target = phi + k * 0.5 * math.pi
            ang_diff = np.abs(np.arctan2(np.sin(angles - target), np.cos(angles - target)))
            sp = c_norm[int(np.argmin(ang_diff))]
            snapped[k] = sp
            nb = c_norm[np.sum((c_norm - sp[None, :]) ** 2, axis=1) <= (max(r_min, 0.14)) ** 2]
            if len(nb) < 3:
                ok = False
                break
            diff = nb - np.mean(nb, axis=0, keepdims=True)
            _, evecs = np.linalg.eigh(diff.T @ diff)
            nv = evecs[:, 0]
            if float(np.dot(nv, -sp)) < 0.0:
                nv = -nv
            sn_n[k] = nv / max(float(np.linalg.norm(nv)), 1e-12)
        if ok and _min_pair_clearance(snapped, 0.18) > 0.0:
            candidate_sets.append((best_s_alpha, snapped, sn_n))

    best_plan: ScanGraspPlan | None = None
    best_score = -1.0
    last_err = "No candidate passed 2D meso-rough cone shrinking."

    for s_val, pts4, nms4 in candidate_sets:
        for den_try in (max_den, max(max_den * 2, 24)):
            p0_q = [[to_fraction(float(x), max_denominator=den_try) for x in pts4[k]] for k in range(4)]
            n0_q = [rationalize_unit_normal_2d(nms4[k], max_den=den_try) for k in range(4)]
            p0_f = np.array([[float(x) for x in pt] for pt in p0_q], dtype=np.float64)
            n0_f = np.array([[float(x) for x in nm] for nm in n0_q], dtype=np.float64)

            etas_rat: List[float] = []
            counts_rat: List[int] = []
            all_clear = True
            for k in range(4):
                ek, cnt, clr = _measure_patch_slab_2d(c_norm, p0_f[k], n0_f[k], r_tip_norm, noise_norm, r_min)
                etas_rat.append(ek)
                counts_rat.append(cnt)
                all_clear &= clr
            if not all_clear or not all(math.isfinite(e) for e in etas_rat):
                last_err = "2D silhouette patch lost outside-patch accessibility clearance."
                continue
            eta_q = _ceil_nice_rational(max(etas_rat) + noise_norm)
            try:
                _, s_alpha_q, mu_eff_exact = effective_mu_q(mu_q, r_tip_q, eta_q, denom_scale=2000)
            except ValueError as exc:
                last_err = str(exc)
                continue
            if mu_eff_exact <= F(1, 25):
                last_err = f"Effective friction too low ({float(mu_eff_exact):.4f})."
                continue
            mu_eff_q = _floor_nice_rational(float(mu_eff_exact), dens=(10, 20, 40, 50, 100, 200, 500))
            if mu_eff_q <= 0:
                mu_eff_q = mu_eff_exact

            picked = _pick_4_rays_2d(p0_f, n0_f, float(mu_eff_q))
            if picked is None:
                last_err = "No 4-ray 2D Coulomb force-closure combination."
                continue
            ray_idx, ray_s, _ = picked
            ray_s_q = [F(sv, 1) for sv in ray_s]
            w0_q = [wrench_2d_q(p0_q[ray_idx[j]], cone_ray_2d_q(n0_q[ray_idx[j]], ray_s_q[j], mu_eff_q)) for j in range(4)]
            try:
                B0_q = exact_inv_q(aug_wrench_mat_q(w0_q))
            except (ValueError, ZeroDivisionError):
                last_err = "Rationalized augmented 4x4 wrench matrix became singular."
                continue

            margins = _componentwise_margin_q(B0_q, torque_rows=(2,), n_rays=4, mu_eff_q=mu_eff_q)
            if margins is None:
                continue
            C0_q, theta_q, db_q, lam_eff_q, dp_q = margins
            cert = verify_meso_rough_coulomb_2d(
                p0_q, n0_q, ray_idx, ray_s_q, B0_q,
                C0_q, theta_q, db_q, lam_eff_q,
                mu_q, mu_eff_q, r_tip_q, eta_q, s_alpha_q, dp_q,
            )
            if not cert.valid:
                last_err = f"2D verifier failed: {cert.failed_checks()}"
                continue

            p2_world = ctr2[None, :] + scale_r * p0_f
            p3_world = np.column_stack([p2_world, np.full(4, z_level, dtype=np.float64)])
            n3_world = np.column_stack([n0_f, np.zeros(4, dtype=np.float64)])
            tip_world = p3_world - r_tip_world * n3_world
            standoff = max(0.005, 0.25 * scale_r)
            pre_world = tip_world - standoff * n3_world
            clearance_m = _min_pair_clearance(tip_world, r_tip_world)
            if clearance_m <= 0.0:
                last_err = f"2.5D fingertip spheres interpenetrate (clearance={clearance_m * 1e3:.2f} mm)."
                continue
            eta_cert_m = float(eta_q) * scale_r
            dp_cert_m = float(dp_q) * scale_r
            chord_m = math.sqrt(max(0.0, 4.0 * eta_cert_m * r_tip_world))
            spike_cov = bool(dp_cert_m >= chord_m)
            if require_spike_covered and not spike_cov:
                last_err = (
                    f"Worst-case lateral spike chord ({chord_m * 1e3:.3f} mm) exceeds "
                    f"certified delta_p ({dp_cert_m * 1e3:.3f} mm)."
                )
                continue
            q1_val = float(cert.q1_lower) if cert.q1_lower is not None else 0.0

            # Optional symmetric 2D caging check on the silhouette radii
            r_in_2d = float(np.min(np.linalg.norm(c_norm, axis=1))) - noise_norm
            cage_ok = False
            if r_in_2d > 0.0:
                d_cage_q = _ceil_nice_rational(1.0 + r_tip_norm + noise_norm)
                cage_ok = verify_caging_2d(d_cage_q, F(0), r_tip_q, _floor_nice_rational(r_in_2d)).valid

            if q1_val > best_score:
                best_score = q1_val
                spike_note = (
                    f" [spike_covered=True, chord={chord_m * 1e3:.2f} mm]"
                    if spike_cov
                    else f" [spike_covered=False: chord={chord_m * 1e3:.2f} mm > delta_p={dp_cert_m * 1e3:.2f} mm]"
                )
                best_plan = ScanGraspPlan(
                    mode="depth25d",
                    valid=True,
                    message=(
                        f"Certified 2.5D 4-finger meso-rough Coulomb grasp (verifyMesoRoughCoulombICR2D, "
                        f"sensor={depth.sensor}): Q1 >= {q1_val:.5f}, mu_eff = {float(mu_eff_q):.3f}, "
                        f"eta_cert = {eta_cert_m * 1e3:.3f} mm, delta_p = {dp_cert_m * 1e3:.3f} mm{spike_note}."
                    ),
                    points_world=p3_world,
                    normals_world=n3_world,
                    tip_centers_world=tip_world,
                    pregrasp_centers_world=pre_world,
                    center_world=ctr3,
                    scale_r_m=scale_r,
                    r_tip_m=r_tip_world,
                    mu_min=float(mu_q),
                    mu_eff=float(mu_eff_q),
                    sensor_noise_m=float(sensor_noise_m),
                    patch_eta_m=np.asarray(etas_rat, dtype=np.float64) * scale_r,
                    patch_counts=(counts_rat[0], counts_rat[1], counts_rat[2], counts_rat[3]),
                    eta_cert_m=eta_cert_m,
                    delta_p_cert_m=dp_cert_m,
                    spike_chord_m=chord_m,
                    spike_covered=spike_cov,
                    q1_lower=q1_val,
                    min_tip_clearance_m=clearance_m,
                    result=cert,
                    cert_payload={
                        "verifier": "verifyMesoRoughCoulombICR2D",
                        "p0_q": p0_q,
                        "n0_q": n0_q,
                        "idx": list(ray_idx),
                        "s_q": ray_s_q,
                        "B0_q": B0_q,
                        "C0_q": C0_q,
                        "theta_q": theta_q,
                        "delta_b_q": db_q,
                        "lam_eff_q": lam_eff_q,
                        "mu_min_q": mu_q,
                        "mu_eff_q": mu_eff_q,
                        "R_tip_q": r_tip_q,
                        "eta_q": eta_q,
                        "s_alpha_q": s_alpha_q,
                        "delta_p_q": dp_q,
                        "max_den_used": den_try,
                    },
                    diagnostics={
                        "sensor": depth.sensor,
                        "z_grasp_height_m": z_level,
                        "z_camera_depth_m": (depth.z_offset_m - z_level) if depth.inverted_from_depth else (depth.z_offset_m + z_level),
                        "s_alpha_score": s_val,
                        "n_s_alpha_proposals": len(proposals),
                        "contour_points": int(len(contour)),
                        "symmetric_quad_cage_2d_valid": cage_ok,
                        "pixel_pitch_m": pitch,
                    },
                )
            if best_plan is not None and den_try == max_den:
                break

    if best_plan is not None:
        return best_plan
    return _invalid_plan(
        "depth25d",
        f"Could not certify a 2.5D grasp on {depth.sensor} scan: {last_err}",
        ctr3,
        scale_r,
        r_tip_world,
        float(mu_q),
        sensor_noise_m,
        diagnostics={"contour_points": int(len(contour)), "n_s_alpha_proposals": len(proposals)},
    )


def plan_grasp_on_scan(
    scan: ScanCloud | DepthScan,
    mode: PlanMode = "auto",
    r_tip_m: float | None = None,
    mu_min: float = 0.8,
    sensor_noise_m: float = 0.0,
    max_den: int = 8,
    require_spike_covered: bool = False,
    seed: int = 2026,
) -> ScanGraspPlan:
    """High-level entry point dispatching ``auto`` / ``meso3d`` / ``cage3d`` / ``depth25d``."""
    if isinstance(scan, DepthScan):
        if mode in ("auto", "depth25d"):
            return plan_depth_25d(
                scan,
                r_tip_m=r_tip_m,
                mu_min=mu_min,
                sensor_noise_m=sensor_noise_m,
                max_den=max(max_den, 10),
                require_spike_covered=require_spike_covered,
            )
        cloud = scan.cloud
    else:
        cloud = scan
        if mode == "depth25d":
            raise ValueError("Mode 'depth25d' requires a 2.5D DepthScan (depth PNG/TIFF or 2D .npy array).")

    if mode == "meso3d":
        return plan_meso_3d(
            cloud,
            r_tip_m=r_tip_m,
            mu_min=mu_min,
            sensor_noise_m=sensor_noise_m,
            max_den=max_den,
            require_spike_covered=require_spike_covered,
            seed=seed,
        )
    if mode == "cage3d":
        return plan_cage_3d(cloud, r_tip_m=r_tip_m, sensor_noise_m=sensor_noise_m, seed=seed)

    # auto for 3D cloud: try meso-rough Coulomb force-closure first; fall back to frictionless caging
    p_meso = plan_meso_3d(
        cloud,
        r_tip_m=r_tip_m,
        mu_min=mu_min,
        sensor_noise_m=sensor_noise_m,
        max_den=max_den,
        require_spike_covered=require_spike_covered,
        seed=seed,
    )
    p_cage = plan_cage_3d(cloud, r_tip_m=r_tip_m, sensor_noise_m=sensor_noise_m, seed=seed)
    if p_meso.valid:
        diag = dict(p_meso.diagnostics)
        diag["cage3d_also_valid"] = p_cage.valid
        return ScanGraspPlan(**{**p_meso.__dict__, "diagnostics": diag})
    if p_cage.valid:
        diag = dict(p_cage.diagnostics)
        diag["meso3d_reason"] = p_meso.message
        return ScanGraspPlan(**{**p_cage.__dict__, "diagnostics": diag})
    diag = dict(p_meso.diagnostics)
    diag["cage3d_reason"] = p_cage.message
    return ScanGraspPlan(**{**p_meso.__dict__, "diagnostics": diag})


def save_scan_plot(
    scan: ScanCloud | DepthScan,
    plan: ScanGraspPlan,
    out_path: str | Path,
    mj_result: Any | None = None,
) -> Path:
    """Save a publication-grade overview plot of the scanned object, 4 contacts, and MuJoCo check."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    has_mj = mj_result is not None
    ncols = 2 if (isinstance(scan, DepthScan) or has_mj) else 1
    fig = plt.figure(figsize=(6.4 * ncols, 5.4), dpi=160)

    status_tag = "VALID" if plan.valid else "INVALID"
    status_color = "#1b7f3a" if plan.valid else "#b42318"
    u_scale = 1000.0  # display in millimeters

    if isinstance(scan, DepthScan):
        ax = fig.add_subplot(1, ncols, 1)
        extent = [scan.xs[0] * u_scale, scan.xs[-1] * u_scale, scan.ys[-1] * u_scale, scan.ys[0] * u_scale]
        im = ax.imshow(scan.height_map * u_scale, extent=extent, cmap="terrain", origin="upper")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Height (mm)")
        if plan.valid:
            pts = plan.points_world * u_scale
            nms = plan.normals_world
            tips = plan.tip_centers_world * u_scale
            rt = plan.r_tip_m * u_scale
            for k in range(4):
                circ = plt.Circle((tips[k, 0], tips[k, 1]), rt, fill=False, edgecolor="#d97706", lw=1.8, ls="--")
                ax.add_patch(circ)
                ax.scatter(pts[k, 0], pts[k, 1], color="#dc2626", s=55, zorder=6)
                arr_len = max(rt * 0.65, 6.0)
                ax.arrow(pts[k, 0], pts[k, 1], nms[k, 0] * arr_len, nms[k, 1] * arr_len, color="#1d4ed8", width=0.5, head_width=2.2, zorder=7)
                ax.text(tips[k, 0], tips[k, 1], f"F{k + 1}", ha="center", va="center", fontsize=8, fontweight="bold", color="#92400e")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(f"2.5D Scan ({scan.sensor}) — {plan.mode} [{status_tag}]", color=status_color, fontweight="bold")
        ax.set_aspect("equal")
    else:
        ax = fig.add_subplot(1, ncols, 1, projection="3d")
        pts_all = scan.points
        if len(pts_all) > 2500:
            pts_show = pts_all[np.linspace(0, len(pts_all) - 1, 2500, dtype=int)] * u_scale
        else:
            pts_show = pts_all * u_scale
        ax.scatter(pts_show[:, 0], pts_show[:, 1], pts_show[:, 2], s=4, c=pts_show[:, 2], cmap="viridis", alpha=0.45, depthshade=True)
        if plan.valid:
            pts = plan.points_world * u_scale
            nms = plan.normals_world
            tips = plan.tip_centers_world * u_scale
            rt = plan.r_tip_m * u_scale
            u = np.linspace(0.0, 2.0 * np.pi, 18)
            v = np.linspace(0.0, np.pi, 12)
            sx = np.outer(np.cos(u), np.sin(v))
            sy = np.outer(np.sin(u), np.sin(v))
            sz = np.outer(np.ones_like(u), np.cos(v))
            for k in range(4):
                ax.plot_surface(
                    tips[k, 0] + rt * sx,
                    tips[k, 1] + rt * sy,
                    tips[k, 2] + rt * sz,
                    color="#f59e0b",
                    alpha=0.22,
                    linewidth=0.2,
                    edgecolor="#b45309",
                )
                ax.scatter([pts[k, 0]], [pts[k, 1]], [pts[k, 2]], color="#dc2626", s=60, zorder=10)
                qlen = plan.scale_r_m * u_scale * 0.45
                ax.quiver(pts[k, 0], pts[k, 1], pts[k, 2], nms[k, 0] * qlen, nms[k, 1] * qlen, nms[k, 2] * qlen, color="#1d4ed8", linewidth=2.0)
                ax.text(tips[k, 0], tips[k, 1], tips[k, 2], f"F{k + 1}", fontsize=8, fontweight="bold")
        all_vis = pts_show if not plan.valid else np.vstack([pts_show, plan.tip_centers_world * u_scale])
        mid = 0.5 * (np.min(all_vis, axis=0) + np.max(all_vis, axis=0))
        half = 0.55 * float(np.max(np.ptp(all_vis, axis=0))) + (plan.r_tip_m * u_scale * 0.6 if plan.valid else 0.0)
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half, mid[1] + half)
        ax.set_zlim(mid[2] - half, mid[2] + half)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        sub = f"Q1≥{plan.q1_lower:.4f}, η≤{(plan.eta_cert_m or 0) * 1e3:.2f} mm" if plan.q1_lower else f"μ=0 cage, R_tip={plan.r_tip_m * 1e3:.1f} mm"
        ax.set_title(f"{Path(scan.source).name} — {plan.mode} [{status_tag}]\n{sub}", color=status_color, fontweight="bold", fontsize=10)

    if has_mj:
        ax2 = fig.add_subplot(1, ncols, 2)
        labels = [d["label"] for d in mj_result.disturbances]
        disps = [d["max_disp_mm"] for d in mj_result.disturbances]
        colors = ["#1b7f3a" if d["held"] else "#b42318" for d in mj_result.disturbances]
        ax2.bar(range(len(labels)), disps, color=colors, alpha=0.88)
        ax2.axhline(mj_result.disp_limit_mm, color="#374151", ls="--", lw=1.2, label=f"limit = {mj_result.disp_limit_mm:.1f} mm")
        ax2.set_xticks(range(len(labels)))
        ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax2.set_ylabel("Peak displacement (mm)")
        ax2.set_title(
            f"MuJoCo 6-DOF Wrench Test: {mj_result.wrenches_held}/{mj_result.wrenches_tested} held\n"
            f"max ||f_t||/f_n = {mj_result.max_friction_ratio:.3f} (μ = {mj_result.mu_sim:.2f})",
            fontsize=10,
            fontweight="bold",
        )
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.3)
    elif isinstance(scan, DepthScan):
        from .macro_rough import rigidity_map_25d

        ax2 = fig.add_subplot(1, ncols, 2)
        pitch = float(plan.diagnostics.get("pixel_pitch_m", 1e-3))
        rad_px = max(4.0, min(0.35 * min(scan.height_map.shape), 0.85 * plan.scale_r_m / pitch))
        dx_s = float(scan.xs[1] - scan.xs[0]) if len(scan.xs) > 1 else 1e-3
        dy_s = float(scan.ys[1] - scan.ys[0]) if len(scan.ys) > 1 else -1e-3
        s_map, _ = rigidity_map_25d(
            scan.height_map, radius_px=rad_px, dx=dx_s, dy=dy_s, energy_rel=0.05, min_coherency=0.25
        )
        extent = [scan.xs[0] * u_scale, scan.xs[-1] * u_scale, scan.ys[-1] * u_scale, scan.ys[0] * u_scale]
        vmax = max(float(np.percentile(np.abs(s_map), 99.0)), 1e-9)
        im2 = ax2.imshow(s_map, extent=extent, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="upper")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="Signed S_α (rigidity)")
        ax2.set_xlabel("x (mm)")
        ax2.set_ylabel("y (mm)")
        ax2.set_title("Unbiased Double-Angle Rigidity Map S_α", fontsize=10, fontweight="bold")
        ax2.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p
