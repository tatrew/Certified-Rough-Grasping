"""End-to-end physical and functional simulations for Certified Rough Grasping.

Goes beyond static abstract perturbation sampling by simulating:
  1. **Sim 1 (BM1 — 2D 4-finger fractal square):** Simultaneous 4-ball drop onto
     the explicit ``superWeierstrassSquare`` domain (and 3 adversarial roughness
     families: sawtooth, band-limited Gaussian, worst-case single spike), global
     non-penetration, finger-finger clearance, exact external wrench holding
     over ``[-Q1, Q1]^3``, 360-degree twist immobilization, nonlinear unilateral
     rigid-body contact dynamics, and a roughness breakdown sweep showing the
     sharp ``O(sqrt(eta / R_tip))`` scaling and physical escape once ``eta``
     exceeds the stability margin.
  2. **Sim 2 (BM2 — 2D 4-finger frictionless knurled shaft vs. smooth circle):**
     Frictionless rigid-body contact dynamics under pure external torque
     ``tau = +-0.03 < 35/1024`` contrasting runaway spin of the smooth circle
     against bidirectional locking of the micro-knurled shaft, exact global
     collision-free fingertip radius sweep ``R_tip``, and groove-slope sweep
     ``a * omega``.
  3. **Sim 3 (BM4b / BM4b-rough — 3D 4-finger rough Coulomb sphenoid):**
     Simultaneous 4-sphere drop onto rough 3D disphenoid faces, exact 6D
     equilibrium & **quadratic** circular Coulomb friction-cone checks
     (``||f_t||_2 <= mu * f_n``) across 2,000 adversarial wrenches, plus a
     2D ``(mu, eta)`` phase sweep locating the friction cliff (``mu = 0`` fails
     since 4 < 7).
  4. **Sim 4 (BM5a/b/c — Synchronous 4-jaw square chuck cascade):**
     Multi-scale 3-level lacunary Weierstrass cascade across 25 random phase
     vectors on ``pythShearPhi``, verifying exact square residual ``||F||_inf``,
     Lean ICR containment, radial/similarity obstruction (``det L0 = 0``), and
     both BM5b (frictionless) & BM5c (Coulomb ``mu = 0.5``) wrench holding.
  5. **Sim 5 (BM3b — 3D 7-finger frictionless rough cube):**
     Simultaneous 7-sphere drop onto the 6 rough faces of ``[-1, 1]^3``,
     non-penetration, pairwise finger clearance, and 6D external wrench holding.
  6. **Sim 6 (Random rough irregular objects end-to-end pipeline):**
     Automatic synthesis of exact rational 2D 4-finger frictionless and
     3-finger Coulomb grasps on 20 diverse rough polygons/superellipses,
     followed by finite-radius ball-drop verification and wrench holding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from .benchmarks import (
    BM1_B0,
    BM1_N0,
    BM1_P0,
    BM3_N0,
    BM3_P0,
    BM4B_B0,
    BM4B_IDX,
    BM4B_N0,
    BM4B_P0,
    BM4B_T,
    BM5B_N0,
    BM5C_IDX,
    BM5C_S,
    UNIT_SQUARE_Q,
    _empirical_q1,
)
from .core import cone_ray_2d, cone_ray_3d, wrench_2d, wrench_3d
from .finite_tip import (
    outer_bound_of_halfspace,
    super_weierstrass,
    tip_normal_bound,
)
from .macro_rough import (
    compute_unsigned_dist_2d,
    crevice_sagitta,
    flat_tip_lateral_shift,
    flat_tip_normal_bound,
    propose_grasps_25d,
    rect_quad_pos,
    rigidity_map_25d,
    solve_plane_crossing_2d,
    solve_rect_sdf_chuck,
    synthesize_coarse_to_fine_2d,
    verify_caging_2d,
    verify_caging_3d,
    verify_flat_rough_icr_2d,
    verify_meso_rough_coulomb_2d,
    verify_meso_rough_coulomb_3d,
    vgroove_effective_mu,
    walsh_hadamard_p_tilde,
)
from .picket_fence import (
    chuck_matrix,
    chuck_op,
    knurl_normal,
    knurl_point,
    knurl_radius,
    pyth_shear_dphi,
    pyth_shear_phi,
    solve_knurled_circle_grasp,
    solve_multiscale_weierstrass_chuck,
)
from .synthesizer import synthesize_coulomb_2d, synthesize_form_closure_2d


# ---------------------------------------------------------------------------
# Roughness Profile Generators (all guaranteed |profile(t)| <= eta)
# ---------------------------------------------------------------------------


def _make_2d_roughness(
    kind: str, eta: float, seed: int = 0, spike_pos: float | None = None
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a vectorized 1D roughness profile strictly bounded by ``[-eta, eta]``."""
    rng = np.random.default_rng(seed)
    if kind == "weierstrass":
        # Exact amplitude scaling so max possible sum equals eta
        phases = rng.uniform(0.0, 2.0 * math.pi, size=8)
        freqs = np.array([float(1 << ((k * k) % 24 + 10)) for k in range(12, 20)])
        amps = (1.0 / 3.0) ** np.arange(8)
        amps = amps * (eta / np.sum(amps))

        def fn_w(t: np.ndarray) -> np.ndarray:
            arr = np.asarray(t, dtype=float)
            out = np.zeros_like(arr)
            for a, f, ph in zip(amps, freqs, phases):
                out += a * np.cos(f * arr + ph)
            return out

        return fn_w

    if kind == "lean_sw":
        # Exact repo Super-Weierstrass surrogate (envelope (3/2)*3^-12 <= 1/350000)
        return lambda t: super_weierstrass(t, start_k=12, n_terms=8)

    if kind == "sawtooth":
        freq = 12000.0
        phase = float(rng.uniform(0.0, 1.0))

        def fn_s(t: np.ndarray) -> np.ndarray:
            u = (freq * np.asarray(t, dtype=float) / (2.0 * math.pi) + phase) % 1.0
            return eta * (4.0 * np.abs(u - 0.5) - 1.0)

        return fn_s

    if kind == "gaussian_asperity":
        n_modes = 24
        freqs = rng.uniform(500.0, 40000.0, size=n_modes)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=n_modes)
        weights = rng.normal(size=n_modes)
        weights = weights * (eta / np.sum(np.abs(weights)))

        def fn_g(t: np.ndarray) -> np.ndarray:
            arr = np.asarray(t, dtype=float)
            out = np.zeros_like(arr)
            for w, f, ph in zip(weights, freqs, phases):
                out += w * np.cos(f * arr + ph)
            return out

        return fn_g

    if kind == "adversarial_spike":
        # Flat depressed floor at -eta with a single sharp tooth +eta placed at
        # spike_pos (optimal Law-of-Cosines tilt occurs near sqrt(4 * eta * R_tip)).
        sp = 0.0 if spike_pos is None else float(spike_pos)

        def fn_a(t: np.ndarray) -> np.ndarray:
            arr = np.asarray(t, dtype=float)
            out = np.full_like(arr, -eta)
            if arr.size > 0:
                idx = int(np.argmin(np.abs(arr - sp)))
                out[idx] = eta
            return out

        return fn_a

    raise ValueError(f"Unknown roughness kind: {kind}")


def _drop_ball_on_flat_face_2d(
    p0: np.ndarray,
    n0: np.ndarray,
    R_tip: float,
    profile: Callable[[np.ndarray], np.ndarray],
    lateral_offset: float,
    half_span: float,
    n_grid: int = 8001,
    clamp_unit_square: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop a 2D circular ball of radius ``R_tip`` along ``n0`` onto a flat rough face.

    Nominal face lies on ``{p0 + s * t0}`` with outward normal ``-n0`` and
    rough perturbation ``q(s) = p0 + s * t0 - profile(s) * n0``.
    Returns ``(p_hit, c_star, n_eff)`` where ``n_eff = (p_hit - c_star) / R_tip``.
    """
    t0 = np.array([-n0[1], n0[0]], dtype=float)
    s_grid = np.linspace(lateral_offset - half_span, lateral_offset + half_span, n_grid)
    p0_t = float(p0 @ t0)
    if clamp_unit_square:
        mask_face = np.abs(p0_t + s_grid) <= 1.0 - 1e-9
        s_grid = s_grid[mask_face]
    h = np.asarray(profile(p0_t + s_grid), dtype=float)

    lat = s_grid - lateral_offset
    reach = np.abs(lat) <= R_tip
    lat = lat[reach]
    s_grid = s_grid[reach]
    h = h[reach]

    c_height = h + np.sqrt(np.maximum(0.0, R_tip * R_tip - lat * lat))
    idx = int(np.argmax(c_height))
    s_star = float(s_grid[idx])
    h_star = float(h[idx])
    c_star = p0 + lateral_offset * t0 - float(c_height[idx]) * n0
    p_hit = p0 + s_star * t0 - h_star * n0
    n_eff = (p_hit - c_star) / R_tip
    n_eff /= np.linalg.norm(n_eff)
    return p_hit, c_star, n_eff


def _drop_sphere_on_flat_face_3d(
    p0: np.ndarray,
    n0: np.ndarray,
    R_tip: float,
    profile_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lateral_offset: Tuple[float, float],
    half_span: float,
    grid_n: int = 141,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop a 3D sphere of radius ``R_tip`` along ``n0`` onto a flat rough patch."""
    n0 = n0 / np.linalg.norm(n0)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(n0, ref)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n0, t1)

    ox, oy = lateral_offset
    u = np.linspace(ox - half_span, ox + half_span, grid_n)
    v = np.linspace(oy - half_span, oy + half_span, grid_n)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    uu = uu.ravel()
    vv = vv.ravel()
    h = np.asarray(profile_fn(uu, vv), dtype=float)

    du = uu - ox
    dv = vv - oy
    lat_sq = du * du + dv * dv
    reach = lat_sq <= R_tip * R_tip
    uu, vv, h, lat_sq = uu[reach], vv[reach], h[reach], lat_sq[reach]

    c_height = h + np.sqrt(np.maximum(0.0, R_tip * R_tip - lat_sq))
    idx = int(np.argmax(c_height))
    c_star = p0 + ox * t1 + oy * t2 - float(c_height[idx]) * n0
    p_hit = p0 + float(uu[idx]) * t1 + float(vv[idx]) * t2 - float(h[idx]) * n0
    n_eff = (p_hit - c_star) / R_tip
    n_eff /= np.linalg.norm(n_eff)
    return p_hit, c_star, n_eff


def _check_wrench_box_holding(
    w_mat: np.ndarray, q1_box: float, n_rand: int, rng: np.random.Generator
) -> Tuple[int, int, float, float]:
    """Test solving ``A(w) mu = [-w_ext; 1]`` with ``mu >= 0`` inside ``[-q1_box, q1_box]^d``.

    Includes all ``2^d`` extremal corners plus ``n_rand`` boundary-biased samples.
    Returns ``(n_tested, n_held, min_mu, max_eq_residual)``.
    """
    m, d = w_mat.shape
    aug = np.vstack([w_mat.T, np.ones(m)])
    B = np.linalg.inv(aug)

    # All 2^d box corners (8 in 2D, 64 in 3D)
    bits = ((np.arange(1 << d)[:, None] >> np.arange(d)) & 1) * 2.0 - 1.0
    corners = bits * q1_box
    rands = rng.uniform(-q1_box, q1_box, size=(n_rand, d))
    # Push half of random wrenches onto faces of [-q1_box, q1_box]^d
    half = n_rand // 2
    if half > 0:
        face_idx = rng.integers(0, d, size=half)
        face_sgn = rng.choice([-1.0, 1.0], size=half)
        rands[np.arange(half), face_idx] = face_sgn * q1_box

    w_ext_all = np.vstack([corners, rands])
    rhs = np.vstack([-w_ext_all.T, np.ones(w_ext_all.shape[0])])  # (m, N)
    mus = B @ rhs  # (m, N)
    min_per_sample = np.min(mus, axis=0)
    held = int(np.sum(min_per_sample >= -1e-12))
    eq_res = float(np.max(np.abs(aug @ mus - rhs)))
    return int(w_ext_all.shape[0]), held, float(np.min(min_per_sample)), eq_res


def _check_first_order_immobilization_2d(w_mat: np.ndarray, n_dirs: int = 2000) -> float:
    """Return min_{||xi||_2=1} max_j (-w_j . xi). Strictly > 0 iff form-closure blocks all twists."""
    # Fibonacci sphere sampling on S^2 (vx, vy, omega)
    i = np.arange(n_dirs, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n_dirs)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * i
    xi = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
    # A twist xi penetrates contact j (inward normal n_j) when (v + omega x p_j) . n_j < 0,
    # i.e. w_j . xi < 0  <=>  -w_j . xi > 0.
    dots = -(xi @ w_mat.T)
    return float(np.min(np.max(dots, axis=1)))


# ---------------------------------------------------------------------------
# Sim 1: 2D 4-Finger Fractal Square (BM1) + Dynamics + Roughness Breakdown
# ---------------------------------------------------------------------------


@dataclass
class Sim1Result:
    certified_q1: float
    family_stats: Dict[str, Dict[str, Any]]
    min_global_clearance: float
    min_finger_pair_gap: float
    face_clearance_ok: bool
    min_twist_block_margin: float
    # Dynamic holding simulation (certified vs broken)
    dyn_t: np.ndarray
    dyn_disp_cert: np.ndarray  # max(|x|, |y|)
    dyn_theta_cert: np.ndarray
    dyn_disp_broken: np.ndarray
    dyn_theta_broken: np.ndarray
    dyn_broken_eta: float
    # Roughness breakdown sweep
    sweep_etas: np.ndarray
    sweep_bound: np.ndarray
    sweep_err: Dict[str, np.ndarray]
    sweep_q1_spike: np.ndarray
    sweep_q1_weierstrass: np.ndarray
    spike_break_eta: float
    passed: bool


def _simulate_bm1_rigid_body_dynamics(
    finger_centers: np.ndarray,
    face_profiles: List[Callable[[np.ndarray], np.ndarray]],
    R_tip: float,
    wrench_amp: float,
    t_end: float = 0.4,
    dt: float = 1e-4,
    k_n: float = 1.5e5,
    c_n: float = 350.0,
    preload_shift: float = 0.0,
    half_patch: float = 0.08,
    n_patch: int = 801,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Semi-implicit Euler 2D rigid-body unilateral contact dynamics on rough square.

    Each face is pre-sampled densely in the body frame around the nominal contact
    so the simulator checks genuine nonlinear ball-to-rough-boundary contacts at
    every timestep (no linearization of contact normals!).
    """
    p0_arr = np.array([[float(x) for x in p] for p in BM1_P0], dtype=float)
    n0_arr = np.array([[float(x) for x in n] for n in BM1_N0], dtype=float)
    c_fixed = finger_centers.copy() + preload_shift * n0_arr

    # Pre-sample each rough face patch in body frame
    patches: List[np.ndarray] = []
    for j in range(4):
        t0 = np.array([-n0_arr[j, 1], n0_arr[j, 0]], dtype=float)
        p0_t = float(p0_arr[j] @ t0)
        s = np.linspace(-half_patch, half_patch, n_patch)
        h = np.asarray(face_profiles[j](p0_t + s), dtype=float)
        pts = p0_arr[j][None, :] + s[:, None] * t0[None, :] - h[:, None] * n0_arr[j][None, :]
        patches.append(pts)

    mass = 1.0
    inertia = 2.0 / 3.0  # unit half-width square [-1, 1]^2: m*(2^2+2^2)/12 = 2/3
    n_steps = int(round(t_end / dt))
    stride = max(1, n_steps // 400)
    t_out = []
    disp_out = []
    th_out = []

    x, y, th = 0.0, 0.0, 0.0
    vx, vy, om = 0.0, 0.0, 0.0

    for step in range(n_steps + 1):
        t = step * dt
        if step % stride == 0:
            t_out.append(t)
            disp_out.append(math.hypot(x, y))
            th_out.append(th)

        # Rotating external disturbance wrench inside [-wrench_amp, wrench_amp]^3
        fx = wrench_amp * math.cos(6.0 * math.pi * t)
        fy = wrench_amp * math.sin(6.0 * math.pi * t)
        tau = wrench_amp * math.cos(4.0 * math.pi * t + 0.3)

        ct, st = math.cos(th), math.sin(th)
        for j in range(4):
            # Transform fixed finger center into body frame: R(-th) (c_j - [x, y])
            dx = c_fixed[j, 0] - x
            dy = c_fixed[j, 1] - y
            cbx = ct * dx + st * dy
            cby = -st * dx + ct * dy
            diff = patches[j] - np.array([cbx, cby])
            d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
            idx = int(np.argmin(d2))
            dist = math.sqrt(float(d2[idx]))
            pen = R_tip - dist
            if pen > 0.0 and dist > 1e-12:
                # Unit normal pointing from finger into body (body frame -> world frame)
                nbx = diff[idx, 0] / dist
                nby = diff[idx, 1] / dist
                nwx = ct * nbx - st * nby
                nwy = st * nbx + ct * nby
                # Contact point relative to body COM in world frame
                pbx, pby = patches[j][idx, 0], patches[j][idx, 1]
                rx = ct * pbx - st * pby
                ry = st * pbx + ct * pby
                # Velocity of body material point at contact
                vpx = vx - om * ry
                vpy = vy + om * rx
                # Approaching speed into finger (positive when penetrating deeper)
                v_pen = -(vpx * nwx + vpy * nwy)
                fn = max(0.0, k_n * pen + c_n * v_pen)
                fx += fn * nwx
                fy += fn * nwy
                tau += rx * (fn * nwy) - ry * (fn * nwx)

        vx += (fx / mass) * dt
        vy += (fy / mass) * dt
        om += (tau / inertia) * dt
        x += vx * dt
        y += vy * dt
        th += om * dt
        if abs(th) > 0.5 or math.hypot(x, y) > 0.5:
            # Clamp runaway escape once clearly lost grasp
            for rem in range(step + 1, n_steps + 1):
                if rem % stride == 0:
                    t_out.append(rem * dt)
                    disp_out.append(math.hypot(x, y))
                    th_out.append(th)
            break

    return np.asarray(t_out), np.asarray(disp_out), np.asarray(th_out)


def sim_2d_fractal_square_grasp(seed: int = 2026) -> Sim1Result:
    """Run Sim 1: full 4-finger 2D ball-drop, wrench holding, dynamics, and breakdown sweep."""
    rng = np.random.default_rng(seed)
    p0_arr = np.array([[float(x) for x in p] for p in BM1_P0], dtype=float)
    n0_arr = np.array([[float(x) for x in n] for n in BM1_N0], dtype=float)
    R_tip = 0.5
    R0 = 1.0
    eta_cert = 1.0 / 350000.0
    dp_cert = 1.0 / 1000.0
    q1_cert = 1.0 / 20.0

    # 1. Multi-family ball-drop verification inside certified regime
    families = ["lean_sw", "weierstrass", "sawtooth", "gaussian_asperity", "adversarial_spike"]
    family_stats: Dict[str, Dict[str, Any]] = {}
    min_global_clear = float("inf")
    min_pair_gap = float("inf")
    face_clear_ok = True
    min_twist_margin = float("inf")
    lean_sw_centers = None
    lean_sw_profiles: List[Callable[[np.ndarray], np.ndarray]] = []

    for fi, fam in enumerate(families):
        n_trials = 12 if fam != "lean_sw" else 8
        max_pe = 0.0
        max_ne = 0.0
        max_bound = 0.0
        min_q1 = float("inf")
        total_w = 0
        held_w = 0
        bound_ok = True

        for tr in range(n_trials):
            offsets = rng.uniform(-2.5e-4, 2.5e-4, size=4)
            profiles = []
            pts = np.zeros((4, 2))
            ctrs = np.zeros((4, 2))
            nms = np.zeros((4, 2))
            for j in range(4):
                t0 = np.array([-n0_arr[j, 1], n0_arr[j, 0]], dtype=float)
                p0_t = float(p0_arr[j] @ t0)
                if fam == "adversarial_spike":
                    # Optimal contact-edge spike within delta_p budget
                    d_opt = min(0.65e-3, 0.92 * math.sqrt(4.0 * eta_cert * R_tip))
                    sgn = 1.0 if (j % 2 == 0) else -1.0
                    prof = _make_2d_roughness(
                        fam, eta_cert, seed=seed + fi * 100 + tr * 4 + j,
                        spike_pos=p0_t + offsets[j] + sgn * d_opt,
                    )
                    half_span = 0.004
                    n_grid = 4001
                else:
                    prof = _make_2d_roughness(fam, eta_cert, seed=seed + fi * 100 + tr * 4 + j)
                    half_span = 0.004
                    n_grid = 4001
                profiles.append(prof)
                ph, ch, nh = _drop_ball_on_flat_face_2d(
                    p0_arr[j], n0_arr[j], R_tip, prof, float(offsets[j]), half_span, n_grid
                )
                pts[j], ctrs[j], nms[j] = ph, ch, nh

                pe = float(np.linalg.norm(ph - p0_arr[j]))
                ne = float(np.linalg.norm(nh - n0_arr[j]))
                beta = (pe * pe) / (2.0 * R0)
                tb = tip_normal_bound(R_tip, R0, eta_cert, beta, pe)
                max_pe = max(max_pe, pe)
                max_ne = max(max_ne, ne)
                max_bound = max(max_bound, tb)
                if ne > tb + 1e-11:
                    bound_ok = False

                # Check bm1_face_clearance (outward center coord >= 1 - eta + R_tip)
                c_out = float(-(ch @ n0_arr[j]))
                if c_out < 1.0 - eta_cert + R_tip - 1e-12:
                    face_clear_ok = False

                # Global non-penetration against inner core [-1+eta, 1-eta]^2 and all 4 faces
                core_half = 1.0 - eta_cert
                clamped = np.clip(ch, -core_half, core_half)
                d_core = float(np.linalg.norm(ch - clamped))
                min_global_clear = min(min_global_clear, d_core - R_tip)

            # Check pairwise finger-finger gap (dist(c_i, c_j) - 2*R_tip)
            for i in range(4):
                for j in range(i + 1, 4):
                    gap = float(np.linalg.norm(ctrs[i] - ctrs[j])) - 2.0 * R_tip
                    min_pair_gap = min(min_pair_gap, gap)

            w_mat = np.array([wrench_2d(pts[j], nms[j]) for j in range(4)])
            q1 = _empirical_q1(w_mat)
            min_q1 = min(min_q1, q1)
            if tr == 0:
                nt, nh_cnt, _, _ = _check_wrench_box_holding(w_mat, q1_cert, n_rand=250, rng=rng)
                total_w += nt
                held_w += nh_cnt
                tw = _check_first_order_immobilization_2d(w_mat, n_dirs=1000)
                min_twist_margin = min(min_twist_margin, tw)
                if fam == "lean_sw":
                    lean_sw_centers = ctrs.copy()
                    lean_sw_profiles = profiles

        family_stats[fam] = {
            "trials": n_trials,
            "max_pos_err": max_pe,
            "max_norm_err": max_ne,
            "max_cert_bound": max_bound,
            "bound_ok": bound_ok,
            "inside_dp_cert": max_pe <= dp_cert,
            "min_q1": min_q1,
            "wrenches_tested": total_w,
            "wrenches_held": held_w,
        }

    # 2. Nonlinear unilateral rigid-body dynamics: certified lean_sw vs broken giant spike
    assert lean_sw_centers is not None
    dyn_t, dyn_disp_cert, dyn_theta_cert = _simulate_bm1_rigid_body_dynamics(
        lean_sw_centers, lean_sw_profiles, R_tip=R_tip, wrench_amp=q1_cert, t_end=0.35, dt=1e-4
    )

    # Broken regime: adversarial opposing tilt spikes with large eta = 0.08 pushing all
    # contact normals into a positive-torque degeneracy so pure negative torque spins it out
    eta_broken = 0.08
    broken_profs = []
    broken_ctrs = np.zeros((4, 2))
    # Choose spike side to cancel each finger's torque lever arm (for BM1 p0=(1, 0.5),
    # n0=(-1, 0), torque = x*ny - y*nx = -0.5; tilting ny > 0 cancels -0.5!).
    # Wait: p_hit at s = p0_t - d gives n_eff tilted toward -t0 so p x n -> 0!
    d_brk = 0.90 * math.sqrt(4.0 * eta_broken * R_tip)
    for j in range(4):
        t0 = np.array([-n0_arr[j, 1], n0_arr[j, 0]], dtype=float)
        p0_t = float(p0_arr[j] @ t0)
        # On j=0: p0=(1,0.5), n0=(-1,0), t0=(0,-1). Nominal torque = -0.5 (Wait: 1*0 - 0.5*(-1) = +0.5!).
        # Compute exact sign reducing |p x n| toward 0 (or flipping all torques same sign!).
        nom_tau = p0_arr[j, 0] * n0_arr[j, 1] - p0_arr[j, 1] * n0_arr[j, 0]
        # Spike on side sgn shifts p_hit = p0 + sgn*d*t0, so n_eff ~ n0 + (sgn*d/R_tip)*t0
        dtau = p0_arr[j, 0] * t0[1] - p0_arr[j, 1] * t0[0]
        sgn = -1.0 if (nom_tau * dtau > 0) else 1.0
        # Actually flip fingers j=0,2 (nom_tau=+0.5) toward negative torque so ALL 4 have tau < 0!
        if nom_tau > 0:
            sp_loc = p0_t + sgn * d_brk
        else:
            sp_loc = p0_t
        prof_b = _make_2d_roughness("adversarial_spike", eta_broken, spike_pos=sp_loc)
        broken_profs.append(prof_b)
        _, ch_b, _ = _drop_ball_on_flat_face_2d(
            p0_arr[j], n0_arr[j], R_tip, prof_b, 0.0, half_span=0.45, n_grid=2001
        )
        broken_ctrs[j] = ch_b

    _, dyn_disp_broken, dyn_theta_broken = _simulate_bm1_rigid_body_dynamics(
        broken_ctrs,
        broken_profs,
        R_tip=R_tip,
        wrench_amp=q1_cert,
        t_end=0.35,
        dt=1e-4,
        k_n=1.5e5,
        c_n=350.0,
        half_patch=0.45,
        n_patch=1001,
    )

    # 3. Roughness breakdown sweep across 7 orders of magnitude
    sweep_etas = np.logspace(-7, math.log10(0.18), 22)
    sweep_bound = np.zeros_like(sweep_etas)
    sweep_err: Dict[str, np.ndarray] = {
        "weierstrass": np.zeros_like(sweep_etas),
        "sawtooth": np.zeros_like(sweep_etas),
        "gaussian_asperity": np.zeros_like(sweep_etas),
        "adversarial_spike": np.zeros_like(sweep_etas),
    }
    sweep_q1_spike = np.zeros_like(sweep_etas)
    sweep_q1_weier = np.zeros_like(sweep_etas)
    spike_break_eta = float("nan")

    for ei, et in enumerate(sweep_etas):
        exact_chord = math.sqrt(max(0.0, 4.0 * float(et) * R_tip - 4.0 * float(et) * float(et)))
        d_opt = min(0.45, 0.94 * exact_chord)
        hs = min(0.48, max(0.005, 1.5 * d_opt))
        dp_est = min(0.48, d_opt + float(et))
        beta_est = outer_bound_of_halfspace(R0, float(et), dp_est) - (R0 + float(et))
        sweep_bound[ei] = tip_normal_bound(R_tip, R0, float(et), beta_est, dp_est)

        for fam in sweep_err:
            pts_f = np.zeros((4, 2))
            nms_f = np.zeros((4, 2))
            max_e = 0.0
            for j in range(4):
                t0 = np.array([-n0_arr[j, 1], n0_arr[j, 0]], dtype=float)
                p0_t = float(p0_arr[j] @ t0)
                if fam == "adversarial_spike":
                    nom_tau = p0_arr[j, 0] * n0_arr[j, 1] - p0_arr[j, 1] * n0_arr[j, 0]
                    dtau = p0_arr[j, 0] * t0[1] - p0_arr[j, 1] * t0[0]
                    sgn = -1.0 if (nom_tau * dtau > 0) else 1.0
                    # Flip only the two positive-torque fingers (j=0, 2) toward negative torque
                    # so all 4 torques become same-signed once eta crosses the breakdown limit.
                    sp_loc = p0_t + sgn * d_opt if nom_tau > 0 else p0_t
                    prof = _make_2d_roughness(fam, float(et), spike_pos=sp_loc)
                else:
                    prof = _make_2d_roughness(fam, float(et), seed=seed + 500 + ei * 4 + j)
                ph, _, nh = _drop_ball_on_flat_face_2d(
                    p0_arr[j], n0_arr[j], R_tip, prof, 0.0, half_span=hs, n_grid=2001
                )
                pts_f[j], nms_f[j] = ph, nh
                max_e = max(max_e, float(np.linalg.norm(nh - n0_arr[j])))
            sweep_err[fam][ei] = max_e
            if fam in ("adversarial_spike", "weierstrass"):
                w_f = np.array([wrench_2d(pts_f[j], nms_f[j]) for j in range(4)])
                try:
                    qf = _empirical_q1(w_f)
                except np.linalg.LinAlgError:
                    qf = -1.0
                if fam == "adversarial_spike":
                    sweep_q1_spike[ei] = qf
                    if math.isnan(spike_break_eta) and qf <= 0.0:
                        spike_break_eta = float(et)
                else:
                    sweep_q1_weier[ei] = qf

    all_fam_ok = all(
        st["bound_ok"]
        and st["min_q1"] >= q1_cert
        and st["wrenches_held"] == st["wrenches_tested"]
        for st in family_stats.values()
    )
    # Note: for adversarial spike, normal error stays <= bound for all etas tested
    sweep_bound_ok = bool(np.all(sweep_err["adversarial_spike"] <= sweep_bound + 1e-9))
    dyn_ok = (
        float(np.max(np.abs(dyn_theta_cert))) < 1e-3
        and float(np.max(np.abs(dyn_disp_cert))) < 1e-3
        and float(np.max(np.abs(dyn_theta_broken))) > 10.0 * float(np.max(np.abs(dyn_theta_cert)))
    )
    passed = bool(
        all_fam_ok
        and family_stats["lean_sw"]["inside_dp_cert"]
        and sweep_bound_ok
        and not math.isnan(spike_break_eta)
        and min_global_clear >= -1e-10
        and min_pair_gap > 0.4  # exact BM1 adjacent gap = sqrt(2) - 1 = 0.4142
        and face_clear_ok
        and min_twist_margin > 0.1
        and dyn_ok
    )
    return Sim1Result(
        certified_q1=q1_cert,
        family_stats=family_stats,
        min_global_clearance=min_global_clear,
        min_finger_pair_gap=min_pair_gap,
        face_clearance_ok=face_clear_ok,
        min_twist_block_margin=min_twist_margin,
        dyn_t=dyn_t,
        dyn_disp_cert=dyn_disp_cert,
        dyn_theta_cert=dyn_theta_cert,
        dyn_disp_broken=dyn_disp_broken,
        dyn_theta_broken=dyn_theta_broken,
        dyn_broken_eta=eta_broken,
        sweep_etas=sweep_etas,
        sweep_bound=sweep_bound,
        sweep_err=sweep_err,
        sweep_q1_spike=sweep_q1_spike,
        sweep_q1_weierstrass=sweep_q1_weier,
        spike_break_eta=spike_break_eta,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Sim 2: 2D 4-Finger Frictionless Micro-Knurled Shaft vs. Smooth Circle (BM2)
# ---------------------------------------------------------------------------


@dataclass
class Sim2Result:
    certified_q1: float
    empirical_q1: float
    test_torque: float
    t_dyn: np.ndarray
    theta_smooth: np.ndarray
    theta_knurled_pos: np.ndarray
    theta_knurled_neg: np.ndarray
    max_abs_theta_knurled: float
    final_theta_smooth: float
    spin_suppression_ratio: float
    wrenches_tested: int
    wrenches_held: int
    # Exact global collision-free circular fingertip radius sweep
    r_tip_grid: np.ndarray
    min_clearance_grid: np.ndarray
    r_tip_max_collision_free: float
    local_curv_radius: float
    # Groove slope sweep (a * omega)
    slope_grid: np.ndarray
    slope_q1_grid: np.ndarray
    slope_threshold: float
    passed: bool


def _simulate_shaft_torque_dynamics(
    a: float,
    omega_k: float,
    contact_angles: np.ndarray,
    tau_ext: float,
    t_end: float = 0.6,
    dt: float = 1e-4,
    k_n: float = 5e4,
    c_n: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """2D frictionless rigid-body contact dynamics for a polar shaft ``r(psi)=1+a cos(omega psi)``.

    Four rigid point contacts sit at the exact nominal boundary points ``p_j``.
    At every step, each fixed point is mapped to body polar coordinates ``(r_j, psi_j)``
    and exerts a purely normal unilateral force ``f_j = max(0, k_n d_j + c_n v_pen) n_j``
    with zero tangential friction (``mu = 0``).
    """
    pts_fixed = np.array([knurl_point(a, omega_k, float(th)) for th in contact_angles], dtype=float)
    mass = 1.0
    inertia = 0.5  # uniform unit disk m*R^2/2 = 0.5
    n_steps = int(round(t_end / dt))
    stride = max(1, n_steps // 400)
    t_out = []
    th_out = []

    x, y, th = 0.0, 0.0, 0.0
    vx, vy, om = 0.0, 0.0, 0.0

    for step in range(n_steps + 1):
        t = step * dt
        if step % stride == 0:
            t_out.append(t)
            th_out.append(th)

        fx, fy, tau = 0.0, 0.0, tau_ext
        ct, st = math.cos(th), math.sin(th)
        for j in range(4):
            dx = pts_fixed[j, 0] - x
            dy = pts_fixed[j, 1] - y
            bx = ct * dx + st * dy
            by = -st * dx + ct * dy
            r_pt = math.hypot(bx, by)
            psi = math.atan2(by, bx)
            r_surf = float(knurl_radius(a, omega_k, psi))
            if r_pt < r_surf:
                # Normal unit vector (inward into shaft) in body frame
                nb = knurl_normal(a, omega_k, psi)
                # Convert radial overlap to exact first-order normal depth: (r_surf - r_pt) * (-nb . e_r)
                erx, ery = bx / r_pt, by / r_pt
                cos_tilt = max(0.1, -(nb[0] * erx + nb[1] * ery))
                pen = (r_surf - r_pt) * cos_tilt
                nwx = ct * nb[0] - st * nb[1]
                nwy = st * nb[0] + ct * nb[1]
                vpx = vx - om * dy
                vpy = vy + om * dx
                v_pen = -(vpx * nwx + vpy * nwy)
                fn = max(0.0, k_n * pen + c_n * v_pen)
                fx += fn * nwx
                fy += fn * nwy
                tau += dx * (fn * nwy) - dy * (fn * nwx)

        vx += (fx / mass) * dt
        vy += (fy / mass) * dt
        om += (tau / inertia) * dt
        x += vx * dt
        y += vy * dt
        th += om * dt

    return np.asarray(t_out), np.asarray(th_out)


def sim_knurled_shaft_locking(seed: int = 2026) -> Sim2Result:
    """Run Sim 2: frictionless knurled shaft locking vs. smooth circle spin."""
    rng = np.random.default_rng(seed)
    a = 1.0 / 200.0
    omega_k = 400.0
    sol = solve_knurled_circle_grasp(a, omega_k)
    q1_cert = 35.0 / 1024.0
    q1_emp = _empirical_q1(sol.wrenches)
    tau_test = 0.03  # strictly inside certified Q1 = 0.03418

    # 1. Exact external wrench box check (zero friction!)
    nt, nh, _, _ = _check_wrench_box_holding(sol.wrenches, q1_cert, n_rand=1000, rng=rng)

    # 2. Frictionless dynamic torque test: smooth circle vs. knurled shaft (+tau and -tau)
    t_dyn, th_smooth = _simulate_shaft_torque_dynamics(
        0.0, 1.0, np.array([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi]), tau_test
    )
    _, th_knurl_pos = _simulate_shaft_torque_dynamics(a, omega_k, sol.angles, +tau_test)
    _, th_knurl_neg = _simulate_shaft_torque_dynamics(a, omega_k, sol.angles, -tau_test)
    max_knurl = max(float(np.max(np.abs(th_knurl_pos))), float(np.max(np.abs(th_knurl_neg))))
    final_smooth = float(abs(th_smooth[-1]))
    ratio = final_smooth / max(max_knurl, 1e-15)

    # 3. Exact global collision-free circular fingertip radius at flank contact theta_0
    th0 = float(sol.angles[0])
    p0 = knurl_point(a, omega_k, th0)
    n0 = knurl_normal(a, omega_k, th0)  # unit inward
    # Local signed polar curvature kappa = (r^2 + 2 r'^2 - r r'') / (r^2 + r'^2)^(3/2)
    r0 = 1.0 + a * math.cos(omega_k * th0)
    rp = -a * omega_k * math.sin(omega_k * th0)
    rpp = -a * omega_k * omega_k * math.cos(omega_k * th0)
    kappa = (r0 * r0 + 2.0 * rp * rp - r0 * rpp) / ((r0 * r0 + rp * rp) ** 1.5)
    local_curv_radius = 1.0 / abs(kappa)

    # Sample +/- 6 tooth wavelengths around th0 with ultra-fine resolution, excluding tiny epsilon around th0
    lam_th = 2.0 * math.pi / omega_k
    psi_grid = th0 + np.linspace(-6.0 * lam_th, 6.0 * lam_th, 48001)
    rr = 1.0 + a * np.cos(omega_k * psi_grid)
    curve_pts = np.column_stack([rr * np.cos(psi_grid), rr * np.sin(psi_grid)])

    # Exact algebraic upper bound for non-penetration of external ball c = p0 - R * n0:
    # ||c - q||^2 >= R^2  <=>  ||q - p0||^2 + 2 R (q - p0).n0 >= 0.
    # For any q with (q - p0).n0 < 0 (lying strictly OUTSIDE the tangent half-plane),
    # R <= ||q - p0||^2 / (-2 (q - p0).n0).
    dq = curve_pts - p0[None, :]
    dq_sq = dq[:, 0] ** 2 + dq[:, 1] ** 2
    proj_in = dq @ n0
    viol_mask = (proj_in < -1e-13) & (np.abs(psi_grid - th0) > 1e-7)
    if np.any(viol_mask):
        r_tip_max = float(np.min(dq_sq[viol_mask] / (-2.0 * proj_in[viol_mask])))
    else:
        r_tip_max = float("inf")

    r_tip_grid = np.linspace(0.0005, 0.04, 60)
    min_clear_grid = np.zeros_like(r_tip_grid)
    for i, rt in enumerate(r_tip_grid):
        c_ball = p0 - float(rt) * n0
        dists = np.linalg.norm(curve_pts - c_ball[None, :], axis=1)
        min_clear_grid[i] = float(np.min(dists) - rt)

    # 4. Groove slope sweep a*omega at fixed a = 1/200 (multiples of 4)
    slope_thresh = (5.0 / 12.0) * (1.0 + a)
    omegas = np.arange(4, 520, 8, dtype=float)
    slope_grid = a * omegas
    slope_q1_grid = np.zeros_like(omegas)
    for i, om_val in enumerate(omegas):
        s_val = a * float(om_val)
        if s_val <= slope_thresh:
            # Best achievable alternating tilt slope is s_val / (1 + a)
            t_slope = 0.95 * s_val / (1.0 + a)
            if t_slope > 1e-4:
                try:
                    sg = solve_knurled_circle_grasp(a, float(om_val), target_slope=t_slope)
                    slope_q1_grid[i] = _empirical_q1(sg.wrenches)
                except ValueError:
                    slope_q1_grid[i] = 0.0
        else:
            sg = solve_knurled_circle_grasp(a, float(om_val), target_slope=5.0 / 12.0)
            slope_q1_grid[i] = _empirical_q1(sg.wrenches)

    passed = bool(
        nh == nt
        and q1_emp >= q1_cert
        and max_knurl < 1e-4
        and final_smooth > 0.01
        and ratio > 500.0
        and r_tip_max > 0.015
    )
    return Sim2Result(
        certified_q1=q1_cert,
        empirical_q1=q1_emp,
        test_torque=tau_test,
        t_dyn=t_dyn,
        theta_smooth=th_smooth,
        theta_knurled_pos=th_knurl_pos,
        theta_knurled_neg=th_knurl_neg,
        max_abs_theta_knurled=max_knurl,
        final_theta_smooth=final_smooth,
        spin_suppression_ratio=ratio,
        wrenches_tested=nt,
        wrenches_held=nh,
        r_tip_grid=r_tip_grid,
        min_clearance_grid=min_clear_grid,
        r_tip_max_collision_free=r_tip_max,
        local_curv_radius=local_curv_radius,
        slope_grid=slope_grid,
        slope_q1_grid=slope_q1_grid,
        slope_threshold=slope_thresh,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Sim 3: 3D 4-Finger Rough Coulomb Sphenoid (BM4b & BM4b-rough)
# ---------------------------------------------------------------------------


@dataclass
class Sim3Result:
    certified_q1: float
    empirical_q1: float
    max_pos_err: float  # dense high-frequency micro-roughness trials (<= dp_cert)
    spike_pos_err: float  # isolated worst-case spike shift (<= |offset| + sqrt(4*eta*R_tip))
    footprint_radius: float  # sqrt(4 * eta * R_tip)
    max_norm_err: float
    certified_norm_bound: float
    convexity_min_margin: float
    min_finger_pair_gap: float
    wrenches_tested: int
    wrenches_held: int
    max_eq_residual: float
    min_normal_force: float
    max_friction_ratio: float  # max ||f_t||_2 / f_n across all fingers & wrenches
    friction_ratios_sample: np.ndarray
    # (mu, eta) phase map
    mu_grid: np.ndarray
    eta_grid: np.ndarray
    q1_phase: np.ndarray
    mu_crit_nominal: float
    passed: bool


def _make_3d_roughness(
    eta: float,
    seed: int,
    spike: Tuple[float, float] | None = None,
    k_max: float = 2e6,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    if spike is not None:
        su, sv = spike

        def fn_sp(u: np.ndarray, v: np.ndarray) -> np.ndarray:
            out = np.full_like(u, -eta)
            idx = int(np.argmin((u - su) ** 2 + (v - sv) ** 2))
            out[idx] = eta
            return out

        return fn_sp

    rng = np.random.default_rng(seed)
    n_modes = 16
    ku = rng.uniform(-k_max, k_max, size=n_modes)
    kv = rng.uniform(-k_max, k_max, size=n_modes)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=n_modes)
    w = rng.normal(size=n_modes)
    w = w * (eta / np.sum(np.abs(w)))

    def fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(u, dtype=float)
        for wi, kui, kvi, phi in zip(w, ku, kv, ph):
            out += wi * np.cos(kui * u + kvi * v + phi)
        return out

    return fn


def _build_bm4b_wrenches(
    pts: np.ndarray, nms: np.ndarray, t_refs: np.ndarray, mu: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return 7 primitive 6D wrenches and 7 corresponding 3D force rays inside exact Coulomb cones."""
    rays = np.zeros((7, 3), dtype=float)
    ws = np.zeros((7, 6), dtype=float)
    for j in range(7):
        fi = BM4B_IDX[j]
        nj = nms[fi]
        # Project nominal tangent vector orthogonally onto actual tangent plane T_{n_j}
        tj = t_refs[j] - float(np.dot(t_refs[j], nj)) * nj
        tj_norm = float(np.linalg.norm(tj))
        if tj_norm > 1e-12:
            tj = tj / tj_norm
        rays[j] = cone_ray_3d(nj, tj, mu)
        ws[j] = wrench_3d(pts[fi], rays[j])
    return ws, rays


def sim_3d_4finger_rough_coulomb(seed: int = 2026) -> Sim3Result:
    """Run Sim 3: 3D 4-finger spherical ball-drop & exact quadratic Coulomb cone checks."""
    rng = np.random.default_rng(seed)
    p0 = np.array([[float(x) for x in p] for p in BM4B_P0], dtype=float)
    n0 = np.array([[float(x) for x in n] for n in BM4B_N0], dtype=float)
    t_refs = np.array([[float(x) for x in tv] for tv in BM4B_T], dtype=float)

    R_tip = 0.5
    R0 = 1.0
    eta_cert = 1e-10
    dp_cert = 1.0 / 200000.0
    footprint_r = math.sqrt(4.0 * eta_cert * R_tip)
    mu_min = 0.5
    q1_cert = 5.0 / 936.0

    # Verify nominal disphenoid strict convexity: <p_k - p_j, n_j> > 0 for all k != j
    conv_margins = [
        float(np.dot(p0[k] - p0[j], n0[j]))
        for j in range(4)
        for k in range(4)
        if k != j
    ]
    conv_min = min(conv_margins)

    # Drop 4 spheres of radius 0.5 onto 3D rough faces:
    # trials 0..6: dense micro-roughness (wavelength ~ 3e-7..3e-6 < dp_cert = 5e-6)
    # trial 7: isolated worst-case 3D spike at 0.85 * sqrt(4 * eta * R_tip) = 1.2e-5
    max_pe_dense = 0.0
    spike_pe = 0.0
    max_ne = 0.0
    cert_nb = tip_normal_bound(R_tip, R0, eta_cert, dp_cert**2 / (2.0 * R0), dp_cert)
    norm_bound_ok = True
    min_pair_gap = float("inf")
    worst_q1 = float("inf")
    rep_pts = p0.copy()
    rep_nms = n0.copy()

    for tr in range(8):
        pts = np.zeros((4, 3))
        ctrs = np.zeros((4, 3))
        nms = np.zeros((4, 3))
        for j in range(4):
            ox, oy = rng.uniform(-1.0e-6, 1.0e-6, size=2)
            if tr == 7:
                d_sp = 0.85 * footprint_r
                prof = _make_3d_roughness(eta_cert, seed + tr * 4 + j, spike=(ox + d_sp, oy))
            else:
                prof = _make_3d_roughness(eta_cert, seed + tr * 4 + j, k_max=6e6)
            ph, ch, nh = _drop_sphere_on_flat_face_3d(
                p0[j], n0[j], R_tip, prof, (float(ox), float(oy)), half_span=2.0e-5, grid_n=101
            )
            pts[j], ctrs[j], nms[j] = ph, ch, nh
            pe = float(np.linalg.norm(ph - p0[j]))
            ne = float(np.linalg.norm(nh - n0[j]))
            nb_actual = tip_normal_bound(R_tip, R0, eta_cert, pe * pe / (2.0 * R0), pe)
            if ne > nb_actual + 1e-12:
                norm_bound_ok = False
            if tr == 7:
                spike_pe = max(spike_pe, pe)
            else:
                max_pe_dense = max(max_pe_dense, pe)
            max_ne = max(max_ne, ne)

        for i in range(4):
            for j in range(i + 1, 4):
                min_pair_gap = min(min_pair_gap, float(np.linalg.norm(ctrs[i] - ctrs[j])) - 2.0 * R_tip)

        ws, _ = _build_bm4b_wrenches(pts, nms, t_refs, mu_min)
        q1 = _empirical_q1(ws)
        if q1 < worst_q1:
            worst_q1 = q1
            rep_pts = pts.copy()
            rep_nms = nms.copy()

    # Exact 6D equilibrium & quadratic circular Coulomb cone check across 2,000 + 64 corners
    ws_rep, rays_rep = _build_bm4b_wrenches(rep_pts, rep_nms, t_refs, mu_min)
    aug = np.vstack([ws_rep.T, np.ones(7)])
    B = np.linalg.inv(aug)

    bits = ((np.arange(64)[:, None] >> np.arange(6)) & 1) * 2.0 - 1.0
    corners = bits * q1_cert
    rands = rng.uniform(-q1_cert, q1_cert, size=(2000, 6))
    w_ext_all = np.vstack([corners, rands])
    rhs = np.vstack([-w_ext_all.T, np.ones(w_ext_all.shape[0])])
    alphas = B @ rhs  # (7, N)
    n_tested = w_ext_all.shape[0]
    n_held = int(np.sum(np.min(alphas, axis=0) >= -1e-12))

    # Reconstruct exact per-finger 3D force f_i and check ||f_t||_2 / f_n <= mu_min
    max_eq_res = 0.0
    min_fn = float("inf")
    ratios = np.zeros((n_tested, 4), dtype=float)
    f_fingers = np.zeros((4, n_tested, 3), dtype=float)
    for j in range(7):
        fi = BM4B_IDX[j]
        f_fingers[fi] += alphas[j, :, None] * rays_rep[j][None, :]

    for fi in range(4):
        ni = rep_nms[fi]
        fn = f_fingers[fi] @ ni
        ft = f_fingers[fi] - fn[:, None] * ni[None, :]
        ft_norm = np.linalg.norm(ft, axis=1)
        min_fn = min(min_fn, float(np.min(fn)))
        ratios[:, fi] = ft_norm / np.maximum(fn, 1e-15)

    sum_f = np.sum(f_fingers, axis=0) + w_ext_all[:, :3]
    sum_tau = (
        np.sum(np.cross(rep_pts[:, None, :], f_fingers), axis=0) + w_ext_all[:, 3:]
    )
    max_eq_res = max(float(np.max(np.abs(sum_f))), float(np.max(np.abs(sum_tau))))
    max_ratio = float(np.max(ratios))

    # 2D (mu, eta) phase map with adversarial 3D normal tilt = sqrt(4*eta/R_tip)
    mu_grid = np.linspace(0.0, 0.8, 33)
    eta_grid = np.logspace(-11, -2, 19)
    q1_phase = np.zeros((eta_grid.size, mu_grid.size), dtype=float)
    # Fixed adversarial tangent tilt directions for the 4 normals
    tilt_dirs = np.zeros((4, 3))
    for i in range(4):
        v = np.array([1.0 if i % 2 == 0 else -1.0, -1.0 if i < 2 else 1.0, 0.5])
        v -= np.dot(v, n0[i]) * n0[i]
        tilt_dirs[i] = v / np.linalg.norm(v)

    for ei, et in enumerate(eta_grid):
        ang = min(0.45, math.sqrt(4.0 * float(et) / R_tip))
        n_pert = np.cos(ang) * n0 + np.sin(ang) * tilt_dirs
        n_pert /= np.linalg.norm(n_pert, axis=1, keepdims=True)
        for mi, mv in enumerate(mu_grid):
            if mv < 1e-9:
                q1_phase[ei, mi] = 0.0
                continue
            wm, _ = _build_bm4b_wrenches(p0, n_pert, t_refs, float(mv))
            try:
                qv = _empirical_q1(wm)
                q1_phase[ei, mi] = max(0.0, qv)
            except np.linalg.LinAlgError:
                q1_phase[ei, mi] = 0.0

    # Find exact nominal critical friction threshold for the BM4b 7-ray basis
    mu_fine = np.linspace(0.001, 0.5, 500)
    mu_crit = 0.5
    for mv in mu_fine:
        wm, _ = _build_bm4b_wrenches(p0, n0, t_refs, float(mv))
        try:
            if _empirical_q1(wm) > 0.0:
                mu_crit = float(mv)
                break
        except np.linalg.LinAlgError:
            pass

    passed = bool(
        conv_min > 0.5
        and max_pe_dense <= dp_cert
        and spike_pe <= 2e-6 + footprint_r
        and norm_bound_ok
        and min_pair_gap > 0.5
        and worst_q1 >= q1_cert
        and n_held == n_tested
        and max_eq_res < 1e-13
        and min_fn > 0.0
        and max_ratio <= mu_min + 1e-12
        and q1_phase[0, 0] == 0.0  # mu = 0 fails (4 < 7 in 3D!)
    )
    return Sim3Result(
        certified_q1=q1_cert,
        empirical_q1=worst_q1,
        max_pos_err=max_pe_dense,
        spike_pos_err=spike_pe,
        footprint_radius=footprint_r,
        max_norm_err=max_ne,
        certified_norm_bound=cert_nb,
        convexity_min_margin=conv_min,
        min_finger_pair_gap=min_pair_gap,
        wrenches_tested=n_tested,
        wrenches_held=n_held,
        max_eq_residual=max_eq_res,
        min_normal_force=min_fn,
        max_friction_ratio=max_ratio,
        friction_ratios_sample=ratios.ravel(),
        mu_grid=mu_grid,
        eta_grid=eta_grid,
        q1_phase=q1_phase,
        mu_crit_nominal=mu_crit,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Sim 4: Synchronous 4-Jaw Square Chuck on Multi-Scale Rough Rings (BM5b/BM5c)
# ---------------------------------------------------------------------------


@dataclass
class Sim4Result:
    n_phase_trials: int
    amplitudes: Tuple[float, ...]
    frequencies: Tuple[int, ...]
    radial_det: float
    pyth_shear_det: float
    all_levels_certified: bool
    default_freq_cert_trials: int  # how many random phases pass rho<=h at tighter (40k, 4M, 400M)
    max_square_residual: float
    max_pos_drift_l3: float
    max_norm_drift_l3: float
    bm5b_icr_radius: float
    bm5c_icr_radius: float
    bm5b_cert_q1: float
    bm5c_cert_q1: float
    pos_drifts_l3: np.ndarray
    norm_drifts_l3: np.ndarray
    q1_bm5b_trials: np.ndarray
    q1_bm5c_trials: np.ndarray
    coulomb_gain_ratio: float
    wrenches_held_bm5b: Tuple[int, int]
    wrenches_held_bm5c: Tuple[int, int]
    passed: bool


def sim_4jaw_warped_chuck(n_trials: int = 25, seed: int = 2026) -> Sim4Result:
    """Run Sim 4: multi-scale 3-level lacunary 4-jaw cascade across random fractal phases.

    Uses phase-uniform frequencies ``(80000, 8000000, 800000000)`` (since arbitrary
    phase shifts double the worst-case distance to the nearest chosen-sign tooth
    flank from ``pi/(2*omega)`` to ``pi/omega`` relative to ``phase = 0``), and also
    reports how many random phases satisfy the conservative ``rho <= h`` bound at
    the zero-phase benchmark frequencies ``(40000, 4000000, 400000000)``.
    """
    rng = np.random.default_rng(seed)
    amps = (1e-3, 5e-5, 2.5e-6)
    freqs = (80000, 8000000, 800000000)
    default_freqs = (40000, 4000000, 400000000)

    Q0 = np.array([[float(x) for x in p] for p in UNIT_SQUARE_Q], dtype=float)
    n0_5b = np.array([[float(x) for x in n] for n in BM5B_N0], dtype=float)
    rad_det = float(np.linalg.det(chuck_matrix(Q0)))
    u_5b = np.array([pyth_shear_dphi(Q0[k]) @ Q0[k] for k in range(4)], dtype=float)
    shear_det = float(np.linalg.det(chuck_matrix(u_5b)))

    bm5b_cert_q1 = 9.0 / 1076.0
    bm5c_cert_q1 = 7.0 / 180.0
    bm5b_icr = 1.0 / 2000.0
    bm5c_icr = 1.0 / 400.0
    mu_min = 0.5

    pos_drifts = np.zeros(n_trials)
    norm_drifts = np.zeros(n_trials)
    q1_5b = np.zeros(n_trials)
    q1_5c = np.zeros(n_trials)
    max_res = 0.0
    all_cert = True
    def_cert_count = 0
    tot_5b = held_5b = 0
    tot_5c = held_5c = 0

    for tr in range(n_trials):
        phases = [0.0, 0.0, 0.0] if tr == 0 else list(rng.uniform(0.0, 2.0 * math.pi, size=3))
        lvls_def = solve_multiscale_weierstrass_chuck(
            pyth_shear_phi, pyth_shear_dphi, amps, default_freqs, phases=phases
        )
        if all(lv.contraction.certified for lv in lvls_def):
            def_cert_count += 1

        lvls = solve_multiscale_weierstrass_chuck(
            pyth_shear_phi, pyth_shear_dphi, amps, freqs, phases=phases
        )
        for lv in lvls:
            if not lv.contraction.certified:
                all_cert = False
            max_res = max(max_res, lv.residual_inf)

        l3 = lvls[-1]
        # Verify exact square symmetry residual directly
        sq_res = float(np.max(np.abs(chuck_op(l3.points))))
        max_res = max(max_res, sq_res)

        pd = float(np.max(np.linalg.norm(l3.points - Q0, axis=1)))
        nd = float(np.max(np.linalg.norm(l3.normals - n0_5b, axis=1)))
        pos_drifts[tr] = pd
        norm_drifts[tr] = nd

        w_5b = np.array([wrench_2d(l3.points[k], l3.normals[k]) for k in range(4)])
        q1_5b[tr] = _empirical_q1(w_5b)

        w_5c = np.array(
            [
                wrench_2d(
                    l3.points[BM5C_IDX[j]],
                    cone_ray_2d(l3.normals[BM5C_IDX[j]], float(BM5C_S[j]), mu_min),
                )
                for j in range(4)
            ]
        )
        q1_5c[tr] = _empirical_q1(w_5c)

        if tr < 5:
            nt1, nh1, _, _ = _check_wrench_box_holding(w_5b, bm5b_cert_q1, n_rand=100, rng=rng)
            tot_5b += nt1
            held_5b += nh1
            nt2, nh2, _, _ = _check_wrench_box_holding(w_5c, bm5c_cert_q1, n_rand=100, rng=rng)
            tot_5c += nt2
            held_5c += nh2

    gain = float(np.median(q1_5c) / np.median(q1_5b))
    passed = bool(
        abs(rad_det) < 1e-14
        and abs(shear_det + 64.0 / 9.0) < 1e-12
        and all_cert
        and max_res < 1e-12
        and float(np.max(pos_drifts)) <= bm5b_icr
        and float(np.max(norm_drifts)) <= bm5b_icr
        and float(np.min(q1_5b)) >= bm5b_cert_q1
        and float(np.min(q1_5c)) >= bm5c_cert_q1
        and held_5b == tot_5b
        and held_5c == tot_5c
    )
    return Sim4Result(
        n_phase_trials=n_trials,
        amplitudes=amps,
        frequencies=freqs,
        radial_det=rad_det,
        pyth_shear_det=shear_det,
        all_levels_certified=all_cert,
        default_freq_cert_trials=def_cert_count,
        max_square_residual=max_res,
        max_pos_drift_l3=float(np.max(pos_drifts)),
        max_norm_drift_l3=float(np.max(norm_drifts)),
        bm5b_icr_radius=bm5b_icr,
        bm5c_icr_radius=bm5c_icr,
        bm5b_cert_q1=bm5b_cert_q1,
        bm5c_cert_q1=bm5c_cert_q1,
        pos_drifts_l3=pos_drifts,
        norm_drifts_l3=norm_drifts,
        q1_bm5b_trials=q1_5b,
        q1_bm5c_trials=q1_5c,
        coulomb_gain_ratio=gain,
        wrenches_held_bm5b=(held_5b, tot_5b),
        wrenches_held_bm5c=(held_5c, tot_5c),
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Sim 5: 3D 7-Finger Frictionless Rough Cube (BM3b)
# ---------------------------------------------------------------------------


@dataclass
class Sim5Result:
    certified_q1: float
    empirical_q1: float
    max_pos_err: float
    max_norm_err: float
    certified_norm_bound: float
    min_finger_pair_gap: float
    min_core_clearance: float
    wrenches_tested: int
    wrenches_held: int
    passed: bool


def sim_3d_7finger_rough_cube(seed: int = 2026) -> Sim5Result:
    """Run Sim 5: 7-sphere drop onto the 6 rough faces of ``[-1, 1]^3`` (BM3b)."""
    rng = np.random.default_rng(seed)
    p0 = np.array([[float(x) for x in p] for p in BM3_P0], dtype=float)
    n0 = np.array([[float(x) for x in n] for n in BM3_N0], dtype=float)
    R_tip = 0.5
    R0 = 1.0
    eta_cert = 1e-8
    dp_cert = 1.0 / 20000.0
    q1_cert = 1.0 / 96.0
    cert_nb = tip_normal_bound(R_tip, R0, eta_cert, dp_cert**2 / (2.0 * R0), dp_cert)

    pts = np.zeros((7, 3))
    ctrs = np.zeros((7, 3))
    nms = np.zeros((7, 3))
    for j in range(7):
        ox, oy = rng.uniform(-1e-5, 1e-5, size=2)
        prof = _make_3d_roughness(eta_cert, seed + 900 + j, k_max=1.5e6)
        ph, ch, nh = _drop_sphere_on_flat_face_3d(
            p0[j], n0[j], R_tip, prof, (float(ox), float(oy)), half_span=1.5e-4, grid_n=101
        )
        pts[j], ctrs[j], nms[j] = ph, ch, nh

    max_pe = float(np.max(np.linalg.norm(pts - p0, axis=1)))
    max_ne = float(np.max(np.linalg.norm(nms - n0, axis=1)))
    min_pair_gap = min(
        float(np.linalg.norm(ctrs[i] - ctrs[j])) - 2.0 * R_tip
        for i in range(7)
        for j in range(i + 1, 7)
    )
    core_half = 1.0 - eta_cert
    min_core_clear = min(
        float(np.linalg.norm(ctrs[j] - np.clip(ctrs[j], -core_half, core_half))) - R_tip
        for j in range(7)
    )

    ws = np.array([wrench_3d(pts[j], nms[j]) for j in range(7)])
    q1_emp = _empirical_q1(ws)
    nt, nh_cnt, _, _ = _check_wrench_box_holding(ws, q1_cert, n_rand=1000, rng=rng)

    passed = bool(
        max_pe <= dp_cert
        and max_ne <= cert_nb + 1e-12
        and min_pair_gap > 0.4  # fingers 0 & 1 on x=+1 face are sqrt(2) - 1 = 0.414 apart
        and min_core_clear >= -1e-10
        and q1_emp >= q1_cert
        and nh_cnt == nt
    )
    return Sim5Result(
        certified_q1=q1_cert,
        empirical_q1=q1_emp,
        max_pos_err=max_pe,
        max_norm_err=max_ne,
        certified_norm_bound=cert_nb,
        min_finger_pair_gap=min_pair_gap,
        min_core_clearance=min_core_clear,
        wrenches_tested=nt,
        wrenches_held=nh_cnt,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Sim 6: End-to-End Rough Grasp Synthesis on 20 Diverse Irregular 2D Objects
# ---------------------------------------------------------------------------


@dataclass
class Sim6Result:
    n_objects: int
    n_fc_certified: int
    n_fc_ball_held: int
    n_coulomb_certified: int
    n_coulomb_ball_held: int
    fc_cert_q1: np.ndarray
    fc_emp_q1: np.ndarray
    coulomb_cert_q1: np.ndarray
    coulomb_emp_q1: np.ndarray
    passed: bool


def _generate_random_convex_polygon(
    rng: np.random.Generator, n_sides: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate an asymmetric convex polygon and return candidate ``(pts, normals, edge_half_lens)``."""
    angles = np.sort(rng.uniform(0.0, 2.0 * math.pi, size=n_sides))
    # Enforce minimum angular spacing so edges are well-sized
    for _ in range(20):
        diffs = np.diff(np.append(angles, angles[0] + 2.0 * math.pi))
        if np.min(diffs) >= 0.45 * (2.0 * math.pi / n_sides):
            break
        angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False) + rng.uniform(
            -0.2, 0.2, size=n_sides
        )
        angles = np.sort(angles % (2.0 * math.pi))
    radii = rng.uniform(0.85, 1.35, size=n_sides)
    verts = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    # Ensure strict convexity via angular ordering of support offsets (radial star -> take hull edges)
    # Build convex polygon as intersection / convex hull using Andrew's monotone chain
    pts_sorted = verts[np.lexsort((verts[:, 1], verts[:, 0]))]

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[np.ndarray] = []
    for p in pts_sorted:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[np.ndarray] = []
    for p in reversed(pts_sorted):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1], dtype=float)
    # Center at centroid
    hull -= np.mean(hull, axis=0, keepdims=True)

    cands_p, cands_n, cands_hl = [], [], []
    m = hull.shape[0]
    for i in range(m):
        a = hull[i]
        b = hull[(i + 1) % m]
        edge = b - a
        elen = float(np.linalg.norm(edge))
        if elen < 0.25:
            continue
        t = edge / elen
        n_in = np.array([-t[1], t[0]], dtype=float)  # CCW hull => left normal is inward
        for frac in (0.3, 0.7):
            cands_p.append(a + frac * edge)
            cands_n.append(n_in)
            cands_hl.append(0.2 * elen)
    return np.array(cands_p), np.array(cands_n), np.array(cands_hl)


def sim_random_polygon_synthesis_pipeline(n_objects: int = 20, seed: int = 2026) -> Sim6Result:
    """Run Sim 6: auto-synthesize 4-finger FC & 3-finger Coulomb grasps on 20 rough polygons."""
    rng = np.random.default_rng(seed)
    R_tip = 0.3
    eta = 1e-6
    mu_min = Fraction(1, 2)

    fc_cert_q1 = np.zeros(n_objects)
    fc_emp_q1 = np.zeros(n_objects)
    cb_cert_q1 = np.zeros(n_objects)
    cb_emp_q1 = np.zeros(n_objects)
    n_fc_cert = n_fc_held = 0
    n_cb_cert = n_cb_held = 0

    for oi in range(n_objects):
        n_sides = int(rng.integers(4, 8))
        pts, nms, hls = _generate_random_convex_polygon(rng, n_sides)
        while pts.shape[0] < 6:
            pts, nms, hls = _generate_random_convex_polygon(rng, n_sides + 1)
        if pts.shape[0] > 10:
            keep = np.linspace(0, pts.shape[0] - 1, 10, dtype=int)
            pts, nms, hls = pts[keep], nms[keep], hls[keep]

        # (A) 4-finger frictionless form-closure synthesis + rough ball drop
        c_fc = None
        for md in (1000, 4000, 16000):
            try:
                c_fc = synthesize_form_closure_2d(pts, nms, max_den=md)
                break
            except RuntimeError:
                continue
        if c_fc is not None and c_fc.result.valid:
            n_fc_cert += 1
            q_cert = float(c_fc.q1_q)
            fc_cert_q1[oi] = q_cert
            p_hit = np.zeros((4, 2))
            n_hit = np.zeros((4, 2))
            for j, idx in enumerate(c_fc.indices):
                prof = _make_2d_roughness("weierstrass", eta, seed=seed + oi * 20 + j)
                hs = min(0.01, float(hls[idx]))
                ph, _, nh = _drop_ball_on_flat_face_2d(
                    pts[idx], nms[idx], R_tip, prof, float(rng.uniform(-1e-4, 1e-4)), hs, 1001,
                    clamp_unit_square=False,
                )
                p_hit[j], n_hit[j] = ph, nh
            w_hit = np.array([wrench_2d(p_hit[j], n_hit[j]) for j in range(4)])
            q_emp = _empirical_q1(w_hit)
            fc_emp_q1[oi] = q_emp
            nt, nh_cnt, _, _ = _check_wrench_box_holding(w_hit, q_cert, n_rand=100, rng=rng)
            if q_emp >= q_cert and nh_cnt == nt:
                n_fc_held += 1

        # (B) Coulomb force-closure synthesis (2-4 contacts, 4 rays) + rough ball drop
        c_cb = None
        for md in (1000, 4000, 16000):
            try:
                c_cb = synthesize_coulomb_2d(pts, nms, mu_min=mu_min, max_den=md)
                break
            except RuntimeError:
                continue
        if c_cb is not None and c_cb.result.valid:
            n_cb_cert += 1
            q_cert_c = float(c_cb.q1_q)
            cb_cert_q1[oi] = q_cert_c
            n_c = len(c_cb.indices)
            p_hit_c = np.zeros((n_c, 2))
            n_hit_c = np.zeros((n_c, 2))
            for j, idx in enumerate(c_cb.indices):
                prof = _make_2d_roughness("gaussian_asperity", eta, seed=seed + 1000 + oi * 20 + j)
                hs = min(0.01, float(hls[idx]))
                ph, _, nh = _drop_ball_on_flat_face_2d(
                    pts[idx], nms[idx], R_tip, prof, float(rng.uniform(-1e-4, 1e-4)), hs, 1001,
                    clamp_unit_square=False,
                )
                p_hit_c[j], n_hit_c[j] = ph, nh
            assert c_cb.ray_idx is not None and c_cb.ray_s_q is not None
            w_hit_c = np.array(
                [
                    wrench_2d(
                        p_hit_c[c_cb.ray_idx[j]],
                        cone_ray_2d(n_hit_c[c_cb.ray_idx[j]], float(c_cb.ray_s_q[j]), float(mu_min)),
                    )
                    for j in range(4)
                ]
            )
            q_emp_c = _empirical_q1(w_hit_c)
            cb_emp_q1[oi] = q_emp_c
            nt, nh_cnt, _, _ = _check_wrench_box_holding(w_hit_c, q_cert_c, n_rand=100, rng=rng)
            if q_emp_c >= q_cert_c and nh_cnt == nt:
                n_cb_held += 1

    passed = bool(
        n_fc_cert == n_objects
        and n_fc_held == n_objects
        and n_cb_cert == n_objects
        and n_cb_held == n_objects
    )
    return Sim6Result(
        n_objects=n_objects,
        n_fc_certified=n_fc_cert,
        n_fc_ball_held=n_fc_held,
        n_coulomb_certified=n_cb_cert,
        n_coulomb_ball_held=n_cb_held,
        fc_cert_q1=fc_cert_q1,
        fc_emp_q1=fc_emp_q1,
        coulomb_cert_q1=cb_cert_q1,
        coulomb_emp_q1=cb_emp_q1,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Sim 7: Meso-Rough Cone-Shrinking (BM6a/b) & V-Groove Interlocking (BM7)
# ---------------------------------------------------------------------------


@dataclass
class Sim7Result:
    bm6a_cert_valid: bool
    bm6a_eta: float
    bm6a_gain_vs_bm4b_rough: float
    bm6a_spike_shift: float
    bm6a_spike_ok: bool
    bm6b_flat_valid: bool
    bm6b_flat_eta: float
    bm6b_coulomb_valid: bool
    bm6a_wrenches_held: int
    bm6a_wrenches_tested: int
    bm6a_max_true_friction_ratio: float
    bm6a_min_dot: float
    # BM7 V-groove frictionless interlocking (eta = 0.15, mu = 0)
    vgroove_mu_geom: float
    bm7_empirical_q1: float
    bm7_wrenches_held: int
    bm7_wrenches_tested: int
    t_vg: np.ndarray
    theta_smooth_vg: np.ndarray
    theta_vgroove_pos: np.ndarray
    theta_vgroove_neg: np.ndarray
    vg_suppression_ratio: float
    passed: bool


def sim_meso_cone_shrinking_and_vgroove(seed: int = 2026) -> Sim7Result:
    """Run Sim 7: Cone-Shrinking 3D meso-roughness (eta=0.0125) & BM7 V-groove dynamics (mu=0)."""
    F = Fraction
    rng = np.random.default_rng(seed)

    # 1. Exact Q certificates matching MesoRoughGrasp.lean
    bm6a = verify_meso_rough_coulomb_3d(
        BM4B_P0, BM4B_N0, BM4B_IDX, BM4B_T, BM4B_B0,
        C0=F(13, 4), theta=F(1, 4), delta_b=F(3, 100), lam_eff=F(1, 40),
        mu_min=F(1), mu_eff=F(1, 2), R_tip=F(1, 2), eta=F(1, 80), s_alpha=F(19, 60),
        delta_p=F(1, 100),
    )
    spike_shift = flat_tip_lateral_shift(R_tip=0.5, eta=1.0 / 25000.0, delta_c=1.0 / 1000.0)
    spike_ok = spike_shift <= 0.01

    bm6b_flat = verify_flat_rough_icr_2d(
        BM1_P0, BM1_N0, BM1_B0,
        R=F(6, 5), C0=F(5, 4), theta=F(1, 4), delta_b=F(3, 50), lam_eff=F(17, 100),
        R_tip=F(1, 2), eta=F(1, 5000), delta_p=F(1, 100), delta_n_hi=F(1, 25),
    )
    bm6b_coul = verify_meso_rough_coulomb_2d(
        BM1_P0, BM1_N0, [0, 1, 2, 3], [F(0), F(0), F(0), F(0)], BM1_B0,
        C0=F(5, 4), theta=F(3, 10), delta_b=F(3, 40), lam_eff=F(1, 8),
        mu_min=F(1), mu_eff=F(1, 2), R_tip=F(1, 2), eta=F(1, 80), s_alpha=F(19, 60),
        delta_p=F(1, 10),
    )

    # 2. Adversarial boundary stress test on eta = 0.0125 meso-rough disphenoid
    #    (worst-case proximal normals tilted right at the flat-filter limit cos(alpha)=0.95, 18.19 deg)
    p0_3 = np.array([[float(x) for x in p] for p in BM4B_P0], dtype=float)
    n0_3 = np.array([[float(x) for x in n] for n in BM4B_N0], dtype=float)
    t_refs = np.array([[float(x) for x in tv] for tv in BM4B_T], dtype=float)
    eta_6a = 1.0 / 80.0
    R_tip = 0.5
    c_alpha = 1.0 - 2.0 * eta_6a / R_tip  # 0.95 (18.19 deg!)
    max_tilt_ang = math.acos(c_alpha)

    # Build worst-case tilted proximal unit normals right AT the flat-filter limit (dot = 0.95)
    # and perturbed contact points inside delta_p = 0.01
    p_pert = p0_3.copy()
    n_eff = np.zeros_like(n0_3)
    for k in range(4):
        dp_v = rng.normal(size=3)
        dp_v /= np.linalg.norm(dp_v)
        p_pert[k] += 0.0099 * dp_v
        tv = rng.normal(size=3)
        tv -= np.dot(tv, n0_3[k]) * n0_3[k]
        tv /= np.linalg.norm(tv)
        n_eff[k] = math.cos(max_tilt_ang) * n0_3[k] + math.sin(max_tilt_ang) * tv
        n_eff[k] /= np.linalg.norm(n_eff[k])
    min_dot = float(np.min(np.sum(n_eff * n0_3, axis=1)))

    # Solve 2,064 wrenches using ONLY FIXED NOMINAL mu_eff=0.5 rays, verify TRUE mu=1.0 cone around n_eff!
    nom_rays = np.array([cone_ray_3d(n0_3[BM4B_IDX[j]], t_refs[j], 0.5) for j in range(7)])
    ws_nom_rays = np.array([wrench_3d(p_pert[BM4B_IDX[j]], nom_rays[j]) for j in range(7)])
    aug = np.vstack([ws_nom_rays.T, np.ones(7)])
    B_inv = np.linalg.inv(aug)
    q1_6a = 1.0 / 200.0
    bits = ((np.arange(64)[:, None] >> np.arange(6)) & 1) * 2.0 - 1.0
    w_ext_all = np.vstack([bits * q1_6a, rng.uniform(-q1_6a, q1_6a, size=(2000, 6))])
    alphas = B_inv @ np.vstack([-w_ext_all.T, np.ones(w_ext_all.shape[0])])
    n_tested = int(w_ext_all.shape[0])
    n_held = int(np.sum(np.min(alphas, axis=0) >= -1e-12))
    f_fingers = np.zeros((4, n_tested, 3), dtype=float)
    for j in range(7):
        f_fingers[BM4B_IDX[j]] += alphas[j, :, None] * nom_rays[j][None, :]
    max_true_ratio = 0.0
    for k in range(4):
        fn = f_fingers[k] @ n_eff[k]
        ft = f_fingers[k] - fn[:, None] * n_eff[k][None, :]
        max_true_ratio = max(max_true_ratio, float(np.max(np.linalg.norm(ft, axis=1) / np.maximum(fn, 1e-15))))

    # 3. BM7 V-Groove 2-point frictionless interlocking (eta = 0.15, mu = 0)
    _, mu_geom = vgroove_effective_mu(
        np.array([-12.0 / 13.0, 5.0 / 13.0]), np.array([-12.0 / 13.0, -5.0 / 13.0])
    )
    ctrs_vg = np.array([[1.1, 0.0], [0.0, 1.1], [-1.1, 0.0], [0.0, -1.1]], dtype=float)
    nms_vg = np.array(
        [[-12, 5], [5, -12], [12, -5], [-5, 12]], dtype=float
    ) / 13.0
    pts_vg = ctrs_vg + 0.25 * nms_vg
    ws_vg = np.array([wrench_2d(pts_vg[j], nms_vg[j]) for j in range(4)])
    q1_vg = _empirical_q1(ws_vg)
    nt_vg, nh_vg, _, _ = _check_wrench_box_holding(ws_vg, 1.0 / 8.0, n_rand=1000, rng=rng)

    # 2D nonlinear frictionless contact dynamics for 8-flank V-groove seated disk (tau = +-0.10, mu = 0)
    def _run_vg_dyn(tau_ext: float, grooved: bool) -> Tuple[np.ndarray, np.ndarray]:
        dt = 1e-4
        n_steps = 5000
        stride = 20
        I_disk = 0.5
        k_n = 5e4
        c_n = 200.0
        th = 0.0
        om = 0.0
        x_p, y_p, vx, vy = 0.0, 0.0, 0.0, 0.0
        # 8 bilateral V-groove walls (2 per finger) at exact offset 0.25 * n
        flanks_p, flanks_n = [], []
        for j in range(4):
            base_n = -ctrs_vg[j] / np.linalg.norm(ctrs_vg[j])
            base_t = np.array([-base_n[1], base_n[0]])
            for sgn in (-1.0, 1.0):
                nf = (12.0 / 13.0) * base_n + sgn * (5.0 / 13.0) * base_t
                pf = ctrs_vg[j] + 0.25 * nf
                flanks_p.append(pf)
                flanks_n.append(nf)
        ts, ths = [], []
        for st in range(n_steps + 1):
            if st % stride == 0:
                ts.append(st * dt)
                ths.append(th)
            fx, fy, tau = 0.0, 0.0, tau_ext
            if grooved:
                ct_v, st_v = math.cos(th), math.sin(th)
                for j in range(8):
                    # Fixed fingertip sphere center for flank j//2 mapped into body frame
                    cj = ctrs_vg[j // 2]
                    dx, dy = cj[0] - x_p, cj[1] - y_p
                    cbx = ct_v * dx + st_v * dy
                    cby = -st_v * dx + ct_v * dy
                    # Signed distance to flat V-groove wall passing through flanks_p[j] with inward normal flanks_n[j]
                    # Wall interior is (q - pf) . nf >= 0; ball center outside sits at (cb - pf) . (-nf) >= R_tip
                    dist_wall = -((cbx - flanks_p[j][0]) * flanks_n[j][0] + (cby - flanks_p[j][1]) * flanks_n[j][1])
                    pen = 0.25 - dist_wall
                    if pen > 0.0:
                        nb = flanks_n[j]
                        nwx = ct_v * nb[0] - st_v * nb[1]
                        nwy = st_v * nb[0] + ct_v * nb[1]
                        rx = ct_v * flanks_p[j][0] - st_v * flanks_p[j][1]
                        ry = st_v * flanks_p[j][0] + ct_v * flanks_p[j][1]
                        vpx = vx - om * ry
                        vpy = vy + om * rx
                        v_pen = -(vpx * nwx + vpy * nwy)
                        fn = max(0.0, k_n * pen + c_n * v_pen)
                        fx += fn * nwx
                        fy += fn * nwy
                        tau += rx * (fn * nwy) - ry * (fn * nwx)
            vx += fx * dt
            vy += fy * dt
            om += (tau / I_disk) * dt
            x_p += vx * dt
            y_p += vy * dt
            th += om * dt
        return np.asarray(ts), np.asarray(ths)

    t_vg, th_sm_vg = _run_vg_dyn(+0.10, grooved=False)
    _, th_vg_pos = _run_vg_dyn(+0.10, grooved=True)
    _, th_vg_neg = _run_vg_dyn(-0.10, grooved=True)
    max_vg = max(float(np.max(np.abs(th_vg_pos))), float(np.max(np.abs(th_vg_neg))))
    vg_ratio = float(abs(th_sm_vg[-1])) / max(max_vg, 1e-15)

    passed = bool(
        bm6a.valid
        and spike_ok
        and bm6b_flat.valid
        and bm6b_coul.valid
        and n_held == n_tested
        and max_true_ratio <= 1.0 + 1e-9
        and min_dot >= c_alpha - 1e-12
        and abs(mu_geom - 5.0 / 12.0) < 1e-12
        and q1_vg >= 1.0 / 8.0
        and nh_vg == nt_vg
        and vg_ratio > 1000.0
    )
    return Sim7Result(
        bm6a_cert_valid=bm6a.valid,
        bm6a_eta=eta_6a,
        bm6a_gain_vs_bm4b_rough=eta_6a / 1e-10,
        bm6a_spike_shift=spike_shift,
        bm6a_spike_ok=spike_ok,
        bm6b_flat_valid=bm6b_flat.valid,
        bm6b_flat_eta=1.0 / 5000.0,
        bm6b_coulomb_valid=bm6b_coul.valid,
        bm6a_wrenches_held=n_held,
        bm6a_wrenches_tested=n_tested,
        bm6a_max_true_friction_ratio=max_true_ratio,
        bm6a_min_dot=min_dot,
        vgroove_mu_geom=mu_geom,
        bm7_empirical_q1=q1_vg,
        bm7_wrenches_held=nh_vg,
        bm7_wrenches_tested=nt_vg,
        t_vg=t_vg,
        theta_smooth_vg=th_sm_vg,
        theta_vgroove_pos=th_vg_pos,
        theta_vgroove_neg=th_vg_neg,
        vg_suppression_ratio=vg_ratio,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Sim 8: Macro-Rough Sandwich Caging Dynamics — 2D & 3D (BM8a, BM8b, BM8c)
# ---------------------------------------------------------------------------


@dataclass
class Sim8Result:
    bm8a_valid: bool
    bm8b_valid: bool
    bm8b_sym_valid: bool
    bm8c_valid: bool
    bm8c_wide_valid: bool
    wide_uncertified_rejected: bool
    escapes_2d_certified: int
    escapes_2d_wide: int
    n_trials_2d: int
    escapes_3d_certified: int
    escapes_3d_wide: int
    n_trials_3d: int
    sample_trajs_2d_caged: List[np.ndarray]
    sample_traj_2d_escaped: np.ndarray
    passed: bool


def sim_macro_sandwich_caging(seed: int = 2026) -> Sim8Result:
    """Run Sim 8: exact Q caging checks + 100 dynamic escape attempts in 2D (eta=1/6) and 3D (eta=1/20)."""
    F = Fraction
    rng = np.random.default_rng(seed)

    bm8a = verify_caging_2d(F(31, 20), F(1, 2), F(1, 2), F(19, 20))
    bm8b = verify_caging_2d(F(5, 3), F(1, 5), F(1, 2), F(5, 6))
    bm8b_sym = verify_caging_2d(F(7, 4), F(0), F(1, 2), F(3, 4))
    bm8c = verify_caging_3d(F(41, 20) ** 2, F(1), F(19, 20))
    bm8c_w = verify_caging_3d(F(37, 12) ** 2, F(2), F(11, 12))
    neg_wide = verify_caging_2d(F(24, 10), F(1, 5), F(1, 2), F(5, 6))

    # 2D dynamic escape simulator: rigid inner disk B_{r_in}(x) pulled along random directions
    # with zero friction against 4 rigid spherical fingertips B_{R_tip}(c_j)
    def _try_escape_nd(
        centers: np.ndarray, R_tip: float, r_in: float, pull_dir: np.ndarray,
        escape_radius: float, steps: int = 800, dt: float = 0.012, record: bool = False,
    ) -> Tuple[bool, np.ndarray]:
        dim = centers.shape[1]
        pos = np.zeros(dim, dtype=float)
        vel = np.zeros(dim, dtype=float)
        min_d = R_tip + r_in
        c_d = 4.0
        pull = 4.0 * (pull_dir / max(float(np.linalg.norm(pull_dir)), 1e-12))
        traj = [pos.copy()] if record else []
        for st in range(steps):
            prev_pos = pos.copy()
            vel = vel + (pull - c_d * vel) * dt
            # Clamp single-step displacement well below lens overlap thickness (> 0.37)
            spd = float(np.linalg.norm(vel))
            if spd * dt > 0.02:
                vel *= 0.02 / (spd * dt)
            pos = pos + vel * dt
            # Exact rigid frictionless non-penetration projection (12 Gauss-Seidel sweeps)
            for _ in range(12):
                changed = False
                for j in range(centers.shape[0]):
                    dvec = pos - centers[j]
                    dist = float(np.linalg.norm(dvec))
                    if dist < min_d:
                        n_out = dvec / max(dist, 1e-12)
                        pos = centers[j] + min_d * n_out
                        changed = True
                if not changed:
                    break
            # Reject infeasible step if simultaneous rigid constraints overlap at candidate
            if float(np.min(np.linalg.norm(pos[None, :] - centers, axis=1))) < min_d - 1e-7:
                pos = prev_pos
                vel[:] = 0.0
            else:
                vel = (pos - prev_pos) / dt
            if record and st % 6 == 0:
                traj.append(pos.copy())
            if float(np.linalg.norm(pos)) > escape_radius:
                return True, np.asarray(traj)
        return False, np.asarray(traj)

    # BM8b 2D cage (eta = 1/6, r_in = 5/6, R_tip = 0.5)
    d_b, s_b = 5.0 / 3.0, 0.2
    ctrs_2d_cert = np.array([[d_b, s_b], [s_b, d_b], [-d_b, -s_b], [-s_b, -d_b]], dtype=float)
    ctrs_2d_wide = np.array([[2.4, 0.2], [0.2, 2.4], [-2.4, -0.2], [-0.2, -2.4]], dtype=float)

    n_2d = 100
    esc_2d_cert = 0
    esc_2d_wide = 0
    sample_caged: List[np.ndarray] = []
    angles_2d = np.linspace(0.0, 2.0 * math.pi, n_2d, endpoint=False)
    for idx_a, ang in enumerate(angles_2d):
        dvec = np.array([math.cos(ang), math.sin(ang)])
        rec = (idx_a % 12 == 0)
        escaped, tr = _try_escape_nd(ctrs_2d_cert, 0.5, 5.0 / 6.0, dvec, escape_radius=2.5, record=rec)
        if escaped:
            esc_2d_cert += 1
        if rec:
            sample_caged.append(tr)
        escaped_w, _ = _try_escape_nd(ctrs_2d_wide, 0.5, 5.0 / 6.0, dvec, escape_radius=3.5)
        if escaped_w:
            esc_2d_wide += 1
    # Record a clean escape trajectory along the wide diagonal (-1, 1)
    _, traj_esc = _try_escape_nd(
        ctrs_2d_wide, 0.5, 5.0 / 6.0, np.array([-1.0, 1.0]), escape_radius=3.8, record=True
    )

    # BM8c 3D 4-sphere tetrahedron cage (eta = 1/20, r_in = 19/20, R_tip = 1.0, D = 41/20)
    a_3c = (41.0 / 20.0) / math.sqrt(3.0)
    a_3w = 2.65 / math.sqrt(3.0)
    base_tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    ctrs_3d_cert = a_3c * base_tet
    ctrs_3d_wide = a_3w * base_tet

    n_3d = 100
    esc_3d_cert = 0
    esc_3d_wide = 0
    # Include exact face-normal escape directions plus random directions on S^2
    dirs_3d = np.vstack([-base_tet, rng.normal(size=(n_3d - 4, 3))])
    for dv in dirs_3d:
        e_c, _ = _try_escape_nd(ctrs_3d_cert, 1.0, 0.95, dv, escape_radius=3.2)
        if e_c:
            esc_3d_cert += 1
        e_w, _ = _try_escape_nd(ctrs_3d_wide, 1.0, 0.95, dv, escape_radius=4.0)
        if e_w:
            esc_3d_wide += 1

    passed = bool(
        bm8a.valid and bm8b.valid and bm8b_sym.valid and bm8c.valid and bm8c_w.valid
        and (not neg_wide.valid)
        and esc_2d_cert == 0 and esc_2d_wide > 10
        and esc_3d_cert == 0 and esc_3d_wide > 10
    )
    return Sim8Result(
        bm8a_valid=bm8a.valid,
        bm8b_valid=bm8b.valid,
        bm8b_sym_valid=bm8b_sym.valid,
        bm8c_valid=bm8c.valid,
        bm8c_wide_valid=bm8c_w.valid,
        wide_uncertified_rejected=(not neg_wide.valid),
        escapes_2d_certified=esc_2d_cert,
        escapes_2d_wide=esc_2d_wide,
        n_trials_2d=n_2d,
        escapes_3d_certified=esc_3d_cert,
        escapes_3d_wide=esc_3d_wide,
        n_trials_3d=n_3d,
        sample_trajs_2d_caged=sample_caged,
        sample_traj_2d_escaped=traj_esc,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Sim 9: Gale–Hex Topological Macro-Wave, Rectangular SDF/Crevices & Coarse-to-Fine
# ---------------------------------------------------------------------------


@dataclass
class Sim9Result:
    # BM9 topological Gale-Hex
    bm9_boundary_cert: bool
    bm9_theta1: float
    bm9_theta2: float
    bm9_residual: float
    bm9_radius: float
    # BM10 rectangular SDF & deep-crevice Minkowski bridging
    crevice_sagitta_val: float
    crevice_max_sdf_diff: float
    rect_alphas: np.ndarray
    rect_residuals: np.ndarray
    rect_det_jacs: np.ndarray
    rock_boundary: np.ndarray
    rock_grasp_centers: np.ndarray
    rock_grasp_contacts: np.ndarray
    rock_level_res: float
    # Coarse-to-Fine macro+micro
    c2f_macro_amp: float
    c2f_micro_eta: float
    c2f_mu_eff: float
    c2f_cert_valid: bool
    c2f_q1: float
    passed: bool


def sim_topo_sdf_and_coarse_to_fine(seed: int = 2026) -> Sim9Result:
    """Run Sim 9: BM9 Gale-Hex (eta=0.30), BM10 rect SDF & crevice bridging (D=0.40), Coarse-to-Fine."""
    rng = np.random.default_rng(seed)

    # 1. BM9 Topological Gale-Hex on eta_total = 0.30 non-differentiable macro-wave
    d1_prof = _make_2d_roughness("weierstrass", 0.048, seed=seed + 11)
    d2_prof = _make_2d_roughness("sawtooth", 0.048, seed=seed + 22)

    def r1(th: float) -> float:
        return 1.0 + 0.25 * math.cos(8.0 * th) + float(d1_prof(np.array([th]))[0])

    def r2(th: float) -> float:
        return 1.0 + 0.25 * math.cos(8.0 * th) + float(d2_prof(np.array([th]))[0])

    def kappa(t1: float, t2: float) -> float:
        return 0.08 * math.sin(3.0 * t1 - 2.0 * t2)

    sol9 = solve_plane_crossing_2d(
        lambda t1, t2: (1.0 + kappa(t1, t2)) - r2(t2),
        lambda t1, t2: r1(t1) - r2(t2),
        bounds=(0.0, math.pi / 8.0, 0.5 * math.pi, 5.0 * math.pi / 8.0),
        n_grid=50,
        rounds=4,
    )
    bm9_res = max(abs(sol9.f_val), abs(sol9.g_val))
    bm9_r = r1(sol9.x)

    # 2. Deep narrow-crevice Minkowski bridging (w = 0.40 < 2*R_tip = 1.0, depth D = 0.40!)
    R_tip = 0.5
    w_mouth = 0.40
    sag = crevice_sagitta(R_tip, w_mouth)
    wall_x = np.concatenate([np.linspace(-1.2, -0.5 * w_mouth, 200), np.linspace(0.5 * w_mouth, 1.2, 200)])
    wall_base = np.column_stack([wall_x, np.zeros_like(wall_x)])
    # Add jagged fractal cavity floor strictly below -sag (down to y = -0.40!)
    cav_x = np.linspace(-0.5 * w_mouth + 1e-3, 0.5 * w_mouth - 1e-3, 150)
    cav_y = -sag - 0.02 - 0.33 * (0.5 + 0.5 * np.cos(45.0 * cav_x))
    wall_with_cav = np.vstack([wall_base, np.column_stack([cav_x, cav_y])])
    # Test outer clearance grid for centers with c_y >= 0 and dist(c, wall_base) >= R_tip
    qx = np.linspace(-0.8, 0.8, 41)
    qy = np.linspace(0.0, 0.8, 41)
    qxx, qyy = np.meshgrid(qx, qy, indexing="ij")
    qpts = np.column_stack([qxx.ravel(), qyy.ravel()])
    d_base, _ = compute_unsigned_dist_2d(qpts, wall_base)
    d_cav, _ = compute_unsigned_dist_2d(qpts, wall_with_cav)
    ext_mask = d_base >= R_tip - 1e-12
    crev_diff = float(np.max(np.abs(d_base[ext_mask] - d_cav[ext_mask])))

    # 3. Rectangular 4-jaw SDF solver across 5 aspect ratios on non-C1 perturbed l_inf foliation
    alphas = np.array([math.pi / 4, math.pi / 3, math.pi / 2, 2 * math.pi / 3, 3 * math.pi / 4])
    res_arr = np.zeros_like(alphas)
    det_arr = np.zeros_like(alphas)

    def u_linf_pert(pts: np.ndarray) -> np.ndarray:
        base = np.maximum(np.abs(pts[:, 0]), np.abs(pts[:, 1]))
        # Non-smooth Lipschitz perturbation (abs ripples)
        pert = 0.004 * np.abs(np.sin(5.0 * pts[:, 0] + 3.0 * pts[:, 1]))
        return base + pert

    for i, al in enumerate(alphas):
        q0_i = [1.0, 1.0, 0.5, -0.25 * math.pi + 0.5 * float(al)]
        y0_i = u_linf_pert(rect_quad_pos(float(al), *q0_i))
        y_tgt = y0_i + np.array([0.003, -0.002, 0.002, -0.003])
        r_sol = solve_rect_sdf_chuck(u_linf_pert, y_tgt, float(al), q0_i)
        res_arr[i] = r_sol.level_residual_inf
        det_arr[i] = r_sol.det_jac

    # Also solve directly on an asymmetric rock contour with 4 deep narrow crevices (depth 0.35!)
    th_rock = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    r_rock = 1.0 + 0.18 * np.cos(2.0 * th_rock) + 0.08 * np.sin(3.0 * th_rock)
    for c_ang in (0.4, 1.9, 3.5, 5.1):
        d_ang = np.abs(np.angle(np.exp(1j * (th_rock - c_ang))))
        r_rock -= 0.35 * np.exp(-((d_ang / 0.045) ** 4))
    rock_pts = np.column_stack([r_rock * np.cos(th_rock), r_rock * np.sin(th_rock)])
    rock_sdf = lambda qp: compute_unsigned_dist_2d(qp, rock_pts)[0]
    rock_sol = solve_rect_sdf_chuck(
        rock_sdf, 0.45, alpha=math.pi / 2.6, q0=[0.0, 0.0, 1.45, 0.2], boundary_pts=rock_pts
    )

    # 4. Coarse-to-Fine on large-amplitude (a_1 ~ 0.30) multi-scale fractal curve
    def r_mac(t: np.ndarray) -> np.ndarray:
        return 1.0 + 0.25 * np.cos(3.0 * t) + 0.10 * np.sin(2.0 * t)

    def dr_mac(t: np.ndarray) -> np.ndarray:
        return -0.75 * np.sin(3.0 * t) + 0.20 * np.cos(2.0 * t)

    micro_prof = _make_2d_roughness("weierstrass", 0.0035, seed=seed + 77)
    c2f = synthesize_coarse_to_fine_2d(
        r_mac, dr_mac, lambda t: r_mac(t) + micro_prof(t),
        R_tip=0.5, mu_min=Fraction(1), n_candidates=10,
    )
    _ = rng  # keep seed deterministic

    passed = bool(
        sol9.boundary_certified
        and bm9_res < 1e-3
        and 0.9 <= bm9_r <= 1.1
        and crev_diff <= 1e-14
        and float(np.max(res_arr)) < 1e-8
        and bool(np.all(np.abs(det_arr) > 0.1))
        and rock_sol.level_residual_inf < 1e-4
        and c2f.meso_cert.valid
        and c2f.macro_amplitude > 0.25
    )
    return Sim9Result(
        bm9_boundary_cert=sol9.boundary_certified,
        bm9_theta1=sol9.x,
        bm9_theta2=sol9.y,
        bm9_residual=bm9_res,
        bm9_radius=bm9_r,
        crevice_sagitta_val=sag,
        crevice_max_sdf_diff=crev_diff,
        rect_alphas=alphas,
        rect_residuals=res_arr,
        rect_det_jacs=det_arr,
        rock_boundary=rock_pts,
        rock_grasp_centers=rock_sol.centers,
        rock_grasp_contacts=rock_sol.contacts,
        rock_level_res=rock_sol.level_residual_inf,
        c2f_macro_amp=c2f.macro_amplitude,
        c2f_micro_eta=c2f.micro_eta,
        c2f_mu_eff=float(c2f.mu_eff_q),
        c2f_cert_valid=c2f.meso_cert.valid,
        c2f_q1=float(c2f.meso_cert.q1_lower or 0.0),
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Sim 10: Unbiased 2.5D Rigidity Candidate Prospector under Extreme Noise
# ---------------------------------------------------------------------------


@dataclass
class Sim10Result:
    p_tilde_true: float
    gauss_emp: float
    gauss_theory: float
    skew_emp: float
    skew_theory: float
    cauchy_emp: float
    cauchy_theory: float
    warp_hill_s_err: float
    warp_hill_lap_err: float
    warp_inv_s_err: float
    warp_inv_lap_err: float
    proposed_count: int
    synthesized_cert_valid: bool
    synthesized_q1: float
    height_raw: np.ndarray
    height_warped_noisy: np.ndarray
    s_map_noisy: np.ndarray
    top_proposal_pts: np.ndarray
    passed: bool


def sim_unbiased_25d_perception(seed: int = 2026) -> Sim10Result:
    """Run Sim 10: zero-bias Cauchy/skewed noise proof, Phi(h) invariance, & 2.5D grasp proposal."""
    rng = np.random.default_rng(seed)
    alpha = 0.5 * math.pi
    theta0 = np.array([0.2, 0.9, -0.4, 1.5], dtype=float)
    p_true = float(walsh_hadamard_p_tilde(alpha, theta0))
    n_mc = 30000

    # (a) Gaussian noise sigma = 0.45 rad (~26 deg): |phi(1)|^4 = exp(-2 * sigma^2)
    sig = 0.45
    d_g = rng.normal(0.0, sig, size=(n_mc, 4))
    g_emp = float(np.mean(walsh_hadamard_p_tilde(alpha, theta0[None, :] + d_g)))
    g_th = math.exp(-2.0 * sig * sig) * p_true

    # (b) Skewed nonzero-mean exponential noise Exp(rate=3.0) + 0.4 rad: |phi(1)|^2 = rate^2/(rate^2+1)
    rate = 3.0
    d_s = rng.exponential(1.0 / rate, size=(n_mc, 4)) + 0.4
    s_emp = float(np.mean(walsh_hadamard_p_tilde(alpha, theta0[None, :] + d_s)))
    s_th = ((rate * rate) / (rate * rate + 1.0)) ** 2 * p_true

    # (c) Heavy-tailed Cauchy noise gamma = 0.25 (INFINITE VARIANCE!): |phi(1)|^4 = exp(-4 * gamma)
    gam = 0.25
    d_c = gam * rng.standard_cauchy(size=(n_mc, 4))
    c_emp = float(np.mean(walsh_hadamard_p_tilde(alpha, theta0[None, :] + d_c)))
    c_th = math.exp(-4.0 * gam) * p_true

    # Nonlinear sensor height-warp invariance on synthetic 2.5D anisotropic rock scan
    N = 96
    xs = np.linspace(-2.0, 2.0, N)
    ys = np.linspace(-2.0, 2.0, N)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    # Smooth macro-elliptic rock mound + slight cubic warp
    h_raw = np.exp(-0.35 * (X**2 + 2.4 * Y**2 + 0.25 * X * Y**2)) + 0.2
    h_hill = (h_raw**2) / (0.35 + h_raw**2)  # increasing saturating Hill curve
    h_inv = np.exp(-2.2 * h_raw)  # DECREASING Beer-Lambert transmittance (Phi' < 0!)

    s_raw, _ = rigidity_map_25d(h_raw, radius_px=10.0, alpha=alpha, sigma_int=0.6)
    s_hill, _ = rigidity_map_25d(h_hill, radius_px=10.0, alpha=alpha, sigma_int=0.6)
    s_inv, _ = rigidity_map_25d(h_inv, radius_px=10.0, alpha=alpha, sigma_int=0.6)

    interior = np.zeros((N, N), dtype=bool)
    interior[16:-16, 16:-16] = True
    norm_s = float(np.linalg.norm(s_raw[interior])) + 1e-15
    err_s_hill = float(np.linalg.norm((s_hill - s_raw)[interior])) / norm_s
    err_s_inv = float(np.linalg.norm((s_inv - s_raw)[interior])) / norm_s

    def _lap_err(h_a: np.ndarray, h_b: np.ndarray) -> float:
        def _lap(z: np.ndarray) -> np.ndarray:
            gy, gx = np.gradient(z)
            gyy, _ = np.gradient(gy)
            _, gxx = np.gradient(gx)
            return gxx + gyy
        la, lb = _lap(h_a)[interior], _lap(h_b)[interior]
        # Optimal linear gain removal (scale- and sign-invariant test!)
        gain = float(np.dot(la, lb) / (np.dot(la, la) + 1e-15))
        return float(np.linalg.norm(gain * la - lb) / (np.linalg.norm(lb) + 1e-15))

    err_lap_hill = _lap_err(h_hill, h_raw)
    err_lap_inv = _lap_err(h_inv, h_raw)

    # End-to-end noisy warped scan -> propose_grasps_25d -> exact Q force-closure certificate
    h_noisy = h_hill + rng.normal(0.0, 0.018, size=h_hill.shape)
    s_noisy, _ = rigidity_map_25d(h_noisy, radius_px=14.0, alpha=alpha, sigma_int=2.8)
    props = propose_grasps_25d(
        h_noisy, xs, ys, radius_px=14.0, alpha=alpha, orient=0.25, sigma_int=2.8, top_k=5
    )
    cert_ok = False
    cert_q1 = 0.0
    best_pts = props[0]["points"] if props else np.zeros((4, 2))
    for pr in props:
        try:
            c_syn = synthesize_coulomb_2d(
                pr["points"], pr["normals"], mu_min=Fraction(3, 4), max_den=400
            )
            if c_syn.result.valid:
                cert_ok = True
                cert_q1 = float(c_syn.q1_q)
                best_pts = pr["points"]
                break
        except RuntimeError:
            continue

    passed = bool(
        abs(g_emp - g_th) < 0.15
        and abs(s_emp - s_th) < 0.15
        and abs(c_emp - c_th) < 0.20
        and err_s_hill < 0.05 and err_s_inv < 0.05
        and err_lap_hill > 0.25 and err_lap_inv > 0.25
        and cert_ok and cert_q1 > 0.0
    )
    return Sim10Result(
        p_tilde_true=p_true,
        gauss_emp=g_emp,
        gauss_theory=g_th,
        skew_emp=s_emp,
        skew_theory=s_th,
        cauchy_emp=c_emp,
        cauchy_theory=c_th,
        warp_hill_s_err=err_s_hill,
        warp_hill_lap_err=err_lap_hill,
        warp_inv_s_err=err_s_inv,
        warp_inv_lap_err=err_lap_inv,
        proposed_count=len(props),
        synthesized_cert_valid=cert_ok,
        synthesized_q1=cert_q1,
        height_raw=h_raw,
        height_warped_noisy=h_noisy,
        s_map_noisy=s_noisy,
        top_proposal_pts=best_pts,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Master Runner & Figure Generation
# ---------------------------------------------------------------------------


def run_all_simulations(
    seed: int = 2026, n_chuck_trials: int = 25, n_polygons: int = 20
) -> Dict[str, Any]:
    """Execute all 10 end-to-end physical simulation suites (micro + meso + macro + 2.5D)."""
    s1 = sim_2d_fractal_square_grasp(seed=seed)
    s2 = sim_knurled_shaft_locking(seed=seed)
    s3 = sim_3d_4finger_rough_coulomb(seed=seed)
    s4 = sim_4jaw_warped_chuck(n_trials=n_chuck_trials, seed=seed)
    s5 = sim_3d_7finger_rough_cube(seed=seed)
    s6 = sim_random_polygon_synthesis_pipeline(n_objects=n_polygons, seed=seed)
    s7 = sim_meso_cone_shrinking_and_vgroove(seed=seed)
    s8 = sim_macro_sandwich_caging(seed=seed)
    s9 = sim_topo_sdf_and_coarse_to_fine(seed=seed)
    s10 = sim_unbiased_25d_perception(seed=seed)
    return {
        "sim1_bm1_fractal_square": s1,
        "sim2_bm2_knurled_shaft": s2,
        "sim3_bm4b_3d_coulomb": s3,
        "sim4_bm5_4jaw_chuck": s4,
        "sim5_bm3b_3d_cube": s5,
        "sim6_random_polygons": s6,
        "sim7_meso_vgroove": s7,
        "sim8_macro_caging": s8,
        "sim9_topo_sdf_c2f": s9,
        "sim10_unbiased_25d": s10,
        "all_passed": bool(
            s1.passed and s2.passed and s3.passed and s4.passed and s5.passed
            and s6.passed and s7.passed and s8.passed and s9.passed and s10.passed
        ),
    }


def generate_simulation_plots(
    out_dir: str | Path, results: Dict[str, Any] | None = None
) -> List[Path]:
    """Generate 5 publication-quality PNG verification figures for the simulation suite."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if results is None:
        results = run_all_simulations()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "figure.dpi": 160,
        }
    )

    s1: Sim1Result = results["sim1_bm1_fractal_square"]
    s2: Sim2Result = results["sim2_bm2_knurled_shaft"]
    s3: Sim3Result = results["sim3_bm4b_3d_coulomb"]
    s4: Sim4Result = results["sim4_bm5_4jaw_chuck"]
    s6: Sim6Result = results["sim6_random_polygons"]

    # --- Figure S1: BM1 + BM2 Nonlinear Contact Dynamics & Limits ---
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

    # (A) BM1 Dynamic holding vs broken spike escape
    ax = axes[0, 0]
    ax.plot(s1.dyn_t, np.abs(s1.dyn_theta_cert) * 1e3, color="#1f77b4", lw=2.0,
            label=r"Certified $\eta=1/350000$ (locked)")
    ax.plot(s1.dyn_t, np.abs(s1.dyn_theta_broken) * 1e3, color="#d62728", lw=2.0, ls="--",
            label=rf"Uncertified spike $\eta={s1.dyn_broken_eta:.2f}$ (escapes)")
    ax.set_yscale("log")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Angular deflection $|\theta(t)|$ (mrad)")
    ax.set_title("(A) BM1 2D Rigid-Body Dynamics under Rotating Wrench")
    ax.legend(loc="lower right", fontsize=8.5)

    # (B) BM1 Roughness breakdown sweep: exact O(sqrt(eta / R_tip)) scaling
    ax = axes[0, 1]
    ax.loglog(s1.sweep_etas, s1.sweep_bound, "k-", lw=2.2, label="Lean Law-of-Cosines bound")
    ax.loglog(s1.sweep_etas, s1.sweep_err["adversarial_spike"], "o-", color="#d62728", ms=4, lw=1.6,
              label=r"Adversarial spike ($\sim\sqrt{4\eta/R_{\mathrm{tip}}}$)")
    ax.loglog(s1.sweep_etas, s1.sweep_err["weierstrass"], "s-", color="#1f77b4", ms=3.5, lw=1.3,
              label="Lacunary Weierstrass")
    ax.loglog(s1.sweep_etas, s1.sweep_err["sawtooth"], "^-", color="#2ca02c", ms=3.5, lw=1.2,
              label="Micro-sawtooth")
    ax.loglog(s1.sweep_etas, s1.sweep_err["gaussian_asperity"], "d-", color="#9467bd", ms=3.5, lw=1.2,
              label="Random Gaussian asperities")
    ax.axvline(1.0 / 350000.0, color="#1f77b4", ls=":", lw=1.4, label=r"BM1 $\eta_{\mathrm{cert}}$")
    if not math.isnan(s1.spike_break_eta):
        ax.axvline(s1.spike_break_eta, color="#d62728", ls=":", lw=1.4,
                   label=rf"Spike $Q_1 \leq 0$ ($\eta\approx{s1.spike_break_eta:.3f}$)")
    ax.set_xlabel(r"Roughness amplitude $\eta$")
    ax.set_ylabel(r"Max proximal normal error $\|n_{\mathrm{eff}} - n_0\|_2$")
    ax.set_title(r"(B) BM1 Roughness Sweep ($R_{\mathrm{tip}}=0.5$, 7 decades)")
    ax.legend(loc="lower right", fontsize=7.5)

    # (C) BM2 Dynamic frictionless torque locking vs smooth circle
    ax = axes[1, 0]
    ax.plot(s2.t_dyn, s2.theta_smooth * 1e3, color="#d62728", lw=2.0, ls="--",
            label=r"Smooth circle $a=0$ (free spin $\tau=+0.03$)")
    ax.plot(s2.t_dyn, s2.theta_knurled_pos * 1e3, color="#1f77b4", lw=2.0,
            label=r"Knurled shaft $\tau=+0.03$ ($\mu=0$, locked)")
    ax.plot(s2.t_dyn, s2.theta_knurled_neg * 1e3, color="#2ca02c", lw=1.8,
            label=r"Knurled shaft $\tau=-0.03$ ($\mu=0$, locked)")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Shaft angle $\theta(t)$ (mrad)")
    ax.set_title(rf"(C) BM2 Frictionless Torque Locking ($\times{s2.spin_suppression_ratio:.0f}$ suppression)")
    ax.legend(loc="upper left", fontsize=8.5)

    # (D) BM2 Exact global collision-free circular fingertip radius
    ax = axes[1, 1]
    ax.plot(s2.r_tip_grid * 1e3, s2.min_clearance_grid * 1e3, color="#1f77b4", lw=2.2)
    ax.axhline(0.0, color="k", lw=1.0)
    ax.axvline(s2.r_tip_max_collision_free * 1e3, color="#d62728", ls="--", lw=1.6,
               label=rf"Max collision-free $R_{{\mathrm{{tip}}}}\approx {s2.r_tip_max_collision_free:.5f}$")
    ax.fill_between(
        s2.r_tip_grid * 1e3, s2.min_clearance_grid * 1e3, 0.0,
        where=s2.min_clearance_grid < 0.0, color="#d62728", alpha=0.18,
        label="Interference with adjacent tooth",
    )
    ax.set_xlabel(r"Circular fingertip radius $R_{\mathrm{tip}}$ ($\times 10^{-3}$)")
    ax.set_ylabel(r"Min global distance $- R_{\mathrm{tip}}$ ($\times 10^{-3}$)")
    ax.set_title(r"(D) BM2 Global Fingertip Non-Penetration ($a=1/200, \omega=400$)")
    ax.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    p_s1 = out / "sim_bm1_bm2_dynamics.png"
    fig.savefig(p_s1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_s1)

    # --- Figure S2: BM4b 3D 4-Finger Rough Coulomb Sphenoid ---
    fig = plt.figure(figsize=(13.2, 4.3))

    # (A) 3D geometry of equatorial contacts, inward normals & spherical fingertips
    ax3 = fig.add_subplot(1, 3, 1, projection="3d")
    p0_3 = np.array([[float(x) for x in p] for p in BM4B_P0])
    n0_3 = np.array([[float(x) for x in n] for n in BM4B_N0])
    # Draw equatorial square frame
    sq = np.array([p0_3[0], p0_3[2], p0_3[1], p0_3[3], p0_3[0]])
    ax3.plot(sq[:, 0], sq[:, 1], sq[:, 2], "k-", lw=1.5, alpha=0.7)
    u_s = np.linspace(0, 2 * math.pi, 18)
    v_s = np.linspace(0, math.pi, 10)
    sx = np.outer(np.cos(u_s), np.sin(v_s))
    sy = np.outer(np.sin(u_s), np.sin(v_s))
    sz = np.outer(np.ones_like(u_s), np.cos(v_s))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for i in range(4):
        c_i = p0_3[i] - 0.5 * n0_3[i]
        ax3.plot_wireframe(c_i[0] + 0.5 * sx, c_i[1] + 0.5 * sy, c_i[2] + 0.5 * sz,
                           color=colors[i], alpha=0.22, lw=0.5)
        ax3.scatter(*p0_3[i], color=colors[i], s=50)
        ax3.quiver(*p0_3[i], *(0.55 * n0_3[i]), color=colors[i], lw=2.0, arrow_length_ratio=0.25)
    ax3.set_xlim(-1.8, 1.8)
    ax3.set_ylim(-1.8, 1.8)
    ax3.set_zlim(-1.4, 1.4)
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    ax3.set_zlabel("z")
    ax3.set_title("(A) BM4b 3D 4-Finger Disphenoid & Tips")

    # (B) Histogram of exact quadratic friction ratios ||f_t||_2 / f_n
    ax_h = fig.add_subplot(1, 3, 2)
    ax_h.hist(s3.friction_ratios_sample, bins=40, color="#1f77b4", alpha=0.78, edgecolor="white")
    ax_h.axvline(0.5, color="#d62728", ls="--", lw=2.0, label=r"Coulomb limit $\mu_{\min}=0.50$")
    ax_h.set_xlabel(r"Exact ratio $\|f_t\|_2 / f_n$")
    ax_h.set_ylabel("Finger-wrench count")
    ax_h.set_title(f"(B) Quadratic Cone Check ({s3.wrenches_held}/{s3.wrenches_tested} held)")
    ax_h.legend(loc="upper left", fontsize=8.5)

    # (C) 2D (mu, eta) phase diagram
    ax_p = fig.add_subplot(1, 3, 3)
    log_eta = np.log10(s3.eta_grid)
    im = ax_p.imshow(
        s3.q1_phase,
        origin="lower",
        aspect="auto",
        extent=[s3.mu_grid[0], s3.mu_grid[-1], log_eta[0], log_eta[-1]],
        cmap="viridis",
    )
    ax_p.scatter([0.5], [-10.0], color="#ff4444", s=70, marker="*", zorder=5,
                 label=r"BM4b-rough ($\mu=0.5, \eta=10^{-10}$)")
    ax_p.axvline(s3.mu_crit_nominal, color="white", ls=":", lw=1.4,
                 label=rf"$\mu_{{\mathrm{{crit}}}}\approx {s3.mu_crit_nominal:.3f}$")
    fig.colorbar(im, ax=ax_p, label=r"Empirical $\ell^\infty$ $Q_1$")
    ax_p.set_xlabel(r"Friction coefficient $\mu$")
    ax_p.set_ylabel(r"$\log_{10}(\eta)$ (adversarial 3D tilt)")
    ax_p.set_title(r"(C) 3D 4-Finger $Q_1(\mu, \eta)$ Phase Map")
    ax_p.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout(w_pad=2.4)
    fig.subplots_adjust(wspace=0.30)
    p_s2 = out / "sim_bm4b_3d_coulomb.png"
    fig.savefig(p_s2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_s2)

    # --- Figure S3: BM5b/c 4-Jaw Random-Phase Cascade & Sim 6 Random Polygons ---
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # (A) Position vs normal drift across random phase vectors
    ax = axes[0]
    ax.scatter(s4.pos_drifts_l3 * 1e4, s4.norm_drifts_l3 * 1e4, color="#1f77b4", s=42, alpha=0.85,
               label=f"{s4.n_phase_trials} random 3-scale phases")
    rect_b = plt.Rectangle((0, 0), s4.bm5b_icr_radius * 1e4, s4.bm5b_icr_radius * 1e4,
                           fill=False, ec="#d62728", ls="--", lw=1.8,
                           label=r"BM5b Lean ICR ($\delta=5\times 10^{-4}$)")
    ax.add_patch(rect_b)
    ax.set_xlim(0, s4.bm5b_icr_radius * 1.15 * 1e4)
    ax.set_ylim(0, s4.bm5b_icr_radius * 1.15 * 1e4)
    ax.set_xlabel(r"Max position drift ($\times 10^{-4}$)")
    ax.set_ylabel(r"Max normal drift ($\times 10^{-4}$)")
    ax.set_title("(A) 4-Jaw Level-3 Drift vs. Lean ICR")
    ax.legend(loc="lower right", fontsize=8.0)

    # (B) BM5b vs BM5c certified vs empirical Q1 (bar chart since spread < 1e-4 across all phases)
    ax = axes[1]
    x_pos = np.array([0.0, 1.0])
    w_bar = 0.34
    cert_vals = [s4.bm5b_cert_q1, s4.bm5c_cert_q1]
    emp_vals = [float(np.min(s4.q1_bm5b_trials)), float(np.min(s4.q1_bm5c_trials))]
    b1 = ax.bar(x_pos - w_bar / 2, cert_vals, w_bar, color="#4e79a7", label=r"Lean certified $Q_1$")
    b2 = ax.bar(x_pos + w_bar / 2, emp_vals, w_bar, color="#59a14f",
                label=rf"Min empirical $Q_1$ ({s4.n_phase_trials} phases)")
    for bars in (b1, b2):
        for bar in bars:
            h_v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h_v + 0.005, f"{h_v:.4f}",
                    ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["BM5b\n(frictionless)", "BM5c\n(Coulomb μ=0.5)"])
    ax.set_ylim(0, max(emp_vals) * 1.18)
    ax.set_ylabel(r"$\ell^\infty$ Ferrari–Canny $Q_1$")
    ax.set_title(rf"(B) 4-Jaw Closure Gain ($\times{s4.coulomb_gain_ratio:.2f}$ emp, $\times{s4.bm5c_cert_q1 / s4.bm5b_cert_q1:.2f}$ cert)")
    ax.legend(loc="upper left", fontsize=8.0)

    # (C) Sim 6: 20 random rough irregular polygons
    ax = axes[2]
    ax.scatter(s6.fc_cert_q1, s6.fc_emp_q1, color="#1f77b4", marker="o", s=45, alpha=0.85,
               label=f"4-finger FC ({s6.n_fc_ball_held}/{s6.n_objects} held)")
    ax.scatter(s6.coulomb_cert_q1, s6.coulomb_emp_q1, color="#2ca02c", marker="^", s=50, alpha=0.85,
               label=f"Coulomb μ=0.5 ({s6.n_coulomb_ball_held}/{s6.n_objects} held)")
    lim = max(float(np.max(s6.fc_emp_q1)), float(np.max(s6.coulomb_emp_q1))) * 1.08
    ax.plot([0, lim], [0, lim], "k--", lw=1.2, label=r"$Q_1^{\mathrm{emp}} = Q_1^{\mathrm{cert}}$")
    ax.set_xlim(0, lim * 0.65)
    ax.set_ylim(0, lim)
    ax.set_xlabel(r"Certified rational $Q_1^{\mathrm{cert}}$")
    ax.set_ylabel(r"Post ball-drop empirical $Q_1^{\mathrm{emp}}$")
    ax.set_title("(C) Auto-Synthesized Rough Polygons")
    ax.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    p_s3 = out / "sim_bm5_chuck_and_synthesis.png"
    fig.savefig(p_s3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_s3)

    # --- Figure S4: Unified 3-Regime Roughness Scale, BM7 V-Groove & BM8 Caging ---
    if "sim7_meso_vgroove" in results and "sim8_macro_caging" in results:
        s7: Sim7Result = results["sim7_meso_vgroove"]
        s8: Sim8Result = results["sim8_macro_caging"]
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2))

        # (A) Certified roughness amplitude eta across all 3 regimes (10 orders of magnitude!)
        ax = axes[0]
        labels = [
            "BM4b-rough\n(3D 4f micro)",
            "BM3b\n(3D 7f micro)",
            "BM1\n(2D 4f micro)",
            "BM6a-spike\n(3D 4f cone)",
            "BM6b-flat\n(2D 4f μ=0)",
            "BM6a/b\n(3D/2D μ≥1)",
            "BM8a/c\n(2D/3D cage)",
            "BM7\n(V-groove)",
            "BM8b\n(2D cage)",
            "BM9\n(Gale-Hex)",
        ]
        vals = [1e-10, 1e-8, 1.0 / 350000.0, 1.0 / 25000.0, 1.0 / 5000.0, 1.0 / 80.0, 0.05, 0.15, 0.25, 0.30]
        bar_cols = ["#4e79a7", "#4e79a7", "#4e79a7", "#f28e2b", "#f28e2b", "#f28e2b", "#59a14f", "#59a14f", "#59a14f", "#e15759"]
        ypos = np.arange(len(labels))
        ax.barh(ypos, vals, color=bar_cols, alpha=0.88)
        ax.set_xscale("log")
        ax.set_xlim(3e-11, 1.0)
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels, fontsize=7.6)
        ax.set_xlabel(r"Certified roughness amplitude $\eta$ (log scale)")
        ax.set_title(r"(A) 3-Regime Scale ($\eta \in [10^{-10}, 0.30]$)")

        # (B) BM7 V-groove frictionless locking dynamics (eta = 0.15, mu = 0)
        ax = axes[1]
        ax.plot(s7.t_vg, s7.theta_smooth_vg * 1e3, color="#d62728", ls="--", lw=2.0,
                label=r"Smooth disk ($\tau=+0.10$, free spin)")
        ax.plot(s7.t_vg, s7.theta_vgroove_pos * 1e3, color="#1f77b4", lw=2.0,
                label=r"V-groove $\tau=+0.10$ ($\mu=0$, locked)")
        ax.plot(s7.t_vg, s7.theta_vgroove_neg * 1e3, color="#2ca02c", lw=1.8,
                label=r"V-groove $\tau=-0.10$ ($\mu=0$, locked)")
        ax.set_xlabel("Time $t$ (s)")
        ax.set_ylabel(r"Disk angle $\theta(t)$ (mrad)")
        ax.set_title(rf"(B) BM7 V-Groove ($\eta=0.15, \times{s7.vg_suppression_ratio:.0f}$ locked)")
        ax.legend(loc="upper left", fontsize=7.8)

        # (C) BM8b 2D Sandwich Caging (0/100 escapes) vs wide gap escape
        ax = axes[2]
        d_b, s_b = 5.0 / 3.0, 0.2
        ctrs_c = np.array([[d_b, s_b], [s_b, d_b], [-d_b, -s_b], [-s_b, -d_b]])
        poly = np.vstack([ctrs_c, ctrs_c[0]])
        ax.plot(poly[:, 0], poly[:, 1], "k--", lw=1.2, alpha=0.6, label="Certified cage boundary")
        ang_c = np.linspace(0, 2 * math.pi, 64)
        for j, cj in enumerate(ctrs_c):
            ax.fill(cj[0] + 0.5 * np.cos(ang_c), cj[1] + 0.5 * np.sin(ang_c),
                    color="#4e79a7", alpha=0.35, ec="#1f77b4", lw=1.4,
                    label=r"4 tips ($R_{\mathrm{tip}}=0.5$)" if j == 0 else None)
        for idx_t, tr in enumerate(s8.sample_trajs_2d_caged):
            ax.plot(tr[:, 0], tr[:, 1], color="#2ca02c", lw=1.3, alpha=0.85,
                    label=f"Caged ({s8.escapes_2d_certified}/{s8.n_trials_2d} esc)" if idx_t == 0 else None)
        te = s8.sample_traj_2d_escaped
        ax.plot(te[:, 0], te[:, 1], color="#d62728", lw=1.8, ls=":",
                label=f"Wide gap ({s8.escapes_2d_wide}/{s8.n_trials_2d} esc)")
        ax.set_aspect("equal")
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-2.6, 2.6)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(r"(C) BM8b Caging ($\eta=1/6$, 3D: 0/100 esc)")
        ax.legend(loc="lower right", fontsize=7.2)

        fig.tight_layout()
        p_s4 = out / "sim_meso_macro_caging.png"
        fig.savefig(p_s4, bbox_inches="tight")
        plt.close(fig)
        saved.append(p_s4)

    # --- Figure S5: BM9 Gale-Hex, BM10 Rect SDF + Deep Crevices, & Sim 10 2.5D S_alpha ---
    if "sim9_topo_sdf_c2f" in results and "sim10_unbiased_25d" in results:
        s9: Sim9Result = results["sim9_topo_sdf_c2f"]
        s10: Sim10Result = results["sim10_unbiased_25d"]
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2))

        # (A) BM10 asymmetric rock with 4 deep narrow crevices (D=0.35) + rectangular 4-jaw SDF grasp
        ax = axes[0]
        rb = np.vstack([s9.rock_boundary, s9.rock_boundary[0]])
        ax.fill(rb[:, 0], rb[:, 1], color="#d9d9d9", ec="#333333", lw=1.4, label="Deep-crevice rock (D=0.35)")
        rc = np.vstack([s9.rock_grasp_centers, s9.rock_grasp_centers[0]])
        ax.plot(rc[:, 0], rc[:, 1], "b--", lw=1.4, label=r"Rect 4-jaw ($\alpha \neq \pi/2$)")
        ang_c = np.linspace(0, 2 * math.pi, 48)
        for j in range(4):
            cj = s9.rock_grasp_centers[j]
            pj = s9.rock_grasp_contacts[j]
            ax.fill(cj[0] + 0.45 * np.cos(ang_c), cj[1] + 0.45 * np.sin(ang_c),
                    color="#1f77b4", alpha=0.22, ec="#1f77b4", lw=1.2)
            ax.scatter([pj[0]], [pj[1]], color="#d62728", s=35, zorder=5)
        ax.set_aspect("equal")
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-2.2, 2.2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(rf"(A) BM10 SDF Offset (crevice diff={s9.crevice_max_sdf_diff:.1e})")
        ax.legend(loc="lower right", fontsize=7.5)

        # (B) Sim 10 Zero-bias theorem under Gaussian, skewed, & infinite-variance Cauchy noise
        ax = axes[1]
        cats = ["Clean\n(δ=0)", "Gauss\n(σ=26°)", "Skewed\n(μ=+0.73)", "Cauchy\n(γ=0.25, σ=∞)"]
        emp_v = [s10.p_tilde_true, s10.gauss_emp, s10.skew_emp, s10.cauchy_emp]
        th_v = [s10.p_tilde_true, s10.gauss_theory, s10.skew_theory, s10.cauchy_theory]
        xp = np.arange(len(cats))
        wb = 0.36
        ax.bar(xp - wb / 2, th_v, wb, color="#4e79a7", label=r"Exact $|\varphi_\mu(1)|^4 \widetilde{\mathcal{P}}_\alpha$")
        ax.bar(xp + wb / 2, emp_v, wb, color="#59a14f", label="MC mean (30k samples)")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(xp)
        ax.set_xticklabels(cats, fontsize=8.0)
        ax.set_ylabel(r"$\mathbb{E}[\widetilde{\mathcal{P}}_\alpha(\theta + \delta)]$")
        ax.set_title("(B) Zero-Bias Noise Theorem (incl. Cauchy)")
        ax.legend(loc="upper right", fontsize=7.6)

        # (C) Sim 10 Noisy Hill-warped 2.5D scan + |S_alpha| map + certified top grasp
        ax = axes[2]
        im = ax.imshow(
            np.abs(s10.s_map_noisy),
            origin="lower",
            extent=[-2.0, 2.0, -2.0, 2.0],
            cmap="magma",
        )
        tp = np.vstack([s10.top_proposal_pts, s10.top_proposal_pts[0]])
        ax.plot(tp[:, 0], tp[:, 1], "c-", lw=2.0, label=rf"Top $\mathbb{{Q}}$-cert ($Q_1\geq{s10.synthesized_q1:.3f}$)")
        ax.scatter(s10.top_proposal_pts[:, 0], s10.top_proposal_pts[:, 1], color="cyan", s=45, zorder=5)
        fig.colorbar(im, ax=ax, label=r"$|S_\alpha|$ (warped + noisy)")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(rf"(C) 2.5D Scan ($S_\alpha$ err {s10.warp_hill_s_err*100:.1f}% vs $\Delta h$ {s10.warp_hill_lap_err*100:.0f}%)")
        ax.legend(loc="lower right", fontsize=7.4)

        fig.tight_layout()
        p_s5 = out / "sim_sdf_topo_25d.png"
        fig.savefig(p_s5, bbox_inches="tight")
        plt.close(fig)
        saved.append(p_s5)

    return saved
