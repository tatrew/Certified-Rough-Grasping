"""MuJoCo MJCF exporter and 6-DOF dynamic grasp verification bridge.

Builds a self-contained MJCF XML scene from a loaded :class:`ScanCloud` or
:class:`DepthScan` and a certified :class:`ScanGraspPlan`:

* For 3D rough surfaces (``collision="spheres"``, default), represents the free rigid body
  as a union of **inward-inset** surface spheres tangent to the exact scan vertices, so
  MuJoCo preserves real concavities, bumps, and asperities instead of silently replacing a
  non-convex rock mesh with its convex hull (while still attaching the binary ``.stl`` as a
  visual asset when mesh faces exist).
* ``collision="mesh"`` exports a binary ``.stl`` and collides against it directly (note:
  MuJoCo uses the convex hull of a raw mesh geom for collision).
* ``collision="hfield"`` additionally exports a static normalized elevation field asset for
  2.5D :class:`DepthScan` rasters (grasped body tests still use free-body inset spheres).
* Uses ``condim="3"`` with MuJoCo's elliptic quadratic friction cone (matching
  ``HasForceClosure3D``) for ``meso3d`` / ``depth25d``, and ``condim="1"`` (exact
  frictionless normal-only contact) for ``cage3d``.

Generating MJCF XML requires zero optional dependencies. Running dynamic rollouts requires
the optional ``mujoco`` package (``pip install mujoco``).
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple
from xml.sax.saxutils import escape

import numpy as np

from .scan_io import DepthScan, ScanCloud, write_stl_binary
from .scan_planner import ScanGraspPlan, _estimate_spacing, _farthest_point_indices

CollisionMode = Literal["spheres", "mesh", "hfield"]


@dataclass(frozen=True)
class MuJoCoGraspResult:
    """Telemetry from a closed-loop 4-finger squeeze + 12-direction wrench rollout."""

    mujoco_version: str
    mode: str
    collision: str
    mu_sim: float
    mass_kg: float
    squeeze_force_n: float
    disturbance_force_n: float
    disturbance_torque_nm: float
    gravity_mps2: float
    settled_active_fingers: int
    settled_disp_mm: float
    wrenches_held: int
    wrenches_tested: int
    disp_limit_mm: float
    rot_limit_deg: float
    max_disp_mm: float
    max_rot_deg: float
    max_friction_ratio: float
    passed: bool
    xml_path: str | None = None
    disturbances: List[Dict[str, Any]] = field(default_factory=list)
    notes: str = ""

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "mujoco_version": self.mujoco_version,
            "mode": self.mode,
            "collision": self.collision,
            "mu_sim": self.mu_sim,
            "mass_kg": self.mass_kg,
            "squeeze_force_n": self.squeeze_force_n,
            "disturbance_force_n": self.disturbance_force_n,
            "disturbance_torque_nm": self.disturbance_torque_nm,
            "gravity_mps2": self.gravity_mps2,
            "settled_active_fingers": self.settled_active_fingers,
            "settled_disp_mm": self.settled_disp_mm,
            "wrenches_held": self.wrenches_held,
            "wrenches_tested": self.wrenches_tested,
            "disp_limit_mm": self.disp_limit_mm,
            "rot_limit_deg": self.rot_limit_deg,
            "max_disp_mm": self.max_disp_mm,
            "max_rot_deg": self.max_rot_deg,
            "max_friction_ratio": self.max_friction_ratio,
            "passed": self.passed,
            "xml_path": self.xml_path,
            "disturbances": self.disturbances,
            "notes": self.notes,
        }


def mujoco_available() -> bool:
    """Return True if the optional ``mujoco`` Python package can be imported."""
    try:
        import mujoco  # noqa: F401

        return True
    except ImportError:
        return False


def _fmt_vec(v: np.ndarray) -> str:
    return " ".join(f"{float(x):.6f}" for x in v)


def _extract_body_cloud(scan: ScanCloud | DepthScan, plan: ScanGraspPlan) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return ``(points_rel, normals_in, faces)`` expressed in the body frame ``plan.center_world``."""
    if isinstance(scan, DepthScan):
        hm = scan.height_map
        h_vals = hm[scan.valid_mask]
        h_lo = float(np.percentile(h_vals, 10.0))
        h_hi = float(np.percentile(h_vals, 98.0))
        thresh = h_lo + 0.25 * (h_hi - h_lo)
        mask = scan.valid_mask & (hm >= thresh)
        yy, xx = np.where(mask)
        if len(xx) < 16:
            thresh_lo = h_lo + 0.10 * (h_hi - h_lo)
            yy, xx = np.where(scan.valid_mask & (hm >= thresh_lo))
        if len(xx) < 4:
            raise ValueError("Depth scan has too few foreground object pixels to build a free rigid body.")
        xs = scan.xs[xx]
        ys = scan.ys[yy]
        zs = hm[yy, xx]
        pts = np.column_stack([xs, ys, zs])
        # Replicate a thin lower skirt at z = 0.25 * z_grasp so side fingers contact solidly
        z_base = max(0.0, float(plan.diagnostics.get("z_grasp_height_m", h_hi * 0.5)) * 0.4)
        z_mid = float(plan.diagnostics.get("z_grasp_height_m", h_hi * 0.5))
        skirt = np.column_stack([xs, ys, np.full_like(zs, z_base)])
        mid_band = np.column_stack([xs, ys, np.full_like(zs, z_mid)])
        pts = np.vstack([pts, mid_band, skirt])
        to_in = plan.center_world[None, :] - pts
        norms = np.linalg.norm(to_in, axis=1, keepdims=True)
        nms = to_in / np.maximum(norms, 1e-12)
        return pts - plan.center_world[None, :], nms, None
    return scan.points - plan.center_world[None, :], scan.normals, scan.faces


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(np.clip(np.dot(q1, q2), -1.0, 1.0)))
    return math.degrees(2.0 * math.acos(dot))


def build_mjcf_scene(
    scan: ScanCloud | DepthScan,
    plan: ScanGraspPlan,
    out_xml: str | Path,
    collision: CollisionMode = "spheres",
    mu: float | None = None,
    mass_kg: float = 0.25,
    squeeze_force_n: float = 20.0,
    gravity_mps2: float = 0.0,
    max_collision_spheres: int = 180,
    timestep: float = 0.001,
    standoff_m: float | None = None,
) -> Path:
    """Write a self-contained MuJoCo MJCF XML scene for ``(scan, plan)``."""
    if not plan.valid:
        raise ValueError(f"Refusing to build grasp scene from INVALID plan: {plan.message}")

    xml_path = Path(out_xml)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    pts_rel, nms_in, faces = _extract_body_cloud(scan, plan)

    is_cage = plan.mode == "cage3d"
    mu_val = 0.0 if is_cage else float(plan.mu_min if mu is None else mu)
    condim = 1 if (is_cage or mu_val <= 1e-9) else 3
    fric_str = "0.0001 0.00001 0.00001" if condim == 1 else f"{mu_val:.5f} 0.0005 0.0001"

    assets_lines: List[str] = []
    geom_lines: List[str] = []
    extra_world_lines: List[str] = []

    use_mesh_col = collision == "mesh" and faces is not None and len(faces) > 0
    if faces is not None and len(faces) > 0:
        stl_name = f"{xml_path.stem}_object.stl"
        stl_path = xml_path.parent / stl_name
        write_stl_binary(stl_path, pts_rel, faces)
        assets_lines.append(f'    <mesh name="scanned_mesh" file="{escape(stl_name)}"/>')
        if use_mesh_col:
            geom_lines.append(
                f'      <geom name="obj_mesh_col" type="mesh" mesh="scanned_mesh" '
                f'condim="{condim}" friction="{fric_str}" rgba="0.45 0.56 0.68 0.92" '
                f'solref="0.004 1.0" solimp="0.95 0.99 0.0005"/>'
            )
        else:
            geom_lines.append(
                '      <geom name="obj_visual" type="mesh" mesh="scanned_mesh" '
                'contype="0" conaffinity="0" mass="0" rgba="0.45 0.56 0.68 0.85"/>'
            )

    if collision == "hfield" and isinstance(scan, DepthScan):
        from PIL import Image

        hf_name = f"{xml_path.stem}_hfield.png"
        hm = scan.height_map
        h_min = float(np.min(hm))
        h_span = max(float(np.max(hm) - h_min), 1e-5)
        norm_img = np.clip((hm - h_min) / h_span * 65535.0, 0, 65535).astype(np.uint16)
        Image.fromarray(np.flipud(norm_img)).save(xml_path.parent / hf_name)
        rx = 0.5 * float(abs(scan.xs[-1] - scan.xs[0]))
        ry = 0.5 * float(abs(scan.ys[-1] - scan.ys[0]))
        assets_lines.append(
            f'    <hfield name="depth_hfield" file="{escape(hf_name)}" '
            f'size="{rx:.6f} {ry:.6f} {h_span:.6f} 0.002"/>'
        )
        z_floor = h_min - plan.center_world[2] - 0.002
        extra_world_lines.append(
            f'    <geom name="scan_hfield_vis" type="hfield" hfield="depth_hfield" '
            f'pos="0 0 {z_floor:.6f}" contype="0" conaffinity="0" rgba="0.72 0.72 0.68 0.35"/>'
        )

    if not use_mesh_col:
        sel = _farthest_point_indices(pts_rel, min(len(pts_rel), max_collision_spheres), seed=0)
        pts_sub = pts_rel[sel]
        nms_sub = nms_in[sel]
        spacing = _estimate_spacing(pts_sub, sample_n=min(len(pts_sub), 180))
        # Inset spheres slightly along inward normal so outer envelope stays tangent to scan points
        min_extent = float(np.min(np.ptp(pts_rel, axis=0))) if len(pts_rel) > 1 else plan.scale_r_m
        r_cap = min(0.16 * plan.scale_r_m, 0.35 * min_extent) if min_extent > 1e-6 else 0.16 * plan.scale_r_m
        r_col = float(np.clip(0.55 * spacing, min(0.03 * plan.scale_r_m, r_cap), max(r_cap, 1e-4)))
        rgba = "0.45 0.56 0.68 0.20" if (faces is not None and len(faces) > 0) else "0.45 0.56 0.68 0.90"
        for i in range(len(pts_sub)):
            ctr_i = pts_sub[i] + r_col * nms_sub[i]
            geom_lines.append(
                f'      <geom name="obj_s{i}" type="sphere" pos="{_fmt_vec(ctr_i)}" '
                f'size="{r_col:.6f}" condim="{condim}" friction="{fric_str}" '
                f'mass="0" rgba="{rgba}" solref="0.004 1.0" solimp="0.95 0.99 0.0005"/>'
            )

    # Explicit solid-sphere-equivalent principal inertia at origin (center_world)
    i_diag = 0.4 * float(mass_kg) * (max(plan.scale_r_m * 0.8, 1e-3) ** 2)
    stand = max(0.004, 0.14 * plan.scale_r_m) if standoff_m is None else float(standoff_m)
    max_stroke = stand + (0.002 if is_cage else max(0.008, 0.18 * plan.scale_r_m))
    kp = max(500.0, squeeze_force_n / max(0.001, 0.015 * plan.scale_r_m))
    kv = 2.0 * math.sqrt(kp * 0.08)
    f_lim = max(squeeze_force_n, 250.0) if is_cage else squeeze_force_n

    # Scale each finger's preload limit by its certified equilibrium normal weight from B0_q
    # so asymmetric 4-finger grasps (e.g. two opposing + two orthogonal faces) stay balanced.
    f_weights = np.ones(4, dtype=np.float64)
    if (not is_cage) and "B0_q" in plan.cert_payload and "idx" in plan.cert_payload:
        b0 = plan.cert_payload["B0_q"]
        r_idx = plan.cert_payload["idx"]
        n_r = len(r_idx)
        w_acc = np.zeros(4, dtype=np.float64)
        for j in range(n_r):
            w_acc[int(r_idx[j])] += max(0.0, float(b0[j][n_r - 1]))
        if float(np.max(w_acc)) > 1e-12:
            f_weights = np.clip(w_acc / float(np.max(w_acc)), 0.15, 1.0)

    finger_lines: List[str] = []
    act_lines: List[str] = []
    for k in range(4):
        axis = plan.normals_world[k]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        target_rel = plan.tip_centers_world[k] - plan.center_world
        spawn_rel = target_rel - stand * axis
        fk_lim = f_lim * float(f_weights[k])
        finger_lines.append(
            f'    <body name="finger_{k}" pos="{_fmt_vec(spawn_rel)}">\n'
            f'      <inertial pos="0 0 0" mass="0.08" diaginertia="1e-4 1e-4 1e-4"/>\n'
            f'      <joint name="fjoint_{k}" type="slide" axis="{_fmt_vec(axis)}" '
            f'limited="true" range="-0.005 {max_stroke:.6f}" damping="{kv * 0.25:.3f}"/>\n'
            f'      <geom name="fgeom_{k}" type="sphere" size="{plan.r_tip_m:.6f}" '
            f'condim="{condim}" friction="{fric_str}" rgba="0.92 0.52 0.08 0.82" '
            f'solref="0.004 1.0" solimp="0.95 0.99 0.0005"/>\n'
            f'    </body>'
        )
        act_lines.append(
            f'    <position name="fact_{k}" joint="fjoint_{k}" kp="{kp:.2f}" kv="{kv:.2f}" '
            f'ctrlrange="0 {max_stroke:.6f}" forcerange="{-fk_lim:.3f} {fk_lim:.3f}"/>'
        )

    asset_block = "  <asset>\n" + "\n".join(assets_lines) + "\n  </asset>\n" if assets_lines else ""
    extra_block = ("\n".join(extra_world_lines) + "\n") if extra_world_lines else ""
    geom_block = "\n".join(geom_lines)
    finger_block = "\n".join(finger_lines)
    act_block = "\n".join(act_lines)
    # Attach exact standoff metadata via custom numeric array so standalone XML stays reproducible
    xml_text = (
        f'<mujoco model="certified_rough_grasp_{plan.mode}">\n'
        f'  <compiler angle="radian" autolimits="true"/>\n'
        f'  <option timestep="{timestep:.5f}" gravity="0 0 {-float(gravity_mps2):.4f}" '
        f'cone="elliptic" integrator="implicitfast" iterations="80" tolerance="1e-9"/>\n'
        f'{asset_block}'
        f'  <custom>\n'
        f'    <numeric name="standoff_m" data="{stand:.6f}"/>\n'
        f'  </custom>\n'
        f'  <worldbody>\n'
        f'    <light pos="0.3 0.3 0.6" dir="-0.5 -0.5 -1" diffuse="0.9 0.9 0.9"/>\n'
        f'{extra_block}'
        f'    <body name="scanned_object" pos="0 0 0">\n'
        f'      <freejoint name="obj_free"/>\n'
        f'      <inertial pos="0 0 0" mass="{float(mass_kg):.6f}" '
        f'diaginertia="{i_diag:.8f} {i_diag:.8f} {i_diag:.8f}"/>\n'
        f'{geom_block}\n'
        f'    </body>\n'
        f'{finger_block}\n'
        f'  </worldbody>\n'
        f'  <actuator>\n'
        f'{act_block}\n'
        f'  </actuator>\n'
        f'</mujoco>\n'
    )
    xml_path.write_text(xml_text, encoding="utf-8")
    return xml_path


def run_mujoco_grasp_test(
    scan: ScanCloud | DepthScan,
    plan: ScanGraspPlan,
    collision: CollisionMode = "spheres",
    mu: float | None = None,
    mass_kg: float = 0.25,
    squeeze_force_n: float = 20.0,
    disturbance_force_n: float | None = None,
    disturbance_torque_nm: float | None = None,
    gravity_mps2: float = 0.0,
    export_xml: str | Path | None = None,
    max_collision_spheres: int = 180,
) -> MuJoCoGraspResult:
    """Close 4 spherical fingers in MuJoCo and test 12 orthogonal 6-DOF wrench disturbances."""
    try:
        import mujoco
    except ImportError as exc:
        raise ImportError(
            "The optional 'mujoco' package is not installed. Install it via `pip install mujoco` "
            "(or pass --export-mjcf scene.xml without --mujoco to generate only the scene file)."
        ) from exc

    is_cage = plan.mode == "cage3d"
    mu_sim = 0.0 if is_cage else float(plan.mu_min if mu is None else mu)
    stand = max(0.004, 0.14 * plan.scale_r_m)

    if disturbance_force_n is None:
        if is_cage:
            f_dist = 8.0
        else:
            q1 = plan.q1_lower if plan.q1_lower is not None else 0.05
            # Test at a conservative multiple of the certified wrench-ball radius Q1 * (4 * F_squeeze)
            f_dist = max(0.5, min(0.35 * squeeze_force_n, 2.0 * q1 * squeeze_force_n))
    else:
        f_dist = float(disturbance_force_n)

    if disturbance_torque_nm is None:
        t_dist = f_dist * plan.scale_r_m * 0.45
    else:
        t_dist = float(disturbance_torque_nm)

    tmp_ctx = tempfile.TemporaryDirectory() if export_xml is None else None
    try:
        xml_target = Path(tmp_ctx.name) / "scene.xml" if tmp_ctx is not None else Path(export_xml)
        build_mjcf_scene(
            scan,
            plan,
            xml_target,
            collision=collision,
            mu=mu_sim,
            mass_kg=mass_kg,
            squeeze_force_n=squeeze_force_n,
            gravity_mps2=gravity_mps2,
            max_collision_spheres=max_collision_spheres,
            standoff_m=stand,
        )
        model = mujoco.MjModel.from_xml_path(str(xml_target))
        data = mujoco.MjData(model)

        obj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "scanned_object")
        finger_geoms = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"fgeom_{k}"): k
            for k in range(4)
        }
        dt = float(model.opt.timestep)
        target_ctrl = stand if is_cage else (stand + max(0.004, 0.08 * plan.scale_r_m))

        # Phase 1: smoothly close the 4 fingers while temporarily damping free-body jitter
        n_close = max(120, int(0.35 / dt))
        n_settle = max(120, int(0.25 / dt))
        for step in range(n_close):
            alpha = 0.5 * (1.0 - math.cos(math.pi * (step + 1) / n_close))
            data.ctrl[:] = alpha * target_ctrl
            # Gently disable external drift during initial approach before contact/cage closes
            if ((not is_cage) or abs(gravity_mps2) > 0.0) and step < int(0.65 * n_close):
                data.qpos[:3] = 0.0
                data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
                data.qvel[:6] = 0.0
            mujoco.mj_step(model, data)

        for _ in range(n_settle):
            data.ctrl[:] = target_ctrl
            mujoco.mj_step(model, data)

        pos_eq = data.qpos[:3].copy()
        quat_eq = data.qpos[3:7].copy()
        settled_disp_mm = float(np.linalg.norm(pos_eq)) * 1000.0
        active_set = set()
        for ci in range(int(data.ncon)):
            c = data.contact[ci]
            if int(c.geom1) in finger_geoms:
                active_set.add(finger_geoms[int(c.geom1)])
            elif int(c.geom2) in finger_geoms:
                active_set.add(finger_geoms[int(c.geom2)])
        settled_active = len(active_set)

        # Save full physics state for independent disturbance rollouts
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS | mujoco.mjtState.mjSTATE_CTRL
        state_buf = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
        mujoco.mj_getState(model, data, state_buf, spec)

        if is_cage:
            d_cert_m = float(plan.diagnostics.get("D_cert_m", plan.scale_r_m + plan.r_tip_m))
            # Exact tetrahedral escape-face distance D_cert / sqrt(3) from Theorem 7.3b
            disp_limit_m = float(plan.diagnostics.get("escape_radius_m", d_cert_m / math.sqrt(3.0)))
            rot_limit_deg = 360.0  # caging permits internal rotation while preventing escape
        else:
            disp_limit_m = max(0.008, 0.25 * plan.scale_r_m)
            rot_limit_deg = 25.0

        cases = [
            ("+Fx", np.array([f_dist, 0.0, 0.0, 0.0, 0.0, 0.0])),
            ("-Fx", np.array([-f_dist, 0.0, 0.0, 0.0, 0.0, 0.0])),
            ("+Fy", np.array([0.0, f_dist, 0.0, 0.0, 0.0, 0.0])),
            ("-Fy", np.array([0.0, -f_dist, 0.0, 0.0, 0.0, 0.0])),
            ("+Fz", np.array([0.0, 0.0, f_dist, 0.0, 0.0, 0.0])),
            ("-Fz", np.array([0.0, 0.0, -f_dist, 0.0, 0.0, 0.0])),
            ("+Tx", np.array([0.0, 0.0, 0.0, t_dist, 0.0, 0.0])),
            ("-Tx", np.array([0.0, 0.0, 0.0, -t_dist, 0.0, 0.0])),
            ("+Ty", np.array([0.0, 0.0, 0.0, 0.0, t_dist, 0.0])),
            ("-Ty", np.array([0.0, 0.0, 0.0, 0.0, -t_dist, 0.0])),
            ("+Tz", np.array([0.0, 0.0, 0.0, 0.0, 0.0, t_dist])),
            ("-Tz", np.array([0.0, 0.0, 0.0, 0.0, 0.0, -t_dist])),
        ]

        n_ramp = max(30, int(0.05 / dt))
        n_hold = max(120, int(0.22 / dt))
        c_wrench = np.zeros(6, dtype=np.float64)
        dist_reports: List[Dict[str, Any]] = []
        held_count = 0
        global_max_disp = 0.0
        global_max_rot = 0.0
        global_max_fric = 0.0

        for label, wrench in cases:
            mujoco.mj_setState(model, data, state_buf, spec)
            mujoco.mj_forward(model, data)
            peak_disp = 0.0
            peak_rot = 0.0
            peak_fric = 0.0
            for step in range(n_ramp + n_hold):
                gain = min(1.0, (step + 1) / n_ramp)
                data.xfrc_applied[obj_id, :] = gain * wrench
                data.ctrl[:] = target_ctrl
                mujoco.mj_step(model, data)
                ref_pos = np.zeros(3) if is_cage else pos_eq
                disp = float(np.linalg.norm(data.qpos[:3] - ref_pos))
                rot = _quat_angle_deg(data.qpos[3:7], quat_eq)
                if disp > peak_disp:
                    peak_disp = disp
                if rot > peak_rot:
                    peak_rot = rot
                if step % 10 == 0:
                    for ci in range(int(data.ncon)):
                        mujoco.mj_contactForce(model, data, ci, c_wrench)
                        fn = float(c_wrench[0])
                        if fn > 1e-4:
                            ft = math.hypot(float(c_wrench[1]), float(c_wrench[2]))
                            ratio = ft / fn
                            if ratio > peak_fric:
                                peak_fric = ratio
            data.xfrc_applied[obj_id, :] = 0.0
            held = bool(peak_disp <= disp_limit_m and (is_cage or peak_rot <= rot_limit_deg))
            if held:
                held_count += 1
            global_max_disp = max(global_max_disp, peak_disp)
            global_max_rot = max(global_max_rot, peak_rot)
            global_max_fric = max(global_max_fric, peak_fric)
            dist_reports.append(
                {
                    "label": label,
                    "held": held,
                    "max_disp_mm": round(peak_disp * 1000.0, 4),
                    "max_rot_deg": round(peak_rot, 3),
                    "max_friction_ratio": round(peak_fric, 5),
                }
            )

        notes_parts: List[str] = []
        if collision == "mesh":
            notes_parts.append("MuJoCo collides single mesh geoms using their convex hull; use collision='spheres' for non-convex roughness.")
        elif collision == "hfield":
            notes_parts.append("Static hfield asset is attached for visualization; dynamic free-body contacts use inset spheres.")
        if plan.mode == "depth25d":
            notes_parts.append("2.5D grasp certifies planar wrenches (+-Fx, +-Fy, +-Tz); out-of-plane +-Fz/+-Tx/+-Ty rely on vertical friction.")
        note = " ".join(notes_parts)

        # For 2.5D planar certificates, passing all 6 in-plane wrenches + 4 settled fingers is required;
        # for 3D meso3d, require all 12/12 disturbances + 4 settled fingers; for cage3d, require all 12/12 trapped.
        if plan.mode == "depth25d":
            in_plane = {d["label"]: d["held"] for d in dist_reports}
            passed = (settled_active == 4) and all(in_plane[lbl] for lbl in ("+Fx", "-Fx", "+Fy", "-Fy", "+Tz", "-Tz"))
        elif is_cage:
            passed = held_count == len(cases)
        else:
            passed = (settled_active == 4) and (held_count == len(cases))

        return MuJoCoGraspResult(
            mujoco_version=str(getattr(mujoco, "__version__", "unknown")),
            mode=plan.mode,
            collision=collision,
            mu_sim=mu_sim,
            mass_kg=float(mass_kg),
            squeeze_force_n=float(squeeze_force_n),
            disturbance_force_n=f_dist,
            disturbance_torque_nm=t_dist,
            gravity_mps2=float(gravity_mps2),
            settled_active_fingers=settled_active,
            settled_disp_mm=round(settled_disp_mm, 4),
            wrenches_held=held_count,
            wrenches_tested=len(cases),
            disp_limit_mm=round(disp_limit_m * 1000.0, 3),
            rot_limit_deg=rot_limit_deg,
            max_disp_mm=round(global_max_disp * 1000.0, 4),
            max_rot_deg=round(global_max_rot, 3),
            max_friction_ratio=round(global_max_fric, 5),
            passed=passed,
            xml_path=None if export_xml is None else str(Path(export_xml).resolve()),
            disturbances=dist_reports,
            notes=note,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
