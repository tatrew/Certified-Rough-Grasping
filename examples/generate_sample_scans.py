"""Generate reproducible realistic sample 3D/2.5D scans in ``examples/scans/``.

Creates three compact benchmark fixtures (~100 mm desktop scale) for testing
``python3 -m rough_grasp scan`` end-to-end:

1. ``rough_stone_block.ply`` — binary little-endian ``.ply`` mesh of a ~100 mm
   chamfered rough-hewn stone block with ~0.35 mm deterministic multi-frequency
   surface asperities (ideal for ``--mode meso3d`` + Lean 4 + MuJoCo).
2. ``rough_cobble_cage.obj`` — Wavefront ``.obj`` mesh of a strongly bumpy ~100 mm
   cobblestone (~4.5 mm peak-to-valley macro undulations, zero flat facets) for
   frictionless ``--mode cage3d`` (``mu = 0``) + Lean 4 + MuJoCo.
3. ``realsense_part_depth.png`` — 16-bit millimeter PNG depth map formatted like a
   top-down Intel RealSense D435 capture (camera at 450 mm above table, zero-depth
   dropout pixels, slight sensor ripple) of a ~96 mm chamfered machined block for
   ``--mode depth25d --depth-preset realsense-d435``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rough_grasp.scan_io import write_obj, write_ply_binary_le


def _cube_surface_mesh(n: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """Generate a watertight outward-wound triangulated unit-cube surface ``[-1, 1]^3``."""
    grid = np.linspace(-1.0, 1.0, n)
    verts = []
    faces = []
    # (axis_fixed, sign, axis_u, axis_v) ordered so cross(du, dv) points outward
    specs = [
        (0, +1.0, 1, 2, False),
        (0, -1.0, 1, 2, True),
        (1, +1.0, 0, 2, True),
        (1, -1.0, 0, 2, False),
        (2, +1.0, 0, 1, False),
        (2, -1.0, 0, 1, True),
    ]
    for ax, sgn, au, av, flip in specs:
        base = len(verts)
        for u in grid:
            for v in grid:
                p = [0.0, 0.0, 0.0]
                p[ax] = sgn
                p[au] = float(u)
                p[av] = float(v)
                verts.append(p)
        for i in range(n - 1):
            for j in range(n - 1):
                a = base + i * n + j
                b = base + (i + 1) * n + j
                c = base + (i + 1) * n + (j + 1)
                d = base + i * n + (j + 1)
                if flip:
                    faces.append((a, c, b))
                    faces.append((a, d, c))
                else:
                    faces.append((a, b, c))
                    faces.append((a, c, d))
    pts = np.asarray(verts, dtype=np.float64)
    keys = np.round(pts, decimals=8)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return pts[first], inv[np.asarray(faces, dtype=np.int32)]


def make_rough_stone_block(out_path: Path) -> Path:
    """~100 mm chamfered stone block in millimeters (auto-converted to meters on load)."""
    pts, faces = _cube_surface_mesh(n=16)
    half_mm = 48.0
    # Slight smooth bevel only near corners/edges while keeping six crisp rough faces
    abs_p = np.abs(pts)
    other_max = np.partition(abs_p, -2, axis=1)[:, -2]
    bevel = np.where(other_max > 0.86, 1.0 - 0.14 * ((other_max - 0.86) / 0.14) ** 2, 1.0)
    xyz = pts * bevel[:, None] * half_mm

    # Deterministic multi-frequency meso-roughness (~0.25 mm half-amplitude on a 48 mm half-width)
    # Perturb along all maximal-coordinate face directions symmetrically (no X-axis tie bias on edges/corners)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    rough = (
        0.15 * np.sin(11.0 * x + 7.0 * y - 5.0 * z)
        + 0.09 * np.cos(19.0 * y - 13.0 * z + 3.0 * x)
        + 0.05 * np.sin(29.0 * z + 17.0 * x)
    )
    max_abs = np.max(abs_p, axis=1, keepdims=True)
    face_mask = abs_p >= (max_abs - 1e-9)
    perturb_dir = np.sign(pts) * face_mask
    perturb_dir /= np.maximum(np.linalg.norm(perturb_dir, axis=1, keepdims=True), 1e-12)
    xyz = xyz + rough[:, None] * perturb_dir
    return write_ply_binary_le(out_path, xyz, faces=faces)


def make_rough_cobble(out_path: Path) -> Path:
    """~100 mm bumpy macro-rough cobblestone in millimeters for frictionless ``cage3d``."""
    pts, faces = _cube_surface_mesh(n=16)
    dirs = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    # +-3.8% smooth+craggy radial macro-undulation (~3.8 mm peak-to-valley on R=50 mm)
    r_mm = 50.0 * (
        1.0
        + 0.020 * np.sin(3.0 * x + 2.0 * y) * np.cos(3.0 * z)
        + 0.012 * np.cos(5.0 * y - 4.0 * x + 3.0 * z)
        + 0.008 * np.abs(np.sin(6.0 * z + 4.0 * x))
    )
    xyz = dirs * r_mm[:, None]
    return write_obj(out_path, xyz, faces=faces)


def make_realsense_depth_png(out_path: Path) -> Path:
    """160x120 16-bit RealSense D435-style depth PNG (uint16 millimeters)."""
    H, W = 120, 160
    # Scaled D435 intrinsics for 160x120 match DEPTH_PRESETS["realsense-d435"]
    fx = 382.6 * (W / 640.0)
    fy = 382.6 * (H / 480.0)
    cx = 0.5 * (W - 1)
    cy = 0.5 * (H - 1)
    table_mm = 450.0
    part_h_mm = 42.0
    half_x_mm = 48.0
    half_y_mm = 44.0

    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    z_obj_mm = table_mm - part_h_mm
    x_mm = (xx - cx) * z_obj_mm / fx
    y_mm = (cy - yy) * z_obj_mm / fy
    # Slight 12-degree rotation on the tabletop so the task is non-axis-aligned
    th = math.radians(12.0)
    xr = math.cos(th) * x_mm + math.sin(th) * y_mm
    yr = -math.sin(th) * x_mm + math.cos(th) * y_mm

    # Smooth beveled rough block edge (~0.8 mm wall waviness, realistic top texture)
    edge_wave_x = 0.6 * np.sin(0.16 * yr)
    edge_wave_y = 0.6 * np.cos(0.15 * xr)
    sx = np.abs(xr) - (half_x_mm + edge_wave_x)
    sy = np.abs(yr) - (half_y_mm + edge_wave_y)
    # Soft corner bevel for a realistic forged/cast industrial blank
    sdf_rect = np.maximum(sx, sy)
    sdf_corner = (np.abs(xr) + np.abs(yr)) / math.sqrt(2.0) - (half_x_mm + half_y_mm) * 0.64
    sdf = np.maximum(sdf_rect, sdf_corner)
    profile = 0.5 * (1.0 - np.tanh(sdf / 2.2))

    rng = np.random.default_rng(2026)
    texture_mm = 0.8 * np.sin(0.22 * xr) * np.cos(0.19 * yr) + rng.normal(0.0, 0.35, size=(H, W))
    depth_mm = table_mm - part_h_mm * profile + texture_mm
    depth_u16 = np.clip(np.round(depth_mm), 1, 65535).astype(np.uint16)

    # Sprinkle a few realistic stereo dropout holes (z = 0)
    drop = rng.random((H, W)) < 0.006
    depth_u16[drop] = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(depth_u16).save(out_path)
    return out_path


def main() -> int:
    out_dir = REPO_ROOT / "examples" / "scans"
    p1 = make_rough_stone_block(out_dir / "rough_stone_block.ply")
    p2 = make_rough_cobble(out_dir / "rough_cobble_cage.obj")
    p3 = make_realsense_depth_png(out_dir / "realsense_part_depth.png")
    print("Generated sample scans:")
    for p in (p1, p2, p3):
        print(f"  - {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
