"""Tests for 3D/2.5D scan ingestion, certified 4-finger planning, Lean 4 export, and MuJoCo."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "examples"))

from generate_sample_scans import (
    _cube_surface_mesh,
    make_realsense_depth_png,
    make_rough_cobble,
    make_rough_stone_block,
)
from rough_grasp import (
    build_mjcf_scene,
    export_scan_lean_certificate,
    is_depth_file,
    lean_check_file,
    load_depth_scan,
    load_scan_cloud,
    mujoco_available,
    plan_grasp_on_scan,
    rationalize_unit_normal_3d,
    run_mujoco_grasp_test,
    save_scan_plot,
    write_obj,
    write_ply_ascii,
    write_ply_binary_le,
    write_stl_binary,
)
from rough_grasp.cli import main as cli_main


def _has_lean() -> bool:
    return shutil.which("lake") is not None or (Path.home() / ".elan" / "bin" / "lake").exists()


def test_rationalize_unit_normal_3d_exact() -> None:
    rng = np.random.default_rng(7)
    for _ in range(100):
        v = rng.normal(size=3)
        if np.linalg.norm(v) < 1e-6:
            continue
        q = rationalize_unit_normal_3d(v, max_den=10)
        assert q[0] * q[0] + q[1] * q[1] + q[2] * q[2] == 1
        u = v / np.linalg.norm(v)
        qf = np.array([float(c) for c in q])
        assert float(np.dot(u, qf)) > 0.99


def test_scan_io_roundtrip_formats(tmp_path: Path) -> None:
    pts, faces = _cube_surface_mesh(n=5)
    pts_mm = pts * 50.0  # 100 mm cube -> auto-converts to 0.10 m

    p_ply_a = write_ply_ascii(tmp_path / "cube_ascii.ply", pts_mm, faces=faces)
    p_ply_b = write_ply_binary_le(tmp_path / "cube_bin.ply", pts_mm, faces=faces)
    p_obj = write_obj(tmp_path / "cube.obj", pts_mm, faces=faces)
    p_stl_b = write_stl_binary(tmp_path / "cube_bin.stl", pts_mm, faces=faces)

    # ASCII STL
    ascii_lines = ["solid cube"]
    for a, b, c in faces:
        ascii_lines.append("  facet normal 0 0 1")
        ascii_lines.append("    outer loop")
        for idx in (a, b, c):
            x, y, z = pts_mm[idx]
            ascii_lines.append(f"      vertex {x:.6f} {y:.6f} {z:.6f}")
        ascii_lines.append("    endloop")
        ascii_lines.append("  endfacet")
    ascii_lines.append("endsolid cube\n")
    p_stl_a = tmp_path / "cube_ascii.stl"
    p_stl_a.write_text("\n".join(ascii_lines), encoding="ascii")

    # XYZ point cloud (no faces -> PCA normals)
    p_xyz = tmp_path / "cube.xyz"
    np.savetxt(p_xyz, pts_mm, header="x y z")

    # NPY point cloud in meters
    p_npy = tmp_path / "cube.npy"
    np.save(p_npy, pts * 0.05)

    for path in (p_ply_a, p_ply_b, p_obj, p_stl_b, p_stl_a, p_xyz, p_npy):
        assert not is_depth_file(path)
        cloud = load_scan_cloud(path, unit="auto")
        assert cloud.n_points == len(pts)
        assert np.allclose(cloud.extents, [0.10, 0.10, 0.10], atol=2e-4)
        norms = np.linalg.norm(cloud.normals, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-9)
        # Inward normals point toward origin
        dots = np.sum(cloud.normals * (-cloud.points), axis=1)
        assert float(np.mean(dots > 0.0)) > 0.95


def test_depth_loaders_realsense_and_gelsight(tmp_path: Path) -> None:
    rs_path = make_realsense_depth_png(tmp_path / "rs.png")
    assert is_depth_file(rs_path)
    ds = load_depth_scan(rs_path, preset="realsense-d435")
    assert ds.height_map.shape == (120, 160)
    assert np.all(np.isfinite(ds.height_map))
    assert 0.03 < float(np.max(ds.height_map)) < 0.06

    # Orthographic GelSight height map (uint16 micrometers)
    h_um = np.full((64, 64), 500, dtype=np.uint16)
    h_um[16:48, 16:48] = 2500
    gs_path = tmp_path / "gs.png"
    Image.fromarray(h_um).save(gs_path)
    gs = load_depth_scan(gs_path, preset="gelsight-mini")
    assert abs(float(np.max(gs.height_map)) - 0.002) < 1e-4
    assert gs.sensor == "gelsight-mini"


def test_plan_meso3d_stone_and_negative_rejection(tmp_path: Path) -> None:
    ply = make_rough_stone_block(tmp_path / "stone.ply")
    cloud = load_scan_cloud(ply)
    plan = plan_grasp_on_scan(cloud, mode="meso3d", mu_min=0.8, max_den=8)
    assert plan.valid, plan.message
    assert plan.result is not None and plan.result.valid
    assert plan.q1_lower is not None and plan.q1_lower > 0.0
    assert plan.points_world.shape == (4, 3)
    assert plan.diagnostics["normal_unit_exact"] is True

    # Negative honesty check: huge sensor noise must be rejected cleanly
    bad = plan_grasp_on_scan(cloud, mode="meso3d", mu_min=0.5, r_tip_m=0.015, sensor_noise_m=0.005)
    assert not bad.valid
    assert bad.result is None or not bad.result.valid

    # MJCF XML export always works
    xml = build_mjcf_scene(cloud, plan, tmp_path / "stone.xml")
    assert xml.exists()
    assert (tmp_path / "stone_object.stl").exists()


def test_plan_cage3d_cobble_and_negative_rejection(tmp_path: Path) -> None:
    obj = make_rough_cobble(tmp_path / "cobble.obj")
    cloud = load_scan_cloud(obj)
    plan = plan_grasp_on_scan(cloud, mode="cage3d")
    assert plan.valid, plan.message
    assert plan.mu_min == 0.0
    assert plan.min_tip_clearance_m > 0.0
    assert plan.diagnostics["inscribed_source"] == "mesh_triangles"

    # Negative checks: large sensor noise or strongly elongated object cannot be caged tightly
    bad_noise = plan_grasp_on_scan(cloud, mode="cage3d", r_tip_m=0.015, sensor_noise_m=0.012)
    assert not bad_noise.valid

    pts_elong = cloud.points * np.array([1.0, 0.55, 0.55])
    elong_obj = write_obj(tmp_path / "elong.obj", pts_elong * 1000.0, faces=cloud.faces)
    bad_elong = plan_grasp_on_scan(load_scan_cloud(elong_obj), mode="cage3d", r_tip_m=0.03)
    assert not bad_elong.valid


def test_plan_depth25d_realsense(tmp_path: Path) -> None:
    png = make_realsense_depth_png(tmp_path / "rs.png")
    ds = load_depth_scan(png, preset="realsense-d435")
    plan = plan_grasp_on_scan(ds, mode="depth25d", mu_min=0.85, max_den=10)
    assert plan.valid, plan.message
    assert plan.result is not None and plan.result.valid
    assert plan.q1_lower is not None and plan.q1_lower > 0.0
    assert plan.diagnostics["n_s_alpha_proposals"] > 0
    assert abs(float(plan.diagnostics["s_alpha_score"])) > 0.0
    assert plan.min_tip_clearance_m > 0.0
    img = save_scan_plot(ds, plan, tmp_path / "depth_plot.png")
    assert img.exists() and img.stat().st_size > 1000


def test_scan_io_regressions(tmp_path: Path) -> None:
    """Verify coherent concave normal preservation, ortho height preset='none', trailing-byte STL, and .npy cloud detection."""
    # 1. File-supplied normals on a grooved/concave shape must preserve local groove normals (no per-point flipping)
    pts = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            # Concave groove wall near (+0.5, 0, 0) whose outward normal points toward -x (toward centroid!)
            [0.5, 0.1, 0.0],
        ],
        dtype=np.float64,
    )
    outward_normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0],  # groove wall faces centroid outward -> inward must be (+1, 0, 0)!
        ],
        dtype=np.float64,
    )
    ply = write_ply_ascii(tmp_path / "grooved.ply", pts * 0.05, normals=outward_normals)
    cloud = load_scan_cloud(ply, unit="m")
    # Global flip of outward -> inward preserves the groove normal as (+1, 0, 0)
    assert np.allclose(cloud.normals[-1], [1.0, 0.0, 0.0], atol=1e-9)

    # 2. Orthographic height map with preset="none" and pixel_size_mm must NOT invert height upside down
    h_mm = np.full((48, 48), 10.0, dtype=np.float64)
    h_mm[14:34, 14:34] = 35.0  # raised +25 mm plateau
    npy_h = tmp_path / "ortho_height.npy"
    np.save(npy_h, h_mm)
    assert is_depth_file(npy_h)
    ds = load_depth_scan(npy_h, preset="none", pixel_size_mm=1.0)
    assert not ds.inverted_from_depth
    assert float(ds.height_map[24, 24]) > float(ds.height_map[2, 2]) + 0.020

    # 3. Small (10, 3) .npy point cloud must NOT be misclassified as a 2D depth raster
    small_cloud = tmp_path / "small_cloud.npy"
    np.save(small_cloud, np.ones((10, 3), dtype=np.float64))
    assert not is_depth_file(small_cloud)

    # 4. Binary STL with trailing padding bytes must still load cleanly as binary STL
    c_pts, c_faces = _cube_surface_mesh(n=4)
    stl_pad = write_stl_binary(tmp_path / "padded.stl", c_pts * 50.0, c_faces)
    stl_pad.write_bytes(stl_pad.read_bytes() + b"\x00\x00\x00\x00")
    cloud_stl = load_scan_cloud(stl_pad, unit="auto")
    assert cloud_stl.n_points == len(c_pts)


@pytest.mark.skipif(not _has_lean(), reason="Lean 4 (`lake`) not installed")
def test_scan_lean4_kernel_verification(tmp_path: Path) -> None:
    stone = load_scan_cloud(make_rough_stone_block(tmp_path / "stone.ply"))
    cobble = load_scan_cloud(make_rough_cobble(tmp_path / "cobble.obj"))
    depth = load_depth_scan(make_realsense_depth_png(tmp_path / "rs.png"), preset="realsense-d435")

    for label, scan, mode, kwargs in (
        ("test_stone_meso3d", stone, "meso3d", {"mu_min": 0.8, "max_den": 6}),
        ("test_cobble_cage3d", cobble, "cage3d", {}),
        ("test_part_depth25d", depth, "depth25d", {"mu_min": 0.85, "max_den": 8}),
    ):
        plan = plan_grasp_on_scan(scan, mode=mode, **kwargs)
        assert plan.valid, f"{label}: {plan.message}"
        lean_path = tmp_path / f"{label}.lean"
        export_scan_lean_certificate(plan, name=label, out_path=lean_path)
        proc = lean_check_file(lean_path, timeout=180)
        assert proc.returncode == 0, f"{label} Lean check failed:\n{proc.stdout}\n{proc.stderr}"
        assert "sorryAx" not in proc.stdout
        assert "Lean.ofReduceBool" not in proc.stdout


@pytest.mark.skipif(not mujoco_available(), reason="Optional `mujoco` package not installed")
def test_mujoco_dynamic_verification(tmp_path: Path) -> None:
    stone = load_scan_cloud(make_rough_stone_block(tmp_path / "stone.ply"))
    p_meso = plan_grasp_on_scan(stone, mode="meso3d", mu_min=0.8, max_den=8)
    assert p_meso.valid, p_meso.message
    res_meso = run_mujoco_grasp_test(stone, p_meso, export_xml=tmp_path / "stone.xml")
    assert res_meso.passed, f"MuJoCo meso3d failed: {res_meso}"
    assert res_meso.settled_active_fingers == 4
    assert res_meso.wrenches_held == 12
    assert res_meso.max_friction_ratio <= p_meso.mu_min + 0.03

    cobble = load_scan_cloud(make_rough_cobble(tmp_path / "cobble.obj"))
    p_cage = plan_grasp_on_scan(cobble, mode="cage3d")
    assert p_cage.valid, p_cage.message
    res_cage = run_mujoco_grasp_test(cobble, p_cage, export_xml=tmp_path / "cobble.xml")
    assert res_cage.passed, f"MuJoCo cage3d failed: {res_cage}"
    assert res_cage.wrenches_held == 12
    assert res_cage.max_friction_ratio <= 1e-4  # exact condim=1 frictionless
    # Displacement limit must match the certified tetrahedral escape radius D_cert / sqrt(3)
    expected_esc_mm = float(p_cage.diagnostics["escape_radius_m"]) * 1000.0
    assert abs(res_cage.disp_limit_mm - expected_esc_mm) < 0.02

    # CLI end-to-end JSON + plot + verify round-trip smoke test
    ply = make_rough_stone_block(tmp_path / "cli_stone.ply")
    report_json = tmp_path / "report.json"
    rc = cli_main(
        [
            "scan",
            str(ply),
            "--mode",
            "meso3d",
            "--mujoco",
            "--json-out",
            str(report_json),
            "--plot",
            str(tmp_path / "report.png"),
        ]
    )
    assert rc == 0
    assert report_json.exists()
    assert (tmp_path / "report.png").exists()
    # `rough_grasp verify` must directly verify a ScanGraspPlan JSON report!
    assert cli_main(["verify", str(report_json)]) == 0

