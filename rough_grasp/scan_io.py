"""Zero-heavy-dependency 3D/2.5D scan loaders, normal estimation, and mesh export.

Supports common real-sensor and CAD/photogrammetry inputs using only the Python
standard library, NumPy, and Pillow:

* **``.ply``** — ASCII, ``binary_little_endian``, and ``binary_big_endian``
  (Intel RealSense SDK, Open3D, MeshLab, photogrammetry exports).
* **``.obj``** — Wavefront meshes (vertices ``v``, optional normals ``vn``,
  arbitrary polygonal faces ``f`` fan-triangulated to triangles).
* **``.stl``** — binary and ASCII triangle meshes (with vertex deduplication).
* **``.xyz`` / ``.pts`` / ``.csv`` / ``.txt``** — whitespace/comma-separated
  ``N x 3`` (or ``N x 6`` with normals) point clouds.
* **``.png`` / ``.tif`` / ``.tiff`` / ``.npy``** — 16-bit RealSense pinhole depth
  images (with ``realsense-d435`` preset) or orthographic GelSight / profilometer
  height maps (with ``gelsight-mini`` preset). Raw ``N x 3`` / ``N x 6`` ``.npy``
  point clouds are also auto-detected.

All output clouds carry **unit inward-pointing normals** (pointing from the
surface *into* the interior of the object), matching the sign convention of
``grasp_lean/GraspCert/`` and ``rough_grasp``.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Sequence, Tuple

import numpy as np

UnitMode = Literal["auto", "m", "mm"]
DepthPreset = Literal["none", "realsense-d435", "gelsight-mini"]


DEPTH_PRESETS: Dict[str, Dict[str, Any]] = {
    "realsense-d435": {
        "projection": "pinhole",
        # Nominal 640x480 D435 depth intrinsics (rescaled proportionally if shape differs)
        "ref_width": 640,
        "ref_height": 480,
        "fx": 382.6,
        "fy": 382.6,
        "depth_scale": 0.001,  # 16-bit depth unit = 1 mm -> meters
        "invert_depth": True,  # smaller depth z is closer to top-down camera (higher object)
    },
    "gelsight-mini": {
        "projection": "orthographic",
        "pixel_size_m": 0.000063,  # ~63 um/px on GelSight Mini 320x240 FOV (~20x15 mm)
        "height_scale_m": 1e-6,  # 1 um per uint16 count (override via --depth-scale)
        "invert_depth": False,  # larger value = taller elastomer indentation/surface height
    },
}

_PLY_TYPE_FMT: Dict[str, Tuple[str, int]] = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}

_IMAGE_EXTS = {".png", ".tif", ".tiff", ".bmp"}
_TEXT_CLOUD_EXTS = {".xyz", ".pts", ".csv", ".txt", ".asc"}


@dataclass(frozen=True)
class ScanCloud:
    """Loaded 3D surface sample in **meters** with unit inward-pointing normals."""

    points: np.ndarray  # (N, 3) float64, meters
    normals: np.ndarray  # (N, 3) float64, unit inward normals
    faces: np.ndarray | None  # (M, 3) int32 or None
    source: str
    unit_scale_to_m: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def bbox_min(self) -> np.ndarray:
        return np.min(self.points, axis=0)

    @property
    def bbox_max(self) -> np.ndarray:
        return np.max(self.points, axis=0)

    @property
    def extents(self) -> np.ndarray:
        return self.bbox_max - self.bbox_min

    @property
    def centroid(self) -> np.ndarray:
        return np.mean(self.points, axis=0)


@dataclass(frozen=True)
class DepthScan:
    """Loaded 2.5D height/depth raster in **meters** paired with its lifted 3D cloud."""

    height_map: np.ndarray  # (H, W) float64, height in meters (larger = higher protrusion)
    xs: np.ndarray  # (W,) float64, metric x coordinate grid (meters)
    ys: np.ndarray  # (H,) float64, metric y coordinate grid (meters)
    valid_mask: np.ndarray  # (H, W) bool
    sensor: str
    cloud: ScanCloud
    z_offset_m: float = 0.0
    inverted_from_depth: bool = False


def is_depth_file(path: str | Path) -> bool:
    """Return True if ``path`` clearly denotes a 2D depth/height raster."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in _IMAGE_EXTS:
        return True
    if ext == ".npy":
        arr = np.load(p, mmap_mode="r")
        return arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2 and arr.shape[1] not in (3, 6)
    return False


def _unit_scale(points: np.ndarray, unit: UnitMode) -> Tuple[float, str]:
    if unit == "m":
        return 1.0, "m"
    if unit == "mm":
        return 0.001, "mm"
    if len(points) == 0:
        return 1.0, "m"
    span = float(np.max(np.ptp(points, axis=0)))
    # Heuristic for `auto`: desktop graspable parts > 2.0 units across are almost always in mm
    if span > 2.0:
        return 0.001, "mm (auto)"
    return 1.0, "m (auto)"


def _safe_normalize(vecs: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    good = norms[:, 0] > 1e-15
    out = np.zeros_like(vecs, dtype=np.float64)
    out[good] = vecs[good] / norms[good]
    if not np.all(good):
        if fallback is not None:
            fb = fallback[~good]
            fn = np.linalg.norm(fb, axis=1, keepdims=True)
            out[~good] = np.where(fn > 1e-15, fb / np.maximum(fn, 1e-15), np.array([0.0, 0.0, 1.0]))
        else:
            out[~good] = np.array([0.0, 0.0, 1.0])
    return out


def orient_normals_inward(
    points: np.ndarray,
    normals: np.ndarray,
    center: np.ndarray | None = None,
    coherent: bool = False,
) -> np.ndarray:
    """Orient normals inward toward the object interior.

    When ``coherent=True`` (for file-supplied normals), preserves local concavity/groove
    orientation by applying a single global sign flip if the majority of normals point
    outward. When ``coherent=False`` (for unoriented PCA normals), aligns each normal
    individually toward ``center``.
    """
    pts = np.asarray(points, dtype=np.float64)
    ctr = np.mean(pts, axis=0) if center is None else np.asarray(center, dtype=np.float64)
    to_in = ctr[None, :] - pts
    nms = _safe_normalize(np.asarray(normals, dtype=np.float64), fallback=to_in)
    dots = np.sum(nms * to_in, axis=1)
    if coherent:
        if float(np.mean(dots < 0.0)) > 0.5:
            nms = -nms
        return nms
    flipped = np.where(dots[:, None] < 0.0, -nms, nms)
    return _safe_normalize(flipped, fallback=to_in)


def estimate_mesh_inward_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted vertex inward normals from a triangulated surface."""
    pts = np.asarray(points, dtype=np.float64)
    tri = np.asarray(faces, dtype=np.int32)
    v0 = pts[tri[:, 0]]
    v1 = pts[tri[:, 1]]
    v2 = pts[tri[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # magnitude = 2 * area

    vn = np.zeros_like(pts, dtype=np.float64)
    np.add.at(vn, tri[:, 0], fn)
    np.add.at(vn, tri[:, 1], fn)
    np.add.at(vn, tri[:, 2], fn)

    ctr = np.mean(pts, axis=0)
    to_in = ctr[None, :] - pts
    vn = _safe_normalize(vn, fallback=to_in)

    # Check global orientation via signed volume relative to centroid; if negative, faces are
    # inward-wound already; if positive, faces are outward-wound (standard right-hand rule).
    rel0 = v0 - ctr
    rel1 = v1 - ctr
    rel2 = v2 - ctr
    signed_vol6 = float(np.sum(np.einsum("ij,ij->i", rel0, np.cross(rel1, rel2))))
    if abs(signed_vol6) > 1e-18:
        if signed_vol6 > 0.0:
            vn = -vn
        # Verify global agreement with centroid direction (guards against inconsistent triangle soup)
        agree = float(np.mean(np.sum(vn * to_in, axis=1) >= 0.0))
        if agree < 0.55:
            vn = orient_normals_inward(pts, vn, center=ctr)
        return vn
    return orient_normals_inward(pts, vn, center=ctr)


def estimate_point_normals_pca(
    points: np.ndarray,
    k: int = 16,
    center: np.ndarray | None = None,
    chunk_size: int = 512,
) -> np.ndarray:
    """Estimate unit inward normals for an unorganized 3D point cloud via chunked k-NN PCA."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 4:
        raise ValueError(f"Need at least 4 points to estimate 3D normals, got {n}")
    k_eff = max(3, min(int(k), n - 1))
    ctr = np.mean(pts, axis=0) if center is None else np.asarray(center, dtype=np.float64)
    normals = np.empty_like(pts, dtype=np.float64)

    # For very large unorganized clouds, select neighbors from a bounded uniform reference pool
    if n > 8000:
        stride = max(1, n // 6000)
        ref = pts[::stride]
        k_eff = max(3, min(k_eff, len(ref) - 1))
    else:
        ref = pts

    ref_sq = np.sum(ref * ref, axis=1)[None, :]
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        blk = pts[start:end]
        blk_sq = np.sum(blk * blk, axis=1)[:, None]
        d2 = blk_sq + ref_sq - 2.0 * (blk @ ref.T)
        idx = np.argpartition(d2, kth=k_eff, axis=1)[:, : k_eff + 1]
        nbrs = ref[idx]  # (B, k_eff+1, 3)
        mu = np.mean(nbrs, axis=1, keepdims=True)
        diff = nbrs - mu
        cov = np.einsum("bki,bkj->bij", diff, diff)
        _, evecs = np.linalg.eigh(cov)
        normals[start:end] = evecs[:, :, 0]  # eigenvector of smallest eigenvalue

    return orient_normals_inward(pts, normals, center=ctr)


def _fan_triangulate(indices: Sequence[int]) -> List[Tuple[int, int, int]]:
    m = len(indices)
    if m < 3:
        return []
    a = int(indices[0])
    return [(a, int(indices[i]), int(indices[i + 1])) for i in range(1, m - 1)]


def _read_ply(path: Path) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    raw = path.read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        marker = b"end_header\r\n"
        idx = raw.find(marker)
    if idx < 0:
        raise ValueError(f"Invalid PLY file (missing end_header): {path}")

    header_lines = raw[:idx].decode("ascii", errors="replace").splitlines()
    body = raw[idx + len(marker) :]

    fmt: str | None = None
    elements: List[Dict[str, Any]] = []
    cur: Dict[str, Any] | None = None
    for line in header_lines:
        s = line.strip()
        if not s or s == "ply" or s.startswith("comment") or s.startswith("obj_info"):
            continue
        toks = s.split()
        if toks[0] == "format":
            fmt = toks[1]
        elif toks[0] == "element":
            cur = {"name": toks[1], "count": int(toks[2]), "props": []}
            elements.append(cur)
        elif toks[0] == "property":
            if cur is None:
                raise ValueError(f"PLY property outside element: {line}")
            if toks[1] == "list":
                cur["props"].append(("list", toks[2], toks[3], toks[4]))
            else:
                cur["props"].append(("scalar", toks[1], toks[2]))

    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise ValueError(f"Unsupported PLY format '{fmt}' in {path}")

    verts: np.ndarray | None = None
    vnorms: np.ndarray | None = None
    faces: List[Tuple[int, int, int]] = []

    if fmt == "ascii":
        lines = body.decode("ascii", errors="replace").splitlines()
        cursor = 0
        for el in elements:
            count = el["count"]
            name = el["name"]
            props = el["props"]
            if name == "vertex":
                names = [p[2] for p in props if p[0] == "scalar"]
                col_map = {nm: i for i, nm in enumerate(names)}
                for req in ("x", "y", "z"):
                    if req not in col_map:
                        raise ValueError(f"PLY vertex missing property '{req}': {path}")
                has_n = all(c in col_map for c in ("nx", "ny", "nz"))
                verts = np.empty((count, 3), dtype=np.float64)
                vnorms = np.empty((count, 3), dtype=np.float64) if has_n else None
                ix, iy, iz = col_map["x"], col_map["y"], col_map["z"]
                for i in range(count):
                    while cursor < len(lines) and not lines[cursor].strip():
                        cursor += 1
                    parts = lines[cursor].split()
                    cursor += 1
                    verts[i, 0] = float(parts[ix])
                    verts[i, 1] = float(parts[iy])
                    verts[i, 2] = float(parts[iz])
                    if vnorms is not None:
                        vnorms[i, 0] = float(parts[col_map["nx"]])
                        vnorms[i, 1] = float(parts[col_map["ny"]])
                        vnorms[i, 2] = float(parts[col_map["nz"]])
            elif name == "face":
                for _ in range(count):
                    while cursor < len(lines) and not lines[cursor].strip():
                        cursor += 1
                    parts = lines[cursor].split()
                    cursor += 1
                    pos = 0
                    for prop in props:
                        if prop[0] == "list":
                            cnt = int(parts[pos])
                            pos += 1
                            vals = [int(parts[pos + k]) for k in range(cnt)]
                            pos += cnt
                            if prop[3] in ("vertex_indices", "vertex_index"):
                                faces.extend(_fan_triangulate(vals))
                        else:
                            pos += 1
            else:
                skipped = 0
                while skipped < count and cursor < len(lines):
                    if lines[cursor].strip():
                        skipped += 1
                    cursor += 1
    else:
        endian = "<" if fmt == "binary_little_endian" else ">"
        offset = 0
        for el in elements:
            count = el["count"]
            name = el["name"]
            props = el["props"]
            all_scalar = all(p[0] == "scalar" for p in props)
            if name == "vertex" and all_scalar:
                dt_fields = []
                for _, ptype, pname in props:
                    if ptype not in _PLY_TYPE_FMT:
                        raise ValueError(f"Unsupported PLY type '{ptype}'")
                    code, _ = _PLY_TYPE_FMT[ptype]
                    dt_fields.append((pname, endian + code))
                dtype = np.dtype(dt_fields)
                arr = np.frombuffer(body, dtype=dtype, count=count, offset=offset)
                offset += count * dtype.itemsize
                verts = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
                if all(c in dtype.names for c in ("nx", "ny", "nz")):
                    vnorms = np.column_stack([arr["nx"], arr["ny"], arr["nz"]]).astype(np.float64)
            elif all_scalar:
                stride = sum(_PLY_TYPE_FMT[p[1]][1] for p in props)
                offset += count * stride
            else:
                for _ in range(count):
                    for prop in props:
                        if prop[0] == "scalar":
                            offset += _PLY_TYPE_FMT[prop[1]][1]
                        else:
                            c_code, c_sz = _PLY_TYPE_FMT[prop[1]]
                            v_code, v_sz = _PLY_TYPE_FMT[prop[2]]
                            cnt = int(struct.unpack_from(endian + c_code, body, offset)[0])
                            offset += c_sz
                            if name == "face" and prop[3] in ("vertex_indices", "vertex_index"):
                                vals = struct.unpack_from(f"{endian}{cnt}{v_code}", body, offset)
                                faces.extend(_fan_triangulate(vals))
                            offset += cnt * v_sz

    if verts is None or len(verts) == 0:
        raise ValueError(f"No vertices found in PLY file: {path}")
    faces_arr = np.asarray(faces, dtype=np.int32) if faces else None
    return verts, vnorms, faces_arr


def _read_obj(path: Path) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    verts: List[Tuple[float, float, float]] = []
    vns: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    vn_accum: Dict[int, List[np.ndarray]] = {}

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            tag = toks[0]
            if tag == "v" and len(toks) >= 4:
                verts.append((float(toks[1]), float(toks[2]), float(toks[3])))
            elif tag == "vn" and len(toks) >= 4:
                vns.append((float(toks[1]), float(toks[2]), float(toks[3])))
            elif tag == "f" and len(toks) >= 4:
                nv = len(verts)
                nvn = len(vns)
                f_idx: List[int] = []
                for tok in toks[1:]:
                    parts = tok.split("/")
                    vi = int(parts[0])
                    vi = vi - 1 if vi > 0 else nv + vi
                    if not (0 <= vi < nv):
                        raise ValueError(f"OBJ face vertex index out of range ({parts[0]} for {nv} vertices): {path}")
                    f_idx.append(vi)
                    if len(parts) >= 3 and parts[2]:
                        vni = int(parts[2])
                        vni = vni - 1 if vni > 0 else nvn + vni
                        if 0 <= vni < nvn:
                            vn_accum.setdefault(vi, []).append(np.asarray(vns[vni], dtype=np.float64))
                faces.extend(_fan_triangulate(f_idx))

    if not verts:
        raise ValueError(f"No vertices found in OBJ file: {path}")
    verts_arr = np.asarray(verts, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int32) if faces else None
    vnorms_arr: np.ndarray | None = None
    if vn_accum:
        vnorms_arr = np.zeros((len(verts), 3), dtype=np.float64)
        for i, n_list in vn_accum.items():
            vnorms_arr[i] = np.sum(n_list, axis=0)
        # Fill any vertices missing explicit //vni from mesh normals (aligned to vn orientation)
        missing = np.linalg.norm(vnorms_arr, axis=1) <= 1e-12
        if np.any(missing) and faces_arr is not None and len(faces_arr) > 0:
            mesh_n = estimate_mesh_inward_normals(verts_arr, faces_arr)
            present = ~missing
            if np.any(present):
                present_n = _safe_normalize(vnorms_arr[present])
                if float(np.mean(np.sum(present_n * mesh_n[present], axis=1))) < 0.0:
                    mesh_n = -mesh_n
            vnorms_arr[missing] = mesh_n[missing]
    elif len(vns) == len(verts) and faces_arr is None:
        vnorms_arr = np.asarray(vns, dtype=np.float64)
    return verts_arr, vnorms_arr, faces_arr


def _read_stl(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    is_binary = False
    if len(raw) >= 84:
        n_tri = int(struct.unpack_from("<I", raw, 80)[0])
        if n_tri > 0 and len(raw) >= 84 + 50 * n_tri:
            head = raw[:512].lstrip()
            looks_ascii = head.startswith(b"solid") and (b"facet normal" in raw[:1024])
            if not looks_ascii:
                is_binary = True

    if is_binary:
        n_tri = int(struct.unpack_from("<I", raw, 80)[0])
        dt = np.dtype(
            [
                ("normal", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attr", "<u2"),
            ]
        )
        rec = np.frombuffer(raw, dtype=dt, count=n_tri, offset=84)
        tris = np.stack([rec["v0"], rec["v1"], rec["v2"]], axis=1).astype(np.float64).reshape(-1, 3)
    else:
        coords: List[Tuple[float, float, float]] = []
        for line in raw.decode("ascii", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("vertex "):
                parts = s.split()
                if len(parts) >= 4:
                    coords.append((float(parts[1]), float(parts[2]), float(parts[3])))
        if len(coords) < 3 or len(coords) % 3 != 0:
            raise ValueError(f"Invalid ASCII STL file: {path}")
        tris = np.asarray(coords, dtype=np.float64)

    # Deduplicate shared triangle vertices cleanly using quantized float keys
    keys = np.round(tris, decimals=9)
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    verts = tris[first_idx]
    faces = inv.reshape(-1, 3).astype(np.int32)
    return verts, faces


def _read_text_cloud(path: Path) -> Tuple[np.ndarray, np.ndarray | None]:
    rows: List[List[float]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("//"):
                continue
            parts = s.replace(",", " ").replace(";", " ").split()
            try:
                vals = [float(x) for x in parts]
            except ValueError:
                continue  # skip optional header line
            if len(vals) >= 3:
                rows.append(vals)
    if not rows:
        raise ValueError(f"No numeric XYZ rows found in {path}")
    ncols = min(len(r) for r in rows)
    arr = np.asarray([r[:ncols] for r in rows], dtype=np.float64)
    verts = arr[:, :3]
    vnorms = arr[:, 3:6] if ncols >= 6 else None
    return verts, vnorms


def load_scan_cloud(
    path: str | Path,
    unit: UnitMode = "auto",
    normal_k: int = 16,
    max_points: int | None = None,
) -> ScanCloud:
    """Load a 3D mesh or point cloud (``.ply``, ``.obj``, ``.stl``, ``.xyz``, ``.npy``).

    Returns coordinates scaled into **meters** and unit **inward-pointing** normals.
    Non-finite rows are dropped automatically.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Scan file not found: {p}")
    ext = p.suffix.lower()
    faces: np.ndarray | None = None
    vnorms: np.ndarray | None = None

    if ext == ".ply":
        verts, vnorms, faces = _read_ply(p)
    elif ext == ".obj":
        verts, vnorms, faces = _read_obj(p)
    elif ext == ".stl":
        verts, faces = _read_stl(p)
    elif ext in _TEXT_CLOUD_EXTS:
        verts, vnorms = _read_text_cloud(p)
    elif ext == ".npy":
        arr = np.asarray(np.load(p), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise ValueError(f"Expected (N, 3+) array for 3D .npy cloud, got shape {arr.shape}")
        verts = arr[:, :3]
        vnorms = arr[:, 3:6] if arr.shape[1] >= 6 else None
    else:
        raise ValueError(f"Unsupported 3D scan extension '{ext}' (file: {p})")

    finite = np.all(np.isfinite(verts), axis=1)
    if not np.all(finite):
        if faces is not None:
            remap = np.full(len(verts), -1, dtype=np.int32)
            remap[finite] = np.arange(int(np.sum(finite)), dtype=np.int32)
            f_new = remap[faces]
            faces = f_new[np.all(f_new >= 0, axis=1)]
            if len(faces) == 0:
                faces = None
        verts = verts[finite]
        if vnorms is not None:
            vnorms = vnorms[finite]

    scale, unit_label = _unit_scale(verts, unit)
    verts = verts * scale

    if vnorms is not None and np.all(np.isfinite(vnorms)):
        normals = orient_normals_inward(verts, vnorms, coherent=True)
        normal_source = "file"
    elif faces is not None and len(faces) > 0:
        normals = estimate_mesh_inward_normals(verts, faces)
        normal_source = "mesh"
    else:
        normals = estimate_point_normals_pca(verts, k=normal_k)
        normal_source = f"pca_k{normal_k}"

    if max_points is not None and len(verts) > max_points and faces is None:
        idx = np.linspace(0, len(verts) - 1, int(max_points), dtype=int)
        verts = verts[idx]
        normals = normals[idx]

    return ScanCloud(
        points=verts,
        normals=normals,
        faces=faces,
        source=str(p),
        unit_scale_to_m=scale,
        metadata={
            "format": ext.lstrip("."),
            "detected_unit": unit_label,
            "normal_source": normal_source,
            "n_faces": 0 if faces is None else int(len(faces)),
        },
    )


def _fill_depth_holes(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid pixels with nearest valid median/iterative neighbor average (pure NumPy)."""
    out = arr.copy()
    if np.all(valid):
        return out
    if not np.any(valid):
        raise ValueError("Depth scan has zero valid pixels after filtering")
    bg = float(np.median(arr[valid]))
    out[~valid] = bg
    known = valid.copy()
    for _ in range(12):
        missing = ~known
        if not np.any(missing):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros_like(out)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted_v = np.roll(known, shift=(dy, dx), axis=(0, 1))
            shifted_a = np.roll(out, shift=(dy, dx), axis=(0, 1))
            if dy == 1:
                shifted_v[0, :] = False
            elif dy == -1:
                shifted_v[-1, :] = False
            if dx == 1:
                shifted_v[:, 0] = False
            elif dx == -1:
                shifted_v[:, -1] = False
            acc += np.where(shifted_v, shifted_a, 0.0)
            cnt += shifted_v.astype(np.float64)
        fill_now = missing & (cnt > 0)
        if not np.any(fill_now):
            break
        out[fill_now] = acc[fill_now] / cnt[fill_now]
        known[fill_now] = True
    return out


def load_depth_scan(
    path: str | Path,
    preset: DepthPreset = "realsense-d435",
    fx: float | None = None,
    fy: float | None = None,
    cx: float | None = None,
    cy: float | None = None,
    depth_scale: float | None = None,
    pixel_size_mm: float | None = None,
    z_min: float | None = None,
    z_max: float | None = None,
    invert_depth: bool | None = None,
) -> DepthScan:
    """Load a 2.5D depth image (RealSense 16-bit PNG/TIFF) or GelSight height map.

    Returns a metric ``DepthScan`` where ``height_map`` increases upward toward
    the sensor (protruding object features are positive relative to the median
    background plane).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Depth file not found: {p}")
    ext = p.suffix.lower()
    if ext == ".npy":
        raw = np.asarray(np.load(p), dtype=np.float64)
    elif ext in _IMAGE_EXTS:
        from PIL import Image

        img = Image.open(p)
        raw = np.asarray(img, dtype=np.float64)
        if raw.ndim == 3:
            raw = raw[:, :, 0]
    else:
        raise ValueError(f"Unsupported depth image extension '{ext}' (file: {p})")
    if raw.ndim != 2:
        raise ValueError(f"Expected 2D depth/height raster, got shape {raw.shape}")

    H, W = raw.shape
    if preset == "none":
        use_ortho = (pixel_size_mm is not None) and (fx is None)
        cfg = DEPTH_PRESETS["gelsight-mini"] if use_ortho else DEPTH_PRESETS["realsense-d435"]
        default_inv = False if use_ortho else True
        inv_flag = bool(default_inv if invert_depth is None else invert_depth)
    else:
        cfg = DEPTH_PRESETS[preset]
        use_ortho = (pixel_size_mm is not None) or (cfg["projection"] == "orthographic" and fx is None)
        inv_flag = bool(cfg["invert_depth"] if invert_depth is None else invert_depth)

    if depth_scale is None:
        if preset == "none" and use_ortho:
            scale_m = 0.001
        else:
            scale_m = float(cfg.get("height_scale_m", cfg.get("depth_scale", 0.001)))
        if ext == ".npy" and float(np.nanmax(np.abs(raw))) < 5.0:
            scale_m = 1.0  # already in meters
    else:
        scale_m = float(depth_scale)

    z_m = raw * scale_m
    valid = np.isfinite(z_m)
    if inv_flag:
        valid &= raw > 0.0
    if z_min is not None:
        valid &= z_m >= float(z_min)
    if z_max is not None:
        valid &= z_m <= float(z_max)

    z_filled = _fill_depth_holes(z_m, valid)
    if inv_flag:
        z_ref = float(np.percentile(z_filled[valid], 95.0))
        height_map = z_ref - z_filled
    else:
        z_ref = float(np.percentile(z_filled[valid], 5.0))
        height_map = z_filled - z_ref

    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    if use_ortho:
        px_m = (float(pixel_size_mm) * 0.001) if pixel_size_mm is not None else float(cfg.get("pixel_size_m", 0.001))
        xs = (np.arange(W, dtype=np.float64) - 0.5 * (W - 1)) * px_m
        ys = (0.5 * (H - 1) - np.arange(H, dtype=np.float64)) * px_m
        x_grid, y_grid = np.meshgrid(xs, ys, indexing="xy")
        z_world = height_map
        sensor_label = "orthographic" if preset == "none" else preset
    else:
        sx = W / float(cfg.get("ref_width", W))
        sy = H / float(cfg.get("ref_height", H))
        fx_v = float(cfg["fx"]) * sx if fx is None else float(fx)
        fy_v = float(cfg["fy"]) * sy if fy is None else float(fy)
        cx_v = 0.5 * (W - 1) if cx is None else float(cx)
        cy_v = 0.5 * (H - 1) if cy is None else float(cy)
        z_obj = float(np.median(z_filled[valid]))
        xs = (np.arange(W, dtype=np.float64) - cx_v) * z_obj / fx_v
        ys = (cy_v - np.arange(H, dtype=np.float64)) * z_obj / fy_v
        x_grid = (xx - cx_v) * z_filled / fx_v
        y_grid = (cy_v - yy) * z_filled / fy_v
        z_world = height_map
        sensor_label = "pinhole" if preset == "none" else preset

    dx = float(abs(xs[1] - xs[0])) if W > 1 else 1e-3
    dy = float(abs(ys[1] - ys[0])) if H > 1 else 1e-3
    # Remember ys decreases as row index increases -> dh/dy has negated sign vs axis 0
    dh_drow, dh_dx = np.gradient(height_map, dy, dx)
    dh_dy = -dh_drow
    # Outward (toward camera) normal is (-dh/dx, -dh/dy, 1); inward normal is opposite
    in_n = np.stack([dh_dx, dh_dy, -np.ones_like(height_map)], axis=-1)
    pts = np.stack([x_grid[valid], y_grid[valid], z_world[valid]], axis=-1)
    nms = _safe_normalize(in_n[valid])

    cloud = ScanCloud(
        points=pts,
        normals=nms,
        faces=None,
        source=str(p),
        unit_scale_to_m=scale_m,
        metadata={
            "format": f"depth_{ext.lstrip('.')}",
            "sensor": sensor_label,
            "shape": [H, W],
            "pixel_pitch_m": [dx, dy],
            "valid_fraction": float(np.mean(valid)),
        },
    )
    return DepthScan(
        height_map=height_map,
        xs=xs,
        ys=ys,
        valid_mask=valid,
        sensor=sensor_label,
        cloud=cloud,
        z_offset_m=z_ref,
        inverted_from_depth=inv_flag,
    )


def write_ply_ascii(
    path: str | Path,
    points: np.ndarray,
    faces: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> Path:
    """Write a standard ASCII ``.ply`` point cloud or triangle mesh."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float64)
    has_n = normals is not None
    nms = np.asarray(normals, dtype=np.float64) if has_n else None
    nf = 0 if faces is None else int(len(faces))
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(pts)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_n:
        lines.extend(["property float nx", "property float ny", "property float nz"])
    if faces is not None:
        lines.append(f"element face {nf}")
        lines.append("property list uchar int vertex_indices")
    lines.append("end_header")
    for i in range(len(pts)):
        x, y, z = pts[i]
        if nms is not None:
            nx, ny, nz = nms[i]
            lines.append(f"{x:.7g} {y:.7g} {z:.7g} {nx:.6g} {ny:.6g} {nz:.6g}")
        else:
            lines.append(f"{x:.7g} {y:.7g} {z:.7g}")
    if faces is not None:
        for a, b, c in np.asarray(faces, dtype=np.int32):
            lines.append(f"3 {a} {b} {c}")
    p.write_text("\n".join(lines) + "\n", encoding="ascii")
    return p


def write_ply_binary_le(
    path: str | Path,
    points: np.ndarray,
    faces: np.ndarray | None = None,
    normals: np.ndarray | None = None,
) -> Path:
    """Write a ``binary_little_endian`` ``.ply`` file (mirrors Intel RealSense exports)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32)
    has_n = normals is not None
    nms = np.asarray(normals, dtype=np.float32) if has_n else None
    nf = 0 if faces is None else int(len(faces))
    hdr = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(pts)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_n:
        hdr.extend(["property float nx", "property float ny", "property float nz"])
    if faces is not None:
        hdr.append(f"element face {nf}")
        hdr.append("property list uchar int vertex_indices")
    hdr.append("end_header\n")
    chunks = ["\n".join(hdr).encode("ascii")]
    if nms is not None:
        chunks.append(np.hstack([pts, nms]).astype("<f4").tobytes())
    else:
        chunks.append(pts.astype("<f4").tobytes())
    if faces is not None:
        f_arr = np.asarray(faces, dtype="<i4")
        f_dt = np.dtype([("cnt", "<u1"), ("idx", "<i4", (3,))])
        buf = np.empty(len(f_arr), dtype=f_dt)
        buf["cnt"] = 3
        buf["idx"] = f_arr
        chunks.append(buf.tobytes())
    p.write_bytes(b"".join(chunks))
    return p


def write_obj(path: str | Path, points: np.ndarray, faces: np.ndarray | None = None) -> Path:
    """Write a Wavefront ``.obj`` mesh (1-indexed vertex indices)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float64)
    lines = ["# Generated by rough_grasp.scan_io"]
    for x, y, z in pts:
        lines.append(f"v {x:.7g} {y:.7g} {z:.7g}")
    if faces is not None:
        for a, b, c in np.asarray(faces, dtype=np.int32):
            lines.append(f"f {a + 1} {b + 1} {c + 1}")
    p.write_text("\n".join(lines) + "\n", encoding="ascii")
    return p


def write_stl_binary(path: str | Path, points: np.ndarray, faces: np.ndarray) -> Path:
    """Write a binary little-endian ``.stl`` mesh (used for MuJoCo visual/mesh assets)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float64)
    tri = np.asarray(faces, dtype=np.int32)
    v0 = pts[tri[:, 0]]
    v1 = pts[tri[:, 1]]
    v2 = pts[tri[:, 2]]
    fn = _safe_normalize(np.cross(v1 - v0, v2 - v0))
    dt = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    rec = np.empty(len(tri), dtype=dt)
    rec["normal"] = fn.astype("<f4")
    rec["v0"] = v0.astype("<f4")
    rec["v1"] = v1.astype("<f4")
    rec["v2"] = v2.astype("<f4")
    rec["attr"] = 0
    header = b"rough_grasp binary STL".ljust(80, b"\x00")
    p.write_bytes(header + struct.pack("<I", len(tri)) + rec.tobytes())
    return p
