# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Open-Source Lightweight Analytic Segmentation & B-Rep Reconstructor
===================================================================
Provides a genuinely working, algorithm-agnostic Apache-2.0 baseline for both:
  - Stage 1: Connected-component planar + smooth-curved segmentation & exact
    least-squares geometric primitive fitting (Plane / Cylinder / Cone /
    Sphere / Torus / Retained Residual).
  - Stage 2: Watertight analytic OCCT B-Rep construction with shared exact
    analytic boundary wires (lines, circles, circular arcs), automatic
    coplanar face unification (`ShapeUpgrade_UnifySameDomain`), and per-region
    safe fallback to sewn facets whenever an exotic trimmed surface cannot be
    closed analytically.

External industrial solvers (e.g., GNN-guided or GlobFit B-Rep plugins) can
still hot-swap Stage 1 / Stage 2 cleanly via `--plugin`.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


# ---------------- Mesh Topology & Vertex Deduplication ----------------

def build_indexed_mesh(verts_flat: np.ndarray, norms: np.ndarray, quant_decimals: int = 4) -> dict[str, Any]:
    """Weld coincident STL vertices and build triangle-to-triangle edge adjacency."""
    n_tris = len(verts_flat) // 3
    tris = verts_flat.reshape(n_tris, 3, 3).astype(np.float64)
    q = np.round(tris.reshape(-1, 3), quant_decimals)
    # Unique vertex lookup
    q_int = np.round(q * (10 ** quant_decimals)).astype(np.int64)
    vmap: dict[tuple[int, int, int], int] = {}
    unique_pts: list[np.ndarray] = []
    tri_vids = np.empty((n_tris, 3), dtype=np.int32)

    flat_pts = tris.reshape(-1, 3)
    for idx in range(len(flat_pts)):
        key = (int(q_int[idx, 0]), int(q_int[idx, 1]), int(q_int[idx, 2]))
        vid = vmap.get(key)
        if vid is None:
            vid = len(unique_pts)
            vmap[key] = vid
            unique_pts.append(flat_pts[idx])
        tri_vids[idx // 3, idx % 3] = vid

    pts = np.asarray(unique_pts, dtype=np.float64)
    areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    centroids = tris.mean(axis=1)

    edge_to_tris: dict[tuple[int, int], list[int]] = {}
    for ti in range(n_tris):
        a, b, c = int(tri_vids[ti, 0]), int(tri_vids[ti, 1]), int(tri_vids[ti, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            edge_to_tris.setdefault(ek, []).append(ti)

    adj: list[list[int]] = [[] for _ in range(n_tris)]
    for tlist in edge_to_tris.values():
        if len(tlist) == 2:
            t0, t1 = tlist
            adj[t0].append(t1)
            adj[t1].append(t0)
        elif len(tlist) > 2:
            for i in range(len(tlist)):
                for j in range(i + 1, len(tlist)):
                    adj[tlist[i]].append(tlist[j])
                    adj[tlist[j]].append(tlist[i])

    return {
        "pts": pts,
        "tris": tris,
        "tri_vids": tri_vids,
        "norms": norms.astype(np.float64),
        "areas": areas,
        "centroids": centroids,
        "adj": adj,
        "edge_to_tris": edge_to_tris,
    }


# ---------------- Analytic Surface Fitters ----------------

def _orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = axis / (np.linalg.norm(axis) + 1e-15)
    hint = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, hint)
    u /= np.linalg.norm(u) + 1e-15
    v = np.cross(a, u)
    return u, v


def _fit_circle_2d(xy: np.ndarray) -> tuple[float, float, float, float] | None:
    """Algebraic Kasa 2D circle fit returning (cx, cy, radius, max_radial_err)."""
    if len(xy) < 3:
        return None
    x = xy[:, 0]
    y = xy[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c + cx * cx + cy * cy
    if not math.isfinite(r2) or r2 <= 1e-10:
        return None
    r = math.sqrt(r2)
    dists = np.abs(np.hypot(x - cx, y - cy) - r)
    return cx, cy, r, float(dists.max())


def _fit_plane(pts: np.ndarray, norms: np.ndarray, areas: np.ndarray, tol: float) -> dict[str, Any] | None:
    w_n = (norms * areas[:, None]).sum(axis=0)
    ln = np.linalg.norm(w_n)
    if ln < 1e-12:
        return None
    n = w_n / ln
    # Check normal consistency
    if float(np.min(norms @ n)) < math.cos(math.radians(8.0)):
        return None
    d = float(np.median(pts @ n))
    err = float(np.max(np.abs(pts @ n - d)))
    if err > tol:
        return None
    origin = pts.mean(axis=0)
    origin = origin - (float(origin @ n) - d) * n
    return {"type": "plane", "code": 0, "origin": origin.tolist(), "normal": n.tolist(), "max_err": err}


def _fit_sphere(pts: np.ndarray, norms: np.ndarray, centroids: np.ndarray, diag: float, tol: float) -> dict[str, Any] | None:
    if len(pts) < 6:
        return None
    A = np.column_stack([2.0 * pts[:, 0], 2.0 * pts[:, 1], 2.0 * pts[:, 2], np.ones(len(pts))])
    b = np.sum(pts * pts, axis=1)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None
    center = sol[:3]
    r2 = float(sol[3] + np.dot(center, center))
    if not math.isfinite(r2) or r2 <= 1e-8:
        return None
    r = math.sqrt(r2)
    if r < 0.1 or r > diag * 4.0:
        return None
    err = float(np.max(np.abs(np.linalg.norm(pts - center, axis=1) - r)))
    if err > tol:
        return None
    # Verify normals point radially
    rad = centroids - center
    rad_n = rad / (np.linalg.norm(rad, axis=1, keepdims=True) + 1e-12)
    dots = np.sum(rad_n * norms, axis=1)
    if float(np.mean(np.abs(dots))) < 0.94:
        return None
    sign = 1 if float(np.mean(dots)) >= 0 else -1
    return {
        "type": "sphere",
        "code": 3,
        "center": center.tolist(),
        "radius": r,
        "outward_sign": sign,
        "max_err": err,
    }


def _fit_cylinder(pts: np.ndarray, norms: np.ndarray, areas: np.ndarray, centroids: np.ndarray, diag: float, tol: float) -> dict[str, Any] | None:
    if len(pts) < 6:
        return None
    # Normals of a cylinder are all orthogonal to axis D
    wn = norms * np.sqrt(np.maximum(areas, 1e-12))[:, None]
    try:
        _, svals, vt = np.linalg.svd(wn, full_matrices=False)
    except Exception:
        return None
    if svals[0] < 1e-12 or (svals[2] / svals[0]) > 0.12:
        return None
    axis = vt[2]
    axis /= np.linalg.norm(axis) + 1e-15
    if axis[2] < -1e-6 or (abs(axis[2]) <= 1e-6 and axis[1] < -1e-6):
        axis = -axis

    u, v = _orthonormal_basis(axis)
    xy = np.column_stack([pts @ u, pts @ v])
    cf = _fit_circle_2d(xy)
    if cf is None:
        return None
    cx, cy, r, err = cf
    if r < 0.1 or r > diag * 4.0 or err > tol:
        return None

    z_vals = pts @ axis
    z_min, z_max = float(z_vals.min()), float(z_vals.max())
    if (z_max - z_min) < 1e-4:
        return None
    origin = cx * u + cy * v + z_min * axis

    # Check normal alignment with radial vector
    rel = centroids - origin
    rad = rel - np.outer(rel @ axis, axis)
    rad_n = rad / (np.linalg.norm(rad, axis=1, keepdims=True) + 1e-12)
    dots = np.sum(rad_n * norms, axis=1)
    if float(np.mean(np.abs(dots))) < 0.94:
        return None
    # Check angular span
    ang = np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx)
    sign = 1 if float(np.mean(dots)) >= 0 else -1
    return {
        "type": "cylinder",
        "code": 1,
        "origin": origin.tolist(),
        "axis": axis.tolist(),
        "radius": r,
        "z_min": 0.0,
        "z_max": z_max - z_min,
        "outward_sign": sign,
        "full_360": _is_full_circle_angles(ang),
        "max_err": err,
    }


def _fit_cone(pts: np.ndarray, norms: np.ndarray, areas: np.ndarray, centroids: np.ndarray, diag: float, tol: float) -> dict[str, Any] | None:
    if len(pts) < 8:
        return None
    w = np.maximum(areas, 1e-12)
    n_mean = (norms * w[:, None]).sum(axis=0) / w.sum()
    dn = (norms - n_mean) * np.sqrt(w)[:, None]
    try:
        _, svals, vt = np.linalg.svd(dn, full_matrices=False)
    except Exception:
        return None
    if svals[0] < 1e-12 or (svals[2] / svals[0]) > 0.12:
        return None
    axis = vt[2]
    axis /= np.linalg.norm(axis) + 1e-15
    sin_a = float(np.mean(norms @ axis))
    if abs(sin_a) < 0.03 or abs(sin_a) > 0.98:
        return None
    if sin_a > 0:
        axis = -axis
        sin_a = -sin_a

    # Estimate cone axis point using Plucker intersection of normals with axis plane
    u, v = _orthonormal_basis(axis)
    # Solve (p - O) · n_perp ≈ 0 where n_perp = n - (n·axis)axis
    n_perp = norms - np.outer(norms @ axis, axis)
    nl = np.linalg.norm(n_perp, axis=1, keepdims=True)
    if float(np.min(nl)) < 0.05:
        return None
    # Normal lines intersect the axis at a point; solve 2D (cx, cy) so (c_xy - center_xy) || n_perp_xy
    # Cross product in 2D: (x - cx)*ny - (y - cy)*nx = 0 => -ny*cx + nx*cy = -x*ny + y*nx
    c_u = centroids @ u
    c_v = centroids @ v
    n_u = n_perp @ u
    n_v = n_perp @ v
    A = np.column_stack([-n_v, n_u])
    b = -c_u * n_v + c_v * n_u
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None
    cx, cy = float(sol[0]), float(sol[1])
    z_vals = pts @ axis
    r_vals = np.hypot(pts @ u - cx, pts @ v - cy)
    # Linear fit r(z) = k*z + r0
    Az = np.column_stack([z_vals, np.ones_like(z_vals)])
    k, r0 = np.linalg.lstsq(Az, r_vals, rcond=None)[0]
    k, r0 = float(k), float(r0)
    if abs(k) < 0.03 or abs(k) > 20.0:
        return None
    half_angle = math.atan(abs(k))
    # Perpendicular distance to cone surface = |r - (k*z + r0)| * cos(half_angle)
    err = float(np.max(np.abs(r_vals - (k * z_vals + r0)) * math.cos(half_angle)))
    if err > tol:
        return None
    z_min, z_max = float(z_vals.min()), float(z_vals.max())
    r_min = k * z_min + r0
    r_max = k * z_max + r0
    if r_min < -tol or r_max < -tol:
        return None
    if r_min > r_max:
        axis = -axis
        z_vals = pts @ axis
        z_min, z_max = float(z_vals.min()), float(z_vals.max())
        u, v = _orthonormal_basis(axis)
        c_u2 = float((cx * _orthonormal_basis(-axis)[0] + cy * _orthonormal_basis(-axis)[1]) @ u) if False else None
        # Recompute cleanly on flipped axis
        origin0 = cx * u + cy * v
        return None  # keep simple positive-slope orientation below
    origin = cx * u + cy * v + z_min * axis
    return {
        "type": "cone",
        "code": 2,
        "origin": origin.tolist(),
        "axis": axis.tolist(),
        "ref_radius": max(0.0, r_min),
        "semi_angle": half_angle,
        "z_max": z_max - z_min,
        "max_err": err,
    }


def _fit_torus(pts: np.ndarray, norms: np.ndarray, areas: np.ndarray, centroids: np.ndarray, diag: float, tol: float) -> dict[str, Any] | None:
    """
    Exact Plucker-line symmetry axis solver + 2D meridional circle fit for Torus!
    Every surface normal of a torus intersects its axis of revolution (O, D):
        (c_i × n_i) · D + n_i · M = 0,  where M = O × D.
    """
    if len(pts) < 12:
        return None
    w = np.sqrt(np.maximum(areas, 1e-12))
    c0 = centroids.mean(axis=0)
    rel_c = centroids - c0
    # Scale rel_c for good conditioning
    sc = max(float(np.max(np.linalg.norm(rel_c, axis=1))), 1e-3)
    rc_s = rel_c / sc
    cross = np.cross(rc_s, norms)
    A = np.hstack([cross, norms]) * w[:, None]
    try:
        _, svals, vt = np.linalg.svd(A, full_matrices=False)
    except Exception:
        return None

    # Test bottom 2 singular vectors (torus may have near-degenerate secondary direction if partial)
    best: dict[str, Any] | None = None
    for row_idx in (-1, -2):
        vec = vt[row_idx]
        D = vec[:3]
        dn = float(np.linalg.norm(D))
        if dn < 1e-6:
            continue
        D = D / dn
        M = (vec[3:] / dn) * sc
        # Enforce Plucker orthogonality D · M = 0
        M = M - float(np.dot(D, M)) * D
        # Point on axis closest to c0: O = c0 + D × M
        O = c0 + np.cross(D, M)
        if D[2] < -1e-6 or (abs(D[2]) <= 1e-6 and D[1] < -1e-6):
            D = -D

        rel_p = pts - O
        z = rel_p @ D
        rad_vec = rel_p - np.outer(z, D)
        r = np.linalg.norm(rad_vec, axis=1)
        cf = _fit_circle_2d(np.column_stack([r, z]))
        if cf is None:
            continue
        R_maj, z0, r_min, err = cf
        if R_maj <= 0.1 or r_min <= 0.05 or R_maj > diag * 4.0 or r_min > diag * 2.0:
            continue
        if err > tol:
            continue

        # Check normal alignment with torus minor-circle normal
        center = O + z0 * D
        rel_c2 = centroids - center
        zc = rel_c2 @ D
        rad_c = rel_c2 - np.outer(zc, D)
        rc_len = np.linalg.norm(rad_c, axis=1, keepdims=True)
        rad_dir = rad_c / np.maximum(rc_len, 1e-12)
        ring_pt = rad_dir * R_maj
        minor_vec = rel_c2 - ring_pt
        minor_n = minor_vec / np.maximum(np.linalg.norm(minor_vec, axis=1, keepdims=True), 1e-12)
        dots = np.sum(minor_n * norms, axis=1)
        if float(np.mean(np.abs(dots))) < 0.92:
            continue

        # Compute angular ranges (u around axis, v around minor circle)
        u_b, v_b = _orthonormal_basis(D)
        u_ang = np.arctan2(rad_vec @ v_b, rad_vec @ u_b)
        v_ang = np.arctan2(z - z0, r - R_maj)
        v_min, v_max = _circular_interval(v_ang)
        sign = 1 if float(np.mean(dots)) >= 0 else -1
        cand = {
            "type": "torus",
            "code": 4,
            "center": center.tolist(),
            "axis": D.tolist(),
            "major_radius": R_maj,
            "minor_radius": r_min,
            "v_min": v_min,
            "v_max": v_max,
            "full_u": _is_full_circle_angles(u_ang),
            "full_v": _is_full_circle_angles(v_ang),
            "outward_sign": sign,
            "max_err": err,
        }
        if best is None or cand["max_err"] < best["max_err"]:
            best = cand
    return best


def _is_full_circle_angles(angles: np.ndarray, gap_deg: float = 35.0) -> bool:
    if len(angles) < 8:
        return False
    a = np.sort(np.mod(angles, 2.0 * math.pi))
    diffs = np.diff(a)
    wrap_gap = (2.0 * math.pi - a[-1]) + a[0]
    max_gap = max(float(diffs.max()) if len(diffs) else 2.0 * math.pi, float(wrap_gap))
    return max_gap < math.radians(gap_deg)


def _circular_interval(angles: np.ndarray) -> tuple[float, float]:
    """Find tightest angular span [v_min, v_max] covering all angles on the circle."""
    if len(angles) == 0:
        return 0.0, 2.0 * math.pi
    a = np.sort(np.mod(angles, 2.0 * math.pi))
    if len(a) == 1:
        return float(a[0]), float(a[0])
    gaps = np.empty(len(a), dtype=np.float64)
    gaps[:-1] = np.diff(a)
    gaps[-1] = (2.0 * math.pi - a[-1]) + a[0]
    k = int(np.argmax(gaps))
    max_gap = float(gaps[k])
    if max_gap < math.radians(15.0):
        return 0.0, 2.0 * math.pi
    start = float(a[(k + 1) % len(a)])
    span = 2.0 * math.pi - max_gap
    return start, start + span


# ---------------- Stage 1: Connected-Component Analytic Segmentation ----------------

def segment_and_fit_stl(verts_flat: np.ndarray, norms: np.ndarray) -> dict[str, Any]:
    """
    Segment an STL mesh into connected planar & smooth analytic surface regions
    and fit Plane / Cylinder / Cone / Sphere / Torus parameters to each region.
    """
    mesh = build_indexed_mesh(verts_flat, norms)
    pts = mesh["pts"]
    tri_vids = mesh["tri_vids"]
    t_norms = mesh["norms"]
    areas = mesh["areas"]
    centroids = mesh["centroids"]
    adj = mesh["adj"]
    n_tris = len(tri_vids)

    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    diag = max(float(np.linalg.norm(bmax - bmin)), 1.0)
    tol_plane = max(0.02, diag * 2.5e-4)
    tol_curve = max(0.035, diag * 4.5e-4)

    reg_ids = np.full(n_tris, -1, dtype=np.int32)
    regions: list[dict[str, Any]] = []

    # Pass 1: Extract crisp planar patches via area-sorted coplanar flood-fill
    cos_plane = math.cos(math.radians(3.5))
    cos_smooth_nb = math.cos(math.radians(24.0))
    total_mesh_area = float(areas.sum()) + 1e-12
    order = np.argsort(-areas)
    for seed in order:
        si = int(seed)
        if reg_ids[si] != -1 or areas[si] < 1e-10:
            continue
        sn = t_norms[si]
        sd = float(np.dot(centroids[si], sn))
        # Grow strictly coplanar connected triangles
        comp = [si]
        q = deque([si])
        visited = {si}
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if nb in visited or reg_ids[nb] != -1:
                    continue
                if float(np.dot(t_norms[nb], sn)) < cos_plane:
                    continue
                v_pts = pts[tri_vids[nb]]
                if float(np.max(np.abs(v_pts @ sn - sd))) > tol_plane:
                    continue
                visited.add(nb)
                comp.append(nb)
                q.append(nb)

        # Reject flat-ish crests bitten out of smooth curved surfaces (torus / sphere / fine cylinder):
        # a true CAD plane meets neighbors at sharp edges (>24 deg) or is a large flat face;
        # a small patch surrounded by smoothly curving neighbors belongs to Pass 2!
        comp_area = float(areas[comp].sum())
        total_bnd = 0
        smooth_bnd = 0
        for ti in comp:
            for nb in adj[ti]:
                if nb not in visited:
                    total_bnd += 1
                    dot = float(np.dot(t_norms[ti], t_norms[nb]))
                    if cos_smooth_nb <= dot < cos_plane:
                        smooth_bnd += 1
        if total_bnd > 0:
            smooth_ratio = smooth_bnd / total_bnd
            if smooth_ratio >= 0.35 or (comp_area < 0.015 * total_mesh_area and smooth_bnd >= 2):
                continue

        vids = np.unique(tri_vids[comp].reshape(-1))
        pf = _fit_plane(pts[vids], t_norms[comp], areas[comp], tol=tol_plane)
        if pf is not None and (len(comp) >= 2 or comp_area >= 1e-3 * diag * diag):
            rid = len(regions)
            reg_ids[comp] = rid
            pf["region_id"] = rid
            pf["tri_indices"] = comp
            pf["area"] = comp_area
            regions.append(pf)

    # Pass 2: Extract smooth curved connected components from remaining triangles
    cos_smooth = math.cos(math.radians(24.0))
    for seed in range(n_tris):
        if reg_ids[seed] != -1:
            continue
        comp = [seed]
        q = deque([seed])
        reg_ids[seed] = -2  # mark visited
        while q:
            cur = q.popleft()
            cn = t_norms[cur]
            for nb in adj[cur]:
                if reg_ids[nb] != -1:
                    continue
                if float(np.dot(cn, t_norms[nb])) >= cos_smooth:
                    reg_ids[nb] = -2
                    comp.append(nb)
                    q.append(nb)

        vids = np.unique(tri_vids[comp].reshape(-1))
        r_pts = pts[vids]
        r_nrm = t_norms[comp]
        r_area = areas[comp]
        r_cent = centroids[comp]

        # Try fitting in order of geometric specificity: Plane -> Cylinder -> Sphere -> Torus -> Cone
        fit = _fit_plane(r_pts, r_nrm, r_area, tol=tol_plane)
        if fit is None:
            fit = _fit_cylinder(r_pts, r_nrm, r_area, r_cent, diag, tol=tol_curve)
        if fit is None:
            fit = _fit_sphere(r_pts, r_nrm, r_cent, diag, tol=tol_curve)
        if fit is None:
            fit = _fit_torus(r_pts, r_nrm, r_area, r_cent, diag, tol=tol_curve)
        if fit is None:
            fit = _fit_cone(r_pts, r_nrm, r_area, r_cent, diag, tol=tol_curve)
        if fit is None:
            fit = {"type": "retained", "code": 5, "max_err": -1.0}

        rid = len(regions)
        reg_ids[comp] = rid
        fit["region_id"] = rid
        fit["tri_indices"] = comp
        fit["area"] = float(r_area.sum())
        regions.append(fit)

    face_labels = np.full(n_tris, 5, dtype=np.int32)
    prim_counts: dict[str, int] = {}
    for reg in regions:
        c = int(reg["code"])
        face_labels[reg["tri_indices"]] = c
        k = reg["type"]
        prim_counts[k] = prim_counts.get(k, 0) + len(reg["tri_indices"])

    return {
        "mesh": mesh,
        "region_ids": reg_ids,
        "regions": regions,
        "face_labels": face_labels,
        "primitive_counts": prim_counts,
        "diag": diag,
    }


# ---------------- Stage 2: Watertight Analytic OCCT B-Rep Builder ----------------

def _extract_region_boundary_loops(
    region_id: int,
    tri_indices: list[int],
    tri_vids: np.ndarray,
    region_ids: np.ndarray,
    edge_to_tris: dict[tuple[int, int], list[int]],
) -> list[list[int]]:
    """
    Extract directed closed vertex loops bounding `region_id` (CCW around outer
    boundary, CW around inner hole boundaries, inherited from triangle winding!).
    """
    dir_edges: list[tuple[int, int]] = []
    for ti in tri_indices:
        v0, v1, v2 = int(tri_vids[ti, 0]), int(tri_vids[ti, 1]), int(tri_vids[ti, 2])
        for a, b in ((v0, v1), (v1, v2), (v2, v0)):
            ek = (a, b) if a < b else (b, a)
            nb_tris = edge_to_tris.get(ek, [])
            # Boundary edge if not shared with another triangle of the SAME region
            same_cnt = sum(1 for nt in nb_tris if int(region_ids[nt]) == region_id)
            if same_cnt == 1:
                dir_edges.append((a, b))

    # Stitch directed edges into closed loops
    next_map: dict[int, list[int]] = {}
    for a, b in dir_edges:
        next_map.setdefault(a, []).append(b)

    used: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for a, b in dir_edges:
        if (a, b) in used:
            continue
        loop = [a]
        used.add((a, b))
        cur = b
        guard = 0
        while cur != a and guard < len(dir_edges) + 5:
            guard += 1
            loop.append(cur)
            cands = next_map.get(cur, [])
            nxt = None
            for nb in cands:
                if (cur, nb) not in used:
                    nxt = nb
                    break
            if nxt is None:
                break
            used.add((cur, nxt))
            cur = nxt
        if cur == a and len(loop) >= 3:
            loops.append(loop)
    return loops


def _loop_signed_area_2d(pts_2d: np.ndarray) -> float:
    x = pts_2d[:, 0]
    y = pts_2d[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _fit_3d_circle_loop(loop_pts: np.ndarray, tol: float = 0.04) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Test whether a closed 3D vertex loop lies on an exact circle (center, normal, radius)."""
    if len(loop_pts) < 8:
        return None
    c0 = loop_pts.mean(axis=0)
    rel = loop_pts - c0
    try:
        _, svals, vt = np.linalg.svd(rel, full_matrices=False)
    except Exception:
        return None
    if svals[0] < 1e-6 or (svals[2] / svals[0]) > 0.02:
        return None
    n = vt[2]
    n /= np.linalg.norm(n) + 1e-15
    if float(np.max(np.abs(rel @ n))) > tol:
        return None
    u, v = _orthonormal_basis(n)
    xy = np.column_stack([rel @ u, rel @ v])
    cf = _fit_circle_2d(xy)
    if cf is None:
        return None
    cx, cy, r, err = cf
    if err > tol or r < 0.05:
        return None
    # Verify loop covers full circle & isn't just a polygon (e.g. square/octagon)
    if len(loop_pts) < 12:
        return None
    ang = np.arctan2(xy[:, 1] - cy, xy[:, 0] - cx)
    if not _is_full_circle_angles(ang, gap_deg=35.0):
        return None
    # Make normal follow loop orientation (CCW in (u, v))
    if _loop_signed_area_2d(xy) < 0:
        n = -n
    center = c0 + cx * u + cy * v
    return center, n, r


def _simplify_polygon_loop(loop_pts: np.ndarray, tol: float = 0.01) -> np.ndarray:
    """Remove collinear intermediate points along straight polygon edges."""
    n = len(loop_pts)
    if n <= 3:
        return loop_pts
    keep = []
    for i in range(n):
        prev_p = loop_pts[(i - 1) % n]
        cur_p = loop_pts[i]
        next_p = loop_pts[(i + 1) % n]
        d1 = cur_p - prev_p
        d2 = next_p - cur_p
        l1 = float(np.linalg.norm(d1))
        l2 = float(np.linalg.norm(d2))
        if l1 < 1e-7 or l2 < 1e-7:
            continue
        # Check perpendicular distance from cur_p to segment prev_p -> next_p
        seg = next_p - prev_p
        sl = float(np.linalg.norm(seg))
        if sl < 1e-7:
            continue
        cross_dist = float(np.linalg.norm(np.cross(cur_p - prev_p, seg))) / sl
        if cross_dist > tol or float(np.dot(d1, d2)) < 0:
            keep.append(cur_p)
    return np.asarray(keep, dtype=np.float64) if len(keep) >= 3 else loop_pts


def _make_wire_from_loop(loop_pts: np.ndarray, plane_n: np.ndarray, tol: float = 0.04):
    """Build an exact OCCT TopoDS_Wire from a planar loop (exact circle OR simplified polygon)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

    circ = _fit_3d_circle_loop(loop_pts, tol=tol)
    if circ is not None:
        center, c_n, r = circ
        ax = gp_Ax2(gp_Pnt(float(center[0]), float(center[1]), float(center[2])), gp_Dir(float(c_n[0]), float(c_n[1]), float(c_n[2])))
        e = BRepBuilderAPI_MakeEdge(gp_Circ(ax, float(r))).Edge()
        mw = BRepBuilderAPI_MakeWire(e)
        if mw.IsDone():
            return mw.Wire()

    # Otherwise split loop into straight segments (or simplified polygon)
    simp = _simplify_polygon_loop(loop_pts, tol=max(0.008, tol * 0.25))
    mw = BRepBuilderAPI_MakeWire()
    m = len(simp)
    for i in range(m):
        p0 = simp[i]
        p1 = simp[(i + 1) % m]
        if float(np.linalg.norm(p1 - p0)) < 1e-6:
            continue
        me = BRepBuilderAPI_MakeEdge(
            gp_Pnt(float(p0[0]), float(p0[1]), float(p0[2])),
            gp_Pnt(float(p1[0]), float(p1[1]), float(p1[2])),
        )
        if me.IsDone():
            mw.Add(me.Edge())
    return mw.Wire() if mw.IsDone() else None


def _build_plane_face(reg: dict[str, Any], loops: list[list[int]], pts: np.ndarray, tol: float):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.ShapeFix import ShapeFix_Face
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

    if not loops:
        return None
    origin = np.asarray(reg["origin"], dtype=np.float64)
    normal = np.asarray(reg["normal"], dtype=np.float64)
    u, v = _orthonormal_basis(normal)

    # Project all loop vertices onto the fitted plane for crisp coplanarity
    loop_info = []
    for lp in loops:
        lp_pts = pts[lp]
        proj = lp_pts - np.outer((lp_pts - origin) @ normal, normal)
        xy = np.column_stack([(proj - origin) @ u, (proj - origin) @ v])
        area2d = _loop_signed_area_2d(xy)
        loop_info.append((abs(area2d), area2d, proj))

    # Largest loop is outer boundary; remaining loops are inner holes!
    loop_info.sort(key=lambda x: -x[0])
    _, outer_signed, outer_pts = loop_info[0]
    if outer_signed < 0:
        outer_pts = outer_pts[::-1]

    pln = gp_Pln(
        gp_Pnt(float(origin[0]), float(origin[1]), float(origin[2])),
        gp_Dir(float(normal[0]), float(normal[1]), float(normal[2])),
    )
    outer_w = _make_wire_from_loop(outer_pts, normal, tol=tol)
    if outer_w is None:
        return None

    mf = BRepBuilderAPI_MakeFace(pln, outer_w, True)
    if not mf.IsDone():
        return None
    for _, h_signed, h_pts in loop_info[1:]:
        # Hole wire should be CW relative to plane normal
        if h_signed > 0:
            h_pts = h_pts[::-1]
        hw = _make_wire_from_loop(h_pts, -normal, tol=tol)
        if hw is not None:
            mf.Add(hw)

    face = mf.Face()
    sf = ShapeFix_Face(face)
    sf.Perform()
    return sf.Face()


def _build_cylinder_face(reg: dict[str, Any], loops: list[list[int]], pts: np.ndarray, tol: float):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.gp import gp_Ax3, gp_Cylinder, gp_Dir, gp_Pnt

    if not reg.get("full_360") or len(loops) != 2:
        return None
    origin = np.asarray(reg["origin"], dtype=np.float64)
    axis = np.asarray(reg["axis"], dtype=np.float64)
    r = float(reg["radius"])
    z_max = float(reg["z_max"])

    # Verify both boundary loops are planar circles perpendicular to the cylinder axis!
    zs = []
    for lp in loops:
        lp_pts = pts[lp]
        z_lp = (lp_pts - origin) @ axis
        if float(z_lp.max() - z_lp.min()) > tol * 2.0:
            return None
        zs.append(float(np.median(z_lp)))
    z0, z1 = min(zs), max(zs)
    if (z1 - z0) < 1e-4:
        return None

    o0 = origin + z0 * axis
    ax3 = gp_Ax3(gp_Pnt(float(o0[0]), float(o0[1]), float(o0[2])), gp_Dir(float(axis[0]), float(axis[1]), float(axis[2])))
    cyl = gp_Cylinder(ax3, r)
    mf = BRepBuilderAPI_MakeFace(cyl, 0.0, 2.0 * math.pi, 0.0, z1 - z0)
    if not mf.IsDone():
        return None
    face = mf.Face()
    if int(reg.get("outward_sign", 1)) < 0:
        face.Reverse()
    return face


def _build_torus_face(reg: dict[str, Any], loops: list[list[int]], pts: np.ndarray, tol: float):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Torus

    if not reg.get("full_u"):
        return None
    center = np.asarray(reg["center"], dtype=np.float64)
    axis = np.asarray(reg["axis"], dtype=np.float64)
    R_maj = float(reg["major_radius"])
    r_min = float(reg["minor_radius"])

    if reg.get("full_v") and len(loops) == 0:
        v0, v1 = 0.0, 2.0 * math.pi
    elif len(loops) == 2:
        # Both boundary loops must be coaxial constant-v circles!
        loop_vs = []
        for lp in loops:
            lp_pts = pts[lp] - center
            zl = lp_pts @ axis
            rl = np.linalg.norm(lp_pts - np.outer(zl, axis), axis=1)
            if float(zl.max() - zl.min()) > tol * 2.5 or float(rl.max() - rl.min()) > tol * 2.5:
                return None
            va = math.atan2(float(np.median(zl)), float(np.median(rl)) - R_maj)
            loop_vs.append(va)
        # Pick the arc between loop_vs[0] and loop_vs[1] that contains the region's actual mesh points!
        v_a = loop_vs[0] % (2.0 * math.pi)
        v_b = loop_vs[1] % (2.0 * math.pi)
        # Test midpoint of (v_a -> v_b) vs (v_b -> v_a) against fitted v_min/v_max
        span1 = (v_b - v_a) % (2.0 * math.pi)
        mid1 = (v_a + 0.5 * span1) % (2.0 * math.pi)
        # Check whether any region vertex is close to mid1 in v
        all_p = pts[np.unique(np.concatenate([np.asarray(lp) for lp in loops]))]  # boundary only
        # Use region's own stored v_min/v_max midpoint!
        ref_mid = (0.5 * (float(reg["v_min"]) + float(reg["v_max"]))) % (2.0 * math.pi)
        d1 = abs(((mid1 - ref_mid + math.pi) % (2.0 * math.pi)) - math.pi)
        span2 = 2.0 * math.pi - span1
        mid2 = (v_b + 0.5 * span2) % (2.0 * math.pi)
        d2 = abs(((mid2 - ref_mid + math.pi) % (2.0 * math.pi)) - math.pi)
        if d1 <= d2:
            v0, v1 = v_a, v_a + span1
        else:
            v0, v1 = v_b, v_b + span2
    else:
        return None

    ax3 = gp_Ax3(
        gp_Pnt(float(center[0]), float(center[1]), float(center[2])),
        gp_Dir(float(axis[0]), float(axis[1]), float(axis[2])),
    )
    tor = gp_Torus(ax3, R_maj, r_min)
    mf = BRepBuilderAPI_MakeFace(tor, 0.0, 2.0 * math.pi, v0, v1)
    if not mf.IsDone():
        return None
    face = mf.Face()
    if int(reg.get("outward_sign", 1)) < 0:
        face.Reverse()
    return face


def _build_sphere_face(reg: dict[str, Any], loops: list[list[int]]):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Sphere

    if len(loops) != 0:
        return None
    c = reg["center"]
    ax3 = gp_Ax3(gp_Pnt(float(c[0]), float(c[1]), float(c[2])), gp_Dir(0, 0, 1))
    mf = BRepBuilderAPI_MakeFace(gp_Sphere(ax3, float(reg["radius"])))
    if not mf.IsDone():
        return None
    face = mf.Face()
    if int(reg.get("outward_sign", 1)) < 0:
        face.Reverse()
    return face


def _sew_triangles_as_faces(tris: np.ndarray, tri_indices: list[int]):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt

    faces = []
    for ti in tri_indices:
        p0 = gp_Pnt(float(tris[ti, 0, 0]), float(tris[ti, 0, 1]), float(tris[ti, 0, 2]))
        p1 = gp_Pnt(float(tris[ti, 1, 0]), float(tris[ti, 1, 1]), float(tris[ti, 1, 2]))
        p2 = gp_Pnt(float(tris[ti, 2, 0]), float(tris[ti, 2, 1]), float(tris[ti, 2, 2]))
        if p0.Distance(p1) < 1e-6 or p1.Distance(p2) < 1e-6 or p2.Distance(p0) < 1e-6:
            continue
        poly = BRepBuilderAPI_MakePolygon(p0, p1, p2, True)
        if poly.IsDone():
            mf = BRepBuilderAPI_MakeFace(poly.Wire(), True)
            if mf.IsDone():
                faces.append(mf.Face())
    return faces


def _count_free_edges(shape) -> int:
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

    ef_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map)
    free = 0
    for i in range(1, ef_map.Extent() + 1):
        if ef_map.FindFromIndex(i).Extent() < 2:
            free += 1
    return free


def _sew_and_fix_shape(faces: list[Any], sew_tol: float = 0.05, unify_planes: bool = False):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    sew = BRepBuilderAPI_Sewing(sew_tol)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    shape = sew.SewedShape()

    if unify_planes:
        try:
            u = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
            u.Build()
            cand = u.Shape()
            if _count_free_edges(cand) <= _count_free_edges(shape):
                shape = cand
        except Exception:
            pass

    # Upgrade closed shell to solid if watertight
    if _count_free_edges(shape) == 0:
        exp = TopExp_Explorer(shape, TopAbs_SHELL)
        shells = []
        while exp.More():
            shells.append(TopoDS.Shell_s(exp.Current()))
            exp.Next()
        if len(shells) == 1:
            ms = BRepBuilderAPI_MakeSolid(shells[0])
            if ms.IsDone():
                solid = ms.Solid()
                sf = ShapeFix_Shape(solid)
                sf.Perform()
                fixed = sf.Shape()
                if BRepCheck_Analyzer(fixed).IsValid() and _count_free_edges(fixed) == 0:
                    shape = fixed

    return shape


def build_analytic_step_with_occt(
    verts_flat: np.ndarray,
    norms: np.ndarray,
    step_out: Path,
    seg_result: dict[str, Any] | None = None,
    pass_registry: Any | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build a watertight analytic STEP file via the composable `AtomicPass` pipeline:
      1. Extract boundary loops & geometric feature fingerprints (`feature_tags`).
      2. Execute registered `AtomicPass` operators in priority order with per-pass
         `guard()` filtering and transactional rollback isolation.
      3. Export the resulting OCCT shape to `.step` and return full `pass_trace`
         and `feature_tags` for recording into the 知识谱系 (Fact-Graph)!
    """
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from .passes import create_default_registry, extract_feature_tags
    from .protocol import PassContext

    seg = seg_result or segment_and_fit_stl(verts_flat, norms)
    mesh = seg["mesh"]
    tris = mesh["tris"]
    tri_vids = mesh["tri_vids"]
    reg_ids = seg["region_ids"]
    regions = seg["regions"]
    edge_to_tris = mesh["edge_to_tris"]
    tol = max(0.035, seg["diag"] * 4.5e-4)

    region_loops: dict[int, list[list[int]]] = {}
    for reg in regions:
        rid = int(reg["region_id"])
        region_loops[rid] = _extract_region_boundary_loops(rid, reg["tri_indices"], tri_vids, reg_ids, edge_to_tris)

    feature_tags = extract_feature_tags(regions, reg_ids, edge_to_tris, region_loops)
    ctx = PassContext(
        mesh=mesh,
        regions=regions,
        region_ids=reg_ids,
        diag=seg["diag"],
        tol=tol,
        region_loops=region_loops,
        region_status={int(r["region_id"]): "pending" for r in regions},
        feature_tags=feature_tags,
        options=dict(options or {}),
    )

    registry = pass_registry or create_default_registry()
    registry.run_all(ctx)

    if ctx.final_shape is None:
        raise RuntimeError("AtomicPass pipeline produced no final OCCT shape.")

    step_out.parent.mkdir(parents=True, exist_ok=True)
    writer = STEPControl_Writer()
    writer.Transfer(ctx.final_shape, STEPControl_AsIs)
    writer.Write(str(step_out))

    analytic_regions = sum(1 for st in ctx.region_status.values() if st in ("analytic", "simplified"))
    fallback_regions = sum(1 for st in ctx.region_status.values() if st == "fallback")

    return {
        "mode_used": ctx.mode_used,
        "analytic_regions": analytic_regions,
        "fallback_regions": fallback_regions,
        "total_regions": len(regions),
        "free_edges": ctx.free_edges,
        "occt_valid": ctx.occt_valid,
        "source_tris": len(tris),
        "feature_tags": feature_tags,
        "pass_trace": [rec.to_dict() for rec in ctx.pass_trace],
    }
