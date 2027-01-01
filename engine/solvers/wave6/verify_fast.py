# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Self-contained exact bidirectional surface distance helpers for Wave 6.2 (pure NumPy + SciPy, zero VTK)."""
from __future__ import annotations

import numpy as np
import trimesh
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.IMeshTools import IMeshTools_Parameters
from scipy.spatial import cKDTree

from .occt_utils import shape_to_mesh


def surface_samples(source: trimesh.Trimesh) -> np.ndarray:
    samples = trimesh.sample.sample_surface(source, 3000, seed=37)[0]
    return np.vstack([source.vertices, source.triangles_center, samples])


def _point_to_tri_exact(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Exact vectorized 3D point-to-triangle distance for paired (M, 3) points & (M, 3, 3) triangles."""
    a = tris[:, 0, :]
    b = tris[:, 1, :]
    c = tris[:, 2, :]
    ab = b - a
    ac = c - a
    ap = pts - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = pts - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = pts - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    s = va + vb + vc
    denom = 1.0 / np.where(np.abs(s) < 1e-18, 1.0, s)
    closest = a + ab * (vb * denom)[:, None] + ac * (vc * denom)[:, None]

    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    den_bc = (d4 - d3) + (d5 - d6)
    t_bc = np.clip((d4 - d3) / np.where(np.abs(den_bc) < 1e-18, 1.0, den_bc), 0.0, 1.0)
    closest = np.where(m_bc[:, None], b + (c - b) * t_bc[:, None], closest)

    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    den_ac = d2 - d6
    t_ac = np.clip(d2 / np.where(np.abs(den_ac) < 1e-18, 1.0, den_ac), 0.0, 1.0)
    closest = np.where(m_ac[:, None], a + ac * t_ac[:, None], closest)

    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    den_ab = d1 - d3
    t_ab = np.clip(d1 / np.where(np.abs(den_ab) < 1e-18, 1.0, den_ab), 0.0, 1.0)
    closest = np.where(m_ab[:, None], a + ab * t_ab[:, None], closest)

    closest = np.where(((d6 >= 0.0) & (d5 <= d6))[:, None], c, closest)
    closest = np.where(((d3 >= 0.0) & (d4 <= d3))[:, None], b, closest)
    closest = np.where(((d1 <= 0.0) & (d2 <= 0.0))[:, None], a, closest)

    diff = pts - closest
    return np.sqrt(np.einsum("ij,ij->i", diff, diff))


def _update_from_direct_bucket(
    points: np.ndarray,
    ub: np.ndarray,
    bucket_tris: np.ndarray,
    bucket_min: np.ndarray,
    bucket_max: np.ndarray,
) -> None:
    """Exact AABB-pruned distance update for a bucket of triangles (modifies `ub` in place)."""
    n_pts = len(points)
    n_tri = len(bucket_tris)
    if n_tri == 0:
        return
    # Batch size chosen so (batch * n_tri) stays ~131k floats (~0.5 MB L2-cache friendly)
    batch = max(16, min(512, 131072 // max(n_tri, 1)))
    for start in range(0, n_pts, batch):
        end = min(start + batch, n_pts)
        qb = points[start:end]
        ub_b = ub[start:end]
        dx = np.maximum(np.maximum(bucket_min[None, :, 0] - qb[:, None, 0], qb[:, None, 0] - bucket_max[None, :, 0]), 0.0)
        dy = np.maximum(np.maximum(bucket_min[None, :, 1] - qb[:, None, 1], qb[:, None, 1] - bucket_max[None, :, 1]), 0.0)
        dz = np.maximum(np.maximum(bucket_min[None, :, 2] - qb[:, None, 2], qb[:, None, 2] - bucket_max[None, :, 2]), 0.0)
        lb2 = dx * dx + dy * dy + dz * dz
        # Exact branch-and-bound: only pairs with AABB lower bound <= current upper bound can improve ub
        p_loc, t_loc = np.nonzero(lb2 <= (ub_b[:, None] + 1e-12) ** 2)
        if len(p_loc) == 0:
            continue
        dists = _point_to_tri_exact(qb[p_loc], bucket_tris[t_loc])
        np.minimum.at(ub_b, p_loc, dists)


def _fast_mesh_distances(target: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """100% mathematically exact point-to-mesh distance via multi-scale cKDTree + exact AABB branch-and-bound.

    Guaranteed exact for arbitrary mixed-scale CAD meshes (huge planar triangles next to micro-fillet triangles)
    with zero VTK and zero rtree dependencies.
    """
    pts = np.asarray(points, dtype=np.float64)
    n_pts = len(pts)
    if n_pts == 0:
        return np.empty(0, dtype=np.float64)
    dst_tris = np.asarray(target.triangles, dtype=np.float64)
    n_dst = len(dst_tris)
    if n_dst == 0:
        return np.full(n_pts, np.inf, dtype=np.float64)

    tri_min = dst_tris.min(axis=1)
    tri_max = dst_tris.max(axis=1)
    cents = dst_tris.mean(axis=1)
    # Exact bounding sphere radius around each triangle's centroid
    rad = np.sqrt(np.max(np.sum((dst_tris - cents[:, None, :]) ** 2, axis=2), axis=1))

    # Fast path for small target meshes: direct exact AABB branch-and-bound
    if n_dst <= 512:
        # Tight initial upper bound from nearest vertex/centroid
        seed_pts = np.vstack([np.asarray(target.vertices, dtype=np.float64), cents])
        ub, _ = cKDTree(seed_pts).query(pts, k=1)
        ub = np.asarray(ub, dtype=np.float64)
        _update_from_direct_bucket(pts, ub, dst_tris, tri_min, tri_max)
        return ub

    # Step 0: Tight initial upper bound from nearest triangle centroid + nearest mesh vertex
    cent_tree = cKDTree(cents)
    d_c, idx_c = cent_tree.query(pts, k=1)
    ub = _point_to_tri_exact(pts, dst_tris[idx_c])
    verts = np.asarray(target.vertices, dtype=np.float64)
    if len(verts) > 0:
        d_v, _ = cKDTree(verts).query(pts, k=1)
        np.minimum(ub, d_v, out=ub)

    # Step 1: Partition triangles into exact log2 radius octaves so large triangles never inflate small-triangle radii
    bbox_diag = float(np.linalg.norm(tri_max.max(axis=0) - tri_min.min(axis=0)))
    large_thresh = max(bbox_diag * 0.08, 1e-6)
    small_mask = rad <= large_thresh
    large_idx = np.flatnonzero(~small_mask)

    # Step 2: Evaluate large triangles FIRST via exact AABB pruning (immediately drops ub -> 0 on giant flat planes!)
    if len(large_idx) > 0:
        _update_from_direct_bucket(pts, ub, dst_tris[large_idx], tri_min[large_idx], tri_max[large_idx])

    # Step 3: Bucket remaining triangles by log2 radius from largest to smallest
    rem_idx = np.flatnonzero(small_mask)
    if len(rem_idx) == 0:
        return ub
    rem_rad = rad[rem_idx]
    r_floor = max(float(np.percentile(rem_rad, 25)), 1e-6)
    octave = np.floor(np.maximum(np.log2(np.maximum(rem_rad, r_floor) / r_floor), 0.0)).astype(np.int32)

    # Process larger octaves first so ub shrinks as fast as possible
    for b_id in sorted(np.unique(octave).tolist(), reverse=True):
        b_idx = rem_idx[octave == b_id]
        if len(b_idx) == 0:
            continue
        if len(b_idx) <= 512:
            _update_from_direct_bucket(pts, ub, dst_tris[b_idx], tri_min[b_idx], tri_max[b_idx])
            continue

        b_tris = dst_tris[b_idx]
        b_min = tri_min[b_idx]
        b_max = tri_max[b_idx]
        b_cents = cents[b_idx]
        b_rmax = float(np.max(rad[b_idx]))
        b_tree = cKDTree(b_cents)

        # Triangle inequality guarantee: any tri in bucket with dist(p, tri) <= ub MUST have ||p - c|| <= ub + b_rmax
        radii = ub + b_rmax + 1e-9
        # Query in chunks to cap peak temporary list memory on very dense meshes
        chunk = 1024
        for start in range(0, n_pts, chunk):
            end = min(start + chunk, n_pts)
            q_chunk = pts[start:end]
            ub_chunk = ub[start:end]
            lists = b_tree.query_ball_point(q_chunk, r=radii[start:end])
            counts = np.fromiter((len(lst) for lst in lists), dtype=np.int64, count=end - start)
            total_pairs = int(counts.sum())
            if total_pairs == 0:
                continue
            p_loc = np.repeat(np.arange(end - start, dtype=np.int64), counts)
            t_loc = np.fromiter((t for lst in lists for t in lst), dtype=np.int64, count=total_pairs)
            # Cheap exact AABB prefilter on returned pairs before exact triangle distance
            qp = q_chunk[p_loc]
            tmn = b_min[t_loc]
            tmx = b_max[t_loc]
            dx = np.maximum(np.maximum(tmn[:, 0] - qp[:, 0], qp[:, 0] - tmx[:, 0]), 0.0)
            dy = np.maximum(np.maximum(tmn[:, 1] - qp[:, 1], qp[:, 1] - tmx[:, 1]), 0.0)
            dz = np.maximum(np.maximum(tmn[:, 2] - qp[:, 2], qp[:, 2] - tmx[:, 2]), 0.0)
            keep = (dx * dx + dy * dy + dz * dz) <= (ub_chunk[p_loc] + 1e-12) ** 2
            if not np.any(keep):
                continue
            p_k = p_loc[keep]
            t_k = t_loc[keep]
            dists = _point_to_tri_exact(q_chunk[p_k], b_tris[t_k])
            np.minimum.at(ub_chunk, p_k, dists)

    return ub


def directed(source: trimesh.Trimesh, target: trimesh.Trimesh, *, indexed: bool | None = None, observe=None) -> dict:
    points = surface_samples(source)
    distances = _fast_mesh_distances(target, points)
    largest = int(np.argmax(distances))
    if observe is not None:
        observe(points, distances)
    return {
        "points": len(points),
        "max_mm": float(distances[largest]),
        "point_mm": points[largest].tolist(),
        "p99_mm": float(np.percentile(distances, 99)),
    }


def fitted_surface_mesh(shape, limit: float) -> trimesh.Trimesh:
    p = IMeshTools_Parameters()
    p.Deflection = min(0.0015, limit / 10.0)
    p.DeflectionInterior = min(0.001, limit / 12.0)
    p.Angle = p.AngleInterior = 0.14
    p.ForceFaceDeflection = True
    p.EnableControlSurfaceDeflectionAllSurfaces = True
    p.InParallel = True
    mesher = BRepMesh_IncrementalMesh(shape, p)
    if not mesher.IsDone():
        raise ValueError("OCCT surface mesh tessellation failed")
    return shape_to_mesh(shape, limit / 5.0)
