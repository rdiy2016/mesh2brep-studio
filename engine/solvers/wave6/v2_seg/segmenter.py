"""Unified Quadric VSA, IRLS Refitting, Hierarchical Merging & Adaptive Splitting.

General-purpose, mathematically principled STL segmentation engine supporting
``{plane, cylinder, cone, sphere, torus, elliptic_extrusion}`` with strict
zero B-spline surfaces and automatic ``retained_facet`` fallback.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import heapq
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

from engine.solvers.wave6.v2_seg.features import MeshFeatures, extract_mesh_features
from engine.solvers.wave6.v2_seg.heuristic_normals import denoise_mesh_normals
from engine.solvers.wave6.v2_seg.geometry import (
    PRIMITIVE_DOF,
    _fit_candidate,
    _native,
    _row_norm3,
    _normal_p95,
    _Support,
    _fit_plane_batch,
    _outside_vertex_limit,
    FitResult,
    evaluate_primitive,
    fit_best_primitive,
    fit_plane,
    per_face_errors,
    signed_distance_points,
)
from engine.solvers.wave6.v2_seg.schema import (
    SCHEMA_VERSION,
    NeuralPriors,
    RegionSpec,
    SegmentationResult,
    compute_adjacencies,
    load_prepared_mesh,
    sha256_faces,
    sha256_file,
)


@dataclass
class SegConfig:
    """Configuration for Unified Quadric VSA segmentation."""

    tolerance_mm: float = 0.020
    fit_budget_mm: float = 0.010
    vertex_budget_mm: float = 0.0038
    sagitta_budget_mm: float = 0.015
    sharp_barrier_deg: float = 22.0
    protected_edge_deg: float = 15.0
    plane_normal_budget_deg: float = 5.0
    curved_normal_budget_deg: float = 28.0
    curved_mean_normal_budget_deg: float = 8.0
    min_curved_faces: int = 8
    min_curved_area_mm2: float = 0.35
    min_split_faces: int = 16
    max_split_depth: int = 3
    allow_elliptic: bool = False
    resolve_pinches: bool = True
    polish_boundaries: bool = True
    unify_cross_gap_surfaces: bool = True
    vsa_iterations: int = 4
    potts_weight: float = 0.35
    max_seeds_per_cc: int = 32
    neural_hard_barrier_prob: float = 0.12
    neural_soft_weight: float = 1.0
    enable_heuristic_normal_denoising: bool = True
    guard_normal_injection: bool = True


@dataclass
class _ProxyPatch:
    """Mutable working patch during segmentation."""

    faces: np.ndarray  # (K,) int32 sorted unique face indices
    kind: str  # analytic kind or "retained_facet"
    params: dict[str, Any] = field(default_factory=dict)
    fit: FitResult | None = None


def _passes_strict(fit: FitResult | None, cfg: SegConfig) -> bool:
    if fit is None:
        return False
    v_budget = min(cfg.fit_budget_mm, cfg.vertex_budget_mm)
    if fit.max_vertex_error_mm > v_budget:
        return False
    if fit.kind == "plane":
        if fit.max_interior_error_mm > v_budget:
            return False
        if (
            fit.max_normal_error_deg <= cfg.plane_normal_budget_deg
            and fit.mean_normal_error_deg <= 2.5
        ):
            return True
        return (
            fit.max_interior_error_mm <= min(0.0025, 0.25 * cfg.fit_budget_mm)
            and fit.p95_normal_error_deg <= 2.0
            and fit.mean_normal_error_deg <= 1.0
        )
    if fit.face_count < cfg.min_curved_faces:
        return False
    # Reject micro curved slivers (hostile to SMLib tolerance vise) unless ultra-clean multi-row fillet
    if (
        fit.area_mm2 < cfg.min_curved_area_mm2
        and (fit.face_count < 24 or fit.max_vertex_error_mm > 0.0015)
    ):
        return False
    if fit.kind == "torus":
        maj_r = float(fit.params.get("major_radius", 0.0))
        min_r = float(fit.params.get("minor_radius", 0.0))
        if maj_r < min_r * 1.08 - 1e-9 or (maj_r - min_r) < 0.05 - 1e-9:
            return False
    within_err = fit.max_interior_error_mm <= cfg.fit_budget_mm or (
        fit.max_vertex_error_mm <= min(0.0015, 0.20 * cfg.fit_budget_mm)
        and fit.mean_normal_error_deg <= 3.0
        and fit.max_interior_error_mm <= max(cfg.fit_budget_mm, cfg.sagitta_budget_mm)
    )
    if not within_err:
        return False
    return (
        fit.max_normal_error_deg <= cfg.curved_normal_budget_deg
        and fit.mean_normal_error_deg <= cfg.curved_mean_normal_budget_deg
    )


def _axis_hints_for_faces(feat: MeshFeatures, f_idx: np.ndarray) -> list[np.ndarray]:
    """Compute pose-invariant ruling axis hints from curvature direction d2."""
    if len(f_idx) < 6:
        return []
    k1 = np.abs(feat.k1_smooth[f_idx])
    k2 = np.abs(feat.k2_smooth[f_idx])
    # Cylindrical / conical faces have |k1| > 0 and |k2| << |k1|
    cyl_w = feat.face_areas[f_idx] * (k1 > 0.015) * (k2 < 0.35 * k1 + 0.01)
    if float(cyl_w.sum()) < 1e-12:
        return []
    d2 = feat.d2[f_idx]
    T = np.einsum("i,ij,ik->jk", cyl_w / float(cyl_w.sum()), d2, d2)
    evals, evecs = np.linalg.eigh(T)
    if evals[2] > 0.55:
        v = evecs[:, 2]
        n = float(np.linalg.norm(v))
        if n > 1e-12:
            return [v / n]
    return []


def _neural_prior_for_faces(feat: MeshFeatures, f_idx: np.ndarray) -> np.ndarray | None:
    if feat.neural_face_probs is None or len(f_idx) == 0:
        return None
    w = np.maximum(feat.face_areas[f_idx], 1e-12)
    return np.average(feat.neural_face_probs[f_idx], axis=0, weights=w)


def _fit_cache_entry(feat, ids, normals, weights, irls):
    """Memoize only deterministic, ordered fits on this immutable mesh.

    Never sort indices or round normals. Even a different summation order can
    change a borderline split. Keep the scratch memory bounded on dense meshes.
    """
    cache = feat.fit_cache
    if cache is None or len(ids) > 2048 or len(ids) < 6:
        return {}
    if weights is not None and np.all(weights == 1):
        weights = None
    key = (ids.dtype, ids.tobytes(), normals.tobytes(), irls,
           None if weights is None else (weights.dtype, weights.tobytes()))
    if key in cache:
        return cache[key]
    if len(cache) >= 8192 or cache.get("bytes", 0) >= 16 * 1024**2:
        return {}
    cache["bytes"] = cache.get("bytes", 0) + ids.nbytes + normals.nbytes + (
        0 if weights is None else weights.nbytes
    )
    entry = {}
    cache[key] = entry
    return entry


def _refit_same_kind(
    kind: str,
    feat: MeshFeatures,
    f_idx: np.ndarray,
    face_weights: np.ndarray | None = None,
    irls: bool = True,
) -> FitResult | None:
    fn = feat.face_normals[f_idx]
    # Single-use plane proposals in the growing merge heap would evict
    # curved decompositions before the second normal branch sees them.
    entry = ({} if kind == "plane" else
             _fit_cache_entry(feat, f_idx, fn, face_weights, irls))
    if kind not in entry:
        hints = [] if kind in ("plane", "sphere", "elliptic_extrusion") else _axis_hints_for_faces(feat, f_idx)
        entry[kind] = _fit_candidate(
            kind, feat.triangles[f_idx], fn, feat.face_centroids[f_idx],
            feat.face_areas[f_idx], face_weights, hints, irls,
        )
    return entry[kind]


def _fit_faces(
    feat: MeshFeatures,
    f_idx: np.ndarray,
    cfg: SegConfig,
    face_weights: np.ndarray | None = None,
    irls: bool = True,
    allow_torus: bool = True,
    tested: tuple[str, FitResult | None] | None = None,
    support: _Support | None = None,
) -> tuple[FitResult, bool]:
    fn = feat.face_normals[f_idx] if support is None else support.normals
    fits = _fit_cache_entry(feat, f_idx, fn, face_weights, irls)
    if tested is not None:
        # The direct union refit also covers large supports outside the cache.
        fits[tested[0]] = tested[1]
    fit, ok = fit_best_primitive(
        feat.triangles[f_idx] if support is None else support.tri,
        fn,
        feat.face_centroids[f_idx] if support is None else support.centers,
        feat.face_areas[f_idx] if support is None else support.areas,
        _fits=fits, _support=support,
        face_weights=face_weights,
        fit_budget_mm=cfg.fit_budget_mm,
        vertex_budget_mm=cfg.vertex_budget_mm,
        sagitta_budget_mm=cfg.sagitta_budget_mm,
        plane_normal_budget_deg=cfg.plane_normal_budget_deg,
        curved_normal_budget_deg=cfg.curved_normal_budget_deg,
        curved_mean_normal_budget_deg=cfg.curved_mean_normal_budget_deg,
        allow_torus=allow_torus,
        allow_elliptic=cfg.allow_elliptic,
        axis_hints=_axis_hints_for_faces(feat, f_idx) if support is None else support.hints,
        kind_prior_probs=_neural_prior_for_faces(feat, f_idx),
        irls=irls,
    )
    if ok and not _passes_strict(fit, cfg):
        ok = False
    return fit, ok


def _connected_subcomponents(
    feat: MeshFeatures,
    f_idx: np.ndarray,
    edge_filter: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Split a face subset into connected components across allowed dual edges."""
    k = len(f_idx)
    if k == 0:
        return []
    if k == 1:
        return [f_idx.astype(np.int32)]

    # Fast O(|S|) CSR-based BFS when subset is small relative to full mesh
    if k < max(512, int(0.08 * len(feat.faces))):
        if (_native is not None and hasattr(_native, "components") and f_idx.dtype == np.int32
                and (edge_filter is None or edge_filter.dtype == bool)):
            comps = _native.components(f_idx, feat.adj_indptr, feat.adj_neighbors,
                                       feat.adj_edge_ids, edge_filter)
            if len(comps) > 1:
                comps.sort(key=lambda arr: -float(feat.face_areas[arr].sum()))
            return comps
        in_set_set = set(int(x) for x in f_idx)
        visited: set[int] = set()
        comps: list[np.ndarray] = []
        indptr = feat.adj_indptr
        nbrs = feat.adj_neighbors
        eids = feat.adj_edge_ids
        for seed_np in f_idx:
            seed = int(seed_np)
            if seed in visited:
                continue
            visited.add(seed)
            q: deque[int] = deque([seed])
            comp_list = [seed]
            while q:
                cur = q.popleft()
                s_i, e_i = int(indptr[cur]), int(indptr[cur + 1])
                for j in range(s_i, e_i):
                    nb = int(nbrs[j])
                    if nb not in in_set_set or nb in visited:
                        continue
                    if edge_filter is not None and not edge_filter[int(eids[j])]:
                        continue
                    visited.add(nb)
                    q.append(nb)
                    comp_list.append(nb)
            comps.append(np.array(comp_list, dtype=np.int32))
        if len(comps) > 1:
            comps.sort(key=lambda arr: -float(feat.face_areas[arr].sum()))
        return comps

    # Vectorized global pass for large subsets
    in_set = np.full(len(feat.faces), -1, dtype=np.int32)
    in_set[f_idx] = np.arange(k, dtype=np.int32)

    e = feat.dual_edges
    u = in_set[e[:, 0]]
    v = in_set[e[:, 1]]
    mask = (u >= 0) & (v >= 0)
    if edge_filter is not None:
        mask &= edge_filter
    uu = u[mask]
    vv = v[mask]
    if len(uu) == 0:
        return [np.array([int(f)], dtype=np.int32) for f in f_idx]

    g = csr_matrix(
        (np.ones(len(uu), dtype=np.int8), (uu, vv)),
        shape=(k, k),
    )
    n_c, lbl = connected_components(g + g.T, directed=False)
    if n_c == 1:
        return [f_idx.astype(np.int32)]

    order = np.argsort(lbl, kind="stable")
    lbl_s = lbl[order]
    _, starts, counts = np.unique(lbl_s, return_index=True, return_counts=True)
    comps = [f_idx[order[s : s + c]].astype(np.int32) for s, c in zip(starts, counts)]
    comps.sort(key=lambda arr: -float(feat.face_areas[arr].sum()))
    return comps


def _subset_rows(feat, ids):
    """Enumerate CSR rows in subset order, preserving incident edge order."""
    start = feat.adj_indptr[ids]
    width = feat.adj_indptr[ids+1] - start
    rows = np.repeat(np.arange(len(ids), dtype=np.int32), width)
    prefix = np.cumsum(width, dtype=np.int32) - width
    slots = np.arange(len(rows), dtype=np.int32) + (start-prefix)[rows]
    return rows, feat.adj_neighbors[slots], feat.adj_edge_ids[slots]


def _subgraph_edges(
    feat: MeshFeatures, f_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return local-indexed internal edges (u_loc, v_loc, global_eid, in_set_map)."""
    k = len(f_idx)
    if k < max(512, int(0.08 * len(feat.faces))):
        in_set = np.full(len(feat.faces), -1, dtype=np.int32)
        in_set[f_idx] = np.arange(k, dtype=np.int32)
        rows, neighbors, edges = _subset_rows(feat, f_idx)
        other = in_set[neighbors]
        keep = (other > rows) & ~feat.is_sharp_barrier[edges]
        return rows[keep], other[keep], edges[keep], in_set

    in_set = np.full(len(feat.faces), -1, dtype=np.int32)
    in_set[f_idx] = np.arange(k, dtype=np.int32)
    e = feat.dual_edges
    u = in_set[e[:, 0]]
    v = in_set[e[:, 1]]
    mask = (u >= 0) & (v >= 0) & (~feat.is_sharp_barrier)
    eids = np.flatnonzero(mask).astype(np.int32)
    return u[mask].astype(np.int32), v[mask].astype(np.int32), eids, in_set


def _build_local_adj(
    k: int, u: np.ndarray, v: np.ndarray, eids: np.ndarray
) -> list[list[tuple[int, int]]]:
    adj: list[list[tuple[int, int]]] = [[] for _ in range(k)]
    for a, b, eid in zip(u.tolist(), v.tolist(), eids.tolist()):
        adj[a].append((b, eid))
        adj[b].append((a, eid))
    return adj


def _interior_weights_for_subset(
    feat: MeshFeatures, f_idx: np.ndarray, boundary_weight: float = 0.25
) -> np.ndarray | None:
    """Downweight 1-ring boundary faces bordering outside f_idx (Mesh2Brep IRLS)."""
    k = len(f_idx)
    if k < 16:
        return None
    if k < max(512, int(0.08 * len(feat.faces))):
        inside = np.zeros(len(feat.faces), dtype=bool)
        inside[f_idx] = True
        rows, neighbors, edges = _subset_rows(feat, f_idx)
        local_b = np.zeros(k, dtype=bool)
        local_b[rows[~inside[neighbors] & ~feat.is_sharp_barrier[edges]]] = True
        n_interior = int(np.count_nonzero(~local_b))
        if n_interior < max(8, int(0.45 * k)):
            return None
        return np.where(local_b, boundary_weight, 1.0)

    in_set = np.zeros(len(feat.faces), dtype=bool)
    in_set[f_idx] = True
    e = feat.dual_edges[~feat.is_sharp_barrier]
    m0 = in_set[e[:, 0]]
    m1 = in_set[e[:, 1]]
    cross = m0 ^ m1
    if not np.any(cross):
        return None
    b_faces = np.where(m0[cross], e[cross, 0], e[cross, 1])
    is_b = np.zeros(len(feat.faces), dtype=bool)
    is_b[b_faces] = True
    local_b = is_b[f_idx]
    n_interior = int(np.count_nonzero(~local_b))
    if n_interior < max(8, int(0.45 * k)):
        return None
    return np.where(local_b, boundary_weight, 1.0)


def _grow_from_core(
    feat: MeshFeatures,
    cc_faces: np.ndarray,
    local_adj: list[list[tuple[int, int]]],
    in_set_map: np.ndarray,
    core_local: np.ndarray,
    available_mask: np.ndarray,
    kind: str,
    params: dict[str, Any],
    cfg: SegConfig,
    tol_mult: float = 1.0,
) -> np.ndarray:
    """Wavefront batched BFS-grow from core_local over available_mask within strict errors."""
    k = len(cc_faces)
    if len(core_local) == 0:
        return np.empty(0, dtype=np.int32)

    i_tol = max(cfg.fit_budget_mm, cfg.sagitta_budget_mm) * tol_mult
    v_tol = min(cfg.fit_budget_mm, cfg.vertex_budget_mm) * tol_mult
    n_tol = (
        cfg.plane_normal_budget_deg * tol_mult
        if kind == "plane"
        else min(30.0, cfg.curved_normal_budget_deg * tol_mult)
    )

    # The wavefront still controls connectivity and availability.
    tested = np.zeros(k, dtype=bool)
    accepted = np.zeros(k, dtype=bool)

    frontier_arr = core_local[available_mask[core_local]]
    if len(frontier_arr) == 0:
        return np.empty(0, dtype=np.int32)
    tested[frontier_arr] = True

    def admissible(glob_f):
        max_v, max_i, n_err = per_face_errors(
            kind,
            params,
            feat.triangles[glob_f],
            feat.face_normals[glob_f],
            feat.face_centroids[glob_f],
        )
        return (
            (max_v <= v_tol)
            & (
                (max_i <= cfg.fit_budget_mm * tol_mult)
                | ((max_v <= 0.0015 * tol_mult) & (max_i <= i_tol))
            )
            & (n_err <= n_tol)
        )

    # Evaluate compact components once, retaining the exact BFS and barriers.
    allowed = admissible(cc_faces) if k <= 192 and kind != "elliptic_extrusion" else None
    while len(frontier_arr) > 0:
        ok_wave = (allowed[frontier_arr] if allowed is not None
                   else admissible(cc_faces[frontier_arr]))
        passed_loc = frontier_arr[ok_wave]
        if len(passed_loc) == 0:
            break
        accepted[passed_loc] = True

        next_list: list[int] = []
        for loc in passed_loc:
            for nb, _ in local_adj[int(loc)]:
                if not tested[nb] and available_mask[nb]:
                    tested[nb] = True
                    next_list.append(nb)
        frontier_arr = np.array(next_list, dtype=np.int32) if next_list else np.empty(0, dtype=np.int32)

    return np.flatnonzero(accepted).astype(np.int32)


def _curvature_seed_patches(
    feat: MeshFeatures,
    cc_faces: np.ndarray,
    u_loc: np.ndarray,
    v_loc: np.ndarray,
    eids: np.ndarray,
) -> list[np.ndarray]:
    """Partition a smooth CC into curvature-coherent initial seed patches (local indices)."""
    k = len(cc_faces)
    if len(u_loc) == 0:
        return [np.arange(k, dtype=np.int32)]

    g0 = cc_faces[u_loc]
    g1 = cc_faces[v_loc]
    ang = feat.dihedral_deg[eids]
    k1_0, k1_1 = feat.k1_smooth[g0], feat.k1_smooth[g1]
    k2_0, k2_1 = feat.k2_smooth[g0], feat.k2_smooth[g1]

    dk1 = np.abs(k1_0 - k1_1)
    dk2 = np.abs(k2_0 - k2_1)
    scale = 0.22 * (np.abs(k1_0) + np.abs(k1_1)) + 0.025

    # Separate flat vs curved cleanly at tangent transitions
    flat0 = np.abs(k1_0) < 0.008
    flat1 = np.abs(k1_1) < 0.008
    curved0 = np.abs(k1_0) > 0.035
    curved1 = np.abs(k1_1) > 0.035
    flat_curved_jump = (flat0 & curved1) | (flat1 & curved0)

    # Separate convex vs concave curvature sign flip (boss vs concave fillet)
    sign_flip = (k1_0 * k1_1) < -0.0025

    # Separate spherical (K > 0, |k2/k1| ~ 1) vs cylindrical (|k2/k1| ~ 0)
    r0 = np.abs(k2_0) / np.maximum(np.abs(k1_0), 0.03)
    r1 = np.abs(k2_1) / np.maximum(np.abs(k1_1), 0.03)
    shape_jump = (np.abs(r0 - r1) > 0.42) & (np.maximum(np.abs(k1_0), np.abs(k1_1)) > 0.04)

    # Texture-density jump cue (CAD tessellators jump triangle scale across 0-deg tangent seams!)
    sz0 = np.sqrt(np.maximum(feat.face_areas[g0], 1e-12))
    sz1 = np.sqrt(np.maximum(feat.face_areas[g1], 1e-12))
    size_ratio = np.maximum(sz0, sz1) / np.maximum(np.minimum(sz0, sz1), 1e-9)
    texture_jump = (size_ratio > 3.0) & (ang > 0.25)

    keep = (
        (ang <= 10.0)
        & (dk1 <= scale)
        & (dk2 <= scale)
        & (~flat_curved_jump)
        & (~sign_flip)
        & (~shape_jump)
        & (~texture_jump)
    )
    if feat.neural_same_face_prob is not None:
        keep &= feat.neural_same_face_prob[eids] >= 0.35

    uu = u_loc[keep]
    vv = v_loc[keep]
    if len(uu) == 0:
        return [np.array([i], dtype=np.int32) for i in range(k)]

    g = csr_matrix((np.ones(len(uu), dtype=np.int8), (uu, vv)), shape=(k, k))
    n_c, lbl = connected_components(g + g.T, directed=False)
    order = np.argsort(lbl, kind="stable")
    lbl_s = lbl[order]
    _, starts, counts = np.unique(lbl_s, return_index=True, return_counts=True)
    areas = feat.face_areas[cc_faces]
    patches = [order[s : s + c].astype(np.int32) for s, c in zip(starts, counts)]
    patches.sort(key=lambda arr: -float(areas[arr].sum()))
    return patches


def _vsa_lloyd_refine(
    feat: MeshFeatures,
    cc_faces: np.ndarray,
    local_adj: list[list[tuple[int, int]]],
    u_loc: np.ndarray,
    v_loc: np.ndarray,
    eids: np.ndarray,
    proxies: list[tuple[str, dict[str, Any]]],
    labels: np.ndarray,
    cfg: SegConfig,
) -> tuple[list[tuple[str, dict[str, Any]]], np.ndarray]:
    """Variational Quadric VSA Lloyd + Potts smoothing + IRLS refit inside cc_faces.

    ``labels`` has values in ``0..K-1`` (analytic proxy) or ``-1`` (non-analytic sink).
    """
    k_faces = len(cc_faces)
    n_p = len(proxies)
    if n_p < 2 or k_faces < 8:
        return proxies, labels

    tris_cc = feat.triangles[cc_faces]
    fn_cc = feat.face_normals[cc_faces]
    fc_cc = feat.face_centroids[cc_faces]

    # Precompute Potts edge weights (normalized by median edge length)
    e_len = feat.shared_edge_lengths[eids]
    med_len = float(np.median(e_len)) if len(e_len) else 1.0
    e_potts = (e_len / max(med_len, 1e-6)) * cfg.potts_weight
    if feat.neural_same_face_prob is not None:
        # Low same_face_prob -> weak Potts penalty (easy to place boundary here!)
        # High same_face_prob -> strong Potts penalty (keep interior unified!)
        p_same = feat.neural_same_face_prob[eids]
        e_potts = e_potts * (0.2 + 1.6 * p_same)
    eid_to_potts = {int(eid): float(w) for eid, w in zip(eids, e_potts)}

    cur_proxies = list(proxies)
    cur_labels = labels.copy()
    last_params = [None] * n_p
    data_cost = np.full((k_faces, n_p), np.inf, dtype=np.float64)
    valid_mask = np.zeros((k_faces, n_p), dtype=bool)

    for _ in range(cfg.vsa_iterations):
        # 1. E-step: evaluate all K proxies on cc_faces
        # (only for active proxies)
        for pid, (kind, params) in enumerate(cur_proxies):
            # Each column depends only on its proxy, never on the labels.
            if params is last_params[pid]:
                continue
            last_params[pid] = params
            data_cost[:, pid] = np.inf
            valid_mask[:, pid] = False
            if not params:
                continue
            v_lim = min(cfg.fit_budget_mm, cfg.vertex_budget_mm) * 1.15
            rows = slice(None)
            if k_faces >= 128 and kind in ("cylinder", "sphere", "cone", "torus"):
                # One vertex already gives a lower bound on the maximum.
                # Leave a wide margin for the vectorized dot products.
                first = signed_distance_points(kind, params, tris_cc[:, 0])
                rows = np.flatnonzero(np.abs(first) <= 2 * v_lim)
                if not len(rows):
                    continue
            max_v, max_i, n_err = per_face_errors(
                kind, params, tris_cc[rows], fn_cc[rows], fc_cc[rows],
            )
            n_lim = (
                cfg.plane_normal_budget_deg * 1.15
                if kind == "plane"
                else min(32.0, cfg.curved_normal_budget_deg * 1.1)
            )
            i_sag = max(cfg.fit_budget_mm, cfg.sagitta_budget_mm) * 1.05
            ok = (
                (max_v <= v_lim)
                & (
                    (max_i <= cfg.fit_budget_mm * 1.15)
                    | ((max_v <= 0.0018) & (max_i <= i_sag))
                )
                & (n_err <= n_lim)
            )
            valid_mask[rows, pid] = ok
            # Normalized squared distance + normal error + mild simplicity tiebreak
            dof_bias = 0.02 * (PRIMITIVE_DOF[kind] - 3)
            c = (
                (max_v / max(v_lim, 1e-6)) ** 2
                + 0.5 * (max_i / cfg.fit_budget_mm) ** 2
                + 0.25 * (n_err / max(n_lim, 1.0)) ** 2
                + dof_bias
            )
            data_cost[rows, pid] = np.where(ok, c, np.inf)

        # Best data-only assignment (unassigned -> -1)
        best_p = np.argmin(data_cost, axis=1).astype(np.int32)
        best_c = data_cost[np.arange(k_faces), best_p]
        new_labels = np.where(np.isfinite(best_c), best_p, -1).astype(np.int32)

        # 2. 2-pass ICM Potts smoothing on boundary faces for crisp CAD seams
        for _sweep in range(2):
            # Find faces bordering at least one different label
            diff_e = new_labels[u_loc] != new_labels[v_loc]
            if not np.any(diff_e):
                break
            b_set = np.unique(np.concatenate((u_loc[diff_e], v_loc[diff_e])))
            for loc in b_set:
                loc_i = int(loc)
                nbrs = local_adj[loc_i]
                if not nbrs:
                    continue
                # Candidate labels: current + neighbors' valid labels
                cand_set = {int(new_labels[loc_i])}
                for nb, _ in nbrs:
                    cand_set.add(int(new_labels[nb]))
                best_lbl = int(new_labels[loc_i])
                best_e = np.inf
                for c_lbl in cand_set:
                    if c_lbl < 0:
                        # Sink cost: only choose -1 if no analytic proxy fits well
                        d_term = 2.2
                    else:
                        if not valid_mask[loc_i, c_lbl]:
                            continue
                        d_term = float(data_cost[loc_i, c_lbl])
                    p_term = 0.0
                    for nb, eid in nbrs:
                        if int(new_labels[nb]) != c_lbl:
                            p_term += eid_to_potts.get(eid, cfg.potts_weight)
                    tot = d_term + p_term
                    if tot < best_e:
                        best_e = tot
                        best_lbl = c_lbl
                new_labels[loc_i] = best_lbl

        changed = int(np.count_nonzero(new_labels != cur_labels))
        cur_labels = new_labels

        # 3. M-step: Outlier-resistant IRLS refit of each proxy using interior weighting
        for pid, (kind, params) in enumerate(cur_proxies):
            if not params:
                continue
            loc_idx = np.flatnonzero(cur_labels == pid)
            min_f = 2 if kind == "plane" else cfg.min_curved_faces
            if len(loc_idx) < min_f:
                cur_proxies[pid] = (kind, {})
                cur_labels[loc_idx] = -1
                continue
            glob_idx = cc_faces[loc_idx]
            w_in = _interior_weights_for_subset(feat, glob_idx, boundary_weight=0.25)
            refit = _refit_same_kind(kind, feat, glob_idx, face_weights=w_in, irls=True)
            if refit is not None and refit.max_interior_error_mm <= cfg.fit_budget_mm * 1.5:
                cur_proxies[pid] = (refit.kind, refit.params)

        if changed <= max(1, int(0.004 * k_faces)):
            break

    return cur_proxies, cur_labels


def _geodesic_distances_local(
    k: int,
    centroids: np.ndarray,
    local_adj: list[list[tuple[int, int]]],
    seed: int,
) -> np.ndarray:
    """Fast Dijkstra geodesic distances over a face subgraph."""
    dist = np.full(k, np.inf, dtype=np.float64)
    dist[seed] = 0.0
    pq: list[tuple[float, int]] = [(0.0, seed)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        cu = centroids[u]
        for nb, _ in local_adj[u]:
            w = float(np.linalg.norm(centroids[nb] - cu))
            nd = d + max(w, 1e-6)
            if nd < dist[nb]:
                dist[nb] = nd
                heapq.heappush(pq, (nd, nb))
    return dist


def _extract_flat_subpatches(
    feat: MeshFeatures, f_idx: np.ndarray, cfg: SegConfig
) -> tuple[list[_ProxyPatch], np.ndarray]:
    """Extract strictly flat coplanar patches (dihedral < 0.25 deg) from f_idx.

    Tight dihedral (< 0.25 deg) and normal (< 0.8 deg) guards keep true CAD
    bevel planes while preventing fine curved freeform meshes from being
    shredded into hundreds of tiny fake planar facets.
    """
    if len(f_idx) < 2:
        return [], f_idx
    flat_filter = (~feat.is_sharp_barrier) & (feat.dihedral_deg < 0.25)
    comps = _connected_subcomponents(feat, f_idx, edge_filter=flat_filter)
    planes: list[_ProxyPatch] = []
    leftover: list[np.ndarray] = []
    # Independent, unweighted TLS fits. Reassemble in component order.
    pending = {}
    if len(comps) >= 4:
        groups = {}
        for i, comp in enumerate(comps):
            if 2 <= len(comp) <= 16:
                groups.setdefault(len(comp), []).append(i)
        for group in groups.values():
            if len(group) < 4:
                continue
            for begin in range(0, len(group), 512):
                keys = group[begin:begin+512]
                ids = np.stack([comps[i] for i in keys])
                area = feat.face_areas[ids]
                if np.all(area > 0):
                    pending.update(zip(keys, _fit_plane_batch(
                        feat.triangles[ids], feat.face_normals[ids],
                        feat.face_centroids[ids], area, irls=False)))
    for i, comp in enumerate(comps):
        if len(comp) >= 2:
            fr = pending.get(i)
            if fr is None:
                fr = fit_plane(
                    feat.triangles[comp], feat.face_normals[comp],
                    feat.face_centroids[comp], feat.face_areas[comp], irls=False,
                )
            if (
                _passes_strict(fr, cfg)
                and fr.max_vertex_error_mm <= min(0.0015, 0.5 * cfg.vertex_budget_mm)
                and fr.max_normal_error_deg <= 1.0
            ):
                planes.append(_ProxyPatch(faces=comp, kind="plane", params=fr.params, fit=fr))
                continue
        leftover.append(comp)
    rem = np.concatenate(leftover).astype(np.int32) if leftover else np.empty(0, dtype=np.int32)
    return planes, rem


def _adaptive_split_component(
    feat: MeshFeatures,
    f_idx: np.ndarray,
    cfg: SegConfig,
    depth: int = 0,
    parent_fit: FitResult | None = None,
) -> list[_ProxyPatch]:
    """Adaptive error-driven geodesic splitting into piecewise analytic primitives or facets."""
    # Ensure connected
    comps = _connected_subcomponents(feat, f_idx, edge_filter=~feat.is_sharp_barrier)
    if len(comps) > 1:
        out: list[_ProxyPatch] = []
        for c in comps:
            out.extend(_adaptive_split_component(feat, c, cfg, depth=depth))
        return out

    if parent_fit is None:
        # A terminal node never consumes a failed fit. A curved candidate
        # cannot pass the strict support guard in either of these cases.
        if (len(f_idx) < cfg.min_split_faces and
                (len(f_idx) < cfg.min_curved_faces or
                 (len(f_idx) < 24 and feat.face_areas[f_idx].sum() < cfg.min_curved_area_mm2))):
            fit = _refit_same_kind("plane", feat, f_idx, irls=True)
            ok = _passes_strict(fit, cfg)
        else:
            fit, ok = _fit_faces(feat, f_idx, cfg, irls=True)
        if ok:
            return [_ProxyPatch(faces=f_idx, kind=fit.kind, params=fit.params, fit=fit)]
    else:
        fit = parent_fit

    if (
        len(f_idx) < cfg.min_split_faces
        or depth >= cfg.max_split_depth
        or float(feat.face_areas[f_idx].sum()) < 2.0 * cfg.min_curved_area_mm2
    ):
        # Try peeling exact flat sub-patches before demoting to retained_facet
        planes, rem = _extract_flat_subpatches(feat, f_idx, cfg)
        res = list(planes)
        if len(rem) > 0:
            res.append(_ProxyPatch(faces=rem, kind="retained_facet", params={}, fit=None))
        return res

    # Do not futilely split an exact-vertex patch whose only error is coarse chordal sagitta
    if fit.kind != "plane" and fit.max_vertex_error_mm <= 0.003 and fit.max_interior_error_mm > cfg.sagitta_budget_mm:
        planes, rem = _extract_flat_subpatches(feat, f_idx, cfg)
        res = list(planes)
        if len(rem) > 0:
            res.append(_ProxyPatch(faces=rem, kind="retained_facet", params={}, fit=None))
        return res

    # Fast pose- & shuffle-invariant 2-way split candidates:
    # 1) Meridian / axial split (cuts varying-slope cones/bells cleanly along meridian!)
    # 2) Curvature-gradient split (cuts along varying k1/k2 transitions)
    # 3) PCA major-axis split (cuts long bands along arc-length)
    centroids = feat.face_centroids[f_idx]
    areas = feat.face_areas[f_idx]
    candidates_part: list[np.ndarray] = []

    if fit.kind in ("cylinder", "cone", "torus") and "axis" in fit.params:
        ax = np.asarray(fit.params["axis"], dtype=np.float64)
        z_proj = centroids @ ax
        z_med = float(np.median(z_proj))
        if float(z_proj.max() - z_proj.min()) > 1e-4:
            candidates_part.append((z_proj >= z_med).astype(np.int32))

    # Curvature split when curvature varies noticeably across the band
    k1_sub = feat.k1_smooth[f_idx]
    if float(np.std(k1_sub)) > 0.01:
        k_med = float(np.median(k1_sub))
        candidates_part.append((k1_sub >= k_med).astype(np.int32))

    # PCA major-axis median split
    c_bar = np.average(centroids, axis=0, weights=np.maximum(areas, 1e-12))
    dc = centroids - c_bar
    cov = np.einsum("i,ij,ik->jk", np.maximum(areas, 1e-12), dc, dc)
    _, evecs = np.linalg.eigh(cov)
    proj = dc @ evecs[:, 2]
    candidates_part.append((proj >= float(np.median(proj))).astype(np.int32))

    # Evaluate candidates rapidly; refine ONLY the winning split with 2-pass VSA!
    best_cand: tuple[np.ndarray, FitResult, bool, FitResult, bool] | None = None
    best_score = np.inf

    for part in candidates_part:
        loc0 = np.flatnonzero(part == 0)
        loc1 = np.flatnonzero(part == 1)
        if len(loc0) < cfg.min_curved_faces or len(loc1) < cfg.min_curved_faces:
            continue
        # Fast candidate screening (irls=False, skip torus unless winning split)
        fit0, ok0 = _fit_faces(feat, f_idx[loc0], cfg, irls=False, allow_torus=False)
        fit1, ok1 = _fit_faces(feat, f_idx[loc1], cfg, irls=False, allow_torus=False)
        sc = max(fit0.max_vertex_error_mm, fit1.max_vertex_error_mm) + 0.35 * max(
            fit0.max_interior_error_mm, fit1.max_interior_error_mm
        )
        if ok0 and ok1:
            sc *= 0.5
        elif ok0 or ok1:
            sc *= 0.8
        if sc < best_score:
            best_score = sc
            best_cand = (part, fit0, ok0, fit1, ok1)
            if ok0 and ok1:
                break

    if best_cand is None:
        planes, rem = _extract_flat_subpatches(feat, f_idx, cfg)
        res = list(planes)
        if len(rem) > 0:
            res.append(_ProxyPatch(faces=rem, kind="retained_facet", params={}, fit=None))
        return res

    part, fit0, ok0, fit1, ok1 = best_cand
    lbl = part.copy()

    # Refine winning 2-way boundary with 2 fast VSA iterations if not already both passing
    if not (ok0 and ok1):
        proxies = [(fit0.kind, fit0.params), (fit1.kind, fit1.params)]
        tris_sub = feat.triangles[f_idx]
        fn_sub = feat.face_normals[f_idx]
        for _ in range(2):
            _, e0, n0 = per_face_errors(proxies[0][0], proxies[0][1], tris_sub, fn_sub, centroids)
            _, e1, n1 = per_face_errors(proxies[1][0], proxies[1][1], tris_sub, fn_sub, centroids)
            c0 = (e0 / cfg.fit_budget_mm) ** 2 + 0.1 * (n0 / 25.0) ** 2
            c1 = (e1 / cfg.fit_budget_mm) ** 2 + 0.1 * (n1 / 25.0) ** 2
            nlbl = (c1 < c0).astype(np.int32)
            l0 = np.flatnonzero(nlbl == 0)
            l1 = np.flatnonzero(nlbl == 1)
            if len(l0) < cfg.min_curved_faces or len(l1) < cfg.min_curved_faces:
                break
            lbl = nlbl
            r0 = _refit_same_kind(proxies[0][0], feat, f_idx[l0], irls=True)
            r1 = _refit_same_kind(proxies[1][0], feat, f_idx[l1], irls=True)
            if r0 is not None:
                proxies[0] = (r0.kind, r0.params)
            if r1 is not None:
                proxies[1] = (r1.kind, r1.params)
        l0 = np.flatnonzero(lbl == 0)
        l1 = np.flatnonzero(lbl == 1)
        ff0, ff1 = f_idx[l0], f_idx[l1]
        fit0, ok0 = _fit_faces(feat, ff0, cfg, irls=True, allow_torus=(depth <= 1 and len(ff0) >= 24))
        fit1, ok1 = _fit_faces(feat, ff1, cfg, irls=True, allow_torus=(depth <= 1 and len(ff1) >= 24))
    else:
        ff0 = f_idx[np.flatnonzero(lbl == 0)]
        ff1 = f_idx[np.flatnonzero(lbl == 1)]
    # Require meaningful error reduction or at least one half passing strict budget
    max_child_err = max(fit0.max_interior_error_mm, fit1.max_interior_error_mm)
    min_child_err = min(fit0.max_interior_error_mm, fit1.max_interior_error_mm)
    improved = (
        ok0
        or ok1
        or (max_child_err < 0.88 * fit.max_interior_error_mm)
        or (min_child_err < 0.65 * fit.max_interior_error_mm)
    )
    if not improved:
        planes, rem = _extract_flat_subpatches(feat, f_idx, cfg)
        res = list(planes)
        if len(rem) > 0:
            res.append(_ProxyPatch(faces=rem, kind="retained_facet", params={}, fit=None))
        return res

    out_patches: list[_ProxyPatch] = []
    for sub_f, sub_fit, sub_ok in ((ff0, fit0, ok0), (ff1, fit1, ok1)):
        # Split into connected subcomponents first
        sub_comps = _connected_subcomponents(feat, sub_f, edge_filter=~feat.is_sharp_barrier)
        if len(sub_comps) == 1 and sub_ok:
            out_patches.append(
                _ProxyPatch(faces=sub_f, kind=sub_fit.kind, params=sub_fit.params, fit=sub_fit)
            )
        else:
            for sc_arr in sub_comps:
                out_patches.extend(
                    _adaptive_split_component(
                        feat,
                        sc_arr,
                        cfg,
                        depth=depth + 1,
                        parent_fit=sub_fit if len(sub_comps) == 1 else None,
                    )
                )
    return out_patches


def _decompose_composite_cc(
    feat: MeshFeatures,
    cc_faces: np.ndarray,
    whole_fit: FitResult,
    cfg: SegConfig,
) -> list[_ProxyPatch]:
    """Decompose a smooth multi-primitive CC via curvature seeding + IRLS grow + VSA."""
    k = len(cc_faces)
    if k < cfg.min_split_faces:
        return _adaptive_split_component(feat, cc_faces, cfg, depth=0, parent_fit=whole_fit)

    u_loc, v_loc, eids, in_set_map = _subgraph_edges(feat, cc_faces)
    local_adj = _build_local_adj(k, u_loc, v_loc, eids)

    # Step 1: Curvature-coherent seed patches + explicit flat sub-patches
    seed_patches = _curvature_seed_patches(feat, cc_faces, u_loc, v_loc, eids)

    # Also collect genuinely flat planar cores (<0.5 deg dihedral, >=3 tris).
    # Exclude smooth-curved cylinder/cone ruling strips (where curvature is high
    # AND surrounding edges are smooth < 8 deg), while keeping 15-20 deg beveled
    # planar faces intact!
    flat_filter = (~feat.is_sharp_barrier) & (feat.dihedral_deg < 0.5)
    flat_comps = _connected_subcomponents(feat, cc_faces, edge_filter=flat_filter)
    flat_seeds: list[np.ndarray] = []
    for fc_glob in flat_comps:
        if len(fc_glob) < 3:
            continue
        loc_fc = in_set_map[fc_glob]
        if float(np.median(np.abs(feat.k1_smooth[fc_glob]))) >= 0.02:
            # Check if bounded by a noticeable bevel crease (>= 8 deg) inside cc
            fc_set = set(int(x) for x in loc_fc)
            b_angs = [
                float(feat.dihedral_deg[eid])
                for loc_i in loc_fc
                for nb, eid in local_adj[int(loc_i)]
                if nb not in fc_set
            ]
            if not b_angs or float(np.max(b_angs)) < 8.0:
                continue
        pl_fit = fit_plane(
            feat.triangles[fc_glob],
            feat.face_normals[fc_glob],
            feat.face_centroids[fc_glob],
            feat.face_areas[fc_glob],
            irls=False,
        )
        if pl_fit.max_interior_error_mm <= min(0.0025, 0.3 * cfg.fit_budget_mm):
            flat_seeds.append(loc_fc)

    # Sort all seeds (curvature-coherent + genuinely flat) by descending area!
    areas_cc = feat.face_areas[cc_faces]
    all_seeds = flat_seeds + [s for s in seed_patches if len(s) >= 5]
    all_seeds.sort(key=lambda s: -float(areas_cc[s].sum()))

    available = np.ones(k, dtype=bool)
    proxies: list[tuple[str, dict[str, Any]]] = []
    labels = np.full(k, -1, dtype=np.int32)
    tried_seeds = 0

    for seed in all_seeds:
        if tried_seeds >= cfg.max_seeds_per_cc:
            break
        core = seed[available[seed]]
        if len(core) < 4:
            continue
        tried_seeds += 1
        core_glob = cc_faces[core]

        # Try fitting core; if core includes tangent fringe, peel worst 25% up to 2x
        fit, ok = _fit_faces(feat, core_glob, cfg, irls=True, allow_torus=(len(core_glob) >= 24))
        # Reject pseudo-flat planes carved out of curved regions (require genuine flatness)
        if ok and fit.kind == "plane" and (
            fit.max_normal_error_deg > 1.5 or fit.max_vertex_error_mm > 0.0018
        ):
            ok = False
        working_core = core
        for _peel in range(2):
            if ok or len(working_core) < 16:
                break
            _, err_i, _ = per_face_errors(
                fit.kind,
                fit.params,
                feat.triangles[cc_faces[working_core]],
                feat.face_normals[cc_faces[working_core]],
                feat.face_centroids[cc_faces[working_core]],
            )
            thresh = float(np.percentile(err_i, 75.0))
            kept = working_core[err_i <= thresh]
            if len(kept) < 6:
                break
            # Keep largest connected component of peeled core
            kept_comps = _connected_subcomponents(
                feat, cc_faces[kept], edge_filter=~feat.is_sharp_barrier
            )
            if not kept_comps or len(kept_comps[0]) < 6:
                break
            working_core = in_set_map[kept_comps[0]]
            fit, ok = _fit_faces(
                feat, cc_faces[working_core], cfg, irls=True, allow_torus=(len(working_core) >= 24)
            )
            if ok and fit.kind == "plane" and (
                fit.max_normal_error_deg > 1.5 or fit.max_vertex_error_mm > 0.0018
            ):
                ok = False

        if not ok and fit.rms_error_mm > 0.6 * cfg.fit_budget_mm:
            continue

        # 2-pass Grow + Outlier-Resistant IRLS Refit
        cur_kind, cur_params = fit.kind, fit.params
        grown = _grow_from_core(
            feat, cc_faces, local_adj, in_set_map, working_core, available, cur_kind, cur_params, cfg, tol_mult=1.05
        )
        min_f = 2 if cur_kind == "plane" else cfg.min_curved_faces
        if len(grown) < min_f:
            continue

        for _gpass in range(2):
            glob_g = cc_faces[grown]
            w_in = _interior_weights_for_subset(feat, glob_g, boundary_weight=0.25)
            refit = _refit_same_kind(cur_kind, feat, glob_g, face_weights=w_in, irls=True)
            if refit is None:
                break
            cur_kind, cur_params = refit.kind, refit.params
            grown2 = _grow_from_core(
                feat, cc_faces, local_adj, in_set_map, working_core, available, cur_kind, cur_params, cfg, tol_mult=1.0
            )
            if len(grown2) >= min_f:
                grown = grown2
            else:
                break

        # Final check on grown region
        final_eval = evaluate_primitive(
            cur_kind,
            cur_params,
            feat.triangles[cc_faces[grown]],
            feat.face_normals[cc_faces[grown]],
            feat.face_centroids[cc_faces[grown]],
            feat.face_areas[cc_faces[grown]],
        )
        if not _passes_strict(final_eval, cfg):
            # Strict trim to exact budget
            grown = _grow_from_core(
                feat, cc_faces, local_adj, in_set_map, working_core, available, cur_kind, cur_params, cfg, tol_mult=0.98
            )
            if len(grown) < min_f:
                continue

        pid = len(proxies)
        proxies.append((cur_kind, cur_params))
        labels[grown] = pid
        available[grown] = False

    # Step 2: Variational Quadric VSA (Lloyd + Potts + IRLS) if >= 2 proxies found
    if len(proxies) >= 2:
        proxies, labels = _vsa_lloyd_refine(
            feat, cc_faces, local_adj, u_loc, v_loc, eids, proxies, labels, cfg
        )

    # Step 3: Materialize connected patches; pass any unassigned regions to Adaptive Splitting
    out_patches: list[_ProxyPatch] = []
    for pid, (kind, params) in enumerate(proxies):
        if not params:
            continue
        loc_idx = np.flatnonzero(labels == pid)
        if len(loc_idx) == 0:
            continue
        glob_idx = cc_faces[loc_idx]
        for sub in _connected_subcomponents(feat, glob_idx, edge_filter=~feat.is_sharp_barrier):
            min_f = 2 if kind == "plane" else cfg.min_curved_faces
            if len(sub) < min_f:
                # Re-mark as unassigned so it can merge or fallback cleanly
                labels[in_set_map[sub]] = -1
                continue
            ev = evaluate_primitive(
                kind,
                params,
                feat.triangles[sub],
                feat.face_normals[sub],
                feat.face_centroids[sub],
                feat.face_areas[sub],
            )
            if _passes_strict(ev, cfg):
                out_patches.append(_ProxyPatch(faces=sub, kind=kind, params=params, fit=ev))
            else:
                # Refit on this connected subcomponent alone
                sub_fit, sub_ok = _fit_faces(feat, sub, cfg, irls=True)
                if sub_ok:
                    out_patches.append(
                        _ProxyPatch(faces=sub, kind=sub_fit.kind, params=sub_fit.params, fit=sub_fit)
                    )
                else:
                    # Send to adaptive splitting
                    out_patches.extend(
                        _adaptive_split_component(feat, sub, cfg, depth=0, parent_fit=sub_fit)
                    )

    # Handle all unassigned faces (-1) via Adaptive Error-Driven Splitting
    rem_loc = np.flatnonzero(labels < 0)
    if len(rem_loc) > 0:
        rem_glob = cc_faces[rem_loc]
        for sub in _connected_subcomponents(feat, rem_glob, edge_filter=~feat.is_sharp_barrier):
            out_patches.extend(_adaptive_split_component(feat, sub, cfg, depth=0))

    return out_patches


def _are_primitives_merge_compatible(
    pa: _ProxyPatch, pb: _ProxyPatch, cfg: SegConfig
) -> bool:
    """Fast O(1) geometric compatibility pre-filter before testing a merge."""
    ka, kb = pa.kind, pb.kind
    if ka == "retained_facet" and kb == "retained_facet":
        return False
    # Small patch (< 16 tris) can always test absorption into a larger analytic neighbor
    if (ka != "retained_facet" and len(pb.faces) <= 16) or (
        kb != "retained_facet" and len(pa.faces) <= 16
    ):
        return True
    if ka != kb:
        # Allow cylinder+cone or plane+large-radius-curved small strips occasionally
        if {ka, kb} <= {"cylinder", "cone"}:
            return True
        return False

    a, b = pa.params, pb.params
    if ka == "plane":
        na = np.asarray(a["normal"], dtype=np.float64)
        nb = np.asarray(b["normal"], dtype=np.float64)
        if float(np.dot(na, nb)) < np.cos(np.radians(cfg.plane_normal_budget_deg * 1.3)):
            return False
        oa = np.asarray(a["origin"], dtype=np.float64)
        ob = np.asarray(b["origin"], dtype=np.float64)
        return abs(float(np.dot(ob - oa, na))) <= max(0.05, 5.0 * cfg.fit_budget_mm)
    if ka == "sphere":
        if bool(a["outward"]) != bool(b["outward"]):
            return False
        ra, rb = float(a["radius"]), float(b["radius"])
        rmax = max(ra, rb, 1e-6)
        if abs(ra - rb) > 0.2 * rmax + 0.05:
            return False
        ca = np.asarray(a["center"], dtype=np.float64)
        cb = np.asarray(b["center"], dtype=np.float64)
        return float(np.linalg.norm(ca - cb)) <= 0.25 * rmax + 0.1
    if ka == "cylinder":
        if bool(a["outward"]) != bool(b["outward"]):
            return False
        aa = np.asarray(a["axis"], dtype=np.float64)
        ab = np.asarray(b["axis"], dtype=np.float64)
        if abs(float(np.dot(aa, ab))) < np.cos(np.radians(12.0)):
            return False
        ra, rb = float(a["radius"]), float(b["radius"])
        return abs(ra - rb) <= 0.2 * max(ra, rb, 1e-6) + 0.05
    if ka == "cone":
        if bool(a["outward"]) != bool(b["outward"]):
            return False
        aa = np.asarray(a["axis"], dtype=np.float64)
        ab = np.asarray(b["axis"], dtype=np.float64)
        if abs(float(np.dot(aa, ab))) < np.cos(np.radians(12.0)):
            return False
        return abs(float(a["half_angle"]) - float(b["half_angle"])) <= np.radians(10.0)
    if ka == "torus":
        if bool(a["outward"]) != bool(b["outward"]):
            return False
        aa = np.asarray(a["axis"], dtype=np.float64)
        ab = np.asarray(b["axis"], dtype=np.float64)
        if abs(float(np.dot(aa, ab))) < np.cos(np.radians(12.0)):
            return False
        ra, rb = float(a["minor_radius"]), float(b["minor_radius"])
        return abs(ra - rb) <= 0.25 * max(ra, rb, 1e-6) + 0.05
    return True


def _excludes_quadric(triangles: np.ndarray, limit: float) -> bool:
    """Certify that no plane, sphere, cylinder or cone meets the vertex budget.

    For a quadratic polynomial P with unit coefficient vector, its quadratic
    part has Frobenius norm <= 1. If P vanishes within d of x, Taylor gives
    |P(x)| <= d ||grad P(x)|| + d². Square using Young's inequality, then
    sum over any subset. The matrix below must have a nonpositive direction.
    This is only a rejection test. Uncertain or degenerate inputs fall through.
    """
    if len(triangles) < 12 or not (limit > 0.):
        return False
    # Bound both runtime and rounding error. Keep the last (often newly
    # appended) triangles, which can be witnesses even on very large unions.
    stride = 1 + len(triangles) // 96
    sample = triangles if stride == 1 else np.concatenate((triangles[:-8:stride], triangles[-8:]))
    points = sample.reshape(-1, 3)
    centered = points - points.mean(axis=0)
    scale = float(np.sqrt(np.max(np.einsum("ij,ij->i", centered, centered))))
    if not (scale > 10. * limit and np.max(np.abs(points)) < 1.e6 * limit):
        return False
    d = limit * 1.00001 / scale
    a, b, c = (centered / scale).T
    z, o = np.zeros_like(a), np.ones_like(a)
    V = np.array([o, a, b, c, a*a, b*b, c*c, a*b, b*c, c*a])
    G = np.hstack((
        [z,o,z,z,2*a,z,z,b,z,c],
        [z,z,o,z,z,2*b,z,a,c,z],
        [z,z,z,o,z,z,2*c,z,b,a],
    ))
    matrix = V @ V.T - (1.1 * d*d) * (G @ G.T)
    # The normalized entries are bounded by 2, with <= 936 summands.
    # Leave a conservative margin for dot products and the eigensolve.
    try:
        return bool(np.linalg.eigvalsh(matrix)[0] > len(a) * (11.*d**4 + 1.e-10))
    except np.linalg.LinAlgError:
        return False


def _excludes_torus(feat, big, small, limit, cache):
    """Prove a large patch cannot extend as a ring torus to a distant vertex.

    A ring with outer radius S=R+r lies in a ball of radius S. Thus a pair
    separated by L requires S >= L/2-d. Cache only a proof on the fixed
    patch, with its lower bound on S. Check the witness distance afresh on
    every proposal. This is independent of the axis and of previous fits.
    """
    if (_native is None or not hasattr(_native, "cap_test")
            or not 0 < limit < .015 or len(big.faces) < 512):
        return False
    key = (id(big), limit)
    entry = cache.get(key)
    if entry is None or entry[0] is not big:
        if len(cache) >= 32:
            return False
        p = feat.triangles[big.faces[:4096]].reshape(-1, 3)
        entry = cache[key] = [big, p, p.mean(axis=0), None]
    _, p, center, bound = entry
    if bound == 0:
        return False
    other = feat.triangles[small.faces[:16]].reshape(-1, 3)
    far = other[np.argmax(_row_norm3(other - center))]
    # Inflate the vertex tolerance before forming any bounds. Avoid poorly
    # scaled coordinates and round all proof thresholds outwards.
    d = limit * 1.0001 + 1.e-9
    if not np.max(np.abs(other)) < 1.e6 * limit:
        return False
    span = float(_row_norm3(p - far).max()) * .499999 - d
    if bound is not None:
        return span >= bound
    if not (span > 50*d and np.max(np.abs(p)) < 1.e6 * limit):
        return False
    if span < 2.2 * _row_norm3(p - center).max():
        return False
    entry[3] = 0
    points = np.unique(p, axis=0)
    if len(points) > 768:
        points = points[np.linspace(0, len(points)-1, 768, dtype=int)]
    mean = points.mean(axis=0)
    offsets = points - points[_row_norm3(points - mean).argmin()]
    length = _row_norm3(offsets)
    S = span * .96
    if length.max() >= .8 * S:
        return False
    # The vertices lie in an axial slab of half-width r+d. Its variance
    # cannot exceed (r+d)^2. Hence h >= r-d >= sigma_min - 2d.
    q = points - mean
    try:
        var = np.linalg.eigvalsh(q.T @ q / len(q))[0]
    except np.linalg.LinAlgError:
        return False
    lo = math.sqrt(max(0., var - 1.e-10*S*S)) - 2*d
    if not lo > 4*d:
        return False
    rows = np.column_stack((offsets, length, length*length))
    # Interleave distant rows so a contradictory witness is found early.
    rows = np.ascontiguousarray(rows[np.argsort(np.arange(len(rows)) % 23, kind="stable")])
    # Subdividing h tightens interval bounds, never drops an interval.
    for fraction in (.15, .25, .34, .39, .44, .50, .6, 1., 2., math.inf):
        hi = S * fraction
        if hi <= lo:
            continue
        gap = max(.05-d, .08*(lo-d)-d, S-2*hi-d) - 2.e-9
        # R+r-d >= R+h-2d >= 2h since R-h>=.05-d.
        # This makes 1/(2lo) - 1/(s+sqrt(s²-|v|²)) nonnegative
        # even for the final unbounded interval.
        if not _native.cap_test(rows, lo, hi, gap, max(S-d, 2*lo), d):
            return False
        lo = hi
    entry[3] = S
    return True


def _hierarchical_merge(
    feat: MeshFeatures, patches: list[_ProxyPatch], cfg: SegConfig
) -> list[_ProxyPatch]:
    """Greedily merge adjacent patches whenever a unified primitive passes strict budget."""
    n = len(patches)
    if n <= 1:
        return patches

    n_faces = len(feat.faces)
    face_pid = np.full(n_faces, -1, dtype=np.int32)
    active = [True] * n
    for pid, p in enumerate(patches):
        face_pid[p.faces] = pid

    # Find initial adjacent pairs sharing at least one non-sharp edge
    # (or edge < 28 deg if not both planes — rescues coarse low-segment cylinders)
    e = feat.dual_edges
    p0 = face_pid[e[:, 0]]
    p1 = face_pid[e[:, 1]]
    ang = feat.dihedral_deg
    diff = (p0 != p1) & (p0 >= 0) & (p1 >= 0) & (ang < max(cfg.sharp_barrier_deg, 28.0))
    idx = np.flatnonzero(diff)

    adj_map: dict[int, set[int]] = {i: set() for i in range(n)}
    pair_min_ang: dict[tuple[int, int], float] = {}
    pair_nprob_sum: dict[tuple[int, int], float] = {}
    pair_nprob_cnt: dict[tuple[int, int], int] = {}
    nprob_arr = feat.neural_same_face_prob
    for i, a, b, cur_a in zip(idx.tolist(), p0[idx].tolist(), p1[idx].tolist(), ang[idx].tolist()):
        if a > b:
            a, b = b, a
        adj_map[a].add(b)
        adj_map[b].add(a)
        prev = pair_min_ang.get((a, b), 180.0)
        if cur_a < prev:
            pair_min_ang[(a, b)] = cur_a
        if nprob_arr is not None:
            pair_nprob_sum[(a, b)] = pair_nprob_sum.get((a, b), 0.0) + float(nprob_arr[i])
            pair_nprob_cnt[(a, b)] = pair_nprob_cnt.get((a, b), 0) + 1

    torus_bounds = {}
    # Only scalar plane/plane merge proposals use this cache. Ordered
    # supports belong to this immutable mesh and both normal branches.
    plane_cache = (feat.fit_cache.setdefault("plane_geometry", {})
                   if feat.fit_cache is not None and _native is not None
                   and feat.triangles.dtype == feat.face_areas.dtype == np.float64 else None)
    cache_bytes = 0
    reuse_planes = bool(plane_cache)

    def merge_plane(ids):
        nonlocal cache_bytes
        if plane_cache is None or len(ids) > 2048:
            return _refit_same_kind("plane", feat, ids, irls=True)
        if not reuse_planes:
            fr = _refit_same_kind("plane", feat, ids, irls=True)
            if len(plane_cache) < 24000 and cache_bytes < 16 * 1024**2:
                plane_cache[(ids.dtype, ids.tobytes())] = fr
                cache_bytes += ids.nbytes
            return fr
        previous = plane_cache.get((ids.dtype, ids.tobytes()))
        if previous is None:
            return _refit_same_kind("plane", feat, ids, irls=True)
        if previous.max_interior_error_mm > min(cfg.vertex_budget_mm, cfg.fit_budget_mm):
            return None
        # TLS and absolute Tukey residuals are independent of normal sign.
        # If all new normals agree strictly, the nonnegative final weights
        # (with the existing zero-sum fallback) must choose the same sign.
        # Otherwise refit. Always recompute normal statistics on a hit.
        normals = feat.face_normals[ids]
        axis = np.asarray(previous.params["normal"])
        dots = np.einsum("ij,j->i", normals, axis)
        if not dots.min() > .5:
            return _refit_same_kind("plane", feat, ids, irls=True)
        areas = feat.face_areas[ids]
        tri = feat.triangles[ids]
        valid = _native.valid_normals(tri, areas, previous.area_mm2)
        err = np.degrees(np.arccos(np.clip(dots, -1., 1.)))[valid]
        weights = areas[valid]
        total = weights.sum()
        mean = (err*weights).sum()/total if total > 0 else err.mean()
        return replace(previous, max_normal_error_deg=float(err.max()),
                       p95_normal_error_deg=_normal_p95(err), mean_normal_error_deg=float(mean))

    def batch_planes(pairs):
        # Equal widths keep the reduction order of scalar fits. Only batch
        # pairs that need no large-neighbor error veto; rebuild after growth.
        batches: dict[int, list[tuple[int, int]]] = {}
        fits = {}
        for a, b in pairs:
            pa, pb = patches[a], patches[b]
            if pa.kind != "plane" or pb.kind != "plane":
                continue
            key = (a, b) if a < b else (b, a)
            if pair_min_ang.get(key, 0.0) >= cfg.plane_normal_budget_deg:
                continue
            size = len(pa.faces) + len(pb.faces)
            if 2 <= size <= 32:
                batches.setdefault(size, []).append((a, b))
        for group in batches.values():
            if len(group) < 3:
                continue
            for start in range(0, len(group), 512):
                chunk = group[start:start + 512]
                ids = np.stack([np.concatenate((patches[a].faces, patches[b].faces))
                                for a, b in chunk])
                areas = feat.face_areas[ids]
                if np.any(areas.sum(axis=1) <= 0):
                    continue
                planes = _fit_plane_batch(feat.triangles[ids], feat.face_normals[ids],
                                          feat.face_centroids[ids], areas)
                fits.update(zip(chunk, planes))
        return fits

    def test_merge(a: int, b: int) -> tuple[float, FitResult] | None:
        pa, pb = patches[a], patches[b]
        if not _are_primitives_merge_compatible(pa, pb, cfg):
            return None
        # Never merge two planes across a sharp crease
        key = (a, b) if a < b else (b, a)
        min_ang = pair_min_ang.get(key, 0.0)
        if pa.kind == "plane" and pb.kind == "plane" and min_ang >= cfg.plane_normal_budget_deg:
            return None

        # Neural boundary guard: respect strong neural cuts between substantial
        # analytic regions unless both sides fit ONE primitive with ultra-tight RMS
        # (heals false-positive neural cuts without erasing real tangent seams!).
        strong_neural_cut = False
        if nprob_arr is not None and pair_nprob_cnt.get(key, 0) > 0:
            mean_p = pair_nprob_sum[key] / pair_nprob_cnt[key]
            if mean_p < 0.20 and min(len(pa.faces), len(pb.faces)) >= 12:
                if pa.kind != "retained_facet" and pb.kind != "retained_facet":
                    if pa.kind != pb.kind:
                        return None
                    strong_neural_cut = True

        def accept_merged(fr: FitResult | None) -> bool:
            if not _passes_strict(fr, cfg):
                return False
            assert fr is not None
            if strong_neural_cut:
                return (
                    fr.max_vertex_error_mm <= 0.15 * cfg.fit_budget_mm
                    or (
                        fr.rms_error_mm <= 0.45 * cfg.fit_budget_mm
                        and fr.max_interior_error_mm <= 0.85 * cfg.fit_budget_mm
                    )
                )
            return True

        plane = plane_fits.get((a, b))
        if plane is not None:
            if accept_merged(plane):
                return plane.rms_error_mm + 0.0005 * PRIMITIVE_DOF["plane"], plane
            return None

        union_faces = np.concatenate((pa.faces, pb.faces))
        big = pa if len(pa.faces) >= len(pb.faces) else pb
        small = pb if big is pa else pa
        shared = None
        if big.kind != "retained_facet":
            # This test only vetoes retained or substantial same-kind neighbors.
            if small.kind == "retained_facet" or (small.kind == big.kind and len(small.faces) > 16):
                _, sm_i, sm_n = per_face_errors(
                    big.kind, big.params, feat.triangles[small.faces],
                    feat.face_normals[small.faces], feat.face_centroids[small.faces],
                )
                n_lim = cfg.plane_normal_budget_deg * 2.0 if big.kind == "plane" else 38.0
                if float(sm_i.max()) > cfg.fit_budget_mm * 3.0 or float(sm_n.max()) > n_lim:
                    return None

            # Only a passing result can enter this heap. Never use this
            # shortcut in decomposition, which needs even a failed fit's score.
            if (len(union_faces) >= 24 and not cfg.allow_elliptic
                    and big.kind in ("cylinder", "cone", "sphere")
                    and small.kind in ("plane", "cylinder", "cone", "sphere")
                    and _excludes_quadric(feat.triangles[union_faces],
                                           min(cfg.fit_budget_mm, cfg.vertex_budget_mm))):
                return None

            if (big.kind == "torus" and small.kind == "plane" and not cfg.allow_elliptic
                    and _excludes_torus(feat, big, small, min(cfg.fit_budget_mm, cfg.vertex_budget_mm),
                                        torus_bounds)
                    and _excludes_quadric(feat.triangles[union_faces],
                                           min(cfg.fit_budget_mm, cfg.vertex_budget_mm))):
                return None

            # Try refitting big.kind on union first (much faster than testing all 6 kinds!)
            if big.kind == small.kind == "plane":
                refit = merge_plane(union_faces)
            elif (big.kind in ("cylinder", "cone", "sphere", "torus")
                    and small.kind not in (big.kind, "retained_facet")):
                fn = feat.face_normals[union_faces]
                entry = _fit_cache_entry(feat, union_faces, fn, None, True)
                if big.kind not in entry:
                    shared = _Support(feat.triangles[union_faces], fn, feat.face_centroids[union_faces],
                                      feat.face_areas[union_faces], None)
                    shared.hints = _axis_hints_for_faces(feat, union_faces)
                    entry[big.kind] = _fit_candidate(big.kind, shared.tri, fn, shared.centers,
                                                     shared.areas, None, shared.hints, True, shared)
                refit = entry[big.kind]
            else:
                refit = _refit_same_kind(big.kind, feat, union_faces, irls=True)
            if accept_merged(refit):
                assert refit is not None
                score = refit.rms_error_mm + 0.0005 * PRIMITIVE_DOF[refit.kind]
                return score, refit

        # General fit only when kinds differ (same-kind already tested by _refit_same_kind!)
        if pa.kind != "retained_facet" and pb.kind != "retained_facet" and pa.kind != pb.kind:
            allow_t = pa.kind == "torus" or pb.kind == "torus"
            if (big.kind == "torus" and not cfg.allow_elliptic
                    and _excludes_quadric(feat.triangles[union_faces],
                                           min(cfg.fit_budget_mm, cfg.vertex_budget_mm))):
                # Torus already failed and all remaining candidates are quadrics.
                return None
            mfit, mok = _fit_faces(
                feat, union_faces, cfg, irls=True, allow_torus=allow_t,
                tested=(big.kind, refit), support=shared,
            )
            if mok and accept_merged(mfit):
                score = mfit.rms_error_mm + 0.0005 * PRIMITIVE_DOF[mfit.kind]
                return score, mfit
        return None

    heap: list[tuple[float, int, int, FitResult]] = []
    plane_fits = batch_planes(pair_min_ang)
    for a in range(n):
        for b in adj_map[a]:
            if a < b:
                res = test_merge(a, b)
                if res is not None:
                    heapq.heappush(heap, (res[0], a, b, res[1]))

    plane_fits.clear()
    # Use monotonic counter to avoid comparing FitResult on ties
    counter = 0
    heap2: list[tuple[float, int, int, int, FitResult]] = []
    for sc, a, b, fr in heap:
        counter += 1
        heapq.heappush(heap2, (sc, counter, a, b, fr))

    while heap2:
        _, _, a, b, fr = heapq.heappop(heap2)
        if not (active[a] and active[b]):
            continue
        # Growth is monotone. Every enlarged patch already reran test_merge
        # against each neighbor, so its new score (if valid) is in the heap.
        # In small planar fragments of spherical blends an old plane can span
        # many successive chords. Keep curved fits and their support intact.
        pa, pb = patches[a], patches[b]
        if (fr.face_count != len(pa.faces) + len(pb.faces)
                and fr.kind == pa.kind == pb.kind == "plane"
                and feat.neural_face_probs is not None):
            ids = np.concatenate((pa.faces, pb.faces))
            if (feat.face_areas[ids].mean() <= (10 * cfg.fit_budget_mm) ** 2
                    and feat.neural_face_probs[ids, 3].mean() > 0.8):
                continue
        # Merge b into a
        union_faces = np.concatenate((patches[a].faces, patches[b].faces))
        patches[a] = _ProxyPatch(faces=union_faces, kind=fr.kind, params=fr.params, fit=fr)
        active[b] = False
        face_pid[patches[b].faces] = a

        # Update adjacency
        nbrs_b = adj_map[b]
        adj_map[a].discard(b)
        for nb in nbrs_b:
            if nb == a or not active[nb]:
                continue
            adj_map[nb].discard(b)
            adj_map[nb].add(a)
            adj_map[a].add(nb)
            ka_nb = (a, nb) if a < nb else (nb, a)
            kb_nb = (b, nb) if b < nb else (nb, b)
            pair_min_ang[ka_nb] = min(
                pair_min_ang.get(ka_nb, 180.0), pair_min_ang.get(kb_nb, 180.0)
            )

        # Re-test merges for updated patch a
        neighbors = [b_pid for b_pid in sorted(adj_map[a]) if active[b_pid]]
        plane_fits = (batch_planes((a, nb) for nb in neighbors)
                      if fr.kind == "plane" and len(neighbors) >= 3 else {})
        for nb in neighbors:
            res = test_merge(a, nb)
            if res is not None:
                counter += 1
                u_p, v_p = (a, nb) if a < nb else (nb, a)
                heapq.heappush(heap2, (res[0], counter, u_p, v_p, res[1]))

    return [p for p, ok in zip(patches, active) if ok]


def _resolve_pinched_regions(
    feat: MeshFeatures,
    analytic_patches: list[_ProxyPatch],
    cfg: SegConfig,
) -> tuple[list[_ProxyPatch], list[np.ndarray], int]:
    """Eliminate figure-8 / pinched-vertex boundaries on all analytic regions.

    For any analytic region having a boundary vertex with boundary degree != 2
    (>=2 disconnected face-fans meeting at one vertex), performs a deterministic
    2-source dual-graph BFS split separating the fans until 0 pinches remain.
    Returns ``(clean_analytic_patches, demoted_face_arrays, n_splits)``.
    """
    clean: list[_ProxyPatch] = []
    demoted: list[np.ndarray] = []
    n_splits = 0
    faces_arr = feat.faces
    verts_arr = feat.vertices

    for patch in analytic_patches:
        if len(patch.faces) < 2:
            clean.append(patch)
            continue

        queue: deque[tuple[_ProxyPatch, int]] = deque([(patch, 0)])
        while queue:
            cur, depth = queue.popleft()
            k = len(cur.faces)
            if k < 2 or depth >= 12:
                clean.append(cur)
                continue

            # Map undirected mesh edges (u < v) -> local face indices in cur.faces
            edge_to_loc: dict[tuple[int, int], list[int]] = {}
            sub_tris = faces_arr[cur.faces]
            for loc_i in range(k):
                a, b, c = int(sub_tris[loc_i, 0]), int(sub_tris[loc_i, 1]), int(sub_tris[loc_i, 2])
                for u, v in ((a, b), (b, c), (c, a)):
                    ek = (u, v) if u < v else (v, u)
                    lst = edge_to_loc.get(ek)
                    if lst is None:
                        edge_to_loc[ek] = [loc_i]
                    else:
                        lst.append(loc_i)

            bdeg: dict[int, int] = {}
            for (u, v), lst in edge_to_loc.items():
                if len(lst) == 1:
                    bdeg[u] = bdeg.get(u, 0) + 1
                    bdeg[v] = bdeg.get(v, 0) + 1

            pinched_vs = [v for v, d in bdeg.items() if d != 2]
            if not pinched_vs:
                clean.append(cur)
                continue

            # Deterministic pose- & shuffle-invariant choice of pinched vertex
            c_patch = feat.face_centroids[cur.faces].mean(axis=0)
            pv = max(
                pinched_vs,
                key=lambda v: (bdeg[v], float(np.linalg.norm(verts_arr[v] - c_patch))),
            )

            # Group faces of cur incident to pv into edge-connected fans around pv
            inc_locs = [
                loc_i
                for loc_i in range(k)
                if pv in (
                    int(sub_tris[loc_i, 0]),
                    int(sub_tris[loc_i, 1]),
                    int(sub_tris[loc_i, 2]),
                )
            ]
            # Two incident faces belong to the same fan iff they share an edge incident to pv
            fan_adj: dict[int, list[int]] = {loc_i: [] for loc_i in inc_locs}
            for (u, v), lst in edge_to_loc.items():
                if (u == pv or v == pv) and len(lst) == 2:
                    a_i, b_i = lst[0], lst[1]
                    if a_i in fan_adj and b_i in fan_adj:
                        fan_adj[a_i].append(b_i)
                        fan_adj[b_i].append(a_i)

            seen_inc: set[int] = set()
            fans: list[list[int]] = []
            for start in inc_locs:
                if start in seen_inc:
                    continue
                seen_inc.add(start)
                fq: deque[int] = deque([start])
                fan = [start]
                while fq:
                    x = fq.popleft()
                    for nb in fan_adj[x]:
                        if nb not in seen_inc:
                            seen_inc.add(nb)
                            fq.append(nb)
                            fan.append(nb)
                fans.append(fan)

            if len(fans) < 2:
                clean.append(cur)
                continue

            # Sort fans deterministically by descending face count then area
            areas_cur = feat.face_areas[cur.faces]
            fans.sort(key=lambda fn: (-len(fn), -float(areas_cur[fn].sum())))

            # Build dual adjacency of cur.faces from edge_to_loc
            dual_adj: list[list[int]] = [[] for _ in range(k)]
            for lst in edge_to_loc.values():
                if len(lst) == 2:
                    a_i, b_i = lst[0], lst[1]
                    dual_adj[a_i].append(b_i)
                    dual_adj[b_i].append(a_i)

            # Simultaneous 2-source BFS separating fans[0] (label 0) from fans[1:] (label 1)
            lbl = np.full(k, -1, dtype=np.int32)
            bfs_q: deque[int] = deque()
            for loc_i in fans[0]:
                lbl[loc_i] = 0
                bfs_q.append(loc_i)
            for other_fan in fans[1:]:
                for loc_i in other_fan:
                    lbl[loc_i] = 1
                    bfs_q.append(loc_i)

            while bfs_q:
                x = bfs_q.popleft()
                lx = int(lbl[x])
                for nb in dual_adj[x]:
                    if lbl[nb] < 0:
                        lbl[nb] = lx
                        bfs_q.append(nb)

            n_splits += 1
            for side in (0, 1):
                side_glob = cur.faces[lbl == side]
                if len(side_glob) == 0:
                    continue
                for sub in _connected_subcomponents(feat, side_glob, edge_filter=~feat.is_sharp_barrier):
                    if cur.kind == "plane":
                        ev = evaluate_primitive(
                            cur.kind,
                            cur.params,
                            feat.triangles[sub],
                            feat.face_normals[sub],
                            feat.face_centroids[sub],
                            feat.face_areas[sub],
                        )
                        queue.append((_ProxyPatch(faces=sub, kind=cur.kind, params=cur.params, fit=ev), depth + 1))
                    else:
                        if len(sub) < cfg.min_curved_faces:
                            demoted.append(sub)
                        else:
                            ev = evaluate_primitive(
                                cur.kind,
                                cur.params,
                                feat.triangles[sub],
                                feat.face_normals[sub],
                                feat.face_centroids[sub],
                                feat.face_areas[sub],
                            )
                            queue.append((_ProxyPatch(faces=sub, kind=cur.kind, params=cur.params, fit=ev), depth + 1))

    return clean, demoted, n_splits


def _polish_analytic_boundaries(
    feat: MeshFeatures,
    analytic: list[_ProxyPatch],
    cfg: SegConfig,
) -> tuple[list[_ProxyPatch], int]:
    """Reassign unambiguous bleeding boundary faces to a strictly tighter adjacent analytic patch.

    Example: an exact planar triangle stolen by an adjacent torus/cylinder/cone causes
    a 0.0005 mm vertex conflict in B-Rep building even when 99.9% of the torus is 0.00001 mm exact.
    Deterministic, SO(3)+shuffle invariant, and strictly preserves connectivity & error budgets.
    """
    if len(analytic) < 2:
        return analytic, 0

    n_faces = len(feat.faces)
    patches = list(analytic)
    total_moved = 0
    v_lim = min(cfg.fit_budget_mm, cfg.vertex_budget_mm)

    for _pass in range(3):
        face_to_p = np.full(n_faces, -1, dtype=np.int32)
        for pid, p in enumerate(patches):
            face_to_p[p.faces] = pid

        e = feat.dual_edges
        p0 = face_to_p[e[:, 0]]
        p1 = face_to_p[e[:, 1]]
        bnd = (p0 >= 0) & (p1 >= 0) & (p0 != p1)
        if not np.any(bnd):
            break

        # Map donor_pid -> {face_id: set(neighbor_pids)}
        donor_bnd: dict[int, dict[int, set[int]]] = {}
        ef0 = e[bnd, 0]
        ef1 = e[bnd, 1]
        ep0 = p0[bnd]
        ep1 = p1[bnd]
        for f0_i, f1_i, a_i, b_i in zip(ef0.tolist(), ef1.tolist(), ep0.tolist(), ep1.tolist()):
            donor_bnd.setdefault(a_i, {}).setdefault(f0_i, set()).add(b_i)
            donor_bnd.setdefault(b_i, {}).setdefault(f1_i, set()).add(a_i)

        # Deterministic pose-invariant donor order
        donor_order = sorted(
            donor_bnd.keys(),
            key=lambda pid: (
                -float(feat.face_areas[patches[pid].faces].sum()),
                -len(patches[pid].faces),
                patches[pid].kind,
            ),
        )

        # Proposed moves: (face_id, donor_pid, recv_pid)
        proposed_out: dict[int, list[tuple[int, int]]] = {}
        for a_pid in donor_order:
            pA = patches[a_pid]
            if pA.fit is None or pA.fit.max_vertex_error_mm <= 1e-4:
                continue
            f_map = donor_bnd[a_pid]
            b_faces = np.array(sorted(f_map.keys()), dtype=np.int32)
            mv_A, _, ne_A = per_face_errors(
                pA.kind,
                pA.params,
                feat.triangles[b_faces],
                feat.face_normals[b_faces],
                feat.face_centroids[b_faces],
            )
            suspect_idx = np.flatnonzero(mv_A > 1e-4)
            if len(suspect_idx) == 0:
                continue
            # Most boundary proposals lie far outside the receiver's
            # vertex tolerance. Screen by receiver in batches, then compare
            # surviving proposals in the original donor/neighbor order.
            receivers: dict[int, list[int]] = {}
            for f_id in b_faces[suspect_idx].tolist():
                for b_pid in f_map[f_id]:
                    if patches[b_pid].fit is not None:
                        receivers.setdefault(b_pid, []).append(f_id)
            excluded = set()
            for b_pid, incoming in receivers.items():
                recv = patches[b_pid]
                if len(incoming) < 3 or recv.kind == "elliptic_extrusion":
                    continue
                dist = signed_distance_points(recv.kind, recv.params, feat.triangles[incoming])
                # The exact acceptance test below requires <= 0.0005 mm.
                for ix in np.flatnonzero(np.abs(dist).max(axis=1) > 0.001):
                    excluded.add((incoming[ix], b_pid))

            for si in suspect_idx.tolist():
                f_id = int(b_faces[si])
                va = float(mv_A[si])
                na = float(ne_A[si])
                tri_1 = feat.triangles[f_id : f_id + 1]
                fn_1 = feat.face_normals[f_id : f_id + 1]
                fc_1 = feat.face_centroids[f_id : f_id + 1]
                best_b: tuple[tuple[float, int, float, int], int] | None = None
                for b_pid in f_map[f_id]:
                    pB = patches[b_pid]
                    if pB.fit is None or (f_id, b_pid) in excluded:
                        continue
                    if _outside_vertex_limit(pB.kind, pB.params, tri_1, .0005):
                        continue
                    mv_B, mi_B, ne_B = per_face_errors(
                        pB.kind, pB.params, tri_1, fn_1, fc_1
                    )
                    vb = float(mv_B[0])
                    ib = float(mi_B[0])
                    nb = float(ne_B[0])
                    n_lim_b = (
                        cfg.plane_normal_budget_deg
                        if pB.kind == "plane"
                        else cfg.curved_normal_budget_deg
                    )
                    i_lim_b = v_lim if pB.kind == "plane" else cfg.fit_budget_mm
                    if (
                        vb <= 0.25 * va
                        and vb <= 0.0005
                        and ib <= i_lim_b
                        and nb <= min(n_lim_b, 0.5 * na + 0.5)
                    ):
                        key = (
                            round(vb, 7),
                            PRIMITIVE_DOF[pB.kind],
                            -pB.fit.area_mm2,
                            -len(pB.faces),
                        )
                        if best_b is None or key < best_b[0]:
                            best_b = (key, b_pid)
                if best_b is not None:
                    proposed_out.setdefault(a_pid, []).append((f_id, best_b[1]))

        if not proposed_out:
            break

        # Validate donor connectivity & minimum size before committing moves
        accepted_in: dict[int, list[tuple[int, int]]] = {}
        accepted_out: dict[int, set[int]] = {}
        for a_pid, moves in proposed_out.items():
            pA = patches[a_pid]
            min_f = cfg.min_curved_faces if pA.kind != "plane" else 1
            out_set = {f for f, _ in moves}
            if len(pA.faces) - len(out_set) < min_f:
                continue
            rem = np.array([int(f) for f in pA.faces if int(f) not in out_set], dtype=np.int32)
            if len(_connected_subcomponents(feat, rem, edge_filter=None)) != 1:
                continue
            accepted_out[a_pid] = out_set
            for f_id, b_pid in moves:
                accepted_in.setdefault(b_pid, []).append((f_id, a_pid))

        # Validate receiver moves per-face (never drop a clean move because another
        # incoming face to the same receiver failed connectivity or strict budget!)
        accepted_moves: list[tuple[int, int, int]] = []  # (face_id, donor_pid, recv_pid)
        for b_pid, in_pairs in accepted_in.items():
            pB = patches[b_pid]
            out_b = accepted_out.get(b_pid, set())
            cur_b = (
                np.array([int(f) for f in pB.faces if int(f) not in out_b], dtype=np.int32)
                if out_b
                else pB.faces
            )
            # Fast path: try full batch first
            all_in = np.array([f for f, _ in in_pairs], dtype=np.int32)
            cand_all = np.unique(np.concatenate([cur_b, all_in])).astype(np.int32)
            if len(_connected_subcomponents(feat, cand_all, edge_filter=None)) == 1:
                ev_b = evaluate_primitive(
                    pB.kind,
                    pB.params,
                    feat.triangles[cand_all],
                    feat.face_normals[cand_all],
                    feat.face_centroids[cand_all],
                    feat.face_areas[cand_all],
                )
                if _passes_strict(ev_b, cfg):
                    for f_id, a_pid in in_pairs:
                        accepted_moves.append((f_id, a_pid, b_pid))
                    continue
            # Fallback: accept individually valid incoming faces one-by-one
            work_b = cur_b
            for f_id, a_pid in in_pairs:
                cand_1 = np.unique(np.append(work_b, np.int32(f_id))).astype(np.int32)
                if len(_connected_subcomponents(feat, cand_1, edge_filter=None)) != 1:
                    continue
                ev_1 = evaluate_primitive(
                    pB.kind,
                    pB.params,
                    feat.triangles[cand_1],
                    feat.face_normals[cand_1],
                    feat.face_centroids[cand_1],
                    feat.face_areas[cand_1],
                )
                if _passes_strict(ev_1, cfg):
                    work_b = cand_1
                    accepted_moves.append((f_id, a_pid, b_pid))

        # Re-verify each donor's surviving outgoing set preserves connectivity
        by_donor: dict[int, list[tuple[int, int]]] = {}
        for f_id, a_pid, b_pid in accepted_moves:
            by_donor.setdefault(a_pid, []).append((f_id, b_pid))

        pass_moved = 0
        final_out: dict[int, set[int]] = {}
        recv_add: dict[int, list[int]] = {}
        for a_pid, mv_list in by_donor.items():
            out_set = {f for f, _ in mv_list}
            rem = np.array([int(f) for f in patches[a_pid].faces if int(f) not in out_set], dtype=np.int32)
            min_f = cfg.min_curved_faces if patches[a_pid].kind != "plane" else 1
            if len(rem) < min_f or len(_connected_subcomponents(feat, rem, edge_filter=None)) != 1:
                continue
            final_out[a_pid] = out_set
            pass_moved += len(out_set)
            for f_id, b_pid in mv_list:
                recv_add.setdefault(b_pid, []).append(f_id)

        if pass_moved == 0:
            break

        touched = set(final_out.keys()) | set(recv_add.keys())
        for pid in touched:
            p = patches[pid]
            out_s = final_out.get(pid, set())
            add_l = recv_add.get(pid, [])
            cur = np.array([int(f) for f in p.faces if int(f) not in out_s], dtype=np.int32) if out_s else p.faces
            if add_l:
                cur = np.unique(np.concatenate([cur, np.array(add_l, dtype=np.int32)])).astype(np.int32)
            ev = evaluate_primitive(
                p.kind,
                p.params,
                feat.triangles[cur],
                feat.face_normals[cur],
                feat.face_centroids[cur],
                feat.face_areas[cur],
            )
            best_params, best_fit = p.params, ev
            # If a curved donor shed bleeding boundary tris, check if refitting tightens verr further
            if out_s and p.kind != "plane":
                rf = _refit_same_kind(p.kind, feat, cur, irls=True)
                if (
                    rf is not None
                    and _passes_strict(rf, cfg)
                    and rf.max_vertex_error_mm < ev.max_vertex_error_mm - 1e-6
                ):
                    best_params, best_fit = rf.params, rf
            patches[pid] = _ProxyPatch(
                faces=cur, kind=p.kind, params=best_params, fit=best_fit
            )

        total_moved += pass_moved

    return patches, total_moved


def _joint_refit_same_surface_clusters(
    feat: MeshFeatures,
    analytic: list[_ProxyPatch],
    cfg: SegConfig,
) -> tuple[list[_ProxyPatch], int, int]:
    """Pure-geometry cross-gap same-surface parameter clustering & joint refit.

    When notches, slots, or ribs split ONE true analytic {sphere, cylinder, cone, torus}
    into multiple disconnected regions with matching geometric support, jointly refits
    their combined triangles and assigns identical shared mathematical parameters while
    keeping topological region_ids distinct and strictly verifying every fragment's budget.
    """
    patches = list(analytic)
    clusters_unified = 0
    regions_unified = 0

    cos_1_0 = math.cos(math.radians(1.0))
    cos_1_5 = math.cos(math.radians(1.5))
    cos_2_0 = math.cos(math.radians(2.0))

    for kind in ("sphere", "cylinder", "cone", "torus"):
        idxs = [i for i, p in enumerate(patches) if p.kind == kind and p.fit is not None]
        if len(idxs) < 2:
            continue

        # Canonical pose- & shuffle-invariant ordering
        idxs.sort(
            key=lambda i: (
                -patches[i].fit.area_mm2,  # type: ignore[union-attr]
                -len(patches[i].faces),
                round(patches[i].fit.rms_error_mm, 8),  # type: ignore[union-attr]
            )
        )

        # Precompute compact geometric descriptors
        descs: list[dict[str, Any]] = []
        for idx in idxs:
            p = patches[idx]
            pr = p.params
            fa = feat.face_areas[p.faces]
            w_sum = max(float(fa.sum()), 1e-12)
            c_bar = np.sum(feat.face_centroids[p.faces] * fa[:, None], axis=0) / w_sum
            verts = feat.triangles[p.faces].reshape(-1, 3)
            diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))) if len(verts) else 1.0
            d: dict[str, Any] = {
                "idx": idx,
                "outward": bool(pr.get("outward", True)),
                "c_bar": c_bar,
                "diag": diag,
                "params": pr,
            }
            if "axis" in pr:
                ax = np.asarray(pr["axis"], dtype=np.float64)
                ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
                d["axis"] = ax
            if "center" in pr:
                d["center"] = np.asarray(pr["center"], dtype=np.float64)
            if "origin" in pr:
                d["origin"] = np.asarray(pr["origin"], dtype=np.float64)
            descs.append(d)

        def _compatible(di: dict[str, Any], dj: dict[str, Any]) -> bool:
            if di["outward"] != dj["outward"]:
                return False
            pi, pj = di["params"], dj["params"]
            if kind == "sphere":
                dc = float(np.linalg.norm(di["center"] - dj["center"]))
                dr = abs(float(pi["radius"]) - float(pj["radius"]))
                return dc <= 0.06 and dr <= 0.04
            if kind == "cylinder":
                ai, aj = di["axis"], dj["axis"]
                if abs(float(np.dot(ai, aj))) < cos_1_0:
                    return False
                if abs(float(pi["radius"]) - float(pj["radius"])) > 0.04:
                    return False
                # Perpendicular axis offset evaluated at both region centroids
                do_i = dj["c_bar"] - di["origin"]
                p_j_to_i = float(np.linalg.norm(do_i - float(np.dot(do_i, ai)) * ai))
                # Distance of dj's axis line at dj's centroid to di's axis line
                q_j = dj["origin"] + float(np.dot(dj["c_bar"] - dj["origin"], aj)) * aj
                dq = q_j - di["origin"]
                d_perp1 = float(np.linalg.norm(dq - float(np.dot(dq, ai)) * ai))
                q_i = di["origin"] + float(np.dot(di["c_bar"] - di["origin"], ai)) * ai
                dq2 = q_i - dj["origin"]
                d_perp2 = float(np.linalg.norm(dq2 - float(np.dot(dq2, aj)) * aj))
                return max(d_perp1, d_perp2) <= 0.06 and p_j_to_i <= float(pi["radius"]) + 0.08
            if kind == "cone":
                ai, aj = di["axis"], dj["axis"]
                if float(np.dot(ai, aj)) < cos_1_0:
                    return False
                if abs(math.degrees(float(pi["half_angle"]) - float(pj["half_angle"]))) > 1.0:
                    return False
                # Mutual centroid-to-cone signed distance (well-conditioned even for shallow draft cones!)
                sd_ji = abs(float(signed_distance_points("cone", pi, dj["c_bar"][None, :])[0]))
                sd_ij = abs(float(signed_distance_points("cone", pj, di["c_bar"][None, :])[0]))
                return max(sd_ji, sd_ij) <= 0.04
            if kind == "torus":
                ai, aj = di["axis"], dj["axis"]
                if abs(float(np.dot(ai, aj))) < cos_2_0:
                    return False
                dc = float(np.linalg.norm(di["center"] - dj["center"]))
                dR = abs(float(pi["major_radius"]) - float(pj["major_radius"]))
                dr = abs(float(pi["minor_radius"]) - float(pj["minor_radius"]))
                return dc <= 0.12 and dR <= 0.08 and dr <= 0.08
            return False

        n = len(descs)
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        compat_adj: list[set[int]] = [set() for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if _compatible(descs[i], descs[j]):
                    compat_adj[i].add(j)
                    compat_adj[j].add(i)
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[rj] = ri

        comps: dict[int, list[int]] = {}
        for i in range(n):
            comps.setdefault(_find(i), []).append(i)

        def _try_joint_group(
            local_ids: list[int],
        ) -> tuple[dict[str, Any], dict[int, FitResult]] | None:
            union_faces = np.concatenate(
                [patches[descs[li]["idx"]].faces for li in local_ids]
            ).astype(np.int32)
            joint = _refit_same_kind(kind, feat, union_faces, irls=True)
            if joint is None:
                return None
            if kind == "torus":
                maj_r = float(joint.params["major_radius"])
                min_r = float(joint.params["minor_radius"])
                if maj_r < min_r * 1.08 - 1e-12 or (maj_r - min_r) < 0.05 - 1e-12:
                    return None
            evals: dict[int, FitResult] = {}
            for li in local_ids:
                p_idx = descs[li]["idx"]
                p_cur = patches[p_idx]
                assert p_cur.fit is not None
                f_arr = p_cur.faces
                ev = evaluate_primitive(
                    kind,
                    joint.params,
                    feat.triangles[f_arr],
                    feat.face_normals[f_arr],
                    feat.face_centroids[f_arr],
                    feat.face_areas[f_arr],
                )
                if not _passes_strict(ev, cfg):
                    return None
                if kind == "sphere" and float(joint.params["radius"]) > 12.0 * max(descs[li]["diag"], 1e-6):
                    return None
                # Strict no-regression guard on EVERY fragment
                if ev.max_vertex_error_mm > max(
                    p_cur.fit.max_vertex_error_mm + 0.0004,
                    1.25 * p_cur.fit.max_vertex_error_mm,
                ):
                    return None
                if ev.rms_error_mm > max(
                    p_cur.fit.rms_error_mm + 0.00025,
                    1.25 * p_cur.fit.rms_error_mm,
                ):
                    return None
                evals[p_idx] = ev
            return joint.params, evals

        for comp in comps.values():
            if len(comp) < 2:
                continue
            res_all = _try_joint_group(comp)
            if res_all is not None:
                shared_params, evals = res_all
                for p_idx, ev in evals.items():
                    p_old = patches[p_idx]
                    patches[p_idx] = _ProxyPatch(
                        faces=p_old.faces,
                        kind=kind,
                        params=dict(shared_params),
                        fit=ev,
                    )
                clusters_unified += 1
                regions_unified += len(comp)
                continue

            if len(comp) >= 3:
                # Greedy maximal-consistent sub-clustering in canonical pose-invariant order
                remaining = list(comp)
                while len(remaining) >= 2:
                    seed = remaining.pop(0)
                    group = [seed]
                    best_res: tuple[dict[str, Any], dict[int, FitResult]] | None = None
                    for cand in list(remaining):
                        if not any(cand in compat_adj[m] for m in group):
                            continue
                        trial = _try_joint_group(group + [cand])
                        if trial is not None:
                            group.append(cand)
                            best_res = trial
                            remaining.remove(cand)
                    if len(group) >= 2 and best_res is not None:
                        shared_params, evals = best_res
                        for p_idx, ev in evals.items():
                            p_old = patches[p_idx]
                            patches[p_idx] = _ProxyPatch(
                                faces=p_old.faces,
                                kind=kind,
                                params=dict(shared_params),
                                fit=ev,
                            )
                        clusters_unified += 1
                        regions_unified += len(group)

    return patches, clusters_unified, regions_unified


def _recover_planar_pairs(
    feat: MeshFeatures, rc: np.ndarray, cfg: SegConfig, *, max_width: int = 2
) -> tuple[list[_ProxyPatch], np.ndarray]:
    """Pack near-coplanar runs on a long, open, single-row strip.

    Each run of w triangles saves w-1 internal diagonals without locking
    interior vertices. Never carve a strip out of a multi-row component.
    """
    if len(rc) < max(8, 4 * cfg.min_split_faces) or min(cfg.vertex_budget_mm, cfg.fit_budget_mm) <= 0:
        return [], rc

    # rc is connected across non-sharp edges. A tree of maximum degree
    # two is a path, excluding cycles, branches and multi-row patches.
    u, v, edges, _ = _subgraph_edges(feat, rc)
    if len(u) != len(rc) - 1 or np.bincount(np.concatenate((u, v))).max() > 2:
        return [], rc

    # Walk the strip from the larger end triangle. A shortest path over
    # cut positions trades one planar face against leaving triangles intact.
    adj = _build_local_adj(len(rc), u, v, edges)
    ends = np.flatnonzero(np.bincount(np.r_[u, v]) == 1)
    cur = int(ends[np.argmax(feat.face_areas[rc[ends]])])
    path, cuts = [], []
    prev = -1
    while cur >= 0:
        path.append(rc[cur])
        prev, (cur, eid) = cur, next(
            ((nb, eid) for nb, eid in adj[cur] if nb != prev), (-1, -1)
        )
        if cur >= 0:
            cuts.append(eid)
    chain = np.asarray(path, dtype=np.int32)
    blocked = feat.is_neural_barrier[cuts] | (
        feat.dihedral_deg[cuts] >= min(3., cfg.protected_edge_deg)
    )
    limit = min(0.003, cfg.vertex_budget_mm, cfg.fit_budget_mm)
    n = len(chain)
    cost = np.zeros(n + 1)
    previous: list[_ProxyPatch | None] = [None] * (n + 1)
    pairs = {}
    if n >= 32 and max_width >= 2:
        open_run = ~blocked
        for width in range(2, min(n, max_width) + 1):
            if width > 2:
                open_run = open_run[:-1] & ~blocked[width-2:]
            starts = np.flatnonzero(open_run)
            for begin in range(0, len(starts), 512):
                group = starts[begin:begin+512]
                ids = chain[group[:, None] + np.arange(width)]
                area = feat.face_areas[ids]
                if np.all(area > 0):
                    results = _fit_plane_batch(feat.triangles[ids], feat.face_normals[ids],
                                               feat.face_centroids[ids], area, irls=False)
                    pairs.update(((start, width), fit)
                                 for start, fit in zip(group.tolist(), results))
    for stop in range(1, n + 1):
        cost[stop] = cost[stop - 1] + 1.
        for start in range(stop - 2, max(-1, stop - max_width - 1), -1):
            if blocked[start]:
                break
            ids = chain[start:stop]
            fit = pairs.get((start, stop - start))
            if fit is None:
                fit = _refit_same_kind("plane", feat, ids, irls=False)
            if (fit is None or fit.max_vertex_error_mm > limit
                    or fit.max_normal_error_deg > 2. or not _passes_strict(fit, cfg)):
                continue
            trial = cost[start] + 1. + 0.5 * (fit.max_vertex_error_mm / limit) ** 2
            if trial < cost[stop]:
                cost[stop] = trial
                previous[stop] = _ProxyPatch(ids, "plane", fit.params, fit)
    patches, left = [], []
    while n:
        part = previous[n]
        if part is None:
            left.append(chain[n - 1])
            n -= 1
        else:
            patches.append(part)
            n -= len(part.faces)
    return patches, np.sort(np.asarray(left, dtype=np.int32))


def _enforce_strict_budget_and_finalize(
    feat: MeshFeatures,
    patches: list[_ProxyPatch],
    cfg: SegConfig,
    source_path: str,
    source_sha256: str,
    elapsed_sec: float,
    used_neural_priors: bool,
) -> SegmentationResult:
    """Strictly enforce fit_budget_mm, peel/demote any violators, build frozen output."""
    n_faces = len(feat.faces)
    analytic_patches: list[_ProxyPatch] = []
    retained_list: list[np.ndarray] = []

    for p in patches:
        if p.kind == "retained_facet" or len(p.faces) == 0:
            if len(p.faces) > 0:
                retained_list.append(p.faces)
            continue

        # Re-evaluate strictly
        ev = evaluate_primitive(
            p.kind,
            p.params,
            feat.triangles[p.faces],
            feat.face_normals[p.faces],
            feat.face_centroids[p.faces],
            feat.face_areas[p.faces],
        )
        if _passes_strict(ev, cfg):
            analytic_patches.append(
                _ProxyPatch(faces=p.faces, kind=p.kind, params=p.params, fit=ev)
            )
            continue

        # Peel violating triangles (BOTH vertex budget and interior budget!) and refit core
        max_v, max_i, n_err = per_face_errors(
            p.kind,
            p.params,
            feat.triangles[p.faces],
            feat.face_normals[p.faces],
            feat.face_centroids[p.faces],
        )
        n_lim = (
            cfg.plane_normal_budget_deg
            if p.kind == "plane"
            else cfg.curved_normal_budget_deg
        )
        v_lim = min(cfg.fit_budget_mm, cfg.vertex_budget_mm)
        i_sag = max(cfg.fit_budget_mm, cfg.sagitta_budget_mm)
        keep_m = (
            (max_v <= v_lim)
            & ((max_i <= cfg.fit_budget_mm) | ((max_v <= 0.0015) & (max_i <= i_sag)))
            & (n_err <= n_lim)
        )
        kept = p.faces[keep_m]
        dropped = p.faces[~keep_m]
        if len(dropped) > 0:
            retained_list.append(dropped)
        min_f = 1 if p.kind == "plane" else cfg.min_curved_faces
        if len(kept) >= min_f:
            for sub in _connected_subcomponents(feat, kept, edge_filter=~feat.is_sharp_barrier):
                if len(sub) < min_f:
                    retained_list.append(sub)
                    continue
                refit = _refit_same_kind(p.kind, feat, sub, irls=True)
                if _passes_strict(refit, cfg):
                    assert refit is not None
                    analytic_patches.append(
                        _ProxyPatch(faces=sub, kind=refit.kind, params=refit.params, fit=refit)
                    )
                else:
                    # Try original params on sub
                    ev_sub = evaluate_primitive(
                        p.kind,
                        p.params,
                        feat.triangles[sub],
                        feat.face_normals[sub],
                        feat.face_centroids[sub],
                        feat.face_areas[sub],
                    )
                    if _passes_strict(ev_sub, cfg):
                        analytic_patches.append(
                            _ProxyPatch(faces=sub, kind=p.kind, params=p.params, fit=ev_sub)
                        )
                    else:
                        retained_list.append(sub)
        elif len(kept) > 0:
            retained_list.append(kept)

    # Rescue any retained triangles that fit cleanly into an adjacent analytic patch!
    if retained_list and analytic_patches:
        ret_all = np.unique(np.concatenate(retained_list)).astype(np.int32)
        face_pid = np.full(n_faces, -1, dtype=np.int32)
        for pid, ap in enumerate(analytic_patches):
            face_pid[ap.faces] = pid

        rescued_into: dict[int, list[int]] = {}
        still_retained: list[int] = []
        for f in ret_all:
            fi = int(f)
            s, e_end = int(feat.adj_indptr[fi]), int(feat.adj_indptr[fi + 1])
            cand_pids: set[int] = set()
            for j in range(s, e_end):
                nb = int(feat.adj_neighbors[j])
                eid = int(feat.adj_edge_ids[j])
                if feat.is_sharp_barrier[eid]:
                    continue
                npid = int(face_pid[nb])
                if npid >= 0:
                    cand_pids.add(npid)
            best_pid = -1
            best_err = cfg.fit_budget_mm
            tri_1 = feat.triangles[fi : fi + 1]
            fn_1 = feat.face_normals[fi : fi + 1]
            fc_1 = feat.face_centroids[fi : fi + 1]
            v_lim = min(cfg.fit_budget_mm, cfg.vertex_budget_mm)
            for cpid in cand_pids:
                ap = analytic_patches[cpid]
                if _outside_vertex_limit(ap.kind, ap.params, tri_1, v_lim):
                    continue
                mv, mi, ne = per_face_errors(ap.kind, ap.params, tri_1, fn_1, fc_1)
                n_lim = (
                    cfg.plane_normal_budget_deg
                    if ap.kind == "plane"
                    else cfg.curved_normal_budget_deg
                )
                if float(mv[0]) <= v_lim and float(mi[0]) <= best_err and float(ne[0]) <= n_lim:
                    best_err = float(mi[0])
                    best_pid = cpid
            if best_pid >= 0:
                rescued_into.setdefault(best_pid, []).append(fi)
                face_pid[fi] = best_pid
            else:
                still_retained.append(fi)

        for pid, added in rescued_into.items():
            ap = analytic_patches[pid]
            new_faces = np.sort(np.concatenate((ap.faces, np.array(added, dtype=np.int32))))
            ev = evaluate_primitive(
                ap.kind,
                ap.params,
                feat.triangles[new_faces],
                feat.face_normals[new_faces],
                feat.face_centroids[new_faces],
                feat.face_areas[new_faces],
            )
            if _passes_strict(ev, cfg):
                analytic_patches[pid] = _ProxyPatch(
                    faces=new_faces, kind=ap.kind, params=ap.params, fit=ev
                )
            else:
                still_retained.extend(added)

        retained_faces = np.array(sorted(set(still_retained)), dtype=np.int32)
    elif retained_list:
        retained_faces = np.unique(np.concatenate(retained_list)).astype(np.int32)
    else:
        retained_faces = np.empty(0, dtype=np.int32)

    # Rescue clean analytic components peeled out into retained_faces!
    # Require genuine flatness for rescued planes so curved boundary slivers
    # don't turn into hundreds of tiny pseudo-planar regions.
    final_analytic: list[_ProxyPatch] = list(analytic_patches)
    still_retained_comps: list[np.ndarray] = []
    if len(retained_faces) > 0:
        for rc in _connected_subcomponents(feat, retained_faces, edge_filter=~feat.is_sharp_barrier):
            if len(rc) >= 4 or (len(rc) >= 2 and float(feat.face_areas[rc].sum()) >= 0.5):
                rfit, rok = _fit_faces(feat, rc, cfg, irls=True, allow_torus=(len(rc) >= 24))
                if rok:
                    if rfit.kind == "plane":
                        if (
                            rfit.max_normal_error_deg <= 1.2
                            and rfit.max_vertex_error_mm <= min(0.0015, 0.5 * cfg.vertex_budget_mm)
                        ):
                            final_analytic.append(
                                _ProxyPatch(faces=rc, kind="plane", params=rfit.params, fit=rfit)
                            )
                            continue
                    elif len(rc) >= cfg.min_curved_faces:
                        final_analytic.append(
                            _ProxyPatch(faces=rc, kind=rfit.kind, params=rfit.params, fit=rfit)
                        )
                        continue
            pairs, remainder = _recover_planar_pairs(feat, rc, cfg, max_width=6)
            final_analytic.extend(pairs)
            if len(remainder):
                still_retained_comps.append(remainder)

    # Polish bleeding analytic boundary faces (e.g., exact planar triangle stolen by an
    # adjacent curved torus/cylinder/cone) before pinch resolution.
    boundary_faces_polished = 0
    if cfg.polish_boundaries and final_analytic:
        final_analytic, boundary_faces_polished = _polish_analytic_boundaries(
            feat, final_analytic, cfg
        )

    # Resolve any figure-8 / pinched-vertex analytic boundaries (guarantees 0 pinches!)
    pinches_resolved = 0
    if cfg.resolve_pinches and final_analytic:
        final_analytic, pinch_demoted, pinches_resolved = _resolve_pinched_regions(
            feat, final_analytic, cfg
        )
        if pinch_demoted:
            still_retained_comps.extend(pinch_demoted)

    # Pure-geometry cross-gap same-surface parameter clustering & joint refit:
    # unifies identical underlying {sphere, cylinder, cone, torus} fragments split by notches/ribs
    # while keeping topological region_ids distinct and strictly preserving all error budgets!
    cross_gap_clusters_unified = 0
    cross_gap_regions_unified = 0
    if cfg.unify_cross_gap_surfaces and len(final_analytic) >= 2:
        final_analytic, cross_gap_clusters_unified, cross_gap_regions_unified = (
            _joint_refit_same_surface_clusters(feat, final_analytic, cfg)
        )

    final_patches: list[_ProxyPatch] = list(final_analytic)
    if still_retained_comps:
        rem_all = np.unique(np.concatenate(still_retained_comps)).astype(np.int32)
        for rc in _connected_subcomponents(feat, rem_all, edge_filter=None):
            final_patches.append(
                _ProxyPatch(faces=rc, kind="retained_facet", params={}, fit=None)
            )

    # Sort patches deterministically (pose & triangle-shuffle invariant: analytic first, then descending area)
    final_patches.sort(
        key=lambda p: (
            1 if p.kind == "retained_facet" else 0,
            -float(feat.face_areas[p.faces].sum()),
            -len(p.faces),
            p.kind,
        )
    )

    face_region_ids = np.full(n_faces, -1, dtype=np.int32)
    regions: list[RegionSpec] = []
    for rid, p in enumerate(final_patches):
        face_region_ids[p.faces] = rid
        area = float(feat.face_areas[p.faces].sum())
        if p.kind == "retained_facet":
            regions.append(
                RegionSpec(
                    region_id=rid,
                    kind="retained_facet",
                    params={},
                    area_mm2=area,
                    max_vertex_error_mm=0.0,
                    max_interior_error_mm=0.0,
                    rms_error_mm=0.0,
                    max_normal_error_deg=0.0,
                    face_count=len(p.faces),
                    face_indices=p.faces.astype(np.int32),
                )
            )
        else:
            assert p.fit is not None
            regions.append(
                RegionSpec(
                    region_id=rid,
                    kind=p.kind,
                    params=p.params,
                    area_mm2=area,
                    max_vertex_error_mm=p.fit.max_vertex_error_mm,
                    max_interior_error_mm=p.fit.max_interior_error_mm,
                    rms_error_mm=p.fit.rms_error_mm,
                    max_normal_error_deg=p.fit.max_normal_error_deg,
                    face_count=len(p.faces),
                    face_indices=p.faces.astype(np.int32),
                )
            )

    # Sanity check: ensure every single triangle is assigned
    unassigned = np.flatnonzero(face_region_ids < 0)
    if len(unassigned) > 0:
        rid = len(regions)
        face_region_ids[unassigned] = rid
        regions.append(
            RegionSpec(
                region_id=rid,
                kind="retained_facet",
                params={},
                area_mm2=float(feat.face_areas[unassigned].sum()),
                max_vertex_error_mm=0.0,
                max_interior_error_mm=0.0,
                rms_error_mm=0.0,
                max_normal_error_deg=0.0,
                face_count=len(unassigned),
                face_indices=unassigned.astype(np.int32),
            )
        )

    # Build protected sharp edges: all boundary edges with dihedral >= protected_edge_deg
    # OR separating two plane regions with dihedral >= 3.0 deg
    e = feat.dual_edges
    r0 = face_region_ids[e[:, 0]]
    r1 = face_region_ids[e[:, 1]]
    is_boundary = r0 != r1
    kinds_arr = np.array([r.kind == "plane" for r in regions], dtype=bool)
    both_plane = kinds_arr[r0] & kinds_arr[r1]
    is_prot = is_boundary & (
        (feat.dihedral_deg >= cfg.protected_edge_deg)
        | (both_plane & (feat.dihedral_deg >= 3.0))
    )
    protected_edges = (
        feat.shared_edge_verts[is_prot].astype(np.int32)
        if np.any(is_prot)
        else np.empty((0, 2), dtype=np.int32)
    )
    if len(protected_edges) > 0:
        # Sort canonically for deterministic output
        order_pe = np.lexsort((protected_edges[:, 1], protected_edges[:, 0]))
        protected_edges = protected_edges[order_pe]

    adjacencies = compute_adjacencies(
        feat.vertices,
        feat.faces,
        face_region_ids,
        protected_edges,
        face_normals=feat.face_normals,
        sharp_angle_deg=cfg.protected_edge_deg,
        _topology=(feat.dual_edges, feat.shared_edge_verts),
    )

    result = SegmentationResult(
        schema_version=SCHEMA_VERSION,
        source_path=source_path,
        source_sha256=source_sha256,
        tolerance_mm=cfg.tolerance_mm,
        fit_budget_mm=cfg.fit_budget_mm,
        vertices=feat.vertices,
        faces=feat.faces,
        face_region_ids=face_region_ids,
        protected_edges=protected_edges,
        regions=regions,
        adjacencies=adjacencies,
        metadata={
            "faces_sha256": sha256_faces(feat.faces),
            "runtime_sec": round(elapsed_sec, 4),
            "num_smooth_ccs": feat.num_smooth_ccs,
            "used_neural_priors": bool(used_neural_priors),
            "vertex_budget_mm": cfg.vertex_budget_mm,
            "pinches_resolved": int(pinches_resolved),
            "boundary_faces_polished": int(boundary_faces_polished),
            "cross_gap_clusters_unified": int(cross_gap_clusters_unified),
            "cross_gap_regions_unified": int(cross_gap_regions_unified),
            "sharp_barrier_deg": cfg.sharp_barrier_deg,
            "protected_edge_deg": cfg.protected_edge_deg,
        },
    )
    result.validate()
    return result


def _anchored_fillet(
    feat: MeshFeatures, rc: np.ndarray, cfg: SegConfig
) -> _ProxyPatch | None:
    """Try a dense end of a small residual, with a short cut to existing seams.

    Project along the long principal axis. Charge eight faces per new trim
    vertex (four times its maximum local collapse saving), and require at
    least half the input to survive this charge. Reject holes and pinches.
    """
    if (len(rc) < max(64, 6 * cfg.min_split_faces)
            or feat.face_areas[rc].sum() >= 2 * cfg.min_curved_area_mm2):
        return None
    u, v, eids, _ = _subgraph_edges(feat, rc)
    if feat.is_neural_barrier[eids].any():
        return None
    exterior = np.isin(feat.dual_edges, rc).sum(axis=1) == 1
    fixed = np.unique(feat.shared_edge_verts[exterior])
    ctr = feat.face_centroids[rc]
    _, _, axes = np.linalg.svd(ctr - ctr.mean(axis=0), full_matrices=False)
    z = (ctr - ctr.mean(axis=0)) @ axes[0]
    best, score = None, 0.
    for sign in (-1., 1.):
        for q in (0.7, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.30, 0.25):
            side = z * sign <= np.quantile(z * sign, q)
            part = rc[side]
            if len(part) < max(64, score):
                break
            cut = feat.shared_edge_verts[eids[side[u] != side[v]]]
            added = np.count_nonzero(~np.isin(np.unique(cut), fixed))
            gain = len(part) - 8 * added
            if gain < 0.5 * len(part) or gain <= score:
                continue
            if len(_connected_subcomponents(feat, part, ~feat.is_sharp_barrier)) != 1:
                continue
            bd = feat.shared_edge_verts[np.isin(feat.dual_edges, part).sum(axis=1) == 1]
            vids, deg = np.unique(bd, return_counts=True)
            if not len(vids) or np.any(deg != 2) or 2 * len(vids) > len(part):
                continue
            # For a triangulated manifold, 2 * Euler = 2 V - F - boundary edges.
            if 2 * len(np.unique(feat.faces[part])) - len(part) - len(bd) != 2:
                continue
            fit = _refit_same_kind("torus", feat, part)
            if (fit is None or not _passes_strict(fit, cfg)
                    or fit.max_interior_error_mm > cfg.fit_budget_mm
                    or fit.max_vertex_error_mm > 0.0015):
                continue
            pts = feat.vertices[bd]
            end = signed_distance_points(fit.kind, fit.params, pts).mean(axis=1)
            mid = signed_distance_points(fit.kind, fit.params, pts.mean(axis=1))
            if np.max(np.abs(mid - end)) > 0.0004:
                continue
            best = _ProxyPatch(part, fit.kind, fit.params, fit)
            score = gain
    return best


def _release_fragmented_planes(
    seg: SegmentationResult, feat: MeshFeatures, cfg: SegConfig
) -> SegmentationResult:
    """Remove false planar islands only when their shared boundary is expensive.

    An interior manifold edge collapse saves two triangles. Charge each plane
    its entire input triangle count and credit 1.7 per newly unlocked vertex
    (1.9 inside dense freeform interiors, with the same final 1.7 safety check).
    A vertex earns its credit only if *every* plane incident on it is released.
    This maximum-weight closure problem is one small integer min-cut.
    """
    if feat.neural_face_probs is None:
        return seg
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    ids = seg.face_region_ids
    retained = np.array([r.kind == "retained_facet" for r in seg.regions])[ids]
    if retained.sum() < cfg.min_split_faces:
        return seg
    counts = np.array([r.face_count for r in seg.regions])
    p_plane = np.bincount(ids, weights=feat.neural_face_probs[:, 0]) / counts
    eligible = np.array([
        r.kind == "plane" and r.area_mm2 < 0.1 * cfg.min_curved_area_mm2
        and p_plane[r.region_id] < 0.2 for r in seg.regions
    ])
    # In heavily tessellated freeform patches larger islands can immobilize
    # hundreds of boundary vertices. Require both local density and a deep
    # retained interior before admitting them to the same closure.
    # A broad island of tiny triangles can lock more trim vertices than a
    # smaller, coarsely sampled patch. Limit both area and local sample size.
    sample_area = (8 * cfg.fit_budget_mm) ** 2
    larger = np.array([
        r.kind == "plane" and p_plane[r.region_id] < 0.2 and (
            r.area_mm2 < 0.2 * cfg.min_curved_area_mm2 or (
                r.area_mm2 < 2 * cfg.min_curved_area_mm2
                and r.area_mm2 < (10 * cfg.fit_budget_mm) ** 2 * r.face_count
            )
        ) for r in seg.regions
    ])
    soft = ~(feat.is_sharp_barrier | feat.is_neural_barrier)
    dense = np.zeros(len(ids), dtype=bool)
    if (retained.sum() >= 64 * cfg.min_split_faces
            and feat.neural_face_probs.shape[1] > 5):
        for comp in _connected_subcomponents(feat, np.flatnonzero(retained | larger[ids]), soft):
            if (retained[comp].sum() >= 64 * cfg.min_split_faces
                    and feat.face_areas[comp].mean() < sample_area
                    and feat.neural_face_probs[comp, 5].mean() > 0.5):
                dense[comp] = True
        larger[ids[~dense]] = False
        eligible |= larger
    # Only consider smooth components with a substantial retained interior.
    domain = np.flatnonzero(retained | eligible[ids])
    active = np.zeros(len(ids), dtype=bool)
    for comp in _connected_subcomponents(feat, domain, edge_filter=soft):
        if retained[comp].sum() >= 4 * cfg.min_split_faces:
            active[comp] = True
    eligible[ids[~active]] = False
    candidate = eligible[ids]
    if not candidate.any():
        return seg
    locked = np.zeros(len(feat.vertices), dtype=bool)
    locked[feat.faces[~(retained | candidate)]] = True
    locked[seg.protected_edges] = True
    locked[feat.shared_edge_verts[~soft]] = True
    # Each deduplicated incidence is a mandatory implication vertex -> plane.
    vi = feat.faces[candidate].ravel()
    pi = np.repeat(ids[candidate], 3)
    links = np.unique(np.column_stack((vi, pi))[~locked[vi]], axis=0)
    if not len(links):
        return seg
    verts, iv = np.unique(links[:, 0], return_inverse=True)
    planes, ip = np.unique(links[:, 1], return_inverse=True)
    nv, npatch = len(verts), len(planes)
    sink = 1 + nv + npatch
    src = np.r_[np.zeros(nv, int), 1 + iv, 1 + nv + np.arange(npatch)]
    dst = np.r_[1 + np.arange(nv), 1 + nv + ip, np.full(npatch, sink)]
    # A large dense interior has more legal collapse alternatives.
    # Retain the conservative 1.7 headroom check after selection.
    reward = np.full(nv, 17)
    if dense.any():
        reward[np.isin(verts, feat.faces[dense])] = 19
    cap = np.r_[reward, np.full(len(iv), 19 * nv + 1), 10 * counts[planes]]
    graph = csr_matrix((cap, (src, dst)), shape=(sink + 1, sink + 1))
    residual = graph - maximum_flow(graph, 0, sink).flow
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, 0, return_predecessors=False)
    release = planes[reachable[reachable > nv] - nv - 1]
    unlocked = int(np.count_nonzero(reachable <= nv)) - 1
    returned = int(counts[release].sum())
    # Require another full face of headroom per removed region. A near-tie
    # cannot pay for rebuilding its trim and neighboring junctions.
    if not len(release) or 17 * unlocked < 10 * (returned + len(release)):
        return seg

    drop = np.zeros(len(seg.regions), dtype=bool)
    drop[release] = True
    regions = []
    labels = np.full(len(ids), -1, dtype=np.int32)
    for r in seg.regions:
        if r.kind != "retained_facet" and not drop[r.region_id]:
            labels[r.face_indices] = len(regions)
            regions.append(replace(r, region_id=len(regions)))
    mask = labels < 0
    released_faces = drop[ids]
    micro_fits = []
    for rc in _connected_subcomponents(feat, np.flatnonzero(mask), ~feat.is_sharp_barrier):
        # Do not mine unrelated residuals just because a plane elsewhere was removed.
        if not released_faces[rc].any():
            continue
        p = _anchored_fillet(feat, rc, cfg)
        if p is None or not released_faces[p.faces].any():
            continue
        fit = p.fit
        assert fit is not None
        labels[p.faces] = len(regions)
        regions.append(RegionSpec(
            region_id=len(regions), kind=p.kind, params=p.params, face_indices=p.faces,
            face_count=len(p.faces), area_mm2=fit.area_mm2,
            max_vertex_error_mm=fit.max_vertex_error_mm,
            max_interior_error_mm=fit.max_interior_error_mm, rms_error_mm=fit.rms_error_mm,
            max_normal_error_deg=fit.max_normal_error_deg,
        ))
        micro_fits.append([len(p.faces), fit.max_vertex_error_mm, fit.max_interior_error_mm])
    for rc in _connected_subcomponents(feat, np.flatnonzero(labels < 0), edge_filter=None):
        labels[rc] = len(regions)
        regions.append(RegionSpec(
            region_id=len(regions), kind="retained_facet", params={}, face_indices=rc,
            face_count=len(rc), area_mm2=float(feat.face_areas[rc].sum()),
            max_vertex_error_mm=0., max_interior_error_mm=0., rms_error_mm=0.,
            max_normal_error_deg=0.,
        ))
    adj = compute_adjacencies(
        seg.vertices, seg.faces, labels, seg.protected_edges,
        face_normals=feat.face_normals, sharp_angle_deg=cfg.protected_edge_deg,
        _topology=(feat.dual_edges, feat.shared_edge_verts),
    )
    result = replace(seg, face_region_ids=labels, regions=regions, adjacencies=adj,
                     metadata={**seg.metadata, "fillet_fits": micro_fits})
    result.metadata["plane_release"] = {
        "planes": len(release), "faces": returned, "unlocked": unlocked,
    }
    result.validate()
    return result


def _cap_bands(
    seg: SegmentationResult,
    feat: MeshFeatures,
    cfg: SegConfig,
    support: np.ndarray,
    cyl: RegionSpec,
) -> list[_ProxyPatch]:
    """Approximate the meridian of a rounded end with coaxial spherical bands."""
    # A cap may have a non-circular axial section in sphere coordinates.
    # Use the adjacent cylinder only to recover its axis and sampling rows.
    limit = min(0.0035, cfg.vertex_budget_mm, cfg.fit_budget_mm)
    if limit <= 0.:
        return []
    axis = np.asarray(cyl.params["axis"])
    origin = np.asarray(cyl.params["origin"])
    p = feat.vertices - origin
    z = p @ axis
    if np.median(z[feat.faces[support]]) < 0:
        axis = -axis
        z = -z
    rho = np.linalg.norm(p - z[:, None] * axis, axis=1)
    vi = np.unique(feat.faces[support])
    order = vi[np.argsort(z[vi])]
    tol = 0.06 * limit
    # Bound the quadratic search and require a consensus of distinct rings.
    rows = [g for g in np.split(order, np.flatnonzero(np.diff(z[order]) > tol) + 1)
            if len(g) >= 8 and np.ptp(z[g]) <= 2 * tol and np.ptp(rho[g]) <= limit]
    if not 6 <= len(rows) <= 128 or sum(map(len, rows)) < 0.65 * len(vi):
        return []
    h = np.array([np.median(z[g]) for g in rows])
    r = np.array([np.median(rho[g]) for g in rows])
    # The observed meridian need not define an admissible global torus.
    # Only use the circle as a consensus test and a way to reject side walls.
    design = np.column_stack((2 * h, 2 * r, np.ones_like(r)))
    (hc, rc, k), _, rank, _ = np.linalg.lstsq(design, h * h + r * r, rcond=None)
    if rank < 3 or k + hc * hc + rc * rc <= 0:
        return []
    radius = math.sqrt(k + hc * hc + rc * rc)
    if np.max(np.abs(np.hypot(h - hc, r - rc) - radius)) > tol:
        return []
    err = np.abs(np.hypot(z - hc, rho - rc) - radius)
    ids = seg.face_region_ids
    bad = ids[support[err[feat.faces[support]].max(1) > limit]]
    support = support[~np.isin(ids[support], bad)]
    if not len(support):
        return []
    support = _connected_subcomponents(feat, support, ~feat.is_sharp_barrier)[0]
    inside = np.zeros(len(ids), bool)
    inside[support] = True
    if np.any(np.isin(ids[~inside], ids[support])):
        return []
    internal = inside[feat.dual_edges].all(axis=1)
    if (feat.is_sharp_barrier[internal].any()
            or np.any(feat.dihedral_deg[internal] >= cfg.protected_edge_deg)):
        return []
    protected = {tuple(sorted(edge)) for edge in seg.protected_edges}
    if any(tuple(sorted(edge)) in protected for edge in feat.shared_edge_verts[internal]):
        return []
    # Dynamic program over cuts at observed latitudes. Each band costs
    # one face plus at most half a face for using up its fitting budget.
    level = z[feat.faces[support]].mean(axis=1)
    cuts = np.r_[-np.inf, h[1:-1], np.inf]
    n = len(cuts)
    costs = np.full(n, np.inf)
    costs[0] = 0.
    prev: list[tuple[int, _ProxyPatch] | None] = [None] * n
    for j in range(1, n):
        for i in range(j - 1, -1, -1):
            if not np.isfinite(costs[i]):
                continue
            sub = support[(level > cuts[i]) & (level <= cuts[j])]
            if len(sub) < cfg.min_curved_faces:
                continue
            vs = np.unique(feat.faces[sub])
            zv, rv = z[vs], rho[vs]
            mid = zv.mean()
            dz = zv - mid
            # Linear least squares on squared radius fixes the axial
            # center. Midrange minimizes the peak radial error there.
            if dz @ dz < 1.e-16:
                continue
            center = mid + 0.5 * (dz @ (dz * dz + rv * rv)) / (dz @ dz)
            dest = np.hypot(zv - center, rv)
            if np.ptp(dest) > 2 * limit:
                continue
            params = dict(center=(origin + center * axis).tolist(),
                          radius=float(0.5 * (dest.max() + dest.min())), outward=cyl.params["outward"])
            fit = evaluate_primitive("sphere", params, feat.triangles[sub], feat.face_normals[sub],
                                     feat.face_centroids[sub], feat.face_areas[sub])
            if not _passes_strict(fit, cfg) or fit.max_interior_error_mm > limit:
                continue
            trial = costs[i] + 1 + 0.5 * (fit.max_interior_error_mm / limit) ** 2
            if trial >= costs[j]:
                continue
            if len(_connected_subcomponents(feat, sub)) != 1:
                continue
            # Require a disk, with no pinched vertices or inner rings.
            f = feat.faces[sub]
            e = np.concatenate((f[:, :2], f[:, 1:], f[:, [2, 0]]))
            edges, counts = np.unique(np.sort(e, axis=1), return_counts=True, axis=0)
            b = edges[counts == 1]
            if (not len(b) or np.any(counts > 2) or np.any(np.unique(b, return_counts=True)[1] != 2)
                    or len(vs) - len(edges) + len(f) != 1):
                continue
            costs[j] = trial
            prev[j] = (i, _ProxyPatch(sub, "sphere", params, fit))
    parts = []
    j = n - 1
    while j:
        step = prev[j]
        if step is None:
            return []
        j, patch = step
        parts.append(patch)
    return parts[::-1]


def _find_cap_bands(
    seg: SegmentationResult, feat: MeshFeatures, cfg: SegConfig
) -> list[_ProxyPatch]:
    """Consider only fragmented sphere-like caps next to a cylindrical stem."""
    if feat.neural_face_probs is None:
        return []
    regs = seg.regions
    ids = seg.face_region_ids
    allowed = np.array([r.kind in ("plane", "sphere", "retained_facet") for r in regs])
    parts = []
    for rc in _connected_subcomponents(feat, np.flatnonzero(allowed[ids]), ~feat.is_sharp_barrier):
        if len(rc) < 8 * cfg.min_split_faces or feat.neural_face_probs[rc, 3].mean() < 0.8:
            continue
        group = np.unique(ids[rc])
        if sum(regs[i].kind == "plane" for i in group) < cfg.min_split_faces:
            continue
        if not any(regs[i].kind == "sphere" for i in group):
            continue
        ext = np.isin(feat.dual_edges, rc).sum(axis=1) == 1
        neighbors = np.unique(ids[feat.dual_edges[ext & ~feat.is_sharp_barrier]])
        for c in sorted((regs[i] for i in neighbors if regs[i].kind == "cylinder"),
                        key=lambda r: -r.face_count):
            found = _cap_bands(seg, feat, cfg, rc, c)
            if not found:
                continue
            replaced = np.unique(ids[np.concatenate([p.faces for p in found])])
            if len(found) < len(replaced):
                parts.extend(found)
                break
    return parts

def _rebuild_bands(
    seg: SegmentationResult, feat: MeshFeatures, cfg: SegConfig, parts: list[_ProxyPatch]
) -> SegmentationResult:
    """Replace entire supports atomically, preserving the input mesh and protected edges."""
    if not parts:
        return seg
    used = np.concatenate([p.faces for p in parts])
    replaced = set(np.unique(seg.face_region_ids[used]).tolist())
    if (sum(seg.regions[i].kind == "sphere" for i in replaced) > len(parts)
            or len(np.unique(used)) != len(used)
            or sum(seg.regions[i].face_count for i in replaced) != len(used)):
        return seg
    regions = []
    labels = np.full(len(seg.faces), -1, np.int32)
    for r in seg.regions:
        if r.region_id in replaced:
            continue
        labels[r.face_indices] = len(regions)
        regions.append(replace(r, region_id=len(regions)))
    for p in parts:
        fit = p.fit
        assert fit is not None
        labels[p.faces] = len(regions)
        regions.append(RegionSpec(
            region_id=len(regions), kind=p.kind, params=p.params, face_indices=p.faces,
            face_count=len(p.faces), area_mm2=fit.area_mm2,
            max_vertex_error_mm=fit.max_vertex_error_mm,
            max_interior_error_mm=fit.max_interior_error_mm, rms_error_mm=fit.rms_error_mm,
            max_normal_error_deg=fit.max_normal_error_deg,
        ))
    adj = compute_adjacencies(seg.vertices, seg.faces, labels, seg.protected_edges,
                              face_normals=feat.face_normals, sharp_angle_deg=cfg.protected_edge_deg,
                              _topology=(feat.dual_edges, feat.shared_edge_verts))
    result = replace(seg, face_region_ids=labels, regions=regions, adjacencies=adj,
                     metadata={**seg.metadata, "cap_bands": len(parts)})
    result.validate()
    return result


def segment_mesh(
    mesh: trimesh.Trimesh,
    config: SegConfig | None = None,
    neural_priors: NeuralPriors | None = None,
    source_path: str = "<memory>",
    source_sha256: str = "",
    pass_registry: Any | None = None,
) -> SegmentationResult:
    """Run modular SegAtomicPass Unified Quadric VSA segmentation on a prepared Trimesh."""
    t0 = time.perf_counter()
    cfg = config or SegConfig()

    feat = extract_mesh_features(
        mesh.vertices,
        mesh.faces,
        sharp_barrier_deg=cfg.sharp_barrier_deg,
        neural_priors=neural_priors,
        neural_hard_barrier_prob=cfg.neural_hard_barrier_prob,
    )

    # Distilled SO(3)- and scale-invariant bilateral face-normal denoiser (pure NumPy/SciPy,
    # zero learned weights, zero sharp-edge flips via triangle-inequality crease protection).
    disabled_seg_passes = {
        s.strip()
        for s in os.environ.get("WAVE6_SEG_DISABLED_PASSES", "").split(",")
        if s.strip()
    }
    disable_env = os.environ.get("WAVE6_DISABLE_HEURISTIC_NORMALS", "").strip().lower() in ("1", "true", "yes")
    denoise_changed_mask: np.ndarray | None = None
    denoise_changed_cnt = 0
    denoise_wall_ms = 0.0
    denoise_ran = False
    if (
        cfg.enable_heuristic_normal_denoising
        and neural_priors is None
        and not disable_env
        and "seg_heuristic_normal_denoise" not in disabled_seg_passes
        and len(feat.faces) > 0
    ):
        t_dn = time.perf_counter()
        try:
            denoised = denoise_mesh_normals(feat.vertices, feat.faces)
            denoise_wall_ms = round((time.perf_counter() - t_dn) * 1000.0, 2)
            dots = np.einsum("ij,ij->i", denoised, feat.face_normals)
            denoise_changed_mask = dots < (1.0 - 1e-10)
            denoise_changed_cnt = int(np.count_nonzero(denoise_changed_mask))
            if denoise_changed_cnt > 0:
                feat.face_normals = denoised
            denoise_ran = True
        except ValueError:
            denoise_wall_ms = round((time.perf_counter() - t_dn) * 1000.0, 2)

    from .passes import SegPassContext, create_default_seg_registry

    registry = pass_registry if pass_registry is not None else create_default_seg_registry()

    def run(features: MeshFeatures) -> SegmentationResult:
        return _segment_features(
            features,
            cfg,
            source_path,
            source_sha256,
            neural_priors is not None,
            t0,
            pass_registry=registry,
        )

    if pass_registry is None:
        feat.fit_cache = {}
    chosen = run(feat)
    denoise_rolled_back = False
    # Compare entire partitions. Mixing individual faces from two independently
    # grown segmentations would invalidate protected edges and junction chains.
    if cfg.guard_normal_injection:
        retained = sum(
            r.face_count
            for r in chosen.regions
            if r.kind == "retained_facet" and not r.params.get("is_helical_thread")
        )
        if retained >= max(cfg.min_split_faces, 0.01 * len(feat.faces)):
            tris = feat.triangles
            cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            length = np.linalg.norm(cross, axis=1)
            raw = cross / np.where(length[:, None] > 1e-15, length[:, None], 1.0)
            if not np.allclose(raw, feat.face_normals, atol=1e-10, rtol=0.0):
                raw_feat = replace(feat, face_normals=raw)
                original = run(raw_feat)
                chosen = _select_normal_partition(chosen, original)
                if chosen is original:
                    feat = raw_feat
                    denoise_rolled_back = True

    # Snapshot pre-post_select labels for lightweight Step-by-Step Pipeline Timeline visualization
    _kmap_tl = {"plane": 0, "cylinder": 1, "cone": 2, "sphere": 3, "torus": 4, "retained_facet": 5}
    _pre_ps_code_by_rid = {
        int(r.region_id): (
            8
            if (r.kind == "retained_facet" and ((r.params or {}).get("is_helical_thread") or (r.params or {}).get("non_elementary")))
            else _kmap_tl.get(str(r.kind), 5)
        )
        for r in chosen.regions
    }
    _pre_ps_labels = np.array(
        [_pre_ps_code_by_rid.get(int(rid), 5) for rid in chosen.face_region_ids.tolist()],
        dtype=np.int8,
    )
    _pre_ps_reg_counts: dict[str, int] = {}
    for _r_ps in chosen.regions:
        _pre_ps_reg_counts[str(_r_ps.kind)] = _pre_ps_reg_counts.get(str(_r_ps.kind), 0) + 1
    _pre_decomp_labels = chosen.metadata.get("_pre_decompose_labels")

    # Additive recovery must not change which normal partition wins.
    post = SegPassContext(phase="post_select", feat=feat, cfg=cfg, seg=chosen,
                          source_path=source_path, source_sha256=source_sha256, t0=t0,
                          used_neural_priors=neural_priors is not None,
                          feature_tags=chosen.metadata.get("seg_feature_tags", []),
                          pass_trace=list(chosen.metadata.get("seg_pass_trace") or []))
    registry.run_phase("post_select", post)
    chosen = post.seg
    chosen.metadata["seg_pass_trace"] = post.pass_trace
    chosen.metadata["_pre_post_select_labels"] = _pre_ps_labels
    chosen.metadata["_pre_post_select_region_counts"] = _pre_ps_reg_counts
    if _pre_decomp_labels is not None:
        chosen.metadata["_pre_decompose_labels"] = _pre_decomp_labels

    if denoise_ran:
        trace_list = list(chosen.metadata.get("seg_pass_trace") or [])
        trace_list.insert(
            0,
            {
                "pass_name": "seg_heuristic_normal_denoise",
                "phase": "pre_filter",
                "category": "seg_normal_filter",
                "version": "1.0.0",
                "priority": 5,
                "guard_matched": True,
                "applied": 0 if denoise_rolled_back else denoise_changed_cnt,
                "rolled_back": 1 if denoise_rolled_back else 0,
                "wall_ms": denoise_wall_ms,
                "notes": (
                    "reverted_to_raw_by_normal_guard"
                    if denoise_rolled_back
                    else f"smoothed {denoise_changed_cnt}/{len(feat.faces)} curved faces (SO3+scale invariant, 0 crease flips)"
                ),
            },
        )
        chosen.metadata["seg_pass_trace"] = trace_list
        if not denoise_rolled_back and denoise_changed_mask is not None and denoise_changed_cnt > 0:
            reg_prov = dict(chosen.metadata.get("region_provenance") or {})
            for r in chosen.regions:
                if r.face_indices is not None and len(r.face_indices) > 0:
                    if bool(denoise_changed_mask[r.face_indices].any()):
                        ops = list(reg_prov.get(str(r.region_id)) or [])
                        if "seg_heuristic_normal_denoise" not in ops:
                            ops.insert(0, "seg_heuristic_normal_denoise")
                            reg_prov[str(r.region_id)] = ops
            chosen.metadata["region_provenance"] = reg_prov

    # Tag curved/helical non-elementary Stage 1 retained regions so Stage 2 preserves them
    # as untouched triangular facets instead of compacting them into fake planar polygons.
    from .passes.smooth_cc_completeness_pass import _is_curved_non_planar

    for r_ne in chosen.regions:
        if r_ne.kind != "retained_facet":
            continue
        if r_ne.params.get("is_helical_thread"):
            r_ne.params["non_elementary"] = True
            continue
        f_ne = r_ne.face_indices
        if f_ne is not None and len(f_ne) >= 16:
            if _is_curved_non_planar(
                feat, f_ne, angle_deg=4.0, plane_dev_tol_mm=float(cfg.fit_budget_mm)
            ):
                r_ne.params["non_elementary"] = True

    chosen.metadata["runtime_sec"] = round(time.perf_counter() - t0, 4)
    return chosen


def _select_normal_partition(
    injected: SegmentationResult, original: SegmentationResult
) -> SegmentationResult:
    """Veto lost toroidal support or severe fragmentation at worse coverage."""
    def quality(seg: SegmentationResult) -> tuple[int, float, int]:
        remaining = [r for r in seg.regions if r.kind == "retained_facet"]
        return (
            sum(r.face_count for r in remaining),
            sum(r.area_mm2 for r in remaining),
            sum(r.kind == "torus" for r in seg.regions),
        )

    n, area, tori = quality(injected)
    raw_n, raw_area, raw_tori = quality(original)
    prefer_raw = (
        raw_n < n and raw_area < area and raw_tori >= tori
        and (raw_tori > tori or 2 * raw_n < n or 2 * raw_area < area)
    )
    chosen = original if prefer_raw else injected
    chosen.metadata["normal_guard"] = {
        "selected": "original" if prefer_raw else "injected",
        "injected_retained": n, "original_retained": raw_n,
        "injected_tori": tori, "original_tori": raw_tori,
        "injected_retained_mm2": area, "original_retained_mm2": raw_area,
    }
    return chosen


def _segment_features(
    feat: MeshFeatures,
    cfg: SegConfig,
    source_path: str,
    source_sha256: str,
    used_neural_priors: bool,
    t0: float,
    pass_registry: Any | None = None,
) -> SegmentationResult:
    from .passes import SegPassContext, create_default_seg_registry, extract_seg_feature_tags

    # Group faces by smooth_cc_id
    order = np.argsort(feat.smooth_cc_ids, kind="stable")
    cc_s = feat.smooth_cc_ids[order]
    _, starts, counts = np.unique(cc_s, return_index=True, return_counts=True)
    cc_list = [order[s : s + c].astype(np.int32) for s, c in zip(starts, counts)]
    cc_list.sort(key=lambda arr: -float(feat.face_areas[arr].sum()))

    reg = pass_registry if pass_registry is not None else create_default_seg_registry()
    ctx = SegPassContext(
        phase="init",
        feat=feat,
        cfg=cfg,
        source_path=source_path,
        source_sha256=source_sha256,
        used_neural_priors=used_neural_priors,
        t0=t0,
        remaining_ccs=cc_list,
        patches=[],
        feature_tags=extract_seg_feature_tags(feat),
    )

    _pre_decomp_labels_local: np.ndarray | None = None
    _kmap_pd = {"plane": 0, "cylinder": 1, "cone": 2, "sphere": 3, "torus": 4, "retained_facet": 5}
    for phase in ("pre_decompose", "decompose", "post_decompose", "merge", "finalize"):
        reg.run_phase(phase, ctx)
        if phase == "pre_decompose":
            _pd_arr = np.full(len(feat.faces), 7, dtype=np.int8)
            for _p_pd in ctx.patches:
                _pr_pd = getattr(_p_pd, "params", None) or {}
                _c_pd = (
                    8
                    if (_p_pd.kind == "retained_facet" and (_pr_pd.get("is_helical_thread") or _pr_pd.get("non_elementary")))
                    else _kmap_pd.get(str(_p_pd.kind), 5)
                )
                _pd_arr[np.asarray(_p_pd.faces, dtype=np.int32)] = _c_pd
            _pre_decomp_labels_local = _pd_arr

    assert ctx.seg is not None, "Stage 1 finalize pass failed to produce a SegmentationResult"
    if _pre_decomp_labels_local is not None:
        ctx.seg.metadata["_pre_decompose_labels"] = _pre_decomp_labels_local
    ctx.seg.metadata["seg_feature_tags"] = list(ctx.feature_tags)
    ctx.seg.metadata["seg_pass_trace"] = list(ctx.pass_trace)
    # Decode per-region Stage 1 operator provenance from vectorized face_pass_mask
    reg_prov: dict[str, list[str]] = {}
    if ctx.face_pass_mask is not None and ctx.pass_bit_names:
        mask = ctx.face_pass_mask
        names = ctx.pass_bit_names
        for r in ctx.seg.regions:
            if r.face_indices is not None and len(r.face_indices) > 0:
                bits = int(np.bitwise_or.reduce(mask[r.face_indices]))
                ops = [nm for idx_b, nm in enumerate(names) if (bits & (1 << idx_b))]
                ops.append("seg_strict_finalize_guard")
                reg_prov[str(r.region_id)] = ops
    ctx.seg.metadata["region_provenance"] = reg_prov
    return ctx.seg


def segment_stl(
    stl_path: str | Path,
    config: SegConfig | None = None,
    neural_priors: NeuralPriors | None = None,
    pass_registry: Any | None = None,
) -> SegmentationResult:
    """Load an STL using canonical prepare_mesh and run modular SegAtomicPass segmentation."""
    p = Path(stl_path)
    cfg = config or SegConfig()
    mesh, repair_info = load_prepared_mesh(p, tolerance_mm=cfg.tolerance_mm)
    res = segment_mesh(
        mesh,
        config=cfg,
        neural_priors=neural_priors,
        source_path=str(p),
        source_sha256=sha256_file(p),
        pass_registry=pass_registry,
    )
    if repair_info is not None:
        res.metadata["prepare_mesh_repair"] = repair_info
    return res
