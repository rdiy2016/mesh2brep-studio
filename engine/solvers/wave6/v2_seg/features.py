"""Fast vectorized mesh topology, sharp-edge detection, and discrete curvature.

Computes per-smooth-component angle-weighted vertex normals (never smoothing
across sharp feature barriers) and Rusinkiewicz per-triangle second fundamental
forms (k1, k2, d1, d2) in milliseconds for 50k-triangle meshes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from engine.solvers.wave6.v2_seg.schema import NeuralPriors


@dataclass
class MeshFeatures:
    """Precomputed topological and differential-geometric features of a mesh."""

    vertices: np.ndarray  # (N, 3) float64
    faces: np.ndarray  # (M, 3) int32
    triangles: np.ndarray  # (M, 3, 3) float64
    face_centroids: np.ndarray  # (M, 3) float64
    face_normals: np.ndarray  # (M, 3) float64
    face_areas: np.ndarray  # (M,) float64

    dual_edges: np.ndarray  # (E, 2) int32, f0 < f1
    shared_edge_verts: np.ndarray  # (E, 2) int32, u < v
    shared_edge_lengths: np.ndarray  # (E,) float64
    dihedral_deg: np.ndarray  # (E,) float64 in [0, 180]
    signed_dihedral_deg: np.ndarray  # (E,) float64 (+ convex, - concave)
    is_sharp_barrier: np.ndarray  # (E,) bool

    # Optional aligned neural edge same-face probabilities (E,) float32 or None
    neural_same_face_prob: np.ndarray | None
    neural_face_probs: np.ndarray | None
    is_neural_barrier: np.ndarray  # (E,) bool (soft-hard seeding cut; healable if exact)

    smooth_cc_ids: np.ndarray  # (M,) int32
    num_smooth_ccs: int

    # Discrete principal curvatures (signed: + convex, - concave; |k1| >= |k2|)
    k1: np.ndarray  # (M,) float64
    k2: np.ndarray  # (M,) float64
    k1_smooth: np.ndarray  # (M,) float64
    k2_smooth: np.ndarray  # (M,) float64
    d1: np.ndarray  # (M, 3) float64
    d2: np.ndarray  # (M, 3) float64

    # CSR face-adjacency structure for fast BFS/region growing
    adj_indptr: np.ndarray  # (M+1,) int32
    adj_neighbors: np.ndarray  # (2E,) int32
    adj_edge_ids: np.ndarray  # (2E,) int32

    # Optional scratch space owned by one segment_mesh call. The raw-normal
    # comparison shares the mesh, topology and axis hints, but not all normals.
    fit_cache: dict | None = field(default=None, repr=False, compare=False)


def _extract_dual_edges(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dual_edges (E,2) f0<f1, shared_verts (E,2) u<v, lengths (E,))."""
    n_faces = len(faces)
    n_verts = len(vertices)
    all_edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    face_idx = np.tile(np.arange(n_faces, dtype=np.int32), 3)
    uv = np.sort(all_edges, axis=1)
    stride = np.int64(n_verts + 1)
    key = uv[:, 0].astype(np.int64) * stride + uv[:, 1].astype(np.int64)
    order = np.argsort(key, kind="mergesort")
    key_s = key[order]
    uv_s = uv[order]
    f_s = face_idx[order]

    # Identify pairs (handle manifold edges cleanly; ignore non-manifold >2 gracefully)
    same = key_s[:-1] == key_s[1:]
    idx = np.flatnonzero(same)
    f0 = f_s[idx]
    f1 = f_s[idx + 1]
    shared_uv = uv_s[idx]

    # Ensure canonical f0 < f1
    swap = f0 > f1
    if np.any(swap):
        f0_new = np.where(swap, f1, f0)
        f1_new = np.where(swap, f0, f1)
        f0, f1 = f0_new, f1_new

    dual_edges = np.column_stack((f0, f1)).astype(np.int32)
    lengths = np.linalg.norm(
        vertices[shared_uv[:, 1]] - vertices[shared_uv[:, 0]], axis=1
    )
    return dual_edges, shared_uv.astype(np.int32), lengths


def _build_face_csr(
    n_faces: int, dual_edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR adjacency arrays (indptr, neighbors, edge_ids) for fast lookup."""
    n_e = len(dual_edges)
    if n_e == 0:
        return (
            np.zeros(n_faces + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    eids = np.arange(n_e, dtype=np.int32)
    src = np.concatenate((dual_edges[:, 0], dual_edges[:, 1]))
    dst = np.concatenate((dual_edges[:, 1], dual_edges[:, 0]))
    eid_both = np.concatenate((eids, eids))

    order = np.argsort(src, kind="mergesort")
    src = src[order]
    dst = dst[order]
    eid_both = eid_both[order]
    counts = np.bincount(src, minlength=n_faces)
    indptr = np.empty(n_faces + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    return indptr, dst.astype(np.int32), eid_both.astype(np.int32)


def _compute_rusinkiewicz_curvature(
    triangles: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    smooth_cc_ids: np.ndarray,
    n_verts: int,
    dual_edges: np.ndarray,
    is_barrier: np.ndarray,
    face_areas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-triangle Rusinkiewicz shape operator using per-CC angle-weighted vertex normals."""
    m = len(faces)
    v0 = triangles[:, 0]
    v1 = triangles[:, 1]
    v2 = triangles[:, 2]

    # Triangle edge vectors opposite to v0, v1, v2
    e0 = v2 - v1  # opposite v0
    e1 = v0 - v2  # opposite v1
    e2 = v1 - v0  # opposite v2

    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)
    u0 = e0 / np.where(l0[:, None] > 1e-15, l0[:, None], 1.0)
    u1 = e1 / np.where(l1[:, None] > 1e-15, l1[:, None], 1.0)
    u2 = e2 / np.where(l2[:, None] > 1e-15, l2[:, None], 1.0)

    # Interior corner angles at v0, v1, v2
    ang0 = np.arccos(np.clip(np.einsum("ij,ij->i", u2, -u1), -1.0, 1.0))
    ang1 = np.arccos(np.clip(np.einsum("ij,ij->i", u0, -u2), -1.0, 1.0))
    ang2 = np.arccos(np.clip(np.einsum("ij,ij->i", u1, -u0), -1.0, 1.0))
    corner_angles = np.column_stack((ang0, ang1, ang2))  # (M, 3)

    # Split vertices by smooth_cc_id so sharp creases NEVER blend normals
    stride = np.int64(n_verts)
    keys = smooth_cc_ids[:, None].astype(np.int64) * stride + faces.astype(np.int64)
    _, inv = np.unique(keys.ravel(), return_inverse=True)
    n_split = int(inv.max()) + 1 if len(inv) else 0

    w_flat = corner_angles.ravel()
    fn_rep = np.repeat(face_normals, 3, axis=0)
    sn = np.empty((n_split, 3), dtype=np.float64)
    for d in range(3):
        sn[:, d] = np.bincount(inv, weights=w_flat * fn_rep[:, d], minlength=n_split)
    sn_len = np.linalg.norm(sn, axis=1, keepdims=True)
    sn /= np.where(sn_len > 1e-15, sn_len, 1.0)

    inv_3 = inv.reshape(m, 3)
    n0 = sn[inv_3[:, 0]]
    n1 = sn[inv_3[:, 1]]
    n2 = sn[inv_3[:, 2]]

    # Per-triangle orthonormal tangent basis (uf, vf)
    uf = u2  # along v1 - v0
    # Guard degenerate edge v1 == v0
    deg = l2 <= 1e-15
    if np.any(deg):
        uf = uf.copy()
        uf[deg] = u0[deg]
    vf = np.cross(face_normals, uf)
    vf_len = np.linalg.norm(vf, axis=1, keepdims=True)
    vf /= np.where(vf_len > 1e-15, vf_len, 1.0)

    # Normal differences corresponding to edges e0, e1, e2
    dn0 = n2 - n1
    dn1 = n0 - n2
    dn2 = n1 - n0

    eu0, ev0 = np.einsum("ij,ij->i", e0, uf), np.einsum("ij,ij->i", e0, vf)
    eu1, ev1 = np.einsum("ij,ij->i", e1, uf), np.einsum("ij,ij->i", e1, vf)
    eu2, ev2 = np.einsum("ij,ij->i", e2, uf), np.einsum("ij,ij->i", e2, vf)

    nu0, nv0 = np.einsum("ij,ij->i", dn0, uf), np.einsum("ij,ij->i", dn0, vf)
    nu1, nv1 = np.einsum("ij,ij->i", dn1, uf), np.einsum("ij,ij->i", dn1, vf)
    nu2, nv2 = np.einsum("ij,ij->i", dn2, uf), np.einsum("ij,ij->i", dn2, vf)

    sum_uu = eu0 * eu0 + eu1 * eu1 + eu2 * eu2
    sum_uv = eu0 * ev0 + eu1 * ev1 + eu2 * ev2
    sum_vv = ev0 * ev0 + ev1 * ev1 + ev2 * ev2

    b0 = eu0 * nu0 + eu1 * nu1 + eu2 * nu2
    b1 = (
        ev0 * nu0 + eu0 * nv0
        + ev1 * nu1 + eu1 * nv1
        + ev2 * nu2 + eu2 * nv2
    )
    b2 = ev0 * nv0 + ev1 * nv1 + ev2 * nv2

    reg = 1e-12 * np.maximum(sum_uu + sum_vv, 1.0)
    A = np.zeros((m, 3, 3), dtype=np.float64)
    A[:, 0, 0] = sum_uu + reg
    A[:, 0, 1] = sum_uv
    A[:, 1, 0] = sum_uv
    A[:, 1, 1] = sum_uu + sum_vv + reg
    A[:, 1, 2] = sum_uv
    A[:, 2, 1] = sum_uv
    A[:, 2, 2] = sum_vv + reg
    b = np.column_stack((b0, b1, b2))

    sol = np.linalg.solve(A, b[..., None])[..., 0]
    ce, cf, cg = sol[:, 0], sol[:, 1], sol[:, 2]

    # Analytic 2x2 symmetric eigendecomposition of [[ce, cf], [cf, cg]]
    tr = ce + cg
    diff = ce - cg
    disc = np.hypot(diff, 2.0 * cf)
    lam_hi = 0.5 * (tr + disc)
    lam_lo = 0.5 * (tr - disc)

    # Eigenvector for lam_hi in (uf, vf) basis
    # (ce - lam_hi) x + cf y = 0  => angle = 0.5 * atan2(2*cf, ce - cg)
    phi = 0.5 * np.arctan2(2.0 * cf, diff)
    cp, sp = np.cos(phi), np.sin(phi)
    vec_hi = cp[:, None] * uf + sp[:, None] * vf
    vec_lo = -sp[:, None] * uf + cp[:, None] * vf

    # Order so |k1| >= |k2|
    swap = np.abs(lam_lo) > np.abs(lam_hi)
    k1 = np.where(swap, lam_lo, lam_hi)
    k2 = np.where(swap, lam_hi, lam_lo)
    d1 = np.where(swap[:, None], vec_lo, vec_hi)
    d2 = np.where(swap[:, None], vec_hi, vec_lo)

    # Clamp pathological sliver curvatures
    k1 = np.clip(np.nan_to_num(k1, nan=0.0, posinf=0.0, neginf=0.0), -50.0, 50.0)
    k2 = np.clip(np.nan_to_num(k2, nan=0.0, posinf=0.0, neginf=0.0), -50.0, 50.0)

    # 2-pass edge-preserving bilateral smoothing across non-barrier edges
    k1_s = k1.copy()
    k2_s = k2.copy()
    smooth_e = dual_edges[~is_barrier]
    if len(smooth_e) > 0:
        f0 = smooth_e[:, 0]
        f1 = smooth_e[:, 1]
        a_safe = np.maximum(face_areas, 1e-12)
        for _ in range(2):
            dk1 = k1_s[f0] - k1_s[f1]
            dk2 = k2_s[f0] - k2_s[f1]
            scale = 0.15 * (np.abs(k1_s[f0]) + np.abs(k1_s[f1])) + 0.02
            w_edge = np.exp(-((dk1 * dk1 + dk2 * dk2) / (scale * scale)))

            w01 = w_edge * a_safe[f1]
            w10 = w_edge * a_safe[f0]

            num1 = a_safe * k1_s
            num2 = a_safe * k2_s
            den = a_safe.copy()

            num1 += np.bincount(f0, weights=w01 * k1_s[f1], minlength=m)
            num1 += np.bincount(f1, weights=w10 * k1_s[f0], minlength=m)
            num2 += np.bincount(f0, weights=w01 * k2_s[f1], minlength=m)
            num2 += np.bincount(f1, weights=w10 * k2_s[f0], minlength=m)
            den += np.bincount(f0, weights=w01, minlength=m)
            den += np.bincount(f1, weights=w10, minlength=m)

            k1_s = num1 / den
            k2_s = num2 / den

    return k1, k2, k1_s, k2_s, d1, d2


def extract_mesh_features(
    vertices: np.ndarray,
    faces: np.ndarray,
    sharp_barrier_deg: float = 22.0,
    neural_priors: NeuralPriors | None = None,
    neural_hard_barrier_prob: float = 0.12,
) -> MeshFeatures:
    """Compute all topological, sharp-edge, and discrete-curvature features."""
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tris_idx = np.ascontiguousarray(faces, dtype=np.int32)
    triangles = verts[tris_idx]
    m = len(tris_idx)

    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    normals = cross / np.where(dbl_area[:, None] > 1e-15, dbl_area[:, None], 1.0)

    dual_edges, shared_uv, shared_len = _extract_dual_edges(verts, tris_idx)
    n_e = len(dual_edges)

    if n_e > 0:
        f0 = dual_edges[:, 0]
        f1 = dual_edges[:, 1]
        n0 = normals[f0]
        n1 = normals[f1]
        dots = np.clip(np.einsum("ij,ij->i", n0, n1), -1.0, 1.0)
        dihedral_deg = np.degrees(np.arccos(dots))
        # Signed dihedral: convex (> 0) if (c1 - c0) . n0 < 0, concave (< 0) otherwise
        # (Use edge midpoint + centroid vector for unambiguous convexity test)
        mid = 0.5 * (verts[shared_uv[:, 0]] + verts[shared_uv[:, 1]])
        # Vector from midpoint into f1 vs outward normal n0
        sign_val = np.einsum("ij,ij->i", centroids[f1] - mid, n0)
        signed_dihedral_deg = np.where(sign_val <= 0.0, dihedral_deg, -dihedral_deg)
    else:
        dihedral_deg = np.empty(0, dtype=np.float64)
        signed_dihedral_deg = np.empty(0, dtype=np.float64)

    # Align optional neural priors to dual_edges
    neural_edge_prob: np.ndarray | None = None
    neural_face_probs: np.ndarray | None = None
    if neural_priors is not None:
        neural_priors.validate_for_mesh(tris_idx)
        neural_face_probs = np.asarray(neural_priors.face_probs, dtype=np.float32)
        if n_e > 0:
            # Map by canonical (f0, f1) pair key
            stride_f = np.int64(m + 1)
            p_edges = np.asarray(neural_priors.dual_edges, dtype=np.int64)
            p_min = np.minimum(p_edges[:, 0], p_edges[:, 1])
            p_max = np.maximum(p_edges[:, 0], p_edges[:, 1])
            p_keys = p_min * stride_f + p_max
            p_order = np.argsort(p_keys)
            p_keys_s = p_keys[p_order]
            p_vals_s = np.asarray(neural_priors.same_face_prob, dtype=np.float32)[p_order]

            my_keys = dual_edges[:, 0].astype(np.int64) * stride_f + dual_edges[:, 1].astype(np.int64)
            pos = np.searchsorted(p_keys_s, my_keys)
            pos_safe = np.minimum(pos, max(0, len(p_keys_s) - 1))
            matched = (len(p_keys_s) > 0) & (p_keys_s[pos_safe] == my_keys)
            neural_edge_prob = np.where(matched, p_vals_s[pos_safe], 0.5).astype(np.float32)
        else:
            neural_edge_prob = np.empty(0, dtype=np.float32)

    # Geometric sharp barriers ONLY (used for smooth normal splitting & hard merge guard)
    is_sharp = dihedral_deg >= sharp_barrier_deg
    if neural_edge_prob is not None and neural_hard_barrier_prob > 0.0:
        is_neural_barrier = neural_edge_prob < neural_hard_barrier_prob
    else:
        is_neural_barrier = np.zeros(n_e, dtype=bool)

    # Compute Rusinkiewicz curvature strictly within GEOMETRIC smooth components
    # so false-positive neural cuts never corrupt vertex normals/curvature!
    geom_keep_e = dual_edges[~is_sharp]
    if len(geom_keep_e) > 0:
        g_geom = csr_matrix(
            (np.ones(len(geom_keep_e), dtype=np.int8), (geom_keep_e[:, 0], geom_keep_e[:, 1])),
            shape=(m, m),
        )
        _, geom_cc_ids = connected_components(g_geom + g_geom.T, directed=False)
    else:
        geom_cc_ids = np.arange(m, dtype=np.int32)
    geom_cc_ids = geom_cc_ids.astype(np.int32)

    # Initial Stage-1 segmentation components split by BOTH geometric AND neural barriers
    # (gives fast tangent-seam separation; false neural cuts remain healable in Stage 3!)
    init_barrier = is_sharp | is_neural_barrier
    keep_e = dual_edges[~init_barrier]
    if len(keep_e) > 0:
        g = csr_matrix(
            (np.ones(len(keep_e), dtype=np.int8), (keep_e[:, 0], keep_e[:, 1])),
            shape=(m, m),
        )
        n_ccs, cc_ids = connected_components(g + g.T, directed=False)
    else:
        n_ccs = m
        cc_ids = np.arange(m, dtype=np.int32)
    cc_ids = cc_ids.astype(np.int32)

    k1, k2, k1_s, k2_s, d1, d2 = _compute_rusinkiewicz_curvature(
        triangles, tris_idx, normals, geom_cc_ids, len(verts), dual_edges, is_sharp, areas
    )
    indptr, neighbors, edge_ids = _build_face_csr(m, dual_edges)

    return MeshFeatures(
        vertices=verts,
        faces=tris_idx,
        triangles=triangles,
        face_centroids=centroids,
        face_normals=normals,
        face_areas=areas,
        dual_edges=dual_edges,
        shared_edge_verts=shared_uv,
        shared_edge_lengths=shared_len,
        dihedral_deg=dihedral_deg,
        signed_dihedral_deg=signed_dihedral_deg,
        is_sharp_barrier=is_sharp,
        neural_same_face_prob=neural_edge_prob,
        neural_face_probs=neural_face_probs,
        is_neural_barrier=is_neural_barrier,
        smooth_cc_ids=cc_ids,
        num_smooth_ccs=int(n_ccs),
        k1=k1,
        k2=k2,
        k1_smooth=k1_s,
        k2_smooth=k2_s,
        d1=d1,
        d2=d2,
        adj_indptr=indptr,
        adj_neighbors=neighbors,
        adj_edge_ids=edge_ids,
    )
