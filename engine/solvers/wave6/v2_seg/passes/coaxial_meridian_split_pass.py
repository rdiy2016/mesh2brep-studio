# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Pass 2: Coaxial Meridian Split Pass (`seg_coaxial_meridian_split`)
==================================================================
SO(3)-invariant & scale-invariant geometric pass that resolves composite
axisymmetric/coaxial barrels with subtle axial radius steps or micro-taper
cones (e.g., 0.5..5 deg transition cones whose dihedral is far below
`sharp_barrier_deg=22 deg`).

Mathematical invariant:
  Along any surface of revolution with axis `a`, circumferential tessellation
  edges between adjacent strips of the SAME cylinder or cone have ZERO change
  in axial normal component `Delta(n . a) == 0`, whereas meridional transitions
  (cylinder -> micro-taper cone -> stepped cylinder) jump cleanly in `n . a`
  (`|Delta(n . a)| = |sin(alpha_1) - sin(alpha_2)|`). Cutting strictly on
  meridional `Delta(n . a)` jumps separates coaxial bands cleanly without ever
  shredding a cylinder into vertical 2-triangle planes!
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .base import SegPassContext


def estimate_coaxial_axis(face_normals: np.ndarray, face_areas: np.ndarray) -> np.ndarray | None:
    """Pose-invariant ruling/revolution axis from smallest eigenvector of area-weighted normal covariance."""
    if len(face_normals) < 12:
        return None
    w = np.maximum(face_areas, 1e-12)
    w = w / float(w.sum())
    cov = np.einsum("i,ij,ik->jk", w, face_normals, face_normals)
    evals, evecs = np.linalg.eigh(cov)
    # Require a true cylindrical/conical normal fan (1 tiny axial eigenvalue, 2 substantial radial eigenvalues)
    if evals[2] <= 1e-12:
        return None
    if evals[0] > 0.12 * evals[2]:
        return None
    if evals[1] < 0.002 * evals[2]:
        return None
    ax = evecs[:, 0]
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return None
    ax = ax / n
    # Ensure normals are genuinely near-perpendicular to axis (max <= ~28 deg cone half-angle)
    nz = np.abs(face_normals @ ax)
    if float(np.percentile(nz, 90)) > 0.45:
        return None
    return ax


def _chebyshev_center_fit(feat: Any, sub: np.ndarray, fit: Any) -> Any:
    """Apply exact L_inf (Chebyshev) normal offset centering for cylinder/cone when L2/IRLS is one-sided."""
    from ..geometry import evaluate_primitive, signed_distance_points

    if fit is None or fit.kind not in ("cylinder", "cone"):
        return fit
    uv = np.unique(feat.faces[sub])
    if len(uv) == 0:
        return fit
    pts = feat.vertices[uv]
    sd = signed_distance_points(fit.kind, fit.params, pts)
    d_min = float(np.min(sd))
    d_max = float(np.max(sd))
    # Exact minimax shift centers [d_min, d_max] around 0 -> max|sd'| = 0.5*(d_max - d_min)
    shift = 0.5 * (d_min + d_max)
    if abs(shift) < 1e-7:
        return fit

    outward = bool(fit.params.get("outward", True))
    sgn = 1.0 if outward else -1.0
    cand_params = dict(fit.params)
    if fit.kind == "cylinder":
        new_r = float(fit.params["radius"]) + sgn * shift
        if new_r <= 1e-4:
            return fit
        cand_params["radius"] = new_r
    else:
        ha = float(fit.params["half_angle"])
        sin_ha = math.sin(ha)
        cos_ha = math.cos(ha)
        if sin_ha < 1e-5 or cos_ha < 1e-5:
            return fit
        # Shifting apex along axis by dz shifts signed distance by -sgn * dz * sin(ha)
        # Wait: sd = sgn * (rho - z*tan(ha)) * cos(ha) = sgn * (rho*cos(ha) - (p-apex).a * sin(ha))
        # Replacing apex -> apex + dz * a changes (p-apex).a by -dz -> changes sd by +sgn * dz * sin(ha)
        dz = -(sgn * shift) / sin_ha
        ap = np.asarray(fit.params["apex"], dtype=np.float64)
        ax = np.asarray(fit.params["axis"], dtype=np.float64)
        cand_params["apex"] = (ap + dz * ax).tolist()

    cand = evaluate_primitive(
        fit.kind,
        cand_params,
        feat.triangles[sub],
        feat.face_normals[sub],
        feat.face_centroids[sub],
        feat.face_areas[sub],
    )
    if cand is not None and cand.max_vertex_error_mm < fit.max_vertex_error_mm:
        return cand
    return fit


def split_coaxial_meridian_bands(
    feat: Any,
    f_idx: np.ndarray,
    axis: np.ndarray,
    cfg: Any,
) -> tuple[list[Any], list[np.ndarray]]:
    """Split `f_idx` cleanly along meridional `Delta(n . a)` jumps and refit coaxial bands.

    Returns `(accepted_curved_patches, leftover_sub_ccs)` if the split strictly recovers
    compact strict-passing coaxial curved bands covering >= 55% of `f_idx` area;
    otherwise returns `([], [f_idx])` leaving `f_idx` untouched.
    """
    from ..segmenter import _ProxyPatch, _fit_faces, _passes_strict, _subgraph_edges

    k = len(f_idx)
    if k < max(24, 2 * cfg.min_curved_faces):
        return [], [f_idx]

    u_loc, v_loc, eids, _ = _subgraph_edges(feat, f_idx)
    if len(eids) == 0:
        return [], [f_idx]

    # Always measure subtle meridian slope jumps Delta(n . a) on exact raw geometric triangle
    # normals so pre-pass bilateral normal denoising cannot blur 0.5-2 deg micro-taper seams!
    tris_sub = feat.triangles[f_idx]
    cr_sub = np.cross(tris_sub[:, 1] - tris_sub[:, 0], tris_sub[:, 2] - tris_sub[:, 0])
    cr_len = np.linalg.norm(cr_sub, axis=1, keepdims=True)
    raw_n = np.divide(cr_sub, cr_len, out=feat.face_normals[f_idx].copy(), where=cr_len > 1e-15)
    nz = raw_n @ axis
    dnz = np.abs(nz[u_loc] - nz[v_loc])
    not_sharp = ~feat.is_sharp_barrier[eids]
    total_area = float(feat.face_areas[f_idx].sum())
    if total_area <= 1e-12:
        return [], [f_idx]

    # Try sharp-to-mild dimensionless meridian slope jump thresholds (0.34 deg, 0.70 deg, 1.4 deg)
    best_solution: tuple[float, int, list[Any], list[np.ndarray]] | None = None
    for nz_tol in (0.006, 0.012, 0.025):
        keep_e = not_sharp & (dnz <= nz_tol)
        if np.all(keep_e) or not np.any(keep_e):
            continue
        ru = u_loc[keep_e]
        rv = v_loc[keep_e]
        g = csr_matrix(
            (np.ones(2 * len(ru), dtype=np.int8), (np.concatenate([ru, rv]), np.concatenate([rv, ru]))),
            shape=(k, k),
        )
        n_comp, labels = connected_components(g, directed=False)
        if n_comp < 2 or n_comp > 48:
            continue

        # Sort subcomponents by area descending
        sub_list: list[np.ndarray] = []
        for cid in range(n_comp):
            sub_loc = np.flatnonzero(labels == cid)
            if len(sub_loc) > 0:
                sub_list.append(f_idx[sub_loc].astype(np.int32))
        sub_list.sort(key=lambda a: -float(feat.face_areas[a].sum()))

        accepted_patches: list[Any] = []
        leftover_subs: list[np.ndarray] = []
        solved_curved_area = 0.0
        solved_curved_count = 0

        for sub in sub_list:
            if len(sub) < cfg.min_curved_faces:
                leftover_subs.append(sub)
                continue
            fit, ok = _fit_faces(feat, sub, cfg, irls=True, allow_torus=False)
            if (not ok) and fit is not None and fit.kind in ("cylinder", "cone") and fit.max_normal_error_deg <= 5.0:
                fit_c = _chebyshev_center_fit(feat, sub, fit)
                if _passes_strict(fit_c, cfg):
                    fit, ok = fit_c, True
            if ok and _passes_strict(fit, cfg) and fit.kind in ("cylinder", "cone"):
                accepted_patches.append(_ProxyPatch(faces=sub, kind=fit.kind, params=fit.params, fit=fit))
                solved_curved_area += float(feat.face_areas[sub].sum())
                solved_curved_count += 1
            else:
                leftover_subs.append(sub)

        cov = solved_curved_area / total_area
        if solved_curved_count >= 1 and cov >= 0.55 and solved_curved_count <= 24:
            score = cov - 0.005 * solved_curved_count
            if best_solution is None or score > best_solution[0]:
                best_solution = (score, solved_curved_count, accepted_patches, leftover_subs)
            if cov >= 0.90:
                break

    if best_solution is None:
        return [], [f_idx]
    return best_solution[2], best_solution[3]


class CoaxialMeridianSplitPass:
    name = "seg_coaxial_meridian_split"
    category = "seg_meridian_split"
    phase = "pre_decompose"
    version = "1.0.0"
    priority = 20
    target_features = ("seg_has_ruled_strips", "seg_has_smooth_curved")

    def guard(self, ctx: SegPassContext) -> bool:
        return len(ctx.remaining_ccs) > 0

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        feat = ctx.feat
        cfg = ctx.cfg
        next_remaining: list[np.ndarray] = []
        whole_fits = ctx.metadata.get("whole_fits") or {}
        next_whole_fits: dict[int, Any] = {}
        applied = 0
        bands_created = 0

        for idx, cc_faces in enumerate(ctx.remaining_ccs):
            if len(cc_faces) < max(24, 2 * cfg.min_curved_faces):
                next_whole_fits[len(next_remaining)] = whole_fits.get(idx)
                next_remaining.append(cc_faces)
                continue

            axis = estimate_coaxial_axis(feat.face_normals[cc_faces], feat.face_areas[cc_faces])
            if axis is None:
                next_whole_fits[len(next_remaining)] = whole_fits.get(idx)
                next_remaining.append(cc_faces)
                continue

            accepted, leftovers = split_coaxial_meridian_bands(feat, cc_faces, axis, cfg)
            if accepted:
                ctx.patches.extend(accepted)
                applied += 1
                bands_created += len(accepted)
                # Keep any unresolved leftover sub-bands for downstream composite VSA pass
                if leftovers:
                    rem_all = np.concatenate(leftovers).astype(np.int32)
                    from ..segmenter import _connected_subcomponents

                    for sc in _connected_subcomponents(feat, rem_all, edge_filter=~feat.is_sharp_barrier):
                        next_remaining.append(sc)
            else:
                next_whole_fits[len(next_remaining)] = whole_fits.get(idx)
                next_remaining.append(cc_faces)

        ctx.remaining_ccs = next_remaining
        ctx.metadata["whole_fits"] = next_whole_fits
        return {
            "applied": applied,
            "notes": f"split_ccs={applied}, coaxial_bands_recovered={bands_created}",
        }
