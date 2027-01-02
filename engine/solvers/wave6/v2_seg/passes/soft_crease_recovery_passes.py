# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Wave 22 Stage 1 passes: soft-crease analytic recovery & anchored sliver-tolerant planes."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..geometry import evaluate_primitive, fit_best_primitive, fit_plane
from .base import SegPassContext
from .coplanar_recovery_passes import (
    _commit_region_replacements,
    _edge_key,
    _has_internal_barrier,
    _is_unpinched,
    _protected_edge_set,
    _raw_face_normals,
    _split_components,
)
from .residual_strip_pass import _anchored_vertices


def _boundary_and_internal_raw_angles(
    feat: Any,
    seg: Any,
    rid: int,
    sub: np.ndarray,
    raw_normals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(internal_raw_deg, same_region_boundary_raw_deg)` for a sub-patch."""
    fset = set(sub.tolist())
    int_d: list[float] = []
    bs_d: list[float] = []
    for f in fset:
        nf = raw_normals[f]
        for j in range(int(feat.adj_indptr[f]), int(feat.adj_indptr[f + 1])):
            nb = int(feat.adj_neighbors[j])
            dot = float(np.clip(np.dot(nf, raw_normals[nb]), -1.0, 1.0))
            ang = float(np.rad2deg(np.arccos(dot)))
            if nb in fset:
                if f < nb:
                    int_d.append(ang)
            elif int(seg.face_region_ids[nb]) == rid:
                bs_d.append(ang)
    return (
        np.asarray(int_d, dtype=np.float64) if int_d else np.zeros(0, dtype=np.float64),
        np.asarray(bs_d, dtype=np.float64) if bs_d else np.zeros(0, dtype=np.float64),
    )


class SoftCreaseAnalyticPass:
    """Recover strict curved primitives separated by real soft creases (4..14 deg).

    `CreaseSplitAnalyticPass` splits retained blobs at `protected_edge_deg` (15 deg).
    Some CAD housings and compound fillets still merge exact cylinders, cones, spheres,
    or tori across gentler 4..14 deg creases. This pass splits hierarchically at
    `(8.0, 6.0, 4.0)` deg and accepts a curved sub-patch only when:
      1. It is unpinched, meets `min_curved_faces` (24 for torus) and `min_curved_area_mm2`.
      2. Its same-region boundary exhibits a clear crease gap above its internal bend:
         `min(bs) >= max(1.8 * p95(int), 4.0)` and `median(bs) >= max(2.0 * p95(int), 5.0)`.
      3. It passes strict fitting on BOTH raw and active (denoised) normals.
      4. It is genuinely curved vs best plane (`plane_v_err >= 8 * curved_v_err` and
         `plane_v_err > min(vertex_budget_mm, fit_budget_mm)`).
      5. Any torus is non-spindle and non-degenerate (`1.08 <= R/r <= 40.0` and
         scale-aware `R - r >= 0.05 * tolerance_mm / 0.02`).
    """

    name = "seg_soft_crease_analytic"
    category = "seg_residual"
    phase = "post_select"
    version = "1.0.0"
    priority = 96
    target_features = ("seg_has_smooth_curved",)

    _CURVED_KINDS = ("cylinder", "cone", "sphere", "torus")
    angle_schedule_deg = (8.0, 6.0, 4.0)
    min_gap_ratio_min = 1.8
    min_gap_ratio_med = 2.0
    min_bdry_deg = 4.0
    min_bdry_med_deg = 5.0
    min_plane_err_ratio = 8.0
    max_torus_ratio = 40.0
    max_region_faces = 6000
    max_sub_faces = 1500

    def guard(self, ctx: SegPassContext) -> bool:
        if ctx.seg is None:
            return False
        limit = min(ctx.cfg.vertex_budget_mm, ctx.cfg.fit_budget_mm)
        min_r = max(16, int(ctx.cfg.min_curved_faces) * 2)
        return limit > 0.0 and any(
            r.kind == "retained_facet"
            and not r.params.get("is_helical_thread")
            and min_r <= r.face_count <= self.max_region_faces
            for r in ctx.seg.regions
        )

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _ProxyPatch, _passes_strict

        seg, feat, cfg = ctx.seg, ctx.feat, ctx.cfg
        fixed_edges = _protected_edge_set(seg)
        raw_normals = _raw_face_normals(feat)
        limit = min(cfg.vertex_budget_mm, cfg.fit_budget_mm)
        min_r = max(16, int(cfg.min_curved_faces) * 2)
        min_torus_gap = 0.05 * (float(cfg.tolerance_mm) / 0.02)

        replacements: dict[int, list[Any]] = {}
        recovered_tris = 0
        kind_counts: dict[str, int] = {}

        for r in seg.regions:
            if r.kind != "retained_facet" or r.params.get("is_helical_thread") or r.face_count < min_r or r.face_count > self.max_region_faces:
                continue
            remaining = np.sort(np.asarray(r.face_indices, dtype=np.int32))
            promoted: list[Any] = []
            rejected_keys: set[bytes] = set()

            for ang in self.angle_schedule_deg:
                if ang >= cfg.protected_edge_deg or len(remaining) < cfg.min_curved_faces:
                    continue
                sub_ccs = _split_components(
                    feat, remaining, fixed_edges, raw_normals=raw_normals, max_dihedral_deg=ang
                )
                if len(sub_ccs) <= 1:
                    continue
                claimed_parts: list[np.ndarray] = []
                for sub in sub_ccs:
                    if len(sub) < cfg.min_curved_faces or len(sub) > self.max_sub_faces:
                        continue
                    key = sub.tobytes()
                    if key in rejected_keys:
                        continue
                    if not _is_unpinched(feat, sub):
                        rejected_keys.add(key)
                        continue
                    areas = feat.face_areas[sub]
                    if float(areas.sum()) < cfg.min_curved_area_mm2:
                        rejected_keys.add(key)
                        continue
                    int_d, bs_d = _boundary_and_internal_raw_angles(
                        feat, seg, r.region_id, sub, raw_normals
                    )
                    if len(bs_d) == 0:
                        rejected_keys.add(key)
                        continue
                    int_p95 = float(np.percentile(int_d, 95)) if len(int_d) > 0 else 0.0
                    if (
                        float(bs_d.min()) < max(self.min_gap_ratio_min * int_p95, self.min_bdry_deg)
                        or float(np.median(bs_d)) < max(self.min_gap_ratio_med * int_p95, self.min_bdry_med_deg)
                    ):
                        rejected_keys.add(key)
                        continue

                    tris = feat.triangles[sub]
                    cents = feat.face_centroids[sub]
                    bf, ok = fit_best_primitive(
                        tris,
                        raw_normals[sub],
                        cents,
                        areas,
                        fit_budget_mm=cfg.fit_budget_mm,
                        vertex_budget_mm=cfg.vertex_budget_mm,
                        sagitta_budget_mm=cfg.sagitta_budget_mm,
                        plane_normal_budget_deg=cfg.plane_normal_budget_deg,
                        curved_normal_budget_deg=cfg.curved_normal_budget_deg,
                        curved_mean_normal_budget_deg=cfg.curved_mean_normal_budget_deg,
                        allow_torus=(len(sub) >= 24),
                        allow_elliptic=cfg.allow_elliptic,
                    )
                    if (
                        not ok
                        or bf is None
                        or bf.kind not in self._CURVED_KINDS
                        or not _passes_strict(bf, cfg)
                    ):
                        rejected_keys.add(key)
                        continue
                    if bf.kind == "torus":
                        maj_r = float(bf.params.get("major_radius", 0.0))
                        min_r_t = float(bf.params.get("minor_radius", 0.0))
                        if (
                            min_r_t <= 0.0
                            or maj_r < min_r_t * 1.08 - 1e-9
                            or maj_r > min_r_t * self.max_torus_ratio
                            or (maj_r - min_r_t) < min_torus_gap - 1e-9
                        ):
                            rejected_keys.add(key)
                            continue
                    pf = fit_plane(tris, raw_normals[sub], cents, areas, irls=False)
                    if (
                        pf.max_vertex_error_mm <= limit
                        or pf.max_vertex_error_mm < self.min_plane_err_ratio * max(bf.max_vertex_error_mm, 1e-9)
                    ):
                        rejected_keys.add(key)
                        continue
                    ev_dn = evaluate_primitive(
                        bf.kind, bf.params, tris, feat.face_normals[sub], cents, areas
                    )
                    if not _passes_strict(ev_dn, cfg):
                        rejected_keys.add(key)
                        continue

                    promoted.append(_ProxyPatch(sub, bf.kind, bf.params, ev_dn))
                    kind_counts[bf.kind] = kind_counts.get(bf.kind, 0) + 1
                    claimed_parts.append(sub)

                if claimed_parts:
                    claimed = np.concatenate(claimed_parts)
                    remaining = np.setdiff1d(remaining, claimed, assume_unique=True)

            if not promoted:
                continue
            recovered_tris += sum(len(p.faces) for p in promoted)
            parts = list(promoted)
            if len(remaining) > 0:
                for comp in _split_components(
                    feat, remaining, fixed_edges, raw_normals=None, max_dihedral_deg=None
                ):
                    parts.append(_ProxyPatch(comp, "retained_facet"))
            replacements[r.region_id] = parts

        if not replacements:
            return {"applied": 0}
        extra = ",".join(f"{k}={v}" for k, v in sorted(kind_counts.items()))
        return _commit_region_replacements(
            ctx, replacements, self.name, recovered_tris=recovered_tris, extra_notes=extra
        )


class AnchoredSliverPlanePass:
    """Promote all-anchored strict planes rejected solely by tiny corner sliver normals.

    Unweighted per-face `max_normal_error_deg` and `p95_normal_error_deg` can be skewed
    by tiny boundary slivers (`< 5%` of total region area). When every vertex is already
    anchored on `protected_edges` / open boundary, raw & denoised plane fits both pass
    `_passes_strict`, `max_vertex_error_mm <= 0.5 * limit`, area-weighted
    `mean_normal_error_deg <= 0.25`, and `>= 95%` of area lies within `0.25 deg` of the
    plane normal, the region is genuinely flat.
    """

    name = "seg_anchored_sliver_plane"
    category = "seg_residual"
    phase = "post_select"
    version = "1.0.0"
    priority = 97
    target_features = ("seg_has_planar_facets",)

    max_v_factor = 0.5
    max_mean_deg = 0.25
    core_normal_deg = 0.25
    min_core_area_frac = 0.95
    max_internal_deg = 5.0

    def guard(self, ctx: SegPassContext) -> bool:
        if ctx.seg is None:
            return False
        limit = min(ctx.cfg.vertex_budget_mm, ctx.cfg.fit_budget_mm)
        return limit > 0.0 and any(
            r.kind == "retained_facet" and not r.params.get("is_helical_thread") and r.face_count >= 2
            for r in ctx.seg.regions
        )

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _ProxyPatch, _passes_strict

        seg, feat, cfg = ctx.seg, ctx.feat, ctx.cfg
        limit = min(cfg.vertex_budget_mm, cfg.fit_budget_mm)
        fixed_verts = _anchored_vertices(seg, feat)
        fixed_edges = _protected_edge_set(seg)
        raw_normals = _raw_face_normals(feat)

        replacements: dict[int, list[Any]] = {}
        recovered_tris = 0

        for r in seg.regions:
            if r.kind != "retained_facet" or r.params.get("is_helical_thread") or r.face_count < 2:
                continue
            ids = np.sort(np.asarray(r.face_indices, dtype=np.int32))
            if not bool(fixed_verts[feat.faces[ids]].all()):
                continue
            if _has_internal_barrier(
                feat, ids, fixed_edges, max_raw_deg=self.max_internal_deg, raw_normals=raw_normals
            ):
                continue
            if not _is_unpinched(feat, ids):
                continue
            tris = feat.triangles[ids]
            areas = feat.face_areas[ids]
            tot_area = float(areas.sum())
            if tot_area <= 0.0:
                continue
            cents = feat.face_centroids[ids]
            raw_fit = fit_plane(tris, raw_normals[ids], cents, areas, irls=False)
            if (
                raw_fit.max_vertex_error_mm > self.max_v_factor * limit
                or raw_fit.max_interior_error_mm > self.max_v_factor * limit
                or raw_fit.mean_normal_error_deg > self.max_mean_deg
                or not _passes_strict(raw_fit, cfg)
            ):
                continue
            pn = np.asarray(raw_fit.params["normal"], dtype=np.float64)
            dots = np.clip(np.abs(raw_normals[ids] @ pn), -1.0, 1.0)
            core_cos = float(np.cos(np.deg2rad(self.core_normal_deg)))
            core_frac = float(areas[dots >= core_cos].sum()) / tot_area
            if core_frac < self.min_core_area_frac:
                continue
            ev_dn = evaluate_primitive("plane", raw_fit.params, tris, feat.face_normals[ids], cents, areas)
            if (
                ev_dn.max_vertex_error_mm > self.max_v_factor * limit
                or ev_dn.max_interior_error_mm > self.max_v_factor * limit
                or ev_dn.mean_normal_error_deg > self.max_mean_deg
                or not _passes_strict(ev_dn, cfg)
            ):
                continue
            # Leave ultra-tight 2..3-tri anchored open strips to ResidualStripPass (priority 100).
            if (
                len(ids) < 4
                and ev_dn.max_vertex_error_mm <= 0.1 * limit
                and ev_dn.max_normal_error_deg <= 0.25
            ):
                continue
            replacements[r.region_id] = [_ProxyPatch(ids, "plane", raw_fit.params, ev_dn)]
            recovered_tris += len(ids)

        if not replacements:
            return {"applied": 0}
        return _commit_region_replacements(
            ctx, replacements, self.name, recovered_tris=recovered_tris
        )
