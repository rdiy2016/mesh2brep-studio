# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Recover anchored strict planes and crease-isolated ultra-flat CAD sub-facets."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..geometry import evaluate_primitive, fit_best_primitive, fit_plane
from ..schema import RegionSpec, compute_adjacencies
from .base import SegPassContext, _verify_partition_coverage
from .residual_strip_pass import _anchored_vertices


def _raw_face_normals(feat: Any) -> np.ndarray:
    tris = feat.triangles
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(cross, axis=1, keepdims=True)
    return np.divide(cross, length, out=feat.face_normals.copy(), where=length > 1e-15)


def _protected_edge_set(seg: Any) -> set[tuple[int, int]]:
    if len(seg.protected_edges) == 0:
        return set()
    pe = np.sort(np.asarray(seg.protected_edges, dtype=np.int32), axis=1)
    return {(int(a), int(b)) for a, b in pe}


def _edge_key(feat: Any, eid: int) -> tuple[int, int]:
    u = int(feat.shared_edge_verts[eid, 0])
    v = int(feat.shared_edge_verts[eid, 1])
    return (u, v) if u < v else (v, u)


def _is_unpinched(feat: Any, sub: np.ndarray) -> bool:
    """Require boundary degree 2 at every boundary vertex (zero figure-8 pinches)."""
    if len(sub) < 2:
        return False
    sub_tris = feat.faces[sub]
    edges = np.vstack((sub_tris[:, :2], sub_tris[:, 1:], sub_tris[:, [2, 0]]))
    sorted_e = np.sort(edges, axis=1)
    pairs, counts = np.unique(sorted_e, axis=0, return_counts=True)
    if np.any(counts > 2):
        return False
    bdry = pairs[counts == 1]
    if len(bdry) == 0:
        return False
    _, bdeg = np.unique(bdry, return_counts=True)
    return bool(np.all(bdeg == 2))


def _has_internal_barrier(
    feat: Any,
    sub: np.ndarray,
    fixed_edges: set[tuple[int, int]],
    *,
    max_raw_deg: float | None = None,
    raw_normals: np.ndarray | None = None,
) -> bool:
    fset = set(sub.tolist())
    cos_lim = float(np.cos(np.deg2rad(max_raw_deg))) if max_raw_deg is not None else -2.0
    for f in fset:
        for j in range(int(feat.adj_indptr[f]), int(feat.adj_indptr[f + 1])):
            nb = int(feat.adj_neighbors[j])
            if nb not in fset or f >= nb:
                continue
            eid = int(feat.adj_edge_ids[j])
            if feat.is_sharp_barrier[eid] or feat.is_neural_barrier[eid]:
                return True
            if _edge_key(feat, eid) in fixed_edges:
                return True
            if raw_normals is not None and max_raw_deg is not None:
                if float(np.dot(raw_normals[f], raw_normals[nb])) < cos_lim:
                    return True
    return False


def _split_components(
    feat: Any,
    faces: np.ndarray,
    fixed_edges: set[tuple[int, int]],
    raw_normals: np.ndarray | None = None,
    max_dihedral_deg: float | None = None,
) -> list[np.ndarray]:
    k = len(faces)
    if k <= 1:
        return [faces] if k == 1 else []
    fmap = {int(f): i for i, f in enumerate(faces.tolist())}
    cos_lim = float(np.cos(np.deg2rad(max_dihedral_deg))) if max_dihedral_deg is not None else -2.0
    rows: list[int] = []
    cols: list[int] = []
    for i, f in enumerate(faces.tolist()):
        for j in range(int(feat.adj_indptr[f]), int(feat.adj_indptr[f + 1])):
            nb = int(feat.adj_neighbors[j])
            jl = fmap.get(nb)
            if jl is None or jl <= i:
                continue
            eid = int(feat.adj_edge_ids[j])
            if max_dihedral_deg is not None:
                if feat.is_sharp_barrier[eid] or feat.is_neural_barrier[eid]:
                    continue
                if _edge_key(feat, eid) in fixed_edges:
                    continue
                if raw_normals is not None:
                    if float(np.dot(raw_normals[f], raw_normals[nb])) < cos_lim:
                        continue
            rows.extend((i, jl))
            cols.extend((jl, i))
    if not rows:
        return [faces[i : i + 1] for i in range(k)]
    graph = csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(k, k),
    )
    n_cc, labels = connected_components(graph, directed=False)
    if n_cc == 1:
        return [np.sort(faces.astype(np.int32))]
    return [np.sort(faces[labels == cid].astype(np.int32)) for cid in range(n_cc)]


def _fit_strict_plane(
    feat: Any,
    sub: np.ndarray,
    raw_normals: np.ndarray,
    cfg: Any,
    *,
    max_v_err: float,
    max_n_deg: float,
) -> Any | None:
    from ..segmenter import _passes_strict

    tris = feat.triangles[sub]
    areas = feat.face_areas[sub]
    if float(areas.sum()) <= 0.0:
        return None
    cents = feat.face_centroids[sub]
    raw_fit = fit_plane(tris, raw_normals[sub], cents, areas, irls=False)
    if (
        raw_fit.max_vertex_error_mm > max_v_err
        or raw_fit.max_interior_error_mm > max_v_err
        or raw_fit.max_normal_error_deg > max_n_deg
        or not _passes_strict(raw_fit, cfg)
    ):
        return None
    fit = evaluate_primitive("plane", raw_fit.params, tris, feat.face_normals[sub], cents, areas)
    if (
        fit.max_vertex_error_mm > max_v_err
        or fit.max_interior_error_mm > max_v_err
        or fit.max_normal_error_deg > max_n_deg
        or not _passes_strict(fit, cfg)
    ):
        return None
    return fit


def _commit_region_replacements(
    ctx: SegPassContext,
    replacements: dict[int, list[Any]],
    pass_name: str,
    *,
    recovered_tris: int,
    extra_notes: str = "",
) -> dict[str, Any]:
    from ..segmenter import _ProxyPatch

    seg, feat, cfg = ctx.seg, ctx.feat, ctx.cfg
    regions: list[RegionSpec] = []
    labels = np.full(len(seg.faces), -1, dtype=np.int32)
    old_prov = seg.metadata.get("region_provenance", {})
    provenance: dict[str, list[str]] = {}
    new_analytic = 0

    for r in seg.regions:
        parts = replacements.get(r.region_id)
        prev = list(old_prov.get(str(r.region_id), []))
        if parts is None:
            new_rid = len(regions)
            labels[r.face_indices] = new_rid
            regions.append(replace(r, region_id=new_rid))
            if str(r.region_id) in old_prov:
                provenance[str(new_rid)] = prev
            continue
        for part in parts:
            new_rid = len(regions)
            labels[part.faces] = new_rid
            if part.kind == "retained_facet":
                regions.append(
                    RegionSpec(
                        region_id=new_rid,
                        kind="retained_facet",
                        params={},
                        face_indices=part.faces,
                        face_count=len(part.faces),
                        area_mm2=float(feat.face_areas[part.faces].sum()),
                        max_vertex_error_mm=0.0,
                        max_interior_error_mm=0.0,
                        rms_error_mm=0.0,
                        max_normal_error_deg=0.0,
                    )
                )
                provenance[str(new_rid)] = list(prev)
            else:
                fit = part.fit
                new_analytic += 1
                regions.append(
                    RegionSpec(
                        region_id=new_rid,
                        kind=part.kind,
                        params=part.params,
                        face_indices=part.faces,
                        face_count=len(part.faces),
                        area_mm2=fit.area_mm2,
                        max_vertex_error_mm=fit.max_vertex_error_mm,
                        max_interior_error_mm=fit.max_interior_error_mm,
                        rms_error_mm=fit.rms_error_mm,
                        max_normal_error_deg=fit.max_normal_error_deg,
                    )
                )
                provenance[str(new_rid)] = [*prev, pass_name]

    patches = [_ProxyPatch(r.face_indices, r.kind, r.params) for r in regions]
    if not _verify_partition_coverage(replace(ctx, patches=patches)):
        raise ValueError(f"{pass_name} partition coverage failed")

    a, b = labels[feat.dual_edges].T
    is_plane = np.array([r.kind == "plane" for r in regions], dtype=bool)
    touched_rids = np.zeros(len(regions), dtype=bool)
    for rid, r in enumerate(regions):
        if pass_name in provenance.get(str(rid), ()):
            touched_rids[rid] = True
    touches_new = touched_rids[a] | touched_rids[b]
    crease = (a != b) & touches_new & (
        (feat.dihedral_deg >= cfg.protected_edge_deg)
        | (is_plane[a] & is_plane[b] & (feat.dihedral_deg >= 3.0))
    )
    new_pe = feat.shared_edge_verts[crease].astype(np.int32)
    if len(seg.protected_edges) > 0 and len(new_pe) > 0:
        protected = np.unique(np.vstack((seg.protected_edges, new_pe)), axis=0)
    elif len(new_pe) > 0:
        protected = np.unique(new_pe, axis=0)
    else:
        protected = seg.protected_edges

    adj = compute_adjacencies(
        seg.vertices,
        seg.faces,
        labels,
        protected,
        face_normals=feat.face_normals,
        sharp_angle_deg=cfg.protected_edge_deg,
        _topology=(feat.dual_edges, feat.shared_edge_verts),
    )
    result = replace(
        seg,
        face_region_ids=labels,
        regions=regions,
        adjacencies=adj,
        protected_edges=protected,
        metadata={**seg.metadata, "region_provenance": provenance},
    )
    result.validate()
    ctx.seg = result
    note = f"recovered_triangles={recovered_tris}, new_analytic={new_analytic}, regions_touched={len(replacements)}"
    if extra_notes:
        note = f"{note}, {extra_notes}"
    return {"applied": len(replacements), "notes": note}


class CreaseSplitAnalyticPass:
    """Recover strict curved analytic primitives stranded inside crease-merged residuals.

    `_enforce_strict_budget_and_finalize` groups leftover `retained_facet` faces across
    all edges (`edge_filter=None`). Splitting those blobs back along real sharp/neural/
    protected creases exposes exact spheres, cylinders, cones, and tori (still enforcing
    `R/r >= 1.08`, unpinched boundaries, and strict error budgets on both raw and active normals).
    """

    name = "seg_crease_split_analytic"
    category = "seg_residual"
    phase = "post_select"
    version = "1.0.0"
    priority = 96
    target_features = ("seg_has_smooth_curved", "seg_has_sharp_edges")

    _CURVED_KINDS = ("cylinder", "cone", "sphere", "torus")

    def guard(self, ctx: SegPassContext) -> bool:
        if ctx.seg is None:
            return False
        limit = min(ctx.cfg.vertex_budget_mm, ctx.cfg.fit_budget_mm)
        return limit > 0.0 and any(
            r.kind == "retained_facet"
            and not r.params.get("is_helical_thread")
            and r.face_count >= ctx.cfg.min_curved_faces
            for r in ctx.seg.regions
        )

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _ProxyPatch, _passes_strict

        seg, feat, cfg = ctx.seg, ctx.feat, ctx.cfg
        fixed_edges = _protected_edge_set(seg)
        raw_normals = _raw_face_normals(feat)

        replacements: dict[int, list[Any]] = {}
        recovered_tris = 0
        kind_counts: dict[str, int] = {}

        for r in seg.regions:
            if r.kind != "retained_facet" or r.params.get("is_helical_thread") or r.face_count < cfg.min_curved_faces:
                continue
            ids = np.sort(np.asarray(r.face_indices, dtype=np.int32))
            sub_ccs = _split_components_barriers(
                feat, ids, fixed_edges, max_deg=cfg.protected_edge_deg
            )
            if len(sub_ccs) <= 1:
                continue

            promoted: list[Any] = []
            leftover: list[np.ndarray] = []
            for sub in sub_ccs:
                if len(sub) < cfg.min_curved_faces or len(sub) > 2000 or not _is_unpinched(feat, sub):
                    leftover.append(sub)
                    continue
                tris = feat.triangles[sub]
                cents = feat.face_centroids[sub]
                areas = feat.face_areas[sub]
                if float(areas.sum()) <= 0.0:
                    leftover.append(sub)
                    continue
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
                if not ok or bf is None or bf.kind not in self._CURVED_KINDS or not _passes_strict(bf, cfg):
                    leftover.append(sub)
                    continue
                ev_dn = evaluate_primitive(bf.kind, bf.params, tris, feat.face_normals[sub], cents, areas)
                if not _passes_strict(ev_dn, cfg):
                    leftover.append(sub)
                    continue
                promoted.append(_ProxyPatch(sub, bf.kind, bf.params, ev_dn))
                kind_counts[bf.kind] = kind_counts.get(bf.kind, 0) + 1

            if not promoted:
                continue
            recovered_tris += sum(len(p.faces) for p in promoted)
            parts = list(promoted)
            if leftover:
                rem = np.sort(np.concatenate(leftover).astype(np.int32))
                for comp in _split_components(feat, rem, fixed_edges, raw_normals=None, max_dihedral_deg=None):
                    parts.append(_ProxyPatch(comp, "retained_facet"))
            replacements[r.region_id] = parts

        if not replacements:
            return {"applied": 0}
        extra = ",".join(f"{k}={v}" for k, v in sorted(kind_counts.items()))
        return _commit_region_replacements(
            ctx, replacements, self.name, recovered_tris=recovered_tris, extra_notes=extra
        )


def _split_components_barriers(
    feat: Any,
    faces: np.ndarray,
    fixed_edges: set[tuple[int, int]],
    *,
    max_deg: float,
) -> list[np.ndarray]:
    k = len(faces)
    if k <= 1:
        return [faces] if k == 1 else []
    fmap = {int(f): i for i, f in enumerate(faces.tolist())}
    rows: list[int] = []
    cols: list[int] = []
    for i, f in enumerate(faces.tolist()):
        for j in range(int(feat.adj_indptr[f]), int(feat.adj_indptr[f + 1])):
            nb = int(feat.adj_neighbors[j])
            jl = fmap.get(nb)
            if jl is None or jl <= i:
                continue
            eid = int(feat.adj_edge_ids[j])
            if feat.is_sharp_barrier[eid] or feat.is_neural_barrier[eid]:
                continue
            if feat.dihedral_deg[eid] >= max_deg:
                continue
            if _edge_key(feat, eid) in fixed_edges:
                continue
            rows.extend((i, jl))
            cols.extend((jl, i))
    if not rows:
        return [faces[i : i + 1] for i in range(k)]
    graph = csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(k, k),
    )
    n_cc, labels = connected_components(graph, directed=False)
    if n_cc == 1:
        return [np.sort(faces.astype(np.int32))]
    return [np.sort(faces[labels == cid].astype(np.int32)) for cid in range(n_cc)]


class AnchoredPlanarFacetPass:
    """Promote planar residual regions/sub-facets whose vertices are already fully anchored.

    Because every vertex of each promoted patch already lies on `protected_edges`
    or an open mesh boundary, zero new interior vertices are locked.
    """

    name = "seg_anchored_planar_facet"
    category = "seg_residual"
    phase = "post_select"
    version = "1.0.0"
    priority = 97
    target_features = ("seg_has_planar_facets",)

    max_normal_deg = 1.0
    max_whole_internal_deg = 2.0

    def guard(self, ctx: SegPassContext) -> bool:
        if ctx.seg is None:
            return False
        limit = min(ctx.cfg.vertex_budget_mm, ctx.cfg.fit_budget_mm)
        return limit > 0.0 and any(
            r.kind == "retained_facet" and not r.params.get("is_helical_thread") and r.face_count >= 2
            for r in ctx.seg.regions
        )

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _ProxyPatch

        seg, feat, cfg = ctx.seg, ctx.feat, ctx.cfg
        limit = min(cfg.vertex_budget_mm, cfg.fit_budget_mm)
        fixed_verts = _anchored_vertices(seg, feat)
        fixed_edges = _protected_edge_set(seg)
        raw_normals = _raw_face_normals(feat)

        replacements: dict[int, list[Any]] = {}
        recovered_tris = 0
        whole_hits = 0
        sub_hits = 0

        for r in seg.regions:
            if r.kind != "retained_facet" or r.params.get("is_helical_thread") or r.face_count < 2:
                continue
            ids = np.sort(np.asarray(r.face_indices, dtype=np.int32))
            # Path 1: whole retained region (handles multi-row/open anchored strict planes
            # missed by ResidualStripPass's tight single-row limit).
            if (
                bool(fixed_verts[feat.faces[ids]].all())
                and not _has_internal_barrier(
                    feat,
                    ids,
                    fixed_edges,
                    max_raw_deg=self.max_whole_internal_deg,
                    raw_normals=raw_normals,
                )
                and _is_unpinched(feat, ids)
            ):
                fit = _fit_strict_plane(
                    feat, ids, raw_normals, cfg,
                    max_v_err=limit, max_n_deg=self.max_normal_deg,
                )
                if fit is not None:
                    # Leave ultra-tight 2..3-tri anchored open strips to ResidualStripPass
                    # (priority 100) so provenance and its unit contract stay intact.
                    if (
                        len(ids) < 4
                        and fit.max_vertex_error_mm <= 0.1 * limit
                        and fit.max_normal_error_deg <= 0.25
                    ):
                        continue
                    replacements[r.region_id] = [_ProxyPatch(ids, "plane", fit.params, fit)]
                    recovered_tris += len(ids)
                    whole_hits += 1
                    continue

            # Path 2: split ONLY along real sharp/neural/protected creases (never across smooth bends
            # < protected_edge_deg, so coarse cylinders/blends cannot be shredded into planes).
            sub_ccs = _split_components_barriers(
                feat, ids, fixed_edges, max_deg=cfg.protected_edge_deg
            )
            if len(sub_ccs) <= 1:
                continue
            promoted: list[Any] = []
            leftover: list[np.ndarray] = []
            for sub in sub_ccs:
                if (
                    len(sub) >= 2
                    and bool(fixed_verts[feat.faces[sub]].all())
                    and _is_unpinched(feat, sub)
                ):
                    fit = _fit_strict_plane(
                        feat, sub, raw_normals, cfg,
                        max_v_err=limit, max_n_deg=self.max_normal_deg,
                    )
                    if fit is not None:
                        promoted.append(_ProxyPatch(sub, "plane", fit.params, fit))
                        sub_hits += 1
                        continue
                leftover.append(sub)
            if not promoted:
                continue
            recovered_tris += sum(len(p.faces) for p in promoted)
            parts = list(promoted)
            if leftover:
                rem = np.sort(np.concatenate(leftover).astype(np.int32))
                for comp in _split_components(feat, rem, fixed_edges, raw_normals=None, max_dihedral_deg=None):
                    parts.append(_ProxyPatch(comp, "retained_facet"))
            replacements[r.region_id] = parts

        if not replacements:
            return {"applied": 0}
        return _commit_region_replacements(
            ctx,
            replacements,
            self.name,
            recovered_tris=recovered_tris,
            extra_notes=f"whole={whole_hits}, sub={sub_hits}",
        )


class CoplanarSubfacetPass:
    """Recover ultra-flat CAD planar sub-facets stranded inside mixed residual regions.

    Strict anti-flattening discrimination rejects micro quads inside smooth curved
    fillets while recovering:
      - Tier 1 (strips/faces): k >= 6, area >= 0.5 * min_curved_area_mm2,
        max_vertex_error <= 0.05 * limit, max_normal_error <= 0.10 deg.
      - Tier 2 (isolated CAD quads/facets): k >= 2, area >= min_curved_area_mm2,
        max_vertex_error <= 0.01 * limit, max_normal_error <= 0.02 deg, AND every
        boundary edge either separates by >= 1.0 deg bend or borders an analytic/open edge.
    """

    name = "seg_coplanar_subfacet"
    category = "seg_residual"
    phase = "post_select"
    version = "1.0.0"
    priority = 98
    target_features = ("seg_has_planar_facets",)

    split_deg = 0.25
    tier1_min_faces = 6
    tier1_area_factor = 0.5
    tier1_v_factor = 0.05
    tier1_max_deg = 0.10

    tier2_min_faces = 2
    tier2_area_factor = 1.0
    tier2_v_factor = 0.01
    tier2_max_deg = 0.02
    tier2_min_bdry_bend_deg = 1.0

    def guard(self, ctx: SegPassContext) -> bool:
        if ctx.seg is None:
            return False
        limit = min(ctx.cfg.vertex_budget_mm, ctx.cfg.fit_budget_mm)
        return limit > 0.0 and any(
            r.kind == "retained_facet" and not r.params.get("is_helical_thread") and r.face_count >= 2
            for r in ctx.seg.regions
        )

    @classmethod
    def _has_strong_boundary_isolation(
        cls,
        feat: Any,
        seg: Any,
        sub: np.ndarray,
        raw_normals: np.ndarray,
        fixed_edges: set[tuple[int, int]],
        protected_edge_deg: float,
    ) -> bool:
        """Require sharp CAD trim anchoring plus strong bend isolation on all non-sharp edges.

        Prevents shredding coarse cylinders or stealing unanchored planar islands inside
        tangent regions: at least one boundary edge must be a real sharp/protected seam
        (`protected_edges` or `dihedral >= protected_edge_deg`), and every remaining
        boundary edge must either be a non-retained/open edge with bend >= 1.0 deg (or
        sharp/protected) or separate from a retained neighbor by >= 1.0 deg.
        """
        fset = set(sub.tolist())
        cos_lim = float(np.cos(np.deg2rad(cls.tier2_min_bdry_bend_deg)))
        has_sharp_anchor = False
        for f in fset:
            for j in range(int(feat.adj_indptr[f]), int(feat.adj_indptr[f + 1])):
                nb = int(feat.adj_neighbors[j])
                if nb in fset:
                    continue
                eid = int(feat.adj_edge_ids[j])
                is_prot = _edge_key(feat, eid) in fixed_edges or feat.dihedral_deg[eid] >= protected_edge_deg
                if is_prot:
                    has_sharp_anchor = True
                    continue
                if float(np.dot(raw_normals[f], raw_normals[nb])) > cos_lim:
                    return False
        return has_sharp_anchor

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _ProxyPatch

        seg, feat, cfg = ctx.seg, ctx.feat, ctx.cfg
        limit = min(cfg.vertex_budget_mm, cfg.fit_budget_mm)
        fixed_edges = _protected_edge_set(seg)
        raw_normals = _raw_face_normals(feat)

        replacements: dict[int, list[Any]] = {}
        recovered_tris = 0
        tier1_hits = 0
        tier2_hits = 0

        t1_area = self.tier1_area_factor * cfg.min_curved_area_mm2
        t2_area = self.tier2_area_factor * cfg.min_curved_area_mm2

        for r in seg.regions:
            if r.kind != "retained_facet" or r.params.get("is_helical_thread") or r.face_count < 2:
                continue
            ids = np.sort(np.asarray(r.face_indices, dtype=np.int32))
            sub_ccs = _split_components(
                feat, ids, fixed_edges, raw_normals=raw_normals, max_dihedral_deg=self.split_deg
            )
            promoted: list[Any] = []
            leftover: list[np.ndarray] = []
            for sub in sub_ccs:
                k = len(sub)
                if k < 2:
                    leftover.append(sub)
                    continue
                area = float(feat.face_areas[sub].sum())
                fit = None
                if k >= self.tier1_min_faces and area >= t1_area and _is_unpinched(feat, sub):
                    fit = _fit_strict_plane(
                        feat, sub, raw_normals, cfg,
                        max_v_err=self.tier1_v_factor * limit,
                        max_n_deg=self.tier1_max_deg,
                    )
                    if fit is not None:
                        promoted.append(_ProxyPatch(sub, "plane", fit.params, fit))
                        tier1_hits += 1
                        continue
                if (
                    k >= self.tier2_min_faces
                    and area >= t2_area
                    and self._has_strong_boundary_isolation(
                        feat, seg, sub, raw_normals, fixed_edges, cfg.protected_edge_deg
                    )
                    and _is_unpinched(feat, sub)
                ):
                    fit = _fit_strict_plane(
                        feat, sub, raw_normals, cfg,
                        max_v_err=self.tier2_v_factor * limit,
                        max_n_deg=self.tier2_max_deg,
                    )
                    if fit is not None:
                        promoted.append(_ProxyPatch(sub, "plane", fit.params, fit))
                        tier2_hits += 1
                        continue
                leftover.append(sub)

            if not promoted:
                continue
            recovered_tris += sum(len(p.faces) for p in promoted)
            parts = list(promoted)
            if leftover:
                rem = np.sort(np.concatenate(leftover).astype(np.int32))
                for comp in _split_components(feat, rem, fixed_edges, raw_normals=None, max_dihedral_deg=None):
                    parts.append(_ProxyPatch(comp, "retained_facet"))
            replacements[r.region_id] = parts

        if not replacements:
            return {"applied": 0}
        return _commit_region_replacements(
            ctx,
            replacements,
            self.name,
            recovered_tris=recovered_tris,
            extra_notes=f"tier1={tier1_hits}, tier2={tier2_hits}",
        )
