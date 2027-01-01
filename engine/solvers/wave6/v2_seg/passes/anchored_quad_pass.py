# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Remove redundant diagonals on complete, doubly trimmed micro strips."""
from __future__ import annotations

import numpy as np

from ..geometry import evaluate_primitive, fit_plane
from .residual_strip_pass import ResidualStripPass, _strip_order


class AnchoredQuadPass(ResidualStripPass):
    """Preserve both trim polylines and every cross edge of a faceted wall.

    Only the diagonal of each planar quadrilateral disappears. Require a
    complete ladder between two existing analytic regions. Do not convert
    a patch that could meet the curved support size/area requirements.
    """

    name = "seg_anchored_quad"
    priority = 99

    @staticmethod
    def _eligible(region, cfg):
        n = region.face_count
        return (region.kind == "retained_facet" and n >= 6 and n % 2 == 0
                and n < 24 and region.area_mm2 < cfg.min_curved_area_mm2)

    @staticmethod
    def _parts(ctx, region):
        from ..segmenter import _passes_strict, _ProxyPatch

        feat, cfg, seg = ctx.feat, ctx.cfg, ctx.seg
        ordered = _strip_order(feat, region.face_indices, cfg)
        if ordered is None:
            return []
        ids, bends = ordered
        # Sharp turns inside a quad, ambiguous diagonals and new protected
        # plane/plane creases all veto the entire component.
        if (np.any(bends[::2] > 0.125) or np.any(bends[1::2] < 2.0)
                or np.any(bends[1::2] >= 3.0)):
            return []

        limit = min(cfg.vertex_budget_mm, cfg.fit_budget_mm)
        if limit <= 0:
            return []
        fixed = set(map(tuple, seg.protected_edges))
        rails = []
        for f in ids:
            if feat.adj_indptr[f + 1] - feat.adj_indptr[f] != 3:
                return []
            rail = []
            for j in range(feat.adj_indptr[f], feat.adj_indptr[f + 1]):
                other = int(seg.face_region_ids[feat.adj_neighbors[j]])
                eid = feat.adj_edge_ids[j]
                if other == region.region_id:
                    if tuple(feat.shared_edge_verts[eid]) in fixed:
                        return []
                    continue
                if feat.dihedral_deg[eid] >= cfg.protected_edge_deg:
                    if seg.regions[other].kind == "retained_facet":
                        return []
                    rail.append((other, feat.shared_edge_verts[eid]))
                elif feat.dihedral_deg[eid] >= 3.0:
                    return []
            if len(rail) != 1:
                return []
            rails.append(rail[0])

        # Membership in the actual protected set is mandatory. An incident
        # sharp edge elsewhere at each corner would be insufficient.
        banks = {r for r, _ in rails}
        if len(banks) != 2 or any(tuple(e) not in fixed for _, e in rails):
            return []
        parts = []
        previous = {}
        for i in range(0, len(ids), 2):
            pair = dict(rails[i:i + 2])
            if len(pair) != 2 or len(set(np.concatenate(list(pair.values())))) != 4:
                return []
            if previous and any(len(np.intersect1d(previous[b], pair[b])) != 1 for b in banks):
                return []
            previous = pair
            faces = np.sort(ids[i:i + 2])
            tri = feat.triangles[faces]
            raw = fit_plane(tri, irls=False)
            if (raw.max_vertex_error_mm > 0.01 * limit or raw.max_normal_error_deg > 0.125
                    or not _passes_strict(raw, cfg)):
                return []
            fit = evaluate_primitive("plane", raw.params, tri, feat.face_normals[faces])
            if not _passes_strict(fit, cfg):
                return []
            parts.append(_ProxyPatch(faces, "plane", fit.params, fit))
        return parts
