# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Recover complete short, open residual strips without changing fitted support."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..geometry import evaluate_primitive, fit_plane
from ..schema import RegionSpec, compute_adjacencies
from .base import SegPassContext, _verify_partition_coverage


def _anchored_vertices(seg, feat):
    """Existing sharp trims and open mesh boundaries already fix these vertices."""
    fixed = np.zeros(len(seg.vertices), dtype=bool)
    fixed[seg.protected_edges] = True
    if np.any(np.diff(feat.adj_indptr) < 3):
        f = feat.faces
        edges = np.vstack((f[:, :2], f[:, 1:], f[:, [2, 0]]))
        pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        fixed[pairs[counts == 1]] = True
    return fixed


def _strip_order(feat, faces, cfg):
    """A dual path with F+2 vertices is a disk with no interior sample to lock."""
    if len(np.unique(feat.faces[faces])) != len(faces) + 2:
        return None
    links = {int(f): [] for f in faces}
    for f, neighbors in links.items():
        for j in range(feat.adj_indptr[f], feat.adj_indptr[f + 1]):
            other = int(feat.adj_neighbors[j])
            if other not in links:
                continue
            e = feat.adj_edge_ids[j]
            if (feat.is_sharp_barrier[e] or feat.is_neural_barrier[e]
                    or feat.dihedral_deg[e] >= cfg.protected_edge_deg):
                return None
            neighbors.append((other, feat.dihedral_deg[e]))
    ends = [f for f, adj in links.items() if len(adj) == 1]
    if len(ends) != 2 or any(len(adj) != 2 for f, adj in links.items() if f not in ends):
        return None
    order, bends = [ends[0]], []
    while order[-1] != ends[1]:
        for other, angle in links[order[-1]]:
            if len(order) == 1 or other != order[-2]:
                order.append(other)
                bends.append(angle)
                break
    if len(order) != len(faces):
        return None
    return np.asarray(order, np.int32), np.asarray(bends)


def _cylinder(feat, ids, cfg):
    """Test a common ruling direction and a circle in its normal section."""
    from ..segmenter import _passes_strict

    if len(ids) < cfg.min_curved_faces:
        return None
    tri = feat.triangles[ids]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths == 0):
        return None
    normals /= lengths[:, None]
    values, basis = np.linalg.eigh(normals.T @ normals)
    axis = basis[:, 0]
    # Require a resolved normal fan.
    if values[1] < 0.001 * len(ids) or np.max(np.abs(normals @ axis)) > 0.002:
        return None
    # On a narrow cone the fitted axis can tilt to cancel the mean taper.
    # Intersections of consecutive facet planes are the actual rulings.
    # Ignore flat diagonals and require parallel rulings across the arc.
    lines = np.cross(normals[:-1], normals[1:])
    sine = np.linalg.norm(lines, axis=1)
    bends = sine > np.sin(np.deg2rad(0.5))
    if np.count_nonzero(bends) < 3:
        return None
    rulings = lines[bends] / sine[bends, None]
    if np.max(np.linalg.norm(np.cross(rulings, axis), axis=1)) > 0.002:
        return None
    points = feat.vertices[np.unique(feat.faces[ids])]
    center = points.mean(axis=0)
    xy = (points - center) @ basis[:, 1:]
    # Centered circle equations eliminate the radius before solving for the axis line.
    sq = np.sum(xy ** 2, axis=1)
    offset, _, rank, _ = np.linalg.lstsq(2 * xy, sq - sq.mean(), rcond=None)
    if rank != 2:
        return None
    radii = np.linalg.norm(xy - offset, axis=1)
    radius = float((radii.min() + radii.max()) / 2)
    if radius <= 0 or np.ptp(radii) > min(cfg.vertex_budget_mm, cfg.fit_budget_mm):
        return None
    origin = center + basis[:, 1:] @ offset
    outward = np.sum((feat.face_centroids[ids] - origin) * normals) > 0
    params = dict(origin=origin.tolist(), axis=axis.tolist(), radius=radius, outward=bool(outward))
    fit = evaluate_primitive("cylinder", params, tri, feat.face_normals[ids])
    if (_passes_strict(fit, cfg) and fit.max_interior_error_mm <= cfg.fit_budget_mm
            and _passes_strict(evaluate_primitive("cylinder", params, tri, normals), cfg)):
        return fit
    return None


def _recover(feat, faces, cfg):
    """Prefer one cylinder. Accept flats only with independent evidence of planarity."""
    from ..segmenter import _ProxyPatch, _passes_strict

    ordered = _strip_order(feat, faces, cfg)
    if ordered is None:
        return []
    ids, bends = ordered
    curved = _cylinder(feat, ids, cfg)
    if curved is not None:
        return [_ProxyPatch(faces, curved.kind, curved.params, curved)]

    # A pair of true flats can share a crease. Never tessellate a smooth
    # curved band into a sequence of two-triangle planar proxies.
    limit = min(cfg.vertex_budget_mm, cfg.fit_budget_mm)
    if limit <= 0:
        return []
    cuts = np.flatnonzero(bends >= 2.0) + 1
    if len(cuts) > 1:
        return []
    patches = []
    for sub in np.split(ids, cuts):
        if len(sub) < 2:
            return []
        fit = fit_plane(feat.triangles[sub], irls=False)
        # Small supports have little redundancy. A diagonal is removable
        # only when the two triangles agree to near tessellation precision.
        tight = len(sub) < 4 or len(cuts) > 0
        if (fit.max_normal_error_deg > (0.25 if tight else 1.5)
                or fit.max_vertex_error_mm > (0.1 if tight else 0.5) * limit
                or not _passes_strict(fit, cfg)):
            return []
        fit = evaluate_primitive("plane", fit.params, feat.triangles[sub], feat.face_normals[sub])
        if not _passes_strict(fit, cfg):
            return []
        patches.append(_ProxyPatch(np.sort(sub), fit.kind, fit.params, fit))
    return patches


class ResidualStripPass:
    """Only replace entire residual disks after the normal guard picks a partition."""

    name = "seg_residual_strip"
    phase = "post_select"
    priority = 100
    category = "seg_residual"
    version = "1.0.0"
    target_features = ("seg_has_planar_facets", "seg_has_ruled_strips")

    @staticmethod
    def _eligible(region, cfg):
        # Longer paths already go through the strip optimizer in strict finalize.
        return region.kind == "retained_facet" and 2 <= region.face_count < max(8, 4 * cfg.min_split_faces)

    def guard(self, ctx: SegPassContext) -> bool:
        return any(self._eligible(r, ctx.cfg) for r in ctx.seg.regions)

    @staticmethod
    def _parts(ctx, region):
        return _recover(ctx.feat, region.face_indices, ctx.cfg)

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _ProxyPatch

        seg, feat, cfg = ctx.seg, ctx.feat, ctx.cfg
        fixed = _anchored_vertices(seg, feat)
        regions = list(seg.regions)
        labels = seg.face_region_ids.copy()
        provenance = dict(seg.metadata.get("region_provenance", {}))
        count = recovered = cylinders = 0
        for r in seg.regions:
            if not self._eligible(r, cfg):
                continue
            parts = self._parts(ctx, r)
            if not parts:
                continue
            # A nearly flat diagonal inside a smooth blend is not evidence
            # of a CAD plane. Locking a new corner there can displace the
            # existing curved trims during downstream vertex resolution.
            if parts[0].kind == "plane" and not fixed[feat.faces[r.face_indices]].all():
                continue
            count += 1
            recovered += r.face_count
            for j, part in enumerate(parts):
                fit = part.fit
                cylinders += int(part.kind == "cylinder")
                rid = len(regions) if j else r.region_id
                labels[part.faces] = rid
                region = RegionSpec(
                    region_id=rid, kind=part.kind, params=part.params,
                    face_indices=part.faces, face_count=len(part.faces), area_mm2=fit.area_mm2,
                    max_vertex_error_mm=fit.max_vertex_error_mm,
                    max_interior_error_mm=fit.max_interior_error_mm,
                    rms_error_mm=fit.rms_error_mm, max_normal_error_deg=fit.max_normal_error_deg,
                )
                if j:
                    regions.append(region)
                else:
                    regions[rid] = region
                previous = seg.metadata.get("region_provenance", {}).get(str(r.region_id), [])
                provenance[str(rid)] = [*previous, self.name]
        if not count:
            return {"applied": 0}

        # Validate the actual new supports, not just the dense label vector
        # (last writer wins there). Never mutate the registry snapshot in place.
        patches = [_ProxyPatch(r.face_indices, r.kind, r.params) for r in regions]
        if not _verify_partition_coverage(replace(ctx, patches=patches)):
            raise ValueError("residual strip partition coverage failed")
        a, b = labels[feat.dual_edges].T
        plane = np.array([r.kind == "plane" for r in regions])
        crease = (a != b) & plane[a] & plane[b] & (feat.dihedral_deg >= 3.0)
        protected = np.unique(np.vstack((seg.protected_edges, feat.shared_edge_verts[crease])), axis=0)
        adj = compute_adjacencies(seg.vertices, seg.faces, labels, protected,
                                  face_normals=feat.face_normals, sharp_angle_deg=cfg.protected_edge_deg)
        result = replace(seg, face_region_ids=labels, regions=regions, adjacencies=adj,
                         protected_edges=protected, metadata={**seg.metadata, "region_provenance": provenance})
        result.validate()
        ctx.seg = result
        return {"applied": count, "notes": f"recovered_triangles={recovered}, cylinders={cylinders}"}
