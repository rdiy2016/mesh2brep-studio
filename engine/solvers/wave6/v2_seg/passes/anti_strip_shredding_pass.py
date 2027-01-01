# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Pass 4: Anti-Strip-Shredding Guard (`seg_anti_strip_shredding`)
===============================================================
Safety-net pass running AFTER composite decomposition and BEFORE hierarchical merge.
Detects clusters of tiny (`<= 4` triangles) adjacent `"plane"` strips whose mutual
dihedral angles are smooth (`0.5 deg <= dihedral <= 15 deg`) — the classic signature
of a faceted cylinder/cone shredded into dozens of 2-triangle planar quads — and
recovers clean strict-passing coaxial cylinders/cones via direct fit or `Delta(n . a)`
meridian splitting.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .base import SegPassContext
from .coaxial_meridian_split_pass import estimate_coaxial_axis, split_coaxial_meridian_bands


class AntiStripShreddingPass:
    name = "seg_anti_strip_shredding"
    category = "seg_anti_shred"
    phase = "post_decompose"
    version = "1.0.0"
    priority = 60
    target_features = ("seg_has_ruled_strips", "seg_has_planar_facets")

    def guard(self, ctx: SegPassContext) -> bool:
        n_tiny = sum(1 for p in ctx.patches if p.kind == "plane" and len(p.faces) <= 4)
        return n_tiny >= 6

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _ProxyPatch, _fit_faces, _passes_strict

        feat = ctx.feat
        cfg = ctx.cfg
        n_p = len(ctx.patches)
        face_to_pid = np.full(len(feat.faces), -1, dtype=np.int32)
        is_tiny_plane = np.zeros(n_p, dtype=bool)
        for pid, p in enumerate(ctx.patches):
            face_to_pid[p.faces] = pid
            if p.kind == "plane" and len(p.faces) <= 4:
                is_tiny_plane[pid] = True

        # Find adjacent tiny-plane pairs meeting at smooth cylindrical/conical bend angles (0.5..15 deg)
        e = feat.dual_edges
        pa = face_to_pid[e[:, 0]]
        pb = face_to_pid[e[:, 1]]
        ang = feat.dihedral_deg
        ok_edge = (
            (pa >= 0)
            & (pb >= 0)
            & (pa != pb)
            & is_tiny_plane[pa]
            & is_tiny_plane[pb]
            & (~feat.is_sharp_barrier)
            & (ang >= 0.5)
            & (ang <= 15.0)
        )
        if not np.any(ok_edge):
            return {"applied": 0, "notes": "no smooth tiny-plane strip clusters"}

        ua = pa[ok_edge]
        ub = pb[ok_edge]
        g = csr_matrix(
            (np.ones(2 * len(ua), dtype=np.int8), (np.concatenate([ua, ub]), np.concatenate([ub, ua]))),
            shape=(n_p, n_p),
        )
        n_cc, cc_lbl = connected_components(g, directed=False)

        replace_map: dict[int, list[Any]] = {}
        drop_pids: set[int] = set()
        clusters_rescued = 0
        planes_eliminated = 0

        for cid in range(n_cc):
            pids = np.flatnonzero(cc_lbl == cid)
            if len(pids) < 6:
                continue
            cluster_faces = np.sort(np.concatenate([ctx.patches[int(i)].faces for i in pids]).astype(np.int32))
            if len(cluster_faces) < max(cfg.min_curved_faces, 12):
                continue

            # Attempt 1: direct single curved analytic fit (with Chebyshev L_inf centering)
            fit, ok = _fit_faces(feat, cluster_faces, cfg, irls=True, allow_torus=len(cluster_faces) >= 24)
            if (not ok) and fit is not None and fit.kind in ("cylinder", "cone") and fit.max_normal_error_deg <= 5.0:
                from .coaxial_meridian_split_pass import _chebyshev_center_fit

                fit_c = _chebyshev_center_fit(feat, cluster_faces, fit)
                if _passes_strict(fit_c, cfg):
                    fit, ok = fit_c, True
            if ok and _passes_strict(fit, cfg) and fit.kind != "plane":
                new_patches = [_ProxyPatch(faces=cluster_faces, kind=fit.kind, params=fit.params, fit=fit)]
                for i in pids:
                    drop_pids.add(int(i))
                replace_map[int(pids[0])] = new_patches
                clusters_rescued += 1
                planes_eliminated += len(pids) - 1
                continue

            # Attempt 2: coaxial meridian band split inside the shredded strip cluster
            axis = estimate_coaxial_axis(feat.face_normals[cluster_faces], feat.face_areas[cluster_faces])
            if axis is None:
                continue
            accepted, leftovers = split_coaxial_meridian_bands(feat, cluster_faces, axis, cfg)
            if not accepted:
                continue
            # Keep original tiny plane patches for any leftover faces so nothing is lost
            left_set = set(np.concatenate(leftovers).tolist()) if leftovers else set()
            kept_orig = []
            for i in pids:
                pf = ctx.patches[int(i)].faces
                if any(int(f) in left_set for f in pf):
                    rem_f = np.array([int(f) for f in pf if int(f) in left_set], dtype=np.int32)
                    if len(rem_f) == len(pf):
                        kept_orig.append(ctx.patches[int(i)])
                    elif len(rem_f) > 0:
                        kept_orig.append(_ProxyPatch(faces=rem_f, kind="retained_facet"))
            new_patches = list(accepted) + kept_orig
            if len(new_patches) < len(pids):
                for i in pids:
                    drop_pids.add(int(i))
                replace_map[int(pids[0])] = new_patches
                clusters_rescued += 1
                planes_eliminated += len(pids) - len(new_patches)

        if not drop_pids:
            return {"applied": 0, "notes": "no strip cluster met strict analytic refit"}

        rebuilt: list[Any] = []
        for pid, p in enumerate(ctx.patches):
            if pid in drop_pids:
                if pid in replace_map:
                    rebuilt.extend(replace_map[pid])
            else:
                rebuilt.append(p)
        ctx.patches = rebuilt
        return {
            "applied": clusters_rescued,
            "notes": f"rescued_clusters={clusters_rescued}, shredded_planes_eliminated={planes_eliminated}",
        }
