# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Pass 1: Fast single-primitive recognition on clean smooth connected components."""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import SegPassContext


class FastSinglePrimitivePass:
    name = "seg_fast_single_primitive"
    category = "seg_single_fit"
    phase = "pre_decompose"
    version = "1.0.0"
    priority = 10
    target_features = ("seg_has_smooth_ccs", "seg_has_planar_facets", "seg_has_smooth_curved")

    def guard(self, ctx: SegPassContext) -> bool:
        return len(ctx.remaining_ccs) > 0

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..geometry import fit_plane, per_face_errors
        from ..segmenter import (
            _ProxyPatch,
            _connected_subcomponents,
            _fit_faces,
            _passes_strict,
            _refit_same_kind,
        )

        feat = ctx.feat
        cfg = ctx.cfg
        next_remaining: list[np.ndarray] = []
        solved = 0
        whole_fits: dict[int, Any] = {}

        for cc_faces in ctx.remaining_ccs:
            # 1a. Whole-CC plane check
            pl = fit_plane(
                feat.triangles[cc_faces],
                feat.face_normals[cc_faces],
                feat.face_centroids[cc_faces],
                feat.face_areas[cc_faces],
                irls=len(cc_faces) >= 8,
            )
            if _passes_strict(pl, cfg):
                ctx.patches.append(_ProxyPatch(faces=cc_faces, kind="plane", params=pl.params, fit=pl))
                solved += 1
                continue

            # 1b. Small non-planar CC (< min_curved_faces): split at >5 deg creases into planes
            if len(cc_faces) < cfg.min_curved_faces:
                sub_filter = (~feat.is_sharp_barrier) & (feat.dihedral_deg < 5.0)
                for sub in _connected_subcomponents(feat, cc_faces, edge_filter=sub_filter):
                    sub_pl = fit_plane(
                        feat.triangles[sub],
                        feat.face_normals[sub],
                        feat.face_centroids[sub],
                        feat.face_areas[sub],
                        irls=False,
                    )
                    if _passes_strict(sub_pl, cfg):
                        ctx.patches.append(_ProxyPatch(faces=sub, kind="plane", params=sub_pl.params, fit=sub_pl))
                    else:
                        ctx.patches.append(_ProxyPatch(faces=sub, kind="retained_facet"))
                solved += 1
                continue

            # 1c. Whole-CC single analytic curved primitive (with Chebyshev L_inf radius centering fallback)
            fit, ok = _fit_faces(feat, cc_faces, cfg, irls=True)
            if (not ok) and fit is not None and fit.kind in ("cylinder", "cone") and fit.max_normal_error_deg <= 5.0:
                from .coaxial_meridian_split_pass import _chebyshev_center_fit

                fit_c = _chebyshev_center_fit(feat, cc_faces, fit)
                if _passes_strict(fit_c, cfg):
                    fit, ok = fit_c, True
            if ok:
                ctx.patches.append(_ProxyPatch(faces=cc_faces, kind=fit.kind, params=fit.params, fit=fit))
                solved += 1
                continue

            # 1d. Outlier-boundary peel shortcut (>=92% clean core)
            if len(cc_faces) >= 24 and fit.max_interior_error_mm <= 1.8 * cfg.fit_budget_mm:
                mv_c, mi_c, ne_c = per_face_errors(
                    fit.kind,
                    fit.params,
                    feat.triangles[cc_faces],
                    feat.face_normals[cc_faces],
                    feat.face_centroids[cc_faces],
                )
                v_lim = min(cfg.fit_budget_mm, cfg.vertex_budget_mm)
                n_lim = cfg.plane_normal_budget_deg if fit.kind == "plane" else cfg.curved_normal_budget_deg
                good_m = (mv_c <= v_lim) & (mi_c <= cfg.fit_budget_mm) & (ne_c <= n_lim)
                if int(np.count_nonzero(good_m)) >= int(0.92 * len(cc_faces)):
                    kept = cc_faces[good_m]
                    dropped = cc_faces[~good_m]
                    kept_comps = _connected_subcomponents(feat, kept, edge_filter=~feat.is_sharp_barrier)
                    if kept_comps and len(kept_comps[0]) >= int(0.88 * len(cc_faces)):
                        core = kept_comps[0]
                        refit = _refit_same_kind(fit.kind, feat, core, irls=True)
                        if _passes_strict(refit, cfg):
                            assert refit is not None
                            ctx.patches.append(_ProxyPatch(faces=core, kind=refit.kind, params=refit.params, fit=refit))
                            extra = (
                                np.concatenate([dropped] + kept_comps[1:]).astype(np.int32)
                                if len(kept_comps) > 1
                                else dropped
                            )
                            if len(extra) > 0:
                                for sub in _connected_subcomponents(feat, extra, edge_filter=~feat.is_sharp_barrier):
                                    ctx.patches.append(_ProxyPatch(faces=sub, kind="retained_facet"))
                            solved += 1
                            continue

            whole_fits[len(next_remaining)] = fit
            next_remaining.append(cc_faces)

        ctx.remaining_ccs = next_remaining
        ctx.metadata["whole_fits"] = whole_fits
        return {
            "applied": solved,
            "notes": f"solved={solved} clean CCs, remaining_composite={len(next_remaining)}",
        }
