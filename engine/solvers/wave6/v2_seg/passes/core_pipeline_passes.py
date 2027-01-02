# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Passes 3, 5, 6: Composite VSA Decomposition, Global Hierarchical Merge & Finalize Guard."""
from __future__ import annotations

import time
from typing import Any

from .base import SegPassContext


class CompositeVsaDecomposePass:
    name = "seg_composite_vsa_decompose"
    category = "seg_vsa_decompose"
    phase = "decompose"
    version = "1.0.0"
    priority = 50
    target_features = ("seg_has_smooth_curved", "seg_has_high_curvature")

    def guard(self, ctx: SegPassContext) -> bool:
        return len(ctx.remaining_ccs) > 0

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _decompose_composite_cc, _fit_faces

        feat = ctx.feat
        cfg = ctx.cfg
        whole_fits = ctx.metadata.get("whole_fits") or {}
        n_ccs = len(ctx.remaining_ccs)
        added = 0
        for idx, cc_faces in enumerate(ctx.remaining_ccs):
            fit = whole_fits.get(idx)
            if fit is None:
                fit, _ = _fit_faces(feat, cc_faces, cfg, irls=True)
            # The normal guard can run the same immutable smooth component
            # twice. Reuse only byte-identical ordered supports and normals.
            cache = feat.fit_cache
            if cache is None:
                out = _decompose_composite_cc(feat, cc_faces, fit, cfg)
            else:
                components = cache.setdefault("components", {})
                key = (cc_faces.tobytes(), feat.face_normals[cc_faces].tobytes())
                previous = components.get(key)
                if previous is not None and previous[0] == fit:
                    out = previous[1]
                else:
                    out = _decompose_composite_cc(feat, cc_faces, fit, cfg)
                    components[key] = (fit, out)
            ctx.patches.extend(out)
            added += len(out)
        ctx.remaining_ccs = []
        ctx.metadata["whole_fits"] = {}
        return {"applied": n_ccs, "notes": f"decomposed_ccs={n_ccs}, emitted_patches={added}"}


class HierarchicalMergePass:
    name = "seg_hierarchical_merge"
    category = "seg_merge"
    phase = "merge"
    version = "1.0.0"
    priority = 70
    target_features = ("seg_has_planar_facets", "seg_has_smooth_curved")

    def guard(self, ctx: SegPassContext) -> bool:
        return len(ctx.patches) >= 2

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _hierarchical_merge

        before = len(ctx.patches)
        ctx.patches = _hierarchical_merge(ctx.feat, ctx.patches, ctx.cfg)
        after = len(ctx.patches)
        return {
            "applied": max(0, before - after),
            "notes": f"patches {before}->{after}",
        }


class StrictFinalizeAndGuardPass:
    name = "seg_strict_finalize_guard"
    category = "seg_finalize"
    phase = "finalize"
    version = "1.0.0"
    priority = 90
    target_features = ("seg_has_smooth_ccs",)

    def guard(self, ctx: SegPassContext) -> bool:
        return True

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import (
            _enforce_strict_budget_and_finalize,
            _find_cap_bands,
            _rebuild_bands,
            _release_fragmented_planes,
        )

        elapsed = time.perf_counter() - ctx.t0
        seg = _enforce_strict_budget_and_finalize(
            ctx.feat,
            ctx.patches,
            ctx.cfg,
            source_path=ctx.source_path,
            source_sha256=ctx.source_sha256,
            elapsed_sec=elapsed,
            used_neural_priors=ctx.used_neural_priors,
        )
        seg = _release_fragmented_planes(seg, ctx.feat, ctx.cfg)
        seg = _rebuild_bands(seg, ctx.feat, ctx.cfg, _find_cap_bands(seg, ctx.feat, ctx.cfg))
        thread_bands = ctx.metadata.get("helical_thread_bands") or []
        if thread_bands:
            thread_rids: list[int] = []
            thread_tris_total = 0
            for r in seg.regions:
                if r.kind != "retained_facet" or r.face_indices is None or len(r.face_indices) == 0:
                    continue
                r_set = set(int(f) for f in r.face_indices.tolist())
                for tb in thread_bands:
                    ov = len(r_set & tb["faces"])
                    if ov >= max(1, int(0.90 * len(r_set))):
                        r.params.update(tb["info"])
                        thread_rids.append(int(r.region_id))
                        thread_tris_total += int(r.face_count)
                        break
            if thread_rids:
                seg.metadata["helical_thread_region_ids"] = thread_rids
                seg.metadata["helical_thread_faces_total"] = thread_tris_total
        ctx.seg = seg
        return {
            "applied": len(seg.regions),
            "notes": f"final_regions={len(seg.regions)}",
        }
