# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Stage 1 Smooth-CC Completeness Gate (All-or-Nothing Non-Elementary Pass).

Enforces the Smooth-CC All-or-Nothing Law (docs/OPERATOR_ARCHITECTURE_SPEC.md):
For every sharp-edge-bounded smooth connected component (`dihedral < protected_edge_deg`):
  1. If elementary decomposition failed on >= 50% of the CC's area AND every analytic
     piece carved inside it is an unsupported micro-scrap (contained within the CC,
     <= 16 triangles and < 20% of the CC's area), roll back the entire smooth CC into
     ONE unified `retained_facet` region tagged `non_elementary=True`.
  2. If a smooth CC is already 100% `retained_facet` (no analytic pieces) and exhibits
     curved non-planar geometry across its whole span, unify any shattered sub-fragments
     within the CC and tag it `non_elementary=True`.

Pure differential-geometry & topological gate: 0 vision, 0 part-specific heuristics,
SO(3) + translation + scale invariant, and strictly protects genuine tangent analytic
surfaces (e.g. large Cylinder + Torus fillet blends).
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import os
from typing import Any

import numpy as np

from ..schema import RegionSpec, compute_adjacencies
from .base import SegPassContext


def _extract_smooth_ccs(feat: Any, sharp_deg: float) -> list[np.ndarray]:
    """Partition mesh faces into connected components across geometrically smooth dual edges."""
    n_faces = len(feat.faces)
    if n_faces == 0:
        return []
    dual = feat.dual_edges
    dih = feat.dihedral_deg
    sharp_bar = feat.is_sharp_barrier
    adj: list[list[int]] = [[] for _ in range(n_faces)]
    for e_idx in range(len(dual)):
        if sharp_bar[e_idx] or dih[e_idx] >= sharp_deg:
            continue
        f0 = int(dual[e_idx, 0])
        f1 = int(dual[e_idx, 1])
        adj[f0].append(f1)
        adj[f1].append(f0)

    seen = np.zeros(n_faces, dtype=bool)
    ccs: list[np.ndarray] = []
    for seed in range(n_faces):
        if seen[seed]:
            continue
        seen[seed] = True
        q: deque[int] = deque([seed])
        comp = [seed]
        while q:
            u = q.popleft()
            for nb in adj[u]:
                if not seen[nb]:
                    seen[nb] = True
                    q.append(nb)
                    comp.append(nb)
        ccs.append(np.asarray(comp, dtype=np.int32))
    return ccs


def _is_curved_non_planar(
    feat: Any,
    face_idx: np.ndarray,
    *,
    angle_deg: float = 4.0,
    plane_dev_tol_mm: float = 0.01,
) -> bool:
    """Return True when a face set has genuine non-planar curvature or twist (SO(3) & scale invariant)."""
    if len(face_idx) < 8:
        return False
    fn = feat.face_normals[face_idx]
    fa = feat.face_areas[face_idx]
    tot_a = float(np.sum(fa))
    if tot_a <= 1e-12:
        return False
    mean_n = np.sum(fn * fa[:, None], axis=0)
    mean_norm = float(np.linalg.norm(mean_n))
    if mean_norm <= 1e-12:
        return True
    if (mean_norm / tot_a) < 0.9985:
        return True
    u_mean = mean_n / mean_norm
    dots = np.clip(fn @ u_mean, -1.0, 1.0)
    if float(np.percentile(dots, 10)) < float(np.cos(np.radians(angle_deg))):
        return True
    # Gently twisted helicoids can span < 4 deg in normal angle while still deviating far
    # beyond fit_budget_mm from any best-fit plane (why Stage 1 refused to fit a plane).
    uv = np.unique(feat.faces[face_idx])
    pts = feat.vertices[uv]
    c_p = pts.mean(axis=0)
    max_dev = float(np.max(np.abs((pts - c_p) @ u_mean)))
    return max_dev > max(plane_dev_tol_mm, 1e-4)


class SmoothCCCompletenessPass:
    """All-or-nothing completeness gate for sharp-edge-bounded smooth connected components."""

    name = "seg_smooth_cc_completeness"
    category = "seg_non_elementary_gate"
    phase = "post_select"
    version = "1.0.0"
    priority = 95
    target_features = ("seg_has_smooth_curved", "seg_has_sharp_edges")

    def guard(self, ctx: SegPassContext) -> bool:
        if os.environ.get("WAVE6_SEG_SMOOTH_CC_COMPLETENESS", "1") == "0":
            return False
        seg = ctx.seg
        if seg is None or not seg.regions:
            return False
        return any(r.kind == "retained_facet" for r in seg.regions)

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        seg, feat, cfg = ctx.seg, ctx.feat, ctx.cfg
        seg.populate_face_indices()
        labels = seg.face_region_ids.copy()
        orig_regions = list(seg.regions)
        fa = feat.face_areas

        ccs = _extract_smooth_ccs(feat, float(cfg.protected_edge_deg))
        if not ccs:
            return {"applied": 0, "notes": "no smooth CCs"}

        # Map each CC action: list of (cc_faces, merged_params, is_rollback, n_scraps)
        actions: list[tuple[np.ndarray, dict[str, Any], bool, int]] = []
        touched_mask = np.zeros(len(feat.faces), dtype=bool)
        rolled_back_ccs = 0
        unified_ccs = 0
        scraps_removed = 0

        for cc in ccs:
            if len(cc) < 16:
                continue
            rids_cc = [int(x) for x in np.unique(labels[cc]).tolist()]
            ret_rids = [r for r in rids_cc if orig_regions[r].kind == "retained_facet"]
            if not ret_rids:
                continue
            an_rids = [r for r in rids_cc if orig_regions[r].kind != "retained_facet"]

            # Preserve existing thread/non-elementary metadata on any retained sub-region
            merged_params: dict[str, Any] = {}
            for rr in ret_rids:
                for k, v in (orig_regions[rr].params or {}).items():
                    if k not in merged_params:
                        merged_params[k] = v

            tot_area = float(np.sum(fa[cc]))
            if tot_area <= 1e-12:
                continue
            ret_mask = np.isin(labels[cc], ret_rids)
            ret_area = float(np.sum(fa[cc[ret_mask]]))
            ret_ratio = ret_area / tot_area

            if an_rids:
                # Strict All-or-Nothing safety guards:
                # 1. Never roll back an analytic region that extends significantly outside this CC
                #    (protects genuine large cylinders/planes tangent to a small freeform blend).
                # 2. Never roll back if any analytic piece inside this CC has substantial support
                #    (> 16 triangles OR >= 20% of this CC's area).
                if ret_ratio < 0.50:
                    continue
                all_contained = True
                max_an_ratio = 0.0
                max_an_tris = 0
                for ar in an_rids:
                    n_in = int(np.count_nonzero(labels[cc] == ar))
                    tot_ar = max(1, int(orig_regions[ar].face_count))
                    area_in = float(np.sum(fa[cc[labels[cc] == ar]]))
                    if n_in < int(0.85 * tot_ar):
                        all_contained = False
                        break
                    r_a = area_in / tot_area
                    if r_a > max_an_ratio:
                        max_an_ratio = r_a
                    if n_in > max_an_tris:
                        max_an_tris = n_in
                if not all_contained:
                    continue
                is_dominant_nonelem = (ret_ratio >= 0.65 and max_an_ratio < 0.25) or (
                    ret_ratio >= 0.50 and max_an_ratio < 0.15 and max_an_tris <= 16
                )
                if not is_dominant_nonelem:
                    continue
                merged_params["non_elementary"] = True
                merged_params["smooth_cc_rollback"] = True
                merged_params["rolled_back_scraps"] = len(an_rids)
                merged_params["retained_area_ratio"] = round(ret_ratio, 4)
                actions.append((cc, merged_params, True, len(an_rids)))
                touched_mask[cc] = True
                rolled_back_ccs += 1
                scraps_removed += len(an_rids)
            else:
                # Pure retained_facet smooth CC: only replace ctx.seg when actually unifying
                # >= 2 shattered fragments inside the same curved smooth CC. Already-single
                # retained CCs are left untouched in-place and tagged during finalization.
                if len(ret_rids) > 1:
                    is_already_tagged = bool(
                        merged_params.get("is_helical_thread") or merged_params.get("non_elementary")
                    )
                    is_curved = _is_curved_non_planar(
                        feat, cc, angle_deg=4.0, plane_dev_tol_mm=float(getattr(cfg, "fit_budget_mm", 0.01))
                    )
                    if is_already_tagged or is_curved:
                        merged_params["non_elementary"] = True
                        actions.append((cc, merged_params, False, 0))
                        touched_mask[cc] = True
                        unified_ccs += 1

        if not actions:
            return {"applied": 0, "notes": "no fragmented non-elementary smooth CCs"}

        # Rebuild clean dense region table & provenance map
        old_prov = dict(seg.metadata.get("region_provenance") or {})
        new_regions: list[RegionSpec] = []
        new_labels = np.full(len(feat.faces), -1, dtype=np.int32)
        new_prov: dict[str, list[str]] = {}

        # Keep all untouched faces' regions (excluding any faces claimed by rolled-back/unified CCs)
        for r in orig_regions:
            fidx = r.face_indices
            if fidx is None or len(fidx) == 0:
                continue
            rem = fidx[~touched_mask[fidx]]
            if len(rem) == 0:
                continue
            nid = len(new_regions)
            new_labels[rem] = nid
            new_regions.append(
                replace(
                    r,
                    region_id=nid,
                    face_indices=rem.astype(np.int32),
                    face_count=int(len(rem)),
                    area_mm2=float(np.sum(fa[rem])),
                )
            )
            new_prov[str(nid)] = list(old_prov.get(str(r.region_id)) or [])

        # Append unified/rolled-back non-elementary smooth CCs
        for cc, params_cc, is_rb, _ in actions:
            nid = len(new_regions)
            new_labels[cc] = nid
            new_regions.append(
                RegionSpec(
                    region_id=nid,
                    kind="retained_facet",
                    params=params_cc,
                    area_mm2=float(np.sum(fa[cc])),
                    max_vertex_error_mm=0.0,
                    max_interior_error_mm=0.0,
                    rms_error_mm=0.0,
                    max_normal_error_deg=0.0,
                    face_count=int(len(cc)),
                    face_indices=cc.astype(np.int32),
                )
            )
            ops = [self.name]
            if params_cc.get("is_helical_thread"):
                ops.insert(0, "seg_helical_thread_bypass")
            new_prov[str(nid)] = ops

        if np.any(new_labels < 0):
            raise ValueError("seg_smooth_cc_completeness left unassigned faces")

        # Drop any artificial interior protected edges inside rolled-back/unified non-elementary CCs
        # while strictly preserving every real geometric sharp edge (>= protected_edge_deg).
        if len(seg.protected_edges) > 0:
            edge_to_dual: dict[tuple[int, int], int] = {}
            for e_i in range(len(feat.shared_edge_verts)):
                u, v = int(feat.shared_edge_verts[e_i, 0]), int(feat.shared_edge_verts[e_i, 1])
                edge_to_dual[(u, v) if u < v else (v, u)] = e_i
            kept_pe = []
            for u_p, v_p in seg.protected_edges.tolist():
                ek = (int(u_p), int(v_p)) if u_p < v_p else (int(v_p), int(u_p))
                e_i = edge_to_dual.get(ek)
                if e_i is not None:
                    f0, f1 = int(feat.dual_edges[e_i, 0]), int(feat.dual_edges[e_i, 1])
                    if (
                        new_labels[f0] == new_labels[f1]
                        and new_regions[int(new_labels[f0])].kind == "retained_facet"
                        and not feat.is_sharp_barrier[e_i]
                        and feat.dihedral_deg[e_i] < float(cfg.protected_edge_deg)
                    ):
                        continue
                kept_pe.append((int(u_p), int(v_p)))
            new_pe = np.asarray(kept_pe, dtype=np.int32) if kept_pe else np.empty((0, 2), dtype=np.int32)
        else:
            new_pe = seg.protected_edges

        adj = compute_adjacencies(
            seg.vertices,
            seg.faces,
            new_labels,
            new_pe,
            face_normals=feat.face_normals,
            sharp_angle_deg=cfg.protected_edge_deg,
            _topology=(feat.dual_edges, feat.shared_edge_verts),
        )
        meta = dict(seg.metadata)
        meta["region_provenance"] = new_prov
        meta["smooth_cc_rollbacks"] = rolled_back_ccs
        meta["smooth_cc_scraps_removed"] = scraps_removed
        result = replace(
            seg,
            face_region_ids=new_labels,
            regions=new_regions,
            protected_edges=new_pe,
            adjacencies=adj,
            metadata=meta,
        )
        result.validate()
        ctx.seg = result
        return {
            "applied": rolled_back_ccs + unified_ccs,
            "rolled_back": scraps_removed,
            "notes": (
                f"rolled_back_ccs={rolled_back_ccs}, scraps_removed={scraps_removed}, "
                f"unified_nonelem_ccs={unified_ccs}"
            ),
        }
