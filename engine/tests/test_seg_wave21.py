# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Wave 21 unit tests for Stage 1 residual recovery SegAtomicPasses."""
from __future__ import annotations

import math
import os
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from engine.solvers.wave6.v2_seg import SegConfig
from engine.solvers.wave6.v2_seg.features import extract_mesh_features
from engine.solvers.wave6.v2_seg.geometry import fit_plane
from engine.solvers.wave6.v2_seg.passes import (
    AnchoredPlanarFacetPass,
    CoplanarSubfacetPass,
    CreaseSplitAnalyticPass,
    SegPassContext,
    create_default_seg_registry,
)
from engine.solvers.wave6.v2_seg.schema import SCHEMA_VERSION, RegionSpec, SegmentationResult


def _scaled_cfg(scale: float) -> SegConfig:
    return SegConfig(
        tolerance_mm=0.02 * scale,
        fit_budget_mm=0.01 * scale,
        vertex_budget_mm=0.0038 * scale,
        sagitta_budget_mm=0.015 * scale,
        min_curved_area_mm2=0.35 * scale * scale,
    )


def _make_ctx(
    verts: np.ndarray,
    faces: np.ndarray,
    region_groups: list[tuple[str, list[int]]],
    *,
    scale: float = 1.0,
    seed: int = 21,
    extra_protected: list[tuple[int, int]] | None = None,
    protect_sharp: bool = True,
) -> SegPassContext:
    rot = Rotation.random(random_state=seed)
    v = rot.apply(np.asarray(verts, dtype=np.float64)) * scale + np.array([3.5, -2.0, 7.25])
    f = np.asarray(faces, dtype=np.int32)
    feat = extract_mesh_features(v, f)
    cfg = _scaled_cfg(scale)
    labels = np.full(len(f), -1, dtype=np.int32)
    regions: list[RegionSpec] = []
    for rid, (kind, fids) in enumerate(region_groups):
        arr = np.sort(np.asarray(fids, dtype=np.int32))
        labels[arr] = rid
        if kind == "plane":
            pf = fit_plane(feat.triangles[arr], irls=False)
            regions.append(
                RegionSpec(rid, "plane", pf.params, pf.area_mm2, pf.max_vertex_error_mm,
                           pf.max_interior_error_mm, pf.rms_error_mm, pf.max_normal_error_deg,
                           len(arr), arr)
            )
        else:
            regions.append(
                RegionSpec(rid, "retained_facet", {}, float(feat.face_areas[arr].sum()),
                           0.0, 0.0, 0.0, 0.0, len(arr), arr)
            )
    pe = feat.shared_edge_verts[feat.dihedral_deg >= cfg.protected_edge_deg] if protect_sharp else np.empty((0, 2), dtype=np.int32)
    if extra_protected:
        ep = np.sort(np.asarray(extra_protected, dtype=np.int32), axis=1)
        pe = np.unique(np.vstack((pe, ep)), axis=0) if len(pe) else np.unique(ep, axis=0)
    seg = SegmentationResult(
        SCHEMA_VERSION, "<memory>", "", cfg.tolerance_mm, cfg.fit_budget_mm,
        feat.vertices, feat.faces, labels, pe.astype(np.int32), regions, [],
        {"region_provenance": {str(r.region_id): ["prior"] for r in regions}},
    )
    seg.validate()
    return SegPassContext("post_select", feat, cfg, seg=seg)


def _run_pass(ctx: SegPassContext, pass_name: str):
    all_new = {
        CreaseSplitAnalyticPass.name,
        AnchoredPlanarFacetPass.name,
        CoplanarSubfacetPass.name,
    }
    disabled = ",".join(sorted(all_new - {pass_name}))
    with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES=disabled):
        reg = create_default_seg_registry()
    for nm in ("seg_anchored_quad", "seg_residual_strip"):
        reg.remove(nm)
    return next(rec for rec in reg.run_phase("post_select", ctx) if rec.pass_name == pass_name)


def _cylinder_plus_stray_tab(scale: float = 1.0, bend_deg: float = 40.0):
    """Build a cylinder arc sheet with 1 sharp-angled stray triangle attached along one rim edge."""
    n_u, n_v = 12, 3
    radius = 4.0
    ang_span = math.radians(110.0)
    us = np.linspace(0.0, ang_span, n_u + 1)
    vs = np.linspace(0.0, 3.0, n_v + 1)
    verts = [[radius * math.cos(u), radius * math.sin(u), z] for z in vs for u in us]
    faces = []
    stride = n_u + 1
    for j in range(n_v):
        for i in range(n_u):
            a = j * stride + i
            b = a + 1
            c = a + stride
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    # Attach 1 flap triangle on bottom edge (v=0, i=0..1) bent sharply outward
    p0, p1 = np.asarray(verts[0]), np.asarray(verts[1])
    mid = 0.5 * (p0 + p1)
    out = np.array([math.cos(0.5 * (us[0] + us[1])), math.sin(0.5 * (us[0] + us[1])), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    flap = mid + 0.8 * (math.cos(math.radians(bend_deg)) * down + math.sin(math.radians(bend_deg)) * out)
    idx_flap = len(verts)
    verts.append(flap.tolist())
    faces.append([1, 0, idx_flap])
    return _make_ctx(verts, faces, [("retained_facet", list(range(len(faces))))], scale=scale, seed=2101)


def _sphere_plus_stray_tab(scale: float = 1.0):
    """Build a spherical cap with 1 sharp-angled stray triangle attached on its rim."""
    n_u, n_v = 24, 12
    radius = 3.0
    us = np.linspace(0.0, math.radians(95.0), n_u + 1)
    vs = np.linspace(math.radians(20.0), math.radians(75.0), n_v + 1)
    verts = [
        [radius * math.cos(v) * math.cos(u), radius * math.cos(v) * math.sin(u), radius * math.sin(v)]
        for v in vs for u in us
    ]
    faces = []
    stride = n_u + 1
    for j in range(n_v):
        for i in range(n_u):
            a = j * stride + i
            b = a + 1
            c = a + stride
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    p0, p1 = np.asarray(verts[0]), np.asarray(verts[1])
    mid = 0.5 * (p0 + p1)
    radial = mid / np.linalg.norm(mid)
    # Tilt sharply outward by ~45 deg from the tangent plane so the seam is a true sharp crease.
    tang = np.cross(np.array([0.0, 0.0, 1.0]), radial)
    tang /= np.linalg.norm(tang)
    down = np.cross(tang, radial)
    down /= np.linalg.norm(down)
    flap = mid + 0.6 * (0.7 * radial - 0.7 * down)
    idx_flap = len(verts)
    verts.append(flap.tolist())
    faces.append([1, 0, idx_flap])
    return _make_ctx(verts, faces, [("retained_facet", list(range(len(faces))))], scale=scale, seed=2102)


def _anchored_flat_plate_ctx(scale: float = 1.0, *, warp_z: float = 0.0, missing_anchor: bool = False):
    """5-triangle flat rectangular plate whose boundary edges are all on open mesh boundary."""
    verts = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [2.0, 3.0, warp_z],
        [4.0, 3.0, 0.0],
    ]
    faces = [
        [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
    ]
    if missing_anchor:
        # Add an interior vertex (centroid of quad [0,1,4,3]) and fan it so one vertex is interior & unanchored.
        verts.append([1.0, 1.5, 0.0])
        faces = [
            [0, 1, 6], [1, 4, 6], [4, 3, 6], [3, 0, 6], [1, 2, 5], [1, 5, 4],
        ]
    return _make_ctx(verts, faces, [("retained_facet", list(range(len(faces))))], scale=scale, seed=2103)


def _bent_strip_with_flat_quad_ctx(
    scale: float = 1.0,
    *,
    quad_w: float = 2.0,
    quad_h: float = 2.0,
    bend_deg: float = 2.5,
    n_quads_flat: int = 1,
    warp_frac: float = 0.03,
    sharp_edge_anchor: bool = False,
):
    """Flat strip of n_quads_flat rectangles attached to two flanking bent rectangles."""
    # Vertices along x: left flank -> flat run -> right flank
    ang = math.radians(bend_deg)
    xs = [-1.0, 0.0]
    zs = [math.sin(ang) * 1.0, 0.0]
    for i in range(1, n_quads_flat + 1):
        xs.append(i * quad_w)
        zs.append(0.0)
    xs.append(n_quads_flat * quad_w + 1.0)
    zs.append(math.sin(ang) * 1.0)

    verts = []
    for i, (x, z) in enumerate(zip(xs, zs)):
        # Warp outer flank corners slightly so flanking panels are non-planar (retained)
        # while the inner flat run stays exact z=0.
        w_l = warp_frac * quad_h if i == 0 else 0.0
        w_r = warp_frac * quad_h if i == len(xs) - 1 else 0.0
        verts.append([x, 0.0, z + w_l])
        verts.append([x, quad_h, z + w_r])
    faces = []
    for i in range(len(xs) - 1):
        a = 2 * i
        faces.append([a, a + 2, a + 3])
        faces.append([a, a + 3, a + 1])
    extra = [(2, 3)] if sharp_edge_anchor else None
    return _make_ctx(
        verts, faces, [("retained_facet", list(range(len(faces))))],
        scale=scale, seed=2104, protect_sharp=False, extra_protected=extra,
    )


def _spindle_torus_plus_tab(scale: float = 1.0):
    """Self-intersecting spindle torus (R/r = 0.6 < 1.08) plus a sharp stray tab."""
    n_u, n_v = 16, 8
    R, r = 0.6, 1.0
    us = np.linspace(0.0, math.radians(90.0), n_u + 1)
    vs = np.linspace(math.radians(-40.0), math.radians(40.0), n_v + 1)
    verts = [
        [(R + r * math.cos(v)) * math.cos(u), (R + r * math.cos(v)) * math.sin(u), r * math.sin(v)]
        for v in vs for u in us
    ]
    faces = []
    stride = n_u + 1
    for j in range(n_v):
        for i in range(n_u):
            a = j * stride + i
            faces.append([a, a + 1, a + stride + 1])
            faces.append([a, a + stride + 1, a + stride])
    p0, p1 = np.asarray(verts[0]), np.asarray(verts[1])
    flap = 0.5 * (p0 + p1) + np.array([0.0, 0.0, -0.8])
    idx = len(verts)
    verts.append(flap.tolist())
    faces.append([1, 0, idx])
    return _make_ctx(verts, faces, [("retained_facet", list(range(len(faces))))], scale=scale, seed=2105)


class TestWave21SegPasses(unittest.TestCase):
    def test_ablation_switches_disable_each_pass_independently(self):
        for nm in (CreaseSplitAnalyticPass.name, AnchoredPlanarFacetPass.name, CoplanarSubfacetPass.name):
            with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES=nm):
                names = [p["name"] for p in create_default_seg_registry().list_specs()]
            self.assertNotIn(nm, names)
        with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES=""):
            names = [p["name"] for p in create_default_seg_registry().list_specs()]
        for nm in (CreaseSplitAnalyticPass.name, AnchoredPlanarFacetPass.name, CoplanarSubfacetPass.name):
            self.assertIn(nm, names)

    def test_crease_split_recovers_cylinder_and_sphere_so3_scaled(self):
        for scale in (0.25, 1.0, 10.0):
            ctx = _cylinder_plus_stray_tab(scale=scale)
            rec = _run_pass(ctx, CreaseSplitAnalyticPass.name)
            self.assertEqual(rec.applied, 1)
            kinds = {r.kind: r.face_count for r in ctx.seg.regions}
            self.assertEqual(kinds.get("cylinder"), 72)
            self.assertEqual(kinds.get("retained_facet"), 1)
            self.assertEqual(sum(r.face_count for r in ctx.seg.regions), len(ctx.feat.faces))

        ctx_s = _sphere_plus_stray_tab(scale=1.0)
        rec_s = _run_pass(ctx_s, CreaseSplitAnalyticPass.name)
        self.assertEqual(rec_s.applied, 1)
        kinds_s = {r.kind: r.face_count for r in ctx_s.seg.regions}
        self.assertEqual(kinds_s.get("sphere"), 24 * 12 * 2)
        self.assertEqual(kinds_s.get("retained_facet"), 1)

    def test_crease_split_rejects_spindle_torus(self):
        ctx = _spindle_torus_plus_tab(scale=1.0)
        _run_pass(ctx, CreaseSplitAnalyticPass.name)
        self.assertFalse(any(r.kind == "torus" for r in ctx.seg.regions))

    def test_anchored_planar_facet_so3_scaled_and_guards(self):
        for scale in (0.2, 1.0, 20.0):
            ctx = _anchored_flat_plate_ctx(scale=scale)
            rec = _run_pass(ctx, AnchoredPlanarFacetPass.name)
            self.assertEqual(rec.applied, 1)
            self.assertEqual(len(ctx.seg.regions), 1)
            self.assertEqual(ctx.seg.regions[0].kind, "plane")
            self.assertEqual(ctx.seg.metadata["region_provenance"]["0"], ["prior", AnchoredPlanarFacetPass.name])

        # Unanchored interior vertex must veto promotion.
        ctx_u = _anchored_flat_plate_ctx(scale=1.0, missing_anchor=True)
        rec_u = _run_pass(ctx_u, AnchoredPlanarFacetPass.name)
        self.assertEqual(rec_u.applied, 0)

        # Warped vertex beyond budget must veto promotion.
        ctx_w = _anchored_flat_plate_ctx(scale=1.0, warp_z=0.02)
        rec_w = _run_pass(ctx_w, AnchoredPlanarFacetPass.name)
        self.assertEqual(rec_w.applied, 0)

    def test_coplanar_subfacet_tier1_tier2_and_anti_flattening_guards(self):
        # Tier 2: isolated CAD quad (area = 4.0 >= 0.35, sharp trim anchor, bend = 2.5 >= 1.0 deg), SO(3) + scale invariant.
        for scale in (0.2, 1.0, 20.0):
            ctx = _bent_strip_with_flat_quad_ctx(
                scale=scale, quad_w=2.0, quad_h=2.0, bend_deg=2.5, n_quads_flat=1, sharp_edge_anchor=True
            )
            rec = _run_pass(ctx, CoplanarSubfacetPass.name)
            self.assertEqual(rec.applied, 1)
            planes = [r for r in ctx.seg.regions if r.kind == "plane"]
            self.assertEqual(len(planes), 1)
            self.assertEqual(planes[0].face_count, 2)
            self.assertEqual(sum(r.face_count for r in ctx.seg.regions if r.kind == "retained_facet"), 4)

        # Tier 2 anti-shredding: without a sharp/protected trim edge, a flat quad inside a smooth cylinder arc is vetoed.
        ctx_no_sharp = _bent_strip_with_flat_quad_ctx(
            scale=1.0, quad_w=2.0, quad_h=2.0, bend_deg=2.5, n_quads_flat=1, sharp_edge_anchor=False
        )
        self.assertEqual(_run_pass(ctx_no_sharp, CoplanarSubfacetPass.name).applied, 0)

        # Tier 1: multi-triangle ultra-flat strip (8 tris) even with mild 0.5 deg neighbor bend.
        ctx_t1 = _bent_strip_with_flat_quad_ctx(scale=1.0, quad_w=0.5, quad_h=1.0, bend_deg=0.5, n_quads_flat=4)
        rec_t1 = _run_pass(ctx_t1, CoplanarSubfacetPass.name)
        self.assertEqual(rec_t1.applied, 1)
        planes_t1 = [r for r in ctx_t1.seg.regions if r.kind == "plane"]
        self.assertEqual(len(planes_t1), 1)
        self.assertEqual(planes_t1[0].face_count, 8)

        # Anti-flattening: micro fillet quad (area = 0.01 < 0.35) MUST be rejected.
        ctx_micro = _bent_strip_with_flat_quad_ctx(scale=1.0, quad_w=0.1, quad_h=0.1, bend_deg=2.5, n_quads_flat=1)
        rec_micro = _run_pass(ctx_micro, CoplanarSubfacetPass.name)
        self.assertEqual(rec_micro.applied, 0)

        # Anti-flattening: flat quad with smooth 0.5 deg retained neighbors (< 1.0 deg) MUST be rejected by Tier 2.
        ctx_smooth = _bent_strip_with_flat_quad_ctx(scale=1.0, quad_w=2.0, quad_h=2.0, bend_deg=0.5, n_quads_flat=1, warp_frac=0.002)
        rec_smooth = _run_pass(ctx_smooth, CoplanarSubfacetPass.name)
        self.assertEqual(rec_smooth.applied, 0)


if __name__ == "__main__":
    unittest.main()
