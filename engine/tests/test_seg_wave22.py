# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Wave 22 unit tests for SoftCreaseAnalyticPass and AnchoredSliverPlanePass."""
from __future__ import annotations

import math
import os
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from engine.solvers.wave6.v2_seg import SegConfig
from engine.solvers.wave6.v2_seg.features import extract_mesh_features
from engine.solvers.wave6.v2_seg.passes import (
    AnchoredSliverPlanePass,
    SegPassContext,
    SoftCreaseAnalyticPass,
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
    *,
    scale: float = 1.0,
    seed: int = 22,
    protect_sharp: bool = True,
) -> SegPassContext:
    rot = Rotation.random(random_state=seed)
    v = rot.apply(np.asarray(verts, dtype=np.float64)) * scale + np.array([-4.0, 6.25, 1.5])
    f = np.asarray(faces, dtype=np.int32)
    feat = extract_mesh_features(v, f)
    cfg = _scaled_cfg(scale)
    labels = np.zeros(len(f), dtype=np.int32)
    reg = RegionSpec(
        0,
        "retained_facet",
        {},
        float(feat.face_areas.sum()),
        0.0,
        0.0,
        0.0,
        0.0,
        len(f),
        np.arange(len(f), dtype=np.int32),
    )
    pe = (
        feat.shared_edge_verts[feat.dihedral_deg >= cfg.protected_edge_deg]
        if protect_sharp
        else np.empty((0, 2), dtype=np.int32)
    )
    seg = SegmentationResult(
        SCHEMA_VERSION,
        "<memory>",
        "",
        cfg.tolerance_mm,
        cfg.fit_budget_mm,
        feat.vertices,
        feat.faces,
        labels,
        pe.astype(np.int32),
        [reg],
        [],
        {"region_provenance": {"0": ["prior"]}},
    )
    seg.validate()
    return SegPassContext("post_select", feat, cfg, seg=seg)


def _run_only(ctx: SegPassContext, pass_name: str):
    all_wave = (
        "seg_crease_split_analytic",
        "seg_anchored_planar_facet",
        "seg_coplanar_subfacet",
        "seg_anchored_quad",
        "seg_residual_strip",
        SoftCreaseAnalyticPass.name,
        AnchoredSliverPlanePass.name,
    )
    disabled = ",".join(nm for nm in all_wave if nm != pass_name)
    with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES=disabled):
        reg = create_default_seg_registry()
    return next(rec for rec in reg.run_phase("post_select", ctx) if rec.pass_name == pass_name)


def _cylinder_plus_soft_flap(scale: float = 1.0, crease_deg: float = 8.0, radius: float = 8.0, n_u: int = 16):
    """Cylinder arc sheet attached to a flat apron bent by `crease_deg` (< 15 deg protected threshold)."""
    n_v = 3
    ang_span = math.radians(32.0)
    us = np.linspace(0.0, ang_span, n_u + 1)
    vs = np.linspace(0.0, 4.0, n_v + 1)
    verts = [[radius * math.cos(u), radius * math.sin(u), z] for z in vs for u in us]
    faces = []
    stride = n_u + 1
    for j in range(n_v):
        for i in range(n_u):
            a = j * stride + i
            faces.append([a, a + 1, a + stride + 1])
            faces.append([a, a + stride + 1, a + stride])
    # Attach a 3-row soft-creased apron along u=0 edge bent outward by crease_deg (< 15 deg).
    t0 = np.array([-math.sin(us[0]), math.cos(us[0]), 0.0])
    r0 = np.array([math.cos(us[0]), math.sin(us[0]), 0.0])
    ang = math.radians(crease_deg)
    apron_dir = -math.cos(ang) * t0 + math.sin(ang) * r0
    apron_ids = []
    for j in range(n_v + 1):
        p = np.asarray(verts[j * stride]) + 1.5 * apron_dir
        apron_ids.append(len(verts))
        verts.append(p.tolist())
    for j in range(n_v):
        a = j * stride
        b = (j + 1) * stride
        faces.append([apron_ids[j], a, b])
        faces.append([apron_ids[j], b, apron_ids[j + 1]])
    return _make_ctx(verts, faces, scale=scale, seed=2201)


def _torus_plus_soft_flap(scale: float = 1.0, major_r: float = 6.0, minor_r: float = 1.0, crease_deg: float = 9.0):
    """Torus patch attached along a soft crease (< 15 deg) to a flat apron."""
    n_u, n_v = 24, 16
    us = np.linspace(0.0, math.radians(55.0), n_u + 1)
    vs = np.linspace(math.radians(-30.0), math.radians(30.0), n_v + 1)
    verts = [
        [
            (major_r + minor_r * math.cos(v)) * math.cos(u),
            (major_r + minor_r * math.cos(v)) * math.sin(u),
            minor_r * math.sin(v),
        ]
        for v in vs
        for u in us
    ]
    faces = []
    stride = n_u + 1
    for j in range(n_v):
        for i in range(n_u):
            a = j * stride + i
            faces.append([a, a + 1, a + stride + 1])
            faces.append([a, a + stride + 1, a + stride])
    # Attach a soft-creased apron along u=0 edge.
    ang = math.radians(crease_deg)
    apron_ids = []
    for j, v in enumerate(vs):
        p = np.asarray(verts[j * stride])
        radial = np.array([math.cos(v), 0.0, math.sin(v)])
        tang = np.array([0.0, -1.0, 0.0])
        p_out = p + 0.8 * (math.cos(ang) * tang + math.sin(ang) * radial)
        apron_ids.append(len(verts))
        verts.append(p_out.tolist())
    for j in range(n_v):
        a = j * stride
        b = (j + 1) * stride
        faces.append([apron_ids[j], a, b])
        faces.append([apron_ids[j], b, apron_ids[j + 1]])
    return _make_ctx(verts, faces, scale=scale, seed=2202)


def _anchored_plate_with_sliver(scale: float = 1.0, *, sliver_tilt_deg: float = 2.5, big_tilt_deg: float = 0.0, interior_vert: bool = False):
    """Large flat anchored plate plus a tiny tilted boundary sliver (< 5% area)."""
    s_len = 0.04
    dz = s_len * math.tan(math.radians(sliver_tilt_deg))
    verts_clean = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [0.0, 3.0, 0.0],
        [0.12, 3.0, 0.0],
        [2.0, 3.0, 0.0],
        [4.0, 3.0, 0.0],
        [0.06, 3.0 + s_len, dz],
    ]
    if big_tilt_deg > 0.0:
        z_t = 2.0 * math.tan(math.radians(big_tilt_deg))
        verts_clean[2][2] = z_t
        verts_clean[6][2] = z_t
    faces_clean = [
        [0, 1, 5],
        [0, 5, 4],
        [0, 4, 3],
        [1, 2, 6],
        [1, 6, 5],
        [3, 4, 7],
    ]
    if interior_vert:
        verts_clean.append([1.0, 1.5, 0.0])
        faces_clean = [
            [0, 1, 8], [1, 5, 8], [5, 4, 8], [4, 3, 8], [3, 0, 8],
            [1, 2, 6], [1, 6, 5], [3, 4, 7],
        ]
    return _make_ctx(verts_clean, faces_clean, scale=scale, seed=2203)


class TestWave22SegPasses(unittest.TestCase):
    def test_ablation_switches_disable_each_pass_independently(self):
        for nm in (SoftCreaseAnalyticPass.name, AnchoredSliverPlanePass.name):
            with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES=nm):
                names = [p["name"] for p in create_default_seg_registry().list_specs()]
            self.assertNotIn(nm, names)
        with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES=""):
            names = [p["name"] for p in create_default_seg_registry().list_specs()]
        for nm in (SoftCreaseAnalyticPass.name, AnchoredSliverPlanePass.name):
            self.assertIn(nm, names)

    def test_soft_crease_recovers_cylinder_so3_and_scale_invariant(self):
        for scale in (0.25, 1.0, 10.0):
            ctx = _cylinder_plus_soft_flap(scale=scale, crease_deg=8.0)
            rec = _run_only(ctx, SoftCreaseAnalyticPass.name)
            self.assertEqual(rec.applied, 1)
            cyls = [r for r in ctx.seg.regions if r.kind == "cylinder"]
            self.assertEqual(len(cyls), 1)
            self.assertEqual(cyls[0].face_count, 96)
            self.assertEqual(sum(r.face_count for r in ctx.seg.regions), len(ctx.feat.faces))

    def test_soft_crease_recovers_torus_and_rejects_spindle_and_extreme(self):
        # Valid torus (R/r = 6.0) separated by 9 deg soft crease must be recovered.
        ctx_ok = _torus_plus_soft_flap(scale=1.0, major_r=6.0, minor_r=1.0, crease_deg=9.0)
        rec_ok = _run_only(ctx_ok, SoftCreaseAnalyticPass.name)
        self.assertEqual(rec_ok.applied, 1)
        self.assertTrue(any(r.kind == "torus" for r in ctx_ok.seg.regions))

        # Spindle torus (R/r = 0.6 < 1.08) must be rejected.
        ctx_sp = _torus_plus_soft_flap(scale=1.0, major_r=0.6, minor_r=1.0, crease_deg=9.0)
        _run_only(ctx_sp, SoftCreaseAnalyticPass.name)
        self.assertFalse(any(r.kind == "torus" for r in ctx_sp.seg.regions))

        # Extreme torus (R/r = 60 > 40) must be rejected as degenerate torus.
        ctx_big = _torus_plus_soft_flap(scale=1.0, major_r=60.0, minor_r=1.0, crease_deg=9.0)
        _run_only(ctx_big, SoftCreaseAnalyticPass.name)
        self.assertFalse(any(r.kind == "torus" for r in ctx_big.seg.regions))

    def test_soft_crease_rejects_smooth_step_without_crease_gap(self):
        # A flap bent by only 2.0 deg (same order as cylinder internal step 2.0 deg) has no crease gap.
        ctx = _cylinder_plus_soft_flap(scale=1.0, crease_deg=2.0, n_u=16)
        rec = _run_only(ctx, SoftCreaseAnalyticPass.name)
        self.assertEqual(rec.applied, 0)

    def test_anchored_sliver_plane_so3_scaled_and_guards(self):
        for scale in (0.2, 1.0, 10.0):
            ctx = _anchored_plate_with_sliver(scale=scale, sliver_tilt_deg=2.5)
            rec = _run_only(ctx, AnchoredSliverPlanePass.name)
            self.assertEqual(rec.applied, 1)
            self.assertEqual(len(ctx.seg.regions), 1)
            self.assertEqual(ctx.seg.regions[0].kind, "plane")
            self.assertEqual(
                ctx.seg.metadata["region_provenance"]["0"],
                ["prior", AnchoredSliverPlanePass.name],
            )

        # Real bend exceeding area-weighted mean normal cap must be rejected.
        ctx_bent = _anchored_plate_with_sliver(scale=1.0, sliver_tilt_deg=2.5, big_tilt_deg=1.5)
        self.assertEqual(_run_only(ctx_bent, AnchoredSliverPlanePass.name).applied, 0)

        # Unanchored interior vertex must be rejected.
        ctx_un = _anchored_plate_with_sliver(scale=1.0, sliver_tilt_deg=2.5, interior_vert=True)
        self.assertEqual(_run_only(ctx_un, AnchoredSliverPlanePass.name).applied, 0)


if __name__ == "__main__":
    unittest.main()
