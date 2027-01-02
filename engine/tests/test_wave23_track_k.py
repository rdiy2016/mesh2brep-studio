# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Synthetic unit tests for Wave 23 Track K ring-fillet speedup & ridge/pinch unlock.

No real STL parts, local paths, or external fixtures required.
"""
from __future__ import annotations

import math
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import csr_matrix

from engine.geometry_io import occt_available

if occt_available():
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    from scipy.spatial.transform import Rotation

    from engine.solvers.wave6.v2_brep.builder import _measure_area
    from engine.solvers.wave6.v2_brep.passes import freeform_bspline_pass as ff
    from engine.solvers.wave6.v2_brep.passes.base import V2PassContext


FAST_FLAG = "WAVE6_BSPLINE_RING_FAST_W23"
SPLIT_FLAG = "WAVE6_BSPLINE_RING_RIDGE_SPLIT_W23"
RING_FLAG = "WAVE6_BSPLINE_RING_FILLET"


def _make_ctx(
    points: np.ndarray,
    tris: np.ndarray,
    *,
    allow_bspline: bool = True,
    tol: float = 0.02,
    prot=None,
):
    ff_set = set(range(len(tris)))
    ff_keys = {tuple(sorted(t.tolist())) for t in tris}
    ctx = V2PassContext(
        phase="post_build_precluster",
        cfg=SimpleNamespace(allow_bspline_freeform=allow_bspline, tolerance_mm=tol),
        seg=None,
        source=None,
        verts_snap_arr=points,
        ret_work_faces=tris,
        stage1_freeform_tris=ff_set,
        stage1_freeform_tri_keys=ff_keys,
        prot_set=set(prot or ()),
    )

    def vertex(i):
        i = int(i)
        if i not in ctx.v_cache:
            p = points[i]
            ctx.v_cache[i] = BRepBuilderAPI_MakeVertex(
                gp_Pnt(float(p[0]), float(p[1]), float(p[2]))
            ).Vertex()
        return ctx.v_cache[i]

    def chord(a, b):
        a, b = int(a), int(b)
        key = (a, b) if a < b else (b, a)
        if key not in ctx.chord_cache:
            ctx.chord_cache[key] = BRepBuilderAPI_MakeEdge(vertex(key[0]), vertex(key[1])).Edge()
        edge = ctx.chord_cache[key]
        return edge if a < b else TopoDS.Edge_s(edge.Reversed())

    ctx.helpers.update(get_vertex=vertex, get_chord_edge=chord, measure_area=_measure_area)
    return ctx


def _make_ring_mesh(
    *,
    theta_span_deg: float = 190.0,
    n_th: int = 84,
    n_z: int = 16,
    radius_base: float = 15.0,
    z_height: float = 1.6,
    elementary_ridge: bool = False,
    bevel_lip_ridge: bool = False,
    pinch: bool = False,
):
    """Build a synthetic annular ring mesh for Track K tests."""
    thetas = np.linspace(0.0, math.radians(theta_span_deg), n_th + 1)
    zs = np.linspace(-0.5 * z_height, 0.5 * z_height, n_z + 1)
    verts = []
    for jz, z in enumerate(zs):
        v = z / (0.5 * z_height)  # [-1, 1]
        for th in thetas:
            if elementary_ridge:
                # Pure cylinder (v <= 0) meeting pure cone (v > 0) at ~24 deg ridge
                r = radius_base + (0.0 if v <= 0.0 else 0.36 * v)
            elif bevel_lip_ridge:
                # Smooth variable-radius freeform ring for v <= 0.625, with a ~24 deg
                # sharp bevel lip for v > 0.625 (only top 3 z-bands)
                r_smooth = (
                    radius_base
                    + 0.35 * (1.0 - 0.65 * v * v)
                    + 0.14 * math.sin(2.0 * th) * math.cos(0.45 * math.pi * v)
                )
                r = r_smooth + (0.0 if v <= 0.625 else 0.38 * (v - 0.625))
            else:
                r = (
                    radius_base
                    + 0.35 * (1.0 - 0.65 * v * v)
                    + 0.14 * math.sin(2.0 * th) * math.cos(0.45 * math.pi * v)
                    + 0.08 * math.cos(3.0 * th) * v
                )
            verts.append([r * math.cos(th), r * math.sin(th), z])
    pts = np.asarray(verts, dtype=np.float64)
    stride = len(thetas)
    tris = []
    for j in range(n_z):
        for i in range(n_th):
            if pinch and (i, j) in ((n_th // 2 - 1, n_z // 2 - 1), (n_th // 2, n_z // 2)):
                continue
            a = j * stride + i
            b = j * stride + i + 1
            c = (j + 1) * stride + i + 1
            d = (j + 1) * stride + i
            tris.extend([(a, b, c), (a, c, d)])
    return pts, np.asarray(tris, dtype=np.int64)


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestWave23TrackK(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            RING_FLAG: "1",
            FAST_FLAG: "1",
            SPLIT_FLAG: "1",
            "WAVE6_BSPLINE_FILLET_PATCH": "1",
            "WAVE6_BSPLINE_SMOOTH_BOUNDARIES": "0",
        })
        env.start()
        self.addCleanup(env.stop)

    def test_analytic_mode_strictly_disabled(self):
        pts, tris = _make_ring_mesh(bevel_lip_ridge=True)
        ctx = _make_ctx(pts, tris, allow_bspline=False)
        self.assertFalse(ff.FreeformBSplinePass().guard(ctx))
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(res["applied"], 0)
        self.assertEqual(len(ctx.retained_faces), 0)

    def test_sparse_cubic_bspline_basis_matches_scipy(self):
        rng = np.random.default_rng(123)
        u = np.concatenate(([0.0, 1.0], rng.random(500)))
        v = np.concatenate(([0.0, 1.0], rng.random(500)))
        ku = np.r_[[0.0] * 4, np.linspace(0.0, 1.0, 21)[1:-1], [1.0] * 4]
        kv = np.r_[[0.0] * 4, np.linspace(0.0, 1.0, 11)[1:-1], [1.0] * 4]
        su, sv = len(ku) - 4, len(kv) - 4
        sp_u = BSpline(ku, np.eye(su), 3)
        sp_v = BSpline(kv, np.eye(sv), 3)

        des_fast = ff._tensor_cubic_design_csr(u, v, ku, kv)
        des_ref = csr_matrix((sp_u(u)[:, :, None] * sp_v(v)[:, None, :]).reshape(len(u), -1))
        self.assertLess(abs(des_fast - des_ref).max(), 1e-13)

        poles = rng.standard_normal((su, sv, 3))
        pred_fast = des_fast @ poles.reshape(su * sv, 3)
        pred_ref = ff._eval_cyl_bspline_poles(sp_u, sp_v, u, v, poles)
        self.assertLess(float(np.max(np.abs(pred_fast - pred_ref))), 1e-12)

        cu, vu = ff._cubic_bspline_basis_sparse(u, ku, 0)
        _, vdu = ff._cubic_bspline_basis_sparse(u, ku, 1)
        cv, vv = ff._cubic_bspline_basis_sparse(v, kv, 0)
        _, vdv = ff._cubic_bspline_basis_sparse(v, kv, 1)
        p_loc = poles[cu[:, :, None], cv[:, None, :]]
        pu_fast = np.einsum("ni,nijk,nj->nk", vdu, p_loc, vv)
        pv_fast = np.einsum("ni,nijk,nj->nk", vu, p_loc, vdv)
        pu_ref = np.einsum("ni,ijk,nj->nk", sp_u.derivative(1)(u), poles, sp_v(v))
        pv_ref = np.einsum("ni,ijk,nj->nk", sp_u(u), poles, sp_v.derivative(1)(v))
        self.assertLess(float(np.max(np.abs(pu_fast - pu_ref))), 1e-11)
        self.assertLess(float(np.max(np.abs(pv_fast - pv_ref))), 1e-11)

    def test_fast_ablation_matches_exact_poles_and_early_exits_sharp_ridge(self):
        pts, tris = _make_ring_mesh(theta_span_deg=150.0, n_th=60, n_z=12)
        with patch.dict(os.environ, {FAST_FLAG: "0", SPLIT_FLAG: "0"}):
            ctx0 = _make_ctx(pts, tris)
            res0 = ff.FreeformBSplinePass().apply(ctx0)
        with patch.dict(os.environ, {FAST_FLAG: "1", SPLIT_FLAG: "0"}):
            ctx1 = _make_ctx(pts, tris)
            res1 = ff.FreeformBSplinePass().apply(ctx1)
        self.assertEqual(res0["applied"], 1)
        self.assertEqual(res1["applied"], 1)
        self.assertEqual(ctx0.consumed_ret_tris, ctx1.consumed_ret_tris)
        bs0 = BRepAdaptor_Surface(ctx0.retained_faces[0]).BSpline()
        bs1 = BRepAdaptor_Surface(ctx1.retained_faces[0]).BSpline()
        self.assertEqual((bs0.NbUPoles(), bs0.NbVPoles()), (bs1.NbUPoles(), bs1.NbVPoles()))
        max_dp = 0.0
        for iu in range(1, bs0.NbUPoles() + 1):
            for iv in range(1, bs0.NbVPoles() + 1):
                max_dp = max(max_dp, bs0.Pole(iu, iv).Distance(bs1.Pole(iu, iv)))
        self.assertLess(max_dp, 1e-9)

        # Elementary cylinder-cone sharp ridge must be rejected quickly (< 2.0s)
        pts_s, tris_s = _make_ring_mesh(elementary_ridge=True)
        ctx_s = _make_ctx(pts_s, tris_s)
        t0 = time.perf_counter()
        res_s = ff.FreeformBSplinePass().apply(ctx_s)
        dt = time.perf_counter() - t0
        self.assertNotIn("ring_faces=", res_s["notes"])
        self.assertLess(dt, 2.0, f"sharp-ridge rejection too slow: {dt:.2f}s")

    def test_ridge_split_unlocks_variable_radius_ring_with_bevel_lip(self):
        pts, tris = _make_ring_mesh(theta_span_deg=110.0, n_th=48, n_z=16, bevel_lip_ridge=True)
        with patch.dict(os.environ, {SPLIT_FLAG: "0"}):
            ctx_off = _make_ctx(pts, tris)
            res_off = ff.FreeformBSplinePass().apply(ctx_off)
        self.assertNotIn("ring_faces=", res_off["notes"])

        ctx_on = _make_ctx(pts, tris)
        res_on = ff.FreeformBSplinePass().apply(ctx_on)
        self.assertIn("ring_faces=", res_on["notes"])
        self.assertGreater(len(ctx_on.consumed_ret_tris), int(0.70 * len(tris)))
        self.assertGreater(len(ctx_on.consumed_ret_tris), len(ctx_off.consumed_ret_tris))
        for f in ctx_on.retained_faces:
            self.assertTrue(BRepCheck_Analyzer(f).IsValid())
            self.assertEqual(BRepAdaptor_Surface(f).GetType(), GeomAbs_BSplineSurface)
            it = TopExp_Explorer(f, TopAbs_EDGE)
            while it.More():
                e = TopoDS.Edge_s(it.Current())
                if not BRep_Tool.Degenerated_s(e):
                    self.assertLessEqual(float(BRep_Tool.Tolerance_s(e)), 0.015)
                it.Next()

    def test_pinched_shallow_arc_ring_unlock_and_ablation(self):
        # 105-deg pinched arc with <= 512 tris has min_n_dot > 0.22, raw_loops == [],
        # and is not a negative-Gaussian-curvature saddle (so _try_saddle skips it).
        pts, tris = _make_ring_mesh(theta_span_deg=105.0, n_th=26, n_z=9, pinch=True)
        self.assertLessEqual(len(tris), 512)
        self.assertEqual(ff._extract_directed_loops(tris.tolist()), [])
        with patch.dict(os.environ, {SPLIT_FLAG: "0"}):
            ctx_off = _make_ctx(pts, tris)
            res_off = ff.FreeformBSplinePass().apply(ctx_off)
        self.assertEqual(res_off["applied"], 0)

        ctx_on = _make_ctx(pts, tris)
        res_on = ff.FreeformBSplinePass().apply(ctx_on)
        self.assertIn("ring_faces=", res_on["notes"])
        self.assertEqual(ctx_on.consumed_ret_tris, set(range(len(tris))))
        for f in ctx_on.retained_faces:
            self.assertTrue(BRepCheck_Analyzer(f).IsValid())

    def test_rotation_translation_scale_invariance_and_protected_edge_guard(self):
        pts, tris = _make_ring_mesh(theta_span_deg=110.0, n_th=48, n_z=16, bevel_lip_ridge=True)
        for scale, rotvec in ((0.5, [0.8, -0.3, 0.5]), (1.8, [-0.6, 0.9, -0.2])):
            with self.subTest(scale=scale):
                p = Rotation.from_rotvec(rotvec).apply(pts * scale) + np.array([-8.0, 5.5, 3.2])
                ctx = _make_ctx(p, tris, tol=0.02 * scale)
                res = ff.FreeformBSplinePass().apply(ctx)
                self.assertIn("ring_faces=", res["notes"])
                self.assertGreater(len(ctx.consumed_ret_tris), int(0.70 * len(tris)))
                for f in ctx.retained_faces:
                    self.assertTrue(BRepCheck_Analyzer(f).IsValid())

        # Protected internal edge must prevent ring splitting across it
        t0 = tris[0].tolist()
        prot_edge = (min(t0[1], t0[2]), max(t0[1], t0[2]))
        ctx_p = _make_ctx(pts, tris, prot={prot_edge})
        res_p = ff.FreeformBSplinePass().apply(ctx_p)
        self.assertNotIn("ring_faces=", res_p["notes"])


if __name__ == "__main__":
    unittest.main()
