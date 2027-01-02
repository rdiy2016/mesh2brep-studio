# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Synthetic tests for Wave 22 freeform corner-split curves and ring fillets.

No real STL parts, local paths, or external fixtures required.
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from engine.geometry_io import occt_available

if occt_available():
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAbs import GeomAbs_BSplineCurve, GeomAbs_BSplineSurface
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    from scipy.spatial.transform import Rotation

    from engine.solvers.wave6.v2_brep.builder import _measure_area
    from engine.solvers.wave6.v2_brep.passes import freeform_bspline_pass as ff
    from engine.solvers.wave6.v2_brep.passes.base import V2PassContext


CURVE_FLAG = "WAVE6_BSPLINE_CORNER_SPLIT_CURVES"
RING_FLAG = "WAVE6_BSPLINE_RING_FILLET"


def _make_ctx(
    points: np.ndarray,
    tris: np.ndarray,
    *,
    allow_bspline: bool = True,
    tol: float = 0.02,
    ff_tris=None,
    prot=None,
):
    if ff_tris is None:
        ff_set = set(range(len(tris)))
        ff_keys = {tuple(sorted(t.tolist())) for t in tris}
    else:
        ff_set = set(ff_tris)
        ff_keys = {tuple(sorted(tris[i].tolist())) for i in ff_set}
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
            ctx.v_cache[i] = BRepBuilderAPI_MakeVertex(gp_Pnt(float(p[0]), float(p[1]), float(p[2]))).Vertex()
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


def _curves(face):
    result = []
    it = TopExp_Explorer(face, TopAbs_EDGE)
    while it.More():
        e = TopoDS.Edge_s(it.Current())
        if BRepAdaptor_Curve(e).GetType() == GeomAbs_BSplineCurve:
            result.append(e)
        it.Next()
    return result


def _corner_crease_fixture(rotation=None, scale: float = 1.0, corner_turn: bool = True):
    """Smooth parabolic strip meeting a planar wall along a homogeneous protected crease.

    When corner_turn=True, the protected chain has an explicit 90-deg corner at
    its midpoint vertex, so smoothing must emit 2 separate cubic curves meeting
    exactly at the corner vertex.
    """
    if not corner_turn:
        xyz = []
        tris = []
        for j, y in enumerate((0.0, 0.5, 1.0)):
            for x in np.linspace(-1.0, 1.0, 9):
                xyz.append([x, y, 0.04 * x * x])
        for j in (1, 2):
            for i in range(1, 9):
                a = (j - 1) * 9 + i - 1
                b = j * 9 + i - 1
                tris.extend([(a, a + 1, b + 1), (a, b + 1, b)])
        xyz.extend([[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0]])
        rim = list(range(9))
        prot = {(i, i + 1) for i in range(8)}
        plane_ring = list(range(8, -1, -1)) + [27, 28]
        points = np.asarray(xyz, dtype=np.float64) * scale
        if rotation is not None:
            points = rotation.apply(points) + np.array([3.5, -2.0, 5.0])
        ctx = _make_ctx(points, np.asarray(tris, dtype=np.int64), tol=0.02 * scale, prot=prot)
        wm = BRepBuilderAPI_MakeWire()
        for u, v in zip(plane_ring, plane_ring[1:] + plane_ring[:1]):
            wm.Add(ctx.helpers["get_chord_edge"](u, v))
        plane = BRepBuilderAPI_MakeFace(wm.Wire(), True).Face()
        ctx.analytic_faces.append((SimpleNamespace(outer_loop=plane_ring, hole_loops=[]), plane))
        return ctx, rim, []

    # Smooth wings with a 31-deg crease at x=0 (splits into 2 smooth runs on the planar wall).
    xyz = []
    tris = []
    for j, y in enumerate((0.0, 0.5, 1.0)):
        for x in np.linspace(-1.5, 1.5, 13):
            z = 0.28 * abs(x) + 0.03 * x * x
            xyz.append([x, y, z])
    for j in (1, 2):
        for i in range(1, 13):
            a = (j - 1) * 13 + i - 1
            b = j * 13 + i - 1
            tris.extend([(a, a + 1, b + 1), (a, b + 1, b)])
    # Planar wall at y=0, z below min(z)
    xyz.extend([[-1.5, 0.0, -1.0], [1.5, 0.0, -1.0]])
    points = np.asarray(xyz, dtype=np.float64) * scale
    if rotation is not None:
        points = rotation.apply(points) + np.array([-2.5, 4.0, 1.5])
    prot = {(i, i + 1) for i in range(12)}
    plane_ring = list(range(12, -1, -1)) + [39, 40]
    ctx = _make_ctx(points, np.asarray(tris, dtype=np.int64), tol=0.02 * scale, prot=prot)
    wm = BRepBuilderAPI_MakeWire()
    for u, v in zip(plane_ring, plane_ring[1:] + plane_ring[:1]):
        wm.Add(ctx.helpers["get_chord_edge"](u, v))
    plane = BRepBuilderAPI_MakeFace(wm.Wire(), True).Face()
    ctx.analytic_faces.append((SimpleNamespace(outer_loop=plane_ring, hole_loops=[]), plane))
    # Corner vertex is index 6 (x=0, slope jumps from -0.28 to +0.28 -> ~31.3 deg turn > 18 deg)
    return ctx, list(range(13)), [6]


def _make_folded_ring_mesh(
    *,
    theta_span_deg: float = 190.0,
    n_th: int = 84,
    n_z: int = 16,
    radius_base: float = 15.0,
    z_height: float = 1.6,
    inward: bool = False,
    pinch: bool = False,
    sharp_ridge: bool = False,
    closed: bool = False,
    var_amp: float = 0.14,
):
    """Build a synthetic folded cylindrical/variable-radius ring fillet mesh."""
    if closed:
        thetas = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    else:
        thetas = np.linspace(0.0, math.radians(theta_span_deg), n_th + 1)
    zs = np.linspace(-0.5 * z_height, 0.5 * z_height, n_z + 1)
    verts = []
    for z in zs:
        v = (z / (0.5 * z_height))  # [-1, 1]
        for th in thetas:
            if sharp_ridge:
                # ~24-deg cone-cylinder ridge right at v=0 (< 26 deg connectivity threshold,
                # so the ring fitter itself must reject it via normal/CV gates).
                r = radius_base + (0.0 if v <= 0.0 else 0.36 * v)
            else:
                r = (
                    radius_base
                    + 0.35 * (1.0 - 0.65 * v * v)
                    + var_amp * math.sin(2.0 * th) * math.cos(0.45 * math.pi * v)
                    + 0.08 * math.cos(3.0 * th) * v
                )
            verts.append([r * math.cos(th), r * math.sin(th), z])
    pts = np.asarray(verts, dtype=np.float64)
    stride = len(thetas)
    tris = []
    ni_max = n_th if closed else n_th
    for j in range(n_z):
        for i in range(ni_max):
            if pinch and (i, j) in ((ni_max // 2 - 1, n_z // 2 - 1), (ni_max // 2, n_z // 2)):
                continue
            i1 = (i + 1) % stride
            a = j * stride + i
            b = j * stride + i1
            c = (j + 1) * stride + i1
            d = (j + 1) * stride + i
            if inward:
                tris.extend([(a, c, b), (a, d, c)])
            else:
                tris.extend([(a, b, c), (a, c, d)])
    return pts, np.asarray(tris, dtype=np.int64)


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestFreeformWave22CornerSplitCurves(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "WAVE6_BSPLINE_SMOOTH_BOUNDARIES": "1",
            CURVE_FLAG: "1",
        })
        env.start()
        self.addCleanup(env.stop)

    def test_analytic_mode_strictly_disabled(self):
        ctx, _, _ = _corner_crease_fixture(corner_turn=False)
        ctx.cfg.allow_bspline_freeform = False
        self.assertFalse(ff.FreeformBSplinePass().guard(ctx))
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(res["applied"], 0)
        self.assertFalse(ctx.retained_faces)

    def test_env_switch_off_keeps_protected_chords(self):
        ctx, _, _ = _corner_crease_fixture(corner_turn=False)
        with patch.dict(os.environ, {CURVE_FLAG: "0"}):
            res = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(res["applied"], 1)
        self.assertEqual(_curves(ctx.retained_faces[0]), [])
        self.assertEqual(_curves(ctx.analytic_faces[0][1]), [])

    def test_smooth_protected_chain_replaced_by_single_cubic(self):
        for rot, scale in (
            (None, 1.0),
            (Rotation.from_rotvec([0.9, -0.5, 0.7]), 0.35),
            (Rotation.from_rotvec([-0.4, 1.1, 0.2]), 2.5),
        ):
            with self.subTest(scale=scale):
                ctx, rim, _ = _corner_crease_fixture(rotation=rot, scale=scale, corner_turn=False)
                res = ff.FreeformBSplinePass().apply(ctx)
                self.assertEqual(res["applied"], 1)
                self.assertEqual(ctx.compaction.get("bspline_prot_curves"), 1)
                for f in (ctx.retained_faces[0], ctx.analytic_faces[0][1]):
                    self.assertTrue(BRepCheck_Analyzer(f).IsValid())
                    self.assertEqual(len(_curves(f)), 1)
                edge = _curves(ctx.retained_faces[0])[0]
                self.assertTrue(edge.IsSame(_curves(ctx.analytic_faces[0][1])[0]))
                self.assertTrue(BRepCheck_Analyzer(edge).IsValid())
                self.assertTrue(BRep_Tool.SameRange_s(edge))
                self.assertTrue(BRep_Tool.SameParameter_s(edge))
                self.assertEqual(BRepAdaptor_Curve(edge).Degree(), 3)
                self.assertLessEqual(BRep_Tool.Tolerance_s(edge), 0.008)
                self.assertTrue(TopExp.FirstVertex_s(edge).IsSame(ctx.v_cache[rim[0]]))
                self.assertTrue(TopExp.LastVertex_s(edge).IsSame(ctx.v_cache[rim[-1]]))
                crv = BRepAdaptor_Curve(edge)
                for f in (ctx.retained_faces[0], ctx.analytic_faces[0][1]):
                    pc = BRepAdaptor_Curve2d(edge, f)
                    surf = BRep_Tool.Surface_s(f)
                    for t in np.linspace(0.0, 1.0, 101):
                        gap = crv.Value(t).Distance(surf.Value(*pc.Value(t).Coord()))
                        self.assertLessEqual(gap, BRep_Tool.Tolerance_s(edge))

    def test_corner_splits_protected_chain_into_two_subruns(self):
        ctx, rim, corners = _corner_crease_fixture(corner_turn=True)
        # Ensure the two smooth wings fit as two planes/patches or one V-patch; force split check
        # directly on two valid smooth faces sharing the corner-bearing protected rim.
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertGreaterEqual(res["applied"], 1)
        plane = ctx.analytic_faces[0][1]
        self.assertTrue(BRepCheck_Analyzer(plane).IsValid())
        curves = _curves(plane)
        self.assertEqual(len(curves), 2)
        corner_v = ctx.v_cache[corners[0]]
        for e in curves:
            self.assertTrue(BRepCheck_Analyzer(e).IsValid())
            self.assertTrue(BRep_Tool.SameRange_s(e))
            self.assertTrue(BRep_Tool.SameParameter_s(e))
            ends = (TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e))
            self.assertTrue(any(v.IsSame(corner_v) for v in ends))

    def test_locked_vertex_and_failed_commit_rollback(self):
        ctx, rim, _ = _corner_crease_fixture(corner_turn=False)
        ctx.locked_exact_v.add(4)
        ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(len(_curves(ctx.retained_faces[0])), 2)
        self.assertEqual(ctx.compaction.get("bspline_prot_curves"), 2)

        ctx2, _, _ = _corner_crease_fixture(corner_turn=False)
        with patch.dict(os.environ, {"WAVE6_BSPLINE_SMOOTH_BOUNDARIES": "0"}):
            ff.FreeformBSplinePass().apply(ctx2)
        fitted = ctx2.retained_faces[0]
        unit, plane = ctx2.analytic_faces[0]
        before = [BRep_Tool.Tolerance_s(v) for v in ctx2.v_cache.values()]
        with patch.object(ff, "_splice_face", wraps=ff._splice_face):
            ctx2.helpers["measure_area"] = Mock(side_effect=[1.0, 1.0, 1.0, 1.6])
            self.assertEqual(ff._smooth_boundaries(ctx2, 0), (0, 1))
        self.assertIs(ctx2.retained_faces[0], fitted)
        self.assertEqual(ctx2.analytic_faces, [(unit, plane)])
        self.assertEqual(before, [BRep_Tool.Tolerance_s(v) for v in ctx2.v_cache.values()])
        self.assertFalse(_curves(fitted) or _curves(plane))


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestFreeformWave22RingFillet(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            RING_FLAG: "1",
            "WAVE6_BSPLINE_FILLET_PATCH": "1",
            "WAVE6_BSPLINE_SMOOTH_BOUNDARIES": "0",
        })
        env.start()
        self.addCleanup(env.stop)

    def test_analytic_mode_strictly_disabled(self):
        pts, tris = _make_folded_ring_mesh()
        ctx = _make_ctx(pts, tris, allow_bspline=False)
        self.assertFalse(ff.FreeformBSplinePass().guard(ctx))
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(res["applied"], 0)
        self.assertEqual(len(ctx.retained_faces), 0)

    def test_env_switch_off_blocks_ring_fillet(self):
        pts, tris = _make_folded_ring_mesh()
        with patch.dict(os.environ, {RING_FLAG: "0"}):
            ctx = _make_ctx(pts, tris)
            res = ff.FreeformBSplinePass().apply(ctx)
        self.assertNotIn("ring_faces=", res["notes"])

    def test_outward_and_inward_folded_rings_fit_accurately(self):
        for inward in (False, True):
            with self.subTest(inward=inward):
                pts, tris = _make_folded_ring_mesh(inward=inward)
                ctx = _make_ctx(pts, tris)
                res = ff.FreeformBSplinePass().apply(ctx)
                self.assertEqual(res["applied"], 1, res)
                self.assertIn("ring_faces=1", res["notes"])
                self.assertEqual(ctx.consumed_ret_tris, set(range(len(tris))))
                face = ctx.retained_faces[0]
                self.assertTrue(BRepCheck_Analyzer(face).IsValid())
                adapt = BRepAdaptor_Surface(face)
                self.assertEqual(adapt.GetType(), GeomAbs_BSplineSurface)
                bs = adapt.BSpline()
                self.assertGreater(bs.NbUKnots(), 2)
                self.assertGreater(bs.NbVKnots(), 2)
                it = TopExp_Explorer(face, TopAbs_EDGE)
                max_etol = 0.0
                while it.More():
                    e = TopoDS.Edge_s(it.Current())
                    if not BRep_Tool.Degenerated_s(e):
                        max_etol = max(max_etol, float(BRep_Tool.Tolerance_s(e)))
                    it.Next()
                self.assertLessEqual(max_etol, 0.015)

    def test_pinched_folded_ring_shared_cut_charts(self):
        pts, tris = _make_folded_ring_mesh(pinch=True)
        self.assertEqual(ff._extract_directed_loops(tris.tolist()), [])
        ctx = _make_ctx(pts, tris)
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(res["applied"], 2, res)
        self.assertIn("ring_faces=2", res["notes"])
        self.assertEqual(ctx.consumed_ret_tris, set(range(len(tris))))
        bs0 = BRepAdaptor_Surface(ctx.retained_faces[0]).BSpline()
        bs1 = BRepAdaptor_Surface(ctx.retained_faces[1]).BSpline()
        self.assertEqual(bs0.NbUPoles(), bs1.NbUPoles())
        self.assertEqual(bs0.NbVPoles(), bs1.NbVPoles())
        for iu in range(1, bs0.NbUPoles() + 1):
            for iv in range(1, bs0.NbVPoles() + 1):
                self.assertLessEqual(bs0.Pole(iu, iv).Distance(bs1.Pole(iu, iv)), 1e-12)
        for f in ctx.retained_faces:
            self.assertTrue(BRepCheck_Analyzer(f).IsValid())

    def test_closed_360_ring_splits_into_sectors(self):
        pts, tris = _make_folded_ring_mesh(n_th=144, n_z=14, closed=True)
        ctx = _make_ctx(pts, tris)
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertGreaterEqual(res["applied"], 2, res)
        self.assertIn("ring_faces=", res["notes"])
        self.assertEqual(ctx.consumed_ret_tris, set(range(len(tris))))
        for f in ctx.retained_faces:
            self.assertTrue(BRepCheck_Analyzer(f).IsValid())

    def test_rotation_translation_and_scale_invariance(self):
        pts, tris = _make_folded_ring_mesh()
        for scale, rotvec in ((0.45, [0.7, -0.4, 0.9]), (1.6, [-0.9, 0.6, -0.3])):
            with self.subTest(scale=scale):
                rot = Rotation.from_rotvec(rotvec)
                p = rot.apply(pts * scale) + np.array([12.0, -7.5, 4.2])
                ctx = _make_ctx(p, tris, tol=0.02 * scale)
                res = ff.FreeformBSplinePass().apply(ctx)
                self.assertEqual(res["applied"], 1, res)
                self.assertIn("ring_faces=1", res["notes"])
                self.assertTrue(BRepCheck_Analyzer(ctx.retained_faces[0]).IsValid())

    def test_rejects_sharp_ridge_fallback_and_protected_internal_cut(self):
        pts_s, tris_s = _make_folded_ring_mesh(n_z=16, sharp_ridge=True)
        ctx_s = _make_ctx(pts_s, tris_s)
        res_s = ff.FreeformBSplinePass().apply(ctx_s)
        self.assertNotIn("ring_faces=", res_s["notes"])

        pts_f, tris_f = _make_folded_ring_mesh()
        ctx_f = _make_ctx(pts_f, tris_f, ff_tris=set())
        self.assertEqual(ff.FreeformBSplinePass().apply(ctx_f)["applied"], 0)

        pts_p, tris_p = _make_folded_ring_mesh(pinch=True)
        t0 = tris_p[0].tolist()
        prot_edge = (min(t0[1], t0[2]), max(t0[1], t0[2]))
        ctx_p = _make_ctx(pts_p, tris_p, prot={prot_edge})
        res_p = ff.FreeformBSplinePass().apply(ctx_p)
        # Ring fitter must refuse to cut across a protected internal edge
        self.assertNotIn("ring_faces=", res_p["notes"])


if __name__ == "__main__":
    unittest.main()
