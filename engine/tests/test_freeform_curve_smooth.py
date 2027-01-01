# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Synthetic shared trim tests. No external meshes or STEP files required."""
from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from engine.geometry_io import occt_available

if occt_available():
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAbs import GeomAbs_BSplineCurve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    from scipy.spatial.transform import Rotation

    from engine.solvers.wave6.v2_brep.builder import _measure_area
    from engine.solvers.wave6.v2_brep.passes import freeform_bspline_pass as ff
    from engine.solvers.wave6.v2_brep.passes.base import V2PassContext


FLAG = "WAVE6_BSPLINE_SMOOTH_BOUNDARIES"


def _fixture(rotation=None, scale=1., second_patch=False):
    """A parabolic strip meeting a planar wall or a second tilted strip."""
    xyz = []
    triangles = []
    for j, y in enumerate((0., .5, 1., -.5, -1.) if second_patch else (0., .5, 1.)):
        for i, x in enumerate(np.linspace(-1., 1., 9)):
            xyz.append([x, y, .04 * x * x + min(y, 0.)])
            if not i or not j:
                continue
            a = (j - 1 if j != 3 else 0) * 9 + i - 1
            b = j * 9 + i - 1
            cells = [(a, a + 1, b + 1), (a, b + 1, b)]
            triangles.extend(cells if y > 0. else [cell[::-1] for cell in cells])
    xyz.extend([[-1., 0., -1.], [1., 0., -1.]])
    points = np.array(xyz) * scale
    if rotation is not None:
        points = rotation.apply(points) + [4., -2., 7.]
    ctx = V2PassContext(
        phase="post_build_precluster", seg=None, source=None,
        cfg=SimpleNamespace(allow_bspline_freeform=True, tolerance_mm=.02 * scale),
        verts_snap_arr=points, ret_work_faces=np.array(triangles),
        stage1_freeform_tris=set(range(len(triangles))),
        stage1_freeform_tri_keys={tuple(sorted(t)) for t in triangles},
    )

    def vertex(i):
        if i not in ctx.v_cache:
            ctx.v_cache[i] = BRepBuilderAPI_MakeVertex(gp_Pnt(*points[i])).Vertex()
        return ctx.v_cache[i]

    def chord(a, b):
        key = tuple(sorted((a, b)))
        if key not in ctx.chord_cache:
            ctx.chord_cache[key] = BRepBuilderAPI_MakeEdge(*map(vertex, key)).Edge()
        e = ctx.chord_cache[key]
        return e if a < b else TopoDS.Edge_s(e.Reversed())

    ctx.helpers.update(get_vertex=vertex, get_chord_edge=chord, measure_area=_measure_area)
    if not second_patch:
        ring = list(range(8, -1, -1)) + [27, 28]
        wire = BRepBuilderAPI_MakeWire()
        for a, b in zip(ring, ring[1:] + ring[:1]):
            wire.Add(chord(a, b))
        plane = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
        unit = SimpleNamespace(outer_loop=ring, hole_loops=[])
        ctx.analytic_faces.append((unit, plane))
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


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestFreeformBoundary(unittest.TestCase):
    def _run(self, ctx, enabled=True):
        with patch.dict(os.environ, {FLAG: "1" if enabled else "0"}):
            return ff.FreeformBSplinePass().apply(ctx)

    def _check_pair(self, ctx, faces):
        a, b = faces
        for f in faces:
            self.assertTrue(BRepCheck_Analyzer(f).IsValid())
            self.assertEqual(len(_curves(f)), 1)
        edge = _curves(a)[0]
        self.assertTrue(edge.IsSame(_curves(b)[0]))
        self.assertTrue(BRepCheck_Analyzer(edge).IsValid())
        self.assertTrue(BRep_Tool.SameRange_s(edge))
        self.assertTrue(BRep_Tool.SameParameter_s(edge))
        curve = BRepAdaptor_Curve(edge)
        self.assertEqual(curve.Degree(), 3)
        self.assertLessEqual(BRep_Tool.Tolerance_s(edge), .008)
        for v, i, t in ((TopExp.FirstVertex_s(edge), 0, 0.), (TopExp.LastVertex_s(edge), 8, 1.)):
            self.assertTrue(v.IsSame(ctx.v_cache[i]))
            self.assertLess(curve.Value(t).Distance(BRep_Tool.Pnt_s(v)), 1e-10)
        for f in faces:
            pc = BRepAdaptor_Curve2d(edge, f)
            surface = BRep_Tool.Surface_s(f)
            for t in np.linspace(0., 1., 101):
                gap = curve.Value(t).Distance(surface.Value(*pc.Value(t).Coord()))
                self.assertLessEqual(gap, BRep_Tool.Tolerance_s(edge))
        return np.array([curve.Value(t).Coord() for t in np.linspace(0., 1., 33)])

    def test_rotated_scaled_and_reversed(self):
        reference = None
        for rot, scale in [(None, 1.), (Rotation.from_rotvec([1.2, -.8, .55]), .3),
                           (Rotation.from_rotvec([.4, .7, -1.1]), 2.)]:
            ctx = _fixture(rot, scale)
            unit, plane = ctx.analytic_faces[0]
            ctx.analytic_faces[0] = (unit, TopoDS.Face_s(plane.Reversed()))
            ring = unit.outer_loop.copy()
            result = self._run(ctx)
            self.assertEqual(result["applied"], 1, result)
            self.assertIs(ctx.analytic_faces[0][0], unit)
            self.assertEqual(unit.outer_loop, ring)
            pts = self._check_pair(ctx, [ctx.retained_faces[0], ctx.analytic_faces[0][1]])
            if rot is None:
                reference = pts
            else:
                np.testing.assert_allclose(rot.inv().apply(pts - [4., -2., 7.]) / scale,
                                           reference, atol=1e-9)

    def test_two_fitted_faces(self):
        ctx = _fixture(second_patch=True)
        with patch.dict(os.environ):
            os.environ.pop(FLAG, None)
            result = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(result["applied"], 2, result)
        self._check_pair(ctx, ctx.retained_faces)

    def test_mixed_pool_does_not_consume_fallback_strip(self):
        ctx = _fixture(second_patch=True)
        ctx.stage1_freeform_tris = set(range(32))
        ctx.stage1_freeform_tri_keys = {tuple(sorted(t)) for t in ctx.ret_work_faces[:32]}
        result = self._run(ctx)
        self.assertEqual(result["applied"], 1, result)
        self.assertEqual(ctx.consumed_ret_tris, set(range(32)))
        self.assertFalse(_curves(ctx.retained_faces[0]))

    def test_corners_cusps_branches_and_short_runs(self):
        points = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [3, 2],
                           [3, 3], [3, 2.2], [2, 1]])
        keys = [(i, i + 1) for i in range(7)]
        def runs(edges, locks):
            return list(ff._smooth_runs(edges, points, locks))

        self.assertEqual(runs(keys, set()), [[0, 1, 2, 3], [3, 4, 5, 6]])
        self.assertEqual(runs(keys + [(2, 8)], {5}), [])
        self.assertEqual(runs(keys[:2], set()), [])

    def test_protected_chord_and_locked_vertex(self):
        ctx = _fixture()
        ctx.prot_set.add((3, 4))
        ctx.locked_exact_v.add(6)
        self._run(ctx)
        curves = _curves(ctx.retained_faces[0])
        self.assertEqual(len(curves), 1)
        self.assertTrue(TopExp.LastVertex_s(curves[0]).IsSame(ctx.v_cache[3]))
        self.assertTrue(BRepCheck_Analyzer(ctx.analytic_faces[0][1]).IsValid())

    def test_ablation_and_second_face_failure_leave_chords_intact(self):
        ctx = _fixture()
        unit, plane = ctx.analytic_faces[0]
        with patch.object(ff, "_smooth_boundaries", side_effect=AssertionError):
            result = self._run(ctx, False)
        self.assertEqual(result["applied"], 1)
        fitted = ctx.retained_faces[0]
        self.assertFalse(_curves(fitted))
        self.assertIs(ctx.analytic_faces[0][1], plane)
        before = [BRep_Tool.Tolerance_s(v) for v in ctx.v_cache.values()]
        with patch.object(ff, "_splice_face", wraps=ff._splice_face) as splice:
            ctx.helpers["measure_area"] = Mock(side_effect=[1., 1., 1., 1.5])
            self.assertEqual(ff._smooth_boundaries(ctx, 0), (0, 1))
            self.assertEqual(splice.call_count, 2)
        self.assertIs(ctx.retained_faces[0], fitted)
        self.assertEqual(ctx.analytic_faces, [(unit, plane)])
        self.assertEqual(before, [BRep_Tool.Tolerance_s(v) for v in ctx.v_cache.values()])
        self.assertFalse(_curves(fitted) or _curves(plane))

    def test_failed_batch_retries_only_safe_chains(self):
        ctx = _fixture()
        self._run(ctx, False)
        ctx.seam_vertices.add(4)
        original = ff._splice_face

        def reject_first(face, chain, edge, builder):
            if TopExp.FirstVertex_s(edge).IsSame(ctx.v_cache[0]):
                raise ValueError("failed first trim")
            return original(face, chain, edge, builder)

        with patch.object(ff, "_splice_face", side_effect=reject_first):
            self.assertEqual(ff._smooth_boundaries(ctx, 0), (1, 1))
        for face in (ctx.retained_faces[0], ctx.analytic_faces[0][1]):
            self.assertTrue(BRepCheck_Analyzer(face).IsValid())
            edge, = _curves(face)
            self.assertTrue(TopExp.FirstVertex_s(edge).IsSame(ctx.v_cache[4]))
            self.assertTrue(TopExp.LastVertex_s(edge).IsSame(ctx.v_cache[8]))

    def test_subdivided_crease_keeps_source_sites(self):
        ctx = _fixture()
        self._run(ctx, False)
        ctx.curved_subdiv_chains = {(i, i + 2): [i, i + 1, i + 2] for i in range(0, 8, 2)}
        ctx.prot_set.update(ctx.curved_subdiv_chains)
        self.assertEqual(ff._smooth_boundaries(ctx, 0), (1, 0))
        edge, = _curves(ctx.retained_faces[0])
        c = BRepAdaptor_Curve(edge)
        points = ctx.verts_snap_arr[:9]
        lengths = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        for i in range(0, 9, 2):
            self.assertLess(c.Value(lengths[i] / lengths[-1]).Distance(gp_Pnt(*points[i])), 1e-10)

    def test_strict_tolerance_rejects_overshoot(self):
        ctx = _fixture()
        self._run(ctx, False)
        ctx.cfg.tolerance_mm = .0004
        fitted = ctx.retained_faces[0]
        self.assertEqual(ff._smooth_boundaries(ctx, 0), (0, 1))
        self.assertIs(ctx.retained_faces[0], fitted)
        self.assertFalse(_curves(fitted))

    def test_analytic_mode_and_fallback_are_ineligible(self):
        ctx = _fixture()
        ctx.cfg.allow_bspline_freeform = False
        before = ctx.analytic_faces.copy()
        ctx.helpers.clear()
        self.assertFalse(ff.FreeformBSplinePass().guard(ctx))
        self.assertEqual(self._run(ctx)["applied"], 0)
        ctx.cfg.allow_bspline_freeform = True
        ctx.stage1_freeform_tris.clear()
        self.assertEqual(self._run(ctx)["applied"], 0)
        self.assertEqual(ctx.analytic_faces, before)
        self.assertFalse(ctx.retained_faces or ctx.consumed_ret_tris)
