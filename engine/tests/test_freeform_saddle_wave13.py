# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Synthetic pinched graph patches. No models or external files required."""
from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from engine.geometry_io import occt_available

if occt_available():
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Shell
    from OCP.gp import gp_Pnt
    from scipy.spatial.transform import Rotation

    from engine.solvers.wave6.v2_brep.builder import _measure_area
    from engine.solvers.wave6.v2_brep.passes import freeform_bspline_pass as ff
    from engine.solvers.wave6.v2_brep.passes.base import V2PassContext


FLAG = "WAVE6_BSPLINE_SADDLE_FIT"


def _grid():
    xy = np.array([(i - 4, j - 3) for j in range(7) for i in range(9)], dtype=float)
    x, y = xy.T
    points = np.column_stack((x, y, .006*x*y + .001*(x*x - y*y)))
    tris = []
    for j in range(6):
        for i in range(8):
            # Two holes touching only at one vertex.
            if (i, j) in ((3, 2), (4, 3)):
                continue
            a = j * 9 + i
            tris.extend(((a, a+1, a+10), (a, a+10, a+9)))
    return points, np.asarray(tris)


def _context(points, tris, source=None):
    ctx = V2PassContext(
        phase="post_build_precluster",
        cfg=SimpleNamespace(allow_bspline_freeform=True, tolerance_mm=.02),
        seg=SimpleNamespace(vertices=source) if source is not None else None,
        source=None, verts_snap_arr=points, ret_work_faces=tris,
        stage1_freeform_tris=set(range(len(tris))),
        stage1_freeform_tri_keys={tuple(sorted(t)) for t in tris},
    )

    def vertex(i):
        if i not in ctx.v_cache:
            ctx.v_cache[i] = BRepBuilderAPI_MakeVertex(gp_Pnt(*points[i])).Vertex()
        return ctx.v_cache[i]

    def chord(a, b):
        key = tuple(sorted((a, b)))
        if key not in ctx.chord_cache:
            ctx.chord_cache[key] = BRepBuilderAPI_MakeEdge(*map(vertex, key)).Edge()
        edge = ctx.chord_cache[key]
        return edge if a < b else TopoDS.Edge_s(edge.Reversed())

    ctx.helpers.update(get_vertex=vertex, get_chord_edge=chord, measure_area=_measure_area)
    return ctx


def _incidence(ctx, key):
    edge = ctx.chord_cache[key]
    orientations = []
    for face in ctx.retained_faces:
        it = TopExp_Explorer(face, TopAbs_EDGE)
        while it.More():
            if it.Current().IsSame(edge):
                orientations.append(it.Current().Orientation())
            it.Next()
    return orientations


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestFreeformSaddle(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {FLAG: "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_pinched_hyperbolic_paraboloid_rotation_and_scale(self):
        points, tris = _grid()
        self.assertFalse(ff._extract_directed_loops(tris))
        for scale, angle in ((1., 0.), (.2, 1.3), (3., -2.1)):
            with self.subTest(scale=scale):
                rotation = Rotation.from_rotvec(np.array([.31, -.72, .48]) * angle)
                p = rotation.apply(points * scale) + [4., -7., 2.]
                ctx = _context(p, tris)
                ctx.cfg.tolerance_mm *= scale
                result = ff.FreeformBSplinePass().apply(ctx)
                self.assertEqual(result["applied"], 2)
                self.assertEqual(ctx.consumed_ret_tris, set(range(len(tris))))
                for face in ctx.retained_faces:
                    self.assertTrue(BRepCheck_Analyzer(face).IsValid())
                    self.assertEqual(BRepAdaptor_Surface(face).GetType(), GeomAbs_BSplineSurface)
                # The entire original outline survives and each new cut is
                # a single shared edge used exactly twice in opposite senses.
                edges = {}
                for tri in tris:
                    for a, b in zip(tri, np.roll(tri, 1)):
                        k = tuple(sorted((a, b)))
                        edges[k] = edges.get(k, 0) + 1
                self.assertTrue({k for k in edges if edges[k] == 1} <= ctx.chord_cache.keys())
                for k in ctx.chord_cache:
                    uses = _incidence(ctx, k)
                    self.assertEqual(len(uses), edges[k])
                    self.assertEqual(len(set(uses)), len(uses))

    def test_crease_and_protected_edge_survive_alternate_paths(self):
        p, tris = _grid()
        ctx = _context(p, tris)
        ctx.prot_set.add((10, 20))
        ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(len(_incidence(ctx, (10, 20))), 2)
        p[:, 2] += .4 * np.maximum(p[:, 0], 0.)
        ctx = _context(p, tris)
        ff.FreeformBSplinePass().apply(ctx)
        self.assertIsNone(ff._saddle_fit(p, p, tris, .02))
        for a in (4, 13, 40, 49):
            self.assertEqual(len(_incidence(ctx, (a, a+9))), 2)

    def test_high_leverage_vertex_fails_leave_one_out(self):
        p, tris = _grid()
        p[0, 2] += .014
        centered = p - p.mean(0)
        x, y, z = (centered @ np.linalg.svd(centered, full_matrices=False)[2].T).T
        matrix = np.column_stack((np.ones(len(x)), x, y, x*x, x*y, y*y))
        error = matrix @ np.linalg.lstsq(matrix, z, rcond=None)[0] - z
        self.assertLess(abs(error).max(), .012)
        self.assertIsNone(ff._saddle_fit(p, p, tris, .02))
        ctx = _context(p, tris)
        self.assertEqual(ff.FreeformBSplinePass().apply(ctx)["applied"], 0)
        self.assertFalse(ctx.chord_cache)

    def test_coarse_diagonals_rejected_despite_exact_vertices(self):
        p, tris = _grid()
        # Opposite diagonals have errors of opposite sign at mid-span.
        p[:, :2] *= 2
        p[:, 2] = .015 * p[:, 0] * p[:, 1]
        tris[:2] = [(0, 1, 9), (1, 10, 9)]
        self.assertIsNone(ff._saddle_fit(p, p, tris, .02))

    def test_strict_never_constructs_splines(self):
        ctx = _context(*_grid())
        ctx.cfg.allow_bspline_freeform = False
        with patch.object(ff, "_saddle_fit") as fit, patch.object(ff, "Geom_BSplineSurface") as spline:
            self.assertFalse(ff.FreeformBSplinePass().guard(ctx))
            self.assertEqual(ff.FreeformBSplinePass().apply(ctx)["applied"], 0)
            fit.assert_not_called()
            spline.assert_not_called()
        self.assertFalse(ctx.retained_faces)

    def test_ablation_and_default(self):
        ctx = _context(*_grid())
        os.environ[FLAG] = "0"
        with patch.object(ff, "_saddle_fit") as fit:
            self.assertEqual(ff.FreeformBSplinePass().apply(ctx)["applied"], 0)
            fit.assert_not_called()
        self.assertFalse(ctx.consumed_ret_tris)
        del os.environ[FLAG]
        self.assertEqual(ff.FreeformBSplinePass().apply(ctx)["applied"], 2)

    def test_shared_cut_and_planar_neighbors_close_a_valid_solid(self):
        p, tris = _grid()
        # Restore the two missing cells as analytic fallback triangles.
        # Their edges are already owned by planar faces when the pass runs.
        n = len(p)
        points = np.vstack((p, np.column_stack((p[:, :2], -np.ones(n)))))
        other = [(a, a+1, a+10) for a in (21, 31)] + [(a, a+10, a+9) for a in (21, 31)]
        ctx = _context(points, tris)
        ctx.ret_work_faces = np.vstack((tris, other))
        rim = (list(range(9)) + list(range(17, 63, 9)) + list(range(61, 53, -1))
               + list(range(45, 0, -9)))

        def plane(loop):
            wire = BRepBuilderAPI_MakeWire()
            for a, b in zip(loop, loop[1:] + loop[:1]):
                wire.Add(ctx.helpers["get_chord_edge"](a, b))
            return BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()

        neighbors = [plane(t) for t in other]
        neighbors.extend(plane((b, a, a+n, b+n)) for a, b in zip(rim, rim[1:] + rim[:1]))
        neighbors.append(plane([v+n for v in reversed(rim)]))
        self.assertEqual(ff.FreeformBSplinePass().apply(ctx)["applied"], 2)
        self.assertEqual(ctx.consumed_ret_tris, set(range(len(tris))))
        shell = TopoDS_Shell()
        builder = BRep_Builder()
        builder.MakeShell(shell)
        for f in neighbors + ctx.retained_faces:
            builder.Add(shell, f)
        self.assertTrue(BRep_Tool.IsClosed_s(shell))
        shell.Closed(True)
        solid = BRepBuilderAPI_MakeSolid(shell).Solid()
        self.assertTrue(BRepCheck_Analyzer(solid).IsValid())

    def test_second_chart_failure_restores_shared_topology(self):
        ctx = _context(*_grid())
        edge = ctx.helpers["get_chord_edge"](0, 1)
        vertex = ctx.v_cache[0]

        def snapshot():
            return (BRep_Tool.Tolerance_s(vertex), BRep_Tool.Tolerance_s(edge),
                    edge.TShape().Curves().Size(), set(ctx.v_cache), set(ctx.chord_cache))

        before = snapshot()
        with patch.dict(ctx.helpers, measure_area=lambda f: 0. if ctx.retained_faces else _measure_area(f)):
            outcome = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(outcome["rolled_back"], 1)
        self.assertEqual(outcome["applied"], 0)
        self.assertFalse(ctx.retained_faces)
        self.assertFalse(ctx.consumed_ret_tris)
        self.assertEqual(snapshot(), before)
        self.assertEqual(ff.FreeformBSplinePass().apply(ctx)["applied"], 2)
