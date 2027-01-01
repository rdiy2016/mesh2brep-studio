# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Synthetic open cylinder islands in a quadratic saddle, with shared OCCT trims."""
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
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from OCP.TopoDS import TopoDS_Face
    from OCP.gp import gp_Ax3, gp_Dir, gp_Elips, gp_Pnt, gp_Pnt2d
    from scipy.spatial.transform import Rotation

    from engine.solvers.wave6.v2_brep.passes import freeform_bspline_pass as ff
    from engine.tests.test_freeform_saddle_wave13 import _context, _incidence


FLAG = "WAVE6_BSPLINE_ABSORB_SPURIOUS_CYL"
FIT = "WAVE6_BSPLINE_SADDLE_FIT"
ABSORB = "WAVE6_BSPLINE_SADDLE_ABSORB"


def _panel(scale=1., angle=0., *, true=False, extent=4, second=False):
    # The central 2 x 2 cells agree with a cylinder to within 0.0021,
    # but the opposite curvature becomes unambiguous three rings out.
    n = 2 * extent + 1
    x, y = np.array([(i - extent, j - extent) for j in range(n) for i in range(n)], float).T
    radius = 125.
    z = .004 * (x*x - y*y)
    cylinder = radius - np.sqrt(radius**2 - x*x) - .002
    inner = (abs(x) <= 1) & (abs(y) <= 1)
    if true:
        z[inner] = cylinder[inner]
    rot = Rotation.from_rotvec(np.array([.46, -.52, .71]) * angle)
    offset = np.array([3., -1., 7.])

    def world(p):
        return rot.apply(np.asarray(p) * scale) + offset

    source = world(np.column_stack((x, y, z)))
    z[inner] = cylinder[inner]
    snapped = world(np.column_stack((x, y, z)))
    free, island, extra = [], [], []
    for a in range(n*(n-1)):
        if a % n == n-1:
            continue
        target = free
        if -1 <= x[a] < 1 and -1 <= y[a] < 1:
            target = island
        elif second and 2 <= x[a] < 4 and -1 <= y[a] < 1:
            target = extra
        target.extend(((a, a+1, a+n+1), (a, a+n+1, a+n)))

    ctx = _context(snapped, np.array(free + extra), source)
    ctx.stage1_freeform_tris = set(range(len(free)))
    ctx.stage1_freeform_tri_keys = {tuple(sorted(t)) for t in free}
    ctx.cfg.tolerance_mm *= scale
    ctx.faces = np.array(free + extra + island)
    ctx.seg.regions = []

    def region(uid, start):
        r = SimpleNamespace(kind="cylinder", region_id=uid, orig_region_id=uid,
                            face_indices=np.arange(start, start+8), hole_loops=[],
                            unit_id=uid, params={"radius": radius * scale})
        ctx.seg.regions.append(r)
        return r

    unit = region(10, len(free) + len(extra))
    if second:
        region(11, len(free))
        ctx.demoted_rids.add(11)
    loop, = ff._extract_directed_loops(island)
    ax = gp_Ax3(gp_Pnt(*world([0., 0., radius-.002])), gp_Dir(*rot.apply([0., -1., 0.])),
                gp_Dir(*rot.apply([0., 0., 1.])))
    support = Geom_CylindricalSurface(ax, radius * scale)
    builder = BRep_Builder()
    face = TopoDS_Face()
    builder.MakeFace(face, support, 1.e-7)
    wire = BRepBuilderAPI_MakeWire()
    uv = np.column_stack((np.pi + np.arcsin(x / radius), -y * scale))
    for a, b in zip(loop, loop[1:] + loop[:1]):
        edge = ctx.helpers["get_chord_edge"](a, b)
        i, j = sorted((a, b))
        poles = ff.TColgp_Array1OfPnt2d(1, 2)
        poles.SetValue(1, gp_Pnt2d(*uv[i]))
        poles.SetValue(2, gp_Pnt2d(*uv[j]))
        knots = ff.TColStd_Array1OfReal(1, 2)
        knots.SetValue(1, 0.)
        knots.SetValue(2, np.linalg.norm(snapped[i] - snapped[j]))
        mult = ff.TColStd_Array1OfInteger(1, 2)
        mult.SetValue(1, 2)
        mult.SetValue(2, 2)
        pc = ff.Geom2d_BSplineCurve(poles, knots, mult, 1)
        builder.UpdateEdge(edge, pc, face, .0011 * scale)
        builder.UpdateVertex(ctx.helpers["get_vertex"](a), .0011 * scale)
        wire.Add(edge)
        ctx.analytic_boundary_edges.add((i, j))
        ctx.directed_edge_owner[a, b] = unit.unit_id
    builder.Add(face, wire.Wire().Reversed())
    face.Reverse()
    ctx.analytic_faces.append((unit, face))
    return ctx


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestSpuriousCylinder(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {FIT: "1", ABSORB: "1", "WAVE6_BSPLINE_SMOOTH_BOUNDARIES": "0"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(FLAG, None)

    def assert_kept(self, ctx):
        original = ctx.analytic_faces[0][1]
        edges = dict(ctx.chord_cache)
        ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(ctx.compaction["bspline_absorbed_cylinders"], 0)
        self.assertTrue(ctx.analytic_faces[0][1].IsSame(original))
        for key, edge in edges.items():
            self.assertTrue(ctx.chord_cache[key].IsSame(edge))

    def test_default_absorbs_complete_cylinder_under_similarity(self):
        for scale, angle in ((1., 0.), (.23, -2.), (1.4, 1.7)):
            with self.subTest(scale=scale):
                ctx = _panel(scale, angle)
                self.assertTrue(BRepCheck_Analyzer(ctx.analytic_faces[0][1]).IsValid())
                outline = ctx.helpers["get_chord_edge"](0, 1)
                ctx.prot_set.add((0, 1))
                result = ff.FreeformBSplinePass().apply(ctx)
                self.assertEqual(result["applied"], 1)
                self.assertEqual(ctx.compaction["bspline_absorbed_cylinders"], 1)
                self.assertEqual(ctx.compaction["bspline_absorbed_planes"], 0)
                self.assertFalse(ctx.analytic_faces)
                self.assertFalse(ctx.directed_edge_owner)
                self.assertFalse(ctx.analytic_boundary_edges)
                self.assertEqual(ctx.consumed_ret_tris, set(range(120)))
                face, = ctx.retained_faces
                self.assertTrue(BRepCheck_Analyzer(face).IsValid())
                surface = BRepAdaptor_Surface(face)
                self.assertEqual(surface.GetType(), GeomAbs_BSplineSurface)
                self.assertEqual((surface.UDegree(), surface.VDegree()), (3, 3))
                self.assertEqual(len(ctx.chord_cache), 32)
                self.assertTrue(ctx.chord_cache[0, 1].IsSame(outline))
                self.assertEqual(len(_incidence(ctx, (0, 1))), 1)

    def test_all_four_opt_in_gates(self):
        for flag in (FLAG, FIT, ABSORB, None):
            with self.subTest(flag=flag), patch.dict(os.environ, {flag: "0"} if flag else {}):
                ctx = _panel()
                ctx.cfg.allow_bspline_freeform = flag is not None
                with patch.object(ff, "_saddle_cylinders") as attempt:
                    self.assert_kept(ctx)
                    attempt.assert_not_called()

    def test_true_tangent_cylinder_survives_despite_saddle_neighbors(self):
        ctx = _panel(true=True)
        self.assertFalse(ff._saddle_cylinders(ctx, .02))
        self.assert_kept(ctx)

    def test_failed_or_accurate_refit_is_not_evidence(self):
        for fit in (None, SimpleNamespace(max_vertex_error_mm=.18)):
            with self.subTest(fit=fit), patch("engine.solvers.wave6.v2_seg.geometry.fit_cylinder",
                                             return_value=fit) as refit:
                self.assert_kept(_panel())
                refit.assert_called_once()

    def test_protected_edge_cannot_be_erased_via_alternate_path(self):
        for source in ("seg", "builder"):
            ctx = _panel()
            edge = next(iter(ctx.chord_cache))
            if source == "seg":
                ctx.seg.protected_edges = np.array([edge[::-1]])
            else:
                ctx.prot_set.add(edge)
            self.assert_kept(ctx)

    def test_crease_stays_on_the_boundary_in_both_footprints(self):
        for source in (True, False):
            ctx = _panel()
            edge, chord = next(iter(ctx.chord_cache.items()))
            i, tri = next((i, t) for i, t in enumerate(ctx.ret_work_faces) if set(edge) <= set(t))
            opposite, = set(tri).difference(edge)
            points = ctx.seg.vertices if source else ctx.verts_snap_arr
            points[opposite, 2] += .7
            ff.FreeformBSplinePass().apply(ctx)
            self.assertNotIn(i, ctx.consumed_ret_tris)
            self.assertTrue(chord.IsSame(ctx.chord_cache[edge]))
            self.assertEqual(len(_incidence(ctx, edge)), 1)

    def test_internal_exact_line_requires_two_complete_opposite_uses(self):
        ctx = _panel()
        edge = ctx.helpers["get_chord_edge"](0, 2)
        reverse = ff.TopoDS.Edge_s(edge.Reversed())
        runs = {(0, 1): ([0, 1, 2], edge), (2, 1): ([2, 1, 0], reverse)}
        both = {(0, 1), (1, 2)}
        self.assertTrue(ff._whole_internal_lines(runs, both))
        self.assertFalse(ff._whole_internal_lines(runs, {(0, 1)}))
        runs[2, 1] = ([2, 1, 0], edge)
        self.assertFalse(ff._whole_internal_lines(runs, both))
        del runs[2, 1]
        self.assertFalse(ff._whole_internal_lines(runs, both))

    def test_size_holes_and_incomplete_source_rejected(self):
        for case in ("area", "radius", "hole", "peeled"):
            with self.subTest(case=case):
                ctx = _panel(extent=2 if case == "area" else 4)
                unit = ctx.analytic_faces[0][0]
                if case == "radius":
                    unit.params["radius"] = 12.
                    self.assertFalse(ff._saddle_cylinders(ctx, .02))
                if case == "hole":
                    unit.hole_loops = [[0, 1, 2]]
                if case == "peeled":
                    ctx.seg.regions[0] = SimpleNamespace(**vars(unit))
                    unit.face_indices = unit.face_indices[:-1]
                self.assert_kept(ctx)

    def test_demoted_whole_disc_including_split_parent(self):
        ctx = _panel(second=True)
        ctx.ret_work_faces = ctx.ret_work_faces[:-1]
        ctx.split_ret_tris.add(119)
        ctx.split_ret_subtris[119] = [tuple(ctx.faces[119])]
        ff.FreeformBSplinePass().apply(ctx)
        self.assertFalse(ctx.split_ret_tris)
        self.assertFalse(ctx.split_ret_subtris)
        self.assertEqual(ctx.consumed_ret_tris, set(range(119)))
        self.assertEqual(ctx.compaction["bspline_absorbed_cylinders"], 1)
        self.assertEqual(len(ctx.retained_faces), 1)

    def test_partial_demoted_disc_is_never_claimed(self):
        ctx = _panel(second=True)
        ctx.ret_work_faces = ctx.ret_work_faces[:-1]
        ff.FreeformBSplinePass().apply(ctx)
        self.assertFalse(set(range(112, 119)) & ctx.consumed_ret_tris)

    def test_mixed_split_plane_tip_only_joins_with_proven_cylinder(self):
        for flag in ("0", "1"):
            ctx = _panel()
            # Reclassify one two-triangle cell as a demoted plane. The
            # builder retains its first triangle and splits the second.
            tip = SimpleNamespace(kind="plane", face_indices=[118, 119], region_id=12)
            ctx.seg.regions.append(tip)
            ctx.demoted_rids.add(12)
            for i in tip.face_indices:
                ctx.stage1_freeform_tris.remove(i)
                ctx.stage1_freeform_tri_keys.remove(tuple(sorted(ctx.faces[i])))
            ctx.ret_work_faces = ctx.ret_work_faces[:-1]
            ctx.split_ret_tris.add(119)
            ctx.split_ret_subtris[119] = [tuple(ctx.faces[119])]
            with patch.dict(os.environ, {FLAG: flag}):
                ff.FreeformBSplinePass().apply(ctx)
            self.assertEqual(118 in ctx.consumed_ret_tris, flag == "1")
            self.assertEqual(119 in ctx.split_ret_tris, flag == "0")

    def test_failed_area_restores_pcurves_vertices_and_owners(self):
        ctx, base = _panel(), _panel()
        with patch.dict(os.environ, {FLAG: "0"}):
            ff.FreeformBSplinePass().apply(base)
        measure = ctx.helpers["measure_area"]
        calls = []

        def reject_first(face):
            calls.append(face)
            return 0. if len(calls) == 1 else measure(face)

        with patch.dict(ctx.helpers, measure_area=reject_first):
            result = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(result["rolled_back"], 1)
        self.assertEqual(len(ctx.analytic_faces), 1)
        self.assertEqual(ctx.directed_edge_owner, base.directed_edge_owner)
        self.assertEqual(ctx.analytic_boundary_edges, base.analytic_boundary_edges)
        self.assertEqual(ctx.consumed_ret_tris, base.consumed_ret_tris)
        self.assertEqual(ctx.chord_cache.keys(), base.chord_cache.keys())
        for key, edge in ctx.chord_cache.items():
            ref = base.chord_cache[key]
            self.assertEqual(edge.TShape().Curves().Size(), ref.TShape().Curves().Size())
            self.assertAlmostEqual(BRep_Tool.Tolerance_s(edge), BRep_Tool.Tolerance_s(ref))
        for key, vertex in ctx.v_cache.items():
            self.assertAlmostEqual(BRep_Tool.Tolerance_s(vertex), BRep_Tool.Tolerance_s(base.v_cache[key]))

    def test_short_ellipse_keeps_parameter_and_rejects_large_arcs(self):
        ellipse = gp_Elips(gp_Ax3().Ax2(), 210., 120.)

        def uvz(p):
            return p[:, 0] / 21., p[:, 1] / 13., p[:, 2]

        for span in (.02, .5):
            edge = BRepBuilderAPI_MakeEdge(ellipse, .25, .25 + span).Edge()
            curve = ff.BRepAdaptor_Curve(edge)
            if span > .1:
                with self.assertRaises(ValueError):
                    ff._ellipse_pcurve(curve, uvz, .0085)
                continue
            pc = ff._ellipse_pcurve(curve, uvz, .0085)
            for t in np.linspace(.25, .25 + span, 33):
                uv = pc.Value(t)
                self.assertLess(curve.Value(t).Distance(gp_Pnt(21.*uv.X(), 13.*uv.Y(), 0.)), 1.e-6)

    def test_opposite_planar_trim_requires_same_committed_ellipse(self):
        ellipse = gp_Elips(gp_Ax3().Ax2(), 210., 120.)
        a = np.array([210., 0., 0.])
        b = np.array([210.*np.cos(.01), 120.*np.sin(.01), 0.])
        points = np.array([a, b, b - [1., 0., 0.], a - [1., 0., 0.]])
        ctx = _context(points, np.array([[0, 1, 2], [0, 2, 3]]), points.copy())
        vertex = ctx.helpers["get_vertex"]
        edge = BRepBuilderAPI_MakeEdge(ellipse, vertex(0), vertex(1)).Edge()
        wire = BRepBuilderAPI_MakeWire()
        wire.Add(edge)
        for i, j in ((1, 2), (2, 3), (3, 0)):
            wire.Add(ctx.helpers["get_chord_edge"](i, j))
        ctx.exact_runs[1, 0, 1] = ([0, 1], edge)
        face = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
        args = (ctx, 1, face, [0, 1, 2, 3])
        self.assertIsNone(ff._analytic_trims(*args))
        shared = ff.TopTools_IndexedMapOfShape()
        shared.Add(BRepBuilderAPI_MakeEdge(ellipse, 0., .01).Edge())
        self.assertIsNone(ff._analytic_trims(*args, shared_ellipses=shared))
        shared.Add(edge.Reversed())
        runs = ff._analytic_trims(*args, shared_ellipses=shared)
        self.assertTrue(runs[0, 1][1].IsSame(edge))
