"""L1 tests for the post-sew shared-edge transaction."""
from __future__ import annotations

import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine.geometry_io import occt_available

if occt_available():
    import numpy as np
    import trimesh
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Transform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeCone
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.Geom import Geom_Line
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS, TopoDS_Wire
    from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
    from engine.solvers.wave6.v2_brep import BuilderConfig
    from engine.solvers.wave6.v2_brep.passes import create_default_v2_registry, V2PassContext
    from engine.solvers.wave6.v2_brep.passes import exact_curve_compact_pass as compact
    from engine.solvers.wave6.v2_brep.passes import periodic_surface_unify_pass as periodic


def _turn(shape, angle):
    transform = gp_Trsf()
    transform.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(.21, -.46, .68)), angle)
    return BRepBuilderAPI_Transform(shape, transform, True).Shape()


def _part(kind, angle, scale):
    if kind == "Line":
        shape = BRepPrimAPI_MakeBox(3, 4, 5).Shape()
    elif kind in ("Cyl/Cyl", "Cone/Cyl", "Cone/Cone"):
        body = (BRepPrimAPI_MakeCylinder(3., 9.) if kind == "Cyl/Cyl"
                else BRepPrimAPI_MakeCone(3.5, 2.5, 9.))
        frame = gp_Ax2(gp_Pnt(-6., .55, 3.), gp_Dir(1., 0., .21))
        tool = (BRepPrimAPI_MakeCone(frame, .9, 1.3, 12.) if kind == "Cone/Cone"
                else BRepPrimAPI_MakeCylinder(frame, 1.1, 12.))
        shape = BRepAlgoAPI_Cut(body.Shape(), tool.Shape()).Shape()
    else:
        body = (BRepPrimAPI_MakeCylinder(2., 8.) if kind == "Cylinder"
                else BRepPrimAPI_MakeCone(3., 1., 8.))
        tool = BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, 4), 20, 20, 14).Shape()
        shape = BRepAlgoAPI_Cut(body.Shape(), _turn(tool, .43)).Shape()
    if scale != 1:
        transform = gp_Trsf()
        transform.SetScale(gp_Pnt(), scale)
        shape = BRepBuilderAPI_Transform(shape, transform, True).Shape()
    return _turn(shape, angle) if angle else shape


def _split(shape, kind, index=0):
    # Chord only a short interval of the original analytic edge. Keep the
    # remainder as exact arcs and both original vertices as wire anchors.
    target = "GeomAbs_Line" if kind == "Line" else "GeomAbs_Ellipse"
    skew = "/" in kind
    if skew:
        target = "GeomAbs_BSplineCurve"
    matches = [e for e in map(TopoDS.Edge_s, compact._map(shape, TopAbs_EDGE))
               if BRepAdaptor_Curve(e).GetType().name == target]
    if skew:
        matches.sort(key=lambda e: -np.ptp(BRep_Tool.Range_s(e)))
    edge = matches[index]
    edge = TopoDS.Edge_s(edge.Oriented(TopAbs_FORWARD))
    faces = [f for f in map(TopoDS.Face_s, compact._map(shape, TopAbs_FACE))
             if compact._map(f, TopAbs_EDGE).Contains(edge)]
    curve = BRep_Tool.Curve_s(edge, 0., 0.)
    lo, hi = BRep_Tool.Range_s(edge)
    if kind == "Line":
        params = np.linspace(lo, hi, 3)
    elif skew:
        params = lo + (hi - lo) * np.r_[0., .2, np.linspace(.4, .41, 13), .7, 1.]
    else:
        params = np.r_[np.linspace(lo, lo + 3., 3)[:-1], np.linspace(lo + 3., lo + 3.09, 13),
                       np.linspace(lo + 3.09, hi, 4)[1:]]
    vertices = [TopExp.FirstVertex_s(edge)]
    vertices += [BRepBuilderAPI_MakeVertex(curve.Value(t)).Vertex() for t in params[1:-1]]
    vertices.append(TopExp.LastVertex_s(edge))
    wire = TopoDS_Wire()
    builder = BRep_Builder()
    builder.MakeWire(wire)
    if skew:
        # A Boolean section itself is an approximation. New sample points
        # inherit its precision before the compact transaction starts.
        for v in vertices[1:-1]:
            builder.UpdateVertex(v, BRep_Tool.Tolerance_s(edge))
    for i, (a, b) in enumerate(zip(params, params[1:])):
        segment = curve
        if kind == "Line" or 2 <= i < 14:
            p, q = curve.Value(a), curve.Value(b)
            segment = Geom_Line(p, gp_Dir(q.XYZ().Subtracted(p.XYZ())))
            a, b = 0., p.Distance(q)
        part = compact._make_edge(segment, np.array([a, b]), vertices[i:i+2],
                                  [edge], faces, .001)
        builder.Add(wire, part)
    op = BRepTools_ReShape()
    op.Replace(edge, wire)
    return op.Apply(shape), vertices[8 if skew else 1]


def _context(kind="Line", angle=0., scale=1.):
    shape, middle = _split(_part(kind, angle, scale), kind)
    periodic._audit(shape)
    units = []
    for i, face in enumerate(map(TopoDS.Face_s, compact._map(shape, TopAbs_FACE))):
        unit = SimpleNamespace(kind=compact._kind(face).lower(), orig_region_id=i,
                               outer_loop=[0, 1, 2], hole_loops=[])
        units.append((unit, face))
    seg = SimpleNamespace(vertices=np.array([BRep_Tool.Pnt_s(middle).Coord()]))
    return V2PassContext("post_sew", seg, None, BuilderConfig(tolerance_mm=.02 * scale),
                         final_shape=shape, analytic_faces=units, mesh=trimesh.creation.box(),
                         helpers={"verify": lambda *_: (True, (0., 0., []))})


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestExactCurveCompact(unittest.TestCase):
    def setUp(self):
        enabled = patch.dict(os.environ, WAVE6_EXACT_CURVE_COMPACT="1",
                             WAVE6_EXACT_NONCONIC_CURVES="1")
        enabled.start()
        self.addCleanup(enabled.stop)
        self.op = compact.ExactCurveCompactPass()

    def test_collinear_and_original_handles(self):
        ctx = _context()
        old = ctx.analytic_faces
        vertices = compact._map(ctx.final_shape, TopAbs_VERTEX)
        rec = self.op.apply(ctx)
        self.assertEqual(rec["applied"], 1, rec)
        self.assertEqual(compact._map(ctx.final_shape, TopAbs_EDGE).Extent(), 12)
        for v in compact._map(ctx.final_shape, TopAbs_VERTEX):
            self.assertTrue(vertices.Contains(v))
        for (unit, f), (other, new) in zip(old, ctx.analytic_faces):
            self.assertIs(unit, other)
            self.assertEqual(BRep_Tool.Surface_s(f), BRep_Tool.Surface_s(new))
            self.assertTrue(compact._map(ctx.final_shape, TopAbs_FACE).Contains(new))

    def test_oblique_sections_and_rotation(self):
        for kind in ("Cylinder", "Cone"):
            for angle, scale in ((0., 1.), (1.23, .5), (-.81, 2.)):
                with self.subTest(kind=kind, angle=angle):
                    ctx = _context(kind, angle, scale)
                    n = compact._map(ctx.final_shape, TopAbs_EDGE).Extent()
                    rec = self.op.apply(ctx)
                    self.assertEqual(rec["applied"], 1, rec)
                    self.assertIn("Ellipse", rec["notes"])
                    after = periodic._audit(ctx.final_shape)
                    _, read = periodic._roundtrip(ctx.final_shape, ctx.target_step_prec)
                    self.assertEqual(periodic._audit(read).kinds, after.kinds)
                    self.assertEqual(compact._map(read, TopAbs_EDGE).Extent(), n - 11)
                    for e in map(TopoDS.Edge_s, compact._map(read, TopAbs_EDGE)):
                        self.assertNotIn("Spline", BRepAdaptor_Curve(e).GetType().name)

    def test_located_solid(self):
        from OCP.TopLoc import TopLoc_Location

        ctx = _context("Cylinder")
        transform = gp_Trsf()
        transform.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(.1, -.2, .3)), .71)
        loc = TopLoc_Location(transform)
        ctx.final_shape = ctx.final_shape.Moved(loc)
        ctx.analytic_faces = [(u, TopoDS.Face_s(f.Moved(loc))) for u, f in ctx.analytic_faces]
        rec = self.op.apply(ctx)
        self.assertEqual(rec["applied"], 1, rec)
        self.assertIn("Ellipse", rec["notes"])
        periodic._audit(ctx.final_shape)

    def test_skew_intersections_and_step(self):
        for kind in ("Cyl/Cyl", "Cone/Cyl", "Cone/Cone"):
            for angle, scale in ((0., 1.), (1.23, .5), (-.81, 2.)):
                with self.subTest(kind=kind, angle=angle, scale=scale):
                    ctx = _context(kind, angle, scale)
                    before = periodic._audit(ctx.final_shape)
                    old = compact._map(ctx.final_shape, TopAbs_EDGE)
                    verts = compact._map(ctx.final_shape, TopAbs_VERTEX)
                    rec = self.op.apply(ctx)
                    self.assertEqual(rec["applied"], 1, rec)
                    edges = compact._map(ctx.final_shape, TopAbs_EDGE)
                    added, = [TopoDS.Edge_s(e) for e in edges if not old.Contains(e)]
                    self.assertEqual(BRepAdaptor_Curve(added).GetType().name, "GeomAbs_BSplineCurve")
                    spline = BRep_Tool.Curve_s(added, 0., 0.)
                    self.assertTrue(spline.IsCN(1))
                    np.testing.assert_allclose(BRep_Tool.Range_s(added),
                                               [spline.FirstParameter(), spline.LastParameter()],
                                               rtol=0., atol=1e-10)
                    self.assertLessEqual(BRep_Tool.Tolerance_s(added), min(.0005, .0005 * scale))
                    for v in compact._map(ctx.final_shape, TopAbs_VERTEX):
                        self.assertTrue(verts.Contains(v))
                    _, read = periodic._roundtrip(ctx.final_shape, ctx.target_step_prec)
                    for shape in (ctx.final_shape, read):
                        audit = periodic._audit(shape)  # Includes closed incidence and validity
                        self.assertEqual(audit.kinds, before.kinds)
                        self.assertEqual(set(audit.kinds) - compact._SUPPORTS, set())
                        mp = compact._map(shape, TopAbs_EDGE)
                        self.assertEqual(mp.Extent(), old.Extent() - 11)
                        for edge in map(TopoDS.Edge_s, mp):
                            self.assertTrue(BRep_Tool.SameParameter_s(edge))
                            self.assertTrue(BRep_Tool.SameRange_s(edge))

    def test_nonconic_ablation(self):
        with patch.dict(os.environ, WAVE6_EXACT_NONCONIC_CURVES="0"), \
                patch.object(compact, "_branches") as branches:
            rec = self.op.apply(_context("Cyl/Cyl"))
            self.assertNotIn("BSplineCurve", rec["notes"])
            self.assertIn("Ellipse", self.op.apply(_context("Cylinder"))["notes"])
            branches.assert_not_called()

    def test_branch_matching_all_vertices(self):
        ctx = _context("Cyl/Cyl")
        faces = compact._map(ctx.final_shape, TopAbs_FACE)
        pair, _, _, pts = next(compact._chains(ctx, faces))
        adj = [TopoDS.Face_s(faces.FindKey(i)) for i in pair]
        branches = compact._branches(adj, {})
        self.assertGreaterEqual(len(branches), 2)
        matching = [b for b in branches if b.project(pts, .0002) is not None]
        self.assertEqual(len(matching), 1)
        branch, = matching
        backwards = pts[::-1]
        self.assertIsNotNone(branch.project(backwards, .0002))
        invalid = pts.copy()
        invalid[[3, 4]] = pts[[4, 3]]
        self.assertIsNone(branch.project(invalid, .0002))
        invalid[3] = pts[3] + [.1, .2, .3]
        invalid[4] = pts[4]
        self.assertIsNone(branch.project(invalid, .0002))

    def test_skew_protected_joint(self):
        ctx = _context("Cone/Cyl")
        ctx.seg.protected_vertices = {0}
        before = compact._map(ctx.final_shape, TopAbs_VERTEX)
        middle, = [v for v in map(TopoDS.Vertex_s, before)
                   if BRep_Tool.Pnt_s(v).Distance(gp_Pnt(*ctx.seg.vertices[0])) < 1e-10]
        with patch.object(compact, "GeomAPI_IntSS", wraps=compact.GeomAPI_IntSS) as solve:
            rec = self.op.apply(ctx)
            self.assertEqual(solve.call_count, 1)
        self.assertEqual(rec["applied"], 2, rec)
        self.assertTrue(compact._map(ctx.final_shape, TopAbs_VERTEX).Contains(middle))

    def test_skew_rollback(self):
        ctx = _context("Cyl/Cyl")
        old = ctx.final_shape
        before = periodic._audit(old)
        with patch.object(compact, "_deviation", side_effect=ValueError("deviation")):
            rec = self.op.apply(ctx)
        self.assertIn("deviation", rec["notes"])
        self.assertIs(ctx.final_shape, old)
        self.assertEqual(periodic._audit(old), before)

    def test_sharp_corner(self):
        points = np.array([[0., 0., 0.], [.00001, 0., 0.], [.00001, .00001, 0.]])
        self.assertFalse(list(compact._straight(points, 1e-6)))
        ctx = _context()
        faces = compact._map(ctx.final_shape, TopAbs_FACE)
        _, vs, _, pts = next(compact._chains(ctx, faces))
        # Exercise the graph walk directly. The same two incident lines
        # now meet at a right angle with no explicit vertex protection.
        d = pts[2] - pts[0]
        normal = np.roll(d, 1)
        BRep_Builder().UpdateVertex(vs[1], gp_Pnt(*(pts[1] + normal / 2)), 1e-7)
        self.assertEqual(list(compact._chains(ctx, faces)), [])
        self.assertEqual(self.op.apply(ctx)["applied"], 0)

    def test_protected_vertex_and_chord(self):
        for explicit in (True, False):
            ctx = _context()
            if explicit:
                ctx.seg.protected_vertices = {0}
            else:
                ctx.prot_set = {(0, 1)}
            self.assertEqual(self.op.apply(ctx)["applied"], 0)

    def test_transaction_rollback(self):
        ctx = _context()
        old, faces = ctx.final_shape, ctx.analytic_faces
        before = periodic._audit(old)
        ctx.verified_step = b"original"
        with patch.object(compact, "_deviation", side_effect=[(0., 0.), (0., .002)]):
            rec = self.op.apply(ctx)
        self.assertEqual(rec["rolled_back"], 1, rec)
        self.assertIs(ctx.final_shape, old)
        self.assertIs(ctx.analytic_faces, faces)
        self.assertEqual(ctx.verified_step, b"original")
        self.assertEqual(before, periodic._audit(old))

    def test_nurbs_are_not_candidates(self):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

        ctx = _context()
        shape = BRepBuilderAPI_NurbsConvert(ctx.final_shape, True).Shape()
        ctx.final_shape = shape
        before = periodic._audit(shape)
        self.assertEqual(before.kinds["BSplineSurface"], 6)
        self.assertEqual(self.op.apply(ctx)["applied"], 0)
        self.assertIs(ctx.final_shape, shape)
        self.assertEqual(periodic._audit(shape), before)

    def test_area_rejection_does_not_publish(self):
        ctx = _context()
        old = ctx.final_shape
        with patch.object(compact, "_area_ok", return_value=False), \
                patch.object(compact, "_deviation") as deviation:
            rec = self.op.apply(ctx)
        self.assertEqual(rec["rolled_back"], 1)
        self.assertIs(ctx.final_shape, old)
        deviation.assert_not_called()

    def test_area_retry_uses_shorter_exact_span(self):
        ctx = _context("Cylinder")
        before = compact._map(ctx.final_shape, TopAbs_EDGE).Extent()
        check = compact._area_ok
        checks = []

        def reject_full_span(*args):
            checks.append(check(*args))
            return len(checks) > 1 and checks[-1]

        with patch.object(compact, "_area_ok", side_effect=reject_full_span):
            rec = self.op.apply(ctx)
        self.assertEqual(rec["applied"], 1, rec)
        self.assertTrue(all(checks))
        self.assertIn("Ellipse", rec["notes"])
        self.assertEqual(compact._map(ctx.final_shape, TopAbs_EDGE).Extent(), before - 5)
        periodic._audit(ctx.final_shape)

    def test_area_vote_refreshed_after_neighbor_rejection(self):
        ctx = _context()
        faces = compact._map(ctx.final_shape, TopAbs_FACE)
        # Two deltas cancel on face 1. Face 2 vetoes one, so face 1 must
        # check the other again before any global verification is attempted.
        changes = [compact._Change(pair, [], None) for pair in ((1, 2), (1, 3))]
        votes = []

        def replace(face, batch):
            votes.append((faces.FindIndex(face), len(batch)))
            return face, None

        def approve(face, new, area):
            return votes[-1] in ((1, 2), (3, 1))

        with patch.object(compact, "_replace", side_effect=replace), \
                patch.object(compact, "_area_ok", side_effect=approve):
            self.assertEqual(compact._filter_areas(faces, changes, {}), [])
        self.assertIn((1, 1), votes)

    def test_batch_bisection(self):
        ctx = _context()
        ctx.final_shape, _ = _split(ctx.final_shape, "Line", -1)
        original = compact._reshape

        def fail_one(shape, faces, batch, before):
            if len(batch) > 1:
                raise ValueError("forced batch failure")
            return original(shape, faces, batch, before)

        with patch.object(compact, "_reshape", side_effect=fail_one):
            rec = self.op.apply(ctx)
        self.assertEqual((rec["applied"], rec["rolled_back"]), (1, 1), rec)
        self.assertEqual(compact._map(ctx.final_shape, TopAbs_EDGE).Extent(), 13)
        periodic._audit(ctx.final_shape)

    def test_ablation(self):
        ctx = _context()
        with patch.dict(os.environ, WAVE6_EXACT_CURVE_COMPACT="0"):
            self.assertFalse(self.op.guard(ctx))
            self.assertEqual(self.op.apply(ctx)["applied"], 0)

    def test_default_registry_preserves_finalizer_summary(self):
        registry = create_default_v2_registry()
        ctx = _context()
        records = registry.run_phase("post_sew", ctx)
        periodic_name = periodic.PeriodicSurfaceUnifyPass.name
        self.assertEqual(records[0]["pass_name"], periodic_name)
        self.assertEqual([r["pass_name"] for r in ctx.pass_trace], [self.op.name, periodic_name])
        self.assertEqual(ctx.pass_trace[0]["applied"], 1)
        with patch.dict(os.environ, WAVE6_DISABLED_PASSES=periodic_name):
            self.assertFalse(create_default_v2_registry().ordered_passes(phase="post_sew"))

    def test_periodic_order_and_ownership(self):
        names = [p.name for p in create_default_v2_registry().ordered_passes(phase="post_sew")]
        self.assertEqual(names.index(self.op.name) + 1, names.index("pass_periodic_surface_unify"))
        ctx = _context("Cylinder")
        self.assertEqual(self.op.apply(ctx)["applied"], 1)
        self.assertEqual(list(periodic._groups(ctx)), [])
        self.assertEqual(periodic._audit(ctx.final_shape).closed, {"Cylinder": 1})

    def test_split_chart_remains_discoverable(self):
        frame = gp_Ax2(gp_Pnt(), gp_Dir(0, 0, 1), gp_Dir(-1, 0, 0))
        first = BRepPrimAPI_MakeCylinder(2., 5., math.pi).Shape()
        second = BRepPrimAPI_MakeCylinder(frame, 2., 5., math.pi).Shape()
        shape = BRepAlgoAPI_Fuse(first, second).Shape()
        ctx = _context()
        ctx.final_shape, _ = _split(shape, "Line")
        ctx.analytic_faces = []
        for face in map(TopoDS.Face_s, compact._map(ctx.final_shape, TopAbs_FACE)):
            if compact._kind(face) == "Cylinder":
                unit = SimpleNamespace(kind="cylinder", orig_region_id=7,
                                       outer_loop=[0, 1, 2, 3], hole_loops=[])
                ctx.analytic_faces.append((unit, face))
        self.assertEqual([g.rid for g in periodic._groups(ctx)], [7])
        rec = self.op.apply(ctx)
        # Fusing the halves can also divide each planar diameter at its center.
        self.assertGreaterEqual(rec["applied"], 1, rec)
        groups = list(periodic._groups(ctx))
        self.assertEqual([g.rid for g in groups], [7])
        self.assertEqual(len(groups[0].cuts), 2)
        rec = periodic.PeriodicSurfaceUnifyPass().apply(ctx)
        self.assertEqual(rec["applied"], 1, rec)
        self.assertEqual(periodic._audit(ctx.final_shape).closed, {"Cylinder": 1})
