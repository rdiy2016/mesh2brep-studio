"""Unit tests for Wave 21 exact-curve and periodic-unify improvements."""
from __future__ import annotations

import math
import os
import unittest
from unittest.mock import patch

from engine.geometry_io import occt_available

if occt_available():
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
    from OCP.GeomAbs import GeomAbs_Circle
    from OCP.Standard import Standard_OutOfRange
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_WIRE
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from engine.solvers.wave6.v2_brep import BuilderConfig
    from engine.solvers.wave6.v2_brep.passes import V2PassContext
    from engine.solvers.wave6.v2_brep.passes import exact_curve_compact_pass as exact
    from engine.solvers.wave6.v2_brep.passes import periodic_surface_unify_pass as periodic
    from engine.tests.test_exact_curve_compact import _context as _ecc_context


def _make_multi_seam_cylinder_cone_stack():
    """Fuse coaxial split cylinder and cone whose seams are rotated 90 degrees."""
    a0 = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), 4.0, 5.0, math.pi
    ).Shape()
    a1 = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(-1, 0, 0)), 4.0, 5.0, math.pi
    ).Shape()
    k0 = BRepPrimAPI_MakeCone(
        gp_Ax2(gp_Pnt(0, 0, 5), gp_Dir(0, 0, 1), gp_Dir(0, 1, 0)), 4.0, 2.5, 5.0, math.pi
    ).Shape()
    k1 = BRepPrimAPI_MakeCone(
        gp_Ax2(gp_Pnt(0, 0, 5), gp_Dir(0, 0, 1), gp_Dir(0, -1, 0)), 4.0, 2.5, 5.0, math.pi
    ).Shape()
    return BRepAlgoAPI_Fuse(
        BRepAlgoAPI_Fuse(a0, a1).Shape(),
        BRepAlgoAPI_Fuse(k0, k1).Shape(),
    ).Shape()


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestCurveUnifyWave21(unittest.TestCase):
    def test_occt_out_of_range_isolated_per_curve_and_ablates(self):
        ctx = _ecc_context("Line")
        old_make = exact._make_edge
        calls = {"n": 0}

        def fail_once_with_occt(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise Standard_OutOfRange("NCollection_Array1::Value")
            return old_make(*args, **kwargs)

        with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE21="1"):
            with patch.object(exact, "_make_edge", side_effect=fail_once_with_occt):
                rec = exact.ExactCurveCompactPass().apply(ctx)
        self.assertEqual(rec["applied"], 1)
        self.assertEqual(calls["n"], 2)
        self.assertIn("NCollection_Array1::Value", rec["notes"])

        # Ablated mode reproduces unhandled Standard_OutOfRange propagation.
        ctx_off = _ecc_context("Line")
        calls["n"] = 0
        with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE21="0"):
            with patch.object(exact, "_make_edge", side_effect=fail_once_with_occt):
                with self.assertRaises(Standard_OutOfRange):
                    exact.ExactCurveCompactPass().apply(ctx_off)

    def test_surface_branches_skips_bad_bspline_branch(self):
        fake_bs = object()

        class _FakeInt:
            def __init__(self, *_):
                pass

            def IsDone(self):
                return True

            def NbLines(self):
                return 2

            def Line(self, _i):
                return fake_bs

        branch_calls = {"n": 0}

        def fake_branch(_curve):
            branch_calls["n"] += 1
            if branch_calls["n"] == 1:
                raise Standard_OutOfRange("NCollection_Array1::Value")
            return "ok_branch"

        with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE21="1"), \
                patch.object(exact, "GeomAPI_IntSS", _FakeInt), \
                patch.object(
                    exact, "isinstance", create=True,
                    side_effect=lambda obj, cls: cls is exact.Geom_BSplineCurve and obj is fake_bs,
                ), \
                patch.object(exact, "_Branch", side_effect=fake_branch):
            out = exact._surface_branches(("s1", "s2"), {}, key=("s1", "s2"))
        self.assertEqual(out, ["ok_branch"])

    def test_filter_areas_bisects_single_bad_in_large_face(self):
        ctx = _ecc_context("Line")
        faces = exact._map(ctx.final_shape, TopAbs_FACE)
        # 64 sibling changes on face 1; only index 17 fails _area_ok.
        changes = [exact._Change((1, 2), [], n) for n in range(64)]
        last_trial = {"items": []}

        def replace(face, trial):
            last_trial["items"] = trial
            return face, None

        def area_ok(_face, _new, _orig):
            return all(c.edge != 17 for c in last_trial["items"])

        with patch.object(exact, "_replace", side_effect=replace), \
                patch.object(exact, "_area_ok", side_effect=area_ok), \
                patch.object(exact, "_area", return_value=1.0):
            with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE21="1"):
                kept_on = exact._filter_areas(faces, list(changes), {})
            with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE21="0"):
                kept_off = exact._filter_areas(faces, list(changes), {})

        self.assertEqual(len(kept_on), 63)
        self.assertEqual(len(kept_off), 62)

    def test_multi_seam_ring_merges_deg2_joints_and_ablates(self):
        shape = _make_multi_seam_cylinder_cone_stack()
        cyl_faces = [TopoDS.Face_s(f) for f in periodic._map(shape, TopAbs_FACE)
                     if periodic._kind(TopoDS.Face_s(f)) == "Cylinder"]
        cone_faces = [TopoDS.Face_s(f) for f in periodic._map(shape, TopAbs_FACE)
                      if periodic._kind(TopoDS.Face_s(f)) == "Cone"]
        self.assertEqual(len(cyl_faces), 2)
        self.assertEqual(len(cone_faces), 2)

        ctx = V2PassContext("post_sew", None, None, BuilderConfig(), final_shape=shape)
        owners = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndUniqueAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, owners)
        cyl_cuts = [
            e for e in map(TopoDS.Edge_s, periodic._map(shape, TopAbs_EDGE))
            if owners.FindFromKey(e).Extent() == 2
            and all(periodic._kind(TopoDS.Face_s(f)) == "Cylinder" for f in owners.FindFromKey(e))
        ]
        cone_cuts = [
            e for e in map(TopoDS.Edge_s, periodic._map(shape, TopAbs_EDGE))
            if owners.FindFromKey(e).Extent() == 2
            and all(periodic._kind(TopoDS.Face_s(f)) == "Cone" for f in owners.FindFromKey(e))
        ]
        g_cyl = periodic._Group(0, "Cylinder", cyl_faces, cyl_cuts, removable=True)
        g_cone = periodic._Group(1, "Cone", cone_faces, cone_cuts, removable=True)
        unified, strategy = periodic._unify(shape, [g_cyl, g_cone])
        self.assertEqual(strategy, "same_domain")

        base_edges = periodic._map(unified, TopAbs_EDGE).Extent()
        with patch.dict(os.environ, WAVE6_UNIFY_WAVE21="0"):
            _, joins_off = periodic._merge_circles(unified, [g_cyl, g_cone])
        with patch.dict(os.environ, WAVE6_UNIFY_WAVE21="1"):
            merged, joins_on = periodic._merge_circles(unified, [g_cyl, g_cone])

        self.assertGreater(joins_on, joins_off)
        self.assertEqual(periodic._map(merged, TopAbs_EDGE).Extent(), base_edges - joins_on)
        self.assertEqual(periodic._audit(merged).closed, {"Cylinder": 1, "Cone": 1})
        # Check STEP roundtrip preserves valid closed solid and circle edges.
        _, reread = periodic._roundtrip(merged, ctx.target_step_prec)
        self.assertEqual(periodic._audit(reread).closed, {"Cylinder": 1, "Cone": 1})
        periodic._check_circle_export(merged, reread)
        for edge in map(TopoDS.Edge_s, periodic._map(reread, TopAbs_EDGE)):
            c = BRepAdaptor_Curve(edge)
            if c.GetType() == GeomAbs_Circle:
                self.assertGreater(c.LastParameter() - c.FirstParameter(), 0.0)

    def test_multi_wire_plane_remains_conservative(self):
        # Match existing test_rims_adjacent_to_hole_wires_survive contract:
        # rims bounding a multi-wire Plane are not merged by _rim_vertices.
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

        plate = BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, 0), gp_Pnt(10, 10, 2)).Shape()
        hole = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(7, 7, -1), gp_Dir(0, 0, 1)), 1.0, 4.0
        ).Shape()
        plate = BRepAlgoAPI_Cut(plate, hole).Shape()
        c0 = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0, 0, 2), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), 3.0, 5.0, math.pi
        ).Shape()
        c1 = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0, 0, 2), gp_Dir(0, 0, 1), gp_Dir(-1, 0, 0)), 3.0, 5.0, math.pi
        ).Shape()
        shape = BRepAlgoAPI_Fuse(plate, BRepAlgoAPI_Fuse(c0, c1).Shape()).Shape()
        owners = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndUniqueAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, owners)
        outer_cyls = [
            TopoDS.Face_s(f) for f in periodic._map(shape, TopAbs_FACE)
            if periodic._kind(TopoDS.Face_s(f)) == "Cylinder"
            and BRep_Tool.Surface_s(TopoDS.Face_s(f)).Radius() > 2.0
        ]
        cuts = [
            e for e in map(TopoDS.Edge_s, periodic._map(shape, TopAbs_EDGE))
            if owners.FindFromKey(e).Extent() == 2
            and all(any(f.IsSame(cf) for cf in outer_cyls) for f in owners.FindFromKey(e))
        ]
        g_cyl = periodic._Group(0, "Cylinder", outer_cyls, cuts, removable=True)
        unified, _ = periodic._unify(shape, [g_cyl])
        multi_planes = [
            f for f in map(TopoDS.Face_s, periodic._map(unified, TopAbs_FACE))
            if periodic._kind(f) == "Plane" and periodic._map(f, TopAbs_WIRE).Extent() >= 2
        ]
        self.assertTrue(multi_planes)
        with patch.dict(os.environ, WAVE6_UNIFY_WAVE21="1"):
            _, joins_on = periodic._merge_circles(unified, [g_cyl])
        with patch.dict(os.environ, WAVE6_UNIFY_WAVE21="0"):
            _, joins_off = periodic._merge_circles(unified, [g_cyl])
        self.assertEqual(joins_on, joins_off)


if __name__ == "__main__":
    unittest.main()
