"""Unit tests for Wave 22 exact-curve recovery and circle-merge bisection."""
from __future__ import annotations

import math
import os
import unittest
from unittest.mock import patch

from engine.geometry_io import occt_available

if occt_available():
    import numpy as np
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
    from OCP.GeomAbs import GeomAbs_Circle
    from OCP.ShapeFix import ShapeFix_ShapeTolerance
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from engine.solvers.wave6.v2_brep.passes import exact_curve_compact_pass as exact
    from engine.solvers.wave6.v2_brep.passes import periodic_surface_unify_pass as periodic
    from engine.tests.test_curve_unify_wave21 import _make_multi_seam_cylinder_cone_stack
    from engine.tests.test_exact_curve_compact import _context as _ecc_context


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestCurveUnifyWave22(unittest.TestCase):
    def test_circle_bisect_isolates_bad_ring_and_ablates(self):
        # Test two-ring bisection by fusing a third coaxial split cylinder on top.
        u0 = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0, 0, 10), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), 2.5, 5.0, math.pi
        ).Shape()
        u1 = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0, 0, 10), gp_Dir(0, 0, 1), gp_Dir(-1, 0, 0)), 2.5, 5.0, math.pi
        ).Shape()
        shape = BRepAlgoAPI_Fuse(_make_multi_seam_cylinder_cone_stack(), BRepAlgoAPI_Fuse(u0, u1).Shape()).Shape()
        all_faces = [TopoDS.Face_s(f) for f in periodic._map(shape, TopAbs_FACE)]
        cyl_low = [f for f in all_faces if periodic._kind(f) == "Cylinder"
                   and BRep_Tool.Surface_s(f).Radius() > 3.0]
        cyl_hi = [f for f in all_faces if periodic._kind(f) == "Cylinder"
                  and BRep_Tool.Surface_s(f).Radius() < 3.0]
        cone_faces = [f for f in all_faces if periodic._kind(f) == "Cone"]
        owners = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndUniqueAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, owners)

        def _cuts(group_faces):
            return [
                e for e in map(TopoDS.Edge_s, periodic._map(shape, TopAbs_EDGE))
                if owners.FindFromKey(e).Extent() == 2
                and all(any(f.IsSame(gf) for gf in group_faces) for f in owners.FindFromKey(e))
            ]

        g_low = periodic._Group(0, "Cylinder", cyl_low, _cuts(cyl_low), removable=True)
        g_cone = periodic._Group(1, "Cone", cone_faces, _cuts(cone_faces), removable=True)
        g_hi = periodic._Group(2, "Cylinder", cyl_hi, _cuts(cyl_hi), removable=True)
        groups = [g_low, g_cone, g_hi]
        unified, _ = periodic._unify(shape, groups)

        ring_groups = periodic._rim_joint_groups(unified, groups)
        self.assertGreaterEqual(len(ring_groups), 2)
        # Verify joints are disjoint and deduplicated across adjacent faces.
        all_coords = [BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord()
                      for grp in ring_groups for v in grp]
        self.assertEqual(len(all_coords), len(set(all_coords)))
        poison_coords = {BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord() for v in ring_groups[0]}

        orig_impl = periodic._merge_circle_joints

        def poison_first_ring(sh, joints, *, wave21):
            for v in joints:
                if BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord() in poison_coords:
                    raise RuntimeError("Courbes non jointives")
            return orig_impl(sh, joints, wave21=wave21)

        with patch.object(periodic, "_merge_circle_joints", side_effect=poison_first_ring):
            info = {}
            with patch.dict(os.environ, WAVE6_UNIFY_WAVE21="1", WAVE6_UNIFY_CIRCLE_BISECT_W22="1"):
                merged, joins = periodic._merge_circles(unified, groups, bisect_info=info)
            self.assertGreater(joins, 0)
            self.assertEqual(info["first_error"], "Courbes non jointives")
            self.assertGreater(info["kept_joints"], 0)
            self.assertEqual(info["skipped_joints"], len(poison_coords))
            self.assertTrue(BRepCheck_Analyzer(merged).IsValid())
            self.assertEqual(periodic._audit(merged).closed, {"Cylinder": 2, "Cone": 1})
            _, reread = periodic._roundtrip(merged, 1e-5)
            self.assertEqual(periodic._audit(reread).closed, {"Cylinder": 2, "Cone": 1})
            periodic._check_circle_export(merged, reread)

            with patch.dict(os.environ, WAVE6_UNIFY_WAVE21="1", WAVE6_UNIFY_CIRCLE_BISECT_W22="0"):
                with self.assertRaisesRegex(RuntimeError, "Courbes non jointives"):
                    periodic._merge_circles(unified, groups)

    def test_circle_bisect_recovers_single_good_joint_inside_ring(self):
        # Two coaxial cylinder halves give a ring with 2 joints; poison one joint.
        c0 = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), 3.0, 5.0, math.pi
        ).Shape()
        c1 = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(-1, 0, 0)), 3.0, 5.0, math.pi
        ).Shape()
        # Use cylinder-cone stack so ring has >= 2 unique joints or multi-joint group.
        shape = _make_multi_seam_cylinder_cone_stack()
        cyl_faces = [TopoDS.Face_s(f) for f in periodic._map(shape, TopAbs_FACE)
                     if periodic._kind(TopoDS.Face_s(f)) == "Cylinder"]
        cone_faces = [TopoDS.Face_s(f) for f in periodic._map(shape, TopAbs_FACE)
                      if periodic._kind(TopoDS.Face_s(f)) == "Cone"]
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
        unified, _ = periodic._unify(shape, [g_cyl, g_cone])
        del c0, c1
        ring_groups = periodic._rim_joint_groups(unified, [g_cyl, g_cone])
        multi = [g for g in ring_groups if len(g) >= 2]
        self.assertTrue(multi)
        bad_coord = BRep_Tool.Pnt_s(TopoDS.Vertex_s(multi[0][0])).Coord()
        orig_impl = periodic._merge_circle_joints

        def poison_one(sh, joints, *, wave21):
            for v in joints:
                if BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord() == bad_coord:
                    raise RuntimeError("Courbes non jointives")
            return orig_impl(sh, joints, wave21=wave21)

        with patch.object(periodic, "_merge_circle_joints", side_effect=poison_one), \
                patch.dict(os.environ, WAVE6_UNIFY_WAVE21="1", WAVE6_UNIFY_CIRCLE_BISECT_W22="1"):
            info = {}
            merged, joins = periodic._merge_circles(unified, [g_cyl, g_cone], bisect_info=info)
        self.assertGreater(joins, 0)
        self.assertEqual(info["skipped_joints"], 1)
        self.assertTrue(BRepCheck_Analyzer(merged).IsValid())

    def test_area_retry_recovers_suffix_when_prefix_fails(self):
        ctx = _ecc_context("Cylinder")
        before = exact._map(ctx.final_shape, TopAbs_EDGE).Extent()
        pair, vs, es, pts = next(exact._chains(ctx, exact._map(ctx.final_shape, TopAbs_FACE)))
        bad_first = es[0]
        real_replace = exact._replace

        def reject_if_uses_first(orig, trial):
            res = real_replace(orig, trial)
            setattr(reject_if_uses_first, "_has_first",
                    any(any(e.IsSame(bad_first) for e in c.old) for c in trial))
            return res

        real_area_ok = exact._area_ok

        def area_reject_left(*args):
            if getattr(reject_if_uses_first, "_has_first", False):
                return False
            return real_area_ok(*args)

        with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE22="1"), \
                patch.object(exact, "_replace", side_effect=reject_if_uses_first), \
                patch.object(exact, "_area_ok", side_effect=area_reject_left):
            rec = exact.ExactCurveCompactPass().apply(ctx)
        self.assertEqual(rec["applied"], 1, rec)
        self.assertIn("Ellipse", rec["notes"])
        self.assertLess(exact._map(ctx.final_shape, TopAbs_EDGE).Extent(), before)
        periodic._audit(ctx.final_shape)

        # With wave22 disabled, any span using es[0] gets dropped because suffix is never tried.
        ctx_off = _ecc_context("Cylinder")
        pair2, _, es2, _ = next(exact._chains(ctx_off, exact._map(ctx_off.final_shape, TopAbs_FACE)))
        bad_first = es2[0]
        with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE22="0"), \
                patch.object(exact, "_replace", side_effect=reject_if_uses_first), \
                patch.object(exact, "_area_ok", side_effect=area_reject_left):
            rec_off = exact.ExactCurveCompactPass().apply(ctx_off)
        self.assertEqual(rec_off["applied"], 0, rec_off)

    def test_endpoint_vtol_promotion_respects_cap_and_restores_on_rollback(self):
        from OCP.gp import gp_Vec

        ctx = _ecc_context("Cylinder")
        faces = exact._map(ctx.final_shape, TopAbs_FACE)
        pair, vs, es, pts = next(exact._chains(ctx, faces))
        adj = [TopoDS.Face_s(faces.FindKey(i)) for i in pair]
        v0 = vs[0]
        other_v = vs[-1]
        setter = ShapeFix_ShapeTolerance()
        orig_tol = BRep_Tool.Tolerance_s(v0)
        # Keep the input solid 100% valid while tightening v0 to 1e-6 and shifting the
        # candidate analytic curve by 2.5e-5 mm (well below cap=3e-4 and max_vtol=2e-4).
        setter.SetTolerance(v0, 1e-6, TopAbs_VERTEX)
        setter.SetTolerance(other_v, max(BRep_Tool.Tolerance_s(other_v), 2e-4), TopAbs_VERTEX)
        orig_inter = exact._intersections

        def shifted_curves(*args, **kwargs):
            for c in orig_inter(*args, **kwargs):
                cc = c.Copy()
                cc.Translate(gp_Vec(2.5e-5, 0.0, 0.0))
                yield cc

        curves = list(shifted_curves(adj, [None, None], pts))
        self.assertTrue(curves)
        from engine.solvers.wave6.v2_brep.builder import _project_chain_onto_curve
        picked = proj = None
        for c in curves:
            p = _project_chain_onto_curve(c, pts)
            if p is not None and p[1] <= 2e-4:
                picked, proj = c, p
                break
        if picked is None:
            setter.SetTolerance(v0, orig_tol, TopAbs_VERTEX)
            self.skipTest("shifted curve exceeded projection band")
        out_vtols = []
        with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE22="0"):
            with self.assertRaisesRegex(ValueError, "endpoint"):
                exact._make_edge(picked, proj[0], vs, es, adj, 3e-4, vtol_cap=2e-4, out_vtols=out_vtols)
        with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE22="1"):
            edge = exact._make_edge(picked, proj[0], vs, es, adj, 3e-4, vtol_cap=2e-4, out_vtols=out_vtols)
        self.assertIsNotNone(edge)
        # Input vertex tolerance must NOT be mutated by _make_edge.
        self.assertAlmostEqual(BRep_Tool.Tolerance_s(v0), 1e-6, places=12)
        self.assertTrue(out_vtols)
        self.assertTrue(all(req <= 2e-4 for _, _, req in out_vtols))
        # Verify transaction rollback restores v0 tolerance to 1e-6 when deviation fails.
        with patch.dict(os.environ, WAVE6_EXACT_CURVE_WAVE22="1"), \
                patch.object(exact, "_intersections", side_effect=shifted_curves), \
                patch.object(exact, "_deviation", side_effect=[(0.0, 0.0), (0.0, 0.005)]):
            rec = exact.ExactCurveCompactPass().apply(ctx)
        self.assertEqual(rec["applied"], 0, rec)
        self.assertAlmostEqual(BRep_Tool.Tolerance_s(v0), 1e-6, places=12)
        setter.SetTolerance(v0, orig_tol, TopAbs_VERTEX)

    def test_circle_bisect_leaves_all_full_circles_valid(self):
        # Ensure clean multi-seam shape without poison runs identical fast path.
        shape = _make_multi_seam_cylinder_cone_stack()
        cyl_faces = [TopoDS.Face_s(f) for f in periodic._map(shape, TopAbs_FACE)
                     if periodic._kind(TopoDS.Face_s(f)) == "Cylinder"]
        cone_faces = [TopoDS.Face_s(f) for f in periodic._map(shape, TopAbs_FACE)
                      if periodic._kind(TopoDS.Face_s(f)) == "Cone"]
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
        unified, _ = periodic._unify(shape, [g_cyl, g_cone])
        info = {}
        with patch.dict(os.environ, WAVE6_UNIFY_WAVE21="1", WAVE6_UNIFY_CIRCLE_BISECT_W22="1"):
            merged, joins = periodic._merge_circles(unified, [g_cyl, g_cone], bisect_info=info)
        self.assertGreater(joins, 0)
        self.assertEqual(info, {})  # fast path hit without bisecting!
        for edge in map(TopoDS.Edge_s, periodic._map(merged, TopAbs_EDGE)):
            c = BRepAdaptor_Curve(edge)
            if c.GetType() == GeomAbs_Circle:
                self.assertTrue(BRep_Tool.SameParameter_s(edge))
                self.assertTrue(BRep_Tool.SameRange_s(edge))


if __name__ == "__main__":
    unittest.main()
