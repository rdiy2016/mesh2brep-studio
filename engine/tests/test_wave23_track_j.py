"""Unit tests for Wave 23 Track J exact-ellipse recovery and natural-chart circle merge."""
from __future__ import annotations

import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine.geometry_io import occt_available

if occt_available():
    import numpy as np
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAbs import GeomAbs_Circle
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopoDS import TopoDS
    from engine.solvers.wave6.v2_brep.passes import exact_curve_compact_pass as exact
    from engine.solvers.wave6.v2_brep.passes import periodic_surface_unify_pass as periodic
    from engine.tests.test_exact_curve_compact import _context as _ecc_context
    from engine.tests.test_periodic_unify import _split_context


def _build_chain_prot_context(kind="Cylinder"):
    """Build an oblique analytic context whose chorded interior vertices lie in prot_set."""
    ctx = _ecc_context(kind)
    faces = exact._map(ctx.final_shape, TopAbs_FACE)
    _, vs, _, pts = next(exact._chains(ctx, faces))
    # Place every vertex of the chorded rim in seg.vertices and connect them as
    # a protected sharp-dihedral crease chain (deg=2 on all interior vertices).
    ctx.seg = SimpleNamespace(vertices=pts.copy(), protected_edges=np.empty((0, 2), dtype=np.int32))
    ctx.prot_set = {(i, i + 1) for i in range(len(pts) - 1)}
    return ctx, len(pts)


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestWave23TrackJ(unittest.TestCase):
    def test_smooth_deg2_prot_set_ellipses_compacted_and_ablates(self):
        ctx_off, n_pts = _build_chain_prot_context("Cylinder")
        self.assertGreaterEqual(n_pts, 5)
        e_before = exact._map(ctx_off.final_shape, TopAbs_EDGE).Extent()

        with patch.dict(os.environ, WAVE6_EXACT_ELLIPSE_W23="0"):
            rec_off = exact.ExactCurveCompactPass().apply(ctx_off)
        self.assertEqual(rec_off["applied"], 0, rec_off)
        self.assertEqual(exact._map(ctx_off.final_shape, TopAbs_EDGE).Extent(), e_before)

        ctx_on, _ = _build_chain_prot_context("Cylinder")
        orig_faces = exact._map(ctx_on.final_shape, TopAbs_FACE)
        orig_areas = [exact._area(TopoDS.Face_s(f)) for f in orig_faces]

        with patch.dict(os.environ, WAVE6_EXACT_ELLIPSE_W23="1"):
            rec_on = exact.ExactCurveCompactPass().apply(ctx_on)
        self.assertEqual(rec_on["applied"], 1, rec_on)
        self.assertIn("Ellipse", rec_on["notes"])
        self.assertEqual(exact._map(ctx_on.final_shape, TopAbs_EDGE).Extent(), e_before - (n_pts - 2))

        after = periodic._audit(ctx_on.final_shape)
        self.assertEqual(after.kinds["BSplineSurface"], 0)
        new_faces = exact._map(ctx_on.final_shape, TopAbs_FACE)
        for a0, nf in zip(orig_areas, new_faces):
            self.assertTrue(math.isclose(a0, exact._area(TopoDS.Face_s(nf)), rel_tol=1e-5, abs_tol=1e-5))
        for edge in map(TopoDS.Edge_s, exact._map(ctx_on.final_shape, TopAbs_EDGE)):
            self.assertTrue(BRep_Tool.SameParameter_s(edge))
            self.assertTrue(BRep_Tool.SameRange_s(edge))
        _, reread = periodic._roundtrip(ctx_on.final_shape, ctx_on.target_step_prec)
        self.assertEqual(periodic._audit(reread).kinds, after.kinds)
        self.assertEqual(exact._map(reread, TopAbs_EDGE).Extent(), e_before - (n_pts - 2))

    def test_sharp_corner_junction_and_explicit_locks_preserved(self):
        # 1) Degree-1 protected edge endpoint stays locked.
        ctx1 = _ecc_context("Line")
        ctx1.prot_set = {(0, 1)}
        with patch.dict(os.environ, WAVE6_EXACT_ELLIPSE_W23="1"):
            self.assertEqual(exact.ExactCurveCompactPass().apply(ctx1)["applied"], 0)

        # 2) Degree-3 junction in prot_set stays locked even when two edges are collinear.
        ctx2 = _ecc_context("Line")
        faces2 = exact._map(ctx2.final_shape, TopAbs_FACE)
        _, _, _, pts2 = next(exact._chains(ctx2, faces2))
        branch_pt = pts2[1] + np.array([0.0, 0.0, 1.0])
        ctx2.seg = SimpleNamespace(vertices=np.vstack([pts2, branch_pt]))
        ctx2.prot_set = {(0, 1), (1, 2), (1, 3)}
        with patch.dict(os.environ, WAVE6_EXACT_ELLIPSE_W23="1"):
            self.assertEqual(exact.ExactCurveCompactPass().apply(ctx2)["applied"], 0)

        # 3) Degree-2 sharp turn (>= 20 deg) in prot_set stays locked.
        ctx3 = _ecc_context("Line")
        faces3 = exact._map(ctx3.final_shape, TopAbs_FACE)
        _, _, _, pts3 = next(exact._chains(ctx3, faces3))
        d = pts3[2] - pts3[0]
        perp = np.roll(d, 1)
        sharp_pts = np.array([pts3[0], pts3[1], pts3[1] + perp])
        ctx3.seg = SimpleNamespace(vertices=sharp_pts)
        ctx3.prot_set = {(0, 1), (1, 2)}
        with patch.dict(os.environ, WAVE6_EXACT_ELLIPSE_W23="1"):
            self.assertEqual(exact.ExactCurveCompactPass().apply(ctx3)["applied"], 0)

        # 4) Explicit vertex lock overrides smooth deg-2 prot_set membership.
        ctx4, _ = _build_chain_prot_context("Cylinder")
        ctx4.locked_exact_v = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
        with patch.dict(os.environ, WAVE6_EXACT_ELLIPSE_W23="1"):
            self.assertEqual(exact.ExactCurveCompactPass().apply(ctx4)["applied"], 0)

        # 5) Fail closed when vertex coordinates are unavailable.
        ctx5 = _ecc_context("Line")
        ctx5.seg = SimpleNamespace(vertices=None)
        ctx5.verts = None
        ctx5.prot_set = {(0, 1), (1, 2)}
        with patch.dict(os.environ, WAVE6_EXACT_ELLIPSE_W23="1"):
            self.assertEqual(exact.ExactCurveCompactPass().apply(ctx5)["applied"], 0)

    def test_mixed_natural_group_routes_to_natural_chart_and_merges_circles(self):
        ctx = _split_context("barrel")
        groups = list(periodic._groups(ctx))
        self.assertGreaterEqual(len(groups), 2)
        # Mixed flags: mark one group natural=True and the rest natural=False,
        # mirroring a real part where Cone requires natural_chart while Cylinder
        # or Torus passes same_domain probe.
        for g in groups:
            g.natural = (g.kind == "Cone")
        self.assertTrue(any(g.natural for g in groups))
        self.assertTrue(any(not g.natural for g in groups))

        with patch.dict(os.environ, WAVE6_UNIFY_CIRCLE_FIX_W23="0"), \
                patch.object(periodic, "_same_domain", wraps=periodic._same_domain) as sd_off:
            periodic._unify(ctx.final_shape, groups)
        # Under W23=0, all(g.natural) is False so _unify calls _same_domain on the full batch first.
        self.assertTrue(any(len(call.args[1]) == len(groups) for call in sd_off.call_args_list))

        with patch.dict(os.environ, WAVE6_UNIFY_CIRCLE_FIX_W23="1"), \
                patch.object(periodic, "_same_domain", wraps=periodic._same_domain) as sd_on:
            unified_on, strat_on = periodic._unify(ctx.final_shape, groups)
        self.assertEqual(strat_on, "natural_chart")
        # Under W23=1, any(g.natural) routes directly to _rebuild without running full-batch _same_domain.
        self.assertFalse(any(len(call.args[1]) == len(groups) for call in sd_on.call_args_list))
        self.assertTrue(BRepCheck_Analyzer(unified_on).IsValid())
        merged, joins = periodic._merge_circles(unified_on, groups)
        self.assertGreater(joins, 0)
        self.assertTrue(BRepCheck_Analyzer(merged).IsValid())
        self.assertEqual(periodic._audit(merged).closed, {"Cylinder": 2, "Cone": 1})
        self.assertGreaterEqual(len(list(periodic._full_circles(merged))), 2)
        _, reread = periodic._roundtrip(merged, ctx.target_step_prec)
        periodic._check_circle_export(merged, reread)
        for edge in map(TopoDS.Edge_s, periodic._map(reread, TopAbs_EDGE)):
            c = BRepAdaptor_Curve(edge)
            if c.GetType() == GeomAbs_Circle:
                self.assertTrue(BRep_Tool.SameParameter_s(edge))
                self.assertTrue(BRep_Tool.SameRange_s(edge))

    def test_same_domain_brepcheck_fallback_retries_circle_merge_and_ablates(self):
        # Reproduce the exact Wave 22 circle_rollback=brepcheck scenario:
        # same_domain fails brepcheck, falls back to natural_chart, and only W23=1
        # retries _merge_circles on the clean natural_chart rebuild.
        real_audit = periodic._audit
        real_unify = periodic._unify
        real_merge = periodic._merge_circles

        def run_case(flag_val):
            ctx = _split_context("cylinder")
            ctx.helpers["verify"] = lambda *_: (True, (0.0, 0.0, []))
            bad_shapes = set()

            def tagged_unify(orig, grps):
                sh, strat = real_unify(orig, grps)
                if strat == "same_domain":
                    bad_shapes.add(sh)
                return sh, strat

            def tagged_merge(sh, grps, *, bisect_info=None):
                out, cnt = real_merge(sh, grps, bisect_info=bisect_info)
                if sh in bad_shapes:
                    bad_shapes.add(out)
                return out, cnt

            def fail_bad_audit(sh, *args, **kwargs):
                if sh in bad_shapes:
                    raise ValueError("brepcheck")
                return real_audit(sh, *args, **kwargs)

            with patch.dict(os.environ, WAVE6_UNIFY_CIRCLE_FIX_W23=flag_val, WAVE6_UNIFY_MERGE_CIRCLES="1"), \
                    patch.object(periodic, "_unify", side_effect=tagged_unify), \
                    patch.object(periodic, "_merge_circles", side_effect=tagged_merge), \
                    patch.object(periodic, "_audit", side_effect=fail_bad_audit):
                rec = periodic.PeriodicSurfaceUnifyPass().apply(ctx)
            return ctx, rec

        ctx_off, rec_off = run_case("0")
        self.assertEqual(rec_off["applied"], 1, rec_off)
        self.assertIn("natural_chart", rec_off["notes"])
        self.assertIn("circle_joins=0", rec_off["notes"])
        self.assertIn("circle_rollback=brepcheck", rec_off["notes"])

        ctx_on, rec_on = run_case("1")
        self.assertEqual(rec_on["applied"], 1, rec_on)
        self.assertIn("natural_chart", rec_on["notes"])
        self.assertNotIn("circle_joins=0", rec_on["notes"])
        self.assertNotIn("circle_rollback=", rec_on["notes"])
        self.assertTrue(BRepCheck_Analyzer(ctx_on.final_shape).IsValid())
        _, reread = periodic._roundtrip(ctx_on.final_shape, ctx_on.target_step_prec)
        periodic._check_circle_export(ctx_on.final_shape, reread)
        self.assertEqual(len(list(periodic._full_circles(reread))), 2)


if __name__ == "__main__":
    unittest.main()
