"""Synthetic regressions for dense trims and retry snapping."""
import os
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from engine.geometry_io import occt_available


def transforms():
    yield np.eye(3), 1.
    yield Rotation.from_rotvec([.73, -.35, .86]).as_matrix(), .5
    yield Rotation.from_rotvec([-.71, .94, -.43]).as_matrix(), 4.


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestRetrySnap(unittest.TestCase):
    def test_flips_and_hairpins_reach_scalar_checks(self):
        from engine.solvers.wave6.v2_brep.builder import _guard_candidates

        for rot, scale in transforms():
            xyz = np.outer([0., 1., 2., 3.], scale * rot[:, 0])
            for kind, row in (("edge", (0, 1)), ("turn", (0, 1, 2))):
                with patch.dict(os.environ, WAVE6_TITAN_FIX_V1="1"):
                    items = [row] * 64
                    self.assertFalse(list(_guard_candidates(items, xyz, {}, set(), kind)))
                    self.assertEqual(list(_guard_candidates(items, xyz, {1: -xyz[1]}, set(), kind)), items)
                    self.assertEqual(list(_guard_candidates(items, xyz, {}, {1}, kind)), items)

    def test_ordered_rollback(self):
        from engine.solvers.wave6.v2_brep.builder import _guard_candidates

        for rot, scale in transforms():
            xyz = scale * (np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                                      [2., 0., 0.], [2., 1., 0.]]) @ rot.T)
            # One flipped triangle, then a safe neighbor sharing the
            # rollback vertex. The late test must see the live geometry.
            tris = [(0, 1, 2), (1, 3, 4)] + [(0, 3, 4)] * 80
            snapped = {1: -xyz[1]}
            with patch.dict(os.environ, WAVE6_TITAN_FIX_V1="0"):
                self.assertEqual(list(_guard_candidates(tris, xyz, snapped, set(), "triangle")), tris)
            with patch.dict(os.environ, WAVE6_TITAN_FIX_V1="1"):
                reverted = set()
                check = _guard_candidates(tris, xyz, snapped, reverted, "triangle")
                self.assertEqual(next(check), tris[0])
                snapped[1] = xyz[1].copy()
                reverted.add(1)
                self.assertEqual(list(check), [tris[1]])

    def test_threshold_and_collapse_are_rechecked(self):
        from engine.solvers.wave6.v2_brep.builder import _guard_candidates

        xyz = np.eye(3)
        xyz[2] = 0.
        tris = [(0, 1, 2)] * 64
        with patch.dict(os.environ, WAVE6_TITAN_FIX_V1="1"):
            for y in (0., 2.5e-5, -1.):
                moved = {1: np.array([0., y, 0.])}
                self.assertEqual(list(_guard_candidates(tris, xyz, moved, set(), "triangle")), tris)


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestIntersectionTrims(unittest.TestCase):
    def test_dense_guard_ignores_chart_cuts_and_planar_rims(self):
        from types import SimpleNamespace
        from engine.solvers.wave6.v2_brep.builder import _dense_intersections

        units = [SimpleNamespace(kind=k, orig_region_id=i) for i, k in
                 enumerate(("cone", "plane", "cylinder"))]
        units.append(units[0])
        pairs = {(0, 1): range(5000), (0, 3): range(5000), (0, 2): range(64)}
        with patch.dict(os.environ, WAVE6_TITAN_FIX_V1="1", WAVE6_EXACT_NONCONIC_CURVES="1"):
            self.assertFalse(_dense_intersections(units, pairs))
            pairs[0, 2] = range(4096)
            self.assertTrue(_dense_intersections(units, pairs))
            with patch.dict(os.environ, WAVE6_TITAN_FIX_V1="0"):
                self.assertFalse(_dense_intersections(units, pairs))

    def test_non_rational_arc_and_off_curve_rejection(self):
        from OCP.Geom import Geom_Ellipse
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
        from engine.solvers.wave6.v2_brep.passes.exact_curve_compact_pass import polynomial_arc

        for rot, scale in transforms():
            ax = gp_Ax2(gp_Pnt(), gp_Dir(*rot[:, 2]), gp_Dir(*rot[:, 0]))
            oval = Geom_Ellipse(ax, 2.01 * scale, 2 * scale)
            ts = np.linspace(.1, 1.2, 43)
            pts = np.array([oval.Value(t).Coord() for t in ts])
            trim = polynomial_arc(oval, pts, scale * 1e-5)
            self.assertIsNotNone(trim)
            self.assertFalse(trim.IsRational())
            self.assertTrue(trim.IsCN(2))
            for t in ts:
                self.assertLess(trim.Value(t).Distance(oval.Value(t)), 1e-8 * scale)
            pts[1] += .01 * scale * rot[:, 2]
            self.assertIsNone(polynomial_arc(oval, pts, scale * 1e-5))

    @staticmethod
    def crossing(rot, scale):
        from OCP.Geom import Geom_CylindricalSurface
        from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

        # Intersection of two skew-radius cylinders on the positive Z branch.
        z, x = gp_Dir(*rot[:, 2]), gp_Dir(*rot[:, 0])
        pair = (Geom_CylindricalSurface(gp_Ax3(gp_Pnt(), z, x), scale),
                Geom_CylindricalSurface(gp_Ax3(gp_Pnt(), x, z), 2 * scale))
        t = np.linspace(.3, .85, 19)
        points = np.column_stack((np.cos(t), np.sin(t), np.sqrt(4 - np.sin(t)**2)))
        return pair, scale * (points @ rot.T)

    def test_trim_rotation_scale_and_reversal(self):
        from engine.solvers.wave6.v2_brep.passes.exact_curve_compact_pass import trimmed_intersections

        for rot, scale in transforms():
            pair, points = self.crossing(rot, scale)
            cache = {}
            with patch.dict(os.environ, WAVE6_TITAN_FIX_V1="1"):
                for path in (points, points[::-1]):
                    curves = trimmed_intersections(pair, path, .02 * scale, cache)
                    self.assertTrue(curves)
                    c = curves[0]
                    ends = np.array([c.StartPoint().Coord(), c.EndPoint().Coord()])
                    for p in points[[0, -1]]:
                        self.assertLess(np.linalg.norm(ends - p, axis=1).min(), 1e-6 * scale)
                    self.assertIsNot(c, next(iter(cache.values()))[0].curve)
                copies, _ = self.crossing(rot, scale)
                self.assertTrue(trimmed_intersections(copies, points, .02 * scale, cache))
                self.assertEqual(len(cache), 1)
                copies[0].SetRadius(1.1 * scale)
                self.assertFalse(trimmed_intersections(copies, points, .02 * scale, cache))
                self.assertEqual(len(cache), 2)

    def test_rejection_preserves_original_chain(self):
        from engine.solvers.wave6.v2_brep.passes import exact_curve_compact_pass as compact

        pair, points = self.crossing(np.eye(3), 1.)
        original = points.copy()
        cache = {}
        with patch.dict(os.environ, WAVE6_TITAN_FIX_V1="0"):
            self.assertEqual(compact.trimmed_intersections(pair, points, .02, cache), [])
            self.assertFalse(cache)
        with patch.dict(os.environ, WAVE6_TITAN_FIX_V1="1"):
            with patch.object(compact, "_trim_branch", side_effect=ValueError("cusp")):
                self.assertEqual(compact.trimmed_intersections(pair, points, .02, cache), [])
            self.assertEqual(compact.trimmed_intersections(pair, points + .1, .02, cache), [])
            self.assertTrue(compact.trimmed_intersections(pair, points, .02, cache))
        np.testing.assert_array_equal(points, original)
