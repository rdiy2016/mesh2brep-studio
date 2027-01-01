# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Synthetic saddle sheets with real OCCT planar islands and shared trims."""
from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from engine.geometry_io import occt_available

if occt_available():
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from scipy.spatial.transform import Rotation

    from engine.solvers.wave6.v2_brep.passes import freeform_bspline_pass as ff
    from engine.tests.test_freeform_saddle_wave13 import _context, _incidence


FLAG = "WAVE6_BSPLINE_SADDLE_ABSORB"


def _sheet(cells=(21, 31), scale=1., angle=0., width=1.):
    # Each individual cell on this separable quadratic is exactly planar.
    xy = np.array([(i - 4, j - 3) for j in range(7) for i in range(9)], dtype=float)
    xy[xy >= 0] += width - 1.
    x, y = xy.T
    points = np.column_stack((x, y, .002 * (x*x - y*y) / width**2))
    p = Rotation.from_rotvec(np.array([.41, -.21, .79]) * angle).apply(points * scale)
    p += [3., -7., 2.]

    def triangles(a):
        return [(a, a+1, a+10), (a, a+10, a+9)]

    free = [t for a in range(54) if a % 9 < 8 and a not in cells for t in triangles(a)]
    ctx = _context(p, np.asarray(free), p.copy())
    ctx.cfg.tolerance_mm *= scale
    ctx.faces = np.array(free + [t for a in cells for t in triangles(a)])
    for uid, a in enumerate(cells):
        idx = len(free) + uid*2
        unit = SimpleNamespace(unit_id=uid, orig_region_id=uid, kind="plane",
                               face_indices=np.array([idx, idx+1]), hole_loops=[])
        loop = [a, a+1, a+10, a+9]
        wire = BRepBuilderAPI_MakeWire()
        for u, v in zip(loop, loop[1:] + loop[:1]):
            wire.Add(ctx.helpers["get_chord_edge"](u, v))
            ctx.analytic_boundary_edges.add(tuple(sorted((u, v))))
            ctx.directed_edge_owner[u, v] = uid
        ctx.analytic_faces.append((unit, BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()))
    return ctx


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestFreeformIslandAbsorb(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"WAVE6_BSPLINE_SADDLE_FIT": "1",
                                      "WAVE6_BSPLINE_SMOOTH_BOUNDARIES": "0"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(FLAG, None)

    def test_pinched_holes_become_one_bicubic_under_rotation_and_scaling(self):
        for scale, angle in ((1., 0.), (.23, 1.9), (3., -2.)):
            with self.subTest(scale=scale):
                ctx = _sheet(scale=scale, angle=angle)
                outline = ctx.helpers["get_chord_edge"](0, 1)
                result = ff.FreeformBSplinePass().apply(ctx)
                self.assertEqual(result["applied"], 1)
                self.assertEqual(ctx.compaction["bspline_absorbed_planes"], 2)
                self.assertEqual(ctx.consumed_ret_tris, set(range(92)))
                self.assertFalse(ctx.analytic_faces)
                self.assertFalse(ctx.analytic_boundary_edges)
                self.assertFalse(ctx.directed_edge_owner)
                face, = ctx.retained_faces
                self.assertTrue(BRepCheck_Analyzer(face).IsValid())
                surface = BRepAdaptor_Surface(face)
                self.assertEqual(surface.GetType(), GeomAbs_BSplineSurface)
                self.assertEqual((surface.UDegree(), surface.VDegree()), (3, 3))
                self.assertEqual(len(ctx.chord_cache), 28)
                self.assertTrue(outline.IsSame(ctx.chord_cache[0, 1]))
                self.assertTrue(all(len(_incidence(ctx, e)) == 1 for e in ctx.chord_cache))

    def test_disabled_or_strict_never_attempts_absorption(self):
        for flag, allow in (("0", True), ("1", False)):
            ctx = _sheet()
            ctx.cfg.allow_bspline_freeform = allow
            with patch.dict(os.environ, {FLAG: flag}), patch.object(ff, "_absorb_candidates") as attempt:
                result = ff.FreeformBSplinePass().apply(ctx)
                attempt.assert_not_called()
            self.assertEqual(len(ctx.analytic_faces), 2)
            self.assertEqual(result["applied"], 2 if allow else 0)

    def test_curved_and_demoted_neighbors_survive(self):
        for kind in ("cylinder", "cone", "sphere", "torus", "plane"):
            with self.subTest(kind=kind):
                ctx = _sheet((21,))
                unit, old = ctx.analytic_faces[0]
                unit.kind = kind
                if kind == "plane":
                    ctx.demoted_rids.add(unit.orig_region_id)
                ff.FreeformBSplinePass().apply(ctx)
                self.assertTrue(ctx.analytic_faces[0][1].IsSame(old))
                self.assertEqual(ctx.compaction["bspline_absorbed_planes"], 0)

    def test_protected_edge_survives_alternate_path(self):
        for source in ("prot_set", "protected_edges"):
            ctx = _sheet((21,))
            if source == "prot_set":
                ctx.prot_set.add((21, 22))
            else:
                ctx.seg.protected_edges = np.array([[22, 21]])
            original = ctx.chord_cache[21, 22]
            ff.FreeformBSplinePass().apply(ctx)
            self.assertEqual(len(ctx.analytic_faces), 1)
            self.assertTrue(original.IsSame(ctx.chord_cache[21, 22]))
            self.assertEqual(len(_incidence(ctx, (21, 22))), 1)

    def test_source_and_snapped_creases_remain_live_trims(self):
        for source in (True, False):
            ctx = _sheet((21,))
            p = ctx.seg.vertices if source else ctx.verts_snap_arr
            # Vertex 12 is opposite the lower rim, outside the OCCT cache.
            p[12, 2] += .2
            crease = ctx.chord_cache[21, 22]
            ff.FreeformBSplinePass().apply(ctx)
            self.assertTrue(crease.IsSame(ctx.chord_cache[21, 22]))
            self.assertEqual(len(_incidence(ctx, (21, 22))), 1)
            across = next(i for i, t in enumerate(ctx.ret_work_faces) if set(t) == {12, 21, 22})
            self.assertNotIn(across, ctx.consumed_ret_tris)

    def test_failure_after_attaching_pcurves_restores_baseline(self):
        ctx = _sheet()
        measure = ctx.helpers["measure_area"]
        calls = []

        def fail_first(face):
            calls.append(face)
            return 0. if len(calls) == 1 else measure(face)

        with patch.dict(ctx.helpers, measure_area=fail_first):
            result = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(result["rolled_back"], 1)
        self.assertEqual(result["applied"], 2)
        self.assertEqual(len(ctx.analytic_faces), 2)
        self.assertEqual(len(ctx.directed_edge_owner), 8)
        self.assertEqual(len(ctx.analytic_boundary_edges), 8)
        baseline = _sheet()
        with patch.dict(os.environ, {FLAG: "0"}):
            ff.FreeformBSplinePass().apply(baseline)
        self.assertEqual(ctx.consumed_ret_tris, baseline.consumed_ret_tris)
        self.assertEqual(ctx.chord_cache.keys(), baseline.chord_cache.keys())
        for key, e in ctx.chord_cache.items():
            ref = baseline.chord_cache[key]
            self.assertEqual(e.TShape().Curves().Size(), ref.TShape().Curves().Size())
            self.assertAlmostEqual(BRep_Tool.Tolerance_s(e), BRep_Tool.Tolerance_s(ref))

    def test_large_two_triangle_wall_rejected_despite_accurate_fit(self):
        ctx = _sheet((21,), width=5.)
        p = ctx.seg.vertices
        self.assertIsNotNone(ff._saddle_fit(p, p, ctx.faces, .02))
        ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(len(ctx.analytic_faces), 1)

    def test_separated_retained_pair_is_included(self):
        # Removing both neighbors of the top-right cell isolates two triangles.
        ctx = _sheet((43, 51))
        baseline = _sheet((43, 51))
        with patch.dict(os.environ, {FLAG: "0"}):
            ff.FreeformBSplinePass().apply(baseline)
        self.assertFalse({90, 91} & baseline.consumed_ret_tris)
        ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(len(ctx.retained_faces), 1)
        self.assertEqual(ctx.consumed_ret_tris, set(range(92)))
        self.assertEqual(ctx.compaction["bspline_absorbed_planes"], 2)

    def test_shared_protected_cut_has_opposite_uses_on_one_control_net(self):
        ctx = _sheet((21, 31, 14, 39))
        edge = (21, 22)
        ctx.prot_set.add(edge)
        original = ctx.chord_cache[edge]
        ff.FreeformBSplinePass().apply(ctx)
        self.assertFalse(ctx.analytic_faces)
        self.assertEqual(len(ctx.retained_faces), 2)
        self.assertTrue(original.IsSame(ctx.chord_cache[edge]))
        self.assertEqual(len(set(_incidence(ctx, edge))), 2)
        left, right = [BRep_Tool.Surface_s(f) for f in ctx.retained_faces]
        for i in range(1, 5):
            for j in range(1, 5):
                self.assertLess(left.Pole(i, j).Distance(right.Pole(i, j)), 1.e-12)

    def test_existing_exact_line_is_reused_without_substituting_a_chord(self):
        ctx = _sheet((0,))
        edge = ctx.chord_cache.pop((0, 1))
        ctx.absorbed_edges.add((0, 1))
        ctx.exact_runs[0, 0, 1] = ([0, 1], edge)
        ff.FreeformBSplinePass().apply(ctx)
        self.assertFalse(ctx.analytic_faces)
        self.assertNotIn((0, 1), ctx.chord_cache)
        it = ff.TopExp_Explorer(ctx.retained_faces[0], ff.TopAbs_EDGE)
        while it.More() and not it.Current().IsSame(edge):
            it.Next()
        self.assertTrue(it.More())

    def test_demoted_tip_requires_a_whole_plane(self):
        for kind, count in (("plane", 2), ("plane", 1), ("cone", 2), ("cylinder", 2)):
            with self.subTest(kind=kind, count=count):
                ctx = _sheet((21, 31))
                unit, _ = ctx.analytic_faces.pop()
                ctx.demoted_rids.add(unit.orig_region_id)
                for e, uid in list(ctx.directed_edge_owner.items()):
                    if uid == unit.unit_id:
                        del ctx.directed_edge_owner[e]
                        key = tuple(sorted(e))
                        ctx.analytic_boundary_edges.remove(key)
                        del ctx.chord_cache[key]
                ctx.seg.regions = [SimpleNamespace(region_id=unit.orig_region_id,
                                                   kind=kind, face_indices=unit.face_indices)]
                tip = ctx.faces[unit.face_indices[:count]]
                ctx.ret_work_faces = np.vstack((ctx.ret_work_faces, tip))
                ff.FreeformBSplinePass().apply(ctx)
                used = ctx.consumed_ret_tris & {92, 93}
                self.assertEqual(used, {92, 93} if (kind, count) == ("plane", 2) else set())

    def test_shortened_rim_checks_both_original_triangles(self):
        for bump in (0., .03):
            with self.subTest(bump=bump):
                ctx = _sheet((21,))
                # Live triangle (0, 1, 10) replaced the following two original
                # facets. Moving the hidden midpoint must invalidate the fit.
                p = ctx.seg.vertices
                ctx.seg.vertices = np.vstack((p, .5*(p[0]+p[1]) + [0., 0., bump]))
                ctx.verts_snap_arr = ctx.seg.vertices.copy()
                ctx.faces[0] = (0, 63, 10)
                ctx.stage1_freeform_tris.add(len(ctx.faces))
                ctx.faces = np.vstack((ctx.faces, (63, 1, 10)))
                ctx.stage1_freeform_tri_keys = {tuple(sorted(ctx.faces[i]))
                                                for i in ctx.stage1_freeform_tris}
                ctx.analytic_boundary_edges.add((0, 1))
                ctx.prot_set.add((0, 1))
                original = ctx.helpers["get_chord_edge"](0, 1)
                ff.FreeformBSplinePass().apply(ctx)
                self.assertEqual(0 in ctx.consumed_ret_tris, bump == 0.)
                self.assertEqual(len(ctx.analytic_faces), int(bump != 0.))
                self.assertTrue(original.IsSame(ctx.chord_cache[0, 1]))
