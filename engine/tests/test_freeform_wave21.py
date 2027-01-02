# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Synthetic tests for multi-span bicubic fillet patch fitting (Wave 21).

No real STL parts, local paths, or external fixtures required.
"""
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
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAbs import GeomAbs_BSplineSurface
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt
    from scipy.spatial.transform import Rotation

    from engine.solvers.wave6.v2_brep.builder import _measure_area
    from engine.solvers.wave6.v2_brep.passes import freeform_bspline_pass as ff
    from engine.solvers.wave6.v2_brep.passes.base import V2PassContext


FLAG = "WAVE6_BSPLINE_FILLET_PATCH"


def _make_variable_fillet_grid(
    nx: int = 24,
    ny: int = 24,
    pinch: bool = False,
    sharp_step: bool = False,
    planar: bool = False,
):
    """Build a synthetic high-density smooth non-polynomial corner fillet mesh."""
    xs = np.linspace(0.0, 6.0, nx + 1)
    ys = np.linspace(0.0, 3.0, ny + 1)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    u = xx / 6.0
    v = yy / 3.0
    if planar:
        zz = np.zeros_like(xx)
    elif sharp_step:
        # 20.1-degree crease along u=0.5 (< 26 deg connectivity threshold,
        # so the fitter itself must reject it via normal/CV gates).
        zz = np.where(u < 0.5, 0.0, 2.2 * (u - 0.5))
    else:
        # Localized Gaussian/sinusoidal variable-radius blend (cannot be fit to
        # <= 0.0085 mm by global degree-5 Bernstein over the full patch).
        zz = (
            0.55 * np.exp(-((u - 0.32) ** 2 / 0.045 + (v - 0.45) ** 2 / 0.09))
            - 0.38 * np.exp(-((u - 0.72) ** 2 / 0.055 + (v - 0.60) ** 2 / 0.11))
            + 0.12 * np.sin(2.5 * np.pi * u) * np.sin(1.2 * np.pi * v)
        )
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    stride = nx + 1
    tris: list[tuple[int, int, int]] = []
    for j in range(ny):
        for i in range(nx):
            # Two interior quad holes touching at a single vertex create a pinch
            if pinch and (i, j) in ((nx // 2 - 1, ny // 2 - 1), (nx // 2, ny // 2)):
                continue
            a = j * stride + i
            tris.append((a, a + 1, a + stride + 1))
            tris.append((a, a + stride + 1, a + stride))
    return points, np.asarray(tris, dtype=np.int64)


def _make_long_boundary_mesh():
    """Smooth patch with one long straight boundary edge pinned at z=0."""
    xs = np.linspace(0.0, 5.0, 21)
    ys = np.linspace(0.0, 2.0, 11)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    # Flat along y=0 (straight wall seam), curved variable blend in interior
    t = yy / 2.0
    env = t * t * (3.0 - 2.0 * t)
    zz = env * (0.42 * np.exp(-((xx - 1.7) ** 2) / 0.9) - 0.25 * np.exp(-((xx - 3.6) ** 2) / 0.8))
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    # Merge the bottom row into a single long straight edge (0, 20) by fanning?
    # Build an explicit straight long edge by omitting intermediate bottom points
    # via a clean transition strip connecting (0,0)-(5,0) to y=ys[1].
    stride = len(xs)
    tris: list[tuple[int, int, int]] = []
    # Bottom row: connect vertex 0 and vertex (stride-1) directly to y=ys[1] row with +Z winding
    mid = stride // 2
    for i in range(mid):
        tris.append((0, stride + i + 1, stride + i))
    tris.append((0, stride - 1, stride + mid))
    for i in range(mid, len(xs) - 1):
        tris.append((stride - 1, stride + i + 1, stride + i))
    # Upper rows: regular grid
    for j in range(1, len(ys) - 1):
        for i in range(len(xs) - 1):
            a = j * stride + i
            tris.append((a, a + 1, a + stride + 1))
            tris.append((a, a + stride + 1, a + stride))
    return points, np.asarray(tris, dtype=np.int64)


def _make_ctx(points: np.ndarray, tris: np.ndarray, *, allow_bspline: bool = True, tol: float = 0.02, ff_tris=None, prot=None):
    if ff_tris is None:
        ff_set = set(range(len(tris)))
        ff_keys = {tuple(sorted(t.tolist())) for t in tris}
    else:
        ff_set = set(ff_tris)
        ff_keys = {tuple(sorted(tris[i].tolist())) for i in ff_set}
    ctx = V2PassContext(
        phase="post_build_precluster",
        cfg=SimpleNamespace(allow_bspline_freeform=allow_bspline, tolerance_mm=tol),
        seg=SimpleNamespace(vertices=points.copy(), protected_edges=set(prot or ())),
        source=None,
        verts_snap_arr=points,
        ret_work_faces=tris,
        stage1_freeform_tris=ff_set,
        stage1_freeform_tri_keys=ff_keys,
        prot_set=set(prot or ()),
    )

    def vertex(i):
        if i not in ctx.v_cache:
            ctx.v_cache[i] = BRepBuilderAPI_MakeVertex(gp_Pnt(*points[i])).Vertex()
        return ctx.v_cache[i]

    def chord(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in ctx.chord_cache:
            ctx.chord_cache[key] = BRepBuilderAPI_MakeEdge(*map(vertex, key)).Edge()
        edge = ctx.chord_cache[key]
        return edge if a < b else TopoDS.Edge_s(edge.Reversed())

    ctx.helpers.update(get_vertex=vertex, get_chord_edge=chord, measure_area=_measure_area)
    return ctx


def _edge_incidence(ctx, key):
    edge = ctx.chord_cache[key]
    out = []
    for face in ctx.retained_faces:
        it = TopExp_Explorer(face, TopAbs_EDGE)
        while it.More():
            if it.Current().IsSame(edge):
                out.append(it.Current().Orientation())
            it.Next()
    return out


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestFreeformWave21FilletPatch(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {FLAG: "1", "WAVE6_BSPLINE_SMOOTH_BOUNDARIES": "0"})
        env.start()
        self.addCleanup(env.stop)

    def test_analytic_mode_strictly_disabled(self):
        pts, tris = _make_variable_fillet_grid(20, 20, pinch=False)
        ctx = _make_ctx(pts, tris, allow_bspline=False)
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(res["applied"], 0)
        self.assertEqual(len(ctx.retained_faces), 0)
        self.assertFalse(ff.FreeformBSplinePass().guard(ctx))

    def test_env_switch_off_blocks_multiknot_pinched_fillet(self):
        pts, tris = _make_variable_fillet_grid(24, 24, pinch=True)
        self.assertEqual(ff._extract_directed_loops(tris.tolist()), [])
        self.assertGreater(len(tris), 512)
        with patch.dict(os.environ, {FLAG: "0"}):
            ctx = _make_ctx(pts, tris)
            res = ff.FreeformBSplinePass().apply(ctx)
            self.assertEqual(res["applied"], 0)
            self.assertEqual(len(ctx.retained_faces), 0)

    def test_unpinched_variable_fillet_single_multiknot_bspline(self):
        pts, tris = _make_variable_fillet_grid(24, 24, pinch=False)
        ctx = _make_ctx(pts, tris)
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(res["applied"], 1)
        self.assertEqual(len(ctx.retained_faces), 1)
        self.assertEqual(ctx.consumed_ret_tris, set(range(len(tris))))
        face = ctx.retained_faces[0]
        self.assertTrue(BRepCheck_Analyzer(face).IsValid())
        adapt = BRepAdaptor_Surface(face)
        self.assertEqual(adapt.GetType(), GeomAbs_BSplineSurface)
        # Ensure multi-span interior knots were actually built
        bs = adapt.BSpline()
        self.assertTrue(bs.NbUKnots() > 2 or bs.NbVKnots() > 2)
        # Verify tight edge tolerances
        it = TopExp_Explorer(face, TopAbs_EDGE)
        max_etol = 0.0
        while it.More():
            ed = TopoDS.Edge_s(it.Current())
            max_etol = max(max_etol, float(BRep_Tool.Tolerance_s(ed)))
            it.Next()
        self.assertLessEqual(max_etol, 0.015)

    def test_pinched_high_density_fillet_shared_cut_charts(self):
        pts, tris = _make_variable_fillet_grid(24, 24, pinch=True)
        self.assertFalse(ff._extract_directed_loops(tris.tolist()))
        self.assertGreater(len(tris), 1000)
        ctx = _make_ctx(pts, tris)
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(res["applied"], 2)
        self.assertEqual(ctx.consumed_ret_tris, set(range(len(tris))))
        for face in ctx.retained_faces:
            self.assertTrue(BRepCheck_Analyzer(face).IsValid())
            self.assertEqual(BRepAdaptor_Surface(face).GetType(), GeomAbs_BSplineSurface)
        # Verify both charts share identical BSpline poles (exact C-inf cut continuity)
        bs0 = BRepAdaptor_Surface(ctx.retained_faces[0]).BSpline()
        bs1 = BRepAdaptor_Surface(ctx.retained_faces[1]).BSpline()
        self.assertEqual(bs0.NbUPoles(), bs1.NbUPoles())
        self.assertEqual(bs0.NbVPoles(), bs1.NbVPoles())
        for iu in range(1, bs0.NbUPoles() + 1):
            for iv in range(1, bs0.NbVPoles() + 1):
                self.assertLessEqual(bs0.Pole(iu, iv).Distance(bs1.Pole(iu, iv)), 1e-12)
        # Verify every newly created cut edge appears twice with opposite orientations
        edges_cnt = {}
        for t in tris.tolist():
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                k = (a, b) if a < b else (b, a)
                edges_cnt[k] = edges_cnt.get(k, 0) + 1
        bnd_keys = {k for k, c in edges_cnt.items() if c == 1}
        shared_cuts = []
        for k in ctx.chord_cache:
            inc = _edge_incidence(ctx, k)
            if k in bnd_keys:
                self.assertEqual(len(inc), 1)
            elif len(inc) == 2:
                self.assertNotEqual(inc[0], inc[1])
                shared_cuts.append(k)
        self.assertGreater(len(shared_cuts), 0)

    def test_rotation_and_scale_invariance(self):
        pts, tris = _make_variable_fillet_grid(24, 24, pinch=True)
        for scale, angle in ((0.4, 1.1), (0.9, -1.7)):
            with self.subTest(scale=scale, angle=angle):
                rot = Rotation.from_rotvec(np.array([0.4, -0.6, 0.7]) * angle)
                p = rot.apply(pts * scale) + np.array([-3.0, 5.0, 1.5])
                tol = 0.02 * scale
                ctx = _make_ctx(p, tris, tol=tol)
                res = ff.FreeformBSplinePass().apply(ctx)
                self.assertEqual(res["applied"], 2)
                self.assertEqual(ctx.consumed_ret_tris, set(range(len(tris))))
                for face in ctx.retained_faces:
                    self.assertTrue(BRepCheck_Analyzer(face).IsValid())

    def test_long_straight_boundary_edge_pinned_tightly(self):
        pts, tris = _make_long_boundary_mesh()
        ctx = _make_ctx(pts, tris)
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertGreaterEqual(res["applied"], 1)
        self.assertEqual(ctx.consumed_ret_tris, set(range(len(tris))))
        # Check exact 3D gap along the 5.0 mm straight bottom edge (0, 20)
        long_edge = ctx.chord_cache[(0, 20)]
        self.assertLessEqual(float(BRep_Tool.Tolerance_s(long_edge)), 0.0085)

    def test_rejects_planar_sharp_step_and_fallback_tris(self):
        # Strictly planar sheet -> left to gp_Pln
        pts_p, tris_p = _make_variable_fillet_grid(20, 20, planar=True)
        ctx_p = _make_ctx(pts_p, tris_p)
        self.assertEqual(ff.FreeformBSplinePass().apply(ctx_p)["applied"], 0)

        # Sharp step / crease -> rejected by normal & CV gates
        pts_s, tris_s = _make_variable_fillet_grid(20, 20, sharp_step=True)
        ctx_s = _make_ctx(pts_s, tris_s)
        self.assertEqual(ff.FreeformBSplinePass().apply(ctx_s)["applied"], 0)

        # Analytic fallback triangles (not in stage1_freeform_tris) -> ignored
        pts_f, tris_f = _make_variable_fillet_grid(20, 20, pinch=False)
        ctx_f = _make_ctx(pts_f, tris_f, ff_tris=set())
        self.assertEqual(ff.FreeformBSplinePass().apply(ctx_f)["applied"], 0)

    def test_rejects_pinched_patch_with_protected_internal_edge(self):
        pts, tris = _make_variable_fillet_grid(20, 20, pinch=True)
        # Mark an internal edge as protected
        t0 = tris[0].tolist()
        prot_edge = (min(t0[1], t0[2]), max(t0[1], t0[2]))
        ctx = _make_ctx(pts, tris, prot={prot_edge})
        res = ff.FreeformBSplinePass().apply(ctx)
        self.assertEqual(res["applied"], 0)
        self.assertEqual(len(ctx.retained_faces), 0)


if __name__ == "__main__":
    unittest.main()
