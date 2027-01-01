# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Synthetic twisted strips and constrained plane junctions."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from engine.geometry_io import occt_available

if occt_available():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Pnt

    from engine.solvers.wave6.v2_brep.builder import _measure_area
    from engine.solvers.wave6.v2_brep.passes import freeform_bspline_pass as ff
    from engine.solvers.wave6.v2_brep.passes.base import V2PassContext
    from engine.solvers.wave6.v2_brep.passes.corner_prevert_v2_pass import CornerPrevertV2Pass


def _strip(scale, rotation):
    xyz, cells = [], []
    for i, y in enumerate(np.linspace(-2., 2., 13)):
        for x in (-1., 1.):
            xyz.append([x, y, -.077 * x * y])
        a = i * 2
        if i:
            cells.extend([(a-2, a-1, a+1), (a-2, a+1, a)])
    points = scale * np.array(xyz) @ rotation.T + [3., 4., 1.]
    cfg = SimpleNamespace(tolerance_mm=.02 * scale, allow_bspline_freeform=True)
    ctx = V2PassContext("post_build_precluster", None, None, cfg, verts_snap_arr=points,
                        ret_work_faces=np.array(cells), stage1_freeform_tris=set(range(len(cells))),
                        stage1_freeform_tri_keys={tuple(sorted(t)) for t in cells})

    def vertex(i):
        if i not in ctx.v_cache:
            ctx.v_cache[i] = BRepBuilderAPI_MakeVertex(gp_Pnt(*points[i])).Vertex()
        return ctx.v_cache[i]

    def edge(a, b):
        key = tuple(sorted((a, b)))
        if key not in ctx.chord_cache:
            ctx.chord_cache[key] = BRepBuilderAPI_MakeEdge(*map(vertex, key)).Edge()
        e = ctx.chord_cache[key]
        return e if a < b else TopoDS.Edge_s(e.Reversed())

    ctx.helpers.update(get_vertex=vertex, get_chord_edge=edge, measure_area=_measure_area)
    return ctx


@unittest.skipUnless(occt_available(), "requires OCCT")
class TwistedStripTests(unittest.TestCase):
    def test_fit_and_ablation(self):
        for scale, rot in [(1., np.eye(3)), (.5, Rotation.from_rotvec([.7, .2, -.6]).as_matrix()),
                           (1.5, Rotation.from_rotvec([-.2, .6, .4]).as_matrix())]:
            errors = []
            for flag in ("0", "1"):
                ctx = _strip(scale, rot)
                build = ff._build_bspline_height_surface
                with patch.dict(os.environ, WAVE6_BSPLINE_ADAPTIVE_FIT=flag), \
                        patch.object(ff, "_build_bspline_height_surface", wraps=build) as spy:
                    self.assertEqual(ff.FreeformBSplinePass().apply(ctx)["applied"], 1)
                origin, frame, lengths, c, d, grid = spy.call_args.args
                self.assertEqual(grid is None, flag == "0")
                surf = build(origin, frame, lengths, c, d, grid)
                n = 24
                bary = np.array([(i, j, n-i-j) for i in range(n+1) for j in range(n+1-i)]) / n
                xyz = (bary @ ctx.verts_snap_arr[ctx.ret_work_faces]).reshape(-1, 3)
                uv = (xyz - origin) @ frame[:2].T / lengths
                fitted = np.array([surf.Value(u, v).Coord() for u, v in uv])
                errors.append(np.max(np.linalg.norm(xyz - fitted, axis=1)) / scale)
                # Both flanks of the saddle must remain monotone, with
                # opposite slopes. Check between diagonal samples as well.
                for x in (-.8, .8):
                    line = np.column_stack((np.full(401, x), np.linspace(-2, 2, 401), np.zeros(401)))
                    chart = (scale * line @ rot.T + [3., 4., 1.] - origin) @ frame[:2].T / lengths
                    heights = np.array([surf.Value(u, v).Coord() for u, v in chart]) @ rot[:, 2]
                    self.assertTrue(np.all(x * np.diff(heights) < 0))
            self.assertLess(errors[1], errors[0])
            self.assertLess(errors[1], .0095)

    def test_analytic_mode(self):
        ctx = _strip(1., np.eye(3))
        ctx.cfg.allow_bspline_freeform = False
        original = ctx.verts_snap_arr.copy()
        with patch.dict(os.environ, WAVE6_BSPLINE_ADAPTIVE_FIT="1"), \
                patch.object(ff, "_strip_fit", side_effect=AssertionError):
            self.assertEqual(ff.FreeformBSplinePass().apply(ctx)["applied"], 0)
        np.testing.assert_array_equal(ctx.verts_snap_arr, original)
        self.assertFalse(ctx.v_cache or ctx.chord_cache or ctx.retained_faces or ctx.consumed_ret_tris)


def _deck(scale, rot, excursion):
    """Two noisy pieces of a deck meet across a rectangular raised island."""
    from engine.solvers.wave6.v2_brep.builder import _PatchUnit, _extract_directed_boundary_loops

    grid = np.arange(17 * 17).reshape(17, 17)
    xyz = [[x, y, excursion * max(0, x-8) / 8] for y in range(17) for x in range(17)]
    faces, labels = [], []
    for y in range(16):
        for x in range(16):
            if 6 <= x < 10 and 6 <= y < 10:
                continue
            a = grid[y, x]
            faces.extend([(a, a+1, a+18), (a, a+18, a+17)])
            labels.extend([int(x >= 8)] * 2)
    # An upright wall along one inner rim must keep its height and both edges.
    a, b = grid[6, 6:8]
    c = len(xyz)
    xyz.extend([[6., 6., .35], [7., 6., .35]])
    faces.extend([(a, b, c+1), (a, c+1, c)])
    labels.extend([2, 2])
    verts = scale * np.array(xyz) @ rot.T + [4., -7., 8.]
    seg = SimpleNamespace(vertices=verts, faces=np.array(faces), fit_budget_mm=.01*scale,
                          tolerance_mm=.02*scale, regions=[])
    ctx = V2PassContext("pre_build_resolve", seg, seg, None, feature_tags=["has_plane"])
    for i in range(3):
        indices = np.flatnonzero(np.array(labels) == i)
        loop, = _extract_directed_boundary_loops(seg.faces, indices)
        z = (.001 * scale if i == 1 else 0.)
        params = dict(origin=(verts[a] + z*rot[:, 2]).tolist(),
                      normal=(rot[:, 2] if i < 2 else -rot[:, 1]).tolist())
        ctx.units.append(_PatchUnit(i, i, "plane", params, indices, len(indices)*scale**2/2,
                                    None, loop, [], 0., 0.))
        ctx.region_bverts[i] = set(loop)
        seg.regions.append(SimpleNamespace(face_indices=indices))
        for v in loop:
            ctx.vert_units.setdefault(v, set()).add(i)
    ctx.v_rids_map = {v: tuple(sorted(ids)) for v, ids in ctx.vert_units.items()}
    ctx.vert_conflicts = {v: [(1, .001*scale)] for v in grid[1:5, 8]}
    ctx.rim_seeds = {v: verts[v].copy() for v in (a, grid[0, 8])}
    return ctx


@unittest.skipUnless(occt_available(), "requires OCCT")
class DeckTests(unittest.TestCase):
    def test_cone_termination_reprojects_transverse_corners(self):
        from engine.solvers.wave6.v2_brep.geometry import signed_distance

        pts = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        supports = [("plane", dict(normal=n, origin=o)) for n, o in (
            ([0., 0., 1.], [0., 0., .001]), ([1., 0., 0.], pts[0]),
            ([0., 1., 0.], pts[0]), ([1., 0., 0.], pts[2]), ([0., 1., 0.], pts[2]))]
        supports.append(("cone", dict(apex=[-1., 0., -1.], axis=[1., 0., 0.],
                                      half_angle=np.pi/4, outward=True)))
        units = [SimpleNamespace(kind=k, params=p, orig_region_id=i, bundle=None, area_mm2=1.,
                                 outer_loop=[] if i else [0, 1, 2, 3], hole_loops=[])
                 for i, (k, p) in enumerate(supports)]
        seg = SimpleNamespace(vertices=pts, faces=np.array([[0, 1, 2], [0, 2, 3]]),
                              regions=[SimpleNamespace(face_indices=[0, 1])],
                              tolerance_mm=.02, fit_budget_mm=.01)
        inc = {0: (0, 1, 2, 5), 1: (0, 2), 2: (0, 3, 4), 3: (0, 1, 4)}
        ctx = V2PassContext("pre_build_resolve", seg, seg, None, units=units, v_rids_map=inc,
                            vert_units={v: set(ids) for v, ids in inc.items()},
                            region_bverts={i: {v for v in inc if i in inc[v]} for i in range(6)},
                            vert_conflicts={0: [(0, .001)]},
                            rim_seeds={v: pts[v] + [0., 0., .001] for v in (2, 3)})
        with patch.dict(os.environ, WAVE6_DECK_PREVERT_RESCUE="1", WAVE6_DEMOTION_RESCUE_V3="1"):
            from engine.solvers.wave6.v2_brep.passes import corner_prevert_v2_pass as cp
            from collections import Counter
            self.assertEqual(cp._rescue_anchored(ctx, dict(enumerate(units)),
                                                 Counter(range(len(units))), {}), 1)
        self.assertTrue(ctx.changed)
        for v, xyz in ctx.rim_seeds.items():
            for i in inc[v]:
                self.assertLess(abs(signed_distance(units[i].kind, units[i].params, xyz)), 1.e-10)
        np.testing.assert_allclose(ctx.rim_seeds[0], pts[0], atol=1.e-10)

    def test_cutout_and_wall(self):
        for scale, rot in [(1., np.eye(3)), (.4, Rotation.from_rotvec([.6, -.3, 1.]).as_matrix()),
                           (3., Rotation.from_rotvec([.2, .7, -.4]).as_matrix())]:
            ctx = _deck(scale, rot, .001)
            wall = ctx.units[-1]
            before = ctx.seg.vertices.copy()
            op = CornerPrevertV2Pass()
            with patch.dict(os.environ, WAVE6_DECK_PREVERT_RESCUE="1"):
                self.assertTrue(op.guard(ctx))
                self.assertEqual(op.apply(ctx)["applied"], 1)
            self.assertTrue(ctx.changed)
            deck, other = ctx.units
            self.assertIs(other, wall)
            self.assertEqual(len(deck.face_indices), 480)
            self.assertEqual(len(deck.outer_loop), 64)
            self.assertEqual(list(map(len, deck.hole_loops)), [16])
            self.assertEqual(set(wall.outer_loop) & set(deck.hole_loops[0]), {108, 109})
            self.assertAlmostEqual(deck.area_mm2 / scale**2, 240.)
            np.testing.assert_array_equal(ctx.seg.vertices, before)

    def test_ablation_and_unsafe_motion(self):
        for flag, excursion in [("0", .001), ("1", .01)]:
            ctx = _deck(1., np.eye(3), excursion)
            original = list(ctx.units)
            with patch.dict(os.environ, WAVE6_DECK_PREVERT_RESCUE=flag):
                self.assertEqual(CornerPrevertV2Pass().apply(ctx)["applied"], 0)
            self.assertFalse(ctx.changed)
            self.assertEqual(ctx.units, original)
            self.assertFalse(ctx.cap_roots)
