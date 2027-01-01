"""Small geometry and rollback checks for retained rims and trim recovery."""
from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from engine.geometry_io import occt_available

if occt_available():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeVertex
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.TopAbs import TopAbs_FACE
    from OCP.gp import gp_Pln, gp_Pnt
    from engine.solvers.wave6.v2_brep.passes import V2PassContext
    from engine.solvers.wave6.v2_brep.passes import retained_island_cleanup_pass as islands
    from engine.solvers.wave6.v2_brep.passes import exact_curve_compact_pass as compact


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestSliverAndUnseenGuards(unittest.TestCase):
    def _fixture(self, scale=1., angle=0.):
        from scipy.spatial.transform import Rotation
        rot = Rotation.from_rotvec(np.array([.3, -.7, .6]) * angle).as_matrix()
        points = scale * (np.array([
            [-.1, 0., 0.], [.1, 0., 0.], [0., 1., .002],
            [0., -.0005, 0.], [0., .5, 0.],
        ]) @ rot.T + [2., -4., 1.])
        vertices = {i: BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex()
                    for i, p in enumerate(points)}
        arc = GC_MakeArcOfCircle(*(gp_Pnt(*points[i]) for i in (0, 3, 1))).Value()
        edge = BRepBuilderAPI_MakeEdge(arc).Edge()
        units = [SimpleNamespace(kind="cylinder", orig_region_id=i, unit_id=i)
                 for i in range(2)]
        ctx = V2PassContext(
            "post_build_compact", None, None,
            SimpleNamespace(tolerance_mm=.02 * scale, enforce_smlib_vise=True),
            target_step_prec=.00004 * scale, verts=points[:3], faces=np.array([[0, 1, 2]]),
            ret_work_faces=np.empty((0, 3), int), v_cache=vertices,
            analytic_faces=[(u, object()) for u in units],
            ret_cands=[(0., i, i + 1, u, 0) for i, u in enumerate(units)],
            split_ret_tris={0}, split_ret_subtris={0: [(0, 3, 4), (3, 1, 4), (0, 4, 2)]},
            curved_subdiv_chains={(0, 1): [0, 3, 1], (1, 2): [1, 4, 2]},
            chord_cache={(0, 3): edge, (1, 3): edge},
            helpers={"tri_alt3_s": lambda *args: .18 * scale, "measure_area": lambda _: 1.},
        )
        return ctx, edge

    def test_rotated_scaled_fan_keeps_grazing_vertex(self):
        for scale, angle in ((1., 0.), (.25, 1.3), (5., 2.7)):
            with self.subTest(scale=scale, angle=angle):
                ctx, edge = self._fixture(scale, angle)
                apex = ctx.v_cache[4]
                with patch.dict(os.environ, WAVE6_SLIVER_CLEANUP_V2="1"), \
                        patch.object(islands, "_arc", return_value=(edge, .0005 * scale)), \
                        patch.object(islands, "_replace", return_value=(object(), [1, 2])) as replace:
                    op = islands.RetainedIslandCleanupPass()
                    self.assertTrue(op.guard(ctx))
                    self.assertEqual(op.apply(ctx)["applied"], 1)
                self.assertEqual(replace.call_args.kwargs["closing"], [[0, 4, 2]])
                self.assertIs(ctx.v_cache[4], apex)
                self.assertNotIn(3, ctx.v_cache)
                self.assertFalse(ctx.split_ret_tris)
                self.assertEqual(ctx.exact_edge_count, 1)

    def test_disabled_or_seam_locked(self):
        ctx, _ = self._fixture()
        op = islands.RetainedIslandCleanupPass()
        with patch.dict(os.environ, WAVE6_SLIVER_CLEANUP_V2="0"):
            self.assertFalse(op.guard(ctx))
        ctx.protected_parents.add(0)
        with patch.dict(os.environ, WAVE6_SLIVER_CLEANUP_V2="1"), \
                patch.object(islands, "_arc") as arc:
            self.assertEqual(op.apply(ctx)["applied"], 0)
            arc.assert_not_called()

    def test_arc_bound_rejects_distant_midpoint(self):
        ctx, edge = self._fixture()
        ctx.v_cache[3] = BRepBuilderAPI_MakeVertex(gp_Pnt(2., -4.003, 1.)).Vertex()
        with patch.object(islands, "_arc", return_value=(edge, .0005)), \
                patch.object(islands, "_replace") as replace:
            self.assertEqual(islands._clean_fans(ctx)[0], 0)
            replace.assert_not_called()
        self.assertEqual(ctx.split_ret_tris, {0})

    def test_inverted_closure_and_protected_subedge_do_not_join(self):
        with patch.object(islands, "_arc") as arc:
            ctx, _ = self._fixture()
            ctx.split_ret_subtris[0][-1] = (4, 0, 2)
            self.assertEqual(islands._clean_fans(ctx)[0], 0)
            ctx, _ = self._fixture()
            ctx.prot_set.add((1, 3))
            self.assertEqual(islands._clean_fans(ctx)[0], 0)
            arc.assert_not_called()

    def test_failed_closing_face_restores_caches(self):
        ctx, edge = self._fixture()
        old_edges = ctx.chord_cache.copy()
        old_faces = ctx.analytic_faces.copy()
        built = []

        def make_face(ring):
            built.append(ring)
            ctx.chord_cache[0, 4] = edge
            if len(built) == 2:
                ctx.chord_cache[0, 2] = edge
                return None
            return BRepBuilderAPI_MakeFace(gp_Pln(), 0., 1., 0., 1.).Face()

        ctx.helpers["make_exact_planar_ret_face"] = make_face
        with patch.object(islands, "_arc", return_value=(edge, .0005)):
            self.assertEqual(islands._clean_fans(ctx)[:2], (0, 1))
        self.assertEqual(len(built), 2)
        self.assertEqual(ctx.chord_cache, old_edges)
        self.assertEqual(ctx.analytic_faces, old_faces)
        self.assertEqual(ctx.split_ret_tris, {0})
        self.assertEqual(len(ctx.curved_subdiv_chains), 2)
        self.assertEqual(ctx.exact_edge_count, 0)
        self.assertFalse(ctx.retained_faces)

    def test_bad_face_isolated_before_replaying_the_solid(self):
        from engine.tests.test_exact_curve_compact import _context, _split

        ctx = _context()
        ctx.final_shape, _ = _split(ctx.final_shape, "Line", -1)
        old = ctx.final_shape
        reshape = compact._reshape
        analyzer = compact.BRepCheck_Analyzer
        calls = []
        veto = []

        def audit(shape, faces, batch, before):
            calls.append(len(batch))
            if len(calls) == 1:
                veto.append(True)
                raise ValueError("brepcheck")
            return reshape(shape, faces, batch, before)

        def check(shape):
            if veto and shape.ShapeType() == TopAbs_FACE:
                veto.clear()
                return SimpleNamespace(IsValid=lambda: False)
            return analyzer(shape)

        with patch.dict(os.environ, WAVE6_EXACT_LOCAL_RETRY="1"), \
                patch.object(compact, "_reshape", side_effect=audit), \
                patch.object(compact, "BRepCheck_Analyzer", side_effect=check):
            result = compact._compact(ctx)
        self.assertEqual(calls, [2, 1])
        self.assertEqual(result["applied"], 1)
        self.assertIn("local_check", result["notes"])
        self.assertFalse(ctx.final_shape.IsSame(old))
        self.assertTrue(analyzer(ctx.final_shape).IsValid())
