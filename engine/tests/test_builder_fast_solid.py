"""Synthetic shell orientation, validation and local retry regressions."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from engine.geometry_io import occt_available

if occt_available():
    from OCP.BRep import BRep_Builder
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_OUT
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape, TopoDS_Shell
    from OCP.gp import gp_Pnt

    from engine.solvers.wave6 import occt_utils as brep
    from engine.solvers.wave6.v2_brep import builder


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestFastSolid(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, WAVE6_FAST_SOLID_ASSEMBLY="1"))
        self.repair = self.enterContext(patch.object(builder, "ShapeFix_Solid", wraps=builder.ShapeFix_Solid))
        self.outer = BRepPrimAPI_MakeBox(10., 10., 10.).Shell()

    def test_single_shell_both_windings(self):
        for shell in (self.outer, self.outer.Reversed()):
            with self.subTest(winding=shell.Orientation()), \
                    patch.object(builder, "BRepCheck_Analyzer", wraps=builder.BRepCheck_Analyzer) as check:
                validated = []
                solid, = builder._assemble_solids_from_sewed(shell, validated=validated)
                self.assertIs(solid, validated[0])
                self.assertAlmostEqual(brep.signed_volume(solid), 1000.)
                check.assert_called_once_with(solid)
        self.repair.assert_not_called()

    def test_hollow_box_subtracts_inner_shell(self):
        b = BRep_Builder()
        pair = TopoDS_Compound()
        b.MakeCompound(pair)
        b.Add(pair, BRepPrimAPI_MakeBox(gp_Pnt(2., 2., 2.), 6., 6., 6.).Shell().Reversed())
        b.Add(pair, self.outer)
        solid, = builder._assemble_solids_from_sewed(pair)
        self.assertTrue(brep.is_valid(solid))
        self.assertAlmostEqual(brep.signed_volume(solid), 784.)
        for x, state in ((1., TopAbs_IN), (5., TopAbs_OUT), (11., TopAbs_OUT)):
            self.assertEqual(BRepClass3d_SolidClassifier(solid, gp_Pnt(x, 5., 5.), 1e-6).State(), state)
        self.repair.assert_not_called()

    def test_one_reversed_face_needs_repair_despite_closed_flag(self):
        b = BRep_Builder()
        broken = TopoDS_Shell()
        b.MakeShell(broken)
        faces = TopExp_Explorer(self.outer, TopAbs_FACE)
        b.Add(broken, faces.Current().Reversed())
        faces.Next()
        while faces.More():
            b.Add(broken, faces.Current())
            faces.Next()
        broken.Closed(True)
        validated = []
        fixed, = builder._assemble_solids_from_sewed(broken, validated=validated)
        self.repair.assert_called_once()
        self.assertEqual(validated, [])
        self.assertTrue(brep.is_valid(fixed))
        self.assertAlmostEqual(brep.signed_volume(fixed), 1000.)

    def test_fast_path_disabled(self):
        with patch.dict(os.environ, WAVE6_FAST_SOLID_ASSEMBLY="0"):
            solid, = builder._assemble_solids_from_sewed(self.outer)
        self.repair.assert_called_once()
        self.assertTrue(brep.is_valid(solid))

    def test_same_endpoint_tolerances_as_repair(self):
        from OCP.BRep import BRep_Tool
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
        from OCP.TopoDS import TopoDS

        def tolerances(flag):
            shell = BRepPrimAPI_MakeBox(2., 2., 2.).Shell()
            edge = TopoDS.Edge_s(TopExp_Explorer(shell, TopAbs_EDGE).Current())
            BRep_Builder().UpdateEdge(edge, 3.4e-5)
            with patch.dict(os.environ, WAVE6_FAST_SOLID_ASSEMBLY=flag):
                solid, = builder._assemble_solids_from_sewed(shell)
            self.assertEqual(BRep_Tool.Tolerance_s(edge), 3.4e-5)
            vertices = TopExp_Explorer(solid, TopAbs_VERTEX)
            result = {}
            while vertices.More():
                v = TopoDS.Vertex_s(vertices.Current())
                result[BRep_Tool.Pnt_s(v).Coord()] = BRep_Tool.Tolerance_s(v)
                vertices.Next()
            return result

        self.assertEqual(tolerances("1"), tolerances("0"))
        self.repair.assert_called_once()

    def test_already_valid_only_applies_to_input(self):
        solid = BRepPrimAPI_MakeBox(1., 1., 1.).Solid()
        with patch.object(brep, "is_valid", return_value=False) as check:
            self.assertIsNone(brep.orient_solid(solid))
            check.assert_called_once_with(solid)
            check.reset_mock()
            self.assertIs(brep.orient_solid(solid, already_valid=True), solid)
            self.assertIsNone(brep.orient_solid(None, already_valid=True))
            self.assertIsNone(brep.orient_solid(TopoDS_Shape(), already_valid=True))
            check.assert_not_called()
            self.assertIsNone(brep.orient_solid(solid.Reversed(), already_valid=True))
            check.assert_called_once()
            self.assertGreater(brep.signed_volume(check.call_args.args[0]), 0.)

    def test_touched_reversed_wire_keeps_edge_identities_and_traversal(self):
        from OCP.ShapeBuild import ShapeBuild_ReShape
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_WIRE
        from OCP.TopoDS import TopoDS, TopoDS_Wire

        def first_wire(shape):
            face = TopExp_Explorer(shape, TopAbs_FACE).Current().Oriented(TopAbs_FORWARD)
            return TopExp_Explorer(face, TopAbs_WIRE).Current()

        def edges(wire):
            exp = TopExp_Explorer(wire, TopAbs_EDGE)
            while exp.More():
                yield TopoDS.Edge_s(exp.Current())
                exp.Next()

        # Store a valid loop backwards with compensating orientation.
        b = BRep_Builder()
        wire = first_wire(self.outer)
        original = list(edges(wire))
        backwards = TopoDS_Wire()
        b.MakeWire(backwards)
        for e in reversed(original):
            b.Add(backwards, e.Reversed())
        backwards.Closed(True)
        op = ShapeBuild_ReShape()
        op.Replace(wire, backwards.Reversed())
        shell = op.Apply(self.outer)
        b.UpdateEdge(original[0], 3.4e-5)
        solid, = builder._assemble_solids_from_sewed(shell)
        self.repair.assert_not_called()
        actual = list(edges(first_wire(solid)))
        self.assertEqual(len(actual), len(original))
        self.assertTrue(all(a.IsEqual(b) for a, b in zip(original, actual)))


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestBatchPeel(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace

        # Three independent fans. Only the first two have crossing witnesses.
        faces = [(v, v+i, v+i+1) for v in (0, 10, 20) for i in range(1, 9)]
        self.seg = SimpleNamespace(faces=np.array(faces), face_region_ids=np.repeat(np.arange(3), 8))
        self.cfg = builder.BuilderConfig()
        self.initial = None, set(), {0, 8}, {"step_prec": 4e-5, "corners": {0: [0], 1: [8]}}

    def run_probe(self, flag, *probes):
        with patch.dict(os.environ, WAVE6_BATCH_PEEL_RETRY=flag), \
                patch.object(builder, "_build_hybrid_pass", side_effect=[self.initial, *probes]) as scan:
            _, bad, tris, _ = builder._build_hybrid_once(self.seg, None, set(), {}, self.cfg, set())
        self.assertEqual(bad, set())
        return tris, scan.call_args_list

    def test_disjoint_failures_and_healthy_neighbor(self):
        more = None, set(), {1, 9, 16}, {"step_prec": 4e-5, "corners": {0: [1], 1: [9], 2: [16]}}
        tris, calls = self.run_probe("1", more, (None, set(), set(), {}))
        self.assertEqual(tris, {0, 1, 8, 9})
        self.assertEqual(calls[1].kwargs["scope"], {0, 1})
        self.assertEqual(calls[1].args[5], {0, 8})
        self.assertEqual(calls[2].args[5], tris)

    def test_resnap_can_clear_one_of_two_crossings(self):
        fresh = None, set(), {1}, {"step_prec": 4e-5, "corners": {0: [1]}}
        tris, calls = self.run_probe("1", fresh, (None, set(), set(), {}))
        self.assertEqual(tris, {0, 1, 8})
        self.assertEqual(calls[2].kwargs["scope"], {0})

    def test_changed_precision_does_not_commit_probe(self):
        fresh = None, set(), {1}, {"step_prec": 1e-6, "corners": {0: [1]}}
        tris, _ = self.run_probe("1", fresh)
        self.assertEqual(tris, {0, 8})

    def test_batch_disabled(self):
        tris, calls = self.run_probe("0")
        self.assertEqual(len(calls), 1)
        self.assertEqual(tris, {0, 8})

    def test_real_separation_scan_keeps_middle_region(self):
        import trimesh
        from engine.solvers.wave6.v2_seg.schema import RegionSpec, SegmentationResult

        points, triangles, regions = [], [], []
        # Long sides keep U at 4e-5. The tip approaches a non-adjacent
        # straight edge on either side of the unchanged 1.6 * U threshold.
        for rid, gap in enumerate((6.3e-5, 6.5e-5, 6.2e-5)):
            x = 3. * rid
            points.extend([(x, 0., 0.), (x+2., 0., 0.), (x+2., 1., 0.),
                           (x+1., gap, 0.), (x, 1., 0.)])
            triangles.extend(np.array([[0, 1, 3], [1, 2, 3], [0, 3, 4]]) + 5*rid)
            plane = dict(origin=[x, 0., 0.], normal=[0., 0., 1.])
            regions.append(RegionSpec(rid, "plane", plane, 1.+gap, 0., 0., 0., 0., 3))
        mesh = trimesh.Trimesh(points, triangles, process=False)
        seg = SegmentationResult("v2.0", "", "", .02, .01, mesh.vertices, mesh.faces,
                                 np.repeat(np.arange(3), 3), np.empty((0, 2), int), regions, [])
        seg.populate_face_indices()
        reasons = {}
        solid, bad, peeled, _ = builder._build_hybrid_once(seg, mesh, set(), reasons, self.cfg)
        self.assertIsNone(solid)
        self.assertEqual(bad, {0, 2})
        self.assertEqual(peeled, set())
        self.assertEqual(set(reasons), bad)
        for why in reasons.values():
            self.assertTrue(why.startswith("smlib_pinched_face_edges"), why)

    def test_binary_face_reuse_requires_identical_geometry(self):
        from types import SimpleNamespace
        cache = builder._RetryCache()
        unit = SimpleNamespace(orig_region_id=0, face_indices=[0], outer_loop=range(32))
        face = BRepPrimAPI_MakeBox(1., 1., 1.).TopFace()
        changed = BRepPrimAPI_MakeBox(1., 1., 1.000001).TopFace()
        with patch.object(builder, "BRepCheck_Analyzer", wraps=builder.BRepCheck_Analyzer) as check:
            self.assertTrue(cache.check_face(unit, face))
            self.assertTrue(cache.check_face(unit, face))
            self.assertEqual(check.call_count, 1)
            self.assertTrue(cache.check_face(unit, changed))
            self.assertEqual(check.call_count, 2)

    def test_cache_invalidation_and_isolation(self):
        cache = builder._RetryCache()
        point = np.array([0., 0., 0.])
        plane = {"normal": [1., 0., 0.], "origin": [0., 0., 0.]}
        surfaces = [("plane", plane)]
        with patch.object(builder, "solve_junction_point", return_value=(point.copy(), 0., True)) as solve:
            cache.solve(surfaces, point, .01)[0][0] = 9.
            self.assertEqual(cache.solve(surfaces, point, .01)[0][0], 0.)
            solve.assert_called_once()
            plane["origin"][0] = .01
            cache.solve(surfaces, point, .01)
            cache.solve(surfaces, point, .02)
            cache.solve(surfaces, point + .1, .02)
            self.assertEqual(solve.call_count, 4)
