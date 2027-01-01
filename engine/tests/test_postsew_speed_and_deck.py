"""L1 tests for shared verification and fixed-perimeter planar covers."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine.geometry_io import occt_available

if occt_available():
    import numpy as np
    from scipy.spatial.transform import Rotation
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon,
                                    BRepBuilderAPI_MakeVertex)
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.gp import gp_Pnt
    from engine.solvers.wave6.verify_fast import _point_to_tri_exact
    from engine.solvers.wave6.v2_brep import BuilderConfig
    from engine.solvers.wave6.v2_brep.passes import V2PassContext
    from engine.solvers.wave6.v2_brep.passes import periodic_surface_unify_pass as periodic
    from engine.solvers.wave6.v2_brep.passes import planar_compaction_pass as planar
    from engine.solvers.wave6.v2_brep.passes import planar_compaction_v2_pass as cover


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestPostSewCache(unittest.TestCase):
    def setUp(self):
        flags = patch.dict(os.environ, WAVE6_POSTSEW_FAST_CACHE="1")
        flags.start()
        self.addCleanup(flags.stop)

    def test_handoff_is_one_shot_and_identity_scoped(self):
        def make():
            return BRepPrimAPI_MakeBox(1., 2., 3.).Shape()

        shape = make()
        ctx = V2PassContext("post_sew", None, None, BuilderConfig(), final_shape=shape,
                            mesh=trimesh.creation.box(), helpers={"verify": object()},
                            verified_deviation=(.001, .002))
        data = periodic._source_data(ctx)
        audit = periodic._audit(shape)

        def publish():
            periodic._remember(ctx, audit, ctx.verified_deviation, data)

        publish()
        cached = periodic._take_input(ctx)
        self.assertIs(cached.audit, audit)
        self.assertIs(cached.data, data)
        self.assertIsNone(periodic._take_input(ctx))
        publish()
        ctx.pass_trace.append({"pass_name": "other_operation"})
        self.assertIsNone(periodic._take_input(ctx))
        for other in (make(), shape.Oriented(shape.Orientation()), None):
            publish()
            ctx.final_shape = other
            self.assertIsNone(periodic._take_input(ctx))
            ctx.final_shape = shape
            self.assertIsNone(periodic._take_input(ctx))
        publish()
        shape.Reverse()
        self.assertIsNone(periodic._take_input(ctx))
        publish()
        ctx.mesh = ctx.mesh.copy()
        self.assertIsNone(periodic._take_input(ctx))
        publish()
        ctx.helpers["verify"] = object()
        self.assertIsNone(periodic._take_input(ctx))
        with patch.dict(os.environ, WAVE6_POSTSEW_FAST_CACHE="0"):
            publish()
            self.assertIsNone(periodic._take_input(ctx))

    def test_periodic_rechecks_a_replaced_solid(self):
        ctx = V2PassContext("post_sew", None, None, BuilderConfig(),
                            final_shape=BRepPrimAPI_MakeBox(1., 2., 3.).Shape(),
                            mesh=trimesh.creation.box(), helpers={"verify": object()},
                            verified_deviation=(0., 0.))
        group = SimpleNamespace(kind="Cylinder", rid=1)
        op = periodic.PeriodicSurfaceUnifyPass()
        with patch.object(periodic, "_groups", return_value=[group]), \
                patch.object(periodic, "_probe", return_value="same_domain"), \
                patch.object(periodic, "_unify", side_effect=ValueError("stop after preflight")), \
                patch.object(periodic, "_audit", wraps=periodic._audit) as audit:
            for replace in (False, True):
                periodic._remember(ctx, periodic._audit(ctx.final_shape),
                                   ctx.verified_deviation, periodic._source_data(ctx))
                if replace:
                    ctx.final_shape = BRepPrimAPI_MakeBox(1., 2., 4.).Shape()
                audit.reset_mock()
                self.assertEqual(op.apply(ctx)["applied"], 0)
                if replace:
                    audit.assert_called_once_with(ctx.final_shape)
                else:
                    audit.assert_not_called()

    def test_bounded_distance_matches_exhaustive_search(self):
        rng = np.random.default_rng(137)
        triangles = rng.normal(size=(17, 3, 3))
        triangles[0] = [[-300., 0., 0.], [500., 0., 0.], [20., .005, 0.]]
        points = rng.normal(size=(4129, 3))
        points[-1] = [432., .001, .015]
        points[0] = [0., 0., 14.]  # Outside all query balls
        for tris in (triangles[:1], triangles):
            index = periodic._DistanceIndex(trimesh.Trimesh(
                tris.reshape(-1, 3), np.arange(3 * len(tris)).reshape(-1, 3), process=False))
            distances = np.stack([_point_to_tri_exact(points, np.broadcast_to(t, (len(points), 3, 3)))
                                  for t in tris]).min(axis=0)
            for selection in (slice(None), slice(1, None), slice(-1, None)):
                expected = distances[selection].max()
                for radius in (None, .0001, .02, 100.):
                    self.assertEqual(index.maximum(points[selection], radius), expected)


def _deck(scale=1., turn=0.):
    # A pentagon with a raised step along one side. The wall and top share
    # the exact perimeter vertices with the footprint.
    points = np.array([[0, 0, 0], [3, 0, 0], [4, 2, 0], [2, 4, 0], [0, 2, 0],
                       [0, 0, .2], [3, 0, .2], [1, -1, .2]], float)
    xyz = Rotation.from_rotvec(np.array([.3, .5, -.8]) * turn).apply(points * scale)
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [1, 0, 5], [1, 5, 6], [6, 5, 7]])
    ctx = V2PassContext("post_build_compact", None, None, BuilderConfig(), verts=xyz,
                        ret_work_faces=faces, single_tris=list(range(6)), prot_set={(0, 1)})

    def make_face(loop):
        polygon = BRepBuilderAPI_MakePolygon()
        for i in loop:
            if i not in ctx.v_cache:
                ctx.v_cache[i] = BRepBuilderAPI_MakeVertex(gp_Pnt(*xyz[i])).Vertex()
            polygon.Add(ctx.v_cache[i])
        polygon.Close()
        return BRepBuilderAPI_MakeFace(polygon.Wire(), True).Face()

    ctx.helpers.update(make_exact_planar_ret_face=make_face, measure_area=periodic._area)
    return ctx


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestDeck(unittest.TestCase):
    def test_disjoint_ear_centers_lie_on_both_planes(self):
        ring = np.array([[0, 0, 0], [2, -1, 0], [4, 0, 0],
                         [4, 2, .0002], [2, 3, 0], [0, 2, -.0002]], float)
        with patch.dict(os.environ, WAVE6_PLANAR_DECK_COMPACT="1"):
            for size, angle in ((.25, .55), (3., -1.3)):
                rotation = Rotation.from_rotvec(np.array([.1, -.6, .7]) * angle)
                p = rotation.apply(ring * size)
                axis = rotation.apply([[0., 0., 1.]])
                centers = list(cover._centers(p[None], [0, 3], axis))
                self.assertTrue(centers)
                for ids, points in centers:
                    self.assertEqual(ids.tolist(), [0])
                    for a, b, c in (p[:3], p[3:]):
                        n = np.cross(b - a, c - a)
                        n /= np.linalg.norm(n)
                        self.assertLess(abs((points[0] - a) @ n), 5e-11)

    def test_rotated_scaled_disk_keeps_step_and_crease(self):
        with patch.dict(os.environ, WAVE6_PLANAR_DECK_COMPACT="1"):
            for scale, turn in ((1., 0.), (.2, 1.3), (14., -2.2)):
                ctx = _deck(scale, turn)
                original = ctx.verts.copy()
                planar.PlanarCompactionPass().apply(ctx)
                face, = ctx.retained_faces
                vertices = periodic._map(face, TopAbs_VERTEX)
                self.assertEqual(vertices.Extent(), 5)
                for i in range(5):
                    self.assertTrue(vertices.Contains(ctx.v_cache[i]))
                    np.testing.assert_array_equal(BRep_Tool.Pnt_s(ctx.v_cache[i]).Coord(), original[i])
                self.assertIn(5, ctx.single_tris)
                self.assertIn((0, 1), ctx.prot_set)
                np.testing.assert_array_equal(ctx.verts, original)
                self.assertAlmostEqual(periodic._area(face) / scale**2, 11.)

    def test_invalid_face_rolls_back_caches(self):
        ctx = _deck()
        original = ctx.single_tris.copy()
        make = ctx.helpers["make_exact_planar_ret_face"]

        def invalid(ring):
            make(ring)
            ctx.chord_cache[(0, 1)] = object()
            return None

        ctx.helpers["make_exact_planar_ret_face"] = invalid
        mesh = planar._Disks(ctx)
        self.assertEqual(mesh.exact_decks(), 0)
        self.assertGreater(mesh.rejects, 0)
        self.assertFalse(mesh.used or ctx.retained_faces or ctx.chord_cache or ctx.v_cache)
        self.assertEqual(ctx.single_tris, original)

    def test_protected_diagonal_and_ablation(self):
        ctx = _deck()
        ctx.prot_set.add((0, 2))
        self.assertEqual(planar._Disks(ctx).exact_decks(), 0)
        ctx = _deck()
        ctx.verts[2, 2] += .0001
        self.assertEqual(planar._Disks(ctx).exact_decks(), 0)
        with patch.dict(os.environ, WAVE6_PLANAR_DECK_COMPACT="0"):
            ctx = _deck()
            planar.PlanarCompactionPass().apply(ctx)
            self.assertFalse(ctx.retained_faces)
            self.assertTrue(ctx.fitted)
