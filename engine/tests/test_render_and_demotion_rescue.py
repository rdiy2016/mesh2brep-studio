"""Synthetic dense raster and analytic trim regressions."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh

from engine.geometry_io import _rasterize_tile_zbuffer, render_4view_png


class TestDenseRaster(unittest.TestCase):
    def test_dense_sphere_all_views(self):
        mesh = trimesh.creation.icosphere(subdivisions=6)
        self.assertGreater(len(mesh.faces), 30000)
        verts = mesh.triangles.reshape(-1, 3)
        normals = mesh.face_normals.astype(np.float32)
        labels = np.full(len(mesh.faces), 3, dtype=np.int32)
        size = 360
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sphere.png"
            start = time.perf_counter()
            render_4view_png(verts, normals, labels, path, tile_size=size)
            self.assertLess(time.perf_counter() - start, 2.5)
            with Image.open(path) as image:
                pixels = np.asarray(image)
        y, x = np.indices((size, size)) + 0.5 - size / 2
        radius = (size - 34) / np.sqrt(12)
        interior = x*x + y*y < (radius - 1)**2
        for i in range(4):
            left = 10 + (i % 2) * (size + 10)
            top = 42 + (i // 2) * (size + 10)
            tile = pixels[top:top + size, left:left + size]
            self.assertFalse(np.any(np.all(tile[interior] == [21, 28, 42], axis=1)), i)

    def test_depth_ties_and_occluded_edges_across_batches(self):
        # Two equal front faces straddle a batch boundary. A back edge
        # crosses them, and a degenerate face is closer to the camera.
        x = np.array([[0, 400, 0]] * 4, dtype=np.float32)
        y = np.array([[0, 0, 400]] * 4, dtype=np.float32)
        y[-1] = 0
        z = np.repeat(np.array([[0], [2], [2], [3]], np.float32), 3, axis=1)
        colors = np.eye(4, 3, dtype=np.uint8) * 255
        edges = np.array([[[20, 20, 0], [200, 20, 0]], [[20, 30, 2], [200, 30, 2]]])
        tile = np.asarray(_rasterize_tile_zbuffer(x, y, z, colors, 400, edges))
        np.testing.assert_array_equal(tile[20, 50], colors[1])
        np.testing.assert_array_equal(tile[30, 50], [15, 23, 42])
        np.testing.assert_array_equal(tile[350, 350], [21, 28, 42])


class TestAnchoredRescue(unittest.TestCase):
    @staticmethod
    def fixture(scale, rotation, slope=.0006):
        from types import SimpleNamespace
        from engine.solvers.wave6.v2_brep.passes import V2PassContext
        from engine.solvers.wave6.v2_brep.passes.corner_prevert_v2_pass import CornerPrevertV2Pass

        # A slightly tilted plane has two exact roots on its far side.
        # At the near corner three fixed cylinders already determine xyz.
        pts = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        verts = scale * pts @ rotation.T
        normal = rotation @ [0., slope, 1.]
        plane = dict(normal=(normal / np.linalg.norm(normal)).tolist(), origin=verts[2].tolist())
        units = [SimpleNamespace(kind="plane", orig_region_id=0, params=plane, bundle=None,
                                 outer_loop=[0, 1, 2, 3], hole_loops=[], area_mm2=scale**2)]
        for origin, axis in [([-1., 0., 0.], 1), ([0., -1., 0.], 0), ([0., 0., -1.], 0),
                             ([0., 2., 0.], 0), ([2., 0., 0.], 1)]:
            params = dict(axis=rotation[:, axis].tolist(), radius=scale, outward=True,
                          origin=(scale * rotation @ origin).tolist())
            units.append(SimpleNamespace(kind="cylinder", orig_region_id=len(units), params=params,
                                         bundle=None, outer_loop=[], hole_loops=[]))
        seg = SimpleNamespace(vertices=verts, faces=np.array([[0, 1, 2], [0, 2, 3]]),
                              tolerance_mm=.02*scale, fit_budget_mm=.01*scale,
                              regions=[SimpleNamespace(face_indices=[0, 1])])
        inc = {0: (0, 1, 2, 3), 1: (0, 3), 2: (0, 4, 5), 3: (0, 1, 4)}
        ctx = V2PassContext("pre_build_resolve", seg, seg, None, feature_tags=["has_plane"],
                            units=units, region_bverts={0: set(inc)}, v_rids_map=inc,
                            vert_units={v: set(ids) for v, ids in inc.items()},
                            vert_conflicts={0: [(0, slope*scale)]},
                            rim_seeds={v: verts[v].copy() for v in (2, 3)})
        return CornerPrevertV2Pass(), ctx

    def test_fixed_roots_survive_rotated_rescue(self):
        from engine.solvers.wave6.v2_brep.geometry import signed_distance

        with patch.dict(os.environ, WAVE6_DEMOTION_RESCUE_V3="1"):
            for scale, rotation in [(1., np.eye(3)), (.25, Rotation.from_rotvec([.3, 1., -.7]).as_matrix()),
                                    (4., Rotation.from_rotvec([-1., .4, .2]).as_matrix())]:
                op, ctx = self.fixture(scale, rotation)
                self.assertTrue(op.guard(ctx))
                self.assertEqual(op.apply(ctx)["applied"], 1)
                self.assertTrue(ctx.changed)
                for v in (2, 3):
                    np.testing.assert_array_equal(ctx.rim_seeds[v], ctx.seg.vertices[v])
                roots = {**ctx.rim_seeds, **ctx.cap_roots[(0, 3)]}
                for v, ids in ctx.v_rids_map.items():
                    for i in ids:
                        unit = ctx.units[i]
                        self.assertLess(abs(signed_distance(unit.kind, unit.params, roots[v])), 1.e-10)
                np.testing.assert_allclose(rotation.T @ ctx.units[0].params["normal"], [0, 0, 1], atol=1.e-9)

    def test_disabled_and_unsafe_trials_are_inert(self):
        for flag, slope in [("0", .0006), ("1", .06)]:
            op, ctx = self.fixture(1., np.eye(3), slope)
            original = ctx.units[0].params
            with patch.dict(os.environ, WAVE6_DEMOTION_RESCUE_V3=flag):
                self.assertEqual(op.apply(ctx)["applied"], 0)
            self.assertIs(ctx.units[0].params, original)
            self.assertIsNone(ctx.units[0].bundle)
            self.assertFalse(ctx.changed)
            self.assertEqual(set(ctx.rim_seeds), {2, 3})
            self.assertFalse(ctx.cap_roots)

    def test_tangential_slide_requires_analytic_neighbors(self):
        from types import SimpleNamespace

        rot = Rotation.from_rotvec([.2, -.3, .65]).as_matrix()
        for retained in (False, True):
            op, ctx = self.fixture(1., rot)
            # Two grazing cylinders intersect the lower trim at x + .018.
            # The normal displacements are small, but a retained triangle
            # sharing either point must keep its original travel budget.
            for v in (0, 1):
                center = rot @ [v + .018 - .1, 0., -np.sqrt(.99)]
                params = dict(axis=rot[:, 1].tolist(), origin=center.tolist(), radius=1., outward=True)
                i = len(ctx.units)
                ctx.units.append(SimpleNamespace(kind="cylinder", orig_region_id=i, params=params,
                                                 bundle=None, outer_loop=[], hole_loops=[]))
                ctx.v_rids_map[v] = (0, 2, 3, i)
                ctx.vert_units[v] = set(ctx.v_rids_map[v])
                ctx.vert_conflicts[v] = [(i, .0016)]
            if retained:
                ctx.retained_verts.add(0)
            with patch.dict(os.environ, WAVE6_DEMOTION_RESCUE_V3="1"):
                self.assertEqual(op.apply(ctx)["applied"], int(not retained))
            if retained:
                self.assertEqual(set(ctx.rim_seeds), {2, 3})
                self.assertFalse(ctx.changed)
            else:
                for v in (0, 1):
                    np.testing.assert_allclose(rot.T @ ctx.rim_seeds[v], [v + .018, 0, 0], atol=1.e-9)

    def test_registry_rollback_after_commit(self):
        from engine.solvers.wave6.v2_brep.passes import V2PassRegistry
        from engine.solvers.wave6.v2_brep.passes import corner_prevert_v2_pass as module

        op, ctx = self.fixture(1., np.eye(3))
        original = ctx.units[0].params
        commit = module._commit

        def fail_after_commit(*args, **kwargs):
            if commit(*args, **kwargs):
                raise RuntimeError("injected after commit")
            return False

        with patch.dict(os.environ, WAVE6_DEMOTION_RESCUE_V3="1"), \
                patch.object(module, "_commit", side_effect=fail_after_commit):
            record, = V2PassRegistry([op]).run_phase(ctx.phase, ctx)
        self.assertIn("injected after commit", record["notes"])
        self.assertEqual(record["rolled_back"], 1)
        self.assertIs(ctx.units[0].params, original)
        self.assertIsNone(ctx.units[0].bundle)
        self.assertEqual(set(ctx.rim_seeds), {2, 3})
        self.assertFalse(ctx.cap_roots)
        self.assertFalse(ctx.changed)
