# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU & Stage 1 integration tests for the distilled heuristic normal denoiser."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from engine.solvers.wave6.v2_seg.heuristic_normals import (
    apply_heuristic_normals,
    denoise_mesh_normals,
)


def raw(v, f):
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def angles(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1),
                                 np.einsum("ij,ij->i", a, b)))


def cube():
    v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return v, f


def torus(m=72, n=48):
    u, v = np.meshgrid(np.arange(m) * (2 * np.pi / m), np.arange(n) * (2 * np.pi / n),
                       indexing="ij")
    r = 3 + np.cos(v)
    vertices = np.stack((r * np.cos(u), r * np.sin(u), np.sin(v)), axis=-1)
    a = np.arange(m * n).reshape(m, n)
    b, d = np.roll(a, -1, axis=0), np.roll(a, -1, axis=1)
    c = np.roll(b, -1, axis=1)
    return vertices.reshape(-1, 3), np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)


def sphere(m=64, n=32):
    # Latitude rings with one shared vertex at each pole.
    u, v = np.meshgrid(np.arange(m) * (2 * np.pi / m), np.arange(1, n) * (np.pi / n))
    rings = np.stack((np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)), axis=-1)
    vertices = np.vstack((rings.reshape(-1, 3), [0, 0, 1], [0, 0, -1]))
    north, south = len(vertices) - 2, len(vertices) - 1
    faces = []
    for i in range(m):
        j = (i + 1) % m
        faces.extend([(north, i, j), (south, north - m + j, north - m + i)])
        for k in range(n - 2):
            a, d = k * m + i, k * m + j
            faces.extend([(a, a + m, d + m), (a, d + m, d)])
    return vertices, np.array(faces)


def neighbors(faces):
    edge_faces = {}
    for k, (a, b, c) in enumerate(faces):
        for i, j in ((a, b), (b, c), (c, a)):
            edge_faces.setdefault(tuple(sorted((i, j))), []).append(k)
    return np.asarray([pair for pair in edge_faces.values() if len(pair) == 2]).T


class TestHeuristicNormals(unittest.TestCase):
    def checked(self, v, f):
        before = raw(v, f)
        n = denoise_mesh_normals(v, f)
        self.assertEqual(n.shape, (len(f), 3))
        self.assertEqual(n.dtype, np.float64)
        self.assertTrue(np.all(np.isfinite(n)))
        self.assertLess(np.max(np.abs(np.linalg.norm(n, axis=1) - 1)), 1e-7)
        self.assertGreater(np.min(np.sum(n * before, axis=1)), 0)
        self.assertLessEqual(angles(n, before).max(), 15 + 1e-10)
        return n

    def test_cube_preserves_all_planes_and_creases(self):
        v, f = cube()
        n = self.checked(v, f)
        np.testing.assert_array_equal(n, raw(v, f))
        i, j = neighbors(f)
        self.assertEqual(np.count_nonzero(angles(n[i], n[j]) >= 22), 12)

    def test_sphere_outward(self):
        v, f = sphere()
        n = self.checked(v, f)
        self.assertLess(angles(n, v[f].mean(axis=1)).max(), 5.)
        self.assertGreater(np.count_nonzero(angles(n, raw(v, f)) > 1e-5), len(f) // 2)

    def test_torus_tube_direction(self):
        v, f = torus()
        n = self.checked(v, f)
        centers = v[f].mean(axis=1)
        ring = centers.copy()
        ring[:, 2] = 0
        ring *= 3 / np.linalg.norm(ring, axis=1, keepdims=True)
        self.assertLess(angles(n, centers - ring).max(), 6.)
        self.assertGreater(np.count_nonzero(angles(n, raw(v, f)) > 1e-5), len(f) // 2)

    def test_rigid_equivariance(self):
        rotations = Rotation.random(3, random_state=732).as_matrix()
        for shape in (sphere, torus, cube):
            v, f = shape()
            n = self.checked(v, f)
            for q in rotations:
                with self.subTest(shape=shape.__name__, rotation=q[0, 0]):
                    moved = self.checked(v @ q.T + [3.7, -2.1, .42], f)
                    self.assertLess(angles(moved, n @ q.T).max(), 1e-5)

    def test_uniform_scale(self):
        for shape in (sphere, torus, cube):
            v, f = shape()
            n = self.checked(v, f)
            for scale in (.1, 10.):
                with self.subTest(shape=shape.__name__, scale=scale):
                    self.assertLess(angles(n, self.checked(v * scale, f)).max(), 1e-5)

    def test_threshold_both_sides_and_active_smoothing(self):
        v, f = torus()
        v += np.random.default_rng(2026).normal(0, .013, v.shape)
        i, j = neighbors(f)
        before = raw(v, f)
        dihedral = angles(before[i], before[j])
        self.assertTrue(np.any((dihedral < 22) & (dihedral > 21.8)))
        self.assertTrue(np.any((dihedral >= 22) & (dihedral < 22.2)))
        n = self.checked(v, f)
        self.assertTrue(np.any(angles(n, before) > .01))
        np.testing.assert_array_equal(angles(n[i], n[j]) >= 22, dihedral >= 22)

    def test_output_buffer_and_immutable_inputs(self):
        v, f = torus()
        v.flags.writeable = f.flags.writeable = False
        expected = self.checked(v, f)
        buf = np.empty_like(expected)
        self.assertIs(apply_heuristic_normals(v, f, out=buf), buf)
        np.testing.assert_array_equal(expected, buf)
        np.testing.assert_array_equal(expected, apply_heuristic_normals(v, f))
        for bad in (buf[:1], buf.astype(np.float32), v):
            with self.assertRaises(ValueError):
                apply_heuristic_normals(v, f, out=bad)

    def test_empty_open_and_invalid_meshes(self):
        v, f = cube()
        self.assertEqual(denoise_mesh_normals(v, f[:0]).shape, (0, 3))
        np.testing.assert_array_equal(denoise_mesh_normals(v, f[:1]), raw(v, f[:1]))
        for bad in ([[0, 0, 1]], [[0, 1, -1]], [[0, 1, len(v)]], [[0, 1]]):
            with self.assertRaises(ValueError):
                denoise_mesh_normals(v, bad)
        v[0, 0] = np.nan
        with self.assertRaises(ValueError):
            denoise_mesh_normals(v, f)

    def test_stage1_segment_mesh_integration_torus_and_provenance(self):
        import trimesh
        from engine.solvers.wave6.v2_seg import SegConfig, segment_mesh

        v, f = torus(m=72, n=48)
        # Scale up to realistic CAD mm dimensions (R=6mm, r=2mm; watertight 6,912 tris)
        tm = trimesh.Trimesh(v * 2.0, f, process=False)
        seg = segment_mesh(tm, config=SegConfig(tolerance_mm=0.02, fit_budget_mm=0.01))
        self.assertEqual(len(seg.regions), 1)
        self.assertEqual(seg.regions[0].kind, "torus")
        trace = seg.metadata.get("seg_pass_trace") or []
        self.assertTrue(any(p.get("pass_name") == "seg_heuristic_normal_denoise" for p in trace))
        prov = (seg.metadata.get("region_provenance") or {}).get("0") or []
        self.assertIn("seg_heuristic_normal_denoise", prov)


if __name__ == "__main__":
    unittest.main(verbosity=2)
