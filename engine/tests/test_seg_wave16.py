"""Wave 16 regression checks for equivalent Stage 1 accelerators."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from engine.solvers.wave6.v2_seg import geometry as g, segmenter as s


def cap(major, minor, extension, rotate=False):
    u, v = np.meshgrid(np.linspace(-.45, .45, 26), np.linspace(-.7, .7, 24))
    rho = major + minor * np.cos(v)
    p = np.stack((rho*np.cos(u), rho*np.sin(u), minor*np.sin(v)), axis=-1).reshape(-1, 3)
    tri = np.stack([p, np.roll(p, 1, axis=0), np.roll(p, 26, axis=0)], axis=1)
    tri = np.concatenate([tri, np.full((1, 3, 3), [-extension, 0., 0.]), tri[:1]])
    if rotate:
        rng = np.random.default_rng(1601)
        tri = tri @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + [14., -25., 20.]
    return (SimpleNamespace(triangles=tri), SimpleNamespace(faces=np.arange(len(p))),
            SimpleNamespace(faces=np.array([len(p)])), SimpleNamespace(faces=np.array([len(p)+1])))


class RingBounds(unittest.TestCase):
    def test_distant_legal_point_and_rigid_motion(self):
        for major, minor in ((3., 1.), (6., 1.), (1.08, 1.), (.45, .4)):
            for turn in (False, True):
                feat, big, other, _ = cap(major, minor, major+minor+.003799, turn)
                self.assertFalse(s._excludes_torus(feat, big, other, .0038, {}))

    def test_inconsistent_cap_cache_requires_new_witness(self):
        feat, big, far, near = cap(0., 1., 12.)
        cache = {}
        result = s._excludes_torus(feat, big, far, .0038, cache)
        self.assertEqual(result, hasattr(s._native, "cap_test"))
        self.assertFalse(s._excludes_torus(feat, big, near, .0038, cache))
        self.assertEqual(s._excludes_torus(feat, big, far, .0038, cache), result)

    def test_unresolved_falls_through(self):
        feat, big, other, _ = cap(0., 1., 12.)
        for tol in (0., -.1, .1):
            self.assertFalse(s._excludes_torus(feat, big, other, tol, {}))
        with patch.object(s, "_native", None):
            self.assertFalse(s._excludes_torus(feat, big, other, .0038, {}))
        feat.triangles *= 0.
        self.assertFalse(s._excludes_torus(feat, big, other, .0038, {}))


class EquivalentKernels(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1616)

    def test_plane_batch_scalar_no_irls(self):
        for width in (2, 5, 6, 13):
            t = self.rng.normal(size=(11, width, 3, 3))
            c, n, a = g._triangle_geometry(t.reshape(-1, 3, 3))
            n, c, a = n.reshape(11, width, 3), c.reshape(11, width, 3), a.reshape(11, width)
            refs = [g.fit_plane(*args, irls=False) for args in zip(t, n, c, a)]
            gots = g._fit_plane_batch(t, n, c, a, irls=False)
            self.assertEqual(len(gots), len(refs))
            for fit, ref in zip(gots, refs):
                self.assertEqual((fit.kind, fit.face_count), (ref.kind, ref.face_count))
                for k in ("origin", "normal"):
                    np.testing.assert_allclose(fit.params[k], ref.params[k], atol=1e-12, rtol=1e-12)
                for attr in ("area_mm2", "max_vertex_error_mm", "max_interior_error_mm",
                             "rms_error_mm", "max_normal_error_deg", "mean_normal_error_deg",
                             "p95_normal_error_deg"):
                    self.assertAlmostEqual(getattr(fit, attr), getattr(ref, attr), places=11)

    def test_plane_batch_tukey_and_slivers(self):
        for width in (6, 17, 32):
            tri = self.rng.normal(size=(12, width, 3, 3))
            tri[1, :, 2] = tri[1, :, 0] + 1.e-8
            tri[2, 0, 2] = tri[2, 0, 1] + 1.e-7
            c, n, a = g._triangle_geometry(tri.reshape(-1, 3, 3))
            args = tri, n.reshape(12, width, 3), c.reshape(12, width, 3), a.reshape(12, width)
            with patch.object(g, "_native", None):
                ref = g._fit_plane_batch(*args)
            self.assertEqual(g._fit_plane_batch(*args), ref)

    def test_evaluation_poles_apex_and_inward_sign(self):
        tri = self.rng.normal(size=(55, 3, 3))
        tri[:2, :, :2] = 0.
        tri[0] = 0.
        c, n, areas = g._triangle_geometry(tri)
        o, axis = [0., 0., 0.], [0., 0., 1.]
        cases = dict(plane=dict(origin=o, normal=axis), sphere=dict(center=o, radius=.7),
                     cylinder=dict(origin=o, axis=axis, radius=.7),
                     cone=dict(apex=o, axis=axis, half_angle=.4),
                     torus=dict(center=o, axis=axis, major_radius=1., minor_radius=.6))
        for kind, params in cases.items():
            for outward in (True, False):
                params["outward"] = outward
                args = kind, params, tri, n, c
                with patch.object(g, "_native", None):
                    ev = g.evaluate_primitive(*args, areas)
                    errors = g.per_face_errors(*args)
                self.assertEqual(g.evaluate_primitive(*args, areas), ev, kind)
                for actual, ref in zip(g.per_face_errors(*args), errors):
                    np.testing.assert_array_equal(actual, ref)

    def test_ordered_moments_and_rank_deficient_design(self):
        for size in (7, 50, 601):
            a, b = self.rng.normal(size=(2, size, 3))
            w = self.rng.random(size)
            np.testing.assert_array_equal(g._moment(w, a, b), np.einsum("i,ij,ik->jk", w, a, b))
            a[:, 1] = a[:, 2]
            np.testing.assert_array_equal(g._solve_design(a, w), np.linalg.lstsq(a, w, rcond=None)[0])

    def test_shared_support_and_accepted_lm_steps(self):
        for size in (12, 49, 511):
            t = self.rng.normal(size=(size, 3, 3))
            c, n, a = g._triangle_geometry(t)
            weights = self.rng.random(size)
            args = t, n, c, a, weights
            shared = g._Support(*args)
            for kind in ("sphere", "cylinder", "cone", "torus"):
                fn = getattr(g, "fit_" + kind)
                with patch.object(g, "_native", None):
                    ref = fn(*args)
                self.assertEqual(fn(*args, _support=shared), ref, (kind, size))


class Topology(unittest.TestCase):
    def setUp(self):
        m = trimesh.creation.icosphere(subdivisions=2)
        self.feat = s.extract_mesh_features(m.vertices, m.faces)

    def test_csr_order_and_barriers(self):
        f = self.feat
        ids = np.random.default_rng(81).permutation(len(f.faces))[:237].astype(np.int32)
        barrier = np.arange(len(f.dual_edges)) % 4 != 0
        for allowed in (barrier, None):
            with patch.object(s, "_native", None):
                ref = s._connected_subcomponents(f, ids, allowed)
            got = s._connected_subcomponents(f, ids, allowed)
            self.assertEqual([c.tolist() for c in ref], [c.tolist() for c in got])
        u, v, edges, loc = s._subgraph_edges(f, ids)
        expected = [(i, int(loc[f.adj_neighbors[j]]), int(f.adj_edge_ids[j]))
                    for i, face in enumerate(ids)
                    for j in range(f.adj_indptr[face], f.adj_indptr[face+1])
                    if loc[f.adj_neighbors[j]] > i and not f.is_sharp_barrier[f.adj_edge_ids[j]]]
        self.assertEqual(list(zip(u, v, edges)), expected)

    def test_reused_topology_preserves_ordered_chains(self):
        f = self.feat
        labels = np.arange(len(f.faces), dtype=np.int32) // 9
        args = f.vertices, f.faces, labels, f.shared_edge_verts[::4], f.face_normals
        self.assertEqual(s.compute_adjacencies(*args),
                         s.compute_adjacencies(*args, _topology=(f.dual_edges, f.shared_edge_verts)))


if __name__ == "__main__":
    unittest.main()
