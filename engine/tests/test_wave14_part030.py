"""Synthetic retry, tolerance and cache regressions for dense hybrid solids."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from engine.geometry_io import occt_available


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestTitanRetry(unittest.TestCase):
    def setUp(self):
        from engine.solvers.wave6.v2_brep import builder

        self.b = builder
        self.cfg = builder.BuilderConfig()
        self.cache = builder._RetryCache()
        self.seg = SimpleNamespace(
            vertices=np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]),
            faces=np.array([[0, 1, 2], [0, 2, 3]]), face_region_ids=np.array([0, 0]),
            regions=[SimpleNamespace(kind="plane", region_id=0, face_indices=np.arange(2),
                                     params={"origin": [0., 0., 0.], "normal": [0., 0., 1.]})],
        )

    def test_chart_ownership_refit_and_peel(self):
        from OCP.gp import gp_Pnt

        def build(removed=None):
            return self.b._build_patch_units(
                self.seg, SimpleNamespace(area_faces=np.array([.5, .5])), set(), {}, removed,
                charts=self.cache.charts,
            )

        first = build()[0][0]
        first.outer_loop.clear()
        first.params["origin"][2] = 10.
        first.face_indices[0] = 99
        first.bundle.primitive.SetLocation(gp_Pnt(5., 5., 5.))
        with patch.object(self.b, "build_occt_surface", side_effect=AssertionError):
            second = build()[0][0]
        self.assertEqual(len(second.outer_loop), 4)
        self.assertEqual(second.params["origin"][2], 0.)
        self.assertEqual(second.bundle.primitive.Location().Z(), 0.)
        self.assertIsNot(second.bundle.surface, first.bundle.surface)
        self.assertEqual(sorted(second.face_indices), [0, 1])
        self.seg.regions[0].params["origin"][2] = .002
        self.assertAlmostEqual(build()[0][0].bundle.primitive.Location().Z(), .002)
        units, retained = build({1})
        self.assertEqual(len(units[0].outer_loop), 3)
        self.assertEqual(retained.tolist(), [1])

    def test_distance_bound_handles_turns_and_nonuniform_sampling(self):
        rng = np.random.default_rng(230)
        for scale in (.01, 1., 50.):
            for n in (8, 129, 241):
                path = scale * np.cumsum(rng.normal(size=(n, 3)), axis=0)
                path[3] = path[2]
                query = path[::-1] + scale * .02
                actual = self.b._points_to_polyline_max_dist(query, path)
                self.assertGreaterEqual(self.b._chain_bound(query, path) + 1.e-12, actual)

    def test_upper_bound_does_not_poison_tighter_gate(self):
        from OCP.Geom import Geom_Circle
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

        curve = Geom_Circle(gp_Ax2(gp_Pnt(), gp_Dir(0., 0., 1.)), 2.)
        pts = np.array([curve.Value(t).Coord() for t in np.linspace(0., 1., 40)])
        distances = self.cache.distances
        measure = self.b._polyline_curve_hausdorff
        self.assertLess(measure(curve, 0., 1., pts, distances=distances, certify_below=.01), .01)
        self.assertFalse(distances)
        exact = measure(curve, 0., 1., pts)
        self.assertEqual(measure(curve, 0., 1., pts, distances=distances, certify_below=1.e-6), exact)
        self.assertEqual(len(distances), 1)
        pts[7, 2] += .1
        self.assertGreater(measure(curve, 0., 1., pts, distances=distances), .09)
        self.assertEqual(len(distances), 2)

    def test_clean_probe_replays_full_and_discards_speculative_demotions(self):
        self.seg.regions *= 512
        self.cache.frontier.add(0)
        demotions, reasons = set(), {}
        shape = object()

        def scan(*args, **kwargs):
            if kwargs.get("focus"):
                args[2].add(9)
                args[3][9] = "unconfirmed"
                return None, set(), set(), {}
            return shape, set(), set(), {}

        for flag, calls in (("0", 1), ("1", 2)):
            with patch.dict(os.environ, WAVE6_TITAN_RETRY_V2=flag), \
                    patch.object(self.b, "_build_hybrid_pass", side_effect=scan) as run:
                result = self.b._build_hybrid_once(
                    self.seg, None, demotions, reasons, self.cfg, set(), cache=self.cache,
                )
            self.assertEqual(run.call_count, calls)
            self.assertIs(result[0], shape)
            self.assertFalse(demotions or reasons)

    def test_strip_probe_excludes_foreign_and_failed_supports(self):
        self.seg.regions *= 512
        self.seg.face_region_ids[1] = 1

        def check(prec, reason, bad):
            def scan(*args, **kw):
                args[3].update({0: reason, 1: "partial_peel_chord(1 tris)"})
                return None, bad, {0, 1}, {"step_prec": prec}
            with patch.object(self.b, "_build_hybrid_pass", side_effect=scan):
                return self.b._batch_strip_peels(
                    self.seg, None, self.cfg, None, set(), set(), {0}, self.cache, True,
                )

        chord = "partial_peel_chord(1 tris)"
        self.assertEqual(check(1.e-6, chord, set()), {0})
        self.assertFalse(check(4.e-5, chord, set()))
        self.assertFalse(check(1.e-6, "partial_peel_uv(1 tris)", set()))
        self.assertFalse(check(1.e-6, chord, {0}))

    def test_probe_reuses_global_snap_but_never_its_partial_wires(self):
        self.seg.adjacencies = []
        self.seg.fit_budget_mm = .01
        self.seg.tolerance_mm = .02
        shape = object()
        seen = []

        def materialize(state, *args, local, focus):
            seen.append((local, focus))
            if local:
                state.vertex_xyz.clear()
                state.demotion_reasons[5] = "unconfirmed"
                raise RuntimeError("incomplete neighbourhood")
            self.assertEqual(len(state.vertex_xyz), 4)
            self.assertFalse(state.demotion_reasons)
            return shape, set(), set(), {}

        with patch.dict(os.environ, WAVE6_TITAN_RETRY_V2="1"), \
                patch.object(self.b, "_materialize_hybrid", side_effect=materialize), \
                patch.object(self.b, "_build_patch_units", wraps=self.b._build_patch_units) as build:
            result = self.b._build_hybrid_pass(
                self.seg, SimpleNamespace(area_faces=np.array([.5, .5])), set(), {}, self.cfg,
                set(), focus={0}, cache=self.cache,
            )
        self.assertEqual(seen, [(True, {0}), (False, None)])
        self.assertIs(result[0], shape)
        self.assertEqual(build.call_count, 1)

    def test_floor_corner_can_advance_only_to_confirmed_neighbor(self):
        self.seg.faces = np.array([[0, 1, 2], [0, 2, 3], [0, 4, 5]])
        self.seg.face_region_ids = np.arange(3)
        self.cache.failed.update((0, 1))
        fresh = {"step_prec": 1.e-6, "corners": {1: [1], 2: [2]}}
        reasons = {}
        def scan(*args, **kwargs):
            if 1 in args[5]:
                return None, set(), set(), {}
            args[3].update({1: "partial_peel_corner(1 tris)", 2: "partial_peel_corner(1 tris)"})
            return None, set(), {1, 2}, fresh

        with patch.dict(os.environ, WAVE6_TITAN_RETRY_V2="1"), \
                patch.object(self.b, "_build_hybrid_pass", side_effect=scan):
            extra = self.b._batch_corner_peels(
                self.seg, None, self.cfg, None, set(), {0}, {0: [0]}, 1.e-6,
                self.cache, strip_policy=True, reasons=reasons,
            )
        self.assertEqual(extra, {1})
        self.assertEqual(reasons, {1: "partial_peel_corner(1 tris)"})

    def test_nonconsecutive_component_ids_match_full_polish(self):
        from engine.solvers.wave6.v2_brep import regularizer as reg

        self.seg.regions = [SimpleNamespace(region_id=i, kind="plane", area_mm2=i + 1.)
                            for i in range(5)]
        params = {i: {"origin": [0., 0., float(i)], "normal": [0., .0001 * i, 1.]}
                  for i in range(5)}
        rels = [reg.GeometricRelation(0, "PARALLEL", (1, 4), 60, .01, {"sign": 1.})]
        pts = self.seg.vertices
        samples = {i: (pts + [0., 0., i], np.ones(len(pts))) for i in (1, 4)}
        results = []
        for flag in ("0", "1"):
            data = params if flag == "0" else {i: params[i] for i in samples}
            with patch.dict(os.environ, WAVE6_TITAN_RETRY_V2=flag):
                out, err = reg._solve_coupled_nlls(self.seg, data, rels, samples, reg.RegularizerConfig())
            results.append(({i: out[i] for i in samples}, err))
        self.assertEqual(results[0], results[1])
        self.assertEqual(params[4]["normal"], [0., .0004, 1.])
