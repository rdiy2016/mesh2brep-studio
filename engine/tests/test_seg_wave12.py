"""Wave 12 numerical, merge-certificate and quality-report regressions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from engine.quality_report import build_quality_report, render_quality_report_markdown
from engine.solvers.wave6.v2_seg import geometry as geo
from engine.solvers.wave6.v2_seg.segmenter import _excludes_quadric


def jacobian_errors():
    """Compare the undamped local tangent chart with central differences."""
    rng = np.random.default_rng(1204)
    worst = {}
    for axis in (np.array([1., .01, .03]), np.array([.2, -.4, .8])):
        u, v, a = geo._orthonormal_basis(axis)
        c = rng.normal(size=3)
        p = c + rng.normal(size=(83, 3))
        q = p - c
        z = q @ a
        radial = q - z[:, None]*a
        rho = np.linalg.norm(radial, axis=1)
        er = radial / rho[:, None]
        xy = np.column_stack((u, v))
        du = er @ xy
        dq = q @ xy
        for k, kind in enumerate(("sphere", "cylinder", "cone", "torus"), 4):
            r = 1.9
            t = .43
            if k == 4:
                J = np.column_stack((-q / np.linalg.norm(q, axis=1)[:, None], -np.ones(len(p))))
            elif k == 5:
                J = np.column_stack((-z[:, None]*du, -du, -np.ones(len(p))))
            elif k == 6:
                ca, sa = np.cos(t), np.sin(t)
                J = np.column_stack((-ca*z[:, None]*du - sa*dq, -ca*du,
                                     -ca*np.ones(len(p)), -(rho-r)*sa-z*ca))
            else:
                s = np.hypot(rho-r, z)
                f, b = (rho-r)/s, z/s
                J = np.column_stack((-(f*z)[:, None]*du + b[:, None]*dq, -f[:, None]*du,
                                     -b, -f, -np.ones(len(p))))

            def residual(step):
                if k == 4:
                    return np.linalg.norm(q-step[:3], axis=1) - (r+step[3])
                direction = a + xy @ step[:2]
                direction /= np.linalg.norm(direction)
                rel = q - xy @ step[2:4]
                if k == 7:
                    rel -= a*step[4]
                height = rel @ direction
                radius = np.linalg.norm(rel - height[:, None]*direction, axis=1)
                if k == 7:
                    return np.hypot(radius-(r+step[5]), height) - (t+step[6])
                if k == 5:
                    return radius - (r+step[4])
                angle = t+step[5]
                return (radius-(r+step[4]))*np.cos(angle) - height*np.sin(angle)

            if geo._native is not None:
                actual, compiled = geo._native.Model(k, p).run(
                    np.ones(len(p)), c, axis, r, t, 100., 1.5, 1, probe=True)
                np.testing.assert_allclose(actual, residual(np.zeros(k)), atol=1e-12, rtol=0.)
                np.testing.assert_allclose(compiled, J, atol=1e-12, rtol=0.)
                J = compiled
            h = 1.e-6
            numerical = np.column_stack([(residual(d)-residual(-d))/(2*h) for d in h*np.eye(k)])
            worst[kind] = max(worst.get(kind, 0.), float(np.max(np.abs(J-numerical))))
            if k == 7:
                for slope in (1., 1.08):
                    direction = np.array([0., 0., 0., 0., 0., slope, 1.])
                    numeric = (residual(h*direction)-residual(-h*direction))/(2*h)
                    key = f"torus_slope_{slope}"
                    worst[key] = max(worst.get(key, 0.), float(np.max(np.abs(J@direction-numeric))))
    return worst


class FitTests(unittest.TestCase):
    def test_local_jacobians(self):
        for name, error in jacobian_errors().items():
            self.assertLess(error, 1.e-7, name)

    def test_quadric_certificate_preserves_in_budget_support(self):
        rng = np.random.default_rng(12)
        theta, z = rng.uniform(-3., 3., (2, 120, 3))
        axis = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        for k in ("cone", "plane", "cylinder", "sphere"):
            radius = 2. + .2*z if k == "cone" else 2.
            tri = np.stack((radius*np.cos(theta), radius*np.sin(theta), z), axis=2)
            if k == "plane":
                tri[..., 2] = 0.
            if k == "sphere":
                tri /= np.linalg.norm(tri, axis=2, keepdims=True)
            tri += rng.uniform(-.0019, .0019, size=tri.shape)
            for scale in (.05, 1., 24.):
                self.assertFalse(_excludes_quadric(scale*(tri@axis + 3.), .0038*scale))

    def test_quadric_certificate_rejects_inconsistent_cloud_only(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(64, 3, 3))
        self.assertTrue(_excludes_quadric(x, .0038))
        self.assertFalse(_excludes_quadric(x[:3], .0038))
        self.assertFalse(_excludes_quadric(x*0, .0038))
        self.assertFalse(_excludes_quadric(x, 0.))

    def test_exact_reference_and_shared_inputs(self):
        rng = np.random.default_rng(41)
        for n in (6, 18, 103, 504):
            tri = rng.normal(size=(n, 3, 3))
            c, fn, a = geo._triangle_geometry(tri)
            weights = rng.random(n)
            original = tri.copy()
            support = geo._Support(tri, fn, c, a, weights)
            for k in ("plane", "sphere", "cylinder", "cone", "torus"):
                fun = getattr(geo, "fit_"+k)
                args = (tri, fn, c, a, weights)
                with patch.object(geo, "_native", None):
                    expected = fun(*args)
                result = fun(*args, **({} if k == "plane" else {"_support": support}))
                self.assertEqual(result, expected, (n, k))
            np.testing.assert_array_equal(original, tri)

    def test_boundary_filter_keeps_true_hits(self):
        rng = np.random.default_rng(43)
        tri = rng.normal(size=(1, 3, 3))
        axis = [0., 0., 1.]
        for kind, params in (
            ("sphere", dict(center=axis, radius=2.)),
            ("plane", dict(origin=axis, normal=axis)),
            ("cylinder", dict(origin=axis, axis=axis, radius=1.)),
            ("cone", dict(apex=axis, axis=axis, half_angle=.4)),
            ("torus", dict(center=axis, axis=axis, major_radius=2., minor_radius=.2)),
        ):
            params["outward"] = True
            maximum = np.abs(geo.signed_distance_points(kind, params, tri)).max()
            self.assertFalse(geo._outside_vertex_limit(kind, params, tri, maximum))
            if geo._native is not None:
                self.assertTrue(geo._outside_vertex_limit(kind, params, tri, 1.e-4))


class ReportTests(unittest.TestCase):
    def report(self, **metrics):
        return build_quality_report({}, None, {"metrics": dict(occt_valid=True, free_edges=0, **metrics)}, None)

    def test_legacy_schema_and_rendering(self):
        rep = self.report(forbidden_splines=0)
        self.assertEqual(rep["schema"], "mesh2brep.quality_report.v1")
        self.assertEqual(rep["summary"]["bspline_faces"], 0)
        self.assertEqual(rep["grade"], "A+")
        rep.pop("operator_summary")
        rep["summary"].pop("allowed_bspline_faces")
        self.assertIn("严格纯解析", render_quality_report_markdown(rep))

    def test_allowed_count_and_legacy_counter(self):
        rep = self.report(forbidden_splines=16, allow_bspline_freeform=True, retained_triangles=1)
        summary = rep["summary"]
        self.assertEqual(summary["raw_forbidden_splines"], 16)
        self.assertEqual(summary["bspline_faces"], 16)
        self.assertEqual(summary["allowed_bspline_faces"], 16)
        self.assertEqual(summary["unexpected_spline_faces"], 0)
        self.assertNotIn("零样条", rep["verdict_label"])

    def test_explicit_denial_wins_and_skipped_pass_cannot_authorize(self):
        for extra in ({"allow_bspline_freeform": False}, {}):
            trace = [dict(pass_name="pass_freeform_bspline_fit", guard_matched=bool(extra), applied=16)]
            rep = self.report(forbidden_splines=16, pass_trace=trace, **extra)
            self.assertEqual(rep["summary"]["unexpected_spline_faces"], 16)
            self.assertEqual(rep["verdict_level"], "amber")
            self.assertNotIn("已启用", render_quality_report_markdown(rep))

    def test_builder_trace_and_region_provenance(self):
        tag = "pass_freeform_bspline_fit"
        with tempfile.TemporaryDirectory() as td:
            def artifact(filename, **fields):
                path = Path(td, filename)
                path.write_text(json.dumps(fields), encoding="utf8")
                return path

            trace = [dict(pass_name=tag, applied=2, notes="curves=5, rejected=3, fitted 2"),
                     dict(pass_name="CornerPrevertV2Pass", applied=4),
                     dict(pass_name="CornerPrevertV2Pass", applied=2, rolled_back=1),
                     dict(pass_name="pass_exact_curve_compact", applied=2),
                     dict(pass_name="retained_island_cleanup", guard_matched=False, rolled_back=1)]
            br = artifact("build.json", pass_trace=trace, brep_build=dict(
                unified_region_ids=[4], retained_compaction=dict(bspline_consumed_tris=18)))
            mesh = artifact("faces.json", brep_faces=[
                dict(surface_type=k, source_region_id=i, stage2_passes=[tag], is_fallback=(i == 2),
                     occt_type="BezierSurface" if i == 3 else "") for i, k in enumerate(
                    ["bspline", "bspline", "bspline", "bspline", "plane"])])
            seg = artifact("regions.json", seg_regions=[dict(stage1_passes=["seg_anchored_quad"])],
                           seg_pass_trace=[dict(pass_name="seg_residual_strip", applied=2)])
            rep = build_quality_report({}, dict(mesh_json_path=seg), dict(
                mesh_json_path=mesh, artifact_path=br, metrics=dict(occt_valid=True)), None)
        audit = rep["summary"]
        self.assertEqual(audit["allowed_bspline_faces"], 2)
        self.assertEqual(audit["unexpected_spline_faces"], 2)
        self.assertEqual(audit["bspline_smoothed_curves"], 5)
        self.assertEqual(audit["bspline_consumed_triangles"], 18)
        units = rep["operator_summary"]
        self.assertEqual(units["stage1"]["seg_anchored_quad"]["tagged_regions"], 1)
        self.assertEqual(units["stage1"]["seg_residual_strip"]["applied"], 2)
        records = units["stage2"]
        self.assertEqual(records[tag]["tagged_step_faces"], 2)
        self.assertEqual(records["CornerPrevertV2Pass"]["applied"], 6)
        self.assertEqual(records["pass_periodic_surface_unify"]["tagged_step_faces"], 1)
        self.assertEqual(records["retained_island_cleanup"]["rolled_back"], 1)
        self.assertIsNone(records["pass_exact_curve_compact"]["tagged_step_faces"])
        self.assertIn("CornerPrevertV2Pass", render_quality_report_markdown(rep))
        self.assertNotIn(td, json.dumps(rep, ensure_ascii=False))

    def test_report_does_not_copy_local_file_details(self):
        with tempfile.TemporaryDirectory() as work:
            rep = build_quality_report(dict(part_id="sample", display_name=work), None,
                dict(metrics=dict(fallback_warnings=[work], pass_trace=[
                    dict(pass_name="custom", notes=work)])), None)
        self.assertEqual(rep["part_name"], "sample")
        self.assertNotIn(work, render_quality_report_markdown(rep))
        self.assertNotIn(work, rep["stage2_passes"][0]["notes"])

    def test_legacy_metrics_only_and_excess_count(self):
        trace = [dict(pass_name="pass_freeform_bspline_fit", applied=16)]
        rep = self.report(surface_counts={"bspline": 17}, pass_trace=trace)
        self.assertEqual(rep["summary"]["allowed_bspline_faces"], 16)
        self.assertEqual(rep["summary"]["unexpected_spline_faces"], 1)
        self.assertEqual(rep["summary"]["spline_policy_source"], "guarded_freeform_fit")

