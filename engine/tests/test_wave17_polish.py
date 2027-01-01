"""Regression tests for post-sew validation and independent STEP reads."""
from dataclasses import replace
from contextlib import nullcontext
from io import BytesIO
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine.geometry_io import occt_available

if occt_available():
    import numpy as np
    import trimesh
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from engine.solvers.wave6.v2_brep.passes import exact_curve_compact_pass as exact
    from engine.solvers.wave6.v2_brep.passes import periodic_surface_unify_pass as periodic


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestWave17Polish(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, WAVE6_UNIFY_FAST_VERIFY="1"))
        self.box = BRepPrimAPI_MakeBox(2., 3., 4.).Shape()

    def test_validity_handoff_requires_same_solid_and_switch(self):
        expected = periodic._audit(self.box)
        proof = (self.box, expected.volume)
        other = self.box.Oriented(self.box.Orientation())
        with patch.object(periodic, "BRepCheck_Analyzer", wraps=periodic.BRepCheck_Analyzer) as check:
            self.assertEqual(periodic._audit(self.box, checked=proof), expected)
            check.assert_not_called()
            self.assertEqual(periodic._audit(other, checked=proof), expected)
            with patch.dict(os.environ, WAVE6_UNIFY_FAST_VERIFY="0"):
                self.assertEqual(periodic._audit(self.box, checked=proof), expected)
            self.assertEqual(check.call_count, 2)

    def test_builder_proof_is_one_shot_and_scoped_to_orientation_and_trace(self):
        for case in ("unchanged", "reversed", "intervening"):
            with self.subTest(case=case):
                shape = self.box.Oriented(self.box.Orientation())
                ctx = SimpleNamespace(final_shape=shape, pass_trace=[], analytic_faces=[],
                                      cfg=SimpleNamespace(tolerance_mm=.02))
                ctx._sewn_valid = (shape, shape.Oriented(shape.Orientation()), 0, 24.)
                if case == "reversed":
                    shape.Reverse()
                if case == "intervening":
                    ctx.pass_trace.append({"pass_name": "custom"})
                with patch.object(exact, "_chains", return_value=[((), (), (), ())]), \
                        patch.object(exact, "_audit", side_effect=ValueError("stop")) as audit, \
                        patch.dict(os.environ, WAVE6_POSTSEW_FAST_CACHE="1"):
                    with self.assertRaisesRegex(ValueError, "stop"):
                        exact._compact(ctx)
                    self.assertEqual(audit.call_args.kwargs["checked"] is not None, case == "unchanged")
                    self.assertFalse(hasattr(ctx, "_sewn_valid"))

    def test_step_reference_can_have_tighter_tolerances(self):
        memory = periodic._audit(self.box)
        reference = replace(memory, tolerances=(1e-7, 1e-5, 1e-5))
        memory.tolerances = (1e-7, 2e-5, 2e-5)
        with self.assertRaisesRegex(ValueError, "tolerance"):
            periodic._check(memory, memory, [], reference)
        with self.assertRaisesRegex(ValueError, "area"):
            periodic._check(memory, replace(reference, area=reference.area * 1.000001), [], reference)

    def test_large_candidate_preserves_export_order_and_replays_missing_read(self):
        from engine.solvers.wave6.v2_brep.builder import _quick_verify_shape_against_mesh

        before = periodic._audit(self.box)
        before.kinds.update(Plane=2000, Cylinder=2)
        after = replace(before, kinds=before.kinds.copy(), closed=before.closed.copy())
        after.kinds["Cylinder"] -= 1
        after.closed["Cylinder"] += 1
        group = SimpleNamespace(kind="Cylinder", rid=7, faces=[None, None])
        candidate = self.box.Oriented(self.box.Orientation())
        ctx = SimpleNamespace(final_shape=self.box, cfg=SimpleNamespace(tolerance_mm=.02),
                              helpers={"verify": _quick_verify_shape_against_mesh},
                              source=None, mesh=trimesh.creation.box(), pass_trace=[],
                              verified_deviation=(0., 0.), verified_step=None, target_step_prec=1e-6)
        with patch.dict(os.environ, WAVE6_UNIFY_MERGE_CIRCLES="0", WAVE6_POSTSEW_FAST_CACHE="1"), \
                patch.object(periodic.os, "cpu_count", return_value=2), \
                patch.object(periodic, "_groups", return_value=[group]), \
                patch.object(periodic, "_probe", return_value="same_domain"), \
                patch.object(periodic, "_unify", return_value=(candidate, "same_domain")), \
                patch.object(periodic, "_write_step", side_effect=[b"ref", b"candidate"]) as write, \
                patch.object(periodic, "_read_step", side_effect=["ref", "disk"]) as read, \
                patch.object(periodic, "_audit", side_effect=[after, before, after]), \
                patch.object(periodic, "_disk_job", return_value=nullcontext(None)) as job, \
                patch.object(periodic, "_deviation", return_value=(0., 0.)) as dev:
            periodic._remember(ctx, before, ctx.verified_deviation, periodic._source_data(ctx))
            record = periodic.PeriodicSurfaceUnifyPass().apply(ctx)
        self.assertEqual(record["applied"], 1, record)
        self.assertIsNot(write.call_args_list[0].args[0], candidate)
        self.assertIs(write.call_args_list[1].args[0], candidate)
        self.assertEqual(job.call_args.args[0], b"candidate")
        self.assertEqual([call.args[0] for call in read.call_args_list], [b"ref", b"candidate"])
        self.assertEqual([call.args[1] for call in dev.call_args_list], [candidate, "disk"])
        self.assertEqual(ctx.verified_step, b"candidate")

    def test_isolated_step_read_matches_local_including_circles(self):
        shape = BRepPrimAPI_MakeCylinder(2., 3.).Shape()
        payload, disk = periodic._roundtrip(shape, 1e-6)
        rings = list(map(periodic._circle_data, periodic._full_circles(shape)))
        self.assertEqual(len(rings), 2)
        mesh = periodic.fitted_surface_mesh(shape, .02)
        points = periodic.surface_samples(mesh)
        dev = periodic._mesh_deviation(disk, .02, periodic._DistanceIndex(mesh), points)
        with periodic._disk_job(payload, .02, mesh, points, rings) as worker:
            self.assertEqual(periodic._disk_result(worker), (periodic._audit(disk), dev))

    def test_reader_settings_mismatch_does_not_publish(self):
        request = BytesIO((json.dumps([.02, ["different"], None]) + "\n").encode())
        with patch.object(periodic, "_read_step") as read, patch("builtins.print") as reply:
            periodic._disk_worker(request)
            read.assert_not_called()
            reply.assert_not_called()

    def test_worker_unavailable_is_distinct_from_rejected_geometry(self):
        mesh = trimesh.creation.box()
        with patch.object(periodic.subprocess, "Popen", side_effect=OSError("unavailable")), \
                periodic._disk_job(b"", .02, mesh, mesh.vertices) as worker:
            self.assertIsNone(periodic._disk_result(worker))
        worker = SimpleNamespace(returncode=0, communicate=lambda **kw: (b'STEP_AUDIT "brepcheck"', None))
        with self.assertRaisesRegex(ValueError, "brepcheck"):
            periodic._disk_result(worker)

    def test_incomplete_worker_audit_forces_local_read(self):
        for tol, dev in (([1e-7] * 2, [0., 0.]), ([1e-7] * 3, [0.]),
                         ([1e-7] * 3, [0., float("nan")])):
            reply = json.dumps([{"Plane": 6}, {}, 24., tol, 1, 52., dev])
            worker = SimpleNamespace(returncode=0, communicate=lambda **kw: (
                b"STEP_AUDIT " + reply.encode(), None))
            self.assertIsNone(periodic._disk_result(worker))

    def test_large_distance_seed_keeps_late_outlier_and_radius_misses(self):
        points = np.random.default_rng(17).random((32771, 3)) - .5
        points[:, 0] = .5
        points[-1] = [4., 0., 0.]
        index = periodic._DistanceIndex(trimesh.creation.box())
        for flag in ("0", "1"):
            with patch.dict(os.environ, WAVE6_UNIFY_FAST_VERIFY=flag):
                self.assertEqual(index.maximum(points, .02), 3.5)
