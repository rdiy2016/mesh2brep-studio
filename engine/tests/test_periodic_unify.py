"""Regression coverage for closed charts, mixed trims and post-sew transactions."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from engine.geometry_io import inspect_step_with_occt, occt_available

if occt_available():
    import trimesh
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeTorus,
    )
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_WIRE
    from OCP.TopoDS import TopoDS
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from engine.solvers.wave6.occt_utils import shape_to_mesh
    from engine.solvers.wave6.verify_fast import directed, surface_samples
    from engine.solvers.wave6.v2_brep import BuilderConfig, build_brep
    from engine.solvers.wave6.v2_brep.builder import _quick_verify_shape_against_mesh
    from engine.solvers.wave6.v2_brep.passes import V2PassContext, V2PassRegistry, create_default_v2_registry
    from engine.solvers.wave6.v2_brep.passes import periodic_surface_unify_pass as periodic
    from engine.solvers.wave6.v2_seg import segment_mesh
    from engine.solvers.wave6_adapter import wave6_pass_specs


def _fixture(kind):
    if kind == "lug":
        shaft = BRepPrimAPI_MakeCylinder(6., 10.).Shape()
        box = BRepPrimAPI_MakeBox(gp_Pnt(4, -1, 3), gp_Pnt(8, 1, 7)).Shape()
        body = BRepAlgoAPI_Fuse(shaft, box).Shape()
        BRepMesh_IncrementalMesh(body, .002, False, .07, True)
        mesh = shape_to_mesh(body, .002)
        mesh.merge_vertices()
    elif kind == "torus":
        mesh = trimesh.creation.torus(major_radius=4, minor_radius=1, major_sections=96, minor_sections=40)
    elif kind == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=2)
    else:
        profiles = {
            "cylinder": [[0, 0], [5, 0], [5, 10], [0, 10]],
            "cone": [[0, 0], [6, 0], [3, 8], [0, 8]],
            "barrel": [[0, 0], [10.2, 0], [10.2, 10], [10.15, 12.75], [10.15, 22], [0, 22]],
            "tube": [[3, 0], [6, 0], [6, 10], [3, 10], [3, 0]],
        }
        mesh = trimesh.creation.revolve(profiles[kind], sections=160)
    mesh.apply_scale(1.23)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(1.17, [.24, .51, -.32]))
    mesh.apply_translation([9, -5, 14])
    return mesh


def _read(path):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or reader.TransferRoots() != 1:
        raise ValueError("STEP read failed")
    return reader.OneShape()


def _split_context(kind, rotation=0.):
    # Capture real pre-unification topology, including units and protected mesh chords.
    registry = create_default_v2_registry()
    capture = []

    class Capture(periodic.PeriodicSurfaceUnifyPass):
        def apply(self, ctx):
            capture.append(ctx)
            return {}

    registry.replace(Capture())
    mesh = _fixture(kind)
    if rotation:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(rotation, [-.8, .61, .37]))
    build_brep(segment_mesh(mesh), config=BuilderConfig(
        use_cell_partition=False, pass_registry=registry, verify_bidirectional=False,
    ))
    return capture[-1]


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestPeriodicUnify(unittest.TestCase):
    def test_distance_index_matches_both_directions(self):
        # Include long narrow triangles, mixed scales and multiple query batches.
        a = trimesh.creation.icosphere(subdivisions=3)
        b = a.copy()
        for mesh in (a, b):
            mesh.apply_scale([0.01, 2., 30.])
        b.apply_translation([.001, -.003, .004])
        for source, target in ((a, b), (b, a)):
            expected = directed(source, target)["max_mm"]
            actual = periodic._DistanceIndex(target).maximum(surface_samples(source))
            self.assertAlmostEqual(actual, expected, places=12)

    def test_open_chart_skips_solid_checks(self):
        first = BRepPrimAPI_MakeCylinder(3., 5., math.pi / 2).Shape()
        frame = gp_Ax2(gp_Pnt(), gp_Dir(0, 0, 1), gp_Dir(0, 1, 0))
        second = BRepPrimAPI_MakeCylinder(frame, 3., 5., math.pi / 2).Shape()
        original = BRepAlgoAPI_Fuse(first, second).Shape()
        unit = SimpleNamespace(orig_region_id=0, kind="cylinder", outer_loop=[0, 1, 2], hole_loops=[])
        faces = map(TopoDS.Face_s, periodic._map(original, TopAbs_FACE))
        ctx = V2PassContext("post_sew", None, None, BuilderConfig(), final_shape=original,
                            analytic_faces=[(unit, f) for f in faces if periodic._kind(f) == "Cylinder"])
        self.assertEqual(len(list(periodic._groups(ctx))), 1)
        with patch.object(periodic, "_audit") as audit, \
                patch.object(periodic, "_roundtrip") as export, \
                patch.object(periodic, "_deviation") as dev:
            rec = periodic.PeriodicSurfaceUnifyPass().apply(ctx)
        self.assertEqual((rec["applied"], rec["rolled_back"]), (0, 1), rec)
        for expensive in (audit, export, dev):
            expensive.assert_not_called()
        self.assertIs(ctx.final_shape, original)
        self.assertIsNone(ctx.verified_step)

    def test_circle_switch_and_verified_pick_ids(self):
        for flag, circles, edges in (("0", 0, 4), ("1", 2, 2)):
            with self.subTest(flag=flag), patch.dict(os.environ, WAVE6_UNIFY_MERGE_CIRCLES=flag), \
                    tempfile.TemporaryDirectory() as tmp:
                ctx = _split_context("cylinder")
                rec = periodic.PeriodicSurfaceUnifyPass().apply(ctx)
                self.assertEqual(rec["applied"], 1, rec)
                self.assertIsNotNone(ctx.verified_deviation)
                source = trimesh.Trimesh(ctx.source.vertices, ctx.source.faces, process=False)
                ok, (forward, reverse, _) = _quick_verify_shape_against_mesh(
                    ctx.final_shape, source, ctx.cfg.tolerance_mm)
                self.assertTrue(ok)
                self.assertAlmostEqual(ctx.verified_deviation[0], forward, places=12)
                self.assertAlmostEqual(ctx.verified_deviation[1], reverse, places=12)
                step, mesh = Path(tmp) / "rim.step", Path(tmp) / "mesh.json"
                step.write_bytes(ctx.verified_step)
                m = inspect_step_with_occt(step, mesh)["metrics"]
                self.assertEqual((m["faces"], m["seam_edges"], m["free_edges"]), (3, 1, 0))
                self.assertEqual((m["full_circle_edges"], m["non_seam_edges"]), (circles, edges), rec)
                data = json.loads(mesh.read_text(encoding="utf8"))
                self.assertEqual([e["edge_id"] for e in data["brep_edges"]], list(range(edges)))
                for e in data["brep_edges"]:
                    self.assertEqual(len(set(e["adjacent_faces"])), 2)
                    self.assertEqual(e["curve_type"], "Circle")
                    self.assertEqual(e["is_full_circle"], bool(circles))
                    if circles:
                        self.assertEqual(e["pts"][:3], e["pts"][-3:])

    def test_three_arc_cone_rotation_invariance(self):
        # Test the geometric operation independently of tessellation drift.
        # The transaction must still reject any excessive sampling change.
        for angle in (0., 2.13):
            ctx = _split_context("cone", angle)
            groups = list(periodic._groups(ctx))
            self.assertEqual(len(groups), 1)
            self.assertEqual(len(groups[0].cuts), 3)
            base = periodic._rebuild(ctx.final_shape, groups)
            solid, joins = periodic._merge_circles(base, groups)
            # Sewing can insert a fourth arc if the natural seam lands
            # between two original cuts. Both rims must end up unbroken.
            self.assertEqual(joins, periodic._map(base, TopAbs_EDGE).Extent() - 3)
            self.assertEqual(periodic._map(solid, TopAbs_EDGE).Extent(), 3)
            self.assertEqual(periodic._audit(solid).closed, {"Cone": 1})
            reread = periodic._roundtrip(solid, ctx.target_step_prec)[1]
            self.assertEqual(periodic._audit(reread).closed, {"Cone": 1})
            periodic._check_circle_export(solid, reread)
            curves = [BRepAdaptor_Curve(TopoDS.Edge_s(e)) for e in periodic._map(solid, TopAbs_EDGE)]
            spans = [c.LastParameter() - c.FirstParameter() for c in curves
                     if c.GetType() == periodic.GeomAbs_Circle]
            self.assertEqual(len(spans), 2)
            for span in spans:
                self.assertAlmostEqual(span, math.tau, places=10)

    def test_drift_rolls_back_only_edge_merge(self):
        for failing_call in (1, 2):
            ctx = _split_context("cylinder")
            values = [(0., 0.)] * 5
            values[failing_call] = (0., .051 * ctx.cfg.tolerance_mm)
            with patch.dict(os.environ, WAVE6_UNIFY_MERGE_CIRCLES="1"), \
                    patch.object(periodic, "_deviation", side_effect=values):
                rec = periodic.PeriodicSurfaceUnifyPass().apply(ctx)
            self.assertEqual(rec["applied"], 1)
            self.assertIn("circle_rollback=deviation_growth", rec["notes"])
            self.assertEqual(periodic._map(ctx.final_shape, TopAbs_EDGE).Extent(), 5)
            self.assertEqual(ctx.verified_deviation, (0., 0.))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "fallback.step"
                path.write_bytes(ctx.verified_step)
                self.assertEqual(periodic._map(_read(path), TopAbs_EDGE).Extent(), 5)

    def test_rims_adjacent_to_hole_wires_survive(self):
        ctx = _split_context("tube")
        groups = list(periodic._groups(ctx))
        base, _ = periodic._unify(ctx.final_shape, groups)

        def holes(shape):
            return sorted(periodic._map(wire, TopAbs_EDGE).Extent()
                          for face in map(TopoDS.Face_s, periodic._map(shape, TopAbs_FACE))
                          if periodic._kind(face) == "Plane"
                          for wire in periodic._map(face, TopAbs_WIRE)
                          if not wire.IsSame(BRepTools.OuterWire_s(face)))
        self.assertEqual(holes(base), [2, 2])
        merged, n = periodic._merge_circles(base, groups)
        self.assertEqual(n, 0)
        self.assertEqual(holes(merged), holes(base))

    def test_explicit_vertex_locks_survive(self):
        ctx = _split_context("cylinder")
        groups = list(periodic._groups(ctx))
        base, _ = periodic._unify(ctx.final_shape, groups)
        self.assertEqual(periodic._merge_circles(base, groups)[1], 2)
        ctx.locked_exact_v.update(v for pair in ctx.prot_set for v in pair)
        locked = list(periodic._groups(ctx))
        self.assertEqual(periodic._merge_circles(base, locked)[1], 0)

    def _hybrid(self, kind, closed):
        mesh = _fixture(kind)
        self.assertTrue(mesh.is_watertight)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.step"
            solid, report = build_brep(segment_mesh(mesh), path, BuilderConfig(use_cell_partition=False))
            trace = next(p for p in report.pass_trace if p["pass_name"] == "pass_periodic_surface_unify")
            self.assertTrue(trace["guard_matched"])
            self.assertEqual(trace["applied"], sum(closed.values()), trace)
            self.assertEqual(trace["rolled_back"], 0, trace)
            self.assertFalse(report.analytic_regions_demoted)
            self.assertFalse(report.peeled_fallback_triangles)
            self.assertLessEqual(max(report.stl_to_step_max_mm, report.step_to_stl_max_mm), .015)
            loaded = _read(path)
            for shape in (solid, loaded):
                audit = periodic._audit(shape)
                self.assertTrue(BRepCheck_Analyzer(shape).IsValid())
                self.assertEqual(audit.closed, closed)
                self.assertEqual(audit.kinds["BSplineSurface"], 0)
                for surface, count in closed.items():
                    self.assertEqual(audit.kinds[surface], count)
            ok, (a, b, _) = _quick_verify_shape_against_mesh(loaded, mesh, .02)
            self.assertTrue(ok)
            self.assertLessEqual(max(a, b), .015)
            metrics = inspect_step_with_occt(path, Path(tmp) / "mesh.json")["metrics"]
            self.assertEqual(metrics["free_edges"], 0)

    def test_rotated_cylinder(self):
        self._hybrid("cylinder", {"Cylinder": 1})

    def test_rotated_cone(self):
        self._hybrid("cone", {"Cone": 1})

    def test_micro_taper_barrel(self):
        self._hybrid("barrel", {"Cylinder": 2, "Cone": 1})

    def test_lateral_lug_keeps_inner_wire(self):
        self._hybrid("lug", {"Cylinder": 1})

    def test_inward_and_outward_tube(self):
        self._hybrid("tube", {"Cylinder": 2})

    def test_torus(self):
        self._hybrid("torus", {"Torus": 1})

    def test_sphere(self):
        self._hybrid("sphere", {"Sphere": 1})

    def test_four_interrupted_coaxial_faces_stay_separate(self):
        body = BRepPrimAPI_MakeCylinder(6., 10.).Shape()
        for a, b in [
            ((4, -1, 0), (8, 1, 10)), ((-8, -1, 0), (-4, 1, 10)),
            ((-1, 4, 0), (1, 8, 10)), ((-1, -8, 0), (1, -4, 10)),
        ]:
            lug = BRepPrimAPI_MakeBox(gp_Pnt(*a), gp_Pnt(*b)).Shape()
            body = BRepAlgoAPI_Fuse(body, lug).Shape()
        # Even deliberately assigning the same provenance cannot bridge a physical gap.
        unit = SimpleNamespace(orig_region_id=0, kind="cylinder", outer_loop=[0, 1, 2], hole_loops=[])
        faces = [TopoDS.Face_s(f) for f in periodic._map(body, TopAbs_FACE)]
        ctx = V2PassContext("post_sew", None, None, BuilderConfig(), final_shape=body,
                            analytic_faces=[(unit, f) for f in faces if periodic._kind(f) == "Cylinder"])
        self.assertEqual(len(ctx.analytic_faces), 4)
        record = create_default_v2_registry().run_phase("post_sew", ctx)[0]
        self.assertEqual(record["applied"], 0)
        self.assertIs(ctx.final_shape, body)
        self.assertEqual(periodic._audit(periodic._roundtrip(body, 1e-5)[1]).kinds["Cylinder"], 4)

    def test_support_orientation_radius_axis_and_angle(self):
        def face(solid, kind):
            return next(f for f in map(TopoDS.Face_s, periodic._map(solid, TopAbs_FACE))
                        if periodic._kind(f) == kind)

        a = face(BRepPrimAPI_MakeCylinder(4., 2.).Shape(), "Cylinder")
        self.assertFalse(periodic._same_support(a, TopoDS.Face_s(a.Reversed())))
        for maker in (BRepPrimAPI_MakeCylinder(4.001, 2.),
                      BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(), gp_Dir(0, 1, 0)), 4., 2.)):
            self.assertFalse(periodic._same_support(a, face(maker.Shape(), "Cylinder")))
        c = face(BRepPrimAPI_MakeCone(4., 2., 3.).Shape(), "Cone")
        d = face(BRepPrimAPI_MakeCone(4., 2.1, 3.).Shape(), "Cone")
        self.assertFalse(periodic._same_support(c, d))

    def test_protected_chords_and_toggles(self):
        ctx = _split_context("cylinder")
        self.assertEqual(len(list(periodic._groups(ctx))), 1)
        op = periodic.PeriodicSurfaceUnifyPass()
        self.assertIn(op.name, [s["name"] for s in wave6_pass_specs()])
        with patch.dict(os.environ, WAVE6_DISABLED_PASSES=op.name):
            self.assertFalse(create_default_v2_registry().ordered_passes("post_sew"))
        ctx.cfg.run_safe_unify_on_hybrid = False
        self.assertFalse(op.guard(ctx))
        ctx.cfg.run_safe_unify_on_hybrid = True
        for u, _ in ctx.analytic_faces:
            loop = u.outer_loop
            ctx.prot_set.update(zip(loop, loop[1:] + loop[:1]))
        self.assertFalse(list(periodic._groups(ctx)))

    def test_gate_failures_leave_original_intact(self):
        ctx = _split_context("cylinder")
        original = ctx.final_shape
        before = periodic._audit(original)
        real_audit = periodic._audit
        ctx.helpers["verify"] = lambda *_: (True, (0., 0., []))
        registry = create_default_v2_registry()
        for reason in ("volume", "brepcheck", "forbidden_splines", "step_roundtrip", "tolerance", "unify"):
            with self.subTest(reason=reason):
                def fail(shape):
                    audit = real_audit(shape)
                    if audit.closed:
                        if reason == "volume":
                            audit.volume *= 1.01
                        elif reason == "forbidden_splines":
                            audit.kinds["BSplineSurface"] += 1
                        elif reason == "tolerance":
                            audit.tolerances = (1., 1., 1.)
                        elif reason == "brepcheck":
                            raise ValueError(reason)
                    return audit

                if reason == "step_roundtrip":
                    injection = patch.object(periodic, "_roundtrip", side_effect=[
                        (b"", original), ValueError(reason),
                    ])
                elif reason == "unify":
                    injection = patch.object(periodic, "_unify", side_effect=RuntimeError(reason))
                else:
                    injection = patch.object(periodic, "_audit", side_effect=fail)
                with injection:
                    rec = registry.run_phase("post_sew", ctx)[0]
                self.assertEqual((rec["applied"], rec["rolled_back"]), (0, 1), rec)
                self.assertIn(reason, rec["notes"])
                self.assertIs(ctx.final_shape, original)
                self.assertIsNone(ctx.verified_step)
                self.assertEqual(real_audit(original), before)

        class Broken(periodic.PeriodicSurfaceUnifyPass):
            def apply(self, ctx):
                ctx.final_shape = None
                ctx.verified_step = b"invalid"
                raise RuntimeError("whole step")

        V2PassRegistry([Broken()]).run_phase("post_sew", ctx)
        self.assertIs(ctx.final_shape, original)
        self.assertIsNone(ctx.verified_step)

    def test_failed_group_does_not_discard_other_closures(self):
        ctx = _split_context("barrel")
        real = periodic._unify

        def reject_cone(original, groups):
            if any(g.kind == "Cone" for g in groups):
                raise ValueError("isolated failure")
            return real(original, groups)

        with patch.object(periodic, "_unify", side_effect=reject_cone):
            rec = create_default_v2_registry().run_phase("post_sew", ctx)[0]
        self.assertEqual((rec["applied"], rec["rolled_back"]), (2, 1), rec)
        self.assertEqual(periodic._audit(ctx.final_shape).closed, {"Cylinder": 2})
        self.assertIsNotNone(ctx.verified_step)

    def test_seams_poles_full_circles_and_pick_ids(self):
        for maker, seams, circles in (
            (BRepPrimAPI_MakeCylinder(2., 4.), 1, 2),
            (BRepPrimAPI_MakeCone(3., 1., 4.), 1, 2),
            (BRepPrimAPI_MakeTorus(4., 1.), 2, 0),
            (BRepPrimAPI_MakeSphere(2.), 1, 0),
        ):
            with self.subTest(kind=type(maker).__name__), tempfile.TemporaryDirectory() as tmp:
                step, mesh = Path(tmp) / "closed.step", Path(tmp) / "mesh.json"
                step.write_bytes(periodic._roundtrip(maker.Shape(), 1e-5)[0])
                m = inspect_step_with_occt(step, mesh)["metrics"]
                payload = json.loads(mesh.read_text(encoding="utf8"))
                self.assertTrue(m["watertight_valid"])
                self.assertEqual(m["free_edges"], 0)
                self.assertEqual(m["seam_edges"], seams)
                self.assertEqual(m["full_circle_edges"], circles)
                self.assertEqual(m["topological_edges"], m["degenerate_edges"] + seams + circles)
                self.assertEqual(len(payload["brep_edges"]), circles)
                self.assertEqual(len(payload["brep_vertices"]), m["vertex_count_brep"])
                self.assertEqual(set(payload["face_ids"]), set(range(m["faces"])))
                for key, field in (("brep_faces", "face_id"), ("brep_edges", "edge_id"),
                                   ("brep_vertices", "vertex_id")):
                    items = payload[key]
                    self.assertEqual([e[field] for e in items], list(range(len(items))))
                for edge in payload["brep_edges"]:
                    self.assertTrue(edge["is_full_circle"])
                    self.assertEqual(edge["curve_type"], "Circle")
                    self.assertEqual(edge["pts"][:3], edge["pts"][-3:])
                    self.assertEqual(len(edge["adjacent_faces"]), 2)
                    self.assertFalse(edge["is_free"])
