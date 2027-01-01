# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""L1 invariants for additive recovery of open residual strips."""
from __future__ import annotations

from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from engine.solvers.wave6.v2_seg import SegConfig, segment_mesh
from engine.solvers.wave6.v2_seg.features import extract_mesh_features
from engine.solvers.wave6.v2_seg.geometry import evaluate_primitive
from engine.solvers.wave6.v2_seg.passes import (
    ResidualStripPass, SegPassContext, create_default_seg_registry,
)
from engine.solvers.wave6.v2_seg.passes import residual_strip_pass as recovery
from engine.solvers.wave6.v2_seg.passes.base import _verify_partition_coverage
from engine.solvers.wave6.v2_seg.schema import SCHEMA_VERSION, RegionSpec, SegmentationResult
from engine.solvers.wave6.v2_seg.segmenter import _ProxyPatch, _passes_strict


def _wall(profile):
    vertices = [[x, y, z] for x, y in profile for z in (0., 2.)]
    faces = []
    for i in range(0, len(vertices) - 2, 2):
        faces.extend(((i, i + 2, i + 3), (i, i + 3, i + 1)))
    return trimesh.Trimesh(vertices, faces, process=False)


def _arc(n=8):
    t = np.linspace(-0.24, 0.24, n + 1)
    return _wall(4 * np.column_stack((np.cos(t), np.sin(t))))


def _corner():
    return _wall([(0., 0.), (1., 0.), (2., 0.075)])


def _residual(mesh, cfg=None):
    """Isolate recovery independently of earlier whole-cylinder detection."""
    cfg = cfg or SegConfig()
    feat = extract_mesh_features(mesh.vertices, mesh.faces)
    n = len(feat.faces)
    region = RegionSpec(0, "retained_facet", {}, float(feat.face_areas.sum()),
                        0., 0., 0., 0., n, np.arange(n, dtype=np.int32))
    seg = SegmentationResult(
        SCHEMA_VERSION, "<memory>", "", cfg.tolerance_mm, cfg.fit_budget_mm,
        feat.vertices, feat.faces, np.zeros(n, np.int32), np.empty((0, 2), np.int32),
        [region], [], {"region_provenance": {"0": ["prior"]}},
    )
    return SegPassContext(ResidualStripPass.phase, feat, cfg, seg=seg)


def _run(ctx):
    with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES=""):
        registry = create_default_seg_registry()
    records = registry.run_phase(ctx.phase, ctx)
    return next(rec for rec in records if rec.pass_name == ResidualStripPass.name)


class ResidualStripTests(unittest.TestCase):
    def assert_partition(self, ctx):
        ctx.seg.validate()
        patches = [_ProxyPatch(r.face_indices, r.kind, r.params) for r in ctx.seg.regions]
        self.assertTrue(_verify_partition_coverage(replace(ctx, patches=patches)))
        for r in ctx.seg.regions:
            self.assertTrue(np.all(ctx.seg.face_region_ids[r.face_indices] == r.region_id))
            if r.kind == "retained_facet":
                continue
            fit = evaluate_primitive(r.kind, r.params, ctx.feat.triangles[r.face_indices])
            self.assertTrue(_passes_strict(fit, ctx.cfg))
            self.assertLessEqual(fit.max_vertex_error_mm, ctx.cfg.vertex_budget_mm)
            self.assertLessEqual(fit.max_interior_error_mm, ctx.cfg.fit_budget_mm)

    def test_so3_translation_and_units(self):
        for scale, rotation in zip((0.125, 1., 25.), Rotation.random(3, random_state=81)):
            for mesh, expected in ((_arc(), ["cylinder"]), (_corner(), ["plane", "plane"])):
                with self.subTest(scale=scale, expected=expected):
                    mesh.vertices = scale * rotation.apply(mesh.vertices) + [7., -4., 11.]
                    cfg = SegConfig(tolerance_mm=scale * 0.02, fit_budget_mm=scale * 0.01,
                                    vertex_budget_mm=scale * 0.0038, sagitta_budget_mm=scale * 0.015,
                                    min_curved_area_mm2=scale ** 2 * 0.35)
                    ctx = _residual(mesh, cfg)
                    self.assertEqual(_run(ctx).applied, 1)
                    self.assertEqual([r.kind for r in ctx.seg.regions], expected)
                    self.assert_partition(ctx)
                    if expected == ["cylinder"]:
                        self.assertAlmostEqual(ctx.seg.regions[0].params["radius"], scale * 4)
                        axis = ctx.seg.regions[0].params["axis"]
                        self.assertAlmostEqual(abs(rotation.apply([0., 0., 1.]) @ axis), 1.)
                    else:
                        self.assertEqual(len(ctx.seg.protected_edges), 1)
                        self.assertTrue(ctx.seg.adjacencies[0].is_sharp)

    def test_strict_interior_rejects_exact_vertices_with_coarse_chords(self):
        ctx = _residual(_arc(), SegConfig(fit_budget_mm=0.001))
        original = ctx.seg
        self.assertEqual(_run(ctx).applied, 0)
        self.assertIs(ctx.seg, original)

    def test_vertex_budget_and_cone_drift(self):
        mesh = _arc()
        mesh.vertices[4, 0] += 0.002
        ctx = _residual(mesh, SegConfig(vertex_budget_mm=0.0001))
        self.assertEqual(_run(ctx).applied, 0)
        mesh = _arc()
        mesh.vertices[1::2, :2] *= 1.02
        self.assertEqual(_run(_residual(mesh)).applied, 0)

    def test_neural_or_geometric_barrier_is_not_removed(self):
        for attr in ("is_neural_barrier", "is_sharp_barrier"):
            ctx = _residual(_arc())
            getattr(ctx.feat, attr)[0] = True
            self.assertEqual(_run(ctx).applied, 0)

    def test_interior_diagonal_needs_all_corners_on_existing_trims(self):
        vertices = [[x, y, 0.] for y in range(4) for x in range(4)]
        faces = []
        for y in range(3):
            for x in range(3):
                i = 4 * y + x
                faces.extend(((i, i + 1, i + 5), (i, i + 5, i + 4)))
        ctx = _residual(trimesh.Trimesh(vertices, faces, process=False))
        center = np.array([8, 9], np.int32)
        ring = np.setdiff1d(ctx.seg.regions[0].face_indices, center)
        r = ctx.seg.regions[0]
        ctx.seg.regions = [
            replace(r, face_indices=center, face_count=2, area_mm2=1.),
            replace(r, region_id=1, kind="plane", params=dict(origin=[0., 0., 0.], normal=[0., 0., 1.]),
                    face_indices=ring, face_count=len(ring), area_mm2=8.),
        ]
        ctx.seg.face_region_ids[ring] = 1
        original = ctx.seg
        self.assertEqual(_run(ctx).applied, 0)
        ctx.seg.protected_edges = np.array([[5, 6]], np.int32)
        self.assertEqual(_run(ctx).applied, 0)
        self.assertIs(ctx.seg, original)
        ctx.seg.protected_edges = np.array([[5, 6], [9, 10]], np.int32)
        self.assertEqual(_run(ctx).applied, 1)
        self.assert_partition(ctx)
        self.assertIs(ctx.seg.regions[1], original.regions[1])

    def test_closed_and_long_strips_are_untouched(self):
        cylinder = trimesh.creation.cylinder(radius=4., height=1., sections=12)
        wall = cylinder.submesh([np.flatnonzero(np.abs(cylinder.face_normals[:, 2]) < 0.5)], append=True)
        for mesh in (wall, _arc(40)):
            ctx = _residual(mesh)
            self.assertEqual(_run(ctx).applied, 0)
            self.assert_partition(ctx)

    def test_rollback_on_duplicate_and_dropped_faces(self):
        ctx = _residual(_corner())
        original = ctx.seg
        parts = recovery._recover(ctx.feat, original.regions[0].face_indices, ctx.cfg)
        self.assertEqual(len(parts), 2)
        for malformed in (parts[:1], [parts[0], parts[0]]):
            with patch.object(recovery, "_recover", return_value=malformed):
                rec = _run(ctx)
            self.assertEqual(rec.rolled_back, 1)
            self.assertIn("coverage", rec.notes)
            self.assertIs(ctx.seg, original)
            self.assertEqual(original.metadata["region_provenance"], {"0": ["prior"]})
            self.assert_partition(ctx)

    def test_rollback_if_adjacency_construction_fails(self):
        ctx = _residual(_corner())
        original = ctx.seg
        with patch.object(recovery, "compute_adjacencies", side_effect=ValueError("bad trim")):
            rec = _run(ctx)
        self.assertEqual((rec.applied, rec.rolled_back), (0, 1))
        self.assertIs(ctx.seg, original)
        self.assert_partition(ctx)

    def test_default_pipeline_ablation_and_provenance(self):
        with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES="other, " + ResidualStripPass.name):
            before = segment_mesh(_corner())
        with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES=""):
            after = segment_mesh(_corner())
        self.assertEqual(before.kind_counts(), {"retained_facet": 1})
        self.assertEqual(after.kind_counts(), {"plane": 2})
        self.assertNotIn(ResidualStripPass.name, [p["pass_name"] for p in before.metadata["seg_pass_trace"]])
        self.assertEqual(after.metadata["seg_pass_trace"][-1]["applied"], 1)
        for r in after.regions:
            self.assertIn(ResidualStripPass.name, after.metadata["region_provenance"][str(r.region_id)])
        np.testing.assert_array_equal(after.faces, before.faces)
        np.testing.assert_array_equal(after.vertices, before.vertices)
