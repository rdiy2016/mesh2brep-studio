# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""L1 checks for exact proposal reuse and doubly anchored quadrilaterals."""
from __future__ import annotations

from dataclasses import replace
import os
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from engine.solvers.wave6.v2_seg import SegConfig
from engine.solvers.wave6.v2_seg.features import extract_mesh_features
from engine.solvers.wave6.v2_seg.geometry import (
    _BARY_7, _fit_plane_batch, _triangle_geometry, _triangle_sample_points,
    fit_plane,
)
from engine.solvers.wave6.v2_seg.passes import (
    AnchoredQuadPass, SegPassContext, create_default_seg_registry,
)
from engine.solvers.wave6.v2_seg.schema import SCHEMA_VERSION, RegionSpec, SegmentationResult
from engine.solvers.wave6.v2_seg.segmenter import (
    _fit_cache_entry, _fit_faces, _passes_strict, _refit_same_kind,
)


def _wall(scale=1., angle=2.5, skew=0.):
    """Three rectangular panels with two sharp trims and tangent end panels."""
    t = np.radians(angle) * np.arange(6)
    verts = [[2 * np.cos(a), 2 * np.sin(a), z] for a in t for z in (0., .2)]
    verts[7][0] += skew
    faces = []
    for j in range(0, 10, 2):
        faces.extend(((j, j+2, j+3), (j, j+3, j+1)))
    for z in (0, 1):
        center = len(verts)
        verts.append([0., 0., .2*z])
        for j in range(z, 10, 2):
            faces.append((center, j, j+2) if z else (center, j+2, j))
    v = Rotation.random(random_state=17).apply(np.array(verts)) * scale + [4., 3., -5.]
    f = extract_mesh_features(v, np.array(faces, np.int32))
    cfg = SegConfig(tolerance_mm=.02*scale, vertex_budget_mm=.0038*scale,
                    fit_budget_mm=.01*scale, sagitta_budget_mm=.015*scale,
                    min_curved_area_mm2=.35*scale**2)
    regions = []
    labels = np.empty(len(faces), np.int32)
    for rid, ids in enumerate((range(2, 8), range(10, 15), range(15, 20), range(2), range(8, 10))):
        ids = np.asarray(ids, np.int32)
        labels[ids] = rid
        fit = fit_plane(f.triangles[ids], irls=False)
        regions.append(RegionSpec(rid, "plane" if rid else "retained_facet",
                                  fit.params if rid else {}, fit.area_mm2,
                                  0., 0., 0., 0., len(ids), ids))
    seg = SegmentationResult(
        SCHEMA_VERSION, "<memory>", "", cfg.tolerance_mm, cfg.fit_budget_mm,
        f.vertices, f.faces, labels, f.shared_edge_verts[f.dihedral_deg >= 15],
        regions, [], {"region_provenance": {"0": ["prior"]}},
    )
    return SegPassContext("post_select", f, cfg, seg=seg)


def _run(ctx):
    with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES=""):
        registry = create_default_seg_registry()
    return next(rec for rec in registry.run_phase(ctx.phase, ctx)
                if rec.pass_name == AnchoredQuadPass.name)


class AnchoredQuadTests(unittest.TestCase):
    def test_rotated_scaled_and_unchanged_support(self):
        for scale in (.2, 1., 20.):
            ctx = _wall(scale)
            old = ctx.seg
            self.assertEqual(_run(ctx).applied, 1)
            ctx.seg.validate()
            np.testing.assert_array_equal(ctx.seg.protected_edges, old.protected_edges)
            for r in old.regions[1:]:
                self.assertIs(ctx.seg.regions[r.region_id], r)
            for rid in (0, 5, 6):
                r = ctx.seg.regions[rid]
                self.assertEqual((r.kind, r.face_count), ("plane", 2))
                self.assertLess(r.max_vertex_error_mm, 1e-10 * scale)
                self.assertEqual(ctx.seg.metadata["region_provenance"][str(rid)],
                                 ["prior", AnchoredQuadPass.name])
            indices = np.concatenate([r.face_indices for r in ctx.seg.regions])
            np.testing.assert_array_equal(np.sort(indices), np.arange(len(ctx.feat.faces)))

    def test_missing_trim_even_if_every_corner_is_fixed(self):
        ctx = _wall()
        seg = ctx.seg
        edge = np.array([4, 6])
        seg.protected_edges = seg.protected_edges[np.any(seg.protected_edges != edge, axis=1)]
        self.assertTrue(np.isin(edge, seg.protected_edges).all())
        self.assertEqual(_run(ctx).applied, 0)
        self.assertIs(ctx.seg, seg)

    def test_reject_barrier_or_existing_diagonal(self):
        for key in ("is_neural_barrier", "is_sharp_barrier", "protected"):
            ctx = _wall()
            feat = ctx.feat
            eid = np.flatnonzero(np.all(feat.dual_edges == (2, 3), axis=1))[0]
            if key == "protected":
                ctx.seg.protected_edges = np.vstack((ctx.seg.protected_edges, feat.shared_edge_verts[eid]))
            else:
                getattr(feat, key)[eid] = True
            self.assertEqual(_run(ctx).applied, 0)

    def test_reject_warp_and_ambiguous_or_sharp_bends(self):
        for ctx in (_wall(skew=.001), _wall(angle=.3), _wall(angle=4.)):
            self.assertEqual(_run(ctx).applied, 0)

    def test_never_compete_with_curved_support(self):
        ctx = _wall()
        ctx.cfg.min_curved_area_mm2 = .001
        self.assertFalse(AnchoredQuadPass().guard(ctx))

    def test_ablation(self):
        with patch.dict(os.environ, WAVE6_SEG_DISABLED_PASSES="other, seg_anchored_quad"):
            names = [p["name"] for p in create_default_seg_registry().list_specs()]
        self.assertNotIn(AnchoredQuadPass.name, names)
        self.assertIn("seg_residual_strip", names)


class ExactProposalTests(unittest.TestCase):
    def test_cache_respects_order_weights_normals_and_iterations(self):
        f = _wall().feat
        f.fit_cache = {}
        ids = np.arange(6, dtype=np.int32)
        n = f.face_normals[ids]
        entry = _fit_cache_entry(f, ids, n, None, True)
        self.assertIs(entry, _fit_cache_entry(f, ids.copy(), n.copy(), np.ones(6), True))
        other = n.copy()
        other[0, 0] = np.nextafter(other[0, 0], 1.)
        self.assertIsNot(entry, _fit_cache_entry(f, ids, other, None, True))
        self.assertIsNot(entry, _fit_cache_entry(f, ids[::-1], n, None, True))
        self.assertIsNot(entry, _fit_cache_entry(f, ids, n, None, False))
        self.assertIsNot(entry, _fit_cache_entry(f, ids, n, np.arange(6.), True))

    def test_cached_refit_is_exact_and_rechecks_budget(self):
        f = _wall().feat
        f.fit_cache = {}
        ids = np.arange(10, dtype=np.int32)
        cfg = SegConfig()
        a = _refit_same_kind("cylinder", f, ids)
        self.assertIsNotNone(a)
        self.assertIs(a, _refit_same_kind("cylinder", f, ids))
        self.assertEqual(_fit_faces(f, ids, cfg), _fit_faces(replace(f, fit_cache=None), ids, cfg))
        self.assertFalse(_passes_strict(a, cfg))

    def test_vectorized_quad_samples_and_plane_batches_equal_scalar(self):
        rng = np.random.default_rng(12)
        for n in (2, 5, 6, 13, 32):
            tri = rng.normal(size=(20, n, 3, 3))
            tri[..., 2] *= .002
            flat = tri.reshape(-1, 3, 3)
            np.testing.assert_allclose(_triangle_sample_points(flat),
                                       np.einsum("sb,kbd->ksd", _BARY_7, flat),
                                       atol=1e-13, rtol=1e-13)
            c, fn, a = (x.reshape((20, n) + x.shape[1:]) for x in _triangle_geometry(flat))
            got = _fit_plane_batch(tri, fn, c, a)
            for j, fit in enumerate(got):
                ref = fit_plane(tri[j], fn[j], c[j], a[j])
                self.assertEqual((fit.kind, fit.face_count), (ref.kind, ref.face_count))
                for k in ("origin", "normal"):
                    np.testing.assert_allclose(fit.params[k], ref.params[k], atol=1e-12, rtol=1e-12)
                for attr in ("area_mm2", "max_vertex_error_mm", "max_interior_error_mm",
                             "rms_error_mm", "max_normal_error_deg", "mean_normal_error_deg",
                             "p95_normal_error_deg"):
                    self.assertAlmostEqual(getattr(fit, attr), getattr(ref, attr), places=11)

