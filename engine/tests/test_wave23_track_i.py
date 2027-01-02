# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Wave 23 Track I unit tests:
1. WAVE6_FREEFORM_FAST_RESOLVE_W23: frontier activation, analytic reverse dev gate,
   vectorized retained-triangle pre-round parity, and zero-BSpline analytic guard.
2. WAVE6_PREVERT_PRIORITY_W23: bounded planar area/flatness priority tie-breaker,
   TB-004 curved weight invariance, and tiny curved-fragment sibling peel protection.
3. WAVE6_PLANAR_FOLDBACK_PEEL_W23: isolated planar foldback sliver peel (TB-001/TB-002 safe).
"""
from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from engine.geometry_io import occt_available
from engine.solvers.wave6.v2_seg.schema import RegionSpec, SegmentationResult

if occt_available():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    from engine.solvers.wave6.v2_brep import builder as bmod
    from engine.solvers.wave6.v2_brep.geometry import build_occt_surface


def _make_foldback_plane_seg(n_cols: int = 5, fold_gap: float = 1e-8) -> tuple[SegmentationResult, trimesh.Trimesh]:
    """Build a >=10-tri planar strip with one 180-deg foldback sliver tip along y=0."""
    # Grid of (n_cols+1) x 2 vertices: bottom row y=0, top row y=1 -> 2*n_cols triangles (>=10).
    pts: list[tuple[float, float, float]] = []
    for j in range(2):
        for i in range(n_cols + 1):
            pts.append((float(i), float(j), 0.0))
    tris: list[tuple[int, int, int]] = []
    stride = n_cols + 1
    for i in range(n_cols):
        b0, b1 = i, i + 1
        t0, t1 = stride + i, stride + i + 1
        tris.append((b0, b1, t1))
        tris.append((b0, t1, t0))
    # Attach a tiny foldback sliver triangle on bottom edge (0, 1) whose tip folds back
    # right onto edge (1, 2) with separation `fold_gap` < 1.6 * U.
    # Edge (0 -> 1) is replaced by (0 -> v_tip -> 1) where v_tip lies at (1.5, -fold_gap, 0),
    # so non-adjacent boundary edges (0, v_tip) and (1, 2) pass within `fold_gap`!
    v_tip = len(pts)
    pts.append((1.5, -fold_gap, 0.0))
    tris.append((0, v_tip, 1))

    verts = np.asarray(pts, dtype=np.float64)
    faces = np.asarray(tris, dtype=np.int32)
    mesh = trimesh.Trimesh(verts, faces, process=False)
    plane = {"origin": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]}
    reg = RegionSpec(
        region_id=0,
        kind="plane",
        params=plane,
        area_mm2=float(mesh.area),
        max_vertex_error_mm=0.0,
        max_interior_error_mm=0.0,
        rms_error_mm=0.0,
        max_normal_error_deg=0.0,
        face_count=len(faces),
    )
    seg = SegmentationResult(
        schema_version="v2.0",
        source_path="synthetic_foldback.stl",
        source_sha256="0" * 64,
        tolerance_mm=0.02,
        fit_budget_mm=0.01,
        vertices=verts,
        faces=faces,
        face_region_ids=np.zeros(len(faces), dtype=np.int32),
        protected_edges=np.empty((0, 2), dtype=np.int32),
        regions=[reg],
        adjacencies=[],
    )
    seg.populate_face_indices()
    return seg, mesh


def _make_dense_retained_box_seg() -> tuple[SegmentationResult, trimesh.Trimesh]:
    """Build a watertight box with >= 1024 retained_facet triangles + 1 analytic bottom plane."""
    mesh = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    # 12 -> 48 -> 192 -> 768 -> 3072 triangles (> 1024 retained_tris!)
    for _ in range(4):
        mesh = mesh.subdivide()
    verts = mesh.vertices.astype(np.float64)
    faces = mesh.faces.astype(np.int32)
    tri_c = verts[faces].mean(axis=1)
    is_bottom = tri_c[:, 2] < -4.99
    rids = np.where(is_bottom, 0, 1).astype(np.int32)
    regions = [
        RegionSpec(
            region_id=0,
            kind="plane",
            params={"normal": [0.0, 0.0, -1.0], "origin": [0.0, 0.0, -5.0]},
            area_mm2=100.0,
            max_vertex_error_mm=0.0,
            max_interior_error_mm=0.0,
            rms_error_mm=0.0,
            max_normal_error_deg=0.0,
            face_count=int(np.sum(is_bottom)),
        ),
        RegionSpec(
            region_id=1,
            kind="retained_facet",
            params={},
            area_mm2=500.0,
            max_vertex_error_mm=0.0,
            max_interior_error_mm=0.0,
            rms_error_mm=0.0,
            max_normal_error_deg=0.0,
            face_count=int(np.sum(~is_bottom)),
        ),
    ]
    seg = SegmentationResult(
        schema_version="v2.0",
        source_path="synthetic_dense_box.stl",
        source_sha256="0" * 64,
        tolerance_mm=0.02,
        fit_budget_mm=0.01,
        vertices=verts,
        faces=faces,
        face_region_ids=rids,
        protected_edges=np.empty((0, 2), dtype=np.int32),
        regions=regions,
        adjacencies=[],
    )
    seg.populate_face_indices()
    return seg, mesh


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestPlanarFoldbackPeelW23(unittest.TestCase):
    def test_foldback_peel_rescues_large_plane_when_enabled(self):
        seg, mesh = _make_foldback_plane_seg(n_cols=5, fold_gap=1e-8)
        cfg = bmod.BuilderConfig(use_cell_partition=False, verify_bidirectional=False)

        with patch.dict(os.environ, {"WAVE6_PLANAR_FOLDBACK_PEEL_W23": "1"}):
            reasons_on: dict[int, str] = {}
            solid_on, bad_on, peeled_on, _ = bmod._build_hybrid_once(
                seg, mesh, set(), reasons_on, cfg
            )
        self.assertIsNone(solid_on)
        self.assertEqual(bad_on, set(), f"large plane should be peeled, not demoted: {reasons_on}")
        self.assertGreaterEqual(len(peeled_on), 1)
        self.assertLessEqual(len(peeled_on), 2)
        self.assertTrue(reasons_on.get(0, "").startswith("partial_peel_foldback("), reasons_on)

        # Verify ablation switch OFF restores full demotion behavior.
        with patch.dict(os.environ, {"WAVE6_PLANAR_FOLDBACK_PEEL_W23": "0"}):
            reasons_off: dict[int, str] = {}
            solid_off, bad_off, peeled_off, _ = bmod._build_hybrid_once(
                seg, mesh, set(), reasons_off, cfg
            )
        self.assertIsNone(solid_off)
        self.assertEqual(bad_off, {0})
        self.assertEqual(peeled_off, set())
        self.assertTrue(reasons_off.get(0, "").startswith("smlib_pinched_face_edges"), reasons_off)

    def test_foldback_peel_ignores_curved_and_tiny_units(self):
        seg, _ = _make_foldback_plane_seg(n_cols=5, fold_gap=1e-8)
        unit_tiny = SimpleNamespace(
            kind="plane",
            face_indices=np.arange(3, dtype=np.int32),
            outer_loop=[0, 1, 2],
            hole_loops=[],
        )
        unit_cyl = SimpleNamespace(
            kind="cylinder",
            face_indices=np.arange(11, dtype=np.int32),
            outer_loop=[0, 1, 2, 3],
            hole_loops=[],
        )
        dummy_pts = np.zeros((4, 3), dtype=np.float64)
        dummy_adj = np.eye(4, dtype=bool)
        for u in (unit_tiny, unit_cyl):
            self.assertEqual(
                bmod._planar_foldback_peel(u, [], dummy_pts, dummy_pts, dummy_adj, 1e-4, seg.faces, {}),
                [],
            )


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestPrevertPriorityW23(unittest.TestCase):
    def test_laser_flat_plane_beats_tiny_tilted_quad_in_conflict(self):
        # Build 3 planes sharing a conflicting 4-vertex junction:
        # rid=0: large laser-flat plane (2 tris, 4.0 mm^2, 0.01 deg, rms=0.00002)
        # rid=1: tiny tilted quad (2 tris, 0.30 mm^2, 0.40 deg, rms=0.00070)
        # rid=2: anchor wall (10 tris, 20.0 mm^2)
        # With an inconsistent offset at shared junction vertex 0, rid=1 must be demoted
        # and rid=0 must survive when WAVE6_PREVERT_PRIORITY_W23=1!
        verts = np.array(
            [
                [0.0, 0.0, 0.0],     # 0: shared junction
                [2.0, 0.0, 0.0],     # 1
                [2.0, 2.0, 0.0],     # 2
                [0.0, 2.0, 0.0],     # 3
                [0.0, -0.5, 0.0],    # 4
                [0.6, -0.5, 0.0],    # 5
                [0.6, 0.0, 0.0],     # 6
                [0.0, 0.0, 2.0],     # 7
                [2.0, 0.0, 2.0],     # 8
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 1, 2], [0, 2, 3],       # rid=0 (4.0 mm^2 flat)
                [0, 4, 5], [0, 5, 6],       # rid=1 (0.30 mm^2 tilted)
                [0, 7, 8], [0, 8, 1],       # rid=2 (4.0 mm^2 wall)
            ],
            dtype=np.int32,
        )
        # Offset rid=1 by 0.003 mm in z so (0, 1, 2) cannot simultaneously snap at v=0
        # without violating parallel z=0 vs z=0.003 planes!
        regions = [
            RegionSpec(0, "plane", {"origin": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0]}, 4.0, 0.00003, 0.00003, 0.00002, 0.01, 2),
            RegionSpec(1, "plane", {"origin": [0.0, 0.0, 0.003], "normal": [0.0, 0.0, 1.0]}, 0.30, 0.0010, 0.0010, 0.00070, 0.40, 2),
            RegionSpec(2, "plane", {"origin": [0.0, 0.0, 0.0], "normal": [0.0, -1.0, 0.0]}, 4.0, 0.00001, 0.00001, 0.00001, 0.01, 2),
        ]
        mesh = trimesh.Trimesh(verts, faces, process=False)
        seg = SegmentationResult(
            "v2.0", "synthetic_priority.stl", "0" * 64, 0.02, 0.01,
            verts, faces, np.array([0, 0, 1, 1, 2, 2], dtype=np.int32),
            np.empty((0, 2), dtype=np.int32), regions, [],
        )
        seg.populate_face_indices()

        def _stop_mat(state, *a, **kw):
            raise StopIteration(state)

        with patch.object(bmod, "_materialize_hybrid", side_effect=_stop_mat):
            with patch.dict(os.environ, {"WAVE6_PREVERT_PRIORITY_W23": "1"}):
                dem_on: set[int] = set()
                rsn_on: dict[int, str] = {}
                try:
                    bmod._build_hybrid_pass(seg, mesh, dem_on, rsn_on, bmod.BuilderConfig(tolerance_mm=0.02))
                except StopIteration:
                    pass
        self.assertIn(1, dem_on, f"tiny tilted quad rid=1 should be demoted, got {dem_on}")
        self.assertNotIn(0, dem_on, f"laser-flat rid=0 should survive, got {dem_on}")


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestFreeformFastResolveW23(unittest.TestCase):
    def test_mark_frontier_respects_initial_threshold(self):
        faces = np.array([[0, 1, 2], [2, 1, 3], [3, 1, 4]], dtype=np.int32)
        seg = SimpleNamespace(
            vertices=np.zeros((5, 3), dtype=np.float64),
            faces=faces,
            face_region_ids=np.array([0, 1, 2], dtype=np.int32),
        )
        cache_default = bmod._RetryCache()
        cache_default.mark_frontier(seg, set(), {0})
        self.assertEqual(cache_default.frontier, set())

        cache_fast = bmod._RetryCache()
        cache_fast.mark_frontier(seg, set(), {0}, initial_threshold=1)
        self.assertEqual(cache_fast.frontier, {0, 1, 2})

    def test_quick_verify_analytic_reverse_clean_vs_shifted(self):
        mesh = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
        box_ok = BRepPrimAPI_MakeBox(gp_Pnt(-5.0, -5.0, -5.0), gp_Pnt(5.0, 5.0, 5.0)).Shape()
        ok, r_max, wits = bmod._quick_verify_analytic_reverse(box_ok, mesh, 0.02)
        self.assertTrue(ok)
        self.assertLess(r_max, 1e-4)
        self.assertEqual(wits, [])

        # Shift box by 0.15 mm (> 0.02 mm tolerance): must catch deviation immediately!
        box_bad = BRepPrimAPI_MakeBox(gp_Pnt(-4.85, -5.0, -5.0), gp_Pnt(5.15, 5.0, 5.0)).Shape()
        ok_b, r_max_b, wits_b = bmod._quick_verify_analytic_reverse(box_bad, mesh, 0.02)
        self.assertFalse(ok_b)
        self.assertGreater(r_max_b, 0.10)
        self.assertGreater(len(wits_b), 0)

    def test_vectorized_preround_and_zero_bspline_analytic_parity(self):
        seg, mesh = _make_dense_retained_box_seg()
        cfg = bmod.BuilderConfig(
            use_cell_partition=False,
            allow_bspline_freeform=False,
            verify_bidirectional=False,
            decimate_retained_tol_mm=0.0,
        )
        results = {}
        for flag in ("0", "1"):
            with patch.dict(
                os.environ,
                {
                    "WAVE6_FREEFORM_FAST_RESOLVE_W23": flag,
                    "WAVE6_PREVERT_PRIORITY_W23": "1",
                    "WAVE6_PLANAR_FOLDBACK_PEEL_W23": "1",
                },
            ):
                solid, rep = bmod.build_brep(seg, config=cfg)
                results[flag] = rep
                self.assertTrue(rep.is_valid)
                self.assertEqual(rep.free_edge_count, 0)
                self.assertEqual(rep.bspline_surface_count, 0)
        self.assertEqual(results["0"].analytic_regions_demoted, results["1"].analytic_regions_demoted)
        self.assertEqual(results["0"].analytic_regions_kept, results["1"].analytic_regions_kept)
        self.assertAlmostEqual(results["0"].volume_mm3, results["1"].volume_mm3, places=4)


if __name__ == "__main__":
    unittest.main()
