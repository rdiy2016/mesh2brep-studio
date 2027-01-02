# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Wave 24 Track L unit tests for WAVE6_FREEFORM_WITNESS_GUARD_W24:
1. Dense per-triangle barycentric guard rejecting under-constrained Bernstein
   Runge oscillation while accepting genuine smooth curved patches.
2. Distance-capped _locate_nearest_analytic_regions and exact
   _attribute_deviation_witnesses attribution (BSpline vs analytic vs distant).
3. End-to-end selective freeform patch rollback on deviation witness failure
   with ZERO innocent analytic region demotions, plus ablation (=0) proof.
4. Strict analytic zero-op isolation when allow_bspline_freeform=False.
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from engine.geometry_io import occt_available
from engine.solvers.wave6.v2_seg.schema import RegionSpec, SegmentationResult

if occt_available():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    from OCP.gp import gp_Pnt

    from engine.solvers.wave6.v2_brep import builder as bmod
    from engine.solvers.wave6.v2_brep.passes.freeform_bspline_pass import (
        FreeformBSplinePass,
        _build_bspline_height_surface,
        _tensor_bernstein_basis,
    )


def _make_curved_dome_box_seg(n_grid: int = 8, amp: float = 0.6) -> SegmentationResult:
    """Watertight box [0,10]^2 x [0,5] with 5 exact analytic planes + 1 smooth curved top."""
    xs = np.linspace(0.0, 10.0, n_grid + 1)
    ys = np.linspace(0.0, 10.0, n_grid + 1)

    verts: list[list[float]] = []
    # Top grid vertices: indices 0 .. (n_grid+1)^2 - 1
    top_idx = np.zeros((n_grid + 1, n_grid + 1), dtype=np.int32)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            z = 5.0 + amp * math.sin(math.pi * x / 10.0) * math.sin(math.pi * y / 10.0)
            top_idx[j, i] = len(verts)
            verts.append([float(x), float(y), float(z)])

    # Bottom 4 corners (exact z=0)
    b00 = len(verts); verts.append([0.0, 0.0, 0.0])
    b10 = len(verts); verts.append([10.0, 0.0, 0.0])
    b11 = len(verts); verts.append([10.0, 10.0, 0.0])
    b01 = len(verts); verts.append([0.0, 10.0, 0.0])

    faces: list[tuple[int, int, int]] = []
    rids: list[int] = []

    # rid=0: bottom plane (z=0, normal=(0,0,-1))
    faces.append((b00, b01, b11)); rids.append(0)
    faces.append((b00, b11, b10)); rids.append(0)

    # rid=1: front wall (y=0, normal=(0,-1,0))
    for i in range(n_grid):
        t0, t1 = int(top_idx[0, i]), int(top_idx[0, i + 1])
        faces.append((b00 if i == 0 else t0, b10, t1)) if False else None
    # Fan side walls cleanly with conformal vertices along bottom perimeter!
    # Add bottom perimeter matching top grid so walls are strictly manifold.
    bot_front = [b00] + [len(verts) + k for k in range(n_grid - 1)] + [b10]
    for i in range(1, n_grid):
        verts.append([float(xs[i]), 0.0, 0.0])
    bot_right = [b10] + [len(verts) + k for k in range(n_grid - 1)] + [b11]
    for j in range(1, n_grid):
        verts.append([10.0, float(ys[j]), 0.0])
    bot_back = [b11] + [len(verts) + k for k in range(n_grid - 1)] + [b01]
    for i in range(n_grid - 1, 0, -1):
        verts.append([float(xs[i]), 10.0, 0.0])
    bot_left = [b01] + [len(verts) + k for k in range(n_grid - 1)] + [b00]
    for j in range(n_grid - 1, 0, -1):
        verts.append([0.0, float(ys[j]), 0.0])

    # Replace bottom faces with conformal fan to center (5,5,0)
    faces.clear(); rids.clear()
    bc = len(verts); verts.append([5.0, 5.0, 0.0])
    perim = bot_front[:-1] + bot_right[:-1] + bot_back[:-1] + bot_left[:-1]
    for k in range(len(perim)):
        u, v = perim[k], perim[(k + 1) % len(perim)]
        faces.append((bc, v, u)); rids.append(0)

    # rid=1: front (y=0, normal=(0,-1,0))
    for i in range(n_grid):
        bf0, bf1 = bot_front[i], bot_front[i + 1]
        tf0, tf1 = int(top_idx[0, i]), int(top_idx[0, i + 1])
        faces.append((bf0, bf1, tf1)); rids.append(1)
        faces.append((bf0, tf1, tf0)); rids.append(1)

    # rid=2: right (x=10, normal=(1,0,0))
    for j in range(n_grid):
        br0, br1 = bot_right[j], bot_right[j + 1]
        tr0, tr1 = int(top_idx[j, n_grid]), int(top_idx[j + 1, n_grid])
        faces.append((br0, br1, tr1)); rids.append(2)
        faces.append((br0, tr1, tr0)); rids.append(2)

    # rid=3: back (y=10, normal=(0,1,0))
    for k in range(n_grid):
        bb0, bb1 = bot_back[k], bot_back[k + 1]
        tb0, tb1 = int(top_idx[n_grid, n_grid - k]), int(top_idx[n_grid, n_grid - k - 1])
        faces.append((bb0, bb1, tb1)); rids.append(3)
        faces.append((bb0, tb1, tb0)); rids.append(3)

    # rid=4: left (x=0, normal=(-1,0,0))
    for k in range(n_grid):
        bl0, bl1 = bot_left[k], bot_left[k + 1]
        tl0, tl1 = int(top_idx[n_grid - k, 0]), int(top_idx[n_grid - k - 1, 0])
        faces.append((bl0, bl1, tl1)); rids.append(4)
        faces.append((bl0, tl1, tl0)); rids.append(4)

    # rid=5: smooth freeform curved dome top (retained_facet)
    for j in range(n_grid):
        for i in range(n_grid):
            v00 = int(top_idx[j, i])
            v10 = int(top_idx[j, i + 1])
            v11 = int(top_idx[j + 1, i + 1])
            v01 = int(top_idx[j + 1, i])
            faces.append((v00, v10, v11)); rids.append(5)
            faces.append((v00, v11, v01)); rids.append(5)

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int32)
    r_arr = np.asarray(rids, dtype=np.int32)

    plane_specs = [
        (0, [5.0, 5.0, 0.0], [0.0, 0.0, -1.0], 100.0),
        (1, [5.0, 0.0, 2.5], [0.0, -1.0, 0.0], 50.0),
        (2, [10.0, 5.0, 2.5], [1.0, 0.0, 0.0], 50.0),
        (3, [5.0, 10.0, 2.5], [0.0, 1.0, 0.0], 50.0),
        (4, [0.0, 5.0, 2.5], [-1.0, 0.0, 0.0], 50.0),
    ]
    regions = [
        RegionSpec(
            region_id=rid,
            kind="plane",
            params={"origin": org, "normal": nrm},
            area_mm2=area,
            max_vertex_error_mm=0.0,
            max_interior_error_mm=0.0,
            rms_error_mm=0.0,
            max_normal_error_deg=0.0,
            face_count=int(np.sum(r_arr == rid)),
        )
        for rid, org, nrm, area in plane_specs
    ]
    regions.append(
        RegionSpec(
            region_id=5,
            kind="retained_facet",
            params={},
            area_mm2=102.0,
            max_vertex_error_mm=0.0,
            max_interior_error_mm=0.0,
            rms_error_mm=0.0,
            max_normal_error_deg=0.0,
            face_count=int(np.sum(r_arr == 5)),
        )
    )
    seg = SegmentationResult(
        schema_version="v2.0",
        source_path="synthetic_dome_box.stl",
        source_sha256="0" * 64,
        tolerance_mm=0.02,
        fit_budget_mm=0.01,
        vertices=v_arr,
        faces=f_arr,
        face_region_ids=r_arr,
        protected_edges=np.empty((0, 2), dtype=np.int32),
        regions=regions,
        adjacencies=[],
    )
    seg.populate_face_indices()
    return seg


def _make_coarse_oscillating_box_seg() -> SegmentationResult:
    """Watertight box whose top is a 6-triangle, 8-vertex slightly bent coarse sheet.

    A degree-4 Bernstein polynomial (25 DOF) interpolates the 8 vertices + centroids +
    edge midpoints to ~0.000 mm while oscillating > 0.04 mm inside the huge triangles.
    """
    # Top 8 vertices: 4x2 grid over [0, 20] x [0, 20] with a subtle step/bend in z
    top_pts = [
        [0.0, 0.0, 5.0],
        [7.0, 0.0, 5.0],
        [14.0, 0.0, 5.0],
        [20.0, 0.0, 5.0],
        [0.0, 20.0, 5.0],
        [7.0, 20.0, 5.35],
        [14.0, 20.0, 5.0],
        [20.0, 20.0, 5.0],
    ]
    bot_pts = [[p[0], p[1], 0.0] for p in top_pts]
    verts = np.asarray(top_pts + bot_pts, dtype=np.float64)

    faces: list[tuple[int, int, int]] = []
    rids: list[int] = []
    # Top 6 triangles (rid=5, retained_facet):
    for i in range(3):
        faces.append((i, i + 1, i + 5)); rids.append(5)
        faces.append((i, i + 5, i + 4)); rids.append(5)
    # Bottom 6 triangles (rid=0, plane z=0):
    for i in range(3):
        faces.append((8 + i, 8 + i + 5, 8 + i + 1)); rids.append(0)
        faces.append((8 + i, 8 + i + 4, 8 + i + 5)); rids.append(0)
    # Front (y=0, rid=1):
    for i in range(3):
        faces.append((8 + i, 8 + i + 1, i + 1)); rids.append(1)
        faces.append((8 + i, i + 1, i)); rids.append(1)
    # Right (x=20, rid=2):
    faces.append((11, 15, 7)); rids.append(2)
    faces.append((11, 7, 3)); rids.append(2)
    # Back (y=20, rid=3): non-planar because vertex 5 is at z=5.35; still planar in y=20!
    for i in (6, 5, 4):
        faces.append((8 + i + 1, 8 + i, i)); rids.append(3)
        faces.append((8 + i + 1, i, i + 1)); rids.append(3)
    # Left (x=0, rid=4):
    faces.append((12, 8, 0)); rids.append(4)
    faces.append((12, 0, 4)); rids.append(4)

    f_arr = np.asarray(faces, dtype=np.int32)
    r_arr = np.asarray(rids, dtype=np.int32)
    regions = [
        RegionSpec(0, "plane", {"origin": [10.0, 10.0, 0.0], "normal": [0.0, 0.0, -1.0]}, 400.0, 0.0, 0.0, 0.0, 0.0, int(np.sum(r_arr == 0))),
        RegionSpec(1, "plane", {"origin": [10.0, 0.0, 2.5], "normal": [0.0, -1.0, 0.0]}, 100.0, 0.0, 0.0, 0.0, 0.0, int(np.sum(r_arr == 1))),
        RegionSpec(2, "plane", {"origin": [20.0, 10.0, 2.5], "normal": [1.0, 0.0, 0.0]}, 100.0, 0.0, 0.0, 0.0, 0.0, int(np.sum(r_arr == 2))),
        RegionSpec(3, "plane", {"origin": [10.0, 20.0, 2.5], "normal": [0.0, 1.0, 0.0]}, 100.0, 0.0, 0.0, 0.0, 0.0, int(np.sum(r_arr == 3))),
        RegionSpec(4, "plane", {"origin": [0.0, 10.0, 2.5], "normal": [-1.0, 0.0, 0.0]}, 100.0, 0.0, 0.0, 0.0, 0.0, int(np.sum(r_arr == 4))),
        RegionSpec(5, "retained_facet", {}, 400.0, 0.0, 0.0, 0.0, 0.0, int(np.sum(r_arr == 5))),
    ]
    seg = SegmentationResult(
        schema_version="v2.0",
        source_path="synthetic_coarse_osc.stl",
        source_sha256="0" * 64,
        tolerance_mm=0.02,
        fit_budget_mm=0.01,
        vertices=verts,
        faces=f_arr,
        face_region_ids=r_arr,
        protected_edges=np.empty((0, 2), dtype=np.int32),
        regions=regions,
        adjacencies=[],
    )
    seg.populate_face_indices()
    return seg


def _make_flat_bspline_face(x0: float, x1: float, y0: float, y1: float, z: float):
    poles = TColgp_Array2OfPnt(1, 2, 1, 2)
    poles.SetValue(1, 1, gp_Pnt(x0, y0, z))
    poles.SetValue(2, 1, gp_Pnt(x1, y0, z))
    poles.SetValue(1, 2, gp_Pnt(x0, y1, z))
    poles.SetValue(2, 2, gp_Pnt(x1, y1, z))
    knots = TColStd_Array1OfReal(1, 2)
    knots.SetValue(1, 0.0); knots.SetValue(2, 1.0)
    mults = TColStd_Array1OfInteger(1, 2)
    mults.SetValue(1, 2); mults.SetValue(2, 2)
    surf = Geom_BSplineSurface(poles, knots, knots, mults, mults, 1, 1)
    return BRepBuilderAPI_MakeFace(surf, 1e-6).Face()


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestWave24FreeformWitnessGuard(unittest.TestCase):
    def test_distance_cap_and_witness_attribution(self):
        # Analytic unit 0: square [0, 10] x [0, 10] at z = 0
        # Freeform BSpline patch 0: square [15, 25] x [0, 10] at z = 0
        verts = np.array(
            [
                [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0],
                [15.0, 0.0, 0.0], [25.0, 0.0, 0.0], [25.0, 10.0, 0.0], [15.0, 10.0, 0.0],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
        unit_an = SimpleNamespace(orig_region_id=7, face_indices=np.array([0, 1], dtype=np.int32))
        bs_face = _make_flat_bspline_face(15.0, 25.0, 0.0, 10.0, 0.0)
        ff_records = [{"face_indices": [0], "tri_keys": [(4, 5, 6), (4, 6, 7)], "faces": [bs_face]}]

        w_on_bs = np.array([20.0, 5.0, 0.05])
        w_on_an = np.array([5.0, 5.0, 0.03])
        w_far = np.array([80.0, 80.0, 80.0])

        # Legacy unbounded _locate_nearest_analytic_regions erroneously blames analytic rid=7
        self.assertEqual(bmod._locate_nearest_analytic_regions([unit_an], verts, faces, [w_on_bs]), {7})
        # Distance-capped _locate_nearest_analytic_regions refuses distant witness
        self.assertEqual(
            bmod._locate_nearest_analytic_regions([unit_an], verts, faces, [w_on_bs], max_dist_mm=0.25),
            set(),
        )

        # Witness on BSpline patch -> attributes ONLY to freeform patch, ZERO analytic demotion
        an_ids, ff_keys, ff_idx = bmod._attribute_deviation_witnesses(
            [unit_an], verts, faces, ff_records, [w_on_bs], tol_mm=0.02,
        )
        self.assertEqual(an_ids, set())
        self.assertEqual(ff_idx, {0})
        self.assertEqual(ff_keys, {(4, 5, 6), (4, 6, 7)})

        # Witness on analytic plane -> attributes ONLY to analytic rid=7
        an_ids, ff_keys, ff_idx = bmod._attribute_deviation_witnesses(
            [unit_an], verts, faces, ff_records, [w_on_an], tol_mm=0.02,
        )
        self.assertEqual(an_ids, {7})
        self.assertEqual(ff_idx, set())
        self.assertEqual(ff_keys, set())

        # Distant witness far from both -> NEVER demotes innocent analytic face
        an_ids, ff_keys, ff_idx = bmod._attribute_deviation_witnesses(
            [unit_an], verts, faces, ff_records, [w_far], tol_mm=0.02,
        )
        self.assertEqual(an_ids, set())

    def test_dense_barycentric_guard_rejects_coarse_runge_oscillation(self):
        seg = _make_coarse_oscillating_box_seg()
        cfg = bmod.BuilderConfig(
            tolerance_mm=0.02,
            use_cell_partition=False,
            allow_bspline_freeform=True,
            verify_bidirectional=True,
        )
        with patch.dict(os.environ, {"WAVE6_FREEFORM_WITNESS_GUARD_W24": "1"}):
            solid, rep = bmod.build_brep(seg, step_out=None, config=cfg)
        self.assertTrue(rep.is_valid)
        self.assertEqual(rep.free_edge_count, 0)
        # Coarse 6-tri bent top must NOT become an oscillating BSpline sheet,
        # and NONE of the 5 exact analytic planes may be demoted!
        self.assertEqual(rep.bspline_surface_count, 0)
        self.assertEqual(rep.analytic_regions_demoted, [])
        self.assertLessEqual(max(rep.stl_to_step_max_mm or 0.0, rep.step_to_stl_max_mm or 0.0), 0.02)

    def test_selective_freeform_rollback_preserves_all_analytic_faces(self):
        seg = _make_curved_dome_box_seg(n_grid=8, amp=0.6)
        cfg = bmod.BuilderConfig(
            tolerance_mm=0.02,
            use_cell_partition=False,
            allow_bspline_freeform=True,
            verify_bidirectional=True,
        )
        # Baseline: smooth dome fits cleanly as BSpline with W24=1
        with patch.dict(os.environ, {"WAVE6_FREEFORM_WITNESS_GUARD_W24": "1"}):
            _, rep_ok = bmod.build_brep(seg, step_out=None, config=cfg)
        self.assertTrue(rep_ok.is_valid)
        self.assertEqual(rep_ok.free_edge_count, 0)
        self.assertGreaterEqual(rep_ok.bspline_surface_count, 1)
        self.assertEqual(rep_ok.analytic_regions_demoted, [])

        # Inject a synthetic deviation failure witness right on the top BSpline dome apex (5, 5, 5.65)
        # on the FIRST verify call, then run real verification on subsequent calls.
        real_verify = bmod._quick_verify_shape_against_mesh
        calls = [0]

        def fake_verify_once(shape, mesh, limit):
            calls[0] += 1
            if calls[0] == 1:
                return False, (0.045, 0.065, [np.array([5.0, 5.0, 5.65], dtype=np.float64)])
            return real_verify(shape, mesh, limit)

        with patch.dict(os.environ, {"WAVE6_FREEFORM_WITNESS_GUARD_W24": "1"}):
            with patch.object(bmod, "_quick_verify_shape_against_mesh", side_effect=fake_verify_once):
                _, rep_rb = bmod.build_brep(seg, step_out=None, config=cfg)
        self.assertTrue(rep_rb.is_valid)
        self.assertEqual(rep_rb.free_edge_count, 0)
        # Offending BSpline patch was rolled back to planar facets, and ZERO analytic faces demoted!
        self.assertEqual(rep_rb.bspline_surface_count, 0)
        self.assertEqual(rep_rb.analytic_regions_demoted, [])
        self.assertGreaterEqual(int(rep_rb.retained_compaction.get("freeform_witness_rollbacks", 0)), 1)

        # Ablation OFF (=0): legacy unbounded lookup erroneously demotes an innocent analytic plane!
        calls[0] = 0
        with patch.dict(os.environ, {"WAVE6_FREEFORM_WITNESS_GUARD_W24": "0"}):
            with patch.object(bmod, "_quick_verify_shape_against_mesh", side_effect=fake_verify_once):
                _, rep_legacy = bmod.build_brep(seg, step_out=None, config=cfg)
        self.assertGreaterEqual(len(rep_legacy.analytic_regions_demoted), 1)

    def test_strict_analytic_mode_zero_op_isolation(self):
        seg = _make_curved_dome_box_seg(n_grid=6, amp=0.5)
        cfg = bmod.BuilderConfig(
            tolerance_mm=0.02,
            use_cell_partition=False,
            allow_bspline_freeform=False,
            verify_bidirectional=True,
        )
        with patch.dict(os.environ, {"WAVE6_FREEFORM_WITNESS_GUARD_W24": "0"}):
            _, rep_off = bmod.build_brep(seg, step_out=None, config=cfg)
        with patch.dict(os.environ, {"WAVE6_FREEFORM_WITNESS_GUARD_W24": "1"}):
            _, rep_on = bmod.build_brep(seg, step_out=None, config=cfg)
        self.assertEqual(rep_off.bspline_surface_count, 0)
        self.assertEqual(rep_on.bspline_surface_count, 0)
        self.assertTrue(rep_on.is_valid)
        self.assertEqual(rep_on.free_edge_count, 0)
        self.assertEqual(rep_on.face_count, rep_off.face_count)
        self.assertEqual(rep_on.edge_count, rep_off.edge_count)
        self.assertEqual(rep_on.surface_types, rep_off.surface_types)
        self.assertEqual(rep_on.analytic_regions_demoted, rep_off.analytic_regions_demoted)

    def test_post_freeform_qem_decimates_unconsumed_retained_triangles(self):
        # Dense dome box where FreeformBSplinePass is disabled via blacklist / forced skip:
        # unconsumed Stage 1 retained triangles must still get TB-002 post-freeform QEM decimation
        # when W24=1, reducing faces below W24=0 (which left raw dense triangles un-decimated).
        seg = _make_curved_dome_box_seg(n_grid=10, amp=0.002)
        cfg = bmod.BuilderConfig(
            tolerance_mm=0.02,
            use_cell_partition=False,
            allow_bspline_freeform=True,
            verify_bidirectional=True,
        )
        with patch.dict(
            os.environ,
            {
                "WAVE6_BSPLINE_SKIP_PREDECIMATE": "1",
                "WAVE6_FREEFORM_WITNESS_GUARD_W24": "0",
                "WAVE6_DISABLED_PASSES": "pass_freeform_bspline_fit",
            },
        ):
            _, rep_off = bmod.build_brep(seg, step_out=None, config=cfg)
        with patch.dict(
            os.environ,
            {
                "WAVE6_BSPLINE_SKIP_PREDECIMATE": "1",
                "WAVE6_FREEFORM_WITNESS_GUARD_W24": "1",
                "WAVE6_DISABLED_PASSES": "pass_freeform_bspline_fit",
            },
        ):
            _, rep_on = bmod.build_brep(seg, step_out=None, config=cfg)
        self.assertTrue(rep_on.is_valid)
        self.assertEqual(rep_on.free_edge_count, 0)
        self.assertLessEqual(max(rep_on.stl_to_step_max_mm or 0.0, rep_on.step_to_stl_max_mm or 0.0), 0.02)
        self.assertGreater(int(rep_on.retained_compaction.get("post_freeform_interior_collapses", 0)), 0)
        self.assertLess(rep_on.face_count, rep_off.face_count)


if __name__ == "__main__":
    unittest.main()
