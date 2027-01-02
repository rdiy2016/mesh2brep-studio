# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Unit tests for Wave 25 Fix 1 (circumcircle radius anchor) & Fix 2 (localized OCCT vertex-gap relief)."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh

from engine.solvers.wave6.v2_brep.builder import (
    BuilderConfig,
    _snap_circumcircle_cylinders,
    build_brep,
)
from engine.solvers.wave6.v2_seg.segmenter import SegConfig, segment_mesh


def _build_chord_cut_cylinder_mesh(
    *,
    radius: float = 10.0,
    height: float = 20.0,
    n_seg: int = 96,
    chord_dip_mm: float = 0.0018,
) -> trimesh.Trimesh:
    """Create a watertight cylinder whose top boundary rim has 2 isolated inward chord-cut vertices.

    All regular side vertices sit exactly on `R = radius` (`sagitta = R*(1-cos(pi/n_seg)) = 0.00535 mm`).
    Two vertices on the top cap rim (z = height) sit `chord_dip_mm` radially inward while staying exact
    on the z = height top plane, mimicking a mesh-boolean planar cut intersecting a cylinder's flat chords.
    """
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    zs = [0.0, 0.5 * height, height]
    verts: list[list[float]] = []
    for z in zs:
        for th in thetas:
            verts.append([radius * float(np.cos(th)), radius * float(np.sin(th)), z])
    bot_c = len(verts)
    verts.append([0.0, 0.0, 0.0])
    top_c = len(verts)
    verts.append([0.0, 0.0, height])

    v_arr = np.asarray(verts, dtype=np.float64)
    if chord_dip_mm > 0.0:
        row_top = 2 * n_seg
        for k in (5, 6):
            idx = row_top + k
            r_vec = v_arr[idx, :2]
            r_len = float(np.linalg.norm(r_vec))
            v_arr[idx, :2] = r_vec * ((radius - chord_dip_mm) / r_len)

    faces: list[list[int]] = []
    for r_i in range(2):
        row0 = r_i * n_seg
        row1 = (r_i + 1) * n_seg
        for it in range(n_seg):
            it2 = (it + 1) % n_seg
            a, b = row0 + it, row0 + it2
            c, d = row1 + it, row1 + it2
            faces.append([a, b, d])
            faces.append([a, d, c])
    # Bottom cap (normal -Z)
    for it in range(n_seg):
        it2 = (it + 1) % n_seg
        faces.append([bot_c, it2, it])
    # Top cap (normal +Z)
    row_top = 2 * n_seg
    for it in range(n_seg):
        it2 = (it + 1) % n_seg
        faces.append([top_c, row_top + it, row_top + it2])

    mesh = trimesh.Trimesh(vertices=v_arr, faces=np.asarray(faces, dtype=np.int32), process=False)
    assert mesh.is_watertight, "Synthetic chord-cut cylinder must be watertight"
    return mesh


class TestCircumcircleAndVgapReliefW25(unittest.TestCase):
    def test_fix1_snaps_inward_chebyshev_cylinder_to_circumcircle(self):
        mesh = _build_chord_cut_cylinder_mesh(radius=10.0, height=20.0, n_seg=96, chord_dip_mm=0.0020)
        seg = segment_mesh(mesh, SegConfig(tolerance_mm=0.02))
        seg.populate_face_indices()
        cyl_indices = [i for i, r in enumerate(seg.regions) if r.kind == "cylinder"]
        self.assertGreaterEqual(len(cyl_indices), 1)

        # Force an inward Chebyshev radius shift (-1.0 um) on the detected cylinder
        shifted_regions = list(seg.regions)
        ci = cyl_indices[0]
        r_orig = shifted_regions[ci]
        shifted_params = dict(r_orig.params, radius=10.0 - 0.0010)
        shifted_regions[ci] = replace(r_orig, params=shifted_params)
        shifted_seg = replace(seg, regions=shifted_regions)
        shifted_seg.populate_face_indices()

        snapped_seg = _snap_circumcircle_cylinders(shifted_seg, tol_mm=0.02)
        snapped_r = float(snapped_seg.regions[ci].params["radius"])
        self.assertAlmostEqual(snapped_r, 10.0, places=4)
        self.assertLessEqual(snapped_seg.regions[ci].max_vertex_error_mm, 0.01)
        self.assertLessEqual(snapped_seg.regions[ci].max_interior_error_mm, 0.01)

    def test_fix1_skips_noisy_or_large_drift_cylinders(self):
        mesh = _build_chord_cut_cylinder_mesh(radius=10.0, height=20.0, n_seg=96, chord_dip_mm=0.0)
        seg = segment_mesh(mesh, SegConfig(tolerance_mm=0.02))
        seg.populate_face_indices()
        cyl_indices = [i for i, r in enumerate(seg.regions) if r.kind == "cylinder"]
        self.assertGreaterEqual(len(cyl_indices), 1)
        ci = cyl_indices[0]

        # Case A: large drift (> 5 um) must NOT be snapped
        big_shift = list(seg.regions)
        big_shift[ci] = replace(big_shift[ci], params=dict(big_shift[ci].params, radius=10.0 - 0.008))
        seg_big = replace(seg, regions=big_shift)
        seg_big.populate_face_indices()
        out_big = _snap_circumcircle_cylinders(seg_big, tol_mm=0.02)
        self.assertAlmostEqual(float(out_big.regions[ci].params["radius"]), 10.0 - 0.008, places=6)

        # Case B: noisy cylinder (<75% vertices on any single circumcircle) must NOT be snapped
        rng = np.random.default_rng(42)
        v_noisy = seg.vertices.copy()
        uv = np.unique(seg.faces[seg.regions[ci].face_indices])
        for vid in uv[: len(uv) // 2]:
            rad_xy = float(np.linalg.norm(v_noisy[vid, :2]))
            if rad_xy > 1.0:
                v_noisy[vid, :2] *= (rad_xy + float(rng.uniform(-0.003, 0.003))) / rad_xy
        noisy_regs = list(seg.regions)
        noisy_regs[ci] = replace(noisy_regs[ci], params=dict(noisy_regs[ci].params, radius=10.0 - 0.0015))
        seg_noisy = replace(seg, vertices=v_noisy, regions=noisy_regs)
        seg_noisy.populate_face_indices()
        out_noisy = _snap_circumcircle_cylinders(seg_noisy, tol_mm=0.02)
        self.assertAlmostEqual(float(out_noisy.regions[ci].params["radius"]), 10.0 - 0.0015, places=6)

    def test_fix1_and_fix2_rescue_chord_cut_cylinder_and_ablate(self):
        mesh = _build_chord_cut_cylinder_mesh(radius=10.0, height=20.0, n_seg=96, chord_dip_mm=0.0018)
        seg = segment_mesh(mesh, SegConfig(tolerance_mm=0.02))
        cfg = BuilderConfig(tolerance_mm=0.02)

        # With Fix 1 + Fix 2 enabled (default)
        with mock.patch.dict(
            os.environ,
            {"WAVE6_CIRCUMCIRCLE_SNAP_W25": "1", "WAVE6_OCCT_VGAP_RELIEF_W25": "1"},
        ):
            solid_on, rep_on = build_brep(seg, config=cfg)

        self.assertIsNotNone(solid_on)
        self.assertTrue(rep_on.is_valid)
        self.assertEqual(rep_on.free_edge_count, 0)
        self.assertEqual(rep_on.bspline_surface_count, 0)
        self.assertEqual(len(rep_on.analytic_regions_demoted), 0)
        self.assertGreaterEqual(rep_on.surface_types.get("Cylinder", 0), 1)
        self.assertIsNotNone(rep_on.stl_to_step_max_mm)
        self.assertIsNotNone(rep_on.step_to_stl_max_mm)
        self.assertLessEqual(float(rep_on.stl_to_step_max_mm), 0.015)
        self.assertLessEqual(float(rep_on.step_to_stl_max_mm), 0.015)

        # Ablation: both env toggles disabled -> still produces valid watertight solid
        with mock.patch.dict(
            os.environ,
            {"WAVE6_CIRCUMCIRCLE_SNAP_W25": "0", "WAVE6_OCCT_VGAP_RELIEF_W25": "0"},
        ):
            solid_off, rep_off = build_brep(seg, config=cfg)

        self.assertIsNotNone(solid_off)
        self.assertTrue(rep_off.is_valid)
        self.assertEqual(rep_off.free_edge_count, 0)
        # Fix 1 + Fix 2 ON must keep cylinder intact with <= faces and <= demotions than OFF
        self.assertLessEqual(rep_on.face_count, rep_off.face_count)
        self.assertLessEqual(len(rep_on.analytic_regions_demoted), len(rep_off.analytic_regions_demoted))

    def test_fix2_preserves_torus_guard_on_public_flange(self):
        from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
        from engine.synthetic_bench import _export_occt_shape_stl

        with tempfile.TemporaryDirectory() as td:
            cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 12.0, 20.0).Shape()
            fillet = BRepFilletAPI_MakeFillet(cyl)
            exp = TopExp_Explorer(cyl, TopAbs_EDGE)
            while exp.More():
                e = TopoDS.Edge_s(exp.Current())
                exp.Next()
                fillet.Add(2.5, e)
                break
            fillet.Build()
            flange_stl = _export_occt_shape_stl(
                fillet.Shape(), Path(td) / "filleted_cyl.stl", deflection=0.01, angle=0.14
            )
            mesh = trimesh.load(str(flange_stl), force="mesh")
            seg = segment_mesh(mesh, SegConfig(tolerance_mm=0.02))
            cfg = BuilderConfig(tolerance_mm=0.02, verify_bidirectional=False)

            with mock.patch.dict(
                os.environ,
                {"WAVE6_CIRCUMCIRCLE_SNAP_W25": "1", "WAVE6_OCCT_VGAP_RELIEF_W25": "1"},
            ):
                _, rep_on = build_brep(seg, config=cfg)
            with mock.patch.dict(
                os.environ,
                {"WAVE6_CIRCUMCIRCLE_SNAP_W25": "0", "WAVE6_OCCT_VGAP_RELIEF_W25": "0"},
            ):
                _, rep_off = build_brep(seg, config=cfg)

            self.assertTrue(rep_on.is_valid)
            self.assertEqual(rep_on.free_edge_count, 0)
            self.assertGreaterEqual(rep_on.surface_types.get("Torus", 0), 1)
            self.assertEqual(rep_on.surface_types.get("Torus", 0), rep_off.surface_types.get("Torus", 0))
            self.assertLessEqual(rep_on.face_count, rep_off.face_count)


if __name__ == "__main__":
    unittest.main()
