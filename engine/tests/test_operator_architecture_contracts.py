# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Automated architecture contract tests enforcing docs/OPERATOR_ARCHITECTURE_SPEC.md."""

from __future__ import annotations

import os
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
import trimesh

from engine.solvers.wave6.v2_brep import RegularizerConfig, regularize
from engine.solvers.wave6.v2_brep.builder import (
    _collapse_micro_edges,
    _merge_coaxial_adjacent_cylinders,
    _merge_coplanar_adjacent_planes,
    _snap_circumcircle_cylinders,
)
from engine.solvers.wave6.v2_brep.passes import create_default_v2_registry
from engine.solvers.wave6.v2_seg.passes import (
    SmoothCCCompletenessPass,
    create_default_seg_registry,
)
from engine.solvers.wave6.v2_seg.segmenter import SegConfig, segment_mesh


def _build_helicoid_slab_mesh(
    *,
    r_in: float = 10.0,
    r_out: float = 12.0,
    z_bot: float = 0.0,
    z_top_base: float = 6.0,
    twist_z: float = 4.0,
    theta_span_deg: float = 70.0,
    n_theta: int = 24,
    n_rad: int = 4,
) -> trimesh.Trimesh:
    """Build a watertight solid sector whose top face is a non-elementary right helicoid (K < 0).

    The inner/outer vertical walls are exact cylinders, side walls and bottom are exact planes,
    and the top face z(theta) = z_top_base + twist_z * (theta / span) is a saddle helicoid bounded
    by sharp ~90 deg edges against all 4 adjacent walls.
    """
    thetas = np.linspace(0.0, np.radians(theta_span_deg), n_theta + 1)
    rs = np.linspace(r_in, r_out, n_rad + 1)
    verts: list[list[float]] = []

    def grid_idx(layer: int, ir: int, it: int) -> int:
        return layer * ((n_rad + 1) * (n_theta + 1)) + ir * (n_theta + 1) + it

    # Layer 0 = bottom plane (z = z_bot), Layer 1 = top helicoid (z = z_top_base + twist_z * t)
    for layer in (0, 1):
        for r in rs:
            for it, th in enumerate(thetas):
                z = z_bot if layer == 0 else z_top_base + twist_z * (it / n_theta)
                verts.append([r * float(np.cos(th)), r * float(np.sin(th)), z])

    faces: list[list[int]] = []
    # Top helicoid (+Z outward) & bottom plane (-Z outward)
    for ir in range(n_rad):
        for it in range(n_theta):
            a = grid_idx(1, ir, it)
            b = grid_idx(1, ir + 1, it)
            c = grid_idx(1, ir + 1, it + 1)
            d = grid_idx(1, ir, it + 1)
            faces.append([a, b, c])
            faces.append([a, c, d])
            ab = grid_idx(0, ir, it)
            bb = grid_idx(0, ir + 1, it)
            cb = grid_idx(0, ir + 1, it + 1)
            db = grid_idx(0, ir, it + 1)
            faces.append([ab, cb, bb])
            faces.append([ab, db, cb])
    # Outer cylinder (ir = n_rad, outward +r) & inner cylinder (ir = 0, outward -r)
    for it in range(n_theta):
        # Outer
        a, b = grid_idx(0, n_rad, it), grid_idx(0, n_rad, it + 1)
        c, d = grid_idx(1, n_rad, it + 1), grid_idx(1, n_rad, it)
        faces.append([a, b, c])
        faces.append([a, c, d])
        # Inner
        a, b = grid_idx(0, 0, it + 1), grid_idx(0, 0, it)
        c, d = grid_idx(1, 0, it), grid_idx(1, 0, it + 1)
        faces.append([a, b, c])
        faces.append([a, c, d])
    # Two radial end planes (it = 0 and it = n_theta)
    for ir in range(n_rad):
        # Start wall (it = 0, outward -theta)
        a, b = grid_idx(0, ir + 1, 0), grid_idx(0, ir, 0)
        c, d = grid_idx(1, ir, 0), grid_idx(1, ir + 1, 0)
        faces.append([a, b, c])
        faces.append([a, c, d])
        # End wall (it = n_theta, outward +theta)
        a, b = grid_idx(0, ir, n_theta), grid_idx(0, ir + 1, n_theta)
        c, d = grid_idx(1, ir + 1, n_theta), grid_idx(1, ir, n_theta)
        faces.append([a, b, c])
        faces.append([a, c, d])

    mesh = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int32), process=False)
    assert mesh.is_watertight, "Synthetic helicoid slab must be watertight"
    return mesh


class TestOperatorArchitectureContracts(unittest.TestCase):
    def test_01_all_registered_seg_and_v2_passes_obey_spec_metadata_contract(self):
        seg_reg = create_default_seg_registry()
        seg_specs = seg_reg.list_specs()
        self.assertGreaterEqual(len(seg_specs), 10)
        seg_names = [s["name"] for s in seg_specs]
        self.assertEqual(len(seg_names), len(set(seg_names)), "Duplicate Stage 1 pass names found")
        self.assertIn(SmoothCCCompletenessPass.name, seg_names)
        for sp in seg_specs:
            self.assertTrue(sp["name"], "Pass missing name")
            self.assertTrue(sp["phase"], f"{sp['name']} missing phase")
            self.assertTrue(sp["version"], f"{sp['name']} missing version")
            self.assertIsInstance(sp["priority"], int)

        v2_reg = create_default_v2_registry()
        v2_specs = v2_reg.list_specs()
        self.assertGreaterEqual(len(v2_specs), 5)
        v2_names = [s["name"] for s in v2_specs]
        self.assertEqual(len(v2_names), len(set(v2_names)), "Duplicate Stage 2 pass names found")
        for sp in v2_specs:
            self.assertTrue(sp["name"], "Pass missing name")
            self.assertTrue(sp["phase"], f"{sp['name']} missing phase")
            self.assertTrue(sp["version"], f"{sp['name']} missing version")
            self.assertIsInstance(sp["priority"], int)

    def test_02_metadata_immutability_across_intermediate_stage2_transforms(self):
        box = trimesh.creation.box(extents=[16.0, 16.0, 16.0]).subdivide()
        seg = segment_mesh(box, SegConfig(tolerance_mm=0.02))
        seg.populate_face_indices()
        new_regs = list(seg.regions)
        new_regs[0] = replace(
            new_regs[0],
            kind="retained_facet",
            params={"is_helical_thread": True, "non_elementary": True, "custom_tag": "preserve_me"},
        )
        tagged = replace(seg, regions=new_regs)

        reg_seg, _ = regularize(tagged, config=RegularizerConfig())
        for name, cur in (
            ("regularize", reg_seg),
            ("_collapse_micro_edges", _collapse_micro_edges(reg_seg, 6e-4, 4e-4)),
            ("_merge_coplanar_adjacent_planes", _merge_coplanar_adjacent_planes(reg_seg)),
            ("_merge_coaxial_adjacent_cylinders", _merge_coaxial_adjacent_cylinders(reg_seg, 0.02)),
            ("_snap_circumcircle_cylinders", _snap_circumcircle_cylinders(reg_seg, 0.02)),
        ):
            ret_regs = [r for r in cur.regions if r.kind == "retained_facet"]
            self.assertGreaterEqual(len(ret_regs), 1, f"{name} lost retained_facet region")
            self.assertTrue(ret_regs[0].params.get("is_helical_thread"), f"{name} stripped is_helical_thread")
            self.assertTrue(ret_regs[0].params.get("non_elementary"), f"{name} stripped non_elementary")
            self.assertEqual(ret_regs[0].params.get("custom_tag"), "preserve_me", f"{name} stripped custom_tag")

    def test_03_smooth_cc_completeness_rolls_back_helicoid_scraps_so3_invariant(self):
        # Rotate & scale helicoid slab to verify SO(3) + scale invariance
        mesh = _build_helicoid_slab_mesh(r_in=10.0, r_out=12.0, twist_z=4.5, n_theta=28, n_rad=4)
        ang_x, ang_y = 0.52, -0.37
        rx = np.array([[1, 0, 0], [0, np.cos(ang_x), -np.sin(ang_x)], [0, np.sin(ang_x), np.cos(ang_x)]])
        ry = np.array([[np.cos(ang_y), 0, np.sin(ang_y)], [0, 1, 0], [-np.sin(ang_y), 0, np.cos(ang_y)]])
        rot = ry @ rx
        mesh_rot = trimesh.Trimesh(vertices=(mesh.vertices @ rot.T) * 1.35 + np.array([12.0, -7.0, 3.0]), faces=mesh.faces, process=False)

        with mock.patch.dict(os.environ, {"WAVE6_SEG_SMOOTH_CC_COMPLETENESS": "1"}):
            seg_on = segment_mesh(mesh_rot, SegConfig(tolerance_mm=0.02))

        # Top helicoid must be unified as ONE clean non_elementary retained_facet region (no tiny fake planes/cones!)
        ret_regs = [r for r in seg_on.regions if r.kind == "retained_facet"]
        self.assertEqual(len(ret_regs), 1, f"Expected 1 unified helicoid non_elementary region, got {len(ret_regs)}")
        self.assertTrue(ret_regs[0].params.get("non_elementary"))
        # The 3 planar walls (bottom + 2 ends) + 2 cylinders (inner + outer) = 5 analytic regions, zero micro-scraps!
        analytic_regs = [r for r in seg_on.regions if r.kind != "retained_facet"]
        self.assertTrue(all(r.face_count >= 8 for r in analytic_regs), f"Found tiny analytic scraps: {[(r.kind, r.face_count) for r in analytic_regs]}")

        # Ablation toggle must disable the pass cleanly
        with mock.patch.dict(os.environ, {"WAVE6_SEG_DISABLED_PASSES": SmoothCCCompletenessPass.name}):
            reg_disabled = create_default_seg_registry()
            self.assertNotIn(SmoothCCCompletenessPass.name, [s["name"] for s in reg_disabled.list_specs()])

    def test_04_pipeline_emits_timeline_json_and_honors_disabled_passes_option(self):
        import json
        import tempfile
        from pathlib import Path
        from engine.builtin_pipeline import StudioEngine
        from engine.synthetic_bench import generate_public_benchmark_suite

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = StudioEngine(root / "data")
            stls = generate_public_benchmark_suite(root / "stls")
            part = eng.ingest_stl(stls[0])
            res = eng.run_pipeline(
                part["part_id"],
                stages=["seg", "brep", "verify"],
                options={"disabled_passes": ["seg_smooth_cc_completeness"]},
            )
            self.assertTrue(res["verify_node"]["passed"])
            tl_path = Path(res["brep_node"]["metrics"].get("timeline_path") or "")
            self.assertTrue(tl_path.is_file(), "Expected unified pipeline_timeline.json to be written")
            tl = json.loads(tl_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(tl.get("steps") or []), 4)
            self.assertIn("seg_smooth_cc_completeness", tl.get("disabled_passes") or [])
            seg_pass_names = [p.get("pass_name") for p in (res["seg_node"]["metrics"].get("pass_trace") or [])]
            self.assertNotIn("seg_smooth_cc_completeness", seg_pass_names)


if __name__ == "__main__":
    unittest.main()
