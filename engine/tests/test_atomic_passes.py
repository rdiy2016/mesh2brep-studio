# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
L1 Micro-Fixture & L2 Feature-Routed Impact Regression Tests for AtomicPass Pipeline
====================================================================================
Verifies:
  1. Geometric feature fingerprinting (`has_torus`, `has_through_hole`, `has_cyl_plane_edge`).
  2. Per-pass `guard_matched` telemetry recorded cleanly into 知识谱系 (`BrepNode.metrics.pass_trace`).
  3. Transactional rollback safety when a buggy custom AtomicPass corrupts state and raises.
  4. External `.py` plugin hot-dropping a single pass via `register_passes(registry)`.
  5. L2 Feature-Routed Impact Regression (`impact_rerun`) re-running ONLY affected parts
     while skipping unaffected parts and reusing cached Stage 1 `SegNode`s!
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.analytic_reconstructor import build_analytic_step_with_occt
from engine.builtin_pipeline import StudioEngine
from engine.geometry_io import occt_available, read_stl_triangles
from engine.passes import create_default_registry
from engine.protocol import PassContext
from engine.synthetic_bench import generate_public_benchmark_suite


class _CrashingCustomPass:
    """Deliberately buggy pass that corrupts ctx.region_faces then raises to verify rollback!"""

    name = "pass_buggy_test"
    category = "custom"
    version = "0.0.1"
    priority = 55
    target_features = ("has_plane",)

    def guard(self, ctx: PassContext) -> bool:
        return "has_plane" in ctx.feature_tags

    def apply(self, ctx: PassContext) -> dict[str, Any]:
        # Corrupt state before crashing!
        ctx.region_faces.clear()
        ctx.region_status[0] = "corrupted"
        raise RuntimeError("simulated_pass_crash")


class TestAtomicPassPipeline(unittest.TestCase):
    @unittest.skipUnless(occt_available(), "Requires OCCT (OCP) runtime")
    def test_01_l1_transactional_rollback_isolates_buggy_pass(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            stls = generate_public_benchmark_suite(td_p / "stls")
            verts, norms = read_stl_triangles(stls[0])  # synth_01_boss_plate

            reg = create_default_registry(extra_passes=[_CrashingCustomPass()])
            step_out = td_p / "out.step"
            res = build_analytic_step_with_occt(verts, norms, step_out, pass_registry=reg)

            self.assertTrue(step_out.exists())
            self.assertEqual(res["free_edges"], 0)
            self.assertTrue(res["occt_valid"])
            self.assertEqual(res["analytic_regions"], 8)
            by_name = {p["pass_name"]: p for p in res["pass_trace"]}
            self.assertTrue(by_name["pass_buggy_test"]["guard_matched"])
            self.assertEqual(by_name["pass_buggy_test"]["rolled_back"], 1)
            self.assertIn("rolled_back_on_error", by_name["pass_buggy_test"]["notes"])
            self.assertFalse(by_name["pass_torus_faces"]["guard_matched"])
            self.assertIn("has_cyl_plane_edge", res["feature_tags"])
            self.assertNotIn("has_torus", res["feature_tags"])

    @unittest.skipUnless(occt_available(), "Requires OCCT (OCP) runtime")
    def test_02_l2_feature_routed_impact_rerun_and_external_register_passes(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Create a tiny external plugin adding ONE atomic pass via register_passes(registry)
            plugin_py = td_p / "custom_join_pass.py"
            plugin_py.write_text(
                """
class CustomThroughHoleAuditPass:
    name = "pass_custom_through_hole_audit"
    category = "boundary_join"
    version = "0.1.0"
    priority = 60
    target_features = ("has_through_hole",)

    def guard(self, ctx):
        return "has_through_hole" in ctx.feature_tags

    def apply(self, ctx):
        holes = [r for r in ctx.regions if r.get("type") == "cylinder" and int(r.get("outward_sign", 1)) < 0]
        return {"applied": len(holes), "rolled_back": 0, "notes": f"verified {len(holes)} through-hole(s)"}

def register_passes(registry):
    registry.register(CustomThroughHoleAuditPass())
""",
                encoding="utf-8",
            )

            eng = StudioEngine(td_p / "data", external_plugin=plugin_py)
            stls = generate_public_benchmark_suite(td_p / "stls")
            parts = {}
            for stl in stls:
                p = eng.ingest_stl(stl)
                eng.run_pipeline(p["part_id"], label="baseline")
                parts[p["display_name"]] = p["part_id"]

            # Verify registered passes include our custom hot-dropped pass with exact matched_count!
            specs = {sp["name"]: sp for sp in eng.list_registered_passes()}
            self.assertIn("pass_custom_through_hole_audit", specs)
            self.assertEqual(specs["pass_custom_through_hole_audit"]["matched_count"], 1)
            self.assertEqual(specs["pass_custom_through_hole_audit"]["matched_part_ids"], [parts["synth_03_l_bracket"]])
            self.assertEqual(specs["pass_torus_faces"]["matched_count"], 1)
            self.assertEqual(specs["pass_torus_faces"]["matched_part_ids"], [parts["synth_02_flange_torus"]])

            # L2 Impact Rerun for `pass_torus_faces`: MUST rerun ONLY synth_02 and skip synth_01 & synth_03!
            imp_torus = eng.impact_rerun(pass_name="pass_torus_faces")
            self.assertEqual(imp_torus["matched_count"], 1)
            self.assertEqual(imp_torus["skipped_count"], 2)
            self.assertEqual(imp_torus["results"][0]["display_name"], "synth_02_flange_torus")
            self.assertTrue(imp_torus["results"][0]["reused_seg"])
            self.assertTrue(imp_torus["results"][0]["after"]["passed"])

            # L2 Impact Rerun for `feature_tag="has_through_hole"`: MUST rerun ONLY synth_03!
            imp_hole = eng.impact_rerun(feature_tag="has_through_hole", dry_run=True)
            self.assertEqual(imp_hole["matched_count"], 1)
            self.assertEqual(imp_hole["matched_part_ids"], [parts["synth_03_l_bracket"]])


if __name__ == "__main__":
    unittest.main()
