# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Unit tests for Pure-CPU DiffGlobFit v2 (FP64 analytical gradients, L-BFGS-B refinement & rollback)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.geometry_io import occt_available
from engine.solvers.wave6.diff_globfit_cpu import (
    _pack_region,
    _sd_and_jac_single,
    _unpack_region,
    refine_segmentation_cpu,
)


class TestDiffGlobFitCPU(unittest.TestCase):
    def test_01_analytical_jacobians_match_finite_diff_all_5_primitives(self):
        """Verify exact analytical FP64 Jacobian vs central finite differences (< 1e-6) for all 5 surface types."""
        rng = np.random.default_rng(2026)
        pts = rng.normal(loc=[2.0, -1.5, 3.0], scale=1.5, size=(12, 3))
        cent = pts.mean(axis=0)

        cases = [
            ("plane", {"origin": [1.0, -2.0, 2.5], "normal": [0.3, -0.5, 0.81240384]}),
            ("cylinder", {"origin": [1.5, -1.0, 2.0], "axis": [0.2, 0.3, 0.9327379], "radius": 4.2, "outward": True}),
            ("cone", {"apex": [0.0, 0.0, -5.0], "axis": [0.1, -0.2, 0.9746794], "half_angle": 0.35, "outward": False}),
            ("sphere", {"center": [1.2, -0.8, 2.7], "radius": 5.1, "outward": True}),
            (
                "torus",
                {
                    "center": [1.0, -1.0, 2.5],
                    "axis": [-0.15, 0.25, 0.9565563],
                    "major_radius": 6.5,
                    "minor_radius": 2.1,
                    "outward": True,
                },
            ),
        ]
        eps = 1e-6
        for kind, params in cases:
            theta0, _, aux = _pack_region(kind, params, cent)
            d0, jac = _sd_and_jac_single(kind, theta0, pts, aux)
            self.assertEqual(jac.shape, (len(pts), len(theta0)))
            fd = np.zeros_like(jac)
            for j in range(len(theta0)):
                tp = theta0.copy()
                tm = theta0.copy()
                tp[j] += eps
                tm[j] -= eps
                dp, _ = _sd_and_jac_single(kind, tp, pts, aux)
                dm, _ = _sd_and_jac_single(kind, tm, pts, aux)
                fd[:, j] = (dp - dm) / (2.0 * eps)
            max_err = float(np.max(np.abs(jac - fd)))
            self.assertLess(max_err, 1e-6, f"Jacobian mismatch on {kind}: max_err={max_err}")
            # Round-trip pack/unpack sanity
            unpacked = _unpack_region(kind, theta0, aux)
            self.assertIsInstance(unpacked, dict)

    def test_02_pure_cpu_lbfgs_refines_perturbed_cad_without_torch(self):
        """Verify DiffGlobFit CPU strictly lowers boundary RMS on a perturbed CAD solid with zero PyTorch."""
        if not occt_available():
            self.skipTest("OCCT not available")
        self.assertNotIn("torch", sys.modules)

        import tempfile
        from engine.solvers.wave6.v2_seg import SegConfig, segment_stl
        from engine.synthetic_bench import generate_public_benchmark_suite

        with tempfile.TemporaryDirectory() as td:
            stls = generate_public_benchmark_suite(Path(td))
            seg = segment_stl(stls[1], config=SegConfig(tolerance_mm=0.02))  # synth_02_flange_torus

            # Inject slight realistic parameter noise (~0.002 mm) into analytic regions
            rng = np.random.default_rng(7)
            for r in seg.regions:
                if r.kind == "plane":
                    o = np.asarray(r.params["origin"], dtype=np.float64)
                    n = np.asarray(r.params["normal"], dtype=np.float64)
                    r.params["origin"] = (o + rng.uniform(-0.002, 0.002) * n).tolist()
                elif r.kind == "cylinder":
                    r.params["radius"] = float(r.params["radius"]) + float(rng.uniform(-0.002, 0.002))

            seg_opt, audit = refine_segmentation_cpu(seg)
            self.assertEqual(audit["device"], "cpu_scipy_lbfgsb")
            self.assertGreater(audit["regions_total"], 0)
            self.assertGreater(audit["regions_improved_accepted"], 0)
            self.assertLess(audit["after_bnd"]["rms_mm"], audit["before_bnd"]["rms_mm"])
            self.assertLess(audit["wall_s"], 5.0)
            # Ensure torch was never imported
            self.assertNotIn("torch", sys.modules)


if __name__ == "__main__":
    unittest.main()
