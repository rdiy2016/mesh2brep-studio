# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Unit tests for Plan A conformal helical thread bypass & Stage 2->3 inspect cache."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from engine.builtin_pipeline import StudioEngine
from engine.solvers.wave6.v2_seg.passes import HelicalThreadBypassPass, create_default_seg_registry
from engine.solvers.wave6.v2_seg.passes.helical_thread_bypass_pass import _detect_helical_thread_cc
from engine.solvers.wave6.v2_seg.segmenter import extract_mesh_features
from engine.synthetic_bench import generate_public_benchmark_suite


def _build_helical_tube_mesh(
    *,
    helical: bool = True,
    turns: float = 4.0,
    n_theta: int = 48,
    n_z: int = 48,
    r0: float = 15.0,
    amp: float = 0.75,
    pitch: float = 2.0,
    rot_matrix: np.ndarray | None = None,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a smooth closed-ring tubular surface: helical thread if helical=True, else axisymmetric grooves."""
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    zs = np.linspace(0.0, turns * pitch, n_z)
    verts = []
    for iz, z in enumerate(zs):
        for it, th in enumerate(thetas):
            phase = (2.0 * np.pi / pitch) * z - (th if helical else 0.0)
            r = r0 + amp * np.sin(phase)
            verts.append([r * np.cos(th), r * np.sin(th), z])
    v = np.asarray(verts, dtype=np.float64) * scale
    if rot_matrix is not None:
        v = v @ rot_matrix.T
    faces = []
    for iz in range(n_z - 1):
        row0 = iz * n_theta
        row1 = (iz + 1) * n_theta
        for it in range(n_theta):
            it2 = (it + 1) % n_theta
            a, b = row0 + it, row0 + it2
            c, d = row1 + it, row1 + it2
            faces.append([a, b, d])
            faces.append([a, d, c])
    return v, np.asarray(faces, dtype=np.int32)


class TestHelicalThreadBypass(unittest.TestCase):
    def test_detects_helical_thread_so3_and_scale_invariant(self):
        # Arbitrary SO(3) rotation + 2.5x scale
        ang = 0.73
        rx = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
        ry = np.array([[np.cos(0.41), 0, np.sin(0.41)], [0, 1, 0], [-np.sin(0.41), 0, np.cos(0.41)]])
        R = ry @ rx
        v, f = _build_helical_tube_mesh(helical=True, turns=4.0, rot_matrix=R, scale=2.5)
        feat = extract_mesh_features(v, f)
        all_idx = np.arange(len(f), dtype=np.int32)
        info = _detect_helical_thread_cc(feat, all_idx)
        self.assertIsNotNone(info, "Expected multi-turn helical thread to be detected under SO(3)+scale")
        self.assertTrue(info["is_helical_thread"])
        self.assertGreaterEqual(info["thread_turns"], 2.0)

    def test_rejects_axisymmetric_concentric_grooves(self):
        v, f = _build_helical_tube_mesh(helical=False, turns=4.0)
        feat = extract_mesh_features(v, f)
        all_idx = np.arange(len(f), dtype=np.int32)
        info = _detect_helical_thread_cc(feat, all_idx)
        self.assertIsNone(info, "Axisymmetric concentric grooves must NOT be misclassified as helical thread")

    def test_ablation_switch_and_registry_registration(self):
        reg = create_default_seg_registry()
        names = [sp["name"] for sp in reg.list_specs()]
        self.assertIn(HelicalThreadBypassPass.name, names)

        old = os.environ.get("WAVE6_SEG_THREAD_BYPASS")
        try:
            os.environ["WAVE6_SEG_THREAD_BYPASS"] = "0"
            p = HelicalThreadBypassPass()

            class _DummyCtx:
                remaining_ccs = [np.arange(500, dtype=np.int32)]

            self.assertFalse(p.guard(_DummyCtx()))
        finally:
            if old is None:
                os.environ.pop("WAVE6_SEG_THREAD_BYPASS", None)
            else:
                os.environ["WAVE6_SEG_THREAD_BYPASS"] = old

    def test_stage3_reuses_stage2_step_inspect_without_duplicate_occt_read(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = StudioEngine(root / "data")
            stls = generate_public_benchmark_suite(root / "stls")
            part = eng.ingest_stl(stls[0])

            import engine.builtin_pipeline as bp

            with mock.patch.object(bp, "inspect_step_with_occt", wraps=bp.inspect_step_with_occt) as spy:
                res = eng.run_pipeline(part["part_id"], stages=["seg", "brep", "verify"])
                self.assertTrue(res["verify_node"]["passed"])
                # Stage 2 inspects once; Stage 3 must reuse the cached inspection rather than reading STEP twice!
                self.assertEqual(spy.call_count, 1)


if __name__ == "__main__":
    unittest.main()
