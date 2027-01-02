# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Wave 22 Track E unit tests: pre-decimation gate, coupled far-corner rescue, polar-UV pcurve."""
from __future__ import annotations

import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
from OCP.BRep import BRep_Tool
from OCP.GeomAbs import GeomAbs_Cone
from OCP.gp import gp_Pnt

from engine.solvers.wave6.v2_brep import builder as bmod
from engine.solvers.wave6.v2_brep.geometry import build_occt_surface, signed_distance, surface_uv
from engine.solvers.wave6.v2_brep.passes import V2PassContext
from engine.solvers.wave6.v2_brep.passes.corner_prevert_v2_pass import _rescue_anchored
from engine.solvers.wave6.v2_seg.schema import RegionSpec, SegmentationResult


def _make_box_with_retained_dome() -> SegmentationResult:
    """Create a watertight synthetic mesh with one curved retained_facet patch."""
    import trimesh

    mesh = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    mesh = mesh.subdivide().subdivide()
    verts = mesh.vertices.astype(np.float64)
    faces = mesh.faces.astype(np.int32)
    tri_c = verts[faces].mean(axis=1)
    is_ret = tri_c[:, 2] > 4.99
    rids = np.where(is_ret, 1, 0).astype(np.int32)
    regions = [
        RegionSpec(
            region_id=0,
            kind="plane",
            params={"normal": [0.0, 0.0, -1.0], "origin": [0.0, 0.0, -5.0]},
            area_mm2=500.0,
            max_vertex_error_mm=0.0,
            max_interior_error_mm=0.0,
            rms_error_mm=0.0,
            max_normal_error_deg=0.0,
            face_count=int(np.sum(~is_ret)),
        ),
        RegionSpec(
            region_id=1,
            kind="retained_facet",
            params={},
            area_mm2=100.0,
            max_vertex_error_mm=0.0,
            max_interior_error_mm=0.0,
            rms_error_mm=0.0,
            max_normal_error_deg=0.0,
            face_count=int(np.sum(is_ret)),
        ),
    ]
    seg = SegmentationResult(
        schema_version="2.0",
        source_path="synthetic.stl",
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
    return seg


class TestSkipPredecimateGate(unittest.TestCase):
    def test_analytic_mode_always_runs_predecimate(self):
        seg = _make_box_with_retained_dome()
        for val in ("0", "1"):
            with patch.dict(os.environ, {"WAVE6_BSPLINE_SKIP_PREDECIMATE": val}):
                with patch.object(bmod, "_decimate_retained_interiors", wraps=bmod._decimate_retained_interiors) as mock_dec:
                    with patch.object(bmod, "_build_via_cell_partition", return_value=None):
                        with patch.object(bmod, "_build_hybrid_once", return_value=(None, set(), set(), {})):
                            cfg = bmod.BuilderConfig(
                                use_cell_partition=False,
                                allow_bspline_freeform=False,
                                max_demotion_rounds=0,
                                verify_bidirectional=False,
                            )
                            bmod.build_brep(seg, config=cfg)
                    self.assertEqual(mock_dec.call_count, 1, f"analytic mode must call predecimate for ENV={val}")

    def test_bspline_mode_skips_predecimate_only_when_env_on(self):
        seg = _make_box_with_retained_dome()
        for val, expected_calls in (("0", 1), ("1", 0)):
            with patch.dict(os.environ, {"WAVE6_BSPLINE_SKIP_PREDECIMATE": val}):
                with patch.object(bmod, "_decimate_retained_interiors", wraps=bmod._decimate_retained_interiors) as mock_dec:
                    with patch.object(bmod, "_build_hybrid_once", return_value=(None, set(), set(), {})):
                        cfg = bmod.BuilderConfig(
                            use_cell_partition=False,
                            allow_bspline_freeform=True,
                            max_demotion_rounds=0,
                            verify_bidirectional=False,
                        )
                        bmod.build_brep(seg, config=cfg)
                self.assertEqual(mock_dec.call_count, expected_calls, f"ENV={val}")

    def test_collapse_micro_edges_remains_active_in_bspline_mode(self):
        seg = _make_box_with_retained_dome()
        with patch.dict(os.environ, {"WAVE6_BSPLINE_SKIP_PREDECIMATE": "1"}):
            with patch.object(bmod, "_collapse_micro_edges", wraps=bmod._collapse_micro_edges) as mock_col:
                with patch.object(bmod, "_build_hybrid_once", return_value=(None, set(), set(), {})):
                    cfg = bmod.BuilderConfig(
                        use_cell_partition=False,
                        allow_bspline_freeform=True,
                        max_demotion_rounds=0,
                        verify_bidirectional=False,
                    )
                    bmod.build_brep(seg, config=cfg)
            self.assertEqual(mock_col.call_count, 1)


class TestCoupledFarCornerRescue(unittest.TestCase):
    @staticmethod
    def _build_fixture(pin_as_cap: bool = False):
        # Construct a 4-vertex plane r=0 tilted so pinning far 4-surface corner v=2
        # at a slightly shifted rim_seed forces r=0 past fit=0.005, whereas releasing
        # v=2 (ordinary rim_seed, not cap_root) permits an exact 4-surface solution.
        # Planes r=0 (z=0 tilted) and r=1 (x=1) meet cylinders r=2 (along y at x=0) and
        # r=3 (along y at x=1) so v=2 has 4 incident surfaces: (0, 1, 2, 3).
        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]], dtype=np.int32)

        def _u(rid, kind, params, loop, fidx, area):
            return SimpleNamespace(
                orig_region_id=rid,
                kind=kind,
                params=params,
                bundle=None,
                outer_loop=loop,
                hole_loops=[],
                face_indices=np.asarray(fidx, dtype=np.int32),
                area_mm2=area,
            )

        # Plane 0: slightly tilted (+0.0022 rad around x)
        n0 = np.array([0.0, 0.0022, 1.0])
        n0 /= np.linalg.norm(n0)
        p0 = {"normal": n0.tolist(), "origin": [0.5, 0.5, 0.0]}
        # Plane 1: vertical x=1 (shared with plane 0 along edge (1, 2))
        p1 = {"normal": [1.0, 0.0, 0.0], "origin": [1.0, 0.5, 0.5]}
        # Cylinder 2: tangent at y=1, z=0 -> axis along x, center (0, 1, -1), radius 1
        c2 = {"axis": [1.0, 0.0, 0.0], "origin": [0.0, 1.0, -1.0], "radius": 1.0, "outward": True}
        # Cylinder 3: axis along z, center (2, 1, 0), radius 1 -> meets (1,1,0)
        c3 = {"axis": [0.0, 0.0, 1.0], "origin": [2.0, 1.0, 0.0], "radius": 1.0, "outward": False}
        # Plane 4: vertical x=0
        p4 = {"normal": [-1.0, 0.0, 0.0], "origin": [0.0, 0.5, 0.5]}
        # Plane 5: vertical y=0
        p5 = {"normal": [0.0, -1.0, 0.0], "origin": [0.5, 0.0, 0.5]}

        units = [
            _u(0, "plane", p0, [0, 1, 2, 3], [0, 1], 1.0),
            _u(1, "plane", p1, [1, 4, 5, 2], [2, 3], 1.0),
            _u(2, "cylinder", c2, [], [0, 1], 1.0),
            _u(3, "cylinder", c3, [], [0, 1], 1.0),
            _u(4, "plane", p4, [], [0, 1], 1.0),
            _u(5, "plane", p5, [], [0, 1], 1.0),
        ]
        patches = {u.orig_region_id: u for u in units}
        counts = {u.orig_region_id: 1 for u in units}
        regions = [
            SimpleNamespace(kind=u.kind, face_indices=u.face_indices, face_count=len(u.face_indices))
            for u in units
        ]
        seg = SimpleNamespace(
            vertices=verts,
            faces=faces,
            regions=regions,
            tolerance_mm=0.02,
            fit_budget_mm=0.01,
        )
        # v=0: (0,4,5), v=1: (0,1,5,3) 4-surface conflict with cylinder,
        # v=2: (0,1,2,3) 4-surface far corner shifted by -0.0058 in z (forces single-plane
        # hinge past fit=0.005 when pinned!), v=3: (0,2,4)
        # Cylinder 3 passes through (1,0,0) and (1,1,0) along y axis? No, axis along z at (2, 0.5, 0) radius sqrt(1.25)!
        c3["axis"] = [0.0, 0.0, 1.0]
        c3["origin"] = [2.0, 0.5, 0.0]
        c3["radius"] = float(math.sqrt(1.25))
        v_rids_map = {
            0: (0, 4, 5),
            1: (0, 1, 5, 3),
            2: (0, 1, 2, 3),
            3: (0, 2, 4),
            4: (1, 5),
            5: (1, 2, 3),
        }
        region_bverts = {
            0: {0, 1, 2, 3},
            1: {1, 2, 4, 5},
            2: {2, 3, 5},
            3: {1, 2, 5},
            4: {0, 3},
            5: {0, 1, 4},
        }
        vert_units = {v: tuple(r for r in rs) for v, rs in v_rids_map.items()}
        seed_v2 = np.array([1.0, 1.0, -0.0058], dtype=np.float64)
        rim_seeds = {} if pin_as_cap else {2: seed_v2}
        cap_roots = {(0, 1): {2: seed_v2}} if pin_as_cap else {}
        ctx = V2PassContext(
            cfg=bmod.BuilderConfig(),
            phase="pre_build_resolve",
            seg=seg,
            source=seg,
            units=units,
            region_bverts=region_bverts,
            v_rids_map=v_rids_map,
            vert_conflicts={1: 0.002},
            retained_verts=set(),
            rim_seeds=rim_seeds,
            cap_roots=cap_roots,
            vert_units=vert_units,
        )
        return ctx, patches, counts

    def test_env_toggle_and_cap_root_safety(self):
        # With env=0, pinned 4-surface rim_seed v=2 blocks rescue
        ctx_off, patches_off, counts_off = self._build_fixture(pin_as_cap=False)
        with patch.dict(os.environ, {"WAVE6_COUPLED_PAIR_W22": "0"}):
            res_off = _rescue_anchored(ctx_off, patches_off, counts_off, {})
        self.assertEqual(res_off, 0)

        # With env=1, releasing non-cap_root rim_seed v=2 rescues plane 0 within move/fit/area
        ctx_on, patches_on, counts_on = self._build_fixture(pin_as_cap=False)
        with patch.dict(os.environ, {"WAVE6_COUPLED_PAIR_W22": "1"}):
            res_on = _rescue_anchored(ctx_on, patches_on, counts_on, {})
        self.assertGreaterEqual(res_on, 1)
        self.assertTrue(ctx_on.changed)
        # Verify exact incidence on moved v=2 across all 4 surfaces
        q2 = ctx_on.rim_seeds[2]
        for rid in ctx_on.v_rids_map[2]:
            u = patches_on[rid]
            self.assertLess(abs(float(signed_distance(u.kind, u.params, q2))), 1e-9)

        # cap_roots vertices MUST NEVER be unpinned even when env=1
        ctx_cap, patches_cap, counts_cap = self._build_fixture(pin_as_cap=True)
        with patch.dict(os.environ, {"WAVE6_COUPLED_PAIR_W22": "1"}):
            res_cap = _rescue_anchored(ctx_cap, patches_cap, counts_cap, {})
        self.assertEqual(res_cap, 0)


class TestConePolarUVPCurve(unittest.TestCase):
    def test_oblique_cone_chord_midpoint_linear_uv_vs_strip_pcurve(self):
        # Mirror the polar-UV mismatch class: on a cone where rho shifts from r0 to r1
        # over a small angle dtheta, true 3D chord midpoint stays within 2e-3 mm of the cone
        # while straight linear interpolation in (u, v) drifts tangentially past 2e-3 mm.
        params = {
            "apex": [0.0, 0.0, 0.0],
            "axis": [0.0, 0.0, 1.0],
            "half_angle": 0.75,
            "outward": True,
        }
        tan_a = math.tan(0.75)
        z0, z1 = 5.15, 4.35
        r0, r1 = z0 * tan_a, z1 * tan_a
        th0, th1 = 0.0, math.radians(4.0)
        pa = np.array([r0 * math.cos(th0), r0 * math.sin(th0), z0])
        pb = np.array([r1 * math.cos(th1), r1 * math.sin(th1), z1])
        pm = 0.5 * (pa + pb)
        surf_sag = abs(float(signed_distance("cone", params, pm)))
        self.assertLess(surf_sag, 2.0e-3)

        pts = np.vstack([pa, pb, pm, [r0, 0.0, z0 + 0.1]])
        bundle = build_occt_surface("cone", params, pts)
        self.assertEqual(bundle.kind, "cone")
        uva = surface_uv(bundle, pa)
        uvb = surface_uv(bundle, pb, u_ref=float(uva[0]), v_ref=float(uva[1]))
        uv_mid = 0.5 * (uva + uvb)
        dm_lin = float(bundle.surface.Value(float(uv_mid[0]), float(uv_mid[1])).Distance(gp_Pnt(*pm)))
        self.assertGreater(dm_lin, 2.0e-3, "test geometry should trigger polar-UV drift")

        # Use 8 segments (same as _strip_pcurve) along exact 3D line -> strictly within 2e-3 mm
        nodes = [uva]
        edge = pb - pa
        for i in range(1, 8):
            t = i / 8.0
            hint = uva + t * (uvb - uva)
            nodes.append(surface_uv(bundle, pa + t * edge, u_ref=float(hint[0]), v_ref=float(hint[1])))
        nodes.append(uvb)
        max_err = 0.0
        for j in range(1, 32):
            k, r = divmod(j, 4)
            p = pa + (j / 32.0) * edge
            q = nodes[k] + (r * 0.25) * (nodes[k + 1] - nodes[k])
            max_err = max(max_err, float(bundle.surface.Value(float(q[0]), float(q[1])).Distance(gp_Pnt(*p))))
        self.assertLess(max_err, 2.0e-3)
        self.assertLess(max_err, dm_lin * 0.25)


if __name__ == "__main__":
    unittest.main()
