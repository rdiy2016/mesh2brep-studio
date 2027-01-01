"""Synthetic regressions for near-horn rings and short curved trim seams."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from engine.geometry_io import inspect_step_with_occt, occt_available
from engine.solvers.wave6.diff_globfit_cpu import (
    _optimize_single_region, _pack_region, _unpack_region, validate_updated_param,
)


def _ring_fit(scale, rotation):
    # Only the outer belt is observed. Its best unconstrained fit lies
    # between the old absolute gap floor and the export ratio floor.
    u, v = np.meshgrid(np.linspace(-np.pi, np.pi, 31), np.linspace(-1.2, 1.2, 17))
    rho = 1.0005 + np.cos(v)
    pts = np.stack((rho*np.cos(u), rho*np.sin(u), np.sin(v)), axis=-1).reshape(-1, 3)
    pts = scale * (pts @ rotation.T)
    params = dict(center=[0., 0., 0.], axis=rotation[:, 2].tolist(),
                  major_radius=1.01*scale, minor_radius=.99*scale, outward=True)
    theta, bounds, aux = _pack_region("torus", params, pts.mean(axis=0))
    result = _optimize_single_region("torus", theta, bounds, aux, pts,
                                     np.full(len(pts), 1./len(pts)), None, None, 1, max_iter=200)
    return _unpack_region("torus", result, aux)


class TestRingClearance(unittest.TestCase):
    def test_ratio_guard_and_ablation(self):
        with patch.dict(os.environ, WAVE6_TORUS_SPINDLE_FIX="0"):
            old = _ring_fit(1., np.eye(3))
            self.assertTrue(validate_updated_param("torus", old))
            self.assertLessEqual(old["major_radius"], 1.001*old["minor_radius"])
        with patch.dict(os.environ, WAVE6_TORUS_SPINDLE_FIX="1"):
            self.assertFalse(validate_updated_param("torus", old))
            for scale in (.5, 1., 4.):
                for rot in (np.eye(3), Rotation.from_rotvec([.4, -.71, 1.2]).as_matrix()):
                    p = _ring_fit(scale, rot)
                    self.assertTrue(validate_updated_param("torus", p))
                    self.assertGreater(p["major_radius"], 1.001*p["minor_radius"])
                    self.assertAlmostEqual((p["major_radius"] - p["minor_radius"])/scale,
                                           .002*.99, places=6)

    @unittest.skipUnless(occt_available(), "requires OCCT")
    def test_joint_fit_rolls_back_both_sides_at_export_floor(self):
        from engine.solvers.wave6.v2_brep import regularizer as reg
        from engine.solvers.wave6.v2_seg.schema import RegionSpec, SegmentationResult

        ring = dict(center=[0., 0., 0.], axis=[0., 0., 1.], major_radius=1.002,
                    minor_radius=1., outward=True)
        other = dict(ring, center=[0., 0., 4.])
        tri = np.array([[2.002, 0., 0.], [2.002, .04, 0.], [2.002, 0., .04]])
        regions = [RegionSpec(i, "torus", p, .0008, 0., 0., 0., 0., 1)
                   for i, p in enumerate((ring, other))]
        seg = SegmentationResult("v2.0", "", "", .02, .01, np.vstack((tri, tri+[0., 0., 4.])),
                                 np.arange(6).reshape(2, 3), np.arange(2), np.empty((0, 2), int),
                                 regions, [])
        # Both updates fit the mesh. The relation as a whole must be
        # discarded if even one member hits the builder's inclusive guard.
        rel = reg.GeometricRelation(0, "PARALLEL", (0, 1), 80, 0.)
        trial = {0: dict(ring, major_radius=1.001), 1: dict(other, minor_radius=.999)}
        with patch.object(reg, "_detect_relations", return_value=[rel]), \
                patch.object(reg, "_filter_conflicts", side_effect=lambda *args: ([rel], [])), \
                patch.object(reg, "_solve_coupled_nlls", return_value=(trial, 0.)):
            for flag in ("0", "1"):
                with patch.dict(os.environ, WAVE6_TORUS_SPINDLE_FIX=flag):
                    result, audit = reg.regularize(seg)
                expected = [ring, other] if flag == "1" else list(trial.values())
                self.assertEqual([r.params for r in result.regions], expected)
                self.assertEqual(audit.relations_reverted, int(flag))
                self.assertEqual([r.params for r in seg.regions], [ring, other])

    @unittest.skipUnless(occt_available(), "requires OCCT")
    def test_analytic_step_round_trip(self):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
        from engine.solvers.wave6.occt_utils import write_step

        with patch.dict(os.environ, WAVE6_TORUS_SPINDLE_FIX="1"), tempfile.TemporaryDirectory() as td:
            p = _ring_fit(1., np.eye(3))
            shape = BRepPrimAPI_MakeTorus(p["major_radius"], p["minor_radius"]).Shape()
            path = Path(td) / "ring.step"
            write_step(shape, str(path))
            metrics = inspect_step_with_occt(path, Path(td) / "ring.mesh.json", deflection=.01)["metrics"]
            self.assertTrue(metrics["occt_valid"])
            self.assertEqual(metrics["free_edges"], 0)
            self.assertGreater(metrics["surface_counts"]["torus"], 0)
            self.assertEqual(metrics["forbidden_splines"], 0)


@unittest.skipUnless(occt_available(), "requires OCCT")
class TestSeamRescue(unittest.TestCase):
    @staticmethod
    def _fixture(rotation, scale, offset=.0006, arc=.04):
        from types import SimpleNamespace
        from engine.solvers.wave6.v2_brep.passes import V2PassContext
        from engine.solvers.wave6.v2_brep.passes.corner_prevert_v2_pass import CornerPrevertV2Pass

        # Two cone sectors share a generator. A small normal fit error
        # puts the unconstrained intersection outside the junction budget.
        pts = [[t, 0., t] for t in (1., 1.5, 2.)]
        axes = [np.eye(3), Rotation.from_rotvec(.03*np.array([1., 0., 1.])).as_matrix()]
        for a, angle in zip(axes, (-arc, arc)):
            pts.extend(a @ [t*np.cos(angle), t*np.sin(angle), t] for t in (1., 2.))
        verts = scale * (np.array(pts) @ rotation.T)
        faces = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [1, 0, 5], [6, 1, 5], [2, 1, 6]])
        regions = []
        units = []
        for i, a in enumerate(axes):
            normal = rotation @ a @ np.array([1., 0., -1.]) / np.sqrt(2.)
            params = dict(apex=((1-2*i)*offset*scale*normal).tolist(),
                          axis=(rotation @ a[:, 2]).tolist(), half_angle=np.pi/4, outward=True)
            regions.append(SimpleNamespace(face_indices=np.arange(3*i, 3*i+3)))
            units.append(SimpleNamespace(kind="cone", orig_region_id=i, params=params, bundle=None,
                                         outer_loop=[0, 1, 2, 4+2*i, 3+2*i], hole_loops=[]))
        for i, loop in enumerate(([0, 3, 5], [2, 4, 6])):
            cyl = dict(origin=[0., 0., 0.], axis=rotation[:, 2].tolist(),
                       radius=scale*(i+1), outward=True)
            units.append(SimpleNamespace(kind="cylinder", orig_region_id=2+i, params=cyl,
                                         bundle=None, outer_loop=loop, hole_loops=[]))
        seg = SimpleNamespace(vertices=verts, faces=faces, regions=regions,
                              tolerance_mm=.02*scale, fit_budget_mm=.01*scale)
        inc = {0: (0, 1, 2), 1: (0, 1), 2: (0, 1, 3), 3: (0, 2), 4: (0, 3), 5: (1, 2), 6: (1, 3)}
        ctx = V2PassContext("pre_build_resolve", seg, seg, None,
                            feature_tags=["has_cylinder", "has_cone", "has_cyl_cone_edge"],
                            units=units, v_rids_map=inc, vert_units={v: set(rs) for v, rs in inc.items()},
                            region_bverts={i: set(u.outer_loop) for i, u in enumerate(units)},
                            pair_groups={(0, 1): [1]}, adj_dihedral={(0, 1): 2.},
                            vert_conflicts={0: [(0, offset), (1, offset)]})
        return CornerPrevertV2Pass(), ctx

    @patch.dict(os.environ, WAVE6_PEEL_RESCUE_V2="1")
    def test_rotated_seam_preserves_rims_and_order(self):
        from engine.solvers.wave6.v2_brep.geometry import signed_distance

        for rot, scale in [(np.eye(3), 1.), (Rotation.from_rotvec([1., -.23, .77]).as_matrix(), .5)]:
            op, ctx = self._fixture(rot, scale)
            fixed = [u.params for u in ctx.units[2:]]
            self.assertTrue(op.guard(ctx))
            self.assertEqual(op.apply(ctx)["applied"], 2)
            self.assertEqual(fixed, [u.params for u in ctx.units[2:]])
            roots = ctx.rim_seeds
            self.assertEqual(set(roots), {0, 2})
            for v, q in roots.items():
                for i in ctx.v_rids_map[v]:
                    u = ctx.units[i]
                    self.assertLess(abs(signed_distance(u.kind, u.params, q)), 1.e-10)
                self.assertLess(np.linalg.norm(q-ctx.seg.vertices[v]), .005*scale)
            xyz = np.array([roots[0], ctx.seg.vertices[1], roots[2]]) @ rot / scale
            self.assertTrue(np.all(np.diff(xyz[:, 2]) > .4))
            if scale == 1.:
                baseline = xyz
            else:
                np.testing.assert_allclose(xyz, baseline, atol=1.e-9)

    @patch.dict(os.environ, WAVE6_PEEL_RESCUE_V2="1")
    def test_plane_cusp_and_pinned_roots_are_left_alone(self):
        from engine.solvers.wave6.v2_brep.passes.corner_prevert_v2_pass import _rescue_seams
        from collections import Counter

        _, ctx = self._fixture(np.eye(3), 1.)
        patches = dict(enumerate(ctx.units))
        counts = Counter(patches.keys())
        self.assertFalse(_rescue_seams(ctx, patches, counts, {2}))
        ctx.units[2].kind = "plane"
        plane = dict(origin=ctx.seg.vertices[0].tolist(), normal=[0., 0., 1.])
        ctx.units[2].params = plane
        self.assertFalse(_rescue_seams(ctx, patches, counts, set()))
        self.assertIs(ctx.units[2].params, plane)
        self.assertFalse(ctx.changed or ctx.rim_seeds or ctx.cap_roots)

    def test_ablation_and_rollback(self):
        # The last case has good vertices but excessive chord sag
        # between samples. No part of a rejected group may be committed.
        for flag, offset, arc in [("0", .0006, .04), ("1", .04, .04), ("1", .0006, .2)]:
            with patch.dict(os.environ, WAVE6_PEEL_RESCUE_V2=flag):
                op, ctx = self._fixture(np.eye(3), 1., offset, arc)
                before = [u.params for u in ctx.units]
                if op.guard(ctx):
                    self.assertEqual(op.apply(ctx)["applied"], 0)
                self.assertFalse(ctx.changed or ctx.rim_seeds or ctx.cap_roots)
                for u, params in zip(ctx.units, before):
                    self.assertIs(params, u.params)
                    self.assertIsNone(u.bundle)
