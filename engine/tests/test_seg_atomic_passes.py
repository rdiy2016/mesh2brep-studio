# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""L1 micro-unit tests for Stage 1 SegAtomicPass pipeline, coaxial meridian splitting & rollback."""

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


def _build_micro_step_barrel_mesh(rotate_so3: bool = True):
    """Build a watertight stepped CAD barrel: R=10.20 cyl + 1.04 deg taper cone + R=10.15 cyl (exact 02_plunger topology)."""
    import trimesh
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.IMeshTools import IMeshTools_Parameters
    from engine.solvers.wave6.occt_utils import shape_to_mesh

    c1 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 10.20, 10.0).Shape()
    cn = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, 10.0), gp_Dir(0, 0, 1)), 10.20, 10.15, 2.75).Shape()
    c2 = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 12.75), gp_Dir(0, 0, 1)), 10.15, 18.0).Shape()
    f1 = BRepAlgoAPI_Fuse(c1, cn)
    f1.Build()
    f2 = BRepAlgoAPI_Fuse(f1.Shape(), c2)
    f2.Build()
    shape = f2.Shape()

    p = IMeshTools_Parameters()
    p.Deflection = 0.0025
    p.Angle = 0.08
    p.ForceFaceDeflection = True
    BRepMesh_IncrementalMesh(shape, p)
    raw = shape_to_mesh(shape, 0.0025)
    # Quantized weld to watertight manifold mesh
    q = np.round(raw.vertices * 1e6).astype(np.int64)
    _, uidx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    verts = raw.vertices[uidx].copy()
    faces = inv[raw.faces].astype(np.int32)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[keep]

    if rotate_so3:
        from scipy.spatial.transform import Rotation

        R = Rotation.from_euler("xyz", [31.0, -47.0, 68.0], degrees=True).as_matrix()
        verts = verts @ R.T + np.array([15.2, -8.4, 22.7])
    mesh = trimesh.Trimesh(verts, faces, process=False)
    assert mesh.is_watertight and mesh.volume > 0
    return mesh


class TestSegAtomicPasses(unittest.TestCase):
    def test_01_coaxial_micro_taper_barrel_not_shredded_into_planes(self):
        """A 1.04 deg micro-taper stepped cylinder (rotated in SO(3)) must segment into 2 cylinders + 1 cone, NOT 200+ planes!"""
        if not occt_available():
            self.skipTest("OCCT not available")
        from engine.solvers.wave6.v2_seg import SegConfig, segment_mesh

        mesh = _build_micro_step_barrel_mesh(rotate_so3=True)
        seg = segment_mesh(mesh, config=SegConfig(tolerance_mm=0.02))

        kinds = [r.kind for r in seg.regions]
        n_planes = kinds.count("plane")
        n_cyls = kinds.count("cylinder")
        n_cones = kinds.count("cone")
        n_ret = sum(r.face_count for r in seg.regions if r.kind == "retained_facet")

        self.assertGreaterEqual(n_cyls, 2, f"Expected >=2 cylinders, got kinds={kinds}")
        self.assertGreaterEqual(n_cones, 1, f"Expected >=1 micro-taper cone, got kinds={kinds}")
        self.assertLessEqual(n_planes, 4, f"Barrel shredded into {n_planes} planes! kinds={kinds}")
        self.assertEqual(n_ret, 0, f"Unexpected retained triangles: {n_ret}")

        trace = seg.metadata.get("seg_pass_trace") or []
        names = [t["pass_name"] for t in trace]
        self.assertIn("seg_coaxial_meridian_split", names)
        cm = next(t for t in trace if t["pass_name"] == "seg_coaxial_meridian_split")
        self.assertGreaterEqual(cm["applied"], 1)

    def test_02_transactional_rollback_isolates_buggy_seg_pass(self):
        """A buggy Stage 1 pass that drops faces or raises must roll back cleanly without losing triangles."""
        if not occt_available():
            self.skipTest("OCCT not available")
        from engine.solvers.wave6.v2_seg import SegConfig, segment_mesh
        from engine.solvers.wave6.v2_seg.passes import create_default_seg_registry

        class BrokenDropPass:
            name = "seg_broken_drop_test"
            category = "custom"
            phase = "pre_decompose"
            version = "0.0.1"
            priority = 15
            target_features = ("seg_has_smooth_ccs",)

            def guard(self, ctx):
                return True

            def apply(self, ctx):
                # Deliberately corrupt coverage by wiping remaining_ccs
                ctx.remaining_ccs = []
                return {"applied": 99}

        mesh = _build_micro_step_barrel_mesh(rotate_so3=False)
        reg = create_default_seg_registry(extra_passes=[BrokenDropPass()])
        seg = segment_mesh(mesh, config=SegConfig(tolerance_mm=0.02), pass_registry=reg)

        trace = seg.metadata.get("seg_pass_trace") or []
        bad_rec = next(t for t in trace if t["pass_name"] == "seg_broken_drop_test")
        self.assertEqual(bad_rec["rolled_back"], 1)
        self.assertEqual(bad_rec["applied"], 0)
        # Downstream CoaxialMeridianSplitPass still succeeded with 100% coverage!
        self.assertEqual(len(seg.face_region_ids), len(mesh.faces))
        self.assertLessEqual(sum(1 for r in seg.regions if r.kind == "plane"), 4)

    def test_03_noisy_cylinder_not_misclassified_as_cone(self):
        """A true cylinder arc with slight radial quantization noise must stay cylinder, not cone."""
        from engine.solvers.wave6.v2_seg.geometry import fit_best_primitive

        # Build a 90-degree cylinder arc (R=10.0, H=8.0) with slight 0.0042 mm one-sided radial jitter
        n_theta, n_z = 24, 4
        thetas = np.linspace(0.0, np.pi / 2.0, n_theta + 1)
        zs = np.linspace(0.0, 8.0, n_z + 1)
        rng = np.random.default_rng(7)
        verts = []
        for zi, z in enumerate(zs):
            # Slight one-sided bias + tiny noise (mimics real STL float32/chordal quantization)
            r_bias = 10.0 + (0.0042 if zi in (0, n_z) else 0.0)
            for th in thetas:
                r = r_bias + float(rng.uniform(-0.0004, 0.0004))
                verts.append([r * np.cos(th), r * np.sin(th), z])
        verts_arr = np.asarray(verts, dtype=np.float64)
        tris = []
        row = n_theta + 1
        for zi in range(n_z):
            for ti in range(n_theta):
                v00 = zi * row + ti
                v10 = v00 + 1
                v01 = (zi + 1) * row + ti
                v11 = v01 + 1
                tris.append([verts_arr[v00], verts_arr[v10], verts_arr[v11]])
                tris.append([verts_arr[v00], verts_arr[v11], verts_arr[v01]])
        tri_arr = np.asarray(tris, dtype=np.float64)
        fit, ok = fit_best_primitive(tri_arr, fit_budget_mm=0.010, vertex_budget_mm=0.0038, allow_torus=False)
        self.assertTrue(ok, f"Expected cylinder to pass strictly, got {fit}")
        self.assertEqual(fit.kind, "cylinder", f"Cylinder misclassified as {fit.kind}! params={fit.params}")

    def test_04_coaxial_narrow_arc_lug_cones_not_shredded_so3(self):
        """Narrow 18-deg azimuthal 45-deg coaxial lug chamfer cones (rotated in SO(3)) must segment cleanly."""
        if not occt_available():
            self.skipTest("OCCT not available")
        import trimesh
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeRevol
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopLoc import TopLoc_Location
        from OCP.BRep import BRep_Tool
        from OCP.TopoDS import TopoDS
        from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt
        from engine.solvers.wave6.v2_seg import SegConfig, segment_mesh

        # Build a cylinder barrel + 2 symmetric narrow-arc (18 deg) lugs with top & bottom 45-deg coaxial chamfers
        barrel = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 10.0, 30.0).Shape()
        # Lug cross-section in XZ plane: inner r=9.5, outer r=12.5, bottom 45-deg chamfer z=8..10.5, top 45-deg chamfer z=19.5..22
        pts = [
            gp_Pnt(9.5, 0, 8.0),
            gp_Pnt(10.0, 0, 8.0),
            gp_Pnt(12.5, 0, 10.5),
            gp_Pnt(12.5, 0, 19.5),
            gp_Pnt(10.0, 0, 22.0),
            gp_Pnt(9.5, 0, 22.0),
        ]
        poly = BRepBuilderAPI_MakePolygon()
        for p in pts:
            poly.Add(p)
        poly.Close()
        face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
        lug = BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), np.radians(18.0)).Shape()
        shape = BRepAlgoAPI_Fuse(barrel, lug).Shape()
        BRepMesh_IncrementalMesh(shape, 0.008, False, 0.10, True)

        verts, tris = [], []
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More():
            f = TopoDS.Face_s(exp.Current())
            loc = TopLoc_Location()
            th = BRep_Tool.Triangulation_s(f, loc)
            if th is not None:
                tr = loc.Transformation()
                base = len(verts)
                for i in range(1, th.NbNodes() + 1):
                    p = th.Node(i).Transformed(tr)
                    verts.append([p.X(), p.Y(), p.Z()])
                rev = f.Orientation().name == "TopAbs_REVERSED"
                for ti in range(1, th.NbTriangles() + 1):
                    a, b, c = th.Triangle(ti).Get()
                    if rev:
                        b, c = c, b
                    tris.append([base + a - 1, base + b - 1, base + c - 1])
            exp.Next()

        mesh = trimesh.Trimesh(np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32), process=True)
        # Apply arbitrary SO(3) rotation + translation
        ang = np.radians(41.0)
        R1 = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
        ang2 = np.radians(-29.0)
        R2 = np.array([[np.cos(ang2), 0, np.sin(ang2)], [0, 1, 0], [-np.sin(ang2), 0, np.cos(ang2)]])
        mesh.vertices = (mesh.vertices @ (R2 @ R1).T) + np.array([15.0, -9.0, 22.0])

        seg = segment_mesh(mesh, config=SegConfig(tolerance_mm=0.02))
        cones = [r for r in seg.regions if r.kind == "cone"]
        ret_tris = sum(r.face_count for r in seg.regions if r.kind == "retained_facet")
        self.assertGreaterEqual(len(cones), 2, f"Expected both narrow-arc 45-deg lug cones, got kinds={[r.kind for r in seg.regions]}")
        self.assertEqual(ret_tris, 0, f"Unexpected retained tris: {ret_tris}")
        for cn in cones:
            ha_deg = float(np.degrees(cn.params["half_angle"]))
            self.assertAlmostEqual(ha_deg, 45.0, delta=0.5, msg=f"Bad cone half_angle={ha_deg}")


if __name__ == "__main__":
    unittest.main()
