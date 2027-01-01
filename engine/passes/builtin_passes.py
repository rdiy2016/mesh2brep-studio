# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Built-In Atomic CAD Reconstruction Passes (Apache-2.0)
======================================================
Each pass handles ONE clean geometric responsibility with its own `guard(ctx)`
and per-region transactional verification:
  1. `PlaneFacePass`            (priority=10)  — Coplanar merge, polygon simplification & inner holes
  2. `CylinderFacePass`         (priority=20)  — Analytic `gp_Cylinder` fitting (bosses, shafts, holes)
  3. `TorusFacePass`            (priority=30)  — Analytic `gp_Torus` collars & fillets
  4. `SphereFacePass`           (priority=40)  — Analytic `gp_Sphere` domes & balls
  5. `FallbackSewAndSolidifyPass` (priority=100) — Triangle fallback, B-Rep sewing, planar unification & solid upgrade

Community contributors & AI agents can add specialized passes in priorities
50..89 (e.g. `pass_cyl_plane_bevel`, `pass_cone_face`, `pass_planar_qem`) via
`register_passes(registry)` in an external `.py` plugin without modifying any
of these built-in passes!
"""

from __future__ import annotations

from typing import Any

from ..protocol import PassContext
from .base import PassRegistry


def _face_is_valid(face: Any) -> bool:
    if face is None:
        return False
    try:
        from OCP.BRepCheck import BRepCheck_Analyzer
        return bool(BRepCheck_Analyzer(face).IsValid())
    except Exception:
        return True


class PlaneFacePass:
    name = "pass_plane_faces"
    category = "plane_simplify"
    version = "0.2.0"
    priority = 10
    target_features = ("has_plane", "has_planar_hole")

    def guard(self, ctx: PassContext) -> bool:
        return any(
            r.get("type") == "plane" and ctx.region_status.get(int(r["region_id"]), "pending") == "pending"
            for r in ctx.regions
        )

    def apply(self, ctx: PassContext) -> dict[str, Any]:
        from ..analytic_reconstructor import _build_plane_face

        pts = ctx.mesh["pts"]
        applied = 0
        rolled_back = 0
        for reg in ctx.regions:
            rid = int(reg["region_id"])
            if reg.get("type") != "plane" or ctx.region_status.get(rid, "pending") != "pending":
                continue
            loops = ctx.region_loops.get(rid, [])
            try:
                face = _build_plane_face(reg, loops, pts, tol=ctx.tol)
                if _face_is_valid(face):
                    ctx.region_faces[rid] = face
                    ctx.region_status[rid] = "analytic"
                    applied += 1
                else:
                    rolled_back += 1
            except Exception:
                rolled_back += 1
        return {"applied": applied, "rolled_back": rolled_back, "notes": f"built {applied} analytic planes"}


class CylinderFacePass:
    name = "pass_cylinder_faces"
    category = "surface_fit"
    version = "0.2.0"
    priority = 20
    target_features = ("has_cylinder", "has_cyl_plane_edge", "has_through_hole")

    def guard(self, ctx: PassContext) -> bool:
        return any(
            r.get("type") == "cylinder" and ctx.region_status.get(int(r["region_id"]), "pending") == "pending"
            for r in ctx.regions
        )

    def apply(self, ctx: PassContext) -> dict[str, Any]:
        from ..analytic_reconstructor import _build_cylinder_face

        pts = ctx.mesh["pts"]
        applied = 0
        rolled_back = 0
        for reg in ctx.regions:
            rid = int(reg["region_id"])
            if reg.get("type") != "cylinder" or ctx.region_status.get(rid, "pending") != "pending":
                continue
            loops = ctx.region_loops.get(rid, [])
            try:
                face = _build_cylinder_face(reg, loops, pts, tol=ctx.tol)
                if _face_is_valid(face):
                    ctx.region_faces[rid] = face
                    ctx.region_status[rid] = "analytic"
                    applied += 1
                else:
                    rolled_back += 1
            except Exception:
                rolled_back += 1
        return {"applied": applied, "rolled_back": rolled_back, "notes": f"built {applied} analytic cylinders"}


class TorusFacePass:
    name = "pass_torus_faces"
    category = "surface_fit"
    version = "0.2.0"
    priority = 30
    target_features = ("has_torus", "has_torus_plane_edge", "has_torus_cyl_edge")

    def guard(self, ctx: PassContext) -> bool:
        return any(
            r.get("type") == "torus" and ctx.region_status.get(int(r["region_id"]), "pending") == "pending"
            for r in ctx.regions
        )

    def apply(self, ctx: PassContext) -> dict[str, Any]:
        from ..analytic_reconstructor import _build_torus_face

        pts = ctx.mesh["pts"]
        applied = 0
        rolled_back = 0
        for reg in ctx.regions:
            rid = int(reg["region_id"])
            if reg.get("type") != "torus" or ctx.region_status.get(rid, "pending") != "pending":
                continue
            loops = ctx.region_loops.get(rid, [])
            try:
                face = _build_torus_face(reg, loops, pts, tol=ctx.tol)
                if _face_is_valid(face):
                    ctx.region_faces[rid] = face
                    ctx.region_status[rid] = "analytic"
                    applied += 1
                else:
                    rolled_back += 1
            except Exception:
                rolled_back += 1
        return {"applied": applied, "rolled_back": rolled_back, "notes": f"built {applied} analytic tori"}


class SphereFacePass:
    name = "pass_sphere_faces"
    category = "surface_fit"
    version = "0.2.0"
    priority = 40
    target_features = ("has_sphere", "has_sphere_plane_edge")

    def guard(self, ctx: PassContext) -> bool:
        return any(
            r.get("type") == "sphere" and ctx.region_status.get(int(r["region_id"]), "pending") == "pending"
            for r in ctx.regions
        )

    def apply(self, ctx: PassContext) -> dict[str, Any]:
        from ..analytic_reconstructor import _build_sphere_face

        applied = 0
        rolled_back = 0
        for reg in ctx.regions:
            rid = int(reg["region_id"])
            if reg.get("type") != "sphere" or ctx.region_status.get(rid, "pending") != "pending":
                continue
            loops = ctx.region_loops.get(rid, [])
            try:
                face = _build_sphere_face(reg, loops)
                if _face_is_valid(face):
                    ctx.region_faces[rid] = face
                    ctx.region_status[rid] = "analytic"
                    applied += 1
                else:
                    rolled_back += 1
            except Exception:
                rolled_back += 1
        return {"applied": applied, "rolled_back": rolled_back, "notes": f"built {applied} analytic spheres"}


class FallbackSewAndSolidifyPass:
    name = "pass_fallback_sew"
    category = "sew_finalize"
    version = "0.2.0"
    priority = 100
    target_features = ("has_plane", "has_cylinder", "has_torus", "has_sphere", "has_cone", "has_retained_tri")

    def guard(self, ctx: PassContext) -> bool:
        return ctx.final_shape is None and len(ctx.regions) > 0

    def apply(self, ctx: PassContext) -> dict[str, Any]:
        from OCP.BRepCheck import BRepCheck_Analyzer
        from ..analytic_reconstructor import _count_free_edges, _sew_and_fix_shape, _sew_triangles_as_faces

        tris = ctx.mesh["tris"]
        built_faces: list[Any] = []
        fallback_regions = 0

        for reg in ctx.regions:
            rid = int(reg["region_id"])
            f_obj = ctx.region_faces.get(rid)
            if f_obj is not None:
                if isinstance(f_obj, list):
                    built_faces.extend(f_obj)
                else:
                    built_faces.append(f_obj)
            else:
                fb_faces = _sew_triangles_as_faces(tris, reg["tri_indices"])
                built_faces.extend(fb_faces)
                ctx.region_status[rid] = "fallback"
                fallback_regions += 1

        shape = _sew_and_fix_shape(
            built_faces,
            sew_tol=max(0.05, ctx.tol * 1.5),
            unify_planes=(fallback_regions > 0),
        )
        free_e = _count_free_edges(shape)
        valid = bool(BRepCheck_Analyzer(shape).IsValid())
        mode_used = "analytic_exact"
        rolled_back = 0

        # Global safety rollback: if analytic stitching left free edges on an exotic mesh,
        # gracefully fall back to coplanar-unified sewing so flat faces stay clean & watertight!
        if (free_e > 0 or not valid) and len(tris) <= 12000:
            all_tri_faces = _sew_triangles_as_faces(tris, list(range(len(tris))))
            fb_shape = _sew_and_fix_shape(all_tri_faces, sew_tol=1e-2, unify_planes=True)
            fb_free = _count_free_edges(fb_shape)
            if fb_free < free_e or (fb_free == free_e and not valid):
                shape = fb_shape
                free_e = fb_free
                valid = bool(BRepCheck_Analyzer(shape).IsValid())
                mode_used = "unified_planar_fallback"
                rolled_back = 1

        ctx.final_shape = shape
        ctx.free_edges = free_e
        ctx.occt_valid = valid
        ctx.mode_used = mode_used
        return {
            "applied": len(built_faces),
            "rolled_back": rolled_back,
            "notes": f"mode={mode_used}, free_edges={free_e}, valid={valid}, fallback_regions={fallback_regions}",
        }


def create_default_registry(extra_passes: list[Any] | None = None) -> PassRegistry:
    reg = PassRegistry([
        PlaneFacePass(),
        CylinderFacePass(),
        TorusFacePass(),
        SphereFacePass(),
        FallbackSewAndSolidifyPass(),
    ])
    for ep in extra_passes or []:
        reg.register(ep)
    return reg
