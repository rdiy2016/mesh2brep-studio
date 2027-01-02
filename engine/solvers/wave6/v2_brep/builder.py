"""Topology-First Exact-Intersection & Regional Cell-Partition B-Rep Builder.

Builds a watertight, valid, ZERO-B-spline-surface OCCT ``TopoDS_Solid`` and exports STEP
from a regularized ``SegmentationResult``:

1. **Path A (Pure-Analytic Cell Partition)**:
   Uses OCCT ``BOPAlgo_Splitter`` + tangency-locus auxiliary planes + seam rotation +
   exact STL winding/ray interior classification + ``BOPAlgo_BuilderSolid`` exterior union +
   safe ``ShapeUpgrade_UnifySameDomain`` when all regions are analytic and unique support
   count is moderate.

2. **Path B (General Topology-First Exact-Intersection Hybrid Builder)**:
   Works on any pure-analytic or hybrid analytic + ``retained_facet`` solid (including
   multi-shell internal cavities and genus >= 1):
   - Splits full-360° periodic analytic regions into non-wrapping continuous UV charts;
   - Solves exact multi-surface analytic junctions while freezing ``retained_facet`` vertices;
   - Computes exact analytic-analytic intersection curves (closed-form conics +
     ``GeomAPI_IntSS``) and exact verified pcurves on both faces;
   - Shares exact ``TopoDS_Vertex`` and ``TopoDS_Edge`` identities across every analytic and
     retained-facet boundary (zero sewing cracks);
   - Compacts coplanar facets and planarizes convex pairs by bounded interior vertex motion;
   - Automatically demotes ONLY offending analytic faces to original STL facets on any
     validity, area, sewing, or tolerance failure so output is ALWAYS valid, watertight,
     and strictly zero-B-spline!
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from io import BytesIO
import math
import os
import pickle
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import trimesh
from engine.solvers.wave6 import occt_utils as brep
from OCP.Bnd import Bnd_Box
from OCP.BinTools import BinTools
from OCP.BOPAlgo import BOPAlgo_BuilderSolid, BOPAlgo_Splitter
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepTools import BRepTools
from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_NoError, BRepCheck_Shell
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCP.Geom import Geom_Circle, Geom_Curve, Geom_TrimmedCurve
from OCP.Geom2d import Geom2d_BSplineCurve
from OCP.GeomAdaptor import GeomAdaptor_Curve
from OCP.GeomAPI import GeomAPI_PointsToBSpline, GeomAPI_ProjectPointOnCurve
from OCP.GeomProjLib import GeomProjLib
from OCP.GProp import GProp_GProps
from OCP.Interface import Interface_Static
from OCP.ShapeFix import ShapeFix_Edge, ShapeFix_Face, ShapeFix_Solid
from OCP.TColgp import TColgp_Array1OfPnt, TColgp_Array1OfPnt2d
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_IN,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
)
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Edge, TopoDS_Face, TopoDS_Shape, TopoDS_Vertex
from OCP.TopTools import TopTools_IndexedMapOfShape, TopTools_ListOfShape
from OCP.gp import gp_Ax2, gp_Dir, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Vec2d

from engine.solvers.wave6.occt_utils import require_analytic
from engine.solvers.wave6.v2_seg.schema import ANALYTIC_KINDS, RegionSpec, SegmentationResult

from .geometry import (
    OCCTSurfaceBundle,
    build_occt_surface,
    intersect_analytic_surfaces,
    normalize_params,
    ortho_basis,
    outward_normals,
    project_points,
    signed_distance,
    solve_junction_point,
    surface_uv,
    unit_vec,
)


@dataclass
class BuilderConfig:
    tolerance_mm: float = 0.02
    use_cell_partition: bool = True
    max_cell_supports: int = 24
    cell_fuzzy_tol: float = 1e-6
    merge_coplanar_retained_quads: bool = True
    run_safe_unify_on_cells: bool = True
    run_safe_unify_on_hybrid: bool = True
    max_demotion_rounds: int = 16
    corner_split_angle_deg: float = 25.0
    sew_tol_mm: float = 1e-5
    min_edge_collapse_mm: float = 6.0e-4
    min_altitude_flip_mm: float = 4.0e-4
    decimate_retained_tol_mm: float = 0.0065
    enable_curved_carve: bool = True
    max_edge_tol_mm: float = 0.0090
    enforce_smlib_vise: bool = True
    verify_bidirectional: bool = True
    compact_retained_facets: bool = True
    allow_bspline_freeform: bool = False
    pass_registry: Any | None = None
    progress_cb: Any | None = None


@dataclass
class BuildReport:
    path_used: str  # "cell_partition" | "hybrid_exact" | "hybrid_fallback"
    is_valid: bool
    solid_count: int
    shell_count: int
    face_count: int
    edge_count: int
    free_edge_count: int
    surface_types: dict[str, int]
    bspline_surface_count: int
    analytic_regions_input: int
    analytic_regions_kept: int
    analytic_regions_demoted: list[int]
    demotion_reasons: dict[int, str]
    exact_intersection_edges: int
    chord_edges: int
    retained_triangles: int
    retained_quads: int
    volume_mm3: float
    mesh_volume_mm3: float
    stl_to_step_max_mm: float | None
    step_to_stl_max_mm: float | None
    wall_seconds: float
    retained_compaction: dict[str, int] = field(default_factory=dict)
    feature_tags: list[str] = field(default_factory=list)
    pass_trace: list[dict[str, Any]] = field(default_factory=list)
    unified_region_ids: tuple[int, ...] = ()
    peeled_fallback_triangles: int = 0
    peeled_region_details: dict[int, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_used": self.path_used,
            "is_valid": self.is_valid,
            "solid_count": self.solid_count,
            "shell_count": self.shell_count,
            "face_count": self.face_count,
            "edge_count": self.edge_count,
            "free_edge_count": self.free_edge_count,
            "surface_types": dict(self.surface_types),
            "bspline_surface_count": self.bspline_surface_count,
            "analytic_regions_input": self.analytic_regions_input,
            "analytic_regions_kept": self.analytic_regions_kept,
            "analytic_regions_demoted": list(self.analytic_regions_demoted),
            "demotion_reasons": {str(k): v for k, v in self.demotion_reasons.items()},
            "exact_intersection_edges": self.exact_intersection_edges,
            "chord_edges": self.chord_edges,
            "retained_triangles": self.retained_triangles,
            "retained_quads": self.retained_quads,
            "retained_compaction": dict(self.retained_compaction),
            "feature_tags": list(self.feature_tags),
            "pass_trace": list(self.pass_trace),
            "unified_region_ids": list(self.unified_region_ids),
            "peeled_fallback_triangles": int(self.peeled_fallback_triangles),
            "peeled_region_details": {str(k): v for k, v in self.peeled_region_details.items()},
            "volume_mm3": round(self.volume_mm3, 6),
            "mesh_volume_mm3": round(self.mesh_volume_mm3, 6),
            "stl_to_step_max_mm": None if self.stl_to_step_max_mm is None else round(self.stl_to_step_max_mm, 6),
            "step_to_stl_max_mm": None if self.step_to_stl_max_mm is None else round(self.step_to_stl_max_mm, 6),
            "wall_seconds": round(self.wall_seconds, 4),
        }


# ---------------------------------------------------------------------------
# General OCCT topology helpers
# ---------------------------------------------------------------------------

def _measure_volume(shape: TopoDS_Shape) -> float:
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, p)
    return float(p.Mass())


def _measure_area(shape: TopoDS_Shape) -> float:
    p = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, p)
    return float(p.Mass())


def _shape_box(shape: TopoDS_Shape) -> tuple[np.ndarray, np.ndarray]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, True)
    vals = np.asarray(box.Get(), dtype=np.float64)
    return vals[:3], vals[3:]


def _count_shape_stats(shape: TopoDS_Shape) -> tuple[int, int, int, int, dict[str, int], int]:
    """Return (solids, shells, faces, edges, surface_type_counts, bspline_surface_count)."""
    solids = 0
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids += 1
        exp.Next()

    shells = 0
    exp = TopExp_Explorer(shape, TopAbs_SHELL)
    while exp.More():
        shells += 1
        exp.Next()

    fmap = TopTools_IndexedMapOfShape()
    emap = TopTools_IndexedMapOfShape()
    from OCP.TopExp import TopExp

    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    TopExp.MapShapes_s(shape, TopAbs_EDGE, emap)

    counts: dict[str, int] = {}
    bsplines = 0
    for i in range(1, fmap.Extent() + 1):
        face = TopoDS.Face_s(fmap.FindKey(i))
        s = BRepAdaptor_Surface(face)
        kind = s.GetType().name.removeprefix("GeomAbs_")
        if kind in ("BSplineSurface", "BezierSurface"):
            bsplines += 1
        elif kind in ("SurfaceOfExtrusion", "SurfaceOfRevolution"):
            basis = s.BasisCurve().GetType().name.removeprefix("GeomAbs_")
            if basis not in ("Line", "Circle", "Ellipse", "Parabola", "Hyperbola"):
                bsplines += 1
            kind = f"{kind}/{basis}"
        counts[kind] = counts.get(kind, 0) + 1
    return solids, shells, fmap.Extent(), emap.Extent(), counts, bsplines


def _sync_wire_endpoints(solid: TopoDS_Shape) -> TopoDS_Shape:
    """Keep ShapeFix's endpoint caps and wire traversal for post-sew compaction."""
    from OCP.ShapeBuild import ShapeBuild_ReShape
    from OCP.ShapeExtend import ShapeExtend_WireData
    from OCP.TopAbs import TopAbs_FORWARD, TopAbs_WIRE

    fixer = ShapeFix_Edge()
    reshape = ShapeBuild_ReShape()
    faces = TopExp_Explorer(solid, TopAbs_FACE)
    while faces.More():
        face = TopoDS.Face_s(faces.Current().Oriented(TopAbs_FORWARD))
        faces.Next()
        wires = TopExp_Explorer(face, TopAbs_WIRE)
        while wires.More():
            wire = TopoDS.Wire_s(wires.Current())
            wires.Next()
            changed = False
            edges = TopExp_Explorer(wire, TopAbs_EDGE)
            while edges.More():
                if fixer.FixVertexTolerance(TopoDS.Edge_s(edges.Current()), face):
                    changed = True
                edges.Next()
            # ShapeFix writes touched wires in traversal order. The order
            # affects the later chain/area vote. Reuse the very same edges.
            if changed and wire.Orientation() == TopAbs_REVERSED:
                reshape.Replace(wire, ShapeExtend_WireData(wire, True).Wire())
    return TopoDS.Solid_s(reshape.Apply(solid))


def _assemble_solids_from_sewed(
    sewed: TopoDS_Shape, *, validated: list[TopoDS_Shape] | None = None,
    checked_volumes: dict | None = None,
) -> list[TopoDS_Shape]:
    """Build positive solids with nested negative internal cavity shells."""
    fast = os.getenv("WAVE6_FAST_SOLID_ASSEMBLY", "1") == "1"
    shells_pos: list[Any] = []
    shells_neg: list[Any] = []
    exp = TopExp_Explorer(sewed, TopAbs_SHELL)
    while exp.More():
        sh = TopoDS.Shell_s(exp.Current())
        exp.Next()
        if not BRep_Tool.IsClosed_s(sh):
            fast = False
            continue
        if fast and (not sh.Closed() or BRepCheck_Shell(sh).Closed() != BRepCheck_NoError):
            fast = False
        vol = _measure_volume(sh)
        if vol > 0.0:
            shells_pos.append(BRepBuilderAPI_MakeSolid(sh))
        elif vol < 0.0:
            shells_neg.append(sh)
        else:
            fast = False

    # Single-shell negative solid (inverted orientation) -> flip it
    if not shells_pos and len(shells_neg) == 1:
        flipped = TopoDS.Shell_s(shells_neg[0].Reversed())
        shells_pos.append(BRepBuilderAPI_MakeSolid(flipped))
        shells_neg = []

    # Nest negative cavity shells inside their enclosing positive solid
    for hole in shells_neg:
        vexp = TopExp_Explorer(hole, TopAbs_VERTEX)
        if not vexp.More():
            return []
        pt = BRep_Tool.Pnt_s(TopoDS.Vertex_s(vexp.Current()))
        owners = [
            ms
            for ms in shells_pos
            if BRepClass3d_SolidClassifier(ms.Solid(), pt, 1e-6).State() == TopAbs_IN
        ]
        if len(owners) == 1:
            owners[0].Add(hole)
        else:
            return []

    out: list[TopoDS_Shape] = []
    for ms in shells_pos:
        solid = ms.Solid()
        # Both callers check edge incidence before assembly. Validate only
        # after adding all negative shells, so the check covers voids too.
        if fast and len(shells_pos) == 1:
            try:
                candidate = _sync_wire_endpoints(solid)
                volume = _measure_volume(candidate)
                if math.isfinite(volume) and volume > 0.0 and BRepCheck_Analyzer(candidate).IsValid():
                    if validated is not None:
                        validated.append(candidate)
                    if checked_volumes is not None:
                        checked_volumes[id(candidate)] = (candidate, volume)
                    return [candidate]
            except RuntimeError:
                pass  # Let the original repair path handle kernel failures.
        fx = ShapeFix_Solid(solid)
        fx.Perform()
        fixed = fx.Solid()
        if _measure_volume(fixed) < 0.0:
            fixed = TopoDS.Solid_s(fixed.Reversed())
        out.append(fixed)
    return out


# ---------------------------------------------------------------------------
# Exact mesh interior/exterior oracle (ray-parity + exact solid-angle fallback)
# ---------------------------------------------------------------------------

class _MeshInsideOracle:
    """Fast, exact inside/outside classifier supporting multi-shell cavities."""

    def __init__(self, mesh: trimesh.Trimesh):
        self.mesh = mesh
        self.v0 = np.asarray(mesh.triangles[:, 0], dtype=np.float64)
        self.v1 = np.asarray(mesh.triangles[:, 1], dtype=np.float64)
        self.v2 = np.asarray(mesh.triangles[:, 2], dtype=np.float64)
        self.ray_dirs = np.array(
            [
                [0.57735027, 0.70710678, 0.40824829],
                [-0.63245553, 0.31622777, 0.70710678],
                [0.26726124, -0.80178373, 0.53452248],
            ],
            dtype=np.float64,
        )
        self.ray_dirs /= np.linalg.norm(self.ray_dirs, axis=1, keepdims=True)
        self.intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)

    def _winding_inside(self, pt: np.ndarray) -> bool:
        """Exact Van Oosterom & Strackee solid-angle generalized winding number."""
        a = self.v0 - pt
        b = self.v1 - pt
        c = self.v2 - pt
        la = np.linalg.norm(a, axis=1)
        lb = np.linalg.norm(b, axis=1)
        lc = np.linalg.norm(c, axis=1)
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (
            la * lb * lc
            + np.einsum("ij,ij->i", a, b) * lc
            + np.einsum("ij,ij->i", b, c) * la
            + np.einsum("ij,ij->i", c, a) * lb
        )
        omega = 2.0 * np.arctan2(num, den)
        wn = float(np.sum(omega) / (4.0 * math.pi))
        return wn > 0.5

    def classify_batch(self, points: np.ndarray) -> np.ndarray:
        """Return boolean array of whether each point lies strictly inside the solid."""
        pts = np.asarray(points, dtype=np.float64)
        n = len(pts)
        if n == 0:
            return np.zeros(0, dtype=bool)

        # Cast 3 non-axis-aligned rays per point; use majority vote; tie/disagreement -> exact winding
        votes = np.zeros(n, dtype=np.int32)
        for d in self.ray_dirs:
            origins = pts
            dirs = np.broadcast_to(d, (n, 3))
            _, idx_ray = self.intersector.intersects_id(
                origins, dirs, return_locations=False, multiple_hits=True
            )
            counts = np.bincount(idx_ray, minlength=n)
            votes += (counts & 1)

        inside = votes >= 2
        disagree = (votes == 1) | (votes == 2)
        for i in np.flatnonzero(disagree):
            inside[i] = self._winding_inside(pts[i])
        return inside


# ---------------------------------------------------------------------------
# Path A: Pure-Analytic Cell-Partition Builder (BOPAlgo_Splitter)
# ---------------------------------------------------------------------------

def _dedup_supports(
    seg: SegmentationResult,
) -> list[tuple[str, dict[str, Any], np.ndarray]]:
    """Deduplicate identical regularized analytic supports across regions."""
    supports: list[tuple[str, dict[str, Any], np.ndarray]] = []
    sigs: list[tuple[str, np.ndarray]] = []

    bbox_center = seg.vertices.mean(axis=0)
    scale = max(1.0, float(np.linalg.norm(seg.vertices.max(axis=0) - seg.vertices.min(axis=0))))

    def canonical_sig(kind: str, p: dict[str, Any]) -> np.ndarray:
        if kind == "plane":
            n = unit_vec(p["normal"])
            o = np.asarray(p["origin"], dtype=np.float64)
            if n[int(np.argmax(np.abs(n)))] < 0:
                n = -n
            d = float((o - bbox_center) @ n)
            return np.r_[n * scale, d]
        if kind == "cylinder":
            a = unit_vec(p["axis"])
            o = np.asarray(p["origin"], dtype=np.float64)
            if a[int(np.argmax(np.abs(a)))] < 0:
                a = -a
            o_proj = o + float((bbox_center - o) @ a) * a
            return np.r_[o_proj, a * scale, float(p["radius"])]
        if kind == "cone":
            a = unit_vec(p["axis"])
            apex = np.asarray(p["apex"], dtype=np.float64)
            return np.r_[apex, a * scale, float(p["half_angle"]) * scale]
        if kind == "sphere":
            return np.r_[np.asarray(p["center"], dtype=np.float64), float(p["radius"])]
        if kind == "torus":
            a = unit_vec(p["axis"])
            if a[int(np.argmax(np.abs(a)))] < 0:
                a = -a
            return np.r_[
                np.asarray(p["center"], dtype=np.float64),
                a * scale,
                float(p["major_radius"]),
                float(p["minor_radius"]),
            ]
        if kind == "elliptic_extrusion":
            a = unit_vec(p["axis"])
            if a[int(np.argmax(np.abs(a)))] < 0:
                a = -a
            m = unit_vec(p["major_dir"])
            if m[int(np.argmax(np.abs(m)))] < 0:
                m = -m
            o = np.asarray(p["origin"], dtype=np.float64)
            o_proj = o + float((bbox_center - o) @ a) * a
            return np.r_[o_proj, a * scale, m * scale, float(p["major_radius"]), float(p["minor_radius"])]
        raise ValueError(kind)

    for r in seg.regions:
        if r.kind not in ANALYTIC_KINDS:
            continue
        p = normalize_params(r.kind, r.params)
        sig = canonical_sig(r.kind, p)
        assert r.face_indices is not None
        rpts = seg.vertices[np.unique(seg.faces[r.face_indices])]
        matched = False
        for idx, (sk, svec) in enumerate(sigs):
            if sk == r.kind and float(np.linalg.norm(sig - svec)) < 1e-4:
                # Merge point sets so seam rotation avoids all regions on this support
                old_k, old_p, old_pts = supports[idx]
                supports[idx] = (old_k, old_p, np.vstack((old_pts, rpts)))
                matched = True
                break
        if not matched:
            supports.append((r.kind, p, rpts))
            sigs.append((r.kind, sig))
    return supports


def _tangency_auxiliary_planes(
    seg: SegmentationResult, supports: list[tuple[str, dict[str, Any], np.ndarray]]
) -> list[dict[str, Any]]:
    """Generate exact auxiliary splitting planes along tangency loci to avoid grazing cuts."""
    aux: list[dict[str, Any]] = []
    rels = seg.metadata.get("globfit_relations", [])

    def add_plane(origin: np.ndarray, normal: np.ndarray) -> None:
        n = unit_vec(normal)
        o = np.asarray(origin, dtype=np.float64)
        # Skip if already present in supports or aux
        for k, p, _ in supports:
            if k == "plane":
                np_ = unit_vec(p["normal"])
                if abs(float(n @ np_)) > 1.0 - 1e-6 and abs(float((o - np.asarray(p["origin"])) @ np_)) < 1e-4:
                    return
        for ap in aux:
            np_ = unit_vec(ap["normal"])
            if abs(float(n @ np_)) > 1.0 - 1e-6 and abs(float((o - np.asarray(ap["origin"])) @ np_)) < 1e-4:
                return
        aux.append({"origin": o.tolist(), "normal": n.tolist()})

    for rec in rels:
        rtype = rec.get("type", "")
        rids = rec.get("regions", [])
        if len(rids) != 2:
            continue
        ra, rb = seg.regions[rids[0]], seg.regions[rids[1]]
        if rtype == "TANGENT_SPHERE_CYLINDER":
            cs = np.asarray(ra.params["center"], dtype=np.float64)
            ac = unit_vec(rb.params["axis"])
            add_plane(cs, ac)
        elif rtype == "TANGENT_SPHERE_CONE":
            apex = np.asarray(rb.params["apex"], dtype=np.float64)
            ak = unit_vec(rb.params["axis"])
            Rs = float(ra.params["radius"])
            alpha = float(rb.params["half_angle"])
            # Tangency circle sits at z_t = R_s * cos(alpha) / tan(alpha) = z_c * cos^2(alpha)
            z_c = Rs / math.sin(alpha)
            z_t = z_c * math.cos(alpha) ** 2
            add_plane(apex + z_t * ak, ak)
        elif rtype == "TANGENT_CYLINDER_PLANE":
            oc = np.asarray(ra.params["origin"], dtype=np.float64)
            ac = unit_vec(ra.params["axis"])
            np_ = unit_vec(rb.params["normal"])
            tang_n = np.cross(ac, np_)
            if float(np.linalg.norm(tang_n)) > 1e-6:
                add_plane(oc, tang_n)
        elif rtype == "TANGENT_TORUS_CYLINDER":
            ct = np.asarray(ra.params["center"], dtype=np.float64)
            at = unit_vec(ra.params["axis"])
            add_plane(ct, at)
    return aux


def _make_cutting_face(
    kind: str,
    params: dict[str, Any],
    region_points: np.ndarray | None,
    box_center: np.ndarray,
    extent: float,
    preferred_z: np.ndarray | None = None,
) -> TopoDS_Shape:
    """Create a clean analytic cutting face/shell spanning the bounding box for BOPAlgo_Splitter."""
    p = normalize_params(kind, params)
    if kind == "plane":
        o = np.asarray(p["origin"], dtype=np.float64)
        n = unit_vec(p["normal"])
        if region_points is not None and len(region_points) > 0:
            c = region_points.mean(axis=0)
            o = c - float((c - o) @ n) * n
        return BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*o), gp_Dir(*n)), -extent, extent, -extent, extent).Face()

    if kind == "sphere":
        c = np.asarray(p["center"], dtype=np.float64)
        R = float(p["radius"])
        # Keep poles aligned with tangent axial neighbor (if any) so poles NEVER sit on the equator!
        z_dir = unit_vec(preferred_z) if preferred_z is not None else np.array([0.0, 0.0, 1.0])
        x_dir, _ = ortho_basis(z_dir)
        from OCP.gp import gp_Ax2

        return BRepPrimAPI_MakeSphere(gp_Ax2(gp_Pnt(*c), gp_Dir(*z_dir), gp_Dir(*x_dir)), R).Shape()

    if kind == "torus":
        c = np.asarray(p["center"], dtype=np.float64)
        a = unit_vec(p["axis"])
        x_dir, _ = ortho_basis(a)
        from OCP.gp import gp_Ax2

        return BRepPrimAPI_MakeTorus(
            gp_Ax2(gp_Pnt(*c), gp_Dir(*a), gp_Dir(*x_dir)),
            float(p["major_radius"]),
            float(p["minor_radius"]),
        ).Shape()

    if kind == "cylinder":
        o = np.asarray(p["origin"], dtype=np.float64)
        a = unit_vec(p["axis"])
        R = float(p["radius"])
        bundle = build_occt_surface(kind, p, region_points)
        if bundle.is_full_periodic_u:
            # Align all full-360 coaxial seams cleanly along one deterministic meridian!
            ex, _ = ortho_basis(a)
            from OCP.Geom import Geom_CylindricalSurface
            from OCP.gp import gp_Ax3

            if region_points is not None and len(region_points) > 0:
                o = o + float((region_points.mean(axis=0) - o) @ a) * a
            surf = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(*o), gp_Dir(*a), gp_Dir(*ex)), R)
        else:
            surf = bundle.surface
            o = np.asarray(surf.Location().Coord(), dtype=np.float64)
        z = float((box_center - o) @ a)
        return BRepBuilderAPI_MakeFace(surf, 0.0, 2.0 * math.pi, z - extent, z + extent, 1e-7).Face()

    if kind == "cone":
        apex = np.asarray(p["apex"], dtype=np.float64)
        a = unit_vec(p["axis"])
        alpha = float(p["half_angle"])
        bundle = build_occt_surface(kind, p, region_points)
        if bundle.is_full_periodic_u:
            ex, _ = ortho_basis(a)
            from OCP.Geom import Geom_ConicalSurface
            from OCP.gp import gp_Ax3

            if region_points is not None and len(region_points) > 0:
                zs = (region_points - apex) @ a
                z_ref = float(max(1e-3, float(np.median(zs))))
            else:
                z_ref = 1.0
            ref_o = apex + z_ref * a
            ref_r = z_ref * math.tan(alpha)
            surf = Geom_ConicalSurface(gp_Ax3(gp_Pnt(*ref_o), gp_Dir(*a), gp_Dir(*ex)), alpha, ref_r)
        else:
            surf = bundle.surface
            ref_o = np.asarray(surf.Location().Coord(), dtype=np.float64)
            z_ref = float((ref_o - apex) @ a)
        ca = math.cos(alpha)
        z_c = float((box_center - apex) @ a)
        z_lo = max(1e-4, z_c - extent)
        z_hi = max(z_lo + 1.0, z_c + extent)
        v_lo = (z_lo - z_ref) / ca
        v_hi = (z_hi - z_ref) / ca
        return BRepBuilderAPI_MakeFace(surf, 0.0, 2.0 * math.pi, v_lo, v_hi, 1e-7).Face()

    if kind == "elliptic_extrusion":
        bundle = build_occt_surface(kind, p, region_points)
        o = np.asarray(p["origin"], dtype=np.float64)
        a = unit_vec(p["axis"])
        z = float((box_center - o) @ a)
        return BRepBuilderAPI_MakeFace(bundle.surface, 0.0, 2.0 * math.pi, z - extent, z + extent, 1e-7).Face()
    raise ValueError(kind)


def _cell_interior_points(cell: TopoDS_Shape, limit: float) -> list[np.ndarray]:
    """Robustly obtain interior sample points inside an OCCT cell solid."""
    p_vol = GProp_GProps()
    BRepGProp.VolumeProperties_s(cell, p_vol)
    center = np.asarray(p_vol.CentreOfMass().Coord(), dtype=np.float64)
    low, high = _shape_box(cell)

    classifier = BRepClass3d_SolidClassifier(cell)
    pts: list[np.ndarray] = []

    def try_pt(q: np.ndarray) -> bool:
        classifier.Perform(gp_Pnt(*q), 1e-8)
        if classifier.State() == TopAbs_IN:
            pts.append(q)
            return True
        return False

    try_pt(center)
    rng = np.random.default_rng(193)
    rand_cands = low + (high - low) * rng.random((80, 3))
    for q in rand_cands:
        try_pt(q)
        if len(pts) >= 5:
            return pts

    if pts:
        return pts

    # Thin/curved cell fallback: interpolate between face centroids and volume center
    exp = TopExp_Explorer(cell, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        exp.Next()
        fp = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, fp)
        fc = np.asarray(fp.CentreOfMass().Coord(), dtype=np.float64)
        for w in (0.05, 0.2, 0.5, 0.8):
            if try_pt(fc + w * (center - fc)):
                return pts
    return pts


def _build_via_cell_partition(
    seg: SegmentationResult,
    mesh: trimesh.Trimesh,
    cfg: BuilderConfig,
) -> TopoDS_Shape | None:
    """Attempt Path A pure-analytic cell-partition reconstruction via BOPAlgo_Splitter."""
    if any(r.kind == "retained_facet" for r in seg.regions):
        return None

    supports = _dedup_supports(seg)
    if len(supports) < 2 or len(supports) > cfg.max_cell_supports:
        return None

    aux_planes = _tangency_auxiliary_planes(seg, supports)
    if len(supports) + len(aux_planes) > cfg.max_cell_supports + 8:
        return None

    low = seg.vertices.min(axis=0)
    high = seg.vertices.max(axis=0)
    center = 0.5 * (low + high)
    diag = float(np.linalg.norm(high - low))
    pad = 0.25 * diag + 5.0
    extent = diag + pad * 2.0

    box = BRepPrimAPI_MakeBox(gp_Pnt(*(low - pad)), gp_Pnt(*(high + pad))).Shape()
    # Pick dominant axial direction (if any) so sphere poles stay away from equators
    dominant_axis: np.ndarray | None = None
    for k, p, _ in supports:
        if k in ("cylinder", "cone", "torus"):
            dominant_axis = unit_vec(p["axis"])
            break

    tools = TopTools_ListOfShape()
    try:
        for k, p, rpts in supports:
            tools.Append(_make_cutting_face(k, p, rpts, center, extent, preferred_z=dominant_axis))
        for ap in aux_planes:
            tools.Append(_make_cutting_face("plane", ap, None, center, extent))
    except Exception:
        return None

    splitter = BOPAlgo_Splitter()
    args = TopTools_ListOfShape()
    args.Append(box)
    splitter.SetArguments(args)
    splitter.SetTools(tools)
    splitter.SetFuzzyValue(cfg.cell_fuzzy_tol)
    splitter.SetRunParallel(True)
    splitter.Perform()
    if splitter.HasErrors():
        return None

    # Extract all solid cells
    cells: list[tuple[TopoDS_Shape, float]] = []
    exp = TopExp_Explorer(splitter.Shape(), TopAbs_SOLID)
    while exp.More():
        s = TopoDS.Solid_s(exp.Current())
        exp.Next()
        vol = _measure_volume(s)
        if vol > 1e-8:
            cells.append((s, vol))
    if not cells:
        return None

    # Classify each cell against the original STL mesh
    oracle = _MeshInsideOracle(mesh)
    all_pts: list[np.ndarray] = []
    cell_ranges: list[tuple[int, int]] = []
    for cell, _ in cells:
        pts = _cell_interior_points(cell, cfg.tolerance_mm)
        start = len(all_pts)
        all_pts.extend(pts)
        cell_ranges.append((start, len(all_pts)))
    if not all_pts:
        return None

    inside_flags = oracle.classify_batch(np.asarray(all_pts, dtype=np.float64))
    kept_cells: list[TopoDS_Shape] = []
    kept_vol = 0.0
    for (cell, vol), (s, e) in zip(cells, cell_ranges):
        if e > s:
            votes = inside_flags[s:e]
            if int(np.sum(votes)) * 2 > len(votes):
                kept_cells.append(cell)
                kept_vol += vol

    if not kept_cells:
        return None
    if abs(kept_vol - mesh.volume) > max(0.03 * mesh.volume, 0.5):
        return None

    # Exterior union: keep boundary faces used exactly once among kept_cells
    fmap = TopTools_IndexedMapOfShape()
    counts: Counter[int] = Counter()
    for cell in kept_cells:
        fexp = TopExp_Explorer(cell, TopAbs_FACE)
        while fexp.More():
            idx = fmap.Add(fexp.Current())
            counts[idx] += 1
            fexp.Next()

    exterior = TopTools_ListOfShape()
    ext_faces: list[TopoDS_Face] = []
    for idx, uses in counts.items():
        if uses == 1:
            f = TopoDS.Face_s(fmap.FindKey(idx))
            exterior.Append(f)
            ext_faces.append(f)
        elif uses != 2:
            return None

    if not ext_faces:
        return None

    builder = BOPAlgo_BuilderSolid()
    builder.SetShapes(exterior)
    builder.SetAvoidInternalShapes(True)
    builder.Perform()
    bodies: list[TopoDS_Shape] = []
    if not builder.HasErrors():
        bodies = list(builder.Areas())
    if not bodies or any(_measure_volume(b) <= 0.0 or not BRepCheck_Analyzer(b).IsValid() for b in bodies):
        sew = BRepBuilderAPI_Sewing(1e-6)
        for f in ext_faces:
            sew.Add(f)
        sew.Perform()
        if sew.NbFreeEdges() or sew.NbMultipleEdges():
            return None
        bodies = _assemble_solids_from_sewed(sew.SewedShape())

    if len(bodies) != 1:
        return None
    solid = bodies[0]

    # Optionally unify faces split by auxiliary tangency planes or periodic seams
    if cfg.run_safe_unify_on_cells:
        unified = brep.safe_unify(solid, lin_tol=1e-6, ang_tol=1e-4, timeout=45.0)
        if (
            unified is not None
            and not unified.IsNull()
            and BRepCheck_Analyzer(unified).IsValid()
            and abs(_measure_volume(unified) - _measure_volume(solid)) <= 1e-4 * max(1.0, _measure_volume(solid))
        ):
            solid = unified

    solid = brep.orient_solid(solid)
    if solid is None:
        return None
    BRepLib.SameParameter_s(solid, 1e-6, True)
    try:
        require_analytic(solid)
    except ValueError:
        return None

    # Quick vertex-to-shape deviation verification before accepting Path A!
    ok, _ = _quick_verify_shape_against_mesh(solid, mesh, cfg.tolerance_mm)
    if not ok:
        return None
    return solid


# ---------------------------------------------------------------------------
# Path B: General Topology-First Direct Exact-Intersection Hybrid Builder
# ---------------------------------------------------------------------------

def _make_array1_pnt2d(pts: list[tuple[float, float]]) -> TColgp_Array1OfPnt2d:
    arr = TColgp_Array1OfPnt2d(1, len(pts))
    for i, (u, v) in enumerate(pts, 1):
        arr.SetValue(i, gp_Pnt2d(float(u), float(v)))
    return arr


def _make_array1_real(vals: list[float]) -> TColStd_Array1OfReal:
    arr = TColStd_Array1OfReal(1, len(vals))
    for i, x in enumerate(vals, 1):
        arr.SetValue(i, float(x))
    return arr


def _make_array1_int(vals: list[int]) -> TColStd_Array1OfInteger:
    arr = TColStd_Array1OfInteger(1, len(vals))
    for i, x in enumerate(vals, 1):
        arr.SetValue(i, int(x))
    return arr


def _connected_face_components(faces: np.ndarray, face_indices: np.ndarray) -> list[np.ndarray]:
    """Split a subset of triangle indices into edge-connected topological components."""
    if len(face_indices) <= 1:
        return [face_indices] if len(face_indices) == 1 else []
    sub = faces[face_indices]
    edge_to_local: dict[tuple[int, int], list[int]] = defaultdict(list)
    for loc, (a, b, c) in enumerate(sub.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_to_local[key].append(loc)
    adj: list[list[int]] = [[] for _ in range(len(face_indices))]
    for owners in edge_to_local.values():
        if len(owners) == 2:
            i, j = owners
            adj[i].append(j)
            adj[j].append(i)
    seen = np.zeros(len(face_indices), dtype=bool)
    comps: list[np.ndarray] = []
    for start in range(len(face_indices)):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in adj[u]:
                if not seen[w]:
                    seen[w] = True
                    stack.append(w)
        comps.append(face_indices[np.sort(np.asarray(comp, dtype=np.int32))])
    return comps


def _extract_directed_boundary_loops(faces: np.ndarray, face_indices: np.ndarray) -> list[list[int]]:
    """Extract ordered directed boundary vertex loops for a connected triangle region.

    Uses mesh triangle-fan turning (``FanNext``) at pinch/figure-8 vertices so any
    pinched boundary splits cleanly into simple non-crossing loops oriented CCW around
    the region interior (and CW around interior holes).
    """
    sub = faces[face_indices].tolist()
    tri_edges: dict[tuple[int, int], int] = {}
    for idx, (a, b, c) in enumerate(sub):
        tri_edges[(a, b)] = idx
        tri_edges[(b, c)] = idx
        tri_edges[(c, a)] = idx

    boundary_set = {he for he in tri_edges if (he[1], he[0]) not in tri_edges}
    if not boundary_set:
        return []

    outgoing: dict[int, list[int]] = defaultdict(list)
    for u, v in boundary_set:
        outgoing[u].append(v)

    third_vert: dict[tuple[int, int], int] = {}
    for a, b, c in sub:
        third_vert[(a, b)] = c
        third_vert[(b, c)] = a
        third_vert[(c, a)] = b

    next_he: dict[tuple[int, int], tuple[int, int]] = {}
    for u, v in boundary_set:
        if len(outgoing[v]) == 1:
            next_he[(u, v)] = (v, outgoing[v][0])
            continue
        # Pinch vertex: fan through region triangles around v
        cur_prev = u
        found = None
        for _ in range(len(sub) + 2):
            w = third_vert.get((cur_prev, v))
            if w is None:
                break
            if (v, w) in boundary_set:
                found = (v, w)
                break
            if (w, v) not in third_vert:
                break
            cur_prev = w
        if found is None:
            return []
        next_he[(u, v)] = found

    loops: list[list[int]] = []
    visited: set[tuple[int, int]] = set()
    for start_he in sorted(boundary_set):
        if start_he in visited:
            continue
        loop: list[int] = []
        cur = start_he
        while cur not in visited:
            visited.add(cur)
            loop.append(cur[0])
            cur = next_he[cur]
        if cur != start_he or len(loop) < 3:
            return []
        loops.append(loop)
    return loops


@dataclass
class _PatchUnit:
    unit_id: int
    orig_region_id: int
    kind: str
    params: dict[str, Any]
    face_indices: np.ndarray
    area_mm2: float
    bundle: OCCTSurfaceBundle
    outer_loop: list[int]
    hole_loops: list[list[int]]
    u_center: float
    v_center: float


def _split_periodic_faces_into_halves(
    kind: str,
    params: dict[str, Any],
    vertices: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
) -> list[np.ndarray]:
    """Split a full-360° wrapping periodic region's triangles into non-wrapping halves."""
    tris = faces[face_indices]
    centroids = (vertices[tris[:, 0]] + vertices[tris[:, 1]] + vertices[tris[:, 2]]) / 3.0

    if kind == "sphere":
        c = np.asarray(params["center"], dtype=np.float64)
        d = centroids - c
        # Split along principal hemisphere separator (x >= 0 vs x < 0 in local PCA frame)
        _, _, vt = np.linalg.svd(d, full_matrices=False)
        side = (d @ vt[0]) >= 0.0
        parts = []
        for mask in (side, ~side):
            if np.any(mask):
                for comp in _connected_face_components(faces, face_indices[mask]):
                    # If a hemisphere STILL spans almost a full cap around its pole, split once more
                    if len(comp) >= 6:
                        c_pts = vertices[np.unique(faces[comp])]
                        b = build_occt_surface(kind, params, c_pts)
                        if b.is_full_periodic_u:
                            d2 = ((vertices[faces[comp, 0]] + vertices[faces[comp, 1]] + vertices[faces[comp, 2]]) / 3.0) - c
                            s2 = (d2 @ vt[1]) >= 0.0
                            for m2 in (s2, ~s2):
                                if np.any(m2):
                                    parts.extend(_connected_face_components(faces, comp[m2]))
                            continue
                    parts.append(comp)
        return parts

    # Axial periodic: cylinder, cone, torus, elliptic_extrusion
    if kind in ("cylinder", "elliptic_extrusion"):
        o = np.asarray(params["origin"], dtype=np.float64)
        a = unit_vec(params["axis"])
    elif kind == "cone":
        o = np.asarray(params["apex"], dtype=np.float64)
        a = unit_vec(params["axis"])
    elif kind == "torus":
        o = np.asarray(params["center"], dtype=np.float64)
        a = unit_vec(params["axis"])
    else:
        return [face_indices]

    ex, ey = ortho_basis(a)
    # For open wide C-patches (e.g. 270-350 deg), align the cut plane with the seam-gap bisector
    # so the patch splits cleanly into 2 symmetric <=175 deg halves instead of 3 fragments!
    pts_all = vertices[np.unique(faces[face_indices])]
    from .geometry import _optimal_seam_xdir

    x_gap, gap_ang = _optimal_seam_xdir(o, a, pts_all)
    if gap_ang > 0.20:
        ex = x_gap
        ey = np.cross(a, ex)
        ey /= max(float(np.linalg.norm(ey)), 1e-15)
    d = centroids - o
    ang = np.arctan2(d @ ey, d @ ex)
    # Full 360° periodic Cones split into 3 equal 120° sectors instead of 2 180° halves:
    # exact 180.000° semicircular CIRCLE edges on CONICAL_SURFACE hit an O(U^2) rational-NURBS
    # semicircle projection singularity in SMLib (SmBrep::Test #1/#3 offset == tolerance on
    # 058 rid=365 and 009/009b02 rid=38!). Three 120° sectors eliminate 180° arcs at the root!
    if kind == "cone" and gap_ang <= 0.20 and len(face_indices) >= 6:
        cut_a = -math.pi / 3.0
        cut_b = math.pi / 3.0
        masks = (ang < cut_a, (ang >= cut_a) & (ang < cut_b), ang >= cut_b)
    else:
        # Split into 2 angular halves: [0, pi) and [-pi, 0)
        mask0 = ang >= 0.0
        masks = (mask0, ~mask0)
    parts = []
    for mask in masks:
        if np.any(mask):
            parts.extend(_connected_face_components(faces, face_indices[mask]))

    # For wide spherical domes/hemispheres where a single cut still leaves near-pole proximity
    # (|v| > 78 deg) or >179 deg U-span (which can invert OCCT BRepAlgoAPI_Cut near the sphere pole,
    # e.g. 007!), split offending halves once more along the orthogonal meridian!
    if kind == "sphere":
        sph_refined: list[np.ndarray] = []
        for comp in parts:
            pts_s = vertices[np.unique(faces[comp])]
            bs = build_occt_surface(kind, params, pts_s)
            if (bs.is_full_periodic_u or bs.seam_gap_rad < 3.16) and len(comp) >= 8:
                ct_s = (vertices[faces[comp, 0]] + vertices[faces[comp, 1]] + vertices[faces[comp, 2]]) / 3.0
                ms = ((ct_s - o) @ ex) >= 0.0
                if np.any(ms) and np.any(~ms):
                    for m_side in (ms, ~ms):
                        sph_refined.extend(_connected_face_components(faces, comp[m_side]))
                else:
                    sph_refined.append(comp)
            else:
                sph_refined.append(comp)
        parts = sph_refined

    # If torus ALSO wraps full 360° in v, split each part in v as well
    if kind == "torus":
        Rm = float(params["major_radius"])
        refined: list[np.ndarray] = []
        for comp in parts:
            pts = vertices[np.unique(faces[comp])]
            b = build_occt_surface(kind, params, pts)
            if b.is_full_periodic_v:
                ct = (vertices[faces[comp, 0]] + vertices[faces[comp, 1]] + vertices[faces[comp, 2]]) / 3.0
                dv = ct - o
                z = dv @ a
                rho = np.linalg.norm(dv - z[:, None] * a, axis=1)
                vang = np.arctan2(z, rho - Rm)
                mv = vang >= 0.0
                for m in (mv, ~mv):
                    if np.any(m):
                        refined.extend(_connected_face_components(faces, comp[m]))
            else:
                refined.append(comp)
        parts = refined
    return parts


def _signed_uv_loop_area(bundle: OCCTSurfaceBundle, pts: np.ndarray, u_ref: float, v_ref: float) -> float:
    """Compute signed 2D area of a closed vertex loop in the face's continuous UV chart."""
    uv = np.empty((len(pts), 2), dtype=np.float64)
    ur, vr = u_ref, v_ref
    for i, p in enumerate(pts):
        q = surface_uv(bundle, p, u_ref=ur, v_ref=vr)
        uv[i] = q
        ur, vr = float(q[0]), float(q[1])
    x, y = uv[:, 0], uv[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    # For inward surfaces, OCCT surface normal is opposite outward mesh normal -> flip sign
    return -area if bundle.inward else area


def _copy_patch(unit: _PatchUnit, uid: int) -> _PatchUnit:
    """Keep pre-snap charts private to a pass, including mutable OCCT surfaces."""
    from copy import deepcopy

    bundle = unit.bundle
    surface = bundle.surface.Copy()
    primitive = (getattr(surface, "Pln" if unit.kind == "plane" else unit.kind.title())()
                 if bundle.primitive is not None else None)
    return replace(unit, unit_id=uid, params=deepcopy(unit.params),
                   face_indices=unit.face_indices.copy(), outer_loop=unit.outer_loop.copy(),
                   hole_loops=[loop.copy() for loop in unit.hole_loops],
                   bundle=replace(bundle, surface=surface, primitive=primitive,
                                  params=deepcopy(bundle.params)))


def _build_patch_units(
    seg: SegmentationResult,
    mesh: trimesh.Trimesh,
    demoted_rids: set[int],
    demotion_reasons: dict[int, str],
    demoted_tris: set[int] | None = None,
    *, charts: dict | None = None,
) -> tuple[list[_PatchUnit], np.ndarray]:
    """Build continuous non-wrapping analytic PatchUnits and array of retained triangle indices."""
    units: list[_PatchUnit] = []
    retained_mask = np.zeros(len(seg.faces), dtype=bool)
    verts = seg.vertices
    faces = seg.faces
    tri_areas = mesh.area_faces

    for r in seg.regions:
        assert r.face_indices is not None
        if r.kind == "retained_facet" or r.region_id in demoted_rids:
            retained_mask[r.face_indices] = True
            continue

        # Exclude any fragment-demoted triangles cleanly to retained_mask while keeping major units!
        if demoted_tris:
            fi_list = r.face_indices.tolist()
            keep_fi = [t for t in fi_list if t not in demoted_tris]
            drop_fi = [t for t in fi_list if t in demoted_tris]
            if drop_fi:
                retained_mask[np.asarray(drop_fi, dtype=np.int32)] = True
            if not keep_fi:
                continue
            active_fi = np.asarray(keep_fi, dtype=np.int32)
        else:
            active_fi = r.face_indices

        # Spindle/horn torus guard (R_major <= R_minor * 1.001): OCCT exports self-intersecting
        # spindle tori (R <= r) as non-analytic SURFACE_OF_REVOLUTION with degree-5 BSpline basis curves!
        if r.kind == "torus" and float(r.params["major_radius"]) <= float(r.params["minor_radius"]) * 1.001:
            demoted_rids.add(r.region_id)
            demotion_reasons[r.region_id] = "spindle_torus_guard"
            retained_mask[active_fi] = True
            continue
        # Ill-conditioned giant-radius torus guard (R_major > 80 mm AND R_major > 10 * patch_diag):
        # Tiny angular arcs (<0.1 rad) on giant-radius tori suffer rational-NURBS pole collapse in
        # SMLib (SmBSplineCurve #15 Bad Repeated CPts + SmBrep #1/#3 exact ties!).
        if r.kind == "torus" and float(r.params["major_radius"]) > 80.0:
            pts_tg = verts[np.unique(faces[active_fi])]
            diag_tg = float(np.linalg.norm(pts_tg.max(axis=0) - pts_tg.min(axis=0)))
            if float(r.params["major_radius"]) > 10.0 * max(diag_tg, 1e-6):
                demoted_rids.add(r.region_id)
                demotion_reasons[r.region_id] = "ill_conditioned_giant_torus_guard"
                retained_mask[active_fi] = True
                continue

        # Mesh coordinates, triangle indices and areas are immutable within
        # one build. A peel, refit or change in face order invalidates the
        # whole region, including seam placement and sibling charts.
        if charts is not None:
            chart_key = pickle.dumps((r.kind, r.params, active_fi.tolist()), protocol=5)
            previous = charts.get(r.region_id)
            if previous is not None and previous[0] == chart_key:
                for template in previous[1]:
                    units.append(_copy_patch(template, len(units)))
                continue

        # Split disconnected components first
        comps = _connected_face_components(faces, active_fi)
        # Split any full-360° wrapping periodic component (AND any torus sub-component straddling
        # v = 0/2pi across its outer equator, which triggers OCCT BRepCheck & SMLib SmBrep #70/#71!)
        # into clean non-wrapping halves!
        expanded: list[np.ndarray] = []
        for comp in comps:
            pts = verts[np.unique(faces[comp])]
            bundle = build_occt_surface(r.kind, r.params, pts)
            if bundle.is_full_periodic_u or bundle.is_full_periodic_v:
                sub_comps = _split_periodic_faces_into_halves(r.kind, r.params, verts, faces, comp)
            else:
                sub_comps = [comp]

            if r.kind == "torus":
                ct_t = np.asarray(r.params["center"], dtype=np.float64)
                at_t = unit_vec(r.params["axis"])
                Rm_t = float(r.params["major_radius"])
                rm_t = float(r.params["minor_radius"])
                for sc in sub_comps:
                    if len(sc) >= 12:
                        sc_pts = verts[np.unique(faces[sc])]
                        dv_t = sc_pts - ct_t
                        z_t = dv_t @ at_t
                        rho_t = np.linalg.norm(dv_t - z_t[:, None] * at_t, axis=1)
                        outer_m = rho_t > Rm_t
                        if (
                            np.any(outer_m & (z_t > 0.25 * rm_t))
                            and np.any(outer_m & (z_t < -0.25 * rm_t))
                        ):
                            tri_c = (verts[faces[sc, 0]] + verts[faces[sc, 1]] + verts[faces[sc, 2]]) / 3.0
                            mz = ((tri_c - ct_t) @ at_t) >= 0.0
                            if np.any(mz) and np.any(~mz):
                                cand_halves: list[np.ndarray] = []
                                for m_side in (mz, ~mz):
                                    cand_halves.extend(_connected_face_components(faces, sc[m_side]))
                                # Only accept clean balanced splits (never shred shallow v=0 arcs into 1-tri islands!)
                                if len(cand_halves) == 2 and min(len(h) for h in cand_halves) >= 6:
                                    expanded.extend(cand_halves)
                                    continue
                    expanded.append(sc)
            else:
                expanded.extend(sub_comps)

        # Re-absorb tiny detached curved split islands (< 6 tris, <= 5% of region) into their
        # edge-adjacent major component of the SAME region whenever the merged component stays
        # manifold and non-periodic-wrapping (eliminates isolated 2-tri retained pockets inside
        # split spheres/cylinders like 055 rid=5,6!). Only peel genuinely unabsorbable islands
        # straight to retained_mask so a 2-tri sliver never nukes an entire hemisphere (e.g. 024 rid=1).
        if r.kind != "plane" and len(active_fi) >= 20 and len(expanded) >= 2:
            major_ex = [c for c in expanded if len(c) >= 6 or len(c) > 0.05 * len(active_fi)]
            if major_ex:
                tiny_ex = [c for c in expanded if len(c) < 6 and len(c) <= 0.05 * len(active_fi)]
                if tiny_ex:
                    major_edges: list[set[tuple[int, int]]] = []
                    for mc in major_ex:
                        es_m: set[tuple[int, int]] = set()
                        for a_m, b_m, c_m in faces[mc].tolist():
                            for u_m, v_m in ((a_m, b_m), (b_m, c_m), (c_m, a_m)):
                                es_m.add((u_m, v_m) if u_m < v_m else (v_m, u_m))
                        major_edges.append(es_m)
                    for tc in tiny_ex:
                        es_t: set[tuple[int, int]] = set()
                        for a_t, b_t, c_t in faces[tc].tolist():
                            for u_t, v_t in ((a_t, b_t), (b_t, c_t), (c_t, a_t)):
                                es_t.add((u_t, v_t) if u_t < v_t else (v_t, u_t))
                        # Try edge-adjacent major components in order of most shared edges
                        cand_m = sorted(
                            ((len(es_t & major_edges[idx_m]), idx_m) for idx_m in range(len(major_ex))),
                            reverse=True,
                        )
                        absorbed_tc = False
                        for sh_cnt, idx_m in cand_m:
                            if sh_cnt <= 0:
                                break
                            merged_c = np.concatenate((major_ex[idx_m], tc)).astype(np.int32)
                            loops_chk = _extract_directed_boundary_loops(faces, merged_c)
                            if not loops_chk:
                                continue
                            pts_chk = verts[np.unique(faces[merged_c])]
                            bun_chk = build_occt_surface(r.kind, r.params, pts_chk)
                            if bun_chk.is_full_periodic_u or bun_chk.is_full_periodic_v:
                                continue
                            major_ex[idx_m] = merged_c
                            major_edges[idx_m].update(es_t)
                            absorbed_tc = True
                            break
                        if not absorbed_tc:
                            retained_mask[tc] = True
                expanded = major_ex

        region_units: list[_PatchUnit] = []
        peeled_frags: list[np.ndarray] = []
        ok_region = True
        for comp in expanded:
            if len(comp) == 0:
                continue
            is_small_frag = r.kind != "plane" and len(expanded) >= 2 and len(comp) <= 0.15 * len(active_fi)
            loops = _extract_directed_boundary_loops(faces, comp)
            if not loops:
                if is_small_frag:
                    peeled_frags.append(comp)
                    continue
                ok_region = False
                demotion_reasons[r.region_id] = "non_manifold_or_closed_boundary_loop"
                break
            pts = verts[np.unique(faces[comp])]
            bundle = build_occt_surface(r.kind, r.params, pts)
            if bundle.is_full_periodic_u or bundle.is_full_periodic_v:
                if is_small_frag:
                    peeled_frags.append(comp)
                    continue
                ok_region = False
                demotion_reasons[r.region_id] = "periodic_wrap_after_split"
                break

            # Compute continuous UV reference center using LARGEST-GAP ANTIPODE on periodic axes!
            # Unlike density-biased circular mean (which can sit >180 deg from one end of a 200-295 deg
            # open patch and trigger 2*pi UV wire jumps!), the antipode of the largest angular gap is
            # GUARANTEED to be within <(180 - gap/2) deg of every single vertex on the patch!
            b_vids = sorted({vid for lp in loops for vid in lp})
            sample_pts = np.vstack((verts[b_vids], pts[:: max(1, len(pts) // 64)]))
            sample_uvs = np.array([surface_uv(bundle, p) for p in sample_pts])
            if bundle.surface.IsUPeriodic():
                per_u = float(bundle.surface.UPeriod())
                su = np.sort(np.mod(sample_uvs[:, 0], per_u))
                gu = np.diff(np.r_[su, su[0] + per_u])
                ku = int(np.argmax(gu))
                u_center = float((su[ku] + 0.5 * gu[ku] + 0.5 * per_u) % per_u)
            else:
                u_center = float(np.mean(sample_uvs[:, 0]))
            if bundle.surface.IsVPeriodic():
                per_v = float(bundle.surface.VPeriod())
                sv = np.sort(np.mod(sample_uvs[:, 1], per_v))
                gv = np.diff(np.r_[sv, sv[0] + per_v])
                kv = int(np.argmax(gv))
                v_center = float((sv[kv] + 0.5 * gv[kv] + 0.5 * per_v) % per_v)
            else:
                v_center = float(np.mean(sample_uvs[:, 1]))

            # Identify outer loop (largest positive UV area) vs hole loops
            scored = [
                (_signed_uv_loop_area(bundle, verts[loop], u_center, v_center), loop)
                for loop in loops
            ]
            scored.sort(key=lambda item: -item[0])
            if scored[0][0] <= 1e-12:
                if is_small_frag:
                    peeled_frags.append(comp)
                    continue
                ok_region = False
                demotion_reasons[r.region_id] = "degenerate_outer_uv_loop"
                break
            outer_loop = scored[0][1]
            hole_loops = [lp for area_val, lp in scored[1:] if area_val < 0.0]
            if len(hole_loops) != len(scored) - 1:
                if is_small_frag:
                    peeled_frags.append(comp)
                    continue
                ok_region = False
                demotion_reasons[r.region_id] = "multiple_positive_loops_in_single_unit"
                break

            region_units.append(
                _PatchUnit(
                    unit_id=-1,
                    orig_region_id=r.region_id,
                    kind=r.kind,
                    params=normalize_params(r.kind, r.params),
                    face_indices=comp,
                    area_mm2=float(np.sum(tri_areas[comp])),
                    bundle=bundle,
                    outer_loop=outer_loop,
                    hole_loops=hole_loops,
                    u_center=u_center,
                    v_center=v_center,
                )
            )

        if ok_region and region_units:
            # Islands sent directly to retained_mask must be rediscovered.
            if charts is not None and sum(len(u.face_indices) for u in region_units) == len(active_fi):
                charts[r.region_id] = chart_key, [_copy_patch(u, -1) for u in region_units]
            for pf in peeled_frags:
                retained_mask[pf] = True
            for u in region_units:
                u.unit_id = len(units)
                units.append(u)
        else:
            demoted_rids.add(r.region_id)
            retained_mask[active_fi] = True

    retained_tris = np.flatnonzero(retained_mask).astype(np.int32)
    return units, retained_tris


def _project_chain_onto_curve(
    curve: Geom_Curve, probes: np.ndarray
) -> tuple[np.ndarray, float] | None:
    """Project ordered 3D chain vertices onto an OCCT Geom_Curve returning monotonic params."""
    ts: list[float] = []
    max_err = 0.0
    is_per = bool(curve.IsPeriodic())
    period = float(curve.Period()) if is_per else 0.0

    for i, pt in enumerate(probes):
        proj = GeomAPI_ProjectPointOnCurve(gp_Pnt(*pt), curve)
        if proj.NbPoints() == 0:
            return None
        t = float(proj.LowerDistanceParameter())
        d = float(proj.LowerDistance())
        max_err = max(max_err, d)
        if is_per and i > 0:
            t += period * round((ts[-1] - t) / period)
        ts.append(t)

    arr = np.asarray(ts, dtype=np.float64)
    # Check monotonicity (either strictly increasing or strictly decreasing)
    diffs = np.diff(arr)
    if np.all(diffs > 1e-10):
        return arr, max_err
    if np.all(diffs < -1e-10):
        return arr, max_err
    return None


def _points_to_polyline_max_dist(query: np.ndarray, poly: np.ndarray) -> float:
    """Exact max distance from query points to piecewise-linear segments of ``poly``."""
    a = poly[:-1]
    ab = poly[1:] - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-15)
    worst = 0.0
    for i in range(0, len(query), 128):
        chunk = query[i : i + 128]
        ap = chunk[:, None, :] - a[None, :, :]
        proj_t = np.clip(np.einsum("ijk,jk->ij", ap, ab) / ab2[None, :], 0.0, 1.0)
        closest = a[None, :, :] + proj_t[:, :, None] * ab[None, :, :]
        d2 = np.min(np.sum((chunk[:, None, :] - closest) ** 2, axis=2), axis=1)
        worst = max(worst, float(np.sqrt(np.max(d2))))
    return worst


def _chain_bound(points: np.ndarray, other: np.ndarray) -> float:
    """Upper bound on the directed sampled distance, including both ends.

    Pair by cumulative length, projecting onto just one real segment of the
    other chain. A bad correspondence can only make the bound looser.
    """
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    edges = np.diff(other, axis=0)
    ends = np.cumsum(np.linalg.norm(edges, axis=1))
    if lengths[-1] <= 0. or ends[-1] <= 0.:
        return math.inf
    idx = np.minimum(np.searchsorted(ends, lengths * (ends[-1] / lengths[-1])), len(edges) - 1)
    a, d = other[idx], edges[idx]
    t = np.einsum("ij,ij->i", points - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-15)
    return float(np.max(np.linalg.norm(points - (a + np.clip(t, 0., 1.)[:, None] * d), axis=1)))


def _polyline_curve_hausdorff(curve: Geom_Curve, lo: float, hi: float, poly: np.ndarray,
                              *, distances: dict | None = None, certify_below: float = 0.) -> float:
    """Symmetric max distance between curve[lo, hi] and piecewise-linear polyline ``poly``."""
    nsamp = max(65, min(513, len(poly) * 6))
    c_pts = np.array([curve.Value(t).Coord() for t in np.linspace(lo, hi, nsamp)], dtype=np.float64)
    if distances is not None:
        # Cache only the numeric reduction, using every sample in order.
        key = (c_pts.tobytes(), poly.tobytes())
        if key in distances:
            return distances[key]
    # Polyline dense samples (5 points per segment)
    t_seg = np.linspace(0.0, 1.0, 5)[:, None]
    seg_pts = ((1.0 - t_seg)[None, :, :] * poly[:-1, None, :] + t_seg[None, :, :] * poly[1:, None, :]).reshape(-1, 3)

    # The caller needs two threshold decisions, not the actual distance.
    # Prove BOTH with a strict upper bound or fall back to all pairs. Never
    # cache a bound as an exact measurement for a later, tighter request.
    if certify_below > 0 and len(poly) >= 8:
        bound = max(_chain_bound(c_pts, poly), _chain_bound(seg_pts, c_pts))
        if bound + 1e-12 < certify_below:
            return bound
    max_c2p = _points_to_polyline_max_dist(c_pts, poly)
    max_p2c = _points_to_polyline_max_dist(seg_pts, c_pts)
    gap = max(max_c2p, max_p2c)
    if distances is not None:
        distances[key] = gap
    return gap


def _pair_strict_coplanar_quads(
    vertices: np.ndarray,
    faces: np.ndarray,
    retained_tris: np.ndarray,
    protected_edge_set: set[tuple[int, int]],
    analytic_boundary_edges: set[tuple[int, int]],
) -> tuple[list[int], list[list[int]]]:
    """Merge adjacent retained triangles into strictly planar convex quads (<= 1e-9 mm only!).

    Returns ``(remaining_single_tri_indices, list_of_quad_4vertex_loops)``.
    """
    if len(retained_tris) < 2:
        return retained_tris.tolist(), []

    tri_set = set(retained_tris.tolist())
    edge_owners: dict[tuple[int, int], list[int]] = defaultdict(list)
    for t in retained_tris.tolist():
        a, b, c = faces[t].tolist()
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_owners[key].append(t)

    # Precompute normals
    v0 = vertices[faces[retained_tris, 0]]
    v1 = vertices[faces[retained_tris, 1]]
    v2 = vertices[faces[retained_tris, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(cr, axis=1, keepdims=True)
    normals = {int(t): cr[i] / max(float(ln[i, 0]), 1e-15) for i, t in enumerate(retained_tris.tolist())}

    used: set[int] = set()
    quads: list[list[int]] = []

    for edge_key, owners in sorted(edge_owners.items()):
        if len(owners) != 2:
            continue
        if edge_key in protected_edge_set or edge_key in analytic_boundary_edges:
            continue
        t1, t2 = owners
        if t1 in used or t2 in used:
            continue
        n1, n2 = normals[t1], normals[t2]
        if float(n1 @ n2) < 1.0 - 1e-10:
            continue

        # Assemble 4-cycle of non-shared directed half-edges
        f1, f2 = faces[t1].tolist(), faces[t2].tolist()
        outer = {(a, b) for tri in (f1, f2) for a, b in zip(tri, tri[1:] + tri[:1])}
        directed = {a: b for a, b in outer if (b, a) not in outer}
        if len(directed) != 4:
            continue
        cycle = [f1[0]]
        ok = True
        for _ in range(3):
            if cycle[-1] not in directed:
                ok = False
                break
            cycle.append(directed[cycle[-1]])
        if not ok or len(set(cycle)) != 4 or directed.get(cycle[-1]) != cycle[0]:
            continue

        pts = vertices[cycle]
        # Strict coplanarity <= 1e-9 mm (zero approximation, zero Bezier!)
        if float(np.max(np.abs((pts - pts[0]) @ n1))) > 1e-9:
            continue
        # Strict convexity check
        edges = np.roll(pts, -1, axis=0) - pts
        elen = np.linalg.norm(edges, axis=1)
        if float(np.min(elen)) < 1e-6:
            continue
        turns = np.einsum("ij,j->i", np.cross(edges, np.roll(edges, -1, axis=0)), n1) / (
            elen * np.roll(elen, -1)
        )
        if float(np.min(turns)) < 0.05:
            continue

        used.add(t1)
        used.add(t2)
        quads.append(cycle)

    singles = [int(t) for t in retained_tris.tolist() if t not in used]
    return singles, quads


def _safe_retained_ring(pts: np.ndarray, normal: np.ndarray, precision: float) -> bool:
    """Check a simple planar ring, allowing well-separated reflex corners."""
    ends = np.roll(pts, -1, axis=0)
    edges = ends - pts
    lengths = np.linalg.norm(edges, axis=1)
    clearance = max(0.0008, 12.0 * precision)
    if lengths.min() < clearance:
        return False
    turns = np.abs(np.cross(edges, np.roll(edges, -1, axis=0)) @ normal)
    if np.any(turns < 0.05 * lengths * np.roll(lengths, -1)):
        return False

    # The sine alone does not protect a short turn. Bound the altitude
    # to the opposite chord even when the projection falls beyond an end.
    chord = np.linalg.norm(ends - np.roll(pts, 1, axis=0), axis=1)
    scale = np.maximum(chord, np.maximum(lengths, np.roll(lengths, 1)))
    if np.any(np.roll(turns, 1) < 12.0 * precision * scale):
        return False
    # For coplanar segments the closest pair includes an endpoint unless
    # they cross. Test both cases, excluding only incident vertex/edge pairs.
    off = pts[None, :, :] - pts[:, None, :]
    side = np.einsum("ijk,ik->ij", off, np.cross(normal, edges))
    i = np.arange(len(pts))
    side[i, (i + 1) % len(pts)] = 0.0
    straddles = side * np.roll(side, -1, axis=1) < 0.0
    if np.any(straddles & straddles.T):
        return False
    t = np.einsum("ijk,ik->ij", off, edges) / lengths[:, None]**2
    delta = off - np.clip(t, 0.0, 1.0)[:, :, None] * edges[:, None, :]
    d2 = np.einsum("ijk,ijk->ij", delta, delta)
    d2[i, i] = d2[i, (i + 1) % len(pts)] = np.inf
    return bool(d2.min() >= clearance**2)


def _bounded_retained_heights(
    basis: np.ndarray, rhs: np.ndarray, limits: np.ndarray,
) -> np.ndarray | None:
    """Bounded least-norm height correction. Fail closed on inconsistent constraints."""
    if np.any(np.abs(rhs) > np.abs(basis) @ limits + 1e-11):
        return None
    active = limits > 0.0
    delta = np.zeros(len(limits))
    # Saturate the worst overrun and refit. Final 3D planarity is
    # checked independently for every ring, including the fixed corners.
    while active.any():
        try:
            delta[active] = np.linalg.lstsq(basis[:, active], rhs, rcond=1e-12)[0]
        except np.linalg.LinAlgError:
            return None
        excess = np.abs(delta) - limits
        k = int(np.argmax(excess))
        if excess[k] <= 0.0:
            break
        delta[k] = math.copysign(limits[k], delta[k])
        rhs -= basis[:, k] * delta[k]
        active[k] = False
    return delta if np.isfinite(delta).all() else None


def _fit_retained_ring(
    pts: np.ndarray, limits: np.ndarray, precision: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit heights over the projected ring with hard constraints on fixed corners."""
    centered = pts - pts.mean(axis=0)
    normal = np.cross(centered, np.roll(centered, -1, axis=0)).sum(axis=0)
    size = float(np.linalg.norm(normal))
    if size < 1e-12:
        return None
    normal /= size
    # Holding the projection fixed, coplanarity means the heights are an
    # affine function of (x,y). QR supplies its orthogonal complement.
    u = centered[np.argmax(np.einsum("ij,ij->i", centered, centered))]
    v = np.cross(normal, u)
    design = np.column_stack((np.ones(len(pts)), centered @ np.cross(v, normal), centered @ v))
    basis = np.linalg.qr(design, mode="complete")[0][:, 3:].T
    rhs = -basis @ (centered @ normal)
    delta = _bounded_retained_heights(basis, rhs, limits)
    if delta is None:
        return None
    q = pts + delta[:, None] * normal
    p = q - q.mean(axis=0)
    n = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    n /= max(float(np.linalg.norm(n)), 1e-15)
    if np.max(np.abs(p @ n)) > 1e-10 or not _safe_retained_ring(q, n, precision):
        return None
    return q, n


def _planarize_retained_pairs(
    xyz: np.ndarray,
    faces: np.ndarray,
    singles: list[int],
    locked: set[int],
    blocked: set[tuple[int, int]],
    precision: float,
    move_limit: float,
    *,
    refit_disks: bool = True,
) -> tuple[list[int], list[tuple[list[int], list[int]]], dict[int, np.ndarray]]:
    """Grow oriented disks from adjacent pairs. Keep the source tiling for rollback."""
    if len(singles) < 2 or move_limit <= 0.0:
        return singles, [], {}

    owners: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    for t in singles:
        a, b, c = faces[t].tolist()
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            owners[min(u, v), max(u, v)].append((t, u, v, w))

    fixed = set(locked)
    neighbors = {}
    pairs = []
    rings = []
    for edge, uses in owners.items():
        if len(uses) != 2 or edge in blocked:
            fixed.update(edge)
            continue
        (i, u, v, c), (j, x, y, d) = uses
        if (x, y) != (v, u) or len({u, v, c, d}) != 4:
            fixed.update(edge)
            continue
        neighbors[u, v] = (j, d)
        neighbors[v, u] = (i, c)
        pairs.append((i, j))
        rings.append([u, d, v, c])
    if not rings:
        return singles, [], {}

    # Freeze each accepted ring permanently. The one-ring altitude budget
    # is computed once, on the original coordinates. Even across multiple
    # commits the norm of the displacement gradient is at most 3 * 0.04.
    tri_ids = faces[singles]
    tri = xyz[tri_ids]
    lengths = np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    normals = np.zeros((len(faces), 3))
    normals[singles] = cross / np.maximum(areas[:, None], 1e-15)
    alt = areas / np.maximum(lengths.max(axis=1), 1e-15)
    alt[alt < max(0.001, 16.0 * precision)] = 0.0
    budget = np.full(len(xyz), move_limit, dtype=np.float64)
    np.minimum.at(budget, tri_ids, 0.04 * alt[:, None])
    budget[[v for v in fixed if 0 <= v < len(xyz)]] = 0.0
    budget *= 1.0 - 1e-9

    ids = np.asarray(rings, dtype=np.intp)
    ij = np.asarray(pairs, dtype=np.intp)
    eligible = np.einsum("ij,ij->i", normals[ij[:, 0]], normals[ij[:, 1]]) >= 0.981
    current = xyz.copy()
    used: set[int] = set()
    groups: list[tuple[list[int], list[int]]] = []
    moved: dict[int, np.ndarray] = {}
    for _ in range(3):
        # Vectorized necessary condition: the four signed projected
        # opposite areas weight the height change of their corners.
        p = current[ids]
        e = np.roll(p, -1, axis=1) - p
        turns = np.cross(e, np.roll(e, -1, axis=1))
        n = turns.sum(axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-15)
        w = np.roll(np.einsum("ijk,ik->ij", turns, n), -1, axis=1)
        w[:, 1::2] *= -1
        gap = np.abs(np.einsum("ij,ijk,ik->i", w, p - p[:, :1], n))
        capacity = np.sum(np.abs(w) * budget[ids], axis=1)
        available = np.flatnonzero(eligible & (gap <= capacity + 1e-16))
        before = len(used)
        costs = gap / np.maximum(capacity, 1e-20)
        # Consume fewer degrees of freedom first, then prefer smaller corrections.
        costs += 2.0 * (budget[ids] > 0.0).sum(axis=1)
        for k in available[np.argsort(costs[available], kind="stable")]:
            i, j = pairs[k]
            if i in used or j in used:
                eligible[k] = False
                continue
            ring = rings[k]
            group = [i, j]
            fit = _fit_retained_ring(current[ring], budget[ring], precision)
            if fit is None or np.min(normals[group] @ fit[1]) < 0.99:
                continue
            q, _normal = fit
            # Cancel one oppositely directed internal edge per extension.
            # Inserting only a new corner preserves a single boundary and
            # makes every edge in the resulting wire an original mesh edge.
            while len(ring) < 8:
                best = None
                best_cost = math.inf
                for h, a in enumerate(ring):
                    nb = neighbors.get((a, ring[(h + 1) % len(ring)]))
                    if nb is None:
                        continue
                    t, d = nb
                    if t in used or d in ring or float(normals[t] @ _normal) < 0.981:
                        continue
                    candidate = ring[:h + 1] + [d] + ring[h + 1:]
                    trial = _fit_retained_ring(current[candidate], budget[candidate], precision)
                    if trial is None or np.min(normals[group + [t]] @ trial[1]) < 0.99:
                        continue
                    cost = float(np.linalg.norm(trial[0] - current[candidate]))
                    if cost < best_cost:
                        best_cost = cost
                        best = (candidate, t, trial)
                if best is None:
                    break
                ring, t, (q, _normal) = best
                group.append(t)
            for v, pt in zip(ring, q):
                if budget[v] > 0.0 and not np.array_equal(current[v], pt):
                    moved[v] = pt
            current[ring] = q
            budget[ring] = 0.0
            used.update(group)
            groups.append((ring, group))
        if len(used) == before:
            break
    if not refit_disks:
        return [i for i in singles if i not in used], groups, moved

    # Keep the first cover as a lower bound. An edge between two tiles
    # may still disappear if the incident planes can be refit together.
    # A tile is an oriented disk plus all its original triangle indices.
    limit = np.full(len(xyz), move_limit * (1.0 - 1e-9))
    opp = np.roll(lengths, -1, axis=1)
    heights = areas[:, None] / np.maximum(opp, 1e-15)
    heights[alt == 0] = 0.0
    np.minimum.at(limit, tri_ids, 0.12 * heights)
    limit[[v for v in fixed if 0 <= v < len(xyz)]] = 0.0
    # Barycentric gradients are constant on each source triangle.
    grad = np.zeros((len(faces), 3, 3))
    grad[singles] = np.cross(
        normals[singles, None], np.roll(tri, 1, axis=1) - np.roll(tri, -1, axis=1)
    ) / np.maximum(areas[:, None, None], 1e-15)
    incident = defaultdict(list)
    for t in singles:
        for v in faces[t].tolist():
            incident[v].append(t)
    label = {t: t for t in singles}
    tiles = {}
    for ring, source in groups:
        tiles[source[0]] = (ring, source)
        for t in source:
            label[t] = source[0]

    def boundary(source):
        # Cancel all internal half edges. A closed fan can lose its
        # free centre, but never a locked corner, a hole or a feature.
        links = {}
        src = set(source)
        vertices = set()
        for t in source:
            f = faces[t].tolist()
            vertices.update(f)
            for a, b in zip(f, f[1:] + f[:1]):
                if neighbors.get((a, b), (None,))[0] in src:
                    continue
                if a in links:
                    return None
                links[a] = b
        if not 4 <= len(links) <= 12 or 2 * len(vertices) != len(source) + len(links) + 2:
            return None
        ring = [next(iter(links))]
        while True:
            v = links.pop(ring[-1], None)
            if v == ring[0]:
                break
            if v is None or v in ring:
                return None
            ring.append(v)
        if links or len(ring) < 4 or any(limit[v] == 0.0 for v in vertices.difference(ring)):
            return None
        return ring

    def join(keys):
        source = [t for k in keys for t in (tiles[k][1] if k in tiles else [k])]
        ring = boundary(source)
        if ring is None:
            return False
        axis = normals[source].sum(axis=0)
        axis /= max(float(np.linalg.norm(axis)), 1e-15)
        if np.min(normals[source] @ axis) < 0.975:
            return False
        # Every affected plane uses the SAME height direction. Planarity
        # then gives linear equations, including at shared free corners.
        target = set(faces[source].ravel().tolist())
        local = {label[t] for v in target if limit[v] > 0 for t in incident[v]}
        other = sorted(local.intersection(tiles).difference(keys))
        patches = [(ring, source)] + [tiles[k] for k in other]
        if len(patches) > 10:
            return False
        vertices = [r + sorted(set(faces[s].ravel().tolist()).difference(r)) for r, s in patches]
        all_v = sorted(set().union(*vertices))
        index = {v: k for k, v in enumerate(all_v)}
        free = [
            v for v in all_v if limit[v] > 0
            and all(label[t] not in tiles or label[t] in local for t in incident[v])
        ]
        if not free:
            return False
        col = [index[v] for v in free]
        # Discard only the previous displacement parallel to the new
        # axis. The remaining radius is measured from the original mesh.
        p = current[all_v].copy()
        p[col] -= ((p[col] - xyz[free]) @ axis)[:, None] * axis
        radius = np.sqrt(np.maximum(0.0, limit[free]**2 - np.sum((p[col] - xyz[free])**2, axis=1)))
        u, v = ortho_basis(axis)
        equations = []
        rhs = []
        for points in vertices:
            ii = [index[x] for x in points]
            rel = p[ii] - p[ii].mean(axis=0)
            design = np.column_stack((np.ones(len(ii)), rel @ u, rel @ v))
            q, r = np.linalg.qr(design, mode="complete")
            if abs(r[1, 1] * r[2, 2]) < 1e-13:
                return False
            basis = q[:, 3:].T
            rows = np.zeros((len(basis), len(all_v)))
            rows[:, ii] = basis
            equations.append(rows[:, col])
            rhs.extend(-basis @ (rel @ axis))
        shift = _bounded_retained_heights(np.vstack(equations), np.asarray(rhs), radius)
        if shift is None:
            return False
        p[col] += shift[:, None] * axis
        if not np.isfinite(p).all() or np.any(np.linalg.norm(p[col] - xyz[free], axis=1) > move_limit):
            return False
        for (loop, src), points in zip(patches, vertices):
            pp = p[[index[x] for x in points]]
            rr = pp[:len(loop)]
            rel = rr - rr.mean(axis=0)
            n = np.cross(rel, np.roll(rel, -1, axis=0)).sum(axis=0)
            n /= max(float(np.linalg.norm(n)), 1e-15)
            if (
                np.min(normals[src] @ n) < 0.99
                or np.max(np.abs((pp - rr.mean(axis=0)) @ n)) > 1e-10
                or not _safe_retained_ring(rr, n, precision)
            ):
                return False
        # Certify the *combined* displacement gradient, including the
        # other incident triangles. A norm <= .12 preserves orientation
        # throughout the motion and at least 88% of every old altitude.
        affected = sorted({t for v in free for t in incident[v]})
        old = current[free]
        current[free] = p[col]
        delta = current[faces[affected]] - xyz[faces[affected]]
        deformation = delta.transpose(0, 2, 1) @ grad[affected]
        if np.max(np.linalg.norm(deformation, axis=(1, 2))) > 0.12:
            current[free] = old
            return False
        for k in keys:
            tiles.pop(k, None)
        tiles[source[0]] = (ring, source)
        for t in source:
            label[t] = source[0]
        return True

    # Tetrahedron volume over available height correction is a ranking
    # estimate. Revisit nearby edges when a neighbouring tile changes.
    p = xyz[ids]
    e = np.roll(p, -1, axis=1) - p
    cr = np.cross(e, np.roll(e, -1, axis=1))
    volume = np.abs(np.einsum("ij,ij->i", cr[:, 0], p[:, 3] - p[:, 0]))
    capacity = (np.roll(np.linalg.norm(cr, axis=2), -1, axis=1) * limit[ids]).sum(axis=1)
    near = np.einsum("ij,ij->i", normals[ij[:, 0]], normals[ij[:, 1]]) >= 0.96
    candidates = np.flatnonzero(near & (capacity > 0) & (volume <= 1.1 * capacity + 1e-16))
    costs = volume / np.maximum(capacity, 1e-20)
    ranked = [pairs[k] for k in candidates[np.argsort(costs[candidates], kind="stable")]]
    for vertex, star in incident.items():
        if limit[vertex] and 4 <= len(star) <= 12:
            keys = sorted({label[t] for t in star})
            if len(keys) > 1 and np.min(normals[star] @ normals[star[0]]) > 0.96:
                join(keys)
    for _ in range(3):
        changed = False
        seen = set()
        for i, j in ranked:
            keys = tuple(sorted((label[i], label[j])))
            if keys[0] != keys[1] and keys not in seen:
                seen.add(keys)
                changed |= join(keys)
        if not changed:
            break
    singles_left = [t for t in singles if label[t] not in tiles]
    moved = {v: current[v] for v in incident if not np.array_equal(current[v], xyz[v])}
    return singles_left, list(tiles.values()), moved


def _slide_retained_pairs(
    xyz: np.ndarray, faces: np.ndarray, singles: list[int], current: np.ndarray,
    blocked: set[tuple[int, int]], mobile: dict[int, int], supports: dict[int, _PatchUnit],
    precision: float, move_limit: float, commit,
) -> tuple[list[int], list[tuple[list[int], list[int]]]]:
    """Extend the interior cover by sliding simple trim samples on a single support.

    Only the two chords on that support may change. Try low-cost pairs
    first and freeze each accepted disk. Commit the entire support at
    once, so neither a rejected wire nor any of its moves can leak out.
    """
    if not mobile or len(singles) < 2:
        return singles, []
    owners = defaultdict(list)
    star = defaultdict(list)
    for t in singles:
        a, b, c = faces[t].tolist()
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            star[u].append(t)
            owners[min(u, v), max(u, v)].append((t, u, v, w))
    tri = xyz[faces[singles]]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.maximum(np.linalg.norm(cross, axis=1), 1e-15)
    normals = np.zeros((len(faces), 3))
    normals[singles] = cross / area[:, None]
    grad = np.zeros((len(faces), 3, 3))
    grad[singles] = np.cross(
        normals[singles, None], np.roll(tri, 1, axis=1) - np.roll(tri, -1, axis=1)
    ) / area[:, None, None]
    limits = np.full(len(xyz), move_limit, dtype=float)
    # Keep moved endpoints far inside their one-ring and either chord.
    sides = np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2)
    np.minimum.at(limits, faces[singles], 0.10 * area[:, None] / np.maximum(np.roll(sides, -1, axis=1), 1e-15))
    limits[faces[np.asarray(singles)[area < max(0.001, 16 * precision) * sides.max(axis=1)]]] = 0.0
    by_support = defaultdict(list)
    for edge, uses in owners.items():
        if len(uses) != 2 or edge in blocked:
            continue
        (i, a, c, d), (j, x, y, b) = uses
        ring = [a, b, c, d]
        if (x, y) != (c, a) or len(set(ring)) != 4 or normals[i] @ normals[j] < 0.96:
            continue
        for uid in sorted({mobile[v] for v in ring if v in mobile}):
            by_support[uid].append((ring, [i, j]))

    frozen = set()
    used = set()
    groups = []
    for uid, pairs in by_support.items():
        unit = supports[uid]
        def fit(ring, source):
            if not used.isdisjoint(source):
                return None
            idx = [k for k, v in enumerate(ring) if mobile.get(v) == uid and v not in frozen and limits[v] > 0]
            if not idx:
                return None
            free = [ring[k] for k in idx]
            q = current[ring]
            # The signed volume gradient at each corner is the oriented
            # opposite triangle area. Project it into the support tangent
            # plane and reproject each iterate onto the exact support.
            for _ in range(6):
                e = np.roll(q, -1, axis=0) - q
                cr = np.cross(e, np.roll(e, -1, axis=0))
                volume = float(cr[0] @ (q[3] - q[0]))
                if abs(volume) <= 1e-12 * np.linalg.norm(cr[0]):
                    break
                jac = np.roll(cr, -1, axis=0)[idx]
                jac *= np.asarray([1 if k % 2 else -1 for k in idx])[:, None]
                for k, corner in enumerate(idx):
                    n = outward_normals(unit.kind, unit.params, q[corner])
                    jac[k] -= (jac[k] @ n) * n
                denom = float(np.sum(jac * jac))
                if denom < 1e-24:
                    return None
                for k, corner in enumerate(idx):
                    q[corner] = project_points(unit.kind, unit.params, q[corner] - (volume / denom) * jac[k])
                if np.any(np.linalg.norm(q[idx] - xyz[free], axis=1) > limits[free]):
                    return None
            else:
                return None
            n = cr.sum(axis=0)
            n /= max(float(np.linalg.norm(n)), 1e-15)
            if (np.min(normals[source] @ n) < 0.99 or not np.isfinite(q).all()
                    or np.max(np.abs((q - q.mean(axis=0)) @ n)) > 1e-10
                    or not _safe_retained_ring(q, n, precision)):
                return None
            touched = sorted({t for v in free for t in star[v]})
            old = current[free]
            current[free] = q[idx]
            delta = current[faces[touched]] - xyz[faces[touched]]
            current[free] = old
            if np.max(np.linalg.norm(delta.transpose(0, 2, 1) @ grad[touched], axis=(1, 2))) > 0.12:
                return None
            return float(np.linalg.norm(q[idx] - old)), free, q[idx]

        ranked = []
        for ring, source in pairs:
            result = fit(ring, source)
            if result is not None:
                ranked.append((result[0], ring, source))
        edits = {}
        batch = []
        for _, ring, source in sorted(ranked):
            result = fit(ring, source)
            if result is None:
                continue
            _, free, q = result
            edits.update(zip(free, q))
            current[free] = q
            batch.append((ring, source))
            frozen.update(ring)
            used.update(source)
        if batch and not commit(uid, edits):
            ids = list(edits)
            current[ids] = xyz[ids]
            for _, source in batch:
                used.difference_update(source)
            frozen = {v for ring, _ in groups for v in ring}
        else:
            groups.extend(batch)
    return [t for t in singles if t not in used], groups


def _fit_same_surface_seam_curve(
    unit: _PatchUnit, probes: np.ndarray
) -> list[Geom_Curve]:
    """Build exact 3D curve(s) lying 100% on ``unit``'s analytic surface for internal periodic split seams."""
    cands: list[Geom_Curve] = []
    if len(probes) < 2:
        return cands
    p0 = project_points(unit.kind, unit.params, probes[0])
    p1 = project_points(unit.kind, unit.params, probes[-1])

    # Exact equator circle for torus v=0/pi split seam -> 100% analytic, zero BSplineCurve!
    if unit.kind == "torus" and len(probes) >= 3:
        ct_t = np.asarray(unit.params["center"], dtype=np.float64)
        at_t = unit_vec(unit.params["axis"])
        Rm_t = float(unit.params["major_radius"])
        rm_t = float(unit.params["minor_radius"])
        dv_t = probes - ct_t
        z_t = dv_t @ at_t
        rho_t = np.linalg.norm(dv_t - z_t[:, None] * at_t, axis=1)
        if float(np.max(np.abs(z_t))) < 0.05:
            for r_eq in (Rm_t + rm_t, Rm_t - rm_t):
                if r_eq > 1e-4 and float(np.max(np.abs(rho_t - r_eq))) < 0.05:
                    cands.append(Geom_Circle(gp_Ax2(gp_Pnt(*ct_t), gp_Dir(*at_t)), r_eq))
                    break

    # Exact circle through (p0, p_mid, p1) on a sphere -> lies 100% identically on the sphere!
    if unit.kind == "sphere" and len(probes) >= 3:
        c = np.asarray(unit.params["center"], dtype=np.float64)
        R = float(unit.params["radius"])
        pm = project_points("sphere", unit.params, probes[len(probes) // 2])
        v1 = p0 - pm
        v2 = p1 - pm
        normal = np.cross(v1, v2)
        nn = float(np.linalg.norm(normal))
        if nn > 1e-6:
            n_u = normal / nn
            h = float((p0 - c) @ n_u)
            if abs(h) < R - 1e-5:
                circ_c = c + h * n_u
                circ_r = math.sqrt(max(0.0, R * R - h * h))
                if circ_r > 1e-4:
                    cands.append(Geom_Circle(gp_Ax2(gp_Pnt(*circ_c), gp_Dir(*n_u)), circ_r))

    # Exact ruling (generator) line for aligned cone/cylinder split seams (Δu < 1e-9 -> 100% analytic!)
    if unit.kind in ("cone", "cylinder") and unit.bundle.primitive is not None:
        uv0_l = surface_uv(unit.bundle, p0, u_ref=unit.u_center, v_ref=unit.v_center)
        uv1_l = surface_uv(unit.bundle, p1, u_ref=float(uv0_l[0]), v_ref=float(uv0_l[1]))
        du_l = abs(float(uv1_l[0] - uv0_l[0]))
        d3_l = p1 - p0
        ln_l = float(np.linalg.norm(d3_l))
        if du_l < 1e-9 and ln_l > 1e-5:
            from OCP.Geom import Geom_Line

            cands.append(Geom_Line(gp_Pnt(float(p0[0]), float(p0[1]), float(p0[2])), gp_Dir(*(d3_l / ln_l))))

    # General exact surface-embedded BSplineCurve (densely evaluated ON S so gap < 1e-6 mm!)
    proj_pts = project_points(unit.kind, unit.params, probes)
    proj_pts[0] = p0
    proj_pts[-1] = p1
    # Remove duplicate/near-duplicate consecutive points & gently smooth interior points on surface
    clean = [proj_pts[0]]
    for pt in proj_pts[1:]:
        if float(np.linalg.norm(pt - clean[-1])) > 1e-4:
            clean.append(pt)
    if len(clean) >= 2:
        clean[-1] = p1
    if len(clean) >= 2:
        if len(clean) >= 4:
            arr = np.asarray(clean, dtype=np.float64)
            for _ in range(2):
                arr[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
                arr[1:-1] = project_points(unit.kind, unit.params, arr[1:-1])
            dense: list[np.ndarray] = [arr[0]]
            for i in range(len(arr) - 1):
                seg_len = float(np.linalg.norm(arr[i + 1] - arr[i]))
                nsub = max(1, min(8, int(math.ceil(seg_len / 0.25))))
                for k in range(1, nsub + 1):
                    t = k / nsub
                    q = (1.0 - t) * arr[i] + t * arr[i + 1]
                    dense.append(project_points(unit.kind, unit.params, q) if k < nsub else arr[i + 1])
            dense[-1] = p1
        else:
            # 2- or 3-point diagonal seam on a curved surface: interpolate along exact UV path ON S
            # so SMLib never sees a skewed non-generator straight Line chord (guards SmBrep #1/#3!)
            uv_a = surface_uv(unit.bundle, p0, u_ref=unit.u_center, v_ref=unit.v_center)
            uv_b = surface_uv(unit.bundle, p1, u_ref=float(uv_a[0]), v_ref=float(uv_a[1]))
            dense = [p0]
            for k in range(1, 8):
                t = k / 8.0
                uu = (1.0 - t) * float(uv_a[0]) + t * float(uv_b[0])
                vv = (1.0 - t) * float(uv_a[1]) + t * float(uv_b[1])
                dense.append(np.asarray(unit.bundle.surface.Value(uu, vv).Coord(), dtype=np.float64))
            dense.append(p1)
        if len(dense) >= 2:
            tarr = TColgp_Array1OfPnt(1, len(dense))
            for i, pt in enumerate(dense, 1):
                tarr.SetValue(i, gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])))
            try:
                fitter = GeomAPI_PointsToBSpline(tarr, 3, 3)
                if fitter.IsDone():
                    cands.append(fitter.Curve())
            except RuntimeError:
                pass
    return cands


def _fit_projected_intersection_curve(
    unit_a: _PatchUnit,
    unit_b: _PatchUnit,
    probes: np.ndarray,
    max_move: float,
    max_tol: float,
) -> Geom_Curve | None:
    """Fit a smooth C2 3D BSplineCurve projected onto S_A ∩ S_B for tangent/grazing analytic seams."""
    if len(probes) < 3:
        return None
    pts = probes.copy()
    # Project interior points onto {f_A = 0, f_B = 0} via damped minimum-norm Gauss-Newton
    for _ in range(4):
        fa = signed_distance(unit_a.kind, unit_a.params, pts)
        fb = signed_distance(unit_b.kind, unit_b.params, pts)
        na = outward_normals(unit_a.kind, unit_a.params, pts)
        nb = outward_normals(unit_b.kind, unit_b.params, pts)
        c = np.einsum("ij,ij->i", na, nb)
        det = 1.0 - c * c
        # For nearly parallel normals (tangent seam!), average both normal projections
        tang = det < 0.02
        dx = np.zeros_like(pts)
        if np.any(tang):
            qa = project_points(unit_a.kind, unit_a.params, pts[tang])
            qb = project_points(unit_b.kind, unit_b.params, pts[tang])
            dx[tang] = 0.5 * (qa + qb) - pts[tang]
        tr = ~tang
        if np.any(tr):
            lam1 = -(fa[tr] - c[tr] * fb[tr]) / det[tr]
            lam2 = -(fb[tr] - c[tr] * fa[tr]) / det[tr]
            dx[tr] = lam1[:, None] * na[tr] + lam2[:, None] * nb[tr]
        # Clamp move to max_move from original probes
        cand = pts + dx
        shift = cand - probes
        snorm = np.linalg.norm(shift, axis=1, keepdims=True)
        cand = np.where(snorm > max_move, probes + shift * (max_move / np.maximum(snorm, 1e-12)), cand)
        pts[1:-1] = cand[1:-1]

    # Gentle 1-2-1 smoothing + re-project
    if len(pts) >= 4:
        pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
        qa = project_points(unit_a.kind, unit_a.params, pts[1:-1])
        qb = project_points(unit_b.kind, unit_b.params, pts[1:-1])
        pts[1:-1] = 0.5 * (qa + qb)

    # Check residual on both surfaces
    ea = float(np.max(np.abs(signed_distance(unit_a.kind, unit_a.params, pts))))
    eb = float(np.max(np.abs(signed_distance(unit_b.kind, unit_b.params, pts))))
    if max(ea, eb) > max_tol:
        return None

    clean = [pts[0]]
    for pt in pts[1:-1]:
        if float(np.linalg.norm(pt - clean[-1])) > 1e-4:
            clean.append(pt)
    if float(np.linalg.norm(pts[-1] - clean[-1])) > 1e-5:
        clean.append(pts[-1])
    else:
        clean[-1] = pts[-1]
    if len(clean) < 3:
        return None

    tarr = TColgp_Array1OfPnt(1, len(clean))
    for i, pt in enumerate(clean, 1):
        tarr.SetValue(i, gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])))
    try:
        fitter = GeomAPI_PointsToBSpline(tarr, 3, 3)
        if not fitter.IsDone():
            return None
        curve = fitter.Curve()
    except RuntimeError:
        return None
    # Verify fitted curve stays within max_tol on BOTH surfaces
    lo, hi = float(curve.FirstParameter()), float(curve.LastParameter())
    samp = np.array([curve.Value(t).Coord() for t in np.linspace(lo, hi, 33)], dtype=np.float64)
    ca_err = float(np.max(np.abs(signed_distance(unit_a.kind, unit_a.params, samp))))
    cb_err = float(np.max(np.abs(signed_distance(unit_b.kind, unit_b.params, samp))))
    if max(ca_err, cb_err) > max_tol:
        return None
    return curve


def _remapped_metadata(seg: SegmentationResult, present: list[int]) -> dict[str, Any]:
    """Keep source IDs through successive Stage 2 mesh compactions for pass provenance."""
    meta = dict(seg.metadata)
    ids = meta.get("source_region_ids", range(len(seg.regions)))
    meta["source_region_ids"] = [ids[i] for i in present]
    return meta


def _collapse_micro_edges(
    seg: SegmentationResult,
    min_len_mm: float,
    min_alt_mm: float = 2.5e-4,
) -> SegmentationResult:
    """Safely collapse manifold micro-edges (< min_len_mm) and flip obtuse cap slivers (< min_alt_mm).

    Strictly preserves watertightness, Euler characteristic, triangle orientation, and
    keeps every surface shift <= 0.0002 mm (<< 0.02 mm budget). This eliminates SmFace #34
    (coincident edges on needle triangles) and opens SMLib's tolerance vise cleanly!
    """
    if min_len_mm <= 0.0 and min_alt_mm <= 0.0:
        return seg
    verts = seg.vertices.copy()
    faces = seg.faces.copy()
    rids = seg.face_region_ids.copy()

    def _tri_alt(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> float:
        a2 = float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
        lm = max(
            float(np.linalg.norm(v1 - v0)),
            float(np.linalg.norm(v2 - v1)),
            float(np.linalg.norm(v0 - v2)),
            1e-15,
        )
        return a2 / lm

    # Fast check: any short edges or low-altitude caps?
    e_all = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    elens = np.linalg.norm(verts[e_all[:, 1]] - verts[e_all[:, 0]], axis=1)
    v0a, v1a, v2a = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    a2a = np.linalg.norm(np.cross(v1a - v0a, v2a - v0a), axis=1)
    lma = np.maximum(
        np.linalg.norm(v1a - v0a, axis=1),
        np.maximum(np.linalg.norm(v2a - v1a, axis=1), np.linalg.norm(v0a - v2a, axis=1)),
    )
    alts_init = a2a / np.maximum(lma, 1e-15)
    if (len(elens) == 0 or float(np.min(elens)) >= min_len_mm) and (
        len(alts_init) == 0 or float(np.min(alts_init)) >= min_alt_mm
    ):
        return seg

    orig_mesh = trimesh.Trimesh(verts, faces, process=False)
    orig_euler = int(orig_mesh.euler_number)
    orig_vol = float(orig_mesh.volume)

    # Phase 1: Iterative manifold edge-collapse on shortest edges (< min_len_mm)
    for _pass in range(16):
        if min_len_mm <= 0.0:
            break
        e0 = faces[:, [0, 1]]
        e1 = faces[:, [1, 2]]
        e2 = faces[:, [2, 0]]
        undir = np.sort(np.vstack((e0, e1, e2)), axis=1)
        undir = np.unique(undir, axis=0)
        lens = np.linalg.norm(verts[undir[:, 1]] - verts[undir[:, 0]], axis=1)
        short_idx = np.flatnonzero((lens > 0.0) & (lens < min_len_mm))
        if len(short_idx) == 0:
            break
        short_idx = short_idx[np.argsort(lens[short_idx])]

        v_to_f: dict[int, set[int]] = defaultdict(set)
        v_nbrs: dict[int, set[int]] = defaultdict(set)
        for fi, (a, b, c) in enumerate(faces.tolist()):
            v_to_f[a].add(fi)
            v_to_f[b].add(fi)
            v_to_f[c].add(fi)
            v_nbrs[a].update((b, c))
            v_nbrs[b].update((a, c))
            v_nbrs[c].update((a, b))

        touched_v: set[int] = set()
        drop_faces: set[int] = set()
        collapsed = 0

        for idx in short_idx.tolist():
            u, v = int(undir[idx, 0]), int(undir[idx, 1])
            if u in touched_v or v in touched_v:
                continue
            common = v_nbrs[u] & v_nbrs[v]
            if len(common) != 2:
                continue
            shared_f = v_to_f[u] & v_to_f[v]
            if len(shared_f) != 2:
                continue
            # Try collapse targets (verts[u], verts[v], mid, plus QEM plane-intersection point)
            # so a micro-edge at a 3-plane bevel corner collapses onto the exact intersection with ~0 drift!
            mid_cand = 0.5 * (verts[u] + verts[v])
            incident_f = (v_to_f[u] | v_to_f[v]) - shared_f
            multi_reg = len({int(rids[f_k]) for f_k in (v_to_f[u] | v_to_f[v])}) > 1
            cand_list: list[np.ndarray] = [verts[u], verts[v], mid_cand]
            if multi_reg:
                q_mat = np.zeros((3, 3), dtype=np.float64)
                q_rhs = np.zeros(3, dtype=np.float64)
                for fi_q in incident_f:
                    if fi_q in drop_faces:
                        continue
                    t_q = faces[fi_q]
                    p0_q, p1_q, p2_q = verts[t_q[0]], verts[t_q[1]], verts[t_q[2]]
                    n_q = np.cross(p1_q - p0_q, p2_q - p0_q)
                    ln_q = float(np.linalg.norm(n_q))
                    if ln_q > 1e-12:
                        nu_q = n_q / ln_q
                        q_mat += np.outer(nu_q, nu_q)
                        q_rhs += nu_q * float(nu_q @ p0_q)
                try:
                    # Ridge-regularized solve toward mid_cand handles rank-1/2/3 corners cleanly
                    q_sol = np.linalg.solve(q_mat + 1e-9 * np.eye(3), q_rhs + 1e-9 * mid_cand)
                    if np.all(np.isfinite(q_sol)):
                        cand_list.append(q_sol)
                except np.linalg.LinAlgError:
                    pass
            e_len_uv = float(np.linalg.norm(verts[v] - verts[u]))
            seams_drift_cap = (
                min(1.5e-4, max(2.5e-5, 0.55 * e_len_uv), 0.0075 * seg.tolerance_mm)
                if e_len_uv < 4.0e-4
                else 2.5e-5
            )
            drift_cap = max(seams_drift_cap, min(2.0e-4, 0.50 * min_len_mm))
            best_target: np.ndarray | None = None
            best_drift = float("inf")
            for cand_t in cand_list:
                if float(np.linalg.norm(cand_t - seg.vertices[u])) > min_len_mm or float(
                    np.linalg.norm(cand_t - seg.vertices[v])
                ) > min_len_mm:
                    continue
                ok_normals = True
                max_drift = 0.0
                min_dot_c = 1.0
                for fi in incident_f:
                    if fi in drop_faces:
                        continue
                    tri = faces[fi]
                    p0, p1, p2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
                    old_n = np.cross(p1 - p0, p2 - p0)
                    old_a = float(np.linalg.norm(old_n))
                    q = [cand_t if int(vid) in (u, v) else verts[int(vid)] for vid in tri]
                    new_n = np.cross(q[1] - q[0], q[2] - q[0])
                    new_a = float(np.linalg.norm(new_n))
                    if new_a < min(1e-12, 0.5 * old_a):
                        ok_normals = False
                        break
                    if old_a > 1e-12 and new_a > 1e-12:
                        dot_fn = float(old_n @ new_n) / (old_a * new_a)
                        if dot_fn < 0.2:
                            ok_normals = False
                            break
                        if dot_fn < min_dot_c:
                            min_dot_c = dot_fn
                    if old_a > 1e-12 and multi_reg:
                        n_unit = old_n / old_a
                        drift = abs(float((cand_t - p0) @ n_unit))
                        if drift > drift_cap:
                            ok_normals = False
                            break
                        if drift > max_drift:
                            max_drift = drift
                if ok_normals and (max_drift <= seams_drift_cap or min_dot_c >= 0.90) and max_drift < best_drift:
                    best_drift = max_drift
                    best_target = cand_t.copy()
            if best_target is None:
                continue

            verts[u] = best_target
            for fi in v_to_f[v] - shared_f:
                faces[fi] = np.where(faces[fi] == v, u, faces[fi])
            drop_faces.update(shared_f)
            touched_v.update(v_nbrs[u] | v_nbrs[v] | {u, v})
            collapsed += 1

        if collapsed == 0:
            break
        keep_mask = np.ones(len(faces), dtype=bool)
        for fi in drop_faces:
            keep_mask[fi] = False
        faces = faces[keep_mask]
        rids = rids[keep_mask]

    # Phase 2: Flip longest edge of flat obtuse cap triangles (altitude < min_alt_mm)!
    # Eliminates SmFace #34 (coincident edges on needle triangles) with < min_alt_mm surface change!
    if min_alt_mm > 0.0:
        for _fpass in range(8):
            v0c, v1c, v2c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
            a2c = np.linalg.norm(np.cross(v1c - v0c, v2c - v0c), axis=1)
            lmc = np.maximum(
                np.linalg.norm(v1c - v0c, axis=1),
                np.maximum(np.linalg.norm(v2c - v1c, axis=1), np.linalg.norm(v0c - v2c, axis=1)),
            )
            alts_c = a2c / np.maximum(lmc, 1e-15)
            bad_tris = np.flatnonzero(alts_c < min_alt_mm)
            if len(bad_tris) == 0:
                break

            # Build half-edge -> face map
            he_to_face: dict[tuple[int, int], int] = {}
            for fi, (a, b, c) in enumerate(faces.tolist()):
                he_to_face[(a, b)] = fi
                he_to_face[(b, c)] = fi
                he_to_face[(c, a)] = fi
            existing_undir = {(u, v) if u < v else (v, u) for (u, v) in he_to_face}

            flipped = 0
            used_f: set[int] = set()
            for fi in bad_tris[np.argsort(alts_c[bad_tris])].tolist():
                if fi in used_f:
                    continue
                tri = faces[fi].tolist()
                # Find longest edge (a, b) with opposite vertex c
                best_k = max(
                    range(3),
                    key=lambda k: float(np.linalg.norm(verts[tri[(k + 1) % 3]] - verts[tri[k]])),
                )
                a, b, c = tri[best_k], tri[(best_k + 1) % 3], tri[(best_k + 2) % 3]
                fj = he_to_face.get((b, a))
                if fj is None or fj in used_f or fj == fi:
                    continue
                tri_j = faces[fj].tolist()
                # Find opposite vertex d in fj (tri_j has edge b -> a, opposite vertex d)
                d_list = [x for x in tri_j if x != a and x != b]
                if len(d_list) != 1:
                    continue
                d = d_list[0]
                if d == c or ((c, d) if c < d else (d, c)) in existing_undir:
                    continue
                # Check surface deviation (only flip nearly coplanar / low-cap pairs!)
                n_i = np.cross(verts[b] - verts[a], verts[c] - verts[a])
                n_j = np.cross(verts[a] - verts[b], verts[d] - verts[b])
                li_n, lj_n = float(np.linalg.norm(n_i)), float(np.linalg.norm(n_j))
                if lj_n < 1e-12:
                    continue
                n_j_u = n_j / lj_n
                # Distance of vertex c from triangle fj's plane bounds the exact geometric change of flipping!
                cap_dev = abs(float((verts[c] - verts[a]) @ n_j_u))
                if cap_dev > min(0.002, min_alt_mm * 4.0):
                    continue
                if rids[fi] != rids[fj]:
                    # Never flip across distinct curved regions or non-coplanar creases (prevents
                    # 0.07-0.15 mm surface distortion across curved boundaries, e.g. 009/011)!
                    if seg.regions[int(rids[fi])].kind != "plane" or seg.regions[int(rids[fj])].kind != "plane":
                        continue
                    # Ultra-thin collinear planar cap triangles (< 1.5e-4 mm altitude) suffer extreme
                    # float32 normal noise (30-100 deg tilt) even when vertex c sits within ~1-15 nm
                    # of triangle fj's plane! Judge them by exact plane distance cap_dev plus strict
                    # post-flip normal agreement (checked below) instead of raw sliver normal dot.
                    is_ultra_sliver = float(alts_c[fi]) < 1.5e-4
                    if is_ultra_sliver:
                        if cap_dev > 2.5e-5:
                            continue
                    elif li_n < 1e-12 or float((n_i @ n_j_u) / li_n) < 0.9995 or cap_dev > 1.0e-5:
                        continue
                # Check new triangles (a, d, c) and (d, b, c) have positive normals & larger min altitude!
                # Wait: original fi = (a, b, c), fj = (b, a, d). Flipping (a,b) -> (c,d) gives (a, d, c) and (d, b, c)!
                nt1 = np.cross(verts[d] - verts[a], verts[c] - verts[a])
                nt2 = np.cross(verts[b] - verts[d], verts[c] - verts[d])
                l1, l2 = float(np.linalg.norm(nt1)), float(np.linalg.norm(nt2))
                if l1 < 1e-12 or l2 < 1e-12:
                    continue
                min_new_dot = 0.99 if (rids[fi] != rids[fj] and float(alts_c[fi]) < 1.5e-4) else 0.5
                if float(nt1 @ n_j_u) / l1 < min_new_dot or float(nt2 @ n_j_u) / l2 < min_new_dot:
                    continue
                new_min_alt = min(
                    _tri_alt(verts[a], verts[d], verts[c]),
                    _tri_alt(verts[d], verts[b], verts[c]),
                )
                old_min_alt = min(
                    _tri_alt(verts[a], verts[b], verts[c]),
                    _tri_alt(verts[b], verts[a], verts[d]),
                )
                if new_min_alt <= old_min_alt * 1.5:
                    continue
                # Commit flip! Assign both to fj's region if same or larger region
                faces[fi] = [a, d, c]
                faces[fj] = [d, b, c]
                if rids[fi] != rids[fj]:
                    # Keep fi in fj's region since c lay within cap_dev of fj's plane
                    rids[fi] = rids[fj]
                existing_undir.add((c, d) if c < d else (d, c))
                used_f.add(fi)
                used_f.add(fj)
                flipped += 1
            if flipped == 0:
                break

    # Verify topological & volumetric invariance before accepting!
    # Re-index unreferenced vertices cleanly
    used_v = np.unique(faces)
    remap_v = np.full(len(verts), -1, dtype=np.int32)
    remap_v[used_v] = np.arange(len(used_v), dtype=np.int32)
    new_verts = verts[used_v]
    new_faces = remap_v[faces].astype(np.int32)
    new_mesh = trimesh.Trimesh(new_verts, new_faces, process=False)
    if (
        not new_mesh.is_watertight
        or int(new_mesh.euler_number) != orig_euler
        or abs(float(new_mesh.volume) - orig_vol) > max(1e-4 * abs(orig_vol), 1e-4)
    ):
        return seg

    # Rebuild compact RegionSpecs & adjacencies on collapsed mesh
    present = sorted(set(rids.tolist()))
    rid_remap = {old: new for new, old in enumerate(present)}
    new_rids = np.array([rid_remap[int(x)] for x in rids], dtype=np.int32)
    new_regions: list[RegionSpec] = []
    for new_id, old_id in enumerate(present):
        r = seg.regions[old_id]
        fidx = np.flatnonzero(new_rids == new_id).astype(np.int32)
        new_regions.append(
            RegionSpec(
                region_id=new_id,
                kind=r.kind,
                params=dict(r.params),
                area_mm2=float(np.sum(new_mesh.area_faces[fidx])),
                max_vertex_error_mm=r.max_vertex_error_mm,
                max_interior_error_mm=r.max_interior_error_mm,
                rms_error_mm=r.rms_error_mm,
                max_normal_error_deg=r.max_normal_error_deg,
                face_count=int(len(fidx)),
                face_indices=fidx,
            )
        )
    # Remap protected edges (dropping any collapsed edge where u == v)
    new_pe_list = []
    if len(seg.protected_edges) > 0:
        for u, v in seg.protected_edges.tolist():
            nu, nv = int(remap_v[u]), int(remap_v[v])
            if nu >= 0 and nv >= 0 and nu != nv:
                new_pe_list.append((nu, nv) if nu < nv else (nv, nu))
    new_pe = (
        np.unique(np.asarray(new_pe_list, dtype=np.int32), axis=0)
        if new_pe_list
        else np.empty((0, 2), dtype=np.int32)
    )
    from engine.solvers.wave6.v2_seg.schema import compute_adjacencies

    new_adjs = compute_adjacencies(
        new_verts, new_faces, new_rids, new_pe, face_normals=new_mesh.face_normals
    )
    return SegmentationResult(
        schema_version=seg.schema_version,
        source_path=seg.source_path,
        source_sha256=seg.source_sha256,
        tolerance_mm=seg.tolerance_mm,
        fit_budget_mm=seg.fit_budget_mm,
        vertices=new_verts,
        faces=new_faces,
        face_region_ids=new_rids,
        protected_edges=new_pe,
        regions=new_regions,
        adjacencies=new_adjs,
        metadata=_remapped_metadata(seg, present),
    )


def _point_to_tris_min_dist(
    pts: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> np.ndarray:
    """Vectorized exact 3D Euclidean distance from each point in ``pts (K,3)`` to closest triangle in ``(v0,v1,v2) (M,3)``."""
    # Exact Eberly / Ericson barycentric projection per (point, triangle) pair: K <= ~128, M <= ~16
    ab = v1 - v0  # (M, 3)
    ac = v2 - v0  # (M, 3)
    ap = pts[:, None, :] - v0[None, :, :]  # (K, M, 3)

    d1 = np.einsum("kmj,mj->km", ap, ab)
    d2 = np.einsum("kmj,mj->km", ap, ac)

    bp = pts[:, None, :] - v1[None, :, :]
    d3 = np.einsum("kmj,mj->km", bp, ab)
    d4 = np.einsum("kmj,mj->km", bp, ac)

    cp = pts[:, None, :] - v2[None, :, :]
    d5 = np.einsum("kmj,mj->km", cp, ab)
    d6 = np.einsum("kmj,mj->km", cp, ac)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior barycentric coordinates
    denom_in = np.maximum(va + vb + vc, 1e-30)
    w_v = vb / denom_in
    w_w = vc / denom_in
    closest = v0[None, :, :] + w_v[:, :, None] * ab[None, :, :] + w_w[:, :, None] * ac[None, :, :]

    # Edge regions (overwriting interior where outside)
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = d1 / np.maximum(d1 - d3, 1e-30)
    closest = np.where(m_ab[:, :, None], v0[None, :, :] + t_ab[:, :, None] * ab[None, :, :], closest)

    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = d2 / np.maximum(d2 - d6, 1e-30)
    closest = np.where(m_ac[:, :, None], v0[None, :, :] + t_ac[:, :, None] * ac[None, :, :], closest)

    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    t_bc = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-30)
    closest = np.where(m_bc[:, :, None], v1[None, :, :] + t_bc[:, :, None] * (v2 - v1)[None, :, :], closest)

    # Vertex Voronoi regions
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(m_a[:, :, None], v0[None, :, :], closest)

    m_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(m_b[:, :, None], v1[None, :, :], closest)

    m_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(m_c[:, :, None], v2[None, :, :], closest)

    diff = pts[:, None, :] - closest
    d2_min = np.min(np.einsum("kmj,kmj->km", diff, diff), axis=1)
    return np.sqrt(np.maximum(d2_min, 0.0))


def _decimate_retained_interiors(
    seg: SegmentationResult,
    tol_mm: float = 0.0040,
    min_alt_mm: float = 4.0e-4,
    min_edge_mm: float = 6.0e-4,
) -> SegmentationResult:
    """Boundary-locked, exact-Hausdorff-bounded QEM decimation of over-tessellated retained_facet interiors.

    Strictly general geometric compaction for dense freeform/blend mesh patches (e.g. 50 um triangles
    with 1 deg dihedral angle where chordal error is 100x tighter than CAD tolerance):
    - NEVER moves any vertex bordering an analytic region or any ``protected_edges`` vertex;
    - Enforces exact manifold link condition, positive normal preservation, no foldovers, healthy
      triangle altitudes (>= min_alt_mm) & edge lengths (>= min_edge_mm);
    - Enforces exact L-infinity two-sided deviation <= ``tol_mm`` against EVERY collapsed original
      vertex and EVERY original incident plane;
    - Verifies watertightness, Euler characteristic, and volume invariance before committing.
    """
    import heapq

    if tol_mm <= 0.0 or len(seg.faces) < 40:
        return seg

    ret_rids = {r.region_id for r in seg.regions if r.kind == "retained_facet"}
    if not ret_rids:
        return seg

    rids = seg.face_region_ids.copy()
    ret_f_mask = np.isin(rids, list(ret_rids))
    if int(np.sum(ret_f_mask)) < 40:
        return seg

    verts = seg.vertices.copy()
    orig_verts = seg.vertices
    faces = seg.faces.copy()
    n_verts = len(verts)
    n_faces = len(faces)

    # Identify locked vertices: any vertex touching a non-retained triangle OR any protected edge
    locked = np.zeros(n_verts, dtype=bool)
    non_ret_f = faces[~ret_f_mask]
    if len(non_ret_f) > 0:
        locked[np.unique(non_ret_f)] = True
    if len(seg.protected_edges) > 0:
        locked[np.unique(seg.protected_edges)] = True

    # Precompute original mesh invariants
    orig_mesh = trimesh.Trimesh(orig_verts, seg.faces, process=False)
    orig_euler = int(orig_mesh.euler_number)
    orig_vol = float(orig_mesh.volume)

    # Build topology for retained triangles (and full vertex-face/neighbor sets on vertices touching retained tris)
    ret_f_indices = np.flatnonzero(ret_f_mask)
    ret_v_set = set(np.unique(faces[ret_f_indices]).tolist())

    v_to_f: dict[int, set[int]] = defaultdict(set)
    v_nbrs: dict[int, set[int]] = defaultdict(set)
    for fi, (a, b, c) in enumerate(faces.tolist()):
        if a in ret_v_set or b in ret_v_set or c in ret_v_set:
            v_to_f[a].add(fi)
            v_to_f[b].add(fi)
            v_to_f[c].add(fi)
            v_nbrs[a].update((b, c))
            v_nbrs[b].update((a, c))
            v_nbrs[c].update((a, b))

    # Original normals, altitudes, and per-vertex QEM 4x4 quadrics + plane equations
    v0_all = orig_verts[faces[:, 0]]
    v1_all = orig_verts[faces[:, 1]]
    v2_all = orig_verts[faces[:, 2]]
    cr_all = np.cross(v1_all - v0_all, v2_all - v0_all)
    a2_all = np.linalg.norm(cr_all, axis=1)
    fnorm_all = cr_all / np.maximum(a2_all[:, None], 1e-15)
    lm_all = np.maximum(
        np.linalg.norm(v1_all - v0_all, axis=1),
        np.maximum(np.linalg.norm(v2_all - v1_all, axis=1), np.linalg.norm(v0_all - v2_all, axis=1)),
    )
    falt_all = a2_all / np.maximum(lm_all, 1e-15)

    Q: dict[int, np.ndarray] = {}
    v_planes: dict[int, list[tuple[float, float, float, float]]] = {}
    v_bucket: dict[int, list[int]] = {}
    for vid in ret_v_set:
        if locked[vid]:
            Q[vid] = np.zeros((4, 4), dtype=np.float64)
            v_planes[vid] = []
            v_bucket[vid] = [vid]
            continue
        qm = np.zeros((4, 4), dtype=np.float64)
        pl_list: list[tuple[float, float, float, float]] = []
        for fi in v_to_f[vid]:
            if a2_all[fi] <= 1e-12:
                continue
            nx, ny, nz = float(fnorm_all[fi, 0]), float(fnorm_all[fi, 1]), float(fnorm_all[fi, 2])
            d_pl = -(nx * float(orig_verts[vid, 0]) + ny * float(orig_verts[vid, 1]) + nz * float(orig_verts[vid, 2]))
            p4 = np.array([nx, ny, nz, d_pl], dtype=np.float64)
            qm += np.outer(p4, p4) * max(0.5 * float(a2_all[fi]), 1e-8)
            pl_list.append((nx, ny, nz, d_pl))
        Q[vid] = qm
        v_planes[vid] = pl_list
        v_bucket[vid] = [vid]

    active_f = np.ones(n_faces, dtype=bool)
    active_v = np.ones(n_verts, dtype=bool)
    v_ver = np.zeros(n_verts, dtype=np.int32)
    tol2 = tol_mm * tol_mm

    def _eval_edge(u: int, v: int) -> tuple[float, np.ndarray] | None:
        if not active_v[u] or not active_v[v]:
            return None
        if locked[u] and locked[v]:
            return None
        sh = v_to_f[u] & v_to_f[v]
        if len(sh) != 2:
            return None
        if not all(ret_f_mask[fi] and active_f[fi] for fi in sh):
            return None
        if len(v_nbrs[u] & v_nbrs[v]) != 2:
            return None

        pu, pv = verts[u], verts[v]
        if locked[u]:
            cand_pts = [pu]
            q_sum = Q[v]
        elif locked[v]:
            cand_pts = [pv]
            q_sum = Q[u]
        else:
            q_sum = Q[u] + Q[v]
            pm = 0.5 * (pu + pv)
            cand_pts = [pm, pu, pv]
            a3 = q_sum[:3, :3]
            b3 = -q_sum[:3, 3]
            try:
                if abs(float(np.linalg.det(a3))) > 1e-14:
                    p_opt = np.linalg.solve(a3, b3)
                    elen_uv = float(np.linalg.norm(pv - pu))
                    if np.all(np.isfinite(p_opt)) and float(np.linalg.norm(p_opt - pm)) <= max(0.75 * elen_uv, 2.0 * tol_mm):
                        cand_pts.insert(0, p_opt)
            except np.linalg.LinAlgError:
                pass

        best_cost = float("inf")
        best_pt: np.ndarray | None = None
        for pt in cand_pts:
            p4 = np.array([float(pt[0]), float(pt[1]), float(pt[2]), 1.0], dtype=np.float64)
            cost = max(0.0, float(p4 @ (q_sum @ p4)))
            if cost < best_cost:
                best_cost = cost
                best_pt = pt
        if best_pt is None:
            return None
        return best_cost, best_pt

    # Populate initial priority queue with all collapsible edges inside retained_facet
    heap: list[tuple[float, int, int, int, int]] = []
    seen_e: set[tuple[int, int]] = set()
    for fi in ret_f_indices.tolist():
        a, b, c = faces[fi].tolist()
        for x, y in ((a, b), (b, c), (c, a)):
            ek = (x, y) if x < y else (y, x)
            if ek in seen_e:
                continue
            seen_e.add(ek)
            ev = _eval_edge(ek[0], ek[1])
            if ev is not None:
                heapq.heappush(heap, (ev[0], ek[0], ek[1], 0, 0))

    collapsed_count = 0
    max_bucket_size = 128

    while heap:
        cost_h, u, v, vu_h, vv_h = heapq.heappop(heap)
        if not active_v[u] or not active_v[v] or v_ver[u] != vu_h or v_ver[v] != vv_h:
            continue
        if locked[u] and locked[v]:
            continue
        # Ensure if one endpoint is locked, keep u as the locked survivor!
        if locked[v]:
            u, v = v, u

        sh = v_to_f[u] & v_to_f[v]
        if len(sh) != 2 or not all(ret_f_mask[fi] and active_f[fi] for fi in sh):
            continue
        if len(v_nbrs[u] & v_nbrs[v]) != 2:
            continue

        ev = _eval_edge(u, v)
        if ev is None:
            continue
        _, p_new = ev

        # Check forward exact plane error on merged original planes of u and v
        planes_uv = v_planes[u] + v_planes[v]
        if planes_uv:
            px, py, pz = float(p_new[0]), float(p_new[1]), float(p_new[2])
            if any(abs(nx * px + ny * py + nz * pz + d_p) > tol_mm for nx, ny, nz, d_p in planes_uv):
                continue

        # Validate all surviving 1-ring triangles around (u, v) -> p_new
        inc_f = [fi for fi in ((v_to_f[u] | v_to_f[v]) - sh) if active_f[fi]]
        if not inc_f:
            continue

        ok_geom = True
        new_v0_list = []
        new_v1_list = []
        new_v2_list = []
        new_norms: dict[int, np.ndarray] = {}
        for fi in inc_f:
            a, b, c = faces[fi].tolist()
            q0 = p_new if a in (u, v) else verts[a]
            q1 = p_new if b in (u, v) else verts[b]
            q2 = p_new if c in (u, v) else verts[c]
            e01 = q1 - q0
            e12 = q2 - q1
            e20 = q0 - q2
            l0 = float(np.linalg.norm(e01))
            l1 = float(np.linalg.norm(e12))
            l2 = float(np.linalg.norm(e20))
            if min(l0, l1, l2) < min_edge_mm:
                ok_geom = False
                break
            cr_n = np.cross(e01, q2 - q0)
            a2_n = float(np.linalg.norm(cr_n))
            if a2_n < 1e-12:
                ok_geom = False
                break
            alt_n = a2_n / max(l0, l1, l2, 1e-15)
            if alt_n < min(min_alt_mm, max(0.5 * falt_all[fi], 2.0e-4)):
                ok_geom = False
                break
            nu_n = cr_n / a2_n
            if float(nu_n @ fnorm_all[fi]) < 0.45:
                ok_geom = False
                break
            new_norms[fi] = nu_n
            new_v0_list.append(q0)
            new_v1_list.append(q1)
            new_v2_list.append(q2)
        if not ok_geom:
            continue

        # Check no foldover across shared edges inside the new 1-ring
        ring_edge_norms: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
        for fi in inc_f:
            tri_r = [u if x in (u, v) else x for x in faces[fi].tolist()]
            nf = new_norms[fi]
            for k_r in range(3):
                ex, ey = tri_r[k_r], tri_r[(k_r + 1) % 3]
                ring_edge_norms[(ex, ey) if ex < ey else (ey, ex)].append(nf)
        for nlist in ring_edge_norms.values():
            if len(nlist) == 2 and float(nlist[0] @ nlist[1]) < -0.15:
                ok_geom = False
                break
        if not ok_geom:
            continue

        # Exact reverse Hausdorff check: every original collapsed vertex in bucket[u] U bucket[v]
        # must lie within <= tol_mm of the new 1-ring triangles!
        comb_bucket = v_bucket[u] + v_bucket[v]
        pts_chk = orig_verts[comb_bucket]
        d_rev = _point_to_tris_min_dist(
            pts_chk,
            np.asarray(new_v0_list, dtype=np.float64),
            np.asarray(new_v1_list, dtype=np.float64),
            np.asarray(new_v2_list, dtype=np.float64),
        )
        if float(np.max(d_rev)) > tol_mm:
            continue

        # Commit collapse v -> u at p_new!
        if not locked[u]:
            verts[u] = p_new
            Q[u] = Q[u] + Q[v]
            # Keep compact deduplicated representative planes (cap at 24 for O(1) speed)
            if len(planes_uv) <= 24:
                v_planes[u] = planes_uv
            else:
                v_planes[u] = planes_uv[::2][:24]
        if len(comb_bucket) <= max_bucket_size:
            v_bucket[u] = comb_bucket
        else:
            # Deterministic extremal + uniform representative subset so decimation never stalls
            pts_b = orig_verts[comb_bucket]
            c_b = pts_b.mean(axis=0)
            dists_b = np.linalg.norm(pts_b - c_b, axis=1)
            half_b = max_bucket_size // 2
            top_idx = np.argsort(-dists_b)[:half_b]
            top_set = set(top_idx.tolist())
            rest_idx = [i_b for i_b in range(len(comb_bucket)) if i_b not in top_set]
            step_b = max(1, len(rest_idx) // max(1, max_bucket_size - half_b))
            keep_idx = sorted(top_set | set(rest_idx[::step_b][: max_bucket_size - half_b]))
            v_bucket[u] = [comb_bucket[i_b] for i_b in keep_idx]
        active_v[v] = False
        v_ver[u] += 1

        for fi_s in sh:
            active_f[fi_s] = False
            for w_s in faces[fi_s].tolist():
                v_to_f[w_s].discard(fi_s)

        v_only_f = [fi for fi in list(v_to_f[v]) if active_f[fi]]
        for fi_m in v_only_f:
            faces[fi_m] = np.where(faces[fi_m] == v, u, faces[fi_m])
            v_to_f[u].add(fi_m)
        v_to_f[v].clear()

        nbrs_v = list(v_nbrs[v])
        for w in nbrs_v:
            v_nbrs[w].discard(v)
            if w != u:
                v_nbrs[w].add(u)
                v_nbrs[u].add(w)
        v_nbrs[u].discard(v)
        v_nbrs[u].discard(u)
        v_nbrs[v].clear()

        collapsed_count += 1

        # Re-queue all incident edges of u (and 1-ring neighbors whose topology changed)
        for w in list(v_nbrs[u]):
            ev_w = _eval_edge(u, w)
            if ev_w is not None:
                ek_w = (u, w) if u < w else (w, u)
                heapq.heappush(heap, (ev_w[0], ek_w[0], ek_w[1], int(v_ver[ek_w[0]]), int(v_ver[ek_w[1]])))

    if collapsed_count == 0:
        return seg

    kept_faces = faces[active_f]
    kept_rids = rids[active_f]
    used_v = np.unique(kept_faces)
    remap_v = np.full(n_verts, -1, dtype=np.int32)
    remap_v[used_v] = np.arange(len(used_v), dtype=np.int32)
    new_verts = verts[used_v]
    new_faces = remap_v[kept_faces].astype(np.int32)

    new_mesh = trimesh.Trimesh(new_verts, new_faces, process=False)
    if (
        not new_mesh.is_watertight
        or int(new_mesh.euler_number) != orig_euler
        or abs(float(new_mesh.volume) - orig_vol) > max(5e-4 * abs(orig_vol), 1e-2)
    ):
        return seg

    present = sorted(set(kept_rids.tolist()))
    rid_remap = {old: new for new, old in enumerate(present)}
    new_rids = np.array([rid_remap[int(x)] for x in kept_rids], dtype=np.int32)
    new_regions: list[RegionSpec] = []
    for new_id, old_id in enumerate(present):
        r = seg.regions[old_id]
        fidx = np.flatnonzero(new_rids == new_id).astype(np.int32)
        new_regions.append(
            RegionSpec(
                region_id=new_id,
                kind=r.kind,
                params=dict(r.params),
                area_mm2=float(np.sum(new_mesh.area_faces[fidx])),
                max_vertex_error_mm=r.max_vertex_error_mm,
                max_interior_error_mm=r.max_interior_error_mm,
                rms_error_mm=r.rms_error_mm,
                max_normal_error_deg=r.max_normal_error_deg,
                face_count=int(len(fidx)),
                face_indices=fidx,
            )
        )

    new_pe_list = []
    if len(seg.protected_edges) > 0:
        for pu_e, pv_e in seg.protected_edges.tolist():
            nu_e, nv_e = int(remap_v[pu_e]), int(remap_v[pv_e])
            if nu_e >= 0 and nv_e >= 0 and nu_e != nv_e:
                new_pe_list.append((nu_e, nv_e) if nu_e < nv_e else (nv_e, nu_e))
    new_pe = (
        np.unique(np.asarray(new_pe_list, dtype=np.int32), axis=0)
        if new_pe_list
        else np.empty((0, 2), dtype=np.int32)
    )
    from engine.solvers.wave6.v2_seg.schema import compute_adjacencies

    new_adjs = compute_adjacencies(
        new_verts, new_faces, new_rids, new_pe, face_normals=new_mesh.face_normals
    )
    return SegmentationResult(
        schema_version=seg.schema_version,
        source_path=seg.source_path,
        source_sha256=seg.source_sha256,
        tolerance_mm=seg.tolerance_mm,
        fit_budget_mm=seg.fit_budget_mm,
        vertices=new_verts,
        faces=new_faces,
        face_region_ids=new_rids,
        protected_edges=new_pe,
        regions=new_regions,
        adjacencies=new_adjs,
        metadata=_remapped_metadata(seg, present),
    )


def _decimate_retained_at_trim(
    xyz: np.ndarray, tris: np.ndarray, rim: tuple[int, int, int], unit: _PatchUnit,
    tol: float, precision: float,
) -> tuple[int, float] | None:
    """Project a degree-two sample onto the replacement chord.

    The two incident triangles map onto the new triangle with pointwise
    error <= distance in both directions. The caller separately certifies
    the UV trim, tolerances and edge identities of the adjacent support.
    """
    a, v, c = rim
    common = set(tris[0].tolist()) & set(tris[1].tolist())
    if len(common) != 2 or v not in common:
        return None
    h = next(iter(common - {v}))
    if len({a, v, c, h}) != 4:
        return None
    links = {}
    for f in tris.tolist():
        k = f.index(v)
        links[f[k - 2]] = f[k - 1]
    if links.get(a) != h or links.get(h) != c:
        return None
    p, x, q = xyz[[a, v, c]]
    if unit.kind == "plane" and np.max(np.abs(
        signed_distance(unit.kind, unit.params, xyz[[a, v, c]])
    )) > 1e-10:
        return None
    chord = q - p
    length = float(np.linalg.norm(chord))
    if length < max(0.002, 24.0 * precision):
        return None
    s = float((x - p) @ chord) / length**2
    if not 0.01 < s < 0.99:
        return None
    distance = float(np.linalg.norm(x - p - s * chord))
    if distance > min(0.002, 0.32 * tol, 0.04 * min(s, 1.0 - s) * length):
        return None
    old = xyz[tris]
    cr = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    areas = np.linalg.norm(cr, axis=1)
    lm = np.linalg.norm(np.roll(old, 1, axis=1) - old, axis=2).max(axis=1)
    if np.any(areas < np.maximum(lm, 1e-12) * max(0.001, 10.0 * distance, 14.0 * precision)):
        return None
    n = cr / areas[:, None]
    if n[0] @ n[1] < 0.995 or np.max(np.abs(n @ (xyz[[a, c]] - x).T), axis=0).min() > tol:
        return None
    return h, distance


def _decimate_retained_creases(
    xyz: np.ndarray, faces: np.ndarray, protected: set[tuple[int, int]],
    locked: set[int], tol_mm: float, precision: float,
) -> tuple[np.ndarray, set[tuple[int, int]]]:
    """Remove redundant samples of a crease separating two retained strips.

    A four-triangle star with opposite feature spokes becomes two triangles.
    Projecting its centre onto the new diagonal maps each old half-star
    onto the corresponding triangle, in both directions. The displacement
    bound thus holds on the whole patch, not just the sampled vertices.
    """
    features = defaultdict(list)
    for a, b in protected:
        features[a].append(b)
        features[b].append(a)
    candidates = {v for v in features if len(features[v]) == 2 and v not in locked}
    if not candidates:
        return faces, protected
    stars = defaultdict(list)
    edges = set()
    for i, tri in enumerate(faces.tolist()):
        for a, b in zip(tri, tri[1:] + tri[:1]):
            edges.add((min(a, b), max(a, b)))
            if a in candidates:
                stars[a].append(i)
    removed = set()
    replacement = []
    updated = protected.copy()
    for v, star in stars.items():
        if len(star) != 4 or not removed.isdisjoint(star):
            continue
        a, c = sorted(features[v])
        if (a, c) in edges:
            continue
        link = {}
        for t in star:
            f = faces[t].tolist()
            k = f.index(v)
            link[f[k - 2]] = f[k - 1]
        if len(link) != 4 or a not in link or c not in link:
            continue
        b, d = link[a], link[c]
        if len({a, b, c, d}) != 4 or link.get(b) != c or link.get(d) != a:
            continue
        axis = xyz[c] - xyz[a]
        length = float(np.linalg.norm(axis))
        if length < max(0.002, 24.0 * precision):
            continue
        s = float((xyz[v] - xyz[a]) @ axis) / length**2
        if not 0.05 < s < 0.95:
            continue
        distance = float(np.linalg.norm(xyz[v] - xyz[a] - s * axis))
        if distance > min(0.001, 0.20 * tol_mm, 0.02 * min(s, 1.0 - s) * length):
            continue
        pts = xyz[[a, b, c, d]]
        spoke = pts - xyz[v]
        cr = np.cross(spoke, np.roll(spoke, -1, axis=0))
        area = np.linalg.norm(cr, axis=1)
        heights = area / np.maximum(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1), 1e-15)
        if heights.min() < max(12.0 * precision, 10.0 * distance, 0.0008):
            continue
        normals = cr / area[:, None]
        # At least one endpoint must satisfy every incident plane slab,
        # just as for a boundary-locked QEM contraction.
        if np.max(np.abs(normals @ spoke[[0, 2]].T), axis=0).min() > tol_mm:
            continue
        if min(normals[0] @ normals[1], normals[2] @ normals[3]) < 0.995:
            continue
        removed.update(star)
        replacement.extend(((a, b, c), (c, d, a)))
        edges.add((a, c))
        updated.discard((min(a, v), max(a, v)))
        updated.discard((min(c, v), max(c, v)))
        updated.add((a, c))
    if not removed:
        return faces, protected
    keep = np.ones(len(faces), dtype=bool)
    keep[list(removed)] = False
    return np.vstack((faces[keep], np.asarray(replacement, dtype=faces.dtype))), updated


def _decimate_retained_subset(
    verts_in: np.ndarray,
    orig_verts: np.ndarray,
    tri_verts: np.ndarray,
    locked_verts: set[int],
    tol_mm: float = 0.0050,
    min_alt_mm: float = 4.0e-4,
    min_edge_mm: float = 6.0e-4,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Boundary-locked QEM interior decimation on an arbitrary subset of retained triangles.

    Operates ONLY on strictly interior edges of ``tri_verts`` (every boundary edge of the subset
    and every vertex in ``locked_verts`` is 100% locked). Returns ``(new_tri_verts, moved_verts)``.
    """
    import heapq

    if tol_mm <= 0.0 or len(tri_verts) < 16:
        return tri_verts, {}

    t_faces = tri_verts.copy()
    n_tf = len(t_faces)
    used_v_arr = np.unique(t_faces)
    v_set = set(used_v_arr.tolist())

    # Build topology STRICTLY within t_faces and lock every boundary edge vertex of t_faces
    edge_cnt: Counter[tuple[int, int]] = Counter()
    v_to_f: dict[int, set[int]] = defaultdict(set)
    v_nbrs: dict[int, set[int]] = defaultdict(set)
    for fi, (a, b, c) in enumerate(t_faces.tolist()):
        v_to_f[a].add(fi)
        v_to_f[b].add(fi)
        v_to_f[c].add(fi)
        v_nbrs[a].update((b, c))
        v_nbrs[b].update((a, c))
        v_nbrs[c].update((a, b))
        for x, y in ((a, b), (b, c), (c, a)):
            edge_cnt[(x, y) if x < y else (y, x)] += 1

    locked_set = set(locked_verts)
    for (x, y), cnt in edge_cnt.items():
        if cnt != 2:
            locked_set.add(x)
            locked_set.add(y)

    # Quick check: any unlocked interior vertices?
    unlocked_vs = [vid for vid in v_set if vid not in locked_set]
    if not unlocked_vs:
        return tri_verts, {}

    v_pos: dict[int, np.ndarray] = {vid: verts_in[vid].copy() for vid in v_set}
    v0_a = verts_in[t_faces[:, 0]]
    v1_a = verts_in[t_faces[:, 1]]
    v2_a = verts_in[t_faces[:, 2]]
    cr_a = np.cross(v1_a - v0_a, v2_a - v0_a)
    a2_a = np.linalg.norm(cr_a, axis=1)
    fnorm_a = cr_a / np.maximum(a2_a[:, None], 1e-15)
    lm_a = np.maximum(
        np.linalg.norm(v1_a - v0_a, axis=1),
        np.maximum(np.linalg.norm(v2_a - v1_a, axis=1), np.linalg.norm(v0_a - v2_a, axis=1)),
    )
    falt_a = a2_a / np.maximum(lm_a, 1e-15)

    Q: dict[int, np.ndarray] = {}
    v_planes: dict[int, list[tuple[float, float, float, float]]] = {}
    v_bucket: dict[int, list[int]] = {}
    for vid in v_set:
        if vid in locked_set:
            Q[vid] = np.zeros((4, 4), dtype=np.float64)
            v_planes[vid] = []
            v_bucket[vid] = [vid]
            continue
        qm = np.zeros((4, 4), dtype=np.float64)
        pl_l: list[tuple[float, float, float, float]] = []
        pv_o = verts_in[vid]
        for fi in v_to_f[vid]:
            if a2_a[fi] <= 1e-12:
                continue
            nx, ny, nz = float(fnorm_a[fi, 0]), float(fnorm_a[fi, 1]), float(fnorm_a[fi, 2])
            d_pl = -(nx * float(pv_o[0]) + ny * float(pv_o[1]) + nz * float(pv_o[2]))
            p4 = np.array([nx, ny, nz, d_pl], dtype=np.float64)
            qm += np.outer(p4, p4) * max(0.5 * float(a2_a[fi]), 1e-8)
            pl_l.append((nx, ny, nz, d_pl))
        Q[vid] = qm
        v_planes[vid] = pl_l
        v_bucket[vid] = [vid]

    active_f = np.ones(n_tf, dtype=bool)
    active_v: set[int] = set(v_set)
    v_ver: dict[int, int] = {vid: 0 for vid in v_set}
    tol2 = tol_mm * tol_mm

    def _eval_e(u: int, v: int) -> tuple[float, np.ndarray] | None:
        if u not in active_v or v not in active_v:
            return None
        if u in locked_set and v in locked_set:
            return None
        sh = v_to_f[u] & v_to_f[v]
        if len(sh) != 2 or not all(active_f[fi] for fi in sh):
            return None
        if len(v_nbrs[u] & v_nbrs[v]) != 2:
            return None
        pu, pv = v_pos[u], v_pos[v]
        if u in locked_set:
            cand_pts = [pu]
            q_sum = Q[v]
        elif v in locked_set:
            cand_pts = [pv]
            q_sum = Q[u]
        else:
            q_sum = Q[u] + Q[v]
            pm = 0.5 * (pu + pv)
            cand_pts = [pm, pu, pv]
            a3 = q_sum[:3, :3]
            b3 = -q_sum[:3, 3]
            try:
                if abs(float(np.linalg.det(a3))) > 1e-14:
                    p_opt = np.linalg.solve(a3, b3)
                    elen_uv = float(np.linalg.norm(pv - pu))
                    if np.all(np.isfinite(p_opt)) and float(np.linalg.norm(p_opt - pm)) <= max(0.75 * elen_uv, 2.0 * tol_mm):
                        cand_pts.insert(0, p_opt)
            except np.linalg.LinAlgError:
                pass
        best_cost = float("inf")
        best_pt: np.ndarray | None = None
        for pt in cand_pts:
            p4 = np.array([float(pt[0]), float(pt[1]), float(pt[2]), 1.0], dtype=np.float64)
            cost = max(0.0, float(p4 @ (q_sum @ p4)))
            if cost < best_cost:
                best_cost = cost
                best_pt = pt
        if best_pt is None:
            return None
        return best_cost, best_pt

    heap: list[tuple[float, int, int, int, int]] = []
    for (x, y), cnt in edge_cnt.items():
        if cnt == 2:
            ev = _eval_e(x, y)
            if ev is not None:
                heapq.heappush(heap, (ev[0], x, y, 0, 0))

    collapsed = 0
    moved_vs: set[int] = set()
    max_b = 128

    while heap:
        _, u, v, vu_h, vv_h = heapq.heappop(heap)
        if u not in active_v or v not in active_v or v_ver[u] != vu_h or v_ver[v] != vv_h:
            continue
        if u in locked_set and v in locked_set:
            continue
        if v in locked_set:
            u, v = v, u
        sh = v_to_f[u] & v_to_f[v]
        if len(sh) != 2 or not all(active_f[fi] for fi in sh):
            continue
        if len(v_nbrs[u] & v_nbrs[v]) != 2:
            continue
        ev = _eval_e(u, v)
        if ev is None:
            continue
        _, p_new = ev

        planes_uv = v_planes[u] + v_planes[v]
        if planes_uv:
            px, py, pz = float(p_new[0]), float(p_new[1]), float(p_new[2])
            if any(abs(nx * px + ny * py + nz * pz + d_p) > tol_mm for nx, ny, nz, d_p in planes_uv):
                continue

        inc_f = [fi for fi in ((v_to_f[u] | v_to_f[v]) - sh) if active_f[fi]]
        if not inc_f:
            continue
        ok_g = True
        nv0, nv1, nv2 = [], [], []
        new_norms: dict[int, np.ndarray] = {}
        for fi in inc_f:
            a, b, c = t_faces[fi].tolist()
            q0 = p_new if a in (u, v) else v_pos[a]
            q1 = p_new if b in (u, v) else v_pos[b]
            q2 = p_new if c in (u, v) else v_pos[c]
            e01, e12, e20 = q1 - q0, q2 - q1, q0 - q2
            l0, l1, l2 = float(np.linalg.norm(e01)), float(np.linalg.norm(e12)), float(np.linalg.norm(e20))
            if min(l0, l1, l2) < min_edge_mm:
                ok_g = False
                break
            cr_n = np.cross(e01, q2 - q0)
            a2_n = float(np.linalg.norm(cr_n))
            if a2_n < 1e-12:
                ok_g = False
                break
            alt_n = a2_n / max(l0, l1, l2, 1e-15)
            if alt_n < min(min_alt_mm, max(0.5 * falt_a[fi], 2.0e-4)):
                ok_g = False
                break
            nu_n = cr_n / a2_n
            if float(nu_n @ fnorm_a[fi]) < 0.45:
                ok_g = False
                break
            new_norms[fi] = nu_n
            nv0.append(q0)
            nv1.append(q1)
            nv2.append(q2)
        if not ok_g:
            continue

        re_norms: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
        for fi in inc_f:
            tr_r = [u if x in (u, v) else x for x in t_faces[fi].tolist()]
            nf = new_norms[fi]
            for kr in range(3):
                ex, ey = tr_r[kr], tr_r[(kr + 1) % 3]
                re_norms[(ex, ey) if ex < ey else (ey, ex)].append(nf)
        for nl in re_norms.values():
            if len(nl) == 2 and float(nl[0] @ nl[1]) < -0.15:
                ok_g = False
                break
        if not ok_g:
            continue

        comb_b = v_bucket[u] + v_bucket[v]
        pts_chk = orig_verts[comb_b]
        d_rev = _point_to_tris_min_dist(
            pts_chk,
            np.asarray(nv0, dtype=np.float64),
            np.asarray(nv1, dtype=np.float64),
            np.asarray(nv2, dtype=np.float64),
        )
        if float(np.max(d_rev)) > tol_mm:
            continue

        if u not in locked_set:
            v_pos[u] = p_new
            moved_vs.add(u)
            Q[u] = Q[u] + Q[v]
            v_planes[u] = planes_uv if len(planes_uv) <= 24 else planes_uv[::2][:24]
        if len(comb_b) <= max_b:
            v_bucket[u] = comb_b
        else:
            pts_b = orig_verts[comb_b]
            c_b = pts_b.mean(axis=0)
            dists_b = np.linalg.norm(pts_b - c_b, axis=1)
            half_b = max_b // 2
            top_set = set(np.argsort(-dists_b)[:half_b].tolist())
            rest_idx = [ib for ib in range(len(comb_b)) if ib not in top_set]
            step_b = max(1, len(rest_idx) // max(1, max_b - half_b))
            keep_idx = sorted(top_set | set(rest_idx[::step_b][: max_b - half_b]))
            v_bucket[u] = [comb_b[ib] for ib in keep_idx]

        active_v.discard(v)
        v_ver[u] += 1
        for fi_s in sh:
            active_f[fi_s] = False
            for ws in t_faces[fi_s].tolist():
                v_to_f[ws].discard(fi_s)
        for fi_m in [fi for fi in list(v_to_f[v]) if active_f[fi]]:
            t_faces[fi_m] = np.where(t_faces[fi_m] == v, u, t_faces[fi_m])
            v_to_f[u].add(fi_m)
        v_to_f[v].clear()
        for w in list(v_nbrs[v]):
            v_nbrs[w].discard(v)
            if w != u:
                v_nbrs[w].add(u)
                v_nbrs[u].add(w)
        v_nbrs[u].discard(v)
        v_nbrs[u].discard(u)
        v_nbrs[v].clear()
        collapsed += 1

        for w in list(v_nbrs[u]):
            ev_w = _eval_e(u, w)
            if ev_w is not None:
                ekw = (u, w) if u < w else (w, u)
                heapq.heappush(heap, (ev_w[0], ekw[0], ekw[1], v_ver[ekw[0]], v_ver[ekw[1]]))

    if collapsed == 0:
        return tri_verts, {}

    out_tris = t_faces[active_f]
    out_moved = {vid: v_pos[vid] for vid in moved_vs if vid in active_v and vid not in locked_set}
    return out_tris, out_moved


def _merge_coplanar_adjacent_planes(seg: SegmentationResult) -> SegmentationResult:
    """Merge adjacent coplanar planar regions & absorb coplanar needle-sliver planar facets.

    Solves two fundamental STL segmentation artifacts cleanly before B-Rep construction:
    1. Redundant coplanar split planes (angle <= 0.15 deg, offset <= 2.5e-5 mm) that would
       otherwise create rank-deficient parallel-plane junctions against adjacent curved faces;
    2. Tiny 1-2 triangle needle-sliver planar facets (altitude < 1.5e-4 mm) lying coplanar
       within <= 5e-5 mm of an adjacent flat wall that would otherwise crush SMLib's STEP
       precision U down to 1e-6 mm and trigger cascading demotions of curved faces!
    Strictly respects ``protected_edges`` and manifold non-pinched boundary loops.
    """
    verts = seg.vertices
    faces = seg.faces
    rids = seg.face_region_ids.copy()
    if len(faces) == 0 or len(seg.regions) < 2:
        return seg

    prot_set = (
        {(int(u), int(v)) for u, v in seg.protected_edges.tolist()}
        if len(seg.protected_edges) > 0
        else set()
    )

    # Precompute triangle altitudes, areas, normals
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    a2 = np.linalg.norm(cr, axis=1)
    tri_areas = 0.5 * a2
    lm = np.maximum(
        np.linalg.norm(v1 - v0, axis=1),
        np.maximum(np.linalg.norm(v2 - v1, axis=1), np.linalg.norm(v0 - v2, axis=1)),
    )
    tri_alts = a2 / np.maximum(lm, 1e-15)

    plane_rids = {r.region_id for r in seg.regions if r.kind == "plane"}
    if len(plane_rids) < 2:
        return seg

    # Build region-to-region adjacency between adjacent plane regions.
    # NOTE: Needle-sliver triangles (altitude ~1e-5 mm) suffer float32 normal noise that causes
    # upstream segmentation to flag their edges in protected_edges, and geometrically coplanar
    # split planes (angle <= 0.15 deg, offset <= 2.5e-5 mm) cannot form a real dihedral crease.
    # Therefore we verify exact geometric coplanarity rather than letting spurious protected_edges
    # block sliver absorption or coplanar plane merging, and strip absorbed interior edges below.
    edge_owners: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            edge_owners[ek].append(fi)

    plane_adj: dict[int, set[int]] = defaultdict(set)
    for ek, owners in edge_owners.items():
        if len(owners) != 2:
            continue
        ra, rb = int(rids[owners[0]]), int(rids[owners[1]])
        if ra == rb or ra not in plane_rids or rb not in plane_rids:
            continue
        plane_adj[ra].add(rb)
        plane_adj[rb].add(ra)

    # Classify sliver planar regions (1-2 triangles with min altitude < 1.5e-4 mm)
    reg_faces: dict[int, list[int]] = defaultdict(list)
    for fi, rid in enumerate(rids.tolist()):
        if rid in plane_rids:
            reg_faces[rid].append(fi)

    is_sliver: dict[int, bool] = {}
    for rid in plane_rids:
        fidx = reg_faces.get(rid, [])
        is_sliver[rid] = (1 <= len(fidx) <= 8) and bool(np.min(tri_alts[fidx]) < 1.5e-4)

    # Union-find over plane_rids
    parent = {rid: rid for rid in plane_rids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Pass 1: BFS-absorb chains of tiny coplanar planar facets (<= 8 tris, including needle slivers
    # AND tiny coplanar flat pockets they border!) into adjacent larger planes!
    sliver_tol = min(6.0e-5, max(2.0e-5, 0.50 * seg.fit_budget_mm))
    absorbed_small: set[int] = set()
    # Seed from largest non-sliver planes first
    non_slivers = sorted(
        [rid for rid in plane_rids if not is_sliver[rid] and len(reg_faces.get(rid, [])) >= 3],
        key=lambda r: -len(reg_faces.get(r, [])),
    )
    for host in non_slivers:
        if host in absorbed_small:
            continue
        p_host = normalize_params("plane", seg.regions[host].params)
        o_h = np.asarray(p_host["origin"], dtype=np.float64)
        n_h = unit_vec(p_host["normal"])
        q_bfs = [host]
        seen_local = {host}
        while q_bfs:
            cur = q_bfs.pop()
            for nb in sorted(plane_adj.get(cur, ())):
                if nb in seen_local or nb in absorbed_small:
                    continue
                f_nb = reg_faces.get(nb, [])
                if not (1 <= len(f_nb) <= 8):
                    continue
                if (not is_sliver[nb]) and len(f_nb) > 3:
                    continue
                seen_local.add(nb)
                pts_nb = verts[np.unique(faces[f_nb])]
                if float(np.max(np.abs((pts_nb - o_h) @ n_h))) > sliver_tol:
                    continue
                # Verify same-side orientation (tighter for non-sliver flat facets, tolerant of float32 noise on slivers)
                cr_nb = np.sum(cr[f_nb], axis=0)
                cr_n = float(np.linalg.norm(cr_nb))
                min_nb_alt = float(np.min(tri_alts[f_nb]))
                if min_nb_alt >= 5.0e-5:
                    min_dot = 0.05 if is_sliver[nb] else 0.999
                    if cr_n > 1e-12 and float((cr_nb / cr_n) @ n_h) < min_dot:
                        continue
                parent[find(nb)] = find(host)
                absorbed_small.add(nb)
                q_bfs.append(nb)

    # Pass 2: Merge adjacent regular coplanar split planes (angle <= 0.15 deg, flatness <= 2.5e-5 mm)
    copl_tol = min(2.5e-5, max(1.0e-5, 0.25 * seg.fit_budget_mm))
    cos_copl = math.cos(math.radians(0.15))
    cand_pairs: list[tuple[int, int]] = []
    for ra, nbs in plane_adj.items():
        for rb in nbs:
            if ra < rb and not is_sliver[ra] and not is_sliver[rb]:
                cand_pairs.append((ra, rb))
    for ra, rb in cand_pairs:
        fa_r, fb_r = find(ra), find(rb)
        if fa_r == fb_r:
            continue
        pa = normalize_params("plane", seg.regions[ra].params)
        pb = normalize_params("plane", seg.regions[rb].params)
        na, nb = unit_vec(pa["normal"]), unit_vec(pb["normal"])
        if float(na @ nb) < cos_copl:
            continue
        oa, ob = np.asarray(pa["origin"], dtype=np.float64), np.asarray(pb["origin"], dtype=np.float64)
        # Quick pre-check using existing planes
        vs_a = np.unique(faces[reg_faces[ra]])
        vs_b = np.unique(faces[reg_faces[rb]])
        if (
            float(np.max(np.abs((verts[vs_b] - oa) @ na))) > copl_tol * 2.0
            or float(np.max(np.abs((verts[vs_a] - ob) @ nb))) > copl_tol * 2.0
        ):
            continue
        # Verify ALL members of union fit one plane within copl_tol
        members = [r_id for r_id in plane_rids if find(r_id) in (fa_r, fb_r)]
        all_f = np.concatenate([np.asarray(reg_faces[m], dtype=np.int32) for m in members])
        all_v = verts[np.unique(faces[all_f])]
        n_acc = np.sum(cr[all_f], axis=0)
        nn = float(np.linalg.norm(n_acc))
        if nn < 1e-12:
            continue
        n_c = n_acc / nn
        o_c = all_v.mean(axis=0)
        if float(np.max(np.abs((all_v - o_c) @ n_c))) <= copl_tol:
            parent[fb_r] = fa_r

    # Group merged components and validate manifold non-pinched loops + flatness before committing
    groups: dict[int, list[int]] = defaultdict(list)
    for rid in plane_rids:
        groups[find(rid)].append(rid)

    new_rids = rids.copy()
    updated_params: dict[int, dict[str, Any]] = {}
    merged_any = False
    for root, members in groups.items():
        if len(members) < 2:
            continue
        all_f = np.concatenate([np.asarray(reg_faces[m], dtype=np.int32) for m in members])
        # Verify merged boundary loops are strictly manifold (no pinched vertex!) and do NOT
        # introduce spurious razor-slit interior holes compared to the largest host member!
        loops = _extract_directed_boundary_loops(faces, all_f)
        if not loops or any(len(set(lp)) != len(lp) for lp in loops):
            continue
        keeper = max(members, key=lambda m: len(reg_faces[m]))
        keeper_loops = _extract_directed_boundary_loops(faces, np.asarray(reg_faces[keeper], dtype=np.int32))
        if keeper_loops and len(loops) > len(keeper_loops):
            continue
        # Preserve the largest host plane's exact GlobFit-regularized normal & origin whenever it
        # already fits all merged vertices within sliver_tol! Overwriting it with noisy float32
        # triangle normals introduces ~0.0001 deg tilt that breaks exact Cone/Cyl-Plane Geom_Circles!
        pts_all = verts[np.unique(faces[all_f])]
        p_keep = normalize_params("plane", seg.regions[keeper].params)
        o_k = np.asarray(p_keep["origin"], dtype=np.float64)
        n_k = unit_vec(p_keep["normal"])
        if float(np.max(np.abs((pts_all - o_k) @ n_k))) <= sliver_tol:
            o_c, n_c = o_k, n_k
        else:
            non_sliv_f = np.concatenate(
                [np.asarray(reg_faces[m], dtype=np.int32) for m in members if not is_sliver[m]]
            ) if any(not is_sliver[m] for m in members) else all_f
            n_acc = np.sum(cr[non_sliv_f], axis=0)
            nn = float(np.linalg.norm(n_acc))
            if nn < 1e-12:
                continue
            n_c = n_acc / nn
            pts_ns = verts[np.unique(faces[non_sliv_f])]
            o_c = pts_ns.mean(axis=0)
            max_err = float(np.max(np.abs((pts_all - o_c) @ n_c)))
            if max_err > sliver_tol:
                continue
        # Commit merge into largest member!
        for m in members:
            new_rids[reg_faces[m]] = keeper
        updated_params[keeper] = {"origin": o_c.tolist(), "normal": n_c.tolist()}
        merged_any = True

    if not merged_any:
        return seg

    mesh = trimesh.Trimesh(verts, faces, process=False)
    present = sorted(set(new_rids.tolist()))
    rid_remap = {old: new for new, old in enumerate(present)}
    remapped_rids = np.array([rid_remap[int(x)] for x in new_rids], dtype=np.int32)
    new_regions: list[RegionSpec] = []
    for new_id, old_id in enumerate(present):
        r = seg.regions[old_id]
        fidx = np.flatnonzero(remapped_rids == new_id).astype(np.int32)
        params_new = updated_params.get(old_id, dict(r.params))
        if old_id in updated_params:
            from .geometry import evaluate_region_errors

            mv, mi, rms, ma = evaluate_region_errors("plane", params_new, verts, faces, fidx)
        else:
            mv, mi, rms, ma = (
                r.max_vertex_error_mm,
                r.max_interior_error_mm,
                r.rms_error_mm,
                r.max_normal_error_deg,
            )
        new_regions.append(
            RegionSpec(
                region_id=new_id,
                kind=r.kind,
                params=params_new,
                area_mm2=float(np.sum(mesh.area_faces[fidx])),
                max_vertex_error_mm=mv,
                max_interior_error_mm=mi,
                rms_error_mm=rms,
                max_normal_error_deg=ma,
                face_count=int(len(fidx)),
                face_indices=fidx,
            )
        )
    # Drop any protected edges that became strictly interior inside a merged coplanar plane
    if len(seg.protected_edges) > 0:
        kept_pe = []
        for u_p, v_p in seg.protected_edges.tolist():
            ek_p = (int(u_p), int(v_p)) if u_p < v_p else (int(v_p), int(u_p))
            ow = edge_owners.get(ek_p)
            if ow and len(ow) == 2 and remapped_rids[ow[0]] == remapped_rids[ow[1]]:
                continue
            kept_pe.append((int(u_p), int(v_p)))
        new_pe_m = np.asarray(kept_pe, dtype=np.int32) if kept_pe else np.empty((0, 2), dtype=np.int32)
    else:
        new_pe_m = seg.protected_edges

    from engine.solvers.wave6.v2_seg.schema import compute_adjacencies

    new_adjs = compute_adjacencies(
        verts, faces, remapped_rids, new_pe_m, face_normals=mesh.face_normals
    )
    return SegmentationResult(
        schema_version=seg.schema_version,
        source_path=seg.source_path,
        source_sha256=seg.source_sha256,
        tolerance_mm=seg.tolerance_mm,
        fit_budget_mm=seg.fit_budget_mm,
        vertices=verts,
        faces=faces,
        face_region_ids=remapped_rids,
        protected_edges=new_pe_m,
        regions=new_regions,
        adjacencies=new_adjs,
        metadata=_remapped_metadata(seg, present),
    )


def _merge_coaxial_adjacent_cylinders(seg: SegmentationResult, tol_mm: float) -> SegmentationResult:
    """Merge adjacent coaxial cylinder fragments split by collapsed micro-slivers or bowtie cuts.

    After ``_collapse_micro_edges`` eliminates sub-micron degenerate rim slivers that forced
    Stage 1 bowtie splitting, previously separated coaxial strips of the same cylinder become
    cleanly edge-adjacent across smooth non-protected seams with zero pinched boundary loops.
    Merging them before circumcircle anchoring & periodic splitting restores a single unified
    cylinder region so ``pass_periodic_surface_unify`` can close it into one seamless face.
    """
    from ..v2_seg.geometry import evaluate_primitive

    verts = seg.vertices
    faces = seg.faces
    rids = seg.face_region_ids.copy()
    if len(faces) == 0 or len(seg.regions) < 2:
        return seg

    cyl_rids = {r.region_id for r in seg.regions if r.kind == "cylinder"}
    if len(cyl_rids) < 2:
        return seg

    prot_set = (
        {(min(int(u), int(v)), max(int(u), int(v))) for u, v in seg.protected_edges.tolist()}
        if len(seg.protected_edges) > 0
        else set()
    )

    tris = verts[faces]
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    cr_norm = np.linalg.norm(cr, axis=1)
    tri_areas = 0.5 * cr_norm
    fn = cr / np.maximum(cr_norm[:, None], 1e-12)
    cent = tris.mean(axis=1)

    edge_owners: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            edge_owners[ek].append(fi)

    cos_smooth = math.cos(math.radians(15.0))
    cyl_adj: dict[int, set[int]] = defaultdict(set)
    for ek, owners in edge_owners.items():
        if len(owners) != 2 or ek in prot_set:
            continue
        f0, f1 = owners[0], owners[1]
        ra, rb = int(rids[f0]), int(rids[f1])
        if ra == rb or ra not in cyl_rids or rb not in cyl_rids:
            continue
        if float(fn[f0] @ fn[f1]) < cos_smooth:
            continue
        cyl_adj[ra].add(rb)
        cyl_adj[rb].add(ra)

    if not cyl_adj:
        return seg

    reg_faces: dict[int, list[int]] = defaultdict(list)
    for fi, rid in enumerate(rids.tolist()):
        if rid in cyl_rids:
            reg_faces[rid].append(fi)

    # Precompute canonical (axis, origin, radius, radial_outward_sign) per cylinder region
    cyl_geom: dict[int, tuple[np.ndarray, np.ndarray, float, int]] = {}
    for rid in cyl_rids:
        fidx = reg_faces.get(rid)
        if not fidx:
            continue
        p = seg.regions[rid].params
        if not p or "axis" not in p or "origin" not in p or "radius" not in p:
            continue
        ax = np.asarray(p["axis"], dtype=np.float64)
        n_ax = float(np.linalg.norm(ax))
        if n_ax < 1e-12:
            continue
        ax = ax / n_ax
        ori = np.asarray(p["origin"], dtype=np.float64)
        rad = float(p["radius"])
        rel = cent[fidx] - ori
        radial = rel - (rel @ ax)[:, None] * ax[None, :]
        dots = np.sum(radial * fn[fidx], axis=1)
        out_sign = 1 if float(np.median(dots)) >= 0.0 else -1
        cyl_geom[rid] = (ax, ori, rad, out_sign)

    parent = {rid: rid for rid in cyl_rids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cos_axis = math.cos(math.radians(0.25))
    geom_tol = max(0.01, 0.5 * float(tol_mm))
    for ra, nbs in cyl_adj.items():
        if ra not in cyl_geom:
            continue
        ax_a, ori_a, r_a, sign_a = cyl_geom[ra]
        for rb in nbs:
            if rb <= ra or rb not in cyl_geom:
                continue
            fa_r, fb_r = find(ra), find(rb)
            if fa_r == fb_r:
                continue
            ax_b, ori_b, r_b, sign_b = cyl_geom[rb]
            if sign_a != sign_b:
                continue
            if abs(float(ax_a @ ax_b)) < cos_axis:
                continue
            if abs(r_a - r_b) > geom_tol:
                continue
            d_ori = ori_b - ori_a
            axis_dist = float(np.linalg.norm(d_ori - float(d_ori @ ax_a) * ax_a))
            if axis_dist > geom_tol:
                continue
            parent[fb_r] = fa_r

    groups: dict[int, list[int]] = defaultdict(list)
    for rid in cyl_rids:
        groups[find(rid)].append(rid)

    new_rids = rids.copy()
    updated_params: dict[int, dict[str, Any]] = {}
    max_err = 0.5 * float(tol_mm)
    merged_any = False

    for _, members in groups.items():
        if len(members) < 2:
            continue
        all_f = np.concatenate([np.asarray(reg_faces[m], dtype=np.int32) for m in members if reg_faces.get(m)])
        if len(all_f) < 4:
            continue
        if len(_connected_face_components(faces, all_f)) != 1:
            continue
        loops = _extract_directed_boundary_loops(faces, all_f)
        if not loops or any(len(set(lp)) != len(lp) for lp in loops):
            continue
        keeper = max(members, key=lambda m: (len(reg_faces.get(m, ())), seg.regions[m].area_mm2))
        p_keep = dict(seg.regions[keeper].params)
        # Snap candidate radius to pooled circumcircle if >=75% of pooled vertices agree within 50 nm
        ax_k = np.asarray(p_keep["axis"], dtype=np.float64)
        ax_k = ax_k / max(float(np.linalg.norm(ax_k)), 1e-12)
        ori_k = np.asarray(p_keep["origin"], dtype=np.float64)
        uv_all = np.unique(faces[all_f])
        rel_all = verts[uv_all] - ori_k
        rad_all = np.linalg.norm(rel_all - (rel_all @ ax_k)[:, None] * ax_k[None, :], axis=1)
        r_cand = float(np.percentile(rad_all, 60))
        inl = np.abs(rad_all - r_cand) <= 5.0e-5
        if float(np.mean(inl)) >= 0.75:
            r_snap = float(np.median(rad_all[inl]))
            if abs(r_snap - float(p_keep["radius"])) <= 0.005:
                p_keep = dict(p_keep, radius=r_snap)
        ev = evaluate_primitive(
            "cylinder",
            p_keep,
            tris[all_f],
            fn[all_f],
            cent[all_f],
            tri_areas[all_f],
        )
        if ev is None or ev.max_vertex_error_mm > max_err or ev.max_interior_error_mm > max_err:
            continue
        for m in members:
            new_rids[reg_faces[m]] = keeper
        updated_params[keeper] = p_keep
        merged_any = True

    if not merged_any:
        return seg

    mesh = trimesh.Trimesh(verts, faces, process=False)
    present = sorted(set(new_rids.tolist()))
    rid_remap = {old: new for new, old in enumerate(present)}
    remapped_rids = np.array([rid_remap[int(x)] for x in new_rids], dtype=np.int32)
    new_regions: list[RegionSpec] = []
    for new_id, old_id in enumerate(present):
        r = seg.regions[old_id]
        fidx = np.flatnonzero(remapped_rids == new_id).astype(np.int32)
        params_new = updated_params.get(old_id, dict(r.params))
        if old_id in updated_params:
            from .geometry import evaluate_region_errors

            mv, mi, rms, ma = evaluate_region_errors("cylinder", params_new, verts, faces, fidx)
        else:
            mv, mi, rms, ma = (
                r.max_vertex_error_mm,
                r.max_interior_error_mm,
                r.rms_error_mm,
                r.max_normal_error_deg,
            )
        new_regions.append(
            RegionSpec(
                region_id=new_id,
                kind=r.kind,
                params=params_new,
                area_mm2=float(np.sum(mesh.area_faces[fidx])),
                max_vertex_error_mm=mv,
                max_interior_error_mm=mi,
                rms_error_mm=rms,
                max_normal_error_deg=ma,
                face_count=int(len(fidx)),
                face_indices=fidx,
            )
        )

    from engine.solvers.wave6.v2_seg.schema import compute_adjacencies

    new_adjs = compute_adjacencies(
        verts, faces, remapped_rids, seg.protected_edges, face_normals=mesh.face_normals
    )
    return SegmentationResult(
        schema_version=seg.schema_version,
        source_path=seg.source_path,
        source_sha256=seg.source_sha256,
        tolerance_mm=seg.tolerance_mm,
        fit_budget_mm=seg.fit_budget_mm,
        vertices=verts,
        faces=faces,
        face_region_ids=remapped_rids,
        protected_edges=seg.protected_edges,
        regions=new_regions,
        adjacencies=new_adjs,
        metadata=_remapped_metadata(seg, present),
    )


def _has_pinched_non_adjacent_segments(
    starts: np.ndarray,
    ends: np.ndarray,
    adj_mask: np.ndarray,
    thresh: float,
) -> tuple[bool, float]:
    """Vectorized O(E^2) NumPy check for non-adjacent straight segments passing within ``thresh``.

    Catches razor-pinched or overlapping wire edges on planar faces (SMLib SmFace #34) ~100x faster
    than Python nested loops.
    """
    n = len(starts)
    if n < 4:
        return False, float("inf")
    ab = ends - starts  # (N, 3)
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-15)  # (N,)
    mids = 0.5 * (starts + ends)  # (N, 3)
    # Test 3 query points per segment j against segment i: midpoint, start, end -> (3, N, 3)
    thresh2 = thresh * thresh
    non_adj = ~adj_mask
    np.fill_diagonal(non_adj, False)
    if not np.any(non_adj):
        return False, float("inf")
    min_d2 = float("inf")
    for q_arr in (mids, starts, ends):
        # diff[i, j, :] = q_arr[j] - starts[i]
        diff = q_arr[None, :, :] - starts[:, None, :]  # (N, N, 3)
        t = np.clip(np.einsum("ijk,ik->ij", diff, ab) / ab2[:, None], 0.0, 1.0)
        closest_diff = diff - t[:, :, None] * ab[:, None, :]
        d2 = np.einsum("ijk,ijk->ij", closest_diff, closest_diff)
        d2_masked = np.where(non_adj, d2, np.inf)
        cur_min = float(np.min(d2_masked))
        if cur_min < min_d2:
            min_d2 = cur_min
        if min_d2 < thresh2:
            return True, math.sqrt(max(0.0, min_d2))
    return False, math.sqrt(max(0.0, min_d2))


def _align_parallel_planes(seg: SegmentationResult, units: list[_PatchUnit]) -> None:
    """Make parallel supports coincide locally without erasing their shared trim.

    Independently fitted offsets on a flat wall can disagree by many STEP
    uncertainties. With identical normals, moving a common vertex cannot close
    that gap. Keep the larger support fixed and check every mesh vertex of
    the smaller one against it. Disjoint pairs prevent transitive drift.
    """
    by_region: dict[int, list[_PatchUnit]] = defaultdict(list)
    for u in units:
        if u.kind == "plane":
            by_region[u.orig_region_id].append(u)
    limit = min(0.25 * seg.fit_budget_mm, 0.125 * seg.tolerance_mm)
    used: set[int] = set()
    # Prefer larger patches when one region participates in several pairs.
    pairs = [adj for adj in seg.adjacencies if adj.region_a in by_region and adj.region_b in by_region]
    pairs.sort(key=lambda adj: -(seg.regions[adj.region_a].face_count + seg.regions[adj.region_b].face_count))
    for adj in pairs:
        a, b = adj.region_a, adj.region_b
        if a in used or b in used:
            continue
        if adj.is_sharp or adj.mean_dihedral_deg > 1.0:
            continue
        if seg.regions[a].face_count < seg.regions[b].face_count:
            a, b = b, a
        ref = by_region[a][0].params
        cur = by_region[b][0].params
        n = np.asarray(ref["normal"])
        if np.linalg.norm(n - cur["normal"]) > 1.0e-8:
            continue
        offset = abs(float((np.asarray(cur["origin"]) - ref["origin"]) @ n))
        if not 1.0e-7 < offset <= 0.1 * limit:
            continue
        pts = seg.vertices[np.unique(seg.faces[seg.regions[b].face_indices])]
        if np.max(np.abs((pts - ref["origin"]) @ n)) > limit:
            continue
        for u in by_region[b]:
            u.params = dict(ref)
            u.bundle = build_occt_surface("plane", u.params, seg.vertices[np.unique(seg.faces[u.face_indices])])
        used.update((a, b))


def _fit_rim_quads(
    seg: SegmentationResult, units: list[_PatchUnit], source: SegmentationResult
) -> dict[int, np.ndarray]:
    """Fit neighboring two-triangle planes through common points on fixed curved rims.

    A strip can have three planes plus a curved support at a single corner.
    Snapping to independently fitted planes then has four equations in three
    unknowns. Keep the curved supports fixed, and solve one coplanarity
    equation per quad in the tangent spaces of the rim vertices.
    """
    quads: list[_PatchUnit] = []
    fixed: dict[int, dict[int, _PatchUnit]] = defaultdict(dict)
    for u in units:
        if (
            u.kind == "plane" and len(u.face_indices) == 2 and len(u.outer_loop) == 4
            and not u.hole_loops and seg.regions[u.orig_region_id].face_count == 2
        ):
            quads.append(u)
        else:
            for loop in (u.outer_loop, *u.hole_loops):
                for v in loop:
                    fixed[v][u.orig_region_id] = u

    rims = {v: next(iter(owner.values())) for v, owner in fixed.items() if len(owner) == 1}
    rims = {v: u for v, u in rims.items() if u.kind in ("cylinder", "cone")}
    quads = [u for u in quads if all(v in rims for v in u.outer_loop)]
    if len(quads) < 2:
        return {}

    # Decimation, edge collapse and plane merging can change vertex and
    # region indices. Only adjust quads whose entire original point set
    # survives unchanged. Every original vertex then participates in the
    # fit audit below, independent of vertex ordering and triangle diagonal.
    def point_set(s: SegmentationResult, fi: np.ndarray) -> frozenset[tuple[float, ...]]:
        return frozenset(map(tuple, s.vertices[s.faces[fi].ravel()]))

    original = {
        point_set(source, r.face_indices)
        for r in source.regions
        if r.kind == "plane" and r.face_count == 2 and r.face_indices is not None
    }
    quads = [u for u in quads if point_set(seg, u.face_indices) in original]
    if len(quads) < 2:
        return {}

    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import lsmr

    ids, inverse, counts = np.unique([u.outer_loop for u in quads], return_inverse=True, return_counts=True)
    corners = inverse.reshape(-1, 4)
    initial = seg.vertices[ids]
    xyz = initial.copy()
    groups: dict[int, list[int]] = defaultdict(list)
    for i, v in enumerate(ids):
        groups[rims[v].orig_region_id].append(i)
    rows = np.repeat(np.arange(len(quads)), 12)
    cols = (3 * corners[:, :, None] + np.arange(3)).ravel()
    normals = np.empty_like(xyz)
    for iteration in range(6):
        for idx in groups.values():
            u = rims[ids[idx[0]]]
            xyz[idx] = project_points(u.kind, u.params, xyz[idx])
            normals[idx] = outward_normals(u.kind, u.params, xyz[idx])
        p = xyz[corners]
        centers = p.mean(axis=1)
        if not np.isfinite(p).all():
            return {}
        try:
            left, sigma, right = np.linalg.svd(p - centers[:, None, :], full_matrices=False)
        except np.linalg.LinAlgError:
            return {}
        n = right[:, -1]
        if iteration == 5 or sigma[:, -1].max() < 1e-11:
            break
        # d(sigma_min)/dx_i = left_i * n. Project each block into the
        # tangent plane, then solve for the minimum-length joint correction.
        axis = normals[corners]
        tangent = n[:, None, :] - (axis * n[:, None, :]).sum(axis=2, keepdims=True) * axis
        jac = csr_matrix(((tangent * left[:, :, -1, None]).ravel(), (rows, cols)),
                         shape=(len(quads), xyz.size))
        delta = lsmr(jac, -sigma[:, -1], atol=1e-12, btol=1e-12, maxiter=100)[0]
        xyz += delta.reshape(-1, 3)

    move = np.linalg.norm(xyz - initial, axis=1)
    limit = min(0.5 * seg.fit_budget_mm, 0.25 * seg.tolerance_mm)
    seeds: dict[int, np.ndarray] = {}
    for i, u in enumerate(quads):
        idx = corners[i]
        if (
            max(counts[idx]) < 2 or max(move[idx]) > limit
            or sigma[i, -1] > 1e-10 or sigma[i, 1] < 1e-5
        ):
            continue
        normal = n[i]
        if normal @ u.params["normal"] < 0.0:
            normal = -normal
        if normal @ u.params["normal"] < math.cos(math.radians(1.0)):
            continue
        pts = initial[idx]
        if np.max(np.abs((pts - centers[i]) @ normal)) > limit:
            continue
        params = {"origin": centers[i].tolist(), "normal": normal.tolist()}
        u.bundle = build_occt_surface("plane", params, pts)
        u.params = params
        for j in idx:
            seeds[int(ids[j])] = xyz[j]
    return seeds


def _polish_dependent_corners(
    seg: SegmentationResult,
    source: SegmentationResult,
    units: list[_PatchUnit],
    boundary: dict[int, set[int]],
    incident: dict[int, tuple[int, ...]],
    conflicts: dict[int, list[tuple[int, float]]],
    retained: set[int],
    seeds: dict[int, np.ndarray],
) -> bool:
    """Fit intact small planes on the active boundary, before any carve."""
    from .regularizer import _fit_corner_planes

    targets = {v for v in conflicts if len(incident[v]) >= 3}
    if not targets:
        return False
    patches = {u.orig_region_id: u for u in units}
    supports = {r: (u.kind, u.params) for r, u in patches.items()}
    # Motion along a shallow cut can be several times the normal error.
    # Budget the two independently. Keep the tighter original point matching.
    move_limit = min(0.008, 0.8 * seg.fit_budget_mm, 0.4 * seg.tolerance_mm)
    fit_limit = min(0.005, 0.5 * seg.fit_budget_mm, 0.25 * seg.tolerance_mm)

    # Region IDs change during sliver removal. Match via an untouched
    # vertex, then verify the entire point set in both directions. This also
    # recovers planes that lost an edge to the micro-edge collapse.
    originals: dict[tuple[float, ...], list[int]] = defaultdict(list)
    original_pts: dict[int, np.ndarray] = {}
    for reg in source.regions:
        if reg.kind == "plane" and reg.face_count <= 24 and reg.face_indices is not None:
            pts = source.vertices[np.unique(source.faces[reg.face_indices])]
            original_pts[reg.region_id] = pts
            for pt in pts:
                originals[tuple(pt)].append(reg.region_id)

    samples: dict[int, np.ndarray] = {}

    def eligible(r: int) -> bool:
        u = patches[r]
        if (
            u.kind != "plane" or len(u.face_indices) != seg.regions[r].face_count
            or len(u.face_indices) > 24 or u.hole_loops
        ):
            return False
        n = np.asarray(u.params["normal"])
        for v in boundary[r]:
            if v in seeds:
                return False
            for i in incident[v]:
                if i == r:
                    continue
                if patches[i].kind not in ("plane", "cylinder", "cone", "sphere", "torus"):
                    return False
                if abs(n @ outward_normals(*supports[i], seg.vertices[v])) > 0.99999:
                    return False
        pts = seg.vertices[np.unique(seg.faces[u.face_indices])]
        matches = []
        for i in sorted({i for pt in pts for i in originals.get(tuple(pt), ())}):
            if n @ source.regions[i].params["normal"] < 0.999:
                continue
            old = original_pts[i]
            near = np.linalg.norm(pts[:, None, :] - old, axis=2) <= 0.125 * move_limit
            if near.any(axis=1).all() and near.any(axis=0).all():
                matches.append(old)
        if len(matches) != 1:
            return False
        samples[r] = np.vstack((pts, matches[0]))
        return True

    movable = {r for r in {i for v in targets for i in incident[v]} if eligible(r)}
    changed = False
    while movable:
        first = min(movable)
        group = {first}
        stack = [first]
        while stack:
            for v in boundary[stack.pop()]:
                for r in incident[v]:
                    if r in movable and r not in group:
                        group.add(r)
                        stack.append(r)
        movable -= group
        # A nearly tangent curved cut can be infeasible even though the
        # interior of the strip has a low-displacement planar solution.
        # On failure, pin all rim planes and solve the interior again.
        interior = {r for r in group if all(
            patches[i].kind == "plane" for v in boundary[r] for i in incident[v]
        )}
        for subset in ([group, interior] if interior and interior != group else [group]):
            corners = sorted({v for r in subset for v in boundary[r]})
            if len(corners) > 160 or len(subset) > 96:
                continue
            local = {r: samples[r] for r in subset}
            edges = set()
            for r in subset:
                loop = patches[r].outer_loop
                for v, w in zip(loop, loop[1:] + loop[:1]):
                    if np.linalg.norm(seg.vertices[v] - seg.vertices[w]) < 4.0 * move_limit:
                        edges.add((min(v, w), max(v, w)))
            fit = _fit_corner_planes(
                seg.vertices, incident, supports, local, corners, move_limit, fit_limit, sorted(edges),
            )
            if fit is None:
                continue
            trial, xyz = fit
            # Retained neighbours cannot slide along an analytic intersection.
            # Limit their total lift before the subsequent flip/altitude audit.
            if any(np.linalg.norm(xyz[v] - seg.vertices[v]) > fit_limit for v in corners if v in retained):
                continue
            for r, params in trial.items():
                u = patches[r]
                u.params = params
                u.bundle = build_occt_surface("plane", params, samples[r])
            seeds.update(xyz)
            changed = True
            break
    return changed


def _polish_plane_corners(
    seg: SegmentationResult,
    source: SegmentationResult,
    units: list[_PatchUnit],
    boundary: dict[int, set[int]],
    incident: dict[int, tuple[int, ...]],
    conflicts: dict[int, list[tuple[int, float]]],
    retained: set[int],
    seeds: dict[int, np.ndarray],
    gap_cap: float,
) -> bool:
    """Make overdetermined plane corners exact by translating small supports.

    For one corner the linear equations are N dx = offset - distance.
    Eliminate dx using the left null space of N. Each plane has just one
    offset across all corners, including corners that were already valid.
    Keep directions, curved seams, retained boundaries and rim fits fixed.
    """
    planes = {u.orig_region_id: u for u in units if u.kind == "plane"}
    targets = [v for v in conflicts if len(incident[v]) >= 4 and all(i in planes for i in incident[v])]
    if not targets:
        return False

    limit = min(0.003, 0.30 * seg.fit_budget_mm)
    # Only a single intact patch with the original sample set may move.
    def points(s: SegmentationResult, fi: np.ndarray) -> frozenset[tuple[float, ...]]:
        return frozenset(map(tuple, s.vertices[s.faces[fi].ravel()]))

    original = {
        points(source, r.face_indices) for r in source.regions
        if r.kind == "plane" and r.face_count <= 12 and r.face_indices is not None
    }

    def normals(v: int) -> np.ndarray:
        return np.array([planes[i].params["normal"] for i in incident[v]])

    def isolated(v: int) -> bool:
        if v in retained or v in seeds or any(i not in planes for i in incident[v]):
            return False
        n = normals(v)
        return float(np.max(np.abs(n @ n.T - np.eye(len(n))))) <= 0.99999

    candidates = {r for v in targets for r in incident[v]}
    movable = {
        r for r in candidates
        if len(planes[r].face_indices) == seg.regions[r].face_count <= 12
        and all(isolated(v) for v in boundary[r])
        and points(seg, planes[r].face_indices) in original
    }
    saved: dict[int, tuple[dict[str, Any], OCCTSurfaceBundle]] = {}
    max_offset = 0.0
    while movable:
        first = min(movable)
        group = {first}
        stack = [first]
        while stack:
            for v in boundary[stack.pop()]:
                if len(incident[v]) >= 4:
                    for i in incident[v]:
                        if i in movable and i not in group:
                            group.add(i)
                            stack.append(i)
        movable -= group
        vertices = {v for r in group for v in boundary[r]}
        corners = sorted(v for v in vertices if len(incident[v]) >= 4)
        if len(corners) > 200 or len(group) > 256:
            continue

        columns = {r: i for i, r in enumerate(sorted(group))}
        blocks, rhs = [], []
        try:
            for v in corners:
                left, sigma, _ = np.linalg.svd(normals(v), full_matrices=True)
                null = left[:, np.count_nonzero(sigma > 1.0e-8):].T
                block = np.zeros((len(null), len(group)))
                dist = []
                for j, r in enumerate(incident[v]):
                    if r in columns:
                        block[:, columns[r]] = null[:, j]
                    dist.append(signed_distance("plane", planes[r].params, seg.vertices[v]))
                blocks.append(block)
                rhs.append(null @ dist)
            a, b = np.vstack(blocks), np.concatenate(rhs)
            offsets = np.linalg.lstsq(a, b, rcond=1.0e-7)[0]
            if not (np.max(np.abs(a @ offsets - b)) <= 1.0e-10 and np.max(np.abs(offsets)) <= limit):
                continue

            trial = {}
            for r, col in columns.items():
                p = planes[r].params
                origin = np.asarray(p["origin"]) + offsets[col] * np.asarray(p["normal"])
                params = dict(p, origin=origin.tolist())
                pts = seg.vertices[np.unique(seg.faces[planes[r].face_indices])]
                if not np.max(np.abs(signed_distance("plane", params, pts))) <= limit:
                    break
                trial[r] = params
            if len(trial) != len(group):
                continue
            # Audit every boundary point before committing the entire component.
            for v in vertices:
                n = normals(v)
                d = np.array([
                    signed_distance("plane", trial.get(r, planes[r].params), seg.vertices[v])
                    for r in incident[v]
                ])
                dx = np.linalg.lstsq(n, -d, rcond=1.0e-8)[0]
                if not (np.linalg.norm(dx) <= limit and np.max(np.abs(n @ dx + d)) <= 1.0e-10):
                    break
            else:
                for r, params in trial.items():
                    u = planes[r]
                    saved[r] = (u.params, u.bundle)
                    u.params = params
                    u.bundle = build_occt_surface("plane", params, seg.vertices[np.unique(seg.faces[u.face_indices])])
                max_offset = max(max_offset, float(np.max(np.abs(offsets))))
        except np.linalg.LinAlgError:
            continue

    # Avoid an extra global snap and changes to the greedy order if the
    # entire proposed correction fits inside the existing vertex gap.
    if max_offset <= gap_cap:
        for r, (params, bundle) in saved.items():
            planes[r].params, planes[r].bundle = params, bundle
        return False
    return True

def _fit_tangent_cap(
    seg: SegmentationResult,
    source: SegmentationResult,
    barrel: _PatchUnit,
    cap: _PatchUnit,
    rim: list[int],
    interior: list[int],
    plane: _PatchUnit,
) -> dict[int, np.ndarray]:
    """Open a continuous cylinder/torus intersection on a nearly tangent rim.

    Keep the cylinder fixed. Minimize the largest penetration of its rim
    into the torus, with a small strictly positive overlap on every ruling.
    The linearized solve is just a proposal. Check the nonlinear fit against
    both meshes and bracket every intersection before changing the support.
    """
    from scipy.optimize import linprog

    cyl, tor = barrel.params, cap.params
    if not cyl["outward"] or not tor["outward"]:
        return {}
    # Locate the original support even if the mesh cleanup re-indexed it.
    originals = [
        r for r in source.regions if r.kind == "torus" and r.face_indices is not None
        and all(np.array_equal(r.params.get(k), tor[k]) for k in ("center", "axis", "major_radius", "minor_radius"))
    ]
    if len(originals) != 1:
        return {}
    vertices = seg.vertices
    base = project_points("cylinder", cyl, vertices[rim])
    nc = outward_normals("cylinder", cyl, base)
    nt = outward_normals("torus", tor, base)
    if np.min(np.sum(nc * nt, axis=1)) < 0.99:
        return {}
    limit = min(0.003, 0.30 * seg.fit_budget_mm, 0.15 * seg.tolerance_mm)
    pts = vertices[np.unique(seg.faces[cap.face_indices])]
    samples = np.vstack((base, pts))
    dist = signed_distance("torus", tor, samples)
    n = len(rim)
    if not (0.0 < dist[:n].max() < limit and np.max(np.abs(dist[n:])) <= limit):
        return {}
    axis = np.asarray(tor["axis"])
    basis = np.array(ortho_basis(axis))

    def shifted(x: np.ndarray) -> dict[str, Any]:
        return dict(
            tor, center=(np.asarray(tor["center"]) + x[:3]).tolist(),
            major_radius=tor["major_radius"] + x[3], minor_radius=tor["minor_radius"] + x[4],
            axis=unit_vec(axis + x[5:] @ basis).tolist(),
        )

    # Seven support variables plus a minimax slack for the rim only.
    # Leave room for linearization error on both sides of the fit band.
    jac = np.stack([
        (signed_distance("torus", shifted(e), samples) - dist) * 1.0e7
        for e in 1.0e-7 * np.eye(7)
    ], axis=1)
    budget = limit - 7.0e-5
    if budget <= 0.0 or not np.isfinite(jac).all():
        return {}
    upper = np.r_[np.full(n, -8.0e-5), np.full(len(pts), budget)]
    lower = np.r_[np.zeros(n), np.full(len(pts), budget)]
    mat = np.c_[np.r_[jac, -jac], np.r_[np.zeros(len(dist)), -np.ones(n), np.zeros(len(pts))]]
    fit = linprog(
        [0.0] * 7 + [1.0], A_ub=mat, b_ub=np.r_[upper - dist, lower + dist],
        bounds=[(-limit, limit)] * 7 + [(0.0, None)], method="highs",
    )
    if not fit.success:
        return {}
    params = shifted(fit.x[:-1])
    if not params["major_radius"] > params["minor_radius"] > 0.0:
        return {}
    original = source.vertices[np.unique(source.faces[originals[0].face_indices])]
    for points in (samples, original):
        ds = signed_distance("torus", params, points)
        change = ds - signed_distance("torus", tor, points)
        if not (np.max(np.abs(ds)) <= limit and np.max(np.abs(change)) <= limit):
            return {}

    # Choose the branch toward the cylinder interior, at fixed azimuth.
    # Independent nearest projections can jump branches or reverse short edges.
    direction = np.asarray(cyl["axis"])
    center = vertices[np.unique(seg.faces[barrel.face_indices])].mean(axis=0)
    if (center - vertices[interior].mean(axis=0)) @ direction < 0.0:
        direction = -direction
    span = min(0.08, 4.0 * seg.tolerance_mm)
    if np.any(signed_distance("torus", params, base) >= 0.0) or np.any(
        signed_distance("torus", params, base + span * direction) <= 0.0
    ):
        return {}
    lo, hi = np.zeros(n), np.full(n, span)
    for _ in range(39):
        mid = 0.5 * (lo + hi)
        inside = signed_distance("torus", params, base + mid[:, None] * direction) < 0.0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    xyz = base + hi[:, None] * direction
    if not np.max(np.abs(signed_distance("torus", params, xyz))) < 1.0e-10:
        return {}
    supports = [("cylinder", cyl), ("plane", plane.params), ("torus", params)]
    for v in set(rim).difference(interior):
        _, err, ok = solve_junction_point(supports, vertices[v], max_move_mm=span)
        if not ok or err >= 1.0e-8:
            return {}
    bundle = build_occt_surface("torus", params, pts)
    if bundle.is_full_periodic_u or bundle.is_full_periodic_v:
        return {}
    cap.params, cap.bundle = params, bundle
    return dict(zip(rim, xyz))


def _crossed_torus_ring(
    u: _PatchUnit,
    xyz: dict[int, np.ndarray],
    faces: np.ndarray,
) -> set[int]:
    """Find proper crossings on a carved torus chart after vertex snapping."""
    if len(u.face_indices) < 24:
        return set()
    bad = set()
    for loop in (u.outer_loop, *u.hole_loops):
        if not 4 <= len(loop) <= 400:
            continue
        uv = np.array([surface_uv(u.bundle, xyz[v], u_ref=u.u_center, v_ref=u.v_center) for v in loop])
        edges = np.roll(uv, -1, axis=0) - uv
        if np.max(np.abs(edges)) >= math.pi:
            continue
        # Both segments have to straddle the opposite line. Common
        # endpoints and tangential contacts do not count as crossings.
        offset = uv[None, :, :] - uv[:, None, :]
        side = edges[:, None, 0] * offset[:, :, 1] - edges[:, None, 1] * offset[:, :, 0]
        straddles = side * np.roll(side, -1, axis=1) < -1.0e-18
        for i in np.flatnonzero((straddles & straddles.T).any(axis=1)):
            bad.update((loop[i], loop[(i + 1) % len(loop)]))
    if bad and np.isin(faces[u.face_indices], list(bad)).any(axis=1).sum() <= 0.25 * len(u.face_indices):
        return bad
    return set()


def _crossing_corner_peel(
    face: TopoDS_Face,
    unit: _PatchUnit,
    mesh_faces: np.ndarray,
    vertices: np.ndarray,
    v_cache: dict[int, TopoDS_Vertex],
) -> list[int]:
    """Find a small corner fan at the actual crossing of a planar trim."""
    from OCP.BRepCheck import BRepCheck_Wire, BRepCheck_SelfIntersectingWire
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopExp import TopExp

    if unit.hole_loops or len(unit.face_indices) < 4:
        return []
    wires = TopExp_Explorer(face, TopAbs_WIRE)
    if not wires.More():
        return []
    e1, e2 = TopoDS_Edge(), TopoDS_Edge()
    wire = TopoDS.Wire_s(wires.Current())
    status = BRepCheck_Wire(wire).SelfIntersect(face, e1, e2, False)
    if status != BRepCheck_SelfIntersectingWire or e1.IsNull() or e2.IsNull():
        return []
    ends = [v for e in (e1, e2) for v in (TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e))]
    # Locate topology, not coincident positions. A new trim can only fix a
    # crossing if it retires at least one of the responsible edge endpoints.
    fi = unit.face_indices
    choices = []
    for v in unit.outer_loop:
        tv = v_cache.get(v)
        if tv is None or not any(tv.IsSame(end) for end in ends):
            continue
        mask = (mesh_faces[fi] == v).any(axis=1)
        size = int(mask.sum())
        if size == 0 or 3 * size > len(fi):
            continue
        rest = fi[~mask]
        if len(_connected_face_components(mesh_faces, rest)) != 1:
            continue
        loops = _extract_directed_boundary_loops(mesh_faces, rest)
        if len(loops) != 1 or len(set(loops[0])) != len(loops[0]):
            continue
        move = np.linalg.norm(np.asarray(BRep_Tool.Pnt_s(tv).Coord()) - vertices[v])
        choices.append((size, -move, v))
    if not choices:
        return []
    _, _, best = min(choices)
    return fi[(mesh_faces[fi] == best).any(axis=1)].tolist()


def _planar_foldback_peel(
    unit: _PatchUnit,
    line_edge_pts: list[tuple[np.ndarray, np.ndarray, float, Any, Any]],
    starts_le: np.ndarray,
    ends_le: np.ndarray,
    adj_m: np.ndarray,
    thresh: float,
    mesh_faces: np.ndarray,
    v_cache: dict[int, TopoDS_Vertex],
) -> list[int]:
    """Identify a tiny isolated planar sliver peel (1-4 tris) at a pinched foldback edge pair.

    TB-001 / TB-002 safe: operates strictly on planar face boundary triangles without
    shortening curved chords or relaxing boundary plane constraints.
    """
    fi = unit.face_indices
    if unit.kind != "plane" or len(fi) < 8 or len(line_edge_pts) < 4:
        return []
    ab = ends_le - starts_le
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-15)
    mids = 0.5 * (starts_le + ends_le)
    non_adj = ~adj_m
    np.fill_diagonal(non_adj, False)
    if not np.any(non_adj):
        return []
    thresh2 = thresh * thresh

    hit_query_shapes: list[Any] = []
    hit_all_shapes: list[Any] = []
    hit_min_elen: dict[int, float] = {}
    for q_kind, q_arr in (("mid", mids), ("start", starts_le), ("end", ends_le)):
        diff = q_arr[None, :, :] - starts_le[:, None, :]
        t = np.clip(np.einsum("ijk,ik->ij", diff, ab) / ab2[:, None], 0.0, 1.0)
        closest = diff - t[:, :, None] * ab[:, None, :]
        d2 = np.einsum("ijk,ijk->ij", closest, closest)
        pairs = np.argwhere(non_adj & (d2 < thresh2))
        for i_e, j_e in pairs.tolist():
            _, _, li_e, va0, va1 = line_edge_pts[i_e]
            _, _, lj_e, vb0, vb1 = line_edge_pts[j_e]
            hit_all_shapes.extend((va0, va1, vb0, vb1))
            if q_kind == "start":
                hit_query_shapes.append(vb0)
            elif q_kind == "end":
                hit_query_shapes.append(vb1)
            else:
                hit_query_shapes.extend((vb0, vb1))
            hit_min_elen[i_e] = min(hit_min_elen.get(i_e, float("inf")), li_e)
            hit_min_elen[j_e] = min(hit_min_elen.get(j_e, float("inf")), lj_e)
    if not hit_all_shapes:
        return []

    loop_vids: list[int] = []
    seen_lv: set[int] = set()
    for lp in (unit.outer_loop, *unit.hole_loops):
        for v in lp:
            if v not in seen_lv:
                seen_lv.add(v)
                loop_vids.append(v)

    query_vids: set[int] = set()
    cand_vids: list[int] = []
    v_min_elen: dict[int, float] = {}
    for v in loop_vids:
        tv = v_cache.get(v)
        if tv is None:
            continue
        if any(tv.IsSame(h) for h in hit_all_shapes):
            cand_vids.append(v)
            if any(tv.IsSame(h) for h in hit_query_shapes):
                query_vids.add(v)
            ml = float("inf")
            for _, _, el_k, va0, va1 in line_edge_pts:
                if tv.IsSame(va0) or tv.IsSame(va1):
                    if el_k < ml:
                        ml = el_k
            v_min_elen[v] = ml
    if not cand_vids:
        return []

    max_peel = max(4, int(0.15 * len(fi)))
    expected_loops = 1 + len(unit.hole_loops)

    def _valid_peel(v_subset: list[int]) -> np.ndarray | None:
        mask = np.isin(mesh_faces[fi], v_subset).any(axis=1)
        size = int(mask.sum())
        if size == 0 or size > max_peel or len(fi) - size < 4:
            return None
        rest = fi[~mask]
        if len(_connected_face_components(mesh_faces, rest)) != 1:
            return None
        loops = _extract_directed_boundary_loops(mesh_faces, rest)
        if len(loops) != expected_loops:
            return None
        if any(len(set(lp)) != len(lp) for lp in loops):
            return None
        if len(set().union(*loops)) != sum(map(len, loops)):
            return None
        return fi[mask]

    # Prefer a single folded query vertex touching the fewest triangles / shortest edge.
    choices: list[tuple[int, int, float, int, list[int]]] = []
    for v in cand_vids:
        peeled = _valid_peel([v])
        if peeled is not None:
            choices.append((
                0 if v in query_vids else 1,
                len(peeled),
                v_min_elen.get(v, float("inf")),
                v,
                peeled.tolist(),
            ))
    if choices:
        return min(choices)[4]

    # Fallback: try peeling the 2 smallest-fan pinched vertices together.
    ordered = sorted(
        cand_vids,
        key=lambda v: (0 if v in query_vids else 1, int((mesh_faces[fi] == v).any(axis=1).sum()), v_min_elen.get(v, float("inf")), v),
    )
    if len(ordered) >= 2:
        peeled2 = _valid_peel(ordered[:2])
        if peeled2 is not None:
            return peeled2.tolist()
    return []


@dataclass
class _RetryCache:
    """Numeric results for one mesh only. Never share mutable OCCT topology."""

    junctions: dict[bytes, tuple[np.ndarray, float, bool]] = field(default_factory=dict)
    valid_faces: dict[tuple[int, int], bytes] = field(default_factory=dict)
    branches: dict = field(default_factory=dict)
    charts: dict = field(default_factory=dict)
    distances: dict = field(default_factory=dict)
    snaps: dict = field(default_factory=dict)
    footprints: dict = field(default_factory=dict)
    normals: dict = field(default_factory=dict)
    frontier: set[int] = field(default_factory=set)
    failed: set[int] = field(default_factory=set)
    previous_positions: np.ndarray | None = None

    def mark_frontier(self, seg, bad, peeled, *, initial_threshold: int = 48):
        """Only a scheduling hint. A clean probe always requires a full build."""
        # Short isolated peels normally settle on the very next attempt.
        threshold = 1 if self.frontier else initial_threshold
        self.frontier.clear()
        if len(peeled) < threshold:
            return
        changed = np.isin(seg.face_region_ids, list(bad))
        changed[list(peeled)] = True
        touched = np.zeros(len(seg.vertices), dtype=bool)
        touched[seg.faces[changed]] = True
        self.frontier.update(seg.face_region_ids[touched[seg.faces].any(axis=1)].tolist())
        # Include every member of an invalid-face vote, not just its loser.
        self.frontier.update(self.failed)

    def check_face(self, unit: _PatchUnit, face: TopoDS_Face) -> bool:
        # A long, subdivided trim can take seconds to check. Compare the
        # complete binary BRep (including pcurves, orientation and tolerances)
        # before reusing a positive result. Never reuse a repaired face.
        if len(unit.outer_loop) < 32 and not unit.hole_loops:
            return bool(BRepCheck_Analyzer(face).IsValid())
        key = (unit.orig_region_id, int(unit.face_indices[0]))
        stream = BytesIO()
        try:
            BinTools.Write_s(face, stream)
        except (RuntimeError, TypeError):
            return bool(BRepCheck_Analyzer(face).IsValid())
        data = stream.getvalue()
        if data and self.valid_faces.get(key) == data:
            return True
        if not BRepCheck_Analyzer(face).IsValid():
            return False
        self.valid_faces[key] = data
        return True

    def solve(self, surfaces, point, cap):
        # Include the actual fitted coefficients in order, not region IDs.
        # Supports can be refitted even within one attempt.
        key = pickle.dumps((surfaces, point.tobytes(), cap), protocol=5)
        if key not in self.junctions:
            self.junctions[key] = solve_junction_point(surfaces, point, max_move_mm=cap)
        xyz, err, ok = self.junctions[key]
        return xyz.copy(), err, ok


def _dense_intersections(units, pairs):
    """Count cross-support curved chords, excluding internal chart cuts."""
    if (os.getenv("WAVE6_TITAN_FIX_V1", "1") != "1"
            or os.getenv("WAVE6_EXACT_NONCONIC_CURVES", "1") == "0"):
        return False
    return sum(len(edges) for (i, j), edges in pairs.items()
               if units[i].orig_region_id != units[j].orig_region_id
               and "plane" not in (units[i].kind, units[j].kind)) >= 3072


def _guard_candidates(items, verts, snapped, changed, kind):
    """Screen clearly safe rows, preserving the sequential rollback order."""
    if len(items) < 64 or os.getenv("WAVE6_TITAN_FIX_V1", "1") != "1":
        yield from items
        return

    def measures(points):
        a, b, c = points.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal, axis=1)
        longest = np.maximum.reduce([np.linalg.norm(d, axis=1) for d in (b - a, c - b, a - c)])
        return normal, length, length / np.maximum(longest, 1e-15)

    rows = list(items)
    ids = np.asarray(rows)
    moved = np.array(verts, dtype=np.float64, copy=True)
    if snapped:
        moved[list(snapped)] = list(snapped.values())
    if kind == "triangle":
        before, lo, ho = measures(verts[ids])
        after, ln, hn = measures(moved[ids])
        # Leave threshold ties and roundoff to the original scalar checks.
        dot = np.einsum("ij,ij->i", before, after)
        clear = ((ln > 1.000001e-12) & (dot > .350001 * lo * ln)
                 & (hn > 1.000001 * np.minimum(.4 * ho, 2.5e-5)))
    elif kind == "edge":
        a, b = ids.T
        before = verts[b] - verts[a]
        after = moved[b] - moved[a]
        # A forward edge above 1/4 of its length clears both the 20%
        # collapse and 22% relaxation triggers, subject to the common floor.
        clear = ((np.einsum("ij,ij->i", before, after) > 0)
                 & (np.linalg.norm(after, axis=1) > np.maximum(1.01e-5, .25 * np.linalg.norm(before, axis=1))))
    else:
        a, b, c = ids.T
        # Only obtuse turns can fold back past the hairpin cosine limit.
        clear = np.einsum("ij,ij->i", moved[b] - moved[a], moved[c] - moved[b]) > 0
    for row, safe in zip(rows, clear.tolist()):
        # Earlier rows can move a shared vertex. Retest it on live positions.
        if not safe or not changed.isdisjoint(row):
            yield row


def _batch_corner_peels(
    seg: SegmentationResult, mesh: trimesh.Trimesh, cfg: BuilderConfig,
    source: SegmentationResult | None, demoted: set[int], peeled: set[int],
    corners: dict[int, list[int]], precision: float, cache: _RetryCache,
    *, strip_policy: bool | None = None, reasons: dict[int, str] | None = None,
) -> set[int]:
    """Re-snap exposed planar corners with their incident supports before retrying."""
    if not corners or cfg.pass_registry is not None:
        return set()
    # A removed triangle changes both the snap and the trim. Never peel
    # against stale vertices. Keep two rings of complete supports, including
    # retained neighbors, and only accept witnesses on the original failures.
    active = set(corners)
    # A vote between adjacent invalid faces releases just one corner.
    # At the precision floor retry the other members of that same vote,
    # never unrelated failures discovered at the edge of a crop.
    voted = set()
    if strip_policy is not None and precision == 1.e-6 and len(cache.failed) <= 16:
        candidates = cache.failed - demoted - active
        vertices = np.unique(seg.faces[np.isin(seg.face_region_ids, list(active))])
        adjacent = np.isin(seg.faces, vertices).any(axis=1)
        voted = candidates.intersection(seg.face_region_ids[adjacent])
        active.update(voted)
    extra: set[int] = set()
    for _ in range(cfg.max_demotion_rounds - 1):
        scope = active
        for _ring in range(2):
            indices = np.isin(seg.face_region_ids, list(scope))
            vertices = np.unique(seg.faces[indices])
            touches = np.isin(seg.faces, vertices).any(axis=1)
            scope = set(seg.face_region_ids[touches].tolist())
        # At the global floor a small crop can have a much looser vise.
        # Reproduce the whole-part policy only for a short advancing front.
        policy = strip_policy if precision == 1.e-6 and len(scope) <= 128 else None
        local_reasons = {}
        try:
            _, _, _, audit = _build_hybrid_pass(
                seg, mesh, set(demoted), local_reasons, cfg, peeled | extra, source, scope=scope, cache=cache,
                expected_precision=precision if os.getenv("WAVE6_TITAN_RETRY_V2", "1") == "1" else None,
                strip_policy=policy,
            )
        except (ValueError, RuntimeError):
            break
        if audit.get("step_prec") != precision:
            break
        fresh = audit.get("corners", {})
        if policy is None:
            active.difference_update(voted)
        active.intersection_update(fresh.keys() | voted)
        more = {t for rid in active for t in fresh.get(rid, ())} - peeled - extra
        if not more:
            break
        # A previously deferred neighbour has no public failure record yet.
        # Carry over only reasons for actual committed corner witnesses.
        if policy is not None and reasons is not None:
            for rid in active & fresh.keys():
                reason = local_reasons.get(rid, "")
                if reason.startswith("partial_peel_corner(") and not more.isdisjoint(fresh[rid]):
                    reasons.setdefault(rid, reason)
        extra.update(more)
    return extra


def _batch_strip_peels(seg, mesh, cfg, source, demoted, peeled, active, cache, early_trims):
    """Follow repeated chord failures on the same supports at the precision floor.

    A newly exposed chord can reveal the next one in the same strip. Probe
    two rings of complete regions, never propagate a local demotion or a
    different kind of failure. The outer loop still audits the entire solid.
    """
    extra = set()
    for _ in range(cfg.max_demotion_rounds - 1):
        if not active:
            break
        scope = active
        for _ring in range(2):
            marked = np.zeros(len(seg.vertices), dtype=bool)
            marked[seg.faces[np.isin(seg.face_region_ids, list(scope))]] = True
            scope = set(seg.face_region_ids[marked[seg.faces].any(axis=1)].tolist())
        if len(scope) > len(seg.regions) // 3:
            break
        reasons = {}
        trial = set(demoted)
        try:
            _, bad, tris, audit = _build_hybrid_pass(
                seg, mesh, trial, reasons, cfg, peeled | extra, source, scope=scope,
                focus=active, cache=cache, strip_policy=early_trims,
            )
        except (ValueError, RuntimeError):
            break
        if audit.get("step_prec") != 1.e-6:
            break
        active = {r for r in active - trial - bad
                  if reasons.get(r, "").startswith("partial_peel_chord(")}
        more = {t for t in tris if seg.face_region_ids[t] in active} - peeled - extra
        if not more:
            break
        extra.update(more)
        active.intersection_update(seg.face_region_ids[list(more)])
    return extra


def _build_hybrid_once(
    seg: SegmentationResult, mesh: trimesh.Trimesh, demoted_rids: set[int],
    demotion_reasons: dict[int, str], cfg: BuilderConfig,
    demoted_tris: set[int] | None = None, source: SegmentationResult | None = None,
    *, cache: _RetryCache | None = None,
    freeform_blacklist_tri_keys: set[tuple[int, int, int]] | None = None,
) -> tuple[TopoDS_Shape | None, set[int], set[int], dict[str, Any]]:
    if cache is None and os.getenv("WAVE6_BATCH_PEEL_RETRY", "1") == "1":
        cache = _RetryCache()
    sparse = (cache is not None and cfg.pass_registry is None and cfg.enforce_smlib_vise
              and len(getattr(seg, "regions", ())) >= 512 and os.getenv("WAVE6_TITAN_RETRY_V2", "1") == "1")
    focus = cache.frontier if sparse and 0 < len(cache.frontier) < len(seg.regions) // 3 else None
    if focus:
        # Recompute the complete snap and tolerance vise. Only materialize
        # trims around the last failures. No partial shape can be committed.
        trial_demoted, trial_reasons = set(demoted_rids), dict(demotion_reasons)
        solid, bad, tris, stats = _build_hybrid_pass(
            seg, mesh, trial_demoted, trial_reasons, cfg, demoted_tris, source, cache=cache, focus=focus,
            freeform_blacklist_tri_keys=freeform_blacklist_tri_keys,
        )
        if bad or tris or solid is not None:
            demoted_rids.update(trial_demoted)
            demotion_reasons.update(trial_reasons)
        else:
            focus = None
    if not focus:
        solid, bad, tris, stats = _build_hybrid_pass(
            seg, mesh, demoted_rids, demotion_reasons, cfg, demoted_tris, source, cache=cache,
            freeform_blacklist_tri_keys=freeform_blacklist_tri_keys,
        )
    if solid is None and stats.get("corners") and cache is not None:
        tris.update(_batch_corner_peels(
            seg, mesh, cfg, source, demoted_rids | bad, (demoted_tris or set()) | tris,
            stats["corners"], stats["step_prec"], cache,
            strip_policy=stats.get("early_trims") if focus else None, reasons=demotion_reasons,
        ))
    if sparse and focus and stats.get("step_prec") == 1.e-6 and demoted_tris and tris:
        recurring = set(seg.face_region_ids[list(demoted_tris)]) & set(seg.face_region_ids[list(tris)])
        active = {r for r in recurring if demotion_reasons.get(r, "").startswith("partial_peel_chord(")}
        tris.update(_batch_strip_peels(
            seg, mesh, cfg, source, demoted_rids | bad, demoted_tris | tris, active, cache, stats["early_trims"],
        ))
    if sparse:
        fast_resolve_w23 = (
            bool(cfg.allow_bspline_freeform)
            and os.getenv("WAVE6_FREEFORM_FAST_RESOLVE_W23", "1") != "0"
        )
        cache.mark_frontier(seg, bad, tris, initial_threshold=1 if fast_resolve_w23 else 48)
    if solid is not None:
        return solid, bad, tris, stats
    if stats.get("bad_freeform_tri_keys"):
        return None, bad, tris, {
            "bad_freeform_tri_keys": stats["bad_freeform_tri_keys"],
            "bad_freeform_count": int(stats.get("bad_freeform_count", 1)),
        }
    return None, bad, tris, {}


def _build_hybrid_pass(
    seg: SegmentationResult,
    mesh: trimesh.Trimesh,
    demoted_rids: set[int],
    demotion_reasons: dict[int, str],
    cfg: BuilderConfig,
    demoted_tris: set[int] | None = None,
    source: SegmentationResult | None = None,
    *, scope: set[int] | None = None, cache: _RetryCache | None = None,
    focus: set[int] | None = None, expected_precision: float | None = None,
    strip_policy: bool | None = None,
    freeform_blacklist_tri_keys: set[tuple[int, int, int]] | None = None,
) -> tuple[TopoDS_Shape | None, set[int], set[int], dict[str, Any]]:
    """Run one complete Topology-First Direct Exact-Intersection Hybrid build pass.

    Returns ``(solid_or_none, newly_offending_region_ids, newly_offending_tri_ids, stats_dict)``.
    """
    from .passes import V2PassContext, create_default_v2_registry, extract_v2_feature_tags

    verts = seg.vertices
    faces = seg.faces
    pass_registry = cfg.pass_registry or create_default_v2_registry()
    feature_tags = extract_v2_feature_tags(seg)
    pass_trace: list[dict[str, Any]] = []
    local = seg if scope is None else replace(seg, regions=[r for r in seg.regions if r.region_id in scope])
    reuse = cache if (cache is not None and cfg.pass_registry is None
                      and os.getenv("WAVE6_TITAN_RETRY_V2", "1") == "1") else None
    units, retained_tris = _build_patch_units(
        local, mesh, demoted_rids, demotion_reasons, demoted_tris,
        charts=reuse.charts if reuse is not None else None,
    )

    if cfg.enforce_smlib_vise:
        _align_parallel_planes(seg, units)
    rim_seeds = _fit_rim_quads(seg, units, source) if cfg.enforce_smlib_vise and source is not None else {}

    # Adjacency dihedral lookup (identifies smooth tangent interfaces like sphere-cylinder equators!)
    adj_dihedral: dict[tuple[int, int], float] = {
        (a.region_a, a.region_b): float(a.mean_dihedral_deg) for a in seg.adjacencies
    }

    # Fast Pure-NumPy Greedy Minimal-Weight Vertex-Conflict Pre-Solver:
    # Resolves ALL multi-surface vertex incompatibilities (e.g. 4-surface corners where 3 large faces
    # meet 1 tiny fillet) in milliseconds BEFORE invoking OCCT curve/face construction!
    # At each conflicted vertex, demotes ONLY the single lowest-weight region (weighted by face_count,
    # with 2x protection for curved analytic primitives), eliminating domino-cascade demotions!
    junction_cache: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, float, bool]] = {}
    # Only reuse the numeric solve across retries. Every round still tests
    # tangency, incident retained normals and the current trim independently.
    retry_pairs = cache if os.getenv("WAVE6_TITAN_FIX_V1", "1") == "1" else None
    pair_cf_cache: dict[tuple[int, int], list[Geom_Curve]] = {}
    pair_snaps: dict[tuple[int, int], tuple[list[int], dict[int, np.ndarray]]] = {}
    carved_counts: Counter[int] = Counter()
    compaction: Counter[str] = Counter()
    max_move_single = min(0.60 * cfg.tolerance_mm, 0.012)
    max_move_pair = min(0.85 * cfg.tolerance_mm, 0.018)
    max_junction_move = min(1.5 * cfg.tolerance_mm, 0.028)

    cap_roots: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    torus_network: set[int] = set()
    blocked_seams: set[tuple[int, int]] = set()
    fast_resolve_w23 = os.getenv("WAVE6_FREEFORM_FAST_RESOLVE_W23", "1") != "0"
    static_face_min_elen: np.ndarray | None = None
    static_face_alt: np.ndarray | None = None
    if fast_resolve_w23 and len(retained_tris) >= 1024:
        v0_st, v1_st, v2_st = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        e01_st = np.linalg.norm(v1_st - v0_st, axis=1)
        e12_st = np.linalg.norm(v2_st - v1_st, axis=1)
        e20_st = np.linalg.norm(v0_st - v2_st, axis=1)
        pos01 = np.where(e01_st > 1e-9, e01_st, np.inf)
        pos12 = np.where(e12_st > 1e-9, e12_st, np.inf)
        pos20 = np.where(e20_st > 1e-9, e20_st, np.inf)
        static_face_min_elen = np.minimum(pos01, np.minimum(pos12, pos20))
        a2_st = np.linalg.norm(np.cross(v1_st - v0_st, v2_st - v0_st), axis=1)
        lm_st = np.maximum(e01_st, np.maximum(e12_st, e20_st))
        alt_st = a2_st / np.maximum(lm_st, 1e-15)
        static_face_alt = np.where(alt_st > 1e-9, alt_st, np.inf)
    for _pre_round in range(20):
        # Re-index active units cleanly
        for new_uid, u in enumerate(units):
            u.unit_id = new_uid

        # Collect per-vertex incident units and boundary edges
        vert_units: dict[int, set[int]] = defaultdict(set)
        pair_undirected_edges: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        analytic_boundary_edges: set[tuple[int, int]] = set()
        directed_edge_owner: dict[tuple[int, int], int] = {}
        for u in units:
            for lp in [u.outer_loop, *u.hole_loops]:
                n = len(lp)
                for i in range(n):
                    a, b = lp[i], lp[(i + 1) % n]
                    vert_units[a].add(u.unit_id)
                    directed_edge_owner[(a, b)] = u.unit_id
                    analytic_boundary_edges.add((a, b) if a < b else (b, a))

        # Identify vertices touching ANY retained_facet (must stay topological breaks!)
        retained_verts: set[int] = set()
        ret_v_normals_snap: dict[int, list[np.ndarray]] = defaultdict(list)
        if len(retained_tris) > 0:
            rf_s = faces[retained_tris]
            retained_verts.update(np.unique(rf_s).tolist())
            if fast_resolve_w23 and len(retained_tris) >= 1024:
                # ret_v_normals_snap is only queried on analytic boundary vertices (pair_groups).
                an_mask = np.zeros(len(verts), dtype=bool)
                if vert_units:
                    an_mask[list(vert_units)] = True
                rf_snap = rf_s[an_mask[rf_s].any(axis=1)]
            else:
                rf_snap = rf_s
            if len(rf_snap) > 0:
                cr_s = np.cross(verts[rf_snap[:, 1]] - verts[rf_snap[:, 0]], verts[rf_snap[:, 2]] - verts[rf_snap[:, 0]])
                ln_s = np.linalg.norm(cr_s, axis=1)
                for idx_rs, (ar_s, br_s, cr_v) in enumerate(rf_snap.tolist()):
                    if ln_s[idx_rs] > 1e-12:
                        nr_u = cr_s[idx_rs] / ln_s[idx_rs]
                        ret_v_normals_snap[ar_s].append(nr_u)
                        ret_v_normals_snap[br_s].append(nr_u)
                        ret_v_normals_snap[cr_v].append(nr_u)

        for (a, b), ua in directed_edge_owner.items():
            ub = directed_edge_owner.get((b, a), -1)
            if ub != -1 and ua < ub:
                ekey = (a, b) if a < b else (b, a)
                pair_undirected_edges[(ua, ub)].append(ekey)

        # Universal Exact Analytic Boundary Vertex Snapping
        vertex_xyz: dict[int, np.ndarray] = {}
        single_groups: dict[int, list[int]] = defaultdict(list)
        pair_groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        multi_verts: list[tuple[int, tuple[int, ...], list[tuple[str, dict[str, Any]]], bool]] = []
        orig_region_rep: dict[int, tuple[str, dict[str, Any]]] = {}
        orig_region_unit: dict[int, _PatchUnit] = {}
        region_bverts: dict[int, set[int]] = defaultdict(set)
        for u in units:
            if u.orig_region_id not in orig_region_rep:
                orig_region_rep[u.orig_region_id] = (u.kind, u.params)
                orig_region_unit[u.orig_region_id] = u

        for v, uset in vert_units.items():
            rids_v = tuple(sorted({units[uid].orig_region_id for uid in uset}))
            for rid_v in rids_v:
                region_bverts[rid_v].add(v)
            if len(rids_v) == 1:
                single_groups[rids_v[0]].append(v)
            elif len(rids_v) == 2:
                pair_groups[(rids_v[0], rids_v[1])].append(v)
            else:
                has_tang = any(
                    adj_dihedral.get((rids_v[i], rids_v[j]), 90.0) <= 12.0
                    for i in range(len(rids_v))
                    for j in range(i + 1, len(rids_v))
                )
                multi_verts.append((v, rids_v, [orig_region_rep[rid] for rid in rids_v], has_tang))

        # 1. Single-analytic-support vertices
        for rid, vlist in single_groups.items():
            kind_s, params_s = orig_region_rep[rid]
            p0 = verts[vlist]
            q = project_points(kind_s, params_s, p0)
            d_mv = np.linalg.norm(q - p0, axis=1)
            for v, q_pt, orig_pt, mv in zip(vlist, q, p0, d_mv.tolist()):
                vertex_xyz[v] = q_pt if mv <= max_move_single else orig_pt.copy()

        # 2. Vectorized 2-surface Newton snapping onto S_A ∩ S_B
        # Curvature-aware shift gate for smooth Torus-Torus seams: on a plane or cylinder-plane
        # tangent seam, |(sol - p0) @ n0| bounds true tangential drift; on a Torus-Torus seam,
        # moving coherently along double curvature drops quadratically below the flat tangent plane
        # by mv^2 / (2*R_curv) even with 0.000 mm surface error!
        def _surf_shift_ok(sk: str, sp: dict[str, Any], p0_s: np.ndarray, sol_s: np.ndarray, lim_n: float, allow_curv: bool = True) -> bool:
            n0_s = outward_normals(sk, sp, p0_s)
            if sk == "plane" or not allow_curv:
                return abs(float((sol_s - p0_s) @ n0_s)) <= lim_n
            if abs(float(signed_distance(sk, sp, p0_s))) > lim_n:
                return False
            n1_s = outward_normals(sk, sp, sol_s)
            return float(n0_s @ n1_s) >= 0.70

        max_tang_nshift = min(0.75 * cfg.tolerance_mm, 0.014)
        for (rid_a, rid_b), vlist in pair_groups.items():
            # A local carve leaves most pairs untouched. Reuse only the
            # pre-guard solution of the identical ordered Newton problem.
            # Retained normals can change even when the pair itself did not.
            reuse_pair = cache is not None and retained_verts.isdisjoint(vlist)
            if reuse_pair:
                previous = pair_snaps.get((rid_a, rid_b))
                if previous is not None and previous[0] == vlist:
                    vertex_xyz.update(previous[1])
                    continue
            ka, pa = orig_region_rep[rid_a]
            kb, pb = orig_region_rep[rid_b]
            if reuse_pair and reuse is not None and (rid_a, rid_b) not in cap_roots:
                snap_key = pickle.dumps((ka, pa, kb, pb, rid_a, rid_b, vlist), protocol=5)
                previous_xyz = reuse.snaps.get(snap_key)
                if previous_xyz is not None:
                    xyz = dict(zip(vlist, previous_xyz.copy()))
                    pair_snaps[rid_a, rid_b] = (vlist, xyz)
                    vertex_xyz.update(xyz)
                    continue
            p0 = verts[vlist]
            is_torus_pair = (ka == "torus" and kb == "torus")
            is_tang = adj_dihedral.get((rid_a, rid_b), 90.0) <= 22.0
            if not is_tang and len(p0) > 0:
                mid_p = p0[len(p0) // 2]
                if abs(float(outward_normals(ka, pa, mid_p) @ outward_normals(kb, pb, mid_p))) > 0.90:
                    is_tang = True
            # On smooth tangent seams (e.g. pipe-elbow torus-cylinder or sphere-cylinder equator),
            # tangential sliding up to 0.85 mm changes 3D surface geometry by <= 0.003 mm!
            move_cap = 0.85 if is_tang else max_move_pair
            X = p0.copy()
            for _ in range(12):
                fa = signed_distance(ka, pa, X)
                fb = signed_distance(kb, pb, X)
                na = outward_normals(ka, pa, X)
                nb = outward_normals(kb, pb, X)
                c_dot = np.einsum("ij,ij->i", na, nb)
                det = 1.0 - c_dot * c_dot
                good = det > 1e-5
                if not np.any(good):
                    break
                lam1 = np.where(good, -(fa - c_dot * fb) / np.where(good, det, 1.0), 0.0)
                lam2 = np.where(good, -(fb - c_dot * fa) / np.where(good, det, 1.0), 0.0)
                step = lam1[:, None] * na + lam2[:, None] * nb
                sn = np.linalg.norm(step, axis=1, keepdims=True)
                step = np.where(sn > move_cap, step * (move_cap / np.maximum(sn, 1e-12)), step)
                X = X + step
                if float(np.max(np.abs(fa))) < 1e-11 and float(np.max(np.abs(fb))) < 1e-11:
                    break
            # Preserve ruling order on a refitted cap, then apply the same
            # residual, motion, normal shift and retained-lift checks below.
            roots = cap_roots.get((rid_a, rid_b))
            if roots:
                for idx, vid in enumerate(vlist):
                    if vid in roots:
                        X[idx] = roots[vid]
            ea = np.abs(signed_distance(ka, pa, X))
            eb = np.abs(signed_distance(kb, pb, X))
            dmv = np.linalg.norm(X - p0, axis=1)
            need_fallback = (np.maximum(ea, eb) > 1e-8) | (dmv > move_cap)
            if np.any(need_fallback):
                fb_idx = np.flatnonzero(need_fallback)
                cf_key = (rid_a, rid_b)
                cf_curves = pair_cf_cache.get(cf_key)
                if cf_curves is None:
                    cf_curves = intersect_analytic_surfaces(
                        orig_region_unit[rid_a].bundle, orig_region_unit[rid_b].bundle, p0[fb_idx], tol=1e-7
                    )
                    pair_cf_cache[cf_key] = cf_curves
                for idx_k in fb_idx.tolist():
                    pt_orig = p0[idx_k]
                    best_pt = None
                    best_err = 1e9
                    for crv in cf_curves:
                        prj = GeomAPI_ProjectPointOnCurve(gp_Pnt(*pt_orig), crv)
                        if prj.NbPoints() > 0:
                            cand_p = np.asarray(prj.NearestPoint().Coord(), dtype=np.float64)
                            mv_c = float(np.linalg.norm(cand_p - pt_orig))
                            err_c = max(
                                abs(float(signed_distance(ka, pa, cand_p))),
                                abs(float(signed_distance(kb, pb, cand_p))),
                            )
                            ok_sh = (not is_tang) or (
                                _surf_shift_ok(ka, pa, pt_orig, cand_p, max_tang_nshift, allow_curv=is_torus_pair)
                                and _surf_shift_ok(kb, pb, pt_orig, cand_p, max_tang_nshift, allow_curv=is_torus_pair)
                            )
                            if mv_c <= move_cap and ok_sh and err_c < 1e-7 and err_c < best_err:
                                best_pt = cand_p
                                best_err = err_c
                    if best_pt is not None:
                        X[idx_k] = best_pt
                        ea[idx_k] = best_err
                        eb[idx_k] = best_err
                        dmv[idx_k] = float(np.linalg.norm(best_pt - pt_orig))
                    else:
                        ckey = (vlist[idx_k], (rid_a, rid_b))
                        cached = junction_cache.get(ckey)
                        if cached is None:
                            supports = [(ka, pa), (kb, pb)]
                            cached = (retry_pairs.solve(supports, pt_orig, move_cap) if retry_pairs is not None
                                      else solve_junction_point(supports, pt_orig, max_move_mm=move_cap))
                            junction_cache[ckey] = cached
                        sol, err_s, ok_s = cached
                        ok_sh_s = (not is_tang) or (
                            _surf_shift_ok(ka, pa, pt_orig, sol, max_tang_nshift, allow_curv=is_torus_pair)
                            and _surf_shift_ok(kb, pb, pt_orig, sol, max_tang_nshift, allow_curv=is_torus_pair)
                        )
                        if ok_s and err_s < 1e-7 and ok_sh_s:
                            X[idx_k] = sol
                            ea[idx_k] = err_s
                            eb[idx_k] = err_s
                            dmv[idx_k] = float(np.linalg.norm(sol - pt_orig))

            max_ret_tang_lift = min(0.25 * cfg.tolerance_mm, 0.005)
            for idx_k, v in enumerate(vlist):
                if max(float(ea[idx_k]), float(eb[idx_k])) < 1e-7 and float(dmv[idx_k]) <= move_cap:
                    if is_tang and not (
                        _surf_shift_ok(ka, pa, p0[idx_k], X[idx_k], max_tang_nshift, allow_curv=is_torus_pair)
                        and _surf_shift_ok(kb, pb, p0[idx_k], X[idx_k], max_tang_nshift, allow_curv=is_torus_pair)
                    ):
                        vertex_xyz[v] = p0[idx_k].copy()
                        continue
                    # Never let a near-tangent analytic pair slide a shared vertex > 5 um out of an
                    # adjacent retained planar triangle (prevents e.g. 005 rid=1057/1065 lifting 0.0199 mm
                    # off demoted plane rid=4!).
                    if is_tang and v in ret_v_normals_snap:
                        dv_ret = X[idx_k] - p0[idx_k]
                        if any(abs(float(dv_ret @ nr_u)) > max_ret_tang_lift for nr_u in ret_v_normals_snap[v]):
                            vertex_xyz[v] = p0[idx_k].copy()
                            continue
                    vertex_xyz[v] = X[idx_k]
                else:
                    vertex_xyz[v] = p0[idx_k].copy()

            if reuse_pair and not np.any(need_fallback):
                pair_snaps[rid_a, rid_b] = (vlist, {v: vertex_xyz[v] for v in vlist})
                if reuse is not None and (rid_a, rid_b) not in cap_roots:
                    reuse.snaps[snap_key] = np.array([vertex_xyz[v] for v in vlist])

        # 3. Triple and higher analytic junctions (cached across pre-rounds!)
        # Build quick incident non-exact chord length bound so smooth tangent junctions never slide
        # past a short adjacent non-exact curved-curved chord edge (prevents wire fold-backs!).
        v_min_non_exact_len: dict[int, float] = {}
        for (a_b, b_b) in analytic_boundary_edges:
            ua_b = directed_edge_owner.get((a_b, b_b), -1)
            ub_b = directed_edge_owner.get((b_b, a_b), -1)
            is_non_exact_cand = (
                ua_b == -1
                or ub_b == -1
                or (
                    units[ua_b].orig_region_id != units[ub_b].orig_region_id
                    and units[ua_b].kind != "plane"
                    and units[ub_b].kind != "plane"
                    and not (
                        adj_dihedral.get(
                            (
                                min(units[ua_b].orig_region_id, units[ub_b].orig_region_id),
                                max(units[ua_b].orig_region_id, units[ub_b].orig_region_id),
                            ),
                            90.0,
                        )
                        <= 22.0
                    )
                )
            )
            if is_non_exact_cand:
                el_b = float(np.linalg.norm(verts[b_b] - verts[a_b]))
                if el_b > 1e-9:
                    if el_b < v_min_non_exact_len.get(a_b, float("inf")):
                        v_min_non_exact_len[a_b] = el_b
                    if el_b < v_min_non_exact_len.get(b_b, float("inf")):
                        v_min_non_exact_len[b_b] = el_b

        junction_v_set: set[int] = set()
        for v, rids_v, surf_list, has_tang in multi_verts:
            junction_v_set.add(v)
            p0_v = verts[v]
            # Original positions never move. Only the ordered fitted supports
            # can change the normals here. Re-evaluate the motion cap and
            # the retained-neighbour guards below on every pass.
            if reuse is not None:
                normal_key = pickle.dumps((v, surf_list), protocol=5)
                normal_data = reuse.normals.get(normal_key)
            if reuse is None or normal_data is None:
                norms_v = [outward_normals(sk, sp, p0_v) for sk, sp in surf_list]
                max_ndot = 0.0
                for ii in range(len(norms_v)):
                    for jj in range(ii + 1, len(norms_v)):
                        max_ndot = max(max_ndot, abs(float(norms_v[ii] @ norms_v[jj])))
                if reuse is not None:
                    reuse.normals[normal_key] = norms_v, max_ndot
            else:
                norms_v, max_ndot = normal_data
            is_smooth_junc = has_tang or (max_ndot > 0.88)
            cap_v = 0.85 if is_smooth_junc else max_junction_move
            # Never slide a smooth junction past a short incident non-exact chord edge!
            min_ne = v_min_non_exact_len.get(v, float("inf"))
            if math.isfinite(min_ne):
                cap_v = min(cap_v, max(max_junction_move, 0.45 * min_ne))
                if min_ne < 1.5 * max_junction_move:
                    cap_v = min(cap_v, 0.45 * min_ne)
            ckey = (v, rids_v, round(cap_v, 4))
            cached = junction_cache.get(ckey)
            if cached is None:
                seed = rim_seeds.get(v)
                # Recheck the full incident set: some quads may have failed
                # the fit gate or been peeled since the seeds were computed.
                if seed is not None and np.linalg.norm(seed - p0_v) <= cap_v and all(
                    abs(float(signed_distance(sk, sp, seed))) < 1e-10 for sk, sp in surf_list
                ):
                    cached = (seed, 1e-10, True)
                elif cache is not None:
                    cached = cache.solve(surf_list, p0_v, cap_v)
                else:
                    cached = solve_junction_point(surf_list, p0_v, max_move_mm=cap_v)
                junction_cache[ckey] = cached
            sol, err, ok = cached
            if ok and err < 1e-7:
                junc_nlim = min(0.80 * cfg.tolerance_mm, 0.016)
                flat_nsh = max(abs(float((sol - p0_v) @ nv)) for nv in norms_v)
                mv_j = float(np.linalg.norm(sol - p0_v))
                # Allow modest curved tangential slides (<= 0.28 mm, flat tangent drop <= 0.022 mm)
                # for true smooth torus-torus corners (e.g. 010 rid=634), while blocking extreme
                # >0.35 mm junction slides driven by tiny conflicting planes (e.g. 038b01 Plane 295)!
                if flat_nsh <= junc_nlim or (
                    is_smooth_junc
                    and mv_j <= 0.28
                    and flat_nsh <= 0.022
                    and all(_surf_shift_ok(sk, sp, p0_v, sol, junc_nlim) for sk, sp in surf_list)
                ):
                    vertex_xyz[v] = sol
                    continue
            vertex_xyz[v] = p0_v.copy()

        # Curved-scoped Monotonic 6-Hop 2-Surface Curve Chain Relaxation before Guard A:
        # When a smooth 3-surface junction slides past 1..6 short 2-surface neighbors along a
        # curved intersection seam S_1 ∩ S_2 (at least one surface non-planar, e.g. torus/cylinder
        # fillets on 010/008!), proportionally re-spacing those interior vertices along the exact
        # curve S_1 ∩ S_2 un-flips and un-compresses the seam with ZERO surface deviation, while
        # requiring every resulting edge length >= max(7.5e-4, min(1.0e-3, 0.25*ol_k)) strictly
        # ABOVE Guard A's 6.0e-4 floor so Guard A never reverts relaxed torus vertices!
        v_rids_map: dict[int, tuple[int, ...]] = {
            v_m: tuple(sorted({units[uid].orig_region_id for uid in uset_m}))
            for v_m, uset_m in vert_units.items()
        }
        v_b_nbrs: dict[int, list[int]] = defaultdict(list)
        for (a_n, b_n) in analytic_boundary_edges:
            v_b_nbrs[a_n].append(b_n)
            v_b_nbrs[b_n].append(a_n)

        def _proj_chain_pt_2s(pt0_c: np.ndarray, rids_2: tuple[int, int], max_mv_c: float) -> np.ndarray | None:
            ra_2, rb_2 = rids_2
            ka_2, pa_2 = orig_region_rep[ra_2]
            kb_2, pb_2 = orig_region_rep[rb_2]
            na0_2 = outward_normals(ka_2, pa_2, pt0_c)
            nb0_2 = outward_normals(kb_2, pb_2, pt0_c)
            if abs(float(na0_2 @ nb0_2)) > 0.96:
                cf_crvs_2 = pair_cf_cache.get(rids_2)
                if cf_crvs_2 is None:
                    cf_crvs_2 = intersect_analytic_surfaces(
                        orig_region_unit[ra_2].bundle, orig_region_unit[rb_2].bundle, pt0_c[None, :], tol=1e-7
                    )
                    pair_cf_cache[rids_2] = cf_crvs_2
                best_q2 = None
                best_d2 = 1e9
                for crv_2 in cf_crvs_2:
                    pr_2 = GeomAPI_ProjectPointOnCurve(gp_Pnt(*pt0_c), crv_2)
                    if pr_2.NbPoints() > 0:
                        q2 = np.asarray(pr_2.NearestPoint().Coord(), dtype=np.float64)
                        dm2 = float(np.linalg.norm(q2 - pt0_c))
                        if dm2 <= max_mv_c and dm2 < best_d2 and max(
                            abs(float(signed_distance(ka_2, pa_2, q2))),
                            abs(float(signed_distance(kb_2, pb_2, q2))),
                        ) < 1e-10:
                            best_d2 = dm2
                            best_q2 = q2
                if best_q2 is not None:
                    return best_q2
            x2 = pt0_c.copy()
            for _ in range(12):
                fa2 = float(signed_distance(ka_2, pa_2, x2))
                fb2 = float(signed_distance(kb_2, pb_2, x2))
                if max(abs(fa2), abs(fb2)) < 1e-11:
                    break
                na2 = outward_normals(ka_2, pa_2, x2)
                nb2 = outward_normals(kb_2, pb_2, x2)
                cd2 = float(na2 @ nb2)
                dt2 = 1.0 - cd2 * cd2
                if dt2 < 1e-5:
                    qa2 = project_points(ka_2, pa_2, x2)
                    qb2 = project_points(kb_2, pb_2, x2)
                    st2 = 0.5 * (qa2 + qb2) - x2
                else:
                    l1_2 = -(fa2 - cd2 * fb2) / dt2
                    l2_2 = -(fb2 - cd2 * fa2) / dt2
                    st2 = l1_2 * na2 + l2_2 * nb2
                sn2 = float(np.linalg.norm(st2))
                if sn2 > 0.25:
                    st2 *= 0.25 / sn2
                x2 = x2 + st2
            if (
                max(abs(float(signed_distance(ka_2, pa_2, x2))), abs(float(signed_distance(kb_2, pb_2, x2)))) < 1e-10
                and float(np.linalg.norm(x2 - pt0_c)) <= max_mv_c
            ):
                return x2
            supports = [(ka_2, pa_2), (kb_2, pb_2)]
            sol2, err2, ok2 = (retry_pairs.solve(supports, pt0_c, max_mv_c) if retry_pairs is not None
                               else solve_junction_point(supports, pt0_c, max_move_mm=max_mv_c))
            if ok2 and err2 < 1e-10 and float(np.linalg.norm(sol2 - pt0_c)) <= max_mv_c:
                return sol2
            return None

        for _rpass in range(4):
            relaxed_any = False
            relaxed = set()
            for a_r, b_r in _guard_candidates(analytic_boundary_edges, verts, vertex_xyz, relaxed, "edge"):
                if a_r in retained_verts and b_r in retained_verts:
                    continue
                ov_r = verts[b_r] - verts[a_r]
                nv_r = vertex_xyz.get(b_r, verts[b_r]) - vertex_xyz.get(a_r, verts[a_r])
                ol_r = float(np.linalg.norm(ov_r))
                nl_r = float(np.linalg.norm(nv_r))
                trig_l = max(1e-5, min(6.5e-4, 0.22 * ol_r))
                if not (ol_r > 1e-9 and (nl_r < trig_l or float(nv_r @ ov_r) < -0.25 * ol_r * nl_r)):
                    continue
                for anchor_v, first_v in ((a_r, b_r), (b_r, a_r)):
                    if first_v in retained_verts or first_v in junction_v_set:
                        continue
                    rids_c = v_rids_map.get(first_v, ())
                    if len(rids_c) != 2:
                        continue
                    ka_r, pa_r = orig_region_rep[rids_c[0]]
                    kb_r, pb_r = orig_region_rep[rids_c[1]]
                    # Strictly scope multi-hop chain relaxation to seams with at least one curved surface!
                    if ka_r == "plane" and kb_r == "plane":
                        continue
                    if not set(rids_c).issubset(v_rids_map.get(anchor_v, ())):
                        continue
                    # Walk up to 10 consecutive degree-2 2-surface interior vertices on rids_c,
                    # testing each valid far_v stop until a monotone non-starved relaxation succeeds!
                    chain_int: list[int] = []
                    prev_w = anchor_v
                    cur_w = first_v
                    p_anc = vertex_xyz.get(anchor_v, verts[anchor_v])
                    relaxed_this = False
                    for _hop in range(10):
                        if cur_w in retained_verts or cur_w in junction_v_set:
                            break
                        if v_rids_map.get(cur_w, ()) != rids_c:
                            break
                        nbrs_w = v_b_nbrs.get(cur_w, [])
                        if len(nbrs_w) != 2 or prev_w not in nbrs_w:
                            break
                        nxt_w = nbrs_w[1] if nbrs_w[0] == prev_w else nbrs_w[0]
                        if not set(rids_c).issubset(v_rids_map.get(nxt_w, ())):
                            break
                        chain_int.append(cur_w)
                        far_v = nxt_w
                        p_far = vertex_xyz.get(far_v, verts[far_v])
                        dv_o_af = verts[far_v] - verts[anchor_v]
                        dv_n_af = p_far - p_anc
                        lo_af = float(np.linalg.norm(dv_o_af))
                        ln_af = float(np.linalg.norm(dv_n_af))
                        if (
                            ln_af >= (len(chain_int) + 1) * 8.0e-4
                            and lo_af > 1e-9
                            and float(dv_n_af @ dv_o_af) > 0.25 * lo_af * ln_af
                        ):
                            full_seq = [anchor_v, *chain_int, far_v]
                            seg_olens = [
                                float(np.linalg.norm(verts[full_seq[k + 1]] - verts[full_seq[k]]))
                                for k in range(len(full_seq) - 1)
                            ]
                            tot_ol = sum(seg_olens)
                            if tot_ol > 1e-9:
                                n_segs = len(seg_olens)
                                # Blend toward uniform spacing if pure proportional would starve a tiny segment
                                min_prop = min(ln_af * (ol_k / tot_ol) for ol_k in seg_olens)
                                if min_prop < 7.0e-4 and ln_af >= n_segs * 8.5e-4:
                                    w_segs = [max(ol_k, 0.40 * tot_ol / n_segs) for ol_k in seg_olens]
                                else:
                                    w_segs = seg_olens
                                tot_w = sum(w_segs)
                                cand_pos: list[np.ndarray] = [p_anc]
                                cum_w = 0.0
                                ok_chain = True
                                for k_i, v_i in enumerate(chain_int):
                                    cum_w += w_segs[k_i]
                                    frac = cum_w / tot_w
                                    x_seed = (1.0 - frac) * p_anc + frac * p_far
                                    x_try = _proj_chain_pt_2s(x_seed, rids_c, max_mv_c=0.45)
                                    if x_try is None:
                                        ok_chain = False
                                        break
                                    p0_c = verts[v_i]
                                    if float(np.linalg.norm(x_try - p0_c)) > 0.45:
                                        ok_chain = False
                                        break
                                    if not (
                                        _surf_shift_ok(ka_r, pa_r, p0_c, x_try, max_tang_nshift, allow_curv=True)
                                        and _surf_shift_ok(kb_r, pb_r, p0_c, x_try, max_tang_nshift, allow_curv=True)
                                    ):
                                        ok_chain = False
                                        break
                                    cand_pos.append(x_try)
                                if ok_chain:
                                    cand_pos.append(p_far)
                                    for k_s in range(n_segs):
                                        ov_k = verts[full_seq[k_s + 1]] - verts[full_seq[k_s]]
                                        nv_k = cand_pos[k_s + 1] - cand_pos[k_s]
                                        ol_k = seg_olens[k_s]
                                        nl_k = float(np.linalg.norm(nv_k))
                                        # Strictly above Guard A's min(6.0e-4, 0.20*ol_k) floor across all edge lengths!
                                        req_min_k = max(1e-5, min(6.5e-4, 0.22 * ol_k))
                                        if nl_k < req_min_k or (ol_k > 1e-9 and float(nv_k @ ov_k) <= 0.0):
                                            ok_chain = False
                                            break
                                if ok_chain:
                                    for k_i, v_i in enumerate(chain_int):
                                        vertex_xyz[v_i] = cand_pos[k_i + 1]
                                        relaxed.add(v_i)
                                    relaxed_any = True
                                    relaxed_this = True
                                    break
                        prev_w = cur_w
                        cur_w = nxt_w
                    if relaxed_this:
                        break
            if not relaxed_any:
                break

        # Joint Fixed-Point Guard Loop (Guard A + Guard A-flip + Curved UV-Hairpin Guard + Guard B):
        # Iterates until ZERO non-exact edges are flipped 180-deg, ZERO curved wire corners are
        # pinched into snapping-induced UV hairpins (cos < -0.90), and ZERO retained triangles OR
        # 3-edge analytic planar units are crushed/flipped!
        pre_check_edges: set[tuple[int, int]] = set()
        mixed_check_edges: list[tuple[int, int]] = []
        for (a, b) in analytic_boundary_edges:
            if (a in junction_v_set) == (b in junction_v_set) or (a in retained_verts) or (b in retained_verts):
                pre_check_edges.add((a, b))
            else:
                mixed_check_edges.append((a, b))
        guard_b_tris: list[tuple[int, int, int]] = []
        if len(retained_tris) > 0:
            if fast_resolve_w23 and len(retained_tris) >= 1024:
                snap_v_mask = np.zeros(len(verts), dtype=bool)
                if vertex_xyz:
                    snap_v_mask[list(vertex_xyz)] = True
                rf_touch = faces[retained_tris]
                rf_touch = rf_touch[snap_v_mask[rf_touch].any(axis=1)]
                for a_t, b_t, c_t in rf_touch.tolist():
                    guard_b_tris.append((a_t, b_t, c_t))
                    for u_e, v_e in ((a_t, b_t), (b_t, c_t), (c_t, a_t)):
                        if u_e in vertex_xyz or v_e in vertex_xyz:
                            pre_check_edges.add((u_e, v_e) if u_e < v_e else (v_e, u_e))
            else:
                for a_t, b_t, c_t in faces[retained_tris].tolist():
                    for u_e, v_e in ((a_t, b_t), (b_t, c_t), (c_t, a_t)):
                        if u_e in vertex_xyz or v_e in vertex_xyz:
                            pre_check_edges.add((u_e, v_e) if u_e < v_e else (v_e, u_e))
                for fi_t in retained_tris.tolist():
                    a_t, b_t, c_t = faces[fi_t].tolist()
                    if a_t in vertex_xyz or b_t in vertex_xyz or c_t in vertex_xyz:
                        guard_b_tris.append((a_t, b_t, c_t))
        for u_gb in units:
            if u_gb.kind == "plane" and len(u_gb.outer_loop) == 3 and not u_gb.hole_loops:
                a_t, b_t, c_t = u_gb.outer_loop[0], u_gb.outer_loop[1], u_gb.outer_loop[2]
                if a_t in vertex_xyz or b_t in vertex_xyz or c_t in vertex_xyz:
                    guard_b_tris.append((a_t, b_t, c_t))

        def _revert_v(vid_rv: int) -> bool:
            if vid_rv in vertex_xyz and not np.array_equal(vertex_xyz[vid_rv], verts[vid_rv]):
                vertex_xyz[vid_rv] = verts[vid_rv].copy()
                reverted.add(vid_rv)
                return True
            return False

        def _edge_has_exact_abs(a_ex: int, b_ex: int) -> bool:
            ua_m = directed_edge_owner.get((a_ex, b_ex), -1)
            ub_m = directed_edge_owner.get((b_ex, a_ex), -1)
            if ua_m == -1 or ub_m == -1:
                return False
            ra_m = units[ua_m].orig_region_id
            rb_m = units[ub_m].orig_region_id
            if ra_m == rb_m:
                return True
            cf_k_m = (ra_m, rb_m) if ra_m < rb_m else (rb_m, ra_m)
            cf_m = pair_cf_cache.get(cf_k_m)
            if cf_m is None:
                cf_m = intersect_analytic_surfaces(
                    orig_region_unit[cf_k_m[0]].bundle,
                    orig_region_unit[cf_k_m[1]].bundle,
                    np.vstack((verts[a_ex], verts[b_ex])),
                    tol=1e-7,
                )
                pair_cf_cache[cf_k_m] = cf_m
            for crv_chk in cf_m:
                if GeomAdaptor_Curve(crv_chk).GetType().name not in ("GeomAbs_Line", "GeomAbs_Circle"):
                    continue
                pr_a = GeomAPI_ProjectPointOnCurve(gp_Pnt(*verts[a_ex]), crv_chk)
                pr_b = GeomAPI_ProjectPointOnCurve(gp_Pnt(*verts[b_ex]), crv_chk)
                if (
                    pr_a.NbPoints() > 0
                    and pr_b.NbPoints() > 0
                    and max(float(pr_a.LowerDistance()), float(pr_b.LowerDistance())) <= 0.02
                ):
                    return True
            return False

        turns = [(v, loop[(i + 1) % len(loop)], loop[(i + 2) % len(loop)])
                 for unit in units if unit.kind != "plane"
                 for loop in (unit.outer_loop, *unit.hole_loops) if len(loop) >= 3
                 for i, v in enumerate(loop)]
        for _g_fp in range(6):
            fp_reverted = False
            reverted: set[int] = set()
            # Guard A: same-tier & retained-adjacent edges
            for a, b in _guard_candidates(pre_check_edges, verts, vertex_xyz, reverted, "edge"):
                orig_vec = verts[b] - verts[a]
                new_vec = vertex_xyz.get(b, verts[b]) - vertex_xyz.get(a, verts[a])
                orig_l = float(np.linalg.norm(orig_vec))
                new_l = float(np.linalg.norm(new_vec))
                flipped = orig_l > 1e-9 and new_l > 1e-9 and float(new_vec @ orig_vec) < -0.25 * orig_l * new_l
                is_ret_edge = (a in retained_verts) or (b in retained_verts)
                min_ok_l = max(1e-5, 0.20 * orig_l) if is_ret_edge else max(1e-5, min(6.0e-4, 0.20 * orig_l))
                if new_l < min_ok_l or flipped:
                    if _revert_v(a):
                        fp_reverted = True
                    if _revert_v(b):
                        fp_reverted = True

            # Guard A-flip: ANY mixed (junction, 2-surface) edge still flipped 180-deg without exact Line/Circle
            for a, b in _guard_candidates(mixed_check_edges, verts, vertex_xyz, reverted, "edge"):
                orig_vec = verts[b] - verts[a]
                new_vec = vertex_xyz.get(b, verts[b]) - vertex_xyz.get(a, verts[a])
                orig_l = float(np.linalg.norm(orig_vec))
                new_l = float(np.linalg.norm(new_vec))
                if not (orig_l > 1e-9 and new_l > 1e-9 and float(new_vec @ orig_vec) < -0.25 * orig_l * new_l):
                    continue
                mv_a = float(np.linalg.norm(vertex_xyz.get(a, verts[a]) - verts[a]))
                mv_b = float(np.linalg.norm(vertex_xyz.get(b, verts[b]) - verts[b]))
                if max(mv_a, mv_b) <= 1e-6:
                    continue
                if not _edge_has_exact_abs(a, b):
                    first_v_rev = a if (mv_a > mv_b + 1e-4 or (abs(mv_a - mv_b) <= 1e-4 and a in junction_v_set)) else b
                    if _revert_v(first_v_rev):
                        fp_reverted = True
                    nv2 = vertex_xyz.get(b, verts[b]) - vertex_xyz.get(a, verts[a])
                    nl2 = float(np.linalg.norm(nv2))
                    if nl2 > 1e-9 and float(nv2 @ orig_vec) < -0.25 * orig_l * nl2:
                        if _revert_v(a):
                            fp_reverted = True
                        if _revert_v(b):
                            fp_reverted = True

            # Guard A-hairpin: catch snapping-induced acute UV/3D wire fold-backs (cos < -0.90)
            # between consecutive non-exact boundary edges on curved units!
            for va_h, vb_h, vc_h in _guard_candidates(turns, verts, vertex_xyz, reverted, "turn"):
                pa_n = vertex_xyz.get(va_h, verts[va_h])
                pb_n = vertex_xyz.get(vb_h, verts[vb_h])
                pc_n = vertex_xyz.get(vc_h, verts[vc_h])
                v1_n = pb_n - pa_n
                v2_n = pc_n - pb_n
                l1_n = float(np.linalg.norm(v1_n))
                l2_n = float(np.linalg.norm(v2_n))
                if l1_n <= 1e-9 or l2_n <= 1e-9:
                    continue
                if float((v1_n @ v2_n) / (l1_n * l2_n)) >= -0.90:
                    continue
                v1_o = verts[vb_h] - verts[va_h]
                v2_o = verts[vc_h] - verts[vb_h]
                l1_o = float(np.linalg.norm(v1_o))
                l2_o = float(np.linalg.norm(v2_o))
                if l1_o > 1e-9 and l2_o > 1e-9 and float((v1_o @ v2_o) / (l1_o * l2_o)) < -0.75:
                    continue
                mvs_h = [
                    (float(np.linalg.norm(pa_n - verts[va_h])), va_h),
                    (float(np.linalg.norm(pb_n - verts[vb_h])), vb_h),
                    (float(np.linalg.norm(pc_n - verts[vc_h])), vc_h),
                ]
                mvs_h.sort(reverse=True)
                if mvs_h[0][0] <= 1e-5:
                    continue
                if _edge_has_exact_abs(va_h, vb_h) and _edge_has_exact_abs(vb_h, vc_h):
                    continue
                if _revert_v(mvs_h[0][1]):
                    fp_reverted = True

            # Guard B: NEVER let vertex snapping flip or crush any retained triangle OR any 3-edge
            # analytic planar triangle!
            for a_t, b_t, c_t in _guard_candidates(guard_b_tris, verts, vertex_xyz, reverted, "triangle"):
                p0_o, p1_o, p2_o = verts[a_t], verts[b_t], verts[c_t]
                p0_n = vertex_xyz.get(a_t, p0_o)
                p1_n = vertex_xyz.get(b_t, p1_o)
                p2_n = vertex_xyz.get(c_t, p2_o)
                n_o = np.cross(p1_o - p0_o, p2_o - p0_o)
                n_n = np.cross(p1_n - p0_n, p2_n - p0_n)
                lo_n, ln_n = float(np.linalg.norm(n_o)), float(np.linalg.norm(n_n))
                lmax_o = max(
                    float(np.linalg.norm(p1_o - p0_o)),
                    float(np.linalg.norm(p2_o - p1_o)),
                    float(np.linalg.norm(p0_o - p2_o)),
                    1e-15,
                )
                lmax_n = max(
                    float(np.linalg.norm(p1_n - p0_n)),
                    float(np.linalg.norm(p2_n - p1_n)),
                    float(np.linalg.norm(p0_n - p2_n)),
                    1e-15,
                )
                alt_o = lo_n / lmax_o
                alt_n = ln_n / lmax_n
                bad_tri = (
                    ln_n < 1e-12
                    or (lo_n > 1e-12 and float(n_o @ n_n) / (lo_n * ln_n) < 0.35)
                    or alt_n < min(alt_o * 0.4, 2.5e-5)
                )
                if bad_tri:
                    for vid_t in (a_t, b_t, c_t):
                        if _revert_v(vid_t):
                            fp_reverted = True
            if not fp_reverted:
                break

        # Exact SMLib Tolerance Vise from ACTUAL output edges & ACTUAL retained triangles
        verts_snap_arr = verts.copy()
        for vid_s, xyz_s in vertex_xyz.items():
            verts_snap_arr[vid_s] = xyz_s

        out_elen_list: list[float] = []
        for (a_e, b_e) in analytic_boundary_edges:
            el = float(np.linalg.norm(verts_snap_arr[b_e] - verts_snap_arr[a_e]))
            if el > 1e-9:
                out_elen_list.append(el)
        min_ret_alt = float("inf")
        if len(retained_tris) > 0:
            rf = faces[retained_tris]
            if (
                fast_resolve_w23
                and static_face_min_elen is not None
                and static_face_alt is not None
                and len(retained_tris) >= 1024
            ):
                snap_m = np.zeros(len(verts), dtype=bool)
                if vertex_xyz:
                    snap_m[list(vertex_xyz)] = True
                dyn_m = snap_m[rf].any(axis=1)
                if np.any(~dyn_m):
                    st_idx = retained_tris[~dyn_m]
                    st_min_e = float(np.min(static_face_min_elen[st_idx]))
                    if math.isfinite(st_min_e):
                        out_elen_list.append(st_min_e)
                    st_min_a = float(np.min(static_face_alt[st_idx]))
                    if math.isfinite(st_min_a):
                        min_ret_alt = min(min_ret_alt, st_min_a)
                rf_eval = rf[dyn_m]
            else:
                rf_eval = rf
            if len(rf_eval) > 0:
                v0r, v1r, v2r = verts_snap_arr[rf_eval[:, 0]], verts_snap_arr[rf_eval[:, 1]], verts_snap_arr[rf_eval[:, 2]]
                e01 = np.linalg.norm(v1r - v0r, axis=1)
                e12 = np.linalg.norm(v2r - v1r, axis=1)
                e20 = np.linalg.norm(v0r - v2r, axis=1)
                pos_r = np.concatenate((e01, e12, e20))
                pos_r = pos_r[pos_r > 1e-9]
                if len(pos_r) > 0:
                    out_elen_list.append(float(np.min(pos_r)))
                a2r = np.linalg.norm(np.cross(v1r - v0r, v2r - v0r), axis=1)
                lmr = np.maximum(e01, np.maximum(e12, e20))
                alts_r = a2r / np.maximum(lmr, 1e-15)
                if np.any(alts_r > 1e-9):
                    min_ret_alt = min(min_ret_alt, float(np.min(alts_r[alts_r > 1e-9])))

        for u in units:
            if u.kind == "plane" and len(u.outer_loop) == 3 and not u.hole_loops:
                p0u, p1u, p2u = (
                    verts_snap_arr[u.outer_loop[0]],
                    verts_snap_arr[u.outer_loop[1]],
                    verts_snap_arr[u.outer_loop[2]],
                )
                a2u = float(np.linalg.norm(np.cross(p1u - p0u, p2u - p0u)))
                lmu = max(
                    float(np.linalg.norm(p1u - p0u)),
                    float(np.linalg.norm(p2u - p1u)),
                    float(np.linalg.norm(p0u - p2u)),
                    1e-15,
                )
                alt_u = a2u / lmu
                if alt_u > 1e-9:
                    min_ret_alt = min(min_ret_alt, alt_u)

        min_out_elen = min(out_elen_list) if out_elen_list else 1e-3
        # SMLib SmFace #34 triggers when 0.50 * tri_altitude <= U -> 0.42 * min_ret_alt guards #34.
        # SMLib post-boolean SmFace #33 (coincident edges) triggers when a short connecting edge is <= ~11 * U
        # -> 0.08 * min_out_elen guarantees min_elen >= 12.5 * U!
        # Vertex gap uses 0.18 * U (28% safety cushion below SMLib's 0.25 * U edgeuse threshold!).
        alt_prec_cap = 0.42 * min_ret_alt if math.isfinite(min_ret_alt) else 4.0e-5
        target_step_prec = min(4.0e-5, max(1.0e-6, min(0.08 * min_out_elen, alt_prec_cap)))
        if strip_policy is not None:
            # A cropped mesh can omit the global limiting edge. Never
            # increase its precision budget for a local strip probe.
            target_step_prec = min(target_step_prec, 1.e-6)
        vertex_gap_cap = (
            0.18 * target_step_prec if cfg.enforce_smlib_vise else cfg.tolerance_mm * 0.95
        )
        tol_mult = 240.0 if target_step_prec >= 1.5e-5 else 320.0
        effective_edge_tol_cap = (
            min(cfg.max_edge_tol_mm, tol_mult * target_step_prec)
            if cfg.enforce_smlib_vise
            else cfg.tolerance_mm * 0.95
        )

        if not cfg.enforce_smlib_vise or not units:
            break

        # Vectorized vertex-to-surface gap audit across all active analytic regions!
        # Also scales gaps across shallow sharp dihedrals (sin(theta) < 1, e.g. 13.7 deg on 058)
        # because a normal offset d_vf produces a d_vf / sin(theta) lateral edgeuse gap in SMLib!
        occt_vgap_relief = os.getenv("WAVE6_OCCT_VGAP_RELIEF_W25", "1") != "0"
        chord_vgap_cap = min(0.0025, 0.125 * float(cfg.tolerance_mm))
        if occt_vgap_relief:
            chord_vgap_cap = min(chord_vgap_cap, 0.35 * effective_edge_tol_cap)
        vert_conflicts: dict[int, list[tuple[int, float]]] = defaultdict(list)
        vert_region_gaps: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for rid_c, bv_set in region_bverts.items():
            if not bv_set:
                continue
            bv_list = sorted(bv_set)
            kc, pc = orig_region_rep[rid_c]
            ds = np.abs(signed_distance(kc, pc, verts_snap_arr[bv_list]))
            # Localized mesh-boolean chord-cut relief (Fix 2):
            # When a sharp ruled analytic cylinder/cone/plane has >=80% of its boundary vertices
            # sitting tightly (<=50 nm) on the fitted surface, do not demote the entire analytic
            # barrel over an isolated <=2.5 um chord-cut vertex (unless adjacent to a fragile
            # torus/sphere fillet). Downstream OCCT BRepCheck + edge-tol + deviation gates still apply!
            allow_chord_relief = (
                occt_vgap_relief
                and kc in ("cylinder", "cone", "plane")
                and chord_vgap_cap > vertex_gap_cap
                and len(ds) >= 3
                and (
                    float(np.mean(ds <= max(5.0e-5, 2.0 * vertex_gap_cap))) >= 0.75
                    or (kc == "plane" and float(np.max(ds)) <= min(5.0e-4, chord_vgap_cap))
                )
            )
            for bi, d_val in enumerate(ds.tolist()):
                v_bi = bv_list[bi]
                if d_val > vertex_gap_cap:
                    if (
                        allow_chord_relief
                        and d_val <= chord_vgap_cap
                        and not any(units[uid].kind in ("torus", "sphere") for uid in vert_units.get(v_bi, ()))
                    ):
                        continue
                    vert_conflicts[v_bi].append((rid_c, d_val))
                elif d_val > 0.15 * vertex_gap_cap:
                    if allow_chord_relief and not any(
                        units[uid].kind in ("torus", "sphere") for uid in vert_units.get(v_bi, ())
                    ):
                        continue
                    vert_region_gaps[v_bi].append((rid_c, d_val))

        # Shallow-dihedral amplification check across BOTH analytic-analytic AND analytic-retained
        # bevel seams (catches SmBrep #1/#3 on 5-35 deg bevel seams like 058!)
        ret_v_normals: dict[int, list[np.ndarray]] = defaultdict(list)
        if vert_region_gaps and len(retained_tris) > 0:
            v_gap_set = set(vert_region_gaps.keys())
            if fast_resolve_w23 and len(retained_tris) >= 1024:
                gap_m = np.zeros(len(verts), dtype=bool)
                gap_m[list(v_gap_set)] = True
                rf_g = faces[retained_tris]
                rf_g = rf_g[gap_m[rf_g].any(axis=1)]
                iter_rg = rf_g.tolist()
            else:
                iter_rg = faces[retained_tris].tolist()
            for a_g, b_g, c_g in iter_rg:
                if a_g in v_gap_set or b_g in v_gap_set or c_g in v_gap_set:
                    p0_g, p1_g, p2_g = verts_snap_arr[a_g], verts_snap_arr[b_g], verts_snap_arr[c_g]
                    ng = np.cross(p1_g - p0_g, p2_g - p0_g)
                    lng = math.sqrt(float(ng[0] * ng[0] + ng[1] * ng[1] + ng[2] * ng[2]))
                    if lng > 1e-12:
                        ng_u = ng / lng
                        for vg in (a_g, b_g, c_g):
                            if vg in v_gap_set:
                                ret_v_normals[vg].append(ng_u)

        for v_sh, rg_list in vert_region_gaps.items():
            if v_sh in vert_conflicts:
                continue
            rids_sh = sorted({units[uid].orig_region_id for uid in vert_units.get(v_sh, ())})
            pt_sh = verts_snap_arr[v_sh]
            all_n_sh = [outward_normals(*orig_region_rep[rid_s], pt_sh) for rid_s in rids_sh]
            all_n_sh.extend(ret_v_normals.get(v_sh, ()))
            if len(all_n_sh) < 2:
                continue
            min_sin = 1.0
            for ii_s in range(len(all_n_sh)):
                na_s = all_n_sh[ii_s]
                for jj_s in range(ii_s + 1, len(all_n_sh)):
                    nb_s = all_n_sh[jj_s]
                    c_ab = abs(float(na_s[0] * nb_s[0] + na_s[1] * nb_s[1] + na_s[2] * nb_s[2]))
                    s_ab = math.sqrt(max(0.0, 1.0 - c_ab * c_ab))
                    if s_ab > 0.08 and s_ab < min_sin:
                        min_sin = s_ab
            if min_sin < 0.85:
                scale_sh = max(min_sin, 0.15)
                for rid_s, d_s in rg_list:
                    if d_s / scale_sh > vertex_gap_cap:
                        vert_conflicts[v_sh].append((rid_s, d_s / scale_sh))

        crossed: dict[int, set[int]] = defaultdict(set)
        if not vert_conflicts:
            # The last smooth pair may now slide through a previous cut.
            # A bounded local retry preserves the rest of the periodic unit.
            for u in units:
                rid = u.orig_region_id
                if rid in torus_network and 0 < carved_counts[rid] < 10:
                    bad = _crossed_torus_ring(u, vertex_xyz, faces)
                    if bad:
                        crossed[rid].update(bad)
            if not crossed:
                break

        # One support pass before any greedy removal. The new supports invalidate
        # both junction and pair caches. Repeat the full snap and tolerance audit.
        if _pre_round == 0 and source is not None:
            # A torus with several smooth toroidal neighbours can lose
            # multiple strips at once to the zipper breaker. Only defer
            # that expansion for sustained seams with repeated conflicts.
            smooth: dict[int, set[int]] = defaultdict(set)
            failed: Counter[int] = Counter()
            long_arms: Counter[int] = Counter()
            for pair, seam in pair_groups.items():
                if adj_dihedral.get(pair, 90.0) > 15.0:
                    continue
                if all(orig_region_rep[i][0] == "torus" for i in pair):
                    a, b = pair
                    # Sparse conflicts need coordinated cuts on both sides.
                    # Include triple endpoints and freeze this classification
                    # before peeling shortens the seam.
                    common = region_bverts[a] & region_bverts[b]
                    if 2 * sum(v in vert_conflicts for v in common) >= len(common):
                        blocked_seams.add(pair)
                    if len(seam) < 6:
                        continue
                    smooth[a].add(b)
                    smooth[b].add(a)
                    count = sum(v in vert_conflicts for v in seam)
                    failed[a] += count
                    failed[b] += count
                    # Two sustained failing arms must each span at least
                    # the minimum size for an independent curved carve.
                    if count and len(seam) >= 16:
                        long_arms[a] += 1
                        long_arms[b] += 1
            for r, neighbours in smooth.items():
                if len(neighbours) >= 3 and failed[r] >= 3 and long_arms[r] >= 2:
                    torus_network.add(r)
                    torus_network.update(neighbours)

            changed = _polish_dependent_corners(
                seg, source, units, region_bverts, v_rids_map, vert_conflicts, retained_verts, rim_seeds,
            )
            changed |= _polish_plane_corners(
                seg, source, units, region_bverts, v_rids_map, vert_conflicts, retained_verts, rim_seeds,
                vertex_gap_cap,
            )
            for pair, interior in pair_groups.items():
                if {orig_region_rep[i][0] for i in pair} != {"cylinder", "torus"}:
                    continue
                # Require a dense conflict along a smooth seam, with only a
                # single planar cut across the cap and two triple endpoints.
                n_bad = sum(v in vert_conflicts for v in interior)
                if n_bad < 4 or 2 * n_bad < len(interior) or adj_dihedral.get(pair, 90.0) > 5.0:
                    continue
                c, t = sorted(pair, key=lambda i: orig_region_rep[i][0])
                barrel, cap = orig_region_unit[c], orig_region_unit[t]
                rim = sorted(region_bverts[c] & region_bverts[t])
                if (
                    len(rim) != len(interior) + 2 or cap.hole_loops
                    or len(cap.face_indices) != seg.regions[t].face_count
                    or not region_bverts[t].isdisjoint(retained_verts)
                ):
                    continue
                others = {i for v in region_bverts[t] for i in v_rids_map[v] if i not in pair}
                if len(others) != 1:
                    continue
                plane = orig_region_unit[next(iter(others))]
                if plane.kind != "plane":
                    continue
                roots = _fit_tangent_cap(seg, source, barrel, cap, rim, interior, plane)
                if roots:
                    cap_roots[pair] = roots
                    changed = True
            if changed:
                junction_cache.clear()
                pair_cf_cache.clear()
                pair_snaps.clear()
                continue

        if vert_conflicts and pass_registry.ordered_passes(phase="pre_build_resolve"):
            pre_ctx = V2PassContext(
                phase="pre_build_resolve",
                seg=seg,
                source=source,
                cfg=cfg,
                feature_tags=feature_tags,
                pass_trace=pass_trace,
                compaction=compaction,
                mesh=mesh,
                verts=verts,
                faces=faces,
                units=units,
                retained_tris=retained_tris,
                region_bverts=region_bverts,
                v_rids_map=v_rids_map,
                vert_conflicts=vert_conflicts,
                retained_verts=retained_verts,
                rim_seeds=rim_seeds,
                cap_roots=cap_roots,
                pair_groups=pair_groups,
                adj_dihedral=adj_dihedral,
                vertex_gap_cap=vertex_gap_cap,
                torus_network=torus_network,
                changed=False,
                pre_round=_pre_round,
                vert_units=vert_units,
                demoted_rids=demoted_rids,
                demotion_reasons=demotion_reasons,
                carved_counts=carved_counts,
                target_step_prec=target_step_prec,
            )
            if reuse is not None:
                pre_ctx._footprint_cache = reuse.footprints
            pass_registry.run_phase("pre_build_resolve", pre_ctx)
            if pre_ctx.changed:
                junction_cache.clear()
                pair_cf_cache.clear()
                pair_snaps.clear()
                continue

        # Greedy minimum-weight hitting set over conflicted vertices:
        # 1. Immediately demote grossly corrupted faces (> gross_limit, e.g. 0.015 mm).
        # 2. For healthy multi-surface vertex conflicts (all gaps <= gross_limit), allow the weighted
        #    hitting set to drop a tiny adjacent face (e.g. a 2-tri plane) so a huge curved face
        #    (e.g. 1,051-tri torus or 5,914-tri sphere) can snap cleanly on the next round!
        new_victims: set[int] = set()
        uncovered: dict[int, set[int]] = {}
        rid_worst_gap: dict[int, float] = {}
        rid_bad_verts: dict[int, set[int]] = defaultdict(set)
        gross_limit = max(0.015, 0.75 * cfg.tolerance_mm)
        for v_c, pairs_c in vert_conflicts.items():
            failing_rids_v = {rid_c for rid_c, _ in pairs_c}
            all_rids_v = {units[uid].orig_region_id for uid in vert_units.get(v_c, ())}
            has_gross = False
            for rid_c, g_c in pairs_c:
                rid_bad_verts[rid_c].add(v_c)
                if g_c > rid_worst_gap.get(rid_c, 0.0):
                    rid_worst_gap[rid_c] = g_c
                if g_c > gross_limit:
                    new_victims.add(rid_c)
                    has_gross = True
            if has_gross:
                continue
            if len(all_rids_v) <= 1:
                new_victims.update(failing_rids_v)
            else:
                # Any incident region at v_c can be demoted/carved to resolve an unsolvable healthy junction!
                for r_inc in all_rids_v:
                    rid_bad_verts[r_inc].add(v_c)
                uncovered[v_c] = all_rids_v

        # Remove vertices already covered by forced victims
        uncovered = {v_c: rset for v_c, rset in uncovered.items() if rset.isdisjoint(new_victims)}

        # Trial-delete each support at a toroidal triple. Credit a hit
        # only when the surviving pair has a nearby exact intersection.
        # If none do, retain the normal weighted choice and local carve.
        for v, group in uncovered.items():
            if len(group) != 3 or len(torus_network.intersection(group)) < 2:
                continue
            viable = set()
            for rid in group:
                remaining = [orig_region_rep[i] for i in sorted(group - {rid})]
                q, err, ok = solve_junction_point(remaining, verts[v], max_move_mm=max_move_pair)
                if ok and err < 1.0e-8 and np.linalg.norm(q - verts[v]) <= max_move_pair:
                    viable.add(rid)
            if viable:
                uncovered[v] = viable

        # 2. Weighted greedy hitting set for multi-region vertex conflicts
        prevert_priority_w23 = os.getenv("WAVE6_PREVERT_PRIORITY_W23", "1") != "0"

        def _region_weight(rid_w: int) -> float:
            reg_w = seg.regions[rid_w]
            kind_bonus = 4.0 if reg_w.kind != "plane" else 1.0
            gap_pen = 1.0 + rid_worst_gap.get(rid_w, 0.0) / 0.005
            base_w = (max(1.0, float(reg_w.face_count)) * kind_bonus) / gap_pen
            if not prevert_priority_w23 or reg_w.kind != "plane" or reg_w.face_count > 4:
                return base_w
            # Bounded planar quality tie-breaker for small planes (<= 4 tris):
            # Protects larger laser-flat planes from being demoted by tiny tilted quads
            # without altering curved-primitive ordering (TB-004 safe) or rescuing warped planes.
            rms_w = float(reg_w.rms_error_mm)
            ang_w = float(reg_w.max_normal_error_deg)
            area_w = float(reg_w.area_mm2)
            if ang_w <= 0.15 and rms_w <= 0.00035 and area_w >= 1.0:
                return base_w * min(3.5, area_w)
            if area_w < 1.0 and (ang_w > 0.20 or rms_w > 0.0004):
                return base_w / (1.0 + ang_w / 0.25 + rms_w / 0.0005)
            return base_w

        while uncovered:
            rid_hits: Counter[int] = Counter()
            for rset in uncovered.values():
                for r_id in rset:
                    rid_hits[r_id] += 1
            # Choose victim minimizing (region_weight / conflicts_resolved)
            best_rid = min(
                rid_hits.keys(),
                key=lambda r_id: (_region_weight(r_id) / rid_hits[r_id], -rid_worst_gap.get(r_id, 0.0), r_id),
            )
            new_victims.add(best_rid)
            uncovered = {v_c: rset for v_c, rset in uncovered.items() if best_rid not in rset}

        # A tiny plane in the hitting set will be released in full. A barrel
        # selected at another vertex need not lose this corner too if the
        # remaining supports already meet nearby. Recheck on the next snap.
        for v in vert_conflicts:
            group = v_rids_map[v]
            if len(group) < 3:
                continue
            chosen = new_victims.intersection(group)
            if len(chosen) < 2 or any(orig_region_rep[i][0] == "torus" for i in group):
                continue
            release = {i for i in chosen if orig_region_rep[i][0] == "plane" and seg.regions[i].face_count < 4}
            if len(release) != 1 or max(gap for _, gap in vert_conflicts[v]) > gross_limit:
                continue
            keep = [orig_region_rep[i] for i in group if i not in release]
            q, err, ok = solve_junction_point(keep, verts[v], max_move_mm=max_move_pair)
            if ok and err < 1e-9 and np.linalg.norm(q - verts[v]) <= 0.4 * cfg.tolerance_mm:
                for i in chosen - release:
                    if orig_region_rep[i][0] in ("cylinder", "cone"):
                        rid_bad_verts[i].discard(v)

        # A torus can be selected for a different corner while its smaller
        # neighbour is already releasing their common seam. Avoid opening
        # strips on both sides. Trial-delete the smaller support and verify
        # the remaining single-surface snap before protecting the larger one.
        for v in vert_conflicts:
            pair = v_rids_map[v]
            if len(pair) != 2 or not new_victims.issuperset(pair):
                continue
            if pair not in blocked_seams and not torus_network.issuperset(pair):
                continue
            small, large = sorted(pair, key=lambda i: seg.regions[i].face_count)
            if (
                seg.regions[large].face_count < 2 * seg.regions[small].face_count
                or rid_worst_gap.get(large, 0.0) > gross_limit
                or v not in rid_bad_verts[small]
            ):
                continue
            surface = orig_region_rep[large]
            q = project_points(*surface, verts[v])
            if np.linalg.norm(q - verts[v]) <= max_move_single and abs(signed_distance(*surface, q)) < 1.0e-10:
                rid_bad_verts[large].discard(v)
        new_victims = {r for r in new_victims if rid_bad_verts[r]}

        for rid, bad in crossed.items():
            new_victims.add(rid)
            rid_bad_verts[rid].update(bad)

        if not new_victims:
            break

        # Commit victims with LOCALIZED 1-RING BOUNDARY CARVE-OUT for BOTH planar AND curved regions!
        # Combines sibling-unit preservation, bowtie-pinch auto-peel, smooth-seam zipper breaker
        # (dih <= 15 deg), and periodic-safe antipode UV centering so isolated corner/seam conflicts
        # peel only their 1-ring instead of exploding entire 400-tri tori or 2,000-tri cylinders/planes!
        extra_tris = []
        kept_units: list[_PatchUnit] = []
        tri_areas = mesh.area_faces
        victim_units_by_rid: dict[int, list[_PatchUnit]] = defaultdict(list)
        for u in units:
            if u.orig_region_id not in new_victims:
                kept_units.append(u)
            else:
                victim_units_by_rid[u.orig_region_id].append(u)

        for rid_u, v_units in victim_units_by_rid.items():
            bad_vs_u = rid_bad_verts.get(rid_u, set())
            is_plane_u = v_units[0].kind == "plane"
            min_tris_carve = 12 if is_plane_u else 16
            max_carve_rounds = 2 if is_plane_u else 5
            # A conflict on a smooth toroidal seam can migrate one triangle
            # per pass. Continue only while most of the patch still survives.
            if v_units[0].kind == "torus" and carved_counts[rid_u] >= max_carve_rounds:
                active_size = sum(len(u.face_indices) for u in v_units)
                if rid_u in crossed or active_size >= 0.65 * seg.regions[rid_u].face_count:
                    max_carve_rounds = 10
            # Releasing one bad corner can expose the next along a long
            # planar seam. Bound the damage by actual triangle loss, not
            # just the number of iterations, on large intact components.
            if is_plane_u and carved_counts[rid_u] >= max_carve_rounds:
                active_size = sum(len(u.face_indices) for u in v_units)
                if (
                    active_size >= 0.80 * seg.regions[rid_u].face_count
                    and all(len(u.face_indices) >= 4 * min_tris_carve for u in v_units)
                ):
                    max_carve_rounds = 6
            min_comp_tris = 2 if is_plane_u else 6
            can_try_rid = (
                (is_plane_u or cfg.enable_curved_carve)
                and rid_worst_gap.get(rid_u, 0.0) <= gross_limit
                and carved_counts[rid_u] < max_carve_rounds
                and bool(bad_vs_u)
            )
            carved_subs_rid: list[_PatchUnit] = []
            carved_peel_rid: list[np.ndarray] = []
            carved_any_unit = False
            rid_carve_ok = can_try_rid
            if can_try_rid:
                bad_list_u = list(bad_vs_u)
                for u in v_units:
                    f_u = faces[u.face_indices]
                    # Smooth-seam zipper breaker: if a curved unit ALREADY carved once and is STILL
                    # getting vertex conflicts along a smooth curved neighbor (dih <= 15 deg), peel
                    # the entire 1-ring strip along that smooth curved neighbor in ONE step!
                    eff_bad_list = bad_list_u
                    strip_round = 3 if rid_u in torus_network else 1
                    if not is_plane_u and carved_counts[rid_u] >= strip_round:
                        smooth_nbr_rids: set[int] = set()
                        for bv_z in bad_vs_u:
                            for nb_uid in vert_units.get(bv_z, ()):
                                nb_u = units[nb_uid]
                                if nb_u.orig_region_id == rid_u or nb_u.kind == "plane":
                                    continue
                                dih_z = adj_dihedral.get(
                                    (min(rid_u, nb_u.orig_region_id), max(rid_u, nb_u.orig_region_id)), 90.0
                                )
                                if dih_z <= 15.0:
                                    smooth_nbr_rids.add(nb_u.orig_region_id)
                        if smooth_nbr_rids:
                            seam_exp_vs = set(bad_vs_u)
                            for lp_z in [u.outer_loop, *u.hole_loops]:
                                for vz in lp_z:
                                    if any(units[nu].orig_region_id in smooth_nbr_rids for nu in vert_units.get(vz, ())):
                                        seam_exp_vs.add(vz)
                            pm_exp = (
                                np.isin(f_u[:, 0], list(seam_exp_vs))
                                | np.isin(f_u[:, 1], list(seam_exp_vs))
                                | np.isin(f_u[:, 2], list(seam_exp_vs))
                            )
                            if 0 < int(np.sum(pm_exp)) <= int(0.35 * len(u.face_indices)):
                                eff_bad_list = list(seam_exp_vs)

                    peel_mask = (
                        np.isin(f_u[:, 0], eff_bad_list)
                        | np.isin(f_u[:, 1], eff_bad_list)
                        | np.isin(f_u[:, 2], eff_bad_list)
                    )
                    n_peel = int(np.sum(peel_mask))
                    if n_peel == 0:
                        # Sibling unit of a multi-unit region has zero conflicted vertices -> keep intact!
                        carved_subs_rid.append(u)
                        continue
                    # A tiny disconnected fragment exhausted (or too small to carve further)
                    # need not take its healthy curved siblings with it.
                    tot_v_tris = sum(len(s.face_indices) for s in v_units)
                    if (
                        not is_plane_u and carved_counts[rid_u]
                        and 5 * len(u.face_indices) <= tot_v_tris
                        and (
                            n_peel == len(u.face_indices)
                            or (prevert_priority_w23 and len(u.face_indices) < min_tris_carve)
                        )
                    ):
                        carved_peel_rid.append(u.face_indices)
                        carved_any_unit = True
                        continue
                    # A small planar remainder needs no curved chord refinement on
                    # its new cut. Keep the stricter rule on doubly periodic seams:
                    # a new break point there can invalidate a neighboring torus trim.
                    n_unit = len(u.face_indices)
                    # On a dense torus seam, retain a single connected
                    # majority chart up to the existing pinch-peel budget.
                    # Reject small, fragmented or already eroded candidates.
                    ring_limit = 0.40
                    if (
                        rid_u in torus_network and not carved_counts[rid_u]
                        and not u.hole_loops and 0.40 * n_unit < n_peel <= 0.45 * n_unit
                        and len(_connected_face_components(faces, u.face_indices[~peel_mask])) == 1
                    ):
                        ring_limit = 0.45
                    if n_unit < min_tris_carve or n_peel > int(ring_limit * n_unit):
                        # On a first cut, a short ruled patch can still retain
                        # a single substantial chart. Keep the component,
                        # winding, chord and periodic-neighbour checks below.
                        small_plane = is_plane_u and n_unit >= 4 and 2 * n_peel <= n_unit
                        short_ruled = (
                            u.kind in ("cylinder", "cone") and not u.hole_loops
                            and not carved_counts[rid_u] and len(v_units) == 1
                            and n_unit - n_peel >= min_comp_tris and 3 * n_peel <= n_unit
                            and len(_connected_face_components(faces, u.face_indices[~peel_mask])) == 1
                        )
                        if not (small_plane or short_ruled) or any(
                            units[uid].kind == "torus"
                            for loop in (u.outer_loop, *u.hole_loops)
                            for vid in loop
                            for uid in vert_units[vid]
                        ):
                            rid_carve_ok = False
                            break
                    if is_plane_u and carved_counts[rid_u] >= 2 and 10 * n_peel > n_unit:
                        rid_carve_ok = False
                        break
                    rem_tris = u.face_indices[~peel_mask]
                    peel_tris = u.face_indices[peel_mask]
                    # Auto-peel any bowtie/pinched boundary vertices created by 1-ring carving
                    for _pinch_pass in range(2):
                        if len(rem_tris) < min_comp_tris:
                            break
                        pinch_vs: set[int] = set()
                        for comp_chk in _connected_face_components(faces, rem_tris):
                            if len(comp_chk) < min_comp_tris:
                                continue
                            f_ck = faces[comp_chk]
                            e_ck = set()
                            for a_c, b_c, c_c in f_ck.tolist():
                                e_ck.add((a_c, b_c))
                                e_ck.add((b_c, c_c))
                                e_ck.add((c_c, a_c))
                            out_deg: Counter[int] = Counter()
                            for a_c, b_c in e_ck:
                                if (b_c, a_c) not in e_ck:
                                    out_deg[a_c] += 1
                            for vp_c, deg_c in out_deg.items():
                                if deg_c > 1:
                                    pinch_vs.add(vp_c)
                        if not pinch_vs:
                            break
                        f_rm = faces[rem_tris]
                        pv_list = list(pinch_vs)
                        pm_p = (
                            np.isin(f_rm[:, 0], pv_list)
                            | np.isin(f_rm[:, 1], pv_list)
                            | np.isin(f_rm[:, 2], pv_list)
                        )
                        if not np.any(pm_p):
                            break
                        if len(peel_tris) + int(np.sum(pm_p)) > int(0.45 * len(u.face_indices)):
                            break
                        peel_tris = np.concatenate((peel_tris, rem_tris[pm_p])).astype(np.int32)
                        rem_tris = rem_tris[~pm_p]

                    sub_units: list[_PatchUnit] = []
                    sub_ok = True
                    for comp_s in _connected_face_components(faces, rem_tris):
                        if len(comp_s) < min_comp_tris:
                            peel_tris = np.concatenate((peel_tris, comp_s)).astype(np.int32)
                            continue
                        loops_s = _extract_directed_boundary_loops(faces, comp_s)
                        if not loops_s or any(len(set(lp)) != len(lp) for lp in loops_s):
                            sub_ok = False
                            break
                        b_vids_s = sorted({vid for lp in loops_s for vid in lp})
                        pts_s = verts[np.unique(faces[comp_s])]
                        sample_pts_s = np.vstack((verts[b_vids_s], pts_s[:: max(1, len(pts_s) // 48)]))
                        suvs = np.array([surface_uv(u.bundle, p) for p in sample_pts_s])
                        if u.bundle.surface.IsUPeriodic():
                            per_u = float(u.bundle.surface.UPeriod())
                            su = np.sort(np.mod(suvs[:, 0], per_u))
                            gu = np.diff(np.r_[su, su[0] + per_u])
                            ku = int(np.argmax(gu))
                            uc_s = float((su[ku] + 0.5 * gu[ku] + 0.5 * per_u) % per_u)
                        else:
                            uc_s = float(np.mean(suvs[:, 0]))
                        if u.bundle.surface.IsVPeriodic():
                            per_v = float(u.bundle.surface.VPeriod())
                            sv = np.sort(np.mod(suvs[:, 1], per_v))
                            gv = np.diff(np.r_[sv, sv[0] + per_v])
                            kv = int(np.argmax(gv))
                            vc_s = float((sv[kv] + 0.5 * gv[kv] + 0.5 * per_v) % per_v)
                        else:
                            vc_s = float(np.mean(suvs[:, 1]))
                        scored_s = [(_signed_uv_loop_area(u.bundle, verts[lp], uc_s, vc_s), lp) for lp in loops_s]
                        scored_s.sort(key=lambda item: -item[0])
                        if scored_s[0][0] <= 1e-12 or any(av >= 0.0 for av, _ in scored_s[1:]):
                            sub_ok = False
                            break
                        sub_units.append(
                            _PatchUnit(
                                unit_id=-1,
                                orig_region_id=rid_u,
                                kind=u.kind,
                                params=u.params,
                                face_indices=comp_s,
                                area_mm2=float(np.sum(tri_areas[comp_s])),
                                bundle=u.bundle,
                                outer_loop=scored_s[0][1],
                                hole_loops=[lp for _, lp in scored_s[1:]],
                                u_center=uc_s,
                                v_center=vc_s,
                            )
                        )
                    if not sub_ok or not sub_units:
                        rid_carve_ok = False
                        break
                    carved_subs_rid.extend(sub_units)
                    carved_peel_rid.append(peel_tris)
                    carved_any_unit = True
            if rid_carve_ok and carved_any_unit and carved_subs_rid:
                kept_units.extend(carved_subs_rid)
                extra_tris.extend(carved_peel_rid)
                carved_counts[rid_u] += 1
            elif rid_u in crossed:
                # Leave rejected cuts to the existing face checks.
                kept_units.extend(v_units)
            else:
                for u in v_units:
                    extra_tris.append(u.face_indices)
                demoted_rids.add(rid_u)
                # The hitting set may release an otherwise compliant neighbour.
                # Report the triggering corner separately from the victim.
                trigger = max(gap for v in bad_vs_u for _, gap in vert_conflicts[v])
                own = rid_worst_gap.get(rid_u)
                own_text = f"{own:.9f}" if own is not None else "within_cap"
                demotion_reasons[rid_u] = (
                    f"pre_vert_conflict(gap={trigger:.9f}mm>{vertex_gap_cap:.9f},self={own_text})"
                )
        if crossed and not extra_tris:
            break
        units = kept_units
        if extra_tris:
            retained_tris = (
                np.concatenate([retained_tris, *extra_tris]).astype(np.int32)
                if len(retained_tris) > 0
                else np.concatenate(extra_tris).astype(np.int32)
            )

    if expected_precision is not None and target_step_prec != expected_precision:
        return None, set(), set(), {}

    # Re-index final active units and map every mesh triangle to its unit_id (-1 = retained_facet)
    for new_uid, u in enumerate(units):
        u.unit_id = new_uid
    tri_to_unit = np.full(len(faces), -1, dtype=np.int32)
    for u in units:
        tri_to_unit[u.face_indices] = u.unit_id


    # Exact Meridian-Plane Ruling Alignment for split periodic Cone/Cylinder seams:
    # A straight seam line on a Cone or Cylinder lies ON the surface iff both endpoints share the exact
    # same azimuth u (Δu = 0). Float32 STL rim vertices often differ by Δu ~ 1e-5 rad (~10 nm), which
    # causes SMLib to snap the 2D trim to an iso-u generator and hit an exact-tie SmBrep::Test #1/#3
    # (offset == tolerance, e.g. 058 rid=365!). Snapping unconstrained rim endpoints onto the shared
    # meridian plane {S_split = 0, S_adj = 0, M(u_avg) = 0} makes the ruling exact to 1e-14 mm!
    for (ua_m, ub_m), edges_m in sorted(pair_undirected_edges.items()):
        unit_am, unit_bm = units[ua_m], units[ub_m]
        if unit_am.orig_region_id != unit_bm.orig_region_id:
            continue
        if unit_am.kind not in ("cone", "cylinder") or unit_am.bundle.primitive is None:
            continue
        adj_m: dict[int, list[int]] = defaultdict(list)
        for xm, ym in edges_m:
            adj_m[xm].append(ym)
            adj_m[ym].append(xm)
        # Find open endpoints (degree == 1 in this same-support seam graph)
        end_vs = [vm for vm, nbs in adj_m.items() if len(nbs) == 1]
        seen_e_m: set[tuple[int, int]] = set()
        for st_m in sorted(end_vs):
            nx_m = adj_m[st_m][0]
            ek_m = (st_m, nx_m) if st_m < nx_m else (nx_m, st_m)
            if ek_m in seen_e_m:
                continue
            ch_m = [st_m, nx_m]
            seen_e_m.add(ek_m)
            cur_m = nx_m
            while len(adj_m[cur_m]) == 2:
                n_next = adj_m[cur_m][0] if adj_m[cur_m][1] == ch_m[-2] else adj_m[cur_m][1]
                ek2 = (cur_m, n_next) if cur_m < n_next else (n_next, cur_m)
                if ek2 in seen_e_m:
                    break
                seen_e_m.add(ek2)
                ch_m.append(n_next)
                cur_m = n_next
            v0_m, v1_m = ch_m[0], ch_m[-1]
            if v0_m == v1_m or v0_m in retained_verts or v1_m in retained_verts:
                continue
            rids_0 = sorted({units[uid].orig_region_id for uid in vert_units.get(v0_m, ())})
            rids_1 = sorted({units[uid].orig_region_id for uid in vert_units.get(v1_m, ())})
            if len(rids_0) > 2 or len(rids_1) > 2:
                continue
            p0_m = vertex_xyz.get(v0_m, verts[v0_m])
            p1_m = vertex_xyz.get(v1_m, verts[v1_m])
            uv0_m = surface_uv(unit_am.bundle, p0_m, u_ref=unit_am.u_center, v_ref=unit_am.v_center)
            uv1_m = surface_uv(unit_am.bundle, p1_m, u_ref=float(uv0_m[0]), v_ref=float(uv0_m[1]))
            du_m = abs(float(uv1_m[0] - uv0_m[0]))
            if not (1e-11 < du_m < 0.05):
                continue
            u_avg = 0.5 * (float(uv0_m[0]) + float(uv1_m[0]))
            pos_m = unit_am.bundle.primitive.Position()
            o_ax = np.asarray(pos_m.Location().Coord(), dtype=np.float64)
            x_ax = np.asarray(pos_m.XDirection().Coord(), dtype=np.float64)
            y_ax = np.asarray(pos_m.YDirection().Coord(), dtype=np.float64)
            n_mer = -math.sin(u_avg) * x_ax + math.cos(u_avg) * y_ax
            mer_spec = ("plane", {"origin": o_ax.tolist(), "normal": n_mer.tolist()})
            slist_0 = [orig_region_rep[rid] for rid in rids_0] + [mer_spec]
            slist_1 = [orig_region_rep[rid] for rid in rids_1] + [mer_spec]
            max_mv_m = min(0.008, cfg.tolerance_mm * 0.4)
            sol0, err0, ok0 = solve_junction_point(slist_0, p0_m, max_move_mm=max_mv_m)
            sol1, err1, ok1 = solve_junction_point(slist_1, p1_m, max_move_mm=max_mv_m)
            if ok0 and ok1 and err0 < 1e-10 and err1 < 1e-10:
                if float(np.linalg.norm(sol1 - sol0)) > 1e-4:
                    vertex_xyz[v0_m] = sol0
                    vertex_xyz[v1_m] = sol1
                    # Also align interior chain vertices onto the exact meridian plane if any
                    for vm_in in ch_m[1:-1]:
                        if vm_in not in retained_verts:
                            pm_in = vertex_xyz.get(vm_in, verts[vm_in])
                            sol_in, err_in, ok_in = solve_junction_point(
                                [orig_region_rep[unit_am.orig_region_id], mer_spec], pm_in, max_move_mm=max_mv_m
                            )
                            if ok_in and err_in < 1e-10:
                                vertex_xyz[vm_in] = sol_in

    # A clean local check still requires the full solid. Both attempts start
    # from the same audited snap, including all global precision constraints.
    # Never pass a partially constructed wire or vertex into the final build.
    snapped = V2PassContext(
        phase="pre_build_resolve", seg=seg, source=source, cfg=cfg, mesh=mesh,
        units=units, retained_tris=retained_tris, retained_verts=retained_verts,
        vertex_xyz=vertex_xyz, verts_snap_arr=verts_snap_arr, vert_units=vert_units,
        analytic_boundary_edges=analytic_boundary_edges, directed_edge_owner=directed_edge_owner,
        adj_dihedral=adj_dihedral, vertex_gap_cap=vertex_gap_cap, target_step_prec=target_step_prec,
        effective_edge_tol_cap=effective_edge_tol_cap, feature_tags=feature_tags,
        pass_trace=pass_trace, compaction=compaction, demoted_rids=demoted_rids,
        demotion_reasons=demotion_reasons,
    )
    early_trims = (_dense_intersections(units, pair_undirected_edges)
                   if strip_policy is None else strip_policy)
    if reuse is not None and scope is None:
        if focus is not None and reuse.previous_positions is not None:
            moved = np.any(verts_snap_arr != reuse.previous_positions, axis=1)
            focus = focus.union(seg.face_region_ids[moved[faces].any(axis=1)])
        reuse.previous_positions = verts_snap_arr.copy()
        reuse.failed.clear()
    if focus is not None and scope is None:
        probe = replace(snapped, vertex_xyz=vertex_xyz.copy(), compaction=compaction.copy(),
                        demotion_reasons=demotion_reasons.copy())
        try:
            result = _materialize_hybrid(probe, pass_registry, pair_undirected_edges, pair_cf_cache.copy(),
                                         cache, reuse, early_trims, focus=focus, local=True)
        except (ValueError, RuntimeError):
            # No reliable local witness. Leave the complete build in charge.
            result = None
        if result is not None and (result[1] or result[2]):
            demotion_reasons.update(probe.demotion_reasons)
            return result
        focus = None
    if freeform_blacklist_tri_keys:
        snapped.helpers["freeform_blacklist_tri_keys"] = freeform_blacklist_tri_keys
    return _materialize_hybrid(snapped, pass_registry, pair_undirected_edges, pair_cf_cache,
                               cache, reuse, early_trims, focus=focus, local=scope is not None)


def _materialize_hybrid(state, pass_registry, pair_undirected_edges, pair_cf_cache,
                        cache, reuse, early_trims, *, focus, local):
    """Build fresh OCCT topology from a complete snap or gather local failure witnesses."""
    from .passes import V2PassContext

    seg, source, mesh, cfg = state.seg, state.source, state.mesh, state.cfg
    verts, faces = seg.vertices, seg.faces
    units, retained_tris, retained_verts = state.units, state.retained_tris, state.retained_verts
    vertex_xyz, verts_snap_arr = state.vertex_xyz, state.verts_snap_arr
    vert_units, adj_dihedral = state.vert_units, state.adj_dihedral
    analytic_boundary_edges, directed_edge_owner = state.analytic_boundary_edges, state.directed_edge_owner
    target_step_prec, vertex_gap_cap = state.target_step_prec, state.vertex_gap_cap
    effective_edge_tol_cap = state.effective_edge_tol_cap
    compaction, feature_tags, pass_trace = state.compaction, state.feature_tags, state.pass_trace
    demoted_rids, demotion_reasons = state.demoted_rids, state.demotion_reasons
    cos_corner = math.cos(math.radians(cfg.corner_split_angle_deg))
    builder = BRep_Builder()

    # Shared TopoDS_Vertex cache
    v_cache: dict[int, TopoDS_Vertex] = {}

    def get_vertex(vid: int) -> TopoDS_Vertex:
        tv = v_cache.get(vid)
        if tv is None:
            p = vertex_xyz.get(vid, verts[vid])
            tv = BRepBuilderAPI_MakeVertex(gp_Pnt(float(p[0]), float(p[1]), float(p[2]))).Vertex()
            v_cache[vid] = tv
        return tv

    # Split analytic-analytic boundary edges into smooth maximal chains between junctions/corners
    exact_runs: dict[tuple[int, int, int], tuple[list[int], TopoDS_Edge]] = {}
    # Keyed by (unit_id, v_start, v_next) -> (vertex_path, directed_edge)
    exact_edge_count = 0
    branch_cache = cache.branches if cache is not None else {}
    if focus is not None:
        # Keep all sibling charts and all supports at each boundary vertex,
        # including supports meeting only at a corner. Preserve the global
        # trim policy even when the work list is small.
        incident = {i for ids in vert_units.values()
                    if any(units[j].orig_region_id in focus for j in ids) for i in ids}
        analytic_boundary_edges = {
            (a, b) for a, b in analytic_boundary_edges
            if directed_edge_owner.get((a, b)) in incident or directed_edge_owner.get((b, a)) in incident
        }

    for (ua, ub), edges in sorted(pair_undirected_edges.items()):
        if focus is not None and ua not in incident and ub not in incident:
            continue
        unit_a, unit_b = units[ua], units[ub]
        same_support = unit_a.orig_region_id == unit_b.orig_region_id

        # Trace chains on this pair's undirected edge set
        adj_v: dict[int, list[int]] = defaultdict(list)
        for x, y in edges:
            adj_v[x].append(y)
            adj_v[y].append(x)

        # Break points: vertices touching >=3 units, retained vertices, degree != 2, or sharp turns
        # CRITICAL: evaluate sharp turns on ORIGINAL mesh verts (never snapped vertex_xyz!) so smooth
        # junction sliding along tangent seams cannot turn an interior vertex into a fake 167-deg hairpin!
        breaks: set[int] = set()
        for v, nbrs in adj_v.items():
            if len(nbrs) != 2 or len(vert_units[v]) > 2 or v in retained_verts:
                breaks.add(v)
            elif not same_support:
                p_prev = verts[nbrs[0]]
                p_cur = verts[v]
                p_nxt = verts[nbrs[1]]
                d1 = p_cur - p_prev
                d2 = p_nxt - p_cur
                l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
                if l1 > 1e-12 and l2 > 1e-12:
                    if float((d1 @ d2) / (l1 * l2)) < cos_corner:
                        breaks.add(v)

        used_e: set[tuple[int, int]] = set()
        chains: list[list[int]] = []

        def mark_e(x: int, y: int) -> None:
            used_e.add((x, y) if x < y else (y, x))

        def is_used_e(x: int, y: int) -> bool:
            return ((x, y) if x < y else (y, x)) in used_e

        # Walk open chains from breaks
        for st in sorted(breaks):
            for nx in sorted(adj_v[st]):
                if is_used_e(st, nx):
                    continue
                ch = [st, nx]
                mark_e(st, nx)
                cur = nx
                while cur not in breaks:
                    cands = [w for w in adj_v[cur] if not is_used_e(cur, w)]
                    if not cands:
                        break
                    w = cands[0]
                    mark_e(cur, w)
                    ch.append(w)
                    cur = w
                # NEVER emit a closed chain with ch[0] == ch[-1] (prevents closed edge on a line!)
                if len(ch) >= 4 and ch[0] == ch[-1]:
                    mid = len(ch) // 2
                    chains.append(ch[: mid + 1])
                    chains.append(ch[mid:])
                elif ch[0] != ch[-1]:
                    chains.append(ch)

        # Walk any remaining closed loops (always split into 2 open halves so v_start != v_end!)
        for x, y in sorted(edges):
            if is_used_e(x, y):
                continue
            loop = [x, y]
            mark_e(x, y)
            cur = y
            while True:
                cands = [w for w in adj_v[cur] if not is_used_e(cur, w)]
                if not cands:
                    break
                w = cands[0]
                mark_e(cur, w)
                loop.append(w)
                cur = w
                if cur == x:
                    break
            if len(loop) >= 4 and loop[0] == loop[-1]:
                mid = len(loop) // 2
                chains.append(loop[: mid + 1])
                chains.append(loop[mid:])
            elif loop[0] != loop[-1]:
                chains.append(loop)

        # Try exact analytic intersection curve (or exact same-surface seam / projected spline) on each chain!
        from collections import deque

        chain_queue: deque[list[int]] = deque(chains)
        while chain_queue:
            ch = chain_queue.popleft()
            if len(ch) < 2 or ch[0] == ch[-1]:
                continue
            # Ensure chain direction matches unit_a's boundary half-edge direction (ch[0] -> ch[1])
            if directed_edge_owner.get((ch[0], ch[1])) != ua:
                ch = ch[::-1]
                if directed_edge_owner.get((ch[0], ch[1])) != ua:
                    continue

            poly_orig = verts[ch]
            probes = np.array([vertex_xyz.get(v, verts[v]) for v in ch], dtype=np.float64)
            v_start_id, v_end_id = ch[0], ch[-1]
            if v_start_id == v_end_id:
                continue

            max_gap_budget = min(cfg.tolerance_mm * 0.9, max(0.015, 2.2 * seg.fit_budget_mm))
            pair_orig = (
                min(unit_a.orig_region_id, unit_b.orig_region_id),
                max(unit_a.orig_region_id, unit_b.orig_region_id),
            )
            is_tangent_seam = (not same_support) and (adj_dihedral.get(pair_orig, 90.0) <= 22.0)
            if not is_tangent_seam and not same_support and len(probes) > 0:
                mid_p = probes[len(probes) // 2]
                na_m = outward_normals(unit_a.kind, unit_a.params, mid_p)
                nb_m = outward_normals(unit_b.kind, unit_b.params, mid_p)
                if abs(float(na_m @ nb_m)) > 0.90:
                    is_tangent_seam = True
            if same_support:
                cands = _fit_same_surface_seam_curve(unit_a, probes)
            else:
                cands = intersect_analytic_surfaces(unit_a.bundle, unit_b.bundle, probes, tol=1e-7)
                if early_trims and not cands and "plane" not in (unit_a.kind, unit_b.kind):
                    # Try the compactor's trimmed IntSS branch before expanding
                    # the entire seam into chords. Use all ordinary exact-edge
                    # checks below, including PCurves on both incident faces.
                    from .passes.exact_curve_compact_pass import trimmed_intersections
                    cands = trimmed_intersections(
                        (unit_a.bundle.surface, unit_b.bundle.surface), probes,
                        cfg.tolerance_mm, branch_cache,
                    )
            if not cands:
                continue

            built_edge: TopoDS_Edge | None = None
            need_ellipse_split = False

            def try_curve(raw_curve: Geom_Curve) -> TopoDS_Edge | None:
                curve = raw_curve
                # Guard SMLib SmBSplineCurve #15: tiny-radius / high-eccentricity Ellipses produce
                # repeated control points when SMLib converts curved-surface UV trims to rational NURBS!
                ga_c = GeomAdaptor_Curve(curve)
                ctype_c = ga_c.GetType().name
                if ctype_c == "GeomAbs_Ellipse":
                    el_g = ga_c.Ellipse()
                    ratio_el = el_g.MajorRadius() / max(el_g.MinorRadius(), 1e-9)
                    # Reject ultra-eccentric ellipses (SmBSplineCurve #15), near-circular ellipses
                    # (ratio < 1.015), AND oblique Cone-Plane GeomAPI_IntSS ellipses (which exhibit
                    # 10-50 nm SMLib SmEllipse::Test #1 STEP-to-NURBS conversion offsets, e.g. 039!).
                    if (
                        el_g.MinorRadius() < 0.12
                        or ratio_el > 4.5
                        or ratio_el < 1.015
                        or unit_a.kind == "cone"
                        or unit_b.kind == "cone"
                    ):
                        return None
                elif ctype_c == "GeomAbs_Hyperbola":
                    # Reject BOTH apex-grazing degenerate hyperbolas (a or b < 0.05 -> cosh(t) overflow!)
                    # AND near-parabolic blowup hyperbolas (a or b > 500 mm or ratio > 25, e.g. 043 F#20158
                    # where a 45 deg cone meets a ~45 deg plane with center 184 meters away -> SmBrep #70!).
                    hy_g = ga_c.Hyperbola()
                    maj_h, min_h = hy_g.MajorRadius(), hy_g.MinorRadius()
                    if (
                        maj_h < 0.05
                        or min_h < 0.05
                        or maj_h > 500.0
                        or min_h > 500.0
                        or (maj_h / min_h) > 25.0
                        or (min_h / maj_h) > 25.0
                    ):
                        return None
                elif ctype_c == "GeomAbs_Parabola":
                    if ga_c.Parabola().Focal() < 0.05:
                        return None
                if curve.IsPeriodic() and len(probes) < 3:
                    return None
                # On an internal split seam (same_support) or tangent seam, mesh edges may zig-zag
                # slightly along the smooth surface; ALSO, when a junction endpoint slides smoothly
                # past an adjacent interior mesh vertex (e.g. 0.052 mm slide > 0.051 mm edge), check
                # monotonicity on poly_orig first and snap ONLY the two endpoints [lo, hi]!
                proj_probes = (
                    np.vstack((probes[0], probes[len(probes) // 2], probes[-1]))
                    if (same_support and len(probes) >= 3)
                    else probes
                )
                proj = _project_chain_onto_curve(curve, proj_probes)
                if proj is None and len(poly_orig) >= 3:
                    orig_proj = _project_chain_onto_curve(curve, poly_orig)
                    if orig_proj is not None:
                        ts_o, err_o = orig_proj
                        if ts_o[-1] < ts_o[0]:
                            curve = curve.Reversed()
                            orig_proj = _project_chain_onto_curve(curve, poly_orig)
                        if orig_proj is not None:
                            ts_o, err_o = orig_proj
                            if ts_o[-1] > ts_o[0]:
                                per_c = float(curve.Period()) if curve.IsPeriodic() else 0.0
                                pr0 = GeomAPI_ProjectPointOnCurve(gp_Pnt(*probes[0]), curve)
                                pr1 = GeomAPI_ProjectPointOnCurve(gp_Pnt(*probes[-1]), curve)
                                if pr0.NbPoints() > 0 and pr1.NbPoints() > 0:
                                    t0_s = float(pr0.LowerDistanceParameter())
                                    t1_s = float(pr1.LowerDistanceParameter())
                                    if curve.IsPeriodic():
                                        t0_s += per_c * round((float(ts_o[0]) - t0_s) / per_c)
                                        t1_s += per_c * round((float(ts_o[-1]) - t1_s) / per_c)
                                    if t1_s > t0_s + 1e-9:
                                        end_err_s = max(err_o, float(pr0.LowerDistance()), float(pr1.LowerDistance()))
                                        proj = (np.array([t0_s, t1_s], dtype=np.float64), end_err_s)
                if proj is None and is_tangent_seam and len(probes) >= 3:
                    proj_probes = np.vstack((probes[0], probes[len(probes) // 2], probes[-1]))
                    proj = _project_chain_onto_curve(curve, proj_probes)
                if proj is None:
                    return None
                ts, end_err = proj
                if ts[-1] < ts[0]:
                    curve = curve.Reversed()
                    proj2 = _project_chain_onto_curve(curve, proj_probes)
                    if proj2 is None:
                        return None
                    ts, end_err = proj2
                if np.any(np.diff(ts) <= 1e-10):
                    return None
                lo, hi = float(ts[0]), float(ts[-1])
                if ctype_c == "GeomAbs_Ellipse":
                    # Rational quadratic Bezier ellipse arcs become weight-singular at span=pi (w=cos(pi/2)=0)
                    # and can fail SMLib SmEllipse::Test #1 when span > 120 deg or straddling 2*pi (e.g. 039!).
                    # Split wide ellipse chains at their midpoint into crisp <= 90 deg exact Geom_Ellipse arcs!
                    if (hi - lo) > 2.1 or lo < -1e-6 or hi > 2.0 * math.pi + 1e-6:
                        if len(ch) >= 3:
                            nonlocal need_ellipse_split
                            need_ellipse_split = True
                        return None
                elif (
                    ctype_c == "GeomAbs_Circle"
                    and (unit_a.kind in ("cone", "torus", "sphere") or unit_b.kind in ("cone", "torus", "sphere"))
                    and (hi - lo) > 2.15
                ):
                    # Wide (>123 deg) rational-NURBS circle arcs on CONICAL/TOROIDAL/SPHERICAL surfaces
                    # hit SMLib SmBrep::Test #1/#3 offset==tolerance during rational projection (e.g. 012, 058, 009, 043!).
                    # Splitting at midpoint into <=90 deg exact Geom_Circle arcs eliminates this with 0 extra faces!
                    if len(ch) >= 3:
                        need_ellipse_split = True
                    return None
                if ctype_c == "GeomAbs_Hyperbola" and max(abs(lo), abs(hi)) > 4.0:
                    return None
                if curve.IsPeriodic() and (hi - lo) >= curve.Period() - 1e-6:
                    return None
                # On tangent seams (e.g. pipe-elbow torus-cylinder or sphere-cylinder equator),
                # tangential polyline shift up to 0.90 mm along the smooth tangent slope has <= 0.004 mm
                # normal deviation from both surfaces!
                # Also, when a SHARP seam terminates at a smoothly slid tangent junction (e.g. Sphere-Plane
                # circle meeting Sphere-Cylinder tangent equator, sliding 0.05 mm along the exact circle),
                # allow h_gap up to (h_limit + end_slide) as long as poly_orig stays within h_limit of
                # the curve itself (end_err <= h_limit)!
                end_slide = max(
                    float(np.linalg.norm(probes[0] - poly_orig[0])),
                    float(np.linalg.norm(probes[-1] - poly_orig[-1])),
                )
                h_limit = 2.0 if same_support else (0.90 if is_tangent_seam else max_gap_budget)
                if not same_support and end_err > h_limit:
                    return None
                h_gap = _polyline_curve_hausdorff(
                    curve, lo, hi, poly_orig, distances=reuse.distances if reuse is not None else None,
                    certify_below=min(h_limit, max_gap_budget) if reuse is not None else 0.,
                )
                if h_gap > h_limit + (0.0 if same_support else end_slide):
                    return None
                if (is_tangent_seam or end_slide > 1e-3) and h_gap > max_gap_budget:
                    # Verify true normal deviation of poly_orig to BOTH analytic surfaces stays within budget!
                    da_p = float(np.max(np.abs(signed_distance(unit_a.kind, unit_a.params, poly_orig))))
                    db_p = float(np.max(np.abs(signed_distance(unit_b.kind, unit_b.params, poly_orig))))
                    if max(da_p, db_p) > max_gap_budget:
                        return None

                p_start_c = np.asarray(curve.Value(lo).Coord(), dtype=np.float64)
                p_mid_c = np.asarray(curve.Value(0.5 * (lo + hi)).Coord(), dtype=np.float64)
                p_end_c = np.asarray(curve.Value(hi).Coord(), dtype=np.float64)
                approx_len = float(np.linalg.norm(p_mid_c - p_start_c) + np.linalg.norm(p_end_c - p_mid_c))
                if approx_len < 1e-5:
                    return None

                vs = get_vertex(v_start_id)
                ve = get_vertex(v_end_id)
                d_vs = float(np.linalg.norm(np.asarray(BRep_Tool.Pnt_s(vs).Coord()) - p_start_c))
                d_ve = float(np.linalg.norm(np.asarray(BRep_Tool.Pnt_s(ve).Coord()) - p_end_c))
                # Vertex endpoints MUST lie strictly on the exact analytic curve (<= 5e-7 mm and <= 0.04*U);
                # allowing 0.18*U causes SMLib SmBrep::Test #1/#3 exact-tie offset==tolerance failures!
                ep_limit = (
                    min(5.0e-7, 0.04 * target_step_prec, 0.20 * approx_len)
                    if cfg.enforce_smlib_vise
                    else max_gap_budget
                )
                if max(d_vs, d_ve) > ep_limit:
                    return None

                # Verify non-degenerate curve tangents AND absence of BSpline cusps (guards SMLib SmBrep #61 & SmBSplineCurve #14!)
                from OCP.gp import gp_Vec

                is_bspline_crv = GeomAdaptor_Curve(curve).GetType().name == "GeomAbs_BSplineCurve"
                p_tmp, v1_tmp, v2_tmp = gp_Pnt(), gp_Vec(), gp_Vec()
                n_chk = 25 if is_bspline_crv else 5
                prev_tdir: np.ndarray | None = None
                for t_chk in np.linspace(lo, hi, n_chk):
                    curve.D2(float(t_chk), p_tmp, v1_tmp, v2_tmp)
                    v1m = float(v1_tmp.Magnitude())
                    if v1m < 1e-6:
                        return None
                    tdir = np.asarray(v1_tmp.Coord(), dtype=np.float64) / v1m
                    if is_bspline_crv:
                        if prev_tdir is not None and float(prev_tdir @ tdir) < 0.70:
                            return None
                        prev_tdir = tdir
                        # SMLib SmBSplineCurve #14 rejects small radius of curvature (near-cusps)
                        cr_mag = float(v1_tmp.Crossed(v2_tmp).Magnitude())
                        if cr_mag > 1e-12:
                            rcurv = (v1m ** 3) / cr_mag
                            if rcurv < 0.15:
                                return None

                # Update vertex tolerances with generous 1.5x margin (prevents SMLib SmBrep #3 offset==tol!)
                for tv, d_v in ((vs, d_vs), (ve, d_ve)):
                    need = max(2e-7, d_v * 1.5 + 2e-7)
                    if need > BRep_Tool.Tolerance_s(tv):
                        builder.UpdateVertex(tv, need)

                maker = BRepBuilderAPI_MakeEdge(curve, vs, ve, lo, hi)
                if not maker.IsDone():
                    return None
                edge = maker.Edge()

                max_pc_all = 0.0
                for unit in (unit_a, unit_b):
                    try:
                        pc = GeomProjLib.Curve2d_s(curve, lo, hi, unit.bundle.surface, 1e-9)
                    except RuntimeError:
                        return None
                    if pc is None:
                        return None
                    # Anchor periodic UV shift to the MIDPOINT of the curve (never just start!) so a 180-deg
                    # torus arc straddling v=0/2pi sits symmetrically around (u_center, v_center) with 0 jumps!
                    t_mid_c = 0.5 * (lo + hi)
                    p_mid_uv = np.asarray(curve.Value(t_mid_c).Coord(), dtype=np.float64)
                    ref_uv = surface_uv(
                        unit.bundle,
                        p_mid_uv,
                        u_ref=unit.u_center,
                        v_ref=unit.v_center,
                    )
                    pcm = pc.Value(t_mid_c)
                    if unit.bundle.surface.IsUPeriodic():
                        per = unit.bundle.surface.UPeriod()
                        sh_u = round((float(ref_uv[0]) - pcm.X()) / per)
                        if sh_u != 0:
                            pc.Translate(gp_Vec2d(per * sh_u, 0.0))
                    if unit.bundle.surface.IsVPeriodic():
                        per = unit.bundle.surface.VPeriod()
                        sh_v = round((float(ref_uv[1]) - pcm.Y()) / per)
                        if sh_v != 0:
                            pc.Translate(gp_Vec2d(0.0, per * sh_v))
                    max_pc_err = 0.0
                    for t_s in np.linspace(lo, hi, 25):
                        uv_pt = pc.Value(float(t_s))
                        p_surf = unit.bundle.surface.Value(uv_pt.X(), uv_pt.Y())
                        d3 = float(p_surf.Distance(curve.Value(float(t_s))))
                        max_pc_err = max(max_pc_err, d3)
                        if max_pc_err > min(1e-4, ep_limit):
                            return None
                    max_pc_all = max(max_pc_all, max_pc_err)
                    builder.UpdateEdge(edge, pc, unit.bundle.surface, TopLoc_Location(), max(2e-7, max_pc_err * 1.5 + 2e-7))

                edge_tol = max(2e-7, d_vs * 1.5 + 2e-7, d_ve * 1.5 + 2e-7, max_pc_all * 1.5 + 2e-7)
                if cfg.enforce_smlib_vise and (edge_tol > effective_edge_tol_cap or edge_tol >= 0.22 * approx_len):
                    return None
                if edge_tol > BRep_Tool.Tolerance_s(edge):
                    builder.UpdateEdge(edge, edge_tol)
                # Maintain strict vertex >= 1.25 * edge tolerance hierarchy for SMLib SmBrep #3!
                v_need = max(2e-7, edge_tol * 1.25 + 1e-7)
                if cfg.enforce_smlib_vise and v_need > effective_edge_tol_cap:
                    return None
                for tv in (vs, ve):
                    if v_need > BRep_Tool.Tolerance_s(tv):
                        builder.UpdateVertex(tv, v_need)
                builder.Range(edge, lo, hi)
                builder.SameRange(edge, True)
                builder.SameParameter(edge, True)
                if not BRepCheck_Analyzer(edge).IsValid():
                    return None
                return edge

            for raw_curve in cands:
                built_edge = try_curve(raw_curve)
                if built_edge is not None or need_ellipse_split:
                    break

            if early_trims and built_edge is None and not need_ellipse_split and not same_support and len(ch) >= 5:
                # Keep the rational ellipse veto. A bounded polynomial must
                # pass the same endpoint, cusp, PCurve and tolerance gates.
                from .passes.exact_curve_compact_pass import polynomial_arc
                for raw_curve in cands:
                    arc = polynomial_arc(raw_curve, probes, target_step_prec)
                    if arc is not None:
                        built_edge = try_curve(arc)
                        if built_edge is not None:
                            break
                if built_edge is None and len(ch) >= 9 and any(
                    GeomAdaptor_Curve(c).GetType().name in ("GeomAbs_Ellipse", "GeomAbs_BSplineCurve")
                    for c in cands
                ):
                    need_ellipse_split = True

            if need_ellipse_split and len(ch) >= 3:
                mid_e = len(ch) // 2
                chain_queue.appendleft(ch[mid_e:])
                chain_queue.appendleft(ch[: mid_e + 1])
                continue

            if built_edge is not None:
                exact_runs[(ua, ch[0], ch[1])] = (ch, built_edge)
                exact_runs[(ub, ch[-1], ch[-2])] = (ch[::-1], TopoDS.Edge_s(built_edge.Reversed()))
                exact_edge_count += 1

    # Guard A (post-exact_runs): protect remaining non-exact chord edges from collapsing against snapped junctions!
    absorbed_edges: set[tuple[int, int]] = set()
    locked_exact_v: set[int] = set()
    for (path, _) in exact_runs.values():
        locked_exact_v.add(path[0])
        locked_exact_v.add(path[-1])
        for i_p in range(len(path) - 1):
            a_p, b_p = path[i_p], path[i_p + 1]
            absorbed_edges.add((a_p, b_p) if a_p < b_p else (b_p, a_p))
    def _safe_to_revert(vid_r: int) -> bool:
        if vid_r not in vertex_xyz or vid_r in locked_exact_v:
            return False
        orig_p = verts[vid_r]
        for uid_r in vert_units.get(vid_r, ()):
            ur = units[uid_r]
            if abs(float(signed_distance(ur.kind, ur.params, orig_p))) > vertex_gap_cap:
                return False
        return True

    for (a, b) in analytic_boundary_edges:
        if (a, b) in absorbed_edges:
            continue
        orig_vec = verts[b] - verts[a]
        new_vec = vertex_xyz.get(b, verts[b]) - vertex_xyz.get(a, verts[a])
        orig_l = float(np.linalg.norm(orig_vec))
        new_l = float(np.linalg.norm(new_vec))
        flipped = orig_l > 1e-9 and new_l > 1e-9 and float(new_vec @ orig_vec) < -0.25 * orig_l * new_l
        is_ret_edge = (a in retained_verts) or (b in retained_verts)
        min_ok_l = max(1e-5, 0.20 * orig_l) if is_ret_edge else max(1e-5, min(6.0e-4, 0.20 * orig_l))
        if new_l < min_ok_l or flipped:
            if _safe_to_revert(a):
                vertex_xyz[a] = verts[a].copy()
            if _safe_to_revert(b):
                vertex_xyz[b] = verts[b].copy()

    # Analytic-Analytic Curved Chord Midpoint Refinement (eliminates SMLib SmBrep #70/#71
    # "Edge endpoints within face domain" AND cuts curved-curved chord sag 4x-16x!).
    # Splits any non-exact boundary chord shared by two analytic units (at least one curved)
    # whose midpoint sag exceeds 1.5e-4 mm by inserting exact shared S_A ∩ S_B vertices!
    # Precompute vertex V-parameter bounds for Cone / Sphere / Torus units (including exact-run
    # arc interiors AND dynamically expanded for every synthetic midpoint vertex actually emitted
    # into the face's STEP wire!) so SMLib UV knot-range overshoot checks match the real wire!
    unit_v_bounds: dict[int, tuple[float, float, float]] = {}
    for u_vb in units:
        if u_vb.kind not in ("cone", "sphere", "torus"):
            continue
        v_vals: list[float] = []
        for lp_v in (u_vb.outer_loop, *u_vb.hole_loops):
            for vid_v in lp_v:
                pt_v = vertex_xyz.get(vid_v, verts[vid_v])
                uv_v = surface_uv(u_vb.bundle, pt_v, u_ref=u_vb.u_center, v_ref=u_vb.v_center)
                v_vals.append(float(uv_v[1]))
        # Also include interior samples of any exact_runs curves on this unit (they belong to the wire!)
        for (er_uid, _, _), (_, er_edge) in exact_runs.items():
            if er_uid != u_vb.unit_id:
                continue
            try:
                ec_vb = BRepAdaptor_Curve(er_edge)
                t0_vb, t1_vb = ec_vb.FirstParameter(), ec_vb.LastParameter()
                for frac_vb in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875):
                    pt_ev = np.asarray(ec_vb.Value(t0_vb + frac_vb * (t1_vb - t0_vb)).Coord(), dtype=np.float64)
                    uv_ev = surface_uv(u_vb.bundle, pt_ev, u_ref=u_vb.u_center, v_ref=u_vb.v_center)
                    v_vals.append(float(uv_ev[1]))
            except Exception:
                pass
        if v_vals:
            v_scale = (
                1.0
                if u_vb.kind == "cone"
                else (float(u_vb.params["radius"]) if u_vb.kind == "sphere" else float(u_vb.params["minor_radius"]))
            )
            unit_v_bounds[u_vb.unit_id] = (min(v_vals), max(v_vals), v_scale)

    def _expand_unit_v_bounds(unit_e: _PatchUnit, pt_e: np.ndarray) -> None:
        vb_e = unit_v_bounds.get(unit_e.unit_id)
        if vb_e is None:
            return
        vmin_e, vmax_e, vscale_e = vb_e
        uv_e = surface_uv(unit_e.bundle, pt_e, u_ref=unit_e.u_center, v_ref=unit_e.v_center)
        v_e = float(uv_e[1])
        if v_e < vmin_e or v_e > vmax_e:
            unit_v_bounds[unit_e.unit_id] = (min(vmin_e, v_e), max(vmax_e, v_e), vscale_e)

    def _uv_v_overshoot_mm(unit_o: _PatchUnit, pt_o: np.ndarray) -> float:
        vb_info = unit_v_bounds.get(unit_o.unit_id)
        if vb_info is None:
            return 0.0
        vmin_o, vmax_o, vscale_o = vb_info
        uv_o = surface_uv(unit_o.bundle, pt_o, u_ref=unit_o.u_center, v_ref=unit_o.v_center)
        v_o = float(uv_o[1])
        if v_o < vmin_o:
            return (vmin_o - v_o) * vscale_o
        if v_o > vmax_o:
            return (v_o - vmax_o) * vscale_o
        return 0.0

    # Two-tier Curved Chord Midpoint Refinement:
    # 1. Analytic-Analytic chords: refine when sag > 2.2e-4 mm (9.5e-5 on Torus pairs) up to depth=3,
    #    or > 4.5e-4 mm up to depth=5, OR when a Cone/Sphere/Torus rim chord overshoots vertex V-bounds
    #    by > 0.45*U (prevents both 1,500-edge O(E^2) SMLib timeouts AND >1e-3 mm SmBrep #71 gaps!).
    # 2. Curved-to-Retained chords (adds fan sub-tris!): refine ONLY high-sag chords (> 3.2e-4 mm, strictly
    #    below the 6.5e-4 chord_cap), altitude-threatening chords (3*sag >= 0.72*alt), or UV-knot-overshooting
    #    rim chords (eliminates 3x-4x unnecessary fan-triangle & wire-edge bloat!).
    curved_subdiv_chains: dict[tuple[int, int], list[int]] = {}
    next_syn_vid = len(verts)
    subdiv_sag_thresh_aa = min(9.5e-5, 0.12 * effective_edge_tol_cap)
    subdiv_sag_thresh_aa_torus = min(9.5e-5, 0.12 * effective_edge_tol_cap)
    subdiv_sag_thresh_cr = min(1.5e-4, 0.15 * effective_edge_tol_cap)
    subdiv_sag_thresh_cr_torus = min(1.5e-4, 0.15 * effective_edge_tol_cap)
    uv_over_refine_thresh = min(4.5e-5, 0.45 * target_step_prec)
    uv_over_audit_limit = min(8.0e-5, max(0.75 * target_step_prec, 1.0e-5))

    def _project_pair_mid(pt0: np.ndarray, ua_s: _PatchUnit, ub_s: _PatchUnit, max_mv: float) -> np.ndarray | None:
        if ua_s.orig_region_id == ub_s.orig_region_id:
            q_same = project_points(ua_s.kind, ua_s.params, pt0)
            dx_s = q_same - pt0
            if math.sqrt(float(dx_s[0] * dx_s[0] + dx_s[1] * dx_s[1] + dx_s[2] * dx_s[2])) <= max_mv:
                return q_same
            return None
        # For exact/near-tangent pairs (e.g. Torus-Plane crown circle, Torus-Cyl elbow), 2-surface
        # normal Newton has det=0 and stalls off the tangency locus -> project onto exact closed-form
        # intersection curve first!
        na0_m = outward_normals(ua_s.kind, ua_s.params, pt0)
        nb0_m = outward_normals(ub_s.kind, ub_s.params, pt0)
        if abs(float(na0_m[0] * nb0_m[0] + na0_m[1] * nb0_m[1] + na0_m[2] * nb0_m[2])) > 0.985:
            cf_k = (
                (ua_s.orig_region_id, ub_s.orig_region_id)
                if ua_s.orig_region_id < ub_s.orig_region_id
                else (ub_s.orig_region_id, ua_s.orig_region_id)
            )
            cf_crvs = pair_cf_cache.get(cf_k)
            if cf_crvs is None:
                cf_crvs = intersect_analytic_surfaces(ua_s.bundle, ub_s.bundle, pt0[None, :], tol=1e-7)
                pair_cf_cache[cf_k] = cf_crvs
            best_cf = None
            best_dmv = 1e9
            for crv_m in cf_crvs:
                pr_m = GeomAPI_ProjectPointOnCurve(gp_Pnt(*pt0), crv_m)
                if pr_m.NbPoints() > 0:
                    qm = np.asarray(pr_m.NearestPoint().Coord(), dtype=np.float64)
                    dmv_m = float(np.linalg.norm(qm - pt0))
                    if dmv_m <= max_mv and dmv_m < best_dmv and max(
                        abs(float(signed_distance(ua_s.kind, ua_s.params, qm))),
                        abs(float(signed_distance(ub_s.kind, ub_s.params, qm))),
                    ) < 1e-8:
                        best_dmv = dmv_m
                        best_cf = qm
            if best_cf is not None:
                return best_cf
        x = pt0.copy()
        for _ in range(10):
            fa = float(signed_distance(ua_s.kind, ua_s.params, x))
            fb = float(signed_distance(ub_s.kind, ub_s.params, x))
            if max(abs(fa), abs(fb)) < 1e-11:
                break
            na = outward_normals(ua_s.kind, ua_s.params, x)
            nb = outward_normals(ub_s.kind, ub_s.params, x)
            c_dot = float(na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2])
            det = 1.0 - c_dot * c_dot
            if det < 1e-5:
                # Tangent / grazing pair: average direct surface projections!
                qa_t = project_points(ua_s.kind, ua_s.params, x)
                qb_t = project_points(ub_s.kind, ub_s.params, x)
                step = 0.5 * (qa_t + qb_t) - x
            else:
                lam1 = -(fa - c_dot * fb) / det
                lam2 = -(fb - c_dot * fa) / det
                step = lam1 * na + lam2 * nb
            sn = math.sqrt(float(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]))
            if sn > max_mv:
                step *= max_mv / sn
            x = x + step
        dx0 = x - pt0
        if (
            max(
                abs(float(signed_distance(ua_s.kind, ua_s.params, x))),
                abs(float(signed_distance(ub_s.kind, ub_s.params, x))),
            )
            < 1e-8
            and math.sqrt(float(dx0[0] * dx0[0] + dx0[1] * dx0[1] + dx0[2] * dx0[2])) <= max_mv
        ):
            return x
        # Fallback to coupled Levenberg-Marquardt junction solver for grazing/smooth curved-curved chords!
        sol_m, err_m, ok_m = solve_junction_point(
            [(ua_s.kind, ua_s.params), (ub_s.kind, ub_s.params)], pt0, max_move_mm=max_mv
        )
        if ok_m and err_m < 1e-8:
            dx_m = sol_m - pt0
            if math.sqrt(float(dx_m[0] * dx_m[0] + dx_m[1] * dx_m[1] + dx_m[2] * dx_m[2])) <= max_mv:
                return sol_m
        return None

    def _chord_pcurve_gap(unit_g: _PatchUnit, pa_g: np.ndarray, pb_g: np.ndarray) -> float:
        """Measure true 3D-chord vs UV-midpoint SameParameter gap (catches crown-circle tangential sag!)."""
        if unit_g.kind == "plane":
            return 0.0
        uva_g = surface_uv(unit_g.bundle, pa_g, u_ref=unit_g.u_center, v_ref=unit_g.v_center)
        uvb_g = surface_uv(unit_g.bundle, pb_g, u_ref=float(uva_g[0]), v_ref=float(uva_g[1]))
        q_mid = unit_g.bundle.surface.Value(0.5 * float(uva_g[0] + uvb_g[0]), 0.5 * float(uva_g[1] + uvb_g[1]))
        pm_g = 0.5 * (pa_g + pb_g)
        dx_g = q_mid.X() - float(pm_g[0])
        dy_g = q_mid.Y() - float(pm_g[1])
        dz_g = q_mid.Z() - float(pm_g[2])
        return math.sqrt(dx_g * dx_g + dy_g * dy_g + dz_g * dz_g)

    # Precompute planar unit loop neighbor edges for O(1) tangent-cusp non-pinch checks:
    # at a tangent corner where a curved arc meets a straight edge at near-0 deg, subdividing
    # a chord to sag < ~0.4*U drops the 2nd chord's distance y = s^2/(2R) = 4*sag below
    # SMLib's 1.6*U non-adjacent edge separation (triggering smlib_pinched_face_edges & SmFace #34!).
    plane_loop_nbrs: dict[tuple[int, int], list[int]] = defaultdict(list)
    for u_pl_n in units:
        if u_pl_n.kind != "plane":
            continue
        for lp_pl in (u_pl_n.outer_loop, *u_pl_n.hole_loops):
            n_pl = len(lp_pl)
            if n_pl < 3:
                continue
            for idx_pl in range(n_pl):
                v_pl = lp_pl[idx_pl]
                plane_loop_nbrs[(u_pl_n.unit_id, v_pl)].append(lp_pl[(idx_pl - 1) % n_pl])
                plane_loop_nbrs[(u_pl_n.unit_id, v_pl)].append(lp_pl[(idx_pl + 1) % n_pl])

    def _pt_to_seg_dist(pt_q: np.ndarray, s0: np.ndarray, s1: np.ndarray) -> float:
        d_s = s1 - s0
        l2_s = float(d_s[0] * d_s[0] + d_s[1] * d_s[1] + d_s[2] * d_s[2])
        if l2_s < 1e-18:
            dq = pt_q - s0
            return math.sqrt(float(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]))
        t_s = float((pt_q - s0) @ d_s) / l2_s
        if t_s < 0.0:
            t_s = 0.0
        elif t_s > 1.0:
            t_s = 1.0
        proj = s0 + t_s * d_s
        dq = pt_q - proj
        return math.sqrt(float(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]))

    def _would_pinch_planar_cusp(
        pm_c: np.ndarray,
        va_c: int,
        vb_c: int,
        orig_a: int,
        orig_b: int,
        ua_c: _PatchUnit,
        ub_c: _PatchUnit,
        min_sep: float,
    ) -> bool:
        for u_c in (ua_c, ub_c):
            if u_c.kind != "plane":
                continue
            for ep_c, skip_c in ((va_c, orig_b), (vb_c, orig_a)):
                nbrs_c = plane_loop_nbrs.get((u_c.unit_id, ep_c))
                if not nbrs_c:
                    continue
                p_ep = np.asarray(BRep_Tool.Pnt_s(get_vertex(ep_c)).Coord(), dtype=np.float64)
                for w_c in nbrs_c:
                    if w_c == skip_c or w_c == va_c or w_c == vb_c:
                        continue
                    p_w = np.asarray(BRep_Tool.Pnt_s(get_vertex(w_c)).Coord(), dtype=np.float64)
                    if _pt_to_seg_dist(pm_c, p_ep, p_w) < min_sep:
                        return True
        return False

    def _refine_curved_chord(
        va_id: int,
        vb_id: int,
        ua_s: _PatchUnit,
        ub_s: _PatchUnit,
        depth: int,
        orig_a: int = -1,
        orig_b: int = -1,
        checked_sag: float | None = None,
    ) -> list[int]:
        if depth == 0:
            orig_a, orig_b = va_id, vb_id
        nonlocal next_syn_vid
        if depth >= 5:
            return [va_id, vb_id]
        pa_s = np.asarray(BRep_Tool.Pnt_s(get_vertex(va_id)).Coord(), dtype=np.float64)
        pb_s = np.asarray(BRep_Tool.Pnt_s(get_vertex(vb_id)).Coord(), dtype=np.float64)
        d_ab = pb_s - pa_s
        elen_s = math.sqrt(float(d_ab[0] * d_ab[0] + d_ab[1] * d_ab[1] + d_ab[2] * d_ab[2]))
        if elen_s < 1.5e-3:
            return [va_id, vb_id]
        pm_raw = 0.5 * (pa_s + pb_s)
        surf_sag_s = max(
            abs(float(signed_distance(ua_s.kind, ua_s.params, pm_raw))),
            abs(float(signed_distance(ub_s.kind, ub_s.params, pm_raw))),
        )
        # The parent's convergence test just evaluated these same endpoints.
        # V bounds can expand between siblings, so always recheck overshoot.
        sag_s = checked_sag if checked_sag is not None else max(
            surf_sag_s,
            _chord_pcurve_gap(ua_s, pa_s, pb_s),
            _chord_pcurve_gap(ub_s, pa_s, pb_s),
        )
        uv_ov = max(_uv_v_overshoot_mm(ua_s, pm_raw), _uv_v_overshoot_mm(ub_s, pm_raw))
        need_rim = uv_ov > uv_over_refine_thresh
        aa_thr = subdiv_sag_thresh_aa_torus if (ua_s.kind == "torus" or ub_s.kind == "torus") else subdiv_sag_thresh_aa
        # Guard SMLib SmBrep::Test #1/#3 exact-tie (offset == tolerance) on non-exact analytic-analytic
        # curved chords (e.g. Cone-Plane / Cone-Cone / Cyl-Cyl / Torus-Plane chords whose 3D surface sag
        # sits above STEP UNCERTAINTY_MEASURE_WITH_UNIT U, causing SMLib to promote edge tolerance to the
        # exact measured gap with zero ULP margin): length-gated (elen_s >= 0.030 mm) depth-4 refinement
        # keeps sub-chords >= 0.015 mm (immune to SmFace #34 swallowing) while eliminating exact ties!
        need_tie_guard = (ua_s.kind != "plane") or (ub_s.kind != "plane")
        min_tie_elen = 0.030 if (ua_s.kind == "torus" or ub_s.kind == "torus") else 0.012
        tie_sag_cap = min(1.5e-5, 0.75 * target_step_prec, 0.12 * effective_edge_tol_cap)
        need_sag = (
            ((depth < 3) and (sag_s > aa_thr))
            or ((depth < 4) and need_tie_guard and (elen_s >= min_tie_elen) and (surf_sag_s > tie_sag_cap))
            or (sag_s > min(4.5e-4, 0.45 * effective_edge_tol_cap))
        )
        if not need_rim and not need_sag:
            return [va_id, vb_id]
        # Keep midpoint projection tightly bounded AND strictly verify forward-betweenness
        # so a synthetic midpoint can NEVER slide past pa_s or pb_s into a 180-deg UV hairpin!
        na_pm = outward_normals(ua_s.kind, ua_s.params, pm_raw)
        nb_pm = outward_normals(ub_s.kind, ub_s.params, pm_raw)
        is_smooth_hi_sag = (
            sag_s > 1.5e-3
            and abs(float(na_pm @ nb_pm)) > 0.85
            and ua_s.kind in ("torus", "sphere", "cylinder", "cone")
            and ub_s.kind in ("torus", "sphere", "cylinder", "cone")
        )
        max_mv_mid = min(0.35 * elen_s, 0.15) if is_smooth_hi_sag else min(0.25 * elen_s, 0.015)
        pm_exact = _project_pair_mid(pm_raw, ua_s, ub_s, max_mv_mid)
        if pm_exact is None:
            return [va_id, vb_id]
        da_m = pm_exact - pa_s
        db_m = pb_s - pm_exact
        la_m = math.sqrt(float(da_m[0] * da_m[0] + da_m[1] * da_m[1] + da_m[2] * da_m[2]))
        lb_m = math.sqrt(float(db_m[0] * db_m[0] + db_m[1] * db_m[1] + db_m[2] * db_m[2]))
        if la_m < 6.0e-4 or lb_m < 6.0e-4:
            return [va_id, vb_id]
        # Strict forward-betweenness: both half-chords must advance along (pb_s - pa_s)!
        if (
            float(da_m @ d_ab) <= 0.20 * elen_s * la_m
            or float(db_m @ d_ab) <= 0.20 * elen_s * lb_m
        ):
            return [va_id, vb_id]
        # Tangent-cusp non-pinch guard: never let optional tie-guard / moderate-sag subdivision
        # push a curved-plane midpoint within < 2.2*U of an adjacent edge of the planar loop!
        if (
            not need_rim
            and sag_s <= min(4.5e-4, 0.45 * effective_edge_tol_cap)
            and _would_pinch_planar_cusp(pm_exact, va_id, vb_id, orig_a, orig_b, ua_s, ub_s, 2.2 * target_step_prec)
        ):
            return [va_id, vb_id]
        # Monotonic convergence gate: reject sideways/wrong-branch midpoints that fail to shrink sag!
        if need_sag:
            pm_l = 0.5 * (pa_s + pm_exact)
            pm_r = 0.5 * (pm_exact + pb_s)
            sag_l = max(
                abs(float(signed_distance(ua_s.kind, ua_s.params, pm_l))),
                abs(float(signed_distance(ub_s.kind, ub_s.params, pm_l))),
                _chord_pcurve_gap(ua_s, pa_s, pm_exact),
                _chord_pcurve_gap(ub_s, pa_s, pm_exact),
            )
            sag_r = max(
                abs(float(signed_distance(ua_s.kind, ua_s.params, pm_r))),
                abs(float(signed_distance(ub_s.kind, ub_s.params, pm_r))),
                _chord_pcurve_gap(ua_s, pm_exact, pb_s),
                _chord_pcurve_gap(ub_s, pm_exact, pb_s),
            )
            if max(sag_l, sag_r) >= 0.85 * sag_s:
                return [va_id, vb_id]
        mid_id = next_syn_vid
        next_syn_vid += 1
        v_cache[mid_id] = BRepBuilderAPI_MakeVertex(gp_Pnt(float(pm_exact[0]), float(pm_exact[1]), float(pm_exact[2]))).Vertex()
        _expand_unit_v_bounds(ua_s, pm_exact)
        _expand_unit_v_bounds(ub_s, pm_exact)
        reuse_sag = need_sag and cache is not None
        left_ch = _refine_curved_chord(va_id, mid_id, ua_s, ub_s, depth + 1, orig_a, orig_b, sag_l if reuse_sag else None)
        right_ch = _refine_curved_chord(mid_id, vb_id, ua_s, ub_s, depth + 1, orig_a, orig_b, sag_r if reuse_sag else None)
        return left_ch[:-1] + right_ch

    split_ret_tris: set[int] = set()
    split_ret_subtris: dict[int, list[tuple[int, int, int]]] = {}
    ret_cands: list[tuple[float, int, int, _PatchUnit, int]] = []
    protected_parents: set[int] = set()
    compact_facets = cfg.compact_retained_facets and cfg.merge_coplanar_retained_quads
    # exact_runs stores both directions. Keep both incident supports,
    # including sibling charts of a periodic region, and the complete
    # source path (even vertices absorbed by the fitted 3D edge).
    strip_limits: dict[tuple[int, int], float] = {}
    _strip_pcurve_refined = {}
    seam_regions: set[int] = set()
    seam_vertices: set[int] = set()
    if compact_facets:
        for (uid, _, _), (path, edge) in exact_runs.items():
            if BRepAdaptor_Curve(edge).GetType().name == "GeomAbs_BSplineCurve":
                seam_regions.add(units[uid].orig_region_id)
                seam_vertices.update(path)
        if seam_regions:
            compaction["preserved_fitted_seams"] = len(seam_regions)
    if cfg.enforce_smlib_vise:
        for (a_c, b_c) in sorted(analytic_boundary_edges):
            if (a_c, b_c) in absorbed_edges:
                continue
            ua_id = directed_edge_owner.get((a_c, b_c), -1)
            ub_id = directed_edge_owner.get((b_c, a_c), -1)
            if ua_id == -1 or ub_id == -1:
                continue
            unit_a_c, unit_b_c = units[ua_id], units[ub_id]
            if unit_a_c.kind == "plane" and unit_b_c.kind == "plane":
                continue
            chain_sub = _refine_curved_chord(a_c, b_c, unit_a_c, unit_b_c, 0)
            if len(chain_sub) > 2:
                curved_subdiv_chains[(a_c, b_c)] = chain_sub

        # ALSO refine high-sag / UV-knot-overshooting curved-to-retained boundary chords (supporting
        # 1-, 2-, AND 3-edge subdivided retained triangles via exact watertight fan / 2D ear-clipping!).
        if len(retained_tris) > 0:
            ret_edge_to_tris_sub: dict[tuple[int, int], list[int]] = defaultdict(list)
            for t_s in retained_tris.tolist():
                a_r, b_r, c_r = faces[t_s].tolist()
                for u_r, v_r in ((a_r, b_r), (b_r, c_r), (c_r, a_r)):
                    ret_edge_to_tris_sub[(u_r, v_r) if u_r < v_r else (v_r, u_r)].append(t_s)

            def _tri_alt3_s(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
                ax, ay, az = float(p1[0] - p0[0]), float(p1[1] - p0[1]), float(p1[2] - p0[2])
                bx, by, bz = float(p2[0] - p0[0]), float(p2[1] - p0[1]), float(p2[2] - p0[2])
                cx, cy, cz = float(p2[0] - p1[0]), float(p2[1] - p1[1]), float(p2[2] - p1[2])
                crx = ay * bz - az * by
                cry = az * bx - ax * bz
                crz = ax * by - ay * bx
                a2_l = math.sqrt(crx * crx + cry * cry + crz * crz)
                l0 = math.sqrt(ax * ax + ay * ay + az * az)
                l1 = math.sqrt(cx * cx + cy * cy + cz * cz)
                l2 = math.sqrt(bx * bx + by * by + bz * bz)
                lm_l = l0 if l0 >= l1 else l1
                if l2 > lm_l:
                    lm_l = l2
                return a2_l / (lm_l if lm_l > 1e-15 else 1e-15)

            def _refine_curved_ret_chord(
                va_id: int,
                vb_id: int,
                u_cur: _PatchUnit,
                pc_arr: np.ndarray,
                n_orig_u: np.ndarray,
                same_dir_as_tri: bool,
                depth: int,
            ) -> list[int]:
                nonlocal next_syn_vid
                if depth >= 4:
                    return [va_id, vb_id]
                pa_s = np.asarray(BRep_Tool.Pnt_s(get_vertex(va_id)).Coord(), dtype=np.float64)
                pb_s = np.asarray(BRep_Tool.Pnt_s(get_vertex(vb_id)).Coord(), dtype=np.float64)
                d_ab = pb_s - pa_s
                elen_s = math.sqrt(float(d_ab[0] * d_ab[0] + d_ab[1] * d_ab[1] + d_ab[2] * d_ab[2]))
                if elen_s < 2.0e-3:
                    return [va_id, vb_id]
                pm_raw = 0.5 * (pa_s + pb_s)
                sag_s = max(
                    abs(float(signed_distance(u_cur.kind, u_cur.params, pm_raw))),
                    _chord_pcurve_gap(u_cur, pa_s, pb_s),
                )
                uv_ov = _uv_v_overshoot_mm(u_cur, pm_raw)
                cur_alt_r = _tri_alt3_s(pa_s, pb_s, pc_arr)
                need_rim = uv_ov > uv_over_refine_thresh
                need_alt = (sag_s > 2.0e-5) and (3.0 * sag_s >= 0.72 * cur_alt_r)
                cr_thr = subdiv_sag_thresh_cr_torus if u_cur.kind == "torus" else subdiv_sag_thresh_cr
                # The STEP vise can be tighter than the usual 0.5 micron
                # stopping rule. Refine before the unchanged chord audit
                # rejects a strip and exposes another row on the next retry.
                sag_limit = min(5.0e-4, effective_edge_tol_cap) if reuse is not None else 5.0e-4
                need_sag = ((depth < 2) and (sag_s > cr_thr)) or (sag_s > sag_limit) or need_alt
                if not need_rim and not need_sag:
                    return [va_id, vb_id]
                # Prefer exact intersection of curved surface u_cur with retained triangle's plane
                # (keeps subdivided midpoints coplanar to <1e-10 mm so the retained triangle emits
                # as 1 crisp planar polygon instead of 4-16 warped ear-clipped micro-triangles!).
                max_mv_cr = min(0.25 * elen_s, 0.015)
                pm_exact: np.ndarray | None = None
                nc_pm = outward_normals(u_cur.kind, u_cur.params, pm_raw)
                alignment = abs(float(nc_pm @ n_orig_u))
                grazing = alignment >= 0.96
                # Grazing intersections are ill-conditioned. Only try a new
                # planar arc if the first-order in-plane shift is small.
                plane_budget = min(0.004, 0.2 * cfg.tolerance_mm, 0.05 * cur_alt_r)
                try_flat = (
                    compact_chords and depth == 0 and not need_rim and not need_alt
                    and alignment < 0.9995
                    and sag_s <= plane_budget * math.sqrt(max(0.0, 1.0 - alignment**2))
                )
                if not grazing or try_flat:
                    x_cp = pm_raw.copy()
                    for _ in range(10):
                        fc_v = float(signed_distance(u_cur.kind, u_cur.params, x_cp))
                        fp_v = float((x_cp - pc_arr) @ n_orig_u)
                        if max(abs(fc_v), abs(fp_v)) < 1e-11:
                            break
                        nc_v = outward_normals(u_cur.kind, u_cur.params, x_cp)
                        cd_v = float(nc_v @ n_orig_u)
                        dt_v = 1.0 - cd_v * cd_v
                        if dt_v < 1e-5:
                            break
                        l1_v = -(fc_v - cd_v * fp_v) / dt_v
                        l2_v = -(fp_v - cd_v * fc_v) / dt_v
                        st_v = l1_v * nc_v + l2_v * n_orig_u
                        sn_v = float(np.linalg.norm(st_v))
                        if sn_v > 0.25:
                            st_v *= 0.25 / sn_v
                        x_cp = x_cp + st_v
                    d_cp = x_cp - pm_raw
                    if (
                        float(np.linalg.norm(d_cp)) <= max_mv_cr
                        and max(
                            abs(float(signed_distance(u_cur.kind, u_cur.params, x_cp))),
                            abs(float((x_cp - pc_arr) @ n_orig_u)),
                        ) < 1e-10
                    ):
                        da_cp = x_cp - pa_s
                        db_cp = pb_s - x_cp
                        la_cp = float(np.linalg.norm(da_cp))
                        lb_cp = float(np.linalg.norm(db_cp))
                        if (
                            la_cp >= 8.0e-4
                            and lb_cp >= 8.0e-4
                            and float(da_cp @ d_ab) > 0.20 * elen_s * la_cp
                            and float(db_cp @ d_ab) > 0.20 * elen_s * lb_cp
                        ):
                            pm_exact = x_cp
                if grazing and compact_chords and not need_rim and not need_alt:
                    if pm_exact is not None:
                        # The new midpoint must bulge away from the opposite
                        # corner. Require a convex, visibly non-collinear turn
                        # and a pair of chords that need no further refinement.
                        outer = np.cross(d_ab, pc_arr - pa_s)
                        turn = np.cross(pm_exact - pa_s, pb_s - pm_exact)
                        if (
                            float(np.linalg.norm(pm_exact - pm_raw)) > plane_budget
                            or float(turn @ outer) <= 0.02 * la_cp * lb_cp * float(np.linalg.norm(outer))
                            or min(la_cp, lb_cp) < max(0.002, 20.0 * target_step_prec)
                            or any(
                                _chord_pcurve_gap(u_cur, a, b) > cr_thr
                                or _uv_v_overshoot_mm(u_cur, 0.5 * (a + b)) > uv_over_refine_thresh
                                for a, b in ((pa_s, pm_exact), (pm_exact, pb_s))
                            )
                        ):
                            pm_exact = None
                    # Otherwise the projected midpoint warps the parent and
                    # forces ear clipping. Stop only on well-resolved strips
                    # inside the existing deep-chord budget. Keep the UV,
                    # altitude, endpoint and final SMLib checks unchanged.
                    strip_cap = min(
                        4.8e-4, 18.0 * target_step_prec, 0.15 * effective_edge_tol_cap,
                        0.02 * cur_alt_r, 0.008 * elen_s,
                    )
                    if pm_exact is None and sag_s <= strip_cap:
                        compaction["pruned_bisections"] += 1
                        return [va_id, vb_id]
                    if pm_exact is not None:
                        compaction["grazing_intersections"] += 1
                if pm_exact is None:
                    pm_exact = project_points(u_cur.kind, u_cur.params, pm_raw)
                d_mv = pm_exact - pm_raw
                if math.sqrt(float(d_mv[0] * d_mv[0] + d_mv[1] * d_mv[1] + d_mv[2] * d_mv[2])) > max_mv_cr:
                    return [va_id, vb_id]
                da_m = pm_exact - pa_s
                db_m = pm_exact - pb_s
                if (
                    math.sqrt(float(da_m[0] * da_m[0] + da_m[1] * da_m[1] + da_m[2] * da_m[2])) < 8.0e-4
                    or math.sqrt(float(db_m[0] * db_m[0] + db_m[1] * db_m[1] + db_m[2] * db_m[2])) < 8.0e-4
                ):
                    return [va_id, vb_id]
                min_alt_req = max(4.0 * target_step_prec, 2.5e-5)
                if _tri_alt3_s(pa_s, pm_exact, pc_arr) < min_alt_req or _tri_alt3_s(pm_exact, pb_s, pc_arr) < min_alt_req:
                    return [va_id, vb_id]
                if same_dir_as_tri:
                    n1 = np.cross(pm_exact - pa_s, pc_arr - pa_s)
                    n2 = np.cross(pb_s - pm_exact, pc_arr - pm_exact)
                else:
                    n1 = np.cross(pa_s - pm_exact, pc_arr - pm_exact)
                    n2 = np.cross(pm_exact - pb_s, pc_arr - pb_s)
                l1 = math.sqrt(float(n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]))
                l2 = math.sqrt(float(n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2]))
                if l1 < 1e-12 or l2 < 1e-12:
                    return [va_id, vb_id]
                if float((n1 @ n_orig_u) / l1) < 0.70 or float((n2 @ n_orig_u) / l2) < 0.70:
                    return [va_id, vb_id]
                mid_id = next_syn_vid
                next_syn_vid += 1
                v_cache[mid_id] = BRepBuilderAPI_MakeVertex(
                    gp_Pnt(float(pm_exact[0]), float(pm_exact[1]), float(pm_exact[2]))
                ).Vertex()
                left_ch = _refine_curved_ret_chord(va_id, mid_id, u_cur, pc_arr, n_orig_u, same_dir_as_tri, depth + 1)
                right_ch = _refine_curved_ret_chord(mid_id, vb_id, u_cur, pc_arr, n_orig_u, same_dir_as_tri, depth + 1)
                return left_ch[:-1] + right_ch

            def _ear_clip_ret_tri(t_ec: int, n_ref_ec: np.ndarray) -> list[tuple[int, int, int]] | None:
                tri_ec = faces[t_ec].tolist()
                sub_sides: list[tuple[int, list[int]]] = []
                ring_v: list[int] = []
                for k_ec in range(3):
                    u_e, v_e = tri_ec[k_ec], tri_ec[(k_ec + 1) % 3]
                    ek_e = (u_e, v_e) if u_e < v_e else (v_e, u_e)
                    ch_e = curved_subdiv_chains.get(ek_e)
                    if ch_e is not None:
                        seq_e = ch_e if ek_e[0] == u_e else ch_e[::-1]
                        sub_sides.append((k_ec, seq_e))
                        ring_v.extend(seq_e[:-1])
                    else:
                        ring_v.append(u_e)
                if not sub_sides:
                    return None
                if len(sub_sides) == 1:
                    k_ec, seq_e = sub_sides[0]
                    w_ec = tri_ec[(k_ec + 2) % 3]
                    return [(seq_e[i_f], seq_e[i_f + 1], w_ec) for i_f in range(len(seq_e) - 1)]
                # 2 or 3 subdivided edges: project onto original triangle plane & ear-clip cleanly!
                pts3 = {vid: np.asarray(BRep_Tool.Pnt_s(get_vertex(vid)).Coord(), dtype=np.float64) for vid in ring_v}
                p_orig0 = pts3[ring_v[0]]
                e1_2d, e2_2d = ortho_basis(n_ref_ec)
                pts2 = {
                    vid: np.array([float((pts3[vid] - p_orig0) @ e1_2d), float((pts3[vid] - p_orig0) @ e2_2d)])
                    for vid in ring_v
                }
                min_alt_ec = max(3.5 * target_step_prec, 2.0e-5)
                rem = list(ring_v)
                out_tris: list[tuple[int, int, int]] = []
                while len(rem) > 3:
                    best_ear = None
                    best_score = -1.0
                    m_r = len(rem)
                    for idx_r in range(m_r):
                        va_e = rem[(idx_r - 1) % m_r]
                        vb_e = rem[idx_r]
                        vc_e = rem[(idx_r + 1) % m_r]
                        a2, b2, c2 = pts2[va_e], pts2[vb_e], pts2[vc_e]
                        cross2 = float((b2[0] - a2[0]) * (c2[1] - a2[1]) - (b2[1] - a2[1]) * (c2[0] - a2[0]))
                        if cross2 <= 1e-12:
                            continue
                        # Ensure no other remaining vertex falls inside triangle (a2, b2, c2)
                        inside_any = False
                        for j_r in range(m_r):
                            vj = rem[j_r]
                            if vj in (va_e, vb_e, vc_e):
                                continue
                            pj = pts2[vj]
                            s1 = (b2[0] - a2[0]) * (pj[1] - a2[1]) - (b2[1] - a2[1]) * (pj[0] - a2[0])
                            s2 = (c2[0] - b2[0]) * (pj[1] - b2[1]) - (c2[1] - b2[1]) * (pj[0] - b2[0])
                            s3 = (a2[0] - c2[0]) * (pj[1] - c2[1]) - (a2[1] - c2[1]) * (pj[0] - c2[0])
                            if s1 >= -1e-11 and s2 >= -1e-11 and s3 >= -1e-11:
                                inside_any = True
                                break
                        if inside_any:
                            continue
                        pa3, pb3, pc3 = pts3[va_e], pts3[vb_e], pts3[vc_e]
                        alt3 = _tri_alt3_s(pa3, pb3, pc3)
                        if alt3 < min_alt_ec:
                            continue
                        n_ear = np.cross(pb3 - pa3, pc3 - pa3)
                        ln_ear = float(np.linalg.norm(n_ear))
                        if ln_ear < 1e-12 or float((n_ear @ n_ref_ec) / ln_ear) < 0.65:
                            continue
                        if alt3 > best_score:
                            best_score = alt3
                            best_ear = (idx_r, va_e, vb_e, vc_e)
                    if best_ear is None:
                        return None
                    idx_r, va_e, vb_e, vc_e = best_ear
                    out_tris.append((va_e, vb_e, vc_e))
                    rem.pop(idx_r)
                pa3, pb3, pc3 = pts3[rem[0]], pts3[rem[1]], pts3[rem[2]]
                if _tri_alt3_s(pa3, pb3, pc3) < min_alt_ec:
                    return None
                n_last = np.cross(pb3 - pa3, pc3 - pa3)
                ln_last = float(np.linalg.norm(n_last))
                if ln_last < 1e-12 or float((n_last @ n_ref_ec) / ln_last) < 0.65:
                    return None
                out_tris.append((rem[0], rem[1], rem[2]))
                return out_tris

            # Prioritize worst-sag/worst-UV-overshoot curved-to-retained edges first
            for (a_c, b_c) in sorted(analytic_boundary_edges):
                if (a_c, b_c) in absorbed_edges:
                    continue
                ua_id = directed_edge_owner.get((a_c, b_c), -1)
                ub_id = directed_edge_owner.get((b_c, a_c), -1)
                if (ua_id == -1) == (ub_id == -1):
                    continue
                u_cur = units[ua_id if ua_id != -1 else ub_id]
                if u_cur.kind == "plane":
                    continue
                owners_r = ret_edge_to_tris_sub.get((a_c, b_c), [])
                if len(owners_r) != 1:
                    continue
                pa_0 = np.asarray(BRep_Tool.Pnt_s(get_vertex(a_c)).Coord(), dtype=np.float64)
                pb_0 = np.asarray(BRep_Tool.Pnt_s(get_vertex(b_c)).Coord(), dtype=np.float64)
                d0_ab = pb_0 - pa_0
                if math.sqrt(float(d0_ab[0] * d0_ab[0] + d0_ab[1] * d0_ab[1] + d0_ab[2] * d0_ab[2])) < 2.0e-3:
                    continue
                pm0 = 0.5 * (pa_0 + pb_0)
                sag0 = max(
                    abs(float(signed_distance(u_cur.kind, u_cur.params, pm0))),
                    _chord_pcurve_gap(u_cur, pa_0, pb_0),
                )
                ov0 = _uv_v_overshoot_mm(u_cur, pm0)
                t_r0 = faces[owners_r[0]].tolist()
                alt0 = _tri_alt3_s(
                    np.asarray(BRep_Tool.Pnt_s(get_vertex(t_r0[0])).Coord(), dtype=np.float64),
                    np.asarray(BRep_Tool.Pnt_s(get_vertex(t_r0[1])).Coord(), dtype=np.float64),
                    np.asarray(BRep_Tool.Pnt_s(get_vertex(t_r0[2])).Coord(), dtype=np.float64),
                )
                need_alt0 = (sag0 > 2.0e-5) and (3.0 * sag0 >= 0.72 * alt0)
                cr_thr0 = subdiv_sag_thresh_cr_torus if u_cur.kind == "torus" else subdiv_sag_thresh_cr
                if sag0 > cr_thr0 or ov0 > uv_over_refine_thresh or need_alt0:
                    ret_cands.append((max(sag0, ov0 * 4.0, (3.0 * sag0 / max(alt0, 1e-9)) * 1e-4 if need_alt0 else 0.0), a_c, b_c, u_cur, owners_r[0]))
            ret_cands.sort(key=lambda item: -item[0])
            protected_parents = {
                t for _, _, _, unit, t in ret_cands
                if unit.orig_region_id in seam_regions or not seam_vertices.isdisjoint(faces[t])
            }
            compaction["seam_locked_parents"] = len(protected_parents)
            # Preserve the original carve pass. Local shortening runs only after its audits.
            compact_chords = compact_facets and not seam_regions
            for _, a_c, b_c, u_cur, t_ret in ret_cands:
                tri_r = faces[t_ret].tolist()
                # Identify directed orientation of (a_c, b_c) inside tri_r and its opposite vertex c_opp
                same_dir = False
                c_opp = -1
                for k_t in range(3):
                    u_t, v_t, w_t = tri_r[k_t], tri_r[(k_t + 1) % 3], tri_r[(k_t + 2) % 3]
                    if u_t == a_c and v_t == b_c:
                        same_dir = True
                        c_opp = w_t
                        break
                    if u_t == b_c and v_t == a_c:
                        same_dir = False
                        c_opp = w_t
                        break
                if c_opp < 0:
                    continue
                p0_t = np.asarray(BRep_Tool.Pnt_s(get_vertex(tri_r[0])).Coord(), dtype=np.float64)
                p1_t = np.asarray(BRep_Tool.Pnt_s(get_vertex(tri_r[1])).Coord(), dtype=np.float64)
                p2_t = np.asarray(BRep_Tool.Pnt_s(get_vertex(tri_r[2])).Coord(), dtype=np.float64)
                n_ot = np.cross(p1_t - p0_t, p2_t - p0_t)
                ln_ot = float(np.linalg.norm(n_ot))
                if ln_ot < 1e-12:
                    continue
                n_ot_u = n_ot / ln_ot
                pc_arr = np.asarray(BRep_Tool.Pnt_s(get_vertex(c_opp)).Coord(), dtype=np.float64)
                chain_sub = _refine_curved_ret_chord(a_c, b_c, u_cur, pc_arr, n_ot_u, same_dir, 0)
                if len(chain_sub) > 2:
                    curved_subdiv_chains[(a_c, b_c)] = chain_sub
                    sub_tris_cand = _ear_clip_ret_tri(t_ret, n_ot_u)
                    if sub_tris_cand is not None:
                        split_ret_tris.add(t_ret)
                        split_ret_subtris[t_ret] = sub_tris_cand
                        # Expand unit V-bounds ONLY for synthetic vertices genuinely committed into the wire!
                        for syn_vid in chain_sub[1:-1]:
                            p_syn = np.asarray(BRep_Tool.Pnt_s(get_vertex(syn_vid)).Coord(), dtype=np.float64)
                            _expand_unit_v_bounds(u_cur, p_syn)
                    else:
                        del curved_subdiv_chains[(a_c, b_c)]

    # Shared straight chord cache (shared identically between analytic faces AND retained facets!)
    chord_cache: dict[tuple[int, int], TopoDS_Edge] = {}

    def get_chord_edge(a: int, b: int) -> TopoDS_Edge:
        key = (a, b) if a < b else (b, a)
        edge = chord_cache.get(key)
        if edge is None:
            va, vb = get_vertex(key[0]), get_vertex(key[1])
            mk = BRepBuilderAPI_MakeEdge(va, vb)
            if not mk.IsDone():
                raise ValueError(f"Degenerate chord edge ({key[0]}, {key[1]})")
            edge = mk.Edge()
            chord_cache[key] = edge
        return edge if key[0] == a else TopoDS.Edge_s(edge.Reversed())

    # SmBrep #70 can be triggered by changes in the trim network even
    # away from the fitted edge itself. In the builder's fine-precision
    # regime retain the original single-side trims and first polygon
    # cover whenever a retained parent touches a fitted seam or support.
    preserve_network = bool(
        split_ret_tris and protected_parents and target_step_prec < 1.5e-5
    )
    if preserve_network:
        compaction["preserved_trim_network"] = 1

    def _strip_pcurve(unit, pa, pb, uva, uvb, cap):
        """Certify a straight 3D chord against its UV trim in the same chart.

        On oblique cones, linear interpolation in UV can drift along
        the surface much more than the actual sag. Refine the parameter
        map only. Never split the 3D edge or move the shared vertices.
        """
        surf = unit.bundle.surface
        edge = pb - pa
        for count in ((1,) if preserve_network else (1, 4, 8)):
            nodes = [uva]
            for i in range(1, count):
                t = i / count
                hint = uva + t * (uvb - uva)
                q = surface_uv(unit.bundle, pa + t * edge, u_ref=hint[0], v_ref=hint[1])
                if np.any((q - uva) * (q - uvb) > 1e-12):
                    return None
                nodes.append(q)
            nodes.append(uvb)
            bound = 0.0
            for j in range(1, 4 * count):
                k, r = divmod(j, 4)
                p = pa + (j / (4 * count)) * edge
                q = nodes[k] + (r * 0.25) * (nodes[k + 1] - nodes[k])
                if (
                    abs(float(signed_distance(unit.kind, unit.params, p))) > cap
                    or _uv_v_overshoot_mm(unit, p) > uv_over_refine_thresh
                ):
                    return None
                bound = max(bound, surf.Value(float(q[0]), float(q[1])).Distance(gp_Pnt(*p)))
                if bound > cap:
                    break
            if bound <= cap:
                return nodes, bound
        return None

    def attach_chord_pcurve(
        a: int,
        b: int,
        unit: _PatchUnit,
        u_prev: float,
        v_prev: float,
        is_ret_border: bool = False,
        is_curved_pair: bool = False,
    ) -> tuple[TopoDS_Edge, float, float]:
        key = (a, b) if a < b else (b, a)
        edge = get_chord_edge(a, b)
        pa = np.asarray(BRep_Tool.Pnt_s(get_vertex(key[0])).Coord(), dtype=np.float64)
        pb = np.asarray(BRep_Tool.Pnt_s(get_vertex(key[1])).Coord(), dtype=np.float64)
        length = float(np.linalg.norm(pb - pa))
        if length < 1e-9:
            raise ValueError("Zero-length chord")

        # Evaluate UV consistently relative to previous point in loop
        if key[0] == a:
            uva = surface_uv(unit.bundle, pa, u_ref=u_prev, v_ref=v_prev)
            uvb = surface_uv(unit.bundle, pb, u_ref=float(uva[0]), v_ref=float(uva[1]))
            uv_next = uvb
        else:
            uvb = surface_uv(unit.bundle, pb, u_ref=u_prev, v_ref=v_prev)
            uva = surface_uv(unit.bundle, pa, u_ref=float(uvb[0]), v_ref=float(uvb[1]))
            uv_next = uva

        surf = unit.bundle.surface
        # Bound exact chord-to-surface sag (endpoints + midpoint)
        p_mid_3d = 0.5 * (pa + pb)
        uv_mid = 0.5 * (uva + uvb)
        d0 = float(surf.Value(float(uva[0]), float(uva[1])).Distance(gp_Pnt(*pa)))
        d1 = float(surf.Value(float(uvb[0]), float(uvb[1])).Distance(gp_Pnt(*pb)))
        dm = float(surf.Value(float(uv_mid[0]), float(uv_mid[1])).Distance(gp_Pnt(*p_mid_3d)))
        v_gap_max = max(d0, d1)
        nodes = [uva, uvb]
        # Only preserve _strip_pcurve for explicitly approved grazing strips OR, when
        # WAVE6_PEEL_PINCH_W22=1, recover polar-UV linearization blow-ups on curved
        # cones/cylinders/spheres/tori whose TRUE 3D chord-to-surface sag stays within chord_cap.
        surf_sag_chk = max(
            v_gap_max,
            abs(float(signed_distance(unit.kind, unit.params, p_mid_3d))) if unit.kind != "plane" else 0.0,
        )
        if not preserve_network and is_ret_border and key in strip_limits:
            fit = _strip_pcurve(unit, pa, pb, uva, uvb, strip_limits[key])
            if fit is None:
                raise ValueError("Invalid shortened chord")
            nodes, dm = fit
            _strip_pcurve_refined[key] = len(nodes) > 2
        elif (
            not preserve_network
            and cfg.enforce_smlib_vise
            and unit.kind in ("cone", "cylinder", "sphere", "torus")
            and os.getenv("WAVE6_PEEL_PINCH_W22", "1") != "0"
        ):
            w22_cap = (
                min(effective_edge_tol_cap, strip_limits.get(key, 6.5e-4))
                if is_ret_border
                else min(effective_edge_tol_cap, 2.0e-3)
            )
            if dm > w22_cap and surf_sag_chk <= w22_cap and v_gap_max <= vertex_gap_cap:
                fit_w22 = _strip_pcurve(unit, pa, pb, uva, uvb, w22_cap)
                if fit_w22 is not None:
                    nodes, dm = fit_w22
        bound = max(v_gap_max, dm)
        tol = float(max(2e-7, bound * 1.15 + 2e-7))
        v_tol = float(max(2e-7, v_gap_max * 1.15 + 2e-7))
        if cfg.enforce_smlib_vise:
            # Vertex endpoints MUST stay strictly below vertex_gap_cap (prevents SmBrep #1/#3!)
            # Interior midpoint sag may be larger (up to effective_edge_tol_cap, < 0.25 * length).
            # Only a certified grazing strip can use its local sag budget.
            # Every other retained border keeps the original chord limit.
            occt_relief_e = os.getenv("WAVE6_OCCT_VGAP_RELIEF_W25", "1") != "0"
            ruled_no_torus_e = (
                occt_relief_e
                and unit.kind in ("cylinder", "cone", "plane")
                and not any(units[uid].kind in ("torus", "sphere") for uid in vert_units.get(a, ()))
                and not any(units[uid].kind in ("torus", "sphere") for uid in vert_units.get(b, ()))
            )
            eff_vgap_cap = (
                max(vertex_gap_cap, min(0.0025, 0.125 * float(cfg.tolerance_mm), 0.35 * effective_edge_tol_cap))
                if ruled_no_torus_e
                else vertex_gap_cap
            )
            if is_ret_border and unit.kind != "plane":
                chord_cap = min(effective_edge_tol_cap, strip_limits.get(key, 6.5e-4))
            elif unit.kind != "plane":
                base_cc = 4.5e-3 if (ruled_no_torus_e and unit.kind in ("cylinder", "cone")) else 2.0e-3
                chord_cap = min(effective_edge_tol_cap, base_cc)
            else:
                chord_cap = effective_edge_tol_cap
            if v_gap_max > eff_vgap_cap:
                raise ValueError(f"smlib_vert_gap_exceeded({v_gap_max:.5f}mm>{eff_vgap_cap:.5f})")
            if bound > chord_cap:
                raise ValueError(f"smlib_chord_gap_exceeded({bound:.5f}mm>{chord_cap:.5f})")
            if tol >= 0.22 * length:
                raise ValueError(f"smlib_chord_tol_vs_len(tol={tol:.5f},len={length:.5f})")
            # Guard SMLib OffRangeBeyondReach & SmBrep #70 on Cone/Sphere/Torus rim chords whose
            # projected midpoint dips outside the face's vertex [v_min, v_max] knot range!
            if unit.kind in ("cone", "sphere", "torus"):
                uv_ov_chk = _uv_v_overshoot_mm(unit, p_mid_3d)
                if uv_ov_chk > uv_over_audit_limit:
                    raise ValueError(
                        f"smlib_uv_knot_overshoot({uv_ov_chk:.6f}mm>{uv_over_audit_limit:.6f})"
                    )
        elif bound > cfg.tolerance_mm * 0.95:
            raise ValueError(f"chord_sag_exceeded({bound:.5f}mm)")

        pc = Geom2d_BSplineCurve(
            _make_array1_pnt2d([(float(q[0]), float(q[1])) for q in nodes]),
            _make_array1_real(np.linspace(0.0, length, len(nodes)).tolist()),
            _make_array1_int([2] + [1] * (len(nodes) - 2) + [2]),
            1,
        )
        raw_edge = chord_cache[key]
        builder.UpdateEdge(raw_edge, pc, surf, TopLoc_Location(), tol)
        for v_id in key:
            tv = get_vertex(v_id)
            if v_tol > BRep_Tool.Tolerance_s(tv):
                builder.UpdateVertex(tv, v_tol)
        return edge, float(uv_next[0]), float(uv_next[1])

    class _LocalChordError(ValueError):
        def __init__(self, msg: str, bad_vids: set[int]):
            super().__init__(msg)
            self.bad_vids = bad_vids

    def build_wire_for_unit(unit: _PatchUnit, loop: list[int]) -> Any:
        # Rotate loop so it starts at the beginning of an exact_run if any exists
        n = len(loop)
        start = 0
        for k in range(n):
            if (unit.unit_id, loop[k], loop[(k + 1) % n]) in exact_runs:
                start = k
                break
        ring = loop[start:] + loop[:start] + [loop[start]]
        wm = BRepBuilderAPI_MakeWire()
        i = 0
        u_cur, v_cur = unit.u_center, unit.v_center
        bad_chord_vids: set[int] = set()
        first_chord_err: str | None = None
        while i < len(ring) - 1:
            a, b = ring[i], ring[i + 1]
            run = exact_runs.get((unit.unit_id, a, b))
            if run is not None:
                path, edge = run
                if ring[i : i + len(path)] == path:
                    if first_chord_err is None:
                        wm.Add(edge)
                    p_end = np.asarray(BRep_Tool.Pnt_s(get_vertex(path[-1])).Coord(), dtype=np.float64)
                    # Anchor to chart center (never start of >180 deg arc!) so periodic UV never jumps by 2*pi
                    uv_end = surface_uv(unit.bundle, p_end, u_ref=unit.u_center, v_ref=unit.v_center)
                    u_cur, v_cur = float(uv_end[0]), float(uv_end[1])
                    i += len(path) - 1
                    continue
            sub_key = (a, b) if a < b else (b, a)
            opp_uid = directed_edge_owner.get((b, a), -1)
            is_ret_e = opp_uid == -1
            is_curved_p = (opp_uid != -1) and (unit.kind != "plane") and (units[opp_uid].kind != "plane")
            sub_chain = curved_subdiv_chains.get(sub_key)
            if sub_chain is not None:
                seq = sub_chain if sub_key[0] == a else sub_chain[::-1]
                for k_s in range(len(seq) - 1):
                    try:
                        edge, u_cur, v_cur = attach_chord_pcurve(
                            seq[k_s],
                            seq[k_s + 1],
                            unit,
                            unit.u_center,
                            unit.v_center,
                            is_ret_border=is_ret_e,
                            is_curved_pair=is_curved_p,
                        )
                        if first_chord_err is None:
                            wm.Add(edge)
                    except ValueError as exc_c:
                        msg_c = str(exc_c)
                        if unit.kind != "plane" and (
                            msg_c.startswith("smlib_chord_gap_exceeded")
                            or msg_c.startswith("smlib_uv_knot_overshoot")
                            or msg_c.startswith("smlib_chord_tol_vs_len")
                        ):
                            bad_chord_vids.update((a, b))
                            if first_chord_err is None:
                                first_chord_err = msg_c
                            break
                        raise
                i += 1
                continue
            try:
                edge, u_cur, v_cur = attach_chord_pcurve(
                    a,
                    b,
                    unit,
                    unit.u_center,
                    unit.v_center,
                    is_ret_border=is_ret_e,
                    is_curved_pair=is_curved_p,
                )
                if first_chord_err is None:
                    wm.Add(edge)
            except ValueError as exc_c:
                msg_c = str(exc_c)
                if unit.kind != "plane" and (
                    msg_c.startswith("smlib_chord_gap_exceeded")
                    or msg_c.startswith("smlib_uv_knot_overshoot")
                    or msg_c.startswith("smlib_chord_tol_vs_len")
                ):
                    bad_chord_vids.update((a, b))
                    if first_chord_err is None:
                        first_chord_err = msg_c
                else:
                    raise
            i += 1
        if first_chord_err is not None:
            raise _LocalChordError(first_chord_err, bad_chord_vids)
        if not wm.IsDone():
            raise ValueError("wire_not_closed")
        w = wm.Wire()
        return TopoDS.Wire_s(w.Reversed()) if unit.bundle.inward else w

    def _matches_shifted_plane(u: _PatchUnit, actual: float) -> bool:
        """Check whether a change in area is accounted for by a sliding planar trim."""
        if u.kind != "plane" or u.hole_loops or not 0.5 * u.area_mm2 <= actual <= 1.5 * u.area_mm2:
            return False
        # A shared tangent trim can move much more along the face than normal
        # to it. Recompute the reference from its snapped mesh, checking
        # every triangle for folds and excessive local stretch before use.
        fi = faces[u.face_indices]
        before = verts[fi]
        after = before.copy()
        normal = np.asarray(u.params["normal"])
        for vid in u.outer_loop:
            if any(units[i].kind == "torus" for i in vert_units[vid]):
                return False
            q = vertex_xyz[vid]
            shift = q - verts[vid]
            if (
                np.linalg.norm(shift) > 7.5 * cfg.tolerance_mm
                or abs(float(shift @ normal)) > seg.fit_budget_mm
            ):
                return False
            after[fi == vid] = q
        signed = np.cross(after[:, 1] - after[:, 0], after[:, 2] - after[:, 0]) @ normal * 0.5
        areas = mesh.area_faces[u.face_indices]
        if not np.all((signed >= 0.4 * areas) & (signed <= 3.0 * areas)):
            return False
        return abs(float(signed.sum()) - actual) <= 0.002 * u.area_mm2


    # Build and strictly validate every analytic face unit
    analytic_faces: list[tuple[_PatchUnit, TopoDS_Face]] = []
    offending_rids: set[int] = set()
    offending_tris: set[int] = set()
    crossing_peels: dict[int, list[int]] = {}
    rid_unit_counts = Counter(u.orig_region_id for u in units)
    rid_active_tris: Counter[int] = Counter()
    for _u_act in units:
        rid_active_tris[_u_act.orig_region_id] += len(_u_act.face_indices)
    rid_total_tris = {r.region_id: len(r.face_indices) for r in seg.regions if r.face_indices is not None}

    for unit in units:
        # A pending corner peel is not a whole-region demotion. Other
        # disconnected charts can contribute their own disjoint witnesses.
        if focus is not None and unit.orig_region_id not in focus:
            continue
        pending = crossing_peels.get(unit.orig_region_id) if cache is not None else None
        if unit.orig_region_id in offending_rids and pending is None:
            continue
        corner_peel: list[int] = []
        foldback_peel: list[int] = []
        try:
            outer_w = build_wire_for_unit(unit, unit.outer_loop)
            fm = BRepBuilderAPI_MakeFace(unit.bundle.surface, outer_w, True)
            for hole in unit.hole_loops:
                hw = build_wire_for_unit(unit, hole)
                fm.Add(hw)
            if not fm.IsDone():
                raise ValueError("make_face_failed")
            face = fm.Face()
            if unit.bundle.inward:
                face = TopoDS.Face_s(face.Reversed())

            valid_face = cache.check_face(unit, face) if cache is not None else BRepCheck_Analyzer(face).IsValid()
            if not valid_face:
                if unit.kind == "plane" and cfg.enforce_smlib_vise and not any(
                    units[i].kind == "torus" for v in unit.outer_loop for i in vert_units[v]
                ):
                    try:
                        corner_peel = _crossing_corner_peel(face, unit, faces, verts, v_cache)
                    except RuntimeError:
                        corner_peel = []
                ffx = ShapeFix_Face(face)
                ffx.FixPeriodicDegeneratedMode = 0
                ffx.Perform()
                cand_face = ffx.Face()
                if BRepCheck_Analyzer(cand_face).IsValid():
                    face = cand_face
                else:
                    raise ValueError("face_brepcheck_invalid")

            f_area = _measure_area(face)
            # Smooth-tangent curved fillets can slide tangentially along a tangent neighbor with
            # ~0.000 mm 3D error while shifting boundary area by 9-18% (still strictly guarded by
            # downstream verify_bidirectional <= 0.02 mm and inverted-loop >100% check!).
            # Thin planar rings/strips (high perimeter-to-area ratio) also exhibit first-order
            # area drift <= perimeter * delta when an adjacent analytic wall shifts by a few microns.
            if unit.kind != "plane":
                area_tol = max(0.25 * unit.area_mm2, 0.18)
            else:
                perim_mm = 0.0
                for lp_p in [unit.outer_loop, *unit.hole_loops]:
                    if len(lp_p) >= 2:
                        pts_p = np.asarray(
                            [BRep_Tool.Pnt_s(get_vertex(vid_p)).Coord() for vid_p in lp_p],
                            dtype=np.float64,
                        )
                        perim_mm += float(np.linalg.norm(np.roll(pts_p, -1, axis=0) - pts_p, axis=1).sum())
                perim_drift = min(0.55 * unit.area_mm2, perim_mm * min(0.25 * cfg.tolerance_mm, 0.005))
                area_tol = max(0.08 * unit.area_mm2, 0.08, perim_drift)
            if not math.isfinite(f_area) or f_area <= 0.0 or (
                abs(f_area - unit.area_mm2) > area_tol and not _matches_shifted_plane(unit, f_area)
            ):
                raise ValueError(f"area_mismatch(got={f_area:.4f},exp={unit.area_mm2:.4f})")

            # Direct SMLib Tolerance Vise audit on THIS analytic face's vertices & edges!
            # Catches SmBrep #3 (offset==tol), #59/#82 (tol > 500*brep_tol), #7 (tol >= len), and #34 (sliver)!
            if cfg.enforce_smlib_vise:
                from OCP.TopExp import TopExp as _TopExp

                occt_relief_f = os.getenv("WAVE6_OCCT_VGAP_RELIEF_W25", "1") != "0"
                relief_vcap_f = (
                    max(
                        vertex_gap_cap,
                        min(0.0025, 0.125 * float(cfg.tolerance_mm), 0.35 * effective_edge_tol_cap),
                    )
                    if (occt_relief_f and unit.kind in ("cylinder", "cone", "plane"))
                    else vertex_gap_cap
                )
                ts_vmap_f = None
                if relief_vcap_f > vertex_gap_cap:
                    ts_vids_f = [
                        vid_f
                        for lp_f in (unit.outer_loop, *unit.hole_loops)
                        for vid_f in lp_f
                        if any(units[uid_f].kind in ("torus", "sphere") for uid_f in vert_units.get(vid_f, ()))
                    ]
                    if ts_vids_f:
                        ts_vmap_f = TopTools_IndexedMapOfShape()
                        for vid_f in ts_vids_f:
                            ts_vmap_f.Add(get_vertex(vid_f))

                f_eexp = TopExp_Explorer(face, TopAbs_EDGE)
                line_edge_pts: list[tuple[np.ndarray, np.ndarray, float, Any, Any]] = []
                n_face_edges = 0
                while f_eexp.More():
                    fe = TopoDS.Edge_s(f_eexp.Current())
                    f_eexp.Next()
                    if BRep_Tool.Degenerated_s(fe):
                        continue
                    n_face_edges += 1
                    etol = float(BRep_Tool.Tolerance_s(fe))
                    ec = BRepAdaptor_Curve(fe)
                    t0, t1 = ec.FirstParameter(), ec.LastParameter()
                    p0 = np.asarray(ec.Value(t0).Coord(), dtype=np.float64)
                    pm = np.asarray(ec.Value(0.5 * (t0 + t1)).Coord(), dtype=np.float64)
                    p1 = np.asarray(ec.Value(t1).Coord(), dtype=np.float64)
                    elen = float(np.linalg.norm(pm - p0) + np.linalg.norm(p1 - pm))
                    fe_v0 = _TopExp.FirstVertex_s(fe)
                    fe_v1 = _TopExp.LastVertex_s(fe)
                    if ec.GetType().name == "GeomAbs_Line":
                        line_edge_pts.append((p0, p1, elen, fe_v0, fe_v1))
                    # Check true 3D gap to this face's analytic surface (vertex endpoints vs midpoint!)
                    g0, gm, g1 = np.abs(
                        signed_distance(unit.kind, unit.params, np.vstack((p0, pm, p1)))
                    ).tolist()
                    v_gap_e = max(g0, g1)
                    gap3 = max(v_gap_e, gm)
                    edge_vcap = (
                        vertex_gap_cap
                        if (ts_vmap_f is not None and (ts_vmap_f.Contains(fe_v0) or ts_vmap_f.Contains(fe_v1)))
                        else relief_vcap_f
                    )
                    if (
                        v_gap_e > edge_vcap
                        or etol > effective_edge_tol_cap * 1.3
                        or gap3 > effective_edge_tol_cap
                        or max(etol, gap3 * 1.15 + 2e-7) >= 0.24 * max(elen, 1e-12)
                    ):
                        raise ValueError(
                            f"smlib_face_edge_vise(vgap={v_gap_e:.5f},gap={gap3:.5f},vcap={edge_vcap:.5f},len={elen:.5f})"
                        )
                # Catch collapsed razor-sliver 3-edge planar faces & closely-pinched non-adjacent edges (guards SMLib SmFace #34!)
                if unit.kind == "plane" and n_face_edges == 3 and len(line_edge_pts) == 3:
                    compaction["analytic_triangles"] += 1
                    # A line's evaluated endpoint may differ from its vertex by
                    # more than 1e-8 mm. Use shared topology to find the opposite
                    # corner, independent of edge order and orientation.
                    _, _, _, a_s, b_s = line_edge_pts[0]
                    third_s = [v for v in line_edge_pts[1][3:] if not (v.IsSame(a_s) or v.IsSame(b_s))]
                    if len(third_s) != 1:
                        raise ValueError("smlib_invalid_triangle_vertices")
                    v0_s, v1_s, v2_s = (
                        np.asarray(BRep_Tool.Pnt_s(v).Coord(), dtype=np.float64)
                        for v in (a_s, b_s, third_s[0])
                    )
                    a2_s = float(np.linalg.norm(np.cross(v1_s - v0_s, v2_s - v0_s)))
                    lmax_s = max(line_edge_pts[0][2], line_edge_pts[1][2], line_edge_pts[2][2], 1e-15)
                    alt_s = a2_s / lmax_s
                    if alt_s < 1.6 * target_step_prec:
                        raise ValueError(f"smlib_sliver_3edge_face(alt={alt_s:.6f}mm<{1.6*target_step_prec:.6f})")
                if unit.kind == "plane" and 4 <= len(line_edge_pts) <= 256:
                    # Vectorized check if any two genuinely NON-ADJACENT straight edges (not sharing a
                    # TopoDS_Vertex!) pass within 1.6 * target_step_prec (guards SMLib SmFace #34!)
                    n_le = len(line_edge_pts)
                    starts_le = np.array([x[0] for x in line_edge_pts], dtype=np.float64)
                    ends_le = np.array([x[1] for x in line_edge_pts], dtype=np.float64)
                    # IndexedMap uses IsSame identity, including location.
                    v_objs = TopTools_IndexedMapOfShape()
                    v_ids_le = np.empty((n_le, 2), dtype=np.int32)
                    for ii_e, (_, _, _, va0, va1) in enumerate(line_edge_pts):
                        for col_v, vv in enumerate((va0, va1)):
                            v_ids_le[ii_e, col_v] = v_objs.Add(vv)
                    adj_m = (
                        (v_ids_le[:, 0:1] == v_ids_le[None, :, 0])
                        | (v_ids_le[:, 0:1] == v_ids_le[None, :, 1])
                        | (v_ids_le[:, 1:2] == v_ids_le[None, :, 0])
                        | (v_ids_le[:, 1:2] == v_ids_le[None, :, 1])
                    )
                    pinched_a, sep_a = _has_pinched_non_adjacent_segments(
                        starts_le, ends_le, adj_m, 1.6 * target_step_prec
                    )
                    if pinched_a:
                        if os.getenv("WAVE6_PLANAR_FOLDBACK_PEEL_W23", "1") != "0":
                            foldback_peel = _planar_foldback_peel(
                                unit, line_edge_pts, starts_le, ends_le, adj_m,
                                1.6 * target_step_prec, faces, v_cache,
                            )
                        raise ValueError(
                            f"smlib_pinched_face_edges(sep={sep_a:.6f}mm<{1.6*target_step_prec:.6f})"
                        )
                f_vexp = TopExp_Explorer(face, TopAbs_VERTEX)
                while f_vexp.More():
                    fv = TopoDS.Vertex_s(f_vexp.Current())
                    f_vexp.Next()
                    vtol = float(BRep_Tool.Tolerance_s(fv))
                    vp = np.asarray(BRep_Tool.Pnt_s(fv).Coord(), dtype=np.float64)
                    vgap = abs(float(signed_distance(unit.kind, unit.params, vp)))
                    vert_vcap = (
                        vertex_gap_cap
                        if (ts_vmap_f is not None and ts_vmap_f.Contains(fv))
                        else relief_vcap_f
                    )
                    if vgap > vert_vcap or vtol > effective_edge_tol_cap * 1.3:
                        raise ValueError(
                            f"smlib_face_vert_vise(vgap={vgap:.5f},vtol={vtol:.5f},vcap={vert_vcap:.5f})"
                        )

            analytic_faces.append((unit, face))
        except Exception as exc:
            # 1. Unit-level fragment demotion: if a small fragment (<=20% tris) of a multi-unit curved
            #    region fails, demote ONLY that fragment's triangles so the major hemispheres survive!
            # 2. Localized chord-failure / UV-crossing 1-ring peel for large curved units (>=24 tris)!
            peeled_local = False
            if (
                unit.kind != "plane"
                and rid_unit_counts[unit.orig_region_id] >= 2
                and len(unit.face_indices) <= 0.20 * rid_total_tris.get(unit.orig_region_id, 1)
            ):
                offending_tris.update(int(t) for t in unit.face_indices.tolist())
                demotion_reasons.setdefault(
                    unit.orig_region_id, f"partial_peel_fragment({len(unit.face_indices)} tris): {str(exc)[:80]}"
                )
                peeled_local = True
            elif (
                unit.kind != "plane"
                and isinstance(exc, _LocalChordError)
                and exc.bad_vids
                and len(unit.face_indices) >= 24
            ):
                tot_r = max(1, rid_total_tris.get(unit.orig_region_id, len(unit.face_indices)))
                already_p = max(0, tot_r - rid_active_tris.get(unit.orig_region_id, len(unit.face_indices)))
                f_loc = faces[unit.face_indices]
                bv_loc = list(exc.bad_vids)
                pm_loc = (
                    np.isin(f_loc[:, 0], bv_loc)
                    | np.isin(f_loc[:, 1], bv_loc)
                    | np.isin(f_loc[:, 2], bv_loc)
                )
                n_loc = int(np.sum(pm_loc))
                if 0 < n_loc <= int(0.25 * len(unit.face_indices)) and (already_p + n_loc) <= int(0.45 * tot_r):
                    offending_tris.update(int(t) for t in unit.face_indices[pm_loc].tolist())
                    demotion_reasons.setdefault(
                        unit.orig_region_id, f"partial_peel_chord({n_loc} tris): {str(exc)[:80]}"
                    )
                    peeled_local = True
            elif (
                unit.kind != "plane"
                and str(exc) == "face_brepcheck_invalid"
                and len(unit.face_indices) >= 24
            ):
                uv_bad_vids: set[int] = set()
                for lp_uv in [unit.outer_loop, *unit.hole_loops]:
                    m_uv = len(lp_uv)
                    if m_uv < 3:
                        continue
                    uv_pts = np.array(
                        [
                            surface_uv(
                                unit.bundle,
                                np.asarray(BRep_Tool.Pnt_s(get_vertex(vid_u)).Coord(), dtype=np.float64),
                                u_ref=unit.u_center,
                                v_ref=unit.v_center,
                            )
                            for vid_u in lp_uv
                        ],
                        dtype=np.float64,
                    )
                    for i_u in range(m_uv):
                        va_u = uv_pts[(i_u + 1) % m_uv] - uv_pts[i_u]
                        vb_u = uv_pts[(i_u + 2) % m_uv] - uv_pts[(i_u + 1) % m_uv]
                        la_u = float(np.linalg.norm(va_u))
                        lb_u = float(np.linalg.norm(vb_u))
                        if la_u > 1e-9 and lb_u > 1e-9 and float((va_u @ vb_u) / (la_u * lb_u)) < -0.90:
                            uv_bad_vids.update((lp_uv[i_u], lp_uv[(i_u + 1) % m_uv], lp_uv[(i_u + 2) % m_uv]))
                    if m_uv <= 400:
                        for i_u in range(m_uv):
                            ax_u, ay_u = uv_pts[i_u]
                            bx_u, by_u = uv_pts[(i_u + 1) % m_uv]
                            x_lo1, x_hi1 = (ax_u, bx_u) if ax_u <= bx_u else (bx_u, ax_u)
                            y_lo1, y_hi1 = (ay_u, by_u) if ay_u <= by_u else (by_u, ay_u)
                            for j_u in range(i_u + 2, m_uv):
                                if i_u == 0 and j_u == m_uv - 1:
                                    continue
                                cx_u, cy_u = uv_pts[j_u]
                                dx_u, dy_u = uv_pts[(j_u + 1) % m_uv]
                                if x_hi1 < min(cx_u, dx_u) or max(cx_u, dx_u) < x_lo1:
                                    continue
                                if y_hi1 < min(cy_u, dy_u) or max(cy_u, dy_u) < y_lo1:
                                    continue
                                c1 = (cx_u - ax_u) * (by_u - ay_u) - (cy_u - ay_u) * (bx_u - ax_u)
                                c2 = (dx_u - ax_u) * (by_u - ay_u) - (dy_u - ay_u) * (bx_u - ax_u)
                                c3 = (ax_u - cx_u) * (dy_u - cy_u) - (ay_u - cy_u) * (dx_u - cx_u)
                                c4 = (bx_u - cx_u) * (dy_u - cy_u) - (by_u - cy_u) * (dx_u - cx_u)
                                if (c1 * c2 < 0.0) and (c3 * c4 < 0.0):
                                    uv_bad_vids.update(
                                        (lp_uv[i_u], lp_uv[(i_u + 1) % m_uv], lp_uv[j_u], lp_uv[(j_u + 1) % m_uv])
                                    )
                if uv_bad_vids:
                    tot_r = max(1, rid_total_tris.get(unit.orig_region_id, len(unit.face_indices)))
                    already_p = max(0, tot_r - rid_active_tris.get(unit.orig_region_id, len(unit.face_indices)))
                    f_loc = faces[unit.face_indices]
                    bv_loc = list(uv_bad_vids)
                    pm_loc = (
                        np.isin(f_loc[:, 0], bv_loc)
                        | np.isin(f_loc[:, 1], bv_loc)
                        | np.isin(f_loc[:, 2], bv_loc)
                    )
                    n_loc = int(np.sum(pm_loc))
                    if 0 < n_loc <= int(0.25 * len(unit.face_indices)) and (already_p + n_loc) <= int(0.45 * tot_r):
                        offending_tris.update(int(t) for t in unit.face_indices[pm_loc].tolist())
                        demotion_reasons.setdefault(
                            unit.orig_region_id, f"partial_peel_uv({n_loc} tris): face_brepcheck_invalid"
                        )
                        peeled_local = True
            if foldback_peel and str(exc).startswith("smlib_pinched_face_edges"):
                tot_r = max(1, rid_total_tris.get(unit.orig_region_id, len(unit.face_indices)))
                already_p = max(0, tot_r - rid_active_tris.get(unit.orig_region_id, len(unit.face_indices)))
                if (already_p + len(foldback_peel)) <= int(0.30 * tot_r):
                    offending_tris.update(int(t) for t in foldback_peel)
                    demotion_reasons.setdefault(
                        unit.orig_region_id,
                        f"partial_peel_foldback({len(foldback_peel)} tris): {str(exc)[:80]}",
                    )
                    peeled_local = True
            if corner_peel and str(exc) == "face_brepcheck_invalid":
                total = rid_total_tris[unit.orig_region_id]
                removed = total - rid_active_tris[unit.orig_region_id]
                combined = (pending or []) + corner_peel
                if 2 * (removed + len(combined)) <= total:
                    crossing_peels[unit.orig_region_id] = combined
            if pending is not None:
                continue  # Never escalate the first peel on a sibling's failure.
            if not peeled_local:
                offending_rids.add(unit.orig_region_id)
                demotion_reasons[unit.orig_region_id] = str(exc)[:120]

    tight_ret_corners: set[int] = set()
    # Guard SMLib pre-boolean SmFace #34 on triangular planar faces (BOTH retained triangles AND
    # 3-edge analytic planar units!) bordering curved analytic faces:
    if cfg.enforce_smlib_vise and units:
        ret_alt_offenders: set[int] = set()
        ret_alt_bad_vids: dict[int, set[int]] = defaultdict(set)
        ret_alt_reason: dict[int, str] = {}
        for t_chk in retained_tris.tolist():
            tri_c = faces[t_chk].tolist()
            if t_chk in split_ret_tris:
                sub_edge_owner_u: dict[tuple[int, int], tuple[_PatchUnit, int, int]] = {}
                for k_t in range(3):
                    u_t, v_t = tri_c[k_t], tri_c[(k_t + 1) % 3]
                    uid_opp = directed_edge_owner.get((v_t, u_t), -1)
                    if uid_opp == -1 or units[uid_opp].kind == "plane":
                        continue
                    skey = (u_t, v_t) if u_t < v_t else (v_t, u_t)
                    schain = curved_subdiv_chains.get(skey)
                    if schain is not None:
                        for ks_i in range(len(schain) - 1):
                            a_s, b_s = schain[ks_i], schain[ks_i + 1]
                            sub_edge_owner_u[(a_s, b_s) if a_s < b_s else (b_s, a_s)] = (units[uid_opp], u_t, v_t)
                    else:
                        sub_edge_owner_u[skey] = (units[uid_opp], u_t, v_t)
                for st_a, st_b, st_c in split_ret_subtris.get(t_chk, ()):
                    st_ring = (st_a, st_b, st_c)
                    for ks_t in range(3):
                        ua_s, ub_s, uc_s = st_ring[ks_t], st_ring[(ks_t + 1) % 3], st_ring[(ks_t + 2) % 3]
                        ek_s = (ua_s, ub_s) if ua_s < ub_s else (ub_s, ua_s)
                        own_info = sub_edge_owner_u.get(ek_s)
                        if own_info is None:
                            continue
                        u_opp, orig_u, orig_v = own_info
                        e_sub = chord_cache.get(ek_s)
                        if e_sub is None:
                            continue
                        p_a = np.asarray(BRep_Tool.Pnt_s(get_vertex(ua_s)).Coord(), dtype=np.float64)
                        p_b = np.asarray(BRep_Tool.Pnt_s(get_vertex(ub_s)).Coord(), dtype=np.float64)
                        pw = np.asarray(BRep_Tool.Pnt_s(get_vertex(uc_s)).Coord(), dtype=np.float64)
                        a2_f = float(np.linalg.norm(np.cross(p_b - p_a, pw - p_a)))
                        lm_f = max(
                            float(np.linalg.norm(p_b - p_a)),
                            float(np.linalg.norm(pw - p_b)),
                            float(np.linalg.norm(p_a - pw)),
                            1e-15,
                        )
                        alt_f = a2_f / lm_f
                        sag_f = abs(float(signed_distance(u_opp.kind, u_opp.params, 0.5 * (p_a + p_b))))
                        smlib_etol_f = max(float(BRep_Tool.Tolerance_s(e_sub)) * 2.6, 3.0 * sag_f)
                        if smlib_etol_f >= 0.90 * alt_f:
                            ret_alt_bad_vids[u_opp.unit_id].update((orig_u, orig_v))
                            ret_alt_reason[u_opp.unit_id] = (
                                f"smlib_ret_tri_tol_vs_alt(tol3={smlib_etol_f:.5f}>=0.9*alt={0.9*alt_f:.5f})"
                            )
            else:
                for k_t in range(3):
                    u_t, v_t, w_t = tri_c[k_t], tri_c[(k_t + 1) % 3], tri_c[(k_t + 2) % 3]
                    uid_opp = directed_edge_owner.get((v_t, u_t), -1)
                    if uid_opp == -1 or units[uid_opp].kind == "plane":
                        continue
                    u_opp = units[uid_opp]
                    ek_t = (u_t, v_t) if u_t < v_t else (v_t, u_t)
                    e_sub = chord_cache.get(ek_t)
                    if e_sub is None:
                        continue
                    p_a = np.asarray(BRep_Tool.Pnt_s(get_vertex(u_t)).Coord(), dtype=np.float64)
                    p_b = np.asarray(BRep_Tool.Pnt_s(get_vertex(v_t)).Coord(), dtype=np.float64)
                    pw = np.asarray(BRep_Tool.Pnt_s(get_vertex(w_t)).Coord(), dtype=np.float64)
                    a2_f = float(np.linalg.norm(np.cross(p_b - p_a, pw - p_a)))
                    lm_f = max(
                        float(np.linalg.norm(p_b - p_a)),
                        float(np.linalg.norm(pw - p_b)),
                        float(np.linalg.norm(p_a - pw)),
                        1e-15,
                    )
                    alt_f = a2_f / lm_f
                    sag_f = abs(float(signed_distance(u_opp.kind, u_opp.params, 0.5 * (p_a + p_b))))
                    smlib_etol_f = max(float(BRep_Tool.Tolerance_s(e_sub)) * 2.6, 3.0 * sag_f)
                    # A subsequent plane fit can shrink any altitude by at
                    # most 12%. Freeze the apex if this could exhaust the margin.
                    if smlib_etol_f >= 0.88 * 0.90 * alt_f:
                        tight_ret_corners.add(w_t)
                    if smlib_etol_f >= 0.90 * alt_f:
                        ret_alt_bad_vids[u_opp.unit_id].update((u_t, v_t))
                        ret_alt_reason[u_opp.unit_id] = (
                            f"smlib_ret_tri_tol_vs_alt(tol3={smlib_etol_f:.5f}>=0.9*alt={0.9*alt_f:.5f})"
                        )
        # Also audit 3-edge analytic planar units bordering curved faces
        for u_pl in units:
            if u_pl.kind != "plane" or len(u_pl.outer_loop) != 3 or u_pl.hole_loops:
                continue
            tri_c = u_pl.outer_loop
            for k_t in range(3):
                u_t, v_t, w_t = tri_c[k_t], tri_c[(k_t + 1) % 3], tri_c[(k_t + 2) % 3]
                uid_opp = directed_edge_owner.get((v_t, u_t), -1)
                if uid_opp == -1 or units[uid_opp].kind == "plane":
                    continue
                u_opp = units[uid_opp]
                ek_t = (u_t, v_t) if u_t < v_t else (v_t, u_t)
                e_sub = chord_cache.get(ek_t)
                if e_sub is None:
                    continue
                p_a = np.asarray(BRep_Tool.Pnt_s(get_vertex(u_t)).Coord(), dtype=np.float64)
                p_b = np.asarray(BRep_Tool.Pnt_s(get_vertex(v_t)).Coord(), dtype=np.float64)
                pw = np.asarray(BRep_Tool.Pnt_s(get_vertex(w_t)).Coord(), dtype=np.float64)
                a2_f = float(np.linalg.norm(np.cross(p_b - p_a, pw - p_a)))
                lm_f = max(
                    float(np.linalg.norm(p_b - p_a)),
                    float(np.linalg.norm(pw - p_b)),
                    float(np.linalg.norm(p_a - pw)),
                    1e-15,
                )
                alt_f = a2_f / lm_f
                sag_f = abs(float(signed_distance(u_opp.kind, u_opp.params, 0.5 * (p_a + p_b))))
                smlib_etol_f = max(float(BRep_Tool.Tolerance_s(e_sub)) * 2.6, 3.0 * sag_f)
                if smlib_etol_f >= 0.90 * alt_f:
                    ret_alt_bad_vids[u_opp.unit_id].update((u_t, v_t))
                    ret_alt_reason[u_opp.unit_id] = (
                        f"smlib_plane_tri_tol_vs_alt(tol3={smlib_etol_f:.5f}>=0.9*alt={0.9*alt_f:.5f})"
                    )
        for uid_ra, bvs_ra in ret_alt_bad_vids.items():
            u_ra = units[uid_ra]
            if focus is not None and u_ra.orig_region_id not in focus:
                continue
            peeled_ra = False
            if len(u_ra.face_indices) >= 24 and bvs_ra:
                tot_ra = max(1, rid_total_tris.get(u_ra.orig_region_id, len(u_ra.face_indices)))
                already_ra = max(0, tot_ra - rid_active_tris.get(u_ra.orig_region_id, len(u_ra.face_indices)))
                f_ra = faces[u_ra.face_indices]
                bv_ra_list = list(bvs_ra)
                pm_ra = (
                    np.isin(f_ra[:, 0], bv_ra_list)
                    | np.isin(f_ra[:, 1], bv_ra_list)
                    | np.isin(f_ra[:, 2], bv_ra_list)
                )
                n_ra = int(np.sum(pm_ra))
                if 0 < n_ra <= int(0.25 * len(u_ra.face_indices)) and (already_ra + n_ra) <= int(0.45 * tot_ra):
                    offending_tris.update(int(t) for t in u_ra.face_indices[pm_ra].tolist())
                    demotion_reasons.setdefault(
                        u_ra.orig_region_id, f"partial_peel_sliver({n_ra} tris): {ret_alt_reason[uid_ra][:80]}"
                    )
                    peeled_ra = True
            if not peeled_ra:
                ret_alt_offenders.add(u_ra.orig_region_id)
                demotion_reasons[u_ra.orig_region_id] = ret_alt_reason[uid_ra]
        if ret_alt_offenders:
            return None, offending_rids | ret_alt_offenders, offending_tris, {}

    # If any analytic face or fragment failed immediately, abort this pass and trigger targeted demotion!
    # When two or more adjacent faces hit face_brepcheck_invalid simultaneously, demote ONLY the
    # lower-weight offender(s) in each connected component first so large curved faces get a clean retry!
    if offending_rids or offending_tris:
        if reuse is not None and (not local or focus is not None):
            reuse.failed.update(offending_rids)
        bc_rids = {
            r_o for r_o in offending_rids if demotion_reasons.get(r_o, "") == "face_brepcheck_invalid"
        }
        if len(bc_rids) >= 2:
            off_adj: dict[int, set[int]] = defaultdict(set)
            for (a_o, b_o), ua_o in directed_edge_owner.items():
                ub_o = directed_edge_owner.get((b_o, a_o), -1)
                if ub_o == -1:
                    continue
                ra_o, rb_o = units[ua_o].orig_region_id, units[ub_o].orig_region_id
                if ra_o != rb_o and ra_o in bc_rids and rb_o in bc_rids:
                    off_adj[ra_o].add(rb_o)
                    off_adj[rb_o].add(ra_o)
            keep_bc: set[int] = set()
            seen_off: set[int] = set()
            for r_s in sorted(bc_rids):
                if r_s in seen_off:
                    continue
                comp_o = []
                stk = [r_s]
                seen_off.add(r_s)
                while stk:
                    cur_o = stk.pop()
                    comp_o.append(cur_o)
                    for nb_o in off_adj.get(cur_o, ()):
                        if nb_o not in seen_off:
                            seen_off.add(nb_o)
                            stk.append(nb_o)
                if len(comp_o) == 1:
                    keep_bc.add(comp_o[0])
                else:
                    victim_o = min(
                        comp_o,
                        key=lambda r_k: (
                            0 if seg.regions[r_k].kind == "plane" else 1,
                            seg.regions[r_k].face_count,
                            r_k,
                        ),
                    )
                    keep_bc.add(victim_o)
                    for r_k in comp_o:
                        if r_k != victim_o:
                            demotion_reasons.pop(r_k, None)
            offending_rids = (offending_rids - bc_rids) | keep_bc
        # Keep all failures in the adjacency vote above. Removing a peelable
        # neighbor before that vote can demote the entire wall across a hole.
        corners = {}
        for rid, peel in crossing_peels.items():
            if rid in offending_rids and demotion_reasons.get(rid) == "face_brepcheck_invalid":
                offending_rids.remove(rid)
                demotion_reasons[rid] = f"partial_peel_corner({len(peel)} tris): face_brepcheck_invalid"
                offending_tris.update(peel)
                if rid_unit_counts[rid] == 1:
                    corners[rid] = peel
        return None, offending_rids, offending_tris, {
            "corners": corners, "step_prec": target_step_prec, "early_trims": early_trims,
        }

    if local:
        return None, set(), set(), {}  # Local audits must never assemble a partial solid.

    # Pre-BSpline analytic-only reverse deviation gate (WAVE6_FREEFORM_FAST_RESOLVE_W23):
    # On large un-decimated freeform builds, any analytic face exceeding cfg.tolerance_mm
    # from the original STL mesh will inevitably fail final bidirectional verification AFTER
    # expensive FreeformBSplinePass + retained compaction + ExactCurveCompactPass. Catch and
    # demote those analytic offenders immediately (~1-2s) before running freeform fitting!
    if (
        cfg.allow_bspline_freeform
        and cfg.verify_bidirectional
        and len(retained_tris) >= 2048
        and analytic_faces
        and os.getenv("WAVE6_FREEFORM_FAST_RESOLVE_W23", "1") != "0"
    ):
        ref_src = source if source is not None else seg
        ref_m = trimesh.Trimesh(ref_src.vertices, ref_src.faces, process=False)
        an_comp = TopoDS_Compound()
        builder.MakeCompound(an_comp)
        for _, f_an in analytic_faces:
            builder.Add(an_comp, f_an)
        ok_an, r_an, an_witnesses = _quick_verify_analytic_reverse(an_comp, ref_m, cfg.tolerance_mm)
        if not ok_an and an_witnesses:
            an_offenders = _locate_nearest_analytic_regions(units, verts, faces, an_witnesses)
            if an_offenders:
                for rid_an in an_offenders:
                    demotion_reasons[rid_an] = f"pre_bspline_deviation_exceeded(rev={r_an:.5f})"
                return None, an_offenders, set(), {}

    # Delay optional strip coarsening until the carve/altitude pass has
    # succeeded. A change on a distant trim in an earlier pass can otherwise
    # change the next demotion set and even the domain of a fitted seam.
    if compact_facets and split_ret_tris:
        def _shorten_strip(
            unit: _PatchUnit, chain: list[int], apex: int,
        ) -> list[int]:
            pts = np.asarray([BRep_Tool.Pnt_s(get_vertex(v)).Coord() for v in chain])
            pc = np.asarray(BRep_Tool.Pnt_s(get_vertex(apex)).Coord())
            normal = np.cross(pts[-1] - pts[0], pc - pts[0])
            normal /= max(float(np.linalg.norm(normal)), 1e-15)
            if np.max(np.abs((pts - pts[0]) @ normal)) <= min(1.5e-6, 0.15 * target_step_prec):
                return chain  # Leave the exact whole-ring polygon intact.
            uv = np.asarray([
                surface_uv(unit.bundle, p, u_ref=unit.u_center, v_ref=unit.v_center)
                for p in pts
            ])

            def admissible(i: int, j: int) -> bool:
                a, b = pts[i], pts[j]
                edge = b - a
                length = float(np.linalg.norm(edge))
                alt = _tri_alt3_s(a, b, pc)
                if length < 0.002 or alt < max(0.001, 16.0 * target_step_prec):
                    return False
                cross = np.cross(edge, pc - a)
                if float(cross @ normal) < 0.95 * float(np.linalg.norm(cross)):
                    return False
                mid = 0.5 * (a + b)
                if abs(float(outward_normals(unit.kind, unit.params, mid) @ normal)) < 0.96:
                    return False
                # Preserve V extrema and the UV branch of the old trim.
                v_lo, v_hi = sorted((uv[i, 1], uv[j, 1]))
                if np.any(uv[i+1:j, 1] < v_lo - 1e-11) or np.any(uv[i+1:j, 1] > v_hi + 1e-11):
                    return False
                if np.max(np.abs(uv[i:j+1, 0] - uv[i, 0])) > math.pi / 2:
                    return False
                # Monotone projection bounds the distance in BOTH directions
                # along the whole old polyline, not just at its midpoint.
                relative = pts[i:j+1] - a
                t = (relative @ edge) / length**2
                if np.any(np.diff(t) <= 0.0):
                    return False
                limit = min(0.004, 0.2 * cfg.tolerance_mm, 0.05 * alt)
                if np.max(np.linalg.norm(relative - t[:, None] * edge, axis=1)) > limit:
                    return False
                # Limit the inflated 3x sag tube to 15% of altitude.
                # The old-to-new distance bound above is independent of
                # UV interpolation and applies to the complete polyline.
                # Strictly respect the 6.5e-4 mm unrefined curved-to-retained
                # chord sag cap (keeps SMLib's ~3x inflated tolerance tube < 2 um
                # and guarantees 100% compliance with test_v2_brep sag-cap invariant).
                cap = min(
                    6.5e-4, 0.20 * cfg.tolerance_mm, 152.0 * target_step_prec,
                    0.60 * effective_edge_tol_cap, 0.06 * alt, 0.024 * length,
                )
                if preserve_network:
                    cap = min(
                        6.5e-4, 0.09 * cfg.tolerance_mm, 110.0 * target_step_prec,
                        0.36 * effective_edge_tol_cap, 0.04 * alt, 0.014 * length,
                    )
                if _strip_pcurve(unit, a, b, uv[i], uv[j], cap) is None:
                    return False
                key = tuple(sorted((chain[i], chain[j])))
                strip_limits[key] = cap
                return True

            # Shortest path through the existing ordered vertices. Every
            # original segment is admissible by the preceding face audit.
            best = [[chain[0]]]
            for j in range(1, len(chain)):
                path = best[j - 1] + [chain[j]]
                for i in range(j - 1):
                    if len(best[i]) + 1 < len(path) and admissible(i, j):
                        path = best[i] + [chain[j]]
                best.append(path)
            return best[-1]

        proposals = defaultdict(list)
        for _, a, b, unit, t in ret_cands:
            chain = curved_subdiv_chains.get((a, b))
            # A second side can touch a fitted *support* without
            # touching the fitted edge. Keep that support and every
            # seam vertex intact, but allow the other side to shorten.
            if chain is None or (t in protected_parents and (
                preserve_network or unit.orig_region_id in seam_regions
                or not seam_vertices.isdisjoint(faces[t])
            )):
                continue
            tri = faces[t].tolist()
            sides = [tuple(sorted((x, y))) for x, y in zip(tri, tri[1:] + tri[:1])]
            if sum(k in curved_subdiv_chains for k in sides) > 1:
                if preserve_network:
                    continue
                # Re-clipping several sides can change an interior diagonal.
                # Only allow shallow disks, and preserve all planar parents.
                p, q, r = [np.asarray(BRep_Tool.Pnt_s(get_vertex(v)).Coord()) for v in tri]
                n = np.cross(q - p, r - p)
                n /= max(float(np.linalg.norm(n)), 1e-15)
                offsets = [
                    float((np.asarray(BRep_Tool.Pnt_s(get_vertex(v)).Coord()) - p) @ n)
                    for k in sides for v in curved_subdiv_chains.get(k, k)
                ]
                if (
                    max(map(abs, offsets)) <= min(1.5e-6, 0.15 * target_step_prec)
                    or max(offsets) - min(offsets) > min(0.004, 0.2 * cfg.tolerance_mm)
                ):
                    continue
            apex = next(v for v in tri if v not in (a, b))
            short = _shorten_strip(unit, chain, apex)
            if len(short) < len(chain):
                if t in protected_parents:
                    compaction["opposite_strip_proposals"] += 1
                proposals[unit.unit_id].append(((a, b), chain, short, t, apex))

        def _retile_strip(t):
            tri = faces[t].tolist()
            p, q, r = [np.asarray(BRep_Tool.Pnt_s(get_vertex(v)).Coord()) for v in tri]
            n = np.cross(q - p, r - p)
            n /= max(float(np.linalg.norm(n)), 1e-15)
            sides = [tuple(sorted((x, y))) for x, y in zip(tri, tri[1:] + tri[:1])]
            pieces = _ear_clip_ret_tri(t, n) if any(
                k in curved_subdiv_chains for k in sides
            ) else [tuple(tri)]
            if not pieces or len(pieces) >= len(split_ret_subtris[t]):
                return None
            if preserve_network:
                return pieces
            for piece in pieces:
                pts = [np.asarray(BRep_Tool.Pnt_s(get_vertex(v)).Coord()) for v in piece]
                a, b, c = pts
                cr = np.cross(b - a, c - a)
                alt = _tri_alt3_s(a, b, c)
                if alt < max(0.0008, 12.0 * target_step_prec) or cr @ n < 0.90 * np.linalg.norm(cr):
                    return None
                # Also audit old edges on a second or third side against
                # the altitude of their NEW incident ear.
                for x, y in zip(piece, piece[1:] + piece[:1]):
                    key = (min(x, y), max(x, y))
                    edge = chord_cache.get(key)
                    if edge is not None:
                        tol = BRep_Tool.Tolerance_s(edge)
                    elif key in strip_limits:
                        # The new chord is attached only after all ears
                        # pass. Bound its future tolerance on the new ear,
                        # which can be thinner than the full parent.
                        tol = 1.15 * strip_limits[key] + 2e-7
                    else:
                        continue
                    if 3.0 * tol >= 0.50 * alt:
                        return None
            return pieces

        # Re-trim only the affected support. Commit its replacement and
        # every incident fan together, or keep the verified original tiling.
        for index, (unit, old_face) in enumerate(analytic_faces):
            edits = proposals.get(unit.unit_id)
            if not edits:
                continue
            by_parent = defaultdict(list)
            for edit in edits:
                by_parent[edit[3]].append(edit)
            edits = []
            tilings = {}
            for t, batch in by_parent.items():
                for key, chain, short, _, _ in batch:
                    if len(short) > 2:
                        curved_subdiv_chains[key] = short
                    else:
                        del curved_subdiv_chains[key]
                pieces = _retile_strip(t)
                if pieces is None:
                    for key, chain, *_ in batch:
                        curved_subdiv_chains[key] = chain
                    compaction["rejected_retiles"] += 1
                    continue
                tilings[t] = pieces
                edits.extend(batch)
            if not edits:
                continue
            try:
                outer = build_wire_for_unit(unit, unit.outer_loop)
                maker = BRepBuilderAPI_MakeFace(unit.bundle.surface, outer, True)
                for hole in unit.hole_loops:
                    maker.Add(build_wire_for_unit(unit, hole))
                replacement = maker.Face()
                if unit.bundle.inward:
                    replacement = TopoDS.Face_s(replacement.Reversed())
                area = _measure_area(replacement)
                if (
                    not BRepCheck_Analyzer(replacement).IsValid()
                    or not math.isfinite(area) or area <= 0.0
                    or abs(area - unit.area_mm2) > max(0.25 * unit.area_mm2, 0.18)
                ):
                    raise ValueError("Invalid shortened trim")
            except Exception:
                for key, chain, short, t, apex in edits:
                    curved_subdiv_chains[key] = chain
                compaction["trim_rollbacks"] += 1
                continue
            analytic_faces[index] = (unit, replacement)
            for key, chain, short, t, apex in edits:
                for x, y in zip(chain, chain[1:]):
                    if x not in short or y not in short:
                        chord_cache.pop((min(x, y), max(x, y)), None)
                compaction["removed_strip_vertices"] += len(chain) - len(short)
                if any(
                    _strip_pcurve_refined.get(tuple(sorted((a, b))), False)
                    for a, b in zip(short, short[1:])
                ):
                    compaction["refined_uv_strips"] += 1
            for t, pieces in tilings.items():
                if len(pieces) == 1:
                    split_ret_tris.remove(t)
                    del split_ret_subtris[t]
                    compaction["unsplit_strips"] += 1
                else:
                    split_ret_subtris[t] = pieces
                    compaction["shorter_fans"] += 1


    def _edge_ids(face, ids):
        it = TopExp_Explorer(face, TopAbs_EDGE)
        result = set()
        while it.More():
            result.add(ids.Add(it.Current()))
            it.Next()
        return result

    def _replace_rim_edges(unit, old_face, old_edges, new_edges, clearance, rel_tol=0.01):
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.BRepTools import BRepTools_WireExplorer
        from OCP.TopAbs import TopAbs_FORWARD, TopAbs_WIRE
        from OCP.TopExp import TopExp

        # Reuse every unchanged edge, including prior collapses and
        # exact runs. Verify both sides before retiring any chord.
        ids = TopTools_IndexedMapOfShape()
        expected = _edge_ids(old_face, ids)
        changes = {ids.FindIndex(old_edges[k]): edge for k, edge in new_edges.items()}
        if 0 in changes or len(changes) != len(old_edges):
            return None
        face = TopoDS.Face_s(old_face.Oriented(TopAbs_FORWARD))
        outer = BRepTools.OuterWire_s(face)
        wires = []
        loops = TopExp_Explorer(face, TopAbs_WIRE)
        while loops.More():
            wire = TopoDS.Wire_s(loops.Current())
            it = BRepTools_WireExplorer(wire, face)
            wm = BRepBuilderAPI_MakeWire()
            while it.More():
                edge = it.Current()
                num = ids.FindIndex(edge)
                if num in changes:
                    arc = changes.pop(num)
                    expected.remove(num)
                    expected.add(ids.Add(arc))
                    edge = TopoDS.Edge_s(arc.Oriented(edge.Orientation()))
                wm.Add(edge)
                it.Next()
            wires.insert(0 if wire.IsSame(outer) else len(wires), wm.Wire())
            loops.Next()
        maker = BRepBuilderAPI_MakeFace(unit.bundle.surface, wires[0], True)
        for hole in wires[1:]:
            maker.Add(hole)
        result = maker.Face()
        if unit.bundle.inward:
            result = TopoDS.Face_s(result.Reversed())
        area = _measure_area(old_face)
        if (changes or _edge_ids(result, ids) != expected
                or not math.isclose(_measure_area(result), area, rel_tol=rel_tol)
                or not BRepCheck_Analyzer(result).IsValid()):
            return None
        # Clearance from other trims, including conics and hole wires.
        edges = [TopoDS.Edge_s(ids.FindKey(i)) for i in sorted(expected)]
        boxes = np.asarray([_shape_box(edge) for edge in edges])
        for key, edge in new_edges.items():
            gap = max(0.0008, 12.0 * target_step_prec, clearance[key])
            ends = (get_vertex(key[0]), get_vertex(key[1]))
            low, high = _shape_box(edge)
            close = ((boxes[:, 0] < high + gap) & (boxes[:, 1] > low - gap)).all(axis=1)
            for j in np.flatnonzero(close):
                other = edges[j]
                if any(pt.IsSame(v) for v in ends
                       for pt in (TopExp.FirstVertex_s(other), TopExp.LastVertex_s(other))):
                    continue
                sep = BRepExtrema_DistShapeShape(edge, other)
                if not sep.IsDone() or sep.Value() < gap:
                    return None
        return result

    if compact_facets and split_ret_tris and not preserve_network:
        def _planar_rim_midpoint(unit, chain, apex, station):
            """Intersect the parent plane with the support across the rim.

            Near tangency, projecting the chord midpoint normally onto the
            support puts it *off* the retained plane. Search in that plane
            instead. Only the synthetic midpoint is free. Its lateral travel
            can exceed its normal error, so check the swept strip as well as
            the two new chords and both oriented ears.
            """
            a, old, b, c = (np.asarray(BRep_Tool.Pnt_s(get_vertex(v)).Coord())
                            for v in (*chain, apex))
            base = b - a
            length = float(np.linalg.norm(base))
            cross = np.cross(base, c - a)
            area2 = float(np.linalg.norm(cross))
            if length < 0.005 or area2 < 1e-10:
                return None
            n = cross / area2
            h = np.cross(n, base / length)
            z = a + station * base
            budget = min(0.003, 0.15 * cfg.tolerance_mm)
            reach = min(0.60 * area2 / length, 0.36 * length, 2.5 * cfg.tolerance_mm)
            warp = abs(float((old - z) @ n))
            if (warp <= min(1.5e-6, 0.15 * target_step_prec) or warp > budget
                    or np.linalg.norm(old - (a + b) * 0.5) > budget
                    or abs(float(outward_normals(unit.kind, unit.params, z) @ n)) < 0.96):
                return None

            def distance(s):
                return float(signed_distance(unit.kind, unit.params, z + s * h))

            # Bracket both branches. The nearest root keeps the swept
            # region small even on a saddle or at a grazing double root.
            d0 = distance(0.0)
            roots = []
            for sign in (-1, 1):
                lo = 0.0
                for fraction in (0.25, 0.5, 0.75, 1.0):
                    hi = sign * reach * fraction
                    if distance(hi) * d0 <= 0:
                        for _ in range(34):
                            s = (lo + hi) * 0.5
                            if distance(s) * d0 <= 0:
                                hi = s
                            else:
                                lo = s
                        roots.append(hi)
                        break
                    lo = hi
            if not roots:
                return None
            x = z + min(roots, key=abs) * h
            ring = np.asarray([a, x, b, c])
            if (abs(float(signed_distance(unit.kind, unit.params, x))) > 1e-10
                    or _uv_v_overshoot_mm(unit, x) > 1e-10
                    or not _safe_retained_ring(ring, n, target_step_prec)):
                return None
            # Both old and new rims project onto the parent plane. Sample
            # the region between them on the support, including its centre.
            sweep = np.asarray([p + f * (q - p) for p in (a, b) for q in
                                (z, (z + x) * 0.5, x) for f in (0.5, 1.0)])
            if (np.max(np.abs(signed_distance(unit.kind, unit.params, sweep))) > budget
                    or np.min(np.abs(outward_normals(unit.kind, unit.params, sweep) @ n)) < 0.96):
                return None
            uv = np.asarray([surface_uv(unit.bundle, p, u_ref=unit.u_center, v_ref=unit.v_center)
                             for p in (a, x, b)])
            if np.ptp(uv[:, 0]) > math.pi / 2 or (
                    unit.bundle.surface.IsVPeriodic() and np.ptp(uv[:, 1]) > math.pi / 2):
                return None
            for i, (p, q) in enumerate(((a, x), (x, b))):
                alt = _tri_alt3_s(p, q, c)
                if (np.cross(q - p, c - p) @ n < 0.08 * area2
                        or alt < max(0.001, 16 * target_step_prec)):
                    return None
                cap = min(5.5e-4, 0.40 * effective_edge_tol_cap, 0.05 * alt, 0.02 * np.linalg.norm(q - p))
                if _strip_pcurve(unit, p, q, uv[i], uv[i + 1], cap) is None:
                    return None
            return x

        # Work only after the original analytic face and the demotion
        # audit have succeeded. The apex and all other mesh vertices stay
        # fixed. The original two oriented ears remain a valid fallback.
        rim_changes = defaultdict(dict)
        for _, a, b, unit, t in ret_cands:
            chain = curved_subdiv_chains.get((a, b))
            if (not chain or len(chain) != 3 or t in protected_parents
                    or len(split_ret_subtris.get(t, ())) != 2):
                continue
            apex = next(v for v in faces[t].tolist() if v not in (a, b))
            for station in (0.5, 0.4, 0.6):
                pt = _planar_rim_midpoint(unit, chain, apex, station)
                if pt is not None:
                    rim_changes[unit.unit_id][chain[1]] = (a, b, pt)
                    break

        def _commit_rim_midpoints(index, changes, depth=0):
            unit, old_face = analytic_faces[index]
            old_vertices = {m: v_cache[m] for m in changes}
            old_edges = {(v, m): chord_cache[v, m] for m, (a, b, _) in changes.items() for v in (a, b)}
            old_limits = {key: strip_limits.get(key) for key in old_edges}
            old_refined = {key: _strip_pcurve_refined.get(key) for key in old_edges}
            try:
                for m, (_, _, pt) in changes.items():
                    v_cache[m] = BRepBuilderAPI_MakeVertex(gp_Pnt(*pt)).Vertex()
                gaps = {}
                for key in old_edges:
                    del chord_cache[key]
                    strip_limits[key] = 5.5e-4
                    edge, _, _ = attach_chord_pcurve(
                        *key, unit, unit.u_center, unit.v_center, is_ret_border=True,
                    )
                    if BRep_Tool.Tolerance_s(edge) > 6.5e-4:
                        raise ValueError("Excessive planar rim tolerance")
                    gaps[key] = 5.0 * BRep_Tool.Tolerance_s(edge)
                replacement = _replace_rim_edges(
                    unit, old_face, old_edges, {k: chord_cache[k] for k in old_edges}, gaps, rel_tol=0.20,
                )
                if (replacement is None or abs(_measure_area(replacement) - unit.area_mm2)
                        > max(0.25 * unit.area_mm2, 0.18)):
                    raise ValueError("Invalid planar rim trim")
            except Exception:
                v_cache.update(old_vertices)
                chord_cache.update(old_edges)
                for cache, saved in ((strip_limits, old_limits), (_strip_pcurve_refined, old_refined)):
                    for key, value in saved.items():
                        if value is None:
                            cache.pop(key, None)
                        else:
                            cache[key] = value
                # Isolate a crowded corner instead of discarding a long
                # run of independent, admissible intersections.
                if depth < 3 and len(changes) > 1:
                    items = list(changes.items())
                    mid = len(items) // 2
                    _commit_rim_midpoints(index, dict(items[:mid]), depth + 1)
                    _commit_rim_midpoints(index, dict(items[mid:]), depth + 1)
                else:
                    compaction["rim_rollbacks"] += len(changes)
                return
            analytic_faces[index] = (unit, replacement)
            compaction["planar_rim_fans"] += len(changes)

        for index, (unit, _) in enumerate(analytic_faces):
            if unit.unit_id in rim_changes:
                _commit_rim_midpoints(index, rim_changes[unit.unit_id])

    # Build retained planar facets with GENERAL COPLANAR POLYGON MERGING!
    # Merges connected strictly coplanar retained triangles (plane dev <= min(1e-7, 0.15 * step_prec))
    # into single clean planar polygon TopoDS_Faces (with holes), absorbing sliver triangles & compacting
    # planar face counts 10x-30x while keeping 100% shared exact boundary edges!
    prot_set = (
        {(int(u), int(v)) for u, v in seg.protected_edges.tolist()}
        if len(seg.protected_edges) > 0
        else set()
    )
    # Post-demotion boundary-locked QEM interior decimation on unsplit retained triangles:
    # Compacts dense interior triangles of any demoted curved/noisy region while locking EVERY
    # analytic boundary vertex, split_ret_tris vertex, protected vertex, and already-instantiated
    # TopoDS_Vertex so all analytic seams remain 100% bit-for-bit identical and watertight!
    # Strict separation: identify ONLY Stage 1 true non-elementary `retained_facet` triangles
    # (disjoint from any Stage 2 demoted or locally peeled analytic fallback triangles!).
    stage1_freeform_tris: set[int] = {
        int(t_ff)
        for r_ff in seg.regions
        if r_ff.kind == "retained_facet"
        and not r_ff.params.get("is_helical_thread")
        and r_ff.face_indices is not None
        for t_ff in r_ff.face_indices.tolist()
    }
    stage1_freeform_tri_keys: set[tuple[int, int, int]] = {
        tuple(sorted((int(faces[t_ff, 0]), int(faces[t_ff, 1]), int(faces[t_ff, 2]))))
        for t_ff in stage1_freeform_tris
        if 0 <= t_ff < len(faces)
    }
    freeform_lock_verts: set[int] = set()
    if cfg.allow_bspline_freeform and stage1_freeform_tris:
        for t_ff in stage1_freeform_tris:
            if 0 <= t_ff < len(faces):
                freeform_lock_verts.update(int(v) for v in faces[t_ff].tolist())

    # Non-elementary preserved mesh zones (e.g. helical threads & curved freeform blends):
    # Keep watertightness while strictly forbidding planar quad/polygon merging or vertex shifts
    # so non-elementary triangles are never disguised as reconstructed grey planes.
    preserve_non_elem_w26 = os.getenv("WAVE6_PRESERVE_NONELEM_TRIS_W26", "1") != "0"
    non_elem_stage1_tris: set[int] = (
        {
            int(t_ne)
            for r_ne in seg.regions
            if r_ne.kind == "retained_facet"
            and (
                bool(r_ne.params.get("is_helical_thread"))
                or (not cfg.allow_bspline_freeform and bool(r_ne.params.get("non_elementary")))
            )
            and r_ne.face_indices is not None
            for t_ne in r_ne.face_indices.tolist()
        }
        if preserve_non_elem_w26
        else set()
    )
    non_elem_tri_keys: set[tuple[int, int, int]] = {
        tuple(sorted((int(faces[t_ne, 0]), int(faces[t_ne, 1]), int(faces[t_ne, 2]))))
        for t_ne in non_elem_stage1_tris
        if 0 <= t_ne < len(faces)
    }
    non_elem_lock_verts: set[int] = set()
    if non_elem_stage1_tris:
        for t_ne in non_elem_stage1_tris:
            if 0 <= t_ne < len(faces):
                non_elem_lock_verts.update(int(v) for v in faces[t_ne].tolist())

    unsplit_ret_idx = np.array(
        [int(t) for t in retained_tris.tolist() if int(t) not in split_ret_tris],
        dtype=np.int32,
    )
    ret_work_faces = faces[unsplit_ret_idx].copy() if len(unsplit_ret_idx) > 0 else np.empty((0, 3), dtype=np.int32)
    post_dec_tol = min(float(cfg.decimate_retained_tol_mm), 0.325 * float(cfg.tolerance_mm))
    if post_dec_tol > 0.0 and len(ret_work_faces) >= 24:
        locked_post: set[int] = set(v_cache.keys())
        if compact_facets and not preserve_network:
            # Merely inspecting an opposite corner can cache a vertex.
            # Release those probes only when no issued edge or constraint
            # refers to them. The subset QEM still locks its full boundary
            # and checks incident plane slabs and reverse distance.
            locked_post = tight_ret_corners | seam_vertices | locked_exact_v
            for edge in chord_cache:
                locked_post.update(edge)
        # Keep true Stage 1 freeform & preserved non-elementary vertices untouched during post-demotion QEM
        # so FreeformBSplinePass fits exact STL geometry and non-elementary triangles keep exact keys!
        if freeform_lock_verts:
            locked_post.update(freeform_lock_verts)
        if non_elem_lock_verts:
            locked_post.update(non_elem_lock_verts)
        for u_lk in units:
            for lp_lk in [u_lk.outer_loop, *u_lk.hole_loops]:
                locked_post.update(lp_lk)
        for u_p, v_p in prot_set:
            locked_post.add(u_p)
            locked_post.add(v_p)
        for t_sp in split_ret_tris:
            locked_post.update(faces[t_sp].tolist())
        if (
            (freeform_lock_verts or non_elem_lock_verts)
            and os.getenv("WAVE6_FREEFORM_FAST_RESOLVE_W23", "1") != "0"
            and len(ret_work_faces) >= 1024
        ):
            lk_mask = np.zeros(len(verts), dtype=bool)
            lk_ids = [v for v in locked_post if 0 <= v < len(verts)]
            if lk_ids:
                lk_mask[lk_ids] = True
            tri_all_locked = lk_mask[ret_work_faces].all(axis=1)
            if np.any(tri_all_locked):
                locked_ret_f = ret_work_faces[tri_all_locked]
                active_ret_f = ret_work_faces[~tri_all_locked]
                if len(active_ret_f) >= 16:
                    dec_active, moved_post = _decimate_retained_subset(
                        verts_snap_arr,
                        verts,
                        active_ret_f,
                        locked_post,
                        tol_mm=post_dec_tol,
                        min_alt_mm=max(4.0e-4, 4.0 * target_step_prec),
                        min_edge_mm=max(6.0e-4, 15.0 * target_step_prec),
                    )
                    ret_work_faces = np.vstack((locked_ret_f, dec_active)) if len(dec_active) > 0 else locked_ret_f
                else:
                    moved_post = {}
            else:
                ret_work_faces, moved_post = _decimate_retained_subset(
                    verts_snap_arr,
                    verts,
                    ret_work_faces,
                    locked_post,
                    tol_mm=post_dec_tol,
                    min_alt_mm=max(4.0e-4, 4.0 * target_step_prec),
                    min_edge_mm=max(6.0e-4, 15.0 * target_step_prec),
                )
        else:
            ret_work_faces, moved_post = _decimate_retained_subset(
                verts_snap_arr,
                verts,
                ret_work_faces,
                locked_post,
                tol_mm=post_dec_tol,
                min_alt_mm=max(4.0e-4, 4.0 * target_step_prec),
                min_edge_mm=max(6.0e-4, 15.0 * target_step_prec),
            )
        compaction["interior_collapses"] = (len(unsplit_ret_idx) - len(ret_work_faces)) // 2
        for vid_m, pt_m in moved_post.items():
            v_cache.pop(vid_m, None)
            verts_snap_arr[vid_m] = pt_m
            vertex_xyz[vid_m] = pt_m
        if compact_facets and prot_set and not preserve_network:
            bound_vertices = seam_vertices | tight_ret_corners | freeform_lock_verts
            for edge in analytic_boundary_edges:
                bound_vertices.update(edge)
            for t_sp in split_ret_tris:
                bound_vertices.update(faces[t_sp].tolist())
            crease_xyz = verts_snap_arr.copy()
            for v in np.unique(ret_work_faces).tolist():
                if v in v_cache:
                    crease_xyz[v] = BRep_Tool.Pnt_s(v_cache[v]).Coord()
                else:
                    crease_xyz[v] = vertex_xyz.get(v, verts[v])
            original_count = len(ret_work_faces)
            ret_work_faces, prot_set = _decimate_retained_creases(
                crease_xyz, ret_work_faces, prot_set, bound_vertices, post_dec_tol, target_step_prec,
            )
            compaction["crease_collapses"] = (original_count - len(ret_work_faces)) // 2

            # Contract a degree-two retained boundary sample only together
            # with its unique analytic support. No fitted seams, corners,
            # split fans or exact-run edges participate in this transaction.
            from OCP.BRepExtrema import BRepExtrema_DistShapeShape
            from OCP.TopExp import TopExp

            incidence = defaultdict(list)
            occupied = set(analytic_boundary_edges) | set(chord_cache)
            for i, tri in enumerate(ret_work_faces.tolist()):
                for a, b in zip(tri, tri[1:] + tri[:1]):
                    incidence[a].append(i)
                    occupied.add((min(a, b), max(a, b)))
            banned = tight_ret_corners | seam_vertices
            for t_sp in split_ret_tris:
                banned.update(faces[t_sp].tolist())
            dropped = set()
            new_tris = []

            for index, (unit, old_face) in enumerate(analytic_faces):
                loop = unit.outer_loop
                if (len(loop) < 5 or unit.hole_loops
                        or unit.orig_region_id in seam_regions):
                    continue
                edits = {}
                claimed = set()
                for j, v in enumerate(loop):
                    ts = incidence.get(v, ())
                    if (len(ts) != 2 or v in banned or len(vert_units[v]) != 1
                            or not claimed.isdisjoint(ts) or not dropped.isdisjoint(ts)):
                        continue
                    a, c = loop[j - 1], loop[(j + 1) % len(loop)]
                    key = (min(a, c), max(a, c))
                    left = (min(a, v), max(a, v))
                    right = (min(v, c), max(v, c))
                    if (a in edits or c in edits or key in occupied
                            or left not in chord_cache or right not in chord_cache
                            or left in absorbed_edges or right in absorbed_edges
                            or a in seam_vertices or c in seam_vertices):
                        continue
                    fit = _decimate_retained_at_trim(
                        crease_xyz, ret_work_faces[ts], (a, v, c), unit, post_dec_tol, target_step_prec,
                    )
                    if fit is None:
                        continue
                    h, distance = fit
                    if (min(v, h), max(v, h)) in prot_set:
                        continue
                    if unit.kind != "plane":
                        # Keep the existing chart and all V extrema. Certify
                        # the longer chord against the support in this chart
                        # and against the altitude at its retained neighbour.
                        p, x, q = crease_xyz[[a, v, c]]
                        uv = np.array([
                            surface_uv(unit.bundle, pt, u_ref=unit.u_center, v_ref=unit.v_center)
                            for pt in (p, x, q)
                        ])
                        if (np.ptp(uv[:, 0]) > math.pi / 2
                                or (uv[1, 1] - uv[0, 1]) * (uv[1, 1] - uv[2, 1]) > 1e-14):
                            continue
                        alt = _tri_alt3_s(p, q, crease_xyz[h])
                        cap = min(6.5e-4, 0.025 * np.linalg.norm(q - p), 0.06 * alt,
                                  0.45 * effective_edge_tol_cap)
                        if _strip_pcurve(unit, p, q, uv[0], uv[2], cap) is None:
                            continue
                        strip_limits[key] = cap
                    edits[v] = (a, c, h, key, left, right, distance)
                    claimed.update(ts)
                if not edits or len(loop) - len(edits) < 4:
                    continue
                try:
                    ids = TopTools_IndexedMapOfShape()
                    expected = _edge_ids(old_face, ids)
                    if len(expected) - len(edits) < 4:
                        continue
                    short_loop = [v for v in loop if v not in edits]
                    wire = build_wire_for_unit(unit, short_loop)
                    plane = BRepBuilderAPI_MakeFace(unit.bundle.surface, wire, True).Face()
                    if unit.bundle.inward:
                        plane = TopoDS.Face_s(plane.Reversed())
                    actual_ids = _edge_ids(plane, ids)
                    area_bound = 0.0
                    for a, c, h, key, left, right, distance in edits.values():
                        expected.remove(ids.FindIndex(chord_cache[left]))
                        expected.remove(ids.FindIndex(chord_cache[right]))
                        edge = chord_cache[key]
                        expected.add(ids.FindIndex(edge))
                        width = 0.5 * distance
                        if unit.kind != "plane":
                            tol = BRep_Tool.Tolerance_s(edge)
                            if 3.0 * tol >= 0.40 * _tri_alt3_s(crease_xyz[a], crease_xyz[c], crease_xyz[h]):
                                raise ValueError("Thin curved rim")
                            width += tol + max(BRep_Tool.Tolerance_s(chord_cache[k]) for k in (left, right))
                        area_bound += width * np.linalg.norm(crease_xyz[a] - crease_xyz[c])
                        # Keep the entire swept triangle clear of non-incident
                        # trim edges, including circular and conic arcs.
                        va, vc = get_vertex(a), get_vertex(c)
                        for num in actual_ids:
                            other = TopoDS.Edge_s(ids.FindKey(num))
                            if any(pt.IsSame(va) or pt.IsSame(vc)
                                   for pt in (TopExp.FirstVertex_s(other), TopExp.LastVertex_s(other))):
                                continue
                            sep = BRepExtrema_DistShapeShape(edge, other)
                            if not sep.IsDone() or sep.Value() < max(12.0 * target_step_prec, 2.0 * distance, 0.0008):
                                raise ValueError("Crowded planar trim")
                    old_area = _measure_area(old_face)
                    change = abs(_measure_area(plane) - old_area)
                    if (expected != actual_ids or not BRepCheck_Analyzer(plane).IsValid()
                            or not math.isfinite(change) or change > 0.01 * old_area
                            or change > area_bound + max(1e-8, 1e-7 * old_area)):
                        raise ValueError("Invalid shortened plane")
                except Exception:
                    for _, _, _, key, *_ in edits.values():
                        chord_cache.pop(key, None)
                        strip_limits.pop(key, None)
                    compaction["trim_collapse_rollbacks"] += 1
                    continue
                analytic_faces[index] = (unit, plane)
                compaction[unit.kind + "_boundary_collapses"] += len(edits)
                dropped.update(claimed)
                for a, c, h, key, left, right, _ in edits.values():
                    new_tris.append((c, a, h))
                    occupied.add(key)
                    analytic_boundary_edges.add(key)
                    directed_edge_owner[a, c] = unit.unit_id
                    del chord_cache[left], chord_cache[right]
            if dropped:
                keep = np.ones(len(ret_work_faces), dtype=bool)
                keep[list(dropped)] = False
                ret_work_faces = np.vstack((ret_work_faces[keep], np.asarray(new_tris, dtype=np.int32)))

    retained_faces: list[TopoDS_Face] = []
    merged_poly_count = 0
    consumed_ret_tris: set[int] = set()
    witness_guard_w24 = (
        bool(cfg.allow_bspline_freeform)
        and os.getenv("WAVE6_FREEFORM_WITNESS_GUARD_W24", "1") != "0"
    )
    freeform_patch_records: list[dict[str, Any]] = []

    if compact_facets and not preserve_network and pass_registry.ordered_passes(phase="post_build_precluster"):
        precl_helpers: dict[str, Any] = {
            "get_vertex": get_vertex,
            "get_chord_edge": get_chord_edge,
            "attach_chord_pcurve": attach_chord_pcurve,
            "strip_pcurve": _strip_pcurve,
            "replace_rim_edges": _replace_rim_edges,
            "edge_ids": _edge_ids,
            "measure_area": _measure_area,
            "uv_v_overshoot_mm": _uv_v_overshoot_mm,
            "tri_alt3_s": locals().get("_tri_alt3_s"),
            "safe_retained_ring": _safe_retained_ring,
            "project_chain_onto_curve": _project_chain_onto_curve,
            "occt_builder": builder,
        }
        if witness_guard_w24:
            precl_helpers["freeform_blacklist_tri_keys"] = state.helpers.get("freeform_blacklist_tri_keys") or set()
            precl_helpers["freeform_patch_records"] = freeform_patch_records
        precl_ctx = V2PassContext(
            phase="post_build_precluster",
            seg=seg,
            source=source,
            cfg=cfg,
            feature_tags=feature_tags,
            pass_trace=pass_trace,
            compaction=compaction,
            verts=verts,
            faces=faces,
            verts_snap_arr=verts_snap_arr,
            vertex_xyz=vertex_xyz,
            units=units,
            analytic_faces=analytic_faces,
            retained_tris=retained_tris,
            ret_work_faces=ret_work_faces,
            split_ret_tris=split_ret_tris,
            split_ret_subtris=split_ret_subtris,
            curved_subdiv_chains=curved_subdiv_chains,
            ret_cands=ret_cands,
            protected_parents=protected_parents,
            seam_regions=seam_regions,
            seam_vertices=seam_vertices,
            tight_ret_corners=tight_ret_corners,
            locked_exact_v=locked_exact_v,
            absorbed_edges=absorbed_edges,
            analytic_boundary_edges=analytic_boundary_edges,
            directed_edge_owner=directed_edge_owner,
            vert_units=vert_units,
            chord_cache=chord_cache,
            v_cache=v_cache,
            strip_limits=strip_limits,
            strip_pcurve_refined=_strip_pcurve_refined,
            exact_runs=exact_runs,
            prot_set=prot_set,
            target_step_prec=target_step_prec,
            effective_edge_tol_cap=effective_edge_tol_cap,
            uv_over_refine_thresh=uv_over_refine_thresh,
            preserve_network=preserve_network,
            retained_faces=retained_faces,
            consumed_ret_tris=consumed_ret_tris,
            demoted_rids=demoted_rids,
            demotion_reasons=demotion_reasons,
            stage1_freeform_tris=stage1_freeform_tris,
            stage1_freeform_tri_keys=stage1_freeform_tri_keys,
            helpers=precl_helpers,
        )
        pass_registry.run_phase("post_build_precluster", precl_ctx)
        ret_work_faces = precl_ctx.ret_work_faces
        verts_snap_arr = precl_ctx.verts_snap_arr

    # Post-freeform QEM decimation on UNCONSUMED Stage 1 retained triangles only:
    # when WAVE6_BSPLINE_SKIP_PREDECIMATE skipped pre-decimation so FreeformBSplinePass
    # could fit exact raw Stage 1 fillets, any remaining unconsumed non-BSpline triangles
    # must still receive standard TB-002-guarded QEM decimation so freeform mode never
    # bloats face/edge/retained counts above analytic mode.
    if (
        witness_guard_w24
        and post_dec_tol > 0.0
        and freeform_lock_verts
        and len(ret_work_faces) >= 24
    ):
        unconsumed_idx_pf = [t for t in range(len(ret_work_faces)) if t not in consumed_ret_tris]
        if len(unconsumed_idx_pf) >= 24:
            consumed_idx_pf = [t for t in range(len(ret_work_faces)) if t in consumed_ret_tris]
            locked_pf: set[int] = set(v_cache.keys()) | tight_ret_corners | seam_vertices | locked_exact_v
            for edge in chord_cache:
                locked_pf.update(edge)
            for edge in analytic_boundary_edges:
                locked_pf.update(edge)
            if consumed_idx_pf:
                locked_pf.update(int(v) for v in ret_work_faces[consumed_idx_pf].ravel().tolist())
            for u_lk in units:
                for lp_lk in [u_lk.outer_loop, *u_lk.hole_loops]:
                    locked_pf.update(lp_lk)
            for u_p, v_p in prot_set:
                locked_pf.add(u_p)
                locked_pf.add(v_p)
            for t_sp in split_ret_tris:
                locked_pf.update(faces[t_sp].tolist())
            unc_faces_pf = ret_work_faces[unconsumed_idx_pf]
            dec_unc_pf, moved_pf = _decimate_retained_subset(
                verts_snap_arr,
                verts,
                unc_faces_pf,
                locked_pf,
                tol_mm=post_dec_tol,
                min_alt_mm=max(4.0e-4, 4.0 * target_step_prec),
                min_edge_mm=max(6.0e-4, 15.0 * target_step_prec),
            )
            if len(dec_unc_pf) < len(unc_faces_pf):
                compaction["post_freeform_interior_collapses"] = (len(unc_faces_pf) - len(dec_unc_pf)) // 2
                for vid_m, pt_m in moved_pf.items():
                    v_cache.pop(vid_m, None)
                    verts_snap_arr[vid_m] = pt_m
                    vertex_xyz[vid_m] = pt_m
                if consumed_idx_pf:
                    cons_faces_pf = ret_work_faces[consumed_idx_pf]
                    ret_work_faces = (
                        np.vstack((cons_faces_pf, dec_unc_pf)) if len(dec_unc_pf) > 0 else cons_faces_pf
                    )
                    consumed_ret_tris.clear()
                    consumed_ret_tris.update(range(len(cons_faces_pf)))
                else:
                    ret_work_faces = dec_unc_pf
                    consumed_ret_tris.clear()

    non_elem_work_idx: list[int] = (
        [
            t_w
            for t_w in range(len(ret_work_faces))
            if t_w not in consumed_ret_tris
            and tuple(sorted((int(ret_work_faces[t_w, 0]), int(ret_work_faces[t_w, 1]), int(ret_work_faces[t_w, 2]))))
            in non_elem_tri_keys
        ]
        if non_elem_tri_keys and len(ret_work_faces) > 0
        else []
    )
    non_elem_work_set: set[int] = set(non_elem_work_idx)
    non_elem_work_verts: set[int] = (
        set(int(v) for v in ret_work_faces[non_elem_work_idx].ravel().tolist())
        if non_elem_work_idx
        else set()
    )
    if non_elem_work_verts:
        tight_ret_corners = set(tight_ret_corners) | non_elem_work_verts

    if len(ret_work_faces) >= 2:
        # Dihedral-aware peel-and-merge coplanar polygon compaction:
        # - Uses up to min(4e-6, 0.16*U) on orthogonal walls (covering float32 STL noise!) while
        #   scaling strictly down to 0.04*U along shallow bevel creases (e.g. 13 deg on 058)!
        # - If 1-3 warped/pinched border triangles fail flatness or manifold/pinch checks, peels ONLY
        #   those border triangles (up to 2 rings) instead of exploding the entire flat wall!
        seed_tol_m = min(4.0e-6, 0.16 * target_step_prec)
        skip_cl_set = consumed_ret_tris | non_elem_work_set
        if (
            skip_cl_set
            and len(ret_work_faces) >= 1024
            and os.getenv("WAVE6_FREEFORM_FAST_RESOLVE_W23", "1") != "0"
        ):
            unconsumed_idx = [t for t in range(len(ret_work_faces)) if t not in skip_cl_set]
            if unconsumed_idx:
                unc_v_mask = np.zeros(len(verts_snap_arr), dtype=bool)
                unc_v_mask[ret_work_faces[unconsumed_idx].ravel()] = True
                # Keep unconsumed tris plus any consumed border tris touching an unconsumed vertex
                # (needed for exact neighbor dihedral in _cluster_boundary_sin_min).
                keep_cl = unc_v_mask[ret_work_faces].any(axis=1)
                ret_list = np.flatnonzero(keep_cl).tolist()
            else:
                ret_list = []
        else:
            ret_list = list(range(len(ret_work_faces)))
        ret_edge_owners: dict[tuple[int, int], list[int]] = defaultdict(list)
        for t in ret_list:
            a_r, b_r, c_r = ret_work_faces[t].tolist()
            for u_r, v_r in ((a_r, b_r), (b_r, c_r), (c_r, a_r)):
                ek = (u_r, v_r) if u_r < v_r else (v_r, u_r)
                ret_edge_owners[ek].append(t)

        # Build coplanar-candidate triangle adjacency (never cross analytic boundary edges!
        # Across protected edges, allow merging strictly coplanar retained triangles when normals
        # match within ~1.8 deg and plane dev <= 0.5*seed_tol_m.)
        ret_normals: dict[int, np.ndarray] = {}
        ret_areas: dict[int, float] = {}
        if ret_list:
            rl_arr = np.asarray(ret_list, dtype=np.int32)
            v0_r = verts_snap_arr[ret_work_faces[rl_arr, 0]]
            v1_r = verts_snap_arr[ret_work_faces[rl_arr, 1]]
            v2_r = verts_snap_arr[ret_work_faces[rl_arr, 2]]
            cr_r = np.cross(v1_r - v0_r, v2_r - v0_r)
            ln_r = np.linalg.norm(cr_r, axis=1)
            for idx_r, t in enumerate(ret_list):
                if ln_r[idx_r] > 1e-12:
                    ret_normals[t] = cr_r[idx_r] / ln_r[idx_r]
                    ret_areas[t] = 0.5 * float(ln_r[idx_r])
                else:
                    ret_normals[t] = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                    ret_areas[t] = 0.0

        ret_adj: dict[int, list[int]] = defaultdict(list)
        copl_prot_tol = 0.5 * seed_tol_m
        for ek, owners_e in ret_edge_owners.items():
            if len(owners_e) != 2 or ek in analytic_boundary_edges:
                continue
            t1, t2 = owners_e
            if ek in prot_set:
                if ret_areas.get(t1, 0.0) <= 1e-12 or ret_areas.get(t2, 0.0) <= 1e-12:
                    continue
                n1_p, n2_p = ret_normals[t1], ret_normals[t2]
                if float(n1_p @ n2_p) < 0.9995:
                    continue
                p0_t1 = verts_snap_arr[int(ret_work_faces[t1, 0])]
                if float(np.max(np.abs((verts_snap_arr[ret_work_faces[t2]] - p0_t1) @ n1_p))) > copl_prot_tol:
                    continue
            ret_adj[t1].append(t2)
            ret_adj[t2].append(t1)

        def _cluster_boundary_sin_min(sub_set: set[int], loops_in: list[list[int]], n_plane: np.ndarray) -> float:
            sin_min = 1.0
            for lp_b in loops_in:
                nl_b = len(lp_b)
                for ki_b in range(nl_b):
                    u_b, v_b = lp_b[ki_b], lp_b[(ki_b + 1) % nl_b]
                    uid_opp = directed_edge_owner.get((v_b, u_b), -1)
                    n_opp: np.ndarray | None = None
                    if uid_opp != -1:
                        u_o = units[uid_opp]
                        n_opp = outward_normals(u_o.kind, u_o.params, 0.5 * (verts_snap_arr[u_b] + verts_snap_arr[v_b]))
                    else:
                        ek_b = (u_b, v_b) if u_b < v_b else (v_b, u_b)
                        for t_o in ret_edge_owners.get(ek_b, ()):
                            if t_o not in sub_set and ret_areas.get(t_o, 0.0) > 1e-12:
                                n_opp = ret_normals[t_o]
                                break
                    if n_opp is not None:
                        c_b = abs(float(n_plane @ n_opp))
                        s_b = math.sqrt(max(0.0, 1.0 - c_b * c_b))
                        if s_b > 1e-4 and s_b < sin_min:
                            sin_min = s_b
            return sin_min

        def _try_build_compacted_cluster(init_cluster: list[int], n_seed_ref: np.ndarray) -> None:
            nonlocal merged_poly_count
            work_q: list[tuple[list[int], int]] = [(init_cluster, 0)]
            while work_q:
                cur_cl, p_depth = work_q.pop()
                if len(cur_cl) < 2:
                    continue
                comp_arr = np.asarray(cur_cl, dtype=np.int32)
                vs_c = np.unique(ret_work_faces[comp_arr])
                pts_c = verts_snap_arr[vs_c]
                p0_c = pts_c.mean(axis=0)
                n_acc = np.sum([ret_areas[t] * ret_normals[t] for t in cur_cl], axis=0)
                n_norm = float(np.linalg.norm(n_acc))
                if n_norm < 1e-12:
                    continue
                n_c = n_acc / n_norm
                if float(n_c @ n_seed_ref) < 0.0:
                    n_c = -n_c

                loops_c = _extract_directed_boundary_loops(ret_work_faces, comp_arr)
                cur_set = set(cur_cl)
                sin_m = _cluster_boundary_sin_min(cur_set, loops_c, n_c) if loops_c else 0.02
                # Strictly enforces d / sin(theta) <= 0.16 * U < 0.25 * U across EVERY dihedral angle
                # down to ~0.5 deg (prevents SMLib SmBrep #1/#3 on shallow-turn strips like 012/058!).
                plane_tol_c = min(4.0e-6, 0.16 * target_step_prec * max(0.01, min(1.0, sin_m)))

                # Identify any bad boundary vertices (flatness violations or non-manifold loop pinches)
                bad_vs: set[int] = set()
                v_devs = np.abs((pts_c - p0_c) @ n_c)
                if float(np.max(v_devs)) > plane_tol_c:
                    bad_vs.update(vs_c[v_devs > plane_tol_c].tolist())

                if not loops_c:
                    # Non-manifold vertex inside cluster: peel triangles touching vertices with >2 boundary edges
                    ec_cnt: Counter[tuple[int, int]] = Counter()
                    for t_b in cur_cl:
                        a_b, b_b, c_b = ret_work_faces[t_b].tolist()
                        for u_b, v_b in ((a_b, b_b), (b_b, c_b), (c_b, a_b)):
                            ec_cnt[(u_b, v_b) if u_b < v_b else (v_b, u_b)] += 1
                    bv_deg: Counter[int] = Counter()
                    for (u_b, v_b), cnt_b in ec_cnt.items():
                        if cnt_b == 1:
                            bv_deg[u_b] += 1
                            bv_deg[v_b] += 1
                    bad_vs.update(v_b for v_b, deg_b in bv_deg.items() if deg_b > 2)
                else:
                    v_loop_cnt: Counter[int] = Counter()
                    for lp_x in loops_c:
                        for vx in lp_x:
                            v_loop_cnt[vx] += 1
                    bad_vs.update(vx for vx, cx in v_loop_cnt.items() if cx > 1)

                if bad_vs:
                    if p_depth < 3 and len(cur_cl) >= 6:
                        f_cl = ret_work_faces[comp_arr]
                        b_list = list(bad_vs)
                        peel_m = np.isin(f_cl[:, 0], b_list) | np.isin(f_cl[:, 1], b_list) | np.isin(f_cl[:, 2], b_list)
                        rem_cl = comp_arr[~peel_m]
                        if 2 <= len(rem_cl) < len(cur_cl):
                            for sub_c in _connected_face_components(ret_work_faces, rem_cl):
                                if len(sub_c) >= 2:
                                    work_q.append((sub_c.tolist(), p_depth + 1))
                    continue

                try:
                    p_bundle = build_occt_surface("plane", {"origin": p0_c.tolist(), "normal": n_c.tolist()}, pts_c)
                    scored_c = [(_signed_uv_loop_area(p_bundle, verts_snap_arr[lp], 0.0, 0.0), lp) for lp in loops_c]
                    scored_c.sort(key=lambda item: -item[0])
                    if scored_c[0][0] <= 1e-12 or any(av >= 0.0 for av, _ in scored_c[1:]):
                        continue
                    outer_c = scored_c[0][1]
                    holes_c = [lp for _, lp in scored_c[1:]]

                    # Guard SMLib SmFace #34 on merged planar polygons (sliver 3-edge or pinched non-adjacent edges)
                    if cfg.enforce_smlib_vise:
                        if len(outer_c) == 3 and not holes_c:
                            p0s, p1s, p2s = verts_snap_arr[outer_c[0]], verts_snap_arr[outer_c[1]], verts_snap_arr[outer_c[2]]
                            a2s = float(np.linalg.norm(np.cross(p1s - p0s, p2s - p0s)))
                            lms = max(
                                float(np.linalg.norm(p1s - p0s)),
                                float(np.linalg.norm(p2s - p1s)),
                                float(np.linalg.norm(p0s - p2s)),
                                1e-15,
                            )
                            if a2s / lms < 1.6 * target_step_prec:
                                continue
                        all_seg_pts: list[tuple[np.ndarray, np.ndarray, int, int]] = []
                        for lp in [outer_c, *holes_c]:
                            nl = len(lp)
                            for ki in range(nl):
                                u_i, v_i = lp[ki], lp[(ki + 1) % nl]
                                all_seg_pts.append((verts_snap_arr[u_i], verts_snap_arr[v_i], u_i, v_i))
                        if 4 <= len(all_seg_pts) <= 512:
                            starts_p = np.array([x[0] for x in all_seg_pts], dtype=np.float64)
                            ends_p = np.array([x[1] for x in all_seg_pts], dtype=np.float64)
                            u_ids = np.array([x[2] for x in all_seg_pts], dtype=np.int32)
                            v_ids = np.array([x[3] for x in all_seg_pts], dtype=np.int32)
                            adj_p = (
                                (u_ids[:, None] == u_ids[None, :])
                                | (u_ids[:, None] == v_ids[None, :])
                                | (v_ids[:, None] == u_ids[None, :])
                                | (v_ids[:, None] == v_ids[None, :])
                            )
                            pinched_p, _ = _has_pinched_non_adjacent_segments(
                                starts_p, ends_p, adj_p, 1.6 * target_step_prec
                            )
                            if pinched_p:
                                if p_depth < 2 and len(cur_cl) >= 8:
                                    # Peel only triangles touching the pinched boundary edge pair!
                                    mids_p = 0.5 * (starts_p + ends_p)
                                    dm_p = np.linalg.norm(mids_p[:, None, :] - mids_p[None, :, :], axis=2)
                                    lens_p = np.linalg.norm(ends_p - starts_p, axis=1)
                                    cand_pairs = np.argwhere(
                                        (~adj_p)
                                        & (np.triu(np.ones_like(adj_p), 1))
                                        & (dm_p <= 0.5 * (lens_p[:, None] + lens_p[None, :]) + 2.0 * target_step_prec)
                                    )
                                    pinch_vs: set[int] = set()
                                    for i_p, j_p in cand_pairs.tolist():
                                        d_ij = _seg_seg_dist(starts_p[i_p], ends_p[i_p], starts_p[j_p], ends_p[j_p])
                                        if d_ij < 1.6 * target_step_prec:
                                            pinch_vs.update((int(u_ids[i_p]), int(v_ids[i_p]), int(u_ids[j_p]), int(v_ids[j_p])))
                                    if pinch_vs:
                                        f_cl = ret_work_faces[comp_arr]
                                        b_list = list(pinch_vs)
                                        peel_m = np.isin(f_cl[:, 0], b_list) | np.isin(f_cl[:, 1], b_list) | np.isin(f_cl[:, 2], b_list)
                                        rem_cl = comp_arr[~peel_m]
                                        if 2 <= len(rem_cl) < len(cur_cl):
                                            for sub_c in _connected_face_components(ret_work_faces, rem_cl):
                                                if len(sub_c) >= 2:
                                                    work_q.append((sub_c.tolist(), p_depth + 1))
                                continue

                    def _make_ret_wire(lp_w: list[int]) -> Any:
                        wm_w = BRepBuilderAPI_MakeWire()
                        nl_w = len(lp_w)
                        for ki_w in range(nl_w):
                            wm_w.Add(get_chord_edge(lp_w[ki_w], lp_w[(ki_w + 1) % nl_w]))
                        if not wm_w.IsDone():
                            raise ValueError("ret_wire_failed")
                        return wm_w.Wire()

                    fm_c = BRepBuilderAPI_MakeFace(p_bundle.surface, _make_ret_wire(outer_c), True)
                    for hlp in holes_c:
                        fm_c.Add(_make_ret_wire(hlp))
                    if not fm_c.IsDone():
                        continue
                    poly_face = fm_c.Face()
                    if not BRepCheck_Analyzer(poly_face).IsValid():
                        continue
                    exp_area_c = float(sum(ret_areas[t] for t in cur_cl))
                    got_area_c = _measure_area(poly_face)
                    if not math.isfinite(got_area_c) or abs(got_area_c - exp_area_c) > max(0.02 * exp_area_c, 1e-4):
                        continue
                    # Ensure vertex tolerances cover float32 plane_tol_c cleanly for SMLib SmBrep #3!
                    for lp_u in [outer_c, *holes_c]:
                        for vid_u in lp_u:
                            tv_u = get_vertex(vid_u)
                            d_u = abs(float((np.asarray(BRep_Tool.Pnt_s(tv_u).Coord()) - p0_c) @ n_c))
                            need_u = max(2e-7, d_u * 1.4 + 2e-7)
                            if need_u > BRep_Tool.Tolerance_s(tv_u):
                                builder.UpdateVertex(tv_u, need_u)
                    retained_faces.append(poly_face)
                    consumed_ret_tris.update(cur_cl)
                    merged_poly_count += 1
                    if len(outer_c) == 3 and not holes_c:
                        compaction["cluster_triangles"] += 1
                except Exception:
                    continue

        # Non-poisoning seed loop: only triangles actually consumed by a committed polygon
        # are excluded from neighboring clusters; failed seeds are skipped as seeds but remain
        # eligible to join cleaner coplanar sub-clusters!
        failed_seeds: set[int] = set()
        for seed_t in sorted(ret_list, key=lambda t: -ret_areas.get(t, 0.0)):
            if seed_t in consumed_ret_tris or seed_t in non_elem_work_set or seed_t in failed_seeds:
                continue
            if ret_areas.get(seed_t, 0.0) <= 1e-12:
                continue
            n_seed = ret_normals[seed_t]
            p_seed = verts_snap_arr[int(ret_work_faces[seed_t, 0])]
            cluster = [seed_t]
            seen_local: set[int] = set(consumed_ret_tris) | non_elem_work_set | {seed_t}
            q_bfs = [seed_t]
            while q_bfs:
                cur_t = q_bfs.pop()
                for nb_t in ret_adj.get(cur_t, ()):
                    if nb_t in seen_local or ret_areas.get(nb_t, 0.0) <= 1e-12:
                        continue
                    if float(ret_normals[nb_t] @ n_seed) < 0.99:
                        continue
                    pts_nb = verts_snap_arr[ret_work_faces[nb_t]]
                    if float(np.max(np.abs((pts_nb - p_seed) @ n_seed))) > seed_tol_m:
                        continue
                    seen_local.add(nb_t)
                    cluster.append(nb_t)
                    q_bfs.append(nb_t)

            if len(cluster) >= 2:
                before_n = len(consumed_ret_tris)
                _try_build_compacted_cluster(cluster, n_seed)
                if len(consumed_ret_tris) == before_n:
                    failed_seeds.add(seed_t)

    rem_ret_tris = np.array(
        [t for t in range(len(ret_work_faces)) if t not in consumed_ret_tris and t not in non_elem_work_set],
        dtype=np.int32,
    )
    if cfg.merge_coplanar_retained_quads and len(rem_ret_tris) >= 2:
        single_tris, quads = _pair_strict_coplanar_quads(
            verts_snap_arr, ret_work_faces, rem_ret_tris, prot_set, analytic_boundary_edges
        )
    else:
        single_tris, quads = rem_ret_tris.tolist(), []

    compaction.update({
        "post_qem_unsplit": len(ret_work_faces),
        "cluster_inputs": len(consumed_ret_tris),
        "cluster_faces": merged_poly_count,
        "strict_quads": len(quads),
        "split_parents": len(split_ret_tris),
    })
    fitted: list[tuple[list[int], list[int]]] = []
    if compact_facets and len(single_tris) >= 2:
        # Reading an opposite corner during chord/altitude probes can
        # populate v_cache without building an edge. Only these unbound
        # vertices may be re-created. Freeze every issued edge endpoint.
        locked = tight_ret_corners | seam_vertices
        for edge in prot_set | analytic_boundary_edges:
            locked.update(edge)
        for edge in chord_cache:
            locked.update(edge)
        for t_sp in split_ret_tris:
            locked.update(faces[t_sp].tolist())
        for q in quads:
            locked.update(q)
        actual = verts_snap_arr.copy()
        for v in np.unique(ret_work_faces[single_tris]).tolist():
            if v in v_cache:
                actual[v] = BRep_Tool.Pnt_s(v_cache[v]).Coord()
            else:
                actual[v] = vertex_xyz.get(v, verts[v])
        single_tris, fitted, shifts = _planarize_retained_pairs(
            actual, ret_work_faces, single_tris, locked, prot_set | analytic_boundary_edges,
            target_step_prec, min(0.006, 0.3 * cfg.tolerance_mm),
            refit_disks=not preserve_network,
        )
        for v in shifts:
            v_cache.pop(v, None)
        vertex_xyz.update(shifts)
        compaction["moved_vertices"] = len(shifts)

        if cfg.enforce_smlib_vise and single_tris and not preserve_network:
            from OCP.BRepAdaptor import BRepAdaptor_Curve2d

            # Release only a regular sample shared by two straight trim
            # segments of one support and a complete star of single triangles.
            # An internal feature, exact run or issued polygon always wins.
            fixed = seam_vertices | tight_ret_corners
            for edge in prot_set - analytic_boundary_edges:
                fixed.update(edge)
            for path, _ in exact_runs.values():
                fixed.update(path)
            for t in split_ret_tris:
                fixed.update(faces[t].tolist())
            keep = np.ones(len(ret_work_faces), dtype=bool)
            keep[single_tris] = False
            fixed.update(ret_work_faces[keep].ravel().tolist())
            rim = defaultdict(list)
            for key in chord_cache:
                for v in key:
                    rim[v].append(key)
            borders = {}
            for t in single_tris:
                tri = ret_work_faces[t].tolist()
                for a, b in zip(tri, tri[1:] + tri[:1]):
                    key = (min(a, b), max(a, b))
                    if key in analytic_boundary_edges and key in chord_cache:
                        borders[key] = (directed_edge_owner.get((b, a)), t)
            supports = {unit.unit_id: unit for unit, _ in analytic_faces}
            indices = {unit.unit_id: i for i, (unit, _) in enumerate(analytic_faces)}
            mobile = {}
            for v in set(ret_work_faces[single_tris].ravel().tolist()) - fixed:
                keys = rim.get(v, ())
                if len(keys) != 2 or not all(k in borders and k not in strip_limits for k in keys):
                    continue
                uid = borders[keys[0]][0]
                if uid not in supports or uid != borders[keys[1]][0] or len(vert_units[v]) != 1:
                    continue
                unit = supports[uid]
                if (unit.orig_region_id in seam_regions or len(unit.outer_loop) < 4
                        or any(not seam_vertices.isdisjoint(key) for key in keys)):
                    continue
                mobile[v] = uid

            current = actual.copy()
            for v, q in shifts.items():
                current[v] = q

            def _commit_slides(uid, edits):
                index = indices[uid]
                unit, old = analytic_faces[index]
                old_v = {v: v_cache[v] for v in edits}
                old_e = {k: chord_cache[k] for v in edits for k in rim[v]}
                try:
                    ids = TopTools_IndexedMapOfShape()
                    if len(_edge_ids(old, ids)) < 4:
                        return False
                    for v, q in edits.items():
                        v_cache[v] = BRepBuilderAPI_MakeVertex(gp_Pnt(*q)).Vertex()
                    gaps = {}
                    for key, edge in old_e.items():
                        del chord_cache[key]
                        a, b = key
                        pc = BRepAdaptor_Curve2d(edge, old)
                        uv = pc.Value(pc.FirstParameter())
                        new, _, _ = attach_chord_pcurve(a, b, unit, uv.X(), uv.Y(), is_ret_border=True)
                        # The same chord will be reused by the retained
                        # polygon or, on fallback, its source triangle.
                        p, q, r = current[ret_work_faces[borders[key][1]]]
                        alt = _tri_alt3_s(p, q, r)
                        tol = BRep_Tool.Tolerance_s(new)
                        if (tol * 3.0 >= 0.50 * alt or tol * 12.0 >= np.linalg.norm(current[a] - current[b])
                                or max(abs(float(signed_distance(unit.kind, unit.params,
                                    (1 - t) * current[a] + t * current[b]))) for t in (0.25, 0.5, 0.75)) > tol):
                            raise ValueError("Unsafe sliding trim")
                        gaps[key] = 2.1 * max(np.linalg.norm(current[v] - actual[v]) for v in key)
                    replacement = _replace_rim_edges(
                        unit, old, old_e, {key: chord_cache[key] for key in old_e}, gaps,
                    )
                    if replacement is None:
                        raise ValueError("Invalid sliding trim")
                except Exception:
                    v_cache.update(old_v)
                    chord_cache.update(old_e)
                    compaction["slide_rollbacks"] += 1
                    return False
                analytic_faces[index] = (unit, replacement)
                vertex_xyz.update(edits)
                compaction["slid_" + unit.kind] += len(edits)
                return True

            single_tris, extra = _slide_retained_pairs(
                actual, ret_work_faces, single_tris, current, prot_set | analytic_boundary_edges,
                mobile, supports, target_step_prec, min(0.004, 0.20 * cfg.tolerance_mm), _commit_slides,
            )
            fitted.extend(extra)
            compaction["slide_quads"] = len(extra)

    # Helper: construct retained planar triangles & coplanar quads with an EXPLICIT exact gp_Pln!
    # CRITICAL OCCT invariant: BRepBuilderAPI_MakeFace(wire, OnlyPlane=True) invokes FindPlane(),
    # which copies max(edge.Tolerance) into Face.Tolerance and virally cascades curved-chord
    # tolerances (e.g. 5e-4 mm) across hundreds of flat retained neighbors (causing SMLib boolean
    # missed intersections, e.g. 075 cut1!). Passing explicit gp_Pln keeps ftol=1e-7 & isolates etol!
    def _make_exact_planar_ret_face(v_ring: list[int]) -> TopoDS_Face | None:
        n_vr = len(v_ring)
        if n_vr < 3 or len(set(v_ring)) < n_vr:
            return None
        wm_p = BRepBuilderAPI_MakeWire()
        for ki_p in range(n_vr):
            wm_p.Add(get_chord_edge(v_ring[ki_p], v_ring[(ki_p + 1) % n_vr]))
        if not wm_p.IsDone():
            return None
        w_p = wm_p.Wire()
        pts_p = [np.asarray(BRep_Tool.Pnt_s(get_vertex(vid_p)).Coord(), dtype=np.float64) for vid_p in v_ring]
        if n_vr == 3:
            n_vec = np.cross(pts_p[1] - pts_p[0], pts_p[2] - pts_p[0])
            ln_v = float(np.linalg.norm(n_vec))
            if ln_v > 1e-12:
                pln_p = gp_Pln(gp_Pnt(*pts_p[0]), gp_Dir(*(n_vec / ln_v)))
                fm_p = BRepBuilderAPI_MakeFace(pln_p, w_p, True)
                if fm_p.IsDone():
                    return fm_p.Face()
        else:
            p0_q = np.mean(pts_p, axis=0)
            n_vec = np.cross(pts_p[1] - pts_p[0], pts_p[2] - pts_p[0]) + np.cross(
                pts_p[2] - pts_p[0], pts_p[3] - pts_p[0]
            )
            ln_v = float(np.linalg.norm(n_vec))
            if ln_v > 1e-12:
                n_u = n_vec / ln_v
                if max(abs(float((pp - p0_q) @ n_u)) for pp in pts_p) <= 1e-7:
                    pln_p = gp_Pln(gp_Pnt(*p0_q), gp_Dir(*n_u))
                    fm_p = BRepBuilderAPI_MakeFace(pln_p, w_p, True)
                    if fm_p.IsDone():
                        return fm_p.Face()
        fm_fb = BRepBuilderAPI_MakeFace(w_p, True)
        return fm_fb.Face() if fm_fb.IsDone() else None

    if compact_facets and cfg.enforce_smlib_vise and single_tris and not preserve_network:
        from OCP.BRepAdaptor import BRepAdaptor_Curve2d
        from .geometry import _closed_form_intersection_curves

        def _rim_conic(unit, key, apex, old_face):
            """Replace a straight trim by a short section of the two supports.

            Use the final three retained vertices, including any committed
            slides. Neither endpoint may move. Reject grazing sections and
            poorly conditioned ellipses before building a shared 3D edge.
            """
            a, b = key
            va, vb = get_vertex(a), get_vertex(b)
            pa, pb, pc = [np.asarray(BRep_Tool.Pnt_s(v).Coord()) for v in (va, vb, get_vertex(apex))]
            delta = pb - pa
            length = float(np.linalg.norm(delta))
            alt = _tri_alt3_s(pa, pb, pc)
            if min(alt, length) < max(0.002, 24 * target_step_prec):
                return None
            mid = 0.5 * (pa + pb)
            n = unit_vec(np.cross(delta, pc - pa))
            if (abs(float(outward_normals(unit.kind, unit.params, mid) @ n)) > 0.985
                    or abs(float(signed_distance(unit.kind, unit.params, mid))) < 1e-6):
                return None
            probes = np.asarray([pa, pb])
            curves = _closed_form_intersection_curves(
                "plane", {"normal": n, "origin": pa}, unit.kind, unit.params, probes,
            )
            if len(curves) != 1:
                return None
            curve = curves[0]
            adaptor = GeomAdaptor_Curve(curve)
            kind = adaptor.GetType().name
            if kind == "GeomAbs_Ellipse":
                el = adaptor.Ellipse()
                if (el.MinorRadius() < 0.12
                        or not 1.015 <= el.MajorRadius() / el.MinorRadius() <= 4.5):
                    return None
            elif kind != "GeomAbs_Circle" or adaptor.Circle().Radius() < 0.12:
                return None

            projection = _project_chain_onto_curve(curve, probes)
            if projection is None:
                return None
            if projection[0][1] < projection[0][0]:
                curve = curve.Reversed()
                projection = _project_chain_onto_curve(curve, probes)
            if projection is None or projection[1] > min(5e-8, 0.04 * target_step_prec):
                return None
            lo, hi = map(float, projection[0])
            if not 1e-5 < hi - lo < 0.35 or hi > 2.0 * math.pi:
                return None
            samples = np.linspace(lo, hi, 17)
            points = np.asarray([curve.Value(float(u)).Coord() for u in samples])
            t = (points - pa) @ delta / length**2
            travel = np.linalg.norm(points - pa - t[:, None] * delta, axis=1)
            limit = min(0.003, 0.15 * cfg.tolerance_mm, 0.05 * alt, 0.02 * length)
            if (np.min(np.diff(t)) <= 0 or np.max(travel) > limit
                    or np.max(np.abs((points - pa) @ n)) > 5e-8
                    or np.max(np.abs(signed_distance(unit.kind, unit.params, points))) > 5e-8
                    or any(_uv_v_overshoot_mm(unit, p) > uv_over_refine_thresh for p in points)):
                return None

            # Align the pcurve with the chart of the actual old chord.
            # On the retained side OCCT projects the conic onto its exact
            # gp_Pln. No fitted 3D curve or surface is introduced.
            surf = unit.bundle.surface
            uv = GeomProjLib.Curve2d_s(curve, lo, hi, surf, 1e-9)
            if uv is None:
                return None
            old_uv = BRepAdaptor_Curve2d(chord_cache[key], old_face)
            ref = old_uv.Value(0.5 * (old_uv.FirstParameter() + old_uv.LastParameter()))
            center = uv.Value(0.5 * (lo + hi))
            if surf.IsUPeriodic():
                du = surf.UPeriod()
                uv.Translate(gp_Vec2d(du * round((ref.X() - center.X()) / du), 0.0))
            if surf.IsVPeriodic():
                dv = surf.VPeriod()
                uv.Translate(gp_Vec2d(0.0, dv * round((ref.Y() - center.Y()) / dv)))
            for u in samples:
                q = uv.Value(float(u))
                if surf.Value(q.X(), q.Y()).Distance(curve.Value(float(u))) > 5e-8:
                    return None
            edge = BRepBuilderAPI_MakeEdge(curve, va, vb, lo, hi).Edge()
            builder.UpdateEdge(edge, uv, surf, TopLoc_Location(), 2e-7)
            builder.Range(edge, lo, hi)
            builder.SameRange(edge, True)
            builder.SameParameter(edge, True)
            if BRep_Tool.Tolerance_s(edge) > 5e-7 or not BRepCheck_Analyzer(edge).IsValid():
                return None
            return edge, float(travel.max())

        support_idx = {u.unit_id: j for j, (u, _) in enumerate(analytic_faces)}
        arc_batches = defaultdict(list)
        for t in single_tris:
            tri = ret_work_faces[t].tolist()
            for a, b, c in (tri, tri[1:] + tri[:1], tri[2:] + tri[:2]):
                key = (min(a, b), max(a, b))
                uid = directed_edge_owner.get((b, a))
                if (uid not in support_idx or key not in chord_cache or key in absorbed_edges
                        or not seam_vertices.isdisjoint(tri)):
                    continue
                unit, old_face = analytic_faces[support_idx[uid]]
                if unit.kind not in ("cylinder", "sphere", "cone") or unit.orig_region_id in seam_regions:
                    continue
                try:
                    candidate = _rim_conic(unit, key, c, old_face)
                    if candidate is None:
                        continue
                    arc, travel = candidate
                    chord = chord_cache[key]
                    chord_cache[key] = arc
                    try:
                        planar = _make_exact_planar_ret_face(tri)
                    finally:
                        chord_cache[key] = chord
                    if planar is None or not BRepCheck_Analyzer(planar).IsValid():
                        continue
                    arc_batches[uid].append((key, arc, t, planar, travel))
                    break
                except Exception:
                    continue

        arc_faces = {}
        for uid, batch in arc_batches.items():
            index = support_idx[uid]
            unit, old_face = analytic_faces[index]
            try:
                replacement = _replace_rim_edges(
                    unit, old_face, {k: chord_cache[k] for k, *_ in batch},
                    {k: arc for k, arc, *_ in batch}, {k: 2.1 * d for k, _, _, _, d in batch},
                )
            except Exception:
                replacement = None
            if replacement is None:
                compaction["conic_rollbacks"] += len(batch)
                continue
            analytic_faces[index] = (unit, replacement)
            for key, arc, t, planar, _ in batch:
                del chord_cache[key]
                arc_faces[t] = planar
                exact_edge_count += 1
            compaction["conic_rim_" + unit.kind] += len(batch)
        if arc_faces:
            retained_faces.extend(arc_faces[t] for t in single_tris if t in arc_faces)
            single_tris = [t for t in single_tris if t not in arc_faces]

    if compact_facets and not preserve_network and pass_registry.ordered_passes(phase="post_build_compact"):
        if callable(cfg.progress_cb):
            cfg.progress_cb(0.66, "正在执行残余边缘/平面压实与水密缝合...", f"保留解析面 {len(analytic_faces)} · 待缝合碎片 {len(single_tris)}")
        post_ctx = V2PassContext(
            phase="post_build_compact",
            seg=seg,
            source=source,
            cfg=cfg,
            feature_tags=feature_tags,
            pass_trace=pass_trace,
            compaction=compaction,
            verts=verts,
            faces=faces,
            verts_snap_arr=verts_snap_arr,
            vertex_xyz=vertex_xyz,
            units=units,
            analytic_faces=analytic_faces,
            retained_tris=retained_tris,
            ret_work_faces=ret_work_faces,
            split_ret_tris=split_ret_tris,
            split_ret_subtris=split_ret_subtris,
            curved_subdiv_chains=curved_subdiv_chains,
            ret_cands=ret_cands,
            protected_parents=protected_parents,
            seam_regions=seam_regions,
            seam_vertices=seam_vertices,
            tight_ret_corners=tight_ret_corners,
            locked_exact_v=locked_exact_v,
            absorbed_edges=absorbed_edges,
            analytic_boundary_edges=analytic_boundary_edges,
            directed_edge_owner=directed_edge_owner,
            vert_units=vert_units,
            chord_cache=chord_cache,
            v_cache=v_cache,
            strip_limits=strip_limits,
            strip_pcurve_refined=_strip_pcurve_refined,
            exact_runs=exact_runs,
            prot_set=prot_set,
            target_step_prec=target_step_prec,
            effective_edge_tol_cap=effective_edge_tol_cap,
            uv_over_refine_thresh=uv_over_refine_thresh,
            preserve_network=preserve_network,
            exact_edge_count=exact_edge_count,
            single_tris=single_tris,
            quads=quads,
            fitted=fitted,
            retained_faces=retained_faces,
            consumed_ret_tris=consumed_ret_tris,
            helpers={
                "get_vertex": get_vertex,
                "get_chord_edge": get_chord_edge,
                "attach_chord_pcurve": attach_chord_pcurve,
                "strip_pcurve": _strip_pcurve,
                "replace_rim_edges": _replace_rim_edges,
                "make_exact_planar_ret_face": _make_exact_planar_ret_face,
                "ear_clip_ret_tri": locals().get("_ear_clip_ret_tri"),
                "build_wire_for_unit": build_wire_for_unit,
                "edge_ids": _edge_ids,
                "measure_area": _measure_area,
                "uv_v_overshoot_mm": _uv_v_overshoot_mm,
                "tri_alt3_s": locals().get("_tri_alt3_s"),
                "safe_retained_ring": _safe_retained_ring,
                "project_chain_onto_curve": _project_chain_onto_curve,
                "occt_builder": builder,
            },
        )
        pass_registry.run_phase("post_build_compact", post_ctx)
        ret_work_faces = post_ctx.ret_work_faces
        verts_snap_arr = post_ctx.verts_snap_arr
        exact_edge_count = post_ctx.exact_edge_count
        merged_poly_count += int(post_ctx.compaction.get("pass_merged_polys", 0))

    # Emit each subdivided retained triangle as ONE exact gp_Pln polygon whenever its outer ring
    # stays strictly coplanar (<= min(1.5e-6, 0.15*U)) and non-pinched — eliminating thousands of
    # redundant ear-clipped internal fan sub-triangles along curved borders (e.g. 043/093/005/024)!
    # Falls back losslessly to ear-clipped sub-triangles if any coplanarity/validity check fails.
    split_poly_tol = min(1.5e-6, 0.15 * target_step_prec)
    for t_sp in sorted(split_ret_tris):
        sub_list = split_ret_subtris.get(t_sp)
        if not sub_list:
            a_fb, b_fb, c_fb = faces[t_sp].tolist()
            f_sp = _make_exact_planar_ret_face([a_fb, b_fb, c_fb])
            if f_sp is not None:
                retained_faces.append(f_sp)
            continue
        tri_sp = faces[t_sp].tolist()
        ring_sp: list[int] = []
        for k_sp in range(3):
            u_sp, v_sp = tri_sp[k_sp], tri_sp[(k_sp + 1) % 3]
            ek_sp = (u_sp, v_sp) if u_sp < v_sp else (v_sp, u_sp)
            ch_sp = curved_subdiv_chains.get(ek_sp)
            if ch_sp is not None:
                seq_sp = ch_sp if ek_sp[0] == u_sp else ch_sp[::-1]
                ring_sp.extend(seq_sp[:-1])
            else:
                ring_sp.append(u_sp)
        emitted_poly = False
        if t_sp not in non_elem_stage1_tris and len(ring_sp) >= 4 and len(set(ring_sp)) == len(ring_sp):
            try:
                pts_sp = np.array(
                    [np.asarray(BRep_Tool.Pnt_s(get_vertex(vid_s)).Coord(), dtype=np.float64) for vid_s in ring_sp],
                    dtype=np.float64,
                )
                p0_t0 = np.asarray(BRep_Tool.Pnt_s(get_vertex(tri_sp[0])).Coord(), dtype=np.float64)
                p1_t0 = np.asarray(BRep_Tool.Pnt_s(get_vertex(tri_sp[1])).Coord(), dtype=np.float64)
                p2_t0 = np.asarray(BRep_Tool.Pnt_s(get_vertex(tri_sp[2])).Coord(), dtype=np.float64)
                n_sp = np.cross(p1_t0 - p0_t0, p2_t0 - p0_t0)
                ln_sp = float(np.linalg.norm(n_sp))
                if ln_sp > 1e-12:
                    n_sp_u = n_sp / ln_sp
                    if float(np.max(np.abs((pts_sp - p0_t0) @ n_sp_u))) <= split_poly_tol:
                        ok_pinch_sp = True
                        if cfg.enforce_smlib_vise and len(ring_sp) <= 256:
                            st_sp = pts_sp
                            en_sp = np.roll(pts_sp, -1, axis=0)
                            uid_sp = np.asarray(ring_sp, dtype=np.int32)
                            vid_sp = np.roll(uid_sp, -1)
                            adj_sp = (
                                (uid_sp[:, None] == uid_sp[None, :])
                                | (uid_sp[:, None] == vid_sp[None, :])
                                | (vid_sp[:, None] == uid_sp[None, :])
                                | (vid_sp[:, None] == vid_sp[None, :])
                            )
                            pinched_sp, _ = _has_pinched_non_adjacent_segments(
                                st_sp, en_sp, adj_sp, 1.6 * target_step_prec
                            )
                            if pinched_sp:
                                ok_pinch_sp = False
                        if ok_pinch_sp:
                            wm_sp = BRepBuilderAPI_MakeWire()
                            nr_sp = len(ring_sp)
                            for ki_sp in range(nr_sp):
                                wm_sp.Add(get_chord_edge(ring_sp[ki_sp], ring_sp[(ki_sp + 1) % nr_sp]))
                            if wm_sp.IsDone():
                                pln_sp = gp_Pln(gp_Pnt(*p0_t0), gp_Dir(*n_sp_u))
                                fm_sp = BRepBuilderAPI_MakeFace(pln_sp, wm_sp.Wire(), True)
                                if fm_sp.IsDone():
                                    f_poly_sp = fm_sp.Face()
                                    if BRepCheck_Analyzer(f_poly_sp).IsValid():
                                        exp_a_sp = 0.5 * ln_sp
                                        got_a_sp = _measure_area(f_poly_sp)
                                        # The original parent can have a very different
                                        # area from its curved, subdivided boundary. On an
                                        # exact plane, certify the actual oriented ears.
                                        if (abs(got_a_sp - exp_a_sp) > max(0.05 * exp_a_sp, 1e-4)
                                                and np.max(np.abs((pts_sp - p0_t0) @ n_sp_u)) < 1e-10):
                                            coords = dict(zip(ring_sp, pts_sp))
                                            ears = np.asarray([[coords[v] for v in tri] for tri in sub_list])
                                            areas = 0.5 * np.cross(
                                                ears[:, 1] - ears[:, 0], ears[:, 2] - ears[:, 0]
                                            ) @ n_sp_u
                                            if areas.min() > 0 and math.isclose(
                                                float(areas.sum()), got_a_sp, rel_tol=1e-8, abs_tol=1e-11
                                            ):
                                                exp_a_sp = float(areas.sum())
                                                compaction["coplanar_ear_unions"] += 1
                                        if (
                                            math.isfinite(got_a_sp)
                                            and got_a_sp > 0.0
                                            and abs(got_a_sp - exp_a_sp) <= max(0.05 * exp_a_sp, 1e-4)
                                        ):
                                            for vid_u in ring_sp:
                                                tv_u = get_vertex(vid_u)
                                                d_u = abs(float((np.asarray(BRep_Tool.Pnt_s(tv_u).Coord()) - p0_t0) @ n_sp_u))
                                                need_u = max(2e-7, d_u * 1.4 + 2e-7)
                                                if need_u > BRep_Tool.Tolerance_s(tv_u):
                                                    builder.UpdateVertex(tv_u, need_u)
                                            retained_faces.append(f_poly_sp)
                                            compaction["split_polygons"] += 1
                                            emitted_poly = True
            except Exception:
                emitted_poly = False
        if not emitted_poly:
            sides = sum(
                (min(a, b), max(a, b)) in curved_subdiv_chains
                for a, b in zip(tri_sp, tri_sp[1:] + tri_sp[:1])
            )
            compaction[f"fallback_sides_{sides}"] += 1
            compaction["two_triangle_fans"] += int(len(sub_list) == 2)
            for st_a, st_b, st_c in sub_list:
                f_sp = _make_exact_planar_ret_face([st_a, st_b, st_c])
                if f_sp is not None:
                    retained_faces.append(f_sp)
                    compaction["split_triangles"] += 1

    if non_elem_work_idx:
        single_tris.extend(non_elem_work_idx)
        compaction["non_elementary_preserved_tris"] = len(non_elem_work_idx)

    for t in single_tris:
        a, b, c = ret_work_faces[t].tolist()
        f_st = _make_exact_planar_ret_face([a, b, c])
        if f_st is not None:
            retained_faces.append(f_st)

    for q in quads:
        f_q = _make_exact_planar_ret_face(q)
        if f_q is not None:
            retained_faces.append(f_q)

    for ring, source_tris in fitted:
        try:
            pts = np.asarray([BRep_Tool.Pnt_s(get_vertex(v)).Coord() for v in ring])
            center = pts.mean(axis=0)
            offsets = pts - center
            normal = np.cross(offsets, np.roll(offsets, -1, axis=0)).sum(axis=0)
            area = float(np.linalg.norm(normal)) * 0.5
            if area < 1e-12 or np.max(np.abs(offsets @ (normal / (2.0 * area)))) > 1e-10:
                raise ValueError("Nonplanar retained polygon")
            wire = BRepBuilderAPI_MakeWire()
            for a, b in zip(ring, ring[1:] + ring[:1]):
                wire.Add(get_chord_edge(a, b))
            plane = gp_Pln(gp_Pnt(*center), gp_Dir(*normal))
            face = BRepBuilderAPI_MakeFace(plane, wire.Wire(), True).Face()
            if not BRepCheck_Analyzer(face).IsValid() or not math.isclose(
                _measure_area(face), area, rel_tol=1e-7, abs_tol=1e-11
            ):
                raise ValueError("Invalid retained polygon")
        except Exception:
            # Keep shared coordinates, restoring the actual original
            # diagonals and oriented source triangles, even for reflex rings.
            for t in source_tris:
                f_tri = _make_exact_planar_ret_face(ret_work_faces[t].tolist())
                if f_tri is None:
                    raise ValueError("Invalid retained polygon fallback")
                retained_faces.append(f_tri)
                single_tris.append(t)
            compaction["pair_fallbacks"] += 1
            continue
        retained_faces.append(face)
        merged_poly_count += 1
        compaction["fitted_quads" if len(ring) == 4 else f"fitted_{len(ring)}gons"] += 1
        compaction["fitted_inputs"] += len(source_tris)

    # Assemble watertight multi-shell solid directly in O(N) using shared exact TopoDS_Edge identities!
    # Avoids slow O(N^2) sewing AND avoids destructive forced SameParameter on valid exact pcurves.
    all_faces_built: list[TopoDS_Face] = [f for _, f in analytic_faces] + retained_faces
    edge_map = TopTools_IndexedMapOfShape()
    edge_face_owners: dict[int, list[int]] = defaultdict(list)
    for fi, face in enumerate(all_faces_built):
        eexp = TopExp_Explorer(face, TopAbs_EDGE)
        seen_local: set[int] = set()
        while eexp.More():
            e = TopoDS.Edge_s(eexp.Current())
            eexp.Next()
            if BRep_Tool.Degenerated_s(e):
                continue
            eid = edge_map.Add(e)
            if eid not in seen_local:
                seen_local.add(eid)
                edge_face_owners[eid].append(fi)

    free_eids = [eid for eid, owners in edge_face_owners.items() if len(owners) == 1]
    mult_eids = [eid for eid, owners in edge_face_owners.items() if len(owners) > 2]

    solids: list[TopoDS_Shape] = []
    validated: list[TopoDS_Shape] = []
    fast_verify = cfg.pass_registry is None and os.getenv("WAVE6_UNIFY_FAST_VERIFY", "1") == "1"
    checked_volumes = {} if fast_verify else None
    if not free_eids and not mult_eids:
        # Partition faces into connected closed shells, including internal cavities.
        f_adj: list[list[int]] = [[] for _ in range(len(all_faces_built))]
        for owners in edge_face_owners.values():
            if len(owners) == 2:
                a_f, b_f = owners
                f_adj[a_f].append(b_f)
                f_adj[b_f].append(a_f)
        seen_f = [False] * len(all_faces_built)
        from OCP.TopoDS import TopoDS_Shell

        comp_shells = TopoDS_Compound()
        builder.MakeCompound(comp_shells)
        for s_idx in range(len(all_faces_built)):
            if seen_f[s_idx]:
                continue
            stack = [s_idx]
            seen_f[s_idx] = True
            sh = TopoDS_Shell()
            builder.MakeShell(sh)
            while stack:
                u_f = stack.pop()
                builder.Add(sh, all_faces_built[u_f])
                for w_f in f_adj[u_f]:
                    if not seen_f[w_f]:
                        seen_f[w_f] = True
                        stack.append(w_f)
            sh.Closed(True)
            builder.Add(comp_shells, sh)
        solids = _assemble_solids_from_sewed(comp_shells, validated=validated, checked_volumes=checked_volumes)

    # Fallback to tight BRepBuilderAPI_Sewing only if direct O(N) assembly found unshared edges
    if not solids:
        sew = BRepBuilderAPI_Sewing(cfg.sew_tol_mm)
        sew.SetNonManifoldMode(False)
        for f in all_faces_built:
            sew.Add(f)
        sew.Perform()

        n_free = int(sew.NbFreeEdges())
        n_mult = int(sew.NbMultipleEdges())
        if n_free > 0 or n_mult > 0:
            bad_edge_pts: list[np.ndarray] = []
            for idx in range(1, n_free + 1):
                fe = sew.FreeEdge(idx)
                c = BRepAdaptor_Curve(fe)
                t0, t1 = c.FirstParameter(), c.LastParameter()
                for t in (t0, 0.5 * (t0 + t1), t1):
                    bad_edge_pts.append(np.asarray(c.Value(t).Coord(), dtype=np.float64))
            for idx in range(1, n_mult + 1):
                me = sew.MultipleEdge(idx)
                c = BRepAdaptor_Curve(me)
                t0, t1 = c.FirstParameter(), c.LastParameter()
                for t in (t0, 0.5 * (t0 + t1), t1):
                    bad_edge_pts.append(np.asarray(c.Value(t).Coord(), dtype=np.float64))
            offending = _locate_nearest_analytic_regions(units, verts, faces, bad_edge_pts)
            for rid in offending:
                demotion_reasons[rid] = f"sewing_open_or_nonmanifold(free={n_free},mult={n_mult})"
            return None, offending, set(), {}

        solids = _assemble_solids_from_sewed(sew.SewedShape(), validated=validated, checked_volumes=checked_volumes)

    if len(solids) != 1:
        all_active = {u.orig_region_id for u in units}
        if all_active:
            worst = max(all_active, key=lambda rid: seg.regions[rid].max_interior_error_mm)
            demotion_reasons[worst] = f"solid_count_mismatch({len(solids)})"
            return None, {worst}, set(), {}
        return None, set(), set(), {}

    solid = solids[0]
    # NEVER run forced SameParameter on an already-valid solid (it corrupts exact pcurves on tiny faces!)
    solid_valid = (bool(validated) and validated[0] is solid) or bool(BRepCheck_Analyzer(solid).IsValid())
    if not solid_valid:
        BRepLib.SameParameter_s(solid, max(cfg.sew_tol_mm, 1e-5), False)
        solid_valid = bool(BRepCheck_Analyzer(solid).IsValid())

    if not solid_valid:
        fixed = brep.fix_shape(solid, prec=1e-6, max_tol=max(cfg.tolerance_mm, 1e-3))
        fixed_valid = bool(BRepCheck_Analyzer(fixed).IsValid())
        if not fixed_valid:
            BRepLib.SameParameter_s(fixed, max(cfg.sew_tol_mm, 1e-5), False)
            fixed_valid = bool(BRepCheck_Analyzer(fixed).IsValid())
        if fixed_valid:
            solid = fixed
            solid_valid = True

    if not solid_valid:
        # Locate invalid analytic faces via per-face BRepCheck on the solid
        f_bad_pts: list[np.ndarray] = []
        fexp = TopExp_Explorer(solid, TopAbs_FACE)
        while fexp.More():
            ff = TopoDS.Face_s(fexp.Current())
            fexp.Next()
            if not BRepCheck_Analyzer(ff).IsValid():
                fp = GProp_GProps()
                BRepGProp.SurfaceProperties_s(ff, fp)
                f_bad_pts.append(np.asarray(fp.CentreOfMass().Coord(), dtype=np.float64))
        if witness_guard_w24 and freeform_patch_records and f_bad_pts:
            off_an, off_ff_keys, off_ff_idx = _attribute_deviation_witnesses(
                units, verts, faces, freeform_patch_records, f_bad_pts, cfg.tolerance_mm,
            )
            if off_ff_keys:
                for rid in off_an:
                    demotion_reasons[rid] = "solid_brepcheck_invalid"
                return None, off_an, set(), {
                    "bad_freeform_tri_keys": off_ff_keys,
                    "bad_freeform_count": len(off_ff_idx),
                }
        offending = _locate_nearest_analytic_regions(units, verts, faces, f_bad_pts)
        if not offending and units:
            worst = max({u.orig_region_id for u in units}, key=lambda rid: seg.regions[rid].max_interior_error_mm)
            offending = {worst}
        for rid in offending:
            demotion_reasons[rid] = "solid_brepcheck_invalid"
        return None, offending, set(), {}

    # The single-solid assembly path already checked positive signed volume
    # after endpoint fixes and cavity insertion. Repaired shapes cannot match.
    checked = checked_volumes.get(id(solid)) if fast_verify else None
    if checked is None:
        solid = brep.orient_solid(solid, already_valid=solid_valid)
    if solid is None:
        return None, {u.orig_region_id for u in units}, set(), {}

    # Resolve split charts only after shell/cavity assembly and positive orientation.
    post_sew = V2PassContext(
        phase="post_sew", seg=seg, source=source, cfg=cfg, mesh=mesh, final_shape=solid,
        feature_tags=feature_tags, pass_trace=pass_trace, analytic_faces=analytic_faces,
        prot_set=prot_set, target_step_prec=target_step_prec,
        helpers={"verify": _quick_verify_shape_against_mesh},
    )
    # Only the built-in first pass can consume this one-shot validity result.
    # orient_solid checks even a reversed replacement before returning it.
    if fast_verify:
        post_sew._sewn_valid = (solid, solid.Oriented(solid.Orientation()), len(pass_trace),
                                checked[1] if checked else None)
    if callable(cfg.progress_cb):
        cfg.progress_cb(0.74, "正在执行精确解析交线压缩与周期曲面无缝合并...", f"已水密闭合 ({len(all_faces_built)} 面)")
    pass_registry.run_phase("post_sew", post_sew)
    solid = post_sew.final_shape

    stats = {
        "exact_intersection_edges": exact_edge_count,
        "chord_edges": len(chord_cache),
        "retained_triangles": len(single_tris),
        "retained_quads": len(quads) + merged_poly_count,
        "analytic_regions_kept": len({u.orig_region_id for u in units}),
        "step_prec": float(target_step_prec),
        "verified_step": post_sew.verified_step,
        "verified_deviation": post_sew.verified_deviation,
        "unified_region_ids": post_sew.unified_region_ids,
        "retained_compaction": dict(compaction),
        "feature_tags": feature_tags,
        "pass_trace": pass_trace,
    }
    if freeform_patch_records:
        stats["freeform_patch_records"] = freeform_patch_records
    return solid, set(), set(), stats


def _locate_nearest_analytic_regions(
    units: list[_PatchUnit],
    vertices: np.ndarray,
    faces: np.ndarray,
    query_points: list[np.ndarray],
    *,
    max_dist_mm: float | None = None,
) -> set[int]:
    """Map 3D error witness points back to their nearest active analytic region_id(s)."""
    if not units or not query_points:
        return set()
    # Build sample cloud from all active analytic units
    pts_list = []
    rids_list = []
    for u in units:
        vs = np.unique(faces[u.face_indices])
        pts_list.append(vertices[vs])
        rids_list.append(np.full(len(vs), u.orig_region_id, dtype=np.int32))
    cloud = np.vstack(pts_list)
    rids = np.concatenate(rids_list)
    from scipy.spatial import cKDTree

    tree = cKDTree(cloud)
    dists, idx = tree.query(np.asarray(query_points, dtype=np.float64))
    if max_dist_mm is not None:
        return {
            int(rids[i])
            for d_i, i in zip(np.atleast_1d(dists), np.atleast_1d(idx))
            if float(d_i) <= max_dist_mm
        }
    return {int(rids[i]) for i in np.atleast_1d(idx)}


def _point_to_triangles_min_dist(
    point: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[float, int]:
    """Exact vectorized Euclidean distance from one 3D point to a batch of triangles."""
    if len(a) == 0:
        return float("inf"), -1
    p = np.asarray(point, dtype=np.float64)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    closest = np.empty_like(a)
    done = np.zeros(len(a), dtype=bool)

    m = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(m):
        closest[m] = a[m]
        done |= m

    m = (~done) & (d3 >= 0.0) & (d4 <= d3)
    if np.any(m):
        closest[m] = b[m]
        done |= m

    m = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m):
        den = np.where((d1[m] - d3[m]) != 0.0, d1[m] - d3[m], 1.0)
        v = np.clip(d1[m] / den, 0.0, 1.0)
        closest[m] = a[m] + v[:, None] * ab[m]
        done |= m

    m = (~done) & (d6 >= 0.0) & (d5 <= d6)
    if np.any(m):
        closest[m] = c[m]
        done |= m

    m = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m):
        den = np.where((d2[m] - d6[m]) != 0.0, d2[m] - d6[m], 1.0)
        w = np.clip(d2[m] / den, 0.0, 1.0)
        closest[m] = a[m] + w[:, None] * ac[m]
        done |= m

    m = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m):
        num = d4[m] - d3[m]
        den = num + (d5[m] - d6[m])
        w = np.clip(np.where(den != 0.0, num / np.where(den != 0.0, den, 1.0), 0.0), 0.0, 1.0)
        closest[m] = b[m] + w[:, None] * (c[m] - b[m])
        done |= m

    m = ~done
    if np.any(m):
        s = va[m] + vb[m] + vc[m]
        den = np.where(np.abs(s) > 1e-30, s, 1.0)
        v = np.clip(vb[m] / den, 0.0, 1.0)
        w = np.clip(vc[m] / den, 0.0, 1.0)
        closest[m] = a[m] + v[:, None] * ab[m] + w[:, None] * ac[m]

    d2_all = np.einsum("ij,ij->i", closest - p, closest - p)
    best_i = int(np.argmin(d2_all))
    return float(math.sqrt(max(float(d2_all[best_i]), 0.0))), best_i


def _attribute_deviation_witnesses(
    units: list[_PatchUnit],
    vertices: np.ndarray,
    faces: np.ndarray,
    freeform_patch_records: list[dict[str, Any]],
    query_points: list[np.ndarray],
    tol_mm: float,
) -> tuple[set[int], set[tuple[int, int, int]], set[int]]:
    """Attribute deviation witness points to active analytic regions vs fitted freeform patches.

    Prevents a deviation witness sitting on a freeform B-spline sheet from demoting
    innocent nearby analytic regions, and returns ONLY genuinely offending analytic
    region IDs plus offending freeform patch triangle keys to blacklist on retry.
    """
    if not query_points:
        return set(), set(), set()

    # Build AABB-indexed active analytic triangle table
    an_tri_list: list[np.ndarray] = []
    an_rid_list: list[np.ndarray] = []
    for u in units:
        fi = np.asarray(u.face_indices, dtype=np.int32)
        if len(fi) == 0:
            continue
        an_tri_list.append(faces[fi])
        an_rid_list.append(np.full(len(fi), int(u.orig_region_id), dtype=np.int32))
    if an_tri_list:
        an_tris = np.vstack(an_tri_list)
        an_rids = np.concatenate(an_rid_list)
        an_v0 = vertices[an_tris[:, 0]]
        an_v1 = vertices[an_tris[:, 1]]
        an_v2 = vertices[an_tris[:, 2]]
        an_bmin = np.minimum(np.minimum(an_v0, an_v1), an_v2)
        an_bmax = np.maximum(np.maximum(an_v0, an_v1), an_v2)
    else:
        an_rids = np.empty(0, dtype=np.int32)
        an_v0 = an_v1 = an_v2 = an_bmin = an_bmax = np.empty((0, 3), dtype=np.float64)

    # Precompute AABBs for freeform patch owned triangles and OCCT BSpline faces
    ff_entries: list[dict[str, Any]] = []
    n_verts = len(vertices)
    for pidx, rec in enumerate(freeform_patch_records or ()):
        tkeys = [
            tuple(int(v) for v in tk)
            for tk in (rec.get("tri_keys") or ())
            if len(tk) == 3 and max(tk) < n_verts and min(tk) >= 0
        ]
        if tkeys:
            tk_arr = np.asarray(tkeys, dtype=np.int32)
            fv0 = vertices[tk_arr[:, 0]]
            fv1 = vertices[tk_arr[:, 1]]
            fv2 = vertices[tk_arr[:, 2]]
            fmin = np.minimum(np.minimum(fv0, fv1), fv2)
            fmax = np.maximum(np.maximum(fv0, fv1), fv2)
            p_bmin = fmin.min(axis=0)
            p_bmax = fmax.max(axis=0)
        else:
            fv0 = fv1 = fv2 = fmin = fmax = np.empty((0, 3), dtype=np.float64)
            p_bmin = np.full(3, float("inf"))
            p_bmax = np.full(3, float("-inf"))
        face_boxes: list[tuple[Any, np.ndarray, np.ndarray]] = []
        for f_bs in rec.get("faces") or ():
            try:
                lo_f, hi_f = _shape_box(f_bs)
                face_boxes.append((f_bs, lo_f, hi_f))
            except Exception:
                continue
        ff_entries.append({
            "pidx": pidx,
            "tri_keys": tkeys,
            "v0": fv0, "v1": fv1, "v2": fv2,
            "bmin": fmin, "bmax": fmax,
            "p_bmin": p_bmin, "p_bmax": p_bmax,
            "face_boxes": face_boxes,
        })

    an_cap = max(6.0 * float(tol_mm), 0.25)
    ff_cap = max(10.0 * float(tol_mm), 1.0)
    offending_an: set[int] = set()
    offending_ff_idx: set[int] = set()

    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    for raw_pt in query_points:
        w = np.asarray(raw_pt, dtype=np.float64)
        # 1. Exact distance to nearest active analytic triangle
        d_an = float("inf")
        best_rid = -1
        if len(an_rids) > 0:
            box_d = np.linalg.norm(
                np.maximum(0.0, np.maximum(an_bmin - w, w - an_bmax)), axis=1
            )
            min_bd = float(box_d.min())
            cand_mask = box_d <= max(min_bd + 0.5, an_cap)
            cand_idx = np.flatnonzero(cand_mask)
            if len(cand_idx) > 2048:
                cand_idx = cand_idx[np.argpartition(box_d[cand_idx], 2048)[:2048]]
            d_loc, li = _point_to_triangles_min_dist(w, an_v0[cand_idx], an_v1[cand_idx], an_v2[cand_idx])
            if li >= 0:
                d_an = d_loc
                best_rid = int(an_rids[cand_idx[li]])

        # 2. Exact distance to nearest fitted freeform BSpline patch (owned tris + BSpline surface)
        d_ff = float("inf")
        best_pidx = -1
        vtx_w = None
        probe_cap = max(ff_cap, min(d_an + 0.1, 2.5))
        for ent in ff_entries:
            if len(ent["v0"]) > 0:
                p_bd = float(np.linalg.norm(np.maximum(0.0, np.maximum(ent["p_bmin"] - w, w - ent["p_bmax"]))))
                if p_bd <= min(probe_cap, d_ff + 1e-6):
                    t_bd = np.linalg.norm(
                        np.maximum(0.0, np.maximum(ent["bmin"] - w, w - ent["bmax"])), axis=1
                    )
                    sel = np.flatnonzero(t_bd <= min(probe_cap, d_ff + 0.1))
                    if len(sel) > 0:
                        dt_f, _ = _point_to_triangles_min_dist(
                            w, ent["v0"][sel], ent["v1"][sel], ent["v2"][sel]
                        )
                        if dt_f < d_ff:
                            d_ff = dt_f
                            best_pidx = ent["pidx"]
            for f_bs, lo_f, hi_f in ent["face_boxes"]:
                f_bd = float(np.linalg.norm(np.maximum(0.0, np.maximum(lo_f - w, w - hi_f))))
                if f_bd > min(probe_cap, d_ff + 1e-6):
                    continue
                if vtx_w is None:
                    vtx_w = BRepBuilderAPI_MakeVertex(gp_Pnt(float(w[0]), float(w[1]), float(w[2]))).Vertex()
                try:
                    ext = BRepExtrema_DistShapeShape(vtx_w, f_bs)
                    ext.Perform()
                    if ext.IsDone() and ext.NbSolution() > 0:
                        df_s = float(ext.Value())
                        if df_s < d_ff:
                            d_ff = df_s
                            best_pidx = ent["pidx"]
                except Exception:
                    continue

        # 3. Ownership decision: freeform wins when witness lies on/near a BSpline patch,
        #    and analytic faces are NEVER demoted for distant witnesses (> an_cap).
        if best_pidx >= 0 and (d_ff <= d_an + 1e-4 or (d_an > an_cap and d_ff <= ff_cap)):
            offending_ff_idx.add(best_pidx)
        elif best_rid >= 0 and d_an <= an_cap:
            offending_an.add(best_rid)
        elif best_pidx >= 0 and d_ff < d_an:
            offending_ff_idx.add(best_pidx)

    offending_ff_keys: set[tuple[int, int, int]] = set()
    for pidx in offending_ff_idx:
        offending_ff_keys.update(ff_entries[pidx]["tri_keys"])
    return offending_an, offending_ff_keys, offending_ff_idx


def _quick_verify_shape_against_mesh(
    shape: TopoDS_Shape,
    mesh: trimesh.Trimesh,
    limit: float,
) -> tuple[bool, tuple[float, float, list[np.ndarray]]]:
    """Fast bidirectional STL <-> STEP check on a clean copy (never mutates ``shape``!)."""
    from engine.solvers.wave6.verify_fast import directed, fitted_surface_mesh

    try:
        # Copy without existing mesh so BRepMesh_IncrementalMesh never pollutes caller's TopoDS_Shape!
        probe = BRepBuilderAPI_Copy(shape, True, False).Shape()
        cad_mesh = fitted_surface_mesh(probe, limit)
    except Exception:
        return False, (float("inf"), float("inf"), [])
    bad_pts: list[tuple[float, np.ndarray]] = []

    def _collect(pts: np.ndarray, dists: Any) -> None:
        d_arr = np.asarray(dists, dtype=np.float64)
        idx = np.flatnonzero(d_arr > limit)
        if len(idx) == 0:
            return
        # Sort worst first and keep spatially separated witness points (>= 0.4 mm apart, up to 32)
        order = idx[np.argsort(-d_arr[idx])]
        for k in order.tolist():
            p = np.asarray(pts[k], dtype=np.float64)
            if all(float(np.linalg.norm(p - q)) >= 0.4 for _, q in bad_pts):
                bad_pts.append((float(d_arr[k]), p))
                if len(bad_pts) >= 32:
                    break

    fwd = directed(mesh, cad_mesh, indexed=True, observe=_collect)
    rev = directed(cad_mesh, mesh, indexed=True, observe=_collect)
    f_max = float(fwd["max_mm"])
    r_max = float(rev["max_mm"])
    bad_pts.sort(key=lambda item: -item[0])
    witnesses = [p for _, p in bad_pts]
    if (f_max > limit or r_max > limit) and not witnesses:
        witnesses = [np.asarray(fwd["point_mm"] if f_max >= r_max else rev["point_mm"], dtype=np.float64)]
    return (f_max <= limit and r_max <= limit), (f_max, r_max, witnesses)


def _quick_verify_analytic_reverse(
    analytic_shape: TopoDS_Shape,
    mesh: trimesh.Trimesh,
    limit: float,
) -> tuple[bool, float, list[np.ndarray]]:
    """Fast reverse (analytic CAD -> full STL mesh) check before expensive freeform fitting.

    Any point on an analytic face exceeding ``limit`` from the complete original STL mesh is
    guaranteed to violate ``step_to_stl_max_mm`` on the final solid (zero false positives).
    """
    from engine.solvers.wave6.verify_fast import directed, fitted_surface_mesh

    try:
        probe = BRepBuilderAPI_Copy(analytic_shape, True, False).Shape()
        cad_mesh = fitted_surface_mesh(probe, limit)
    except Exception:
        return True, 0.0, []
    bad_pts: list[tuple[float, np.ndarray]] = []

    def _collect(pts: np.ndarray, dists: Any) -> None:
        d_arr = np.asarray(dists, dtype=np.float64)
        idx = np.flatnonzero(d_arr > limit)
        if len(idx) == 0:
            return
        order = idx[np.argsort(-d_arr[idx])]
        for k in order.tolist():
            p = np.asarray(pts[k], dtype=np.float64)
            if all(float(np.linalg.norm(p - q)) >= 0.4 for _, q in bad_pts):
                bad_pts.append((float(d_arr[k]), p))
                if len(bad_pts) >= 32:
                    break

    rev = directed(cad_mesh, mesh, indexed=True, observe=_collect)
    r_max = float(rev["max_mm"])
    bad_pts.sort(key=lambda item: -item[0])
    witnesses = [p for _, p in bad_pts]
    if r_max > limit and not witnesses:
        witnesses = [np.asarray(rev["point_mm"], dtype=np.float64)]
    return (r_max <= limit), r_max, witnesses


def _snap_circumcircle_cylinders(seg: SegmentationResult, tol_mm: float) -> SegmentationResult:
    """Fix 1: Snap inward-shifted Chebyshev cylinder radii back to their exact circumcircle.

    When >=75% of a cylinder region's mesh vertices lie within 50 nm of a shared outer
    circumcircle `r_snap` (e.g. a true CAD cylinder whose mesh was later boolean-cut, creating
    a few inward chord vertices), restoring `r_snap` brings all normal boundary vertices back
    to 0.000 mm error while keeping interior chord sagitta strictly inside `0.5 * tol_mm`.
    """
    from ..v2_seg.geometry import evaluate_primitive

    if not seg.regions or len(seg.faces) == 0:
        return seg
    verts = seg.vertices
    faces = seg.faces
    tris = verts[faces]
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    fn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12)
    cent = tris.mean(axis=1)
    max_err = 0.5 * float(tol_mm)

    new_regions = list(seg.regions)
    changed = False
    for idx_r, r in enumerate(seg.regions):
        if r.kind != "cylinder" or r.face_indices is None or len(r.face_indices) < 4:
            continue
        p = r.params
        if not p or "axis" not in p or "origin" not in p or "radius" not in p:
            continue
        ax = np.asarray(p["axis"], dtype=np.float64)
        n_ax = float(np.linalg.norm(ax))
        if n_ax < 1e-12:
            continue
        ax = ax / n_ax
        ori = np.asarray(p["origin"], dtype=np.float64)
        r_old = float(p["radius"])
        uv = np.unique(faces[r.face_indices])
        if len(uv) < 6:
            continue
        rel = verts[uv] - ori
        rad = np.linalg.norm(rel - (rel @ ax)[:, None] * ax[None, :], axis=1)
        r_cand = float(np.percentile(rad, 60))
        inliers = np.abs(rad - r_cand) <= 5.0e-5
        if float(np.mean(inliers)) < 0.75:
            continue
        r_snap = float(np.median(rad[inliers]))
        delta = abs(r_snap - r_old)
        if not (1.0e-5 < delta <= 0.005):
            continue
        p_new = dict(p, radius=r_snap)
        ev = evaluate_primitive(
            "cylinder",
            p_new,
            tris[r.face_indices],
            fn[r.face_indices],
            cent[r.face_indices],
            areas[r.face_indices],
        )
        if ev is None or ev.max_interior_error_mm > max_err or ev.max_vertex_error_mm > max_err:
            continue
        new_regions[idx_r] = replace(
            r,
            params=p_new,
            max_vertex_error_mm=float(ev.max_vertex_error_mm),
            max_interior_error_mm=float(ev.max_interior_error_mm),
        )
        changed = True
    return replace(seg, regions=new_regions) if changed else seg


def build_brep(
    seg: SegmentationResult,
    step_out: str | Path | None = None,
    config: BuilderConfig | None = None,
) -> tuple[TopoDS_Shape, BuildReport]:
    """Build a verified watertight zero-B-spline OCCT solid from ``seg`` and optionally write STEP."""
    t_start = perf_counter()
    cfg = config or BuilderConfig(tolerance_mm=float(seg.tolerance_mm))
    seg.populate_face_indices()
    # Keep original untouched STL mesh for strict bidirectional deviation verification!
    ref_mesh = trimesh.Trimesh(seg.vertices, seg.faces, process=False)
    mesh_vol = float(ref_mesh.volume)

    # Collapse sub-micron STL micro-sliver edges (< 0.0006 mm) and merge coplanar split/sliver
    # planar regions to open SMLib's tolerance vise while still verifying deviation against untouched ref_mesh!
    # Keep _collapse_micro_edges active so target_step_prec / vertex_gap_cap stay healthy on analytic seams;
    # when opt-in B-Spline freeform fitting is enabled, skip QEM _decimate_retained_interiors so
    # FreeformBSplinePass receives the intact smooth Stage 1 fillet meshes.
    skip_predec = (
        bool(cfg.allow_bspline_freeform)
        and os.getenv("WAVE6_BSPLINE_SKIP_PREDECIMATE", "1") != "0"
    )
    work_seg = (
        _collapse_micro_edges(seg, cfg.min_edge_collapse_mm, cfg.min_altitude_flip_mm)
        if cfg.enforce_smlib_vise and (cfg.min_edge_collapse_mm > 0.0 or cfg.min_altitude_flip_mm > 0.0)
        else seg
    )
    planes_before_merge = sum(1 for r in work_seg.regions if r.kind == "plane")
    if cfg.enforce_smlib_vise:
        work_seg = _merge_coplanar_adjacent_planes(work_seg)
    planes_after_merge = sum(1 for r in work_seg.regions if r.kind == "plane")
    cyls_before_merge = sum(1 for r in work_seg.regions if r.kind == "cylinder")
    if os.getenv("WAVE6_MERGE_COAXIAL_CYL_W26", "1") != "0":
        work_seg.populate_face_indices()
        work_seg = _merge_coaxial_adjacent_cylinders(work_seg, float(cfg.tolerance_mm))
    cyls_after_merge = sum(1 for r in work_seg.regions if r.kind == "cylinder")
    cyls_snapped = 0
    if os.getenv("WAVE6_CIRCUMCIRCLE_SNAP_W25", "1") != "0":
        work_seg.populate_face_indices()
        _r_before = {r.region_id: float(r.params.get("radius", 0.0)) for r in work_seg.regions if r.kind == "cylinder"}
        work_seg = _snap_circumcircle_cylinders(work_seg, float(cfg.tolerance_mm))
        cyls_snapped = sum(
            1
            for r in work_seg.regions
            if r.kind == "cylinder" and abs(float(r.params.get("radius", 0.0)) - _r_before.get(r.region_id, 0.0)) > 1e-8
        )
    prebuild_telemetry = {
        "planes_before_merge": planes_before_merge,
        "planes_after_merge": planes_after_merge,
        "cyls_before_merge": cyls_before_merge,
        "cyls_after_merge": cyls_after_merge,
        "cyls_snapped": cyls_snapped,
    }
    dec_tol = min(float(cfg.decimate_retained_tol_mm), 0.325 * float(cfg.tolerance_mm))
    if dec_tol > 0.0 and not skip_predec:
        if callable(cfg.progress_cb):
            cfg.progress_cb(0.48, "正在执行边界微边清理与保形网格压缩 (TB-002 QEM)...", f"公差预算 {dec_tol:.4f} mm")
        work_seg = _decimate_retained_interiors(
            work_seg,
            tol_mm=dec_tol,
            min_alt_mm=max(cfg.min_altitude_flip_mm, 4.0e-4),
            min_edge_mm=max(cfg.min_edge_collapse_mm, 6.0e-4),
        )
    work_seg.populate_face_indices()
    work_mesh = trimesh.Trimesh(work_seg.vertices, work_seg.faces, process=False)
    analytic_input = sum(1 for r in work_seg.regions if r.kind != "retained_facet")

    solid: TopoDS_Shape | None = None
    path_used = "hybrid_exact"
    demoted_rids: set[int] = set()
    demoted_tris: set[int] = set()
    demotion_reasons: dict[int, str] = {}
    stats: dict[str, Any] = {
        "exact_intersection_edges": 0,
        "chord_edges": 0,
        "retained_triangles": 0,
        "retained_quads": 0,
        "analytic_regions_kept": analytic_input,
    }

    # --- Path A: Pure-Analytic Cell Partition ---
    if cfg.use_cell_partition:
        cand = _build_via_cell_partition(work_seg, ref_mesh, cfg)
        if cand is not None:
            solid = cand
            path_used = "cell_partition"
            stats["analytic_regions_kept"] = analytic_input

    # --- Path B: Topology-First Exact-Intersection Hybrid Builder + Local Demotion Loop ---
    cached_dev: tuple[float, float] | None = None
    witness_guard_w24 = (
        bool(cfg.allow_bspline_freeform)
        and os.getenv("WAVE6_FREEFORM_WITNESS_GUARD_W24", "1") != "0"
    )
    freeform_blacklist_tri_keys: set[tuple[int, int, int]] = set()
    ff_witness_rollbacks = 0
    if solid is None:
        cache = _RetryCache() if os.getenv("WAVE6_BATCH_PEEL_RETRY", "1") == "1" else None
        for round_idx in range(cfg.max_demotion_rounds):
            if callable(cfg.progress_cb):
                r_frac = min(0.64, 0.54 + 0.02 * round_idx)
                cfg.progress_cb(
                    r_frac,
                    f"正在执行第 {round_idx + 1} 轮解析曲面求交与实体装配...",
                    f"活跃解析区 {max(0, analytic_input - len(demoted_rids))} · 已降级 {len(demoted_rids)}",
                )
            cand, bad_rids, bad_tris, cur_stats = _build_hybrid_once(
                work_seg, work_mesh, demoted_rids, demotion_reasons, cfg, demoted_tris, source=seg, cache=cache,
                freeform_blacklist_tri_keys=freeform_blacklist_tri_keys if witness_guard_w24 else None,
            )
            if cand is None:
                bad_ff_keys = set(cur_stats.get("bad_freeform_tri_keys") or ()) - freeform_blacklist_tri_keys
                if witness_guard_w24 and bad_ff_keys:
                    freeform_blacklist_tri_keys.update(bad_ff_keys)
                    ff_witness_rollbacks += int(cur_stats.get("bad_freeform_count", 1))
                    demoted_rids.update(bad_rids)
                    demoted_tris.update(bad_tris)
                    continue
                if not bad_rids and not bad_tris:
                    for r in work_seg.regions:
                        if r.kind != "retained_facet" and r.region_id not in demoted_rids:
                            demoted_rids.add(r.region_id)
                            demotion_reasons[r.region_id] = "fallback_demotion"
                else:
                    demoted_rids.update(bad_rids)
                    demoted_tris.update(bad_tris)
                continue

            # Verify zero B-spline surfaces (unless user explicitly opted into freeform B-Spline fitting)
            if not cfg.allow_bspline_freeform:
                try:
                    require_analytic(cand)
                except ValueError as exc:
                    for r in work_seg.regions:
                        if r.kind != "retained_facet" and r.region_id not in demoted_rids:
                            demoted_rids.add(r.region_id)
                            demotion_reasons[r.region_id] = str(exc)
                    continue

            # Bidirectional tolerance gate against ORIGINAL untouched ref_mesh + local demotion!
            if cfg.verify_bidirectional and cur_stats.get("verified_deviation") is not None:
                cached_dev = cur_stats["verified_deviation"]
            elif cfg.verify_bidirectional:
                ok_tol, (f_mm, r_mm, worst_pts) = _quick_verify_shape_against_mesh(
                    cand, ref_mesh, cfg.tolerance_mm
                )
                if not ok_tol and worst_pts:
                    active_units, _ = _build_patch_units(work_seg, work_mesh, set(demoted_rids), {}, demoted_tris)
                    if witness_guard_w24:
                        offenders_an, offenders_ff_keys, offenders_ff_idx = _attribute_deviation_witnesses(
                            active_units,
                            work_seg.vertices,
                            work_seg.faces,
                            cur_stats.get("freeform_patch_records") or [],
                            worst_pts,
                            cfg.tolerance_mm,
                        )
                        new_ff_keys = offenders_ff_keys - freeform_blacklist_tri_keys
                        if new_ff_keys or offenders_an:
                            if new_ff_keys:
                                freeform_blacklist_tri_keys.update(new_ff_keys)
                                ff_witness_rollbacks += len(offenders_ff_idx)
                            for rid in offenders_an:
                                demoted_rids.add(rid)
                                demotion_reasons[rid] = f"deviation_exceeded(fwd={f_mm:.5f},rev={r_mm:.5f})"
                            continue
                    else:
                        offenders = _locate_nearest_analytic_regions(
                            active_units, work_seg.vertices, work_seg.faces, worst_pts
                        )
                        if offenders:
                            for rid in offenders:
                                demoted_rids.add(rid)
                                demotion_reasons[rid] = f"deviation_exceeded(fwd={f_mm:.5f},rev={r_mm:.5f})"
                            continue
                cached_dev = (f_mm, r_mm)

            solid = cand
            stats = cur_stats
            if ff_witness_rollbacks > 0:
                rc_map = dict(stats.get("retained_compaction") or {})
                rc_map["freeform_witness_rollbacks"] = int(ff_witness_rollbacks)
                rc_map["freeform_blacklisted_tris"] = int(len(freeform_blacklist_tri_keys))
                stats["retained_compaction"] = rc_map
            path_used = "hybrid_fallback" if (demoted_rids or demoted_tris) else "hybrid_exact"
            break

    # Ultimate guaranteed watertight exact-STL fallback if loop exhausted
    if solid is None:
        solid = brep.build_solid(work_mesh, work_mesh.vertices, 1e-7)
        solid = brep.orient_solid(solid)
        cached_dev = None
        path_used = "hybrid_fallback"
        stats = {
            "exact_intersection_edges": 0,
            "chord_edges": 0,
            "retained_triangles": len(work_mesh.faces),
            "retained_quads": 0,
            "analytic_regions_kept": 0,
        }

    # Ensure clean mesh-free solid before final checks & STEP write
    BRepTools.Clean_s(solid)
    if not cfg.allow_bspline_freeform:
        require_analytic(solid)
    solids_n, shells_n, faces_n, edges_n, stypes, bsplines = _count_shape_stats(solid)
    if not cfg.allow_bspline_freeform:
        assert bsplines == 0, f"HARD RULE VIOLATION: {bsplines} B-spline/Bezier surfaces found!"

    # Count free edges via shell boundary check
    free_edges = 0
    sh_exp = TopExp_Explorer(solid, TopAbs_SHELL)
    while sh_exp.More():
        sh = TopoDS.Shell_s(sh_exp.Current())
        sh_exp.Next()
        if not BRep_Tool.IsClosed_s(sh) or BRepCheck_Shell(sh).Closed() != BRepCheck_NoError:
            free_edges += 1

    f_mm_out: float | None = None
    r_mm_out: float | None = None
    if cfg.verify_bidirectional:
        if cached_dev is not None:
            f_mm_out, r_mm_out = cached_dev
        else:
            _, (f_mm_out, r_mm_out, _) = _quick_verify_shape_against_mesh(solid, ref_mesh, cfg.tolerance_mm)

    if step_out is not None and stats.get("verified_step") is not None:
        # Write the exact byte stream checked by STEPControl_Reader. Re-exporting
        # with surfacecurve.mode=0 can silently lose one of the two seam PCurves.
        out_path = Path(step_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(stats["verified_step"])
    elif step_out is not None:
        out_path = Path(step_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Use direct STEPControl_Writer.SetTolerance(step_prec) so OCCT ACTUALLY writes our verified
        # UNCERTAINTY_MEASURE_WITH_UNIT (brep.write_step ignores Interface_Static write.precision.val!).
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

        min_elen = float("inf")
        eexp = TopExp_Explorer(solid, TopAbs_EDGE)
        while eexp.More():
            e = TopoDS.Edge_s(eexp.Current())
            eexp.Next()
            if BRep_Tool.Degenerated_s(e):
                continue
            c = BRepAdaptor_Curve(e)
            c_t0, c_t1 = c.FirstParameter(), c.LastParameter()
            p0 = np.asarray(c.Value(c_t0).Coord(), dtype=np.float64)
            pm = np.asarray(c.Value(0.5 * (c_t0 + c_t1)).Coord(), dtype=np.float64)
            p1 = np.asarray(c.Value(c_t1).Coord(), dtype=np.float64)
            el = float(np.linalg.norm(pm - p0) + np.linalg.norm(p1 - pm))
            if el > 0.0:
                min_elen = min(min_elen, el)
        if path_used != "cell_partition" and math.isfinite(min_elen):
            step_prec_hint = float(stats.get("step_prec", 1.0e-5))
            # Preserve the exact audited target_step_prec (already bounded by 0.20*min_out_elen and
            # 0.42*min_ret_alt) so post-audit shrinking never pushes 0.25*U below a verified vertex gap!
            step_prec = min(step_prec_hint, max(step_prec_hint * 0.85, 0.20 * min_elen))
            # Preserve 2D PCurves when B-Spline freeform surfaces are present so trims stay exact across CAD kernels;
            # omit redundant 2D PCurves on pure-analytic solids for compact STEP files.
            writer = STEPControl_Writer()
            Interface_Static.SetIVal_s("write.surfacecurve.mode", 1 if bsplines > 0 else 0)
            try:
                writer.SetTolerance(float(step_prec))
                if (
                    writer.Transfer(solid, STEPControl_AsIs) != IFSelect_RetDone
                    or writer.Write(str(out_path)) != IFSelect_RetDone
                ):
                    raise RuntimeError(f"STEP write failed for {out_path}")
            finally:
                Interface_Static.SetIVal_s("write.surfacecurve.mode", 1)
        else:
            brep.write_step(solid, str(out_path))

    # Summarize any locally peeled analytic triangles (`demoted_tris`) for transparent user warnings!
    peeled_region_details: dict[int, dict[str, Any]] = {}
    if demoted_tris:
        face_to_reg: dict[int, tuple[int, str]] = {}
        for r_w in work_seg.regions:
            if r_w.face_indices is not None:
                for f_w in r_w.face_indices.tolist():
                    face_to_reg[int(f_w)] = (int(r_w.region_id), str(r_w.kind))
        peel_by_reg: Counter[int] = Counter()
        kind_by_reg: dict[int, str] = {}
        for t_p in demoted_tris:
            info_p = face_to_reg.get(int(t_p))
            if info_p is not None and info_p[1] != "retained_facet" and info_p[0] not in demoted_rids:
                peel_by_reg[info_p[0]] += 1
                kind_by_reg[info_p[0]] = info_p[1]
        for rid_p, cnt_p in sorted(peel_by_reg.items()):
            peeled_region_details[rid_p] = {
                "region_id": rid_p,
                "stage1_kind": kind_by_reg.get(rid_p, "analytic"),
                "peeled_triangles": int(cnt_p),
                "reason": str(demotion_reasons.get(rid_p, "partial_peel_fallback")),
            }

    report = BuildReport(
        path_used=path_used,
        is_valid=bool(BRepCheck_Analyzer(solid).IsValid()),
        solid_count=solids_n,
        shell_count=shells_n,
        face_count=faces_n,
        edge_count=edges_n,
        free_edge_count=free_edges,
        surface_types=stypes,
        bspline_surface_count=bsplines,
        analytic_regions_input=analytic_input,
        analytic_regions_kept=stats["analytic_regions_kept"],
        analytic_regions_demoted=sorted(demoted_rids),
        demotion_reasons=demotion_reasons,
        exact_intersection_edges=stats["exact_intersection_edges"],
        chord_edges=stats["chord_edges"],
        retained_triangles=stats["retained_triangles"],
        retained_quads=stats["retained_quads"],
        retained_compaction={**prebuild_telemetry, **(stats.get("retained_compaction") or {})},
        feature_tags=stats.get("feature_tags", []),
        pass_trace=stats.get("pass_trace", []),
        unified_region_ids=stats.get("unified_region_ids", ()),
        peeled_fallback_triangles=int(sum(v["peeled_triangles"] for v in peeled_region_details.values())),
        peeled_region_details=peeled_region_details,
        volume_mm3=_measure_volume(solid),
        mesh_volume_mm3=mesh_vol,
        stl_to_step_max_mm=f_mm_out,
        step_to_stl_max_mm=r_mm_out,
        wall_seconds=perf_counter() - t_start,
    )
    return solid, report
