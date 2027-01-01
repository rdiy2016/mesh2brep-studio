# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Self-contained pure-OCCT B-Rep utility helpers (zero external repo dependencies)."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np
import trimesh
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_Solid
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SHELL
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.gp import gp_Pnt

PRIMITIVES = {"plane", "cylinder", "cone", "sphere", "torus"}
CONICS = {"Line", "Circle", "Ellipse", "Parabola", "Hyperbola"}


def require_analytic(shape: TopoDS_Shape) -> dict[str, int]:
    """Verify every face support is an elementary analytic surface (zero B-splines)."""
    counts: dict[str, int] = {}
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        surface = BRepAdaptor_Surface(TopoDS.Face_s(faces.Current()))
        kind = surface.GetType().name.removeprefix("GeomAbs_")
        if kind in ("SurfaceOfExtrusion", "SurfaceOfRevolution"):
            basis = surface.BasisCurve().GetType().name.removeprefix("GeomAbs_")
            if basis not in CONICS:
                raise ValueError(f"Non-analytic sweep basis curve rejected: {kind}/{basis}")
            kind += "/" + basis
        elif kind.lower() not in PRIMITIVES:
            raise ValueError(f"Non-analytic surface rejected (must retain source facets): {kind}")
        counts[kind] = counts.get(kind, 0) + 1
        faces.Next()
    if not counts:
        raise ValueError("No STEP faces to check")
    return counts


def same_parameter(shape: TopoDS_Shape, tol: float = 1e-5) -> TopoDS_Shape:
    BRepLib.SameParameter_s(shape, float(tol), True)
    return shape


def build_solid(m: trimesh.Trimesh, verts: np.ndarray, sew_tol: float) -> TopoDS_Shape:
    sew = BRepBuilderAPI_Sewing(sew_tol)
    pts = [gp_Pnt(*map(float, v)) for v in verts]
    for f in m.faces:
        a, b, c = f
        if len({a, b, c}) < 3:
            continue
        poly = BRepBuilderAPI_MakePolygon(pts[a], pts[b], pts[c], True)
        if not poly.IsDone():
            continue
        mf = BRepBuilderAPI_MakeFace(poly.Wire(), True)
        if mf.IsDone():
            sew.Add(mf.Face())
    sew.Perform()
    shape = sew.SewedShape()
    exp = TopExp_Explorer(shape, TopAbs_SHELL)
    if exp.More():
        ms = BRepBuilderAPI_MakeSolid()
        while exp.More():
            ms.Add(TopoDS.Shell_s(exp.Current()))
            exp.Next()
        fix = ShapeFix_Solid(ms.Solid())
        fix.Perform()
        shape = fix.Solid()
    same_parameter(shape, tol=max(min(sew_tol, 1e-4), 1e-7))
    return shape


def fix_shape(shape: TopoDS_Shape, prec: float = 1e-6, max_tol: float = 1e-3) -> TopoDS_Shape:
    fx = ShapeFix_Shape(shape)
    fx.SetPrecision(float(prec))
    fx.SetMaxTolerance(float(max_tol))
    fx.Perform()
    return fx.Shape()


def unify(shape: TopoDS_Shape, lin_tol: float, ang_tol: float = 1e-3) -> TopoDS_Shape:
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
    u.SetLinearTolerance(lin_tol)
    u.SetAngularTolerance(ang_tol)
    u.Build()
    return u.Shape()


_UNIFY_CHILD = """
import sys
from OCP.BRep import BRep_Builder
from OCP.BRepTools import BRepTools
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopoDS import TopoDS_Shape
s = TopoDS_Shape()
BRepTools.Read_s(s, sys.argv[1], BRep_Builder())
u = ShapeUpgrade_UnifySameDomain(s, True, True, True)
u.SetLinearTolerance(float(sys.argv[3]))
u.SetAngularTolerance(float(sys.argv[4]))
u.Build()
BRepTools.Write_s(u.Shape(), sys.argv[2])
"""


def safe_unify(
    shape: TopoDS_Shape,
    lin_tol: float,
    ang_tol: float = 1e-3,
    timeout: float = 120.0,
    keep_invalid: bool = False,
) -> TopoDS_Shape:
    """Run ShapeUpgrade_UnifySameDomain inside an isolated child process to guard against OCCT crashes."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "in.brep"), os.path.join(d, "out.brep")
        BRepTools.Write_s(shape, src)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        try:
            p = subprocess.run(
                [sys.executable, "-c", _UNIFY_CHILD, src, dst, repr(lin_tol), repr(ang_tol)],
                capture_output=True,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return shape
        if p.returncode != 0 or not os.path.exists(dst):
            return shape
        out = TopoDS_Shape()
        BRepTools.Read_s(out, dst, BRep_Builder())
        if out.IsNull():
            return shape
        if keep_invalid or is_valid(out):
            return out
        return shape


def is_valid(shape: TopoDS_Shape) -> bool:
    return bool(BRepCheck_Analyzer(shape).IsValid())


def signed_volume(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


def orient_solid(shape: TopoDS_Shape, *, already_valid: bool = False):
    """Reuse a successful check only for the unchanged input, never its reversal."""
    if shape is None or shape.IsNull() or (not already_valid and not is_valid(shape)):
        return None
    volume = signed_volume(shape)
    if volume > 0.0:
        return shape
    if volume < 0.0:
        flipped = shape.Reversed()
        if is_valid(flipped) and signed_volume(flipped) > 0.0:
            return flipped
    return None


def write_step(shape: TopoDS_Shape, path: str) -> None:
    oriented = orient_solid(shape)
    if oriented is None:
        raise RuntimeError(f"STEP write refused: solid is not positively oriented ({path})")
    w = STEPControl_Writer()
    w.Transfer(oriented, STEPControl_AsIs)
    if w.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"STEP write failed: {path}")


def shape_to_mesh(shape: TopoDS_Shape, deflection: float = 0.004) -> trimesh.Trimesh:
    BRepMesh_IncrementalMesh(shape, float(deflection), False, 0.2, True)
    verts: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None and tri.NbTriangles() > 0:
            trsf = loc.Transformation()
            n_nodes = tri.NbNodes()
            n_tris = tri.NbTriangles()
            v_arr = np.array([tri.Node(i).Transformed(trsf).Coord() for i in range(1, n_nodes + 1)], dtype=np.float64)
            f_arr = np.array([tri.Triangle(i).Get() for i in range(1, n_tris + 1)], dtype=np.int64) - 1
            if face.Orientation() == TopAbs_REVERSED:
                f_arr = f_arr[:, [0, 2, 1]]
            verts.append(v_arr)
            faces.append(f_arr + offset)
            offset += n_nodes
        exp.Next()
    if not verts:
        raise ValueError("OCCT tessellation produced empty mesh")
    return trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)
