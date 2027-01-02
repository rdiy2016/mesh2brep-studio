# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Offline STL & STEP (OCCT) Geometry I/O, 3D Mesh Extractor & 4-View PNG Renderer
================================================================================
- 100% offline, zero GUI/OpenGL/VTK dependency.
- Pure Python + NumPy binary/ASCII STL parser (always available).
- Optional OCCT (`OCP`) STEP reader + B-Rep surface-type classifier + topology
  edge extractor (auto-enabled when `OCP` is importable via Python or
  `MESH2BREP_EXTRA_PYTHONPATH`).
- Deterministic locked-camera 4-view (`front`, `right`, `top`, `isometric`)
  orthographic PNG renderer using NumPy + PIL so Stage 0/1/2 & cross-version
  swipe comparisons align pixel-for-pixel!
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import SURFACE_TYPES

# Optional extra PYTHONPATH (from env var OR gitignored local UTF-8 studio.config.json — never hardcoded!)
def _bootstrap_extra_pythonpath() -> None:
    paths: list[str] = []
    env_pp = os.environ.get("MESH2BREP_EXTRA_PYTHONPATH", "").strip()
    if env_pp:
        paths.extend(env_pp.split(os.pathsep))
    cfg_file = Path(__file__).resolve().parent.parent / "studio.config.json"
    if cfg_file.exists():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            cfg_pp = str(cfg.get("extra_pythonpath") or "").strip()
            if cfg_pp:
                paths.extend(cfg_pp.split(os.pathsep))
        except Exception:
            pass
    for _p in paths:
        _p = _p.strip()
        if _p and _p not in sys.path and Path(_p).exists():
            sys.path.insert(0, _p)


_bootstrap_extra_pythonpath()


def occt_available() -> bool:
    try:
        import OCP.STEPControl  # noqa: F401
        return True
    except Exception:
        return False


def pil_available() -> bool:
    try:
        import PIL.Image  # noqa: F401
        return True
    except Exception:
        return False


# ---------------- Pure NumPy Binary & ASCII STL Reader ----------------

def read_stl_triangles(stl_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Read binary or ASCII STL into `(vertices_flat[N, 3], normals[T, 3])` where
    each consecutive 3 vertices form 1 triangle (so `T = len(vertices_flat) // 3`).
    """
    raw = Path(stl_path).read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL file too small ({len(raw)} B): {stl_path}")

    tri_count = struct.unpack_from("<I", raw, 80)[0]
    expected_bin_size = 84 + tri_count * 50
    is_binary = (len(raw) == expected_bin_size) or (not raw[:5].lower().startswith(b"solid"))

    if is_binary and len(raw) >= 84 + tri_count * 50 and tri_count > 0:
        dt = np.dtype([
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ])
        arr = np.frombuffer(raw, dtype=dt, count=tri_count, offset=84)
        tris = np.stack([arr["v0"], arr["v1"], arr["v2"]], axis=1).astype(np.float32)
        verts = tris.reshape(-1, 3)
        norms = _compute_tri_normals(tris)
        return verts, norms

    # Fallback: ASCII STL
    text = raw.decode("utf-8", errors="ignore")
    vlist: list[list[float]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                vlist.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(vlist) < 3 or len(vlist) % 3 != 0:
        raise ValueError(f"Failed to parse ASCII STL triangles in {stl_path}")
    verts = np.asarray(vlist, dtype=np.float32)
    tris = verts.reshape(-1, 3, 3)
    norms = _compute_tri_normals(tris)
    return verts, norms


def _compute_tri_normals(tris: np.ndarray) -> np.ndarray:
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    n = np.cross(e1, e2)
    lens = np.linalg.norm(n, axis=1, keepdims=True)
    lens = np.where(lens < 1e-12, 1.0, lens)
    return (n / lens).astype(np.float32)


def compute_bbox(verts: np.ndarray) -> dict[str, Any]:
    if len(verts) == 0:
        return {"min": [0, 0, 0], "max": [0, 0, 0], "size": [0, 0, 0], "center": [0, 0, 0], "diag": 0.0}
    vmin = verts.min(axis=0).astype(float)
    vmax = verts.max(axis=0).astype(float)
    size = vmax - vmin
    center = (vmin + vmax) * 0.5
    diag = float(np.linalg.norm(size))
    return {
        "min": [round(float(x), 4) for x in vmin],
        "max": [round(float(x), 4) for x in vmax],
        "size": [round(float(x), 4) for x in size],
        "center": [round(float(x), 4) for x in center],
        "diag": round(diag, 4),
    }


def extract_sharp_edges(verts: np.ndarray, norms: np.ndarray, angle_deg: float = 28.0, max_edges: int = 35000) -> np.ndarray:
    """Find feature/boundary edges where adjacent triangles exceed dihedral `angle_deg`."""
    tris = verts.reshape(-1, 3, 3)
    # Quantize vertices to 1e-4 mm for fast topological edge hashing
    q = np.round(tris * 1e4).astype(np.int64)
    edge_map: dict[tuple[tuple[int, int, int], tuple[int, int, int]], tuple[int, np.ndarray, np.ndarray]] = {}
    cos_thresh = math.cos(math.radians(angle_deg))
    sharp: list[np.ndarray] = []

    for ti in range(len(tris)):
        n = norms[ti]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            qa = (int(q[ti, a, 0]), int(q[ti, a, 1]), int(q[ti, a, 2]))
            qb = (int(q[ti, b, 0]), int(q[ti, b, 1]), int(q[ti, b, 2]))
            key = (qa, qb) if qa <= qb else (qb, qa)
            prev = edge_map.get(key)
            if prev is None:
                edge_map[key] = (ti, tris[ti, a], tris[ti, b])
            else:
                pti, pa, pb = prev
                if float(np.dot(norms[pti], n)) < cos_thresh:
                    sharp.append(pa)
                    sharp.append(pb)
                edge_map.pop(key, None)
    # Remaining unpaired keys are free boundary edges (always highlight!)
    for _ti, pa, pb in edge_map.values():
        sharp.append(pa)
        sharp.append(pb)

    if not sharp:
        return np.zeros((0, 3), dtype=np.float32)
    arr = np.asarray(sharp, dtype=np.float32)
    if len(arr) > max_edges * 2:
        step = max(1, (len(arr) // 2) // max_edges) * 2
        idx = np.arange(0, len(arr) - 1, step)
        arr = np.stack([arr[idx], arr[idx + 1]], axis=1).reshape(-1, 3)
    return arr


def export_mesh_json(
    verts: np.ndarray,
    norms: np.ndarray,
    face_types: np.ndarray,
    edges: np.ndarray,
    out_path: Path,
    *,
    max_tris: int = 80000,
    brep_surface_counts: dict[str, int] | None = None,
    brep_face_count: int | None = None,
    retained_edges: np.ndarray | None = None,
    face_ids: np.ndarray | None = None,
    extra_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Write compact JSON 3D mesh for the offline Three.js interactive viewport.
    Automatically subsamples extremely dense meshes (>80k tris) for 60fps smooth WebGL.
    """
    n_tris = len(verts) // 3
    tris = verts.reshape(n_tris, 3, 3)
    ft = np.asarray(face_types, dtype=np.int32)
    if len(ft) != n_tris:
        ft = np.zeros(n_tris, dtype=np.int32)
    fids = np.asarray(face_ids, dtype=np.int32) if face_ids is not None and len(face_ids) == n_tris else None

    bbox = compute_bbox(verts)
    if n_tris > max_tris:
        # Keep ALL retained & non-elementary triangles (type==5 or 8) + uniformly sample remaining
        ret_idx = np.where((ft == 5) | (ft == 8))[0]
        other_idx = np.where((ft != 5) & (ft != 8))[0]
        keep_other = max(1000, max_tris - min(len(ret_idx), max_tris // 2))
        if len(ret_idx) > max_tris // 2:
            ret_idx = ret_idx[np.linspace(0, len(ret_idx) - 1, max_tris // 2, dtype=int)]
        if len(other_idx) > keep_other:
            other_idx = other_idx[np.linspace(0, len(other_idx) - 1, keep_other, dtype=int)]
        sel = np.concatenate([ret_idx, other_idx])
        tris = tris[sel]
        norms = norms[sel]
        ft = ft[sel]
        if fids is not None:
            fids = fids[sel]

    # Round coordinates to 3 decimals (~1 micron) to keep JSON super compact & fast!
    pos_flat = np.round(tris.reshape(-1), 3).tolist()
    norm_flat = np.round(np.repeat(norms, 3, axis=0).reshape(-1), 3).tolist()
    edges_flat = np.round(edges.reshape(-1), 3).tolist() if len(edges) else []
    ret_edges_flat = np.round(retained_edges.reshape(-1), 3).tolist() if (retained_edges is not None and len(retained_edges)) else []

    counts: dict[str, int] = {}
    for code, info in SURFACE_TYPES.items():
        c = int(np.sum(ft == code))
        if c > 0:
            counts[info["key"]] = c

    payload: dict[str, Any] = {
        "schema": "mesh2brep.mesh.v2",
        "triangle_count": len(tris),
        "original_triangle_count": n_tris,
        "bbox": bbox,
        "surface_counts": counts,
        "positions": pos_flat,
        "normals": norm_flat,
        "face_types": ft.tolist(),
        "edges": edges_flat,
        "retained_edges": ret_edges_flat,
    }
    if fids is not None:
        payload["face_ids"] = fids.tolist()
    if brep_surface_counts is not None:
        payload["brep_surface_counts"] = {k: int(v) for k, v in brep_surface_counts.items() if int(v) > 0}
    if brep_face_count is not None:
        payload["brep_face_count"] = int(brep_face_count)
    if extra_payload:
        payload.update(extra_payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return {"bbox": bbox, "triangle_count": len(tris), "surface_counts": counts}


# ---------------- Optional OCCT STEP Reader & Surface Classifier ----------------

def _match_brep_face_to_region(
    stype_key: str,
    centroid: list[float],
    params: dict[str, Any],
    region_op_list: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match an OCCT B-Rep face back to its originating Stage 1 region for operator provenance."""
    if not region_op_list:
        return None
    c_arr = np.asarray(centroid, dtype=np.float64)
    best_item = None
    best_score = float("inf")
    for rm in region_op_list:
        rk = str(rm.get("stage1_kind", "")).lower()
        # Allow planar B-Rep faces to match plane OR retained_facet/demoted/peeled regions,
        # and allow bspline faces to match Stage 1 retained_facet non-elementary regions!
        kind_match = (
            (rk == stype_key)
            or (stype_key == "bspline" and rk == "retained_facet")
            or (
                stype_key in ("plane", "retained")
                and (rk in ("plane", "retained_facet") or bool(rm.get("demotion_reason")) or bool(rm.get("peel_reason")))
            )
        )
        if not kind_match:
            continue
        rc = np.asarray(rm.get("centroid") or [0.0, 0.0, 0.0], dtype=np.float64)
        dist = float(np.linalg.norm(c_arr - rc))
        penalty = 0.0
        rp = rm.get("params") or {}
        if stype_key == "cylinder" and "radius_mm" in params and "radius" in rp:
            penalty += 25.0 * abs(float(params["radius_mm"]) - float(rp["radius"]))
        elif stype_key == "cone" and "semi_angle_deg" in params and "half_angle_deg" in rp:
            penalty += 2.0 * abs(float(params["semi_angle_deg"]) - float(rp["half_angle_deg"]))
        elif stype_key == "torus" and "major_radius_mm" in params and "major_radius" in rp:
            penalty += 20.0 * abs(float(params["major_radius_mm"]) - float(rp["major_radius"]))
        elif stype_key == "plane" and "normal" in params and "normal" in rp:
            dot = abs(float(np.dot(params["normal"], rp["normal"])))
            if dot < 0.96:
                penalty += 50.0 * (1.0 - dot)
        score = dist + penalty
        if score < best_score:
            best_score = score
            best_item = rm
    return best_item


def inspect_step_with_occt(
    step_path: Path,
    mesh_out_path: Path,
    *,
    deflection: float = 0.02,
    angular_deflection: float = 0.12,
    surface_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Read a real `.step` file via OCCT (`OCP`), extract exact B-Rep surface counts,
    free edges, forbidden splines, retained straight triangles, colored 3D mesh,
    sharp topological boundary edges, AND full Point/Edge/Face picking metadata
    with per-surface Stage 1 + Stage 2 operator provenance!
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GeomAbs import (
        GeomAbs_BSplineSurface,
        GeomAbs_BezierSurface,
        GeomAbs_Circle,
        GeomAbs_Cone,
        GeomAbs_Cylinder,
        GeomAbs_Ellipse,
        GeomAbs_Line,
        GeomAbs_Plane,
        GeomAbs_Sphere,
        GeomAbs_Torus,
    )
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"OCCT failed to read STEP file: {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()

    BRepMesh_IncrementalMesh(shape, deflection, False, angular_deflection, True)

    region_op_map = (surface_provenance or {}).get("region_operator_map") or {}
    region_op_list = list(region_op_map.values()) if isinstance(region_op_map, dict) else []
    s1_tree = None
    s1_tri_rids = None
    raw_tri_c = (surface_provenance or {}).get("stage1_tri_centroids")
    raw_tri_r = (surface_provenance or {}).get("stage1_tri_rids")
    if raw_tri_c is not None and raw_tri_r is not None and len(raw_tri_c) > 0:
        try:
            from scipy.spatial import cKDTree
            s1_tree = cKDTree(np.asarray(raw_tri_c, dtype=np.float64))
            s1_tri_rids = np.asarray(raw_tri_r, dtype=np.int32)
        except Exception:
            s1_tree = None
            s1_tri_rids = None

    all_tris: list[list[list[float]]] = []
    all_ft: list[int] = []
    all_face_ids: list[int] = []
    brep_faces_meta: list[dict[str, Any]] = []
    pending_sample_pts: list[list[float]] = []
    pending_sample_ranges: list[tuple[int, int]] = []
    surf_counts = {v["key"]: 0 for v in SURFACE_TYPES.values()}
    fallback_warnings_in = list((surface_provenance or {}).get("fallback_warnings") or [])
    fallback_faces_count = 0
    total_faces = 0
    retained_tris = 0
    splines = 0
    retained_faces_map = TopTools_IndexedMapOfShape()
    face_index_map = TopTools_IndexedMapOfShape()

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        face_id = total_faces
        total_faces += 1
        face_index_map.Add(face)
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()
        stype_name = stype.name.removeprefix("GeomAbs_")

        e_exp = TopExp_Explorer(face, TopAbs_EDGE)
        e_cnt = 0
        local_edges = TopTools_IndexedMapOfShape()
        face_seams = 0
        all_line = True
        edge_type_counts: dict[str, int] = {}
        while e_exp.More():
            ee = TopoDS.Edge_s(e_exp.Current())
            if not BRep_Tool.Degenerated_s(ee) and not local_edges.Contains(ee):
                local_edges.Add(ee)
                face_seams += int(BRep_Tool.IsClosed_s(ee, face))
                e_cnt += 1
                try:
                    ct = BRepAdaptor_Curve(ee).GetType()
                    cname = ct.name.removeprefix("GeomAbs_")
                    edge_type_counts[cname] = edge_type_counts.get(cname, 0) + 1
                    if ct != GeomAbs_Line:
                        all_line = False
                except Exception:
                    all_line = False
            e_exp.Next()

        f_params: dict[str, Any] = {}
        if stype == GeomAbs_Plane:
            pln = surf.Plane()
            n_dir = pln.Axis().Direction().Coord()
            if face.Orientation() == TopAbs_REVERSED:
                n_dir = (-n_dir[0], -n_dir[1], -n_dir[2])
            f_params["normal"] = [round(float(x), 4) for x in n_dir]
            if e_cnt == 3 and all_line:
                code = 5
                retained_tris += 1
                retained_faces_map.Add(face)
            else:
                code = 0
        elif stype == GeomAbs_Cylinder:
            code = 1
            cyl = surf.Cylinder()
            f_params["radius_mm"] = round(float(cyl.Radius()), 4)
            f_params["axis"] = [round(float(x), 4) for x in cyl.Axis().Direction().Coord()]
            f_params["origin"] = [round(float(x), 3) for x in cyl.Location().Coord()]
        elif stype == GeomAbs_Cone:
            code = 2
            cn = surf.Cone()
            f_params["semi_angle_deg"] = round(float(math.degrees(abs(cn.SemiAngle()))), 3)
            f_params["axis"] = [round(float(x), 4) for x in cn.Axis().Direction().Coord()]
            f_params["apex"] = [round(float(x), 3) for x in cn.Apex().Coord()]
        elif stype == GeomAbs_Sphere:
            code = 3
            sp = surf.Sphere()
            f_params["radius_mm"] = round(float(sp.Radius()), 4)
            f_params["center"] = [round(float(x), 3) for x in sp.Location().Coord()]
        elif stype == GeomAbs_Torus:
            code = 4
            tor = surf.Torus()
            f_params["major_radius_mm"] = round(float(tor.MajorRadius()), 4)
            f_params["minor_radius_mm"] = round(float(tor.MinorRadius()), 4)
            f_params["axis"] = [round(float(x), 4) for x in tor.Axis().Direction().Coord()]
            f_params["center"] = [round(float(x), 3) for x in tor.Location().Coord()]
        elif stype in (GeomAbs_BSplineSurface, GeomAbs_BezierSurface):
            code = 6
            splines += 1
        else:
            code = 7

        surf_counts[SURFACE_TYPES[code]["key"]] += 1

        f_tol = float(BRep_Tool.Tolerance_s(face))
        loc = TopLoc_Location()
        tri_h = BRep_Tool.Triangulation_s(face, loc)
        face_sample_pts: list[list[float]] = []
        tri_fast_area: float | None = None
        tri_fast_cent: list[float] | None = None
        if tri_h is not None:
            trsf = loc.Transformation()
            rev = face.Orientation() == TopAbs_REVERSED
            n_ft = tri_h.NbTriangles()
            sample_step = max(1, n_ft // 25)
            for ti in range(1, n_ft + 1):
                t = tri_h.Triangle(ti)
                i1, i2, i3 = t.Get()
                if rev:
                    i2, i3 = i3, i2
                p1 = tri_h.Node(i1).Transformed(trsf)
                p2 = tri_h.Node(i2).Transformed(trsf)
                p3 = tri_h.Node(i3).Transformed(trsf)
                x1, y1, z1 = p1.X(), p1.Y(), p1.Z()
                x2, y2, z2 = p2.X(), p2.Y(), p2.Z()
                x3, y3, z3 = p3.X(), p3.Y(), p3.Z()
                all_tris.append([[x1, y1, z1], [x2, y2, z2], [x3, y3, z3]])
                all_ft.append(code)
                all_face_ids.append(face_id)
                if code == 5 and n_ft == 1:
                    ux, uy, uz = x2 - x1, y2 - y1, z2 - z1
                    vx, vy, vz = x3 - x1, y3 - y1, z3 - z1
                    cx = uy * vz - uz * vy
                    cy = uz * vx - ux * vz
                    cz = ux * vy - uy * vx
                    tri_fast_area = round(0.5 * math.sqrt(cx * cx + cy * cy + cz * cz), 4)
                    tri_fast_cent = [round((x1 + x2 + x3) / 3.0, 3), round((y1 + y2 + y3) / 3.0, 3), round((z1 + z2 + z3) / 3.0, 3)]
                if (ti - 1) % sample_step == 0 and len(face_sample_pts) < 25:
                    face_sample_pts.append([(x1 + x2 + x3) / 3.0, (y1 + y2 + y3) / 3.0, (z1 + z2 + z3) / 3.0])

        if tri_fast_area is not None and tri_fast_cent is not None:
            f_area = tri_fast_area
            f_cent = tri_fast_cent
        else:
            gp = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, gp)
            f_area = round(float(gp.Mass()), 4)
            cm = gp.CentreOfMass()
            f_cent = [round(float(cm.X()), 3), round(float(cm.Y()), 3), round(float(cm.Z()), 3)]

        stype_key = SURFACE_TYPES[code]["key"]
        s_start = len(pending_sample_pts)
        if face_sample_pts:
            pending_sample_pts.extend(face_sample_pts)
        else:
            pending_sample_pts.append(f_cent)
        pending_sample_ranges.append((s_start, len(pending_sample_pts)))

        brep_faces_meta.append(
            {
                "face_id": face_id,
                "surface_type": stype_key,
                "occt_type": stype_name,
                "code": code,
                "is_retained_tri": code == 5,
                "is_fallback": False,
                "area_mm2": f_area,
                "tolerance_mm": float(f"{f_tol:.2e}"),
                "n_edges": e_cnt,
                "seam_edges": face_seams,
                "edge_types": edge_type_counts,
                "centroid": f_cent,
                "params": f_params,
                "source_region_id": None,
                "stage1_kind": "",
                "stage1_passes": [],
                "stage2_passes": [],
                "demotion_reason": "",
            }
        )
        exp.Next()

    if not all_tris:
        raise RuntimeError(f"OCCT produced 0 tessellated triangles for {step_path}")

    # Resolve per-face Stage 1/2 provenance in a SINGLE vectorized KD-Tree batch query!
    batch_nn: np.ndarray | None = None
    if s1_tree is not None and s1_tri_rids is not None and region_op_map and pending_sample_pts:
        _, nn_all = s1_tree.query(np.asarray(pending_sample_pts, dtype=np.float64), k=1)
        batch_nn = np.atleast_1d(nn_all)

    for f_idx_m, fmeta in enumerate(brep_faces_meta):
        stype_key = fmeta["surface_type"]
        matched_reg = None
        if batch_nn is not None and s1_tri_rids is not None and region_op_map:
            s0, s1_end = pending_sample_ranges[f_idx_m]
            rids_hit = [int(s1_tri_rids[int(idx)]) for idx in batch_nn[s0:s1_end]]
            votes: dict[int, int] = {}
            for rid_v in rids_hit:
                if rid_v >= 0 and str(rid_v) in region_op_map:
                    votes[rid_v] = votes.get(rid_v, 0) + 1
            if votes:
                top_cnt, top_rid = max((cnt, rid_v) for rid_v, cnt in votes.items())
                same_kind = [
                    (cnt, rid_v)
                    for rid_v, cnt in votes.items()
                    if str(region_op_map[str(rid_v)].get("stage1_kind", "")).lower() == stype_key
                    or (stype_key == "bspline" and str(region_op_map[str(rid_v)].get("stage1_kind", "")).lower() == "retained_facet")
                ]
                if same_kind and max(same_kind)[0] >= max(1, int(0.5 * top_cnt)):
                    best_rid = max(same_kind)[1]
                else:
                    best_rid = top_rid
                matched_reg = region_op_map.get(str(best_rid))
        if matched_reg is None and region_op_list:
            matched_reg = _match_brep_face_to_region(stype_key, fmeta["centroid"], fmeta["params"], region_op_list)

        if matched_reg is not None:
            s1_kind_m = str(matched_reg.get("stage1_kind", ""))
            dem_r = str(matched_reg.get("demotion_reason", ""))
            peel_r = str(matched_reg.get("peel_reason", ""))
            is_fallback_face = False
            if stype_key in ("plane", "retained"):
                if dem_r:
                    is_fallback_face = True
                elif peel_r and s1_kind_m in ("cylinder", "cone", "sphere", "torus"):
                    is_fallback_face = True
                    dem_r = peel_r
            if is_fallback_face:
                fallback_faces_count += 1
            reg_p = matched_reg.get("params") or {}
            is_non_elem_reg = bool(
                matched_reg.get("is_non_elementary")
                or reg_p.get("non_elementary")
                or reg_p.get("is_helical_thread")
            )
            if (
                (fmeta["code"] == 5 or (fmeta["code"] == 0 and int(fmeta.get("n_edges", 0)) == 3))
                and not is_fallback_face
                and s1_kind_m == "retained_facet"
                and is_non_elem_reg
            ):
                prev_key = SURFACE_TYPES[fmeta["code"]]["key"]
                fmeta["code"] = 8
                fmeta["surface_type"] = "non_elementary"
                fmeta["is_non_elementary"] = True
                fmeta["is_helical_thread"] = bool(matched_reg.get("is_helical_thread") or reg_p.get("is_helical_thread"))
                surf_counts[prev_key] = max(0, surf_counts.get(prev_key, 0) - 1)
                surf_counts["non_elementary"] = surf_counts.get("non_elementary", 0) + 1
            else:
                fmeta["is_non_elementary"] = False
            fmeta["is_fallback"] = is_fallback_face
            fmeta["source_region_id"] = matched_reg.get("region_id")
            fmeta["stage1_kind"] = s1_kind_m
            fmeta["stage1_passes"] = list(matched_reg.get("stage1_passes") or [])
            fmeta["stage2_passes"] = list(matched_reg.get("stage2_passes") or [])
            fmeta["demotion_reason"] = dem_r

    # Sync per-triangle face_types codes with reclassified non-elementary faces (code 8)
    non_elem_fids = {int(fm["face_id"]) for fm in brep_faces_meta if fm.get("code") == 8}
    if non_elem_fids:
        for tri_i, fid_i in enumerate(all_face_ids):
            if fid_i in non_elem_fids:
                all_ft[tri_i] = 8

    # Extract TRUE STEP B-Rep topological edges + compact interactive picking polylines
    ef_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, ef_map)
    free_edges = 0
    seam_edges = degenerate_edges = full_circles = 0
    max_edge_tol = 0.0
    edge_segs: list[list[float]] = []
    ret_edge_segs: list[list[float]] = []
    brep_edges_meta: list[dict[str, Any]] = []

    for i in range(1, ef_map.Extent() + 1):
        faces_list = ef_map.FindFromIndex(i)
        edge = TopoDS.Edge_s(ef_map.FindKey(i))
        max_edge_tol = max(max_edge_tol, BRep_Tool.Tolerance_s(edge))
        if BRep_Tool.Degenerated_s(edge):
            # Pole/apex placeholders have no 3D boundary curve.
            degenerate_edges += 1
            continue
        uniq_faces: list[Any] = []
        adj_fids: list[int] = []
        for f_item in faces_list:
            ff = TopoDS.Face_s(f_item)
            if not any(ff.IsSame(u) for u in uniq_faces):
                uniq_faces.append(ff)
                f_idx = face_index_map.FindIndex(ff)
                if f_idx > 0:
                    adj_fids.append(f_idx - 1)
        # Hide artificial closed-surface seam edge (same single face on both sides)
        if len(uniq_faces) == 1 and BRep_Tool.IsClosed_s(edge, uniq_faces[0]):
            seam_edges += 1
            continue
        is_free = len(uniq_faces) < 2
        free_edges += int(is_free)
        touches_retained = is_free or (retained_faces_map.Extent() > 0 and any(retained_faces_map.Contains(ff) for ff in uniq_faces))
        try:
            curve = BRepAdaptor_Curve(edge)
            u0, u1 = curve.FirstParameter(), curve.LastParameter()
            if math.isfinite(u0) and math.isfinite(u1) and abs(u1 - u0) > 1e-9:
                ctype = curve.GetType()
                cname = ctype.name.removeprefix("GeomAbs_")
                full_circle = ctype == GeomAbs_Circle and math.isclose(u1 - u0, math.tau, abs_tol=1e-8)
                full_circles += int(full_circle)
                n_seg = 1 if ctype == GeomAbs_Line else 36
                pts = []
                for k in range(n_seg + 1):
                    p = curve.Value(u0 + (u1 - u0) * (k / n_seg))
                    pts.append([p.X(), p.Y(), p.Z()])
                target_segs = ret_edge_segs if touches_retained else edge_segs
                for k in range(n_seg):
                    target_segs.append(pts[k])
                    target_segs.append(pts[k + 1])

                if len(brep_edges_meta) < 10000:
                    if ctype == GeomAbs_Line and len(pts) == 2:
                        elen = round(float(math.dist(pts[0], pts[1])), 4)
                    else:
                        egp = GProp_GProps()
                        BRepGProp.LinearProperties_s(edge, egp)
                        elen = round(float(egp.Mass()), 4)
                    etol = float(BRep_Tool.Tolerance_s(edge))
                    erad = None
                    if ctype == GeomAbs_Circle:
                        erad = round(float(curve.Circle().Radius()), 4)
                    elif ctype == GeomAbs_Ellipse:
                        erad = round(float(curve.Ellipse().MajorRadius()), 4)
                    # A closed circle needs the same segments for drawing and picking.
                    pick_step = 1 if full_circle or len(pts) <= 13 else max(1, (len(pts) - 1) // 12)
                    pick_pts = pts[::pick_step]
                    if pick_pts[-1] != pts[-1]:
                        pick_pts.append(pts[-1])
                    brep_edges_meta.append(
                        {
                            "edge_id": len(brep_edges_meta),
                            "curve_type": cname,
                            "is_full_circle": full_circle,
                            "length_mm": elen,
                            "radius_mm": erad,
                            "tolerance_mm": float(f"{etol:.2e}"),
                            "adjacent_faces": adj_fids,
                            "is_free": is_free,
                            "is_retained": touches_retained,
                            "pts": [round(c, 3) for pt in pick_pts for c in pt],
                        }
                    )
        except Exception:
            pass

    # Extract unique B-Rep topological vertices for interactive Point picking
    ve_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_VERTEX, TopAbs_EDGE, ve_map)
    brep_verts_meta: list[dict[str, Any]] = []
    for vi in range(1, min(ve_map.Extent(), 8000) + 1):
        vtx = TopoDS.Vertex_s(ve_map.FindKey(vi))
        vp = BRep_Tool.Pnt_s(vtx)
        vtol = float(BRep_Tool.Tolerance_s(vtx))
        # Ancestors repeat for both owning faces and for both uses of a seam.
        incident = TopTools_IndexedMapOfShape()
        for item in ve_map.FindFromIndex(vi):
            edge = TopoDS.Edge_s(item)
            if not BRep_Tool.Degenerated_s(edge):
                incident.Add(edge)
        valence = sum(1 + int(BRep_Tool.IsClosed_s(e)) for e in incident)
        brep_verts_meta.append(
            {
                "vertex_id": vi - 1,
                "xyz": [round(float(vp.X()), 3), round(float(vp.Y()), 3), round(float(vp.Z()), 3)],
                "tolerance_mm": float(f"{vtol:.2e}"),
                "valence": valence,
            }
        )

    tris_arr = np.asarray(all_tris, dtype=np.float32)
    verts_flat = tris_arr.reshape(-1, 3)
    norms = _compute_tri_normals(tris_arr)
    ft_arr = np.asarray(all_ft, dtype=np.int32)
    fids_arr = np.asarray(all_face_ids, dtype=np.int32)
    edges_arr = np.asarray(edge_segs, dtype=np.float32) if edge_segs else np.zeros((0, 3), dtype=np.float32)
    ret_edges_arr = np.asarray(ret_edge_segs, dtype=np.float32) if ret_edge_segs else np.zeros((0, 3), dtype=np.float32)
    # Combined edges for 4-view PNG snapshot
    png_edges = np.vstack([edges_arr, ret_edges_arr]) if (len(edges_arr) and len(ret_edges_arr)) else (edges_arr if len(edges_arr) else ret_edges_arr)

    edge_stats = {
        "topological_edges": ef_map.Extent(),
        "seam_edges": seam_edges,
        "degenerate_edges": degenerate_edges,
        "non_seam_edges": ef_map.Extent() - seam_edges - degenerate_edges,
        "full_circle_edges": full_circles,
        "max_edge_tol_mm": max_edge_tol,
    }
    export_mesh_json(
        verts_flat,
        norms,
        ft_arr,
        edges_arr,
        mesh_out_path,
        brep_surface_counts=surf_counts,
        brep_face_count=total_faces,
        retained_edges=ret_edges_arr,
        face_ids=fids_arr,
        extra_payload={
            "brep_faces": brep_faces_meta,
            "brep_edges": brep_edges_meta,
            "brep_vertices": brep_verts_meta,
            **edge_stats,
            "fallback_face_count": fallback_faces_count,
            "fallback_warnings": fallback_warnings_in,
        },
    )
    analyzer = BRepCheck_Analyzer(shape)
    valid = bool(analyzer.IsValid())
    curved = surf_counts["cylinder"] + surf_counts["cone"] + surf_counts["sphere"] + surf_counts["torus"]

    return {
        "verts": verts_flat,
        "norms": norms,
        "face_types": ft_arr,
        "edges": png_edges,
        "metrics": {
            "occt_valid": valid,
            "watertight_valid": valid and (free_edges == 0),
            "free_edges": free_edges,
            "forbidden_splines": splines,
            "faces": total_faces,
            "retained_triangles": retained_tris,
            "non_elementary_triangles": int(surf_counts.get("non_elementary", 0)),
            "fallback_face_count": fallback_faces_count,
            "torus_count": surf_counts["torus"],
            "curved_faces": curved,
            "surface_counts": surf_counts,
            "vertex_count_brep": ve_map.Extent(),
            "edge_count_brep": len(brep_edges_meta),
            **edge_stats,
        },
    }


# ---------------- Deterministic Locked-Camera 4-View Engineering PNG Renderer ----------------

VIEW_DIRS = (
    ("FRONT", np.array([0.0, -1.0, 0.0])),
    ("RIGHT", np.array([1.0, 0.0, 0.0])),
    ("TOP", np.array([0.0, 0.0, 1.0])),
    ("ISO", np.array([1.0, -1.0, 0.82])),
)


def _view_basis(direction: np.ndarray) -> np.ndarray:
    n = direction / np.linalg.norm(direction)
    up_hint = np.array([0.0, 1.0, 0.0]) if abs(n[2]) > 0.95 else np.array([0.0, 0.0, 1.0])
    right = np.cross(up_hint, n)
    right = right / np.linalg.norm(right)
    up = np.cross(n, right)
    return np.stack([right, up, n], axis=0)


def _load_ui_font(size: int = 13):
    """Find a local system CJK-capable TrueType font so Chinese part names never render as boxes."""
    from PIL import ImageFont

    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _rasterize_tile_zbuffer(
    px: np.ndarray,
    py: np.ndarray,
    pz_v: np.ndarray,
    shaded: np.ndarray,
    tile_size: int,
    edges_proj: np.ndarray | None = None,
    diag: float = 10.0,
) -> "PIL.Image.Image":
    """
    Fast pure-NumPy orthographic Z-buffer rasterizer with true edge depth-occlusion!
    Eliminates X-ray back-edge bleed-through AND Painter's algorithm triangle sorting artifacts.
    """
    from PIL import Image

    W = H = tile_size
    rgb = np.full((H, W, 3), (21, 28, 42), dtype=np.uint8)
    zbuf = np.full((H, W), -1e30, dtype=np.float32)

    # A barycentric weight can be as low as -0.001. Expand the bounds
    # by twice that fraction of the span before testing pixel centres.
    def bounds(coords, size):
        lo, hi = coords.min(axis=1), coords.max(axis=1)
        pad = 0.002 * (hi - lo)
        start = np.clip(np.ceil(lo - pad - 0.5), 0, size).astype(np.intp)
        stop = np.clip(np.floor(hi + pad - 0.5) + 1, 0, size).astype(np.intp)
        return start, stop - start

    x0, width = bounds(px, W)
    y0, height = bounds(py, H)
    ax, ay, az = px[:, 0], py[:, 0], pz_v[:, 0]
    bx, by, bz = px[:, 1], py[:, 1], pz_v[:, 1]
    cx, cy, cz = px[:, 2], py[:, 2], pz_v[:, 2]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    counts = width * height
    counts[np.abs(denom) < 1e-4] = 0
    ends = counts.cumsum()
    starts = ends - counts
    inv = np.divide(1., denom, out=np.zeros_like(denom), where=counts > 0)

    # Stream bounding-box samples in bounded batches, even for giant
    # triangles. Reduce depth first, then keep the first face at a tie.
    depth = zbuf.ravel()
    owner = np.full(depth.shape, len(px), dtype=np.intp)
    batch = 131072
    total = int(counts.sum())
    for first in range(0, total, batch):
        stop = min(total, first + batch)
        lo = ends.searchsorted(first, side="right")
        hi = ends.searchsorted(stop) + 1
        reps = counts[lo:hi].copy()
        reps[0] -= first - starts[lo]
        reps[-1] -= ends[hi - 1] - stop
        t = np.repeat(np.arange(lo, hi), reps)
        row, col = np.divmod(np.arange(first, stop) - starts[t], width[t])
        x, y = x0[t] + col, y0[t] + row
        dx = x.astype(np.float32) + 0.5 - cx[t]
        dy = y.astype(np.float32) + 0.5 - cy[t]
        w0 = ((by[t] - cy[t]) * dx + (cx[t] - bx[t]) * dy) * inv[t]
        w1 = ((cy[t] - ay[t]) * dx + (ax[t] - cx[t]) * dy) * inv[t]
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        z = (w0 * az[t] + w1 * bz[t] + w2 * cz[t])[inside].astype(depth.dtype, copy=False)
        pixel = y[inside] * W + x[inside]
        closer = z > depth[pixel]
        pixel, z, face = pixel[closer], z[closer], t[inside][closer]
        np.maximum.at(depth, pixel, z)
        front = z == depth[pixel]
        owner[pixel] = len(px)
        np.minimum.at(owner, pixel[front], face[front])
    filled = owner < len(px)
    rgb.reshape(-1, 3)[filled] = shaded[owner[filled]]

    # Test edge samples against the complete surface depth buffer.
    if edges_proj is not None and len(edges_proj) > 0:
        z_bias = max(diag * 0.014, 0.15)
        for first in range(0, len(edges_proj), 2048):
            edges = edges_proj[first:first + 2048]
            start = edges[:, 0]
            delta = edges[:, 1] - start
            length = np.max(np.abs(delta[:, :2]), axis=1).astype(np.intp)
            counts = np.where(length == 0, 1, np.minimum(length + 2, 600))
            i = np.repeat(np.arange(len(edges)), counts)
            sample = np.arange(len(i)) - (counts.cumsum() - counts)[i]
            t = sample.astype(np.float32) / np.maximum(counts[i] - 1, 1).astype(np.float32)
            x, y, ez = (start[i] + delta[i] * t[:, None]).T
            ix, iy = np.rint(x).astype(np.intp), np.rint(y).astype(np.intp)
            valid = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            ix, iy = ix[valid], iy[valid]
            vis = (ez[valid] + z_bias) >= zbuf[iy, ix]
            rgb[iy[vis], ix[vis]] = (15, 23, 42)

    return Image.fromarray(rgb, mode="RGB")


def render_4view_png(
    verts: np.ndarray,
    norms: np.ndarray,
    face_types: np.ndarray,
    out_png: Path,
    *,
    bbox_lock: dict[str, Any] | None = None,
    title: str = "",
    edges: np.ndarray | None = None,
    tile_size: int = 380,
) -> Path:
    """
    Fast pure-NumPy + PIL locked-camera 4-view orthographic engineering screenshot
    with true 2D Z-buffer occlusion (zero X-ray back-edge bleed) and CJK font support!
    """
    from PIL import Image, ImageDraw

    n_tris = len(verts) // 3
    tris = verts.reshape(n_tris, 3, 3).astype(np.float32)
    ft = np.asarray(face_types, dtype=np.int32)
    if len(ft) != n_tris:
        ft = np.zeros(n_tris, dtype=np.int32)

    if bbox_lock and bbox_lock.get("min") and bbox_lock.get("max"):
        bmin = np.asarray(bbox_lock["min"], dtype=np.float32)
        bmax = np.asarray(bbox_lock["max"], dtype=np.float32)
    else:
        bmin = verts.min(axis=0).astype(np.float32)
        bmax = verts.max(axis=0).astype(np.float32)
    center3d = (bmin + bmax) * 0.5
    diag = max(float(np.linalg.norm(bmax - bmin)), 1e-6)
    scale = (tile_size - 34) / diag

    # Build RGB palette table
    palette = np.zeros((16, 3), dtype=np.float32)
    for code, info in SURFACE_TYPES.items():
        palette[code] = np.asarray(info["rgb"], dtype=np.float32)

    font_hdr = _load_ui_font(13)
    font_tag = _load_ui_font(11)

    pad = 10
    hdr = 32
    W = tile_size * 2 + pad * 3
    H = tile_size * 2 + pad * 3 + hdr
    canvas = Image.new("RGB", (W, H), (14, 19, 29))
    cdraw = ImageDraw.Draw(canvas)
    cdraw.text((12, 8), (title or "Mesh2BRep 4-View Snapshot")[:96], fill=(226, 232, 240), font=font_hdr)

    light = np.array([0.35, -0.45, 0.82], dtype=np.float32)
    light /= np.linalg.norm(light)

    for idx, (vname, vdir) in enumerate(VIEW_DIRS):
        basis = _view_basis(vdir).astype(np.float32)
        rel = tris - center3d
        proj = np.einsum("tvc,kc->tvk", rel, basis)  # (T, 3, 3): x, y, z(depth)
        px = proj[:, :, 0] * scale + tile_size * 0.5
        py = -proj[:, :, 1] * scale + tile_size * 0.5
        pz_v = proj[:, :, 2]

        ndotl = np.abs(np.einsum("tc,c->t", norms, basis[2]))
        ndotl2 = np.clip(np.einsum("tc,c->t", norms, light), 0.0, 1.0)
        shade = 0.42 + 0.38 * ndotl + 0.25 * ndotl2
        base_cols = palette[np.clip(ft, 0, 15)]
        shaded = np.clip(base_cols * shade[:, None], 0, 255).astype(np.uint8)

        edges_proj = None
        if edges is not None and len(edges) >= 2:
            erel = edges.reshape(-1, 2, 3) - center3d
            ep = np.einsum("evc,kc->evk", erel, basis)
            edges_proj = np.empty_like(ep)
            edges_proj[:, :, 0] = ep[:, :, 0] * scale + tile_size * 0.5
            edges_proj[:, :, 1] = -ep[:, :, 1] * scale + tile_size * 0.5
            edges_proj[:, :, 2] = ep[:, :, 2]

        tile = _rasterize_tile_zbuffer(px, py, pz_v, shaded, tile_size, edges_proj=edges_proj, diag=diag)
        draw = ImageDraw.Draw(tile)
        draw.rectangle([(0, 0), (tile_size - 1, tile_size - 1)], outline=(45, 62, 88), width=1)
        draw.rectangle([(6, 6), (64, 24)], fill=(14, 19, 29))
        draw.text((12, 8), vname, fill=(56, 189, 248), font=font_tag)

        gx = pad + (idx % 2) * (tile_size + pad)
        gy = hdr + pad + (idx // 2) * (tile_size + pad)
        canvas.paste(tile, (gx, gy))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)
    return out_png
