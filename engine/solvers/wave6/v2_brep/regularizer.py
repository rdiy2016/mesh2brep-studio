"""GlobFit + Mesh2Brep Intersection-Aware Constrained Global Primitive Regularizer.

Detects geometric relations (parallel, orthogonal, coplanar, coaxial, concentric,
sphere-on-axis, exact tangency, equal radii) across segmented analytic primitives,
filters conflicts hierarchically, solves a coupled sparse nonlinear least-squares
problem (``scipy.optimize.least_squares``) with exact manifold polishing, and
strictly audits every region against its full-mesh STL deviation budget with
automatic per-constraint rollback.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
import os
from time import perf_counter
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from engine.solvers.wave6.v2_seg.schema import ANALYTIC_KINDS, RegionSpec, SegmentationResult

from .geometry import (
    evaluate_region_errors,
    normalize_params,
    ortho_basis,
    outward_normals,
    project_points,
    signed_distance,
    unit_vec,
)

# Higher number = higher priority (harder to drop during conflict resolution / rollback)
RELATION_PRIORITY: dict[str, int] = {
    "TANGENT_SPHERE_CYLINDER": 100,
    "TANGENT_SPHERE_CONE": 100,
    "TANGENT_CYLINDER_PLANE": 95,
    "TANGENT_SPHERE_PLANE": 95,
    "TANGENT_CONE_PLANE": 95,
    "TANGENT_TORUS_CYLINDER": 95,
    "TANGENT_TORUS_CYLINDER_ELBOW": 95,
    "TANGENT_TORUS_CONE": 95,
    "TANGENT_TORUS_SPHERE": 95,
    "TANGENT_TORUS_PLANE": 95,
    "COAXIAL": 80,
    "CONCENTRIC": 80,
    "SPHERE_ON_AXIS": 75,
    "COPLANAR": 70,
    "PARALLEL": 60,
    "ORTHOGONAL": 50,
    "EQUAL_RADIUS": 30,
}

AXIAL_KINDS = ("cylinder", "cone", "torus", "elliptic_extrusion")
DIRECTED_KINDS = ("plane",) + AXIAL_KINDS


@dataclass
class RegularizerConfig:
    angle_tol_deg: float = 1.5
    coplanar_dist_tol_mm: float = 0.03
    coaxial_dist_tol_mm: float = 0.04
    tangency_dist_tol_mm: float = 0.04
    tangency_max_dihedral_deg: float = 25.0
    radius_abs_tol_mm: float = 0.03
    radius_rel_tol: float = 0.015
    max_region_err_mm: float = 0.015
    slack_over_orig_mm: float = 0.0020
    boundary_weight: float = 2.5
    max_samples_per_region: int = 64
    max_nfev: int = 30
    global_pair_limit: int = 40
    curved_only_plane_limit: int = 80
    max_component_regions: int = 20
    enable_equal_radius: bool = True
    enable_coplanar: bool = True
    enable_tangency: bool = True


@dataclass
class GeometricRelation:
    rel_id: int
    rel_type: str
    regions: tuple[int, int]
    priority: int
    initial_error: float
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RegularizationAudit:
    relations_detected: int
    relations_enforced: int
    relations_reverted: int
    enforced_by_type: dict[str, int]
    reverted_reasons: list[str]
    max_angle_snap_deg: float
    max_radius_snap_mm: float
    max_origin_snap_mm: float
    before_max_seam_gap_mm: float
    after_max_seam_gap_mm: float
    before_rms_seam_gap_mm: float
    after_rms_seam_gap_mm: float
    before_max_region_err_mm: float
    after_max_region_err_mm: float
    max_constraint_residual: float
    wall_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "relations_detected": self.relations_detected,
            "relations_enforced": self.relations_enforced,
            "relations_reverted": self.relations_reverted,
            "enforced_by_type": dict(self.enforced_by_type),
            "reverted_reasons": list(self.reverted_reasons),
            "max_angle_snap_deg": round(self.max_angle_snap_deg, 6),
            "max_radius_snap_mm": round(self.max_radius_snap_mm, 6),
            "max_origin_snap_mm": round(self.max_origin_snap_mm, 6),
            "before_max_seam_gap_mm": round(self.before_max_seam_gap_mm, 6),
            "after_max_seam_gap_mm": round(self.after_max_seam_gap_mm, 6),
            "before_rms_seam_gap_mm": round(self.before_rms_seam_gap_mm, 6),
            "after_rms_seam_gap_mm": round(self.after_rms_seam_gap_mm, 6),
            "before_max_region_err_mm": round(self.before_max_region_err_mm, 6),
            "after_max_region_err_mm": round(self.after_max_region_err_mm, 6),
            "max_constraint_residual": float(self.max_constraint_residual),
            "wall_seconds": round(self.wall_seconds, 4),
        }


def _get_direction(kind: str, params: dict[str, Any]) -> np.ndarray | None:
    if kind == "plane":
        return unit_vec(params["normal"])
    if kind in AXIAL_KINDS:
        return unit_vec(params["axis"])
    return None


def _get_origin(kind: str, params: dict[str, Any]) -> np.ndarray:
    if kind == "plane":
        return np.asarray(params["origin"], dtype=np.float64)
    if kind in ("cylinder", "elliptic_extrusion"):
        return np.asarray(params["origin"], dtype=np.float64)
    if kind == "cone":
        return np.asarray(params["apex"], dtype=np.float64)
    if kind in ("sphere", "torus"):
        return np.asarray(params["center"], dtype=np.float64)
    raise ValueError(kind)


def _get_radius(kind: str, params: dict[str, Any]) -> float | None:
    if kind in ("cylinder", "sphere"):
        return float(params["radius"])
    return None


def _axis_line_dist_at(
    o1: np.ndarray, a1: np.ndarray, o2: np.ndarray, a2: np.ndarray, pt: np.ndarray
) -> float:
    """Perpendicular distance between point projected on line 2 and line 1 (and vice versa)."""
    p1 = o1 + float((pt - o1) @ a1) * a1
    p2 = o2 + float((pt - o2) @ a2) * a2
    return float(np.linalg.norm(p1 - p2))


def measure_seam_gaps(
    seg: SegmentationResult, params_by_rid: dict[int, dict[str, Any]]
) -> tuple[float, float]:
    """Measure (max_seam_gap_mm, rms_seam_gap_mm) across all analytic-analytic shared seams.

    For each shared boundary vertex ``v`` between adjacent analytic faces A and B:
    - If surfaces meet transversally (|n_A x n_B| >= 0.15), measures the distance from ``v``
      to the local intersection curve ``S_A ∩ S_B`` (2-step minimum-norm Newton projection).
    - If surfaces meet nearly tangentially (|n_A x n_B| < 0.15), measures the direct
      surface-to-surface tangency gap ``max(|f_B(proj_A(v))|, |f_A(proj_B(v))|)``!
    """
    gaps: list[float] = []
    verts = seg.vertices
    regions = seg.regions

    for adj in seg.adjacencies:
        ra, rb = regions[adj.region_a], regions[adj.region_b]
        if ra.kind == "retained_facet" or rb.kind == "retained_facet":
            continue
        pa = params_by_rid[ra.region_id]
        pb = params_by_rid[rb.region_id]
        v_ids = sorted({v for ch in adj.vertex_chains for v in ch})
        if not v_ids:
            continue
        pts = verts[v_ids]
        na = outward_normals(ra.kind, pa, pts)
        nb = outward_normals(rb.kind, pb, pts)
        sin_ang = np.linalg.norm(np.cross(na, nb), axis=1)

        # Tangent / near-tangent vertices: cross-projection gap exposes grazing misalignment directly
        tang_mask = sin_ang < 0.15
        if np.any(tang_mask):
            tp = pts[tang_mask]
            qa = project_points(ra.kind, pa, tp)
            qb = project_points(rb.kind, pb, tp)
            g_ab = np.abs(signed_distance(rb.kind, pb, qa))
            g_ba = np.abs(signed_distance(ra.kind, pa, qb))
            gaps.extend(np.maximum(g_ab, g_ba).tolist())

        # Transversal vertices: distance from v to intersection curve S_A ∩ S_B
        trans_mask = ~tang_mask
        if np.any(trans_mask):
            xp = pts[trans_mask].copy()
            x0 = xp.copy()
            for _ in range(3):
                fa = signed_distance(ra.kind, pa, xp)
                fb = signed_distance(rb.kind, pb, xp)
                n1 = outward_normals(ra.kind, pa, xp)
                n2 = outward_normals(rb.kind, pb, xp)
                # Minimum-norm step solving [n1; n2] dx = -[fa; fb]
                # G = [[1, c], [c, 1]], det = 1 - c^2
                c = np.einsum("ij,ij->i", n1, n2)
                det = np.maximum(1.0 - c * c, 1e-6)
                lam1 = -(fa - c * fb) / det
                lam2 = -(fb - c * fa) / det
                dx = lam1[:, None] * n1 + lam2[:, None] * n2
                xp = xp + dx
            d_curve = np.linalg.norm(xp - x0, axis=1)
            # Also include residual surface mismatch in case Newton didn't close
            rem = np.maximum(
                np.abs(signed_distance(ra.kind, pa, xp)),
                np.abs(signed_distance(rb.kind, pb, xp)),
            )
            gaps.extend((d_curve + rem).tolist())

    if not gaps:
        return 0.0, 0.0
    arr = np.asarray(gaps, dtype=np.float64)
    return float(np.max(arr)), float(np.sqrt(np.mean(arr * arr)))


def _region_centroids(seg: SegmentationResult) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for r in seg.regions:
        if r.face_indices is not None and len(r.face_indices) > 0:
            vs = np.unique(seg.faces[r.face_indices])
            out[r.region_id] = seg.vertices[vs].mean(axis=0)
        else:
            out[r.region_id] = np.zeros(3, dtype=np.float64)
    return out


def _region_extents(seg: SegmentationResult) -> dict[int, float]:
    """Compute bounding-sphere radius (half-extent) of each region for extent-scaled angle filtering."""
    out: dict[int, float] = {}
    for r in seg.regions:
        if r.face_indices is not None and len(r.face_indices) > 0:
            pts = seg.vertices[np.unique(seg.faces[r.face_indices])]
            c = pts.mean(axis=0)
            out[r.region_id] = float(np.max(np.linalg.norm(pts - c, axis=1)))
        else:
            out[r.region_id] = 1.0
    return out


def _detect_relations(
    seg: SegmentationResult,
    params_by_rid: dict[int, dict[str, Any]],
    centroids: dict[int, np.ndarray],
    orig_errors: dict[int, tuple[float, float, float, float]],
    budgets: dict[int, float],
    cfg: RegularizerConfig,
) -> list[GeometricRelation]:
    """Detect candidate geometric relations with noise-aware extent scaling & O(N) large-part scaling."""
    analytic = [r for r in seg.regions if r.kind in ANALYTIC_KINDS]
    extents = _region_extents(seg)
    adj_map: dict[tuple[int, int], Any] = {
        (a.region_a, a.region_b): a for a in seg.adjacencies
    }

    cos_par = math.cos(math.radians(cfg.angle_tol_deg))
    sin_orth = math.sin(math.radians(cfg.angle_tol_deg))
    large_part = len(analytic) > cfg.global_pair_limit
    rels: list[GeometricRelation] = []
    next_id = 0

    def add_rel(rtype: str, i: int, j: int, err: float, meta: dict[str, Any] | None = None) -> None:
        nonlocal next_id
        rels.append(
            GeometricRelation(
                rel_id=next_id,
                rel_type=rtype,
                regions=(i, j),
                priority=RELATION_PRIORITY[rtype],
                initial_error=float(err),
                meta=meta or {},
            )
        )
        next_id += 1

    # On large parts (>40 analytic regions), inspect adjacent pairs + curved-to-curved pairs.
    # On very large parts (>80 analytic regions like 029/038/024/001/005/043), skip plane-plane
    # pairs (flat VSA planes are already exact!) and focus 100% on curved-curved and curved-plane
    # constraints (tangency, coaxiality, sphere-on-axis, concentricity, equal radius, axis-plane orth/par)!
    very_large = len(analytic) > cfg.curved_only_plane_limit
    if large_part:
        curved_ids = [r.region_id for r in analytic if r.kind != "plane"]
        pair_set: set[tuple[int, int]] = set()
        for a, b in adj_map.keys():
            ka, kb = seg.regions[a].kind, seg.regions[b].kind
            if ka in ANALYTIC_KINDS and kb in ANALYTIC_KINDS:
                if very_large and ka == "plane" and kb == "plane":
                    continue
                pair_set.add((a, b))
        for i in range(len(curved_ids)):
            for j in range(i + 1, len(curved_ids)):
                u, v = curved_ids[i], curved_ids[j]
                pair_set.add((u, v) if u < v else (v, u))
        candidate_pairs = sorted(pair_set)
    else:
        aids = [r.region_id for r in analytic]
        candidate_pairs = [
            (aids[i], aids[j]) for i in range(len(aids)) for j in range(i + 1, len(aids))
        ]

    # These directions are immutable throughout detection, even for regions
    # participating in thousands of curved-curved pairs.
    directions = ({r.region_id: _get_direction(r.kind, params_by_rid[r.region_id])
                   for r in analytic} if os.getenv("WAVE6_TITAN_RETRY_V2", "1") == "1" else None)
    for ia, ib in candidate_pairs:
        ra = seg.regions[ia]
        rb = seg.regions[ib]
        pa = params_by_rid[ia]
        pb = params_by_rid[ib]
        da = directions[ia] if directions is not None else _get_direction(ra.kind, pa)
        db = directions[ib] if directions is not None else _get_direction(rb.kind, pb)
        ca = centroids[ia]
        cb = centroids[ib]
        ext_a = max(0.5, extents[ia])
        ext_b = max(0.5, extents[ib])
        pair_key = (min(ia, ib), max(ia, ib))
        adj = adj_map.get(pair_key)

        # Noise-aware angular snap bound: snapping must stay within both regions' actual budgets!
        # Also allow small exact-CAD alignment (<= 0.10 deg) when budget permits.
        ang_slack_a = max(budgets[ia] - orig_errors[ia][1], 0.0005)
        ang_slack_b = max(budgets[ib] - orig_errors[ib][1], 0.0005)
        max_pos_move = max(ang_slack_a, ang_slack_b) * 2.5

        is_par = False
        is_orth = False
        par_sign = 1.0
        if da is not None and db is not None:
            dot = float(np.clip(da @ db, -1.0, 1.0))
            eff_ext = min(ext_a, ext_b)
            if abs(dot) >= cos_par:
                ang_rad = math.acos(min(1.0, abs(dot)))
                if eff_ext * math.sin(ang_rad) <= max_pos_move or (
                    ra.kind != "plane" and rb.kind != "plane" and math.degrees(ang_rad) <= 0.5
                ):
                    is_par = True
                    par_sign = 1.0 if dot >= 0.0 else -1.0
                    # NEVER lock two ADJACENT planes to PARALLEL without COPLANAR (two distinct parallel
                    # planes have empty intersection, creating an unsolvable seam!).
                    if not (adj is not None and ra.kind == "plane" and rb.kind == "plane"):
                        add_rel("PARALLEL", ia, ib, math.degrees(ang_rad), {"sign": par_sign})
            elif abs(dot) <= sin_orth:
                ang_rad = abs(0.5 * math.pi - math.acos(abs(dot)))
                if eff_ext * math.sin(ang_rad) <= max_pos_move:
                    is_orth = True
                    add_rel("ORTHOGONAL", ia, ib, math.degrees(ang_rad))

        # 2. COPLANAR (same outward-normal parallel planes within noise-aware budget)
        if cfg.enable_coplanar and ra.kind == "plane" and rb.kind == "plane" and is_par and par_sign > 0:
            oa, ob = _get_origin("plane", pa), _get_origin("plane", pb)
            off_a = abs(float((cb - oa) @ da))
            off_b = abs(float((ca - ob) @ db))
            off = max(off_a, off_b)
            if off <= min(cfg.coplanar_dist_tol_mm, max_pos_move):
                add_rel("COPLANAR", ia, ib, off)

        # 3. COAXIAL (parallel axial primitives with coincident axis lines)
        if ra.kind in AXIAL_KINDS and rb.kind in AXIAL_KINDS and is_par:
            oa, ob = _get_origin(ra.kind, pa), _get_origin(rb.kind, pb)
            d1 = _axis_line_dist_at(oa, da, ob, db, ca)
            d2 = _axis_line_dist_at(oa, da, ob, db, cb)
            dist = max(d1, d2)
            if dist <= cfg.coaxial_dist_tol_mm:
                add_rel("COAXIAL", ia, ib, dist, {"sign": par_sign})

        # 4. CONCENTRIC (spheres)
        if ra.kind == "sphere" and rb.kind == "sphere":
            dist = float(np.linalg.norm(_get_origin("sphere", pa) - _get_origin("sphere", pb)))
            if dist <= cfg.coaxial_dist_tol_mm:
                add_rel("CONCENTRIC", ia, ib, dist)

        # 5. SPHERE_ON_AXIS & Sphere-Cylinder / Sphere-Cone tangency
        if (ra.kind == "sphere" and rb.kind in AXIAL_KINDS) or (
            rb.kind == "sphere" and ra.kind in AXIAL_KINDS
        ):
            if ra.kind == "sphere":
                rs, ps, is_ = ra, pa, ia
                rx, px, ix, dx = rb, pb, ib, db
            else:
                rs, ps, is_ = rb, pb, ib
                rx, px, ix, dx = ra, pa, ia, da
            cs = np.asarray(ps["center"], dtype=np.float64)
            Rs = float(ps["radius"])
            ox = _get_origin(rx.kind, px)
            dv = cs - ox
            perp = float(np.linalg.norm(dv - float(dv @ dx) * dx))
            if perp <= cfg.coaxial_dist_tol_mm:
                add_rel("SPHERE_ON_AXIS", is_, ix, perp)
                if cfg.enable_tangency and rx.kind == "cylinder" and adj is not None:
                    Rc = float(px["radius"])
                    r_diff = abs(Rs - Rc)
                    if (
                        r_diff <= cfg.tangency_dist_tol_mm
                        and bool(ps["outward"]) == bool(px["outward"])
                        and adj.mean_dihedral_deg <= cfg.tangency_max_dihedral_deg
                    ):
                        add_rel("TANGENT_SPHERE_CYLINDER", is_, ix, max(perp, r_diff))
                if cfg.enable_tangency and rx.kind == "cone" and adj is not None:
                    z_c = float(dv @ dx)
                    alpha = float(px["half_angle"])
                    gap = abs(z_c * math.sin(alpha) - Rs)
                    if (
                        z_c > 0.0
                        and gap <= cfg.tangency_dist_tol_mm
                        and bool(ps["outward"]) == bool(px["outward"])
                        and adj.mean_dihedral_deg <= cfg.tangency_max_dihedral_deg
                    ):
                        add_rel("TANGENT_SPHERE_CONE", is_, ix, max(perp, gap))

        # 6-10. Adjacent Smooth Tangency Relations
        if cfg.enable_tangency and adj is not None and adj.mean_dihedral_deg <= cfg.tangency_max_dihedral_deg:
            if (ra.kind == "cylinder" and rb.kind == "plane") or (
                rb.kind == "cylinder" and ra.kind == "plane"
            ):
                if ra.kind == "cylinder":
                    rc, pc, ic, ac = ra, pa, ia, da
                    rp, pp, ip, np_ = rb, pb, ib, db
                else:
                    rc, pc, ic, ac = rb, pb, ib, db
                    rp, pp, ip, np_ = ra, pa, ia, da
                if abs(float(ac @ np_)) <= sin_orth:
                    oc = np.asarray(pc["origin"], dtype=np.float64)
                    op = np.asarray(pp["origin"], dtype=np.float64)
                    Rc = float(pc["radius"])
                    cc = centroids[ic]
                    oc_mid = oc + float((cc - oc) @ ac) * ac
                    sdist = float((oc_mid - op) @ np_)
                    expected = -Rc if bool(pc["outward"]) else Rc
                    gap = abs(sdist - expected)
                    if gap <= cfg.tangency_dist_tol_mm:
                        add_rel(
                            "TANGENT_CYLINDER_PLANE",
                            ic,
                            ip,
                            gap,
                            {"expected_sign": -1.0 if bool(pc["outward"]) else 1.0},
                        )

            if (ra.kind == "sphere" and rb.kind == "plane") or (
                rb.kind == "sphere" and ra.kind == "plane"
            ):
                if ra.kind == "sphere":
                    rs, ps, is_ = ra, pa, ia
                    rp, pp, ip, np_ = rb, pb, ib, db
                else:
                    rs, ps, is_ = rb, pb, ib
                    rp, pp, ip, np_ = ra, pa, ia, da
                cs = np.asarray(ps["center"], dtype=np.float64)
                op = np.asarray(pp["origin"], dtype=np.float64)
                Rs = float(ps["radius"])
                sdist = float((cs - op) @ np_)
                expected = -Rs if bool(ps["outward"]) else Rs
                gap = abs(sdist - expected)
                if gap <= cfg.tangency_dist_tol_mm:
                    add_rel(
                        "TANGENT_SPHERE_PLANE",
                        is_,
                        ip,
                        gap,
                        {"expected_sign": -1.0 if bool(ps["outward"]) else 1.0},
                    )

            if (ra.kind == "cone" and rb.kind == "plane") or (
                rb.kind == "cone" and ra.kind == "plane"
            ):
                if ra.kind == "cone":
                    rk, pk, ik, ak = ra, pa, ia, da
                    rp, pp, ip, np_ = rb, pb, ib, db
                else:
                    rk, pk, ik, ak = rb, pb, ib, db
                    rp, pp, ip, np_ = ra, pa, ia, da
                apex = np.asarray(pk["apex"], dtype=np.float64)
                op = np.asarray(pp["origin"], dtype=np.float64)
                alpha = float(pk["half_angle"])
                s_out = 1.0 if bool(pk["outward"]) else -1.0
                expected_dot = -s_out * math.sin(alpha)
                dot_err = abs(float(ak @ np_) - expected_dot)
                apex_dist = abs(float((apex - op) @ np_))
                if dot_err <= sin_orth and apex_dist <= cfg.tangency_dist_tol_mm:
                    add_rel("TANGENT_CONE_PLANE", ik, ip, max(apex_dist, dot_err), {"s_out": s_out})

            if (ra.kind == "torus" and rb.kind == "cylinder") or (
                rb.kind == "torus" and ra.kind == "cylinder"
            ):
                if ra.kind == "torus":
                    rt, pt, it, at = ra, pa, ia, da
                    rc, pc, ic, ac = rb, pb, ib, db
                else:
                    rt, pt, it, at = rb, pb, ib, db
                    rc, pc, ic, ac = ra, pa, ia, da
                cos_tor_tang = math.cos(math.radians(max(cfg.angle_tol_deg, 4.0)))
                dot_tc = abs(float(at @ ac))
                if dot_tc >= cos_tor_tang:
                    s_ax = 1.0 if float(at @ ac) >= 0.0 else -1.0
                    ct = np.asarray(pt["center"], dtype=np.float64)
                    oc = np.asarray(pc["origin"], dtype=np.float64)
                    seam_vs = sorted({v for ch in adj.vertex_chains for v in ch})
                    c_seam = seg.vertices[seam_vs].mean(axis=0) if seam_vs else centroids[it]
                    ax_dist = _axis_line_dist_at(ct, at, oc, ac, c_seam)
                    lat_lim = max(cfg.coaxial_dist_tol_mm, 0.25)
                    rad_lim = max(cfg.tangency_dist_tol_mm, 0.08)
                    if ax_dist <= lat_lim:
                        Rm = float(pt["major_radius"])
                        rm = float(pt["minor_radius"])
                        Rc = float(pc["radius"])
                        for sgn in (1.0, -1.0):
                            gap = abs((Rm + sgn * rm) - Rc)
                            if gap <= rad_lim:
                                add_rel(
                                    "TANGENT_TORUS_CYLINDER",
                                    it,
                                    ic,
                                    max(ax_dist, gap),
                                    {"rad_sign": sgn, "axis_sign": s_ax},
                                )
                                break
                elif dot_tc <= sin_orth:
                    # Pipe-elbow / swept-fillet tangency: cylinder axis orthogonal to torus axis,
                    # in torus mid-plane, tangent to spine circle of radius Rm, with Rc == rm!
                    ct = np.asarray(pt["center"], dtype=np.float64)
                    oc = np.asarray(pc["origin"], dtype=np.float64)
                    Rm = float(pt["major_radius"])
                    rm = float(pt["minor_radius"])
                    Rc = float(pc["radius"])
                    d_oc = oc - ct
                    p_foot = d_oc - float(d_oc @ ac) * ac
                    plane_off = abs(float(p_foot @ at))
                    spine_gap = abs(float(np.linalg.norm(p_foot)) - Rm)
                    rad_gap = abs(Rc - rm)
                    elbow_err = max(plane_off, spine_gap, rad_gap)
                    if elbow_err <= cfg.tangency_dist_tol_mm:
                        add_rel("TANGENT_TORUS_CYLINDER_ELBOW", it, ic, elbow_err)

            if (ra.kind == "torus" and rb.kind == "cone") or (
                rb.kind == "torus" and ra.kind == "cone"
            ):
                if ra.kind == "torus":
                    rt, pt, it, at = ra, pa, ia, da
                    rk, pk, ik, ak = rb, pb, ib, db
                else:
                    rt, pt, it, at = rb, pb, ib, db
                    rk, pk, ik, ak = ra, pa, ia, da
                cos_tor_tang = math.cos(math.radians(max(cfg.angle_tol_deg, 4.0)))
                if abs(float(at @ ak)) >= cos_tor_tang:
                    s_ax = 1.0 if float(at @ ak) >= 0.0 else -1.0
                    ct = np.asarray(pt["center"], dtype=np.float64)
                    apex = np.asarray(pk["apex"], dtype=np.float64)
                    alpha = float(pk["half_angle"])
                    seam_vs = sorted({v for ch in adj.vertex_chains for v in ch})
                    c_seam = seg.vertices[seam_vs].mean(axis=0) if seam_vs else centroids[it]
                    ax_dist = _axis_line_dist_at(ct, at, apex, ak, c_seam)
                    if ax_dist <= max(cfg.coaxial_dist_tol_mm, 0.25):
                        Rm = float(pt["major_radius"])
                        rm = float(pt["minor_radius"])
                        z_t = float((ct - apex) @ ak)
                        d_cone = Rm * math.cos(alpha) - z_t * math.sin(alpha)
                        for sgn in (1.0, -1.0):
                            gap = abs(d_cone - sgn * rm)
                            if gap <= max(cfg.tangency_dist_tol_mm, 0.08):
                                add_rel(
                                    "TANGENT_TORUS_CONE",
                                    it,
                                    ik,
                                    max(ax_dist, gap),
                                    {"rad_sign": sgn, "axis_sign": s_ax},
                                )
                                break

            if (ra.kind == "torus" and rb.kind == "sphere") or (
                rb.kind == "torus" and ra.kind == "sphere"
            ):
                if ra.kind == "torus":
                    rt, pt, it, at = ra, pa, ia, da
                    rs, ps, is_ = rb, pb, ib
                else:
                    rt, pt, it, at = rb, pb, ib, db
                    rs, ps, is_ = ra, pa, ia
                ct = np.asarray(pt["center"], dtype=np.float64)
                cs = np.asarray(ps["center"], dtype=np.float64)
                d_ts = cs - ct
                zs = float(d_ts @ at)
                perp_ts = float(np.linalg.norm(d_ts - zs * at))
                if perp_ts <= max(cfg.coaxial_dist_tol_mm, 0.15):
                    Rm = float(pt["major_radius"])
                    rm = float(pt["minor_radius"])
                    Rs = float(ps["radius"])
                    D_ts = math.hypot(Rm, zs)
                    for sgn in (1.0, -1.0):
                        gap = abs(D_ts - (Rs + sgn * rm))
                        if gap <= max(cfg.tangency_dist_tol_mm, 0.06):
                            add_rel(
                                "TANGENT_TORUS_SPHERE",
                                it,
                                is_,
                                max(perp_ts, gap),
                                {"rad_sign": sgn},
                            )
                            break

            if (ra.kind == "torus" and rb.kind == "plane") or (
                rb.kind == "torus" and ra.kind == "plane"
            ):
                if ra.kind == "torus":
                    rt, pt, it, at = ra, pa, ia, da
                    rp, pp, ip, np_ = rb, pb, ib, db
                else:
                    rt, pt, it, at = rb, pb, ib, db
                    rp, pp, ip, np_ = ra, pa, ia, da
                if abs(float(at @ np_)) >= cos_par:
                    s_ax = 1.0 if float(at @ np_) >= 0.0 else -1.0
                    ct = np.asarray(pt["center"], dtype=np.float64)
                    op = np.asarray(pp["origin"], dtype=np.float64)
                    rm = float(pt["minor_radius"])
                    sdist = float((ct - op) @ np_)
                    expected = -rm if bool(pt["outward"]) else rm
                    gap = abs(sdist - expected)
                    if gap <= cfg.tangency_dist_tol_mm:
                        add_rel(
                            "TANGENT_TORUS_PLANE",
                            it,
                            ip,
                            gap,
                            {"expected_sign": -1.0 if bool(pt["outward"]) else 1.0, "axis_sign": s_ax},
                        )

        # 11. EQUAL_RADIUS (same-kind cylinder or sphere)
        if cfg.enable_equal_radius and ra.kind == rb.kind and ra.kind in ("cylinder", "sphere"):
            r1, r2 = _get_radius(ra.kind, pa), _get_radius(rb.kind, pb)
            assert r1 is not None and r2 is not None
            lim = min(cfg.radius_abs_tol_mm, max(0.012, cfg.radius_rel_tol * min(r1, r2)))
            diff = abs(r1 - r2)
            if diff <= lim:
                add_rel("EQUAL_RADIUS", ia, ib, diff)

    return rels


def _diameter_bounded_clusters(
    items: list[int],
    pairs: list[tuple[int, int, float]],
    pair_ok,
) -> list[list[int]]:
    """Agglomerative diameter-bounded clustering so transitive chaining cannot drift."""
    clusters: dict[int, list[int]] = {i: [i] for i in items}
    owner: dict[int, int] = {i: i for i in items}
    for i, j, _ in sorted(pairs, key=lambda x: x[2]):
        ci, cj = owner[i], owner[j]
        if ci == cj:
            continue
        mi, mj = clusters[ci], clusters[cj]
        if all(pair_ok(a, b) for a in mi for b in mj):
            if len(mi) < len(mj):
                ci, cj = cj, ci
                mi, mj = mj, mi
            mi.extend(mj)
            for x in mj:
                owner[x] = ci
            del clusters[cj]
    return [sorted(c) for c in clusters.values() if len(c) > 1]


def _filter_conflicts(
    seg: SegmentationResult,
    params_by_rid: dict[int, dict[str, Any]],
    centroids: dict[int, np.ndarray],
    rels: list[GeometricRelation],
    cfg: RegularizerConfig,
) -> tuple[list[GeometricRelation], list[str]]:
    """Filter conflicting or transitively drifting candidate relations."""
    dropped: list[str] = []
    analytic_ids = [r.region_id for r in seg.regions if r.kind in ANALYTIC_KINDS]
    dirs = {
        r.region_id: _get_direction(r.kind, params_by_rid[r.region_id])
        for r in seg.regions
        if r.kind in DIRECTED_KINDS
    }

    # 1. Diameter-bounded PARALLEL clusters (tight 1.25x angle_tol diameter to prevent chained drift!)
    par_rels = [r for r in rels if r.rel_type == "PARALLEL"]
    cos_diam = math.cos(math.radians(min(5.0, 1.25 * cfg.angle_tol_deg)))

    def par_ok(a: int, b: int) -> bool:
        return abs(float(dirs[a] @ dirs[b])) >= cos_diam

    par_clusters = _diameter_bounded_clusters(
        list(dirs.keys()),
        [(r.regions[0], r.regions[1], r.initial_error) for r in par_rels],
        par_ok,
    )
    par_group: dict[int, int] = {i: i for i in dirs}
    kept_par_edges: set[tuple[int, int]] = set()
    for cl in par_clusters:
        root = cl[0]
        for member in cl:
            par_group[member] = root
        for member in cl[1:]:
            kept_par_edges.add((min(root, member), max(root, member)))

    # 2. Check ORTHOGONAL constraints at cluster level for consistency
    # Collect unique cluster pairs
    orth_rels = [r for r in rels if r.rel_type == "ORTHOGONAL"]
    cluster_orth: dict[tuple[int, int], GeometricRelation] = {}
    for r in sorted(orth_rels, key=lambda x: x.initial_error):
        ga, gb = par_group[r.regions[0]], par_group[r.regions[1]]
        if ga == gb:
            dropped.append(f"conflict_orth_same_par_cluster({r.regions})")
            continue
        key = (min(ga, gb), max(ga, gb))
        if key not in cluster_orth:
            cluster_orth[key] = r

    # Verify orientation graph consistency via tiny orientation solve (3D max 3 mutually orth)
    # Build adjacency of cluster_orth and greedily accept pairs that keep solve error < 1e-4
    accepted_orth_keys: list[tuple[int, int]] = []
    if cluster_orth:
        # Compute area-weighted initial cluster directions
        area_map = {r.region_id: max(1e-3, r.area_mm2) for r in seg.regions}
        groups = sorted(set(par_group.values()))
        g_members: dict[int, list[int]] = {g: [] for g in groups}
        for rid, g in par_group.items():
            g_members[g].append(rid)
        g_dir0: dict[int, np.ndarray] = {}
        for g, mems in g_members.items():
            ref = dirs[mems[0]]
            acc = np.zeros(3, dtype=np.float64)
            for m in mems:
                s = 1.0 if float(dirs[m] @ ref) >= 0.0 else -1.0
                acc += area_map[m] * s * dirs[m]
            g_dir0[g] = unit_vec(acc)

        def test_orth_set(pairs_g: list[tuple[int, int]], new_key: tuple[int, int]) -> bool:
            # Restrict to ONLY the connected component of pairs_g containing new_key!
            adj_o: dict[int, list[int]] = {}
            for pa, pb in pairs_g:
                adj_o.setdefault(pa, []).append(pb)
                adj_o.setdefault(pb, []).append(pa)
            comp_nodes: set[int] = {new_key[0], new_key[1]}
            stk = [new_key[0], new_key[1]]
            while stk:
                u_o = stk.pop()
                for w_o in adj_o.get(u_o, ()):
                    if w_o not in comp_nodes:
                        comp_nodes.add(w_o)
                        stk.append(w_o)
            if len(comp_nodes) > 12:
                return False
            sub_pairs = [p for p in pairs_g if p[0] in comp_nodes and p[1] in comp_nodes]
            active_g = sorted(comp_nodes)
            g_idx = {g: k for k, g in enumerate(active_g)}
            bases = [ortho_basis(g_dir0[g]) for g in active_g]
            d0s = [g_dir0[g] for g in active_g]

            def res_fn(x: np.ndarray) -> np.ndarray:
                cur = []
                for k, d0 in enumerate(d0s):
                    ex, ey = bases[k]
                    v = d0 + x[2 * k] * ex + x[2 * k + 1] * ey
                    cur.append(v / np.linalg.norm(v))
                out = [1e-2 * x]
                o_res = [100.0 * float(cur[g_idx[a]] @ cur[g_idx[b]]) for a, b in sub_pairs]
                out.append(np.asarray(o_res, dtype=np.float64))
                return np.concatenate(out)

            sol = least_squares(res_fn, np.zeros(2 * len(active_g)), method="lm", max_nfev=60)
            # Check exact orthogonality & drift <= 1.8 * angle_tol_deg
            cur = []
            max_drift = 0.0
            for k, d0 in enumerate(d0s):
                ex, ey = bases[k]
                v = d0 + sol.x[2 * k] * ex + sol.x[2 * k + 1] * ey
                v /= np.linalg.norm(v)
                cur.append(v)
                drift = math.degrees(math.acos(min(1.0, abs(float(v @ d0)))))
                max_drift = max(max_drift, drift)
            max_dot = max(abs(float(cur[g_idx[a]] @ cur[g_idx[b]])) for a, b in sub_pairs)
            return max_dot < 1e-4 and max_drift <= 1.8 * cfg.angle_tol_deg

        # Sort cluster orthogonal pairs by initial angular error
        for key, rel in sorted(cluster_orth.items(), key=lambda kv: kv[1].initial_error):
            trial = accepted_orth_keys + [key]
            if test_orth_set(trial, key):
                accepted_orth_keys.append(key)
            else:
                dropped.append(f"conflict_orth_graph({rel.regions})")

    # 3. Diameter-bounded COPLANAR, COAXIAL, CONCENTRIC, EQUAL_RADIUS clusters -> spanning trees
    def tree_edges_from_clusters(
        rtype: str, ok_fn, items: list[int]
    ) -> set[tuple[int, int]]:
        item_set = set(items)
        sub = [
            r
            for r in rels
            if r.rel_type == rtype and r.regions[0] in item_set and r.regions[1] in item_set
        ]
        if not sub:
            return set()
        cls = _diameter_bounded_clusters(
            items,
            [(r.regions[0], r.regions[1], r.initial_error) for r in sub],
            ok_fn,
        )
        edges: set[tuple[int, int]] = set()
        for cl in cls:
            root = cl[0]
            for m in cl[1:]:
                edges.add((min(root, m), max(root, m)))
        return edges

    planes = [r.region_id for r in seg.regions if r.kind == "plane"]
    copl_edges = tree_edges_from_clusters(
        "COPLANAR",
        lambda a, b: (
            par_group[a] == par_group[b]
            and float(dirs[a] @ dirs[b]) > 0.0
            and max(
                abs(float((centroids[b] - _get_origin("plane", params_by_rid[a])) @ dirs[a])),
                abs(float((centroids[a] - _get_origin("plane", params_by_rid[b])) @ dirs[b])),
            )
            <= 2.0 * cfg.coplanar_dist_tol_mm
        ),
        planes,
    )

    axials = [r.region_id for r in seg.regions if r.kind in AXIAL_KINDS]
    coax_edges = tree_edges_from_clusters(
        "COAXIAL",
        lambda a, b: (
            par_group[a] == par_group[b]
            and max(
                _axis_line_dist_at(
                    _get_origin(seg.regions[a].kind, params_by_rid[a]),
                    dirs[a],
                    _get_origin(seg.regions[b].kind, params_by_rid[b]),
                    dirs[b],
                    centroids[a],
                ),
                _axis_line_dist_at(
                    _get_origin(seg.regions[a].kind, params_by_rid[a]),
                    dirs[a],
                    _get_origin(seg.regions[b].kind, params_by_rid[b]),
                    dirs[b],
                    centroids[b],
                ),
            )
            <= 2.0 * cfg.coaxial_dist_tol_mm
        ),
        axials,
    )

    spheres = [r.region_id for r in seg.regions if r.kind == "sphere"]
    conc_edges = tree_edges_from_clusters(
        "CONCENTRIC",
        lambda a, b: float(
            np.linalg.norm(_get_origin("sphere", params_by_rid[a]) - _get_origin("sphere", params_by_rid[b]))
        )
        <= 2.0 * cfg.coaxial_dist_tol_mm,
        spheres,
    )

    eq_rad_edges: set[tuple[int, int]] = set()
    for kind in ("cylinder", "sphere"):
        kids = [r.region_id for r in seg.regions if r.kind == kind]
        eq_rad_edges |= tree_edges_from_clusters(
            "EQUAL_RADIUS",
            lambda a, b: abs(
                float(params_by_rid[a]["radius"]) - float(params_by_rid[b]["radius"])
            )
            <= 2.0 * cfg.radius_abs_tol_mm,
            kids,
        )

    # Assemble clean minimal spanning-tree + direct relation list
    filtered: list[GeometricRelation] = []
    next_id = 0

    def emit(rtype: str, a: int, b: int, err: float, meta: dict[str, Any] | None = None) -> None:
        nonlocal next_id
        filtered.append(
            GeometricRelation(next_id, rtype, (a, b), RELATION_PRIORITY[rtype], err, meta or {})
        )
        next_id += 1

    # Emit spanning-tree PARALLEL edges
    for a, b in sorted(kept_par_edges):
        dot = float(np.clip(dirs[a] @ dirs[b], -1.0, 1.0))
        emit(
            "PARALLEL",
            a,
            b,
            math.degrees(math.acos(min(1.0, abs(dot)))),
            {"sign": 1.0 if dot >= 0.0 else -1.0},
        )

    # Emit accepted ORTHOGONAL cluster-rep edges
    for ga, gb in accepted_orth_keys:
        rel = cluster_orth[(ga, gb)]
        emit("ORTHOGONAL", ga, gb, rel.initial_error)

    # Emit COPLANAR, COAXIAL, CONCENTRIC, EQUAL_RADIUS spanning trees
    for a, b in sorted(copl_edges):
        emit("COPLANAR", a, b, 0.0)
    for a, b in sorted(coax_edges):
        s = 1.0 if float(dirs[a] @ dirs[b]) >= 0.0 else -1.0
        emit("COAXIAL", a, b, 0.0, {"sign": s})
    for a, b in sorted(conc_edges):
        emit("CONCENTRIC", a, b, 0.0)
    for a, b in sorted(eq_rad_edges):
        emit("EQUAL_RADIUS", a, b, 0.0)

    # Emit SPHERE_ON_AXIS & all TANGENCY relations directly (avoiding duplicate sphere-on-axis if tangent covers it)
    tang_pairs: set[tuple[int, int]] = set()
    for r in rels:
        if r.rel_type.startswith("TANGENT_"):
            emit(r.rel_type, r.regions[0], r.regions[1], r.initial_error, dict(r.meta))
            tang_pairs.add((min(r.regions), max(r.regions)))
    for r in rels:
        if r.rel_type == "SPHERE_ON_AXIS":
            key = (min(r.regions), max(r.regions))
            if key not in tang_pairs:
                emit(r.rel_type, r.regions[0], r.regions[1], r.initial_error, dict(r.meta))

    return filtered, dropped


def _sample_region_points(
    seg: SegmentationResult, cfg: RegularizerConfig
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Collect weighted representative points (seam vertices + interior samples) per analytic region."""
    # Identify all vertices lying on analytic-analytic shared seams
    seam_verts: dict[int, set[int]] = {r.region_id: set() for r in seg.regions}
    for adj in seg.adjacencies:
        ra, rb = seg.regions[adj.region_a], seg.regions[adj.region_b]
        if ra.kind != "retained_facet" and rb.kind != "retained_facet":
            for ch in adj.vertex_chains:
                seam_verts[ra.region_id].update(ch)
                seam_verts[rb.region_id].update(ch)

    samples: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    verts = seg.vertices
    faces = seg.faces

    for r in seg.regions:
        if r.kind == "retained_facet" or r.face_indices is None or len(r.face_indices) == 0:
            continue
        rid = r.region_id
        tris = faces[r.face_indices]
        all_v = np.unique(tris)
        s_v = np.array(sorted(seam_verts[rid]), dtype=np.int32)
        half = max(20, cfg.max_samples_per_region // 2)
        if len(s_v) > half:
            idx = np.linspace(0, len(s_v) - 1, half, dtype=np.int32)
            s_v = s_v[idx]

        # Interior vertices + triangle centroids
        v_pts = verts[all_v]
        centroids = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
        pool = np.vstack((v_pts, centroids))
        rem = max(20, cfg.max_samples_per_region - len(s_v))
        if len(pool) > rem:
            idx = np.linspace(0, len(pool) - 1, rem, dtype=np.int32)
            pool = pool[idx]

        area_scale = math.sqrt(max(0.25, float(r.area_mm2)))
        if len(s_v) > 0:
            pts = np.vstack((verts[s_v], pool))
            w_seam = np.full(len(s_v), cfg.boundary_weight, dtype=np.float64)
            w_int = np.ones(len(pool), dtype=np.float64)
            w = np.concatenate((w_seam, w_int))
        else:
            pts = pool
            w = np.ones(len(pool), dtype=np.float64)
        w = w * (area_scale / math.sqrt(float(len(pts))))
        samples[rid] = (pts, w)

    return samples


class _ParamPacker:
    """Minimal tangent-space parameterization of active analytic regions for sparse NLLS."""

    def __init__(self, regions: list[RegionSpec], base_params: dict[int, dict[str, Any]]):
        self.active_rids: list[int] = [r.region_id for r in regions if r.kind in ANALYTIC_KINDS]
        self.kinds: dict[int, str] = {r.region_id: r.kind for r in regions}
        self.base: dict[int, dict[str, Any]] = {
            rid: normalize_params(self.kinds[rid], base_params[rid]) for rid in self.active_rids
        }
        self.frames: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.slices: dict[int, slice] = {}
        offset = 0
        for rid in self.active_rids:
            k = self.kinds[rid]
            if k in DIRECTED_KINDS:
                d = _get_direction(k, self.base[rid])
                assert d is not None
                self.frames[rid] = ortho_basis(d)
            nvar = {
                "plane": 3,
                "cylinder": 5,
                "cone": 6,
                "sphere": 4,
                "torus": 7,
                "elliptic_extrusion": 7,
            }[k]
            self.slices[rid] = slice(offset, offset + nvar)
            offset += nvar
        self.total_vars = offset

    def unpack_one(self, rid: int, x: np.ndarray) -> dict[str, Any]:
        k = self.kinds[rid]
        p0 = self.base[rid]
        v = x[self.slices[rid]]
        if k == "plane":
            n0 = np.asarray(p0["normal"], dtype=np.float64)
            o0 = np.asarray(p0["origin"], dtype=np.float64)
            ex, ey = self.frames[rid]
            n = n0 + v[0] * ex + v[1] * ey
            n /= np.linalg.norm(n)
            o = o0 + v[2] * n0
            return {"origin": o, "normal": n}
        if k == "cylinder":
            a0 = np.asarray(p0["axis"], dtype=np.float64)
            o0 = np.asarray(p0["origin"], dtype=np.float64)
            ex, ey = self.frames[rid]
            a = a0 + v[0] * ex + v[1] * ey
            a /= np.linalg.norm(a)
            o = o0 + v[2] * ex + v[3] * ey
            R = max(1e-4, float(p0["radius"]) + float(v[4]))
            return {"origin": o, "axis": a, "radius": R, "outward": bool(p0["outward"])}
        if k == "cone":
            a0 = np.asarray(p0["axis"], dtype=np.float64)
            apex0 = np.asarray(p0["apex"], dtype=np.float64)
            ex, ey = self.frames[rid]
            a = a0 + v[0] * ex + v[1] * ey
            a /= np.linalg.norm(a)
            apex = apex0 + v[2:5]
            alpha = float(np.clip(float(p0["half_angle"]) + float(v[5]), 1e-4, 0.5 * math.pi - 1e-4))
            return {"apex": apex, "axis": a, "half_angle": alpha, "outward": bool(p0["outward"])}
        if k == "sphere":
            c = np.asarray(p0["center"], dtype=np.float64) + v[0:3]
            R = max(1e-4, float(p0["radius"]) + float(v[3]))
            return {"center": c, "radius": R, "outward": bool(p0["outward"])}
        if k == "torus":
            a0 = np.asarray(p0["axis"], dtype=np.float64)
            c0 = np.asarray(p0["center"], dtype=np.float64)
            ex, ey = self.frames[rid]
            a = a0 + v[0] * ex + v[1] * ey
            a /= np.linalg.norm(a)
            c = c0 + v[2:5]
            Rm = max(1e-4, float(p0["major_radius"]) + float(v[5]))
            rm = max(1e-4, float(p0["minor_radius"]) + float(v[6]))
            if float(p0["major_radius"]) > float(p0["minor_radius"]) + 0.01:
                Rm = max(Rm, rm + 0.01, rm * 1.001)
            elif float(p0["major_radius"]) > float(p0["minor_radius"]) * 1.001:
                Rm = max(Rm, rm * 1.001)
            return {
                "center": c,
                "axis": a,
                "major_radius": Rm,
                "minor_radius": rm,
                "outward": bool(p0["outward"]),
            }
        if k == "elliptic_extrusion":
            a0 = np.asarray(p0["axis"], dtype=np.float64)
            o0 = np.asarray(p0["origin"], dtype=np.float64)
            m0 = np.asarray(p0["major_dir"], dtype=np.float64)
            ex, ey = self.frames[rid]
            a = a0 + v[0] * ex + v[1] * ey
            a /= np.linalg.norm(a)
            # Project m0 orthogonal to a and roll by v[2]
            m = m0 - float(m0 @ a) * a
            m /= np.linalg.norm(m)
            m_perp = np.cross(a, m)
            phi = float(v[2])
            m = math.cos(phi) * m + math.sin(phi) * m_perp
            m /= np.linalg.norm(m)
            o = o0 + v[3] * ex + v[4] * ey
            ra = max(1e-4, float(p0["major_radius"]) + float(v[5]))
            rb = max(1e-4, float(p0["minor_radius"]) + float(v[6]))
            return {
                "origin": o,
                "axis": a,
                "major_dir": m,
                "major_radius": ra,
                "minor_radius": rb,
                "outward": bool(p0["outward"]),
            }
        raise ValueError(k)

    def unpack_all(self, x: np.ndarray) -> dict[int, dict[str, Any]]:
        return {
            rid: normalize_params(self.kinds[rid], self.unpack_one(rid, x))
            for rid in self.active_rids
        }


def _constraint_residual_dim(rel: GeometricRelation) -> int:
    t = rel.rel_type
    if t in ("PARALLEL", "SPHERE_ON_AXIS", "TANGENT_CYLINDER_PLANE", "TANGENT_CONE_PLANE"):
        return 2
    if t in ("ORTHOGONAL", "EQUAL_RADIUS", "TANGENT_SPHERE_PLANE"):
        return 1
    if t in (
        "COPLANAR",
        "CONCENTRIC",
        "TANGENT_SPHERE_CYLINDER",
        "TANGENT_SPHERE_CONE",
        "TANGENT_TORUS_PLANE",
        "TANGENT_TORUS_SPHERE",
    ):
        return 3
    if t in ("COAXIAL", "TANGENT_TORUS_CYLINDER_ELBOW"):
        return 4
    if t in ("TANGENT_TORUS_CYLINDER", "TANGENT_TORUS_CONE"):
        return 5
    raise ValueError(t)


def _eval_constraint_residual(
    rel: GeometricRelation,
    kinds: dict[int, str],
    params: dict[int, dict[str, Any]],
    frames: dict[int, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Evaluate exact algebraic residual vector (zero iff relation holds exactly)."""
    ia, ib = rel.regions
    ka, kb = kinds[ia], kinds[ib]
    pa, pb = params[ia], params[ib]
    t = rel.rel_type

    if t == "PARALLEL":
        da = _get_direction(ka, pa)
        db = _get_direction(kb, pb)
        assert da is not None and db is not None
        s = float(rel.meta.get("sign", 1.0))
        diff = da - s * db
        ex, ey = frames[ia]
        return np.array([float(diff @ ex), float(diff @ ey)], dtype=np.float64)

    if t == "ORTHOGONAL":
        da = _get_direction(ka, pa)
        db = _get_direction(kb, pb)
        assert da is not None and db is not None
        return np.array([float(da @ db)], dtype=np.float64)

    if t == "COPLANAR":
        na = _get_direction("plane", pa)
        nb = _get_direction("plane", pb)
        oa = np.asarray(pa["origin"], dtype=np.float64)
        ob = np.asarray(pb["origin"], dtype=np.float64)
        assert na is not None and nb is not None
        ex, ey = frames[ia]
        ddir = na - nb
        return np.array(
            [float(ddir @ ex), float(ddir @ ey), float((ob - oa) @ na)],
            dtype=np.float64,
        )

    if t == "COAXIAL":
        da = _get_direction(ka, pa)
        db = _get_direction(kb, pb)
        oa = _get_origin(ka, pa)
        ob = _get_origin(kb, pb)
        assert da is not None and db is not None
        ex, ey = frames[ia]
        s = float(rel.meta.get("sign", 1.0))
        ddir = da - s * db
        dv = ob - oa
        # Perpendicular components relative to axis a
        perp = dv - float(dv @ da) * da
        return np.array(
            [float(ddir @ ex), float(ddir @ ey), float(perp @ ex), float(perp @ ey)],
            dtype=np.float64,
        )

    if t == "CONCENTRIC":
        return np.asarray(pb["center"], dtype=np.float64) - np.asarray(pa["center"], dtype=np.float64)

    if t == "SPHERE_ON_AXIS":
        # regions = (sphere_id, axial_id)
        cs = np.asarray(pa["center"], dtype=np.float64)
        ox = _get_origin(kb, pb)
        ax = _get_direction(kb, pb)
        assert ax is not None
        ex, ey = frames[ib]
        dv = cs - ox
        perp = dv - float(dv @ ax) * ax
        return np.array([float(perp @ ex), float(perp @ ey)], dtype=np.float64)

    if t == "TANGENT_SPHERE_CYLINDER":
        # regions = (sphere_id, cyl_id)
        cs = np.asarray(pa["center"], dtype=np.float64)
        Rs = float(pa["radius"])
        oc = np.asarray(pb["origin"], dtype=np.float64)
        ac = _get_direction("cylinder", pb)
        Rc = float(pb["radius"])
        assert ac is not None
        ex, ey = frames[ib]
        dv = cs - oc
        perp = dv - float(dv @ ac) * ac
        return np.array([float(perp @ ex), float(perp @ ey), Rs - Rc], dtype=np.float64)

    if t == "TANGENT_SPHERE_CONE":
        # regions = (sphere_id, cone_id)
        cs = np.asarray(pa["center"], dtype=np.float64)
        Rs = float(pa["radius"])
        apex = np.asarray(pb["apex"], dtype=np.float64)
        ak = _get_direction("cone", pb)
        alpha = float(pb["half_angle"])
        assert ak is not None
        ex, ey = frames[ib]
        dv = cs - apex
        z_c = float(dv @ ak)
        perp = dv - z_c * ak
        return np.array(
            [float(perp @ ex), float(perp @ ey), z_c * math.sin(alpha) - Rs],
            dtype=np.float64,
        )

    if t == "TANGENT_CYLINDER_PLANE":
        # regions = (cyl_id, plane_id)
        oc = np.asarray(pa["origin"], dtype=np.float64)
        ac = _get_direction("cylinder", pa)
        Rc = float(pa["radius"])
        op = np.asarray(pb["origin"], dtype=np.float64)
        np_ = _get_direction("plane", pb)
        assert ac is not None and np_ is not None
        sgn = float(rel.meta["expected_sign"])
        return np.array(
            [float(ac @ np_), float((oc - op) @ np_) - sgn * Rc],
            dtype=np.float64,
        )

    if t == "TANGENT_SPHERE_PLANE":
        # regions = (sphere_id, plane_id)
        cs = np.asarray(pa["center"], dtype=np.float64)
        Rs = float(pa["radius"])
        op = np.asarray(pb["origin"], dtype=np.float64)
        np_ = _get_direction("plane", pb)
        assert np_ is not None
        sgn = float(rel.meta["expected_sign"])
        return np.array([float((cs - op) @ np_) - sgn * Rs], dtype=np.float64)

    if t == "TANGENT_CONE_PLANE":
        # regions = (cone_id, plane_id)
        apex = np.asarray(pa["apex"], dtype=np.float64)
        ak = _get_direction("cone", pa)
        alpha = float(pa["half_angle"])
        op = np.asarray(pb["origin"], dtype=np.float64)
        np_ = _get_direction("plane", pb)
        assert ak is not None and np_ is not None
        s_out = float(rel.meta["s_out"])
        return np.array(
            [float(ak @ np_) - (-s_out * math.sin(alpha)), float((apex - op) @ np_)],
            dtype=np.float64,
        )

    if t == "TANGENT_TORUS_CYLINDER":
        # regions = (torus_id, cyl_id)
        ct = np.asarray(pa["center"], dtype=np.float64)
        at = _get_direction("torus", pa)
        Rm = float(pa["major_radius"])
        rm = float(pa["minor_radius"])
        oc = np.asarray(pb["origin"], dtype=np.float64)
        ac = _get_direction("cylinder", pb)
        Rc = float(pb["radius"])
        assert at is not None and ac is not None
        ex, ey = frames[ia]
        s_ax = float(rel.meta["axis_sign"])
        s_rad = float(rel.meta["rad_sign"])
        ddir = at - s_ax * ac
        dv = oc - ct
        perp = dv - float(dv @ at) * at
        return np.array(
            [
                float(ddir @ ex),
                float(ddir @ ey),
                float(perp @ ex),
                float(perp @ ey),
                (Rm + s_rad * rm) - Rc,
            ],
            dtype=np.float64,
        )

    if t == "TANGENT_TORUS_CYLINDER_ELBOW":
        # regions = (torus_id, cyl_id)
        ct = np.asarray(pa["center"], dtype=np.float64)
        at = _get_direction("torus", pa)
        Rm = float(pa["major_radius"])
        rm = float(pa["minor_radius"])
        oc = np.asarray(pb["origin"], dtype=np.float64)
        ac = _get_direction("cylinder", pb)
        Rc = float(pb["radius"])
        assert at is not None and ac is not None
        d_oc = oc - ct
        p_foot = d_oc - float(d_oc @ ac) * ac
        return np.array(
            [
                float(ac @ at),
                float(p_foot @ at),
                float(np.linalg.norm(p_foot)) - Rm,
                Rc - rm,
            ],
            dtype=np.float64,
        )

    if t == "TANGENT_TORUS_CONE":
        # regions = (torus_id, cone_id)
        ct = np.asarray(pa["center"], dtype=np.float64)
        at = _get_direction("torus", pa)
        Rm = float(pa["major_radius"])
        rm = float(pa["minor_radius"])
        apex = np.asarray(pb["apex"], dtype=np.float64)
        ak = _get_direction("cone", pb)
        alpha = float(pb["half_angle"])
        assert at is not None and ak is not None
        ex, ey = frames[ia]
        s_ax = float(rel.meta["axis_sign"])
        s_rad = float(rel.meta["rad_sign"])
        ddir = at - s_ax * ak
        dv = apex - ct
        perp = dv - float(dv @ at) * at
        z_t = float((ct - apex) @ ak)
        return np.array(
            [
                float(ddir @ ex),
                float(ddir @ ey),
                float(perp @ ex),
                float(perp @ ey),
                (Rm * math.cos(alpha) - z_t * math.sin(alpha)) - s_rad * rm,
            ],
            dtype=np.float64,
        )

    if t == "TANGENT_TORUS_SPHERE":
        # regions = (torus_id, sphere_id)
        ct = np.asarray(pa["center"], dtype=np.float64)
        at = _get_direction("torus", pa)
        Rm = float(pa["major_radius"])
        rm = float(pa["minor_radius"])
        cs = np.asarray(pb["center"], dtype=np.float64)
        Rs = float(pb["radius"])
        assert at is not None
        ex, ey = frames[ia]
        s_rad = float(rel.meta["rad_sign"])
        dv = cs - ct
        zs = float(dv @ at)
        perp = dv - zs * at
        return np.array(
            [
                float(perp @ ex),
                float(perp @ ey),
                math.hypot(Rm, zs) - (Rs + s_rad * rm),
            ],
            dtype=np.float64,
        )

    if t == "TANGENT_TORUS_PLANE":
        # regions = (torus_id, plane_id)
        ct = np.asarray(pa["center"], dtype=np.float64)
        at = _get_direction("torus", pa)
        rm = float(pa["minor_radius"])
        op = np.asarray(pb["origin"], dtype=np.float64)
        np_ = _get_direction("plane", pb)
        assert at is not None and np_ is not None
        ex, ey = frames[ia]
        s_ax = float(rel.meta["axis_sign"])
        s_exp = float(rel.meta["expected_sign"])
        ddir = at - s_ax * np_
        return np.array(
            [float(ddir @ ex), float(ddir @ ey), float((ct - op) @ np_) - s_exp * rm],
            dtype=np.float64,
        )

    if t == "EQUAL_RADIUS":
        return np.array([float(pa["radius"]) - float(pb["radius"])], dtype=np.float64)

    raise ValueError(t)


def _solve_coupled_nlls(
    seg: SegmentationResult,
    base_params: dict[int, dict[str, Any]],
    active_rels: list[GeometricRelation],
    samples: dict[int, tuple[np.ndarray, np.ndarray]],
    cfg: RegularizerConfig,
) -> tuple[dict[int, dict[str, Any]], float]:
    """Solve coupled sparse NLLS over all regions touched by ``active_rels``."""
    touched: set[int] = set()
    for rel in active_rels:
        touched.add(rel.regions[0])
        touched.add(rel.regions[1])
    if not touched:
        return deepcopy(base_params), 0.0

    # Restrict optimization to touched regions (untouched regions stay identical!)
    sub_regions = [seg.regions[rid] for rid in sorted(touched)]
    packer = _ParamPacker(sub_regions, base_params)

    # Precompute row offsets & sparse Jacobian pattern
    n_data = sum(len(samples[rid][0]) for rid in packer.active_rids if rid in samples)
    n_cons = sum(_constraint_residual_dim(r) for r in active_rels)
    n_rows = n_data + n_cons
    sparsity = lil_matrix((n_rows, packer.total_vars), dtype=int)

    row = 0
    data_order: list[int] = []
    for rid in packer.active_rids:
        if rid not in samples:
            continue
        m = len(samples[rid][0])
        sl = packer.slices[rid]
        sparsity[row : row + m, sl] = 1
        data_order.append(rid)
        row += m

    for rel in active_rels:
        dim = _constraint_residual_dim(rel)
        sl_a = packer.slices[rel.regions[0]]
        sl_b = packer.slices[rel.regions[1]]
        sparsity[row : row + dim, sl_a] = 1
        sparsity[row : row + dim, sl_b] = 1
        row += dim

    sparsity_csc = sparsity.tocsc()
    x_cur = np.zeros(packer.total_vars, dtype=np.float64)
    # Sparse finite differences perturb disjoint parameter blocks. Keep a
    # small per-solve cache of unperturbed sample residuals. The byte key
    # includes every variable of the support, with no numerical rounding.
    cache_data = os.getenv("WAVE6_TITAN_RETRY_V2", "1") == "1"
    blocks_by_rid = {rid: {} for rid in data_order} if cache_data else {}

    # Continuation schedule: fast 2-stage soft -> rock-hard exact constraint enforcement
    for weight in (4.0e2, 4.0e4):
        def fun(x: np.ndarray, w_hard: float = weight) -> np.ndarray:
            cur_params = {}
            blocks: list[np.ndarray] = []
            for rid in packer.active_rids:
                entries = blocks_by_rid.get(rid)
                if entries is not None:
                    key = x[packer.slices[rid]].tobytes()
                    if key in entries:
                        cur_params[rid], residual = entries[key]
                        blocks.append(residual)
                        continue
                cur_params[rid] = packer.unpack_one(rid, x)
                if rid not in samples:
                    continue
                pts, w = samples[rid]
                sd = signed_distance(packer.kinds[rid], cur_params[rid], pts)
                residual = w * sd
                blocks.append(residual)
                if entries is not None:
                    if len(entries) >= 16:
                        entries.clear()
                    entries[key] = cur_params[rid], residual
            for rel in active_rels:
                rvec = _eval_constraint_residual(rel, packer.kinds, cur_params, packer.frames)
                blocks.append(w_hard * rvec)
            return np.concatenate(blocks) if blocks else np.empty(0, dtype=np.float64)

        res = least_squares(
            fun,
            x_cur,
            method="trf",
            jac_sparsity=sparsity_csc,
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=cfg.max_nfev,
        )
        x_cur = res.x

    solved_sub = packer.unpack_all(x_cur)
    merged = deepcopy(base_params)
    merged.update(solved_sub)

    # Measure raw NLLS constraint residual before algebraic polish
    raw_cres = 0.0
    for rel in active_rels:
        rvec = _eval_constraint_residual(rel, packer.kinds, merged, packer.frames)
        raw_cres = max(raw_cres, float(np.max(np.abs(rvec))))

    # Exact algebraic polish on equivalence classes to achieve < 1e-13 precision
    polished = _exact_polish(seg, merged, active_rels)
    pol_cres = 0.0
    for rel in active_rels:
        rvec = _eval_constraint_residual(rel, packer.kinds, polished, packer.frames)
        pol_cres = max(pol_cres, float(np.max(np.abs(rvec))))

    if pol_cres <= max(raw_cres * 1.5, 1e-9):
        return polished, pol_cres
    return merged, raw_cres


def _align_cylinder_generators(
    seg: SegmentationResult,
    params: dict[int, dict[str, Any]],
    budgets: dict[int, float],
    relations: list[GeometricRelation],
) -> None:
    """Reconstruct a common generator for disjoint parallel fillet arcs.

    Keep radii and directions fixed. Only translate axes without a positional
    constraint, and skip chains where the implied contact is far from the rim.
    """
    locked = {i for rel in relations if rel.rel_type not in ("EQUAL_RADIUS", "PARALLEL", "ORTHOGONAL")
              for i in rel.regions}
    joins: dict[tuple[int, int], tuple[float, list[int]]] = {}
    limit = min(0.003, 0.3 * seg.fit_budget_mm)
    for adj in seg.adjacencies:
        i, j = adj.region_a, adj.region_b
        kinds = (seg.regions[i].kind, seg.regions[j].kind)
        if "torus" in kinds:
            locked.update((i, j))
        if adj.mean_dihedral_deg > 5.0 or kinds != ("cylinder", "cylinder"):
            continue
        a, b = params[i], params[j]
        axis = np.asarray(a["axis"])
        if np.linalg.norm(np.cross(axis, b["axis"])) > 1.0e-10:
            continue
        v = np.asarray(b["origin"]) - a["origin"]
        d = np.linalg.norm(v - (axis @ v) * axis)
        outer = a["outward"] != b["outward"]
        target = a["radius"] + b["radius"] if outer else abs(a["radius"] - b["radius"])
        gap = d - target if outer else target - d
        vids = [vid for chain in adj.vertex_chains for vid in chain]
        if len(vids) < 2 or not 1.0e-6 < gap <= 2 * limit or d < 0.01:
            locked.update((i, j))
            continue
        joins[i, j] = (target, vids)

    while joins:
        first = min(joins)
        group = set(first)
        edges = {}
        while True:
            subset = [pair for pair in joins if group.intersection(pair)]
            if not subset:
                break
            for pair in subset:
                edges[pair] = joins.pop(pair)
                group.update(pair)
        free = sorted(group - locked)
        if not free or len(group) > 24:
            continue
        cols = {r: 3 * k for k, r in enumerate(free)}
        centers = {r: np.array(params[r]["origin"], dtype=np.float64) for r in group}
        axis = np.asarray(params[first[0]]["axis"])
        # Linearize the axis-distance equations together, so a barrel
        # shared by two contacts receives only one transverse correction.
        for _ in range(5):
            jac = np.zeros((len(edges), 3 * len(free)))
            rhs = np.empty(len(edges))
            for row, ((i, j), (target, vids)) in enumerate(edges.items()):
                v = centers[j] - centers[i]
                v -= (v @ axis) * axis
                d = float(np.linalg.norm(v))
                rhs[row] = target - d
                for r, sign in ((i, -1), (j, 1)):
                    if r in cols:
                        k = cols[r]
                        jac[row, k:k + 3] = sign * v / max(d, 1.0e-12)
            if np.max(np.abs(rhs)) < 1.0e-11:
                break
            try:
                delta = np.linalg.lstsq(jac, rhs, rcond=1.0e-7)[0]
            except np.linalg.LinAlgError:
                break
            for r, shift in zip(free, delta.reshape(-1, 3)):
                centers[r] += shift
        if not np.max(np.abs(rhs)) < 1.0e-11:
            continue
        trial = {}
        for r in free:
            if np.linalg.norm(centers[r] - params[r]["origin"]) > limit:
                break
            cand = dict(params[r], origin=centers[r].tolist())
            fi = seg.regions[r].face_indices
            _, err, _, _ = evaluate_region_errors("cylinder", cand, seg.vertices, seg.faces, fi)
            if not err <= min(budgets[r], seg.fit_budget_mm):
                break
            trial[r] = cand
        if len(trial) != len(free):
            continue
        # A small radial error can hide a large slide along a shallow
        # intersection. Check the actual tangent line against the STL.
        for (i, j), (target, vids) in edges.items():
            a, b = params[i], params[j]
            flip = a["outward"] == b["outward"] and a["radius"] < b["radius"]
            c = centers[i] + (centers[j] - centers[i]) * ((-1 if flip else 1) * a["radius"] / target)
            u = seg.vertices[vids] - c
            if np.max(np.linalg.norm(u - (u @ axis)[:, None] * axis, axis=1)) > seg.tolerance_mm:
                break
        else:
            params.update(trial)


def _align_conical_rims(
    seg: SegmentationResult,
    params: dict[int, dict[str, Any]],
    budgets: dict[int, float],
    relations: list[GeometricRelation],
) -> None:
    """Make opposing coaxial chamfers share one circle on an axial end plane.

    A common axis alone does not imply a common trim. At a four-way
    junction the plane fixes the axial coordinate, so incompatible rim
    radii cannot be resolved by moving the vertex along either cone.
    """
    rims: dict[tuple[int, int], set[int]] = {}
    for adj in seg.adjacencies:
        c, p = adj.region_a, adj.region_b
        if seg.regions[c].kind == "plane":
            c, p = p, c
        if seg.regions[c].kind != "cone" or seg.regions[p].kind != "plane":
            continue
        if np.linalg.norm(np.cross(params[c]["axis"], params[p]["normal"])) > 1.0e-10:
            continue
        for chain in adj.vertex_chains:
            for v in chain:
                rims.setdefault((p, v), set()).add(c)

    # Axial translations preserve coaxiality and directions, but can
    # invalidate tangencies. Also freeze cones constrained at both ends.
    locked = {r for rel in relations if rel.rel_type not in ("COAXIAL", "ORTHOGONAL", "PARALLEL")
              for r in rel.regions}
    neighbours: dict[int, set[int]] = {}
    planes: dict[int, set[int]] = {}
    for (p, _), group in rims.items():
        if len(group) > 1:
            for c in group:
                neighbours.setdefault(c, set()).update(group)
                planes.setdefault(c, set()).add(p)

    cap = min(1.0e-4, 0.01 * seg.fit_budget_mm)
    while neighbours:
        pending = [min(neighbours)]
        group = set()
        while pending:
            c = pending.pop()
            if c not in group:
                group.add(c)
                pending.extend(neighbours.pop(c))
        caps = set.union(*(planes[c] for c in group))
        if len(caps) != 1 or not group.isdisjoint(locked):
            continue
        plane = params[next(iter(caps))]
        radii, centers, directions = {}, [], set()
        for c in sorted(group):
            cone = params[c]
            a = np.asarray(cone["axis"])
            z = float((np.asarray(plane["origin"]) - cone["apex"]) @ a)
            directions.add(float(a @ plane["normal"]) > 0.0)
            centers.append(cone["apex"] + z * a)
            radii[c] = z * math.tan(cone["half_angle"])
        if len(directions) != 2 or np.max(np.linalg.norm(np.array(centers) - centers[0], axis=1)) > 1.0e-9:
            continue
        lo, hi = min(radii.values()), max(radii.values())
        if lo <= cap or not 1.0e-8 < hi - lo <= cap:
            continue
        target = (lo + hi) * 0.5
        trial = {}
        for c, radius in radii.items():
            cone = params[c]
            dz = (radius - target) / math.tan(cone["half_angle"])
            axis = np.asarray(cone["axis"])
            apex = cone["apex"] + dz * axis
            fi = seg.regions[c].face_indices
            if abs(dz) > cap or np.min((seg.vertices[seg.faces[fi].ravel()] - apex) @ axis) <= cap:
                break
            candidate = dict(cone, apex=apex.tolist())
            _, err, _, _ = evaluate_region_errors("cone", candidate, seg.vertices, seg.faces, fi)
            if not err <= min(budgets[c], seg.fit_budget_mm):
                break
            trial[c] = candidate
        else:
            params.update(trial)


def _align_narrow_arc_coaxial_revolution_surfaces(
    seg: SegmentationResult,
    params: dict[int, dict[str, Any]],
    budgets: dict[int, float],
    relations: list[GeometricRelation],
) -> None:
    """Snap narrow-arc coaxial cylinders/cones whose centers drifted slightly off the host axis.

    On narrow azimuthal arcs (< 60 deg, e.g. 17 deg lug outer cylinders or 45 deg lug chamfers),
    unconstrained 5/6-DOF optimization trades radial center offset `(ox, oy)` against radius/apex,
    drifting the axis line by ~0.02..0.08 mm. That tiny off-axis drift breaks exact coaxial
    cylinder-cone `Geom_Circle` intersections and explodes 12 clean circles into 1,500+ micro-chords!

    This 100% SO(3)-invariant pass extracts dominant coaxial axis lines from well-supported
    revolution surfaces (`face_count >= 48`) and transactionally snaps parallel adjacent/coaxial
    narrow-arc cylinders & cones onto the exact consensus axis line whenever region error stays
    strictly within budget.
    """
    locked = {
        r
        for rel in relations
        if rel.rel_type not in ("COAXIAL", "ORTHOGONAL", "PARALLEL")
        for r in rel.regions
    }
    bbox_min = seg.vertices.min(axis=0)
    bbox_max = seg.vertices.max(axis=0)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
    if bbox_diag <= 1e-9:
        return
    c_mesh = 0.5 * (bbox_min + bbox_max)

    # 1. Extract dominant high-support coaxial axis lines from wide/well-supported cylinders & cones
    hosts: list[tuple[float, np.ndarray, np.ndarray, int]] = []
    for r in seg.regions:
        if r.kind not in ("cylinder", "cone") or r.face_indices is None or len(r.face_indices) < 48:
            continue
        p = params.get(r.region_id) or {}
        if "axis" not in p:
            continue
        ax = unit_vec(p["axis"])
        pt = np.asarray(p.get("origin", p.get("apex")), dtype=np.float64)
        if not np.all(np.isfinite(pt)):
            continue
        if r.kind == "cone" and float(np.linalg.norm(pt - c_mesh)) > 2.5 * bbox_diag:
            continue
        d = pt - c_mesh
        q = c_mesh + (d - float(d @ ax) * ax)
        hosts.append((float(r.area_mm2), q, ax, r.region_id))

    if len(hosts) < 2:
        return
    hosts.sort(key=lambda x: -x[0])
    cos_align = math.cos(math.radians(0.8))
    cluster_dist = max(0.001 * bbox_diag, 2.0 * seg.fit_budget_mm)

    axis_lines: list[tuple[np.ndarray, np.ndarray]] = []
    used: set[int] = set()
    for i, (ai_area, qi, axi, _) in enumerate(hosts):
        if i in used:
            continue
        members = [(ai_area, qi, axi)]
        used.add(i)
        for j in range(i + 1, len(hosts)):
            if j in used:
                continue
            aj_area, qj, axj, _ = hosts[j]
            if abs(float(axi @ axj)) < cos_align:
                continue
            dq = qj - qi
            if float(np.linalg.norm(dq - float(dq @ axi) * axi)) <= cluster_dist:
                members.append((aj_area, qj, axj))
                used.add(j)
        if len(members) >= 2:
            # Prefer exact largest host axis/origin so existing GlobFit coaxial lines remain bit-exact!
            axis_lines.append((members[0][1], members[0][2]))

    if not axis_lines:
        return

    max_drift = max(0.003 * bbox_diag, 0.12)

    # Group regions connected by active COAXIAL relations so a narrow-arc cluster (e.g. a lug
    # cylinder + its chamfer cones locked coaxially to each other, or accidentally paired across
    # opposite lugs) moves ATOMICALLY onto the consensus host axis line without violating any
    # internal COAXIAL constraint!
    coax_adj: dict[int, set[int]] = {}
    for rl in relations:
        if rl.rel_type == "COAXIAL":
            a_r, b_r = rl.regions
            coax_adj.setdefault(a_r, set()).add(b_r)
            coax_adj.setdefault(b_r, set()).add(a_r)

    visited_rids: set[int] = set()
    for r_seed in seg.regions:
        sid = r_seed.region_id
        if sid in visited_rids or sid in locked or r_seed.kind not in ("cylinder", "cone"):
            continue
        if r_seed.face_indices is None or not (6 <= len(r_seed.face_indices) <= 64):
            continue

        # Collect the full COAXIAL connected component containing sid
        comp: list[int] = []
        stack = [sid]
        visited_rids.add(sid)
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in coax_adj.get(u, ()):
                if w not in visited_rids:
                    visited_rids.add(w)
                    stack.append(w)
        comp.sort()

        # Require every member of the component to be an unlocked narrow-arc cylinder/cone
        if any(
            rid in locked
            or seg.regions[rid].kind not in ("cylinder", "cone")
            or seg.regions[rid].face_indices is None
            or not (6 <= len(seg.regions[rid].face_indices) <= 64)
            or not (params.get(rid) and "axis" in params[rid])
            for rid in comp
        ):
            continue

        for p_rev, a_rev in axis_lines:
            trial_comp: dict[int, dict[str, Any]] = {}
            any_moved = False
            ok_comp = True

            for rid in comp:
                r = seg.regions[rid]
                p = params[rid]
                ax = unit_vec(p["axis"])
                if abs(float(ax @ a_rev)) < cos_align:
                    ok_comp = False
                    break
                pt = np.asarray(p.get("origin", p.get("apex")), dtype=np.float64)
                uv = np.unique(seg.faces[r.face_indices])
                if len(uv) < 6:
                    ok_comp = False
                    break
                v_pts = seg.vertices[uv]

                # Check azimuthal angular span is genuinely narrow (< 75 deg)
                q_v = v_pts - p_rev[None, :]
                z_v = q_v @ a_rev
                perp_v = q_v - z_v[:, None] * a_rev[None, :]
                r_v = np.linalg.norm(perp_v, axis=1)
                if float(r_v.min()) <= 0.2:
                    ok_comp = False
                    break
                er_v = perp_v / np.maximum(r_v, 1e-12)[:, None]
                if float(np.linalg.norm(er_v.mean(axis=0))) < math.cos(math.radians(40.0)):
                    ok_comp = False
                    break

                # Measure off-axis drift at the region's own axial centroid
                q_cent = v_pts.mean(axis=0)
                p_on_old = pt + float((q_cent - pt) @ ax) * ax
                d_old = p_on_old - p_rev
                d_perp = float(np.linalg.norm(d_old - float(d_old @ a_rev) * a_rev))
                if d_perp > max_drift:
                    ok_comp = False
                    break
                if d_perp > 1e-7:
                    any_moved = True

                cand: dict[str, Any] | None = None
                a_aligned = a_rev if float(ax @ a_rev) >= 0.0 else -a_rev
                if r.kind == "cylinder":
                    r_mid = 0.5 * (float(r_v.min()) + float(r_v.max()))
                    if float(r_v.max() - r_v.min()) * 0.5 > min(budgets[rid], seg.fit_budget_mm):
                        ok_comp = False
                        break
                    orig_new = p_rev + float((q_cent - p_rev) @ a_rev) * a_rev
                    cand = dict(
                        p,
                        origin=orig_new.tolist(),
                        axis=a_aligned.tolist(),
                        radius=float(r_mid),
                    )
                else:
                    z0 = float(np.mean(z_v))
                    dz = z_v - z0
                    denom = float(np.dot(dz, dz))
                    if denom <= 1e-12:
                        ok_comp = False
                        break
                    r0 = float(np.mean(r_v))
                    m_l2 = float(np.dot(dz, r_v - r0) / denom)
                    if abs(m_l2) < math.tan(math.radians(0.4)):
                        ok_comp = False
                        break
                    d_res = r_v - m_l2 * z_v
                    b_cheb = 0.5 * (float(d_res.min()) + float(d_res.max()))
                    ha_new = math.atan(abs(m_l2))
                    a_cone = a_rev if m_l2 > 0.0 else -a_rev
                    ap_new = p_rev + (-b_cheb / m_l2) * a_rev
                    if float(np.min((v_pts - ap_new[None, :]) @ a_cone)) <= 1e-3:
                        ok_comp = False
                        break
                    cand = dict(
                        p,
                        apex=ap_new.tolist(),
                        axis=a_cone.tolist(),
                        half_angle=float(ha_new),
                    )

                mv_n, mi_n, _, _ = evaluate_region_errors(r.kind, cand, seg.vertices, seg.faces, r.face_indices)
                if mv_n > min(budgets[rid], seg.fit_budget_mm) or mi_n > min(budgets[rid], seg.fit_budget_mm):
                    ok_comp = False
                    break
                trial_comp[rid] = cand

            if not ok_comp or not any_moved:
                continue

            # Verify all active GlobFit constraints touching any member of comp remain <= 1e-6
            comp_set = set(comp)
            ok_rels = True
            for rl in relations:
                a_r, b_r = rl.regions
                if a_r not in comp_set and b_r not in comp_set:
                    continue
                kinds_r = {a_r: seg.regions[a_r].kind, b_r: seg.regions[b_r].kind}
                params_r = {
                    a_r: trial_comp[a_r] if a_r in trial_comp else params[a_r],
                    b_r: trial_comp[b_r] if b_r in trial_comp else params[b_r],
                }
                frames_r = {
                    rr: ortho_basis(_get_direction(kinds_r[rr], params_r[rr]))
                    for rr in (a_r, b_r)
                    if _get_direction(kinds_r[rr], params_r[rr]) is not None
                }
                if float(np.max(np.abs(_eval_constraint_residual(rl, kinds_r, params_r, frames_r)))) > 1e-6:
                    ok_rels = False
                    break
            if ok_rels:
                params.update(trial_comp)
                break


def _align_coaxial_cylinder_cone_frusta(
    seg: SegmentationResult,
    params: dict[int, dict[str, Any]],
    budgets: dict[int, float],
    relations: list[GeometricRelation],
) -> None:
    """Enforce exact C0 circular seam continuity between coaxial cylinders and transition cones.

    When a coaxial shallow-taper cone (e.g., 1 deg draft frustum) connects one or two
    coaxial cylinders, a tiny ~0.001-0.003 mm radial mismatch at the seam translates into
    a massive axial circle shift `delta_r / tan(half_angle)` (e.g., 0.1+ mm!), breaking
    4-way planar junctions and exact analytic intersection circles.

    This SO(3)-invariant pass solves the exact analytical coaxial frustum (2-end) or axial
    apex shift (1-end) along the shared axis line, strictly verifying that region vertex &
    interior errors stay within budget and all active GlobFit relations remain <= 1e-6.
    """
    locked = {
        r
        for rel in relations
        if rel.rel_type not in ("COAXIAL", "ORTHOGONAL", "PARALLEL")
        for r in rel.regions
    }
    plane_adj_verts: dict[int, list[tuple[int, set[int]]]] = {}
    for adj in seg.adjacencies:
        ra, rb = adj.region_a, adj.region_b
        ka, kb = seg.regions[ra].kind, seg.regions[rb].kind
        if ka == "plane" and kb in ("cone", "cylinder"):
            ra, rb = rb, ra
        elif not (kb == "plane" and ka in ("cone", "cylinder")):
            continue
        vs = {v for ch in adj.vertex_chains for v in ch}
        if vs:
            plane_adj_verts.setdefault(ra, []).append((rb, vs))

    cone_cyl_seams: dict[int, list[tuple[int, set[int]]]] = {}
    for adj in seg.adjacencies:
        ra, rb = adj.region_a, adj.region_b
        ka, kb = seg.regions[ra].kind, seg.regions[rb].kind
        if ka == "cone" and kb == "cylinder":
            c_id, y_id = ra, rb
        elif kb == "cone" and ka == "cylinder":
            c_id, y_id = rb, ra
        else:
            continue
        vs = {v for ch in adj.vertex_chains for v in ch}
        if len(vs) >= 2:
            cone_cyl_seams.setdefault(c_id, []).append((y_id, vs))

    rad_snap_cap = max(0.005, 0.50 * seg.fit_budget_mm)
    ring_z_flat_cap = max(0.008, 0.40 * seg.tolerance_mm)

    for c_id, seam_list in sorted(cone_cyl_seams.items()):
        if c_id in locked:
            continue
        r_c = seg.regions[c_id]
        if r_c.face_indices is None or len(r_c.face_indices) == 0:
            continue
        p_c = params[c_id]
        a_c = unit_vec(p_c["axis"])
        ap_c = np.asarray(p_c["apex"], dtype=np.float64)
        ha_c = float(p_c["half_angle"])
        tan_c = math.tan(ha_c)
        if tan_c <= 1e-5:
            continue

        # Collect coaxial cylinder seam anchors (z_along_a_c, target_radius, cyl_origin, cyl_id)
        anchors: list[tuple[float, float, np.ndarray, int]] = []
        for y_id, shared_vs in seam_list:
            p_y = params[y_id]
            a_y = unit_vec(p_y["axis"])
            if abs(float(a_c @ a_y)) < 1.0 - 1e-10:
                continue
            o_y = np.asarray(p_y["origin"], dtype=np.float64)
            dv = o_y - ap_c
            perp = float(np.linalg.norm(dv - float(dv @ a_c) * a_c))
            if perp > 1e-5:
                continue
            v_arr = seg.vertices[sorted(shared_vs)]
            zs = (v_arr - ap_c) @ a_c
            if float(np.ptp(zs)) > ring_z_flat_cap:
                continue
            z_ring = float(np.median(zs))
            # If an axial end-cap plane shares vertices with this seam, lock z_ring to the EXACT plane station!
            for pl_id, pl_vs in plane_adj_verts.get(c_id, []) + plane_adj_verts.get(y_id, []):
                if shared_vs.isdisjoint(pl_vs):
                    continue
                n_pl = unit_vec(params[pl_id]["normal"])
                if abs(float(n_pl @ a_c)) >= 1.0 - 1e-10:
                    o_pl = np.asarray(params[pl_id]["origin"], dtype=np.float64)
                    z_pl = float((o_pl - ap_c) @ a_c)
                    if abs(z_pl - z_ring) <= ring_z_flat_cap:
                        z_ring = z_pl
                        break
            r_y = float(p_y["radius"])
            r_cone_here = abs(z_ring) * tan_c
            if abs(r_cone_here - r_y) <= rad_snap_cap:
                anchors.append((z_ring, r_y, o_y, y_id))

        if not anchors:
            continue

        # Deduplicate anchors by axial station (merge any two cylinders at identical z_ring)
        anchors.sort(key=lambda item: item[0])
        uniq_anchors: list[tuple[float, float, np.ndarray]] = []
        for z_a, r_a, o_a, _ in anchors:
            if uniq_anchors and abs(z_a - uniq_anchors[-1][0]) <= ring_z_flat_cap:
                continue
            uniq_anchors.append((z_a, r_a, o_a))

        cand: dict[str, Any] | None = None
        if len(uniq_anchors) == 2:
            (z1, r1, o1), (z2, r2, _) = uniq_anchors
            dz_span = z2 - z1
            if dz_span > 0.05 and abs(r2 - r1) > 1e-4:
                # Check if at least one end has non-trivial radial mismatch (> 1e-7 mm)
                err1 = abs(abs(z1) * tan_c - r1)
                err2 = abs(abs(z2) * tan_c - r2)
                if max(err1, err2) > 1e-7:
                    # Reference point on the exact shared cylinder axis line
                    axis_ref = o1 - float((o1 - ap_c) @ a_c) * a_c
                    # Orient new cone axis so radius increases along +a_new (matching sign convention)
                    if r2 > r1:
                        a_new = a_c.copy()
                        s_small, s_big = z1, z2
                        r_small, r_big = r1, r2
                    else:
                        a_new = -a_c.copy()
                        s_small, s_big = -z2, -z1
                        r_small, r_big = r2, r1
                    tan_new = (r_big - r_small) / (s_big - s_small)
                    ha_new = math.atan(tan_new)
                    if math.radians(0.10) <= ha_new <= math.radians(85.0):
                        s_apex = s_small - r_small / tan_new
                        ap_new = axis_ref + s_apex * a_new
                        fi = r_c.face_indices
                        v_proj = (seg.vertices[np.unique(seg.faces[fi])] - ap_new) @ a_new
                        if float(np.min(v_proj)) > 1e-3:
                            cand = dict(
                                p_c,
                                axis=a_new.tolist(),
                                apex=ap_new.tolist(),
                                half_angle=float(ha_new),
                            )
        elif len(uniq_anchors) == 1:
            z1, r1, _ = uniq_anchors[0]
            r_cur = abs(z1) * tan_c
            dr = r_cur - r1
            if 1e-7 < abs(dr) <= rad_snap_cap:
                dz_shift = (dr / tan_c) * (1.0 if z1 >= 0.0 else -1.0)
                if abs(dz_shift) <= max(0.30, 20.0 * seg.tolerance_mm):
                    ap_new = ap_c + dz_shift * a_c
                    fi = r_c.face_indices
                    v_proj = (seg.vertices[np.unique(seg.faces[fi])] - ap_new) @ a_c
                    if float(np.min(v_proj)) > 1e-3:
                        cand = dict(p_c, apex=ap_new.tolist())

        if cand is None:
            continue

        # Transactional acceptance: verify region error <= budget AND all active constraints <= 1e-6!
        mv, mi, _, _ = evaluate_region_errors("cone", cand, seg.vertices, seg.faces, r_c.face_indices)
        if mv > budgets[c_id] or mi > min(budgets[c_id], seg.fit_budget_mm):
            continue

        ok_rels = True
        for rl in relations:
            if c_id not in rl.regions:
                continue
            a_r, b_r = rl.regions
            kinds_r = {a_r: seg.regions[a_r].kind, b_r: seg.regions[b_r].kind}
            params_r = {
                a_r: cand if a_r == c_id else params[a_r],
                b_r: cand if b_r == c_id else params[b_r],
            }
            frames_r = {
                rr: ortho_basis(_get_direction(kinds_r[rr], params_r[rr]))
                for rr in (a_r, b_r)
                if _get_direction(kinds_r[rr], params_r[rr]) is not None
            }
            if float(np.max(np.abs(_eval_constraint_residual(rl, kinds_r, params_r, frames_r)))) > 1e-6:
                ok_rels = False
                break
        if ok_rels:
            params[c_id] = cand


def _fit_corner_planes(
    vertices: np.ndarray,
    incident: dict[int, tuple[int, ...]],
    supports: dict[int, tuple[str, dict[str, Any]]],
    samples: dict[int, np.ndarray],
    corners: list[int],
    move_limit: float,
    fit_limit: float,
    short_edges: list[tuple[int, int]],
) -> tuple[dict[int, dict[str, Any]], dict[int, np.ndarray]] | None:
    """Locally polish dependent junction equations after analytic patch splitting.

    Each small plane gets two tilts about its projected centroid and one
    offset. Share that correction across *all* its junctions. Large planes
    and curved supports contribute residuals but are never modified.
    """
    initial = vertices[corners]
    xyz = initial.copy()
    columns = {r: 3 * i for i, r in enumerate(sorted(samples))}
    frames = {}
    for r, pts in samples.items():
        p = supports[r][1]
        n = np.asarray(p["normal"])
        center = project_points("plane", p, pts.mean(axis=0))
        scale = max(float(np.max(np.linalg.norm(pts - center, axis=1))), move_limit)
        frames[r] = (n, center, np.array(ortho_basis(n)) / scale)

    # Linearize the unnormalized plane equation to avoid an origin-dependent
    # tilt penalty. Minimum-norm increments regularize underdetermined corners.
    entries = [(i, r) for i, v in enumerate(corners) for r in incident[v]]
    nvars = 3 * len(columns)
    x = np.zeros(nvars)
    index = {v: i for i, v in enumerate(corners)}
    spans = [(index[v], index[w], vertices[w] - vertices[v]) for v, w in short_edges]
    for _ in range(12):
        jac = np.zeros((len(entries) + len(spans), nvars + xyz.size))
        residual = np.empty(len(jac))
        for row, (i, r) in enumerate(entries):
            q = xyz[i]
            if r in columns:
                j = columns[r]
                base, center, axes = frames[r]
                normal = base + x[j:j + 2] @ axes
                residual[row] = normal @ (q - center) - x[j + 2]
                jac[row, j:j + 2] = axes @ (q - center)
                jac[row, j + 2] = -1.0
            else:
                normal = outward_normals(*supports[r], q)
                residual[row] = signed_distance(*supports[r], q)
            k = nvars + 3 * i
            jac[row, k:k + 3] = normal
        # Conserve projected length on short edges. A least-norm solution
        # without this constraint can reverse a bevel and trigger a revert.
        for row, (i, j, edge) in enumerate(spans, len(entries)):
            d = edge / max(float(np.linalg.norm(edge)), 1e-12)
            residual[row] = d @ (xyz[j] - xyz[i] - edge)
            k, h = nvars + 3 * i, nvars + 3 * j
            jac[row, k:k + 3] = -d
            jac[row, h:h + 3] = d
        if np.max(np.abs(residual)) <= 2.0e-11:
            break
        try:
            step = np.linalg.lstsq(jac, -residual, rcond=1.0e-7)[0]
        except np.linalg.LinAlgError:
            return None
        x += step[:nvars]
        xyz += step[nvars:].reshape(-1, 3)
        if not (np.max(np.linalg.norm(xyz - initial, axis=1)) <= move_limit and np.max(np.abs(x)) <= move_limit):
            return None
    else:
        return None

    trial = {}
    for r, j in columns.items():
        base, center, axes = frames[r]
        n = unit_vec(base + x[j:j + 2] @ axes)
        if n @ base < math.cos(math.radians(0.25)):
            return None
        origin = center + x[j + 2] * base
        if not np.max(np.abs((samples[r] - origin) @ n)) <= fit_limit:
            return None
        trial[r] = dict(supports[r][1], normal=n.tolist(), origin=origin.tolist())
    return trial, dict(zip(corners, xyz))


def _exact_polish(
    seg: SegmentationResult,
    params: dict[int, dict[str, Any]],
    active_rels: list[GeometricRelation],
) -> dict[int, dict[str, Any]]:
    """Snap equivalence classes to bitwise-identical shared directions/axes/radii/offsets."""
    out = deepcopy(params)
    kinds = {rid: seg.regions[rid].kind for rid in params}

    def union_components(rtypes: set[str]) -> list[list[int]]:
        adj: dict[int, set[int]] = {}
        for rel in active_rels:
            if rel.rel_type in rtypes:
                a, b = rel.regions
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
        seen: set[int] = set()
        comps: list[list[int]] = []
        for node in sorted(adj):
            if node in seen:
                continue
            stack = [node]
            comp = []
            seen.add(node)
            while stack:
                u = stack.pop()
                comp.append(u)
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
            comps.append(sorted(comp))
        return comps

    # 1. Exact shared parallel directions (also covers torus-plane, torus-cylinder & torus-cone axes)
    par_comps = union_components(
        {
            "PARALLEL",
            "COAXIAL",
            "COPLANAR",
            "TANGENT_TORUS_CYLINDER",
            "TANGENT_TORUS_CONE",
            "TANGENT_TORUS_PLANE",
        }
    )
    for comp in par_comps:
        dirs_in = [(rid, _get_direction(kinds[rid], out[rid])) for rid in comp]
        dirs_in = [(rid, d) for rid, d in dirs_in if d is not None]
        if len(dirs_in) < 2:
            continue
        ref = dirs_in[0][1]
        acc = np.zeros(3, dtype=np.float64)
        for rid, d in dirs_in:
            s = 1.0 if float(d @ ref) >= 0.0 else -1.0
            acc += max(1e-3, seg.regions[rid].area_mm2) * s * d
        shared = unit_vec(acc)
        for rid, d in dirs_in:
            s = 1.0 if float(d @ shared) >= 0.0 else -1.0
            if kinds[rid] == "plane":
                out[rid]["normal"] = (s * shared).tolist()
            elif kinds[rid] in AXIAL_KINDS:
                out[rid]["axis"] = (s * shared).tolist()

    # 2. Exact shared coplanar offsets
    for comp in union_components({"COPLANAR"}):
        n = unit_vec(out[comp[0]]["normal"])
        ds = [float(np.asarray(out[r]["origin"]) @ n) for r in comp]
        d_mean = float(np.mean(ds))
        for r in comp:
            o = np.asarray(out[r]["origin"], dtype=np.float64)
            o = o + (d_mean - float(o @ n)) * n
            out[r]["origin"] = o.tolist()

    # 3. Exact shared coaxial lines
    for comp in union_components({"COAXIAL", "TANGENT_TORUS_CYLINDER", "TANGENT_TORUS_CONE"}):
        ax = unit_vec(out[comp[0]]["axis"])
        # Project all origins onto plane perpendicular to ax and average
        perps = []
        for r in comp:
            o = _get_origin(kinds[r], out[r])
            perps.append(o - float(o @ ax) * ax)
        p_shared = np.mean(perps, axis=0)
        for r in comp:
            k = kinds[r]
            o = _get_origin(k, out[r])
            o_new = p_shared + float(o @ ax) * ax
            if k in ("cylinder", "elliptic_extrusion"):
                out[r]["origin"] = o_new.tolist()
            elif k == "cone":
                out[r]["apex"] = o_new.tolist()
            elif k == "torus":
                out[r]["center"] = o_new.tolist()

    # 4. Exact shared equal radii (including sphere-cylinder equatorial tangency!)
    for comp in union_components({"EQUAL_RADIUS", "TANGENT_SPHERE_CYLINDER"}):
        rads = [float(out[r]["radius"]) for r in comp if "radius" in out[r]]
        if len(rads) >= 2:
            r_mean = float(np.mean(rads))
            for r in comp:
                if "radius" in out[r]:
                    out[r]["radius"] = r_mean

    # 5. Exact sphere-on-axis projection
    for rel in active_rels:
        if rel.rel_type in ("SPHERE_ON_AXIS", "TANGENT_SPHERE_CYLINDER", "TANGENT_SPHERE_CONE"):
            is_, ix = rel.regions
            cs = np.asarray(out[is_]["center"], dtype=np.float64)
            ox = _get_origin(kinds[ix], out[ix])
            ax = _get_direction(kinds[ix], out[ix])
            assert ax is not None
            cs_new = ox + float((cs - ox) @ ax) * ax
            if rel.rel_type == "TANGENT_SPHERE_CONE":
                # Also enforce exact z_c = R_s / sin(alpha)
                Rs = float(out[is_]["radius"])
                alpha = float(out[ix]["half_angle"])
                z_exact = Rs / math.sin(alpha)
                cs_new = ox + z_exact * ax
            out[is_]["center"] = cs_new.tolist()

    # 6. Exact concentric spheres
    for comp in union_components({"CONCENTRIC"}):
        c_mean = np.mean([np.asarray(out[r]["center"], dtype=np.float64) for r in comp], axis=0)
        for r in comp:
            out[r]["center"] = c_mean.tolist()

    # 7. Exact Torus tangency algebraic polish (< 1e-14 so closed-form Geom_Circle triggers cleanly!)
    eq_rad_rids: set[int] = set()
    for rel in active_rels:
        if rel.rel_type in ("EQUAL_RADIUS", "TANGENT_SPHERE_CYLINDER"):
            eq_rad_rids.add(rel.regions[0])
            eq_rad_rids.add(rel.regions[1])

    # 7a. TANGENT_TORUS_PLANE (supports single AND opposing dual crown-tangent planes!)
    tp_by_torus: dict[int, list[GeometricRelation]] = {}
    for rel in active_rels:
        if rel.rel_type == "TANGENT_TORUS_PLANE":
            tp_by_torus.setdefault(rel.regions[0], []).append(rel)
    rm_locked: set[int] = set()
    for it, trels in tp_by_torus.items():
        at = unit_vec(out[it]["axis"])
        ct = np.asarray(out[it]["center"], dtype=np.float64)
        Rm = float(out[it]["major_radius"])
        rm = float(out[it]["minor_radius"])
        z_lows: list[float] = []
        z_highs: list[float] = []
        for rel in trels:
            ip = rel.regions[1]
            op = np.asarray(out[ip]["origin"], dtype=np.float64)
            s_ax = float(rel.meta["axis_sign"])
            s_exp = float(rel.meta["expected_sign"])
            side = s_ax * s_exp  # ct@at == op@at + side * rm
            zp = float(op @ at)
            if side > 0.0:
                z_lows.append(zp)
            else:
                z_highs.append(zp)
        if z_lows and z_highs:
            zl = float(np.mean(z_lows))
            zh = float(np.mean(z_highs))
            if zh > zl + 1e-4:
                z_mid = 0.5 * (zl + zh)
                rm_new = 0.5 * (zh - zl)
                if Rm > rm_new + 0.01:
                    ct_new = ct + (z_mid - float(ct @ at)) * at
                    out[it]["center"] = ct_new.tolist()
                    out[it]["minor_radius"] = rm_new
                    rm_locked.add(it)
        elif z_lows or z_highs:
            zp = float(np.mean(z_lows)) if z_lows else float(np.mean(z_highs))
            side = 1.0 if z_lows else -1.0
            z_tgt = zp + side * rm
            ct_new = ct + (z_tgt - float(ct @ at)) * at
            out[it]["center"] = ct_new.tolist()

    # 7b. TANGENT_TORUS_CYLINDER_ELBOW (exact mid-plane spine tangency & Rc == rm)
    for rel in active_rels:
        if rel.rel_type == "TANGENT_TORUS_CYLINDER_ELBOW":
            it, ic = rel.regions
            ct = np.asarray(out[it]["center"], dtype=np.float64)
            at = unit_vec(out[it]["axis"])
            Rm = float(out[it]["major_radius"])
            rm = float(out[it]["minor_radius"])
            oc = np.asarray(out[ic]["origin"], dtype=np.float64)
            ac = unit_vec(out[ic]["axis"])
            Rc = float(out[ic]["radius"])
            ac_p = ac - float(ac @ at) * at
            ac_n = float(np.linalg.norm(ac_p))
            if ac_n > 1e-6:
                ac = ac_p / ac_n
                out[ic]["axis"] = ac.tolist()
            d_oc = oc - ct
            t_ax = float(d_oc @ ac)
            p_foot = d_oc - t_ax * ac
            p_plane = p_foot - float(p_foot @ at) * at
            pn = float(np.linalg.norm(p_plane))
            if pn > 1e-6:
                oc_new = ct + (Rm / pn) * p_plane + t_ax * ac
                out[ic]["origin"] = oc_new.tolist()
            if it in rm_locked:
                out[ic]["radius"] = rm
            elif ic in eq_rad_rids:
                if Rm > Rc + 0.01:
                    out[it]["minor_radius"] = Rc
            else:
                r_avg = 0.5 * (Rc + rm)
                if Rm > r_avg + 0.01:
                    out[it]["minor_radius"] = r_avg
                    out[ic]["radius"] = r_avg
                else:
                    out[ic]["radius"] = rm

    # 7c. TANGENT_TORUS_CYLINDER (coaxial exact Rc == Rm + s_rad * rm)
    for rel in active_rels:
        if rel.rel_type == "TANGENT_TORUS_CYLINDER":
            it, ic = rel.regions
            Rm = float(out[it]["major_radius"])
            rm = float(out[it]["minor_radius"])
            Rc = float(out[ic]["radius"])
            s_rad = float(rel.meta["rad_sign"])
            if ic in eq_rad_rids:
                Rm_new = Rc - s_rad * rm
                if Rm_new > rm + 0.01:
                    out[it]["major_radius"] = Rm_new
            else:
                delta = Rc - (Rm + s_rad * rm)
                Rm_new = max(rm + 0.01, Rm + 0.5 * delta)
                out[it]["major_radius"] = Rm_new
                out[ic]["radius"] = max(1e-4, Rm_new + s_rad * rm)

    # 7d. TANGENT_TORUS_CONE (coaxial exact Rm*cos(alpha) - z_t*sin(alpha) == s_rad * rm)
    for rel in active_rels:
        if rel.rel_type == "TANGENT_TORUS_CONE":
            it, ik = rel.regions
            ct = np.asarray(out[it]["center"], dtype=np.float64)
            Rm = float(out[it]["major_radius"])
            rm = float(out[it]["minor_radius"])
            apex = np.asarray(out[ik]["apex"], dtype=np.float64)
            ak = unit_vec(out[ik]["axis"])
            alpha = float(out[ik]["half_angle"])
            s_rad = float(rel.meta["rad_sign"])
            sa = math.sin(alpha)
            if sa > 0.05:
                z_t = float((ct - apex) @ ak)
                z_tgt = (Rm * math.cos(alpha) - s_rad * rm) / sa
                if abs(z_tgt - z_t) < 0.05:
                    out[it]["center"] = (ct + (z_tgt - z_t) * ak).tolist()

    # 7e. TANGENT_TORUS_SPHERE (coaxial exact hypot(Rm, zs) == Rs + s_rad * rm)
    for rel in active_rels:
        if rel.rel_type == "TANGENT_TORUS_SPHERE":
            it, is_ = rel.regions
            ct = np.asarray(out[it]["center"], dtype=np.float64)
            at = unit_vec(out[it]["axis"])
            Rm = float(out[it]["major_radius"])
            rm = float(out[it]["minor_radius"])
            cs = np.asarray(out[is_]["center"], dtype=np.float64)
            zs = float((cs - ct) @ at)
            cs_proj = ct + zs * at
            out[is_]["center"] = cs_proj.tolist()
            D_ts = math.hypot(Rm, zs)
            s_rad = float(rel.meta["rad_sign"])
            Rs_tgt = D_ts - s_rad * rm
            if Rs_tgt > 1e-4:
                out[is_]["radius"] = Rs_tgt

    # The caller can supply a complete connected component in isolation.
    for rid, kind in kinds.items():
        if kind in ANALYTIC_KINDS:
            out[rid] = normalize_params(kind, out[rid])
    return out


def _compute_snap_deltas(
    seg: SegmentationResult,
    before: dict[int, dict[str, Any]],
    after: dict[int, dict[str, Any]],
    centroids: dict[int, np.ndarray],
) -> tuple[float, float, float]:
    max_ang = 0.0
    max_rad = 0.0
    max_orig = 0.0
    for r in seg.regions:
        if r.kind == "retained_facet":
            continue
        rid = r.region_id
        pb, pa = before[rid], after[rid]
        db, da = _get_direction(r.kind, pb), _get_direction(r.kind, pa)
        if db is not None and da is not None:
            ang = math.degrees(math.acos(min(1.0, abs(float(db @ da)))))
            max_ang = max(max_ang, ang)
        rb, ra = _get_radius(r.kind, pb), _get_radius(r.kind, pa)
        if rb is not None and ra is not None:
            max_rad = max(max_rad, abs(ra - rb))
        if r.kind == "torus":
            max_rad = max(
                max_rad,
                abs(float(pa["major_radius"]) - float(pb["major_radius"])),
                abs(float(pa["minor_radius"]) - float(pb["minor_radius"])),
            )
        # Measure positional shift at an actual vertex on the region (avoids axial centroid singularity)
        if r.face_indices is not None and len(r.face_indices) > 0:
            sample_pt = seg.vertices[int(seg.faces[r.face_indices[0], 0])]
        else:
            sample_pt = centroids[rid]
        qb = project_points(r.kind, pb, sample_pt)
        qa = project_points(r.kind, pa, sample_pt)
        max_orig = max(max_orig, float(np.linalg.norm(qa - qb)))
    return max_ang, max_rad, max_orig


def regularize(
    seg: SegmentationResult,
    config: RegularizerConfig | None = None,
) -> tuple[SegmentationResult, RegularizationAudit]:
    """Run GlobFit + Mesh2Brep constrained global regularization on a SegmentationResult.

    Returns ``(regularized_segmentation, audit)`` without mutating ``seg``.
    """
    t0 = perf_counter()
    cfg = config or RegularizerConfig()
    seg.populate_face_indices()

    base_params: dict[int, dict[str, Any]] = {}
    orig_errors: dict[int, tuple[float, float, float, float]] = {}
    for r in seg.regions:
        if r.kind in ANALYTIC_KINDS:
            p = normalize_params(r.kind, r.params)
            base_params[r.region_id] = p
            assert r.face_indices is not None
            orig_errors[r.region_id] = evaluate_region_errors(
                r.kind, p, seg.vertices, seg.faces, r.face_indices
            )
        else:
            base_params[r.region_id] = {}
            orig_errors[r.region_id] = (0.0, 0.0, 0.0, 0.0)

    before_max_err = max((e[1] for e in orig_errors.values()), default=0.0)
    before_max_seam, before_rms_seam = measure_seam_gaps(seg, base_params)

    # Exact-mesh protection: if every region & seam is ALREADY exact to < 5e-5 mm (e.g. clean polyhedral STL),
    # do NOT perturb exact planes and risk opening micro-gaps in SMLib!
    if before_max_err < 5e-5 and before_max_seam < 5e-5:
        audit = RegularizationAudit(
            relations_detected=0,
            relations_enforced=0,
            relations_reverted=0,
            enforced_by_type={},
            reverted_reasons=[],
            max_angle_snap_deg=0.0,
            max_radius_snap_mm=0.0,
            max_origin_snap_mm=0.0,
            before_max_seam_gap_mm=before_max_seam,
            after_max_seam_gap_mm=before_max_seam,
            before_rms_seam_gap_mm=before_rms_seam,
            after_rms_seam_gap_mm=before_rms_seam,
            before_max_region_err_mm=before_max_err,
            after_max_region_err_mm=before_max_err,
            max_constraint_residual=0.0,
            wall_seconds=perf_counter() - t0,
        )
        new_meta = dict(seg.metadata)
        new_meta["globfit_audit"] = audit.to_dict()
        new_meta["globfit_relations"] = []
        return (
            SegmentationResult(
                schema_version=seg.schema_version,
                source_path=seg.source_path,
                source_sha256=seg.source_sha256,
                tolerance_mm=seg.tolerance_mm,
                fit_budget_mm=seg.fit_budget_mm,
                vertices=seg.vertices.copy(),
                faces=seg.faces.copy(),
                face_region_ids=seg.face_region_ids.copy(),
                protected_edges=seg.protected_edges.copy(),
                regions=deepcopy(seg.regions),
                adjacencies=deepcopy(seg.adjacencies),
                metadata=new_meta,
            ),
            audit,
        )

    # Per-region noise-aware deviation budget: NEVER blow up an already-exact 0.00002 mm plane,
    # while giving curved analytic primitives sufficient slack (<= 0.0045 mm, capped at max_region_err_mm)
    # so true coaxial/elbow torus-cylinder & sphere-cylinder tangencies aren't rolled back by 0.0007 mm!
    budgets: dict[int, float] = {}
    for r in seg.regions:
        e0 = orig_errors[r.region_id][1]
        if e0 > cfg.max_region_err_mm:
            budgets[r.region_id] = e0 + 1e-5
        elif r.kind in ("torus", "sphere"):
            slack = max(0.0050, min(0.0080, 0.8 * e0 + 0.0050))
            budgets[r.region_id] = min(cfg.max_region_err_mm, e0 + slack)
        elif r.kind != "plane":
            slack = max(0.0025, min(0.0045, 0.6 * e0 + 0.0025))
            budgets[r.region_id] = min(cfg.max_region_err_mm, e0 + slack)
        else:
            slack = max(0.0008, min(cfg.slack_over_orig_mm, 0.5 * e0 + 0.0008))
            budgets[r.region_id] = min(cfg.max_region_err_mm, e0 + slack)

    centroids = _region_centroids(seg)
    raw_rels = _detect_relations(seg, base_params, centroids, orig_errors, budgets, cfg)
    active_rels, reverted_reasons = _filter_conflicts(seg, base_params, centroids, raw_rels, cfg)

    samples = _sample_region_points(seg, cfg)

    # Cap large connected components so NLLS always solves in milliseconds even on 850-region meshes!
    def split_rel_components(rels_in: list[GeometricRelation]) -> list[list[GeometricRelation]]:
        adj_c: dict[int, set[int]] = {}
        for rl in rels_in:
            a, b = rl.regions
            adj_c.setdefault(a, set()).add(b)
            adj_c.setdefault(b, set()).add(a)
        seen_c: set[int] = set()
        node_comp: dict[int, int] = {}
        cid = 0
        for node in sorted(adj_c):
            if node in seen_c:
                continue
            st = [node]
            seen_c.add(node)
            while st:
                u = st.pop()
                node_comp[u] = cid
                for w in adj_c[u]:
                    if w not in seen_c:
                        seen_c.add(w)
                        st.append(w)
            cid += 1
        groups: list[list[GeometricRelation]] = [[] for _ in range(cid)]
        for rl in rels_in:
            groups[node_comp[rl.regions[0]]].append(rl)
        out_groups: list[list[GeometricRelation]] = []
        for g in groups:
            if not g:
                continue
            nodes = {x for rl in g for x in rl.regions}
            if len(nodes) <= cfg.max_component_regions:
                out_groups.append(g)
            else:
                # Keep highest-priority relations (tangency/coaxial/coplanar) and re-split into bounded sub-components
                pruned = [rl for rl in g if rl.priority >= RELATION_PRIORITY["COPLANAR"]]
                if pruned and len(pruned) < len(g):
                    out_groups.extend(split_rel_components(pruned))
                else:
                    # Keep top-K lowest-error edges within cap
                    kept_nodes: set[int] = set()
                    kept_g: list[GeometricRelation] = []
                    for rl in sorted(g, key=lambda r: (-r.priority, r.initial_error)):
                        cand = kept_nodes | {rl.regions[0], rl.regions[1]}
                        if len(cand) <= cfg.max_component_regions:
                            kept_nodes = cand
                            kept_g.append(rl)
                    if kept_g:
                        out_groups.append(kept_g)
        return out_groups

    cur_params = deepcopy(base_params)
    enforced_rels: list[GeometricRelation] = []
    max_cres = 0.0
    max_allowed_ang = 1.25 * cfg.angle_tol_deg

    local_only = os.getenv("WAVE6_TITAN_RETRY_V2", "1") == "1"
    for comp_rels in split_rel_components(active_rels):
        local_rels = list(comp_rels)
        # All reads, seam checks and commits below use only endpoints of
        # surviving relations. Rollback can only shrink that set. Keep the
        # original global IDs for indexing regions, samples and adjacencies.
        component = ({rid: base_params[rid] for rel in comp_rels for rid in rel.regions}
                     if local_only else base_params)
        solved_comp = deepcopy(component)
        comp_cres = 0.0
        for round_idx in range(8):
            if not local_rels:
                solved_comp = deepcopy(component)
                comp_cres = 0.0
                break
            trial_params, comp_cres = _solve_coupled_nlls(seg, component, local_rels, samples, cfg)
            touched = {rid for rel in local_rels for rid in rel.regions}
            violators: dict[int, float] = {}
            for rid in touched:
                r = seg.regions[rid]
                assert r.face_indices is not None
                # A fit within the mesh budget can still lose its analytic
                # STEP representation. Roll back the relation, never clamp
                # just one radius after the coupled tangency polish.
                if r.kind == "torus" and os.getenv("WAVE6_TORUS_SPINDLE_FIX", "1") != "0":
                    old, new = base_params[rid], trial_params[rid]
                    gap = new["major_radius"] - 1.001 * new["minor_radius"]
                    if old["major_radius"] > 1.001 * old["minor_radius"] and gap <= 0:
                        violators[rid] = -gap
                        continue
                _, max_int, _, _ = evaluate_region_errors(
                    r.kind, trial_params[rid], seg.vertices, seg.faces, r.face_indices
                )
                if max_int > budgets[rid] + 1e-9:
                    violators[rid] = max_int - budgets[rid]
                else:
                    # Also guard against excessive angle snap (> 1.25 * angle_tol_deg) or radius drift!
                    db = _get_direction(r.kind, base_params[rid])
                    da = _get_direction(r.kind, trial_params[rid])
                    if db is not None and da is not None:
                        ang = math.degrees(math.acos(min(1.0, abs(float(db @ da)))))
                        has_tor_tang = any(
                            rl.rel_type in ("TANGENT_TORUS_CYLINDER", "TANGENT_TORUS_CONE")
                            and (rl.regions[0] == rid or rl.regions[1] == rid)
                            for rl in local_rels
                        )
                        lim_ang = max(max_allowed_ang, 4.5) if has_tor_tang else max_allowed_ang
                        if ang > lim_ang:
                            violators[rid] = (ang - lim_ang) * 0.01
                    rb = _get_radius(r.kind, base_params[rid])
                    ra = _get_radius(r.kind, trial_params[rid])
                    if rid not in violators and rb is not None and ra is not None:
                        r_cap = max(cfg.radius_abs_tol_mm, 0.025)
                        if abs(ra - rb) > r_cap:
                            violators[rid] = abs(ra - rb) - r_cap

            if not violators:
                solved_comp = trial_params
                break

            drop_ids: set[int] = set()
            for v_rid in sorted(violators, key=lambda k: -violators[k]):
                inc = [rel for rel in local_rels if (rel.regions[0] == v_rid or rel.regions[1] == v_rid) and rel.rel_id not in drop_ids]
                if not inc:
                    continue
                drop_rel = min(inc, key=lambda rl: (rl.priority, -rl.initial_error))
                drop_ids.add(drop_rel.rel_id)
                reverted_reasons.append(
                    f"tol_rollback:{drop_rel.rel_type}{drop_rel.regions}(region={v_rid},excess={violators[v_rid]:.5f}mm)"
                )
            if not drop_ids:
                local_rels = []
                break
            local_rels = [rl for rl in local_rels if rl.rel_id not in drop_ids]
        else:
            reverted_reasons.append(f"rollback_cap_reached(dropped={len(local_rels)})")
            local_rels = []
            solved_comp = deepcopy(component)
            comp_cres = 0.0

        if local_rels:
            # Seam non-regression guard: reject component if it degrades seam gap > 0.001 mm
            comp_nodes = {rid for rl in local_rels for rid in rl.regions}
            comp_adjs = [
                a for a in seg.adjacencies if a.region_a in comp_nodes and a.region_b in comp_nodes
            ]
            keep_comp = True
            if comp_adjs:
                sub_seg = SegmentationResult(
                    schema_version=seg.schema_version,
                    source_path=seg.source_path,
                    source_sha256=seg.source_sha256,
                    tolerance_mm=seg.tolerance_mm,
                    fit_budget_mm=seg.fit_budget_mm,
                    vertices=seg.vertices,
                    faces=seg.faces,
                    face_region_ids=seg.face_region_ids,
                    protected_edges=seg.protected_edges,
                    regions=seg.regions,
                    adjacencies=comp_adjs,
                    metadata={},
                )
                b_seam, _ = measure_seam_gaps(sub_seg, base_params)
                a_seam, _ = measure_seam_gaps(sub_seg, solved_comp)
                if a_seam > b_seam + 0.001:
                    keep_comp = False
                    reverted_reasons.append(
                        f"seam_regression_guard(before={b_seam:.5f}mm,after={a_seam:.5f}mm,rels={len(local_rels)})"
                    )
            if keep_comp:
                for rl in local_rels:
                    cur_params[rl.regions[0]] = solved_comp[rl.regions[0]]
                    cur_params[rl.regions[1]] = solved_comp[rl.regions[1]]
                enforced_rels.extend(local_rels)
                max_cres = max(max_cres, comp_cres)

    active_rels = enforced_rels

    # Exact Cardinal-Axis Snap Pass (GlobFit global frame alignment):
    # Float32 STL noise + NLLS termination residuals leave cardinal-aligned cylinders/cones/planes
    # tilted by ~0.0002-0.05 deg (e.g. 5e-6 rad off Y). Intersecting an axis-aligned cut plane with a
    # 5e-6 rad tilted cylinder yields an ultra-near-circular ellipse (A/B = 1 + 1e-11) that triggers
    # SMLib SmEllipse::Test #1! Snapping near-cardinal axes/normals (<= 0.08 deg) per constraint
    # component while pivoting each primitive around its region centroid and enforcing BOTH the strict
    # STL error budget and all active relation residuals eliminates these micro-tilts cleanly.
    cos_card_snap = math.cos(math.radians(0.01))
    rel_adj: dict[int, set[int]] = {}
    for rl in active_rels:
        a_r, b_r = rl.regions
        rel_adj.setdefault(a_r, set()).add(b_r)
        rel_adj.setdefault(b_r, set()).add(a_r)
    seen_card: set[int] = set()
    card_comps: list[list[int]] = []
    for r in seg.regions:
        if r.kind not in ANALYTIC_KINDS or r.region_id in seen_card:
            continue
        comp_c: list[int] = []
        st_c = [r.region_id]
        seen_card.add(r.region_id)
        while st_c:
            u_c = st_c.pop()
            comp_c.append(u_c)
            for w_c in rel_adj.get(u_c, ()):
                if w_c not in seen_card:
                    seen_card.add(w_c)
                    st_c.append(w_c)
        card_comps.append(comp_c)

    for comp_c in card_comps:
        comp_set = set(comp_c)
        comp_rels_c = [rl for rl in active_rels if rl.regions[0] in comp_set and rl.regions[1] in comp_set]
        trial_c = {rid: deepcopy(cur_params[rid]) for rid in comp_c}
        changed_c = False
        for rid in comp_c:
            r = seg.regions[rid]
            d_old = _get_direction(r.kind, trial_c[rid])
            if d_old is None:
                continue
            i_max = int(np.argmax(np.abs(d_old)))
            abs_c = abs(float(d_old[i_max]))
            if abs_c < cos_card_snap or abs_c >= 1.0 - 1e-15:
                continue
            card = np.zeros(3, dtype=np.float64)
            card[i_max] = 1.0 if d_old[i_max] >= 0.0 else -1.0
            c_pt = centroids[rid]
            if r.kind == "plane":
                o_old = np.asarray(trial_c[rid]["origin"], dtype=np.float64)
                d_cent = float((c_pt - o_old) @ d_old)
                trial_c[rid]["normal"] = card.tolist()
                trial_c[rid]["origin"] = (c_pt - d_cent * card).tolist()
            elif r.kind == "cylinder":
                o_old = np.asarray(trial_c[rid]["origin"], dtype=np.float64)
                foot = o_old + float((c_pt - o_old) @ d_old) * d_old
                trial_c[rid]["axis"] = card.tolist()
                trial_c[rid]["origin"] = foot.tolist()
            elif r.kind == "cone":
                ap_old = np.asarray(trial_c[rid]["apex"], dtype=np.float64)
                z_c = float((c_pt - ap_old) @ d_old)
                foot = ap_old + z_c * d_old
                trial_c[rid]["axis"] = card.tolist()
                trial_c[rid]["apex"] = (foot - z_c * card).tolist()
            elif r.kind == "torus":
                trial_c[rid]["axis"] = card.tolist()
            elif r.kind == "elliptic_extrusion":
                o_old = np.asarray(trial_c[rid]["origin"], dtype=np.float64)
                foot = o_old + float((c_pt - o_old) @ d_old) * d_old
                ex_old = unit_vec(trial_c[rid]["major_dir"])
                ex_new = ex_old - float(ex_old @ card) * card
                if float(np.linalg.norm(ex_new)) < 1e-6:
                    continue
                trial_c[rid]["axis"] = card.tolist()
                trial_c[rid]["origin"] = foot.tolist()
                trial_c[rid]["major_dir"] = (ex_new / float(np.linalg.norm(ex_new))).tolist()
            changed_c = True

        if not changed_c:
            continue

        # Re-project active relations inside this component so COPLANAR/COAXIAL/TANGENT stay exact
        if comp_rels_c:
            full_trial = trial_c if local_only else {**cur_params, **trial_c}
            proj_trial = _exact_polish(seg, full_trial, comp_rels_c)
            for rid in comp_c:
                trial_c[rid] = proj_trial[rid]

        # Strictly verify per-region STL deviation budget AND active relation residuals
        ok_card = True
        for rid in comp_c:
            r = seg.regions[rid]
            assert r.face_indices is not None
            p_cand = normalize_params(r.kind, trial_c[rid])
            _, max_int_c, _, _ = evaluate_region_errors(
                r.kind, p_cand, seg.vertices, seg.faces, r.face_indices
            )
            e0_c = orig_errors[rid][1]
            cap_c = min(budgets[rid], e0_c + 0.0005) if (r.kind == "plane" and e0_c < 1e-4) else budgets[rid]
            if max_int_c > cap_c + 1e-9:
                ok_card = False
                break
            trial_c[rid] = p_cand

        if ok_card and comp_rels_c:
            kinds_c = {rid: seg.regions[rid].kind for rid in comp_c}
            frames_c = {
                rid: ortho_basis(_get_direction(kinds_c[rid], trial_c[rid]))
                for rid in comp_c
                if _get_direction(kinds_c[rid], trial_c[rid]) is not None
            }
            for rl in comp_rels_c:
                cres_rl = _eval_constraint_residual(rl, kinds_c, trial_c, frames_c)
                if float(np.max(np.abs(cres_rl))) > 1e-6:
                    ok_card = False
                    break

        if ok_card:
            for rid in comp_c:
                cur_params[rid] = trial_c[rid]

    # Exact Adjacent Axial-Plane Alignment Pass (100% SO(3)-invariant):
    # When a Cone/Cylinder/Torus shares a circular rim with an adjacent Plane whose normal is
    # within <= 0.15 deg of the curved axis (e.g. 0.000014-0.00035 deg float32/NLLS residual
    # when a coaxial shaft has many independent end-cap planes), even 1e-4 deg tilt puts the
    # closed-form Geom_Circle 1e-6..8e-6 mm off the Plane (> ep_limit=5e-7), causing exact-circle
    # rejection and exploding 1 clean Circle into 1,000+ subdivided Line chords (timeout on
    # 023/023b02/002/037/041!).
    # Strategy: try aligning the adjacent Plane component to the curved axis FIRST (so every
    # end-cap plane on a coaxial shaft aligns cleanly to 1e-15 without disturbing the shaft!),
    # and fall back to aligning the curved component to the Plane normal if the Plane is locked.
    cos_axial_snap = math.cos(math.radians(0.15))
    rid_to_comp: dict[int, list[int]] = {}
    for comp_c in card_comps:
        for rid_cc in comp_c:
            rid_to_comp[rid_cc] = comp_c

    def _try_align_comp_direction(comp_nodes: list[int], src_dir: np.ndarray, tgt_dir: np.ndarray, skip_rid: int) -> bool:
        comp_set = set(comp_nodes)
        comp_rels_loc = [rl for rl in active_rels if rl.regions[0] in comp_set and rl.regions[1] in comp_set]
        trial_loc = {rid: deepcopy(cur_params[rid]) for rid in comp_nodes}
        changed_loc = False
        for rid in comp_nodes:
            if rid == skip_rid:
                continue
            r = seg.regions[rid]
            d_old = _get_direction(r.kind, trial_loc[rid])
            if d_old is None or abs(float(d_old @ src_dir)) < cos_axial_snap:
                continue
            tgt = tgt_dir if float(d_old @ tgt_dir) >= 0.0 else -tgt_dir
            if abs(float(d_old @ tgt)) >= 1.0 - 1e-14:
                continue
            c_pt = centroids[rid]
            if r.kind == "plane":
                o_old = np.asarray(trial_loc[rid]["origin"], dtype=np.float64)
                d_cent = float((c_pt - o_old) @ d_old)
                trial_loc[rid]["normal"] = tgt.tolist()
                trial_loc[rid]["origin"] = (c_pt - d_cent * tgt).tolist()
            elif r.kind == "cylinder":
                o_old = np.asarray(trial_loc[rid]["origin"], dtype=np.float64)
                foot = o_old + float((c_pt - o_old) @ d_old) * d_old
                trial_loc[rid]["axis"] = tgt.tolist()
                trial_loc[rid]["origin"] = foot.tolist()
            elif r.kind == "cone":
                ap_old = np.asarray(trial_loc[rid]["apex"], dtype=np.float64)
                z_c = float((c_pt - ap_old) @ d_old)
                foot = ap_old + z_c * d_old
                trial_loc[rid]["axis"] = tgt.tolist()
                trial_loc[rid]["apex"] = (foot - z_c * tgt).tolist()
            elif r.kind == "torus":
                trial_loc[rid]["axis"] = tgt.tolist()
            else:
                continue
            changed_loc = True

        if not changed_loc:
            return False
        if comp_rels_loc:
            full_trial = trial_loc if local_only else {**cur_params, **trial_loc}
            proj_trial = _exact_polish(seg, full_trial, comp_rels_loc)
            for rid in comp_nodes:
                trial_loc[rid] = proj_trial[rid]

        for rid in comp_nodes:
            r = seg.regions[rid]
            assert r.face_indices is not None
            p_cand = normalize_params(r.kind, trial_loc[rid])
            _, max_int_c, _, _ = evaluate_region_errors(
                r.kind, p_cand, seg.vertices, seg.faces, r.face_indices
            )
            e0_c = orig_errors[rid][1]
            cap_c = min(budgets[rid], e0_c + 0.0005) if (r.kind == "plane" and e0_c < 1e-4) else budgets[rid]
            if max_int_c > cap_c + 1e-9:
                return False
            trial_loc[rid] = p_cand

        if comp_rels_loc:
            kinds_c = {rid: seg.regions[rid].kind for rid in comp_nodes}
            frames_c = {
                rid: ortho_basis(_get_direction(kinds_c[rid], trial_loc[rid]))
                for rid in comp_nodes
                if _get_direction(kinds_c[rid], trial_loc[rid]) is not None
            }
            for rl in comp_rels_loc:
                cres_rl = _eval_constraint_residual(rl, kinds_c, trial_loc, frames_c)
                if float(np.max(np.abs(cres_rl))) > 1e-6:
                    return False

        for rid in comp_nodes:
            cur_params[rid] = trial_loc[rid]
        return True

    for adj_ap in seg.adjacencies:
        ra_ap, rb_ap = adj_ap.region_a, adj_ap.region_b
        ka_ap, kb_ap = seg.regions[ra_ap].kind, seg.regions[rb_ap].kind
        if ka_ap in ("cone", "cylinder", "torus") and kb_ap == "plane":
            rid_c, rid_p = ra_ap, rb_ap
        elif kb_ap in ("cone", "cylinder", "torus") and ka_ap == "plane":
            rid_c, rid_p = rb_ap, ra_ap
        else:
            continue
        d_c = _get_direction(seg.regions[rid_c].kind, cur_params[rid_c])
        n_p = unit_vec(cur_params[rid_p]["normal"])
        if d_c is None:
            continue
        dot_cp = abs(float(d_c @ n_p))
        if dot_cp >= 1.0 - 1e-14 or dot_cp < cos_axial_snap:
            continue
        comp_p = rid_to_comp.get(rid_p, [rid_p])
        comp_c = rid_to_comp.get(rid_c, [rid_c])
        # Prefer snapping the smaller / Plane-side component to the curved shaft axis first!
        if rid_c not in comp_p and _try_align_comp_direction(comp_p, n_p, d_c, skip_rid=rid_c):
            continue
        if rid_p not in comp_c:
            _try_align_comp_direction(comp_c, d_c, n_p, skip_rid=rid_p)

    # Exact Adjacent Coaxial Chamfer-Cone Refit Pass (100% SO(3)-invariant):
    # Narrow circular-arc chamfer cones (e.g. 0.5-1.5 mm wide 45 deg chamfers on an R=15 mm bore)
    # have their apex 15+ mm away, making local 6-DOF cone fitting ill-conditioned: sub-micron mesh
    # noise tilts the fitted cone axis by 0.25-3.0 deg and pushes the apex laterally by 0.15-1.5 mm
    # (exceeding coaxial_dist_tol_mm=0.04). That forces Cylinder-Cone intersections out of exact
    # Geom_Circle into hundreds of straight chords prone to SMLib SmBrep #1/#3!
    # Grouping adjacent cones by their larger Cylinder/Torus/Cone host and testing an exact 2-DOF
    # coaxial linear fit rho(z) = m*z + b along the host's regularized axis recovers exact coaxial
    # chamfers (often cutting STL error 10x-90x!) while strictly enforcing STL & relation budgets.
    cos_coax_refit = math.cos(math.radians(3.5))
    cos_coax_small = math.cos(math.radians(1.0))
    host_cone_groups: dict[int, list[int]] = {}
    for adj_cc in seg.adjacencies:
        ra_c, rb_c = adj_cc.region_a, adj_cc.region_b
        ka_c, kb_c = seg.regions[ra_c].kind, seg.regions[rb_c].kind
        pairs_cand: list[tuple[int, int]] = []
        if ka_c == "cone" and kb_c in ("cylinder", "torus"):
            pairs_cand.append((rb_c, ra_c))
        elif kb_c == "cone" and ka_c in ("cylinder", "torus"):
            pairs_cand.append((ra_c, rb_c))
        elif ka_c == "cone" and kb_c == "cone":
            if seg.regions[ra_c].face_count >= 2 * seg.regions[rb_c].face_count:
                pairs_cand.append((ra_c, rb_c))
            elif seg.regions[rb_c].face_count >= 2 * seg.regions[ra_c].face_count:
                pairs_cand.append((rb_c, ra_c))
        for h_rid, c_rid in pairs_cand:
            host_cone_groups.setdefault(h_rid, [])
            if c_rid not in host_cone_groups[h_rid]:
                host_cone_groups[h_rid].append(c_rid)

    locked_coax_cones: set[int] = set()
    for rl_lk in active_rels:
        if rl_lk.rel_type in ("COAXIAL", "TANGENT_TORUS_CONE", "TANGENT_SPHERE_CONE"):
            for rr_lk in rl_lk.regions:
                if seg.regions[rr_lk].kind == "cone":
                    locked_coax_cones.add(rr_lk)

    refitted_coax_cones: list[int] = []
    for h_rid in sorted(
        host_cone_groups.keys(),
        key=lambda rid_h: (0 if seg.regions[rid_h].kind == "cylinder" else (1 if seg.regions[rid_h].kind == "torus" else 2), -seg.regions[rid_h].face_count),
    ):
        h_kind = seg.regions[h_rid].kind
        h_p = cur_params[h_rid]
        ax_h = _get_direction(h_kind, h_p)
        if ax_h is None:
            continue
        ox_h = _get_origin(h_kind, h_p)
        cand_updates: dict[int, dict[str, Any]] = {}
        for c_rid in host_cone_groups[h_rid]:
            if c_rid in locked_coax_cones:
                continue
            r_c = seg.regions[c_rid]
            assert r_c.face_indices is not None
            p_old = cur_params[c_rid]
            ax_old = unit_vec(p_old["axis"])
            dot_hc = float(ax_old @ ax_h)
            if abs(dot_hc) < cos_coax_refit:
                continue
            ap_old = np.asarray(p_old["apex"], dtype=np.float64)
            d_ap_perp = float(np.linalg.norm((ap_old - ox_h) - float((ap_old - ox_h) @ ax_h) * ax_h))
            if abs(dot_hc) >= 1.0 - 1e-12 and d_ap_perp <= 1e-7:
                continue
            v_idx = np.unique(seg.faces[r_c.face_indices])
            pts_c = seg.vertices[v_idx]
            if len(pts_c) < 4:
                continue
            ax_s = ax_h if dot_hc >= 0.0 else -ax_h
            dv_c = pts_c - ox_h
            z_c = dv_c @ ax_s
            rho_c = np.linalg.norm(dv_c - z_c[:, None] * ax_s, axis=1)
            z_span = float(np.max(z_c) - np.min(z_c))
            if z_span < 1e-4:
                continue
            A_ls = np.column_stack((z_c, np.ones_like(z_c)))
            coef_ls, _, _, _ = np.linalg.lstsq(A_ls, rho_c, rcond=None)
            m_ls, b_ls = float(coef_ls[0]), float(coef_ls[1])
            if abs(m_ls) < 1e-3 or abs(m_ls) > 1e3:
                continue
            ha_new = math.atan(abs(m_ls))
            if ha_new < 0.02 or ha_new > (0.5 * math.pi - 0.02):
                continue
            z_ap_new = -b_ls / m_ls
            ap_new = ox_h + z_ap_new * ax_s
            ax_new = ax_s if m_ls > 0.0 else -ax_s
            # All vertices must sit strictly on the positive nappe of the refitted cone!
            if float(np.min((pts_c - ap_new) @ ax_new)) <= 1e-3:
                continue
            p_cand = normalize_params(
                "cone",
                {
                    "apex": ap_new.tolist(),
                    "axis": ax_new.tolist(),
                    "half_angle": float(ha_new),
                    "outward": bool(p_old["outward"]),
                },
            )
            # Verify outward normal direction matches original fitted cone on actual surface vertices
            # (never at 3D mean centroid, which lies on the axis rho=0 for full-360 cones!)
            pts_nchk = pts_c[:: max(1, len(pts_c) // 16)]
            n_old_c = outward_normals("cone", p_old, pts_nchk)
            n_new_c = outward_normals("cone", p_cand, pts_nchk)
            if float(np.mean(np.einsum("ij,ij->i", n_old_c, n_new_c))) < 0.85:
                continue
            _, mi_old, _, _ = evaluate_region_errors("cone", p_old, seg.vertices, seg.faces, r_c.face_indices)
            _, mi_new, _, _ = evaluate_region_errors("cone", p_cand, seg.vertices, seg.faces, r_c.face_indices)
            # Only snap a cone coaxially onto its adjacent host if doing so preserves or STRICTLY
            # IMPROVES STL accuracy (for >1 deg tilts, require strict error reduction so a genuinely
            # tilted cone with tiny 50 nm error is NEVER corrupted by snapping up to 0.002 mm!).
            if abs(dot_hc) >= cos_coax_small:
                err_cap_c = min(budgets[c_rid], 0.005, mi_old * 1.15 + 1.0e-4)
            else:
                err_cap_c = min(budgets[c_rid], 0.003, mi_old * 0.90 + 2.0e-5)
            if mi_new <= err_cap_c + 1e-9:
                cand_updates[c_rid] = p_cand

        if not cand_updates:
            continue

        # Verify all active relations touching these refitted cones remain satisfied (or drop stale
        # noisy inter-cone constraints only if strictly impossible -> safer: only accept cones whose
        # active relations stay <= 1e-6!)
        trial_all = dict(cur_params)
        trial_all.update(cand_updates)
        valid_cids = set(cand_updates.keys())
        for _chk_it in range(len(cand_updates) + 1):
            bad_cids: set[int] = set()
            for rl_chk in active_rels:
                a_k, b_k = rl_chk.regions
                if a_k not in valid_cids and b_k not in valid_cids:
                    continue
                kinds_k = {a_k: seg.regions[a_k].kind, b_k: seg.regions[b_k].kind}
                params_k = {
                    a_k: trial_all[a_k] if a_k in valid_cids else cur_params[a_k],
                    b_k: trial_all[b_k] if b_k in valid_cids else cur_params[b_k],
                }
                frames_k = {
                    rr_k: ortho_basis(_get_direction(kinds_k[rr_k], params_k[rr_k]))
                    for rr_k in (a_k, b_k)
                    if _get_direction(kinds_k[rr_k], params_k[rr_k]) is not None
                }
                cres_k = _eval_constraint_residual(rl_chk, kinds_k, params_k, frames_k)
                if float(np.max(np.abs(cres_k))) > 1e-6:
                    if a_k in valid_cids:
                        bad_cids.add(a_k)
                    if b_k in valid_cids:
                        bad_cids.add(b_k)
            if not bad_cids:
                break
            valid_cids -= bad_cids

        for c_rid in sorted(valid_cids):
            cur_params[c_rid] = cand_updates[c_rid]
            locked_coax_cones.add(c_rid)
            refitted_coax_cones.append(c_rid)

    # Align any adjacent end-cap planes within <= 0.15 deg of newly-coaxialized chamfer cones
    if refitted_coax_cones:
        refit_set = set(refitted_coax_cones)
        for adj_ap2 in seg.adjacencies:
            ra_ap, rb_ap = adj_ap2.region_a, adj_ap2.region_b
            if ra_ap in refit_set and seg.regions[rb_ap].kind == "plane":
                rid_c, rid_p = ra_ap, rb_ap
            elif rb_ap in refit_set and seg.regions[ra_ap].kind == "plane":
                rid_c, rid_p = rb_ap, ra_ap
            else:
                continue
            d_c = _get_direction("cone", cur_params[rid_c])
            n_p = unit_vec(cur_params[rid_p]["normal"])
            if d_c is None:
                continue
            dot_cp = abs(float(d_c @ n_p))
            if dot_cp < 1.0 - 1e-14 and dot_cp >= cos_axial_snap:
                comp_p = rid_to_comp.get(rid_p, [rid_p])
                if rid_c not in comp_p:
                    _try_align_comp_direction(comp_p, n_p, d_c, skip_rid=rid_c)

    # SO(3)-invariant Adjacent Sphere-to-Axis 1e-15 Alignment Pass:
    # When a coaxial cluster of Cylinders/Cones/Tori shifts its shared axis by ~0.1 um during
    # regularization, an adjacent Sphere whose center originally lay on that axis can end up
    # ~0.1 um off-axis — just enough to break exact Sphere-Cylinder/Cone Geom_Circle emission and
    # force 250+ chord edges with SmBrep #1/#3 exact ties! Projecting the Sphere center back onto
    # the finalized host axis (strictly verifying region error <= budget & active constraints)
    # restores exact 1e-15 mm coaxial Geom_Circle seams cleanly.
    sphere_adj_hosts: dict[int, list[tuple[int, int]]] = {}
    for adj_sa in seg.adjacencies:
        ra_s, rb_s = adj_sa.region_a, adj_sa.region_b
        ka_s, kb_s = seg.regions[ra_s].kind, seg.regions[rb_s].kind
        if ka_s == "sphere" and kb_s in AXIAL_KINDS:
            sphere_adj_hosts.setdefault(ra_s, []).append((int(seg.regions[rb_s].face_count), rb_s))
        elif kb_s == "sphere" and ka_s in AXIAL_KINDS:
            sphere_adj_hosts.setdefault(rb_s, []).append((int(seg.regions[ra_s].face_count), ra_s))
    for rid_s, host_list in sorted(sphere_adj_hosts.items()):
        r_s = seg.regions[rid_s]
        if r_s.face_indices is None or len(r_s.face_indices) == 0:
            continue
        p_s = cur_params[rid_s]
        c_s = np.asarray(p_s["center"], dtype=np.float64)
        # Prefer adjacent coaxial host with most shared edges and smallest perpendicular offset
        host_list.sort(key=lambda item: -item[0])
        for _, rid_x in host_list:
            kx = seg.regions[rid_x].kind
            px = cur_params[rid_x]
            ox = _get_origin(kx, px)
            ax = _get_direction(kx, px)
            if ax is None:
                continue
            dv_s = c_s - ox
            perp_s = float(np.linalg.norm(dv_s - float(dv_s @ ax) * ax))
            if not (1e-11 < perp_s <= 0.005):
                continue
            c_new = ox + float(dv_s @ ax) * ax
            cand_p = dict(p_s)
            cand_p["center"] = c_new.tolist()
            # Verify no active GlobFit constraint involving rid_s is violated
            ok_rels_s = True
            for rl_s in active_rels:
                if rid_s not in rl_s.regions:
                    continue
                a_s, b_s = rl_s.regions
                kinds_s = {a_s: seg.regions[a_s].kind, b_s: seg.regions[b_s].kind}
                params_s = {
                    a_s: cand_p if a_s == rid_s else cur_params[a_s],
                    b_s: cand_p if b_s == rid_s else cur_params[b_s],
                }
                frames_s = {
                    rr_s: ortho_basis(_get_direction(kinds_s[rr_s], params_s[rr_s]))
                    for rr_s in (a_s, b_s)
                    if _get_direction(kinds_s[rr_s], params_s[rr_s]) is not None
                }
                if float(np.max(np.abs(_eval_constraint_residual(rl_s, kinds_s, params_s, frames_s)))) > 1e-6:
                    ok_rels_s = False
                    break
            if not ok_rels_s:
                continue
            mv_s, mi_s, _, _ = evaluate_region_errors("sphere", cand_p, seg.vertices, seg.faces, r_s.face_indices)
            if mv_s <= budgets[rid_s] and mi_s <= budgets[rid_s]:
                cur_params[rid_s] = cand_p
                break

    _align_cylinder_generators(seg, cur_params, budgets, active_rels)
    _align_conical_rims(seg, cur_params, budgets, active_rels)
    _align_narrow_arc_coaxial_revolution_surfaces(seg, cur_params, budgets, active_rels)
    _align_coaxial_cylinder_cone_frusta(seg, cur_params, budgets, active_rels)

    # Build output SegmentationResult with freshly evaluated full-mesh error metrics
    new_regions: list[RegionSpec] = []
    after_max_err = 0.0
    for r in seg.regions:
        rid = r.region_id
        assert r.face_indices is not None
        if r.kind in ANALYTIC_KINDS:
            p = normalize_params(r.kind, cur_params[rid])
            mv, mi, rms, mang = evaluate_region_errors(
                r.kind, p, seg.vertices, seg.faces, r.face_indices
            )
            after_max_err = max(after_max_err, mi)
        else:
            p = dict(r.params or {})
            mv, mi, rms, mang = 0.0, 0.0, 0.0, 0.0
        new_regions.append(
            RegionSpec(
                region_id=rid,
                kind=r.kind,
                params=p,
                area_mm2=r.area_mm2,
                max_vertex_error_mm=mv,
                max_interior_error_mm=mi,
                rms_error_mm=rms,
                max_normal_error_deg=mang,
                face_count=r.face_count,
                face_indices=r.face_indices.copy(),
            )
        )

    after_max_seam, after_rms_seam = measure_seam_gaps(seg, cur_params)
    max_ang_snap, max_rad_snap, max_orig_snap = _compute_snap_deltas(
        seg, base_params, cur_params, centroids
    )

    enforced_by_type: dict[str, int] = {}
    for rel in active_rels:
        enforced_by_type[rel.rel_type] = enforced_by_type.get(rel.rel_type, 0) + 1

    audit = RegularizationAudit(
        relations_detected=len(raw_rels),
        relations_enforced=len(active_rels),
        relations_reverted=len(reverted_reasons),
        enforced_by_type=enforced_by_type,
        reverted_reasons=reverted_reasons,
        max_angle_snap_deg=max_ang_snap,
        max_radius_snap_mm=max_rad_snap,
        max_origin_snap_mm=max_orig_snap,
        before_max_seam_gap_mm=before_max_seam,
        after_max_seam_gap_mm=after_max_seam,
        before_rms_seam_gap_mm=before_rms_seam,
        after_rms_seam_gap_mm=after_rms_seam,
        before_max_region_err_mm=before_max_err,
        after_max_region_err_mm=after_max_err,
        max_constraint_residual=max_cres,
        wall_seconds=perf_counter() - t0,
    )

    new_meta = dict(seg.metadata)
    new_meta["globfit_audit"] = audit.to_dict()
    new_meta["globfit_relations"] = [
        {"type": r.rel_type, "regions": list(r.regions), "meta": dict(r.meta)}
        for r in active_rels
    ]

    out_seg = SegmentationResult(
        schema_version=seg.schema_version,
        source_path=seg.source_path,
        source_sha256=seg.source_sha256,
        tolerance_mm=seg.tolerance_mm,
        fit_budget_mm=seg.fit_budget_mm,
        vertices=seg.vertices.copy(),
        faces=seg.faces.copy(),
        face_region_ids=seg.face_region_ids.copy(),
        protected_edges=seg.protected_edges.copy(),
        regions=new_regions,
        adjacencies=deepcopy(seg.adjacencies),
        metadata=new_meta,
    )
    return out_seg, audit
