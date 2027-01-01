# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Pure-CPU DiffGlobFit v2 (FP64 Fixed-Vertex L-BFGS-B + Seam Polishers)
=====================================================================
100% pure NumPy + SciPy port of DiffGlobFit v2 (`0` PyTorch, `0` CUDA,
`0` neural weights, `0` subprocess IPC overhead):
  1. Locks directly onto fixed mesh boundary & 3+ junction vertices (`j_xyz0`),
     minimizing interior fidelity (L2 + smooth >6 um barrier) + Chebyshev-weighted
     boundary closure (p=2 + 0.08*p=4) + gentle trust-region via exact analytical
     FP64 gradients + `scipy.optimize.minimize(method="L-BFGS-B")`.
  2. Enforces strict per-region full-vertex rollback guard (reverts any region
     unless all vertices stay within budget AND boundary RMS strictly decreases).
  3. Includes pure-NumPy/SciPy coupled torus-floor protection + fillet tangency,
     planar star, acute wedge travel-limit, chord balance, and corner-tilt polishers.
"""

from __future__ import annotations

import copy
import math
import os
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsmr

from .v2_seg.geometry import evaluate_primitive, signed_distance_points, surface_normals

SUPPORTED_KINDS = ("plane", "cylinder", "cone", "sphere", "torus")


def _unit_np(v: Any) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-15 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _vec_ok(v: Any, unit: bool = False) -> bool:
    try:
        arr = np.asarray(v, dtype=np.float64)
    except Exception:
        return False
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        return False
    if unit:
        n = float(np.linalg.norm(arr))
        return 0.99 <= n <= 1.01
    return True


def validate_updated_param(kind: str, params: dict[str, Any]) -> bool:
    """Strict geometric validity guard on DiffGlobFit refined primitive parameters."""
    if not isinstance(params, dict):
        return False
    if kind == "plane":
        return _vec_ok(params.get("origin")) and _vec_ok(params.get("normal"), unit=True)
    if kind == "cylinder":
        r = params.get("radius")
        return (
            _vec_ok(params.get("origin"))
            and _vec_ok(params.get("axis"), unit=True)
            and isinstance(r, (int, float))
            and math.isfinite(r)
            and r >= 1e-4
        )
    if kind == "cone":
        ha = params.get("half_angle")
        return (
            _vec_ok(params.get("apex"))
            and _vec_ok(params.get("axis"), unit=True)
            and isinstance(ha, (int, float))
            and math.isfinite(ha)
            and 1e-5 < ha < (0.5 * math.pi - 1e-4)
        )
    if kind == "sphere":
        r = params.get("radius")
        return _vec_ok(params.get("center")) and isinstance(r, (int, float)) and math.isfinite(r) and r >= 1e-4
    if kind == "torus":
        Rm = params.get("major_radius")
        rm = params.get("minor_radius")
        return (
            _vec_ok(params.get("center"))
            and _vec_ok(params.get("axis"), unit=True)
            and isinstance(Rm, (int, float))
            and isinstance(rm, (int, float))
            and math.isfinite(Rm)
            and math.isfinite(rm)
            and rm >= 1e-4
            and Rm > rm + 1e-4
            and (os.getenv("WAVE6_TORUS_SPINDLE_FIX", "1") == "0" or Rm > 1.001 * rm)
        )
    return True


# ---------------------------------------------------------------------------
# Exact FP64 analytical signed-distance & Jacobian for all 5 primitives
# ---------------------------------------------------------------------------

def _sd_and_jac_single(
    kind: str,
    theta: np.ndarray,
    pts: np.ndarray,
    aux: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(d[M], J[M, D])` with exact analytical derivatives w.r.t. `theta`."""
    m = len(pts)
    if kind == "plane":
        n_raw = theta[0:3]
        dc = theta[3]
        nn = max(float(np.linalg.norm(n_raw)), 1e-15)
        u = n_raw / nn
        rel = pts - aux["cent"]
        dot = rel @ u
        d = dot + dc
        jac = np.empty((m, 4), dtype=np.float64)
        jac[:, 0:3] = (rel - dot[:, None] * u[None, :]) / nn
        jac[:, 3] = 1.0
        return d, jac

    if kind == "cylinder":
        o = theta[0:3]
        a_raw = theta[3:6]
        r = max(float(theta[6]), 1e-4)
        sgn = aux["sgn"]
        na = max(float(np.linalg.norm(a_raw)), 1e-15)
        u = a_raw / na
        rel = pts - o
        z = rel @ u
        rv = rel - z[:, None] * u[None, :]
        rho = np.sqrt(np.einsum("ij,ij->i", rv, rv) + 1e-18)
        d = sgn * (rho - r)
        inv_rho = 1.0 / rho
        jac = np.empty((m, 7), dtype=np.float64)
        jac[:, 0:3] = (-sgn * inv_rho)[:, None] * rv
        jac[:, 3:6] = (-sgn * z * inv_rho / na)[:, None] * rv
        jac[:, 6] = -sgn if theta[6] > 1e-4 else 0.0
        return d, jac

    if kind == "cone":
        p_ax = theta[0:3]
        a_raw = theta[3:6]
        rho0 = max(float(theta[6]), 1e-5)
        sl = float(np.clip(theta[7], 1e-4, 50.0))
        sgn = aux["sgn"]
        na = max(float(np.linalg.norm(a_raw)), 1e-15)
        u = a_raw / na
        rel = pts - p_ax
        z = rel @ u
        rv = rel - z[:, None] * u[None, :]
        rho = np.sqrt(np.einsum("ij,ij->i", rv, rv) + 1e-18)
        ca = 1.0 / math.sqrt(1.0 + sl * sl)
        q = rho - (rho0 + sl * z)
        d = sgn * ca * q
        inv_rho = 1.0 / rho
        jac = np.empty((m, 8), dtype=np.float64)
        jac[:, 0:3] = (sgn * ca) * (-rv * inv_rho[:, None] + sl * u[None, :])
        g_u = (sgn * ca) * (-(z * inv_rho)[:, None] * rv - sl * rel)
        jac[:, 3:6] = (g_u - (g_u @ u)[:, None] * u[None, :]) / na
        jac[:, 6] = -sgn * ca if theta[6] > 1e-5 else 0.0
        jac[:, 7] = sgn * (-sl * (ca ** 3) * q - ca * z) if (1e-4 < theta[7] < 50.0) else 0.0
        return d, jac

    if kind == "sphere":
        c = theta[0:3]
        r = max(float(theta[3]), 1e-4)
        sgn = aux["sgn"]
        rv = pts - c
        rho = np.sqrt(np.einsum("ij,ij->i", rv, rv) + 1e-18)
        d = sgn * (rho - r)
        jac = np.empty((m, 4), dtype=np.float64)
        jac[:, 0:3] = (-sgn / rho)[:, None] * rv
        jac[:, 3] = -sgn if theta[3] > 1e-4 else 0.0
        return d, jac

    # torus
    c = theta[0:3]
    a_raw = theta[3:6]
    Rm = max(float(theta[6]), 2e-4)
    gap = max(float(theta[7]), 1e-4)
    rm_raw = Rm - gap
    rm = max(rm_raw, 1e-4)
    sgn = aux["sgn"]
    na = max(float(np.linalg.norm(a_raw)), 1e-15)
    u = a_raw / na
    rel = pts - c
    z = rel @ u
    rv = rel - z[:, None] * u[None, :]
    rho = np.sqrt(np.einsum("ij,ij->i", rv, rv) + 1e-18)
    tube = np.sqrt((rho - Rm) ** 2 + z * z + 1e-18)
    d = sgn * (tube - rm)
    c_rho = (rho - Rm) / tube
    c_z = z / tube
    jac = np.empty((m, 8), dtype=np.float64)
    jac[:, 0:3] = sgn * (-(c_rho / rho)[:, None] * rv - c_z[:, None] * u[None, :])
    g_u = sgn * (-(c_rho * z / rho)[:, None] * rv + c_z[:, None] * rel)
    jac[:, 3:6] = (g_u - (g_u @ u)[:, None] * u[None, :]) / na
    rm_active = rm_raw > 1e-4
    jac[:, 6] = sgn * (-c_rho - (1.0 if rm_active else 0.0)) if theta[6] > 2e-4 else 0.0
    jac[:, 7] = (sgn if rm_active else 0.0) if theta[7] > 1e-4 else 0.0
    return d, jac


def _pack_region(
    kind: str,
    params: dict[str, Any],
    cent: np.ndarray,
) -> tuple[np.ndarray, list[tuple[float | None, float | None]], dict[str, Any]]:
    if kind == "plane":
        o = np.asarray(params["origin"], dtype=np.float64)
        n = _unit_np(params["normal"])
        dc = float(np.dot(n, cent - o))
        theta0 = np.array([n[0], n[1], n[2], dc], dtype=np.float64)
        bounds = [(None, None)] * 4
        return theta0, bounds, {"cent": cent}

    if kind == "cylinder":
        o = np.asarray(params["origin"], dtype=np.float64)
        a = _unit_np(params["axis"])
        r = max(float(params["radius"]), 1e-4)
        sgn = 1.0 if bool(params.get("outward", True)) else -1.0
        oc = o + float(np.dot(cent - o, a)) * a
        theta0 = np.array([oc[0], oc[1], oc[2], a[0], a[1], a[2], r], dtype=np.float64)
        bounds = [(None, None)] * 6 + [(1e-4, None)]
        return theta0, bounds, {"sgn": sgn, "outward": bool(params.get("outward", True))}

    if kind == "cone":
        ap = np.asarray(params["apex"], dtype=np.float64)
        a = _unit_np(params["axis"])
        al = float(params["half_angle"])
        z0 = float(np.dot(cent - ap, a))
        was_flipped = z0 < 0.0
        if was_flipped:
            a = -a
            z0 = -z0
        z0 = max(z0, 1e-4)
        p_ax = ap + z0 * a
        sl = float(np.clip(math.tan(al), 1e-4, 50.0))
        rho0 = max(z0 * sl, 1e-5)
        sgn = 1.0 if bool(params.get("outward", True)) else -1.0
        theta0 = np.array([p_ax[0], p_ax[1], p_ax[2], a[0], a[1], a[2], rho0, sl], dtype=np.float64)
        bounds = [(None, None)] * 6 + [(1e-5, None), (1e-4, 50.0)]
        return theta0, bounds, {"sgn": sgn, "was_flipped": was_flipped, "outward": bool(params.get("outward", True))}

    if kind == "sphere":
        c = np.asarray(params["center"], dtype=np.float64)
        r = max(float(params["radius"]), 1e-4)
        sgn = 1.0 if bool(params.get("outward", True)) else -1.0
        theta0 = np.array([c[0], c[1], c[2], r], dtype=np.float64)
        bounds = [(None, None)] * 3 + [(1e-4, None)]
        return theta0, bounds, {"sgn": sgn, "outward": bool(params.get("outward", True))}

    # torus
    c = np.asarray(params["center"], dtype=np.float64)
    a = _unit_np(params["axis"])
    Rm = max(float(params["major_radius"]), 2e-4)
    rm = max(float(params["minor_radius"]), 1e-4)
    gap = max(Rm - rm, 1e-4)
    sgn = 1.0 if bool(params.get("outward", True)) else -1.0
    theta0 = np.array([c[0], c[1], c[2], a[0], a[1], a[2], Rm, gap], dtype=np.float64)
    # The builder requires R > 1.001 r. Give the optimizer clearance in
    # proportion to the input radius, without excluding the input itself.
    # Validate the actual ratio again after R has moved.
    floor = 1e-4
    if os.getenv("WAVE6_TORUS_SPINDLE_FIX", "1") != "0" and Rm > 1.001 * rm:
        floor = max(floor, min(gap, 0.002 * rm))
    bounds = [(None, None)] * 6 + [(2e-4, None), (floor, None)]
    return theta0, bounds, {"sgn": sgn, "outward": bool(params.get("outward", True))}


def _unpack_region(kind: str, theta: np.ndarray, aux: dict[str, Any]) -> dict[str, Any]:
    if kind == "plane":
        n = _unit_np(theta[0:3])
        o = aux["cent"] - float(theta[3]) * n
        return {"origin": o.tolist(), "normal": n.tolist()}
    if kind == "cylinder":
        return {
            "origin": theta[0:3].tolist(),
            "axis": _unit_np(theta[3:6]).tolist(),
            "radius": float(max(theta[6], 1e-4)),
            "outward": bool(aux["outward"]),
        }
    if kind == "cone":
        p_ax = theta[0:3]
        a = _unit_np(theta[3:6])
        rho0 = max(float(theta[6]), 1e-5)
        sl = float(np.clip(theta[7], 1e-4, 50.0))
        ap = p_ax - (rho0 / sl) * a
        al = float(math.atan(sl))
        if aux["was_flipped"]:
            a = -a
        return {
            "apex": ap.tolist(),
            "axis": a.tolist(),
            "half_angle": al,
            "outward": bool(aux["outward"]),
        }
    if kind == "sphere":
        return {
            "center": theta[0:3].tolist(),
            "radius": float(max(theta[3], 1e-4)),
            "outward": bool(aux["outward"]),
        }
    Rm = max(float(theta[6]), 2e-4)
    gap = max(float(theta[7]), 1e-4)
    return {
        "center": theta[0:3].tolist(),
        "axis": _unit_np(theta[3:6]).tolist(),
        "major_radius": Rm,
        "minor_radius": max(Rm - gap, 1e-4),
        "outward": bool(aux["outward"]),
    }


def _optimize_single_region(
    kind: str,
    theta0: np.ndarray,
    bounds: list[tuple[float | None, float | None]],
    aux: dict[str, Any],
    pts_int: np.ndarray,
    w_int: np.ndarray,
    pts_bnd: np.ndarray | None,
    w_bnd: np.ndarray | None,
    kind_bnd_total: int,
    max_iter: int = 60,
) -> np.ndarray:
    """Exact decoupled FP64 L-BFGS-B optimization matching DiffGlobFit v2 objective."""
    bnd_scale = 1.0 / max(kind_bnd_total, 1)

    def fun_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        # Interior term
        d_i, J_i = _sd_and_jac_single(kind, theta, pts_int, aux)
        d_um = d_i * 1000.0
        l_int = float(np.sum(w_int * d_um * d_um))
        dl_dd_i = 2000.0 * w_int * d_um
        abs_d = np.abs(d_um)
        ex = np.maximum(abs_d - 6.0, 0.0)
        if np.any(ex > 0.0):
            l_int += 15.0 * float(np.sum(ex * ex))
            dl_dd_i = dl_dd_i + 30000.0 * ex * np.sign(d_um)
        grad = 0.05 * (dl_dd_i @ J_i)
        loss = 0.05 * l_int

        # Fixed boundary / 3+ junction term (Chebyshev p=2 + p=4)
        if pts_bnd is not None and w_bnd is not None and len(pts_bnd) > 0:
            d_b, J_b = _sd_and_jac_single(kind, theta, pts_bnd, aux)
            db_um = d_b * 1000.0
            d2 = db_um * db_um
            l_bnd = bnd_scale * float(np.sum(w_bnd * (d2 + 0.08 * d2 * d2)))
            dl_dd_b = (bnd_scale * 1000.0) * w_bnd * (2.0 * db_um + 0.32 * db_um * d2)
            loss += 5.0 * l_bnd
            grad = grad + 5.0 * (dl_dd_b @ J_b)

        # Trust region
        diff = theta - theta0
        loss += 2.0 * float(np.dot(diff, diff))
        grad = grad + 4.0 * diff
        return float(loss), grad

    res = minimize(
        fun_and_grad,
        theta0.copy(),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": max_iter, "maxcor": 20, "ftol": 1e-12, "gtol": 1e-9},
    )
    return res.x if np.all(np.isfinite(res.x)) else theta0.copy()


# ---------------------------------------------------------------------------
# Coupled torus guard & Wave 1-3 pure-NumPy/SciPy seam polishers
# ---------------------------------------------------------------------------

def _seam_scores(seg: Any, updated: dict[str, dict[str, Any]], roots: set[int]) -> dict[int, tuple]:
    marked = np.zeros(len(seg.vertices), dtype=bool)
    for adj in seg.adjacencies:
        if adj.region_a in roots or adj.region_b in roots:
            for chain in adj.vertex_chains:
                marked[chain] = True
    vertices = np.flatnonzero(marked)
    if not len(vertices):
        return {}
    points = seg.vertices[vertices]
    labels = np.full(len(seg.vertices), -1, dtype=int)
    labels[vertices] = np.arange(len(vertices))
    incident: dict[int, np.ndarray] = {}
    for r in seg.regions:
        if r.kind == "retained_facet":
            continue
        ii = labels[seg.faces[r.face_indices]]
        if np.any(ii >= 0):
            incident[r.region_id] = np.unique(ii[ii >= 0])

    def project(params_map: dict[str, dict[str, Any]]):
        lhs = np.zeros((len(points), 3, 3), dtype=np.float64)
        rhs = np.zeros_like(points, dtype=np.float64)
        for rid, ix in incident.items():
            r = seg.regions[rid]
            p = params_map.get(str(rid), r.params)
            n = surface_normals(r.kind, p, points[ix])
            d = signed_distance_points(r.kind, p, points[ix])
            lhs[ix] += n[:, :, None] * n[:, None, :]
            rhs[ix] -= d[:, None] * n
        step = np.linalg.solve(lhs + 1e-6 * np.eye(3), rhs[:, :, None])[:, :, 0]
        travel = np.linalg.norm(step, axis=1)
        limit = seg.fit_budget_mm
        snapped = points + step * np.minimum(1.0, limit / np.maximum(travel, 1e-15))[:, None]
        gap = np.zeros(len(points), dtype=np.float64)
        for rid, ix in incident.items():
            r = seg.regions[rid]
            p = params_map.get(str(rid), r.params)
            d = signed_distance_points(r.kind, p, snapped[ix])
            gap[ix] = np.maximum(gap[ix], np.abs(d))
        return gap, travel

    a, b = project({}), project(updated)
    return {rid: (a[0][ix], a[1][ix], b[0][ix], b[1][ix]) for rid, ix in incident.items() if rid in roots}


def _coupled_torus_guard(seg: Any, updated: dict[str, dict[str, Any]] | None = None) -> set[int]:
    """Keep a recovered torus seam and its vertex star coherent during DiffGlobFit."""
    guard = (seg.metadata or {}).get("normal_guard", {})
    if guard.get("selected") == "injected" and guard.get("original_tori", 0) < guard.get("injected_tori", 0):
        return set()
    recovered = guard.get("selected") == "original" and guard.get("original_tori", 0) > guard.get("injected_tori", 0)
    at_floor = {
        r.region_id
        for r in seg.regions
        if r.kind == "torus" and r.params["major_radius"] <= 1.081 * r.params["minor_radius"]
    }
    touching = {
        rid
        for a in seg.adjacencies
        if a.region_a in at_floor and a.region_b in at_floor
        for rid in (a.region_a, a.region_b)
    }
    if not touching:
        return set()
    if updated is None or not any(str(i) in updated for i in touching):
        if not recovered:
            return set()
    else:
        scores = _seam_scores(seg, updated, touching)
        gap = 0.18 * 4e-5
        touching = {
            rid
            for rid, (g0, d0, g1, d1) in scores.items()
            if (np.mean(g1 > gap) >= np.mean(g0 > gap) + 0.02 and np.max(d1) > 1.05 * np.max(d0))
            or np.max(g1) > max(1.05 * np.max(g0), (seg.metadata or {}).get("vertex_budget_mm", 0.0038))
        }
    if not touching:
        return set()
    members = np.isin(seg.face_region_ids, list(touching))
    marked = np.zeros(len(seg.vertices), dtype=bool)
    marked[seg.faces[members]] = True
    return set(np.unique(seg.face_region_ids[marked[seg.faces].any(axis=1)]).tolist())


def _close_fillet_seams(seg: Any) -> int:
    kinds = {r.kind for r in seg.regions}
    if not {"cylinder", "torus"}.issubset(kinds):
        return 0
    limit = min(0.0035, seg.fit_budget_mm, (seg.metadata or {}).get("vertex_budget_mm", 0.0038))
    count = 0
    assigned: set[int] = set()
    for adj in seg.adjacencies:
        c, t = seg.regions[adj.region_a], seg.regions[adj.region_b]
        if c.kind == "torus":
            c, t = t, c
        if (
            c.kind != "cylinder"
            or t.kind != "torus"
            or adj.mean_dihedral_deg > 5.0
            or c.face_count < 64
            or t.face_count < 512
            or t.region_id in assigned
            or c.params["outward"] != t.params["outward"]
            or c.max_vertex_error_mm > 0.02 * seg.fit_budget_mm
            or t.params["major_radius"] > 1.18 * t.params["minor_radius"]
        ):
            continue
        a = np.asarray(c.params["axis"], dtype=np.float64)
        if abs(float(a @ np.asarray(t.params["axis"], dtype=np.float64))) < 0.99:
            continue
        cut = np.unique([v for ch in adj.vertex_chains for v in ch])
        if len(cut) < 32:
            continue
        o = np.asarray(c.params["origin"], dtype=np.float64)
        z_seam = (seg.vertices[cut] - o) @ a
        if float(np.ptp(z_seam)) > seg.fit_budget_mm:
            continue
        rad = float(c.params["radius"])
        gap = max(seg.tolerance_mm, 0.025 * rad)
        minor = (rad - gap) * 0.5
        major = rad - minor
        if minor < 1e-4 or abs(major - float(t.params["major_radius"])) > 0.1 * rad:
            continue
        points = seg.vertices[np.unique(seg.faces[t.face_indices])] - o
        z = points @ a
        rho = np.linalg.norm(points - z[:, None] * a, axis=1)
        center = float(np.median(z_seam))
        heights = center + np.linspace(-0.5, 0.5, 41) * seg.tolerance_mm
        worst = np.zeros(len(heights), dtype=np.float64)
        for i in range(0, len(z), 4096):
            errors = np.abs(np.hypot(rho[i : i + 4096, None] - major, z[i : i + 4096, None] - heights) - minor)
            worst = np.maximum(worst, errors.max(axis=0))
        shift = float(heights[int(np.argmin(worst))])
        params = dict(
            center=(o + shift * a).tolist(),
            axis=a.tolist(),
            major_radius=major,
            minor_radius=minor,
            outward=t.params["outward"],
        )
        fit = evaluate_primitive("torus", params, seg.vertices[seg.faces[t.face_indices]])
        if (
            not validate_updated_param("torus", params)
            or fit.max_interior_error_mm > limit
            or fit.mean_normal_error_deg > 3.0
            or fit.max_normal_error_deg > 28.0
        ):
            continue
        t.params = params
        assigned.add(t.region_id)
        count += 1
    return count


def _close_planar_stars(seg: Any) -> int:
    if any(r.kind == "torus" for r in seg.regions):
        return 0
    n = len(seg.regions)
    if n < 4:
        return 0
    flat = seg.faces.ravel()
    codes = np.unique(flat.astype(np.int64) * n + np.repeat(seg.face_region_ids, 3))
    vid, rid = np.divmod(codes, n)
    counts = np.bincount(vid, minlength=len(seg.vertices))
    planar = np.array([r.kind == "plane" for r in seg.regions])
    eligible = counts >= 4
    eligible[vid[~planar[rid]]] = False
    if not eligible.any():
        return 0
    normals = np.array([r.params.get("normal", [0.0, 0.0, 0.0]) for r in seg.regions], dtype=np.float64)
    origins = np.array([r.params.get("origin", [0.0, 0.0, 0.0]) for r in seg.regions], dtype=np.float64)
    scale = 1.0 / np.sqrt(np.maximum(np.array([r.face_count for r in seg.regions], dtype=np.float64), 1.0))
    ptr = np.cumsum(counts)
    rows: list[int] = []
    cols: list[int] = []
    coeff: list[float] = []
    rhs: list[float] = []
    limit = 0.01 * seg.fit_budget_mm
    for v in np.flatnonzero(eligible):
        ix = rid[ptr[v] - counts[v] : ptr[v]]
        mat = normals[ix]
        d = ((seg.vertices[v] - origins[ix]) * mat).sum(axis=1)
        if np.max(np.abs(d)) > limit:
            continue
        u, sv, _ = np.linalg.svd(mat)
        if sv[-1] < 0.1:
            continue
        for row in u[:, 3:].T:
            rows.extend([len(rhs)] * len(ix))
            cols.extend(ix.tolist())
            coeff.extend((row * scale[ix]).tolist())
            rhs.append(float(row @ d))
    if not rhs:
        return 0
    system = csr_matrix((coeff, (rows, cols)), shape=(len(rhs), n))
    step = lsmr(system, np.asarray(rhs, dtype=np.float64), damp=0.005, atol=1e-10, btol=1e-10, maxiter=300)[0] * scale
    moved = 0
    for i in np.flatnonzero(np.abs(step) > 1e-9):
        r = seg.regions[int(i)]
        if abs(float(step[i])) > limit:
            continue
        pts = seg.vertices[np.unique(seg.faces[r.face_indices])]
        origin = origins[i] + float(step[i]) * normals[i]
        if float(np.max(np.abs((pts - origin) @ normals[i]))) <= min(0.0035, seg.fit_budget_mm):
            r.params = dict(r.params, origin=origin.tolist())
            moved += 1
    return moved


def _fit_corner_planes(seg: Any) -> int:
    regs = seg.regions
    n = len(regs)
    if n < 4:
        return 0
    codes = np.unique(seg.faces.ravel().astype(np.int64) * n + np.repeat(seg.face_region_ids, 3))
    vid, rid = np.divmod(codes, n)
    counts = np.bincount(vid, minlength=len(seg.vertices))
    ptr = np.cumsum(counts)
    movable = np.array([r.kind == "plane" and r.face_count <= 8 for r in regs])
    torus = np.array([r.kind == "torus" for r in regs])
    rim = np.zeros(len(counts), dtype=bool)
    rim[vid[torus[rid]]] = True
    movable[rid[rim[vid]]] = False
    limit = 0.015 * seg.fit_budget_mm
    basis: dict[int, np.ndarray] = {}
    for i in np.flatnonzero(movable):
        r = regs[int(i)]
        pts = seg.vertices[np.unique(seg.faces[r.face_indices])]
        o = np.asarray(r.params["origin"], dtype=np.float64)
        normal = np.asarray(r.params["normal"], dtype=np.float64)
        q = pts - o
        if float(np.max(np.abs(q @ normal))) > limit:
            continue
        radius = max(float(np.linalg.norm(q, axis=1).max()), seg.tolerance_mm)
        t = np.cross(normal, np.eye(3)[int(np.argmin(np.abs(normal)))])
        t /= max(float(np.linalg.norm(t)), 1e-15)
        basis[int(i)] = np.array([t, np.cross(normal, t)], dtype=np.float64) / radius
    rows: list[int] = []
    cols: list[int] = []
    coeff: list[float] = []
    rhs: list[float] = []
    for v in np.flatnonzero(counts >= 4):
        ix = rid[ptr[v] - counts[v] : ptr[v]]
        if not any(int(i) in basis for i in ix) or any(regs[int(i)].kind == "retained_facet" for i in ix):
            continue
        x = seg.vertices[v]
        d = np.array([signed_distance_points(regs[int(i)].kind, regs[int(i)].params, x) for i in ix], dtype=np.float64)
        if float(np.max(np.abs(d))) > limit:
            continue
        mat = np.array([surface_normals(regs[int(i)].kind, regs[int(i)].params, x) for i in ix], dtype=np.float64)
        u, sv, _ = np.linalg.svd(mat)
        if sv[-1] < 0.1:
            continue
        for row in u[:, 3:].T:
            for i_raw, w in zip(ix, row):
                i = int(i_raw)
                if i not in basis:
                    continue
                rows.extend([len(rhs)] * 3)
                cols.extend([3 * i, 3 * i + 1, 3 * i + 2])
                coeff.extend((w * np.r_[1.0, basis[i] @ (x - np.asarray(regs[i].params["origin"], dtype=np.float64))]).tolist())
            rhs.append(float(row @ d))
    if not rhs:
        return 0
    system = csr_matrix((coeff, (rows, cols)), shape=(len(rhs), 3 * n))
    step = lsmr(system, np.asarray(rhs, dtype=np.float64), damp=0.005, atol=1e-10, btol=1e-10, maxiter=300)[0].reshape(n, 3)
    moved = 0
    for i, frame in basis.items():
        if not (1e-9 < float(np.linalg.norm(step[i])) <= limit):
            continue
        r = regs[i]
        n0 = np.asarray(r.params["normal"], dtype=np.float64)
        tilt = step[i, 1:] @ frame
        if float(np.linalg.norm(tilt)) > 0.001:
            continue
        normal = n0 - tilt
        origin = np.asarray(r.params["origin"], dtype=np.float64) + step[i, 0] * n0
        params = dict(r.params, normal=(normal / np.linalg.norm(normal)).tolist(), origin=origin.tolist())
        fit = evaluate_primitive("plane", params, seg.vertices[seg.faces[r.face_indices]])
        if fit.max_vertex_error_mm <= 2.0 * limit and fit.max_normal_error_deg <= 5.0 and fit.mean_normal_error_deg <= 2.5:
            r.params = params
            moved += 1
    return moved


def _balance_cylinder_chords(seg: Any) -> int:
    limit = min(seg.fit_budget_mm, (seg.metadata or {}).get("vertex_budget_mm", 0.0038))
    neighbors: dict[int, list[tuple[str, float]]] = {}
    for a in seg.adjacencies:
        for i, j in ((a.region_a, a.region_b), (a.region_b, a.region_a)):
            if seg.regions[i].kind == "cylinder":
                neighbors.setdefault(i, []).append((seg.regions[j].kind, a.mean_dihedral_deg))
    moved = 0
    for i, seams in neighbors.items():
        r = seg.regions[i]
        planar = all(k == "plane" for k, _ in seams)
        crossing = any(k == "sphere" for k, _ in seams) and all(k == "plane" or 30.0 <= ang <= 150.0 for k, ang in seams)
        if not (planar or crossing) or r.max_interior_error_mm <= 0.95 * seg.fit_budget_mm:
            continue
        tri = seg.vertices[seg.faces[r.face_indices]]
        fit = evaluate_primitive(r.kind, r.params, tri)
        if fit.max_interior_error_mm <= seg.fit_budget_mm or fit.max_vertex_error_mm >= limit:
            continue
        target = (0.995 if planar else 0.92) * seg.fit_budget_mm
        shift = fit.max_interior_error_mm - target
        params = dict(r.params, radius=float(r.params["radius"]) - shift)
        if not validate_updated_param(r.kind, params):
            continue
        trial = evaluate_primitive(r.kind, params, tri)
        if (
            trial.max_interior_error_mm <= seg.fit_budget_mm
            and trial.max_vertex_error_mm <= limit
            and trial.mean_normal_error_deg <= 3.0
            and trial.max_normal_error_deg <= 28.0
        ):
            r.params = params
            moved += 1
    return moved


def _limit_plane_corner_travel(seg: Any) -> int:
    if not len(seg.faces):
        return 0
    flat = seg.faces.ravel()
    degree = np.bincount(flat, minlength=len(seg.vertices))
    vids = np.flatnonzero(degree == 3)
    if not len(vids):
        return 0
    rows = np.cumsum(degree)[vids, None] - np.arange(1, 4)
    owners = seg.face_region_ids[np.argsort(flat)[rows] // 3]
    planar = np.array([r.kind == "plane" for r in seg.regions])
    cyl = np.array([r.kind == "cylinder" for r in seg.regions])
    mixed = (planar[owners].sum(axis=1) == 2) & cyl[owners].any(axis=1)
    ok = (planar[owners].all(axis=1) | mixed) & (np.diff(np.sort(owners, axis=1), axis=1) > 0).all(axis=1)
    if not ok.any():
        return 0
    vids, owners = vids[ok], owners[ok]
    normals = np.asarray([r.params.get("normal", [0.0, 0.0, 0.0]) for r in seg.regions], dtype=np.float64)[owners]
    for row, col in zip(*np.nonzero(cyl[owners])):
        r = seg.regions[int(owners[row, col])]
        normals[row, col] = surface_normals(r.kind, r.params, seg.vertices[vids[row]])
    opposed = np.sum(normals * np.roll(normals, 1, axis=1), axis=2).min(axis=1)
    tol = seg.tolerance_mm
    limit = min(0.0035, seg.fit_budget_mm, (seg.metadata or {}).get("vertex_budget_mm", 0.0038))
    held: set[int] = set()
    count = 0
    for v, ids in zip(vids[opposed < -0.96], owners[opposed < -0.96]):
        if held.intersection(ids.tolist()):
            continue
        regs = [seg.regions[int(i)] for i in ids]
        x = seg.vertices[v]
        n = np.array([surface_normals(r.kind, r.params, x) for r in regs], dtype=np.float64)
        o = np.array([r.params["origin"] for r in regs], dtype=np.float64)
        d = np.sum(n * (x - o), axis=1)
        curved = np.flatnonzero(cyl[ids])
        if len(curved):
            k = int(curved[0])
            d[k] = float(signed_distance_points("cylinder", regs[k].params, x))
            if regs[k].face_count < 32 or abs(d[k]) > 0.025 * tol:
                continue
        if abs(float(np.linalg.det(n))) < 0.01 or float(np.max(np.abs(d))) < (0.04 if len(curved) else 0.05) * tol:
            continue
        delta = np.linalg.solve(n, -d)
        if float(np.linalg.norm(delta)) < (0.50 if len(curved) else 0.70) * tol:
            continue
        for j in np.argsort(np.abs(d)):
            r = regs[int(j)]
            if r.kind != "plane" or r.face_count > 8 or float(np.min(n @ n[j])) >= -0.96:
                continue
            fix = np.arange(3) != j
            target = x + np.linalg.lstsq(n[fix], -d[fix], rcond=None)[0]
            if len(curved):
                if (
                    float(n[k] @ n[j]) >= -0.98
                    or min(regs[int(i)].face_count for i in np.flatnonzero(fix)) < 32
                    or float(np.linalg.norm(target - x)) > 0.05 * tol
                    or abs(float(signed_distance_points("cylinder", regs[k].params, target))) > 1e-6
                ):
                    continue
            else:
                target = 0.5 * (target + x + delta)
            nodes = np.unique(seg.faces[r.face_indices])
            support = seg.vertices[nodes]
            anchor = support[int(np.argmax(np.linalg.norm(support - x, axis=1)))]
            pivot = anchor - float((anchor - o[j]) @ n[j]) * n[j]
            ray = target - pivot
            new_n = n[j] - float(ray @ n[j]) * ray / max(float(ray @ ray), 1e-15)
            norm = float(np.linalg.norm(new_n))
            if norm < 0.99999:
                continue
            params = {"normal": (new_n / norm).tolist(), "origin": pivot.tolist()}
            fit = evaluate_primitive("plane", params, seg.vertices[seg.faces[r.face_indices]])
            if (
                not validate_updated_param("plane", params)
                or fit.max_interior_error_mm > limit
                or fit.max_normal_error_deg > 5.0
                or fit.mean_normal_error_deg > 2.5
                or float(np.linalg.norm(target - x)) > 0.5 * tol
            ):
                continue
            r.params = params
            held.update(ids.tolist())
            count += 1
            break
    return count


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def refine_segmentation_cpu(seg: Any, *, max_iter: int = 60) -> tuple[Any, dict[str, Any]]:
    """Run pure-CPU DiffGlobFit v2 FP64 L-BFGS-B + seam polishers on a SegmentationResult.

    Returns `(seg_opt, audit)` without mutating the input `seg`.
    """
    t0 = time.perf_counter()
    verts = np.asarray(seg.vertices, dtype=np.float64)
    faces = np.asarray(seg.faces, dtype=np.int32)

    active = [r for r in seg.regions if r.kind in SUPPORTED_KINDS and r.face_indices is not None and len(r.face_indices) > 0]
    if not active:
        return copy.deepcopy(seg), {"regions_total": 0, "regions_improved_accepted": 0, "regions_reverted": 0, "wall_s": 0.0}

    rid_to_local = {int(r.region_id): i for i, r in enumerate(active)}
    n_reg = len(active)

    # Identify exact boundary & 3+ junction vertices per region
    v_to_regs: dict[int, set[int]] = {}
    reg_bverts: dict[int, set[int]] = {i: set() for i in range(n_reg)}
    for a in getattr(seg, "adjacencies", []) or []:
        la = rid_to_local.get(int(a.region_a))
        lb = rid_to_local.get(int(a.region_b))
        vids = [int(v) for ch in getattr(a, "vertex_chains", []) for v in ch]
        for vv in vids:
            if la is not None:
                reg_bverts[la].add(vv)
                v_to_regs.setdefault(vv, set()).add(la)
            if lb is not None:
                reg_bverts[lb].add(vv)
                v_to_regs.setdefault(vv, set()).add(lb)

    # Compute per-kind boundary vertex counts so decoupled L-BFGS matches joint mean scaling identically
    kind_bnd_totals: dict[str, int] = {k: 0 for k in SUPPORTED_KINDS}
    for i, r in enumerate(active):
        kind_bnd_totals[r.kind] += len(reg_bverts[i])

    updated: dict[str, dict[str, Any]] = {}
    improved = 0
    reverted = 0
    before_b_all: list[np.ndarray] = []
    after_b_all: list[np.ndarray] = []

    for i, r in enumerate(active):
        uv = np.unique(faces[r.face_indices])
        if len(uv) == 0:
            continue
        pts_full = verts[uv]
        cent = pts_full.mean(axis=0)
        d0_full = np.abs(signed_distance_points(r.kind, r.params, pts_full))
        orig_max_err = float(d0_full.max())

        pts_i = pts_full[:: max(1, len(pts_full) // 160)]
        w_i = np.full(len(pts_i), 1.0 / max(1, len(pts_i)), dtype=np.float64)

        bv = sorted(reg_bverts[i])
        if bv:
            pts_b = verts[bv]
            w_b = np.array([6.0 if len(v_to_regs[v]) >= 3 else 2.0 for v in bv], dtype=np.float64)
            db_old_arr = np.abs(signed_distance_points(r.kind, r.params, pts_b))
            before_b_all.append(db_old_arr)
        else:
            pts_b = None
            w_b = None
            db_old_arr = None

        theta0, bounds, aux = _pack_region(r.kind, r.params, cent)
        theta_opt = _optimize_single_region(
            r.kind,
            theta0,
            bounds,
            aux,
            pts_i,
            w_i,
            pts_b,
            w_b,
            kind_bnd_totals[r.kind],
            max_iter=max_iter,
        )
        cand_params = _unpack_region(r.kind, theta_opt, aux)

        # Strict per-region full-vertex rollback guard
        keep = validate_updated_param(r.kind, cand_params)
        if keep:
            d_new_full = np.abs(signed_distance_points(r.kind, cand_params, pts_full))
            new_max = float(d_new_full.max())
            keep = bool(np.isfinite(new_max) and new_max <= min(0.0095, orig_max_err + 0.0010))
        if keep and pts_b is not None and db_old_arr is not None:
            db_new_arr = np.abs(signed_distance_points(r.kind, cand_params, pts_b))
            db_new_rms = float(np.sqrt(np.mean(db_new_arr * db_new_arr)))
            db_old_rms = float(np.sqrt(np.mean(db_old_arr * db_old_arr)))
            if db_new_rms >= db_old_rms - 1e-9:
                keep = False
            else:
                after_b_all.append(db_new_arr)
        elif pts_b is not None and db_old_arr is not None:
            after_b_all.append(db_old_arr)

        if keep:
            updated[str(r.region_id)] = cand_params
            improved += 1
        else:
            reverted += 1

    seg_opt = copy.deepcopy(seg)
    protected = _coupled_torus_guard(seg, updated)
    accepted = 0
    protected_count = 0
    accepted_rids: list[int] = []
    reverted_rids: list[int] = []
    for r in seg_opt.regions:
        key = str(r.region_id)
        if key not in updated:
            if r.kind in SUPPORTED_KINDS:
                reverted_rids.append(int(r.region_id))
            continue
        if r.region_id in protected:
            protected_count += 1
            reverted_rids.append(int(r.region_id))
            continue
        r.params = updated[key]
        accepted += 1
        accepted_rids.append(int(r.region_id))

    plane_corner_limits = _limit_plane_corner_travel(seg_opt)
    fillet_tangencies = _close_fillet_seams(seg_opt)
    star_offsets = _close_planar_stars(seg_opt)
    guard = (seg.metadata or {}).get("normal_guard", {})
    at_risk = guard.get("selected") == "injected" and guard.get("original_tori", 0) < guard.get("injected_tori", 0)
    if plane_corner_limits or at_risk:
        balanced_chords = 0
        corner_tilts = 0
    else:
        balanced_chords = _balance_cylinder_chords(seg_opt)
        corner_tilts = _fit_corner_planes(seg_opt)

    def _bnd_summary(arrs: list[np.ndarray]) -> dict[str, float]:
        if not arrs:
            return {"rms_mm": 0.0, "max_mm": 0.0}
        cat = np.concatenate(arrs)
        return {
            "rms_mm": round(float(np.sqrt(np.mean(cat * cat))), 7),
            "max_mm": round(float(cat.max()), 7),
        }

    audit = {
        "device": "cpu_scipy_lbfgsb",
        "regions_total": n_reg,
        "regions_improved_accepted": improved,
        "params_accepted_after_validation": accepted,
        "regions_reverted": reverted,
        "params_held_at_torus_seams": protected_count,
        "plane_corner_limits": plane_corner_limits,
        "fillet_tangencies": fillet_tangencies,
        "star_offsets": star_offsets,
        "balanced_chords": balanced_chords,
        "corner_tilts": corner_tilts,
        "before_bnd": _bnd_summary(before_b_all),
        "after_bnd": _bnd_summary(after_b_all),
        "accepted_region_ids": accepted_rids,
        "reverted_region_ids": reverted_rids,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    return seg_opt, audit
