# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Coaxial Narrow-Arc Cone Pass (`seg_coaxial_narrow_arc_cone`)
============================================================
SO(3)-invariant, scale-invariant Stage 1 `SegAtomicPass` (pure NumPy/SciPy) that
prevents narrow-arc coaxial chamfer/bevel cones from being shredded into small
planar strips or drifted off-axis partial cones.

Root cause addressed:
  On narrow azimuthal arcs (~10..40 deg) of a coaxial cone (e.g., 45 deg chamfer
  cones on symmetric lugs/bosses), general 6-DOF unconstrained `fit_cone` suffers
  severe ill-conditioning:
    1. Centered-normal covariance and Plucker Schur-complement axes become noisy
       or completely degenerate (often drifting 30..45 deg off the true axis).
    2. Even with an accurate axis hint, the 4x4 linear initializer using chordal
       face centroids & normals trades off radial offset `(ox, oy)` against radius
       `rho0`, pulling the cone apex far off the revolution axis.
    3. Subsequent 6-DOF LM refinement stalls in that shifted local minimum whose
       one-sided vertex residual exceeds `vertex_budget_mm`, pushing the clean CC
       into VSA decomposition where it gets shredded into 3..8-triangle fake
       planes and drifted partial cones.

Mathematical fix:
  1. Extract consensus coaxial revolution axis lines `(p_rev, a_rev)` purely from
     already-solved analytic cylinders/cones/tori in `ctx.patches` (using
     area-weighted rank-1 axis tensor eigendecomposition and closest-point line
     projections relative to the mesh centroid — 100% SO(3) & scale invariant).
  2. For each unresolved smooth CC in `ctx.remaining_ccs` whose face normals
     exhibit constant axial projection `n . a_rev` and genuine radial curvature
     spread, reduce the 6-DOF cone fit to an exact, well-conditioned 2-DOF
     meridian line fit `r = m * z + b` in coaxial `(z, r)` coordinates:
       - L2 closed-form OLS fit
       - Normal-guided meridian slope + exact L_inf offset centering
       - Exact 2D L_inf (Chebyshev) minimax line fit via HiGHS LP
     Evaluate strictly with `evaluate_primitive("cone", ...)` and
     `_passes_strict(...)`, computing `outward` orientation directly from face
     normals.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linprog

from .base import SegPassContext


def _unit(v: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if not np.isfinite(n) or n < 1e-12:
        return None
    return arr / n


def _closest_point_on_line(p_line: np.ndarray, a_line: np.ndarray, p_ref: np.ndarray) -> np.ndarray:
    """Return the point on line `(p_line, a_line)` closest to `p_ref`."""
    d = p_line - p_ref
    return p_ref + (d - float(np.dot(d, a_line)) * a_line)


def extract_coaxial_axis_lines(
    feat: Any,
    patches: list[Any],
    cfg: Any,
    max_clusters: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract dominant consensus coaxial revolution axis lines `(p_rev, a_rev)`.

    Returns up to `max_clusters` `(point_on_axis, unit_axis)` pairs ordered by
    total supporting surface area descending. 100% SO(3)- and scale-invariant.
    """
    if len(patches) < 2:
        return []

    v_arr = feat.vertices
    bbox_min = v_arr.min(axis=0)
    bbox_max = v_arr.max(axis=0)
    bbox_diag = float(np.linalg.norm(bbox_max - bbox_min))
    if bbox_diag <= 1e-9:
        return []
    c_mesh = 0.5 * (bbox_min + bbox_max)

    # Collect valid solved analytic surfaces of revolution
    records: list[dict[str, Any]] = []
    for p in patches:
        kind = str(getattr(p, "kind", ""))
        if kind not in ("cylinder", "cone", "torus"):
            continue
        params = getattr(p, "params", None) or {}
        if "axis" not in params:
            continue
        if len(p.faces) < cfg.min_curved_faces:
            continue
        ax = _unit(params["axis"])
        if ax is None:
            continue
        pt_raw = params.get("origin", params.get("apex", params.get("center")))
        if pt_raw is None:
            continue
        pt = np.asarray(pt_raw, dtype=np.float64)
        if not np.all(np.isfinite(pt)):
            continue
        area = float(feat.face_areas[p.faces].sum())
        if area <= 1e-12:
            continue
        q_ref = _closest_point_on_line(pt, ax, c_mesh)
        d_anchor = float(np.linalg.norm(pt - c_mesh))
        # Downweight shallow cones whose apex lies far from the part when refining line center
        if kind == "cone":
            ha = float(params.get("half_angle", 0.0))
            sin_ha = math.sin(max(ha, 0.0))
            pos_w = area * (sin_ha * sin_ha) if d_anchor <= 2.5 * bbox_diag else 0.0
        else:
            pos_w = area if d_anchor <= 2.5 * bbox_diag else 0.0
        records.append(
            {
                "kind": kind,
                "axis": ax,
                "q_ref": q_ref,
                "area": area,
                "pos_w": pos_w,
                "face_count": len(p.faces),
                "d_anchor": d_anchor,
            }
        )

    if len(records) < 2:
        return []

    # Deterministic pose- & shuffle-invariant ordering
    records.sort(key=lambda r: (-r["area"], -r["face_count"]))

    cos_tol = math.cos(math.radians(1.0))
    dist_tol = max(0.0015 * bbox_diag, 5.0 * float(cfg.fit_budget_mm))

    clusters: list[list[dict[str, Any]]] = []
    anchors: list[tuple[np.ndarray, np.ndarray]] = []  # (q_anchor, a_anchor)

    for rec in records:
        ax = rec["axis"]
        q = rec["q_ref"]
        placed = False
        for cid, (qa, aa) in enumerate(anchors):
            if abs(float(np.dot(ax, aa))) < cos_tol:
                continue
            dq = q - qa
            d_perp = float(np.linalg.norm(dq - float(np.dot(dq, aa)) * aa))
            if d_perp <= dist_tol:
                clusters[cid].append(rec)
                placed = True
                break
        if not placed:
            clusters.append([rec])
            anchors.append((q, ax))

    high_support_min_faces = max(32, 2 * int(cfg.min_curved_faces))
    out: list[tuple[float, int, np.ndarray, np.ndarray]] = []

    for members in clusters:
        if len(members) < 2:
            continue
        tot_area = float(sum(m["area"] for m in members))
        tot_faces = int(sum(m["face_count"] for m in members))

        # Prefer high-support well-conditioned members so narrow-arc strips cannot drift the axis
        core = [m for m in members if m["face_count"] >= high_support_min_faces and m["pos_w"] > 0.0]
        if not core:
            core = [m for m in members if m["pos_w"] > 0.0]
        if not core:
            core = members

        # Exact sign-invariant, SO(3)-equivariant consensus axis via weighted rank-1 tensor
        w_sum = float(sum(m["pos_w"] if m["pos_w"] > 0.0 else m["area"] for m in core))
        if w_sum <= 1e-12:
            continue
        T = np.zeros((3, 3), dtype=np.float64)
        for m in core:
            wm = (m["pos_w"] if m["pos_w"] > 0.0 else m["area"]) / w_sum
            a = m["axis"]
            T += wm * np.outer(a, a)
        _, evecs = np.linalg.eigh(T)
        a_rev = _unit(evecs[:, 2])
        if a_rev is None:
            continue

        # Re-verify member axes agree tightly before computing consensus line point
        tight_core = [m for m in core if abs(float(np.dot(m["axis"], a_rev))) >= cos_tol]
        if not tight_core:
            continue
        pw_sum = float(sum(m["pos_w"] if m["pos_w"] > 0.0 else m["area"] for m in tight_core))
        q_acc = np.zeros(3, dtype=np.float64)
        for m in tight_core:
            wm = (m["pos_w"] if m["pos_w"] > 0.0 else m["area"]) / pw_sum
            q_acc += wm * _closest_point_on_line(m["q_ref"], a_rev, c_mesh)
        out.append((tot_area, tot_faces, q_acc, a_rev))

    out.sort(key=lambda item: (-item[0], -item[1]))
    return [(p_rev, a_rev) for _, _, p_rev, a_rev in out[:max_clusters]]


def _coaxial_cone_from_line(
    m: float,
    b: float,
    p_rev: np.ndarray,
    a_rev: np.ndarray,
    verts: np.ndarray,
    tris: np.ndarray,
    fn: np.ndarray,
    fc: np.ndarray,
    fa: np.ndarray,
    min_alpha: float,
    max_alpha: float,
) -> Any | None:
    """Build and evaluate a coaxial `cone` primitive from meridian line `r = m*z + b`."""
    from ..geometry import evaluate_primitive

    if not np.isfinite(m) or not np.isfinite(b) or abs(m) < 1e-5:
        return None
    half_angle = math.atan(abs(m))
    if not (min_alpha <= half_angle <= max_alpha):
        return None

    ax = a_rev if m > 0.0 else -a_rev
    z_apex = -b / m
    apex = p_rev + z_apex * a_rev
    if not np.all(np.isfinite(apex)):
        return None

    # Positive nappe guard: every vertex must lie on or above apex along ax
    z_all = (verts - apex[None, :]) @ ax
    if float(z_all.min()) < -1e-2:
        return None

    # Determine outward sign strictly from face normals vs positive cone normal
    qc = fc - apex[None, :]
    perp_c = qc - (qc @ ax)[:, None] * ax[None, :]
    ln = np.linalg.norm(perp_c, axis=1, keepdims=True)
    er_c = perp_c / np.where(ln > 1e-12, ln, 1.0)
    n_pos = math.cos(half_angle) * er_c - math.sin(half_angle) * ax[None, :]
    outward = bool(float(np.sum(fa * np.einsum("ij,ij->i", fn, n_pos))) >= 0.0)

    params = {
        "apex": apex.tolist(),
        "axis": ax.tolist(),
        "half_angle": float(half_angle),
        "outward": outward,
    }
    return evaluate_primitive("cone", params, tris, fn, fc, fa)


def fit_coaxial_cone(
    feat: Any,
    f_idx: np.ndarray,
    p_rev: np.ndarray,
    a_rev: np.ndarray,
    cfg: Any,
    bbox_diag: float,
    min_half_angle_deg: float = 0.5,
    max_half_angle_deg: float = 85.0,
) -> Any | None:
    """Exact 2-DOF coaxial cone fit around `(p_rev, a_rev)` with L_inf minimax refinement.

    Returns a strict-passing `FitResult(kind="cone")` or `None`.
    """
    from ..segmenter import _passes_strict

    if len(f_idx) < cfg.min_curved_faces:
        return None

    fn = feat.face_normals[f_idx]
    fa = feat.face_areas[f_idx]
    w_sum = float(fa.sum())
    if w_sum <= 1e-12:
        return None

    # 1. Fast constant axial normal slope check: n . a_rev = +/- sin(half_angle)
    nz = fn @ a_rev
    min_alpha = math.radians(min_half_angle_deg)
    max_alpha = math.radians(max_half_angle_deg)
    nz_mean = float(np.sum(fa * nz) / w_sum)
    abs_nz_mean = abs(nz_mean)
    if not (math.sin(min_alpha) <= abs_nz_mean <= math.sin(max_alpha)):
        return None
    nz_var = float(np.sum(fa * (nz - nz_mean) ** 2) / w_sum)
    if math.sqrt(max(nz_var, 0.0)) > 0.08:
        return None
    if float(nz.max() - nz.min()) > 0.25:
        return None

    # 2. Map unique vertices to exact SO(3)-invariant coaxial `(z, r)` coordinates
    uv = np.unique(feat.faces[f_idx])
    if len(uv) < 6:
        return None
    verts = feat.vertices[uv]
    q = verts - p_rev[None, :]
    z = q @ a_rev
    perp = q - z[:, None] * a_rev[None, :]
    r = np.linalg.norm(perp, axis=1)

    scale_eps = 1e-4 * max(bbox_diag, 1.0)
    if float(r.min()) <= 1e-4:
        return None
    if float(z.max() - z.min()) <= scale_eps or float(r.max() - r.min()) <= scale_eps:
        return None

    # 3. Require genuine azimuthal radial spread (rejects flat tilted planes with constant n.a)
    er = perp / np.maximum(r, 1e-12)[:, None]
    er_mean = er.mean(axis=0)
    if float(np.linalg.norm(er_mean)) > math.cos(math.radians(1.0)):
        return None

    # 4. Closed-form 2-DOF L2 line fit r = m*z + b (mean-centered z for conditioning)
    z0 = float(np.mean(z))
    dz = z - z0
    denom = float(np.dot(dz, dz))
    if denom <= 1e-12:
        return None
    r0 = float(np.mean(r))
    m_l2 = float(np.dot(dz, r - r0) / denom)
    b_l2 = r0 - m_l2 * z0
    if abs(m_l2) < math.tan(min_alpha):
        return None

    # Quick pre-screen: perpendicular distance residual must be close to strict budget
    res_l2 = np.abs(r - (m_l2 * z + b_l2)) * math.cos(math.atan(abs(m_l2)))
    v_lim = min(float(cfg.fit_budget_mm), float(cfg.vertex_budget_mm))
    if float(res_l2.max()) > 2.5 * v_lim:
        return None

    tris = feat.triangles[f_idx]
    fc = feat.face_centroids[f_idx]

    # Candidate 1: L2 closed-form coaxial line
    line_cands: list[tuple[float, float]] = [(m_l2, b_l2)]

    # Candidate 2: Normal-guided slope + exact L_inf offset centering
    sgn_m = 1.0 if m_l2 >= 0.0 else -1.0
    ha_n = math.asin(min(max(abs_nz_mean, 1e-5), 0.9999))
    m_ng = sgn_m * math.tan(ha_n)
    d_ng = r - m_ng * z
    b_ng = 0.5 * (float(d_ng.min()) + float(d_ng.max()))
    line_cands.append((m_ng, b_ng))

    # Candidate 3: Exact 2D L_inf (Chebyshev) minimax line via HiGHS LP (tiny 3-var problem)
    if len(uv) <= 2000:
        n_v = len(dz)
        c_lp = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ones = np.ones(n_v, dtype=np.float64)
        A_ub = np.vstack(
            [
                np.column_stack([-dz, -ones, -ones]),
                np.column_stack([dz, ones, -ones]),
            ]
        )
        b_ub = np.concatenate([-r, r])
        try:
            lp = linprog(
                c_lp,
                A_ub=A_ub,
                b_ub=b_ub,
                bounds=[(None, None), (None, None), (0.0, None)],
                method="highs",
            )
            if lp.success and lp.x is not None and np.all(np.isfinite(lp.x)):
                m_ch = float(lp.x[0])
                b_ch = float(lp.x[1]) - m_ch * z0
                line_cands.append((m_ch, b_ch))
        except Exception:
            pass

    best_fit = None
    best_key: tuple[float, float] | None = None
    for m_c, b_c in line_cands:
        ev = _coaxial_cone_from_line(
            m_c, b_c, p_rev, a_rev, verts, tris, fn, fc, fa, min_alpha, max_alpha
        )
        if ev is not None and _passes_strict(ev, cfg):
            key = (float(ev.max_vertex_error_mm), float(ev.rms_error_mm))
            if best_key is None or key < best_key:
                best_key = key
                best_fit = ev

    if best_fit is None:
        return None

    # Anti-overfit guard: never steal a strictly planar patch
    from ..geometry import fit_plane

    pl = fit_plane(tris, fn, fc, fa, irls=False)
    if _passes_strict(pl, cfg):
        return None

    # Anti-pseudo-cone guard: for ultra-shallow half-angles (< 0.75 deg), reject if a coaxial cylinder passes
    if math.degrees(float(best_fit.params["half_angle"])) < 0.75:
        from ..geometry import evaluate_primitive

        r_mid = 0.5 * (float(r.min()) + float(r.max()))
        qc_c = fc - p_rev[None, :]
        perp_c = qc_c - (qc_c @ a_rev)[:, None] * a_rev[None, :]
        out_cyl = bool(
            float(np.sum(fa * np.einsum("ij,ij->i", fn, perp_c))) >= 0.0
        )
        ev_cyl = evaluate_primitive(
            "cylinder",
            {"origin": p_rev.tolist(), "axis": a_rev.tolist(), "radius": r_mid, "outward": out_cyl},
            tris,
            fn,
            fc,
            fa,
        )
        if ev_cyl is not None and _passes_strict(ev_cyl, cfg):
            return ev_cyl

    return best_fit


class CoaxialNarrowArcConePass:
    """Resolve narrow-arc coaxial chamfer/bevel cones before composite VSA shreds them."""

    name = "seg_coaxial_narrow_arc_cone"
    category = "seg_coaxial_cone"
    phase = "pre_decompose"
    version = "1.0.0"
    priority = 30
    target_features = ("seg_has_smooth_curved", "seg_has_ruled_strips")

    def guard(self, ctx: SegPassContext) -> bool:
        if not ctx.remaining_ccs:
            return False
        n_ax = sum(
            1
            for p in ctx.patches
            if getattr(p, "kind", "") in ("cylinder", "cone", "torus")
            and "axis" in (getattr(p, "params", None) or {})
        )
        return n_ax >= 2

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _ProxyPatch

        feat = ctx.feat
        cfg = ctx.cfg
        axis_lines = extract_coaxial_axis_lines(feat, ctx.patches, cfg)
        if not axis_lines:
            return {"applied": 0, "notes": "no consensus coaxial revolution axis found"}

        bbox_diag = float(np.linalg.norm(feat.vertices.max(axis=0) - feat.vertices.min(axis=0)))
        whole_fits = ctx.metadata.get("whole_fits") or {}
        next_remaining: list[np.ndarray] = []
        next_whole_fits: dict[int, Any] = {}
        solved = 0

        for idx, cc_faces in enumerate(ctx.remaining_ccs):
            if len(cc_faces) < cfg.min_curved_faces:
                next_whole_fits[len(next_remaining)] = whole_fits.get(idx)
                next_remaining.append(cc_faces)
                continue

            best_fit = None
            best_key: tuple[float, float] | None = None
            for p_rev, a_rev in axis_lines:
                cand = fit_coaxial_cone(feat, cc_faces, p_rev, a_rev, cfg, bbox_diag)
                if cand is not None:
                    key = (float(cand.max_vertex_error_mm), float(cand.rms_error_mm))
                    if best_key is None or key < best_key:
                        best_key = key
                        best_fit = cand

            if best_fit is not None:
                ctx.patches.append(
                    _ProxyPatch(
                        faces=cc_faces,
                        kind=best_fit.kind,
                        params=best_fit.params,
                        fit=best_fit,
                    )
                )
                solved += 1
            else:
                next_whole_fits[len(next_remaining)] = whole_fits.get(idx)
                next_remaining.append(cc_faces)

        ctx.remaining_ccs = next_remaining
        ctx.metadata["whole_fits"] = next_whole_fits
        return {
            "applied": solved,
            "notes": f"axis_lines={len(axis_lines)}, coaxial_narrow_arc_cones_recovered={solved}",
        }
