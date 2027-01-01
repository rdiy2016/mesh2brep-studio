"""Preserve smooth torus trims with exact, ordered roots on the fixed support."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from scipy.optimize import linprog

from ..geometry import outward_normals, project_points, signed_distance, solve_junction_point
from .base import V2PassContext
from .corner_prevert_pass import _commit, _fit_planes, _limits, _ready, _samples


def _tangent_ring(tor, fixed, base):
    """For exact axial symmetry the two bracket endpoints have the same sign."""
    kind, p = fixed
    axis = np.asarray(tor["axis"])
    center = np.asarray(tor["center"])
    if kind == "plane":
        if np.linalg.norm(np.cross(axis, p["normal"])) > 1.e-10:
            return None
        z = (p["origin"] - center) @ axis
        radial = base - center - z * axis
        q = center + z * axis + tor["major_radius"] * radial / np.linalg.norm(radial, axis=1)[:, None]
        minor = abs(z)
    else:
        if (np.linalg.norm(np.cross(axis, p["axis"])) > 1.e-10
                or np.linalg.norm(np.cross(axis, p["origin"] - center)) > 1.e-10):
            return None
        q = base - ((base - center) @ axis)[:, None] * axis
        minor = abs(p["radius"] - tor["major_radius"])
    return dict(tor, minor_radius=float(minor)), q


def _bracket_rim(tor, fixed, points, samples, move, fit):
    """Translate the torus and adjust its major radius, keeping its frame fixed.

    Bound the *axial* root displacement, not just normal distance. A small
    normal gap can translate into a large displacement on a shallow seam.
    The LP is only a proposal. Bisect the actual surface on each ruling.
    """
    base = project_points(*fixed, points)
    nt = outward_normals("torus", tor, base)
    nf = outward_normals(*fixed, base)
    dots = np.sum(nt * nf, axis=1)
    if not np.min(dots) >= 0.99:
        return None
    ring = _tangent_ring(tor, fixed, base)
    if ring is not None:
        return ring
    if fixed[0] == "cylinder":
        directions = np.broadcast_to(fixed[1]["axis"], points.shape)
    else:
        directions = nt - dots[:, None] * nf
        lengths = np.linalg.norm(directions, axis=1)
        if np.min(lengths) < 1.e-5:
            return None
        directions /= lengths[:, None]
    slopes = np.sum(nt * directions, axis=1)
    if np.min(np.abs(slopes)) < 0.002 or slopes.min() * slopes.max() <= 0:
        return None
    directions = directions * np.sign(slopes[:, None])
    span = 0.95 * move
    ends = np.vstack((base - span * directions, base + span * directions))
    pts = np.vstack((ends, samples))
    d = signed_distance("torus", tor, pts)
    n = len(points)

    def shifted(x):
        return dict(tor, center=(np.asarray(tor["center"]) + x[:3]).tolist(),
                    major_radius=float(tor["major_radius"] + x[3]))

    jac = np.column_stack([
        (signed_distance("torus", shifted(dx), pts) - d) / 1.e-7
        for dx in 1.e-7 * np.eye(4)
    ])
    # Require a negative and positive endpoint with margin on every ruling.
    # Minimize the maximum change at all source/working samples.
    cap = fit - 2.e-5
    if cap <= 0:
        return None
    delta = jac[2*n:]
    mat = np.vstack((jac[:n], -jac[n:2*n], delta, -delta, delta, -delta))
    obj = np.r_[np.zeros(2*n + 2*len(samples)), -np.ones(2*len(samples))]
    rhs = np.r_[-d[:n] - 4.e-6, d[n:2*n] - 4.e-6,
                cap - d[2*n:], cap + d[2*n:], np.zeros(2*len(samples))]
    step = min(fit, 0.4 * move)
    result = linprog([0.] * 4 + [1.], A_ub=np.column_stack((mat, obj)), b_ub=rhs,
                     bounds=[(-step, step)] * 4 + [(0., 0.3 * fit)], method="highs")
    if not result.success:
        return None
    trial = shifted(result.x)
    values = signed_distance("torus", trial, ends)
    if not (values[:n].max() < 0 < values[n:].min()):
        return None
    lo, hi = np.full(n, -span), np.full(n, span)
    for _ in range(38):
        mid = (lo + hi) / 2
        inside = signed_distance("torus", trial, base + mid[:, None] * directions) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return trial, base + hi[:, None] * directions


def _rescue_rim(ctx, patches, t, other, rim):
    move, fit = _limits(ctx.seg)
    tor = patches[t].params
    fixed = (patches[other].kind, patches[other].params)
    samples = _samples(ctx, t, move)
    if samples is None:
        return False
    verts = ctx.seg.vertices
    result = _bracket_rim(tor, fixed, verts[rim], samples, move, fit)
    if result is None:
        return False
    trial, roots = result
    if not (trial["major_radius"] > trial["minor_radius"] > 0
            and np.max(np.linalg.norm(roots - verts[rim], axis=1)) <= move):
        return False
    xyz = dict(zip(rim, roots))
    # Moving a torus also moves its other trims. Validate every point of
    # the opposite boundary, including both ends of an open contact arc.
    for v in sorted(ctx.region_bverts[t]):
        ids = ctx.v_rids_map[v]
        if len(ids) == 2 and v in xyz:
            continue
        if len(ids) == 1:
            xyz[v] = project_points("torus", trial, verts[v])
            continue
        supports = [(patches[i].kind, trial if i == t else patches[i].params) for i in ids]
        q, err, ok = solve_junction_point(supports, verts[v], max_move_mm=move)
        if not ok or err >= 1.e-10:
            return False
        xyz[v] = q
    return _commit(ctx, patches, {t: trial}, {t: samples}, xyz)


class TorusFilletRescuePass:
    name = "TorusFilletRescuePass"
    category = "surface_fit"
    version = "1.1.0"
    phase = "pre_build_resolve"
    priority = 30
    target_features = ("has_torus", "has_torus_cyl_edge", "has_torus_plane_edge")

    def guard(self, ctx: V2PassContext) -> bool:
        return _ready(ctx, self.name, "has_torus") and any(
            ctx.units[i].kind == "torus" for v in ctx.vert_conflicts for i in ctx.vert_units[v]
        )

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        patches = {u.orig_region_id: u for u in ctx.units}
        counts = Counter(u.orig_region_id for u in ctx.units)
        fitted = set()
        for pair, interior in sorted(ctx.pair_groups.items()):
            bad = len(ctx.vert_conflicts.keys() & set(interior))
            if (pair in ctx.cap_roots or bad < 4 or 2 * bad < len(interior)
                    or ctx.adj_dihedral.get(pair, 90.) > 5.):
                continue
            other, t = sorted(pair, key=lambda i: patches[i].kind)
            if patches[t].kind != "torus" or patches[other].kind not in ("plane", "cylinder"):
                continue
            bv = ctx.region_bverts[t]
            if (counts[t] != 1 or t in fitted or patches[t].hole_loops
                    or not bv.isdisjoint(ctx.rim_seeds)
                    or any(t in k for k in ctx.cap_roots)):
                continue
            # A torus shared by multiple fillets needs a joint fit. An
            # independent update can move the conflict onto the next trim.
            if t in ctx.torus_network or any(
                i != t and patches[i].kind == "torus" for v in bv for i in ctx.v_rids_map[v]
            ):
                continue
            rim = sorted(bv & ctx.region_bverts[other])
            if len(rim) - len(interior) not in (0, 2) or not ctx.retained_verts.isdisjoint(rim):
                continue
            if _rescue_rim(ctx, patches, t, other, rim):
                fitted.add(t)

        planes = _fit_planes(ctx, patches, toroidal=True)
        return {"applied": len(fitted) + planes, "notes": f"rims={len(fitted)}, planes={planes}"}
