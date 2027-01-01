"""Compact three-triangle pockets and residual two-sided rim fans."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GeomAbs import GeomAbs_Circle

from .base import V2PassContext
from .circle_plane_join_pass import _Join, _arc, _key, _replace
from .planar_compaction_pass import _Disks, _ready, _retile


def _enabled(ctx):
    return (os.environ.get("WAVE6_SLIVER_CLEANUP_V2", "1") != "0"
            and bool(ctx.split_ret_tris and ctx.analytic_faces) and ctx.cfg.enforce_smlib_vise)


def _arc_error(edge, points):
    """Bound the entire old polyline against the conic in both directions."""
    curve = BRepAdaptor_Curve(edge)
    radius = (curve.Circle().Radius() if curve.GetType() == GeomAbs_Circle
              else curve.Ellipse().MajorRadius())
    base = points[-1] - points[0]
    s = (points - points[0]) @ base / (base @ base)
    if np.any(np.diff(s) <= 0):
        return np.inf
    lo, hi = curve.FirstParameter(), curve.LastParameter()
    ts = lo + s * (hi - lo)
    samples = np.array([curve.Value(t).Coord() for t in ts])
    # Piecewise linear interpolation error <= max|C''| * dt^2 / 8.
    # The affine correspondence also extends along every spoke to the apex.
    return float(np.max(np.linalg.norm(points - samples, axis=1))
                 + radius * np.max(np.diff(ts)**2) / 8)


def _fan(ctx, index, unit, t, chain, side):
    """Keep the grazing side intact. Replace only a complete transverse fan."""
    a, b = chain[0], chain[-1]
    m = side[1]
    pieces = ctx.split_ret_subtris[t]
    if (len(pieces) != len(chain) or (a, b) in ctx.chord_cache
            or (a, b) in ctx.absorbed_edges or unit.orig_region_id in ctx.seam_regions
            or any(v not in ctx.v_cache for v in chain + side)
            or any(v < len(ctx.verts) or v in ctx.locked_exact_v or v in ctx.tight_ret_corners
                   for v in chain[1:-1])):
        return None
    # Match directed ears, including the closing triangle across the last
    # spoke. All removed vertices must be private to this subdivision.
    directed = {(u, v): w for x, y, z in pieces for u, v, w in ((x, y, z), (y, z, x), (z, x, y))}
    order = chain if directed.get((a, chain[1])) == m else chain[::-1]
    for x, y in zip(order, order[1:]):
        if (directed.get((x, y)) != m or _key(x, y) not in ctx.chord_cache
                or _key(x, y) in ctx.prot_set):
            return None
    shared, c = (side[0], side[-1]) if side[0] in (a, b) else (side[-1], side[0])
    u, v = (order[0], m) if order[-1] == shared else (m, order[-1])
    if c in chain or m in chain or directed.get((u, v)) != c:
        return None

    def point(v):
        return np.asarray(BRep_Tool.Pnt_s(ctx.v_cache[v]).Coord())

    points = np.array([point(v) for v in chain])
    p, q, apex = points[0], points[-1], point(m)
    # A flat parent already emits one polygon. Test the original plane
    # before considering the section through the fixed, off-plane apex.
    normal = np.cross(q - p, point(c) - p)
    height = abs((apex - p) @ normal)
    if height <= ctx.target_step_prec * np.linalg.norm(normal):
        return None
    alt = ctx.helpers["tri_alt3_s"](p, q, apex)
    tol = ctx.cfg.tolerance_mm
    if alt < max(24 * ctx.target_step_prec, 0.1 * tol):
        return None
    axis = np.cross(q - p, apex - p)
    axis /= np.linalg.norm(axis)
    fan = np.cross(points[:-1] - apex, points[1:] - apex)
    if np.any(fan @ axis <= 0.98 * np.linalg.norm(fan, axis=1)):
        return None
    face = ctx.analytic_faces[index][1]
    limit = min(0.3 * tol, 0.05 * alt, 0.02 * np.linalg.norm(q - p))
    found = _arc(ctx, unit, face, chain, points, axis, limit)
    if found is None:
        return None
    edge, travel = found
    error = _arc_error(edge, points)
    if not error <= min(0.05 * tol, 0.02 * alt):
        return None
    item = _Join(t, [order[0], order[-1], m], chain, travel, arc=edge)
    result = _replace(ctx, unit, face, [item], closing=[[u, v, c]])
    if result is None:
        return False
    ctx.analytic_faces[index] = unit, result[0]
    ctx.retained_faces.extend(result[1])
    ctx.split_ret_tris.remove(t)
    del ctx.split_ret_subtris[t]
    for seq in (chain, side):
        del ctx.curved_subdiv_chains[seq[0], seq[-1]]
    for v in chain[1:-1]:
        ctx.v_cache.pop(v, None)
        ctx.vertex_xyz.pop(v, None)
    ctx.exact_edge_count += 1
    return error


def _clean_fans(ctx):
    indices = {u.unit_id: i for i, (u, _) in enumerate(ctx.analytic_faces)}
    units = {(a, b): u for _, a, b, u, _ in ctx.ret_cands if u.kind == "cylinder"}
    count = rejected = 0
    peak = 0.0
    for t in sorted(ctx.split_ret_tris - ctx.protected_parents):
        tri = ctx.faces[t].tolist()
        sides = [_key(x, y) for x, y in zip(tri, tri[1:] + tri[:1])
                 if _key(x, y) in ctx.curved_subdiv_chains]
        if len(sides) != 2 or not all(key in units for key in sides):
            continue
        for key, other in (sides, sides[::-1]):
            chain, side = (ctx.curved_subdiv_chains[k] for k in (key, other))
            unit = units[key]
            if (len(side) != 3 or unit.unit_id not in indices
                    or not ctx.seam_vertices.isdisjoint(chain + side)):
                continue
            try:
                result = _fan(ctx, indices[unit.unit_id], unit, t, chain, side)
            except (ValueError, RuntimeError):
                result = False
            if result is False:
                rejected += 1
            elif result is not None:
                count += 1
                peak = max(peak, result)
                break
    return count, rejected, peak


class RetainedIslandCleanupPass:
    name = "retained_island_cleanup"
    category = "compaction"
    phase = "post_build_compact"
    priority = 75
    version = "1.1.0"
    target_features = ("has_retained_tri",)

    def guard(self, ctx: V2PassContext) -> bool:
        return _ready(ctx, 0) and (len(ctx.single_tris) >= 3 or _enabled(ctx))

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        # Keep all five original sides. A point on the intersection of
        # two ear planes produces two exact quads and one closing triangle.
        fans, rejected, bound = _clean_fans(ctx) if _enabled(ctx) else (0, 0, 0.0)
        count, peak = 0, 0.0
        if len(ctx.single_tris) >= 3:
            mesh = _Disks(ctx)
            count = _retile(mesh, 3)
            peak = mesh.peak
            rejected += mesh.rejects
        ctx.compaction["retained_pentagon_pockets"] += count
        ctx.compaction["retained_rim_fans"] += fans
        return dict(applied=count + fans, rolled_back=rejected,
                    notes=f"pockets={count}, max_height_mm={peak:.8g}, "
                          f"rim_fans={fans}, arc_bound_mm={bound:.8g}")
