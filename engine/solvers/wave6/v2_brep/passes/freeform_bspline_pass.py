# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Optional Freeform B-Spline Surface Fitting Pass (V2AtomicPass).

Activated ONLY when ``BuilderConfig.allow_bspline_freeform=True`` (opt-in toggle).
When disabled (default), zero lines execute and strict zero-B-spline analytic mode
is preserved bit-for-bit.

Algorithm:
1. Collects all non-analytic retained triangles (both unsplit ``ret_work_faces``
   and curved-border ``split_ret_tris``) into a unified conformal mesh.
2. Partitions them into smooth connected components (internal dihedral < 26 deg,
   respecting ``analytic_boundary_edges`` and sharp ``prot_set`` creases).
3. Skips strictly planar patches (left to exact ``gp_Pln`` compaction).
4. Fits a low-degree Bernstein heightfield over a local SVD frame. For
   under-resolved twisted strips, optionally refine with a clamped bicubic
   spline and a bending penalty. For pinched saddle boundaries, cut the
   trim into simple charts on one cross-validated quadratic height graph.
5. Builds the trimmed ``TopoDS_Face`` reusing the EXACT shared ``TopoDS_Edge``s from
   ``chord_cache`` (expanding any ``curved_subdiv_chains`` edges so adjacent analytic
   cylinders/cones stay 100% manifold and watertight!).
6. Transactionally validates ``BRepCheck_Analyzer``, area consistency, and edge
   tolerances; any failing patch rolls back cleanly to standard planar facets.
7. Optionally coalesces smooth shared chord runs into clamped cubics, replacing
   both trims together only after validating both faces and their common edge.
8. With WAVE6_BSPLINE_SADDLE_ABSORB enabled, try complete saddle sheets
   before patch fitting. Verify whole fragments and traceable retained tips.
   WAVE6_BSPLINE_ABSORB_SPURIOUS_CYL additionally tests short open cylinder
   patches for independent saddle curvature. Keep protected cuts and outer trims.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import math
import os
from typing import Any

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.Geom import Geom_BSplineCurve, Geom_BSplineSurface
from OCP.GeomAbs import (
    GeomAbs_BSplineSurface, GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Ellipse, GeomAbs_Line,
    GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus,
)
from OCP.Geom2d import Geom2d_BSplineCurve
from OCP.ShapeFix import ShapeFix_Face
from OCP.TColgp import TColgp_Array1OfPnt, TColgp_Array1OfPnt2d, TColgp_Array2OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Iterator, TopoDS_Wire
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec

from .base import V2PassContext


def _bernstein_1d(t: np.ndarray, deg: int) -> np.ndarray:
    """Evaluate all (deg+1) Bernstein basis polynomials B_i^deg(t) for vector t in [0, 1]."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    omt = 1.0 - t
    out = np.empty((len(t), deg + 1), dtype=np.float64)
    for i in range(deg + 1):
        out[:, i] = math.comb(deg, i) * (t ** i) * (omt ** (deg - i))
    return out


def _tensor_bernstein_basis(u: np.ndarray, v: np.ndarray, deg: int) -> np.ndarray:
    """Evaluate all (deg+1)^2 tensor-product Bernstein basis functions at (u, v)."""
    bu = _bernstein_1d(u, deg)  # (N, d+1)
    bv = _bernstein_1d(v, deg)  # (N, d+1)
    return (bu[:, :, None] * bv[:, None, :]).reshape(len(u), (deg + 1) ** 2)


def _extract_directed_loops(tri_list: list[tuple[int, int, int]]) -> list[list[int]]:
    """Extract ordered boundary vertex loops from an oriented triangle list."""
    dir_edges: set[tuple[int, int]] = set()
    for a, b, c in tri_list:
        for u, v in ((a, b), (b, c), (c, a)):
            if (v, u) in dir_edges:
                dir_edges.remove((v, u))
            else:
                dir_edges.add((u, v))
    if not dir_edges:
        return []
    nxt: dict[int, list[int]] = defaultdict(list)
    for u, v in dir_edges:
        nxt[u].append(v)
    if any(len(vs) != 1 for vs in nxt.values()):
        return []  # Non-manifold boundary pinch
    adj = {u: vs[0] for u, vs in nxt.items()}
    visited: set[int] = set()
    loops: list[list[int]] = []
    for start in sorted(adj.keys()):
        if start in visited:
            continue
        lp: list[int] = []
        cur = start
        while cur not in visited:
            visited.add(cur)
            lp.append(cur)
            cur = adj.get(cur, -1)
            if cur == -1:
                return []
        if cur != start or len(lp) < 3:
            return []
        loops.append(lp)
    return loops


def _expand_loop_with_subdiv(
    loop: list[int],
    curved_subdiv_chains: dict[tuple[int, int], list[int]],
) -> list[int]:
    """Expand any edge (u, v) present in curved_subdiv_chains to match adjacent curved trims."""
    expanded: list[int] = []
    n = len(loop)
    for i in range(n):
        u = loop[i]
        v = loop[(i + 1) % n]
        ek = (u, v) if u < v else (v, u)
        chain = curved_subdiv_chains.get(ek)
        if chain and len(chain) >= 2:
            if chain[0] == u and chain[-1] == v:
                expanded.extend(chain[:-1])
            elif chain[0] == v and chain[-1] == u:
                expanded.extend(reversed(chain[1:]))
            else:
                expanded.append(u)
        else:
            expanded.append(u)
    return expanded


def _smooth_islands(ids, neighbors, normals):
    """Narrow the existing connectivity without ever bridging a protected edge."""
    remaining = set(ids)
    threshold = math.cos(math.radians(8.))
    for seed in ids:
        if seed not in remaining:
            continue
        remaining.remove(seed)
        island = [seed]
        for i in island:
            for j in neighbors[i]:
                if j in remaining and normals[i] @ normals[j] > threshold:
                    remaining.remove(j)
                    island.append(j)
        if len(island) >= 8:
            yield island


def _undo_charts(builder, undo):
    """UpdateEdge/UpdateVertex only raise tolerance. Reset TShapes directly."""
    for surf, edges, vertices in reversed(undo):
        for edge, tol in reversed(edges):
            builder.UpdateEdge(edge, None, surf, TopLoc_Location(), tol)
            edge.TShape().Tolerance(tol)
        for vertex, tol in vertices:
            vertex.TShape().Tolerance(tol)


def _saddle_charts(tris, protected=()):
    """Cut a pinched boundary along mesh edges, never across a triangle.

    At a pinch, two distinct boundary halfedges leave the same vertex.
    Flood the dual graph from their owners. Each child stays connected,
    and all new internal cuts have opposite directed uses in the two trims.
    """
    owners = {}
    adjacent = defaultdict(list)
    for i, (a, b, c) in enumerate(tris):
        for edge in ((a, b), (b, c), (c, a)):
            if edge in owners:
                return []
            owners[edge] = i
            j = owners.get(edge[::-1])
            if j is not None:
                adjacent[i].append(j)
                adjacent[j].append(i)

    pending = [list(range(len(tris)))]
    charts = []
    while pending:
        ids = pending.pop()
        subset = set(ids)
        # A protected edge may be reachable from both ends via an alternate
        # path. Force it to remain a shared trim even in that case.
        seeds = next(((owners[e], owners[e[::-1]]) for e in protected
                      if owners.get(e) in subset and owners.get(e[::-1]) in subset), None)
        if seeds is None:
            starts = {}
            for (a, b), i in owners.items():
                if i not in subset or owners.get((b, a)) in subset:
                    continue
                if a in starts:
                    seeds = (starts[a], i)
                    break
                starts[a] = i
        if seeds is None:
            loops = _extract_directed_loops([tris[j] for j in ids])
            if not loops or len(ids) < 2:
                return []
            charts.append((ids, loops))
            continue
        side = {seeds[0]: 0, seeds[1]: 1}
        queue = list(seeds)
        for j in queue:
            for k in adjacent[j]:
                if k in subset and k not in side:
                    side[k] = side[j]
                    queue.append(k)
        if len(side) != len(ids) or seeds[0] == seeds[1]:
            return []
        pending.extend([j for j in ids if side[j] == s] for s in (0, 1))
    return charts


def _saddle_fit(source, snapped, triangles, tol):
    """Fit one quadratic graph in a bicubic basis, shared by all cut charts.

    Constraining the higher-order terms to zero prevents oscillation outside
    the sampled footprint. Coordinates and leverage tests are dimensionless.
    """
    if (len(source) < 7 or not math.isfinite(tol) or tol <= 0
            or not np.isfinite(source).all() or not np.isfinite(snapped).all()):
        return None
    center = source.mean(axis=0)
    _, singular, frame = np.linalg.svd(source - center, full_matrices=False)
    if singular[1] <= 1.e-5 * singular[0] or singular[2] < 1.e-5 * singular[1]:
        return None
    a, b, c = source[triangles].transpose(1, 0, 2)
    if np.cross(b - a, c - a).sum(axis=0) @ frame[2] < 0:
        frame[2] *= -1
    frame[1] = np.cross(frame[2], frame[0])
    footprint = (np.vstack((source, snapped)) - center) @ frame[:2].T
    span = np.ptp(footprint, axis=0)
    lengths = 1.06 * span
    origin = center + (footprint.min(axis=0) - .03 * span) @ frame[:2]

    def uvz(points):
        local = (points - origin) @ frame.T
        return local[..., 0] / lengths[0], local[..., 1] / lengths[1], local[..., 2]

    def design(u, v):
        return np.stack((np.ones_like(u), u, v, u*u, u*v, v*v), axis=-1)

    u, v, z = uvz(source)
    matrix = design(u, v)
    coef, _, rank, _ = np.linalg.lstsq(matrix, z, rcond=1.e-10)
    if rank < 6 or not np.isfinite(coef).all():
        return None
    # Exact leave-one-vertex-out prediction errors via the hat diagonal.
    q, _ = np.linalg.qr(matrix, mode="reduced")
    independence = 1. - np.sum(q*q, axis=1)
    limit = min(.60 * tol, .012)
    if independence.min() < 1.e-4:
        return None
    holdout = abs(matrix @ coef - z) / independence
    if holdout.max() > limit:
        return None

    def mid(x):
        return .5 * (x + np.roll(x, 1, axis=1))

    # Balance opposite trim errors with a single constant offset. Charge
    # the full offset to the independent prediction budget as well.
    u, v, z = uvz(snapped[triangles])
    residual = np.stack((design(u, v) @ coef - z, design(mid(u), mid(v)) @ coef - mid(z)))
    shift = -.5 * (residual.max() + residual.min())
    if abs(shift) + holdout.max() > limit:
        return None
    coef[0] += shift
    _, dx, dy, xx, xy, yy = coef
    hess = np.array([[2*xx, xy], [xy, 2*yy]]) / np.outer(lengths, lengths)
    lo, hi = np.linalg.eigvalsh(hess)
    if min(-lo, hi) <= .1 * max(-lo, hi) or max(-lo, hi) * max(lengths) > .4:
        return None

    # The difference from a facet is itself a saddle, so its extrema lie
    # on the edges. Bound each edge's exact quadratic Bernstein coefficients
    # after bisection. Check both footprints independently: the builder may
    # already have slid seam vertices tangentially. Never move them here.
    for points in (source, snapped):
        face = points[triangles]
        a, b, c = face.transpose(1, 0, 2)
        normal = np.cross(b - a, c - a) @ frame.T
        norm = np.linalg.norm(normal, axis=1)
        if np.any(norm <= 0):
            return None
        normal /= norm[:, None]
        u, v, z = uvz(face)
        grad = np.stack((dx + 2*xx*u + xy*v, dy + xy*u + 2*yy*v), -1) / lengths
        normals = np.concatenate((-grad, np.ones_like(z[..., None])), axis=-1)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        if np.min(np.sum(normals * normal[:, None], axis=2)) < math.cos(math.radians(4)):
            return None
        err = design(u, v) @ coef - z
        delta = design(mid(u), mid(v)) @ coef - mid(z)
        control = 2 * delta - mid(err)
        bound = np.maximum.reduce([abs(err), abs(delta), abs(.5 * (err + control)),
                                   abs(.5 * (np.roll(err, 1, axis=1) + control))])
        if np.max(bound) > limit:
            return None
        if np.max(abs(design(u.mean(1), v.mean(1)) @ coef - z.mean(1))) > limit:
            return None

    # Exact degree elevation from monomials to cubic Bernstein poles.
    t = np.arange(4) / 3.
    t2 = np.array([0., 0., 1./3., 1.])
    poles = (coef[0] + (dx*t + xx*t2)[:, None] + (dy*t + yy*t2)[None, :]
             + xy * np.outer(t, t))
    return origin, frame, lengths, poles, uvz


def _rim_edges(loops):
    return {(a, b) for loop in loops for a, b in zip(loop, loop[1:] + loop[:1])}


def _analytic_trims(ctx, uid, face, loop, cylinder=False, shared_ellipses=None):
    """Validate the live oriented wire, including coalesced line intersections."""
    if BRepAdaptor_Surface(face).GetType() != (GeomAbs_Cylinder if cylinder else GeomAbs_Plane):
        return None
    ids = TopTools_IndexedMapOfShape()
    uses = Counter()
    runs = {}
    covered = set()
    rim = _rim_edges([loop])
    for a, b in rim:
        run = ctx.exact_runs.get((uid, a, b))
        if run is None:
            continue
        path, edge = run
        segments = set(zip(path, path[1:]))
        kind = BRepAdaptor_Curve(edge).GetType()
        if not segments <= rim:
            return None
        if kind != GeomAbs_Line and not (kind == GeomAbs_Ellipse and (
                cylinder or shared_ellipses is not None and shared_ellipses.Contains(edge))):
            return None
        covered.update(segments)
        runs[a, b] = run
        uses[ids.Add(edge), edge.Orientation()] += 1
    for a, b in rim - covered:
        key = min(a, b), max(a, b)
        path = ctx.curved_subdiv_chains.get(key, key)
        if path[0] != a:
            path = path[::-1]
        for u, v in zip(path, path[1:]):
            chord = ctx.chord_cache.get((min(u, v), max(u, v)))
            if chord is None or BRepAdaptor_Curve(chord).GetType() != GeomAbs_Line:
                return None
            uses[ids.Add(chord), TopAbs_FORWARD if u < v else TopAbs_REVERSED] += 1
    it = TopExp_Explorer(face, TopAbs_EDGE)
    while it.More():
        edge = it.Current()
        uses[ids.FindIndex(edge), edge.Orientation()] -= 1
        it.Next()
    return runs if not any(uses.values()) else None


def _ellipse_pcurve(curve, uvz, budget):
    """Keep the exact 3D ellipse and its parameter, projecting only its trim.

    The graph has affine UV. Project the endpoint Hermite cubic. Its 3D
    in-plane interpolation error is bounded by max|C''''| * dt**4 / 384.
    Larger arcs stay analytic. The usual nine 3D gap tests still apply.
    """
    a, b = curve.FirstParameter(), curve.LastParameter()
    if curve.Ellipse().MajorRadius() * (b - a)**4 / 384 > .001 * budget:
        raise ValueError("saddle_ellipse_span")
    control = []
    for t, sign in ((a, 1), (b, -1)):
        p, d = gp_Pnt(), gp_Vec()
        curve.D1(t, p, d)
        end = np.asarray(p.Coord())
        tangent = end + (sign * (b - a) / 3.) * np.asarray(d.Coord())
        control.extend((end, tangent) if sign == 1 else (tangent, end))
    u, v, _ = uvz(np.array(control))
    poles = TColgp_Array1OfPnt2d(1, 4)
    for i in range(4):
        poles.SetValue(i+1, gp_Pnt2d(u[i], v[i]))
    knots = TColStd_Array1OfReal(1, 2)
    mult = TColStd_Array1OfInteger(1, 2)
    for i, t in enumerate((a, b), 1):
        knots.SetValue(i, t)
        mult.SetValue(i, 4)
    return Geom2d_BSplineCurve(poles, knots, mult, 3)


def _whole_internal_lines(runs, interior):
    """Internal exact runs must be paired lines entirely inside the island."""
    for (a, b), (path, edge) in runs.items():
        if (min(a, b), max(a, b)) not in interior:
            continue
        reverse = runs.get((path[-1], path[-2]))
        if (reverse is None or reverse[0] != path[::-1] or not reverse[1].IsSame(edge)
                or reverse[1].Orientation() == edge.Orientation()
                or BRepAdaptor_Curve(edge).GetType() != GeomAbs_Line
                or any((min(u, v), max(u, v)) not in interior for u, v in zip(path, path[1:]))):
            return False
    return True


def _island_trims(ctx, charts, runs):
    """Keep exact runs whole. Never silently substitute a chord for part of a run."""
    overrides = {}
    for _, loops in charts:
        for i, lp in enumerate(loops):
            rim = _rim_edges([lp])
            skip = set()
            for a, b in rim:
                if (a, b) in runs:
                    path, edge = runs[a, b]
                    if not set(zip(path, path[1:])) <= rim:
                        return None
                    overrides[a, path[-1]] = edge
                    skip.update(path[1:-1])
            loop = [v for v in lp if v not in skip]
            for a, b in zip(loop, loop[1:] + loop[:1]):
                if (a, b) not in overrides and (min(a, b), max(a, b)) in ctx.absorbed_edges:
                    return None
            expanded = _expand_loop_with_subdiv(loop, ctx.curved_subdiv_chains)
            if len(expanded) < 3 or len(set(expanded)) != len(expanded):
                return None
            loops[i] = expanded
    return overrides


def _island_tips(ctx, pool, protected):
    """Trace unclaimed tips to complete source planes or a two-triangle free fan.

    The builder can shorten the rim (c, v, a) to a single shared chord
    (c, a). Keep the live chord but certify both original triangles as well.
    Never infer provenance from positions or proximity to a saddle.
    """
    claimed = ctx.consumed_ret_tris | {i for kind, i, _ in pool if kind == "unsplit"}
    spare = {tuple(sorted(t)): ("unsplit", i, tuple(t))
             for i, t in enumerate(ctx.ret_work_faces.tolist()) if i not in claimed}
    recovered = {}
    planes = []
    if not spare:
        return planes, recovered
    for reg in getattr(ctx.seg, "regions", ()):
        if (reg.kind != "plane" or reg.region_id not in ctx.demoted_rids
                or not 1 <= len(reg.face_indices) <= 3):
            continue
        keys = [tuple(sorted(t)) for t in ctx.faces[reg.face_indices].tolist()]
        if all(k in spare for k in keys):
            planes.append(set(range(len(pool), len(pool) + len(keys))))
            pool.extend(spare.pop(k) for k in keys)

    if not spare or not ctx.analytic_boundary_edges:
        return planes, recovered
    live = {tuple(sorted(t)) for t in ctx.ret_work_faces.tolist()}
    live_vertices = set(ctx.ret_work_faces.ravel())
    opposite = {}
    for i in ctx.stage1_freeform_tris - ctx.split_ret_tris:
        a, b, c = ctx.faces[i].tolist()
        if tuple(sorted((a, b, c))) not in live:
            opposite[a, b], opposite[b, c], opposite[c, a] = c, a, b
    if not opposite:
        return planes, recovered
    # A live source triangle (including any analytic fallback) can never
    # be reclassified by matching just two of its edges.
    original = {tuple(sorted(t)) for t in ctx.faces.tolist()}
    for key, item in spare.items():
        c, a, h = item[2]
        v = opposite.get((h, c))
        if (v is None or v != opposite.get((a, h)) or v in live_vertices or key in original
                or (min(c, a), max(c, a)) not in ctx.analytic_boundary_edges
                or (min(c, a), max(c, a)) not in ctx.chord_cache
                or (min(v, h), max(v, h)) in protected):
            continue
        recovered[len(pool)] = [(c, v, h), (v, a, h)]
        pool.append(item)
    return planes, recovered


def _saddle_cylinders(ctx, tol):
    """Require a saddle on the fragment itself, independent of its neighbors.

    A genuine cylinder next to a tangential saddle can fail a continuation
    test. Never infer negative Gaussian curvature from the neighbor alone.
    Use the rotation-invariant diameter, not a world-axis bounding box.
    """
    candidates = set()
    for reg in getattr(ctx.seg, "regions", ()):
        if reg.kind != "cylinder" or not 8 <= len(reg.face_indices) <= 32:
            continue
        radius = float(reg.params.get("radius", 0.))
        block = ctx.faces[reg.face_indices]
        vids, local = np.unique(block, return_inverse=True)
        p = ctx.seg.vertices[vids]
        if not math.isfinite(radius) or radius <= 0 or not np.isfinite(p).all():
            continue
        diameter = np.linalg.norm(p[:, None] - p, axis=2).max()
        if diameter <= 0 or radius < 8 * diameter or len(_extract_directed_loops(block.tolist())) != 1:
            continue
        try:
            if _saddle_fit(p, p, local.reshape(-1, 3), tol) is not None:
                candidates.add(reg.region_id)
        except np.linalg.LinAlgError:
            continue
    return candidates


def _fails_cylinder_extension(group, adj, n0, n1, points, tol):
    """Refit on three smooth rings within the proposed sheet, in tolerance units."""
    from ...v2_seg.geometry import fit_cylinder

    limit = math.cos(math.radians(5.))
    ring = set(group)
    for _ in range(3):
        ring.update({j for i in ring for j in adj[i]
                     if n0[i] @ n0[j] > limit and n1[i] @ n1[j] > limit})
    if len(ring) <= len(group):
        return False
    xyz = points[sorted(ring)]
    # A failed solver is not evidence. Demand a measured peak well above
    # the segmentation vertex budget (0.19 tolerance units).
    fit = fit_cylinder((xyz - xyz.mean(axis=(0, 1))) / tol, irls=False)
    return (fit is not None and math.isfinite(fit.max_vertex_error_mm)
            and fit.max_vertex_error_mm > .5)


def _absorb_candidates(ctx, pool, vpos, tol, cylinders=(), shared_ellipses=None):
    """Find complete smooth sheets, with or without verified cylinder discs."""
    source = ctx.seg.vertices
    protected = {tuple(sorted(e)) for e in ctx.prot_set}
    protected.update(tuple(sorted(e)) for e in getattr(ctx.seg, "protected_edges", ()))
    seed_count = len(pool)
    tips, recovered = _island_tips(ctx, pool, protected)
    regions = {r.region_id: r for r in getattr(ctx.seg, "regions", ())}
    # A cylinder may already have fallen back to facets during construction.
    # Recover only a complete one-to-one set of original, unclaimed triangles.
    cylinder_groups = {}
    if cylinders:
        claimed = ctx.consumed_ret_tris | {i for kind, i, _ in pool if kind == "unsplit"}
        spare = {tuple(sorted(t)): ("unsplit", i, tuple(t))
                 for i, t in enumerate(ctx.ret_work_faces.tolist()) if i not in claimed}
        for i in ctx.split_ret_tris - ctx.stage1_freeform_tris:
            t = tuple(ctx.faces[i].tolist())
            spare[tuple(sorted(t))] = ("split", i, t)
        for rid in sorted(ctx.demoted_rids):
            reg = regions.get(rid)
            if reg is None or (rid not in cylinders and not (
                    reg.kind == "plane" and 1 <= len(reg.face_indices) <= 3)):
                continue
            block = [tuple(sorted(t)) for t in ctx.faces[reg.face_indices].tolist()]
            if len(set(block)) == len(block) and all(t in spare for t in block):
                group = set(range(len(pool), len(pool) + len(block)))
                if rid in cylinders:
                    cylinder_groups[rid] = group
                else:
                    tips.append(group)
                pool.extend(spare.pop(t) for t in block)
    tris = [t for _, _, t in pool]
    groups = {}
    owner = {}
    rims = {}
    runs = {}
    for unit, face in ctx.analytic_faces:
        cyl = unit.kind == "cylinder" and unit.orig_region_id in cylinders
        if unit.hole_loops or unit.orig_region_id in ctx.demoted_rids:
            continue
        if not cyl and (unit.kind != "plane" or not 1 <= len(unit.face_indices) <= 6):
            continue
        region = regions.get(unit.orig_region_id)
        if region is not None and (region.kind != unit.kind
                                   or set(region.face_indices) != set(unit.face_indices)):
            continue
        if cyl:
            support = BRepAdaptor_Surface(face)
            if (support.GetType() != GeomAbs_Cylinder
                    or not math.isclose(support.Cylinder().Radius(), region.params["radius"], rel_tol=1.e-6)
                    or support.LastUParameter() - support.FirstUParameter() > .2):
                continue
        block = ctx.faces[unit.face_indices].tolist()
        loops = _extract_directed_loops(block)
        if len(loops) != 1:
            continue
        uid = unit.unit_id
        live = _analytic_trims(ctx, uid, face, loops[0], cyl, shared_ellipses)
        if live is None:
            continue
        runs.update(live)
        groups[uid] = set(range(len(tris), len(tris) + len(block)))
        if cyl:
            cylinder_groups[unit.orig_region_id] = groups[uid]
        rims[uid] = _rim_edges(loops)
        owner.update(dict.fromkeys(groups[uid], uid))
        tris.extend(block)
    if not groups or (cylinders and not cylinder_groups):
        return
    cyl_ids = set().union(*cylinder_groups.values())

    vertices, local = np.unique(tris, return_inverse=True)
    local = local.reshape(-1, 3)
    snapped = np.array([vpos(v) for v in vertices])
    original = source[vertices]

    def normals(points):
        a, b, c = points[local].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n, axis=1)
        return n / np.where(size > 0, size, 1.)[:, None], .5 * size

    n0, area = normals(original)
    n1, live_area = normals(snapped)
    edges = defaultdict(list)
    for i, (a, b, c) in enumerate(tris):
        for u, v in ((a, b), (b, c), (c, a)):
            edges[min(u, v), max(u, v)].append(i)
    adj = [[] for _ in tris]
    blocked = set()
    barriers = set()
    cosine = math.cos(math.radians(8.))
    smooth_cyl = math.cos(math.radians(5.))
    for e, ids in edges.items():
        if len(ids) != 2:
            if len(ids) > 2:
                blocked.update(ids)
            continue
        i, j = ids
        on_cyl = i in cyl_ids or j in cyl_ids
        limit = smooth_cyl if on_cyl else cosine
        if ((e in ctx.curved_subdiv_chains and not on_cyl)
                or (e in ctx.analytic_boundary_edges and i not in owner and j not in owner)
                or n0[i] @ n0[j] <= limit or n1[i] @ n1[j] <= limit):
            barriers.add(e)
            continue
        if e in protected:
            continue
        adj[i].append(j)
        adj[j].append(i)

    def fit(ids):
        samples = [tris[i] for i in ids]
        samples.extend(t for i in ids for t in recovered.get(i, ()))
        vs, idx = np.unique(samples, return_inverse=True)
        return _saddle_fit(source[vs], np.array([vpos(v) for v in vs]), idx.reshape(-1, 3), tol)

    # A seed must pass the independent saddle test *before* adding planes.
    seeds = {s[0]: s for s in _smooth_islands(range(seed_count), adj, n1)}
    for ids in _smooth_islands(range(len(tris)), adj, n1):
        if len(ids) > 512 or blocked.intersection(ids):
            continue
        selected = set(ids)
        free = [i for i in ids if i < len(pool)]
        units = {owner[i] for i in ids if i in owner}
        total = area[ids].sum()
        base = [i for i in free if i < seed_count]
        if not units or len(base) < 8 or area[base].sum() <= .5 * total:
            continue
        local_cyl = [g for g in cylinder_groups.values() if not g.isdisjoint(selected)]
        if cylinders and not local_cyl:
            continue
        fragments = [groups[u] for u in units] + [t for t in tips if not t.isdisjoint(selected)]
        fragments.extend(local_cyl)
        if any(not group <= selected or area[sorted(group)].sum() > .15 * total for group in fragments):
            continue
        if any(not any(j < seed_count for i in g for j in adj[i]) for g in local_cyl):
            continue
        # Recheck every internal edge, including alternate paths around cuts.
        loops = _extract_directed_loops([tris[i] for i in ids])
        if not loops:
            continue
        rim = _rim_edges(loops)
        if shared_ellipses is not None and not any(
                e in runs and shared_ellipses.Contains(runs[e][1]) for e in rim):
            continue
        interior = set()
        for i in ids:
            a, b, c = tris[i]
            for u, v in ((a, b), (b, c), (c, a)):
                if (u, v) not in rim:
                    interior.add((min(u, v), max(u, v)))
        cuts = interior & protected
        if not interior.isdisjoint(barriers) or (local_cyl and cuts):
            continue
        if local_cyl and not _whole_internal_lines(runs, interior):
            continue
        charts = _saddle_charts([tris[i] for i in ids], sorted(cuts)) if cuts else [(range(len(ids)), loops)]
        if not charts or len(charts) > len(units):
            continue
        # Even without credit for coalesced exact runs, more shared plane
        # edges must disappear than are introduced by the protected cuts.
        kept = {(min(a, b), max(a, b)) for _, ls in charts for a, b in _rim_edges(ls)}
        old = {(min(a, b), max(a, b)) for u in units for a, b in rims[u]}
        removed = (old & interior) - kept
        if len(removed - ctx.absorbed_edges) <= len((kept & interior) - old):
            continue
        try:
            if not any(fit(seeds[i]) is not None for i in base if i in seeds):
                continue
            if local_cyl:
                points = original[local]
                if not all(_fails_cylinder_extension(g, adj, n0, n1, points, tol) for g in local_cyl):
                    continue
            model = fit(ids)
        except np.linalg.LinAlgError:
            continue
        if model is None:
            continue
        overrides = _island_trims(ctx, charts, runs)
        if overrides is None:
            continue
        patches = []
        for indices, ls in charts:
            block = [ids[j] for j in indices]
            patches.append(([i for i in block if i < len(pool)], ls, float(live_area[block].sum())))
        yield free, units, removed, patches, model, overrides


def _strip_fit(triangles, boundary, lengths, tol, baseline):
    """Fair a twisted strip against its facets, including the diagonal ridges.

    In the local height chart, adjacent long diagonals can alternate between
    opposite sides of a smooth fit. Resolve their spacing along the strip
    and regularize all second derivatives, including the mixed derivative.
    Return None for general triangulations or an unverified improvement.
    """
    from scipy.interpolate import BSpline
    from scipy.sparse import csr_matrix, diags, eye, kron, vstack
    from scipy.sparse.linalg import spsolve

    # Only a single strip of triangles with two well separated rails.
    ends = np.roll(triangles, -1, axis=1)
    mid, counts = np.unique(((triangles + ends) / 2).reshape(-1, 3), axis=0,
                            return_counts=True)
    internal = mid[counts == 2]
    if len(internal) != len(triangles) - 1:
        return None
    axis = int(np.argmax(np.ptp(internal[:, :2], axis=0)))
    sites = np.sort(internal[:, axis])
    spacing = np.diff(sites)
    if (sites[-1] - sites[0] < .65 or np.min(spacing) < .3 * np.max(spacing)
            or np.max(abs(internal[:, 1-axis] - .5)) > .15):
        return None
    grid = [np.linspace(0., 1., 5)[1:-1]] * 2
    # Sample above the alternating ridge frequency, with guard spans at both ends.
    grid[axis] = np.linspace(.045, .955, int(1.6 * len(sites)) + 1)

    n = 10
    bary = np.array([(i, j, n-i-j) for i in range(n+1) for j in range(n+1-i)]) / n
    samples = (bary @ triangles).reshape(-1, 3)
    edge = np.linspace(boundary, np.roll(boundary, -1, axis=0), n, endpoint=False)
    xyz = np.vstack((edge.reshape(-1, 3), samples))
    if np.min(xyz[:, :2]) < 0 or np.max(xyz[:, :2]) > 1:
        return None
    basis, identity, deriv = [], [], []
    for j, sites_j in enumerate(grid):
        knots = np.r_[[0.]*4, sites_j, [1.]*4]
        size = len(knots) - 4
        spline = BSpline(knots, np.eye(size), 3)
        basis.append(spline(xyz[:, j]))
        identity.append(eye(size))
        # Derivative control nets, normalized by the shorter physical span.
        scale = min(lengths) / lengths[j]
        deriv.append([csr_matrix(spline.derivative(k).c[:size-k] * scale**k)
                      for k in (1, 2)])
    design = csr_matrix((basis[0][:, :, None] * basis[1][:, None, :]).reshape(len(xyz), -1))
    bending = vstack([kron(deriv[0][1], identity[1]), kron(identity[0], deriv[1][1]),
                      np.sqrt(2.) * kron(deriv[0][0], deriv[1][0])]).tocsr()
    penalty = 1.e-6 * (bending.T @ bending)
    boundary_count = n * len(boundary)
    limit = np.where(np.arange(len(xyz)) < boundary_count, .1125, .405)
    weights = (.405 / limit)**2
    z = xyz[:, 2] / tol
    for _ in range(14):
        weighted = design.T @ diags(weights)
        coeffs = spsolve((weighted @ design + penalty).tocsc(), weighted @ z)
        error = abs(design @ coeffs - z)
        if not np.isfinite(error).all():
            return None
        if (error <= 1.04 * limit).all():
            if tol * np.max(error[boundary_count:]) < baseline:
                return coeffs * tol, grid
            return None
        weights *= np.clip((error / limit)**2, 1., 10.)
    return None


def _clamped_axis(sites):
    """Greville abscissae reproduce the affine chart exactly for cubic splines."""
    full = np.r_[[0.]*4, sites, [1.]*4]
    values, counts = np.unique(full, return_counts=True)
    knots = TColStd_Array1OfReal(1, len(values))
    mults = TColStd_Array1OfInteger(1, len(values))
    for i, (v, m) in enumerate(zip(values, counts), 1):
        knots.SetValue(i, float(v))
        mults.SetValue(i, int(m))
    return np.convolve(full[1:-1], np.ones(3) / 3., mode="valid"), knots, mults


def _cubic_bspline_basis_sparse(
    x: np.ndarray,
    knots: np.ndarray,
    deriv: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (col_idx, vals) of shape (N, 4) for clamped cubic B-spline basis or 1st deriv."""
    x_c = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    n_ctrl = len(knots) - 4
    k = np.clip(np.searchsorted(knots, x_c, side="right") - 1, 3, n_ctrl - 1)
    n = len(x_c)
    b = np.zeros((n, 4), dtype=np.float64)
    b[:, 0] = 1.0
    for p in (1, 2, 3):
        if deriv == 1 and p == 3:
            d = np.zeros((n, 4), dtype=np.float64)
            for j in range(3):
                den = knots[k - 2 + j + 3] - knots[k - 2 + j]
                term = np.where(den > 0.0, 3.0 * b[:, j] / den, 0.0)
                d[:, j] -= term
                d[:, j + 1] += term
            return k[:, None] + np.arange(-3, 1)[None, :], d
        nb = np.zeros((n, p + 1), dtype=np.float64)
        for j in range(p):
            left = knots[k - p + 1 + j]
            right = knots[k + 1 + j]
            den = right - left
            w = np.where(den > 0.0, (x_c - left) / den, 0.0)
            nb[:, j] += b[:, j] * (1.0 - w)
            nb[:, j + 1] += b[:, j] * w
        b[:, :p + 1] = nb
    return k[:, None] + np.arange(-3, 1)[None, :], b


def _tensor_cubic_design_csr(u: np.ndarray, v: np.ndarray, ku: np.ndarray, kv: np.ndarray):
    """Build exact sparse CSR design matrix with only the 16 non-zero cubic entries per row."""
    from scipy.sparse import csr_matrix

    su, sv = len(ku) - 4, len(kv) - 4
    cu, vu = _cubic_bspline_basis_sparse(u, ku, 0)
    cv, vv = _cubic_bspline_basis_sparse(v, kv, 0)
    cols = (cu[:, :, None] * sv + cv[:, None, :]).reshape(-1)
    vals = (vu[:, :, None] * vv[:, None, :]).reshape(-1)
    indptr = np.arange(0, (len(u) + 1) * 16, 16, dtype=np.int64)
    return csr_matrix((vals, cols, indptr), shape=(len(u), su * sv))


def _eval_tensor_bspline(sp_u, sp_v, u: np.ndarray, v: np.ndarray, coef_2d: np.ndarray) -> np.ndarray:
    """Evaluate a tensor-product B-spline surface at paired coordinates (u, v)."""
    bu = sp_u(np.clip(u, 0.0, 1.0))
    bv = sp_v(np.clip(v, 0.0, 1.0))
    return np.einsum("ni,ij,nj->n", bu, coef_2d, bv)


def _eval_tensor_bspline_fast(
    cu: np.ndarray, vu: np.ndarray, cv: np.ndarray, vv: np.ndarray, coef_2d: np.ndarray,
) -> np.ndarray:
    """Evaluate a scalar cubic tensor-product B-spline using precomputed 4x4 local basis."""
    c_loc = coef_2d[cu[:, :, None], cv[:, None, :]]
    return np.einsum("ni,nij,nj->n", vu, c_loc, vv)


def _fillet_patch_fit(
    all_vpos_fn,
    source_verts: np.ndarray | None,
    comp_tris: list[tuple[int, int, int]],
    charts_loops: list[list[list[int]]],
    z_hat: np.ndarray,
    tol_mm: float,
):
    """Fit one clamped multi-span bicubic B-spline heightfield shared by all charts.

    Handles high-density variable-spine corner fillets and smooth curved blends
    that exceed global degree-5 Bernstein capacity without relaxing accuracy or
    smoothness gates. Uses arc-length adaptive boundary sampling so long straight
    boundary edges stay tightly pinned, thin-plate bending regularization scaled
    dimensionlessly, dense boundary verification, centroid normal-angle verification,
    optional Stage-1 source vertex verification, and a 20% interior-vertex holdout CV.
    """
    from scipy.interpolate import BSpline
    from scipy.sparse import csr_matrix, diags, eye, kron, vstack
    from scipy.sparse.linalg import spsolve

    if not math.isfinite(tol_mm) or tol_mm <= 0.0 or len(comp_tris) < 24:
        return None
    int_budget = min(0.55 * tol_mm, 0.011)
    bnd_budget = min(0.35 * tol_mm, 0.0068)

    tri_arr = np.asarray(comp_tris, dtype=np.int64)
    vids, local = np.unique(tri_arr, return_inverse=True)
    local = local.reshape(-1, 3)
    pts = np.asarray([all_vpos_fn(int(vid)) for vid in vids], dtype=np.float64)
    if not np.isfinite(pts).all():
        return None

    bnd_seg_set: set[tuple[int, int]] = set()
    for loops in charts_loops:
        for lp in loops:
            nl = len(lp)
            for i in range(nl):
                u_v, w_v = lp[i], lp[(i + 1) % nl]
                bnd_seg_set.add((u_v, w_v) if u_v < w_v else (w_v, u_v))
    if not bnd_seg_set:
        return None
    bnd_vids_set = {vid for seg_e in bnd_seg_set for vid in seg_e}
    all_vids = sorted(set(vids.tolist()) | bnd_vids_set)
    all_pts = np.asarray([all_vpos_fn(int(vid)) for vid in all_vids], dtype=np.float64)
    if not np.isfinite(all_pts).all():
        return None

    a, b, c = pts[local].transpose(1, 0, 2)
    cr = np.cross(b - a, c - a)
    ln = np.linalg.norm(cr, axis=1)
    if np.any(ln <= 1e-12):
        return None
    n_tri = cr / ln[:, None]

    c0 = all_pts.mean(axis=0)
    flat = all_pts - c0
    flat -= np.outer(flat @ z_hat, z_hat)
    _, _, vh = np.linalg.svd(flat, full_matrices=False)
    x_hat = vh[0] - (vh[0] @ z_hat) * z_hat
    xn = float(np.linalg.norm(x_hat))
    if xn <= 1e-12:
        return None
    x_hat /= xn
    y_hat = np.cross(z_hat, x_hat)
    yn = float(np.linalg.norm(y_hat))
    if yn <= 1e-12:
        return None
    y_hat /= yn
    frame = np.vstack((x_hat, y_hat, z_hat))

    xy_all = (all_pts - c0) @ frame[:2].T
    xy_min = xy_all.min(axis=0)
    xy_max = xy_all.max(axis=0)
    span = xy_max - xy_min
    if float(np.min(span)) < max(tol_mm, 1e-3):
        return None
    pad = 0.03 * span
    lengths = span + 2.0 * pad
    origin = c0 + (xy_min[0] - pad[0]) * x_hat + (xy_min[1] - pad[1]) * y_hat

    def _uvz(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        loc = (arr - origin) @ frame.T
        return loc[..., 0] / lengths[0], loc[..., 1] / lengths[1], loc[..., 2]

    # Arc-length adaptive sampling along every boundary/cut segment
    b_step = max(float(np.min(lengths)) * 0.015, tol_mm)
    bnd_segs = sorted(bnd_seg_set)
    p0b = np.asarray([all_vpos_fn(u_v) for u_v, _ in bnd_segs], dtype=np.float64)
    p1b = np.asarray([all_vpos_fn(w_v) for _, w_v in bnd_segs], dtype=np.float64)
    elens = np.linalg.norm(p1b - p0b, axis=1)
    b_fit_list: list[np.ndarray] = []
    b_chk_list: list[np.ndarray] = []
    for p0, p1, el in zip(p0b, p1b, elens):
        nf = max(1, min(64, int(math.ceil(float(el) / b_step))))
        if nf > 1:
            t_f = np.linspace(0.0, 1.0, nf + 1)[1:-1]
            b_fit_list.append(p0[None] * (1.0 - t_f)[:, None] + p1[None] * t_f[:, None])
        else:
            b_fit_list.append((0.5 * (p0 + p1))[None])
        nc = max(8, min(128, nf * 2))
        t_c = np.linspace(0.0, 1.0, nc + 1)[1:-1]
        b_chk_list.append(p0[None] * (1.0 - t_c)[:, None] + p1[None] * t_c[:, None])
    b_fit_pts = np.vstack(b_fit_list)
    b_chk_pts = np.vstack(b_chk_list)

    # Interior samples: centroids + edge midpoints (+ arc-length subdiv on long interior edges)
    tc = (a + b + c) / 3.0
    int_extra_list: list[np.ndarray] = [tc]
    for p0, p1 in ((a, b), (b, c), (c, a)):
        int_extra_list.append(0.5 * (p0 + p1))
        el = np.linalg.norm(p1 - p0, axis=1)
        long_idx = np.where(el > 4.0 * b_step)[0]
        for li in long_idx:
            nf = min(32, int(math.ceil(float(el[li]) / (2.0 * b_step))))
            tf = np.linspace(0.0, 1.0, nf + 1)[1:-1]
            int_extra_list.append(p0[li][None] * (1.0 - tf)[:, None] + p1[li][None] * tf[:, None])
    int_extra_pts = np.vstack(int_extra_list)

    is_bv = np.asarray([int(vid) in bnd_vids_set for vid in all_vids], dtype=bool)
    u_v, v_v, z_v = _uvz(all_pts)
    bfu, bfv, bfz = _uvz(b_fit_pts)
    bcu, bcv, bcz = _uvz(b_chk_pts)
    eu, ev, ez = _uvz(int_extra_pts)
    tu, tv, _ = _uvz(tc)
    n_loc = n_tri @ frame.T

    all_u = np.concatenate((u_v, bfu, eu))
    all_v = np.concatenate((v_v, bfv, ev))
    all_z = np.concatenate((z_v, bfz, ez))
    if np.min(all_u) < 0.0 or np.max(all_u) > 1.0 or np.min(all_v) < 0.0 or np.max(all_v) > 1.0:
        return None
    weights = np.concatenate((
        np.where(is_bv, 8.0, 2.0),
        np.full(len(bfu), 8.0, dtype=np.float64),
        np.full(len(eu), 1.0, dtype=np.float64),
    ))
    is_bnd = np.zeros(len(all_u), dtype=bool)
    is_bnd[:len(u_v)] = is_bv
    is_bnd[len(u_v):len(u_v) + len(bfu)] = True
    z_ptp = float(np.ptp(z_v))
    pole_cap = 10.0 * max(z_ptp, tol_mm) + 10.0 * tol_mm

    # Optional Stage-1 source vertex verification data
    src_uvz = None
    if source_verts is not None:
        n_src = len(source_verts)
        src_mask = vids < n_src
        if np.any(src_mask):
            src_pts = source_verts[vids[src_mask]]
            if np.isfinite(src_pts).all():
                su_s, sv_s, sz_s = _uvz(src_pts)
                if np.min(su_s) >= 0.0 and np.max(su_s) <= 1.0 and np.min(sv_s) >= 0.0 and np.max(sv_s) <= 1.0:
                    src_uvz = (su_s, sv_s, sz_s)

    aspect = float(lengths[0] / max(lengths[1], 1e-6))
    sqrt_asp = math.sqrt(max(min(aspect, 16.0), 1.0 / 16.0))
    candidates: list[tuple[int, int]] = []
    for base_n in (4, 6, 8, 10, 12, 16):
        nu = max(4, min(24, int(round(base_n * sqrt_asp))))
        nv = max(4, min(24, int(round(base_n / sqrt_asp))))
        if (nu, nv) not in candidates:
            candidates.append((nu, nv))

    fast_ring = os.getenv("WAVE6_BSPLINE_RING_FAST_W23", "1") != "0"
    int_vert_idx = np.where(~is_bv)[0]
    for nu, nv in candidates:
        sites_u = np.linspace(0.0, 1.0, nu + 1)[1:-1]
        sites_v = np.linspace(0.0, 1.0, nv + 1)[1:-1]
        ku = np.r_[[0.0] * 4, sites_u, [1.0] * 4]
        kv = np.r_[[0.0] * 4, sites_v, [1.0] * 4]
        su, sv = len(ku) - 4, len(kv) - 4
        if len(all_vids) < max(24, (su * sv) // 2):
            continue
        sp_u = BSpline(ku, np.eye(su), 3)
        sp_v = BSpline(kv, np.eye(sv), 3)
        sx = float(np.min(lengths)) / float(lengths[0])
        sy = float(np.min(lengths)) / float(lengths[1])
        d1u = csr_matrix(sp_u.derivative(1).c[:su - 1] * sx)
        d2u = csr_matrix(sp_u.derivative(2).c[:su - 2] * (sx * sx))
        d1v = csr_matrix(sp_v.derivative(1).c[:sv - 1] * sy)
        d2v = csr_matrix(sp_v.derivative(2).c[:sv - 2] * (sy * sy))
        bend = vstack([kron(d2u, eye(sv)), kron(eye(su), d2v), math.sqrt(2.0) * kron(d1u, d1v)]).tocsr()
        btb = bend.T @ bend
        if fast_ring:
            design = _tensor_cubic_design_csr(all_u, all_v, ku, kv)
        else:
            design = csr_matrix((sp_u(all_u)[:, :, None] * sp_v(all_v)[:, None, :]).reshape(len(all_u), -1))
        w_mat = diags(weights)
        dtwd = design.T @ w_mat @ design
        dtwz = design.T @ (w_mat @ all_z)
        bc_basis = None
        src_basis = None
        t_basis = None
        for lam in (1e-6, 3e-7):
            try:
                coeffs = spsolve((dtwd + lam * btb).tocsc(), dtwz)
            except Exception:
                continue
            if not np.isfinite(coeffs).all() or float(np.ptp(coeffs)) > pole_cap:
                continue
            err = np.abs(design @ coeffs - all_z)
            max_i = float(err[~is_bnd].max()) if np.any(~is_bnd) else 0.0
            max_b = float(err[is_bnd].max()) if np.any(is_bnd) else 0.0
            if max_i > int_budget or max_b > bnd_budget:
                continue
            coef_2d = coeffs.reshape(su, sv)
            # Dense arc-length boundary check
            if fast_ring:
                if bc_basis is None:
                    bc_basis = (*_cubic_bspline_basis_sparse(bcu, ku, 0), *_cubic_bspline_basis_sparse(bcv, kv, 0))
                b_err = np.abs(_eval_tensor_bspline_fast(*bc_basis, coef_2d) - bcz)
            else:
                b_err = np.abs(_eval_tensor_bspline(sp_u, sp_v, bcu, bcv, coef_2d) - bcz)
            if float(b_err.max()) > bnd_budget:
                continue
            # Stage-1 original vertex check
            if src_uvz is not None:
                if fast_ring:
                    if src_basis is None:
                        src_basis = (*_cubic_bspline_basis_sparse(src_uvz[0], ku, 0), *_cubic_bspline_basis_sparse(src_uvz[1], kv, 0))
                    s_err = np.abs(_eval_tensor_bspline_fast(*src_basis, coef_2d) - src_uvz[2])
                else:
                    s_err = np.abs(_eval_tensor_bspline(sp_u, sp_v, src_uvz[0], src_uvz[1], coef_2d) - src_uvz[2])
                if float(s_err.max()) > max(int_budget, 0.70 * tol_mm):
                    continue
            # Exact centroid normal-angle check
            if fast_ring:
                if t_basis is None:
                    cu_t, vu_t = _cubic_bspline_basis_sparse(tu, ku, 0)
                    _, vdu_t = _cubic_bspline_basis_sparse(tu, ku, 1)
                    cv_t, vv_t = _cubic_bspline_basis_sparse(tv, kv, 0)
                    _, vdv_t = _cubic_bspline_basis_sparse(tv, kv, 1)
                    t_basis = (cu_t, vu_t, vdu_t, cv_t, vv_t, vdv_t)
                cu_t, vu_t, vdu_t, cv_t, vv_t, vdv_t = t_basis
                c_loc_t = coef_2d[cu_t[:, :, None], cv_t[:, None, :]]
                du_c = np.einsum("ni,nij,nj->n", vdu_t, c_loc_t, vv_t) / float(lengths[0])
                dv_c = np.einsum("ni,nij,nj->n", vu_t, c_loc_t, vdv_t) / float(lengths[1])
            else:
                dbu = sp_u.derivative(1)(tu)
                bu_t = sp_u(tu)
                dbv = sp_v.derivative(1)(tv)
                bv_t = sp_v(tv)
                du_c = np.einsum("ni,ij,nj->n", dbu, coef_2d, bv_t) / float(lengths[0])
                dv_c = np.einsum("ni,ij,nj->n", bu_t, coef_2d, dbv) / float(lengths[1])
            n_s = np.column_stack((-du_c, -dv_c, np.ones_like(du_c)))
            n_s /= np.linalg.norm(n_s, axis=1, keepdims=True)
            ang = np.degrees(np.arccos(np.clip(np.sum(n_s * n_loc, axis=1), -1.0, 1.0)))
            if float(ang.max()) > 8.0 or float(np.percentile(ang, 99)) > 5.0 or float(np.median(ang)) > 2.5:
                continue
            # Deterministic 20% interior-vertex holdout cross-validation
            if len(int_vert_idx) >= 5:
                ho_mask = np.zeros(len(all_u), dtype=bool)
                ho_mask[int_vert_idx[::5]] = True
                w_tr = diags(np.where(ho_mask, 0.0, weights))
                try:
                    coef_ho = spsolve((design.T @ w_tr @ design + lam * btb).tocsc(), design.T @ (w_tr @ all_z))
                except Exception:
                    continue
                if not np.isfinite(coef_ho).all():
                    continue
                if float(np.abs(design[ho_mask] @ coef_ho - all_z[ho_mask]).max()) > int_budget:
                    continue
            return origin, frame, lengths, coeffs, (sites_u, sites_v), _uvz
    return None


def _estimate_cyl_axis(
    pts: np.ndarray,
    tri_cent: np.ndarray,
    tri_nrm: np.ndarray,
    tri_area: np.ndarray,
    tol_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Estimate a revolution/cylindrical frame (center, axis, u_ax, v_ax, nr_sign).

    Compares position-PCA + algebraic circle fit against Plucker normal-line
    intersection so both complete rings and partial arcs work universally.
    """
    if len(pts) < 12 or len(tri_cent) < 12:
        return None
    p0 = pts.mean(axis=0)
    _, s_p, vh_p = np.linalg.svd(pts - p0, full_matrices=False)
    if s_p[0] <= 1e-9 or s_p[1] <= 1e-5 * s_p[0]:
        return None

    cands: list[tuple[np.ndarray, np.ndarray]] = []
    # Candidate 1: position PCA smallest axis + 2D algebraic circle fit
    ax1 = vh_p[2] / max(float(np.linalg.norm(vh_p[2])), 1e-12)
    ref1 = np.array([1.0, 0.0, 0.0]) if abs(ax1[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(ax1, ref1)
    u1 /= max(float(np.linalg.norm(u1)), 1e-12)
    v1 = np.cross(ax1, u1)
    rel = pts - p0
    xy = np.column_stack((rel @ u1, rel @ v1))
    mat_a = np.column_stack((2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy))))
    try:
        sol, *_ = np.linalg.lstsq(mat_a, xy[:, 0] ** 2 + xy[:, 1] ** 2, rcond=None)
        if np.isfinite(sol[:2]).all():
            cands.append((p0 + sol[0] * u1 + sol[1] * v1, ax1))
    except np.linalg.LinAlgError:
        pass

    # Candidate 2: Plucker normal-intersection axis (a . (q x n) + m . n = 0)
    w = np.maximum(tri_area, 1e-12)
    sw = np.sqrt(w)[:, None]
    q_c = tri_cent - p0
    mat_p = np.cross(q_c, tri_nrm) * sw
    mat_n = tri_nrm * sw
    try:
        ntn = mat_n.T @ mat_n + 1e-12 * np.eye(3)
        mat_b = np.linalg.pinv(ntn) @ (mat_n.T @ mat_p)
        mat_q = mat_p - mat_n @ mat_b
        _, _, vh_q = np.linalg.svd(mat_q, full_matrices=False)
        ax2 = vh_q[-1]
        an2 = float(np.linalg.norm(ax2))
        if an2 > 1e-12:
            ax2 /= an2
            m2 = -mat_b @ ax2
            c2 = p0 + np.cross(ax2, m2)
            if np.isfinite(c2).all() and np.isfinite(ax2).all():
                cands.append((c2, ax2))
    except np.linalg.LinAlgError:
        pass

    best: tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] | None = None
    for cen, ax in cands:
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        qt = tri_cent - cen
        zt = qt @ ax
        rv = qt - np.outer(zt, ax)
        rt = np.linalg.norm(rv, axis=1)
        if float(rt.min()) <= max(tol_mm, 1e-3):
            continue
        qv = pts - cen
        zv = qv @ ax
        rp = np.linalg.norm(qv - np.outer(zv, ax), axis=1)
        if float(rp.min()) <= max(tol_mm, 1e-3) or float(np.ptp(zv)) <= max(tol_mm, 1e-3):
            continue
        r_hat = rv / rt[:, None]
        n_r = np.sum(tri_nrm * r_hat, axis=1)
        if np.all(n_r >= 0.22):
            nr_sign = 1.0
        elif np.all(n_r <= -0.22):
            nr_sign = -1.0
        else:
            continue
        t_hat = np.cross(ax, r_hat)
        n_th = np.abs(np.sum(tri_nrm * t_hat, axis=1))
        score = float(np.percentile(n_th, 95))
        if score > 0.25:
            continue
        ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(ax, ref)
        u_ax /= max(float(np.linalg.norm(u_ax)), 1e-12)
        v_ax = np.cross(ax, u_ax)
        if best is None or score < best[0]:
            best = (score, (cen, ax, u_ax, v_ax, nr_sign))
    return None if best is None else best[1]


def _split_ring_theta_tris(
    comp_tris: list[tuple[int, int, int]],
    all_vpos_fn,
    cen: np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    *,
    closed: bool = False,
) -> list[list[int]]:
    """Split a ring into two connected angular sectors along mesh edges."""
    vids, loc = np.unique(np.asarray(comp_tris, dtype=np.int64), return_inverse=True)
    loc = loc.reshape(-1, 3)
    pts = np.asarray([all_vpos_fn(int(vid)) for vid in vids], dtype=np.float64)
    q = pts - cen
    th = np.arctan2(q @ v_ax, q @ u_ax)
    if closed:
        tri_cx = np.cos(th[loc]).mean(axis=1)
        tri_cy = np.sin(th[loc]).mean(axis=1)
        tri_side = np.where(np.arctan2(tri_cy, tri_cx) >= 0.0, 0, 1)
        if np.all(tri_side == 0) or np.all(tri_side == 1):
            tri_side = np.where(np.sin(th[loc].mean(axis=1)) >= 0.0, 0, 1)
    else:
        ts = np.sort(th)
        gaps = np.diff(np.r_[ts, ts[0] + 2.0 * math.pi])
        gi = int(np.argmax(gaps))
        th_gap_mid = float(ts[gi] + 0.5 * gaps[gi])
        th_u = (th - th_gap_mid) % (2.0 * math.pi)
        t_tri = th_u[loc].mean(axis=1)
        med = float(np.median(t_tri))
        tri_side = np.where(t_tri <= med, 0, 1)
    owners: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti, (a, b, c) in enumerate(comp_tris):
        for u_e, w_e in ((a, b), (b, c), (c, a)):
            owners[(u_e, w_e) if u_e < w_e else (w_e, u_e)].append(ti)
    adj_t: list[list[int]] = [[] for _ in range(len(comp_tris))]
    for ow in owners.values():
        if len(ow) == 2:
            adj_t[ow[0]].append(ow[1])
            adj_t[ow[1]].append(ow[0])
    sectors: list[list[int]] = []
    vis = [False] * len(comp_tris)
    for s in range(len(comp_tris)):
        if vis[s]:
            continue
        side_s = int(tri_side[s])
        q_bfs = deque([s])
        vis[s] = True
        grp: list[int] = []
        while q_bfs:
            x = q_bfs.popleft()
            grp.append(x)
            for nb in adj_t[x]:
                if not vis[nb] and int(tri_side[nb]) == side_s:
                    vis[nb] = True
                    q_bfs.append(nb)
        if len(grp) < 24:
            continue
        sectors.append(grp)
    return sectors if len(sectors) >= 2 else []


def _eval_cyl_bspline_poles(
    sp_u,
    sp_v,
    u: np.ndarray,
    v: np.ndarray,
    poles_3d: np.ndarray,
) -> np.ndarray:
    """Evaluate a 3D tensor-product B-spline surface at paired coordinates (u, v)."""
    bu = sp_u(np.clip(u, 0.0, 1.0))
    bv = sp_v(np.clip(v, 0.0, 1.0))
    return np.einsum("ni,ijk,nj->nk", bu, poles_3d, bv)


def _eval_cyl_bspline_poles_fast(
    cu: np.ndarray, vu: np.ndarray, cv: np.ndarray, vv: np.ndarray, poles_3d: np.ndarray,
) -> np.ndarray:
    """Evaluate a 3D cubic tensor-product B-spline using precomputed 4x4 local basis."""
    p_loc = poles_3d[cu[:, :, None], cv[:, None, :]]
    return np.einsum("ni,nijk,nj->nk", vu, p_loc, vv)


def _detect_intrinsic_sharp_ridge(
    r_keys: list[tuple[int, int]],
    r_n0: np.ndarray,
    r_n1: np.ndarray,
    *,
    dihedral_deg: float = 20.0,
    min_verts: int = 8,
) -> set[int]:
    """Return vertices belonging to any connected internal mesh ridge > dihedral_deg.

    By the spherical triangle inequality, for any C1 surface S evaluated at an
    internal edge midpoint with adjacent triangle normals (n0, n1),
    max(angle(n_S, n0), angle(n_S, n1)) >= 0.5 * angle(n0, n1).
    Hence a connected >= min_verts ridge with dihedral > 20 deg is mathematically
    guaranteed to violate am_r <= 10 deg for every C1 B-spline grid and penalty.
    """
    if not r_keys:
        return set()
    cos_thresh = math.cos(math.radians(dihedral_deg))
    hot_idx = np.where(np.sum(r_n0 * r_n1, axis=1) < cos_thresh)[0]
    if len(hot_idx) < min_verts - 1:
        return set()
    hot_adj: dict[int, list[int]] = defaultdict(list)
    for hi in hot_idx:
        hu, hw = r_keys[int(hi)]
        hot_adj[hu].append(hw)
        hot_adj[hw].append(hu)
    vis: set[int] = set()
    ridge_verts: set[int] = set()
    for hs in hot_adj:
        if hs in vis:
            continue
        q_r = deque([hs])
        vis.add(hs)
        comp_v: list[int] = []
        while q_r:
            hx = q_r.popleft()
            comp_v.append(hx)
            for hn in hot_adj[hx]:
                if hn not in vis:
                    vis.add(hn)
                    q_r.append(hn)
        if len(comp_v) >= min_verts:
            ridge_verts.update(comp_v)
    return ridge_verts


def _split_ring_ridge_tris(
    comp_tris: list[tuple[int, int, int]],
    n_tri: np.ndarray,
    *,
    dihedral_deg: float = 20.0,
    min_verts: int = 8,
) -> list[list[int]]:
    """Split a ring sector cleanly along a connected sharp internal ridge."""
    cos_t = math.cos(math.radians(dihedral_deg))
    owners: dict[tuple[int, int], list[int]] = defaultdict(list)
    dir_owner: dict[tuple[int, int], int] = {}
    for ti, (a, b, c) in enumerate(comp_tris):
        for u_e, w_e in ((a, b), (b, c), (c, a)):
            owners[(u_e, w_e) if u_e < w_e else (w_e, u_e)].append(ti)
            dir_owner[(u_e, w_e)] = ti
    hot_edges: set[tuple[int, int]] = set()
    hot_adj: dict[int, list[int]] = defaultdict(list)
    for ek, ow in owners.items():
        if len(ow) == 2 and float(n_tri[ow[0]] @ n_tri[ow[1]]) < cos_t:
            hot_edges.add(ek)
            hot_adj[ek[0]].append(ek[1])
            hot_adj[ek[1]].append(ek[0])
    if len(hot_edges) < min_verts - 1:
        return []
    vis: set[int] = set()
    best_v: list[int] = []
    for s in hot_adj:
        if s in vis:
            continue
        q = deque([s])
        vis.add(s)
        cv: list[int] = []
        while q:
            x = q.popleft()
            cv.append(x)
            for y in hot_adj[x]:
                if y not in vis:
                    vis.add(y)
                    q.append(y)
        if len(cv) > len(best_v):
            best_v = cv
    if len(best_v) < min_verts:
        return []
    vset = set(best_v)
    ridge_set = {ek for ek in hot_edges if ek[0] in vset and ek[1] in vset}
    ends = [v for v in best_v if sum(1 for y in hot_adj[v] if y in vset) == 1]
    start = ends[0] if ends else best_v[0]
    side: dict[int, int] = {}
    visited_e: set[tuple[int, int]] = set()
    prev = None
    cur = start
    while True:
        nxts = [
            y for y in hot_adj[cur]
            if y in vset and y != prev and (min(cur, y), max(cur, y)) not in visited_e
        ]
        if not nxts:
            break
        nxt = nxts[0]
        visited_e.add((min(cur, nxt), max(cur, nxt)))
        t_left = dir_owner.get((cur, nxt))
        t_right = dir_owner.get((nxt, cur))
        if t_left is not None and t_right is not None:
            side[t_left] = 0
            side[t_right] = 1
        prev, cur = cur, nxt
    if not side:
        return []
    adj_t: list[list[int]] = [[] for _ in range(len(comp_tris))]
    for ek, ow in owners.items():
        if len(ow) == 2 and ek not in ridge_set:
            adj_t[ow[0]].append(ow[1])
            adj_t[ow[1]].append(ow[0])
    q_t = deque(side.keys())
    while q_t:
        x = q_t.popleft()
        for nb in adj_t[x]:
            if nb not in side:
                side[nb] = side[x]
                q_t.append(nb)
    sectors: list[list[int]] = []
    vis_t = [False] * len(comp_tris)
    for s in range(len(comp_tris)):
        if vis_t[s] or s not in side:
            continue
        ss = side[s]
        q_c = deque([s])
        vis_t[s] = True
        grp: list[int] = []
        while q_c:
            x = q_c.popleft()
            grp.append(x)
            for nb in adj_t[x]:
                if not vis_t[nb] and side.get(nb) == ss:
                    vis_t[nb] = True
                    q_c.append(nb)
        if len(grp) >= 24:
            sectors.append(grp)
    return sectors if len(sectors) >= 2 or (len(sectors) == 1 and len(sectors[0]) < len(comp_tris)) else []


def _split_ring_z_tris(
    comp_tris: list[tuple[int, int, int]],
    all_vpos_fn,
    cen: np.ndarray,
    ax: np.ndarray,
) -> list[list[int]]:
    """Split a ring sector into connected halves along axial z = median(z)."""
    vids, loc = np.unique(np.asarray(comp_tris, dtype=np.int64), return_inverse=True)
    loc = loc.reshape(-1, 3)
    pts = np.asarray([all_vpos_fn(int(vid)) for vid in vids], dtype=np.float64)
    z_v = (pts - cen) @ ax
    z_tri = z_v[loc].mean(axis=1)
    med = float(np.median(z_tri))
    tri_side = np.where(z_tri <= med, 0, 1)
    if np.all(tri_side == 0) or np.all(tri_side == 1):
        return []
    owners: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti, (a, b, c) in enumerate(comp_tris):
        for u_e, w_e in ((a, b), (b, c), (c, a)):
            owners[(u_e, w_e) if u_e < w_e else (w_e, u_e)].append(ti)
    adj_t: list[list[int]] = [[] for _ in range(len(comp_tris))]
    for ow in owners.values():
        if len(ow) == 2:
            adj_t[ow[0]].append(ow[1])
            adj_t[ow[1]].append(ow[0])
    sectors: list[list[int]] = []
    vis = [False] * len(comp_tris)
    for s in range(len(comp_tris)):
        if vis[s]:
            continue
        side_s = int(tri_side[s])
        q_bfs = deque([s])
        vis[s] = True
        grp: list[int] = []
        while q_bfs:
            x = q_bfs.popleft()
            grp.append(x)
            for nb in adj_t[x]:
                if not vis[nb] and int(tri_side[nb]) == side_s:
                    vis[nb] = True
                    q_bfs.append(nb)
        if len(grp) >= 24:
            sectors.append(grp)
    return sectors if len(sectors) >= 2 else []


def _is_non_elementary_ring(
    comp_tris: list[tuple[int, int, int]],
    all_vpos_fn,
    cen: np.ndarray,
    ax: np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    tol_mm: float,
) -> bool:
    """Return True iff the sector deviates from any pure cylinder/cone r = a + b*z."""
    vids = sorted({v for tri in comp_tris for v in tri})
    if len(vids) < 12:
        return False
    pts = np.asarray([all_vpos_fn(v) for v in vids], dtype=np.float64)
    q = pts - cen
    z = q @ ax
    r = np.hypot(q @ u_ax, q @ v_ax)
    mat = np.column_stack((np.ones_like(z), z))
    try:
        coef, *_ = np.linalg.lstsq(mat, r, rcond=None)
    except np.linalg.LinAlgError:
        return False
    return float(np.max(np.abs(mat @ coef - r))) > 1.5 * tol_mm


def _ring_fillet_fit(
    all_vpos_fn,
    source_verts: np.ndarray | None,
    comp_tris: list[tuple[int, int, int]],
    charts_loops: list[list[list[int]]],
    cen: np.ndarray,
    ax: np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    nr_sign: float,
    tol_mm: float,
):
    """Fit a cylindrical r(theta, z) multi-span bicubic B-spline to a folded ring patch.

    Handles smooth rings, variable-radius annular fillets, and helical blends
    that fold > 75 deg in Cartesian space yet stay radially injective around
    a revolution axis. Converts r(theta, z) to an exact 3D clamped bicubic
    Geom_BSplineSurface via Greville interpolation and verifies the resulting
    3D surface directly on dense boundaries, centroids, normals, Stage-1
    source vertices, and a deterministic 20% interior holdout CV.
    """
    from scipy.interpolate import BSpline
    from scipy.sparse import csr_matrix, diags, eye, kron, vstack
    from scipy.sparse.linalg import spsolve

    if not math.isfinite(tol_mm) or tol_mm <= 0.0 or len(comp_tris) < 24:
        return None
    int_budget = min(0.55 * tol_mm, 0.011)
    bnd_budget = min(0.35 * tol_mm, 0.0068)

    tri_arr = np.asarray(comp_tris, dtype=np.int64)
    vids, local = np.unique(tri_arr, return_inverse=True)
    local = local.reshape(-1, 3)
    pts = np.asarray([all_vpos_fn(int(vid)) for vid in vids], dtype=np.float64)
    if not np.isfinite(pts).all():
        return None

    bnd_seg_set: set[tuple[int, int]] = set()
    for loops in charts_loops:
        for lp in loops:
            nl = len(lp)
            for i in range(nl):
                u_v, w_v = lp[i], lp[(i + 1) % nl]
                bnd_seg_set.add((u_v, w_v) if u_v < w_v else (w_v, u_v))
    if not bnd_seg_set:
        return None
    bnd_vids_set = {vid for seg_e in bnd_seg_set for vid in seg_e}
    all_vids = sorted(set(vids.tolist()) | bnd_vids_set)
    all_pts = np.asarray([all_vpos_fn(int(vid)) for vid in all_vids], dtype=np.float64)
    if not np.isfinite(all_pts).all():
        return None

    a, b, c = pts[local].transpose(1, 0, 2)
    cr = np.cross(b - a, c - a)
    ln = np.linalg.norm(cr, axis=1)
    if np.any(ln <= 1e-12):
        return None
    n_tri = cr / ln[:, None]

    fast_ring = os.getenv("WAVE6_BSPLINE_RING_FAST_W23", "1") != "0"

    # Precompute internal edges ONCE (used for exact intrinsic sharp-ridge early exit
    # BEFORE any boundary/interior sampling or spline grid sweep, AND for the C2 ridge check).
    edge_owners_r: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti_r, (ta, tb, tc_i) in enumerate(comp_tris):
        for eu_i, ew_i in ((ta, tb), (tb, tc_i), (tc_i, ta)):
            edge_owners_r[(eu_i, ew_i) if eu_i < ew_i else (ew_i, eu_i)].append(ti_r)
    vid_to_loc_r = {int(vid_r): li_r for li_r, vid_r in enumerate(vids.tolist())}
    r_keys: list[tuple[int, int]] = []
    r_mids_list: list[np.ndarray] = []
    r_n0_list: list[np.ndarray] = []
    r_n1_list: list[np.ndarray] = []
    for ek_r, ow_r in edge_owners_r.items():
        if len(ow_r) == 2 and ek_r[0] in vid_to_loc_r and ek_r[1] in vid_to_loc_r:
            r_keys.append(ek_r)
            r_mids_list.append(0.5 * (pts[vid_to_loc_r[ek_r[0]]] + pts[vid_to_loc_r[ek_r[1]]]))
            r_n0_list.append(n_tri[ow_r[0]])
            r_n1_list.append(n_tri[ow_r[1]])
    r_n0_arr = np.asarray(r_n0_list, dtype=np.float64) if r_mids_list else np.empty((0, 3), dtype=np.float64)
    r_n1_arr = np.asarray(r_n1_list, dtype=np.float64) if r_mids_list else np.empty((0, 3), dtype=np.float64)
    if fast_ring and r_keys:
        if _detect_intrinsic_sharp_ridge(r_keys, r_n0_arr, r_n1_arr, dihedral_deg=20.0, min_verts=8):
            return None

    # Unwrap theta cleanly across the largest angular gap in the patch
    q_all = all_pts - cen
    z_all = q_all @ ax
    r_all = np.hypot(q_all @ u_ax, q_all @ v_ax)
    th_all = np.arctan2(q_all @ v_ax, q_all @ u_ax)
    if float(r_all.min()) <= max(tol_mm, 1e-3):
        return None
    ts_sort = np.sort(th_all)
    gaps = np.diff(np.r_[ts_sort, ts_sort[0] + 2.0 * math.pi])
    gi = int(np.argmax(gaps))
    th_gap_mid = float(ts_sort[gi] + 0.5 * gaps[gi])
    th_u_all = (th_all - th_gap_mid) % (2.0 * math.pi)
    th_span = float(np.ptp(th_u_all))
    z_span = float(np.ptp(z_all))
    if th_span < math.radians(15.0) or z_span < max(tol_mm, 1e-3):
        return None

    # Verify no triangle wraps across the angular branch cut
    q_v = pts - cen
    th_u_v = (np.arctan2(q_v @ v_ax, q_v @ u_ax) - th_gap_mid) % (2.0 * math.pi)
    if float(np.max(np.ptp(th_u_v[local], axis=1))) > math.pi:
        return None

    # Verify radial injectivity across all triangles
    tc = (a + b + c) / 3.0
    qt = tc - cen
    rv = qt - np.outer(qt @ ax, ax)
    rt = np.linalg.norm(rv, axis=1)
    if float(rt.min()) <= max(tol_mm, 1e-3):
        return None
    n_r = np.sum(n_tri * (rv / rt[:, None]), axis=1)
    if not (np.all(n_r >= 0.22) or np.all(n_r <= -0.22)):
        return None
    sign_val = 1.0 if float(n_r.mean()) > 0.0 else -1.0
    if sign_val * nr_sign < 0.0:
        nr_sign = sign_val

    pad_t = 0.03 * th_span
    pad_z = 0.03 * z_span
    th0 = float(th_u_all.min()) - pad_t
    th_len = th_span + 2.0 * pad_t
    z0 = float(z_all.min()) - pad_z
    z_len = z_span + 2.0 * pad_z

    def _to_uvz(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qq = arr - cen
        zz = qq @ ax
        xx = qq @ u_ax
        yy = qq @ v_ax
        rr = np.hypot(xx, yy)
        tt = (np.arctan2(yy, xx) - th_gap_mid) % (2.0 * math.pi)
        u_raw = (tt - th0) / th_len
        # Flip u for inward-facing rings so dS/du x dS/dv matches tri normals
        u_out = u_raw if nr_sign > 0.0 else (1.0 - u_raw)
        v_out = (zz - z0) / z_len
        return u_out, v_out, rr

    def _u_to_theta(u_val: np.ndarray) -> np.ndarray:
        u_raw = u_val if nr_sign > 0.0 else (1.0 - u_val)
        return th_gap_mid + th0 + u_raw * th_len

    # Arc-length adaptive sampling along boundary and cut segments
    r_med = float(np.median(r_all))
    arc_th = r_med * th_len
    b_step = max(min(arc_th, z_len) * 0.025, tol_mm)
    bnd_segs = sorted(bnd_seg_set)
    p0b = np.asarray([all_vpos_fn(u_v) for u_v, _ in bnd_segs], dtype=np.float64)
    p1b = np.asarray([all_vpos_fn(w_v) for _, w_v in bnd_segs], dtype=np.float64)
    elens = np.linalg.norm(p1b - p0b, axis=1)
    b_fit_list: list[np.ndarray] = []
    b_chk_list: list[np.ndarray] = []
    if fast_ring:
        nfs = np.clip(np.ceil(elens / b_step).astype(np.int64), 1, 32)
        for nf_val in np.unique(nfs):
            m_nf = nfs == nf_val
            p0_m, p1_m = p0b[m_nf], p1b[m_nf]
            nf_i = int(nf_val)
            if nf_i > 1:
                t_f = np.linspace(0.0, 1.0, nf_i + 1)[1:-1]
                b_fit_list.append(
                    (p0_m[:, None, :] * (1.0 - t_f)[None, :, None]
                     + p1_m[:, None, :] * t_f[None, :, None]).reshape(-1, 3)
                )
            else:
                b_fit_list.append(0.5 * (p0_m + p1_m))
            nc_i = max(8, min(64, nf_i * 2))
            t_c = np.linspace(0.0, 1.0, nc_i + 1)[1:-1]
            b_chk_list.append(
                (p0_m[:, None, :] * (1.0 - t_c)[None, :, None]
                 + p1_m[:, None, :] * t_c[None, :, None]).reshape(-1, 3)
            )
    else:
        for p0, p1, el in zip(p0b, p1b, elens):
            nf = max(1, min(32, int(math.ceil(float(el) / b_step))))
            if nf > 1:
                t_f = np.linspace(0.0, 1.0, nf + 1)[1:-1]
                b_fit_list.append(p0[None] * (1.0 - t_f)[:, None] + p1[None] * t_f[:, None])
            else:
                b_fit_list.append((0.5 * (p0 + p1))[None])
            nc = max(8, min(64, nf * 2))
            t_c = np.linspace(0.0, 1.0, nc + 1)[1:-1]
            b_chk_list.append(p0[None] * (1.0 - t_c)[:, None] + p1[None] * t_c[:, None])
    b_fit_pts = np.vstack(b_fit_list)
    b_chk_pts = np.vstack(b_chk_list)

    int_extra_list: list[np.ndarray] = [tc]
    for p0, p1 in ((a, b), (b, c), (c, a)):
        int_extra_list.append(0.5 * (p0 + p1))
        el = np.linalg.norm(p1 - p0, axis=1)
        long_idx = np.where(el > 4.0 * b_step)[0]
        if len(long_idx):
            if fast_ring:
                nfs_i = np.clip(np.ceil(el[long_idx] / (2.0 * b_step)).astype(np.int64), 2, 16)
                for nf_val in np.unique(nfs_i):
                    sel = long_idx[nfs_i == nf_val]
                    tf = np.linspace(0.0, 1.0, int(nf_val) + 1)[1:-1]
                    int_extra_list.append(
                        (p0[sel, None, :] * (1.0 - tf)[None, :, None]
                         + p1[sel, None, :] * tf[None, :, None]).reshape(-1, 3)
                    )
            else:
                for li in long_idx:
                    nf = min(16, int(math.ceil(float(el[li]) / (2.0 * b_step))))
                    tf = np.linspace(0.0, 1.0, nf + 1)[1:-1]
                    int_extra_list.append(p0[li][None] * (1.0 - tf)[:, None] + p1[li][None] * tf[:, None])
    int_extra_pts = np.vstack(int_extra_list)

    is_bv = np.asarray([int(vid) in bnd_vids_set for vid in all_vids], dtype=bool)
    u_v, v_v, r_v = _to_uvz(all_pts)
    bfu, bfv, bfr = _to_uvz(b_fit_pts)
    bcu, bcv, _ = _to_uvz(b_chk_pts)
    eu, ev, er = _to_uvz(int_extra_pts)
    tu, tv, _ = _to_uvz(tc)

    all_u = np.concatenate((u_v, bfu, eu))
    all_v = np.concatenate((v_v, bfv, ev))
    all_r = np.concatenate((r_v, bfr, er))
    fit_pts_3d = np.vstack((all_pts, b_fit_pts, int_extra_pts))
    if (np.min(all_u) < 0.0 or np.max(all_u) > 1.0
            or np.min(all_v) < 0.0 or np.max(all_v) > 1.0):
        return None
    weights = np.concatenate((
        np.where(is_bv, 8.0, 2.0),
        np.full(len(bfu), 8.0, dtype=np.float64),
        np.full(len(eu), 1.0, dtype=np.float64),
    ))
    is_bnd = np.zeros(len(all_u), dtype=bool)
    is_bnd[:len(u_v)] = is_bv
    is_bnd[len(u_v):len(u_v) + len(bfu)] = True
    r_ptp = float(np.ptp(r_v))
    r_cap = 10.0 * max(r_ptp, tol_mm) + 10.0 * tol_mm

    src_data = None
    if source_verts is not None:
        n_src = len(source_verts)
        src_mask = vids < n_src
        if np.any(src_mask):
            src_pts = source_verts[vids[src_mask]]
            if np.isfinite(src_pts).all():
                su_s, sv_s, _ = _to_uvz(src_pts)
                if (np.min(su_s) >= 0.0 and np.max(su_s) <= 1.0
                        and np.min(sv_s) >= 0.0 and np.max(sv_s) <= 1.0):
                    src_data = (su_s, sv_s, src_pts)

    # Ensure cubic B-spline representation of circular arc stays far below bnd_budget
    trig_target = max(min(0.0005, 0.025 * tol_mm), 1e-6)
    nu_min = max(6, min(64, int(math.ceil(th_len * (r_med / (384.0 * trig_target)) ** 0.25))))
    candidates: list[tuple[int, int]] = []
    for nu_b, nv_b in ((16, 8), (20, 10), (24, 8), (24, 12), (32, 12), (32, 16), (40, 16), (48, 16), (56, 20)):
        cand = (min(64, max(nu_min, nu_b)), nv_b)
        if cand not in candidates:
            candidates.append(cand)

    mu_r = mv_r = None
    if r_mids_list:
        mu_r, mv_r, _ = _to_uvz(np.asarray(r_mids_list, dtype=np.float64))

    int_vert_idx = np.where(~is_bv)[0]
    for nu, nv in candidates:
        sites_u = np.linspace(0.0, 1.0, nu + 1)[1:-1]
        sites_v = np.linspace(0.0, 1.0, nv + 1)[1:-1]
        ku = np.r_[[0.0] * 4, sites_u, [1.0] * 4]
        kv = np.r_[[0.0] * 4, sites_v, [1.0] * 4]
        su, sv = len(ku) - 4, len(kv) - 4
        if su * sv > 2200 or len(all_vids) < max(24, (su * sv) // 2):
            continue
        sp_u = BSpline(ku, np.eye(su), 3)
        sp_v = BSpline(kv, np.eye(sv), 3)
        sx = min(arc_th, z_len) / max(arc_th, 1e-9)
        sy = min(arc_th, z_len) / max(z_len, 1e-9)
        d1u = csr_matrix(sp_u.derivative(1).c[:su - 1] * sx)
        d2u = csr_matrix(sp_u.derivative(2).c[:su - 2] * (sx * sx))
        d1v = csr_matrix(sp_v.derivative(1).c[:sv - 1] * sy)
        d2v = csr_matrix(sp_v.derivative(2).c[:sv - 2] * (sy * sy))
        bend = vstack([kron(d2u, eye(sv)), kron(eye(su), d2v), math.sqrt(2.0) * kron(d1u, d1v)]).tocsr()
        btb = bend.T @ bend
        if fast_ring:
            design = _tensor_cubic_design_csr(all_u, all_v, ku, kv)
        else:
            design = csr_matrix((sp_u(all_u)[:, :, None] * sp_v(all_v)[:, None, :]).reshape(len(all_u), -1))
        w_mat = diags(weights)
        dtwd = design.T @ w_mat @ design
        dtwr = design.T @ (w_mat @ all_r)

        gu = np.convolve(ku[1:-1], np.ones(3) / 3.0, mode="valid")
        gv = np.convolve(kv[1:-1], np.ones(3) / 3.0, mode="valid")
        bu_g = sp_u(gu)
        bv_g = sp_v(gv)
        th_g = _u_to_theta(gu)
        z_g = z0 + gv * z_len
        cos_g = np.cos(th_g)
        sin_g = np.sin(th_g)
        rad_g = cos_g[:, None] * u_ax[None, :] + sin_g[:, None] * v_ax[None, :]

        bc_basis = None
        src_basis = None
        t_basis = None
        r_basis = None

        for lam in (1e-6, 1e-7, 1e-8):
            try:
                coeffs = spsolve((dtwd + lam * btb).tocsc(), dtwr)
            except Exception:
                continue
            if not np.isfinite(coeffs).all() or float(np.ptp(coeffs)) > r_cap:
                continue
            r_err = np.abs(design @ coeffs - all_r)
            if float(r_err[~is_bnd].max()) > int_budget * 1.5 and float(r_err[is_bnd].max()) > bnd_budget * 1.5:
                continue
            coef_2d = coeffs.reshape(su, sv)
            r_grid = bu_g @ coef_2d @ bv_g.T
            if float(np.min(r_grid)) <= max(tol_mm, 1e-3) or float(np.ptp(r_grid)) > r_cap:
                continue
            p_grid = cen[None, None, :] + r_grid[:, :, None] * rad_g[:, None, :] + z_g[None, :, None] * ax[None, None, :]
            try:
                tmp_p = np.linalg.solve(bu_g, p_grid.reshape(su, sv * 3)).reshape(su, sv, 3)
                poles_3d = np.linalg.solve(bv_g, np.transpose(tmp_p, (1, 0, 2)).reshape(sv, su * 3)).reshape(sv, su, 3)
                poles_3d = np.transpose(poles_3d, (1, 0, 2))
            except np.linalg.LinAlgError:
                continue
            if not np.isfinite(poles_3d).all():
                continue

            # Verify the actual 3D Geom_BSplineSurface directly (not just scalar r)
            if fast_ring:
                fit_pred = design @ poles_3d.reshape(su * sv, 3)
            else:
                fit_pred = _eval_cyl_bspline_poles(sp_u, sp_v, all_u, all_v, poles_3d)
            d3 = np.linalg.norm(fit_pred - fit_pts_3d, axis=1)
            max_i = float(d3[~is_bnd].max()) if np.any(~is_bnd) else 0.0
            max_b = float(d3[is_bnd].max()) if np.any(is_bnd) else 0.0
            if max_i > int_budget or max_b > bnd_budget:
                continue

            if fast_ring:
                if bc_basis is None:
                    bc_basis = (*_cubic_bspline_basis_sparse(bcu, ku, 0), *_cubic_bspline_basis_sparse(bcv, kv, 0))
                bc_pred = _eval_cyl_bspline_poles_fast(*bc_basis, poles_3d)
            else:
                bc_pred = _eval_cyl_bspline_poles(sp_u, sp_v, bcu, bcv, poles_3d)
            if float(np.linalg.norm(bc_pred - b_chk_pts, axis=1).max()) > bnd_budget:
                continue

            if src_data is not None:
                if fast_ring:
                    if src_basis is None:
                        src_basis = (*_cubic_bspline_basis_sparse(src_data[0], ku, 0), *_cubic_bspline_basis_sparse(src_data[1], kv, 0))
                    s_pred = _eval_cyl_bspline_poles_fast(*src_basis, poles_3d)
                else:
                    s_pred = _eval_cyl_bspline_poles(sp_u, sp_v, src_data[0], src_data[1], poles_3d)
                if float(np.linalg.norm(s_pred - src_data[2], axis=1).max()) > max(int_budget, 0.70 * tol_mm):
                    continue

            if fast_ring:
                if t_basis is None:
                    cu_t, vu_t = _cubic_bspline_basis_sparse(tu, ku, 0)
                    _, vdu_t = _cubic_bspline_basis_sparse(tu, ku, 1)
                    cv_t, vv_t = _cubic_bspline_basis_sparse(tv, kv, 0)
                    _, vdv_t = _cubic_bspline_basis_sparse(tv, kv, 1)
                    t_basis = (cu_t, vu_t, vdu_t, cv_t, vv_t, vdv_t)
                cu_t, vu_t, vdu_t, cv_t, vv_t, vdv_t = t_basis
                p_loc_t = poles_3d[cu_t[:, :, None], cv_t[:, None, :]]
                pu = np.einsum("ni,nijk,nj->nk", vdu_t, p_loc_t, vv_t)
                pv = np.einsum("ni,nijk,nj->nk", vu_t, p_loc_t, vdv_t)
            else:
                pu = np.einsum("ni,ijk,nj->nk", sp_u.derivative(1)(tu), poles_3d, sp_v(tv))
                pv = np.einsum("ni,ijk,nj->nk", sp_u(tu), poles_3d, sp_v.derivative(1)(tv))
            n_s = np.cross(pu, pv)
            n_sl = np.linalg.norm(n_s, axis=1)
            if np.any(n_sl <= 1e-12):
                continue
            n_s /= n_sl[:, None]
            ang = np.degrees(np.arccos(np.clip(np.sum(n_s * n_tri, axis=1), -1.0, 1.0)))
            if float(ang.max()) > 8.0 or float(np.percentile(ang, 99)) > 5.0 or float(np.median(ang)) > 2.5:
                continue

            # Reject continuous internal sharp ridges (e.g. an unsplit 20-25 deg cone-cylinder
            # seam that a dense C2 spline could otherwise bevel inside tolerance).
            if r_mids_list:
                if fast_ring:
                    if r_basis is None:
                        cu_r, vu_r = _cubic_bspline_basis_sparse(mu_r, ku, 0)
                        _, vdu_r = _cubic_bspline_basis_sparse(mu_r, ku, 1)
                        cv_r, vv_r = _cubic_bspline_basis_sparse(mv_r, kv, 0)
                        _, vdv_r = _cubic_bspline_basis_sparse(mv_r, kv, 1)
                        r_basis = (cu_r, vu_r, vdu_r, cv_r, vv_r, vdv_r)
                    cu_r, vu_r, vdu_r, cv_r, vv_r, vdv_r = r_basis
                    p_loc_r = poles_3d[cu_r[:, :, None], cv_r[:, None, :]]
                    pu_r = np.einsum("ni,nijk,nj->nk", vdu_r, p_loc_r, vv_r)
                    pv_r = np.einsum("ni,nijk,nj->nk", vu_r, p_loc_r, vdv_r)
                else:
                    pu_r = np.einsum("ni,ijk,nj->nk", sp_u.derivative(1)(mu_r), poles_3d, sp_v(mv_r))
                    pv_r = np.einsum("ni,ijk,nj->nk", sp_u(mu_r), poles_3d, sp_v.derivative(1)(mv_r))
                ns_r = np.cross(pu_r, pv_r)
                ns_rl = np.linalg.norm(ns_r, axis=1)
                if np.any(ns_rl <= 1e-12):
                    continue
                ns_r /= ns_rl[:, None]
                am_r = np.maximum(
                    np.degrees(np.arccos(np.clip(np.sum(ns_r * r_n0_arr, axis=1), -1.0, 1.0))),
                    np.degrees(np.arccos(np.clip(np.sum(ns_r * r_n1_arr, axis=1), -1.0, 1.0))),
                )
                hot_adj: dict[int, list[int]] = defaultdict(list)
                for hi_r in np.where(am_r > 10.0)[0]:
                    hu_r, hw_r = r_keys[int(hi_r)]
                    hot_adj[hu_r].append(hw_r)
                    hot_adj[hw_r].append(hu_r)
                if hot_adj:
                    vis_r: set[int] = set()
                    is_ridge = False
                    for hs_r in hot_adj:
                        if hs_r in vis_r:
                            continue
                        q_r = deque([hs_r])
                        vis_r.add(hs_r)
                        cnt_r = 0
                        while q_r:
                            hx_r = q_r.popleft()
                            cnt_r += 1
                            if cnt_r >= 8:
                                is_ridge = True
                                break
                            for hn_r in hot_adj[hx_r]:
                                if hn_r not in vis_r:
                                    vis_r.add(hn_r)
                                    q_r.append(hn_r)
                        if is_ridge:
                            break
                    if is_ridge:
                        continue

            if len(int_vert_idx) >= 5:
                ho_mask = np.zeros(len(all_u), dtype=bool)
                ho_mask[int_vert_idx[::5]] = True
                w_tr = diags(np.where(ho_mask, 0.0, weights))
                try:
                    coef_ho = spsolve((design.T @ w_tr @ design + lam * btb).tocsc(), design.T @ (w_tr @ all_r))
                except Exception:
                    continue
                if not np.isfinite(coef_ho).all():
                    continue
                if float(np.abs(design[ho_mask] @ coef_ho - all_r[ho_mask]).max()) > int_budget:
                    continue

            return poles_3d, (sites_u, sites_v), _to_uvz, (tc[0], n_tri[0])
    return None


def _build_3d_bspline_surface(poles_3d: np.ndarray, grid: tuple[np.ndarray, np.ndarray], deg: int = 3) -> Geom_BSplineSurface:
    """Build a clamped tensor-product Geom_BSplineSurface from explicit 3D poles."""
    _, ku, mu = _clamped_axis(grid[0])
    _, kv, mv = _clamped_axis(grid[1])
    su, sv, _ = poles_3d.shape
    poles = TColgp_Array2OfPnt(1, su, 1, sv)
    for i in range(su):
        for j in range(sv):
            pt = poles_3d[i, j]
            poles.SetValue(i + 1, j + 1, gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])))
    return Geom_BSplineSurface(poles, ku, kv, mu, mv, deg, deg)


def _make_cubic_pcurve(crv_ad, t0: float, t1: float, _to_uvz) -> Geom2d_BSplineCurve:
    """Build an exact-endpoint clamped cubic 2D pcurve for a curved surface chart."""
    ts4 = np.linspace(t0, t1, 4)
    pts4 = np.asarray([crv_ad.Value(float(t)).Coord() for t in ts4], dtype=np.float64)
    u4, v4, _ = _to_uvz(pts4)
    uv4 = np.column_stack((u4, v4))
    # Solve clamped cubic Bernstein interpolation at s = (0, 1/3, 2/3, 1)
    bmat = _bernstein_1d(np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]), 3)
    cp = np.linalg.solve(bmat, uv4)
    poles2d = TColgp_Array1OfPnt2d(1, 4)
    for i in range(4):
        poles2d.SetValue(i + 1, gp_Pnt2d(float(cp[i, 0]), float(cp[i, 1])))
    k2d = TColStd_Array1OfReal(1, 2)
    k2d.SetValue(1, t0)
    k2d.SetValue(2, t1)
    m2d = TColStd_Array1OfInteger(1, 2)
    m2d.SetValue(1, 4)
    m2d.SetValue(2, 4)
    return Geom2d_BSplineCurve(poles2d, k2d, m2d, 3)


def _build_bspline_height_surface(
    origin: np.ndarray,
    frame: np.ndarray,
    lengths: np.ndarray,
    coeffs: np.ndarray,
    deg: int,
    grid=None,
) -> Geom_BSplineSurface:
    """Build an exact clamped tensor product over an affine UV chart."""
    if grid is None:
        u = v = [i / float(deg) for i in range(deg + 1)]
    else:
        u, ku, mu = _clamped_axis(grid[0])
        v, kv, mv = _clamped_axis(grid[1])
    c_grid = coeffs.reshape(len(u), len(v))
    poles = TColgp_Array2OfPnt(1, len(u), 1, len(v))
    for i, fu in enumerate(u):
        for j, fv in enumerate(v):
            pt = (
                origin
                + (fu * lengths[0]) * frame[0]
                + (fv * lengths[1]) * frame[1]
                + float(c_grid[i, j]) * frame[2]
            )
            poles.SetValue(i + 1, j + 1, gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])))

    if grid is not None:
        return Geom_BSplineSurface(poles, ku, kv, mu, mv, deg, deg)
    knots = TColStd_Array1OfReal(1, 2)
    knots.SetValue(1, 0.0)
    knots.SetValue(2, 1.0)
    mults = TColStd_Array1OfInteger(1, 2)
    mults.SetValue(1, deg + 1)
    mults.SetValue(2, deg + 1)
    return Geom_BSplineSurface(poles, knots, knots, mults, mults, deg, deg)


def _smooth_runs(keys, points, blocked, max_turn_deg=18.0):
    """Walk open, unbranched runs. A smooth closed ring has no safe anchor."""
    neighbors = defaultdict(list)
    for a, b in keys:
        neighbors[a].append(b)
        neighbors[b].append(a)
    stops = set(blocked)
    cosine = math.cos(math.radians(max_turn_deg))
    for v, adj in neighbors.items():
        if len(adj) != 2:
            stops.add(v)
            continue
        u, w = adj
        left, right = points[v] - points[u], points[w] - points[v]
        scale = np.linalg.norm(left) * np.linalg.norm(right)
        if not scale or left @ right < scale * cosine:
            stops.add(v)
    for start in sorted(stops.intersection(neighbors)):
        for nxt in neighbors[start]:
            run = [start, nxt]
            while run[-1] not in stops:
                a, b = neighbors[run[-1]]
                run.append(b if a == run[-2] else a)
            if len(run) >= 4 and start < run[-1]:
                yield run


def _children(shape):
    it = TopoDS_Iterator(shape, False, False)
    while it.More():
        yield it.Value()
        it.Next()


def _splice_face(face, chain, edge, builder):
    """Copy only containers. Keep each wire's local orientation and all other TShapes."""
    result = TopoDS.Face_s(face.EmptyCopied().Oriented(TopAbs_FORWARD))
    seen = 0
    for wire in _children(face):
        replacement = wire.EmptyCopied().Oriented(TopAbs_FORWARD)
        count = 0
        for old in _children(wire):
            index = chain.FindIndex(old)
            if not index:
                builder.Add(replacement, old)
                continue
            if not count:
                forward = old.Orientation() == chain.FindKey(index).Orientation()
                builder.Add(replacement, edge if forward else edge.Reversed())
            count += 1
        if count and count != chain.Extent():
            raise ValueError("chain spans multiple wires")
        seen += count
        replacement.Closed(wire.Closed())
        builder.Add(result, replacement.Oriented(wire.Orientation()) if count else wire)
    if seen != chain.Extent():
        raise ValueError("missing or repeated chord")
    return TopoDS.Face_s(result.Oriented(face.Orientation()))


def _trim_samples(face, chain):
    """Reuse the existing trim's UV branch, including the winding on periodic supports."""
    samples = []
    for item in chain:
        edge = TopoDS.Edge_s(item)
        pc = BRepAdaptor_Curve2d(edge, face)
        a, b = pc.FirstParameter(), pc.LastParameter()
        if edge.Orientation() != TopAbs_FORWARD:
            a, b = b, a
        if not samples:
            samples.append(pc.Value(a).Coord())
        samples.append(pc.Value(b).Coord())
    uv = np.asarray(samples)
    surface = BRep_Tool.Surface_s(face)
    if surface.IsUPeriodic():
        uv[:, 0] = np.unwrap(uv[:, 0], period=surface.UPeriod())
    if surface.IsVPeriodic():
        uv[:, 1] = np.unwrap(uv[:, 1], period=surface.VPeriod())
    return uv


def _fit_boundary(points, faces, chain, anchors, gap_limit):
    """Interpolate one C2 cubic in (XYZ, UV1, UV2), then bound error on both supports."""
    from scipy.interpolate import make_interp_spline

    step = np.diff(points, axis=0)
    lengths = np.linalg.norm(step, axis=1)
    t = np.r_[0., lengths.cumsum()]
    t /= t[-1]
    data = np.column_stack([points, *(_trim_samples(f, chain) for f in faces)])
    # Keep subdivided source crease samples exactly. Avoid interpolating noisy
    # subdivision points when the original samples already determine the cubic.
    if len(anchors) < 4:
        anchors = np.arange(len(t))
    spline = make_interp_spline(t[anchors], data[anchors], k=3)
    fractions = np.linspace(0., 1., 9)
    ts = t[:-1, None] + np.diff(t)[:, None] * fractions
    samples = spline(ts)
    reference = points[:-1, None] + step[:, None] * fractions[None, :, None]
    error = np.linalg.norm(samples[:, :, :3] - reference, axis=-1)
    tangents = spline(ts, nu=1)[:, :, :3]
    projections = np.einsum("ijk,ik->ij", tangents, step)
    if (not np.isfinite(samples).all() or error.max() > gap_limit
            or np.any(projections <= 0.9 * lengths[:, None] * np.linalg.norm(tangents, axis=-1))):
        raise ValueError("boundary excursions or reversals")

    knots, mults = np.unique(spline.t, return_counts=True)
    k = TColStd_Array1OfReal(1, len(knots))
    m = TColStd_Array1OfInteger(1, len(knots))
    for i, (u, mult) in enumerate(zip(knots, mults), 1):
        k.SetValue(i, float(u))
        m.SetValue(i, int(mult))
    poles = TColgp_Array1OfPnt(1, len(spline.c))
    for i, row in enumerate(spline.c, 1):
        poles.SetValue(i, gp_Pnt(*row[:3]))
    curve = Geom_BSplineCurve(poles, k, m, 3)
    pcurves = []
    max_gap = 0.
    checks = np.unique(ts)
    for face, offset in zip(faces, (3, 5)):
        surface = BRep_Tool.Surface_s(face)
        uv = TColgp_Array1OfPnt2d(1, len(spline.c))
        for i, row in enumerate(spline.c, 1):
            uv.SetValue(i, gp_Pnt2d(*row[offset:offset + 2]))
        pc = Geom2d_BSplineCurve(uv, k, m, 3)
        pcurves.append(pc)
        for u in checks:
            q = pc.Value(u)
            gap = curve.Value(u).Distance(surface.Value(q.X(), q.Y()))
            if not math.isfinite(gap) or gap > gap_limit:
                raise ValueError("trim exceeds support gap")
            max_gap = max(max_gap, gap)
    return curve, pcurves, max_gap


def _boundary_edge(ctx, faces, run, anchors):
    """Attach the new representations only to a fresh edge. Never update old tolerances."""
    cap = min(0.008, 0.5 * ctx.cfg.tolerance_mm)
    ends = [ctx.v_cache[run[i]] for i in (0, -1)]
    if any(BRep_Tool.Tolerance_s(v) > cap for v in ends):
        raise ValueError("endpoint tolerance")
    chain = TopTools_IndexedMapOfShape()
    for a, b in zip(run, run[1:]):
        chord = ctx.chord_cache[min(a, b), max(a, b)]
        chain.Add(chord if a < b else chord.Reversed())
    points = np.array([BRep_Tool.Pnt_s(ctx.v_cache[v]).Coord() for v in run])
    curve, pcs, gap = _fit_boundary(points, faces, chain, anchors, cap * 0.5)
    tol = 1.15 * gap + 1.e-7
    builder = BRep_Builder()
    edge = TopoDS_Edge()
    builder.MakeEdge(edge, curve, tol)
    for v, orientation, t in zip(ends, (TopAbs_FORWARD, TopAbs_REVERSED), (0., 1.)):
        if curve.Value(t).Distance(BRep_Tool.Pnt_s(v)) > 1.e-7:
            raise ValueError("boundary endpoint mismatch")
        builder.Add(edge, v.Oriented(orientation))
    for pc, face in zip(pcs, faces):
        builder.UpdateEdge(edge, pc, face, tol)
    builder.Range(edge, 0., 1.)
    builder.SameRange(edge, True)
    builder.SameParameter(edge, True)
    if BRep_Tool.Tolerance_s(edge) > cap or not BRepCheck_Analyzer(edge).IsValid():
        raise ValueError("invalid boundary edge")
    return chain, edge


def _commit_trims(ctx, faces, edits, areas):
    """Stage all incident trims privately and validate every changed face once."""
    builder = BRep_Builder()
    offset = len(ctx.retained_faces)
    candidates = {}
    for pair, chain, edge in edits:
        for i in pair:
            candidates[i] = _splice_face(candidates.get(i, faces[i]), chain, edge, builder)
    area = ctx.helpers["measure_area"]
    for i, candidate in candidates.items():
        if not BRepCheck_Analyzer(candidate).IsValid():
            raise ValueError("invalid trimmed face")
        if i not in areas:
            areas[i] = area(faces[i])
        if not math.isclose(areas[i], area(candidate), rel_tol=0.005):
            raise ValueError("trim area mismatch")

    for i, new in candidates.items():
        faces[i] = new
        if i < offset:
            ctx.retained_faces[i] = new
        else:
            unit, _ = ctx.analytic_faces[i - offset]
            ctx.analytic_faces[i - offset] = (unit, new)


def _smooth_boundaries(ctx, first_patch, areas=None):
    """Use actual edge incidence, including seams, before sewing. Leave unit loops intact."""
    faces = ctx.retained_faces + [f for _, f in ctx.analytic_faces]
    offset = len(ctx.retained_faces)
    edge_ids = TopTools_IndexedMapOfShape()
    owners = defaultdict(list)
    degree = Counter()
    vertex_ids = TopTools_IndexedMapOfShape()
    for i, face in enumerate(faces):
        it = TopExp_Explorer(face, TopAbs_EDGE)
        while it.More():
            edge = it.Current()
            eid = edge_ids.Add(edge)
            if eid not in owners:
                for v in _children(edge):
                    degree[vertex_ids.Add(v)] += 1
            owners[eid].append(i)
            it.Next()

    blocked = ctx.seam_vertices | ctx.tight_ret_corners | ctx.locked_exact_v
    blocked.update(v for v, shape in ctx.v_cache.items() if degree[vertex_ids.FindIndex(shape)] != 2)
    # Unbuilt fallback faces can also form T-junctions.
    for i, tri in enumerate(ctx.ret_work_faces):
        if i not in ctx.consumed_ret_tris:
            blocked.update(tri)
    for i in ctx.split_ret_tris:
        blocked.update(ctx.faces[i])
    protected = {tuple(sorted(pair)) for pair in ctx.prot_set}
    protected.update(tuple(sorted(pair)) for pair in getattr(ctx.seg, "protected_edges", ()))
    # A protected *live* edge is never eligible. Subdivided parents are
    # source creases, not live edges. Retain all their original interpolation
    # sites and stop at the ends or branches of each such crease.
    crease_degree = Counter()
    for key in protected:
        if key in ctx.curved_subdiv_chains and key not in ctx.chord_cache:
            crease_degree.update(key)
        else:
            blocked.update(key)
    blocked.update(v for v, n in crease_degree.items() if n != 2)
    groups = defaultdict(list)
    for key, chord in ctx.chord_cache.items():
        pair = owners.get(edge_ids.FindIndex(chord))
        if (not pair or len(pair) != 2 or pair[0] == pair[1] or key in protected
                or not first_patch <= pair[0] < offset):
            continue
        if BRepAdaptor_Curve(chord).GetType() == GeomAbs_Line:
            groups[tuple(pair)].append(key)

    # Optional homogeneous smooth protected crease chains (e.g. sharp BSpline-Cylinder
    # rims whose polyline vertices trace a smooth C2 3D curve between corners/junctions).
    corner_split = os.getenv("WAVE6_BSPLINE_CORNER_SPLIT_CURVES", "1") != "0"
    prot_groups = defaultdict(list)
    unprot_verts = set()
    if corner_split:
        for key, chord in ctx.chord_cache.items():
            pair = owners.get(edge_ids.FindIndex(chord))
            if (not pair or len(pair) != 2 or pair[0] == pair[1]
                    or not first_patch <= pair[0] < offset):
                continue
            if key not in protected:
                unprot_verts.update(key)
                continue
            if (key not in ctx.absorbed_edges
                    and BRepAdaptor_Curve(chord).GetType() == GeomAbs_Line):
                prot_groups[tuple(pair)].append(key)

    all_point_keys = list(groups.values()) + list(prot_groups.values())
    points = {v: np.array(BRep_Tool.Pnt_s(ctx.v_cache[v]).Coord())
              for keys in all_point_keys for key in keys for v in key}
    inserted = {v for ids in ctx.curved_subdiv_chains.values() for v in ids[1:-1]}
    edits = []
    prot_edit_flags = []
    rejected = 0
    allowed_types = (
        GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Plane, GeomAbs_Sphere,
        GeomAbs_Torus, GeomAbs_BSplineSurface,
    )
    for pair, keys in groups.items():
        if BRepAdaptor_Surface(faces[pair[1]]).GetType() not in allowed_types:
            continue
        for run in _smooth_runs(keys, points, blocked):
            anchors = [i for i, v in enumerate(run) if i in (0, len(run) - 1) or v not in inserted]
            try:
                chain, edge = _boundary_edge(ctx, [faces[i] for i in pair], run, anchors)
                edits.append((pair, chain, edge))
                prot_edit_flags.append(False)
            except Exception:
                rejected += 1

    if prot_groups:
        prot_blocked = (ctx.seam_vertices | ctx.tight_ret_corners | ctx.locked_exact_v | unprot_verts)
        prot_blocked.update(v for v, shape in ctx.v_cache.items() if degree[vertex_ids.FindIndex(shape)] != 2)
        for i, tri in enumerate(ctx.ret_work_faces):
            if i not in ctx.consumed_ret_tris:
                prot_blocked.update(tri)
        for i in ctx.split_ret_tris:
            prot_blocked.update(ctx.faces[i])
        for pair, keys in prot_groups.items():
            if BRepAdaptor_Surface(faces[pair[1]]).GetType() not in allowed_types:
                continue
            for run in _smooth_runs(keys, points, prot_blocked):
                anchors = [i for i, v in enumerate(run) if i in (0, len(run) - 1) or v not in inserted]
                try:
                    chain, edge = _boundary_edge(ctx, [faces[i] for i in pair], run, anchors)
                    edits.append((pair, chain, edge))
                    prot_edit_flags.append(True)
                except Exception:
                    rejected += 1

    # A cylinder may own many runs. Check the final trims together first,
    # bisecting failed transactions until the offending chain is isolated.
    # Compare to the initial areas even on retries to bound cumulative drift.
    areas = {} if areas is None else areas
    tagged = list(zip(edits, prot_edit_flags))
    pending = [tagged] if tagged else []
    applied = 0
    prot_applied = 0
    while pending:
        batch = pending.pop()
        try:
            _commit_trims(ctx, faces, [e for e, _ in batch], areas)
            applied += len(batch)
            prot_applied += sum(1 for _, is_p in batch if is_p)
        except Exception:
            if len(batch) == 1:
                rejected += 1
            else:
                mid = len(batch) // 2
                pending.extend((batch[mid:], batch[:mid]))
    if corner_split and prot_applied:
        ctx.compaction["bspline_prot_curves"] = (
            int(ctx.compaction.get("bspline_prot_curves", 0)) + prot_applied
        )
    return applied, rejected


class FreeformBSplinePass:
    """Opt-in smooth B-Spline surface fitting for non-elementary retained_facet patches."""

    name = "pass_freeform_bspline_fit"
    phase = "post_build_precluster"
    category = "freeform_bspline"
    version = "1.0.0"
    priority = 15
    target_features = ["has_retained_facets"]

    def guard(self, ctx: V2PassContext) -> bool:
        if not bool(getattr(ctx.cfg, "allow_bspline_freeform", False)):
            return False
        # STRICT SEPARATION: Only run when Stage 1 explicitly classified non-elementary
        # freeform surfaces (`r.kind == "retained_facet"`). NEVER run on Stage 2 demoted
        # or locally peeled analytic fallback triangles!
        if len(ctx.stage1_freeform_tris) < 4:
            return False
        return (len(ctx.ret_work_faces) + len(ctx.split_ret_tris)) >= 4

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        if not self.guard(ctx):
            return {"applied": 0, "rolled_back": 0, "notes": "no eligible freeform patches"}
        smooth = os.getenv("WAVE6_BSPLINE_SMOOTH_BOUNDARIES", "1") != "0"
        saddle = os.getenv("WAVE6_BSPLINE_SADDLE_FIT", "1") != "0"
        fillet_patch = os.getenv("WAVE6_BSPLINE_FILLET_PATCH", "1") != "0"
        ring_fillet = os.getenv("WAVE6_BSPLINE_RING_FILLET", "1") != "0"
        ring_ridge_split = os.getenv("WAVE6_BSPLINE_RING_RIDGE_SPLIT_W23", "1") != "0"
        witness_guard_w24 = os.getenv("WAVE6_FREEFORM_WITNESS_GUARD_W24", "1") != "0"
        blacklist_keys: set[tuple[int, int, int]] = (
            set(ctx.helpers.get("freeform_blacklist_tri_keys") or ())
            if witness_guard_w24
            else set()
        )
        patch_records: list[dict[str, Any]] = []
        ring_faces = 0
        pinched = []
        get_vertex = ctx.helpers["get_vertex"]
        get_chord_edge = ctx.helpers["get_chord_edge"]
        measure_area = ctx.helpers["measure_area"]
        occt_builder: BRep_Builder = ctx.helpers.get("occt_builder") or BRep_Builder()

        # 1. Only original retained facets can seed a fit. The opt-in saddle
        # branch checks complete planar fragments separately after this step.
        ff_tris = ctx.stage1_freeform_tris
        ff_keys = ctx.stage1_freeform_tri_keys
        pool: list[tuple[str, int, tuple[int, int, int]]] = []
        skipped_fallback = 0
        for idx_u in range(len(ctx.ret_work_faces)):
            if idx_u in ctx.consumed_ret_tris:
                continue
            a, b, c = ctx.ret_work_faces[idx_u].tolist()
            tri_key = tuple(sorted((int(a), int(b), int(c))))
            if tri_key not in ff_keys or tri_key in blacklist_keys:
                skipped_fallback += 1
                continue
            pool.append(("unsplit", idx_u, (int(a), int(b), int(c))))
        for t_sp in sorted(ctx.split_ret_tris):
            if int(t_sp) not in ff_tris:
                skipped_fallback += 1
                continue
            a, b, c = ctx.faces[t_sp].tolist()
            tri_key = tuple(sorted((int(a), int(b), int(c))))
            if tri_key in blacklist_keys:
                skipped_fallback += 1
                continue
            pool.append(("split", int(t_sp), (int(a), int(b), int(c))))

        if len(pool) < 4:
            return {
                "applied": 0,
                "rolled_back": 0,
                "notes": f"no eligible Stage 1 non-elementary freeform triangles (skipped {skipped_fallback} analytic fallback tris)",
            }

        def _vpos(vid: int) -> np.ndarray:
            if vid in ctx.v_cache:
                return np.asarray(BRep_Tool.Pnt_s(ctx.v_cache[vid]).Coord(), dtype=np.float64)
            if vid in ctx.vertex_xyz:
                return np.asarray(ctx.vertex_xyz[vid], dtype=np.float64)
            return np.asarray(ctx.verts_snap_arr[vid], dtype=np.float64)

        # Compute per-triangle normals & areas using exact current vertex positions
        n_pool = len(pool)
        edge_to_pool: dict[tuple[int, int], list[int]] = defaultdict(list)
        if os.getenv("WAVE6_BSPLINE_RING_FAST_W23", "1") != "0":
            pool_tris_arr = np.asarray([t for _, _, t in pool], dtype=np.int64)
            u_vids, inv_loc = np.unique(pool_tris_arr, return_inverse=True)
            inv_loc = inv_loc.reshape(-1, 3)
            u_pts = np.asarray([_vpos(int(v)) for v in u_vids], dtype=np.float64)
            pa_all, pb_all, pc_all = u_pts[inv_loc].transpose(1, 0, 2)
            cr_all = np.cross(pb_all - pa_all, pc_all - pa_all)
            ln_all = np.linalg.norm(cr_all, axis=1)
            valid_ln = ln_all > 1e-12
            tri_nrm = np.zeros((n_pool, 3), dtype=np.float64)
            tri_nrm[valid_ln] = cr_all[valid_ln] / ln_all[valid_ln, None]
            tri_area = np.where(valid_ln, 0.5 * ln_all, 0.0)
            tri_cent = (pa_all + pb_all + pc_all) / 3.0
            for pi, (_, _, (a, b, c)) in enumerate(pool):
                edge_to_pool[(a, b) if a < b else (b, a)].append(pi)
                edge_to_pool[(b, c) if b < c else (c, b)].append(pi)
                edge_to_pool[(c, a) if c < a else (a, c)].append(pi)
        else:
            tri_nrm = np.zeros((n_pool, 3), dtype=np.float64)
            tri_area = np.zeros(n_pool, dtype=np.float64)
            tri_cent = np.zeros((n_pool, 3), dtype=np.float64)
            for pi, (_, _, (a, b, c)) in enumerate(pool):
                pa, pb, pc = _vpos(a), _vpos(b), _vpos(c)
                cr = np.cross(pb - pa, pc - pa)
                ln = float(np.linalg.norm(cr))
                if ln > 1e-12:
                    tri_nrm[pi] = cr / ln
                    tri_area[pi] = 0.5 * ln
                tri_cent[pi] = (pa + pb + pc) / 3.0
                for u, v in ((a, b), (b, c), (c, a)):
                    ek = (u, v) if u < v else (v, u)
                    edge_to_pool[ek].append(pi)

        # 2. Smooth connected components (dihedral < 26 deg, respecting sharp & analytic boundaries)
        cos_smooth = math.cos(math.radians(26.0))
        adj: list[list[int]] = [[] for _ in range(n_pool)]
        for ek, owners in edge_to_pool.items():
            if len(owners) != 2:
                continue
            if ek in ctx.analytic_boundary_edges or ek in ctx.prot_set:
                continue
            i, j = owners
            if tri_area[i] <= 1e-12 or tri_area[j] <= 1e-12:
                continue
            if float(tri_nrm[i] @ tri_nrm[j]) >= cos_smooth:
                adj[i].append(j)
                adj[j].append(i)

        seen = [False] * n_pool
        raw_comps: list[list[int]] = []
        for s in range(n_pool):
            if seen[s] or tri_area[s] <= 1e-12:
                continue
            q = deque([s])
            seen[s] = True
            comp: list[int] = []
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in adj[cur]:
                    if not seen[nb]:
                        seen[nb] = True
                        q.append(nb)
            if len(comp) >= 4:
                raw_comps.append(comp)

        if not raw_comps:
            return {"applied": 0, "rolled_back": 0, "notes": "no smooth freeform components"}

        tol_mm = float(ctx.cfg.tolerance_mm)
        int_budget = min(0.85 * tol_mm, 0.017)
        bnd_budget = min(0.48 * tol_mm, 0.0085)

        applied_faces = 0
        fitted_areas = {}
        consumed_total = 0
        rolled_back = 0
        consumed_split_ids: set[int] = set()
        consumed_unsplit_ids: set[int] = set()

        def _split_comp_pca(comp_ids: list[int]) -> list[list[int]]:
            """Split a smooth component into 2 connected halves along its longest PCA axis."""
            cents = tri_cent[comp_ids]
            c0 = cents.mean(axis=0)
            _, _, vh = np.linalg.svd(cents - c0, full_matrices=False)
            proj = (cents - c0) @ vh[0]
            med = float(np.median(proj))
            left_set = {comp_ids[i] for i in range(len(comp_ids)) if proj[i] <= med}
            right_set = set(comp_ids) - left_set
            if len(left_set) < 4 or len(right_set) < 4:
                return []
            out_halves: list[list[int]] = []
            for subset in (left_set, right_set):
                vis: set[int] = set()
                for s_id in subset:
                    if s_id in vis:
                        continue
                    qq = deque([s_id])
                    vis.add(s_id)
                    sub: list[int] = []
                    while qq:
                        x = qq.popleft()
                        sub.append(x)
                        for nb in adj[x]:
                            if nb in subset and nb not in vis:
                                vis.add(nb)
                                qq.append(nb)
                    if len(sub) >= 4:
                        out_halves.append(sub)
            return out_halves if len(out_halves) >= 2 else []

        def _try_fillet_multiknot(comp_ids: list[int], z_hat: np.ndarray, is_pinched: bool) -> bool:
            if not fillet_patch or len(comp_ids) < 24 or len(comp_ids) > 20000:
                return False
            comp_tris = [pool[pi][2] for pi in comp_ids]
            # Refuse to cut across non-manifold edges or already-absorbed edges
            for i in comp_ids:
                a, b, c = pool[i][2]
                for u_e, w_e in ((a, b), (b, c), (c, a)):
                    ek = (u_e, w_e) if u_e < w_e else (w_e, u_e)
                    if len(edge_to_pool[ek]) > 2 or ek in ctx.absorbed_edges:
                        return False
            if is_pinched:
                # Verify internal edges are plain unsubdivided, unprotected chords
                dir_e: set[tuple[int, int]] = set()
                for a, b, c in comp_tris:
                    for u_e, w_e in ((a, b), (b, c), (c, a)):
                        if (w_e, u_e) in dir_e:
                            dir_e.remove((w_e, u_e))
                        else:
                            dir_e.add((u_e, w_e))
                for a, b, c in comp_tris:
                    for u_e, w_e in ((a, b), (b, c), (c, a)):
                        if (u_e, w_e) in dir_e:
                            continue
                        ek = (u_e, w_e) if u_e < w_e else (w_e, u_e)
                        if (ek in ctx.curved_subdiv_chains or ek in ctx.analytic_boundary_edges
                                or ek in ctx.prot_set):
                            return False
                raw_charts = _saddle_charts(comp_tris)
                if not raw_charts:
                    return False
                charts_spec: list[tuple[list[int], list[list[int]]]] = []
                for idx_list, raw_lps in raw_charts:
                    if len(idx_list) < 2:
                        return False
                    exp_lps = [_expand_loop_with_subdiv(lp, ctx.curved_subdiv_chains) for lp in raw_lps]
                    if any(len(lp) < 3 or len(set(lp)) < len(lp) for lp in exp_lps):
                        return False
                    charts_spec.append(([comp_ids[j] for j in idx_list], exp_lps))
            else:
                raw_lps = _extract_directed_loops(comp_tris)
                if not raw_lps:
                    return False
                exp_lps = [_expand_loop_with_subdiv(lp, ctx.curved_subdiv_chains) for lp in raw_lps]
                if any(len(lp) < 3 or len(set(lp)) < len(lp) for lp in exp_lps):
                    return False
                charts_spec = [(comp_ids, exp_lps)]

            source = ctx.seg.vertices if ctx.seg is not None else ctx.verts_snap_arr
            try:
                fit_res = _fillet_patch_fit(
                    _vpos, source, comp_tris, [lps for _, lps in charts_spec], z_hat, tol_mm
                )
            except Exception:
                return False
            if fit_res is None:
                return False
            origin, frame, lengths, coeffs, grid, uvz = fit_res
            patches = [(grp, lps, float(tri_area[grp].sum())) for grp, lps in charts_spec]
            return _emit_charts(
                comp_ids, patches, (origin, frame, lengths, coeffs, uvz),
                grid=grid, allow_shapefix=True,
            )

        def _try_ring_fillet_multiknot(comp_ids: list[int]) -> bool:
            nonlocal ring_faces
            if not ring_fillet or len(comp_ids) < 24 or len(comp_ids) > 20000:
                return False
            comp_tris = [pool[pi][2] for pi in comp_ids]
            for i in comp_ids:
                a, b, c = pool[i][2]
                for u_e, w_e in ((a, b), (b, c), (c, a)):
                    ek = (u_e, w_e) if u_e < w_e else (w_e, u_e)
                    if len(edge_to_pool[ek]) > 2 or ek in ctx.absorbed_edges:
                        return False
            uniq_vids = sorted({v for tri in comp_tris for v in tri})
            v_pts = np.asarray([_vpos(v) for v in uniq_vids], dtype=np.float64)
            cyl = _estimate_cyl_axis(
                v_pts, tri_cent[comp_ids], tri_nrm[comp_ids], tri_area[comp_ids], tol_mm
            )
            if cyl is None:
                return False
            cen, ax, u_ax, v_ax, nr_sign = cyl
            source = ctx.seg.vertices if ctx.seg is not None else ctx.verts_snap_arr

            def _check_internal_plain(tris_sub: list[tuple[int, int, int]]) -> bool:
                dir_e: set[tuple[int, int]] = set()
                for a, b, c in tris_sub:
                    for u_e, w_e in ((a, b), (b, c), (c, a)):
                        if (w_e, u_e) in dir_e:
                            dir_e.remove((w_e, u_e))
                        else:
                            dir_e.add((u_e, w_e))
                for a, b, c in tris_sub:
                    for u_e, w_e in ((a, b), (b, c), (c, a)):
                        if (u_e, w_e) in dir_e:
                            continue
                        ek = (u_e, w_e) if u_e < w_e else (w_e, u_e)
                        if (ek in ctx.curved_subdiv_chains or ek in ctx.analytic_boundary_edges
                                or ek in ctx.prot_set):
                            return False
                return True

            def _fit_one_sector(sec_ids: list[int]) -> bool:
                nonlocal ring_faces
                sec_tris = [pool[pi][2] for pi in sec_ids]
                raw_lps = _extract_directed_loops(sec_tris)
                if not raw_lps:
                    if not _check_internal_plain(sec_tris):
                        return False
                    raw_charts = _saddle_charts(sec_tris)
                    if not raw_charts:
                        return False
                    charts_spec: list[tuple[list[int], list[list[int]]]] = []
                    for idx_list, lps_c in raw_charts:
                        if len(idx_list) < 2:
                            return False
                        exp_lps = [_expand_loop_with_subdiv(lp, ctx.curved_subdiv_chains) for lp in lps_c]
                        if any(len(lp) < 3 or len(set(lp)) < len(lp) for lp in exp_lps):
                            return False
                        charts_spec.append(([sec_ids[j] for j in idx_list], exp_lps))
                else:
                    exp_lps = [_expand_loop_with_subdiv(lp, ctx.curved_subdiv_chains) for lp in raw_lps]
                    if any(len(lp) < 3 or len(set(lp)) < len(lp) for lp in exp_lps):
                        return False
                    charts_spec = [(sec_ids, exp_lps)]
                try:
                    fit_res = _ring_fillet_fit(
                        _vpos, source, sec_tris, [lps for _, lps in charts_spec],
                        cen, ax, u_ax, v_ax, nr_sign, tol_mm,
                    )
                except Exception:
                    return False
                if fit_res is None:
                    return False
                poles_3d, grid, uvz, orient_ref = fit_res
                patches = [(grp, lps, float(tri_area[grp].sum())) for grp, lps in charts_spec]
                prev = applied_faces
                ok = _emit_charts(
                    sec_ids, patches, (None, None, None, poles_3d, uvz),
                    grid=grid, allow_shapefix=True,
                    surf_factory=lambda p3=poles_3d, g=grid: _build_3d_bspline_surface(p3, g, 3),
                    pcurve_fn=lambda crv, t0, t1, f_uv=uvz: _make_cubic_pcurve(crv, t0, t1, f_uv),
                    orient_ref=orient_ref,
                )
                if ok:
                    ring_faces += applied_faces - prev
                return ok

            def _try_non_elem_children(sec_ids: list[int], child_locals: list[list[int]]) -> bool:
                ok_c = False
                for sl in child_locals:
                    sub_ids = [sec_ids[j] for j in sl]
                    if len(sub_ids) < 24:
                        continue
                    sub_tris = [pool[pi][2] for pi in sub_ids]
                    if not _is_non_elementary_ring(sub_tris, _vpos, cen, ax, u_ax, v_ax, tol_mm):
                        continue
                    if _fit_one_sector(sub_ids):
                        ok_c = True
                return ok_c

            def _fit_sector_recursive(sec_ids: list[int], depth: int) -> bool:
                if _fit_one_sector(sec_ids):
                    return True
                max_depth = 3 if ring_ridge_split else 2
                if len(sec_ids) < 60:
                    return False
                sec_tris = [pool[pi][2] for pi in sec_ids]
                if not _check_internal_plain(sec_tris):
                    return False
                if os.getenv("WAVE6_BSPLINE_RING_FAST_W23", "1") != "0":
                    # Short-circuit elementary cylinder-cone sharp-ridge joins (e.g. a full-span
                    # ridge whose sides are purely linear r = a + b*z) without futile theta splits.
                    r_early = _split_ring_ridge_tris(sec_tris, tri_nrm[sec_ids], dihedral_deg=20.0, min_verts=8)
                    if r_early and not any(
                        _is_non_elementary_ring([sec_tris[j] for j in sl], _vpos, cen, ax, u_ax, v_ax, tol_mm)
                        for sl in r_early
                    ):
                        return False
                sec_vids = sorted({v for tri in sec_tris for v in tri})
                sec_pts = np.asarray([_vpos(v) for v in sec_vids], dtype=np.float64)
                q_v = sec_pts - cen
                th_v = np.sort(np.arctan2(q_v @ v_ax, q_v @ u_ax))
                max_gap = float(np.diff(np.r_[th_v, th_v[0] + 2.0 * math.pi]).max())
                th_span = 2.0 * math.pi - max_gap
                is_closed = max_gap < math.radians(15.0)
                min_th_span = math.radians(50.0) if ring_ridge_split else math.radians(70.0)
                if depth < max_depth and (is_closed or th_span >= min_th_span):
                    sec_local = _split_ring_theta_tris(sec_tris, _vpos, cen, u_ax, v_ax, closed=is_closed)
                    if len(sec_local) >= 2:
                        ok_any = False
                        for sl in sec_local:
                            sub_ids = [sec_ids[j] for j in sl]
                            if len(sub_ids) >= 24 and _fit_sector_recursive(sub_ids, depth + 1):
                                ok_any = True
                        if ok_any:
                            return True
                if not ring_ridge_split:
                    return False
                # Leaf fallback 1: split cleanly along a detected connected sharp internal ridge,
                # accepting only genuinely non-elementary variable-radius smooth children.
                ridge_local = _split_ring_ridge_tris(sec_tris, tri_nrm[sec_ids], dihedral_deg=20.0, min_verts=8)
                if ridge_local and _try_non_elem_children(sec_ids, ridge_local):
                    return True
                # Leaf fallback 2: split cleanly along axial z = median(z) to separate an axial
                # crest/bevel band from a smooth variable-radius fillet band.
                if len(sec_ids) >= 120:
                    z_local = _split_ring_z_tris(sec_tris, _vpos, cen, ax)
                    if z_local and _try_non_elem_children(sec_ids, z_local):
                        return True
                return False

            return _fit_sector_recursive(comp_ids, 0)

        def _try_fit_component(comp_ids: list[int], split_depth: int = 0) -> bool:
            if len(comp_ids) < 4:
                return False
            comp_tris = [pool[pi][2] for pi in comp_ids]
            comp_area = float(np.sum(tri_area[comp_ids]))
            if comp_area <= 1e-6:
                return False

            # Check planarity — never replace strictly flat walls with B-Splines!
            uniq_vids = sorted({v for tri in comp_tris for v in tri})
            v_pts = np.asarray([_vpos(v) for v in uniq_vids], dtype=np.float64)
            z_acc = np.sum(tri_nrm[comp_ids] * tri_area[comp_ids, None], axis=0)
            z_len = float(np.linalg.norm(z_acc))
            if z_len <= 1e-12 or z_len < 0.05 * comp_area:
                if ring_fillet and split_depth == 0 and len(comp_ids) >= 24:
                    return _try_ring_fillet_multiknot(comp_ids)
                return False
            z_hat = z_acc / z_len
            p_mean = v_pts.mean(axis=0)
            plane_dev = float(np.max(np.abs((v_pts - p_mean) @ z_hat)))
            if plane_dev <= 1.5e-4:
                return False  # Strictly planar — leave to exact gp_Pln

            # Check heightfield injectivity (normals must not fold back > ~75 deg)
            min_n_dot = float(np.min(tri_nrm[comp_ids] @ z_hat))
            if min_n_dot < 0.22:
                if ring_fillet and split_depth == 0 and len(comp_ids) >= 24:
                    if _try_ring_fillet_multiknot(comp_ids):
                        return True
                if split_depth < 2 and len(comp_ids) >= 12:
                    halves = _split_comp_pca(comp_ids)
                    ok_any = False
                    for h in halves:
                        if _try_fit_component(h, split_depth + 1):
                            ok_any = True
                    return ok_any
                return False

            raw_loops = _extract_directed_loops(comp_tris)
            if not raw_loops:
                if fillet_patch and split_depth == 0 and len(comp_ids) > 512:
                    if _try_fillet_multiknot(comp_ids, z_hat, is_pinched=True):
                        return True
                if ring_fillet and ring_ridge_split and split_depth == 0 and len(comp_ids) > 512:
                    if _try_ring_fillet_multiknot(comp_ids):
                        return True
                if saddle and split_depth == 0 and 8 <= len(comp_ids) <= 512:
                    pinched.append(comp_ids)
                return False

            # Expand curved_subdiv_chains on every loop so shared edges match adjacent analytic trims!
            exp_loops = [_expand_loop_with_subdiv(lp, ctx.curved_subdiv_chains) for lp in raw_loops]
            if any(len(lp) < 3 or len(set(lp)) < len(lp) for lp in exp_loops):
                return False

            # Build orthonormal local heightfield frame (x_hat, y_hat, z_hat)
            bnd_vids = sorted({v for lp in exp_loops for v in lp})
            all_vids = sorted(set(uniq_vids) | set(bnd_vids))
            all_pts = np.asarray([_vpos(v) for v in all_vids], dtype=np.float64)
            c0 = all_pts.mean(axis=0)
            flat = all_pts - c0
            flat -= np.outer(flat @ z_hat, z_hat)
            _, _, vh = np.linalg.svd(flat, full_matrices=False)
            x_hat = vh[0]
            x_hat -= (x_hat @ z_hat) * z_hat
            xn = float(np.linalg.norm(x_hat))
            if xn <= 1e-12:
                return False
            x_hat /= xn
            y_hat = np.cross(z_hat, x_hat)
            y_hat /= max(float(np.linalg.norm(y_hat)), 1e-12)
            frame = np.vstack((x_hat, y_hat, z_hat))

            xy_all = (all_pts - c0) @ frame[:2].T
            xy_min = xy_all.min(axis=0)
            xy_max = xy_all.max(axis=0)
            span = xy_max - xy_min
            if float(np.min(span)) < max(tol_mm, 1e-3):
                return False
            # Add 3% padding so every boundary curve stays strictly inside (0, 1)^2
            pad = 0.03 * span
            xy_lo = xy_min - pad
            lengths = span + 2.0 * pad
            origin = c0 + xy_lo[0] * x_hat + xy_lo[1] * y_hat

            def _to_uvz(pts3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                loc = (pts3 - origin) @ frame.T
                return loc[:, 0] / lengths[0], loc[:, 1] / lengths[1], loc[:, 2]

            # Identify outer loop (largest positive 2D signed area) vs holes (negative signed area)
            scored_loops: list[tuple[float, list[int]]] = []
            for lp in exp_loops:
                lp_pts = np.asarray([_vpos(v) for v in lp], dtype=np.float64)
                lu, lv, _ = _to_uvz(lp_pts)
                area2d = 0.5 * float(np.sum(lu * np.roll(lv, -1) - lv * np.roll(lu, -1)))
                scored_loops.append((area2d, lp))
            scored_loops.sort(key=lambda item: -item[0])
            if scored_loops[0][0] <= 1e-10 or any(a2 >= 0.0 for a2, _ in scored_loops[1:]):
                return False
            outer_lp = scored_loops[0][1]
            hole_lps = [lp for _, lp in scored_loops[1:]]

            # Assemble weighted fitting samples:
            # - Boundary loop vertices + segment midpoints (weight 6.0 for watertight trim precision)
            # - Triangle vertices, edge midpoints, centroids (weights 2.0 / 1.0)
            bnd_pts_list: list[np.ndarray] = []
            for lp in [outer_lp, *hole_lps]:
                nl = len(lp)
                for ki in range(nl):
                    p0 = _vpos(lp[ki])
                    p1 = _vpos(lp[(ki + 1) % nl])
                    bnd_pts_list.append(p0)
                    bnd_pts_list.append(0.5 * (p0 + p1))
            bnd_pts = np.asarray(bnd_pts_list, dtype=np.float64)

            int_pts_list: list[np.ndarray] = [v_pts]
            tri_extra: list[np.ndarray] = []
            for a, b, c in comp_tris:
                pa, pb, pc = _vpos(a), _vpos(b), _vpos(c)
                tri_extra.append((pa + pb + pc) / 3.0)
                tri_extra.append(0.5 * (pa + pb))
                tri_extra.append(0.5 * (pb + pc))
                tri_extra.append(0.5 * (pc + pa))
            int_pts = np.vstack((v_pts, np.asarray(tri_extra, dtype=np.float64)))

            fit_pts = np.vstack((bnd_pts, int_pts))
            fit_w = np.concatenate((
                np.full(len(bnd_pts), 6.0, dtype=np.float64),
                np.full(len(v_pts), 2.0, dtype=np.float64),
                np.full(len(tri_extra), 1.0, dtype=np.float64),
            ))
            fu, fv, fz = _to_uvz(fit_pts)
            bu_chk, bv_chk, bz_chk = _to_uvz(bnd_pts)
            iu_chk, iv_chk, iz_chk = _to_uvz(int_pts)

            dense_uvz: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

            def _dense_tri_bernstein_ok(coeffs_chk: np.ndarray, deg_chk: int) -> bool:
                nonlocal dense_uvz
                if not witness_guard_w24:
                    return True
                if dense_uvz is None:
                    k_sub = 6 if len(comp_tris) <= 500 else 4
                    bary = np.asarray(
                        [
                            (i / k_sub, j / k_sub, (k_sub - i - j) / k_sub)
                            for i in range(k_sub + 1)
                            for j in range(k_sub + 1 - i)
                            if (i < k_sub and j < k_sub and (i + j) > 0)
                        ],
                        dtype=np.float64,
                    )
                    tri_arr_d = np.asarray(comp_tris, dtype=np.int64)
                    uv_d, loc_d = np.unique(tri_arr_d, return_inverse=True)
                    loc_d = loc_d.reshape(-1, 3)
                    vp_d = np.asarray([_vpos(int(vid)) for vid in uv_d], dtype=np.float64)
                    pts_d = np.einsum("mc,tcd->tmd", bary, vp_d[loc_d]).reshape(-1, 3)
                    dense_uvz = _to_uvz(pts_d)
                du_d, dv_d, dz_d = dense_uvz
                d_res = np.abs(_tensor_bernstein_basis(du_d, dv_d, deg_chk) @ coeffs_chk - dz_d)
                return float(np.max(d_res)) <= int_budget

            best_fit: tuple[int, np.ndarray, float, float] | None = None
            for deg in (3, 4, 5):
                n_unk = (deg + 1) ** 2
                if len(fit_pts) < n_unk + 4:
                    continue
                A = _tensor_bernstein_basis(fu, fv, deg)
                sw = np.sqrt(fit_w)
                Aw = A * sw[:, None]
                bw = fz * sw
                # Small Tikhonov regularization stabilizes sparse corners cleanly
                AtA = Aw.T @ Aw + 1e-9 * np.eye(n_unk)
                Atb = Aw.T @ bw
                try:
                    coeffs = np.linalg.solve(AtA, Atb)
                except np.linalg.LinAlgError:
                    continue
                b_res = np.abs(_tensor_bernstein_basis(bu_chk, bv_chk, deg) @ coeffs - bz_chk)
                i_res = np.abs(_tensor_bernstein_basis(iu_chk, iv_chk, deg) @ coeffs - iz_chk)
                max_b = float(np.max(b_res))
                max_i = float(np.max(i_res))
                if max_i <= int_budget and max_b <= bnd_budget:
                    if not _dense_tri_bernstein_ok(coeffs, deg):
                        # Already overfit at this degree yet oscillating inside triangles;
                        # raising degree further only worsens Runge oscillation.
                        break
                    # On long, thin triangles, a dense trim can outweigh the
                    # interior samples. Try one less boundary-biased fit at
                    # the same degree, with a stricter trim budget than above.
                    if smooth and max_i > 0.5 * tol_mm:
                        weights = fit_w.copy()
                        weights[:len(bnd_pts)] = 4.0
                        weighted = A.T * weights
                        try:
                            alt = np.linalg.solve(weighted @ A + 1e-9 * np.eye(n_unk), weighted @ fz)
                        except np.linalg.LinAlgError:
                            alt = coeffs
                        residual = np.abs(A @ alt - fz)
                        alt_b = float(residual[:len(bnd_pts)].max())
                        alt_i = float(residual[len(bnd_pts):].max())
                        if (
                            alt_i < max_i
                            and alt_b <= min(bnd_budget, 0.33 * tol_mm, 0.0066)
                            and _dense_tri_bernstein_ok(alt, deg)
                        ):
                            coeffs, max_i, max_b = alt, alt_i, alt_b
                    best_fit = (deg, coeffs, max_i, max_b)
                    break

            if best_fit is None:
                if fillet_patch and split_depth == 0 and len(comp_ids) >= 24:
                    if _try_fillet_multiknot(comp_ids, z_hat, is_pinched=False):
                        return True
                if ring_fillet and split_depth == 0 and len(comp_ids) >= 24:
                    if _try_ring_fillet_multiknot(comp_ids):
                        return True
                if split_depth < 2 and len(comp_ids) >= 12:
                    halves = _split_comp_pca(comp_ids)
                    ok_any = False
                    for h in halves:
                        if _try_fit_component(h, split_depth + 1):
                            ok_any = True
                    return ok_any
                return False

            deg, coeffs, max_i, max_b = best_fit
            grid = None
            if (smooth and os.getenv("WAVE6_BSPLINE_ADAPTIVE_FIT", "1") != "0"
                    and not hole_lps and 8 <= len(comp_tris) <= 64 and max_i > .45 * tol_mm):
                source = ctx.seg.vertices if ctx.seg is not None else ctx.verts_snap_arr
                tri = np.column_stack(_to_uvz(source[comp_tris].reshape(-1, 3))).reshape(-1, 3, 3)
                boundary = np.column_stack((bu_chk, bv_chk, bz_chk))[::2]
                refined = _strip_fit(tri, boundary, lengths, tol_mm, max_i)
                if refined is not None:
                    coeffs, grid = refined
                    deg = 3
            surf = _build_bspline_height_surface(origin, frame, lengths, coeffs, deg, grid)
            return _emit(comp_ids, comp_area, surf, _to_uvz, z_hat, outer_lp, hole_lps)

        def _emit(
            comp_ids, comp_area, surf, _to_uvz, z_hat, outer_lp, hole_lps,
            undo=None, overrides=None, allow_shapefix=False,
            pcurve_fn=None, orient_ref=None,
        ):
            nonlocal applied_faces, consumed_total, rolled_back

            # Snapshot shared edge/vertex tolerances for clean transactional rollback on failure!
            saved_edge_tols: list[tuple[Any, float]] = []
            saved_vert_tols: list[tuple[Any, float]] = []
            seen_v_snap: set[int] = set()
            if undo is not None:
                undo.append((surf, saved_edge_tols, saved_vert_tols))

            try:
                loc_id = TopLoc_Location()
                vertex_gap = {}
                wires = []
                for lp in [outer_lp, *hole_lps]:
                    if allow_shapefix:
                        # Build wire directly so micro-edges shorter than local
                        # vertex tolerance are never copied or collapsed.
                        exact_wire = TopoDS_Wire()
                        occt_builder.MakeWire(exact_wire)
                        wm = None
                    else:
                        exact_wire = None
                        wm = BRepBuilderAPI_MakeWire()
                    nl = len(lp)
                    for ki in range(nl):
                        u_v, v_v = lp[ki], lp[(ki + 1) % nl]
                        for vid_s in (u_v, v_v):
                            if vid_s not in seen_v_snap:
                                seen_v_snap.add(vid_s)
                                tv = get_vertex(vid_s)
                                saved_vert_tols.append((tv, float(BRep_Tool.Tolerance_s(tv))))
                        ed = overrides.get((u_v, v_v)) if overrides else None
                        if ed is None:
                            ed = get_chord_edge(u_v, v_v)
                        saved_edge_tols.append((ed, float(BRep_Tool.Tolerance_s(ed))))

                        # Attach exact SameParameter 2D PCurve on our affine-UV heightfield B-Spline!
                        ed_fwd = TopoDS.Edge_s(ed.Oriented(TopAbs_FORWARD))
                        crv_ad = BRepAdaptor_Curve(ed_fwd)
                        ellipse = (undo is not None and overrides and (u_v, v_v) in overrides
                                   and crv_ad.GetType() == GeomAbs_Ellipse)
                        if undo is not None and (
                            (crv_ad.GetType() != GeomAbs_Line and not ellipse) or not BRep_Tool.SameRange_s(ed)
                            or not BRep_Tool.SameParameter_s(ed)
                        ):
                            raise ValueError("saddle_non_chord")
                        t0, t1 = float(crv_ad.FirstParameter()), float(crv_ad.LastParameter())
                        if not (math.isfinite(t0) and math.isfinite(t1) and t1 > t0 + 1e-12):
                            raise ValueError("bspline_bad_edge_range")
                        p_a = np.asarray(crv_ad.Value(t0).Coord(), dtype=np.float64)
                        p_b = np.asarray(crv_ad.Value(t1).Coord(), dtype=np.float64)
                        uv_a_u, uv_a_v, _ = _to_uvz(p_a[None, :])
                        uv_b_u, uv_b_v, _ = _to_uvz(p_b[None, :])
                        poles2d = TColgp_Array1OfPnt2d(1, 2)
                        poles2d.SetValue(1, gp_Pnt2d(float(uv_a_u[0]), float(uv_a_v[0])))
                        poles2d.SetValue(2, gp_Pnt2d(float(uv_b_u[0]), float(uv_b_v[0])))
                        k2d = TColStd_Array1OfReal(1, 2)
                        k2d.SetValue(1, t0)
                        k2d.SetValue(2, t1)
                        m2d = TColStd_Array1OfInteger(1, 2)
                        m2d.SetValue(1, 2)
                        m2d.SetValue(2, 2)
                        pc2d = (
                            _ellipse_pcurve(crv_ad, _to_uvz, bnd_budget) if ellipse
                            else pcurve_fn(crv_ad, t0, t1) if pcurve_fn is not None
                            else Geom2d_BSplineCurve(poles2d, k2d, m2d, 1)
                        )

                        # Measure exact 3D gap between 3D edge curve(t) and S(pc2d(t)) along 9 samples
                        ts_chk = np.linspace(t0, t1, 9)
                        max_gap_e = 0.0
                        for tc in ts_chk:
                            p3 = crv_ad.Value(float(tc))
                            uvc = pc2d.Value(float(tc))
                            ps = surf.Value(float(uvc.X()), float(uvc.Y()))
                            d_c = float(p3.Distance(ps))
                            if d_c > max_gap_e:
                                max_gap_e = d_c
                        if undo is not None and max_gap_e > bnd_budget:
                            raise ValueError("saddle_trim_gap")
                        if max_gap_e > max(tol_mm * 0.75, 0.012):
                            raise ValueError(f"bspline_pcurve_gap({max_gap_e:.5f})")

                        need_etol = max(float(BRep_Tool.Tolerance_s(ed_fwd)), max_gap_e * 1.15 + 1e-6)
                        occt_builder.UpdateEdge(ed_fwd, pc2d, surf, loc_id, need_etol)
                        occt_builder.SameRange(ed_fwd, True)
                        occt_builder.SameParameter(ed_fwd, True)
                        for vid_ep in (u_v, v_v):
                            tv_ep = get_vertex(vid_ep)
                            # Vertex tolerance must cover both endpoint gap and edge tol
                            if vid_ep not in vertex_gap:
                                pv_ep = BRep_Tool.Pnt_s(tv_ep)
                                uu, vv, _ = _to_uvz(np.asarray([pv_ep.Coord()]))
                                vertex_gap[vid_ep] = pv_ep.Distance(surf.Value(uu[0], vv[0]))
                            dv_s = vertex_gap[vid_ep]
                            need_vtol = max(float(BRep_Tool.Tolerance_s(tv_ep)), need_etol, dv_s * 1.15 + 1e-6)
                            if need_vtol > float(BRep_Tool.Tolerance_s(tv_ep)):
                                occt_builder.UpdateVertex(tv_ep, need_vtol)

                        if wm is None:
                            occt_builder.Add(exact_wire, ed)
                        else:
                            wm.Add(ed)
                    if wm is None:
                        exact_wire.Closed(True)
                        wires.append(exact_wire)
                    else:
                        if not wm.IsDone():
                            raise ValueError("bspline_wire_failed")
                        wires.append(wm.Wire())

                fm = BRepBuilderAPI_MakeFace(surf, wires[0], True)
                for hw in wires[1:]:
                    fm.Add(hw)
                if not fm.IsDone():
                    raise ValueError("bspline_make_face_failed")
                face = fm.Face()

                # Verify surface orientation matches area-weighted triangle normal z_hat
                # (or exact local reference normal at a surface point for folded rings).
                p_mid = gp_Pnt()
                du_v = gp_Vec()
                dv_v = gp_Vec()
                if orient_ref is not None:
                    ref_pt, ref_nrm = orient_ref
                    ru_a, rv_a, _ = _to_uvz(ref_pt[None, :])
                    surf.D1(float(np.clip(ru_a[0], 0.0, 1.0)), float(np.clip(rv_a[0], 0.0, 1.0)), p_mid, du_v, dv_v)
                    cmp_nrm = ref_nrm
                else:
                    surf.D1(0.5, 0.5, p_mid, du_v, dv_v)
                    cmp_nrm = z_hat
                sn = du_v.Crossed(dv_v)
                if sn.Magnitude() > 1e-12:
                    s_dir = np.array([sn.X(), sn.Y(), sn.Z()], dtype=np.float64) / sn.Magnitude()
                    if face.Orientation().name == "TopAbs_REVERSED":
                        s_dir = -s_dir
                    if float(s_dir @ cmp_nrm) < 0.0:
                        face = TopoDS.Face_s(face.Reversed())

                if not BRepCheck_Analyzer(face).IsValid():
                    if undo is not None and not allow_shapefix:
                        raise ValueError("saddle_face_invalid")
                    ffx = ShapeFix_Face(face)
                    if allow_shapefix:
                        # Preserve exact trimmed wires and shared edge identities;
                        # only fix tolerance/orientation flags on multi-span faces.
                        ffx.FixAddNaturalBoundMode = 0
                        ffx.FixSmallAreaWireMode = 0
                    ffx.Perform()
                    cand_f = ffx.Face()
                    if BRepCheck_Analyzer(cand_f).IsValid():
                        face = cand_f
                    else:
                        raise ValueError("bspline_face_invalid")

                f_area = float(measure_area(face))
                if undo is not None and not math.isclose(f_area, comp_area, rel_tol=.005):
                    raise ValueError("saddle_area_mismatch")
                if not math.isfinite(f_area) or abs(f_area - comp_area) > max(0.15 * comp_area, 0.05):
                    raise ValueError(f"bspline_area_mismatch({f_area:.4f} vs {comp_area:.4f})")

                # Guard edge tolerances so we never loosen shared analytic seams past budget
                e_exp = TopExp_Explorer(face, TopAbs_EDGE)
                max_etol = 0.0
                if undo is not None:
                    # MakeWire can copy nearly coincident vertices. A valid
                    # face alone does not certify shared edge identity.
                    edge_ids = TopTools_IndexedMapOfShape()
                    uses = Counter((edge_ids.Add(e), e.Orientation()) for e, _ in saved_edge_tols)
                while e_exp.More():
                    fe = TopoDS.Edge_s(e_exp.Current())
                    e_exp.Next()
                    if undo is not None:
                        uses[edge_ids.FindIndex(fe), fe.Orientation()] -= 1
                    if not BRep_Tool.Degenerated_s(fe):
                        max_etol = max(max_etol, float(BRep_Tool.Tolerance_s(fe)))
                if undo is not None and (any(uses.values()) or max_etol > min(tol_mm, .015)):
                    raise ValueError("saddle_boundary_mismatch")
                if max_etol > max(tol_mm, 0.015):
                    raise ValueError(f"bspline_etol_exceeded({max_etol:.5f})")

                fitted_areas[len(ctx.retained_faces)] = f_area
                face_idx_new = len(ctx.retained_faces)
                ctx.retained_faces.append(face)
                if witness_guard_w24 and undo is None:
                    patch_records.append({
                        "face_indices": [face_idx_new],
                        "tri_keys": [tuple(sorted(pool[pi][2])) for pi in comp_ids],
                    })
                for pi in comp_ids:
                    sk, sid, _ = pool[pi]
                    if sk == "split":
                        consumed_split_ids.add(sid)
                    else:
                        consumed_unsplit_ids.add(sid)
                applied_faces += 1
                consumed_total += len(comp_ids)
                return True

            except Exception:
                if undo is not None:
                    return False  # The caller rolls back the entire set of charts.
                # Restore exact original tolerances so failed attempt has ZERO side effects
                for ed, old_t in saved_edge_tols:
                    try:
                        occt_builder.UpdateEdge(ed, old_t)
                    except Exception:
                        pass
                for tv, old_t in saved_vert_tols:
                    try:
                        occt_builder.UpdateVertex(tv, old_t)
                    except Exception:
                        pass
                rolled_back += 1
                return False

        def _try_saddle(ids):
            tris = [pool[i][2] for i in ids]
            # An alternate path around a crease must not put its two sides
            # back into the same surface. Keep subdivided seams untouched.
            selected = set(ids)
            protected = set()
            for i in ids:
                a, b, c = pool[i][2]
                for u, v in ((a, b), (b, c), (c, a)):
                    key = (u, v) if u < v else (v, u)
                    if key in ctx.curved_subdiv_chains:
                        return
                    owners = edge_to_pool[key]
                    if len(owners) > 2:
                        return
                    for j in owners:
                        if j == i or j not in selected:
                            continue
                        if tri_nrm[i] @ tri_nrm[j] <= math.cos(math.radians(8.)):
                            return
                        if j not in adj[i]:
                            protected.add(key)
            charts = _saddle_charts(tris, sorted(protected))
            if not charts or len(charts) * 4 > len(tris):
                return
            vertices, local = np.unique(tris, return_inverse=True)
            source = ctx.seg.vertices if ctx.seg is not None else ctx.verts_snap_arr
            snapped = np.array([_vpos(v) for v in vertices])
            try:
                model = _saddle_fit(source[vertices], snapped, local.reshape(-1, 3), tol_mm)
            except np.linalg.LinAlgError:
                return
            if model is None:
                return
            patches = []
            for indices, loops in charts:
                group = [ids[j] for j in indices]
                patches.append((group, loops, float(tri_area[group].sum())))
            _emit_charts(ids, patches, model)

        def _emit_charts(
            ids, charts, model, overrides=None, grid=None, allow_shapefix=False,
            surf_factory=None, pcurve_fn=None, orient_ref=None,
        ):
            nonlocal applied_faces, consumed_total, rolled_back
            origin, frame, lengths, poles, uvz = model
            start = len(ctx.retained_faces)
            old_counts = applied_faces, consumed_total
            undo = []
            # Snapshot only this island, even on large analytic assemblies.
            new_vertices = {v for _, loops, _ in charts for lp in loops for v in lp}.difference(ctx.v_cache)
            new_chords = {
                tuple(sorted((a, b))) for _, loops, _ in charts for loop in loops
                for a, b in zip(loop, loop[1:] + loop[:1])
            }.difference(ctx.chord_cache)
            try:
                for group, loops, area in charts:
                    outer = []
                    holes = []
                    for loop in loops:
                        u, v, _ = uvz(np.array([_vpos(j) for j in loop]))
                        signed = u @ np.roll(v, -1) - v @ np.roll(u, -1)
                        (outer if signed > 0 else holes).append(loop)
                    if len(outer) != 1:
                        raise ValueError("saddle_trim_orientation")
                    # Distinct OCCT supports avoid aliasing the two pcurves
                    # on a shared cut. Identical poles guarantee C1 continuity.
                    if surf_factory is not None:
                        surf = surf_factory()
                        z_orient = orient_ref[1] if orient_ref is not None else np.array([0.0, 0.0, 1.0])
                    else:
                        surf = _build_bspline_height_surface(origin, frame, lengths, poles, 3, grid=grid)
                        z_orient = frame[2]
                    if not _emit(
                        group, area, surf, uvz, z_orient, outer[0], holes,
                        undo, overrides, allow_shapefix=allow_shapefix,
                        pcurve_fn=pcurve_fn, orient_ref=orient_ref,
                    ):
                        raise ValueError("saddle_trim_failed")
            except Exception:
                _undo_charts(occt_builder, undo)
                for key in new_chords:
                    ctx.chord_cache.pop(key, None)
                for key in new_vertices:
                    ctx.v_cache.pop(key, None)
                for j in range(start, len(ctx.retained_faces)):
                    fitted_areas.pop(j, None)
                del ctx.retained_faces[start:]
                applied_faces, consumed_total = old_counts
                for i in ids:
                    kind, sid, _ = pool[i]
                    (consumed_split_ids if kind == "split" else consumed_unsplit_ids).discard(sid)
                rolled_back += 1
                return False
            if witness_guard_w24 and len(ctx.retained_faces) > start:
                patch_records.append({
                    "face_indices": list(range(start, len(ctx.retained_faces))),
                    "tri_keys": [tuple(sorted(pool[pi][2])) for pi in ids],
                })
            return True

        absorbed = set()
        covered = set()
        if (saddle and os.getenv("WAVE6_BSPLINE_SADDLE_ABSORB", "1") == "1"
                and ctx.analytic_faces and ctx.seg is not None):
            first_tip = len(pool)
            cylinders = set()
            if (os.getenv("WAVE6_BSPLINE_SADDLE_FIT", "1") == "1"
                    and os.getenv("WAVE6_BSPLINE_ABSORB_SPURIOUS_CYL", "1") == "1"):
                cylinders = _saddle_cylinders(ctx, tol_mm)
            # A failed extended proposal must still get the original planar
            # pass. No edited chords or consumed indices survive a rollback.
            # A protected fold can be an ellipse common to the cylinder
            # and a tiny plane on the other sheet. Only after committing
            # the cylinder, allow its opposite trim on a separate fit.
            shared = TopTools_IndexedMapOfShape() if cylinders else None
            trials = ((cylinders, None), ((), shared), ((), None)) if cylinders else (((), None),)
            for trial, shared_ellipses in trials:
                if shared_ellipses is not None and shared_ellipses.IsEmpty():
                    continue
                candidates = _absorb_candidates(ctx, pool, _vpos, tol_mm, trial, shared_ellipses)
                for ids, units, removed, patches, model, overrides in candidates:
                    if not covered.isdisjoint(ids) or not absorbed.isdisjoint(units):
                        continue
                    if blacklist_keys and any(tuple(sorted(pool[i][2])) in blacklist_keys for i in ids):
                        continue
                    if not _emit_charts(ids, patches, model, overrides):
                        continue
                    if trial:
                        for edge in overrides.values():
                            if BRepAdaptor_Curve(edge).GetType() == GeomAbs_Ellipse:
                                shared.Add(edge)
                    covered.update(i for i in ids if i < first_tip)
                    skipped_fallback -= sum(i >= first_tip for i in ids)
                    absorbed.update(units)
                    for e in removed:
                        ctx.chord_cache.pop(e, None)
                        ctx.analytic_boundary_edges.discard(e)
                        if trial and e in ctx.curved_subdiv_chains:
                            chain = ctx.curved_subdiv_chains.pop(e)
                            for a, b in zip(chain, chain[1:]):
                                ctx.chord_cache.pop((min(a, b), max(a, b)), None)
                del pool[first_tip:]
            if absorbed:
                n_cyl = sum(u.kind == "cylinder" and u.unit_id in absorbed for u, _ in ctx.analytic_faces)
                ctx.analytic_faces[:] = [(u, f) for u, f in ctx.analytic_faces if u.unit_id not in absorbed]
                for e, uid in list(ctx.directed_edge_owner.items()):
                    if uid in absorbed:
                        del ctx.directed_edge_owner[e]
                ctx.compaction["bspline_absorbed_planes"] += len(absorbed) - n_cyl
                if n_cyl:
                    ctx.compaction["bspline_absorbed_cylinders"] += n_cyl

        # Only untouched components participate in the original curve smoother.
        first_ordinary = len(ctx.retained_faces)

        for comp in sorted(raw_comps, key=lambda c: -len(c)):
            if covered.isdisjoint(comp):
                _try_fit_component(comp, split_depth=0)
            else:
                for island in _smooth_islands(comp, adj, tri_nrm):
                    if covered.isdisjoint(island):
                        _try_fit_component(island, split_depth=0)

        def _consume():
            for sid in consumed_split_ids:
                ctx.split_ret_tris.discard(sid)
                ctx.split_ret_subtris.pop(sid, None)
            ctx.consumed_ret_tris.update(consumed_unsplit_ids)

        smoothing = ""
        _consume()
        if len(ctx.retained_faces) > first_ordinary and smooth:
            count, rejected = _smooth_boundaries(ctx, first_ordinary, fitted_areas)
            prot_n = int(ctx.compaction.get("bspline_prot_curves", 0))
            smoothing = f"curves={count}, rejected={rejected}, "
            if prot_n:
                smoothing += f"prot_curves={prot_n}, "
        if absorbed:
            smoothing += f"absorbed_planes={len(absorbed) - n_cyl}, "
            if n_cyl:
                smoothing += f"absorbed_cylinders={n_cyl}, "

        # Preserve the original smoothing decisions and keep every new trim
        # on its exact chord, including the cuts between adjacent charts.
        if pinched:
            previous = applied_faces
            for comp in pinched:
                for island in _smooth_islands(comp, adj, tri_nrm):
                    _try_saddle(island)
            saddle_added = applied_faces - previous
            if ring_fillet and ring_ridge_split:
                for comp in pinched:
                    if len(comp) < 24:
                        continue
                    if any(
                        (pool[pi][1] in consumed_split_ids if pool[pi][0] == "split" else pool[pi][1] in consumed_unsplit_ids)
                        for pi in comp
                    ):
                        continue
                    _try_ring_fillet_multiknot(comp)
            _consume()
            smoothing += f"saddle_charts={saddle_added}, "
        if ring_faces:
            smoothing += f"ring_faces={ring_faces}, "
        if applied_faces > 0:
            ctx.compaction["bspline_freeform_faces"] = (
                int(ctx.compaction.get("bspline_freeform_faces", 0)) + applied_faces
            )
            ctx.compaction["bspline_consumed_tris"] = (
                int(ctx.compaction.get("bspline_consumed_tris", 0)) + consumed_total
            )
        if witness_guard_w24 and patch_records and "freeform_patch_records" in ctx.helpers:
            target_recs = ctx.helpers["freeform_patch_records"]
            for rec in patch_records:
                rec["faces"] = [
                    ctx.retained_faces[fi]
                    for fi in rec["face_indices"]
                    if 0 <= fi < len(ctx.retained_faces)
                ]
                target_recs.append(rec)

        return {
            "applied": applied_faces,
            "rolled_back": rolled_back,
            "notes": (
                f"{smoothing}fitted {applied_faces} smooth Geom_BSplineSurface patches on Stage 1 non-elementary surfaces "
                f"(consumed {consumed_total} freeform tris, skipped {skipped_fallback} analytic fallback tris, rolled_back={rolled_back})"
            ),
        }
