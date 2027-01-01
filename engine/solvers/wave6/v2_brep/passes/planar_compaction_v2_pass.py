"""Second retained cover, using the actual post-slide and post-pocket vertices."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import combinations
import math
from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Line, GeomAbs_Plane
from OCP.TopAbs import TopAbs_FORWARD, TopAbs_WIRE
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.gp import gp_Pnt

from .base import V2PassContext
from .planar_compaction_pass import _Disks, _deck_enabled, _height_error, _key, _pocket_order, _ready


def _mesh(ctx):
    # Priority 75 stores the new corner of each closing triangle in v_cache
    # only. Never index the original mesh with such an ID, even on rollback.
    n = int(np.max(ctx.ret_work_faces[ctx.single_tris])) + 1
    if n <= len(ctx.verts):
        return _Disks(ctx)
    points = np.pad(ctx.verts, ((0, n - len(ctx.verts)), (0, 0)), constant_values=np.nan)
    mesh = _Disks(replace(ctx, verts=points))
    mesh.ctx = ctx
    if not np.isfinite(mesh.xyz[mesh.faces[ctx.single_tris]]).all():
        raise ValueError("missing retained corner")
    return mesh


def _extend(ctx, old, edge, a, b, c, area):
    """Exchange a single straight chord for two, retaining all other TShapes."""
    ids = TopTools_IndexedMapOfShape()
    expected = ctx.helpers["edge_ids"](old, ids)
    face = TopoDS.Face_s(old.Oriented(TopAbs_FORWARD))
    outer = BRepTools.OuterWire_s(face)
    it = TopExp_Explorer(face, TopAbs_WIRE)
    wires = []
    found = False
    while it.More():
        wire = TopoDS.Wire_s(it.Current())
        wm = BRepBuilderAPI_MakeWire()
        seq = BRepTools_WireExplorer(wire, face)
        while seq.More():
            cur = seq.Current()
            if cur.IsSame(edge):
                if found or not wire.IsSame(outer):
                    return None
                found = True
                expected.remove(ids.FindIndex(cur))
                start = TopExp.FirstVertex_s(cur, True)
                u, v = (a, b) if start.IsSame(ctx.v_cache[a]) else (b, a)
                for x, y in ((u, c), (c, v)):
                    new = ctx.helpers["get_chord_edge"](x, y)
                    if (ids.Contains(new) or BRepAdaptor_Curve(new).GetType() != GeomAbs_Line):
                        return None
                    expected.add(ids.Add(new))
                    wm.Add(new)
            else:
                wm.Add(cur)
            seq.Next()
        wires.insert(0 if wire.IsSame(outer) else len(wires), wm.Wire())
        it.Next()
    if not found:
        return None
    maker = BRepBuilderAPI_MakeFace(BRep_Tool.Surface_s(face), wires[0], True)
    for wire in wires[1:]:
        maker.Add(wire)
    result = TopoDS.Face_s(maker.Face().Oriented(old.Orientation()))
    measure = ctx.helpers["measure_area"]
    if (ctx.helpers["edge_ids"](result, ids) == expected
            and BRepCheck_Analyzer(result).IsValid()
            and math.isclose(measure(result) - measure(old), area, rel_tol=1e-7, abs_tol=1e-10)):
        return result
    return None


def _absorb(mesh, counts):
    """An exactly supported ear can extend a plane without moving any sample."""
    from ..builder import _safe_retained_ring

    ctx = mesh.ctx
    planes = {u.unit_id: i for i, (u, _) in enumerate(ctx.analytic_faces)
              if u.kind == "plane" and u.orig_region_id not in ctx.seam_regions}
    fixed = ctx.seam_vertices | ctx.locked_exact_v | ctx.tight_ret_corners
    for t in ctx.single_tris:
        tri = mesh.faces[t].tolist()
        for a, b, c in (tri, tri[1:] + tri[:1], tri[2:] + tri[:2]):
            k = _key(a, b)
            uid = ctx.directed_edge_owner.get((b, a))
            if uid not in planes or k not in ctx.chord_cache or k not in ctx.analytic_boundary_edges:
                continue
            counts["plane_chords"] += 1
            other = {_key(a, c), _key(c, b)}
            if (not fixed.isdisjoint(tri) or k in ctx.prot_set or k in ctx.absorbed_edges
                    or k in ctx.strip_limits or not other.isdisjoint(ctx.analytic_boundary_edges)
                    or not other.isdisjoint(ctx.absorbed_edges) or len(mesh.owners[k]) != 1):
                continue
            unit, old = ctx.analytic_faces[planes[uid]]
            support = BRepAdaptor_Surface(old)
            edge = ctx.chord_cache[k]
            if support.GetType() != GeomAbs_Plane or BRepAdaptor_Curve(edge).GetType() != GeomAbs_Line:
                continue
            plane = support.Plane()
            pts = mesh.xyz[[a, b, c]]
            gap = max(plane.Distance(gp_Pnt(*p)) for p in pts)
            counts["plane_near"] += int(gap <= 2e-5)
            if gap > 5e-10 or not _safe_retained_ring(pts, mesh.normals[t], ctx.target_step_prec):
                continue
            area = 0.5 * np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0]))
            fresh = other.difference(ctx.chord_cache)
            new_v = c not in ctx.v_cache
            try:
                face = _extend(ctx, old, edge, a, b, c, area)
            except Exception:
                face = None
            if face is None:
                for e in fresh:
                    ctx.chord_cache.pop(e, None)
                if new_v:
                    ctx.v_cache.pop(c, None)
                mesh.rejects += 1
                continue
            ctx.analytic_faces[planes[uid]] = unit, face
            ctx.chord_cache.pop(k)
            ctx.analytic_boundary_edges.remove(k)
            ctx.analytic_boundary_edges.update(other)
            del ctx.directed_edge_owner[b, a]
            ctx.directed_edge_owner[b, c] = ctx.directed_edge_owner[c, a] = uid
            mesh.used.add(t)
            counts["absorbed"] += 1
            break


def _pairs(mesh, counts):
    """Accept a fixed diamond only within the native planar face precision."""
    from ..builder import _safe_retained_ring

    for ring, src in mesh.disks(2):
        if not mesh.used.isdisjoint(src):
            continue
        p = mesh.xyz[ring]
        n = np.cross(p[2] - p[0], p[3] - p[1])
        n /= max(np.linalg.norm(n), 1e-15)
        gap = np.max(np.abs((p - p.mean(axis=0)) @ n))
        counts["near_pairs"] += int(gap <= 2e-5)
        if (gap > min(4e-8, 0.005 * mesh.ctx.target_step_prec)
                or min(mesh.normals[list(src)] @ n) < 0.999999
                or not _safe_retained_ring(p, n, mesh.ctx.target_step_prec)):
            continue
        mesh.ctx.quads.append(ring)
        mesh.used.update(src)
        counts["quads"] += 1

def _patterns(n, two=False):
    """Nonoverlapping ears constrain the new vertex. Fill gaps with triangles."""
    for ears in combinations(range(n), 2 if n == 5 or two else 3):
        missing = {(i + 1) % n for i in ears}
        if not missing.isdisjoint(ears):
            continue
        starts = [i for i in range(n) if i not in missing]
        yield list(ears), starts


def _centers(p, ears, axis):
    # Batch the solves over equal-sized disks. A reflex ear can still give
    # a valid quad, so choose the sign using the final ring, not the ear.
    n = p.shape[1]
    a = p[:, ears]
    b = p[:, [(i + 1) % n for i in ears]]
    c = p[:, [(i + 2) % n for i in ears]]
    planes = np.cross(b - a, c - a)
    planes /= np.maximum(np.linalg.norm(planes, axis=2, keepdims=True), 1e-15)
    ok = (np.abs(np.einsum("ijk,ik->ij", planes, axis)) > 0.98).all(axis=1)
    if len(ears) == 2:
        # Search along the intersection, including points inside narrow kernels.
        h = next((i for i in ears if (i - 2) % n in ears), None)
        direction = np.cross(planes[:, 0], planes[:, 1])
        length = np.linalg.norm(direction, axis=1)
        idx = np.flatnonzero(ok & (length > 1e-6))
        axis_line = direction[idx] / length[idx, None]
        if h is None:
            # Disjoint ears need the point on the intersection nearest
            # the centroid, since there is no shared perimeter vertex.
            origin = p.mean(axis=1)
            system = np.concatenate((planes[idx], axis_line[:, None]), axis=1)
            rhs = np.sum((a[idx] - origin[idx, None]) * planes[idx], axis=2)
            rhs = np.column_stack((rhs, np.zeros(len(idx))))
            origin[idx] += np.linalg.solve(system, rhs[..., None])[..., 0]
            yield idx, origin[idx]
        else:
            origin = p[:, h]
            delta = p[idx].mean(axis=1) - origin[idx]
            step = axis_line * np.sum(axis_line * delta, axis=1, keepdims=True)
            for fraction in (1.0, 0.55, 0.25, 0.10, 1.4):
                yield idx, origin[idx] + fraction * step
        if _deck_enabled() and idx.size:
            # The centroid projection can be arbitrarily close to the
            # common corner on long strips. Parameterize the intersection
            # by the full projected span instead, independent of scale.
            offsets = p[idx] - origin[idx, None]
            along = np.einsum("ijk,ik->ij", offsets, axis_line)
            for extent in (along.min(axis=1), along.max(axis=1)):
                for fraction in (.15, .3, .45, .6, .75, .9):
                    yield idx, origin[idx] + (extent * fraction)[:, None] * axis_line
    else:
        idx = np.flatnonzero(ok & (np.abs(np.linalg.det(planes)) > 1e-9))
        if idx.size:
            origin = p[idx].mean(axis=1)
            rhs = np.sum((a[idx] - origin[:, None]) * planes[idx], axis=2)
            yield idx, origin + np.linalg.solve(planes[idx], rhs[..., None])[..., 0]


def _fans(mesh, size, two=False):
    """Enumerate fans on 5..9 perimeter vertices with positive projected sectors."""
    disks = list(mesh.disks(size))
    if not disks:
        return
    rings, sources = map(np.asarray, zip(*disks))
    normals = mesh.normals[sources]
    axis = normals.sum(axis=1)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-15)
    aligned = (np.einsum("ijk,ik->ij", normals, axis) > 0.985).all(axis=1)
    rings, sources, axis = rings[aligned], sources[aligned], axis[aligned]
    if not len(rings):
        return
    points = mesh.xyz[rings]
    precision = mesh.ctx.target_step_prec
    clearance = max(0.001, 16 * precision)
    # A priority-75 closing triangle has already spent up to 0.0014 mm.
    # No disk modified in this pass can be used again.
    limits = np.where((rings >= len(mesh.ctx.verts)).any(axis=1), 0.00018, 0.00155)
    limits *= min(1.0, float(mesh.ctx.cfg.tolerance_mm) / 0.02)
    for ears, starts in _patterns(size + 2, two):
        for ids, centers in _centers(points, ears, axis):
            rays = points[ids] - centers[:, None]
            cross = np.cross(rays, np.roll(rays, -1, axis=1))
            areas = np.einsum("ijk,ik->ij", cross, axis[ids])
            lengths = np.linalg.norm(rays, axis=2)
            good = (areas > clearance * np.maximum(lengths, np.roll(lengths, -1, axis=1))).all(axis=1)
            for j in np.flatnonzero(good):
                k = ids[j]
                normal = axis[k]
                projected = rays[j] - (rays[j] @ normal)[:, None] * normal
                dot = np.sum(projected * np.roll(projected, -1, axis=0), axis=1)
                if np.arctan2(areas[j], dot).sum() > 3 * np.pi:
                    continue
                p = points[k]
                tri = mesh.xyz[mesh.faces[sources[k]]]
                old = (np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).sum()
                       - np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).sum()) * 0.5
                ratio = float(lengths[j, starts].sum()) / max(1e-15, float(old))
                if ratio > (1.25 if size == 3 or two else 1.5):
                    continue
                # The overlay test in priority 70 reads every other point as
                # a spoke. Here two consecutive spokes can bound a triangle.
                spokes = np.repeat(p[starts], 2, axis=0)
                error = _height_error(spokes, centers[j], tri, normal)
                if error <= limits[k]:
                    ring = rings[k].tolist()
                    loops = [[ring[(i + d) % len(ring)] for d in range(3 if i in ears else 2)]
                             for i in starts]
                    yield error, ratio, sources[k].tolist(), loops, centers[j]


def _commit(mesh, src, loops, point, error):
    """Build and check the entire fan, keeping closing triangles in the usual queue."""
    from ..builder import _safe_retained_ring

    ctx = mesh.ctx
    vid = mesh.next_id
    quads, triangles = [], []
    for loop in loops:
        p = np.vstack((mesh.xyz[loop], point))
        rel = p - p.mean(axis=0)
        normal = np.cross(rel, np.roll(rel, -1, axis=0)).sum(axis=0)
        area = float(np.linalg.norm(normal)) * 0.5
        normal /= max(2 * area, 1e-15)
        if (np.min(mesh.normals[src] @ normal) < 0.96
                or np.max(np.abs(rel @ normal)) > 5e-11
                or not _safe_retained_ring(p, normal, ctx.target_step_prec)):
            return False
        if len(loop) == 3:
            quads.append((loop + [vid], area))
        else:
            triangles.append(loop + [vid])

    keys = {_key(a, b) for loop, _ in quads for a, b in zip(loop, loop[1:] + loop[:1])}
    fresh = keys.difference(ctx.chord_cache)
    fresh_v = {v for e in keys for v in e}.difference(ctx.v_cache)
    built = []
    try:
        ctx.v_cache[vid] = BRepBuilderAPI_MakeVertex(gp_Pnt(*point)).Vertex()
        for loop, area in quads:
            face = ctx.helpers["make_exact_planar_ret_face"](loop)
            if (face is None or not BRepCheck_Analyzer(face).IsValid()
                    or not math.isclose(ctx.helpers["measure_area"](face), area, rel_tol=1e-7, abs_tol=1e-11)):
                raise ValueError("invalid planar fan")
            built.append(face)
    except Exception:
        for e in fresh:
            ctx.chord_cache.pop(e, None)
        for v in fresh_v:
            ctx.v_cache.pop(v, None)
        mesh.rejects += 1
        return False
    mesh.next_id += 1
    mesh.used.update(src)
    mesh.peak = max(mesh.peak, error)
    ctx.retained_faces.extend(built)
    ctx.compaction["pass_merged_polys"] += len(built)
    for t, tri in zip(src, triangles):
        ctx.ret_work_faces[t] = tri
    return True


class PlanarCompactionV2Pass:
    name = "planar_compaction_v2"
    category = "compaction"
    phase = "post_build_compact"
    priority = 80
    version = "1.0.0"
    target_features = ("has_retained_tri",)

    def guard(self, ctx: V2PassContext) -> bool:
        return _ready(ctx, 1)

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        mesh = _mesh(ctx)
        counts = Counter()
        components = mesh.components()
        initial = len(ctx.single_tris)
        counts["closing"] = int(np.count_nonzero(np.any(mesh.faces[ctx.single_tris] >= len(ctx.verts), axis=1)))
        _absorb(mesh, counts)
        _pairs(mesh, counts)
        # Keep the original indices/coordinates as a read-only reference
        # during selection, even for disks with several closing triangles.
        ctx.ret_work_faces = mesh.faces.copy()
        closing = set()
        accepted = counts["absorbed"] + counts["quads"]
        # After the usual cover, try two exact quads on remaining six-
        # and seven-sided disks. Keep every other sector as a triangle.
        schedule = [(size, False) for size in (4, 5, 6, 7, 3)]
        if _deck_enabled():
            schedule.extend(((4, True), (5, True)))
        for size, two in schedule:
            if initial - len(mesh.used) < size:
                continue
            deck = size == 3 and _deck_enabled()

            def rank(candidate):
                error, ratio, src, loops, point = candidate
                if deck:
                    ends = next(loop for loop in loops if len(loop) == 2)
                    return _pocket_order(mesh, src, ends, point), error, ratio, src
                return error, ratio, src

            for error, ratio, src, loops, point in sorted(_fans(mesh, size, two), key=rank):
                if mesh.used.isdisjoint(src) and _commit(mesh, src, loops, point, error):
                    closing.update(src[:sum(len(loop) == 2 for loop in loops)])
                    counts[f"fan_{size}"] += 1
                    accepted += 1
        ctx.single_tris[:] = [t for t in ctx.single_tris if t not in mesh.used or t in closing]
        counts["removed"] = initial - len(ctx.single_tris)
        ctx.compaction.update({"v2_" + key: value for key, value in counts.items()})
        return dict(applied=accepted, rolled_back=mesh.rejects,
                    notes=f"singles={initial}, {mesh.counts}, components(1,2,3,4+)={components}, "
                          f"{dict(counts)}, max_height_mm={mesh.peak:.8g}")
