"""Compact retained disks after the builder has frozen its analytic trims.

The perimeter is immutable. In particular, no QEM vertex, plane constraint,
protected edge or fitted sample is released to pay for a planar fit.
"""
from __future__ import annotations

from collections import defaultdict
import math
import os
from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.gp import gp_Pnt

from .base import V2PassContext


def _key(a, b):
    return (a, b) if a < b else (b, a)


def _deck_enabled():
    return os.environ.get("WAVE6_PLANAR_DECK_COMPACT", "1") != "0"


def _ready(ctx: V2PassContext, count: int) -> bool:
    return (ctx.phase == "post_build_compact" and not ctx.preserve_network
            and ctx.ret_work_faces is not None and len(ctx.single_tris) >= count
            and ctx.verts is not None and ctx.target_step_prec > 0
            and getattr(ctx.cfg, "compact_retained_facets", True)
            and getattr(ctx.cfg, "merge_coplanar_retained_quads", True))


class _Disks:
    """Oriented edge adjacency restricted to the still unissued triangles."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.faces = ctx.ret_work_faces
        self.singles = set(ctx.single_tris)
        self.used = set()
        self.owners = defaultdict(list)
        self.neighbors = {}
        self.xyz = np.array(ctx.verts, dtype=float, copy=True)
        # The snapped array predates planarization and rim slides. Read the
        # same coordinates as get_vertex, without instantiating new vertices.
        ids = np.unique(self.faces[ctx.single_tris]).tolist()
        for v in ids:
            if v in ctx.v_cache:
                self.xyz[v] = BRep_Tool.Pnt_s(ctx.v_cache[v]).Coord()
            elif v in ctx.vertex_xyz:
                self.xyz[v] = ctx.vertex_xyz[v]
        tri = self.xyz[self.faces[ctx.single_tris]]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cr, axis=1)
        self.normals = np.zeros((len(self.faces), 3))
        self.normals[ctx.single_tris] = cr / np.maximum(area[:, None], 1e-15)
        for t, (a, b, c) in enumerate(self.faces.tolist()):
            for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                self.owners[_key(u, v)].append((t, u, v, w))

        blocked = ctx.prot_set | ctx.analytic_boundary_edges | ctx.absorbed_edges | set(ctx.chord_cache)
        fixed = ctx.seam_vertices | ctx.tight_ret_corners | ctx.locked_exact_v
        boundary = set()
        shared = protected = 0
        for edge, uses in self.owners.items():
            if len(uses) != 2 or any(h[0] not in self.singles for h in uses):
                boundary.update(edge)
                continue
            shared += 1
            if edge in ctx.prot_set:
                protected += 1
            (i, a, b, c), (j, x, y, d) = uses
            if (edge in blocked or not fixed.isdisjoint(edge) or (x, y) != (b, a)
                    or len({a, b, c, d}) != 4):
                boundary.update(edge)
                continue
            self.neighbors[a, b] = j, d
            self.neighbors[b, a] = i, c
        self.counts = dict(shared=shared, protected=protected, open_pairs=len(self.neighbors) // 2,
                           interior_vertices=len(set(ids) - boundary - fixed))
        self.limit = min(0.0014, 0.07 * float(ctx.cfg.tolerance_mm))
        self.next_id = max(len(self.xyz), max(ctx.v_cache, default=-1) + 1)
        self.peak = 0.0
        self.rejects = 0

    def components(self):
        unseen = self.singles.copy()
        counts = [0, 0, 0, 0]
        while unseen:
            queue = [unseen.pop()]
            size = 0
            while queue:
                t = queue.pop()
                size += 1
                tri = self.faces[t].tolist()
                for e in zip(tri, tri[1:] + tri[:1]):
                    nb = self.neighbors.get(e)
                    if nb and nb[0] in unseen:
                        unseen.remove(nb[0])
                        queue.append(nb[0])
            counts[min(size, 4) - 1] += 1
        return counts

    def disks(self, size):
        # Adding a distinct outside corner along a single opposing half
        # edge preserves a disk with no missing interior star or hole.
        def grow(ring, src):
            if len(src) == size:
                key = tuple(sorted(src))
                if key not in seen:
                    seen.add(key)
                    yield ring, key
                return
            for k, a in enumerate(ring):
                nb = self.neighbors.get((a, ring[(k + 1) % len(ring)]))
                if nb is None:
                    continue
                t, d = nb
                if (t <= src[0] or t in self.used or d in ring
                        or self.normals[t] @ self.normals[src[0]] < 0.96):
                    continue
                yield from grow(ring[:k + 1] + [d] + ring[k + 1:], src + [t])

        for t in self.ctx.single_tris:
            if t not in self.used:
                seen = set()
                yield from grow(self.faces[t].tolist(), [t])

    def exact_decks(self):
        """Issue a whole simple disk before greedy pairs strand an odd ear."""
        from ..builder import _safe_retained_ring

        ctx = self.ctx
        protected = {_key(a, b) for a, b in getattr(ctx.seg, "protected_edges", ())}
        protected.update(ctx.strip_limits)
        count = 0
        for size in (6, 5, 4, 3):
            for ring, src in self.disks(size):
                if not self.used.isdisjoint(src):
                    continue
                p = self.xyz[ring]
                n = self.normals[src[0]]
                span = np.linalg.norm(p - p[0], axis=1).max()
                if (np.min(self.normals[list(src)] @ n) < 1. - 1e-12
                        or np.max(np.abs((p - p[0]) @ n)) > min(5e-11, span * 1e-12)
                        or not _safe_retained_ring(p, n, ctx.target_step_prec)):
                    continue
                perimeter = {_key(a, b) for a, b in zip(ring, ring[1:] + ring[:1])}
                interior = {_key(u, v) for a, b, c in self.faces[list(src)].tolist()
                            for u, v in ((a, b), (b, c), (c, a))} - perimeter
                if len(interior) != size - 1 or not interior.isdisjoint(protected):
                    continue
                a, b, c = self.xyz[self.faces[list(src)]].transpose(1, 0, 2)
                area = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
                fresh = perimeter.difference(ctx.chord_cache)
                vertices = set(ring).difference(ctx.v_cache)
                try:
                    face = ctx.helpers["make_exact_planar_ret_face"](ring)
                    if (face is None or not BRepCheck_Analyzer(face).IsValid()
                            or not math.isclose(ctx.helpers["measure_area"](face), area,
                                                rel_tol=1e-7, abs_tol=1e-11)):
                        raise ValueError("invalid deck")
                except Exception:
                    for e in fresh:
                        ctx.chord_cache.pop(e, None)
                    for v in vertices:
                        ctx.v_cache.pop(v, None)
                    self.rejects += 1
                    continue
                ctx.retained_faces.append(face)
                ctx.compaction["pass_merged_polys"] += 1
                self.used.update(src)
                count += 1
        return count

    def exact_pairs(self):
        from ..builder import _safe_retained_ring

        for ring, src in self.disks(2):
            if not self.used.isdisjoint(src):
                continue
            p = self.xyz[ring]
            if abs((p[2] - p[0]) @ self.normals[src[0]]) > 1e-9:
                continue
            offsets = p - p.mean(axis=0)
            n = np.cross(offsets, np.roll(offsets, -1, axis=0)).sum(axis=0)
            n /= max(1e-15, np.linalg.norm(n))
            if (np.min(self.normals[list(src)] @ n) > 0.999999
                    and np.max(np.abs(offsets @ n)) <= 5e-11
                    and _safe_retained_ring(p, n, self.ctx.target_step_prec)):
                self.ctx.fitted.append((ring, list(src)))
                self.used.update(src)

    def commit(self, ring, src, point, error):
        """Make both or all three quads as one transaction on shared edges."""
        ctx = self.ctx
        make_face = ctx.helpers["make_exact_planar_ret_face"]
        vid = self.next_id
        loops = [[ring[i], ring[i + 1], ring[(i + 2) % len(ring)], vid]
                 for i in range(0, len(ring) - 1, 2)]
        keys = {_key(a, b) for loop in loops for a, b in zip(loop, loop[1:] + loop[:1])}
        fresh = keys.difference(ctx.chord_cache)
        new_vertices = set(ring).difference(ctx.v_cache)
        built = []
        try:
            ctx.v_cache[vid] = BRepBuilderAPI_MakeVertex(gp_Pnt(*point)).Vertex()
            for loop in loops:
                face = make_face(loop)
                if face is None or not BRepCheck_Analyzer(face).IsValid():
                    raise ValueError("invalid retained wire")
                pts = np.vstack((self.xyz[loop[:-1]], point))
                area = 0.5 * np.linalg.norm(np.cross(pts[2] - pts[0], pts[3] - pts[1]))
                if not np.isclose(ctx.helpers["measure_area"](face), area, atol=1e-11, rtol=1e-7):
                    raise ValueError("quad area mismatch")
                built.append(face)
        except Exception:
            for e in fresh:
                ctx.chord_cache.pop(e, None)
            for v in new_vertices | {vid}:
                ctx.v_cache.pop(v, None)
            self.rejects += 1
            return False
        self.next_id += 1
        ctx.retained_faces.extend(built)
        ctx.compaction["pass_merged_polys"] += len(built)
        self.used.update(src)
        self.peak = max(self.peak, error)
        return True


def _height_error(points, center, triangles, axis):
    """Exact PL height bound over the common projection of two disk tilings.

    Each overlay cell has affine height difference. Its extreme is at a
    perimeter vertex (zero), the new center, or a crossing of an old edge
    and a new spoke. A common projection bounds distance in both directions.
    """
    def signed(a, b):
        return np.cross(a, b) @ axis

    a, b, c = triangles.transpose(1, 0, 2)
    denom = signed(b - a, c - a)
    if np.min(denom) <= 1e-12:
        return np.inf
    u = signed(center - a, c - a) / denom
    v = signed(b - a, center - a) / denom
    inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
    if not inside.any():
        return np.inf
    gap = (a - center + u[:, None] * (b - a) + v[:, None] * (c - a)) @ axis
    peak = float(np.max(np.abs(gap[inside])))

    # Include all old triangle edges. Collinear overlaps attain extrema
    # at their endpoints, already covered by the center and perimeter.
    start = triangles.reshape(-1, 3)[:, None, :]
    edge = np.roll(triangles, -1, axis=1).reshape(-1, 3)[:, None, :] - start
    spoke = points[::2] - center
    det = signed(edge, spoke)
    nonparallel = np.abs(det) > 1e-18
    det = np.where(nonparallel, det, 1.0)
    t = signed(center - start, spoke) / det
    s = signed(center - start, edge) / det
    hit = (nonparallel & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1))
    gaps = (start - center) @ axis + t * (edge @ axis) - s * (spoke @ axis)
    return max(peak, float(np.max(np.abs(gaps[hit]), initial=0.0)))


def _candidates(mesh, size):
    """Intersect alternating ear planes, rejecting singular or folded fans."""
    disks = list(mesh.disks(size))
    if not disks:
        return
    rings, sources = map(np.asarray, zip(*disks))
    axes = mesh.normals[sources].sum(axis=1)
    axes /= np.maximum(np.linalg.norm(axes, axis=1)[:, None], 1e-15)
    aligned = np.min((mesh.normals[sources] @ axes[:, :, None])[:, :, 0], axis=1) > 0.985
    for offset in range(2 if size == 4 else 5):
        order = np.roll(rings, offset, axis=1)
        p = mesh.xyz[order]
        base = p.mean(axis=1)
        a = p[:, :size + 1:2]
        b = p[:, 1::2]
        c = np.roll(p, -2, axis=1)[:, :size + 1:2]
        normals = np.cross(b - a, c - a)
        normals /= np.maximum(np.linalg.norm(normals, axis=2)[:, :, None], 1e-15)
        ok = aligned & (np.min((normals @ axes[:, :, None])[:, :, 0], axis=1) > 0.985)
        rhs = ((a - base[:, None]) * normals).sum(axis=2)
        system = normals
        if size == 3:
            # Two planes leave a line. Take its nearest point to the centroid.
            line = np.cross(normals[:, 0], normals[:, 1])
            system = np.concatenate((normals, line[:, None]), axis=1)
            rhs = np.column_stack((rhs, np.zeros(len(p))))
        ok &= np.abs(np.linalg.det(system)) > 1e-9
        valid = np.flatnonzero(ok)
        if not len(valid):
            continue
        q = base[valid] + np.linalg.solve(system[valid], rhs[valid, :, None])[:, :, 0]
        rays = p[valid] - q[:, None]
        areas = np.einsum("ijk,ik->ij", np.cross(rays, np.roll(rays, -1, axis=1)), axes[valid])
        # Positive projected spokes and one full turn certify a simple,
        # star-shaped polygon (positive areas alone can admit a star polygon).
        lengths = np.linalg.norm(rays, axis=2)
        clearance = max(0.001, 16 * mesh.ctx.target_step_prec)
        keep = np.min(areas / np.maximum(lengths, 1e-15), axis=1) > clearance
        for j in np.flatnonzero(keep):
            k = valid[j]
            src = sources[k].tolist()
            pts = p[k]
            axis = axes[k]
            proj = rays[j] - (rays[j] @ axis)[:, None] * axis
            turns = np.arctan2(areas[j], (proj * np.roll(proj, -1, axis=0)).sum(axis=1))
            if turns.sum() > 3 * np.pi:
                continue
            tri = mesh.xyz[mesh.faces[src]]
            if size == 3:
                # With equal face count, insist on strictly less total
                # internal edge length as well as two fewer triangles.
                old = (np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).sum()
                       - np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1).sum()) * 0.5
                if lengths[j, ::2].sum() >= 0.95 * old:
                    continue
            err = _height_error(pts, q[j], tri, axis)
            if err <= mesh.limit:
                yield err, src, order[k].tolist(), q[j]


def _pocket_order(mesh, src, ends, center):
    """Rank certified pentagon covers by the area converted to planar quads."""
    a, b, c = mesh.xyz[mesh.faces[src]].transpose(1, 0, 2)
    total = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    u, v = mesh.xyz[ends] - center
    return np.linalg.norm(np.cross(u, v)) - total


def _retile(mesh, size):
    from ..builder import _safe_retained_ring

    replacements = {}
    accepted = 0
    precision = mesh.ctx.target_step_prec
    for err, src, ring, point in sorted(_candidates(mesh, size), key=lambda x: x[:3]):
        if not mesh.used.isdisjoint(src):
            continue
        p = mesh.xyz[ring]
        for i in range(0, len(ring), 2):
            stop = 2 if i + 1 < len(ring) else 1
            corners = [p[(i + j) % len(ring)] for j in range(stop + 1)]
            pts = np.array(corners + [point])
            n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            n /= max(1e-15, np.linalg.norm(n))
            if (np.max(np.abs((pts - pts[0]) @ n)) > 5e-11
                    or np.min(mesh.normals[src] @ n) < 0.96
                    or not _safe_retained_ring(pts, n, precision)):
                break
        else:
            vid = mesh.next_id
            if mesh.commit(ring, src, point, err):
                accepted += 1
                if size == 3:
                    replacements[src[0]] = (ring[-1], ring[0], vid)
    if replacements:
        # Leave the residual triangle to the builder's usual exact emitter.
        faces = mesh.faces.copy()
        for t, tri in replacements.items():
            faces[t] = tri
        mesh.ctx.ret_work_faces = faces
    mesh.ctx.single_tris[:] = [t for t in mesh.ctx.single_tris if t not in mesh.used or t in replacements]
    return accepted


class PlanarCompactionPass:
    name = "planar_compaction"
    category = "compaction"
    phase = "post_build_compact"
    priority = 70
    version = "1.0.0"
    target_features = ("has_retained_tri",)

    def guard(self, ctx: V2PassContext) -> bool:
        return _ready(ctx, 2)

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        mesh = _Disks(ctx)
        counts = mesh.components()
        decks = mesh.exact_decks() if _deck_enabled() else 0
        used = len(mesh.used)
        mesh.exact_pairs()
        pairs = (len(mesh.used) - used) // 2
        fans = _retile(mesh, 4)
        ctx.compaction.update({"planar_exact_pairs": pairs, "planar_hex_disks": fans})
        return dict(applied=decks + pairs + fans, rolled_back=mesh.rejects,
                    notes=f"{mesh.counts}, components(1,2,3,4+)={counts}, "
                          f"decks={decks}, pairs={pairs}, hexagons={fans}, max_height_mm={mesh.peak:.8g}")
