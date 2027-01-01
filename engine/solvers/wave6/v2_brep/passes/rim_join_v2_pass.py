"""Compact warped retained rim disks after the first circle/plane pass."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.gp import gp_Pnt

from ..geometry import outward_normals, signed_distance, surface_uv
from .base import V2PassContext
from .circle_plane_join_pass import CirclePlaneJoinPass, _arc, _Join, _key, _replace


_CAP = 5.6e-4  # attach_chord_pcurve uses 1.15 * bound + 2e-7
_ETOL = 6.5e-4


def _pairs(ring):
    return zip(ring, ring[1:] + ring[:1])


def _normal(p, q, r):
    n = np.cross(q - p, r - p)
    return n / max(np.linalg.norm(n), 1e-15)


def _roots(unit, centers, h, offsets):
    """All sign-changing branches in the plane at each chord station."""
    def distance(pts):
        return signed_distance(unit.kind, unit.params, pts)

    grid = centers[:, None, :] + offsets[None, :, None] * h
    d = distance(grid.reshape(-1, 3)).reshape(grid.shape[:2])
    i, j = np.where(d[:, :-1] * d[:, 1:] <= 0)
    if not len(i):
        return []
    lo, hi = offsets[j], offsets[j + 1]
    for _ in range(32):
        mid = (lo + hi) / 2
        left = distance(centers[i] + mid[:, None] * h) * d[i, j] <= 0
        hi, lo = np.where(left, mid, hi), np.where(left, lo, mid)
    return list(zip(i, hi))


def _section(ctx, unit, pts, apex, stats, diagnose=False):
    """Trace a planar section. Bound normal error over the swept strip.

    The direction transverse to the chord can be almost tangent to the
    support. Search further in that direction, including asymmetric
    stations, while retaining the original normal and trim error budgets.
    """
    p, q = pts[0], pts[-1]
    base = q - p
    length = np.linalg.norm(base)
    n = _normal(p, q, apex)
    h = np.cross(n, base / length)
    height = (apex - p) @ h
    tol = ctx.target_step_prec
    budget = min(0.003, 0.15 * ctx.cfg.tolerance_mm)
    alt = ctx.helpers["tri_alt3_s"]
    over = ctx.helpers["uv_v_overshoot_mm"]
    surf = unit.bundle.surface
    count = len(pts) - 1
    station = (pts - p) @ base / length**2
    offset = np.linalg.norm(pts - p - station[:, None] * base, axis=1).max()
    if min(alt(p, q, apex), length) < max(0.002, 24 * tol):
        if diagnose:
            stats["v1_small"] += 1
        return None
    if np.min(np.diff(station)) <= 0 or offset > budget:
        if diagnose:
            stats["v1_offset"] += 1
        return None
    align = abs(outward_normals(unit.kind, unit.params, (p + q) / 2) @ n)
    if align < 0.96:
        if diagnose:
            stats["v1_alignment"] += 1
        return None

    def check(path, legacy):
        uv = np.array([surface_uv(unit.bundle, x, u_ref=unit.u_center, v_ref=unit.v_center)
                       for x in path])
        span = np.ptp(uv, axis=0)
        if span[0] > math.pi / 2 or (surf.IsVPeriodic() and span[1] > math.pi / 2):
            return 4
        # Sample from the old chord to every segment of the planar trace.
        s = (path - p) @ base / length**2
        foot = p + s[:, None] * base
        strip = foot[:, None, :] + np.linspace(0, 1, 5)[None, :, None] * (path - foot)[:, None, :]
        sweep = (strip[:-1, None] + np.linspace(0, 1, 5)[None, :, None, None]
                 * np.diff(strip, axis=0)[:, None]).reshape(-1, 3)
        if (np.max(abs(signed_distance(unit.kind, unit.params, sweep))) > budget
                or np.min(abs(outward_normals(unit.kind, unit.params, sweep) @ n)) < 0.96):
            return 5
        for a, b, u, v in zip(path, path[1:], uv, uv[1:]):
            ht = alt(a, b, apex)
            frac = 0.08 if legacy else 0.08 / count
            if (np.cross(b - a, apex - a) @ n < frac * length * height
                    or ht < max(0.001, 16 * tol)):
                return 6
            cap = min(_CAP, 0.40 * ctx.effective_edge_tol_cap, 0.05 * ht, 0.02 * np.linalg.norm(b - a))
            if ctx.helpers["strip_pcurve"](unit, a, b, u, v, cap) is None:
                return 7
        return 8

    # Replay the original grid first to distinguish no intersection from
    # rejected roots. A feasible survivor previously failed at face commit.
    for legacy in ((True, False) if diagnose else (False,)):
        if legacy:
            reach = min(0.46 * length, 2.5 * ctx.cfg.tolerance_mm)
            stations = np.array([0.5, 0.44, 0.56, 0.36, 0.64, 0.29, 0.71, 0.22, 0.78])
        else:
            reach = min(0.8 * length, 6 * ctx.cfg.tolerance_mm)
            stations = (np.linspace(0.1, 0.9, 33) if count == 2 else
                        np.arange(1, count) / count)
        centers = p + stations[:, None] * base
        roots = _roots(unit, centers, h, np.linspace(-reach, min(reach, 0.84 * height), 33 if legacy else 81))
        best = 0
        choices = {}
        for i, d in sorted(roots, key=lambda z: abs(z[1]) + 0.15 * length * abs(stations[z[0]] - 0.5)):
            x = centers[i] + d * h
            if abs(signed_distance(unit.kind, unit.params, x)) > 1e-10:
                best = max(best, 1)
                continue
            if over(unit, x) > 1e-10:
                best = max(best, 2)
                continue
            if count > 2:
                choices.setdefault(i, x)
                continue
            path = np.array([p, x, q])
            if legacy and not ctx.helpers["safe_retained_ring"](np.array([p, x, q, apex]), n, tol):
                best = max(best, 3)
                continue
            best = max(best, check(path, legacy))
            if best == 8:
                if legacy:
                    stats["v1_commit"] += 1
                return path
        if legacy:
            label = ("no_bracket", "residual", "v_bounds", "ring", "chart", "sweep", "ear", "chord")[best]
            stats["v1_" + label] += 1
        elif count > 2 and len(choices) == len(stations):
            path = np.array([p, *(choices[i] for i in range(len(stations))), q])
            if check(path, False) == 8:
                return path
    return None


def _simple(pts, n, precision):
    """Allow nearly straight continuations, but reject folds and close trims."""
    e = np.roll(pts, -1, axis=0) - pts
    lens = np.linalg.norm(e, axis=1)
    gap = max(0.001, 16 * precision)
    if np.min(lens) < gap:
        return False
    unit = e / lens[:, None]
    if np.min(np.sum(unit * np.roll(unit, 1, axis=0), axis=1)) < -0.995:
        return False
    rel = pts[None, :, :] - pts[:, None, :]
    side = np.einsum("ijk,ik->ij", rel, np.cross(n, e))
    i = np.arange(len(e))
    side[i, (i + 1) % len(e)] = 0
    crosses = side * np.roll(side, -1, axis=1) < 0
    if np.any(crosses & crosses.T):
        return False
    t = np.einsum("ijk,ik->ij", rel, unit)
    dist = np.linalg.norm(rel - np.clip(t, 0, lens[:, None])[:, :, None] * unit[:, None, :], axis=2)
    dist[i, i] = dist[i, (i + 1) % len(e)] = np.inf
    return dist.min() >= gap


def _stage(ctx, indices, changes, rings, xyz):
    """Replace whole chains on all incident supports as one transaction."""
    edges = ctx.chord_cache
    touched = {_key(a, b) for ring in rings for a, b in _pairs(ring)}
    moved = {v: x for _, chain, path in changes for v, x in zip(chain[1:-1], path[1:-1])}
    saved = [(c, {k: c.get(k) for k in keys}) for c, keys in (
        (ctx.v_cache, moved), (edges, touched), (ctx.strip_limits, touched),
        (ctx.strip_pcurve_refined, touched))]
    committed = False
    staged = {}
    try:
        for v, x in moved.items():
            ctx.v_cache[v] = BRepBuilderAPI_MakeVertex(gp_Pnt(*x)).Vertex()
        by_unit = defaultdict(dict)
        for unit, chain, _ in changes:
            for a, b in zip(chain, chain[1:]):
                key = _key(a, b)
                by_unit[unit.unit_id][key] = edges.pop(key)
                ctx.strip_limits[key] = _CAP
                ctx.helpers["attach_chord_pcurve"](*key, unit, unit.u_center, unit.v_center, is_ret_border=True)
        measure = ctx.helpers["measure_area"]
        faces = []
        for ring in rings:
            pts = np.array([moved.get(v, xyz[v]) for v in ring])
            area = 0.5 * np.linalg.norm(np.cross(pts - pts[0], np.roll(pts, -1, axis=0) - pts[0]).sum(axis=0))
            face = ctx.helpers["make_exact_planar_ret_face"](ring)
            if (face is None or area <= 1e-10 or BRep_Tool.Tolerance_s(face) > 5e-7
                    or not BRepCheck_Analyzer(face).IsValid()
                    or not math.isclose(area, measure(face), rel_tol=1e-7, abs_tol=1e-11)):
                return None
            faces.append(face)
        for uid, old in by_unit.items():
            idx = indices[uid]
            unit, face = ctx.analytic_faces[idx]
            new = {k: edges[k] for k in old}
            gaps = {k: 5 * BRep_Tool.Tolerance_s(e) for k, e in new.items()}
            replacement = ctx.helpers["replace_rim_edges"](unit, face, old, new, gaps, rel_tol=0.20)
            if replacement is None or abs(measure(replacement) - unit.area_mm2) > max(0.25 * unit.area_mm2, 0.18):
                return None
            staged[idx] = unit, replacement
        peak = max(BRep_Tool.Tolerance_s(edges[k]) for k in touched)
        if peak > _ETOL:
            return None
        for idx, result in staged.items():
            ctx.analytic_faces[idx] = result
        ctx.retained_faces.extend(faces)
        ctx.vertex_xyz.update(moved)
        committed = True
        return peak
    finally:
        if not committed:
            for cache, items in saved:
                for key, value in items.items():
                    if value is None:
                        cache.pop(key, None)
                    else:
                        cache[key] = value

def _partial(ctx, sides, pieces, xyz, normal, stats):
    """Retire disjoint pairs of ears sharing a spoke and a free rim vertex.

    A two-sided split may use a vertex on the other chain as the common
    apex. Keep that vertex fixed, along with both ends of each local fan.
    """
    incident = defaultdict(list)
    for i, tri in enumerate(pieces):
        for v in tri:
            incident[v].append(i)
    used, fixed, moved = set(), set(), set()
    rings, changes = [], []
    for unit, chain in sides:
        for a, m, b in zip(chain, chain[1:], chain[2:]):
            pair = incident[m]
            if (len(pair) != 2 or used.intersection(pair) or m in fixed
                    or a in moved or b in moved):
                continue
            i, j = pair
            shared = (set(pieces[i]) & set(pieces[j])) - {m}
            if len(shared) != 1:
                continue
            c = next(iter(shared))
            if c in moved or set(pieces[i] + pieces[j]) != {a, m, b, c}:
                continue
            pts = np.array([xyz[a], xyz[m], xyz[b]])
            n = _normal(pts[0], pts[2], xyz[c])
            if abs(n @ normal) < 0.98:
                continue
            ids = [a, m, b, c]
            if abs((pts[1] - pts[0]) @ n) > 1e-10:
                path = _section(ctx, unit, pts, xyz[c], stats)
                if path is None or not _simple(np.vstack([path, xyz[c]]), n, ctx.target_step_prec):
                    continue
                changes.append((unit, [a, m, b], path))
                moved.add(m)
            elif not _simple(np.vstack([pts, xyz[c]]), n, ctx.target_step_prec):
                continue
            rings.append(ids if n @ normal > 0 else ids[::-1])
            used.update(pair)
            fixed.update(ids)
    if not used:
        return [], []
    rings.extend(list(tri) for i, tri in enumerate(pieces) if i not in used)
    return rings, changes


def _solve(ctx, indices, t, units, stats):
    tri = ctx.faces[t].tolist()
    pieces = ctx.split_ret_subtris[t]
    ring, sides = [], []
    for a, b in _pairs(tri):
        key = _key(a, b)
        seq = ctx.curved_subdiv_chains.get(key)
        if seq is None:
            ring.append(a)
        else:
            sides.append((units.get(key), seq))
            ring.extend((seq if a < b else seq[::-1])[:-1])
    if not sides or len(set(ring)) != len(ring) or len(ring) != len(pieces) + 2:
        return
    xyz = {v: np.asarray(BRep_Tool.Pnt_s(ctx.helpers["get_vertex"](v)).Coord()) for v in ring}
    p, q, r = (xyz[v] for v in tri)
    n = _normal(p, q, r)
    warp = max(abs((x - p) @ n) for x in xyz.values())
    if warp <= min(1.5e-6, 0.15 * ctx.target_step_prec):
        return  # Builder emits the whole ring.
    group = "multi_side" if len(sides) > 1 else "multi_ear" if len(pieces) > 2 else "fan"
    stats["input_" + group] += 1
    stats["input_triangles"] += len(pieces)
    if t in ctx.protected_parents or not ctx.seam_vertices.isdisjoint(ring):
        stats["protected_" + group] += 1
        return
    for u, seq in sides:
        if (u is None or u.unit_id not in indices or u.orig_region_id in ctx.seam_regions
                or u.kind not in ("cylinder", "sphere", "cone", "torus")
                or (seq[0], seq[-1]) in ctx.absorbed_edges
                or any(_key(a, b) not in ctx.chord_cache for a, b in zip(seq, seq[1:]))):
            stats["unavailable"] += 1
            return

    changes = []
    result = None
    method = "section"
    for u, chain in sides:
        pts = np.array([xyz[v] for v in chain])
        if np.max(abs((pts - p) @ n)) <= 1e-10:
            continue
        apex = xyz[next(v for v in tri if v not in (chain[0], chain[-1]))]
        a, b = pts[0], pts[-1]
        # For a longer one-sided chain also try the exact closed-form
        # section. Reuse the original many-to-one edge and wire audit.
        if len(sides) == 1 and len(chain) > 3:
            idx = indices[u.unit_id]
            face = ctx.analytic_faces[idx][1]
            base = b - a
            length = np.linalg.norm(base)
            s = (pts - a) @ base / length**2
            offset = np.linalg.norm(pts - a - s[:, None] * base, axis=1).max()
            limit = min(0.003, 0.15 * ctx.cfg.tolerance_mm,
                        0.08 * ctx.helpers["tri_alt3_s"](a, b, apex), 0.04 * length)
            if np.min(np.diff(s)) > 0 and offset < limit:
                found = _arc(ctx, u, face, chain, pts, n, limit)
                if found is not None:
                    edge, travel = found
                    item = _Join(t, tri, chain, travel + offset, arc=edge)
                    joined = _replace(ctx, u, face, [item])
                    if joined is not None:
                        ctx.analytic_faces[idx] = u, joined[0]
                        ctx.retained_faces.extend(joined[1])
                        ctx.exact_edge_count += 1
                        for v in chain[1:-1]:
                            ctx.v_cache.pop(v, None)
                            ctx.vertex_xyz.pop(v, None)
                        method = "conic"
                        result = BRep_Tool.Tolerance_s(edge)
                        rings = [tri]
                        break
        path = _section(ctx, u, pts, apex, stats, diagnose=group == "fan")
        if path is None:
            break
        changes.append((u, chain, path))
    else:
        moved = {v: x for _, seq, path in changes for v, x in zip(seq[1:-1], path[1:-1])}
        coords = np.array([moved.get(v, xyz[v]) for v in ring])
        if (_simple(coords, n, ctx.target_step_prec)
                and np.max(abs((coords - p) @ n)) < 1e-9):
            # Start with a non-collinear corner so the builder's four-point
            # plane construction is well conditioned on long runs.
            e = np.roll(coords, -1, axis=0) - coords
            i = int(np.argmax(np.cross(e, np.roll(e, -1, axis=0)) @ n))
            rings = [ring[i:] + ring[:i]]
            result = _stage(ctx, indices, changes, rings, xyz)
            if result is None:
                stats["rollbacks"] += 1
        else:
            stats["unsafe_ring"] += 1

    if result is None and len(pieces) > 2:
        rings, changes = _partial(ctx, sides, pieces, xyz, n, stats)
        if rings:
            method = "partial"
            result = _stage(ctx, indices, changes, rings, xyz)
            if result is None:
                stats["rollbacks"] += 1
    if result is None:
        return
    for _, seq in sides:
        del ctx.curved_subdiv_chains[seq[0], seq[-1]]
    ctx.split_ret_tris.remove(t)
    del ctx.split_ret_subtris[t]
    stats[method] += 1
    stats["joined_" + group] += 1
    stats["faces_saved"] += len(pieces) - len(rings)
    stats["triangles_saved"] += len(pieces) - (0 if method == "conic" else sum(len(x) == 3 for x in rings))
    stats["polygons"] += sum(len(x) > 3 for x in rings)
    stats["max_etol_nm"] = max(stats["max_etol_nm"], math.ceil(result * 1e6))


class RimJoinV2Pass:
    name = "rim_join_v2"
    category = "retained_compaction"
    phase = "post_build_compact"
    priority = 60
    version = "2.0.0"
    target_features = CirclePlaneJoinPass.target_features

    def guard(self, ctx: V2PassContext) -> bool:
        return (ctx.phase == self.phase and ctx.cfg.enforce_smlib_vise and not ctx.preserve_network
                and bool(ctx.analytic_faces and ctx.split_ret_tris)
                and any(tag in ctx.feature_tags for tag in self.target_features))

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        stats = Counter()
        indices = {u.unit_id: i for i, (u, _) in enumerate(ctx.analytic_faces)}
        units = {(a, b): u for _, a, b, u, _ in ctx.ret_cands}
        for t in sorted(ctx.split_ret_tris):
            if not ctx.split_ret_subtris.get(t):
                continue
            try:
                _solve(ctx, indices, t, units, stats)
            except (RuntimeError, ValueError) as exc:
                stats["skipped_" + type(exc).__name__] += 1
        ctx.compaction.update({"rim_v2_" + k: v for k, v in stats.items()})
        ctx.compaction["pass_merged_polys"] += stats["polygons"]
        return {"applied": stats["section"] + stats["partial"] + stats["conic"],
                "rolled_back": stats["rollbacks"],
                "notes": ", ".join(f"{k}={v}" for k, v in sorted(stats.items()))}
