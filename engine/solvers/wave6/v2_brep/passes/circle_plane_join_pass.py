"""Recover analytic trims between a curved support and a retained plane."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve2d
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepTools import BRepTools_ReShape
from OCP.Geom import Geom_Circle, Geom_Ellipse
from OCP.GeomProjLib import GeomProjLib
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.gp import gp_Pnt, gp_Vec2d

from ..geometry import _closed_form_intersection_curves, outward_normals, signed_distance
from .base import V2PassContext


def _key(a, b):
    return (a, b) if a < b else (b, a)


@dataclass
class _Join:
    parent: int
    tri: list[int]
    chain: list[int]
    travel: float
    arc: Any = None
    midpoint: np.ndarray | None = None

    @property
    def key(self):
        return self.chain[0], self.chain[-1]

    @property
    def chords(self):
        return [_key(a, b) for a, b in zip(self.chain, self.chain[1:])]


def _arc(ctx, unit, face, chain, points, normal, limit):
    """Require both endpoints and both surface traces to agree in 3D."""
    a, b = chain[0], chain[-1]
    pa, pb = points[0], points[-1]
    delta = pb - pa
    probes = np.array([pa, pb])
    project = ctx.helpers["project_chain_onto_curve"]
    curves = _closed_form_intersection_curves(
        "plane", {"origin": pa, "normal": normal}, unit.kind, unit.params, probes,
    )
    # A torus parallel or meridian can yield two circles. The endpoints
    # must select the same branch. Keep near-circular ellipses as ellipses.
    for curve in curves:
        if isinstance(curve, Geom_Ellipse):
            if curve.MinorRadius() < 0.12 or curve.MajorRadius() > 4.5 * curve.MinorRadius():
                continue
        elif not isinstance(curve, Geom_Circle) or curve.Radius() < 0.12:
            continue
        proj = project(curve, probes)
        if proj is not None and proj[0][1] < proj[0][0]:
            curve = curve.Reversed()
            proj = project(curve, probes)
        if proj is None or proj[1] > min(5e-8, 0.04 * ctx.target_step_prec):
            continue
        lo, hi = map(float, proj[0])
        if not 1e-5 < hi - lo < 0.5:
            continue
        params = np.linspace(lo, hi, 25)
        xyz = np.array([curve.Value(float(t)).Coord() for t in params])
        station = (xyz - pa) @ delta / (delta @ delta)
        travel = float(np.linalg.norm(xyz - pa - station[:, None] * delta, axis=1).max())
        if (np.min(np.diff(station)) <= 0 or travel > limit
                or np.max(np.abs((xyz - pa) @ normal)) > 5e-8
                or np.max(np.abs(signed_distance(unit.kind, unit.params, xyz))) > 5e-8
                or any(ctx.helpers["uv_v_overshoot_mm"](unit, p) > ctx.uv_over_refine_thresh for p in xyz)):
            continue

        surf = unit.bundle.surface
        uv = GeomProjLib.Curve2d_s(curve, lo, hi, surf, 1e-9)
        if uv is None:
            continue
        old = BRepAdaptor_Curve2d(ctx.chord_cache[_key(a, chain[1])], face)
        ref = old.Value((old.FirstParameter() + old.LastParameter()) * 0.5)
        center = uv.Value((lo + hi) * 0.5)
        for periodic, period, dx, dy in (
            (surf.IsUPeriodic(), surf.UPeriod, ref.X() - center.X(), 0.0),
            (surf.IsVPeriodic(), surf.VPeriod, 0.0, ref.Y() - center.Y()),
        ):
            if periodic:
                span = period()
                uv.Translate(gp_Vec2d(span * round(dx / span), span * round(dy / span)))
        if any(surf.Value(*uv.Value(float(t)).Coord()).Distance(curve.Value(float(t))) > 5e-8
               for t in params):
            continue
        vertex = ctx.helpers["get_vertex"]
        edge = BRepBuilderAPI_MakeEdge(curve, vertex(a), vertex(b), lo, hi).Edge()
        builder = BRep_Builder()
        builder.UpdateEdge(edge, uv, surf, TopLoc_Location(), 2e-7)
        builder.Range(edge, lo, hi)
        builder.SameRange(edge, True)
        builder.SameParameter(edge, True)
        if BRep_Tool.Tolerance_s(edge) <= 5e-7 and BRepCheck_Analyzer(edge).IsValid():
            return edge, travel
    return None


def _planar_point(ctx, unit, p, q, apex, normal):
    """Try either branch of the section, including a turn away from the apex.

    Near tangency the closest root can pinch an ear, and two valid chords
    need not have equal lengths. Bound normal error over the whole swept
    strip independently of lateral motion along the plane.
    """
    from ..geometry import surface_uv

    base = q - p
    length = float(np.linalg.norm(base))
    h = np.cross(normal, base / length)
    height = float((apex - p) @ h)
    precision = ctx.target_step_prec
    budget = min(0.003, 0.15 * ctx.cfg.tolerance_mm)
    reach = min(0.46 * length, 2.5 * ctx.cfg.tolerance_mm)
    uv_at = lambda pt: surface_uv(unit.bundle, pt, u_ref=unit.u_center, v_ref=unit.v_center)
    uv0, uv1 = uv_at(p), uv_at(q)

    def distance(pts):
        return signed_distance(unit.kind, unit.params, pts)

    stations = np.array([0.5, 0.44, 0.56, 0.36, 0.64, 0.29, 0.71, 0.22, 0.78])
    centers = p + stations[:, None] * base
    offsets = np.linspace(-reach, min(reach, 0.84 * height), 33)
    grid = centers[:, None, :] + offsets[None, :, None] * h
    values = distance(grid.reshape(-1, 3)).reshape(grid.shape[:2])
    i, j = np.where(values[:, :-1] * values[:, 1:] <= 0)
    if len(i) == 0:
        return None
    lo, hi = offsets[j], offsets[j + 1]
    for _ in range(29):
        mid = (lo + hi) * 0.5
        left = distance(centers[i] + mid[:, None] * h) * values[i, j] <= 0
        hi, lo = np.where(left, mid, hi), np.where(left, lo, mid)
    for k in np.argsort(np.abs(hi) + 0.15 * length * abs(stations[i] - 0.5)):
        z = centers[i[k]]
        x = z + hi[k] * h
        if (abs(distance(x)) > 1e-10 or ctx.helpers["uv_v_overshoot_mm"](unit, x) > 1e-10
                or not ctx.helpers["safe_retained_ring"](np.array([p, x, q, apex]), normal, precision)):
            continue
        uvx = uv_at(x)
        uv_range = np.ptp([uv0, uvx, uv1], axis=0)
        if uv_range[0] > math.pi / 2 or (unit.bundle.surface.IsVPeriodic() and uv_range[1] > math.pi / 2):
            continue
        sweep = np.array([a + f * (z + s * (x - z) - a)
                          for a in (p, q) for f in (0.25, 0.5, 0.75, 1.0)
                          for s in (0.0, 0.25, 0.5, 0.75, 1.0)])
        if (np.max(abs(distance(sweep))) > budget
                or np.min(abs(outward_normals(unit.kind, unit.params, sweep) @ normal)) < 0.96):
            continue
        for a, b, u, v in ((p, x, uv0, uvx), (x, q, uvx, uv1)):
            alt = ctx.helpers["tri_alt3_s"](a, b, apex)
            if (np.cross(b - a, apex - a) @ normal < 0.08 * length * height
                    or alt < max(0.001, 16 * precision)):
                break
            cap = min(5.6e-4, 0.40 * ctx.effective_edge_tol_cap, 0.05 * alt, 0.02 * np.linalg.norm(b - a))
            if ctx.helpers["strip_pcurve"](unit, a, b, u, v, cap) is None:
                break
        else:
            return x, float(abs(hi[k]))
    return None


def _candidate(ctx, unit, face, t, tri, chain, stats):
    def xyz(v):
        return np.array(BRep_Tool.Pnt_s(ctx.helpers["get_vertex"](v)).Coord())

    a, b = chain[0], chain[-1]
    points = np.array([xyz(v) for v in chain])
    p, q = points[0], points[-1]
    apex = xyz(next(v for v in tri if v not in (a, b)))
    delta = q - p
    length = float(np.linalg.norm(delta))
    alt = ctx.helpers["tri_alt3_s"](p, q, apex)
    if min(length, alt) < max(0.002, 24 * ctx.target_step_prec):
        return None
    normal = np.cross(delta, apex - p)
    normal /= np.linalg.norm(normal)
    mid = (p + q) * 0.5
    alignment = abs(float(outward_normals(unit.kind, unit.params, mid) @ normal))
    limit = min(0.003, 0.15 * ctx.cfg.tolerance_mm, 0.05 * alt, 0.02 * length)
    if len(chain) > 2:
        warp = float(np.max(np.abs((points - p) @ normal)))
        if warp <= min(1.5e-6, 0.15 * ctx.target_step_prec):
            return None  # already eligible for the builder's polygon emission
        stats["warped_" + unit.kind] += 1
        ts = (points - p) @ delta / length**2
        offset = float(np.linalg.norm(points - p - ts[:, None] * delta, axis=1).max())
        if np.min(np.diff(ts)) <= 0 or offset > min(0.003, 0.15 * ctx.cfg.tolerance_mm):
            return None
    else:
        offset = 0.0
        if abs(signed_distance(unit.kind, unit.params, mid)) < 1e-6:
            return None
    if alignment < 0.9995 and offset <= limit:
        found = _arc(ctx, unit, face, chain, points, normal, limit)
        if found is not None:
            edge, travel = found
            return _Join(t, tri, chain, travel + offset, arc=edge)
    if len(chain) == 3 and alignment >= 0.96:
        result = _planar_point(ctx, unit, p, q, apex, normal)
        if result is not None:
            point, travel = result
            return _Join(t, tri, chain, travel, midpoint=point)
    return None


def _replace(ctx, unit, face, batch, *, closing=()):
    """Stage both sides. No topology is published until the batch checks pass."""
    chords = ctx.chord_cache
    changed = {key for item in batch for key in item.chords}
    touched = set(changed)
    for item in batch:
        touched.update(_key(a, b) for a, b in zip(item.tri, item.tri[1:] + item.tri[:1]))
    vertices = {v for item in batch for v in item.tri + item.chain}
    for ring in closing:
        vertices.update(ring)
        touched.update(_key(a, b) for a, b in zip(ring, ring[1:] + ring[:1]))
    saved = [(cache, {k: cache.get(k) for k in keys}) for cache, keys in (
        (chords, touched), (ctx.v_cache, vertices), (ctx.strip_limits, changed),
        (ctx.strip_pcurve_refined, changed),
    )]
    old = {key: chords[key] for key in changed}
    new, gaps = {}, {}
    planar = []
    measure = ctx.helpers["measure_area"]
    arcs = batch[0].arc is not None
    joined = arcs and len(batch[0].chain) > 2
    reshape = BRepTools_ReShape() if joined else None
    committed = False
    try:
        rings = []
        for item in batch:
            a, b = item.key
            ring = list(item.tri)
            if arcs:
                if joined:
                    # The first chord and the arc both run from the smaller
                    # original id. ReShape preserves reversed uses in wires.
                    reshape.Replace(old[item.chords[0]], item.arc)
                    for key in item.chords[1:]:
                        reshape.Remove(old[key])
                chords[item.key] = new[item.key] = item.arc
                gaps[item.key] = 2.1 * item.travel
            else:
                m = item.chain[1]
                ctx.v_cache[m] = BRepBuilderAPI_MakeVertex(gp_Pnt(*item.midpoint)).Vertex()
                for key in item.chords:
                    del chords[key]
                    ctx.strip_limits[key] = 5.6e-4
                    edge, _, _ = ctx.helpers["attach_chord_pcurve"](
                        *key, unit, unit.u_center, unit.v_center, is_ret_border=True,
                    )
                    tol = BRep_Tool.Tolerance_s(edge)
                    if tol > 6.5e-4:
                        return None
                    new[key] = chords[key]
                    gaps[key] = 5.0 * tol
                k = next(i for i in range(3) if _key(ring[i - 1], ring[i]) == item.key)
                ring.insert(k, m)
            rings.append(ring)
        for ring in (*rings, *closing):
            result = ctx.helpers["make_exact_planar_ret_face"](ring)
            if (result is None or BRep_Tool.Tolerance_s(result) > 5e-7
                    or not BRepCheck_Analyzer(result).IsValid() or not measure(result) > 0):
                return None
            planar.append(result)

        # For many-to-one substitutions, verify the entire edge set first.
        # Reuse the same wire, hole and clearance audit as one-to-one swaps.
        audit_face = face
        if joined:
            ids = TopTools_IndexedMapOfShape()
            edge_ids = ctx.helpers["edge_ids"]
            expected = edge_ids(face, ids)
            for edge in old.values():
                expected.remove(ids.FindIndex(edge))
            expected.update(ids.Add(edge) for edge in new.values())
            audit_face = TopoDS.Face_s(reshape.Apply(face))
            if edge_ids(audit_face, ids) != expected:
                return None
        replacement = ctx.helpers["replace_rim_edges"](
            unit, audit_face, new if joined else old, new, gaps, rel_tol=0.01 if arcs else 0.20,
        )
        if replacement is None:
            return None
        area = measure(replacement)
        if (not math.isclose(area, measure(face), rel_tol=0.01 if arcs else 0.20)
                or abs(area - unit.area_mm2) > max(0.25 * unit.area_mm2, 0.18)):
            return None
        if arcs:
            if any(BRep_Tool.Tolerance_s(edge) > 5e-7 for edge in new.values()):
                return None
            for key in changed | new.keys():
                chords.pop(key, None)
                ctx.strip_limits.pop(key, None)
                ctx.strip_pcurve_refined.pop(key, None)
        committed = True
        return replacement, planar
    finally:
        if not committed:
            for cache, entries in saved:
                for key, value in entries.items():
                    if value is None:
                        cache.pop(key, None)
                    else:
                        cache[key] = value


class CirclePlaneJoinPass:
    name = "circle_plane_join"
    category = "retained_compaction"
    phase = "post_build_compact"
    priority = 55
    version = "1.0.0"
    target_features = (
        "has_cyl_plane_edge", "has_cone_plane_edge", "has_sphere_plane_edge", "has_torus_plane_edge",
    )

    def guard(self, ctx: V2PassContext) -> bool:
        return (ctx.phase == self.phase and not ctx.preserve_network
                and any(tag in ctx.feature_tags for tag in self.target_features)
                and bool(ctx.analytic_faces and (ctx.single_tris or ctx.split_ret_tris))
                and ctx.cfg.enforce_smlib_vise)

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        indices = {u.unit_id: i for i, (u, _) in enumerate(ctx.analytic_faces)}
        stats = Counter()
        batches = defaultdict(list)
        done = set()

        def propose(uid, t, tri, chain):
            if uid not in indices or not ctx.seam_vertices.isdisjoint(tri):
                return False
            unit, face = ctx.analytic_faces[indices[uid]]
            if (unit.kind not in ("cylinder", "sphere", "cone", "torus")
                    or unit.orig_region_id in ctx.seam_regions
                    or (chain[0], chain[-1]) in ctx.absorbed_edges
                    or any(_key(a, b) not in ctx.chord_cache for a, b in zip(chain, chain[1:]))):
                return False
            try:
                item = _candidate(ctx, unit, face, t, tri, chain, stats)
            except Exception as exc:
                stats["skipped_" + type(exc).__name__] += 1
                return False
            if item is None:
                return False
            kind = "single" if len(chain) == 2 else "join" if item.arc is not None else "midpoint"
            batches[uid, kind].append(item)
            return True

        for t in ctx.single_tris:
            tri = ctx.ret_work_faces[t].tolist()
            for a, b in zip(tri, tri[1:] + tri[:1]):
                if propose(ctx.directed_edge_owner.get((b, a)), t, tri, list(_key(a, b))):
                    break
        for _, a, b, unit, t in ctx.ret_cands:
            chain = ctx.curved_subdiv_chains.get((a, b))
            if (not chain or t not in ctx.split_ret_tris or t in ctx.protected_parents
                    or len(ctx.split_ret_subtris.get(t, ())) != len(chain) - 1):
                continue
            tri = ctx.faces[t].tolist()
            if any(_key(x, y) in ctx.curved_subdiv_chains and _key(x, y) != (a, b)
                   for x, y in zip(tri, tri[1:] + tri[:1])):
                continue
            propose(unit.unit_id, t, tri, chain)

        def commit(index, kind, batch):
            unit, face = ctx.analytic_faces[index]
            try:
                result = _replace(ctx, unit, face, batch)
            except Exception as exc:
                stats["rejected_" + type(exc).__name__] += 1
                result = None
            if result is None:
                if len(batch) == 1:
                    stats["rollbacks"] += 1
                else:
                    stats["bisected"] += 1
                    half = len(batch) // 2
                    commit(index, kind, batch[:half])
                    commit(index, kind, batch[half:])
                return
            replacement, planar = result
            ctx.analytic_faces[index] = unit, replacement
            ctx.retained_faces.extend(planar)
            stats[kind] += len(batch)
            stats["support_" + unit.kind] += len(batch)
            if kind != "midpoint":
                ctx.exact_edge_count += len(batch)
            if kind == "single":
                done.update(item.parent for item in batch)
            else:
                for item in batch:
                    ctx.split_ret_tris.remove(item.parent)
                    pieces = ctx.split_ret_subtris.pop(item.parent)
                    stats["ears_removed"] += len(pieces)
                    stats["fans"] += int(len(pieces) == 2)
                    del ctx.curved_subdiv_chains[item.key]
                    for m in item.chain[1:-1]:
                        if kind == "join":
                            ctx.v_cache.pop(m, None)
                            ctx.vertex_xyz.pop(m, None)
                        else:
                            ctx.vertex_xyz[m] = item.midpoint

        for (uid, kind), batch in batches.items():
            commit(indices[uid], kind, batch)
        ctx.single_tris[:] = [t for t in ctx.single_tris if t not in done]
        ctx.compaction.update({"circle_plane_" + k: v for k, v in stats.items()})
        ctx.compaction["pass_merged_polys"] += stats["midpoint"]
        return {"applied": len(done) + stats["join"] + stats["midpoint"],
                "rolled_back": stats["rollbacks"],
                "notes": ", ".join(f"{k}={v}" for k, v in sorted(stats.items()))}
