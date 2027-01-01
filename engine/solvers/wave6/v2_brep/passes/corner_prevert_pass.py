"""Bounded polish of active analytic junctions before the vertex hitting set."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import build_occt_surface, ortho_basis, outward_normals, signed_distance, unit_vec
from ..regularizer import _fit_corner_planes
from .base import V2PassContext


def _ready(ctx: V2PassContext, name: str, feature: str) -> bool:
    # A successful change restarts the entire snap. Don't spend the builder's
    # limited peel rounds repeatedly fitting the same (possibly reverted) roots.
    return (
        ctx.phase == "pre_build_resolve" and feature in ctx.feature_tags
        and ctx.source is not None and bool(ctx.vert_conflicts) and bool(ctx.units)
        and not any(r["pass_name"] == name and r["guard_matched"] for r in ctx.pass_trace)
    )


def _limits(seg):
    return (min(0.008, 0.8 * seg.fit_budget_mm, 0.4 * seg.tolerance_mm),
            min(0.005, 0.5 * seg.fit_budget_mm, 0.25 * seg.tolerance_mm))


def _samples(ctx, rid, move):
    """Cover the full pre-carve patch, including collapsed source vertices.

    Cleanup can renumber regions and merge planes. Accept multiple contributing
    patches only if each maps back to the same footprint and their union covers it.
    """
    store = getattr(ctx, "_footprint_cache", None)
    if store is None:
        return _footprint(ctx, rid, move)
    # The source and the cleaned mesh are immutable over the retry loop.
    # Never key by unit ID, which changes whenever a neighbour is removed.
    key = rid, move
    if key not in store:
        store[key] = _footprint(ctx, rid, move)
    points = store[key]
    return None if points is None else points.copy()


def _footprint(ctx, rid, move):
    seg, src = ctx.seg, ctx.source
    reg = seg.regions[rid]
    pts = seg.vertices[np.unique(seg.faces[reg.face_indices])]
    if src is seg:
        return pts
    # Each source face belongs to one region. Find those wholly inside the
    # working footprint, without trusting region IDs across mesh cleanup.
    eps = move / 8
    tree = cKDTree(pts)
    low, high = pts.min(axis=0) - eps, pts.max(axis=0) + eps
    local = np.flatnonzero(((src.vertices >= low) & (src.vertices <= high)).all(axis=1))
    if not len(local):
        return None
    near = np.zeros(len(src.vertices), dtype=bool)
    near[local] = tree.query(src.vertices[local])[0] <= eps
    matches = []
    for old in src.regions:
        if old.kind != reg.kind or old.face_indices is None or old.face_count > 2 * reg.face_count + 4:
            continue
        if not near[src.faces[old.face_indices[0], 0]]:
            continue
        idx = np.unique(src.faces[old.face_indices])
        if near[idx].all():
            matches.append(src.vertices[idx])
    if not matches:
        return None
    original = np.vstack(matches)
    if not np.max(cKDTree(original).query(pts)[0]) <= eps:
        return None
    return np.vstack((pts, original))


def _safe_motion(ctx, xyz, move, fit):
    """Check local edge order and retained triangle orientation before commit."""
    verts = ctx.seg.vertices
    for v, q in xyz.items():
        limit = fit if v in ctx.retained_verts else move
        if not np.linalg.norm(q - verts[v]) <= limit:
            return False

    def ordered(v, w):
        edge = verts[w] - verts[v]
        new = xyz.get(w, verts[w]) - xyz.get(v, verts[v])
        return new @ edge >= 0.5 * (edge @ edge)

    for uid in {i for v in xyz for i in ctx.vert_units[v]}:
        u = ctx.units[uid]
        for loop in (u.outer_loop, *u.hole_loops):
            for v, w in zip(loop, loop[1:] + loop[:1]):
                if (v in xyz or w in xyz) and not ordered(v, w):
                    return False
    if not ctx.retained_verts.isdisjoint(xyz):
        tris = ctx.seg.faces[ctx.retained_tris]
        for a, b, c in tris[np.isin(tris, list(xyz)).any(axis=1)]:
            if not (ordered(a, b) and ordered(b, c) and ordered(c, a)):
                return False
            p, q, r = (xyz.get(v, verts[v]) for v in (a, b, c))
            n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
            if not np.cross(q - p, r - p) @ n >= 0.5 * (n @ n):
                return False
    return True


def _commit(ctx, patches, trial, samples, xyz, *, slide_limit=None):
    """Stage fresh params and bundles. The registry snapshots both by reference."""
    move, fit = _limits(ctx.seg)
    if slide_limit is not None:
        # Only a fully analytic junction can slide along a shallow seam.
        # Bound displacement normal to every incident support independently.
        for v, q in xyz.items():
            p = ctx.seg.vertices[v]
            if np.linalg.norm(q - p) <= move:
                continue
            if v in ctx.retained_verts or len(ctx.v_rids_map[v]) < 3:
                return False
            for i in ctx.v_rids_map[v]:
                u = patches[i]
                if u.kind not in ("plane", "cylinder") or abs(outward_normals(u.kind, u.params, p) @ (q - p)) > fit:
                    return False
        move = slide_limit
    if not _safe_motion(ctx, xyz, move, fit):
        return False
    for v, q in xyz.items():
        for i in ctx.v_rids_map[v]:
            u = patches[i]
            if not abs(signed_distance(u.kind, trial.get(i, u.params), q)) < 1.e-10:
                return False
    bundles = {}
    for r, params in trial.items():
        u = patches[r]
        ds = signed_distance(u.kind, params, samples[r])
        change = ds - signed_distance(u.kind, u.params, samples[r])
        if not (np.max(abs(ds)) <= fit and np.max(abs(change)) <= fit):
            return False
        bundle = build_occt_surface(u.kind, params, samples[r])
        if bundle.is_full_periodic_u or bundle.is_full_periodic_v:
            return False
        bundles[r] = bundle
    for r, params in trial.items():
        patches[r].params, patches[r].bundle = params, bundles[r]
    for v, q in xyz.items():
        ids = ctx.v_rids_map[v]
        if len(ids) == 2:
            ctx.cap_roots.setdefault(ids, {})[v] = q.copy()
        elif len(ids) >= 3:
            ctx.rim_seeds[v] = q.copy()
    ctx.changed = True
    return True


def _fit_planes(ctx, patches, *, toroidal):
    seg, inc, boundary = ctx.seg, ctx.v_rids_map, ctx.region_bverts
    move, fit = _limits(seg)
    counts = Counter(u.orig_region_id for u in ctx.units)
    pinned = set(ctx.rim_seeds)
    for roots in ctx.cap_roots.values():
        pinned.update(roots)
    candidates = {r for v in ctx.vert_conflicts if len(inc[v]) >= 3 for r in inc[v]
                  if patches[r].kind == "plane" and counts[r] == 1}
    supports = {r: (u.kind, u.params) for r, u in patches.items()}
    samples = {}
    for r in sorted(candidates):
        if len(boundary[r]) > 96 or not boundary[r].isdisjoint(pinned):
            continue
        kinds = {patches[i].kind for v in boundary[r] for i in inc[v]}
        if ("torus" in kinds) != toroidal or not kinds <= {"plane", "cylinder", "cone", "sphere", "torus"}:
            continue
        pts = _samples(ctx, r, move)
        if pts is not None:
            samples[r] = pts

    applied = 0
    remaining = set(samples)
    while remaining:
        group = {min(remaining)}
        stack = list(group)
        while stack:
            for v in boundary[stack.pop()]:
                for i in inc[v]:
                    if i in remaining and i not in group:
                        group.add(i)
                        stack.append(i)
        remaining -= group
        corners = sorted(set().union(*(boundary[r] for r in group)))
        if len(corners) > 160 or len(group) > 96:
            continue
        edges = set()
        for r in group:
            u = patches[r]
            for loop in (u.outer_loop, *u.hole_loops):
                for v, w in zip(loop, loop[1:] + loop[:1]):
                    if np.linalg.norm(seg.vertices[v] - seg.vertices[w]) < 4 * move:
                        edges.add((min(v, w), max(v, w)))
        local = {r: samples[r] for r in sorted(group)}
        result = _fit_corner_planes(seg.vertices, inc, supports, local, corners, move, fit, sorted(edges))
        if result is None:
            continue
        trial, xyz = result
        if _commit(ctx, patches, trial, samples, xyz):
            applied += len(group)
    return applied


def _fit_barrel(ctx, supports, r, tilt):
    """Jointly solve one cylinder and all of its trim points.

    Each row is a signed distance. The transverse origin and radius are
    shared by the two ends. Scale tilt by axial extent so the least-norm
    solve trades displacements in mm against each other.
    """
    corners = sorted(ctx.region_bverts[r])
    cyl = supports[r][1]
    axis = np.asarray(cyl["axis"])
    axes = np.array(ortho_basis(axis))
    origin = np.asarray(cyl["origin"])
    initial = ctx.seg.vertices[corners]
    xyz = initial.copy()
    move, fit = _limits(ctx.seg)
    scale = max(move, np.max(abs((initial - origin) @ axis)))
    nvars = 5 if tilt else 3
    x = np.zeros(nvars)
    entries = [(j, i) for j, v in enumerate(corners) for i in ctx.v_rids_map[v]]
    sign = 1 if cyl["outward"] else -1
    for _ in range(12):
        raw = axis + x[3:] @ axes / scale if tilt else axis
        a = unit_vec(raw)
        o = origin + x[:2] @ axes
        p = dict(cyl, origin=o.tolist(), axis=a.tolist(), radius=float(cyl["radius"] + x[2]))
        if p["radius"] <= 0 or a @ axis < np.cos(np.deg2rad(0.25)):
            return None
        jac = np.zeros((len(entries), nvars + xyz.size))
        res = np.empty(len(entries))
        for row, (j, i) in enumerate(entries):
            surface = ("cylinder", p) if r == i else supports[i]
            q = xyz[j]
            res[row] = signed_distance(*surface, q)
            n = outward_normals(*surface, q)
            if r == i:
                jac[row, :2] = -axes @ n
                jac[row, 2] = -sign
                if tilt:
                    jac[row, 3:nvars] = jac[row, :2] * ((q - o) @ a) / (scale * np.linalg.norm(raw))
            jac[row, nvars + 3*j:nvars + 3*j + 3] = n
        if np.max(abs(res)) < 2.e-11:
            return p, dict(zip(corners, xyz))
        try:
            step = np.linalg.lstsq(jac, -res, rcond=1.e-7)[0]
        except np.linalg.LinAlgError:
            return None
        x += step[:nvars]
        xyz += step[nvars:].reshape(-1, 3)
        if not (np.linalg.norm(x[:2]) <= move and abs(x[2]) <= fit
                and np.max(np.linalg.norm(xyz - initial, axis=1)) <= move):
            return None
    return None


def _fit_barrels(ctx, patches):
    inc, bv = ctx.v_rids_map, ctx.region_bverts
    counts = Counter(u.orig_region_id for u in ctx.units)
    move, _ = _limits(ctx.seg)
    candidates = {i for v in ctx.vert_conflicts if len(inc[v]) >= 3
                  and any(patches[j].kind == "plane" for j in inc[v])
                  for i in inc[v] if patches[i].kind == "cylinder"}
    supports = {r: (u.kind, u.params) for r, u in patches.items()}
    applied = 0
    for r in sorted(candidates, key=lambda i: (len(bv[i]), i)):
        if (counts[r] != 1 or len(bv[r]) > 96 or patches[r].hole_loops
                or not bv[r].isdisjoint(ctx.rim_seeds) or any(r in k for k in ctx.cap_roots)):
            continue
        if any(patches[i].kind not in ("plane", "cylinder", "cone") for v in bv[r] for i in inc[v]):
            continue
        pts = _samples(ctx, r, move)
        if pts is None:
            continue
        for tilt in (False, True):
            result = _fit_barrel(ctx, supports, r, tilt)
            if result is None:
                continue
            params, xyz = result
            if _commit(ctx, patches, {r: params}, {r: pts}, xyz):
                supports[r] = ("cylinder", params)
                applied += 1
                break
    return applied


class CornerPrevertPass:
    name = "CornerPrevertPass"
    category = "surface_fit"
    version = "1.0.0"
    phase = "pre_build_resolve"
    priority = 20
    target_features = ("has_plane", "has_plane_plane_edge", "has_cyl_plane_edge", "has_cone_plane_edge")

    def guard(self, ctx: V2PassContext) -> bool:
        return _ready(ctx, self.name, "has_plane") and any(
            len(ctx.v_rids_map[v]) >= 3 and any(ctx.units[i].kind == "plane" for i in ctx.vert_units[v])
            for v in ctx.vert_conflicts
        )

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        patches = {u.orig_region_id: u for u in ctx.units}
        planes = _fit_planes(ctx, patches, toroidal=False)
        barrels = _fit_barrels(ctx, patches)
        return {"applied": planes + barrels, "notes": f"planes={planes}, cylinders={barrels}"}
