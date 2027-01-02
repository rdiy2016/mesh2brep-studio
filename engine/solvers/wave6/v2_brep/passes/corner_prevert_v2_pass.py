"""Local support fits on residual and newly exposed analytic boundaries."""

from __future__ import annotations

from collections import Counter, defaultdict
import os
from typing import Any

import numpy as np
from scipy.linalg import null_space
from scipy.spatial.transform import Rotation

from ..geometry import evaluate_region_errors, ortho_basis, outward_normals, project_points, signed_distance, unit_vec
from .base import V2PassContext
from .corner_prevert_pass import _commit, _limits, _safe_motion, _samples


def _solve(ctx, patches, samples, group, corners, fixed=None, slide_limit=None):
    """Fit offsets and slopes in a local frame, sharing each trim point.

    Weight retained points more heavily. The linear solve proposes roots only.
    Check the actual surfaces, full source footprint and edge order separately.
    """
    move, fit = _limits(ctx.seg)
    vertices = ctx.seg.vertices
    initial = vertices[corners]
    weights = np.array([fit / move if v in ctx.retained_verts else 1. for v in corners])
    frames = {}
    for j, r in enumerate(group):
        p = patches[r].params
        n = unit_vec(p["normal"])
        pts = samples[r]
        center = project_points("plane", p, pts.mean(axis=0))
        span = max(move, float(np.max(np.linalg.norm(pts - center, axis=1))))
        frames[r] = 3*j, n, center, np.array(ortho_basis(n)) / span

    rows = [(j, r) for j, v in enumerate(corners) for r in ctx.v_rids_map[v]]
    start = 3 * len(group)
    jac = np.zeros((len(rows), start + initial.size))
    residual = np.empty(len(rows))
    x = np.zeros(start)
    xyz = initial.copy()
    if fixed:
        # Already certified roots are constraints on the moving planes.
        # Keep their equations, but remove their position degrees of freedom.
        for j, v in enumerate(corners):
            if v in fixed:
                xyz[j] = fixed[v]
                weights[j] = 0.
    for _ in range(12):
        for k, (j, r) in enumerate(rows):
            q = xyz[j]
            if r in frames:
                col, base, center, axes = frames[r]
                n = base + x[col:col+2] @ axes
                residual[k] = n @ (q - center) - x[col+2]
                jac[k, col:col+2] = axes @ (q - center)
                jac[k, col+2] = -1.
            else:
                u = patches[r]
                n = outward_normals(u.kind, u.params, q)
                residual[k] = signed_distance(u.kind, u.params, q)
            offset = start + 3*j
            jac[k, offset:offset+3] = weights[j] * n
        if np.max(np.abs(residual)) <= 2.e-11:
            break
        try:
            step = np.linalg.lstsq(jac, -residual, rcond=1.e-7)[0]
        except np.linalg.LinAlgError:
            return None
        x += step[:start]
        xyz += weights[:, None] * step[start:].reshape(-1, 3)
        # Bound each slope vector in its tangent plane independently of
        # the choice of orthonormal frame. The final fit uses actual distances.
        limit = slide_limit or move
        bound = np.max(np.linalg.norm(x.reshape(-1, 3), axis=1)) if fixed is not None else np.max(abs(x))
        if not (bound <= 2 * limit and np.max(np.linalg.norm(xyz - initial, axis=1)) <= 2 * limit):
            return None
    else:
        return None

    trial = {}
    for r, (col, base, center, axes) in frames.items():
        normal = unit_vec(base + x[col:col+2] @ axes)
        # Tiny bevels can rotate more than a broad datum for the same
        # displacement. Still cap rotation independently of the fit test.
        if normal @ base < np.cos(np.deg2rad(6.)):
            return None
        origin = center + x[col+2] * base
        trial[r] = dict(patches[r].params, normal=normal.tolist(), origin=origin.tolist())

    roots = dict(zip(corners, xyz))
    for v in corners:
        ids = ctx.v_rids_map[v]
        if len(ids) == 1:
            # The builder uses nearest projection for one-sided trims.
            roots[v] = project_points("plane", trial[ids[0]], vertices[v])
    return trial, roots


def _area_risks(ctx, patches, pinned):
    """Predict large planar trim shifts even when the junction gap is zero.

    On shallow seams a small normal residual can imply a very long slide.
    Estimate the snapped polygon by one tangent-plane solve per vertex.
    This only nominates candidates. Never change the builder's area target.
    """
    if ctx.carved_counts:
        return set()
    risks = set()
    vertices = ctx.seg.vertices
    for r, u in patches.items():
        if (u.kind != "plane" or u.hole_loops or len(u.outer_loop) > 20
                or getattr(u, "area_mm2", 0.) < 0.08):
            continue
        boundary = ctx.region_bverts[r]
        if not pinned.isdisjoint(boundary) or not ctx.vert_conflicts.keys().isdisjoint(boundary):
            continue
        predicted = []
        for v in u.outer_loop:
            p = vertices[v]
            surfaces = [(patches[i].kind, patches[i].params) for i in ctx.v_rids_map[v]]
            jac = [outward_normals(*s, p) for s in surfaces]
            rhs = [-signed_distance(*s, p) for s in surfaces]
            step = np.linalg.lstsq(jac, rhs, rcond=1.e-7)[0]
            predicted.append(p + step)
        loop = np.asarray(predicted) - vertices[u.outer_loop[0]]
        area = _area(loop, u.params)
        if abs(area - u.area_mm2) > max(0.08, 0.08 * u.area_mm2):
            risks.add(r)
    return risks


def _area(loop, params):
    cross = np.cross(loop, np.roll(loop, -1, axis=0))
    return 0.5 * abs(cross.sum(axis=0) @ params["normal"])


def _groups(ctx, samples):
    """Try the local star, then a single junction or one plane.

    A single infeasible tangent seam can block a whole connected component.
    Only planes in the proposal move. Every incident support remains an
    equation, including neighbours outside this star.
    """
    bv, inc = ctx.region_bverts, ctx.v_rids_map
    groups = {(r,) for r in samples}
    for v in ctx.vert_conflicts:
        group = tuple(r for r in inc[v] if r in samples)
        if group:
            groups.add(group)
    for r in samples:
        adjacent = {i for v in bv[r] for i in inc[v] if i in samples}
        if 1 < len(adjacent) <= 10:
            groups.add(tuple(sorted(adjacent)))
    proposals = []
    for group in groups:
        corners = set().union(*(bv[r] for r in group))
        if len(corners) <= 64:
            hits = len(corners & ctx.vert_conflicts.keys())
            proposals.append((-hits, len(group), group, sorted(corners)))
    return sorted(proposals)


def _balance_seam_step(ctx, trial, frames, corners_jac, step, weight):
    """Improve the linearized patch fit without changing junction equations.

    On a grazing seam even a small normal mismatch can move an intersection
    far along a thread. Penalize the difference of signed distances at the
    interior samples more heavily than the mean error on each flank.
    """
    rows, rhs = [], []
    for col, _, _, basis, jac, errors in frames.values():
        block = np.zeros((len(jac), len(step)))
        block[:, col:col+6] = jac @ basis
        rows.append(block / np.sqrt(len(jac)))
        rhs.append(-errors / np.sqrt(len(jac)))
    for (a, b), interior in ctx.pair_groups.items():
        if a not in trial or b not in trial or not interior:
            continue
        pts = ctx.seg.vertices[interior]
        block = np.zeros((len(pts), len(step)))
        for r, sign in ((a, 1.), (b, -1.)):
            col, center, span, basis, _, _ = frames[r]
            n = outward_normals("cone", trial[r], pts)
            jac = np.column_stack((-n, np.cross(n, (pts - center) / span)))
            block[:, col:col+6] = sign * jac @ basis
        rows.append(weight * block)
        rhs.append(weight * (signed_distance("cone", trial[b], pts) - signed_distance("cone", trial[a], pts)))

    # The least-norm particular solution is orthogonal to this null space.
    null = null_space(corners_jac)
    jac = np.vstack(rows)
    free = jac @ null
    lhs = free.T @ free + .1**2 * np.eye(free.shape[1])
    return step + null @ np.linalg.solve(lhs, free.T @ (np.concatenate(rhs) - jac @ step))


def _seam_error(seg, params):
    """Include chord midpoints and centroids on the original, uncarved footprint."""
    return max(evaluate_region_errors("cone", p, seg.vertices, seg.faces, seg.regions[r].face_indices)[1]
               for r, p in params.items())


def _fit_seams(ctx, patches, samples, corners, weight, limit):
    """Solve shared trim points and rigid support corrections together.

    Nearly tangent flanks can have no common root near a crest even when
    each fits the mesh well. Use a translation and rotation about each
    footprint centroid, keeping cone angles and cylinder radii fixed.
    All incident surfaces, including fixed planes, constrain each point.
    """
    move, _ = _limits(ctx.seg)
    initial = ctx.seg.vertices[corners]
    xyz = initial.copy()
    entries = [(j, r) for j, v in enumerate(corners) for r in ctx.v_rids_map[v]]
    start = 6 * len(samples)
    mat = np.zeros((len(entries), start + xyz.size))
    residual = np.empty(len(entries))
    trial = {r: patches[r].params for r in samples}
    frames = {}
    for j, (r, pts) in enumerate(samples.items()):
        center = pts.mean(axis=0)
        span = max(move, np.max(np.linalg.norm(pts - center, axis=1)))
        normals = outward_normals(patches[r].kind, trial[r], pts)
        jac = np.column_stack((-normals, np.cross(normals, (pts - center) / span)))
        # Penalize RMS normal displacement over the full patch. A small
        # isotropic ridge bounds weak modes such as rotation about the axis.
        metric = jac.T @ jac / len(pts) + .05**2 * np.eye(6)
        basis = np.linalg.inv(np.linalg.cholesky(metric).T)
        frames[r] = 6*j, center, span, basis, jac, signed_distance("cone", trial[r], pts)

    for iteration in range(12):
        for k, (j, r) in enumerate(entries):
            u = patches[r]
            p = trial.get(r, u.params)
            q = xyz[j]
            n = outward_normals(u.kind, p, q)
            residual[k] = signed_distance(u.kind, p, q)
            mat[k, start+3*j:start+3*j+3] = n
            if r in frames:
                col, center, span, basis, _, _ = frames[r]
                mat[k, col:col+6] = np.r_[-n, np.cross(n, (q - center) / span)] @ basis
        if np.max(abs(residual)) < 1.e-11:
            if _seam_error(ctx.seg, trial) > limit:
                return False
            return _commit(ctx, patches, trial, samples, dict(zip(corners, xyz)))
        step = np.linalg.lstsq(mat, -residual, rcond=1.e-8)[0]
        if iteration == 0:
            step = _balance_seam_step(ctx, trial, frames, mat, step, weight)
        xyz += step[start:].reshape(-1, 3)
        if np.max(np.linalg.norm(xyz - initial, axis=1)) > 2*move:
            return False
        for r, p in trial.items():
            col, center, span, basis, _, _ = frames[r]
            delta = basis @ step[col:col+6]
            rot = Rotation.from_rotvec(delta[3:] / span)
            axis = rot.apply(p["axis"])
            if axis @ patches[r].params["axis"] < np.cos(np.deg2rad(1.)):
                return False
            apex = rot.apply(p["apex"] - center) + center + delta[:3]
            trial[r] = dict(p, axis=axis.tolist(), apex=apex.tolist())
    return False


def _rescue_seams(ctx, patches, counts, pinned):
    """Fit short smooth seams before the hitting set exposes long chords."""
    move, fit = _limits(ctx.seg)
    links = defaultdict(set)
    seams = {}
    for a, b in ctx.pair_groups:
        if (patches[a].kind != "cone" or patches[b].kind != patches[a].kind
                or counts[a] != 1 or counts[b] != 1 or ctx.adj_dihedral.get((a, b), 90.) > 8.):
            continue
        rim = ctx.region_bverts[a] & ctx.region_bverts[b]
        if 3 <= len(rim) <= 10:
            links[a].add(b)
            links[b].add(a)
            seams[a, b] = rim
    todo = set(links)
    applied = 0
    proposals = []
    while todo:
        group = set()
        stack = [todo.pop()]
        while stack:
            r = stack.pop()
            group.add(r)
            adjacent = links[r] & todo
            stack.extend(adjacent)
            todo -= adjacent
        if len(group) > 8:
            continue
        # Solve the junctions only. Two-support samples can slide on
        # the intersection and are reprojected on the next snap.
        pairs = [(a, b) for a in group for b in links[a] if a < b]
        corners = {v for pair in pairs for v in seams[pair] if len(ctx.v_rids_map[v]) >= 3}
        if len(corners) > 48 or corners.isdisjoint(ctx.vert_conflicts):
            continue
        if any(patches[r].kind not in ("cone", "cylinder") for v in corners for r in ctx.v_rids_map[v]):
            continue
        # Require two cylindrical anchors. Leave overconstrained curved
        # stars and plane terminations to the existing corner solvers.
        crests = sum(any(patches[r].kind == "cylinder" for r in ctx.v_rids_map[v]) for v in corners)
        if crests < 2 or any(
            sum(patches[i].kind != "plane" for i in ctx.v_rids_map[v]) > 3
            for r in group for v in ctx.region_bverts[r]
        ):
            continue
        # Prefer better-conditioned crossings with more supported ends.
        angle = max(ctx.adj_dihedral[pair] for pair in pairs)
        proposals.append((-angle * crests, sorted(group), corners))
    for _, group, corners in sorted(proposals):
        if any(not ctx.region_bverts[r].isdisjoint(pinned) for r in group):
            continue
        samples = {r: _samples(ctx, r, move) for r in group}
        if any(pts is None for pts in samples.values()):
            continue
        # Back off the seam weight if the resulting fit loses too much
        # accuracy on the flanks. Keep headroom for the subsequent snap.
        before = _seam_error(ctx.seg, {r: patches[r].params for r in group})
        limit = min(fit, max(.6 * fit, before))
        if any(_fit_seams(ctx, patches, samples, sorted(corners), w, limit) for w in (10., 2., 1., .25)):
            applied += len(group)
            pinned.update(corners)
    return applied


def _rescue_anchored(ctx, patches, counts, accepted):
    """Retry small planar trims against fixed cylindrical supports.

    Prioritize shared planes with multiple bad junctions. For an isolated
    four-way conflict, require anchors and keep the ordinary movement cap.
    A free tilt here can move the far end of a bevel along a grazing seam.
    """
    fixed = dict(ctx.rim_seeds)
    for roots in ctx.cap_roots.values():
        fixed.update(roots)
    inc, bv = ctx.v_rids_map, ctx.region_bverts
    targets = set()
    cone_trims = set()
    deck = os.getenv("WAVE6_DECK_PREVERT_RESCUE", "1") != "0"
    for v in ctx.vert_conflicts.keys() - fixed.keys():
        ids = inc[v]
        cylinders = sum(patches[r].kind == "cylinder" for r in ids)
        if deck and any(patches[i].kind == "cone" for i in ids):
            cone_trims.update(r for r in ids if patches[r].kind == "plane" and counts[r] == 1
                              and len(bv[r]) <= 8 and not patches[r].hole_loops
                              and not bv[r].isdisjoint(fixed))
        if (len(ids) == 4 and cylinders) or (len(ids) == 3 and cylinders == 2):
            targets.update(r for r in ids if patches[r].kind == "plane"
                           and counts[r] == 1 and len(bv[r]) <= 32 and not patches[r].hole_loops)

    move, fit = _limits(ctx.seg)
    max_slide = 8 * move
    coupled_w22 = os.getenv("WAVE6_COUPLED_PAIR_W22", "1") != "0"
    cap_root_verts = {v for roots in ctx.cap_roots.values() for v in roots}
    fitted = 0
    for r in sorted(targets | cone_trims, key=lambda i: (-len(bv[i] & ctx.vert_conflicts.keys()), i)):
        hits = (bv[r] & ctx.vert_conflicts.keys()) - fixed.keys()
        if not hits:
            continue
        # A previous demotion may expose the same junction as a
        # three-support retained border. Keep that border anchored too.
        anchored = not hits.isdisjoint(ctx.retained_verts) or (
            len(hits) == 1 and len(inc[next(iter(hits))]) == 4)
        if anchored and bv[r].isdisjoint(fixed):
            continue
        points = _samples(ctx, r, move)
        if points is None:
            continue
        slide = move if anchored else max_slide
        anchors = fixed
        if r in cone_trims:
            # A transverse three-plane root may be recomputed exactly.
            # Keep cap roots and overdetermined junctions pinned, and
            # never use an extended slide on a cone termination.
            slide = move
            anchors = {v: fixed[v] for v in bv[r] & fixed.keys()
                       if len(inc[v]) != 3 or any(patches[i].kind != "plane" for i in inc[v])}
        unit = patches[r]

        def _try_commit(group_r, samp_r, corners_r, anc_r, sl_r):
            res_r = _solve(ctx, patches, samp_r, group_r, corners_r, anc_r, sl_r)
            if res_r is None:
                return None
            trial_r, xyz_r = res_r
            for rg in group_r:
                ug = patches[rg]
                lp = np.array([xyz_r[v] for v in ug.outer_loop])
                if abs(_area(lp - lp[0], trial_r[rg]) - ug.area_mm2) > .04 * ug.area_mm2:
                    return None
            if accepted and not _safe_motion(ctx, {**accepted, **xyz_r}, max_slide, fit):
                return None
            if _commit(ctx, patches, trial_r, samp_r, xyz_r, slide_limit=sl_r):
                return xyz_r
            return None

        committed_xyz = _try_commit([r], {r: points}, sorted(bv[r]), anchors, slide)
        if committed_xyz is not None:
            fixed.update(committed_xyz)
            accepted.update(committed_xyz)
            fitted += 1
            continue

        # Wave 22 coupled/unpinned 4-surface far-corner rescue:
        # When an ordinary 4-surface rim_seed far corner (not in cap_roots, accepted, or
        # retained_verts) forces a small plane to hinge past `fit`, retry releasing ONLY
        # that corner (first keeping the partner plane fixed; if needed, solving the
        # small 2-plane pair jointly). Strictly obeys move, fit, area<=4%, _safe_motion, _commit.
        if coupled_w22 and not unit.hole_loops and len(bv[r]) <= 16:
            free_far = {
                v for v in (bv[r] & fixed.keys())
                if v in ctx.rim_seeds
                and v not in cap_root_verts
                and v not in accepted
                and v not in ctx.retained_verts
                and len(inc[v]) == 4
                and any(patches[i].kind != "plane" for i in inc[v])
            }
            if free_far:
                relaxed_anchors = {v: fixed[v] for v in bv[r] & fixed.keys() if v not in free_far}
                committed_xyz = _try_commit([r], {r: points}, sorted(bv[r]), relaxed_anchors, move)
                if committed_xyz is not None:
                    fixed.update(committed_xyz)
                    accepted.update(committed_xyz)
                    fitted += 1
                    continue
                # Fallback: jointly adjust an adjacent small partner plane sharing a released corner
                partner_rids = sorted({
                    i for v in free_far for i in inc[v]
                    if i != r
                    and patches[i].kind == "plane"
                    and counts[i] == 1
                    and len(bv[i]) <= 16
                    and not patches[i].hole_loops
                    and bv[i].isdisjoint(accepted)
                })
                for r2 in partner_rids:
                    pts2 = _samples(ctx, r2, move)
                    if pts2 is None:
                        continue
                    pair_corners = sorted(bv[r] | bv[r2])
                    pair_free = free_far & bv[r2]
                    if not pair_free:
                        continue
                    pair_anchors = {
                        v: fixed[v] for v in set(pair_corners) & fixed.keys()
                        if v not in pair_free
                    }
                    committed_xyz = _try_commit(
                        [r, r2], {r: points, r2: pts2}, pair_corners, pair_anchors, move
                    )
                    if committed_xyz is None:
                        # If a non-cap_root, non-accepted, non-retained rim_seed on the pair
                        # (e.g. a 3-surface far corner from initial rim seeding) still over-pins
                        # the hinge past `fit`, release only those uncertified pair rim_seeds
                        # while keeping ALL cap_roots, accepted, and retained vertices pinned.
                        pair_rim_free = {
                            v for v in (set(pair_corners) & fixed.keys())
                            if v in ctx.rim_seeds
                            and v not in cap_root_verts
                            and v not in accepted
                            and v not in ctx.retained_verts
                            and len(inc[v]) in (3, 4)
                            and all(i in (r, r2) or patches[i].kind != "plane" or len(inc[v]) == 3 for i in inc[v])
                        }
                        if pair_rim_free > pair_free:
                            all_rim_anchors = {
                                v: fixed[v] for v in set(pair_corners) & fixed.keys()
                                if v not in pair_rim_free
                            }
                            committed_xyz = _try_commit(
                                [r, r2], {r: points, r2: pts2}, pair_corners, all_rim_anchors, move
                            )
                    if committed_xyz is not None:
                        fixed.update(committed_xyz)
                        accepted.update(committed_xyz)
                        fitted += 2
                        break
    return fitted


def _deck_proposal(ctx, patches, counts):
    """Join split, nearly coincident planes only through a manifold footprint.

    A row of needle triangles can separate two pieces of one support. Its
    noisy normals are unreliable. Require a sub-budget slab, positive
    projected area and the original directed boundary of every cutout.
    """
    from dataclasses import replace
    from ..builder import _extract_directed_boundary_loops
    from ..geometry import build_occt_surface

    seg = ctx.seg
    fit = min(.1 * seg.tolerance_mm, .2 * seg.fit_budget_mm)
    plane = {r for r, u in patches.items() if u.kind == "plane" and counts[r] == 1}
    large = {r for r in plane if len(ctx.region_bverts.get(r, ())) >= 32}
    pairs = Counter()
    for v in ctx.vert_conflicts:
        ids = large.intersection(ctx.v_rids_map[v])
        for a in ids:
            for b in ids:
                if a < b:
                    pairs[a, b] += 1
    for (a, b), hits in pairs.most_common():
        if hits < 3:
            break
        a, b = sorted((a, b), key=lambda r: -len(patches[r].face_indices))
        base = patches[a]
        normal = np.asarray(base.params["normal"])
        if normal @ patches[b].params["normal"] < 1 - 1.e-8:
            continue
        # Grow across shared edges only. A chamfer or a step must never
        # enter the patch solely because it meets a coplanar corner.
        members = {a}
        todo = [a]
        seen = {a}
        neighbors = defaultdict(set)
        owners = {}
        for r in sorted(plane):
            for loop in (patches[r].outer_loop, *patches[r].hole_loops):
                for v, w in zip(loop, loop[1:] + loop[:1]):
                    if (w, v) in owners:
                        other = owners[w, v]
                        neighbors[r].add(other)
                        neighbors[other].add(r)
                    owners[v, w] = r
        while todo:
            for r in sorted(neighbors[todo.pop()] - seen):
                seen.add(r)
                u = patches[r]
                if r != b and len(u.face_indices) > 8:
                    continue
                pts = seg.vertices[np.unique(seg.faces[u.face_indices])]
                if np.max(abs(signed_distance("plane", base.params, pts))) > fit:
                    continue
                if normal @ u.params["normal"] < 1 - 1.e-7:
                    # Only numerical slivers, never a resolved bevel.
                    span = np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1))
                    if u.area_mm2 > .3 * fit * span or normal @ u.params["normal"] < .15:
                        continue
                members.add(r)
                todo.append(r)
        if b not in members:
            continue
        indices = np.sort(np.concatenate([patches[r].face_indices for r in members]))
        tris = seg.vertices[seg.faces[indices]]
        if np.max(abs(signed_distance("plane", base.params, tris.reshape(-1, 3)))) > fit:
            continue
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        if np.any(cross @ normal <= 0):
            continue
        loops = _extract_directed_boundary_loops(seg.faces, indices)
        # Fan traversal can split a pinched wire into two simple loops.
        # Reject shared vertices between loops as well as within one loop.
        if not loops or len(loops) < 2 or len(set().union(*loops)) != sum(map(len, loops)):
            continue
        areas = []
        for loop in loops:
            pts = seg.vertices[loop] - seg.vertices[loop[0]]
            areas.append(.5 * np.cross(pts, np.roll(pts, -1, axis=0)).sum(axis=0) @ normal)
        if sum(x > 0 for x in areas) != 1 or min(abs(x) for x in areas) < fit**2:
            continue
        ids = sorted(set().union(*(ctx.region_bverts[r] for r in members)))
        projected = project_points("plane", base.params, seg.vertices[ids])
        if not _safe_motion(ctx, dict(zip(ids, projected)), fit, fit):
            continue
        outer = loops.pop(int(np.argmax(areas)))
        bundle = build_occt_surface("plane", base.params, tris.reshape(-1, 3))
        joined = replace(base, face_indices=indices, outer_loop=outer, hole_loops=loops,
                         area_mm2=sum(areas), bundle=bundle)
        return [joined if u is base else u for u in ctx.units
                if u is base or u.orig_region_id not in members]
    return None


def _seams_enabled(ctx):
    return (os.getenv("WAVE6_PEEL_RESCUE_V2", "1") != "0"
            and "has_cyl_cone_edge" in ctx.feature_tags and not ctx.carved_counts)


class CornerPrevertV2Pass:
    name = "CornerPrevertV2Pass"
    category = "surface_fit"
    version = "2.2.0"
    phase = "pre_build_resolve"
    priority = 25
    target_features = ("has_cyl_cone_edge", "has_plane", "has_cyl_plane_edge",
                       "has_cone_plane_edge", "has_plane_plane_edge")

    def guard(self, ctx: V2PassContext) -> bool:
        if (ctx.phase != self.phase or ctx.source is None
                or ctx.changed or not ctx.vert_conflicts or not ctx.units or ctx.pre_round >= 15):
            return False
        # Wait for a fresh snap after the first pass. Retry after a peel,
        # but never spend another snap on the same set of active trims.
        previous = [r for r in ctx.pass_trace if r["pass_name"] == self.name and r["guard_matched"]]
        if len(previous) >= 3 or any(r["notes"].startswith(_state(ctx)) for r in previous):
            return False
        return _seams_enabled(ctx) or any(
            ctx.units[i].kind == "plane" for v in ctx.vert_conflicts for i in ctx.vert_units[v])

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        patches = {u.orig_region_id: u for u in ctx.units}
        counts = Counter(u.orig_region_id for u in ctx.units)
        if (os.getenv("WAVE6_DECK_PREVERT_RESCUE", "1") != "0"
                and not ctx.carved_counts and "has_torus" not in ctx.feature_tags):
            proposal = _deck_proposal(ctx, patches, counts)
            if proposal is not None:
                # Publish only after checking the entire union. A fresh snap
                # rebuilds all incidence maps before solving the junctions.
                record = {"applied": 1, "notes": f"deck join, removed={len(ctx.units)-len(proposal)}"}
                ctx.units[:] = proposal
                ctx.changed = True
                return record
        move, fit = _limits(ctx.seg)
        pinned = set(ctx.rim_seeds)
        for roots in ctx.cap_roots.values():
            pinned.update(roots)
        # A successful fit restarts snapping. Still allow the plane pass
        # its own attempt on that next round before any local carve.
        if _seams_enabled(ctx) and not any(
                r["pass_name"] == self.name and "curved=" in r["notes"] for r in ctx.pass_trace):
            fitted = _rescue_seams(ctx, patches, counts, pinned)
            if fitted:
                return {"applied": fitted, "notes": f"curved={fitted}"}
        targets = {r for v in ctx.vert_conflicts for r in ctx.v_rids_map[v] if patches[r].kind == "plane"}
        risks = _area_risks(ctx, patches, pinned)
        samples = {}
        for r in sorted(targets | risks):
            bv = ctx.region_bverts[r]
            if counts[r] != 1 or len(bv) > 64 or not pinned.isdisjoint(bv):
                continue
            pts = _samples(ctx, r, move)
            if pts is not None:
                samples[r] = pts

        applied = 0
        areas = 0
        accepted = {}
        for _, _, group, corners in _groups(ctx, samples):
            if not accepted.keys().isdisjoint(corners):
                continue
            result = _solve(ctx, patches, samples, group, corners)
            if result is None:
                continue
            trial, xyz = result
            risky = risks.intersection(group)
            if any(abs(_area(np.array([xyz[v] for v in patches[r].outer_loop]) - xyz[patches[r].outer_loop[0]],
                             trial[r]) - patches[r].area_mm2) > 0.04 * patches[r].area_mm2 for r in risky):
                continue
            if accepted and not _safe_motion(ctx, {**accepted, **xyz}, move, fit):
                continue
            if _commit(ctx, patches, trial, samples, xyz):
                accepted.update(xyz)
                applied += len(group)
                areas += len(risky)
        rescued = 0
        if os.getenv("WAVE6_DEMOTION_RESCUE_V3", "1") != "0":
            rescued = _rescue_anchored(ctx, patches, counts, accepted)
            applied += rescued
        hits = len(accepted.keys() & ctx.vert_conflicts.keys())
        notes = f"{_state(ctx)} round={ctx.pre_round}, planes={applied}, hits={hits}, areas={areas}"
        return {"applied": applied, "notes": notes + (f", rescued={rescued}" if rescued else "")}


def _state(ctx):
    return f"units={len(ctx.units)}, peeled={sum(ctx.carved_counts.values())},"
