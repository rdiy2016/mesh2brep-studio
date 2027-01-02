"""Close artificial periodic charts and simplify exact circular rims after sewing."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools, BRepTools_ReShape
from OCP.GProp import GProp_GProps
from OCP.Geom import Geom_Circle, Geom_TrimmedCurve
from OCP.GeomAbs import GeomAbs_Circle
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.Precision import Precision
from OCP.ShapeAnalysis import ShapeAnalysis_ShapeTolerance
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import (TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX, TopAbs_SHELL,
                        TopAbs_SOLID, TopAbs_WIRE, TopAbs_REVERSED)
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedMapOfShape, TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopoDS import TopoDS, TopoDS_Shell
from OCP.gp import gp_Lin

from .base import V2PassContext
from ...verify_fast import _point_to_tri_exact, fitted_surface_mesh, surface_samples

_KINDS = ("Cylinder", "Cone", "Torus", "Sphere")
_REL = 1e-9


def _fast_cache():
    return os.environ.get("WAVE6_POSTSEW_FAST_CACHE", "1") != "0"


def _fast_verify():
    return os.environ.get("WAVE6_UNIFY_FAST_VERIFY", "1") == "1"


def _unify_wave21():
    return os.environ.get("WAVE6_UNIFY_WAVE21", "1") != "0"


def _circle_bisect_w22():
    return os.environ.get("WAVE6_UNIFY_CIRCLE_BISECT_W22", "1") != "0"


def _circle_fix_w23():
    return os.environ.get("WAVE6_UNIFY_CIRCLE_FIX_W23", "1") != "0"


def _map(shape, kind):
    result = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, result)
    return result


def _kind(face):
    return BRepAdaptor_Surface(face, False).GetType().name.removeprefix("GeomAbs_")


def _same_support(first, other):
    """Compare actual oriented supports, independent of chart X direction and axial origin."""
    kind = _kind(first)
    if kind not in _KINDS or kind != _kind(other) or first.Orientation() != other.Orientation():
        return False
    a, b = (getattr(BRepAdaptor_Surface(f), kind)() for f in (first, other))
    if a.Position().Direct() != b.Position().Direct():
        return False
    if kind != "Sphere" and a.Axis().Direction().Angle(b.Axis().Direction()) > _REL:
        return False
    if kind == "Cone":
        # RefRadius depends on the V origin. Compare apex and signed half angle instead.
        scale = max(a.RefRadius(), b.RefRadius(), a.Location().Distance(b.Location()))
        return (abs(a.SemiAngle() - b.SemiAngle()) <= _REL
                and a.Apex().Distance(b.Apex()) <= scale * _REL)
    if kind == "Torus":
        return (math.isclose(a.MajorRadius(), b.MajorRadius(), rel_tol=_REL)
                and math.isclose(a.MinorRadius(), b.MinorRadius(), rel_tol=_REL)
                and a.Location().Distance(b.Location()) <= a.MinorRadius() * _REL)
    distance = (gp_Lin(a.Axis()).Distance(b.Location()) if kind == "Cylinder"
                else a.Location().Distance(b.Location()))
    return math.isclose(a.Radius(), b.Radius(), rel_tol=_REL) and distance <= a.Radius() * _REL


@dataclass
class _Group:
    rid: int
    kind: str
    faces: list[Any]
    cuts: list[Any]
    removable: bool = False
    natural: bool = False


def _groups(ctx):
    # Sewing can replace a TFace but preserve its unique Geom_Surface handle.
    # Never infer provenance from distance, face order or nearest centroids.
    fmap = _map(ctx.final_shape, TopAbs_FACE)
    by_surface = defaultdict(list)
    for index, item in enumerate(fmap, 1):
        face = TopoDS.Face_s(item)
        if _kind(face) in _KINDS:
            by_surface[BRep_Tool.Surface_s(face)].append(index)
    emap = TopTools_IndexedMapOfShape()
    owners = defaultdict(list)
    units, faces, loops = {}, {}, {}
    for unit, face in ctx.analytic_faces:
        if _kind(face) not in _KINDS:
            continue
        i = fmap.FindIndex(face)
        if not i:
            matches = by_surface[BRep_Tool.Surface_s(face)]
            if len(matches) != 1:
                continue
            i = matches[0]
            face = TopoDS.Face_s(fmap.FindKey(i))
        units[i] = unit
        faces[i] = TopoDS.Face_s(fmap.FindKey(i))
        # A single OCCT edge may span many mesh chords.
        loops[i] = {
            (min(a, b), max(a, b))
            for ring in [unit.outer_loop, *unit.hole_loops]
            for a, b in zip(ring, ring[1:] + ring[:1])
        }
        for edge in _map(face, TopAbs_EDGE):
            if not BRep_Tool.Degenerated_s(TopoDS.Edge_s(edge)):
                owners[emap.Add(edge)].append(i)

    protected = {(min(a, b), max(a, b)) for a, b in ctx.prot_set}
    protected.update((min(a, b), max(a, b)) for a, b in getattr(ctx.seg, "protected_edges", ()))
    sharp = defaultdict(set)
    for a, b in protected:
        sharp[a].add(b)
        sharp[b].add(a)
    locked = (set(getattr(ctx.seg, "protected_vertices", ())) |
              set(getattr(ctx, "protected_vertices", ())) | ctx.locked_exact_v | ctx.tight_ret_corners)
    neighbors = defaultdict(set)
    cuts = defaultdict(list)
    blocked = set()
    for eid, pair in owners.items():
        if len(pair) != 2:
            continue
        i, j = pair
        if units[i].orig_region_id != units[j].orig_region_id:
            continue
        common = loops[i] & loops[j]
        if not common or protected.intersection(common) or not _same_support(faces[i], faces[j]):
            blocked.update(pair)
            continue
        neighbors[i].add(j)
        neighbors[j].add(i)
        cuts[i].append(emap.FindKey(eid))

    seen = set()
    for root in neighbors:
        if root in seen:
            continue
        component, stack = set(), [root]
        while stack:
            i = stack.pop()
            if i not in component:
                component.add(i)
                stack.extend(neighbors[i] - component)
        seen.update(component)
        if blocked & component or not all(_same_support(faces[root], faces[i]) for i in component):
            continue
        rid = int(units[root].orig_region_id)
        source_ids = (getattr(ctx.seg, "metadata", None) or {}).get("source_region_ids")
        # A protected chord denotes a sharp boundary. Only an artificial cut
        # inside an uninterrupted sharp chain can disappear. Both of the sharp
        # chords must remain on the group's exterior. Veto the entire group if
        # a cut touches a locked vertex, chain end or junction.
        incidence = Counter(edge for i in component for edge in loops[i])
        removable = all(
            v not in locked and (not sharp[v] or (
                len(sharp[v]) == 2 and all(incidence[min(v, w), max(v, w)] == 1 for w in sharp[v])))
            for edge, n in incidence.items() if n > 1 for v in edge
        )
        yield _Group(source_ids[rid] if source_ids is not None else rid, _kind(faces[root]),
                     [faces[i] for i in component], [e for i in component for e in cuts[i]], removable)


def _same_domain(copy, groups):
    shape = copy.Shape()
    if not groups:
        return shape
    allowed = TopTools_IndexedMapOfShape()
    for group in groups:
        for edge in group.cuts:
            allowed.Add(copy.ModifiedShape(edge))
    # No global edge concatenation: preserve even tangent divisions, holes and lug trims.
    op = ShapeUpgrade_UnifySameDomain(shape, False, True, False)
    op.SetSafeInputMode(True)
    op.SetAngularTolerance(_REL)
    for edge in _map(shape, TopAbs_EDGE):
        if not allowed.Contains(edge):
            op.KeepShape(edge)
    op.Build()
    return op.Shape()


def _area(face):
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return props.Mass()


def _closed_chart(copy, group):
    """Construct a natural chart only for an entire elementary surface or two full rims."""
    cuts = TopTools_IndexedMapOfShape()
    for e in group.cuts:
        cuts.Add(e)
    rims = [TopoDS.Edge_s(e) for f in group.faces for e in _map(f, TopAbs_EDGE)
            if not cuts.Contains(e) and not BRep_Tool.Degenerated_s(TopoDS.Edge_s(e))]
    first = group.faces[0]
    surf = BRep_Tool.Surface_s(TopoDS.Face_s(copy.ModifiedShape(first)))
    tol = Precision.Confusion_s()
    if group.kind in ("Torus", "Sphere") and not rims:
        face = BRepBuilderAPI_MakeFace(surf, tol).Face()
    elif group.kind in ("Cylinder", "Cone") and rims:
        # Both circular boundaries must be complete in the SAME UV chart.
        # A C-patch, side hole, interrupted rim or lug cannot satisfy this test.
        s = BRepAdaptor_Surface(first)
        axis = getattr(s, group.kind)().Axis()
        v0, v1 = s.FirstVParameter(), s.LastVParameter()
        spans = [0., 0.]
        for edge in rims:
            c = BRepAdaptor_Curve(edge)
            if c.GetType() != GeomAbs_Circle or not c.Circle().Axis().Direction().IsParallel(
                axis.Direction(), _REL
            ):
                return None
            circle = c.Circle()
            distance = [circle.Distance(s.Value(0., v)) for v in (v0, v1)]
            if min(distance) > _REL * circle.Radius() or gp_Lin(axis).Distance(circle.Location()) > _REL * circle.Radius():
                return None
            spans[distance.index(min(distance))] += c.LastParameter() - c.FirstParameter()
        if not all(math.isclose(span, math.tau, rel_tol=_REL) for span in spans):
            return None
        face = BRepBuilderAPI_MakeFace(surf, 0., math.tau, v0, v1, tol).Face()
    else:
        return None
    face.Orientation(first.Orientation())
    if not math.isclose(_area(face), sum(map(_area, group.faces)), rel_tol=1e-7):
        return None
    return face


def _rebuild(original, groups, *, checked_volumes=None):
    """Retry on a fresh copy if OCCT failed to close a chart (notably offset cone origins)."""
    from ..builder import _assemble_solids_from_sewed

    copy = BRepBuilderAPI_Copy(original, True, False)
    replaced = TopTools_IndexedMapOfShape()
    natural, trimmed = [], []
    for group in groups:
        face = _closed_chart(copy, group)
        if face is None:
            trimmed.append(group)
        else:
            natural.append(face)
            for old in group.faces:
                replaced.Add(copy.ModifiedShape(old))
    if not natural:
        raise ValueError("no_complete_rims")
    partial = _same_domain(copy, trimmed)
    sew = BRepBuilderAPI_Sewing(Precision.Confusion_s())
    sew.SetMaxTolerance(Precision.Confusion_s())
    remaining = _map(partial, TopAbs_FACE)
    if not all(remaining.Contains(f) for f in replaced):
        raise ValueError("changed_neighbor")
    if len(natural) == 1 and remaining.Extent() == replaced.Extent():
        # Sewing one face returns a face, even for a complete sphere or torus.
        shell = TopoDS_Shell()
        builder = BRep_Builder()
        builder.MakeShell(shell)
        builder.Add(shell, natural[0])
        shell.Closed(True)
        solids = _assemble_solids_from_sewed(shell, checked_volumes=checked_volumes)
        if len(solids) != 1:
            raise ValueError("closed_shell")
        return solids[0]
    for old in remaining:
        if not replaced.Contains(old):
            sew.Add(old)
    for f in natural:
        sew.Add(f)
    sew.Perform()
    if sew.NbFreeEdges() or sew.NbMultipleEdges() or sew.NbDeletedFaces():
        raise ValueError("sewing_boundary")
    solids = _assemble_solids_from_sewed(sew.SewedShape(), checked_volumes=checked_volumes)
    if len(solids) != 1:
        raise ValueError("sewing_solid")
    return solids[0]


def _has_seam(face):
    for item in _map(face, TopAbs_EDGE):
        edge = TopoDS.Edge_s(item)
        if not BRep_Tool.Degenerated_s(edge) and BRep_Tool.IsClosed_s(edge, face):
            return True
    return False


def _probe(group):
    """Try only the affected faces. A successful face union can still be an open patch."""
    shell = TopoDS_Shell()
    builder = BRep_Builder()
    builder.MakeShell(shell)
    for face in group.faces:
        builder.Add(shell, face)
    copy = BRepBuilderAPI_Copy(shell, True, False)
    faces = _map(_same_domain(copy, [group]), TopAbs_FACE)
    if faces.Extent() == 1:
        face = TopoDS.Face_s(faces.FindKey(1))
        if _has_seam(face) and BRepCheck_Analyzer(face).IsValid():
            return "same_domain"
    if _closed_chart(copy, group) is not None:
        return "natural_chart"
    raise ValueError("open_chart" if faces.Extent() == 1 else "no_complete_rims")


def _unify(original, groups):
    use_natural = any(g.natural for g in groups) if _circle_fix_w23() else all(g.natural for g in groups)
    if use_natural or (len(groups) == 1 and groups[0].kind in ("Torus", "Sphere")
            and len(groups[0].faces) == _map(original, TopAbs_FACE).Extent()):
        return _rebuild(original, groups), "natural_chart"
    result = _same_domain(BRepBuilderAPI_Copy(original, True, False), groups)
    expected = _map(original, TopAbs_FACE).Extent() - sum(len(g.faces) - 1 for g in groups)
    if _map(result, TopAbs_FACE).Extent() != expected:
        return _rebuild(original, groups), "natural_chart"
    return result, "same_domain"


def _same_circle(a, b):
    return (math.isclose(a.Radius(), b.Radius(), rel_tol=_REL)
            and a.Location().Distance(b.Location()) <= _REL * a.Radius()
            and a.Axis().Direction().IsParallel(b.Axis().Direction(), _REL))


def _rim_joint_groups(shape, groups):
    """Group whitelisted artificial joints per unique complete outer circular rim."""
    # Copies preserve exact coordinates. A new vertex introduced by sewing,
    # or a coincident point from a vetoed group, is never a removal candidate.
    wave21 = _unify_wave21()
    allowed, blocked = set(), set()
    for group in groups:
        target = allowed if group.removable else blocked
        for cut in group.cuts:
            for v in _map(cut, TopAbs_VERTEX):
                target.add(BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord())
    allowed -= blocked
    if not allowed:
        return []
    faces = _map(shape, TopAbs_FACE)
    owners = TopTools_IndexedDataMapOfShapeListOfShape()
    incident = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndUniqueAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, owners)
    TopExp.MapShapesAndUniqueAncestors_s(shape, TopAbs_VERTEX, TopAbs_EDGE, incident)
    ring_groups = []
    seen_verts = set()
    for face in map(TopoDS.Face_s, faces):
        if (_kind(face) not in ("Cone", "Cylinder") or _map(face, TopAbs_WIRE).Extent() != 1
                or not _has_seam(face)
                or not any(_same_support(g.faces[0], face) for g in groups if g.removable)):
            continue
        axis = getattr(BRepAdaptor_Surface(face), _kind(face))().Axis()
        rings = defaultdict(list)
        for edge in map(TopoDS.Edge_s, _map(face, TopAbs_EDGE)):
            adj = owners.FindFromKey(edge)
            if adj.Extent() != 2 or BRep_Tool.Degenerated_s(edge):
                continue
            curve = BRepAdaptor_Curve(edge)
            if (curve.GetType() != GeomAbs_Circle
                    or not isinstance(BRep_Tool.Curve_s(edge, 0., 0.), Geom_Circle)):
                continue
            other = next(f for f in adj if not f.IsSame(face))
            rings[faces.FindIndex(other)].append((edge, curve))
        for index, arcs in rings.items():
            if len(arcs) < 2:
                continue
            other = TopoDS.Face_s(faces.FindKey(index))
            kind = _kind(other)
            if _map(other, TopAbs_WIRE).Extent() != 1:
                continue
            if kind != "Plane" and not (kind in ("Cylinder", "Cone") and _has_seam(other)):
                continue
            outer = _map(BRepTools.OuterWire_s(other), TopAbs_EDGE)
            circle = arcs[0][1].Circle()
            if (not axis.Direction().IsParallel(circle.Axis().Direction(), _REL)
                    or gp_Lin(axis).Distance(circle.Location()) > _REL * circle.Radius()):
                continue
            span = 0.
            starts, ends = set(), set()
            joints = []
            direction = None
            for edge, curve in arcs:
                c = curve.Circle()
                rev = edge.Orientation() == TopAbs_REVERSED
                sense = rev != (c.Axis().Direction().Dot(axis.Direction()) < 0.)
                if (not outer.Contains(edge) or not _same_circle(circle, c)
                        or (direction is not None and sense != direction)):
                    break
                direction = sense
                start = TopExp.FirstVertex_s(edge, True)
                end = TopExp.LastVertex_s(edge, True)
                a, b = curve.FirstParameter(), curve.LastParameter()
                if (BRep_Tool.Pnt_s(start).Distance(curve.Value(b if rev else a)) > _REL * c.Radius()
                        or BRep_Tool.Pnt_s(end).Distance(curve.Value(a if rev else b)) > _REL * c.Radius()):
                    break
                starts.add(incident.FindIndex(start))
                ends.add(incident.FindIndex(end))
                span += b - a
                neighbors = incident.FindFromKey(start)
                if neighbors.Extent() == 2:
                    if BRep_Tool.Pnt_s(start).Coord() in allowed:
                        joints.append(start)
                elif any(not (BRep_Tool.IsClosed_s(TopoDS.Edge_s(e), face)
                              or BRep_Tool.IsClosed_s(TopoDS.Edge_s(e), other)
                              or any(e.IsSame(arc) for arc, _ in arcs)) for e in neighbors):
                    break
            else:
                # Keep both arcs when the two surfaces require distinct seam
                # vertices. Under wave21, still collapse pure degree-2 interior
                # joints between retained seam anchors on complete rings.
                if (starts == ends and len(starts) == len(arcs)
                        and math.isclose(span, math.tau, rel_tol=_REL)
                        and (len(joints) == len(arcs) - 1
                             or (wave21 and 1 <= len(joints) < len(arcs) - 1))):
                    deduped = []
                    for jv in joints:
                        vid = incident.FindIndex(jv)
                        if vid not in seen_verts:
                            seen_verts.add(vid)
                            deduped.append(jv)
                    if deduped:
                        ring_groups.append(deduped)
    return ring_groups


def _rim_vertices(shape, groups):
    """Whitelist artificial joints on complete, unbranched outer circular rims."""
    for ring_joints in _rim_joint_groups(shape, groups):
        yield from ring_joints


def _merge_circle_joints(shape, joints, *, wave21):
    # Even with safe input enabled, OCCT can update endpoint tolerances while
    # fixing pcurves. Isolate the face-only result for a clean retry.
    copy = BRepBuilderAPI_Copy(shape, True, False)
    shape = copy.Shape()
    vertices = TopTools_IndexedMapOfShape()
    for v in joints:
        vertices.Add(copy.ModifiedShape(v))
    op = ShapeUpgrade_UnifySameDomain(shape, True, False, False)
    op.SetSafeInputMode(True)
    op.SetAngularTolerance(_REL)
    for v in _map(shape, TopAbs_VERTEX):
        if not vertices.Contains(v):
            op.KeepShape(v)
    op.Build()
    # Reapply the one-to-one face history to the input shell. OCCT's shape
    # fixer can otherwise reorder unrelated faces (including pick IDs).
    output = _map(op.Shape(), TopAbs_FACE)
    reshape = BRepTools_ReShape()
    for face in _map(shape, TopAbs_FACE):
        if output.Contains(face):
            continue
        changes = op.History().Modified(face)
        if changes.Extent() != 1 or not output.Contains(changes.First()):
            raise ValueError("circle_face_history")
        target = output.FindKey(output.FindIndex(changes.First()))
        if (target.Orientation() != face.Orientation()
                or BRep_Tool.Surface_s(TopoDS.Face_s(face)) != BRep_Tool.Surface_s(TopoDS.Face_s(target))):
            raise ValueError("circle_face_support")
        reshape.Replace(face, target)
    merged = reshape.Apply(shape)
    old = _map(shape, TopAbs_EDGE)
    new = _map(merged, TopAbs_EDGE)
    # Fail closed if OCCT touched any unrelated edge or changed the support,
    # angular measure, or endpoints of a chain.
    replaced = Counter()
    copies = set()
    for item in old:
        if new.Contains(item):
            continue
        changes = op.History().Modified(item)
        if changes.Extent() != 1:
            raise ValueError("circle_history")
        edge = TopoDS.Edge_s(item)
        dst = TopoDS.Edge_s(changes.First())
        a, b = BRepAdaptor_Curve(edge), BRepAdaptor_Curve(dst)
        # Safe-input mode also copies edges incident to a retained seam
        # endpoint. Require the identical located 3-D curve and trim.
        if (BRep_Tool.Curve_s(edge, 0., 0.) == BRep_Tool.Curve_s(dst, 0., 0.)
                and edge.Location().IsEqual(dst.Location())
                and (a.FirstParameter(), a.LastParameter()) == (b.FirstParameter(), b.LastParameter())
                and all(BRep_Tool.Pnt_s(get(edge)).Coord() == BRep_Tool.Pnt_s(get(dst)).Coord()
                        for get in (TopExp.FirstVertex_s, TopExp.LastVertex_s))):
            copies.add(new.FindIndex(dst))
            continue
        if (a.GetType() != GeomAbs_Circle or b.GetType() != GeomAbs_Circle
                or not _same_circle(a.Circle(), b.Circle())):
            raise ValueError("circle_support")
        dst_curve = BRep_Tool.Curve_s(dst, 0., 0.)
        if wave21 and isinstance(dst_curve, Geom_TrimmedCurve):
            dst_curve = dst_curve.BasisCurve()
        if not isinstance(dst_curve, Geom_Circle):
            raise ValueError("circle_type")
        if not new.Contains(dst) or not any(vertices.Contains(v) for v in _map(edge, TopAbs_VERTEX)):
            raise ValueError("circle_joint")
        replaced[new.FindIndex(dst)] += a.LastParameter() - a.FirstParameter()
    for i, item in enumerate(new, 1):
        if not old.Contains(item) and i not in copies:
            edge = TopoDS.Edge_s(item)
            curve = BRepAdaptor_Curve(edge)
            span = curve.LastParameter() - curve.FirstParameter()
            if math.isclose(span, math.tau, rel_tol=_REL):
                if (not math.isclose(replaced[i], math.tau, rel_tol=_REL)
                        or not BRep_Tool.IsClosed_s(edge)):
                    raise ValueError("circle_span")
            elif (not wave21 or not (0. < span < math.tau)
                  or not math.isclose(replaced[i], span, rel_tol=_REL)
                  or vertices.Contains(TopExp.FirstVertex_s(edge))
                  or vertices.Contains(TopExp.LastVertex_s(edge))):
                raise ValueError("circle_span")
    remaining = _map(merged, TopAbs_VERTEX)
    original = _map(shape, TopAbs_VERTEX)
    required = Counter(BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord() for v in original
                       if not vertices.Contains(v) and not remaining.Contains(v))
    added = Counter(BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord() for v in remaining
                    if not original.Contains(v))
    if required - added or original.Extent() - remaining.Extent() != old.Extent() - new.Extent():
        raise ValueError("protected_vertex")
    if not math.isclose(_area(shape), _area(merged), rel_tol=1e-9):
        raise ValueError("circle_area")
    return merged, old.Extent() - new.Extent()


def _merge_circles(shape, groups, *, bisect_info=None):
    wave21 = _unify_wave21()
    if _circle_bisect_w22():
        ring_groups = _rim_joint_groups(shape, groups)
    else:
        raw = list(_rim_vertices(shape, groups))
        ring_groups = [raw] if raw else []
    if not ring_groups:
        return shape, 0
    all_joints = [v for grp in ring_groups for v in grp]
    try:
        return _merge_circle_joints(shape, all_joints, wave21=wave21)
    except Exception as exc:
        if not _circle_bisect_w22():
            raise
        first_error = str(exc)
        accepted: list[Any] = []
        best: tuple[Any, int] | None = None
        skipped = 0
        attempts = 1
        max_attempts = max(12, min(32, 2 * len(all_joints)))

        def isolate(units: list[list[Any]]) -> None:
            nonlocal best, skipped, attempts
            if not units:
                return
            if attempts >= max_attempts:
                skipped += sum(len(u) for u in units)
                return
            trial_joints = accepted + [v for u in units for v in u]
            attempts += 1
            try:
                cand, cnt = _merge_circle_joints(shape, trial_joints, wave21=wave21)
            except Exception:
                if len(units) > 1:
                    mid = len(units) // 2
                    isolate(units[:mid])
                    isolate(units[mid:])
                elif len(units[0]) > 1 and attempts < max_attempts:
                    # Bisect individual joints within a single failing ring.
                    isolate([[v] for v in units[0]])
                else:
                    skipped += len(units[0])
                return
            accepted.extend(v for u in units for v in u)
            best = (cand, cnt)

        if len(ring_groups) > 1:
            mid = len(ring_groups) // 2
            isolate(ring_groups[:mid])
            isolate(ring_groups[mid:])
        elif len(all_joints) > 1:
            isolate([[v] for v in all_joints])
        else:
            skipped = 1

        if bisect_info is not None:
            bisect_info.update(
                first_error=first_error,
                kept_joints=len(accepted),
                skipped_joints=skipped,
                attempts=attempts,
            )
        if best is None or best[1] <= 0:
            raise exc
        return best


def _full_circles(solid):
    for edge in map(TopoDS.Edge_s, _map(solid, TopAbs_EDGE)):
        if BRep_Tool.Degenerated_s(edge) or not BRep_Tool.IsClosed_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        if curve.GetType() == GeomAbs_Circle:
            if not math.isclose(curve.LastParameter() - curve.FirstParameter(), math.tau, rel_tol=_REL):
                raise ValueError("step_circle_span")
            yield curve.Circle()


def _check_circle_export(shape, reread):
    """Match the full circular edges independent of STEP ordering and X direction."""
    _match_circles(_full_circles(shape), list(_full_circles(reread)))


def _match_circles(circles, remaining):
    for circle in circles:
        for i, other in enumerate(remaining):
            if _same_circle(circle, other):
                remaining.pop(i)
                break
        else:
            raise ValueError("step_circle_trim")
    if remaining:
        raise ValueError("step_circle_count")


@dataclass
class _Audit:
    kinds: Counter
    closed: Counter
    volume: float
    tolerances: tuple[float, ...]
    shells: int
    area: float
    face_areas: dict = field(default_factory=dict, repr=False, compare=False)


def _audit(shape, *, faces=None, owners=None, types=None, checked=None):
    # The third argument schedules independent OCCT checks in parallel.
    # Geometric controls and the validity test remain enabled for every solid.
    valid = checked is not None and checked[0] is shape and _fast_verify()
    if (shape.IsNull() or _map(shape, TopAbs_SOLID).Extent() != 1
            or (not valid and not BRepCheck_Analyzer(shape, True, _fast_cache()).IsValid())):
        raise ValueError("brepcheck")
    kinds, closed = Counter(), Counter()
    if faces is None:
        faces = _map(shape, TopAbs_FACE)
    for i, item in enumerate(faces, 1):
        f = TopoDS.Face_s(item)
        kind = types[i] if types is not None else _kind(f)
        kinds[kind] += 1
        if kind in _KINDS and _has_seam(f):
            closed[kind] += 1
    if owners is None:
        owners = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, owners)
    for i in range(1, owners.Extent() + 1):
        edge = TopoDS.Edge_s(owners.FindKey(i))
        if not BRep_Tool.Degenerated_s(edge) and owners.FindFromIndex(i).Extent() != 2:
            raise ValueError("free_or_nonmanifold_edge")
    if valid and checked[1] is not None:
        volume = checked[1]
    else:
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        volume = props.Mass()
    # Mode +1 takes the maximum over all subshapes of exactly this type.
    tolerances = tuple(ShapeAnalysis_ShapeTolerance().Tolerance(shape, 1, k)
                       for k in (TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX))
    return _Audit(kinds, closed, volume, tolerances, _map(shape, TopAbs_SHELL).Extent(),
                  _area(shape))


def _check(before, after, groups, tolerance_ref):
    expected = before.kinds.copy()
    closed = before.closed.copy()
    for group in groups:
        expected[group.kind] -= len(group.faces) - 1
        closed[group.kind] += 1
    if after.kinds["BSplineSurface"] > before.kinds["BSplineSurface"]:
        raise ValueError("forbidden_splines")
    if after.shells != before.shells or after.kinds != expected or after.closed != closed:
        raise ValueError("unexpected_faces_or_seams")
    for ref in (before, tolerance_ref):
        if not (ref.volume > 0 and abs(after.volume - ref.volume) <= 1e-4 * ref.volume):
            raise ValueError("volume")
    if not math.isclose(after.area, tolerance_ref.area, rel_tol=1e-7):
        raise ValueError("area")
    for memory, ref_tol, new in zip(before.tolerances, tolerance_ref.tolerances, after.tolerances):
        if not new <= min(memory, ref_tol) * 1.01:
            raise ValueError("tolerance")


def _write_step(shape, precision):
    """Preserve both PCurves. The returned bytes are also the production export."""
    stream = BytesIO()
    writer = STEPControl_Writer()
    old = Interface_Static.IVal_s("write.surfacecurve.mode")
    try:
        Interface_Static.SetIVal_s("write.surfacecurve.mode", 1)
        writer.SetTolerance(float(precision))
        if (writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone
                or writer.WriteStream(stream) != IFSelect_RetDone):
            raise ValueError("step_write")
    finally:
        Interface_Static.SetIVal_s("write.surfacecurve.mode", old)
    return stream.getvalue()


def _read_step(payload):
    reader = STEPControl_Reader()
    if reader.ReadStream("periodic.step", BytesIO(payload)) != IFSelect_RetDone or reader.TransferRoots() != 1:
        raise ValueError("step_roundtrip")
    return reader.OneShape()


def _roundtrip(shape, precision):
    payload = _write_step(shape, precision)
    return payload, _read_step(payload)


class _DistanceIndex:
    """Exact directed maximum on the builder's full, deterministic sample set."""

    def __init__(self, mesh):
        self.triangles = np.asarray(mesh.triangles)
        if not len(self.triangles):
            raise ValueError("empty_mesh")
        self.tree = cKDTree(self.triangles.mean(axis=1), leafsize=4)
        # Spatially order the leaves, then take pairwise unions of their
        # bounding boxes. Even very long, skinny triangles stay in the tree.
        tri = self.triangles[self.tree.indices]
        lo, hi = tri.min(axis=1), tri.max(axis=1)
        self.levels = []
        while len(lo) > 1:
            self.levels.append((lo.T.copy(), hi.T.copy()))
            if len(lo) % 2:
                lo = np.vstack((lo, [np.inf] * 3))
                hi = np.vstack((hi, [-np.inf] * 3))
            lo = np.minimum(lo[::2], lo[1::2])
            hi = np.maximum(hi[::2], hi[1::2])

    def maximum(self, points, radius=None):
        # A distance to ANY triangle bounds the minimum from above. Only skip
        # a sample if that bound is already <= an exact maximum seen so far.
        large = len(points) >= 32768 and _fast_verify()
        _, nearest = self.tree.query(points, workers=2 if large else 1)
        upper = _point_to_tri_exact(points, self.triangles[nearest])
        if not np.isfinite(upper).all():
            raise ValueError("deviation")
        coords = points.T.copy()

        def refine(active, bounds):
            p = active
            node = np.zeros(len(p), dtype=np.intp)
            for lo, hi in reversed(self.levels):
                p = p.repeat(2)
                node = (2 * node).repeat(2)
                node[1::2] += 1
                if lo.shape[1] % 2:
                    valid = node < lo.shape[1]
                    p, node = p[valid], node[valid]
                lower = 0.
                for x, a, b in zip(coords, lo, hi):
                    q = x[p]
                    lower += np.maximum(0., np.maximum(a[node] - q, q - b[node])) ** 2
                keep = lower <= bounds[p]
                p, node = p[keep], node[keep]
            dist = _point_to_tri_exact(points[p], self.triangles[self.tree.indices[node]])
            np.minimum.at(upper, p, dist)

        # A long triangle can have a remote centroid. First intersect only
        # boxes within the verification radius. A hit within that ball proves
        # the true minimum is inside it. Replay every miss without the cap.
        bounded = radius is not None and radius > 0 and _fast_cache()
        bounds = (upper + 1e-12) ** 2
        narrow = np.minimum(bounds, (radius + 1e-12)**2) if bounded else bounds

        def exact_max(active):
            refine(active, narrow)
            if bounded:
                missed = active[upper[active] > radius]
                if len(missed):
                    refine(missed, bounds)
            batch_max = float(upper[active].max())
            if not math.isfinite(batch_max):
                raise ValueError("deviation")
            return batch_max

        # Vertices, centroids and seeded samples are concatenated in that
        # order. Seed the lower bound across all three blocks, so a distant
        # late patch can prune early queries too. No sample is dropped unless
        # its own upper bound already proves it cannot raise the maximum.
        maximum = exact_max(np.arange(0, len(points), len(points) // 512)) if large else 0.
        for start in range(0, len(points), 4096):
            active = np.flatnonzero(upper[start:start + 4096] > maximum) + start
            if len(active):
                maximum = max(maximum, exact_max(active))
        return maximum


def _mesh_deviation(shape, limit, source_index, samples):
    probe = BRepBuilderAPI_Copy(shape, True, False).Shape()
    cad = fitted_surface_mesh(probe, limit)
    fwd = _DistanceIndex(cad).maximum(samples, limit)
    rev = source_index.maximum(surface_samples(cad), limit)
    if not (math.isfinite(fwd) and math.isfinite(rev) and max(fwd, rev) <= limit):
        raise ValueError("deviation")
    return fwd, rev


def _deviation(ctx, shape, mesh, source_index, samples):
    from ..builder import _quick_verify_shape_against_mesh

    limit = ctx.cfg.tolerance_mm
    if ctx.helpers["verify"] is _quick_verify_shape_against_mesh:
        return _mesh_deviation(shape, limit, source_index, samples)
    ok, (fwd, rev, _) = ctx.helpers["verify"](shape, mesh, limit)
    if not ok or not all(map(math.isfinite, (fwd, rev))):
        raise ValueError("deviation")
    return fwd, rev


def _source_data(ctx):
    source = ctx.source
    mesh = (trimesh.Trimesh(source.vertices, source.faces, process=False)
            if source is not None else ctx.mesh)
    return mesh, _DistanceIndex(mesh), surface_samples(mesh)


def _reader_settings():
    """A different reader configuration requires local verification."""
    from OCP import __version__
    from OCP.UnitsMethods import UnitsMethods

    names = Interface_Static.Items_s()
    keys = [names.Value(i).ToCString() for i in range(1, names.Length() + 1)]
    return [__version__, UnitsMethods.GetCasCadeLengthUnit_s(),
            {key: Interface_Static.CVal_s(key) for key in keys}]


def _circle_data(circle):
    return [list(circle.Location().Coord()), list(circle.Axis().Direction().Coord()), circle.Radius()]


def _disk_worker(stream):
    # Receive the actual production bytes, never a reserialized BRep. Keep
    # OCCT's process-global reader/writer settings isolated from one another.
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt

    limit, settings, rings = json.loads(stream.readline())
    STEPControl_Reader()  # initialize STEP statics before comparing them
    if settings != _reader_settings():
        return
    if rings is not None:
        circles = [gp_Circ(gp_Ax2(gp_Pnt(*p), gp_Dir(*d)), r) for p, d, r in rings]
        # Direction construction may renormalize a nearly unit vector.
        # Require every value consumed by _same_circle to round-trip exactly.
        if list(map(_circle_data, circles)) != rings:
            return
    vertices, faces, samples = (np.load(stream, allow_pickle=False) for _ in range(3))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    try:
        shape = _read_step(stream.read())
        audit = _audit(shape)
        if rings is not None:
            _match_circles(circles, list(_full_circles(shape)))
        dev = _mesh_deviation(shape, limit, _DistanceIndex(mesh), samples)
        result = [audit.kinds, audit.closed, audit.volume, audit.tolerances,
                  audit.shells, audit.area, dev]
    except ValueError as exc:
        # Propagate a geometric rejection. Only infrastructure failures can
        # fall back to repeating the independent read in the calling process.
        result = str(exc)
    print("STEP_AUDIT " + json.dumps(result, allow_nan=False), flush=True)


@contextmanager
def _disk_job(payload, limit, mesh, samples, rings=None):
    """Overlap a large STEP read with the separate reference and memory gates."""
    worker = None
    try:
        try:
            data = BytesIO()
            data.write((json.dumps([float(limit), _reader_settings(), rings]) + "\n").encode())
            for array in (mesh.vertices, mesh.faces, samples):
                np.save(data, np.asarray(array), allow_pickle=False)
            data.write(payload)
            # Drain stdin before importing OCCT so startup overlaps the parent's work.
            code = ("import io, os, sys; "
                    "os.nice(5) if hasattr(os, 'nice') else None; "
                    "data = io.BytesIO(sys.stdin.buffer.read()); "
                    "from engine.solvers.wave6.v2_brep.passes.periodic_surface_unify_pass "
                    "import _disk_worker; _disk_worker(data)")
            env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
            flags = (subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
                     if os.name == "nt" else 0)
            worker = subprocess.Popen([sys.executable, "-B", "-c", code], env=env,
                                      cwd=Path(__file__).resolve().parents[5],
                                      creationflags=flags, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            worker.stdin.write(data.getbuffer())
            worker.stdin.close()
            worker.stdin = None
            data.close()
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError):
            yield None
            return
        yield worker
    finally:
        if worker is not None:
            if worker.poll() is None:
                worker.kill()
            worker.wait()
            worker.stdout.close()
            if worker.stdin is not None:
                worker.stdin.close()


def _disk_result(worker):
    if worker is None:
        return None
    try:
        output, _ = worker.communicate(timeout=300)
        if worker.returncode or b"STEP_AUDIT " not in output:
            return None
        result = json.loads(output.rsplit(b"STEP_AUDIT ", 1)[1])
        if not isinstance(result, str):
            kinds, closed, volume, tolerances, shells, area, dev = result
            # Never let zip() below silently drop a tolerance or direction.
            if (len(tolerances) != 3 or len(dev) != 2
                    or not all(map(math.isfinite, (volume, area, *tolerances, *dev)))):
                return None
            return (_Audit(Counter(kinds), Counter(closed), volume, tuple(tolerances),
                           shells, area), tuple(dev))
    except (OSError, ValueError, TypeError, subprocess.TimeoutExpired):
        return None
    raise ValueError(result)


@dataclass
class _ValidatedInput:
    """One-shot handoff between adjacent passes on a single builder context."""
    shape: Any
    located: Any
    source: Any
    verify: Any
    tolerance: float
    audit: _Audit
    deviation: tuple
    data: tuple
    trace_length: int


def _remember(ctx, audit, deviation, data):
    if _fast_cache():
        shape = ctx.final_shape
        ctx._postsew_input = _ValidatedInput(
            shape, shape.Oriented(shape.Orientation()),
            ctx.source if ctx.source is not None else ctx.mesh, ctx.helpers["verify"],
            ctx.cfg.tolerance_mm, audit, deviation, data, len(ctx.pass_trace))


def _take_input(ctx):
    saved = vars(ctx).pop("_postsew_input", None)
    if saved is None or not _fast_cache():
        return None
    # A registry extension could mutate subshapes in place. Only accept
    # adjacent calls, either direct or with the producer's own trace entry.
    if len(ctx.pass_trace) != saved.trace_length and not (
            len(ctx.pass_trace) == saved.trace_length + 1
            and ctx.pass_trace[-1].get("pass_name") == "pass_exact_curve_compact"):
        return None
    if (saved.shape is ctx.final_shape
            and saved.located.IsEqual(ctx.final_shape)
            and saved.source is (ctx.source if ctx.source is not None else ctx.mesh)
            and saved.verify is ctx.helpers.get("verify")
            and saved.tolerance == ctx.cfg.tolerance_mm
            and saved.deviation is ctx.verified_deviation):
        return saved


class PeriodicSurfaceUnifyPass:
    name = "pass_periodic_surface_unify"
    category = "sew_finalize"
    phase = "post_sew"
    priority = 110
    version = "1.1.0"
    target_features = tuple("has_" + k.lower() for k in _KINDS)

    def guard(self, ctx: V2PassContext) -> bool:
        if not ctx.cfg.run_safe_unify_on_hybrid or ctx.final_shape is None:
            return False
        counts = Counter(u.orig_region_id for u, _ in ctx.analytic_faces
                         if "has_" + u.kind in self.target_features)
        return any(n > 1 for n in counts.values())

    def apply(self, ctx: V2PassContext) -> dict[str, Any]:
        saved = _take_input(ctx)
        groups, failures = [], []
        for group in _groups(ctx):
            try:
                group.natural = _probe(group) == "natural_chart"
            except Exception as exc:
                failures.append(f"{group.kind} R#{group.rid}: {exc}")
            else:
                groups.append(group)
        if not groups and not failures:
            return {"notes": "no unprotected connected split charts"}
        original = ctx.final_shape
        accepted = []
        method = "none"
        merge = os.environ.get("WAVE6_UNIFY_MERGE_CIRCLES", "1") != "0"
        merged = 0
        merge_error = ""
        bisect_note = ""
        step_base = baseline = None
        reference_bytes = None

        def reference_audit(*, defer_read=False):
            nonlocal step_base, reference_bytes
            if step_base is None:
                # STEP may reduce as well as increase existing trim tolerances.
                # Preserve this independent comparison, once per transaction.
                if reference_bytes is None:
                    probe = BRepBuilderAPI_Copy(original, True, False).Shape()
                    if defer_read:
                        # Keep writer order: OCCT numbers STEP PRODUCT names
                        # per process. Only overlap the reads and audits.
                        reference_bytes = _write_step(probe, ctx.target_step_prec)
                        return
                    _, reference = _roundtrip(probe, ctx.target_step_prec)
                else:
                    if defer_read:
                        return
                    reference = _read_step(reference_bytes)
                    reference_bytes = None
                step_base = _audit(reference)

        def verify(candidate, trial, check_circles=False, checked=None):
            from ..builder import _quick_verify_shape_against_mesh

            nonlocal baseline, mesh, source_index, samples
            memory = _audit(candidate) if checked is None else _audit(candidate, checked=checked)
            _check(before, memory, trial, before)
            # Keep custom verifiers and small solids local.
            # Large successful compactions supply the exact reference samples.
            if (_fast_verify() and saved is not None
                    and sum(memory.kinds.values()) >= 2000 and (os.cpu_count() or 1) > 1
                    and not getattr(sys, "frozen", False)
                    and ctx.helpers["verify"] is _quick_verify_shape_against_mesh):
                limit = ctx.cfg.tolerance_mm
                reference_audit(defer_read=True)
                payload = _write_step(candidate, ctx.target_step_prec)
                rings = list(map(_circle_data, _full_circles(candidate))) if check_circles else None
                with _disk_job(payload, limit, mesh, samples, rings) as worker:
                    reference_audit()
                    # Defer any memory-deviation error until after the disk
                    # audit: a failed BRepCheck can require a chart rebuild.
                    mem_error = None
                    try:
                        dev = _deviation(ctx, candidate, mesh, source_index, samples)
                    except Exception as exc:
                        mem_error = exc
                    result = _disk_result(worker)
                if result is None:
                    reread = _read_step(payload)
                    disk = _audit(reread)
                else:
                    disk, step_dev = result
                _check(before, disk, trial, step_base)
                if result is None and check_circles:
                    _check_circle_export(candidate, reread)
                if mem_error is not None:
                    raise mem_error
                if result is None:
                    step_dev = _deviation(ctx, reread, mesh, source_index, samples)
            else:
                reference_audit()
                payload, reread = _roundtrip(candidate, ctx.target_step_prec)
                disk = _audit(reread)
                _check(before, disk, trial, step_base)
                if check_circles:
                    _check_circle_export(candidate, reread)
                if baseline is None:
                    mesh, source_index, samples = _source_data(ctx)
                    baseline = _deviation(ctx, original, mesh, source_index, samples)
                dev = _deviation(ctx, candidate, mesh, source_index, samples)
                step_dev = _deviation(ctx, reread, mesh, source_index, samples)
            for old, mem, read in zip(baseline, dev, step_dev):
                if max(mem, read) > old + 0.05 * ctx.cfg.tolerance_mm:
                    raise ValueError("deviation_growth")
            return payload, dev

        def attempt(batch):
            nonlocal method, merged, merge_error, bisect_note
            # Always replay from the untouched input so group identities remain stable.
            # Each successful batch exports one candidate. Isolate failures by bisection.
            trial = accepted + batch
            w23 = _circle_fix_w23()
            try:
                base, strategy = _unify(original, trial)
                base_checks = None
                if (w23 and merge and strategy == "same_domain"
                        and not BRepCheck_Analyzer(base, True, _fast_cache()).IsValid()):
                    base_checks = {} if _fast_verify() else None
                    base, strategy = _rebuild(original, trial, checked_volumes=base_checks), "natural_chart"

                def _try_circle_merge(target_base):
                    nonlocal merge_error
                    try:
                        binfo = {}
                        cand, cnt = _merge_circles(target_base, trial, bisect_info=binfo)
                        lb = ""
                        if binfo.get("skipped_joints"):
                            lb = (f"{binfo['first_error']}"
                                  f"(kept={binfo['kept_joints']},"
                                  f"skipped={binfo['skipped_joints']},"
                                  f"tries={binfo['attempts']})")
                        if cnt:
                            pl, dv = verify(cand, trial, check_circles=True)
                            if w23:
                                merge_error = ""
                            return cand, cnt, lb, pl, dv
                    except Exception as exc:
                        merge_error = str(exc)
                    return None, 0, "", None, None

                count = 0
                local_bisect = ""
                if merge:
                    candidate, count, local_bisect, payload, dev = _try_circle_merge(base)
                if not count:
                    candidate = base
                    try:
                        payload, dev = verify(
                            candidate, trial,
                            checked=base_checks.get(id(candidate)) if base_checks else None,
                        )
                    except ValueError as exc:
                        if str(exc) != "brepcheck" or strategy != "same_domain":
                            raise
                        checks = {} if _fast_verify() else None
                        rebuilt, strategy = _rebuild(original, trial, checked_volumes=checks), "natural_chart"
                        if w23 and merge:
                            mc, count, local_bisect, pl, dv = _try_circle_merge(rebuilt)
                            if count:
                                candidate, payload, dev = mc, pl, dv
                        if not count:
                            candidate = rebuilt
                            payload, dev = verify(
                                candidate, trial,
                                checked=checks.get(id(candidate)) if checks else None,
                            )
            except Exception as exc:
                if len(batch) > 1:
                    mid = len(batch) // 2
                    attempt(batch[:mid])
                    attempt(batch[mid:])
                else:
                    failures.append(f"{batch[0].kind} R#{batch[0].rid}: {exc}")
                return
            accepted.extend(batch)
            method, merged = strategy, count
            if local_bisect:
                bisect_note = local_bisect
            ctx.final_shape, ctx.verified_step, ctx.verified_deviation = candidate, payload, dev

        if groups:
            if saved is None:
                before = _audit(original)
                mesh = source_index = samples = None
            else:
                before, baseline = saved.audit, saved.deviation
                mesh, source_index, samples = saved.data
            attempt(groups)
        ctx.unified_region_ids = tuple(sorted({g.rid for g in accepted}))
        removed = sum(len(g.faces) - 1 for g in accepted)
        notes = f"{method}, closed={dict(Counter(g.kind for g in accepted))}, removed={removed}, STEP={bool(accepted)}"
        notes += f", circle_joins={merged}"
        if bisect_note:
            notes += f", circle_bisect={bisect_note}"
        if merge_error:
            notes += f", circle_rollback={merge_error}"
        return {"applied": len(accepted), "rolled_back": len(failures),
                "notes": " | ".join([notes, *failures])}
