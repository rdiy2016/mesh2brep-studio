"""Recover elementary and OCCT intersection trims after chord refinement."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import math
import os

import numpy as np
from scipy.spatial import cKDTree
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepTools import BRepTools_ReShape
from OCP.ShapeFix import ShapeFix_ShapeTolerance
from OCP.Geom import (Geom_Line, Geom_Circle, Geom_Ellipse, Geom_Hyperbola,
                      Geom_Parabola, Geom_TrimmedCurve, Geom_BSplineCurve)
from OCP.GeomAbs import GeomAbs_Line
from OCP.GeomAPI import GeomAPI_IntSS
from OCP.GeomProjLib import GeomProjLib
from OCP.IntAna import IntAna_QuadQuadGeo
from OCP import Standard as _OCCT_Std
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX, TopAbs_FORWARD, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCP.TopoDS import TopoDS, TopoDS_Edge
from OCP.gp import gp_Dir, gp_Pnt, gp_Vec, gp_Vec2d

from .base import V2PassContext
from .periodic_surface_unify_pass import (_area, _audit, _deviation, _fast_cache, _fast_verify,
                                          _map, _remember, _source_data)
from ..geometry import intersect_analytic_surfaces

_TYPES = (Geom_Line, Geom_Circle, Geom_Ellipse, Geom_Hyperbola, Geom_Parabola)
_SUPPORTS = {"Plane", "Cylinder", "Cone", "Sphere", "Torus"}
_BASE_ERRORS = (ValueError, RuntimeError, ArithmeticError)
_OCCT_ERRORS = tuple(
    getattr(_OCCT_Std, _name)
    for _name in (
        "Standard_Failure", "Standard_OutOfRange", "Standard_RangeError",
        "Standard_DomainError", "Standard_ConstructionError", "Standard_DimensionError",
        "Standard_DimensionMismatch", "Standard_DivideByZero", "Standard_NegativeValue",
        "Standard_NoMoreObject", "Standard_NoSuchObject", "Standard_NotImplemented",
        "Standard_NullObject", "Standard_NullValue", "Standard_NumericError",
        "Standard_Overflow", "Standard_ProgramError", "Standard_TypeMismatch",
        "Standard_MultiplyDefined", "Standard_Underflow",
    )
    if hasattr(_OCCT_Std, _name)
)


def _wave21() -> bool:
    return os.environ.get("WAVE6_EXACT_CURVE_WAVE21", "1") != "0"


def _wave22() -> bool:
    return os.environ.get("WAVE6_EXACT_CURVE_WAVE22", "1") != "0"


def _exact_ellipse_w23() -> bool:
    return os.environ.get("WAVE6_EXACT_ELLIPSE_W23", "1") != "0"


def _fit_errors():
    return _BASE_ERRORS + _OCCT_ERRORS if _wave21() else _BASE_ERRORS


def _kind(face):
    # Computing a restricted adaptor's bounds visits every trim on the face.
    return BRepAdaptor_Surface(face, False).GetType().name.removeprefix("GeomAbs_")


def _support(face):
    # The one-argument overload can return a transformed copy.
    return BRep_Tool.Surface_s(face, TopLoc_Location())


def _ownership(ctx, faces):
    """Locate pre-sew faces by identity or a unique, unchanged surface handle."""
    by_surface = defaultdict(list)
    for i, face in enumerate(faces, 1):
        by_surface[_support(TopoDS.Face_s(face))].append(i)
    for unit, face in ctx.analytic_faces:
        i = faces.FindIndex(face)
        if not i:
            matches = by_surface[_support(face)]
            if len(matches) == 1:
                i = matches[0]
        yield i


def _locks(ctx, vertices, points):
    # Protect the original mesh chord endpoints, even on a subdivided trim.
    # Synthetic vertices inside the chord are not original feature vertices.
    locks = (set(getattr(ctx.seg, "protected_vertices", ())) |
             set(getattr(ctx, "protected_vertices", ())) |
             ctx.tight_ret_corners | ctx.locked_exact_v | ctx.seam_vertices)
    if _exact_ellipse_w23():
        # Protected edges mark sharp dihedral seams (e.g. Cylinder-Plane rims),
        # not individual discretization vertices along a smooth seam curve.
        # Keep every crease endpoint (deg != 2), junction (deg >= 3), and sharp
        # turn (>= 20 deg) locked; release only smooth deg-2 interior vertices.
        prot_adj = defaultdict(set)
        for edges in (ctx.prot_set, getattr(ctx.seg, "protected_edges", ())):
            for a, b in edges:
                if a == b:
                    locks.add(a)
                else:
                    prot_adj[a].add(b)
                    prot_adj[b].add(a)
        if prot_adj:
            xyz = getattr(ctx.seg, "vertices", ctx.verts)
            if xyz is None:
                locks.update(prot_adj)
            else:
                xyz_arr = np.asarray(xyz)
                n_xyz = len(xyz_arr)
                cos_lim = math.cos(math.radians(20))
                for v, nbs in prot_adj.items():
                    if (len(nbs) != 2 or not isinstance(v, (int, np.integer))
                            or not (0 <= v < n_xyz)):
                        locks.add(v)
                        continue
                    a, b = tuple(nbs)
                    if (not isinstance(a, (int, np.integer))
                            or not isinstance(b, (int, np.integer))
                            or not (0 <= a < n_xyz and 0 <= b < n_xyz)):
                        locks.add(v)
                        continue
                    d1 = xyz_arr[v] - xyz_arr[a]
                    d2 = xyz_arr[b] - xyz_arr[v]
                    l1 = float(np.linalg.norm(d1))
                    l2 = float(np.linalg.norm(d2))
                    if not (l1 > 0.0 and l2 > 0.0 and float(d1 @ d2) >= cos_lim * l1 * l2):
                        locks.add(v)
    else:
        for edges in (ctx.prot_set, getattr(ctx.seg, "protected_edges", ())):
            for a, b in edges:
                locks.update((a, b))
    if not locks:
        return set()
    blocked = set()
    mesh_ids = []
    for v in locks:
        if hasattr(v, "IsSame"):
            blocked.add(vertices.FindIndex(v))
        elif v in ctx.v_cache and vertices.Contains(ctx.v_cache[v]):
            blocked.add(vertices.FindIndex(ctx.v_cache[v]))
        else:
            mesh_ids.append(v)
    if mesh_ids:
        xyz = getattr(ctx.seg, "vertices", ctx.verts)
        if xyz is None:
            # No way to prove that a removed vertex is unprotected.
            return set(range(1, len(points) + 1))
        xyz = np.asarray(xyz)
        ids = [v for v in mesh_ids if 0 <= v < len(xyz)]
        if ids:
            # Sewing and junction snapping can replace a vertex and its point.
            tree = cKDTree(points)
            _, nearest = tree.query(xyz[ids])
            blocked.update((nearest + 1).tolist())
    return blocked


def _chains(ctx, faces, kinds=None, owners=None):
    """Walk the global vertex graph, stopping at branches, locks and corners."""
    shape = ctx.final_shape
    vertices = _map(shape, TopAbs_VERTEX)
    points = np.array([BRep_Tool.Pnt_s(TopoDS.Vertex_s(v)).Coord() for v in vertices])
    locked = _locks(ctx, vertices, points)
    if kinds is None:
        kinds = {i: _kind(TopoDS.Face_s(f)) for i, f in enumerate(faces, 1)}
    allowed = {i for i, kind in kinds.items() if kind in _SUPPORTS}
    if owners is None:
        owners = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, owners)
    incident = defaultdict(list)
    ends, pairs = {}, {}
    for i in range(1, owners.Extent() + 1):
        edge = TopoDS.Edge_s(owners.FindKey(i))
        a = vertices.FindIndex(TopExp.FirstVertex_s(edge))
        b = vertices.FindIndex(TopExp.LastVertex_s(edge))
        incident[a].append(i)
        incident[b].append(i)
        if not a or not b or a == b or BRep_Tool.Degenerated_s(edge):
            continue
        adj = owners.FindFromIndex(i)
        if adj.Extent() != 2:
            continue
        # The bound list iterator copies its contents. We know the extent.
        u, v = sorted((faces.FindIndex(adj.First()), faces.FindIndex(adj.Last())))
        if u == v or u not in allowed or v not in allowed:
            continue
        if BRepAdaptor_Curve(edge).GetType() != GeomAbs_Line:
            continue
        ends[i] = a, b
        pairs[i] = u, v

    while pairs:
        seed, pair = pairs.popitem()
        path = list(ends[seed])
        edges = [seed]
        for _ in range(2):
            while path[-1] not in locked and len(incident[path[-1]]) == 2:
                j, k = incident[path[-1]]
                nxt = j if k == edges[-1] else k
                if pairs.get(nxt) != pair:
                    break
                pairs.pop(nxt)
                edges.append(nxt)
                path.append(sum(ends[nxt]) - path[-1])
            path.reverse()
            edges.reverse()
        if len(edges) < 2:
            continue
        pts = points[np.array(path) - 1]
        d = np.diff(pts, axis=0)
        lengths = np.linalg.norm(d, axis=1)
        if np.any(lengths <= 0):
            continue
        d /= lengths[:, None]
        corners = np.flatnonzero((d[:-1] * d[1:]).sum(axis=1) < math.cos(math.radians(20))) + 1
        cuts = [0, *corners, len(edges)]
        if path[0] == path[-1] and len(cuts) == 2:
            cuts.insert(1, len(edges) // 2)
        for start, stop in zip(cuts, cuts[1:]):
            if stop - start < 2 or path[start] == path[stop]:
                continue
            vs = [TopoDS.Vertex_s(vertices.FindKey(v)) for v in path[start:stop+1]]
            es = [TopoDS.Edge_s(owners.FindKey(e)) for e in edges[start:stop]]
            yield pair, vs, es, pts[start:stop+1]


def _intersections(faces, units, points, kinds=None):
    bundles = [getattr(u, "bundle", None) for u in units]
    if all(bundles) and all(f.Location().IsIdentity() for f in faces):
        curves = intersect_analytic_surfaces(*bundles, points)
        if curves:
            yield from curves
            return
    # A retained plane or a standalone OCCT solid need not have a patch unit.
    surfaces = [BRep_Tool.Surface_s(f) for f in faces]
    kinds = kinds or tuple(map(_kind, faces))
    if "Plane" not in kinds:
        # Prefer an elementary solution even when IntSS would trace a spline.
        order = ("Cylinder", "Sphere", "Cone", "Torus")
        args = [getattr(BRepAdaptor_Surface(f, False), kind)()
                for kind, f in sorted(zip(kinds, faces), key=lambda item: order.index(item[0]))]
        result = IntAna_QuadQuadGeo(*args, 1e-9)
        if result.IsDone():
            for cls in _TYPES:
                kind = cls.__name__.removeprefix("Geom_")
                if result.TypeInter().name == "IntAna_" + kind:
                    for i in range(1, result.NbSolutions() + 1):
                        yield cls(getattr(result, kind)(i))
    else:
        inter = GeomAPI_IntSS(*surfaces, 1e-7)
        if inter.IsDone():
            for i in range(1, inter.NbLines() + 1):
                curve = inter.Line(i)
                if isinstance(curve, Geom_TrimmedCurve):
                    curve = curve.BasisCurve()
                if isinstance(curve, _TYPES):
                    yield curve


class _Branch:
    """Reusable projection seeds on one IntSS branch, including both ends."""

    def __init__(self, curve):
        self.curve = curve
        knots = [curve.Knot(i) for i in range(curve.FirstUKnotIndex(),
                                              curve.LastUKnotIndex() + 1)]
        self.params = np.interp(np.arange(8 * (len(knots) - 1) + 1) / 8,
                                np.arange(len(knots)), knots)
        self.tree = cKDTree([curve.Value(t).Coord() for t in self.params])

    def project(self, points, limit):
        # Local Newton steps avoid running an extrema search over hundreds
        # of distant poles per vertex. A missed root can only reject a fit.
        curve = self.curve
        lo, hi = self.params[0], self.params[-1]
        _, indices = self.tree.query(points)
        ts = self.params[indices]
        p, v = gp_Pnt(), gp_Vec()
        worst = 0.
        for i, xyz in enumerate(points):
            target = gp_Pnt(*xyz)
            t = ts[i]
            for _ in range(10):
                curve.D1(t, p, v)
                speed2 = v.SquareMagnitude()
                if speed2 <= 1e-24:
                    return None
                dt = gp_Vec(p, target).Dot(v) / speed2
                t = max(lo, min(hi, t + dt))
                if dt * dt * speed2 < 1e-22:
                    break
            gap = target.Distance(curve.Value(t))
            if not gap <= limit:
                return None
            worst = max(worst, gap)
            ts[i] = t
        if np.all(np.diff(ts) > 0) or np.all(np.diff(ts) < 0):
            return ts, worst


def _branches(faces, cache):
    surfaces = tuple(BRep_Tool.Surface_s(f) for f in faces)
    return _surface_branches(surfaces, cache)


def _surface_branches(surfaces, cache, *, key=None):
    if key is None:
        key = surfaces
    if key not in cache:
        branches = []
        inter = GeomAPI_IntSS(*surfaces, 1e-7)
        if inter.IsDone():
            for i in range(1, inter.NbLines() + 1):
                curve = inter.Line(i)
                if isinstance(curve, Geom_TrimmedCurve):
                    curve = curve.BasisCurve()
                if isinstance(curve, Geom_BSplineCurve):
                    if _wave21():
                        try:
                            branches.append(_Branch(curve))
                        except _fit_errors():
                            continue
                    else:
                        branches.append(_Branch(curve))
        cache[key] = branches
    return cache[key]


def _branch_key(surface):
    # A retry can change the chart frame even on the same fitted support.
    # Reuse only read-only projection seeds. _trim_branch copies its curve.
    dimensions = {
        "Geom_CylindricalSurface": ("Radius",),
        "Geom_SphericalSurface": ("Radius",),
        "Geom_ConicalSurface": ("RefRadius", "SemiAngle"),
        "Geom_ToroidalSurface": ("MajorRadius", "MinorRadius"),
    }.get(type(surface).__name__)
    if not dimensions:
        return surface
    pos = surface.Position()
    return (type(surface), pos.Location().Coord(), pos.Direction().Coord(),
            pos.XDirection().Coord(), pos.YDirection().Coord(),
            tuple(getattr(surface, k)() for k in dimensions))


def trimmed_intersections(surfaces, points, tol, cache):
    """Propose bounded intersection trims before subdivision of a long chain."""
    if (len(points) < 5 or os.getenv("WAVE6_TITAN_FIX_V1", "1") != "1"
            or os.getenv("WAVE6_EXACT_NONCONIC_CURVES", "1") == "0"):
        return []
    try:
        branches = _surface_branches(surfaces, cache, key=tuple(map(_branch_key, surfaces)))
    except _fit_errors():
        return []
    trims = []
    for branch in branches:
        try:
            proj = branch.project(points, min(2e-4, .01 * tol))
            if proj is not None:
                trims.append(_trim_branch(branch.curve, proj[0], points))
        except _fit_errors():
            continue
    return trims


def polynomial_arc(curve, points, precision):
    """Bound a short arc by a smooth non-rational trim, never a rational ellipse."""
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.GeomConvert import GeomConvert_ApproxCurve
    from ..builder import _project_chain_onto_curve

    if (len(points) < 5 or not isinstance(curve, Geom_Ellipse)
            or curve.MinorRadius() < .12 or curve.MajorRadius() > 4.5 * curve.MinorRadius()):
        return None
    try:
        proj = _project_chain_onto_curve(curve, points)
        if proj is None or proj[1] > .04 * precision:
            return None
        ts = proj[0]
        lo, hi = sorted((ts[0], ts[-1]))
        if hi - lo > 2.1:
            return None
        limit = min(.001 * precision, 1e-10 * curve.MinorRadius())
        arc = Geom_TrimmedCurve(curve, lo, hi, True, False)
        fit = GeomConvert_ApproxCurve(arc, limit, GeomAbs_C2, 16, 8)
        if not fit.IsDone() or not fit.MaxError() <= limit:
            return None
        poly = fit.Curve()
        if poly.IsRational() or not poly.IsCN(2):
            return None
        return _trim_branch(poly, ts, points)
    except _fit_errors():
        return None


def _trim_branch(curve, ts, points):
    # Physically discard the rest of the branch. A range alone leaves
    # out-of-trim poles and singularities in exported STEP geometry.
    lo, hi = sorted((float(ts[0]), float(ts[-1])))
    segment = curve.Copy()
    segment.Segment(lo, hi)
    if not segment.IsCN(1):
        raise ValueError("kink")
    tangents = []
    samples = list(np.linspace(lo, hi, 33))
    # Include either side of internal knots even for very short spans.
    for i in range(2, segment.NbKnots()):
        knot = segment.Knot(i)
        samples.extend((math.nextafter(knot, lo), math.nextafter(knot, hi)))
    p, v, acc = gp_Pnt(), gp_Vec(), gp_Vec()
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    for t in sorted(samples):
        segment.D2(t, p, v, acc)
        speed = v.Magnitude()
        if not speed > 1e-6 * length / (hi - lo):
            raise ValueError("cusp")
        curvature = v.Crossed(acc).Magnitude() / speed**3
        if not curvature * length < 8.:
            raise ValueError("curvature_spike")
        tangents.append(v.Normalized().Coord())
    d = np.asarray(tangents)
    if np.any((d[1:] * d[:-1]).sum(axis=1) < math.cos(math.radians(10))):
        raise ValueError("abrupt_turn")
    # A monotone projection alone can jump around the back of a loop.
    for a, b, p, q in zip(ts, ts[1:], points, points[1:]):
        delta = gp_Vec(gp_Pnt(*p), gp_Pnt(*q))
        delta.Normalize()
        if b < a:
            delta.Reverse()
        for t in (a, (a + b) / 2, b):
            if segment.DN(t, 1).Normalized().Dot(delta) < math.cos(math.radians(20)):
                raise ValueError("branch_jump")
    return segment


def _straight(points, limit):
    direction = points[-1] - points[0]
    length = np.linalg.norm(direction)
    if length <= limit:
        return
    direction /= length
    delta = np.diff(points, axis=0)
    if np.any(delta @ direction < math.cos(.01) * np.linalg.norm(delta, axis=1)):
        return
    offsets = np.cross(points - points[0], direction)
    if np.max(np.linalg.norm(offsets, axis=1)) <= limit:
        yield Geom_Line(gp_Pnt(*points[0]), gp_Dir(*direction))


def _pcurve(curve, lo, hi, face, anchor, limit):
    surface = BRep_Tool.Surface_s(face)
    pc = GeomProjLib.Curve2d_s(curve, lo, hi, surface, 1e-9)
    if pc is None:
        raise ValueError("projection")
    if surface.IsUPeriodic() or surface.IsVPeriodic():
        # Match the chart actually used by the old wire, even across 2*pi.
        mid = (lo + hi) / 2
        old = BRep_Tool.CurveOnSurface_s(anchor, face, 0., 0.)
        uv = old.Value(sum(BRep_Tool.Range_s(anchor, face)) / 2)
        q = pc.Value(mid)
        du = surface.UPeriod() if surface.IsUPeriodic() else 0.
        dv = surface.VPeriod() if surface.IsVPeriodic() else 0.
        pc.Translate(gp_Vec2d(round((uv.X() - q.X()) / du) * du if du else 0.,
                             round((uv.Y() - q.Y()) / dv) * dv if dv else 0.))
    error = 0.
    for t in np.linspace(lo, hi, 33):
        uv = pc.Value(t)
        distance = curve.Value(t).Distance(surface.Value(uv.X(), uv.Y()))
        if not distance <= limit:
            raise ValueError("pcurve_error")
        error = max(error, distance)
    return pc, error


def _make_edge(curve, ts, vertices, edges, faces, cap, tolerances=None, *,
               vtol_cap=None, out_vtols=None):
    # Only write to a fresh TEdge. MakeEdge and SameParameter can otherwise
    # raise tolerances on input vertices before a transaction has passed.
    lo, hi = float(ts[0]), float(ts[-1])
    if hi < lo:
        lo, hi = hi, lo
        vertices = vertices[::-1]
    if curve.IsPeriodic() and hi - lo > math.tau / 3:
        raise ValueError("wide_arc")
    first, last = vertices[0], vertices[-1]
    need_vtols = []
    vertex_tols = []
    for vertex, t in ((first, lo), (last, hi)):
        gap = BRep_Tool.Pnt_s(vertex).Distance(curve.Value(t))
        if tolerances is None:
            tolerance = BRep_Tool.Tolerance_s(vertex)
        else:
            if vertex not in tolerances:
                tolerances[vertex] = BRep_Tool.Tolerance_s(vertex)
            tolerance = tolerances[vertex]
        vertex_tols.append(tolerance)
        if not gap <= min(tolerance, cap):
            if vtol_cap is not None and _wave22() and gap <= min(cap, vtol_cap):
                need_vtols.append((vertex, tolerance, gap))
            else:
                raise ValueError("endpoint")
    anchor = edges[int(np.argmin(abs(ts[:-1] + ts[1:] - (lo + hi))))]
    pcs = [_pcurve(curve, lo, hi, f, anchor, cap / 1.5) for f in faces]
    tol = max(1e-7, 1.5 * max(err for pc, err in pcs))
    if tol > cap:
        raise ValueError("edge_tolerance")
    builder = BRep_Builder()
    if need_vtols:
        max_allow = min(cap, vtol_cap)
        promoted = {}
        for v, old_tol, gap in need_vtols:
            req = max(gap * 1.05, tol)
            if req > max_allow:
                raise ValueError("endpoint")
            promoted[v] = (old_tol, req)
        # Validate on throwaway vertex copies so input TVertices stay untouched
        # until the transaction commits in _reshape.
        chk_edge = TopoDS_Edge()
        builder.MakeEdge(chk_edge, curve, tol)
        for v, old_t, ori in ((first, vertex_tols[0], TopAbs_FORWARD),
                              (last, vertex_tols[1], TopAbs_REVERSED)):
            tv = BRepBuilderAPI_MakeVertex(BRep_Tool.Pnt_s(v)).Vertex()
            builder.UpdateVertex(tv, promoted[v][1] if v in promoted else old_t)
            builder.Add(chk_edge, tv.Oriented(ori))
        for face, (pc, _) in zip(faces, pcs):
            builder.UpdateEdge(chk_edge, pc, face, tol)
        builder.Range(chk_edge, lo, hi)
        builder.SameRange(chk_edge, True)
        builder.SameParameter(chk_edge, True)
        if not (BRep_Tool.SameRange_s(chk_edge) and BRep_Tool.SameParameter_s(chk_edge)
                and BRepCheck_Analyzer(chk_edge).IsValid()):
            raise ValueError("edge_check")
        edge = TopoDS_Edge()
        builder.MakeEdge(edge, curve, tol)
        builder.Add(edge, first.Oriented(TopAbs_FORWARD))
        builder.Add(edge, last.Oriented(TopAbs_REVERSED))
        for face, (pc, _) in zip(faces, pcs):
            builder.UpdateEdge(edge, pc, face, tol)
        builder.Range(edge, lo, hi)
        builder.SameRange(edge, True)
        builder.SameParameter(edge, True)
        if not (BRep_Tool.SameRange_s(edge) and BRep_Tool.SameParameter_s(edge)):
            raise ValueError("edge_check")
        if out_vtols is not None:
            for v, (old_tol, req) in promoted.items():
                out_vtols.append((v, old_tol, req))
        return edge
    edge = TopoDS_Edge()
    builder.MakeEdge(edge, curve, tol)
    builder.Add(edge, first.Oriented(TopAbs_FORWARD))
    builder.Add(edge, last.Oriented(TopAbs_REVERSED))
    for face, (pc, _) in zip(faces, pcs):
        builder.UpdateEdge(edge, pc, face, tol)
    builder.Range(edge, lo, hi)
    builder.SameRange(edge, True)
    builder.SameParameter(edge, True)
    if not (BRep_Tool.SameRange_s(edge) and BRep_Tool.SameParameter_s(edge)
            and BRepCheck_Analyzer(edge).IsValid()):
        raise ValueError("edge_check")
    return edge


class ExactCurveCompactPass:
    name = "pass_exact_curve_compact"
    phase = "post_sew"
    category = "sew_finalize"
    version = "2.0.0"
    priority = 104
    target_features = tuple("has_" + k.lower() for k in sorted(_SUPPORTS))

    def guard(self, ctx: V2PassContext) -> bool:
        return (os.environ.get("WAVE6_EXACT_CURVE_COMPACT", "1") != "0"
                and ctx.final_shape is not None)

    def apply(self, ctx: V2PassContext):
        if not self.guard(ctx):
            return {"applied": 0, "notes": "disabled"}
        return _compact(ctx)


@dataclass
class _Change:
    pair: tuple[int, int]
    old: list
    edge: TopoDS_Edge
    prefix: tuple | None = None
    suffix: tuple | None = None
    depth: int = 0
    need_vtols: tuple = ()


def _changes(pair, vs, es, pts, faces, units, tol, cap, failures, cache,
             kinds=None, tolerances=None, *, vtol_cap=None, depth=0):
    from ..builder import _project_chain_onto_curve

    wave22 = _wave22()
    straight = min(5e-5, .0025 * tol)
    curved = min(2e-4, .01 * tol)
    try:
        curves = list(_intersections(faces, units, pts, kinds))
    except _fit_errors():
        failures["intersection"] += 1
        curves = []

    types = kinds or tuple(map(_kind, faces))
    general = cache is not None and ("Plane" not in types or "Torus" in types and all(units))

    def candidates(points):
        lines = None
        if kinds and len(points) > 2:
            # The middle point alone can disprove the line-offset bound.
            # Near the bound retain the full normalized test.
            d = points[-1] - points[0]
            mid = points[len(points) // 2] - points[0]
            x, y, z = mid
            u, v, w = d
            if math.hypot(y*w-z*v, z*u-x*w, x*v-y*u) > (
                    straight + 1e-12 * math.hypot(x, y, z)) * math.hypot(u, v, w):
                lines = []
        for curve in curves:
            if isinstance(curve, Geom_Line):
                if lines is None:
                    lines = list(_straight(points, straight))
                if not lines:
                    continue
            yield curve
        if general:
            try:
                yield from _branches(faces, cache)
            except _fit_errors():
                failures["IntSS"] += 1
        yield from (lines if lines is not None else _straight(points, straight))

    def fit(a, b):
        if b - a < 2:
            return
        points = pts[a:b+1]
        for curve in candidates(points):
            line = isinstance(curve, Geom_Line)
            out_vtols = []
            try:
                branch = isinstance(curve, _Branch)
                proj = (curve.project(points, curved) if branch
                        else _project_chain_onto_curve(curve, points))
                if proj is None or proj[1] > (straight if line else curved):
                    continue
                ts = proj[0]
                if branch:
                    curve = _trim_branch(curve.curve, ts, points)
                if isinstance(curve, Geom_Hyperbola) and max(abs(ts[0]), abs(ts[-1])) > 4:
                    continue
                limit = min(cap, 1.5 * (straight if line else curved))
                edge = _make_edge(curve, ts, vs[a:b+1], es[a:b], faces, limit, tolerances,
                                  vtol_cap=vtol_cap, out_vtols=out_vtols)
            except _fit_errors() as exc:
                failures[str(exc)[:30]] += 1
                continue
            # ReShape propagates the orientation of the replaced edge to
            # both wires. Match its intrinsic (FORWARD) sense here.
            if (ts[0] < ts[-1]) != TopExp.FirstVertex_s(es[a]).IsSame(vs[a]):
                edge = TopoDS.Edge_s(edge.Reversed())
            prefix = suffix = None
            if not line and b - a > 2 and (not branch or wave22):
                # Preserve an exact shorter alternative for a tight area budget.
                m = a + (b - a + 1) // 2
                prefix = (pair, vs[a:m+1], es[a:m], pts[a:m+1], faces, units, tol, cap)
                if wave22 and b - m >= 2:
                    suffix = (pair, vs[m:b+1], es[m:b], pts[m:b+1], faces, units, tol, cap)
            yield _Change(pair, es[a:b], edge, prefix, suffix, depth, tuple(out_vtols))
            return
        if b - a >= 3:
            # Favor even subchains to avoid stranding a single chord.
            m = a + (2 * ((b - a + 2) // 4) if b - a >= 4 else 2)
            yield from fit(a, m)
            yield from fit(m, b)

    yield from fit(0, len(es))


def _replace(original, changes):
    op = BRepTools_ReShape()
    for change in changes:
        op.Replace(change.old[0].Oriented(TopAbs_FORWARD), change.edge)
        for edge in change.old[1:]:
            op.Remove(edge)
    return op.Apply(original), op


def _area_ok(face, new, original_area=None):
    area = _area(face) if original_area is None else original_area
    return math.isclose(area, _area(new), rel_tol=1e-5, abs_tol=1e-5)


def _filter_areas(faces, changes, failures, *, check_faces=False, areas=None,
                  cache=None, vtol_cap=None):
    # Reject locally before running any costly whole-solid checks. Bisection
    # on a single face also handles several individually small, additive
    # changes to its area. Check again after all incident faces have voted.
    wave22 = _wave22()
    by_face = defaultdict(list)
    for n, change in enumerate(changes):
        for i in change.pair:
            by_face[i].append(n)
    rejected = set()
    pending = deque(by_face)
    queued = set(pending)
    votes = {} if _fast_verify() else None
    if areas is None:
        areas = {}

    def _face_valid(shape, items):
        if not check_faces:
            return True
        bumped = []
        setter = None
        if wave22:
            seen = {}
            for c in items:
                for v, old_tol, req in c.need_vtols:
                    if req > seen.get(v, 0.0):
                        seen[v] = req
            if seen:
                setter = ShapeFix_ShapeTolerance()
                for v, req in seen.items():
                    cur = BRep_Tool.Tolerance_s(v)
                    if req > cur:
                        bumped.append((v, cur))
                        setter.SetTolerance(v, req, TopAbs_VERTEX)
        try:
            return BRepCheck_Analyzer(shape).IsValid()
        finally:
            if setter is not None:
                for v, cur in bumped:
                    setter.SetTolerance(v, cur, TopAbs_VERTEX)

    def accept(batch):
        trial = [changes[k] for k in kept + batch]
        new, _ = _replace(face, trial)
        if _area_ok(face, TopoDS.Face_s(new), areas[i]) and _face_valid(new, trial):
            kept.extend(batch)
        elif len(batch) > 1 and (_wave21() or len(batch) * 32 > len(indices)):
            mid = len(batch) // 2
            accept(batch[:mid])
            accept(batch[mid:])
        else:
            # Removing a compensating delta may invalidate the other face's
            # earlier vote. Revisit only dirty neighbors, until stable.
            for k in batch:
                change = changes[k]
                for j in change.pair:
                    if j != i and j not in queued:
                        pending.append(j)
                        queued.add(j)
                if len(batch) == 1:
                    if change.prefix is not None and (not wave22 or change.depth < 2):
                        sub_cache = cache if wave22 else None
                        sub_vtol = vtol_cap if wave22 else None
                        shorter = next(_changes(*change.prefix, failures, sub_cache,
                                                vtol_cap=sub_vtol, depth=change.depth + 1), None)
                        if shorter is not None:
                            changes[k] = shorter
                            accept(batch)
                            if k not in rejected:
                                continue
                    if wave22 and change.suffix is not None and change.depth < 2:
                        # Only recover suffix if prefix itself could not fit the area budget.
                        rejected.discard(k)
                        shorter_s = next(_changes(*change.suffix, failures, cache,
                                                  vtol_cap=vtol_cap, depth=change.depth + 1), None)
                        if shorter_s is not None:
                            changes[k] = shorter_s
                            accept(batch)
                            if k not in rejected:
                                continue
                rejected.add(k)

    while pending:
        i = pending.popleft()
        queued.remove(i)
        indices = by_face[i]
        face = TopoDS.Face_s(faces.FindKey(i))
        kept = []
        batch = [k for k in indices if k not in rejected]
        if batch:
            # A neighbor may have queued us before our first vote, or changed
            # another trim. Reuse only the identical ordered edge replacements,
            # including any shorter prefix selected during bisection.
            if votes is not None and i in votes:
                previous = votes[i]
                if len(previous) == len(batch) and all(
                        old is changes[k] for old, k in zip(previous, batch)):
                    continue
            if i not in areas:
                areas[i] = _area(face)
            accept(batch)
            if votes is not None:
                votes[i] = tuple(changes[k] for k in kept)
    return [c for n, c in enumerate(changes) if n not in rejected]


def _reshape(original, faces, changes, before):
    candidate, op = _replace(original, changes)
    for i in {i for c in changes for i in c.pair}:
        face = TopoDS.Face_s(faces.FindKey(i))
        new = TopoDS.Face_s(op.Value(face))
        if (_support(face) != _support(new)
                or not face.Location().IsEqual(new.Location())
                or face.Orientation() != new.Orientation()):
            raise ValueError("support")
        if not _area_ok(face, new, before.face_areas.get(i)):
            raise ValueError("face_area")
    after = _audit(candidate)
    if (after.kinds != before.kinds or after.closed != before.closed
            or after.shells != before.shells):
        raise ValueError("topology")
    if not before.volume > 0 or not math.isclose(before.volume, after.volume, rel_tol=1e-4):
        raise ValueError("volume")
    if any(new > old for old, new in zip(before.tolerances, after.tolerances)):
        raise ValueError("tolerance")
    return candidate, op, after


def _compact(ctx):
    vars(ctx).pop("_postsew_input", None)
    original = ctx.final_shape
    proof = vars(ctx).pop("_sewn_valid", None)
    checked = None
    if (_fast_verify() and proof is not None and proof[0] is original
            and proof[1].IsEqual(original) and proof[2] == len(ctx.pass_trace)):
        checked = (original, proof[3])
    faces = _map(original, TopAbs_FACE)
    ids = list(_ownership(ctx, faces))
    units = {i: u for i, (u, _) in zip(ids, ctx.analytic_faces) if i}
    tol = ctx.cfg.tolerance_mm
    failures = Counter()
    cache = {} if os.environ.get("WAVE6_EXACT_NONCONIC_CURVES", "1") != "0" else None
    changes = []
    before = None
    fast = _fast_cache()
    kinds = {i: _kind(TopoDS.Face_s(f)) for i, f in enumerate(faces, 1)} if fast else None
    tolerances = {} if fast else None
    owners = None
    if fast:
        owners = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(original, TopAbs_EDGE, TopAbs_FACE, owners)
    vtol_cap = None
    for pair, vs, es, pts in _chains(ctx, faces, kinds, owners):
        if before is None:
            before = (_audit(original, faces=faces, owners=owners, types=kinds, checked=checked)
                      if fast else _audit(original))
            if _wave22():
                vtol_cap = min(before.tolerances[1], before.tolerances[2])
        cap = min(5e-4, .025 * tol, before.tolerances[1])
        adjacent = [TopoDS.Face_s(faces.FindKey(i)) for i in pair]
        patches = [units.get(i) for i in pair]
        types = tuple(kinds[i] for i in pair) if fast else None
        changes.extend(_changes(pair, vs, es, pts, adjacent, patches, tol, cap, failures,
                                cache, types, tolerances, vtol_cap=vtol_cap))
    if not changes:
        return {"applied": 0, "notes": f"no eligible trims, skipped={dict(failures)}"}

    areas = before.face_areas if fast else None
    accepted = []
    accepted_vtols: dict = {}
    orig_vtols: dict = {}
    tol_setter = ShapeFix_ShapeTolerance()
    result = baseline = index = samples = mesh = None
    attempts = 0
    rejected = Counter()

    def _apply_vtols(items):
        trial = dict(accepted_vtols)
        for c in items:
            for v, old_tol, req in c.need_vtols:
                if v not in orig_vtols:
                    orig_vtols[v] = old_tol
                if req > trial.get(v, 0.0):
                    trial[v] = req
        for v, req in trial.items():
            if req > BRep_Tool.Tolerance_s(v):
                tol_setter.SetTolerance(v, req, TopAbs_VERTEX)
        return trial

    def _restore_vtols(trial):
        for v in trial:
            target = accepted_vtols.get(v, orig_vtols[v])
            if abs(BRep_Tool.Tolerance_s(v) - target) > 0.0:
                tol_setter.SetTolerance(v, target, TopAbs_VERTEX)

    def attempt(batch):
        nonlocal result, baseline, index, samples, mesh, attempts, accepted_vtols
        # Replay from the original, including previously accepted batches.
        # Bound the number of whole-solid audits on pathological inputs.
        if attempts >= 6:
            rejected["retry_limit"] += len(batch)
            return
        attempts += 1
        trial_vtols = _apply_vtols(batch) if _wave22() else {}
        try:
            candidate, op, after = _reshape(original, faces, accepted + batch, before)
            if baseline is None:
                mesh, index, samples = _source_data(ctx)
                baseline = _deviation(ctx, original, mesh, index, samples)
            dev = _deviation(ctx, candidate, mesh, index, samples)
            if any(new > min(tol, old + .05 * tol) for old, new in zip(baseline, dev)):
                raise ValueError("deviation_growth")
        except ((ValueError, RuntimeError) + _OCCT_ERRORS if _wave21() else (ValueError, RuntimeError)) as exc:
            if trial_vtols:
                _restore_vtols(trial_vtols)
            failures[str(exc)[:30]] += 1
            # A single invalid wire can exhaust the global retry limit and
            # strand unrelated chains. Isolate failures on incident faces,
            # then replay survivors through the full solid and distance gates.
            if (attempts == 1 and str(exc) == "brepcheck" and len(batch) > 1
                    and os.environ.get("WAVE6_EXACT_LOCAL_RETRY", "1") != "0"):
                local = _filter_areas(faces, list(batch), failures, check_faces=True,
                                      areas=areas, cache=cache, vtol_cap=vtol_cap)
                if len(local) < len(batch) or any(a is not b for a, b in zip(local, batch)):
                    rejected["local_check"] += len(batch) - len(local)
                    if local:
                        attempt(local)
                    return
            if len(batch) > 1 and attempts < 6:
                mid = len(batch) // 2
                attempt(batch[:mid])
                attempt(batch[mid:])
            else:
                rejected[str(exc)[:40]] += len(batch)
            return
        accepted.extend(batch)
        accepted_vtols = trial_vtols
        result = candidate, op, dev, after

    selected = _filter_areas(faces, changes, failures, areas=areas, cache=cache, vtol_cap=vtol_cap)
    if len(selected) < len(changes):
        rejected["area"] = len(changes) - len(selected)
    if selected:
        attempt(selected)
    if result is not None:
        candidate, op, dev, after = result
        updated = [(unit, TopoDS.Face_s(op.Value(faces.FindKey(i))) if i else face)
                   for i, (unit, face) in zip(ids, ctx.analytic_faces)]
        ctx.analytic_faces = updated
        ctx.final_shape = candidate
        ctx.verified_step = None
        ctx.verified_deviation = dev
        _remember(ctx, after, dev, (mesh, index, samples))
    removed = sum(len(c.old) - 1 for c in accepted)
    counts = Counter(BRepAdaptor_Curve(c.edge).GetType().name.removeprefix("GeomAbs_")
                     for c in accepted)
    vtol_bumped = len(accepted_vtols)
    extra = f", vtols={vtol_bumped}" if vtol_bumped else ""
    return {"applied": len(accepted), "rolled_back": len(changes) - len(accepted),
            "notes": f"removed={removed}, curves={dict(counts)}{extra}, rejected={dict(rejected)}, "
                     f"attempts={attempts}, skipped={dict(failures)}"}
