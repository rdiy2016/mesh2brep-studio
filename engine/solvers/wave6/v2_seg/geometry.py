"""Exact analytic primitive evaluation and fast vectorized IRLS/LM fitters.

Supports: ``plane``, ``sphere``, ``cylinder``, ``cone``, ``torus``, and
``elliptic_extrusion``. All fitters are SO(3)+translation invariant and use
exact analytic Jacobians for sub-millisecond Levenberg-Marquardt refinement.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math
from typing import Any

import numpy as np
from scipy.linalg.lapack import dgesv
from scipy.optimize import least_squares

try:
    from . import _fit_kernels as _native
except ImportError:
    _native = None


# Bypass the general rank/residual conversion for the real, single-RHS
# design matrices used here. Use precisely the NumPy gufunc and cutoff
# of lstsq, with public API fallback for other builds and failure handling.
_lstsq_kernel = getattr(getattr(np.linalg, "_umath_linalg", None), "lstsq", None)


def _solve_design(a, b):
    if (_native is not None and _lstsq_kernel is not None
            and a.dtype == b.dtype == np.float64 and len(a)):
        tol = 2.220446049250313e-16 * max(a.shape)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
            x = _lstsq_kernel(a, b[:, None], tol)[0][:, 0]
        if np.isfinite(x).all():
            return x
    return np.linalg.lstsq(a, b, rcond=None)[0]


def _twice_median(values):
    if values.dtype != np.float64 or not len(values):
        return 2. * float(np.median(values))
    lo, hi = (len(values)-1)//2, len(values)//2
    a = values.copy()
    a.partition((lo, hi))
    return float(a[lo] + a[hi])


def _lm_model(k, pts, pw):
    if _native is not None and pts.dtype == pw.dtype == np.float64:
        return _native.Model(k, pts)
    return None


# 7-point triangle sampling barycentric coordinates:
# 3 vertices + 3 edge midpoints + centroid
_BARY_7 = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    ],
    dtype=np.float64,
)
# Quadrature weights summing to 1.0 (exact for quadratics on a triangle)
_QUAD_W7 = np.array(
    [1.0 / 20.0, 1.0 / 20.0, 1.0 / 20.0, 2.0 / 15.0, 2.0 / 15.0, 2.0 / 15.0, 9.0 / 20.0],
    dtype=np.float64,
)

# BIC/MDL complexity rank (DOF) for primitive selection preference
PRIMITIVE_DOF: dict[str, int] = {
    "plane": 3,
    "sphere": 4,
    "cylinder": 5,
    "cone": 6,
    "torus": 7,
    "elliptic_extrusion": 7,
    "retained_facet": 999,
}


@dataclass
class FitResult:
    """Result of fitting and evaluating an analytic primitive on a set of triangles."""

    kind: str
    params: dict[str, Any]
    max_vertex_error_mm: float
    max_interior_error_mm: float
    rms_error_mm: float
    max_normal_error_deg: float
    p95_normal_error_deg: float
    mean_normal_error_deg: float
    area_mm2: float
    face_count: int


def _normalize(v: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    n = math.sqrt(x * x + y * y + z * z)
    if n < eps:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    inv = 1.0 / n
    return np.array([x * inv, y * inv, z * inv], dtype=np.float64)


def _orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic orthonormal (u, v, a) via zero-overhead scalar math."""
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-15:
        return (
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
    inv = 1.0 / n
    ax *= inv
    ay *= inv
    az *= inv
    # Cross a with (1, 0, 0) or (0, 1, 0)
    if abs(ax) <= 0.9:
        ux, uy, uz = 0.0, az, -ay
    else:
        ux, uy, uz = -az, 0.0, ax
    un = 1.0 / math.sqrt(ux * ux + uy * uy + uz * uz)
    ux *= un
    uy *= un
    uz *= un
    # v = a x u
    vx = ay * uz - az * uy
    vy = az * ux - ax * uz
    vz = ax * uy - ay * ux
    vn = 1.0 / math.sqrt(vx * vx + vy * vy + vz * vz)
    return (
        np.array([ux, uy, uz], dtype=np.float64),
        np.array([vx * vn, vy * vn, vz * vn], dtype=np.float64),
        np.array([ax, ay, az], dtype=np.float64),
    )


def _row_norm3(arr: np.ndarray) -> np.ndarray:
    if _native is not None and arr.dtype == np.float64:
        return _native.norm3(arr)
    if len(arr) <= 96:
        return np.sqrt((arr * arr).sum(axis=1))
    return np.sqrt(arr[:, 0] * arr[:, 0] + arr[:, 1] * arr[:, 1] + arr[:, 2] * arr[:, 2])


def _solve_damped(H: np.ndarray, g: np.ndarray, lam: float) -> np.ndarray | None:
    Hd = H.copy()
    k = Hd.shape[0]
    for i in range(k):
        d = Hd[i, i]
        Hd[i, i] = d + lam * (d if d > 1e-6 else 1e-6)
    # Call the same pivoted LAPACK solver directly for these tiny systems.
    # The caller retains H and g across rejected trials.
    if Hd.dtype == g.dtype == np.float64 and g.ndim == 1:
        _, _, step, info = dgesv(Hd, g)
        return -step if info == 0 else None
    try:
        return -np.linalg.solve(Hd, g)
    except np.linalg.LinAlgError:
        return None


def _outside_vertex_limit(kind, params, triangle, limit):
    return (_native is not None and triangle.dtype == np.float64
            and _native.exceeds_vertex_limit(kind, params, triangle, limit))


def _triangle_sample_points(triangles: np.ndarray) -> np.ndarray:
    """Return (K, 7, 3) sample points for K triangles (3 verts + 3 mids + centroid)."""
    if _native is not None and triangles.dtype == np.float64:
        return _native.samples(triangles)
    # Evaluate only the nonzero terms, in the original summation order.
    if len(triangles) < 48:
        return np.einsum("sb,kbd->ksd", _BARY_7, triangles)
    out = np.empty((len(triangles), 7, 3), dtype=np.result_type(triangles, _BARY_7))
    out[:, :3] = triangles
    a, b, c = (out[:, i] for i in range(3))
    out[:, 3] = .5 * a + .5 * b
    out[:, 4] = .5 * b + .5 * c
    out[:, 5] = .5 * a + .5 * c
    third = 1.0 / 3.0
    out[:, 6] = a * third + b * third + c * third
    return out


def _triangle_geometry(
    triangles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (centroids (K,3), unit_normals (K,3), areas (K,))."""
    v0 = triangles[:, 0]
    v1 = triangles[:, 1]
    v2 = triangles[:, 2]
    centroids = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = _row_norm3(cross)
    areas = 0.5 * dbl_area
    normals = cross / np.where(dbl_area[:, None] > 1e-15, dbl_area[:, None], 1.0)
    return centroids, normals, areas


# ---------------------------------------------------------------------------
# Exact point-to-primitive signed distances and outward unit normals
# ---------------------------------------------------------------------------


def _ellipse_2d_closest(x: np.ndarray, y: np.ndarray, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact closest point on 2D ellipse (x/a)^2 + (y/b)^2 = 1 (a >= b > 0)."""
    sx = np.where(x < 0.0, -1.0, 1.0)
    sy = np.where(y < 0.0, -1.0, 1.0)
    px = np.abs(x)
    py = np.abs(y)

    # Initial angle estimate
    t = np.arctan2(a * py, b * px)
    # 6 Newton iterations on f(t) = (a^2 - b^2) cos(t) sin(t) - a px sin(t) + b py cos(t) = 0
    c2 = a * a - b * b
    for _ in range(7):
        ct = np.cos(t)
        st = np.sin(t)
        ex = a * ct
        ey = b * st
        # Derivative of squared distance wrt t (divided by 2)
        f = (ex - px) * (-a * st) + (ey - py) * (b * ct)
        df = a * a * st * st + b * b * ct * ct - (ex - px) * a * ct - (ey - py) * b * st
        df = np.where(np.abs(df) > 1e-14, df, 1e-14)
        t = np.clip(t - f / df, 0.0, 0.5 * np.pi)

    cx = a * np.cos(t)
    cy = b * np.sin(t)
    # Handle near-center points on major axis (evolute cusp)
    # Compare against exact (0, b) and (a, 0) endpoints
    d_opt = (cx - px) ** 2 + (cy - py) ** 2
    d_x = (a - px) ** 2 + py ** 2
    d_y = px ** 2 + (b - py) ** 2
    use_x = d_x < d_opt
    cx = np.where(use_x, a, cx)
    cy = np.where(use_x, 0.0, cy)
    d_opt = np.minimum(d_opt, d_x)
    use_y = d_y < d_opt
    cx = np.where(use_y, 0.0, cx)
    cy = np.where(use_y, b, cy)

    return sx * cx, sy * cy


def signed_distance_points(kind: str, params: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """Exact signed distance from points (..., 3) to an analytic surface.

    Positive means on the outward-normal side of the surface.
    """
    pts = np.asarray(points, dtype=np.float64)
    orig_shape = pts.shape[:-1]
    p = pts.reshape(-1, 3)

    if kind == "plane":
        o = np.asarray(params["origin"], dtype=np.float64)
        n = np.asarray(params["normal"], dtype=np.float64)
        d = (p - o) @ n
    elif kind == "sphere":
        c = np.asarray(params["center"], dtype=np.float64)
        r = float(params["radius"])
        s = 1.0 if bool(params["outward"]) else -1.0
        d = s * (_row_norm3(p - c) - r)
    elif kind == "cylinder":
        o = np.asarray(params["origin"], dtype=np.float64)
        a = np.asarray(params["axis"], dtype=np.float64)
        r = float(params["radius"])
        s = 1.0 if bool(params["outward"]) else -1.0
        q = p - o
        z = q @ a
        perp = q - z[:, None] * a[None, :]
        d = s * (_row_norm3(perp) - r)
    elif kind == "cone":
        apex = np.asarray(params["apex"], dtype=np.float64)
        a = np.asarray(params["axis"], dtype=np.float64)
        alpha = float(params["half_angle"])
        s = 1.0 if bool(params["outward"]) else -1.0
        q = p - apex
        z = q @ a
        perp = q - z[:, None] * a[None, :]
        rho = _row_norm3(perp)
        ca = np.cos(alpha)
        sa = np.sin(alpha)
        proj = z * ca + rho * sa
        d_side = rho * ca - z * sa
        d_apex = _row_norm3(q)
        d_raw = np.where(proj >= 0.0, d_side, np.where(d_side >= 0.0, d_apex, -d_apex))
        d = s * d_raw
    elif kind == "torus":
        c = np.asarray(params["center"], dtype=np.float64)
        a = np.asarray(params["axis"], dtype=np.float64)
        R = float(params["major_radius"])
        r = float(params["minor_radius"])
        s = 1.0 if bool(params["outward"]) else -1.0
        q = p - c
        z = q @ a
        perp = q - z[:, None] * a[None, :]
        rho = _row_norm3(perp)
        d = s * (np.hypot(rho - R, z) - r)
    elif kind == "elliptic_extrusion":
        o = np.asarray(params["origin"], dtype=np.float64)
        a_axis = np.asarray(params["axis"], dtype=np.float64)
        u = np.asarray(params["major_dir"], dtype=np.float64)
        v = np.cross(a_axis, u)
        ra = float(params["major_radius"])
        rb = float(params["minor_radius"])
        s = 1.0 if bool(params["outward"]) else -1.0
        q = p - o
        x = q @ u
        y = q @ v
        cx, cy = _ellipse_2d_closest(x, y, ra, rb)
        dist = np.hypot(x - cx, y - cy)
        inside = (x / ra) ** 2 + (y / rb) ** 2 < 1.0
        d = s * np.where(inside, -dist, dist)
    else:
        raise ValueError(f"Unsupported analytic kind: {kind!r}")

    return d.reshape(orig_shape)


def surface_normals(kind: str, params: dict[str, Any], points: np.ndarray) -> np.ndarray:
    """Exact analytic outward unit normal evaluated at points (..., 3)."""
    pts = np.asarray(points, dtype=np.float64)
    orig_shape = pts.shape
    p = pts.reshape(-1, 3)

    if kind == "plane":
        n = np.asarray(params["normal"], dtype=np.float64)
        out = np.broadcast_to(n[None, :], p.shape).copy()
    elif kind == "sphere":
        c = np.asarray(params["center"], dtype=np.float64)
        s = 1.0 if bool(params["outward"]) else -1.0
        d = p - c
        ln = _row_norm3(d)[:, None]
        out = s * d / np.where(ln > 1e-12, ln, 1.0)
    elif kind == "cylinder":
        o = np.asarray(params["origin"], dtype=np.float64)
        a = np.asarray(params["axis"], dtype=np.float64)
        s = 1.0 if bool(params["outward"]) else -1.0
        q = p - o
        perp = q - (q @ a)[:, None] * a[None, :]
        ln = _row_norm3(perp)[:, None]
        out = s * perp / np.where(ln > 1e-12, ln, 1.0)
    elif kind == "cone":
        apex = np.asarray(params["apex"], dtype=np.float64)
        a = np.asarray(params["axis"], dtype=np.float64)
        alpha = float(params["half_angle"])
        s = 1.0 if bool(params["outward"]) else -1.0
        q = p - apex
        perp = q - (q @ a)[:, None] * a[None, :]
        ln = _row_norm3(perp)[:, None]
        er = perp / np.where(ln > 1e-12, ln, 1.0)
        out = s * (np.cos(alpha) * er - np.sin(alpha) * a[None, :])
    elif kind == "torus":
        c = np.asarray(params["center"], dtype=np.float64)
        a = np.asarray(params["axis"], dtype=np.float64)
        R = float(params["major_radius"])
        s = 1.0 if bool(params["outward"]) else -1.0
        q = p - c
        z = q @ a
        perp = q - z[:, None] * a[None, :]
        rho = _row_norm3(perp)[:, None]
        er = perp / np.where(rho > 1e-12, rho, 1.0)
        c_spine = c[None, :] + R * er
        diff = p - c_spine
        ln = _row_norm3(diff)[:, None]
        out = s * diff / np.where(ln > 1e-12, ln, 1.0)
    elif kind == "elliptic_extrusion":
        o = np.asarray(params["origin"], dtype=np.float64)
        a_axis = np.asarray(params["axis"], dtype=np.float64)
        u = np.asarray(params["major_dir"], dtype=np.float64)
        v = np.cross(a_axis, u)
        ra = float(params["major_radius"])
        rb = float(params["minor_radius"])
        s = 1.0 if bool(params["outward"]) else -1.0
        q = p - o
        x = q @ u
        y = q @ v
        cx, cy = _ellipse_2d_closest(x, y, ra, rb)
        nx = cx / (ra * ra)
        ny = cy / (rb * rb)
        ln = np.hypot(nx, ny)
        nx = nx / np.where(ln > 1e-12, ln, 1.0)
        ny = ny / np.where(ln > 1e-12, ln, 1.0)
        out = s * (nx[:, None] * u[None, :] + ny[:, None] * v[None, :])
    else:
        raise ValueError(f"Unsupported analytic kind: {kind!r}")

    return out.reshape(orig_shape)


def per_face_errors(
    kind: str,
    params: dict[str, Any],
    triangles: np.ndarray,
    face_normals: np.ndarray | None = None,
    face_centroids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-triangle (max_vertex_err, max_interior_err, normal_err_deg)."""
    if (_native is not None and hasattr(_native, "metrics") and len(triangles)
            and face_normals is not None and face_centroids is not None
            and triangles.dtype == face_normals.dtype == face_centroids.dtype == np.float64
            and kind in ("plane", "sphere", "cylinder", "cone", "torus")):
        return _native.metrics(kind, params, triangles, face_normals, face_centroids,
                               None, None, None)
    if kind == "plane":
        # Linear function attains extremum at vertices -> 3 pts exact!
        d_verts = np.abs(signed_distance_points("plane", params, triangles))
        max_v = d_verts.max(axis=1)
        max_i = max_v
    else:
        pts7 = _triangle_sample_points(triangles)
        d7 = np.abs(signed_distance_points(kind, params, pts7))
        max_v = d7[:, :3].max(axis=1)
        max_i = d7.max(axis=1)

    if face_centroids is None or face_normals is None:
        c, n, _ = _triangle_geometry(triangles)
        if face_centroids is None:
            face_centroids = c
        if face_normals is None:
            face_normals = n

    if kind == "plane":
        dots = np.einsum("ij,j->i", face_normals, np.asarray(params["normal"], dtype=np.float64))
    else:
        sn = surface_normals(kind, params, face_centroids)
        dots = np.einsum("ij,ij->i", face_normals, sn)
    np.clip(dots, -1., 1., out=dots)
    n_err = np.degrees(np.arccos(dots))
    return max_v, max_i, n_err


def _normal_p95(values: np.ndarray) -> float:
    """Scalar linear percentile for finite float64 normal errors."""
    if not len(values):
        return 0.0
    if values.dtype != np.float64 or not np.isfinite(values).all():
        return float(np.percentile(values, 95.0))
    pos = .95 * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    pair = np.sort(values) if len(values) <= 32 else np.partition(values, (lo, hi))
    a, b = float(pair[lo]), float(pair[hi])
    w = pos - lo
    return a + (b - a) * w if w < .5 else b - (b - a) * (1.0 - w)


def evaluate_primitive(
    kind: str,
    params: dict[str, Any],
    triangles: np.ndarray,
    face_normals: np.ndarray | None = None,
    face_centroids: np.ndarray | None = None,
    face_areas: np.ndarray | None = None,
) -> FitResult:
    """Compute exact vertex, 7-point interior, RMS, and normal errors."""
    if face_centroids is None or face_normals is None or face_areas is None:
        c, n, a = _triangle_geometry(triangles)
        if face_centroids is None:
            face_centroids = c
        if face_normals is None:
            face_normals = n
        if face_areas is None:
            face_areas = a

    if (_native is not None and hasattr(_native, "metrics") and len(triangles)
            and triangles.dtype == face_normals.dtype == face_centroids.dtype == face_areas.dtype == np.float64
            and kind in ("plane", "sphere", "cylinder", "cone", "torus")):
        return _native.metrics(kind, params, triangles, face_normals, face_centroids,
                               face_areas, _QUAD_W7, FitResult)
    pts7 = _triangle_sample_points(triangles)
    d7 = np.abs(signed_distance_points(kind, params, pts7))
    max_v = float(d7[:, :3].max()) if len(d7) else 0.0
    max_i = float(d7.max()) if len(d7) else 0.0

    area_sum = float(face_areas.sum())
    if area_sum > 0.0:
        tri_ms = (d7 * d7) @ _QUAD_W7
        rms = float(np.sqrt((face_areas * tri_ms).sum() / area_sum))
    else:
        rms = float(np.sqrt(np.mean(d7 * d7))) if len(d7) else 0.0

    if kind == "plane":
        dots = np.einsum("ij,j->i", face_normals, np.asarray(params["normal"], dtype=np.float64))
    else:
        sn = surface_normals(kind, params, face_centroids)
        dots = np.einsum("ij,ij->i", face_normals, sn)
    np.clip(dots, -1., 1., out=dots)
    n_err = np.degrees(np.arccos(dots))

    # Ignore needle slivers whose normal is dominated by float32 vertex rounding
    # (while ALWAYS strictly checking all 3 vertices + 7 interior points above!)
    if _native is not None and triangles.dtype == face_areas.dtype == np.float64:
        valid_mask = _native.valid_normals(triangles, face_areas, area_sum)
    else:
        valid_mask = _normal_sample_mask(triangles, face_areas)
    n_valid = n_err[valid_mask]
    a_valid = face_areas[valid_mask]
    max_n = float(n_valid.max()) if len(n_valid) else 0.0
    p95_n = _normal_p95(n_valid)
    valid_area = a_valid.sum()
    mean_n = (
        float((a_valid * n_valid).sum() / valid_area)
        if valid_area > 0
        else float(np.mean(n_valid))
    )

    return FitResult(
        kind=kind,
        params=params,
        max_vertex_error_mm=max_v,
        max_interior_error_mm=max_i,
        rms_error_mm=rms,
        max_normal_error_deg=max_n,
        p95_normal_error_deg=p95_n,
        mean_normal_error_deg=mean_n,
        area_mm2=area_sum,
        face_count=len(triangles),
    )


# ---------------------------------------------------------------------------
# Fast vectorized analytic fitters with IRLS outlier resistance
# ---------------------------------------------------------------------------


def _huber_weights(residuals: np.ndarray, scale: float) -> np.ndarray:
    s = max(scale, 1e-6)
    a = np.abs(residuals)
    return np.where(a <= s, 1.0, s / np.maximum(a, s))


def _tukey_weights(residuals: np.ndarray, cutoff: float) -> np.ndarray:
    c = max(cutoff, 1e-6)
    u = np.abs(residuals) / c
    w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
    # Never collapse all weights to zero
    if float(w.sum()) < 1e-12:
        return _huber_weights(residuals, c * 0.5)
    return w


def _build_fit_samples(
    triangles: np.ndarray,
    face_areas: np.ndarray,
    face_weights: np.ndarray | None = None,
    max_tris: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsample triangles deterministically and return area-weighted vertices.

    Using triangle vertices (weighted by A_tri / 3) recovers the exact CAD
    analytic surface with zero chordal-sagitta bias (since STL vertices lie on
    the true CAD surface while triangle centroids sag inward on curved shells).
    Returns (pts (S, 3), weights (S,), tri_idx_of_pts (S,)).
    """
    k = len(triangles)
    w_tri = face_areas
    if face_weights is not None:
        w_tri = w_tri * face_weights
    w_tri = np.maximum(w_tri, 1e-12)

    if k > max_tris:
        # Deterministic pose- & shuffle-invariant stride by radial distance from centroid
        c = triangles.mean(axis=1)
        c_bar = np.average(c, axis=0, weights=w_tri)
        r = _row_norm3(c - c_bar)
        order = np.argsort(r, kind="mergesort")
        idx = order[np.linspace(0, k - 1, max_tris, dtype=np.int32)]
        tris = triangles[idx]
        wt = w_tri[idx]
    else:
        idx = np.arange(k, dtype=np.int32)
        tris = triangles
        wt = w_tri

    pts = tris.reshape(-1, 3)
    pw = np.repeat(wt / 3.0, 3)
    tri_map = np.repeat(idx, 3)
    return pts, pw, tri_map


def fit_plane(
    triangles: np.ndarray,
    face_normals: np.ndarray | None = None,
    face_centroids: np.ndarray | None = None,
    face_areas: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    irls: bool = True,
    irls_scale: float = 0.004,
) -> FitResult:
    """Exact triangle-integral weighted TLS plane fit with optional IRLS."""
    if face_centroids is None or face_normals is None or face_areas is None:
        c, n, a = _triangle_geometry(triangles)
        face_centroids = c if face_centroids is None else face_centroids
        face_normals = n if face_normals is None else face_normals
        face_areas = a if face_areas is None else face_areas

    w = np.maximum(face_areas, 1e-12)
    if face_weights is not None:
        w = w * np.maximum(face_weights, 0.0)
    if float(w.sum()) < 1e-15:
        w = np.ones(len(triangles), dtype=np.float64)

    n_iters = 3 if (irls and len(triangles) >= 6) else 1
    if (_native is not None and len(triangles) >= 2
            and triangles.dtype == face_centroids.dtype == face_normals.dtype == w.dtype == np.float64
            and face_centroids.flags.c_contiguous):
        origin, normal = _native.plane(triangles, face_normals, face_centroids, w, n_iters, irls_scale)
        return evaluate_primitive(
            "plane", {"origin": origin.tolist(), "normal": normal.tolist()},
            triangles, face_normals, face_centroids, face_areas,
        )
    origin = np.zeros(3, dtype=np.float64)
    normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cur_w = w.copy()

    for it in range(n_iters):
        w_sum = float(cur_w.sum())
        if w_sum < 1e-15:
            cur_w = w
            w_sum = float(cur_w.sum())
        origin = np.sum(cur_w[:, None] * face_centroids, axis=0) / w_sum
        if len(triangles) == 1:
            normal = _normalize(face_normals[0])
            break
        # Exact second-moment integral over triangles: A/12 * (d0 d0^T + d1 d1^T + d2 d2^T + 9 dm dm^T)
        d0 = triangles[:, 0] - origin
        d1 = triangles[:, 1] - origin
        d2 = triangles[:, 2] - origin
        dm = face_centroids - origin
        s = cur_w / (12.0 * w_sum)
        cov = (
            np.einsum("i,ij,ik->jk", s, d0, d0)
            + np.einsum("i,ij,ik->jk", s, d1, d1)
            + np.einsum("i,ij,ik->jk", s, d2, d2)
            + 9.0 * np.einsum("i,ij,ik->jk", s, dm, dm)
        )
        eigvals, eigvecs = np.linalg.eigh(cov)
        normal = _normalize(eigvecs[:, 0])
        if float(np.sum(cur_w * (face_normals @ normal))) < 0.0:
            normal = -normal
        if it + 1 < n_iters:
            # Per-triangle max vertex residual for IRLS
            res = np.abs((triangles - origin) @ normal).max(axis=1)
            med = float(np.median(res))
            scale = max(irls_scale, 2.0 * med)
            cur_w = w * _tukey_weights(res, 3.0 * scale)

    params = {"origin": origin.tolist(), "normal": normal.tolist()}
    return evaluate_primitive(
        "plane", params, triangles, face_normals, face_centroids, face_areas
    )


def _fit_plane_batch(tri, normals, centers, areas, *, irls=True):
    """Same TLS, Tukey iterations and quadrature as fit_plane for equal widths.

    The leading dimension indexes independent merge proposals. Keep the
    face and vertex reduction order of the single-patch code.
    """
    count, width = areas.shape
    w = np.maximum(areas, 1e-12)
    cur = w
    native = (_native is not None and hasattr(_native, "plane_moments")
              and tri.dtype == centers.dtype == normals.dtype == areas.dtype == np.float64
              and centers.flags.c_contiguous)
    iterations = 3 if irls and width >= 6 else 1
    for step in range(iterations):
        total = cur.sum(axis=1)
        if native:
            origin, cov = _native.plane_moments(tri, centers, cur, total)
        else:
            origin = (cur[:, :, None] * centers).sum(axis=1) / total[:, None]
            s = cur / (12.0 * total[:, None])

            def moment(points):
                d = points - origin[:, None, :]
                return np.einsum("bi,bij,bik->bjk", s, d, d)

            cov = (moment(tri[:, :, 0]) + moment(tri[:, :, 1])
                   + moment(tri[:, :, 2]) + 9.0 * moment(centers))
        axes = np.linalg.eigh(cov)[1][:, :, 0]
        norm = _row_norm3(axes)
        axis = axes * (1. / norm)[:, None]
        if step + 1 == iterations:
            projection = (normals @ axis[:, :, None])[:, :, 0]
            axis[(cur * projection).sum(axis=1) < 0] *= -1
        if step + 1 < iterations:
            rel = tri - origin[:, None, None, :]
            res = np.abs(rel @ axis[:, None, :, None]).max(axis=2)[:, :, 0]
            ordered = np.sort(res, axis=1)
            cutoff = 3.0 * np.maximum(0.004, ordered[:, width//2] + ordered[:, (width-1)//2])
            u = res / cutoff[:, None]
            cur = w * np.maximum(np.where(u < 1, (1.0 - u * u) ** 2, 0.0), 1e-3)

    pts = _triangle_sample_points(tri.reshape(-1, 3, 3)).reshape(count, -1, 3)
    dist = np.abs((pts - origin[:, None, :]) @ axis[:, :, None]).reshape(count, width, 7)
    mv = dist[:, :, :3].max(axis=(1, 2))
    mi = dist.max(axis=(1, 2))
    area = areas.sum(axis=1)
    ms = (dist * dist) @ _QUAD_W7
    rms = np.sqrt((areas * ms).sum(axis=1) / area)
    dots = np.einsum("bij,bij->bi", normals, np.broadcast_to(axis[:, None, :], normals.shape))
    err = np.degrees(np.arccos(np.clip(dots, -1., 1.)))
    valid = (_native.batch_mask(tri, areas, area) if native else
             _normal_sample_mask(tri.reshape(-1, 3, 3), areas.ravel(), width))
    # For regular supports no filtering/copying per proposed plane is needed.
    if valid.all() and np.isfinite(err).all():
        pos = .95 * (width - 1)
        lo = int(pos)
        hi = min(lo + 1, width - 1)
        ordered = np.sort(err, axis=1)
        low, high = ordered[:, lo], ordered[:, hi]
        f = pos - lo
        p95 = low + (high - low) * f if f < .5 else high - (high - low) * (1. - f)
        mean = (areas * err).sum(axis=1) / area
        return [
            FitResult("plane", {"origin": origin[j].tolist(), "normal": axis[j].tolist()},
                      float(mv[j]), float(mi[j]), float(rms[j]), float(ordered[j, -1]),
                      float(p95[j]), float(mean[j]), float(area[j]), width)
            for j in range(count)
        ]
    results = []
    for j in range(count):
        angles = err[j, valid[j]]
        weights = areas[j, valid[j]]
        results.append(FitResult(
            "plane", {"origin": origin[j].tolist(), "normal": axis[j].tolist()},
            float(mv[j]), float(mi[j]), float(rms[j]), float(angles.max()),
            _normal_p95(angles), float((angles * weights).sum() / weights.sum()),
            float(area[j]), width,
        ))
    return results


def _normal_sample_mask(triangles, face_areas, width=None):
    """Apply the same sliver exclusion per support for scalar and batch fits."""
    e01 = _row_norm3(triangles[:, 1] - triangles[:, 0])
    e12 = _row_norm3(triangles[:, 2] - triangles[:, 1])
    e20 = _row_norm3(triangles[:, 0] - triangles[:, 2])
    max_edge = np.maximum(np.maximum(e01, e12), np.maximum(e20, 1e-12))
    h_min = (2.0 * face_areas) / max_edge
    if width is None:
        mean = float(face_areas.sum()) / max(1, len(face_areas))
        valid = (face_areas >= max(1e-9, 1e-5 * mean)) & (h_min >= 0.015)
        if not valid.any():
            valid = face_areas >= max(1e-9, 1e-6 * mean)
        return valid if valid.any() else np.ones(len(face_areas), dtype=bool)
    area = face_areas.reshape(-1, width)
    mean = area.mean(axis=1, keepdims=True)
    valid = (area >= np.maximum(1e-9, 1e-5 * mean)) & (h_min.reshape(area.shape) >= 0.015)
    missing = ~valid.any(axis=1)
    if missing.any():
        valid[missing] = area[missing] >= np.maximum(1e-9, 1e-6 * mean[missing])
        valid[~valid.any(axis=1)] = True
    return valid




def _diagonal(points):
    if (_native is not None and hasattr(_native, "extent") and points.dtype == np.float64):
        return float(np.linalg.norm(_native.extent(points)))
    return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))


def _moment(w, x, y):
    if (_native is not None and hasattr(_native, "moment")
            and w.dtype == x.dtype == y.dtype == np.float64):
        return _native.moment(w, x, y)
    return np.einsum("i,ij,ik->jk", w, x, y)


class _Support:
    """Share immutable inputs within one best-primitive query, never across patches."""

    def __init__(self, tri, normals, centers, areas, weights):
        self.tri, self.normals, self.centers = tri, normals, centers
        self.areas, self.weights = areas, weights
        self.w = np.maximum(areas, 1e-12)
        if weights is not None:
            self.w = self.w * np.maximum(weights, 0.)
        total = float(self.w.sum())
        if total < 1.e-15:
            self.w = np.ones(len(tri), dtype=np.float64)
            total = float(len(tri))
        self.wn = self.w / total
        self.total = total
        self.center = (centers * self.w[:, None]).sum(axis=0) / total
        self.dc = centers - self.center

    @cached_property
    def diag(self):
        p = self.tri.reshape(-1, 3)
        return _diagonal(p)

    @cached_property
    def normal_moment(self):
        return _moment(self.wn, self.normals, self.normals)

    @cached_property
    def mean_normal(self):
        return (self.normals * self.w[:, None]).sum(axis=0) / self.total

    @cached_property
    def normal_axes(self):
        dn = self.normals - self.mean_normal
        return np.linalg.eigh(_moment(self.wn, dn, dn))[1]

    @cached_property
    def plucker(self):
        return _plucker_revolution_axis(self.centers, self.normals, self.w, self)

    @cached_property
    def samples(self):
        return _build_fit_samples(self.tri, self.areas, self.weights)


def fit_sphere(
    triangles: np.ndarray,
    face_normals: np.ndarray | None = None,
    face_centroids: np.ndarray | None = None,
    face_areas: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    irls: bool = True,
    irls_scale: float = 0.005,
    *, _support: _Support | None = None,
) -> FitResult | None:
    """Normal-guided + algebraic sphere init followed by analytic-Jacobian LM."""
    if len(triangles) < 4:
        return None
    if face_centroids is None or face_normals is None or face_areas is None:
        c, n, a = _triangle_geometry(triangles)
        face_centroids = c if face_centroids is None else face_centroids
        face_normals = n if face_normals is None else face_normals
        face_areas = a if face_areas is None else face_areas

    support = _support or _Support(triangles, face_normals, face_centroids, face_areas, face_weights)
    diag = support.diag
    w_tri = support.w
    max_r = max(5000.0, 150.0 * diag)
    c_bar, dc = support.center, support.dc
    n_bar = support.mean_normal

    dn = face_normals - n_bar

    candidates: list[tuple[np.ndarray, float]] = []

    # Candidate 1: Closed-form normal-guided linear fit (works on tiny caps!)
    denom = float(np.sum(w_tri * np.einsum("ij,ij->i", dn, dn)))
    if denom > 1e-8 * float(w_tri.sum()):
        rho = float(np.sum(w_tri * np.einsum("ij,ij->i", dc, dn))) / denom
        if 1e-4 < abs(rho) < max_r:
            candidates.append((c_bar - rho * n_bar, abs(rho)))

    # Candidate 2: Algebraic Kasa fit on centered points
    q = dc
    A_mat = np.column_stack((2.0 * q, np.ones(len(q))))
    b_vec = np.einsum("ij,ij->i", q, q)
    sw = np.sqrt(w_tri)
    try:
        sol = _solve_design(A_mat * sw[:, None], b_vec * sw)
        c_loc = sol[:3]
        r2 = float(sol[3] + np.dot(c_loc, c_loc))
        if r2 > 1e-8:
            r_k = float(np.sqrt(r2))
            if r_k < max_r:
                candidates.append((c_bar + c_loc, r_k))
    except np.linalg.LinAlgError:
        pass

    if not candidates:
        return None

    pts, pw, _ = support.samples

    best_c, best_r, best_cost = None, 0.0, np.inf
    for cand_c, cand_r in candidates:
        res = _row_norm3(pts - cand_c) - cand_r
        cost = float((pw * res * res).sum())
        if cost < best_cost:
            best_cost = cost
            best_c = cand_c.copy()
            best_r = float(cand_r)

    assert best_c is not None
    center, radius = best_c, best_r

    # Damped Gauss-Newton / LM with exact analytic Jacobian
    n_outer = 2 if (irls and len(triangles) >= 12) else 1
    cur_pw = pw
    model = _lm_model(4, pts, pw)
    for outer in range(n_outer):
        if model is not None:
            center, _, radius, _ = model.run(
                cur_pw, center, np.zeros(3), radius, 0., max_r, 0., 15
            )
        else:
            lam = 1e-3
            # A rejected trial changes only damping. Reuse the linearization
            # while the current iterate (including axis normalization) is identical.
            reuse = False
            for _ in range(15):
                if not reuse:
                    diff = pts - center[None, :]
                    dist = _row_norm3(diff)
                    safe = np.where(dist > 1e-12, dist, 1.0)
                    res = dist - radius
                    cost = float((cur_pw * res * res).sum())
                    J = np.empty((len(pts), 4), dtype=np.float64)
                    J[:, :3] = -diff / safe[:, None]
                    J[:, 3] = -1.0
                    JT_W = J.T * cur_pw[None, :]
                    H = JT_W @ J
                    g = JT_W @ res
                    reuse = True
                step = _solve_damped(H, g, lam)
                if step is None:
                    break
                new_c = center + step[:3]
                new_r = radius + float(step[3])
                if new_r <= 1e-4 or new_r > max_r:
                    lam *= 10.0
                    continue
                new_res = _row_norm3(pts - new_c[None, :]) - new_r
                new_cost = float((cur_pw * new_res * new_res).sum())
                if new_cost < cost:
                    center, radius = new_c, new_r
                    reuse = False
                    lam = max(lam * 0.3, 1e-9)
                    if np.linalg.norm(step) < 1e-8:
                        break
                else:
                    lam *= 5.0
                    if lam > 1e8:
                        break
        if outer + 1 < n_outer:
            res = np.abs(_row_norm3(pts - center[None, :]) - radius)
            scale = max(irls_scale, _twice_median(res))
            cur_pw = pw * _huber_weights(res, scale)

    if not (1e-4 < radius < max_r) or not np.all(np.isfinite(center)):
        return None

    params = {
        "center": center.tolist(),
        "radius": float(radius),
    }
    if (_native is not None and hasattr(_native, "metrics")
            and triangles.dtype == face_normals.dtype == face_centroids.dtype == face_areas.dtype == np.float64):
        return _native.metrics("sphere", params, triangles, face_normals, face_centroids,
                               face_areas, _QUAD_W7, FitResult, w_tri)
    # Determine outward sign from face normals
    d_cent = face_centroids - center[None, :]
    ln = np.linalg.norm(d_cent, axis=1, keepdims=True)
    radial = d_cent / np.where(ln > 1e-12, ln, 1.0)
    dot_sum = float(np.sum(w_tri * np.einsum("ij,ij->i", face_normals, radial)))
    outward = bool(dot_sum >= 0.0)

    params["outward"] = outward
    return evaluate_primitive(
        "sphere", params, triangles, face_normals, face_centroids, face_areas
    )


def _fit_2d_circle_normal_guided(
    x: np.ndarray,
    y: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    w: np.ndarray,
    max_r: float,
) -> list[tuple[float, float, float]]:
    """Return candidate (cx, cy, radius) tuples for a 2D circle."""
    w_sum = float(w.sum())
    if w_sum < 1e-15:
        return []
    if (_native is not None and hasattr(_native, "circle_design")
            and x.dtype == y.dtype == nx.dtype == ny.dtype == w.dtype == np.float64
            and w.flags.c_contiguous):
        cands, xb, yb, A, b = _native.circle_design(x, y, nx, ny, w, w_sum, max_r)
    else:
        xb = float((w * x).sum() / w_sum)
        yb = float((w * y).sum() / w_sum)
        dx = x - xb
        dy = y - yb

        n_len = np.hypot(nx, ny)
        valid = n_len > 0.15
        cands: list[tuple[float, float, float]] = []

        if np.count_nonzero(valid) >= 3:
            if valid.all():
                valid = slice(None)
            wv = w[valid]
            wv_sum = float(wv.sum())
            mx = nx[valid] / n_len[valid]
            my = ny[valid] / n_len[valid]
            mxb = float((wv * mx).sum() / wv_sum)
            myb = float((wv * my).sum() / wv_sum)
            dmx = mx - mxb
            dmy = my - myb
            denom = float((wv * (dmx * dmx + dmy * dmy)).sum())
            if denom > 1e-8 * wv_sum:
                rho = float((wv * (dx[valid] * dmx + dy[valid] * dmy)).sum()) / denom
                if 1e-4 < abs(rho) < max_r:
                    cands.append((xb - rho * mxb, yb - rho * myb, abs(rho)))

        # Algebraic 2D Kasa circle fit
        A = np.empty((len(dx), 3), dtype=np.float64)
        A[:, 0], A[:, 1], A[:, 2] = 2.0 * dx, 2.0 * dy, 1.
        b = dx * dx + dy * dy
        sw = np.sqrt(w)
        A *= sw[:, None]
        b = b * sw
    try:
        sol = _solve_design(A, b)
        cx_l, cy_l = float(sol[0]), float(sol[1])
        r2 = float(sol[2] + cx_l * cx_l + cy_l * cy_l)
        if r2 > 1e-8:
            rk = float(np.sqrt(r2))
            if rk < max_r:
                cands.append((xb + cx_l, yb + cy_l, rk))
    except np.linalg.LinAlgError:
        pass
    return cands


def _plucker_revolution_axis(
    centroids: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
    support: _Support | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Exact Plucker-line surface-of-revolution axis finder (Pottmann et al.).

    Solves min_{||a||=1, a_bar} sum w_i (m_i . a + n_i . a_bar)^2 via 3x3 Schur
    complement, returning (unit_axis, point_on_axis).
    """
    w_sum = float(weights.sum())
    if w_sum < 1e-15 or len(centroids) < 4:
        return None
    p_bar = support.center if support is not None else np.average(centroids, axis=0, weights=weights)
    q = support.dc if support is not None else centroids - p_bar
    m = np.empty(q.shape, dtype=np.result_type(q, normals))
    m[:, 0] = q[:, 1] * normals[:, 2] - q[:, 2] * normals[:, 1]
    m[:, 1] = q[:, 2] * normals[:, 0] - q[:, 0] * normals[:, 2]
    m[:, 2] = q[:, 0] * normals[:, 1] - q[:, 1] * normals[:, 0]
    w = weights / w_sum

    M = _moment(w, m, m)
    N = (support.normal_moment if support is not None else
         _moment(w, normals, normals))
    C = _moment(w, m, normals)  # M^T N

    if support is not None:
        support.moments = (N, C)
    N_pinv = np.linalg.pinv(N, rcond=1e-6)
    S = M - C @ N_pinv @ C.T
    S = 0.5 * (S + S.T)
    eigvals, eigvecs = np.linalg.eigh(S)
    axis = _normalize(eigvecs[:, 0])
    a_bar = -(N_pinv @ (C.T @ axis))
    # Closest point on axis to p_bar: c_local = a x a_bar
    # (project a_bar perpendicular to a first for numerical hygiene)
    a_bar = a_bar - float(np.dot(a_bar, axis)) * axis
    point = p_bar + np.array([
        axis[1] * a_bar[2] - axis[2] * a_bar[1],
        axis[2] * a_bar[0] - axis[0] * a_bar[2],
        axis[0] * a_bar[1] - axis[1] * a_bar[0],
    ])
    if not (np.all(np.isfinite(axis)) and np.all(np.isfinite(point))):
        return None
    return axis, point


def fit_cylinder(
    triangles: np.ndarray,
    face_normals: np.ndarray | None = None,
    face_centroids: np.ndarray | None = None,
    face_areas: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    axis_hints: list[np.ndarray] | None = None,
    irls: bool = True,
    irls_scale: float = 0.005,
    *, _support: _Support | None = None,
) -> FitResult | None:
    """Multi-seed axis init + exact-Jacobian 5-DOF LM cylinder fitter."""
    if len(triangles) < 4:
        return None
    if face_centroids is None or face_normals is None or face_areas is None:
        c, n, a = _triangle_geometry(triangles)
        face_centroids = c if face_centroids is None else face_centroids
        face_normals = n if face_normals is None else face_normals
        face_areas = a if face_areas is None else face_areas

    support = _support or _Support(triangles, face_normals, face_centroids, face_areas, face_weights)
    diag = support.diag
    w_tri, wn = support.w, support.wn
    max_r = max(5000.0, 150.0 * diag)
    c_bar, dc = support.center, support.dc

    # Candidate axes:
    # 1) Smallest eigenvector of sum w_i n_i n_i^T (exact since n_i . a = 0!)
    N_mat = support.normal_moment
    _, n_vecs = np.linalg.eigh(N_mat)
    axes: list[np.ndarray] = [_normalize(n_vecs[:, 0])]

    # 2) Largest eigenvector of point covariance (helps long narrow strips)
    P_mat = _moment(wn, dc, dc)
    _, p_vecs = np.linalg.eigh(P_mat)
    axes.append(_normalize(p_vecs[:, 2]))

    # 3) Plucker revolution axis
    pl = support.plucker
    if pl is not None:
        axes.append(pl[0])

    if axis_hints:
        for h in axis_hints:
            axes.append(_normalize(np.asarray(h, dtype=np.float64)))

    # Deduplicate near-parallel candidate axes
    uniq_axes: list[np.ndarray] = []
    for a in axes:
        if all(abs(float(np.dot(a, b))) < 0.995 for b in uniq_axes):
            uniq_axes.append(a)

    pts, pw, _ = support.samples

    model = _lm_model(5, pts, pw)
    best_init: tuple[np.ndarray, np.ndarray, float] | None = None
    best_cost = np.inf
    for a in uniq_axes:
        u, v, a = _orthonormal_basis(a)
        x = dc @ u
        y = dc @ v
        nx = face_normals @ u
        ny = face_normals @ v
        for cx, cy, r in _fit_2d_circle_normal_guided(x, y, nx, ny, w_tri, max_r):
            origin = c_bar + cx * u + cy * v
            if model is not None:
                cost = model.trial(a, origin, r, 0., pw)
            else:
                q = pts - origin[None, :]
                perp = q - (q @ a)[:, None] * a[None, :]
                res = _row_norm3(perp) - r
                cost = float((pw * res * res).sum())
            if cost < best_cost:
                best_cost = cost
                best_init = (origin, a, r)

    if best_init is None:
        return None

    origin, axis, radius = best_init
    # Keep origin projected at patch centroid level
    origin = origin - float(np.dot(origin - c_bar, axis)) * axis

    n_outer = 2 if (irls and len(triangles) >= 12) else 1
    cur_pw = pw
    for outer in range(n_outer):
        if model is not None:
            origin, axis, radius, _ = model.run(
                cur_pw, origin, axis, radius, 0., max_r, 0., 14, c_bar
            )
        else:
            lam = 1e-3
            # A rejected trial changes only damping. Reuse the linearization
            # while the current iterate (including axis normalization) is identical.
            reuse = False
            for _ in range(14):
                u, v, axis = _orthonormal_basis(axis)
                if not reuse or axis.tobytes() != previous_axis:
                    previous_axis = axis.tobytes()
                    q = pts - origin[None, :]
                    z = q @ axis
                    perp = q - z[:, None] * axis[None, :]
                    rho = _row_norm3(perp)
                    safe = np.where(rho > 1e-12, rho, 1.0)
                    er = perp / safe[:, None]
                    res = rho - radius
                    cost = float((cur_pw * res * res).sum())

                    eru = er @ u
                    erv = er @ v
                    J = np.empty((len(pts), 5), dtype=np.float64)
                    J[:, 0] = -z * eru
                    J[:, 1] = -z * erv
                    J[:, 2] = -eru
                    J[:, 3] = -erv
                    J[:, 4] = -1.0

                    JT_W = J.T * cur_pw[None, :]
                    H = JT_W @ J
                    g = JT_W @ res
                    reuse = True
                step = _solve_damped(H, g, lam)
                if step is None:
                    break

                new_axis = _normalize(axis + step[0] * u + step[1] * v)
                new_origin = origin + step[2] * u + step[3] * v
                new_origin = new_origin - float(np.dot(new_origin - c_bar, new_axis)) * new_axis
                new_r = radius + float(step[4])
                if new_r <= 1e-4 or new_r > max_r:
                    lam *= 10.0
                    continue
                nq = pts - new_origin[None, :]
                nperp = nq - (nq @ new_axis)[:, None] * new_axis[None, :]
                nres = _row_norm3(nperp) - new_r
                ncost = float((cur_pw * nres * nres).sum())
                if ncost < cost:
                    drop = cost - ncost
                    origin, axis, radius = new_origin, new_axis, new_r
                    reuse = False
                    lam = max(lam * 0.3, 1e-9)
                    if drop <= 1e-8 * max(cost, 1e-12) or float(np.dot(step, step)) < 1e-14:
                        break
                else:
                    lam *= 5.0
                    if lam > 1e8:
                        break
        if outer + 1 < n_outer:
            q = pts - origin[None, :]
            perp = q - (q @ axis)[:, None] * axis[None, :]
            res = np.abs(_row_norm3(perp) - radius)
            scale = max(irls_scale, _twice_median(res))
            cur_pw = pw * _huber_weights(res, scale)

    if not (1e-4 < radius < max_r) or not np.all(np.isfinite(origin)):
        return None

    params = {
        "origin": origin.tolist(),
        "axis": axis.tolist(),
        "radius": float(radius),
    }
    if (_native is not None and hasattr(_native, "metrics")
            and triangles.dtype == face_normals.dtype == face_centroids.dtype == face_areas.dtype == np.float64):
        return _native.metrics("cylinder", params, triangles, face_normals, face_centroids,
                               face_areas, _QUAD_W7, FitResult, w_tri)
    # Outward orientation
    qc = face_centroids - origin[None, :]
    perp_c = qc - (qc @ axis)[:, None] * axis[None, :]
    ln = np.linalg.norm(perp_c, axis=1, keepdims=True)
    er_c = perp_c / np.where(ln > 1e-12, ln, 1.0)
    outward = bool(float(np.sum(w_tri * np.einsum("ij,ij->i", face_normals, er_c))) >= 0.0)

    params["outward"] = outward
    return evaluate_primitive(
        "cylinder", params, triangles, face_normals, face_centroids, face_areas
    )


def fit_cone(
    triangles: np.ndarray,
    face_normals: np.ndarray | None = None,
    face_centroids: np.ndarray | None = None,
    face_areas: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    axis_hints: list[np.ndarray] | None = None,
    irls: bool = True,
    irls_scale: float = 0.005,
    min_half_angle_deg: float = 0.35,
    max_half_angle_deg: float = 85.0,
    *, _support: _Support | None = None,
) -> FitResult | None:
    """Centered-normal + Plucker init, linear 4x4 cone init, and exact 6-DOF LM."""
    if len(triangles) < 6:
        return None
    if face_centroids is None or face_normals is None or face_areas is None:
        c, n, a = _triangle_geometry(triangles)
        face_centroids = c if face_centroids is None else face_centroids
        face_normals = n if face_normals is None else face_normals
        face_areas = a if face_areas is None else face_areas

    support = _support or _Support(triangles, face_normals, face_centroids, face_areas, face_weights)
    diag = support.diag
    w_tri, w_sum = support.w, support.total
    max_r = max(5000.0, 150.0 * diag)
    c_bar, dc = support.center, support.dc
    n_bar = support.mean_normal

    # Candidate axes:
    axes: list[np.ndarray] = []
    # 1) Smallest eigenvector of centered normal covariance (exact for cones!)
    cn_vecs = support.normal_axes
    axes.append(_normalize(cn_vecs[:, 0]))
    # 2) Plucker revolution axis (exact for cones!)
    pl = support.plucker
    if pl is not None:
        axes.append(pl[0])
    # 3) Mean normal direction (useful for very wide flat cones)
    if np.linalg.norm(n_bar) > 0.1:
        axes.append(_normalize(n_bar))
    if axis_hints:
        for h in axis_hints:
            axes.append(_normalize(np.asarray(h, dtype=np.float64)))

    uniq_axes: list[np.ndarray] = []
    for a in axes:
        if all(abs(float(np.dot(a, b))) < 0.995 for b in uniq_axes):
            uniq_axes.append(a)

    pts, pw, _ = support.samples
    model = _lm_model(6, pts, pw)
    min_alpha = np.radians(min_half_angle_deg)
    max_alpha = np.radians(max_half_angle_deg)

    best_init: tuple[np.ndarray, np.ndarray, float, float] | None = None
    best_cost = np.inf

    for a in uniq_axes:
        u, v, a = _orthonormal_basis(a)
        x = dc @ u
        y = dc @ v
        z = dc @ a
        nx = face_normals @ u
        ny = face_normals @ v
        if (_native is not None and hasattr(_native, "cone_design")
                and x.dtype == y.dtype == z.dtype == nx.dtype == ny.dtype == w_tri.dtype == np.float64):
            design = _native.cone_design(x, y, z, nx, ny, w_tri)
            if design is None:
                continue
            A, b = design
        else:
            n_len = np.hypot(nx, ny)
            valid = n_len > 0.05
            if np.count_nonzero(valid) < 4:
                continue
            if valid.all():
                valid = slice(None)
            mx = nx[valid] / n_len[valid]
            my = ny[valid] / n_len[valid]
            xv, yv, zv = x[valid], y[valid], z[valid]
            sw = np.sqrt(w_tri[valid])

            # Linear 4x4 system: [ox, oy, rho0, t_slope]
            # xv = ox + rho0 * mx + t_slope * (zv * mx)
            # yv = oy + rho0 * my + t_slope * (zv * my)
            nv = len(xv)
            A = np.zeros((2 * nv, 4), dtype=np.float64)
            b = np.empty(2 * nv, dtype=np.float64)
            A[:nv, 0] = sw
            A[:nv, 2] = sw * mx
            A[:nv, 3] = sw * zv * mx
            b[:nv] = sw * xv
            A[nv:, 1] = sw
            A[nv:, 2] = sw * my
            A[nv:, 3] = sw * zv * my
            b[nv:] = sw * yv

        try:
            sol = _solve_design(A, b)
        except np.linalg.LinAlgError:
            continue

        ox, oy, rho0, t_slope = [float(val) for val in sol]
        r0 = abs(rho0)
        if not (1e-4 < r0 < max_r):
            continue
        sgn = 1.0 if rho0 >= 0.0 else -1.0
        dr_dz = t_slope * sgn
        # Also try normal-angle alpha estimate if z-span is tiny (narrow bevel)
        alpha_candidates: list[tuple[np.ndarray, float]] = []
        if abs(dr_dz) > 1e-4:
            if dr_dz < 0.0:
                a_dir = -a
                alpha = float(np.arctan(-dr_dz))
            else:
                a_dir = a
                alpha = float(np.arctan(dr_dz))
            if min_alpha * 0.5 <= alpha <= max_alpha:
                alpha_candidates.append((a_dir, alpha))

        # Direct normal-projection alpha estimate: n . a = -sgn * sin(alpha)
        na_mean = float(((face_normals @ a) * w_tri).sum() / w_sum)
        sin_a = abs(na_mean)
        if np.sin(min_alpha * 0.5) <= sin_a <= np.sin(max_alpha):
            alpha_n = float(np.arcsin(np.clip(sin_a, 0.0, 1.0)))
            # When outward (sgn=+1), n . a_dir = -sin(alpha) < 0
            a_dir_n = a if (sgn * na_mean < 0.0) else -a
            alpha_candidates.append((a_dir_n, alpha_n))

        origin = c_bar + ox * u + oy * v
        if not alpha_candidates:
            continue
        if model is not None:
            for a_dir, alpha in alpha_candidates:
                cost = model.trial(a_dir, origin, r0, alpha, pw)
                if cost < best_cost:
                    best_cost = cost
                    best_init = (origin, a_dir, r0, alpha)
            continue
        q = pts - origin
        height = q @ a
        rho = _row_norm3(q - height[:, None] * a)
        for a_dir, alpha in alpha_candidates:
            zp = height if a_dir is a else -height
            res = (rho - r0) * np.cos(alpha) - zp * np.sin(alpha)
            cost = float((pw * res * res).sum())
            if cost < best_cost:
                best_cost = cost
                best_init = (origin, a_dir, r0, alpha)

    if best_init is None:
        return None

    origin, axis, r0, alpha = best_init
    origin = origin - float(np.dot(origin - c_bar, axis)) * axis

    # Damped Gauss-Newton / LM in well-conditioned (du, dv, ox, oy, r0, alpha)
    n_outer = 2 if (irls and len(triangles) >= 12) else 1
    cur_pw = pw
    for outer in range(n_outer):
        if model is not None:
            origin, axis, r0, alpha = model.run(
                cur_pw, origin, axis, r0, alpha, max_r, max_alpha, 14, c_bar
            )
        else:
            lam = 1e-3
            # A rejected trial changes only damping. Reuse the linearization
            # while the current iterate (including axis normalization) is identical.
            reuse = False
            for _ in range(14):
                u, v, axis = _orthonormal_basis(axis)
                if not reuse or axis.tobytes() != previous_axis:
                    previous_axis = axis.tobytes()
                    q = pts - origin[None, :]
                    z = q @ axis
                    perp = q - z[:, None] * axis[None, :]
                    rho = _row_norm3(perp)
                    safe = np.where(rho > 1e-12, rho, 1.0)
                    er = perp / safe[:, None]
                    ca = float(np.cos(alpha))
                    sa = float(np.sin(alpha))
                    res = (rho - r0) * ca - z * sa
                    cost = float((cur_pw * res * res).sum())

                    eru = er @ u
                    erv = er @ v
                    qu = q @ u
                    qv = q @ v

                    J = np.empty((len(pts), 6), dtype=np.float64)
                    J[:, 0] = -z * ca * eru - sa * qu
                    J[:, 1] = -z * ca * erv - sa * qv
                    J[:, 2] = -ca * eru
                    J[:, 3] = -ca * erv
                    J[:, 4] = -ca
                    J[:, 5] = -(rho - r0) * sa - z * ca

                    JT_W = J.T * cur_pw[None, :]
                    H = JT_W @ J
                    g = JT_W @ res
                    reuse = True
                step = _solve_damped(H, g, lam)
                if step is None:
                    break

                new_axis = _normalize(axis + step[0] * u + step[1] * v)
                new_origin = origin + step[2] * u + step[3] * v
                new_origin = new_origin - float(np.dot(new_origin - c_bar, new_axis)) * new_axis
                new_r0 = r0 + float(step[4])
                new_alpha = alpha + float(step[5])
                if new_alpha < 0.0:
                    new_axis = -new_axis
                    new_alpha = -new_alpha
                if not (1e-4 < new_r0 < max_r) or not (1e-4 < new_alpha < max_alpha):
                    lam *= 10.0
                    continue

                nq = pts - new_origin[None, :]
                nz = nq @ new_axis
                nperp = nq - nz[:, None] * new_axis[None, :]
                nrho = _row_norm3(nperp)
                nres = (nrho - new_r0) * np.cos(new_alpha) - nz * np.sin(new_alpha)
                ncost = float((cur_pw * nres * nres).sum())
                if ncost < cost:
                    drop = cost - ncost
                    origin, axis, r0, alpha = new_origin, new_axis, new_r0, new_alpha
                    reuse = False
                    lam = max(lam * 0.3, 1e-9)
                    if drop <= 1e-8 * max(cost, 1e-12) or float(np.dot(step, step)) < 1e-14:
                        break
                else:
                    lam *= 5.0
                    if lam > 1e8:
                        break
        if outer + 1 < n_outer:
            q = pts - origin[None, :]
            z = q @ axis
            perp = q - z[:, None] * axis[None, :]
            rho = _row_norm3(perp)
            res = np.abs((rho - r0) * np.cos(alpha) - z * np.sin(alpha))
            scale = max(irls_scale, _twice_median(res))
            cur_pw = pw * _huber_weights(res, scale)

    if not (min_alpha <= alpha <= max_alpha) or not (1e-4 < r0 < max_r):
        return None

    tan_a = float(np.tan(alpha))
    if tan_a < 1e-5:
        return None
    apex = origin - (r0 / tan_a) * axis
    if not np.all(np.isfinite(apex)):
        return None

    # Verify all vertices lie on the positive nappe ((p - apex) . axis >= -1e-3)
    z_all = (triangles.reshape(-1, 3) - apex[None, :]) @ axis
    if float(z_all.min()) < -1e-2:
        return None

    params = {
        "apex": apex.tolist(),
        "axis": axis.tolist(),
        "half_angle": float(alpha),
    }
    if (_native is not None and hasattr(_native, "metrics")
            and triangles.dtype == face_normals.dtype == face_centroids.dtype == face_areas.dtype == np.float64):
        return _native.metrics("cone", params, triangles, face_normals, face_centroids,
                               face_areas, _QUAD_W7, FitResult, w_tri)
    # Outward sign from face normals
    qc = face_centroids - apex[None, :]
    perp_c = qc - (qc @ axis)[:, None] * axis[None, :]
    ln = np.linalg.norm(perp_c, axis=1, keepdims=True)
    er_c = perp_c / np.where(ln > 1e-12, ln, 1.0)
    n_pos = np.cos(alpha) * er_c - np.sin(alpha) * axis[None, :]
    outward = bool(float(np.sum(w_tri * np.einsum("ij,ij->i", face_normals, n_pos))) >= 0.0)

    params["outward"] = outward
    return evaluate_primitive(
        "cone", params, triangles, face_normals, face_centroids, face_areas
    )


def fit_torus(
    triangles: np.ndarray,
    face_normals: np.ndarray | None = None,
    face_centroids: np.ndarray | None = None,
    face_areas: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    axis_hints: list[np.ndarray] | None = None,
    irls: bool = True,
    irls_scale: float = 0.005,
    *, _support: _Support | None = None,
) -> FitResult | None:
    """Plucker revolution-axis + spine-offset init + meridian circle + 7-param LM."""
    if len(triangles) < 10:
        return None
    if face_centroids is None or face_normals is None or face_areas is None:
        c, n, a = _triangle_geometry(triangles)
        face_centroids = c if face_centroids is None else face_centroids
        face_normals = n if face_normals is None else face_normals
        face_areas = a if face_areas is None else face_areas

    support = _support or _Support(triangles, face_normals, face_centroids, face_areas, face_weights)
    diag = support.diag
    w_tri, wn = support.w, support.wn
    max_r = max(2000.0, 80.0 * diag)
    p_bar = support.center

    # Build candidate (axis, point_on_axis) pairs
    axis_cands: list[tuple[np.ndarray, np.ndarray]] = []
    pl = support.plucker
    if pl is not None:
        axis_cands.append(pl)

    # Also test eigenvectors of centered normal covariance + normal covariance with Plucker center
    N_mat, C_mat = support.moments
    N_pinv = np.linalg.pinv(N_mat, rcond=1e-5)

    n_bar = support.mean_normal
    cn_vecs = support.normal_axes
    extra_axes = [_normalize(cn_vecs[:, 0]), _normalize(cn_vecs[:, 2])]
    if np.linalg.norm(n_bar) > 0.15:
        extra_axes.append(_normalize(n_bar))
    if axis_hints:
        extra_axes.extend(_normalize(np.asarray(h, dtype=np.float64)) for h in axis_hints)

    for a in extra_axes:
        if all(abs(float(np.dot(a, ex[0]))) < 0.995 for ex in axis_cands):
            a_bar = -(N_pinv @ (C_mat.T @ a))
            a_bar = a_bar - float(np.dot(a_bar, a)) * a
            pt = p_bar + np.array([
                a[1] * a_bar[2] - a[2] * a_bar[1],
                a[2] * a_bar[0] - a[0] * a_bar[2],
                a[0] * a_bar[1] - a[1] * a_bar[0],
            ])
            if np.all(np.isfinite(pt)):
                axis_cands.append((a, pt))

    pts, pw, _ = (support.samples if len(triangles) <= 500 else
                  _build_fit_samples(triangles, face_areas, face_weights, max_tris=1200))

    def _R_floor(r_val: float) -> float:
        return max(r_val * 1.08, r_val + 0.05) + 1e-7

    model = _lm_model(7, pts, pw)
    best_init: tuple[np.ndarray, np.ndarray, float, float] | None = None
    best_cost = np.inf

    for a, c_ax in axis_cands:
        q = face_centroids - c_ax[None, :]
        z = q @ a
        perp = q - z[:, None] * a[None, :]
        rho = _row_norm3(perp)
        safe = np.where(rho > 1e-12, rho, 1.0)
        er = perp / safe[:, None]
        n_rho = np.einsum("ij,ij->i", face_normals, er)
        n_z = face_normals @ a

        for R_cand, z0, r_cand in _fit_2d_circle_normal_guided(
            rho, z, n_rho, n_z, w_tri, max_r
        ):
            if r_cand < 1e-3 or R_cand > max_r:
                continue
            R_use, r_use = R_cand, r_cand
            if R_use < _R_floor(r_use):
                # Preserve exact Plucker revolution axis for outer-equator spindle/horn patches
                # by projecting onto the tangent ring torus preserving outer radius R + r.
                if R_cand < 0.55 * r_cand:
                    continue
                R_out = R_cand + r_cand
                r_proj = min(R_out / 2.08, 0.5 * (R_out - 0.05))
                if r_proj < 1e-3:
                    continue
                r_use = float(r_proj)
                R_use = _R_floor(r_use)
            center = c_ax + z0 * a
            if model is not None:
                cost = model.trial(a, center, R_use, r_use, pw)
            else:
                qp = pts - center[None, :]
                zp = qp @ a
                pp = qp - zp[:, None] * a[None, :]
                rhop = _row_norm3(pp)
                res = np.hypot(rhop - R_use, zp) - r_use
                cost = float((pw * res * res).sum())
            if cost < best_cost:
                best_cost = cost
                best_init = (center, a, R_use, r_use)

    # Spine-offset fallback candidates (only when Plucker/normal init is not already tight)
    pw_sum = max(float(pw.sum()), 1e-12)
    if best_init is None or np.sqrt(best_cost / pw_sum) > 0.015:
        for frac in (0.06, 0.22):
            r_try = max(0.1, diag * frac)
            for sgn in (-1.0, 1.0):
                spine = face_centroids - (sgn * r_try) * face_normals
                s_bar = (spine * w_tri[:, None]).sum(axis=0) / support.total
                ds = spine - s_bar
                cov_s = _moment(wn, ds, ds)
                ev_s, evec_s = np.linalg.eigh(cov_s)
                if ev_s[0] > 0.25 * max(float(ev_s[2]), 1e-12):
                    continue
                a_s = _normalize(evec_s[:, 0])
                us, vs, a_s = _orthonormal_basis(a_s)
                xs = ds @ us
                ys = ds @ vs
                A_s = np.column_stack((2.0 * xs, 2.0 * ys, np.ones(len(xs))))
                b_s = xs * xs + ys * ys
                sw_s = np.sqrt(w_tri)
                try:
                    sol_s = _solve_design(A_s * sw_s[:, None], b_s * sw_s)
                    cx_s, cy_s = float(sol_s[0]), float(sol_s[1])
                    R2 = float(sol_s[2] + cx_s * cx_s + cy_s * cy_s)
                except np.linalg.LinAlgError:
                    continue
                if R2 <= 1e-6:
                    continue
                R_s = float(np.sqrt(R2))
                if R_s < _R_floor(r_try) or R_s > max_r:
                    continue
                c_s = s_bar + cx_s * us + cy_s * vs
                if model is not None:
                    cost = model.trial(a_s, c_s, R_s, r_try, pw)
                else:
                    qp = pts - c_s[None, :]
                    zp = qp @ a_s
                    pp = qp - zp[:, None] * a_s[None, :]
                    rhop = _row_norm3(pp)
                    res = np.hypot(rhop - R_s, zp) - r_try
                    cost = float((pw * res * res).sum())
                if cost < best_cost:
                    best_cost = cost
                    best_init = (c_s, a_s, R_s, r_try)

    if best_init is None:
        return None

    center, axis, major_r, minor_r = best_init


    def _run_active_lm(
        c_in: np.ndarray,
        a_in: np.ndarray,
        R_in: float,
        r_in: float,
        weights: np.ndarray,
        max_iters: int,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        if model is not None:
            return model.run(weights, c_in, a_in, R_in, r_in, max_r, 0., max_iters)
        c_cur, a_cur, R_cur, r_cur = c_in.copy(), a_in.copy(), float(R_in), float(r_in)
        lam = 1e-3
        # A rejected trial changes only damping. Reuse the linearization
        # while the current iterate (including axis normalization) is identical.
        reuse = False
        for _ in range(max_iters):
            u, v, a_cur = _orthonormal_basis(a_cur)
            if not reuse or a_cur.tobytes() != previous_axis:
                previous_axis = a_cur.tobytes()
                q = pts - c_cur[None, :]
                z = q @ a_cur
                perp = q - z[:, None] * a_cur[None, :]
                rho = _row_norm3(perp)
                safe_rho = np.where(rho > 1e-12, rho, 1.0)
                er = perp / safe_rho[:, None]

                u_mer = rho - R_cur
                s_mer = np.hypot(u_mer, z)
                safe_s = np.where(s_mer > 1e-12, s_mer, 1.0)
                alpha_j = u_mer / safe_s
                beta_j = z / safe_s
                res = s_mer - r_cur
                cost = float((weights * res * res).sum())

                eru = er @ u
                erv = er @ v
                qu = q @ u
                qv = q @ v

                J = np.empty((len(pts), 7), dtype=np.float64)
                J[:, 0] = -alpha_j * z * eru + beta_j * qu
                J[:, 1] = -alpha_j * z * erv + beta_j * qv
                J[:, 2] = -alpha_j * eru
                J[:, 3] = -alpha_j * erv
                J[:, 4] = -beta_j
                J[:, 5] = -alpha_j
                J[:, 6] = -1.0

                JT_W = J.T * weights[None, :]
                H = JT_W @ J
                g = JT_W @ res
                reuse = True
            step = _solve_damped(H, g, lam)
            if step is None:
                break

            new_r = r_cur + float(step[6])
            new_R = R_cur + float(step[5])
            if new_r > 1e-3 and new_R < _R_floor(new_r):
                # Active-set 6-DOF boundary step along R = max(1.08*r, r + 0.05) so
                # (axis, center, r) still converge smoothly instead of aborting on the wall!
                slope = 1.08 if (r_cur * 1.08 >= r_cur + 0.05) else 1.0
                J6 = np.empty((len(pts), 6), dtype=np.float64)
                J6[:, :5] = J[:, :5]
                J6[:, 5] = J[:, 5] * slope + J[:, 6]
                JT6 = J6.T * weights[None, :]
                step6 = _solve_damped(JT6 @ J6, JT6 @ res, lam)
                if step6 is None:
                    lam *= 10.0
                    continue
                new_axis = _normalize(a_cur + step6[0] * u + step6[1] * v)
                new_center = c_cur + step6[2] * u + step6[3] * v + step6[4] * a_cur
                new_r = r_cur + float(step6[5])
                new_R = _R_floor(new_r)
                step_norm2 = float(np.dot(step6, step6))
            else:
                new_axis = _normalize(a_cur + step[0] * u + step[1] * v)
                new_center = c_cur + step[2] * u + step[3] * v + step[4] * a_cur
                step_norm2 = float(np.dot(step, step))

            if (
                new_r <= 1e-3
                or new_R < _R_floor(new_r) - 1e-12
                or new_R > max_r
                or new_r > max_r
            ):
                lam *= 10.0
                continue

            nq = pts - new_center[None, :]
            nz = nq @ new_axis
            nperp = nq - nz[:, None] * new_axis[None, :]
            nrho = _row_norm3(nperp)
            nres = np.hypot(nrho - new_R, nz) - new_r
            ncost = float((weights * nres * nres).sum())
            if ncost < cost:
                drop = cost - ncost
                c_cur, a_cur, R_cur, r_cur = new_center, new_axis, new_R, new_r
                reuse = False
                lam = max(lam * 0.3, 1e-9)
                if drop <= 1e-9 * max(cost, 1e-14) or step_norm2 < 1e-15:
                    break
            else:
                lam *= 5.0
                if lam > 1e8:
                    break
        return c_cur, a_cur, R_cur, r_cur

    def _torus_abs_res(c_in: np.ndarray, a_in: np.ndarray, R_in: float, r_in: float) -> np.ndarray:
        q = pts - c_in[None, :]
        z = q @ a_in
        rho = _row_norm3(q - z[:, None] * a_in[None, :])
        return np.abs(np.hypot(rho - R_in, z) - r_in)

    # Damped Active-Set Gauss-Newton / LM + Huber IRLS
    n_outer = 2 if (irls and len(triangles) >= 16) else 1
    cur_pw = pw.copy()
    for outer in range(n_outer):
        center, axis, major_r, minor_r = _run_active_lm(
            center, axis, major_r, minor_r, cur_pw, max_iters=28
        )
        if outer + 1 < n_outer:
            res = _torus_abs_res(center, axis, major_r, minor_r)
            scale = max(irls_scale, _twice_median(res))
            cur_pw = pw * _huber_weights(res, scale)

    # Minimax boundary-vertex polish for clean ring/boundary-constrained tori:
    # monotonically lowers peak vertex deviation without hurting IRLS on outliers.
    if irls and len(triangles) >= 16:
        base_res = _torus_abs_res(center, axis, major_r, minor_r)
        base_max = float(np.max(base_res))
        if 5e-5 < base_max <= 0.015:
            base_rms = float(np.sqrt(float((pw * base_res * base_res).sum()) / pw_sum))
            s_mm = max(float(np.percentile(base_res, 75)), 1e-5)
            mm_pw = pw * np.minimum(1.0 + (base_res / s_mm) ** 2, 16.0)
            c_mm, a_mm, R_mm, r_mm = _run_active_lm(
                center, axis, major_r, minor_r, mm_pw, max_iters=20
            )
            if (
                r_mm > 1e-3
                and R_mm >= _R_floor(r_mm) - 1e-12
                and R_mm <= max_r
                and np.all(np.isfinite(c_mm))
            ):
                mm_res = _torus_abs_res(c_mm, a_mm, R_mm, r_mm)
                mm_max = float(np.max(mm_res))
                mm_rms = float(np.sqrt(float((pw * mm_res * mm_res).sum()) / pw_sum))
                if mm_max < base_max - 1e-6 and mm_rms <= 1.35 * base_rms + 1e-5:
                    center, axis, major_r, minor_r = c_mm, a_mm, R_mm, r_mm

    if (
        minor_r <= 1e-3
        or major_r < _R_floor(minor_r) - 1e-12
        or major_r > max_r
        or not np.all(np.isfinite(center))
    ):
        return None

    params = {
        "center": center.tolist(),
        "axis": axis.tolist(),
        "major_radius": float(major_r),
        "minor_radius": float(minor_r),
    }
    if (_native is not None and hasattr(_native, "metrics")
            and triangles.dtype == face_normals.dtype == face_centroids.dtype == face_areas.dtype == np.float64):
        return _native.metrics("torus", params, triangles, face_normals, face_centroids,
                               face_areas, _QUAD_W7, FitResult, w_tri)
    # Determine outward sign: True = normal points away from minor-circle spine
    qc = face_centroids - center[None, :]
    perp_c = qc - (qc @ axis)[:, None] * axis[None, :]
    rho_c = np.linalg.norm(perp_c, axis=1, keepdims=True)
    er_c = perp_c / np.where(rho_c > 1e-12, rho_c, 1.0)
    c_spine = center[None, :] + major_r * er_c
    diff_spine = face_centroids - c_spine
    ln = np.linalg.norm(diff_spine, axis=1, keepdims=True)
    n_pos = diff_spine / np.where(ln > 1e-12, ln, 1.0)
    outward = bool(float(np.sum(w_tri * np.einsum("ij,ij->i", face_normals, n_pos))) >= 0.0)

    params["outward"] = outward
    return evaluate_primitive(
        "torus", params, triangles, face_normals, face_centroids, face_areas
    )


def _fit_2d_ellipse_direct(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """Halir-Flusser numerically stable direct least-squares 2D ellipse fit.

    Returns (cx, cy, a, b, theta) with a >= b > 0, or None.
    """
    if len(x) < 6:
        return None
    mx, my = float(np.mean(x)), float(np.mean(y))
    sx = max(float(np.std(x)), 1e-6)
    sy = max(float(np.std(y)), 1e-6)
    scale = max(sx, sy)
    xn = (x - mx) / scale
    yn = (y - my) / scale

    D1 = np.column_stack((xn * xn, xn * yn, yn * yn))
    D2 = np.column_stack((xn, yn, np.ones(len(xn))))
    S1 = D1.T @ D1
    S2 = D1.T @ D2
    S3 = D2.T @ D2
    try:
        T = -np.linalg.solve(S3 + 1e-12 * np.eye(3), S2.T)
    except np.linalg.LinAlgError:
        return None
    M = S1 + S2 @ T
    # Reduced scatter matrix with constraint 4ac - b^2 = 1
    M_red = np.array(
        [
            [M[2, 0] * 0.5, M[2, 1] * 0.5, M[2, 2] * 0.5],
            [-M[1, 0], -M[1, 1], -M[1, 2]],
            [M[0, 0] * 0.5, M[0, 1] * 0.5, M[0, 2] * 0.5],
        ],
        dtype=np.float64,
    )
    eigvals, eigvecs = np.linalg.eig(M_red)
    eigvecs = np.real(eigvecs)
    cond = 4.0 * eigvecs[0] * eigvecs[2] - eigvecs[1] ** 2
    pos = np.flatnonzero(cond > 1e-12)
    if len(pos) == 0:
        return None
    a1 = eigvecs[:, pos[np.argmax(cond[pos])]]
    a2 = T @ a1
    A, B, C, D, E, F = [float(v) for v in np.concatenate((a1, a2))]

    det = B * B - 4.0 * A * C
    if det >= -1e-12:
        return None
    cx_n = (2.0 * C * D - B * E) / det
    cy_n = (2.0 * A * E - B * D) / det
    # Shift to center
    F_c = A * cx_n * cx_n + B * cx_n * cy_n + C * cy_n * cy_n + D * cx_n + E * cy_n + F
    Q = np.array([[A, 0.5 * B], [0.5 * B, C]], dtype=np.float64)
    ev, evec = np.linalg.eigh(Q)
    denom = -F_c
    if abs(denom) < 1e-15:
        return None
    val = ev / denom
    if np.any(val <= 1e-12):
        return None
    radii = 1.0 / np.sqrt(val) * scale
    if radii[0] >= radii[1]:
        ra, rb = float(radii[0]), float(radii[1])
        maj_vec = evec[:, 0]
    else:
        ra, rb = float(radii[1]), float(radii[0])
        maj_vec = evec[:, 1]
    theta = float(np.arctan2(maj_vec[1], maj_vec[0]))
    return mx + cx_n * scale, my + cy_n * scale, ra, rb, theta


def fit_elliptic_extrusion(
    triangles: np.ndarray,
    face_normals: np.ndarray | None = None,
    face_centroids: np.ndarray | None = None,
    face_areas: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
) -> FitResult | None:
    """Fit an analytic elliptic cylinder (only for ruled surfaces whose normals lie in a plane)."""
    if len(triangles) < 10:
        return None
    if face_centroids is None or face_normals is None or face_areas is None:
        c, n, a = _triangle_geometry(triangles)
        face_centroids = c if face_centroids is None else face_centroids
        face_normals = n if face_normals is None else face_normals
        face_areas = a if face_areas is None else face_areas

    w_tri = np.maximum(face_areas, 1e-12)
    if face_weights is not None:
        w_tri = w_tri * np.maximum(face_weights, 0.0)
    wn = w_tri / max(float(w_tri.sum()), 1e-15)

    # Check normals are nearly perpendicular to a single ruling axis
    N_mat = np.einsum("i,ij,ik->jk", wn, face_normals, face_normals)
    evals, evecs = np.linalg.eigh(N_mat)
    if evals[0] > 0.015 * max(float(evals.sum()), 1e-12):
        return None

    axis = _normalize(evecs[:, 0])
    u0, v0, axis = _orthonormal_basis(axis)
    c_bar = np.average(face_centroids, axis=0, weights=w_tri)

    pts, pw, _ = _build_fit_samples(triangles, face_areas, face_weights, max_tris=600)
    sw = np.sqrt(pw / max(float(pw.sum()), 1e-15))
    q0 = pts - c_bar
    x0 = q0 @ u0
    y0 = q0 @ v0

    init = _fit_2d_ellipse_direct(x0, y0)
    if init is None:
        return None
    cx0, cy0, ra0, rb0, th0 = init
    bbox = triangles.reshape(-1, 3)
    diag = float(np.linalg.norm(bbox.max(axis=0) - bbox.min(axis=0)))
    max_r = max(2000.0, 50.0 * diag)
    if not (1e-3 < rb0 <= ra0 < max_r):
        return None
    if ra0 / max(rb0, 1e-9) < 1.02:
        # Essentially circular -> cylinder is strictly preferred
        return None

    def resid(vec: np.ndarray) -> np.ndarray:
        du, dv, cx, cy, log_a, log_b, th = vec
        ax = _normalize(axis + du * u0 + dv * v0)
        uu, vv, ax = _orthonormal_basis(ax)
        org = c_bar + cx * uu + cy * vv
        ct, st = np.cos(th), np.sin(th)
        maj = ct * uu + st * vv
        mn = -st * uu + ct * vv
        ra = np.exp(log_a)
        rb = np.exp(log_b)
        if ra < rb:
            ra, rb = rb, ra
            maj, mn = mn, -maj
        qq = pts - org[None, :]
        xx = qq @ maj
        yy = qq @ mn
        ex, ey = _ellipse_2d_closest(xx, yy, float(ra), float(rb))
        return sw * np.hypot(xx - ex, yy - ey)

    x_init = np.array([0.0, 0.0, cx0, cy0, np.log(ra0), np.log(rb0), th0], dtype=np.float64)
    try:
        sol = least_squares(resid, x_init, method="lm", max_nfev=40)
    except Exception:
        return None

    du, dv, cx, cy, log_a, log_b, th = [float(v) for v in sol.x]
    ax = _normalize(axis + du * u0 + dv * v0)
    uu, vv, ax = _orthonormal_basis(ax)
    org = c_bar + cx * uu + cy * vv
    ct, st = np.cos(th), np.sin(th)
    maj = _normalize(ct * uu + st * vv)
    ra = float(np.exp(log_a))
    rb = float(np.exp(log_b))
    if ra < rb:
        ra, rb = rb, ra
        maj = _normalize(np.cross(ax, maj))
    if not (1e-3 < rb <= ra < max_r) or (ra / rb < 1.02):
        return None

    # Outward orientation
    params_pos = {
        "origin": org.tolist(),
        "axis": ax.tolist(),
        "major_dir": maj.tolist(),
        "major_radius": ra,
        "minor_radius": rb,
        "outward": True,
    }
    sn = surface_normals("elliptic_extrusion", params_pos, face_centroids)
    outward = bool(float(np.sum(w_tri * np.einsum("ij,ij->i", face_normals, sn))) >= 0.0)
    params_pos["outward"] = outward
    return evaluate_primitive(
        "elliptic_extrusion",
        params_pos,
        triangles,
        face_normals,
        face_centroids,
        face_areas,
    )


# ---------------------------------------------------------------------------
# Unified BIC/MDL Primitive Selector
# ---------------------------------------------------------------------------


def _fit_candidate(kind, tris, fn, fc, fa, weights, hints, irls, support=None):
    if kind == "plane":
        return fit_plane(tris, fn, fc, fa, weights, irls=irls)
    if kind == "sphere":
        return fit_sphere(tris, fn, fc, fa, weights, irls=irls, _support=support)
    if kind == "cylinder":
        return fit_cylinder(tris, fn, fc, fa, weights, axis_hints=hints, irls=irls, _support=support)
    if kind == "cone":
        return fit_cone(tris, fn, fc, fa, weights, axis_hints=hints, irls=irls, _support=support)
    if kind == "torus":
        return fit_torus(tris, fn, fc, fa, weights, axis_hints=hints, irls=irls, _support=support)
    if kind == "elliptic_extrusion":
        return fit_elliptic_extrusion(tris, fn, fc, fa, weights)
    return None


def fit_best_primitive(
    triangles: np.ndarray,
    face_normals: np.ndarray | None = None,
    face_centroids: np.ndarray | None = None,
    face_areas: np.ndarray | None = None,
    face_weights: np.ndarray | None = None,
    fit_budget_mm: float = 0.010,
    vertex_budget_mm: float | None = None,
    sagitta_budget_mm: float = 0.015,
    plane_normal_budget_deg: float = 5.0,
    curved_normal_budget_deg: float = 28.0,
    curved_mean_normal_budget_deg: float = 8.0,
    allow_torus: bool = True,
    allow_elliptic: bool = True,
    axis_hints: list[np.ndarray] | None = None,
    kind_prior_probs: np.ndarray | None = None,
    irls: bool = True,
    *,
    _fits: dict[str, FitResult | None] | None = None,
    _support: _Support | None = None,
) -> tuple[FitResult, bool]:
    """Fit analytic primitives and select best using strict tolerance + BIC/MDL simplicity.

    Returns ``(best_fit, passed_strict_budget)``.
    Preference order when passing within budget:
    ``plane < sphere < cylinder < cone < torus < elliptic_extrusion``.
    """
    if face_centroids is None or face_normals is None or face_areas is None:
        c, n, a = _triangle_geometry(triangles)
        face_centroids = c if face_centroids is None else face_centroids
        face_normals = n if face_normals is None else face_normals
        face_areas = a if face_areas is None else face_areas

    v_budget = fit_budget_mm if vertex_budget_mm is None else min(fit_budget_mm, vertex_budget_mm)

    # 1. Plane first (fastest + simplest!)
    fits = {} if _fits is None else _fits

    support = _support

    def candidate(kind: str) -> FitResult | None:
        nonlocal support
        if kind not in fits:
            if kind != "plane" and support is None:
                support = _Support(triangles, face_normals, face_centroids, face_areas, face_weights)
                support.diag = patch_diag
            fits[kind] = _fit_candidate(
                kind, triangles, face_normals, face_centroids, face_areas,
                face_weights, axis_hints, irls, support,
            )
        return fits[kind]

    pl = candidate("plane")
    assert pl is not None

    def passes(fr: FitResult | None) -> bool:
        if fr is None:
            return False
        if fr.max_vertex_error_mm > v_budget:
            return False
        if fr.kind == "plane":
            if fr.max_interior_error_mm > v_budget:
                return False
            if (
                fr.max_normal_error_deg <= plane_normal_budget_deg
                and fr.mean_normal_error_deg <= 2.5
            ):
                return True
            # Near-exact geometric plane with isolated sliver normal noise
            return (
                fr.max_interior_error_mm <= min(0.0025, 0.25 * fit_budget_mm)
                and fr.p95_normal_error_deg <= 2.0
                and fr.mean_normal_error_deg <= 1.0
            )
        # Curved primitive: allow exact-vertex coarse-tessellation sagitta up to sagitta_budget_mm
        # (strictly gated on <= 1.5 um vertex error AND <= 3 deg mean normal error AND <= 0.015 mm
        # interior error, so faceted bevels with 0.3+ mm sagitta can NEVER pass while exact large-R
        # CAD ball joints like R=19mm with 0.0118 mm sagitta accept cleanly in 10ms!).
        within_err = fr.max_interior_error_mm <= fit_budget_mm or (
            fr.max_vertex_error_mm <= min(0.0015, 0.20 * fit_budget_mm)
            and fr.mean_normal_error_deg <= 3.0
            and fr.max_interior_error_mm <= max(fit_budget_mm, sagitta_budget_mm)
        )
        if not within_err:
            return False
        # Reject absurd huge-radius curved overfit when patch is essentially planar,
        # and reject ultra-shallow sphere caps (< ~4.8 deg angular span: R > 12*diag)
        # which are hostile to OCCT/SMLib and almost never true CAD spheres.
        rad = float(fr.params.get("radius", fr.params.get("major_radius", 0.0)))
        if fr.kind == "sphere" and rad > 12.0 * max(patch_diag, 1e-6):
            return False
        if fr.kind == "torus":
            maj_r = float(fr.params.get("major_radius", 0.0))
            min_r = float(fr.params.get("minor_radius", 0.0))
            if maj_r < min_r * 1.08 - 1e-9 or (maj_r - min_r) < 0.05 - 1e-9:
                return False
        if rad > max(400.0, 20.0 * patch_diag) and pl.max_interior_error_mm <= 1.2 * fit_budget_mm:
            return False
        return (
            fr.max_normal_error_deg <= curved_normal_budget_deg
            and fr.mean_normal_error_deg <= curved_mean_normal_budget_deg
        )

    if passes(pl):
        return pl, True

    candidates: list[FitResult] = [pl]

    # Guard: tiny patches (< 6 tris) should not overfit curved quadrics
    if len(triangles) < 6:
        return pl, False

    bbox = triangles.reshape(-1, 3)
    patch_diag = (support.diag if support is not None else
                  _diagonal(bbox))
    # 2. Sphere & Cylinder (4 & 5 DOF)
    sph = candidate("sphere")
    cyl = candidate("cylinder")
    # Prepare Chebyshev L_inf radius-centered cylinder candidate (applied ONLY as a guarded
    # tie-breaker after cone is also evaluated, so a tilted cylinder can never steal a true 45 deg cone!).
    for fr in (sph, cyl):
        if fr is not None:
            candidates.append(fr)

    # Anti-sphere-false-positive rule:
    # A short cylinder or narrow cone ring can accidentally fit a huge sphere.
    # If cylinder passes cleanly, prefer cylinder unless sphere is markedly tighter.
    if passes(cyl) and (
        not passes(sph) or cyl.rms_error_mm <= 1.25 * sph.rms_error_mm
    ):
        return cyl, True

    # 3. Cone (6 DOF) - ALWAYS test cone even if sphere passed, to avoid
    # narrow bevel/cone bands being misclassified as large-radius spheres!
    cone = candidate("cone")
    if cone is not None:
        candidates.append(cone)

    if passes(sph):
        # Override sphere with cone if cone is tighter (true chamfer/cone band)
        if passes(cone) and cone.rms_error_mm <= 0.85 * sph.rms_error_mm:
            return cone, True
        return sph, True

    cyl_cheb: FitResult | None = None
    if cyl is not None and not passes(cyl) and cyl.max_normal_error_deg <= curved_normal_budget_deg:
        pts_u = triangles.reshape(-1, 3)
        sd_c = signed_distance_points("cylinder", cyl.params, pts_u)
        shift_c = 0.5 * (float(np.min(sd_c)) + float(np.max(sd_c)))
        if abs(shift_c) >= 1e-7:
            sgn_c = 1.0 if bool(cyl.params.get("outward", True)) else -1.0
            new_r_c = float(cyl.params["radius"]) + sgn_c * shift_c
            if new_r_c > 1e-4:
                cand_p = dict(cyl.params)
                cand_p["radius"] = new_r_c
                cc = evaluate_primitive(
                    "cylinder", cand_p, triangles, face_normals, face_centroids, face_areas
                )
                if cc is not None and cc.max_vertex_error_mm < cyl.max_vertex_error_mm:
                    cyl_cheb = cc
    # Guarded Chebyshev cylinder rescue: rescues true cylinders with slightly one-sided L2 chord
    # error without EVER letting a tilted cylinder steal a true high-angle cone or swallow stray faces!
    if (
        cyl_cheb is not None
        and cyl is not None
        and passes(cyl_cheb)
        and cyl_cheb.max_vertex_error_mm <= 0.85 * v_budget
        and cyl_cheb.max_interior_error_mm <= 1.05 * cyl.max_interior_error_mm
    ):
        if not passes(cone):
            return cyl_cheb, True
        assert cone is not None
        ha_deg_c = float(np.degrees(float(cone.params.get("half_angle", 0.0))))
        if (
            ha_deg_c < 0.75
            or (
                cyl_cheb.rms_error_mm <= 1.12 * cone.rms_error_mm
                and cyl_cheb.max_interior_error_mm <= 1.08 * cone.max_interior_error_mm
            )
        ):
            return cyl_cheb, True

    if passes(cone):
        # Anti-pseudo-cone guard: reject ultra-shallow (< 0.75 deg) numerical-noise cones
        # whenever a true 5-DOF cylinder fits within a tight tolerance margin.
        best_cyl = cyl_cheb if (cyl_cheb is not None and cyl_cheb.max_vertex_error_mm < (cyl.max_vertex_error_mm if cyl else 1e9)) else cyl
        ha_deg = float(np.degrees(float(cone.params.get("half_angle", 0.0))))
        if (
            best_cyl is not None
            and ha_deg < 0.75
            and best_cyl.max_vertex_error_mm <= 1.15 * v_budget
            and best_cyl.max_interior_error_mm <= fit_budget_mm
            and best_cyl.max_normal_error_deg <= curved_normal_budget_deg
            and best_cyl.mean_normal_error_deg <= curved_mean_normal_budget_deg
        ):
            return best_cyl, True
        return cone, True

    # 4. Torus (7 DOF)
    if allow_torus:
        tor = candidate("torus")
        if tor is not None:
            candidates.append(tor)
            if passes(tor):
                return tor, True

    # 5. Elliptic extrusion (only if allowed and ruled)
    if allow_elliptic and len(triangles) >= 12:
        ell = fit_elliptic_extrusion(
            triangles, face_normals, face_centroids, face_areas, face_weights
        )
        if ell is not None:
            candidates.append(ell)
            if passes(ell):
                return ell, True

    # None passed strict budget: return lowest BIC-penalized error candidate
    # (Optional soft neural prior bonus breaks close ties only)
    prior_map: dict[str, float] = {}
    if kind_prior_probs is not None and len(kind_prior_probs) >= 5:
        for i, kname in enumerate(("plane", "cylinder", "cone", "sphere", "torus")):
            prior_map[kname] = float(kind_prior_probs[i])

    def score(fr: FitResult) -> float:
        dof_pen = 1.0 + 0.04 * (PRIMITIVE_DOF[fr.kind] - 3)
        norm_pen = 1.0 + max(0.0, fr.mean_normal_error_deg - 10.0) * 0.05
        prior_bonus = 1.0 - 0.08 * prior_map.get(fr.kind, 0.0)
        return (fr.max_interior_error_mm + 2.0 * fr.rms_error_mm) * dof_pen * norm_pen * prior_bonus

    best = min(candidates, key=score)
    return best, False
