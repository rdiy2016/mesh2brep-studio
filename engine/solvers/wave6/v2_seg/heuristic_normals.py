# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Filter oriented triangle normals with a single adaptive bilateral update.

Both public functions return float64 unit vectors in face order. Supply shared
vertex indices so the filter can discover neighboring faces. The smooth graph
and step limits come from the original mesh. Open and nonmanifold edges do
not connect faces. No learned parameters or external data are required.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _norm(x):
    return np.linalg.norm(x, axis=1)


def _turn(a, b):
    return np.arccos(np.clip(_dot(a, b), -1., 1.))


def _dual(faces, vertex_count):
    """Pairs sharing exactly one manifold edge. Leave open/branched edges cut."""
    a = faces.ravel()
    b = faces[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b) * vertex_count + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    runs = np.r_[0, 1 + np.flatnonzero(np.diff(key[order])), len(order)]
    pair = runs[:-1][np.diff(runs) == 2]
    return order[pair] // 3, order[pair + 1] // 3


def _step(a, b, fraction, limit):
    """Walk the shorter great-circle arc, subject to a per-face angle bound."""
    cos = _dot(a, b)
    tangent = b - cos[:, None] * a
    sine = _norm(tangent)
    theta = np.minimum(limit, fraction * np.arctan2(sine, cos))
    factor = np.divide(np.sin(theta), sine, out=np.zeros_like(sine), where=sine > 0)
    v = np.cos(theta)[:, None] * a + factor[:, None] * tangent
    v /= _norm(v)[:, None]
    return np.where((theta > 0)[:, None], v, a)


def _adaptive(i, j, raw, spread, aspect, hybrid):
    """Estimate support on each component of the unmodified smooth graph."""
    m = len(raw)
    adj = csr_matrix((np.ones(len(i)), (i, j)), shape=(m, m))
    count, cc = connected_components(adj, directed=False)
    degree = np.diff(adj.indptr)
    size = np.bincount(cc)

    def fraction(mask):
        return np.bincount(cc, weights=mask) / size

    # Most faces of a one-triangle-wide strip have just two usable neighbors.
    # Require a sustained gentle turn and enough well-shaped triangles.
    radians = _turn(raw[i], raw[j])
    links = np.maximum(1, np.bincount(cc[i], minlength=count))

    def mean(x):
        return np.bincount(cc[i], weights=x, minlength=count) / links

    bend = mean(radians)
    strip = ((size >= 48) & (fraction(degree == 2) > .95) &
             (fraction(aspect < 16) > .8) &
             (bend > np.deg2rad(.25)) & (bend < np.deg2rad(.75)) &
             (mean(radians < np.deg2rad(.05)) < .2))
    irregular = mean(radians**2) > 2 * bend**2
    strip_step = np.where(irregular, 1., .75)

    # For sheets update only fully supported faces. Reject components where
    # at least a fifth of the triangles are severe slivers.
    slivers = fraction(aspect > 128)
    sheet = (fraction(degree == 3) > .5) & (slivers < .2)
    if hybrid:
        # Reject abrupt transitions dominated by extremely thin triangles.
        extreme = fraction(aspect > 256)
        sheet &= (size >= 48) & ((slivers <= .1) | (extreme < .9 * slivers))
    interior = sheet[cc] & (degree == 3) & (spread < np.deg2rad(10.))
    # Extend support only when many triangles are too thin for a balanced
    # first ring. Such neighborhoods also need a spatial and area cap.
    wide = hybrid & interior & (slivers[cc] > .1)
    step = np.where(strip[cc], strip_step[cc], np.where(wide, .75, .5 * interior))
    return step, strip[cc], wide


def _extend(i, j, raw, cutoff, expand):
    """Replace selected rows by distinct neighbors within two smooth hops."""
    m = len(raw)
    adj = csr_matrix((np.ones(len(i)), (i, j)), shape=(m, m))
    rows = np.flatnonzero(expand)
    first = adj[rows]
    u, t = (first + first @ adj).nonzero()
    u = rows[u]
    accept = (u != t) & (_turn(raw[u], raw[t]) < cutoff)
    keep = ~expand[i]
    return np.r_[i[keep], u[accept]], np.r_[j[keep], t[accept]]


def _diffuse(raw, i, j, weight, step, limit, iterations, sigma):
    """Normalize the weighted sum, fall back to the previous field if empty."""
    m = len(raw)
    n = raw
    for _ in range(iterations):
        theta = _turn(n[i], n[j])
        w = weight * np.exp(-.5 * (theta / np.deg2rad(sigma))**2)
        total = np.column_stack([np.bincount(i, w * z[j], minlength=m) for z in n.T])
        size = _norm(total)
        endpoint = np.divide(total, size[:, None], out=n.copy(), where=size[:, None] > 0)
        n = _step(n, endpoint, step, limit)
        if iterations > 1:
            n = _step(raw, n, 1., limit)
    return n


def _filter(vertices, faces, *, rings=1, iterations=1, alpha=.5, spatial=None,
            area_cap=np.inf, sigma=10., gate="open", protect=False):
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if not f.size:
        return np.empty((0, 3))
    if f.ndim != 2 or f.shape[1] != 3 or v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("Expected vertices and triangular faces with three columns")
    if f.min() < 0 or f.max() >= len(v) or not np.isfinite(v).all():
        raise ValueError("Invalid vertices or indices")
    tri = v[f]
    e = tri[:, 1] - tri[:, 0]
    h = tri[:, 2] - tri[:, 0]
    cross = np.cross(e, h)
    twice_area = _norm(cross)
    if np.any(twice_area == 0):
        raise ValueError("Zero-area triangles have no oriented unit normal")
    raw = cross / twice_area[:, None]
    area = twice_area / twice_area.mean()
    sides = (_norm(e), _norm(h), _norm(h - e))
    length = (sides[0] + sides[1] + sides[2]) / 3
    m = len(f)
    x, y = _dual(f, len(v))
    angle = _turn(raw[x], raw[y])
    cutoff = np.deg2rad(22.)
    smooth = angle < cutoff
    limit = np.full(m, np.deg2rad(15.))
    if protect:
        # By the triangle inequality the two endpoint turns together cannot
        # change which side of the crease cutoff an edge lies on.
        margin = .49 * np.abs(angle - cutoff)
        np.minimum.at(limit, x, margin)
        np.minimum.at(limit, y, margin)

    i = np.r_[x[smooth], y[smooth]]
    j = np.r_[y[smooth], x[smooth]]
    gain = np.ones(m)
    strip = None
    wide = np.zeros(m, dtype=bool)
    if gate != "open":
        spread = np.zeros(m)
        np.maximum.at(spread, i, _turn(raw[i], raw[j]))
        gain = (spread > np.deg2rad(.05)).astype(float)
        if gate == "interior":
            gain *= (np.bincount(i, minlength=m) == 3) & (spread < np.deg2rad(10.))
        if gate in ("adaptive", "hybrid"):
            longest = np.maximum.reduce(sides)
            aspect = 2 * longest**2 / twice_area
            step, strip, wide = _adaptive(i, j, raw, spread, aspect, gate == "hybrid")
            gain *= step

    if rings == 2 or wide.any():
        expand = np.ones(m, dtype=bool) if rings == 2 else wide
        i, j = _extend(i, j, raw, cutoff, expand)

    weight = np.minimum(area[j] / area[i], area_cap)
    if strip is not None:
        capped = strip[i] | wide[i]
        weight[capped] = np.minimum(weight[capped], 4.)
    if wide.any():
        center = tri.mean(axis=1)
        chosen = wide[i]
        u, t = i[chosen], j[chosen]
        distance = _norm(center[t] - center[u]) / length[u]
        weight[chosen] *= np.exp(-.5 * distance**2)
    if spatial is not None:
        center = tri.mean(axis=1)
        distance = _norm(center[j] - center[i]) / length[i]
        weight *= np.exp(-.5 * (distance / spatial)**2)
    return _diffuse(raw, i, j, weight, alpha * gain, limit, iterations, sigma)


def denoise_mesh_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return (M, 3) unit face normals in triangle order, without changing inputs.

    Use finite vertices and consistently wound, nondegenerate triangles.
    Zero-area triangles raise ValueError because they have no raw direction.
    """
    return _filter(vertices, faces, gate="hybrid", alpha=1., protect=True)


def apply_heuristic_normals(vertices, faces, *, out=None):
    """Return filtered normals for a mesh or write them into a supplied array.

    Parameters
    ----------
    vertices : array_like, shape (N, 3)
        Finite Cartesian coordinates in any consistent unit.
    faces : integer array_like, shape (M, 3)
        Zero-based vertex indices of consistently wound triangles.
    out : numpy.ndarray, optional
        Writable float64 buffer of shape (M, 3), separate from the inputs.
        When supplied, this same buffer is returned.

    Raises
    ------
    ValueError
        For invalid indices, zero-area triangles or an incompatible buffer.
    """
    normals = denoise_mesh_normals(vertices, faces)
    if out is None:
        return normals
    if (not isinstance(out, np.ndarray) or out.shape != normals.shape
            or out.dtype != normals.dtype or not out.flags.writeable
            or np.may_share_memory(out, vertices) or np.may_share_memory(out, faces)):
        raise ValueError("Expected a separate writable float64 array of shape (M, 3)")
    np.copyto(out, normals)
    return out
