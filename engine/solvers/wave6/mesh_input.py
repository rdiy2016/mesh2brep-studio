# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Prepare a closed triangle mesh while retaining an untouched verification reference."""
from __future__ import annotations

import numpy as np
import trimesh


def prepare_mesh(source: trimesh.Trimesh, limit: float, *, repair_slivers: bool = False):
    source.merge_vertices()
    keep = source.nondegenerate_faces() & source.unique_faces()
    mesh = source.copy()
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    if mesh.is_watertight or not repair_slivers or not source.is_volume:
        return mesh, None
    mapping = np.arange(len(source.vertices))
    vertices = source.vertices.copy()
    changes = []
    shortest_limit = min(5e-5, limit / 100.0)
    for tri in source.faces[~keep]:
        ab = tri[np.argmin(np.linalg.norm(vertices[tri] - vertices[np.roll(tri, -1)], axis=1))]
        idx = int(np.flatnonzero(tri == ab)[0])
        a, b = int(ab), int(tri[(idx + 1) % 3])
        distance = float(np.linalg.norm(vertices[a] - vertices[b]))
        if a == b or distance > shortest_limit or any(v in (a, b) for c in changes for v in c["vertices"]):
            return mesh, None
        vertices[a] = (vertices[a] + vertices[b]) / 2.0
        mapping[b] = a
        changes.append(dict(vertices=[a, b], length_mm=distance))
    fixed = trimesh.Trimesh(vertices, mapping[source.faces], process=False)
    fixed.update_faces(fixed.nondegenerate_faces() & fixed.unique_faces())
    fixed.remove_unreferenced_vertices()
    if (
        not fixed.is_volume
        or fixed.euler_number != source.euler_number
        or fixed.body_count != source.body_count
        or abs(fixed.volume / source.volume - 1.0) > 1e-6
    ):
        return mesh, None
    return fixed, dict(
        collapsed_edges=changes,
        max_vertex_move_mm=max(c["length_mm"] for c in changes) / 2.0,
        reference="original STL including the sliver triangles",
    )
