"""Frozen v2.0 data contract for Unified Quadric VSA segmentation and analytic primitives.

Shared interface between:
- ``engine.solvers.wave6.v2_seg`` (segmentation & analytic primitive fitting)
- ``engine.solvers.wave6.v2_brep`` (GlobFit regularization & exact-intersection B-Rep builder)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from engine.solvers.wave6.mesh_input import prepare_mesh

SCHEMA_VERSION = "v2.0"

ANALYTIC_KINDS = (
    "plane",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "elliptic_extrusion",
)
VALID_KINDS = ANALYTIC_KINDS + ("retained_facet",)

NEURAL_PRIMITIVE_CLASSES = (
    "plane",
    "cylinder",
    "cone",
    "sphere",
    "torus",
    "freeform",
)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_faces(faces: np.ndarray) -> str:
    arr = np.ascontiguousarray(faces, dtype=np.int32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def load_prepared_mesh(
    path: str | Path, tolerance_mm: float = 0.02
) -> tuple[trimesh.Trimesh, dict[str, Any] | None]:
    """Deterministically load and weld an STL using wave6.mesh_input.prepare_mesh."""
    raw = trimesh.load(str(path), force="mesh")
    if isinstance(raw, trimesh.Scene):
        raw = trimesh.util.concatenate(tuple(raw.geometry.values()))
    return prepare_mesh(raw, tolerance_mm, repair_slivers=True)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _validate_params(kind: str, params: dict[str, Any]) -> None:
    if kind not in VALID_KINDS:
        raise ValueError(f"Unknown primitive kind: {kind!r}")
    if kind == "retained_facet":
        return
    required = {
        "plane": ("origin", "normal"),
        "cylinder": ("origin", "axis", "radius", "outward"),
        "cone": ("apex", "axis", "half_angle", "outward"),
        "sphere": ("center", "radius", "outward"),
        "torus": ("center", "axis", "major_radius", "minor_radius", "outward"),
        "elliptic_extrusion": (
            "origin",
            "axis",
            "major_dir",
            "major_radius",
            "minor_radius",
            "outward",
        ),
    }[kind]
    for key in required:
        if key not in params:
            raise ValueError(f"Missing required param {key!r} for kind {kind!r}")


@dataclass
class RegionSpec:
    """One segmented mesh region and its fitted analytic primitive (or retained_facet)."""

    region_id: int
    kind: str
    params: dict[str, Any]
    area_mm2: float
    max_vertex_error_mm: float
    max_interior_error_mm: float
    rms_error_mm: float
    max_normal_error_deg: float
    face_count: int
    face_indices: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": int(self.region_id),
            "kind": str(self.kind),
            "params": _to_jsonable(self.params),
            "area_mm2": float(self.area_mm2),
            "max_vertex_error_mm": float(self.max_vertex_error_mm),
            "max_interior_error_mm": float(self.max_interior_error_mm),
            "rms_error_mm": float(self.rms_error_mm),
            "max_normal_error_deg": float(self.max_normal_error_deg),
            "face_count": int(self.face_count),
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], face_indices: np.ndarray | None = None
    ) -> "RegionSpec":
        return cls(
            region_id=int(data["region_id"]),
            kind=str(data["kind"]),
            params=dict(data["params"]),
            area_mm2=float(data["area_mm2"]),
            max_vertex_error_mm=float(data["max_vertex_error_mm"]),
            max_interior_error_mm=float(data["max_interior_error_mm"]),
            rms_error_mm=float(data["rms_error_mm"]),
            max_normal_error_deg=float(data["max_normal_error_deg"]),
            face_count=int(data["face_count"]),
            face_indices=face_indices,
        )


@dataclass
class AdjacencySpec:
    """Shared boundary between two regions (region_a < region_b)."""

    region_a: int
    region_b: int
    vertex_chains: list[list[int]]
    is_sharp: bool
    mean_dihedral_deg: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_a": int(self.region_a),
            "region_b": int(self.region_b),
            "vertex_chains": [[int(v) for v in ch] for ch in self.vertex_chains],
            "is_sharp": bool(self.is_sharp),
            "mean_dihedral_deg": float(self.mean_dihedral_deg),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdjacencySpec":
        return cls(
            region_a=int(data["region_a"]),
            region_b=int(data["region_b"]),
            vertex_chains=[[int(v) for v in ch] for ch in data["vertex_chains"]],
            is_sharp=bool(data["is_sharp"]),
            mean_dihedral_deg=float(data["mean_dihedral_deg"]),
        )


@dataclass
class SegmentationResult:
    """Complete frozen v2.0 segmentation output consumed by GlobFit + B-Rep builder."""

    schema_version: str
    source_path: str
    source_sha256: str
    tolerance_mm: float
    fit_budget_mm: float
    vertices: np.ndarray
    faces: np.ndarray
    face_region_ids: np.ndarray
    protected_edges: np.ndarray
    regions: list[RegionSpec]
    adjacencies: list[AdjacencySpec]
    metadata: dict[str, Any] = field(default_factory=dict)

    def populate_face_indices(self) -> None:
        """Populate per-region ``face_indices`` arrays from ``face_region_ids``."""
        rids = np.asarray(self.face_region_ids, dtype=np.int32)
        buckets: dict[int, list[int]] = {r.region_id: [] for r in self.regions}
        order = np.argsort(rids, kind="stable")
        sorted_rids = rids[order]
        unique_rids, starts, counts = np.unique(
            sorted_rids, return_index=True, return_counts=True
        )
        by_rid: dict[int, np.ndarray] = {}
        for rid, s, c in zip(unique_rids, starts, counts):
            by_rid[int(rid)] = order[s : s + c].astype(np.int32)
        for r in self.regions:
            r.face_indices = by_rid.get(r.region_id, np.empty(0, dtype=np.int32))

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Expected schema_version {SCHEMA_VERSION!r}, got {self.schema_version!r}"
            )
        verts = np.asarray(self.vertices)
        faces = np.asarray(self.faces)
        rids = np.asarray(self.face_region_ids)
        pedges = np.asarray(self.protected_edges)

        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError(f"Invalid vertices shape: {verts.shape}")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"Invalid faces shape: {faces.shape}")
        if rids.shape != (len(faces),):
            raise ValueError(
                f"face_region_ids shape {rids.shape} does not match faces ({len(faces)},)"
            )
        if np.any(rids < 0):
            raise ValueError("face_region_ids must not contain -1 / negative values")
        if pedges.size > 0 and (pedges.ndim != 2 or pedges.shape[1] != 2):
            raise ValueError(f"Invalid protected_edges shape: {pedges.shape}")
        if pedges.size > 0 and np.any(pedges[:, 0] >= pedges[:, 1]):
            raise ValueError("protected_edges must be sorted (u < v) pairs")

        expected_ids = list(range(len(self.regions)))
        actual_ids = [r.region_id for r in self.regions]
        if actual_ids != expected_ids:
            raise ValueError(
                f"region_id list must be contiguous 0..R-1; got {actual_ids[:10]}..."
            )
        if len(faces) > 0 and int(rids.max()) >= len(self.regions):
            raise ValueError("face_region_ids contains out-of-range region_id")

        counts = np.bincount(rids, minlength=len(self.regions))
        for r in self.regions:
            _validate_params(r.kind, r.params)
            if r.face_count != int(counts[r.region_id]):
                raise ValueError(
                    f"Region {r.region_id} face_count={r.face_count} != bincount={counts[r.region_id]}"
                )
        for adj in self.adjacencies:
            if not (0 <= adj.region_a < adj.region_b < len(self.regions)):
                raise ValueError(
                    f"Invalid adjacency pair ({adj.region_a}, {adj.region_b})"
                )

    def analytic_area_fraction(self) -> float:
        total = sum(r.area_mm2 for r in self.regions)
        if total <= 0:
            return 0.0
        analytic = sum(r.area_mm2 for r in self.regions if r.kind != "retained_facet")
        return float(analytic / total)

    def max_analytic_interior_error(self) -> float:
        errs = [
            r.max_interior_error_mm for r in self.regions if r.kind != "retained_facet"
        ]
        return float(max(errs)) if errs else 0.0

    def kind_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.regions:
            out[r.kind] = out.get(r.kind, 0) + 1
        return out

    def summary(self) -> dict[str, Any]:
        total_area = sum(r.area_mm2 for r in self.regions)
        analytic_faces = sum(
            r.face_count for r in self.regions if r.kind != "retained_facet"
        )
        retained_faces = sum(
            r.face_count for r in self.regions if r.kind == "retained_facet"
        )
        return {
            "num_vertices": int(len(self.vertices)),
            "num_faces": int(len(self.faces)),
            "num_regions": int(len(self.regions)),
            "num_analytic_regions": int(
                sum(1 for r in self.regions if r.kind != "retained_facet")
            ),
            "num_retained_regions": int(
                sum(1 for r in self.regions if r.kind == "retained_facet")
            ),
            "kind_counts": self.kind_counts(),
            "total_area_mm2": float(total_area),
            "analytic_area_pct": float(100.0 * self.analytic_area_fraction()),
            "analytic_face_pct": float(
                100.0 * analytic_faces / max(1, len(self.faces))
            ),
            "retained_faces": int(retained_faces),
            "max_analytic_interior_error_mm": self.max_analytic_interior_error(),
            "num_protected_edges": int(len(self.protected_edges)),
            "num_adjacencies": int(len(self.adjacencies)),
        }


def save_segmentation(
    result: SegmentationResult, out_prefix: str | Path
) -> tuple[Path, Path]:
    """Save ``<prefix>.seg.json`` and ``<prefix>.seg.npz``."""
    result.validate()
    prefix = Path(out_prefix)
    # Strip trailing .seg.json / .seg.npz if caller passed a filename
    name = prefix.name
    if name.endswith(".seg.json"):
        prefix = prefix.with_name(name[: -len(".seg.json")])
    elif name.endswith(".seg.npz"):
        prefix = prefix.with_name(name[: -len(".seg.npz")])

    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_name(prefix.name + ".seg.json")
    npz_path = prefix.with_name(prefix.name + ".seg.npz")

    pedges = np.asarray(result.protected_edges, dtype=np.int32)
    if pedges.size == 0:
        pedges = np.empty((0, 2), dtype=np.int32)

    np.savez_compressed(
        npz_path,
        vertices=np.ascontiguousarray(result.vertices, dtype=np.float64),
        faces=np.ascontiguousarray(result.faces, dtype=np.int32),
        face_region_ids=np.ascontiguousarray(result.face_region_ids, dtype=np.int32),
        protected_edges=np.ascontiguousarray(pedges, dtype=np.int32),
    )

    payload = {
        "schema_version": result.schema_version,
        "source_path": str(result.source_path),
        "source_sha256": str(result.source_sha256),
        "tolerance_mm": float(result.tolerance_mm),
        "fit_budget_mm": float(result.fit_budget_mm),
        "regions": [r.to_dict() for r in result.regions],
        "adjacencies": [a.to_dict() for a in result.adjacencies],
        "metadata": _to_jsonable(
            {k: v for k, v in (result.metadata or {}).items() if not str(k).startswith("_")}
        ),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return json_path, npz_path


def load_segmentation(path: str | Path) -> SegmentationResult:
    """Load ``SegmentationResult`` from ``<prefix>``, ``<prefix>.seg.json``, or ``<prefix>.seg.npz``."""
    p = Path(path)
    name = p.name
    if name.endswith(".seg.json"):
        prefix = p.with_name(name[: -len(".seg.json")])
    elif name.endswith(".seg.npz"):
        prefix = p.with_name(name[: -len(".seg.npz")])
    else:
        prefix = p
    json_path = prefix.with_name(prefix.name + ".seg.json")
    npz_path = prefix.with_name(prefix.name + ".seg.npz")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as data:
        vertices = np.asarray(data["vertices"], dtype=np.float64)
        faces = np.asarray(data["faces"], dtype=np.int32)
        face_region_ids = np.asarray(data["face_region_ids"], dtype=np.int32)
        protected_edges = np.asarray(data["protected_edges"], dtype=np.int32)

    regions = [RegionSpec.from_dict(r) for r in payload["regions"]]
    adjacencies = [AdjacencySpec.from_dict(a) for a in payload.get("adjacencies", [])]
    res = SegmentationResult(
        schema_version=str(payload["schema_version"]),
        source_path=str(payload["source_path"]),
        source_sha256=str(payload["source_sha256"]),
        tolerance_mm=float(payload["tolerance_mm"]),
        fit_budget_mm=float(payload["fit_budget_mm"]),
        vertices=vertices,
        faces=faces,
        face_region_ids=face_region_ids,
        protected_edges=protected_edges.reshape(-1, 2) if protected_edges.size else np.empty((0, 2), dtype=np.int32),
        regions=regions,
        adjacencies=adjacencies,
        metadata=dict(payload.get("metadata", {})),
    )
    res.populate_face_indices()
    res.validate()
    return res


@dataclass
class NeuralPriors:
    """Optional 3D neural segmentation priors contract."""

    source_sha256: str
    faces_sha256: str
    num_faces: int
    primitive_classes: tuple[str, ...]
    face_probs: np.ndarray  # (M, 6) float32
    dual_edges: np.ndarray  # (E, 2) int32, f0 < f1
    same_face_prob: np.ndarray  # (E,) float32 in [0, 1]
    face_embeddings: np.ndarray | None = None  # (M, D) float32

    def validate_for_mesh(
        self, faces: np.ndarray, source_sha256: str | None = None
    ) -> None:
        if len(faces) != self.num_faces:
            raise ValueError(
                f"NeuralPriors num_faces={self.num_faces} != mesh faces={len(faces)}"
            )
        actual_hash = sha256_faces(faces)
        if self.faces_sha256 and self.faces_sha256 != actual_hash:
            raise ValueError(
                f"NeuralPriors faces_sha256 mismatch: {self.faces_sha256} != {actual_hash}"
            )
        if source_sha256 and self.source_sha256 and self.source_sha256 != source_sha256:
            raise ValueError(
                f"NeuralPriors source_sha256 mismatch: {self.source_sha256} != {source_sha256}"
            )

    def dual_edge_prob_map(self) -> dict[tuple[int, int], float]:
        e = np.asarray(self.dual_edges, dtype=np.int32)
        p = np.asarray(self.same_face_prob, dtype=np.float32)
        return {(int(u), int(v)): float(prob) for (u, v), prob in zip(e, p)}


def save_neural_priors(priors: NeuralPriors, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = dict(
        source_sha256=np.array(str(priors.source_sha256)),
        faces_sha256=np.array(str(priors.faces_sha256)),
        num_faces=np.int32(priors.num_faces),
        primitive_classes=np.array(list(priors.primitive_classes)),
        face_probs=np.ascontiguousarray(priors.face_probs, dtype=np.float32),
        dual_edges=np.ascontiguousarray(priors.dual_edges, dtype=np.int32),
        same_face_prob=np.ascontiguousarray(priors.same_face_prob, dtype=np.float32),
    )
    if priors.face_embeddings is not None:
        kwargs["face_embeddings"] = np.ascontiguousarray(
            priors.face_embeddings, dtype=np.float32
        )
    np.savez_compressed(out, **kwargs)
    return out


def load_neural_priors(path: str | Path) -> NeuralPriors:
    with np.load(path, allow_pickle=False) as data:
        emb = (
            np.asarray(data["face_embeddings"], dtype=np.float32)
            if "face_embeddings" in data.files
            else None
        )
        return NeuralPriors(
            source_sha256=str(data["source_sha256"].item()),
            faces_sha256=str(data["faces_sha256"].item()),
            num_faces=int(data["num_faces"].item()),
            primitive_classes=tuple(str(x) for x in data["primitive_classes"].tolist()),
            face_probs=np.asarray(data["face_probs"], dtype=np.float32),
            dual_edges=np.asarray(data["dual_edges"], dtype=np.int32),
            same_face_prob=np.asarray(data["same_face_prob"], dtype=np.float32),
            face_embeddings=emb,
        )


def _trace_vertex_chains(edges: list[tuple[int, int]]) -> list[list[int]]:
    """Trace an undirected set of mesh boundary edges into maximal chains/loops.

    Open chains end at degree != 2 vertices; closed loops repeat v0 at the end.
    """
    if not edges:
        return []
    adj: dict[int, list[int]] = {}
    unique_edges: set[tuple[int, int]] = set()
    for u, v in edges:
        a, b = (u, v) if u < v else (v, u)
        if a == b or (a, b) in unique_edges:
            continue
        unique_edges.add((a, b))
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    for k in adj:
        adj[k].sort()

    used: set[tuple[int, int]] = set()
    chains: list[list[int]] = []

    def mark(u: int, v: int) -> None:
        used.add((u, v) if u < v else (v, u))

    def is_used(u: int, v: int) -> bool:
        return ((u, v) if u < v else (v, u)) in used

    # 1. Start from branch / endpoint vertices (degree != 2)
    endpoints = sorted(v for v, nbrs in adj.items() if len(nbrs) != 2)
    for start in endpoints:
        for nxt in adj[start]:
            if is_used(start, nxt):
                continue
            chain = [start, nxt]
            mark(start, nxt)
            cur = nxt
            while len(adj[cur]) == 2:
                n0, n1 = adj[cur]
                cand = n1 if n0 == chain[-2] else n0
                if is_used(cur, cand):
                    break
                mark(cur, cand)
                chain.append(cand)
                cur = cand
            chains.append(chain)

    # 2. Remaining edges form pure closed loops (all degree == 2)
    for u, v in sorted(unique_edges):
        if is_used(u, v):
            continue
        chain = [u, v]
        mark(u, v)
        cur = v
        while True:
            nxt_cand = None
            for cand in adj[cur]:
                if not is_used(cur, cand):
                    nxt_cand = cand
                    break
            if nxt_cand is None:
                break
            mark(cur, nxt_cand)
            chain.append(nxt_cand)
            cur = nxt_cand
            if cur == u:
                break
        chains.append(chain)

    return chains


def compute_adjacencies(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_region_ids: np.ndarray,
    protected_edges: np.ndarray,
    face_normals: np.ndarray | None = None,
    sharp_angle_deg: float = 20.0,
    *, _topology=None,
) -> list[AdjacencySpec]:
    """Build deterministic region adjacency graph with ordered boundary vertex chains."""
    faces = np.asarray(faces, dtype=np.int32)
    rids = np.asarray(face_region_ids, dtype=np.int32)
    if face_normals is None:
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(cross, axis=1, keepdims=True)
        face_normals = cross / np.where(norm > 1e-15, norm, 1.0)

    if _topology is not None:
        # Features already sorted these half-edges stably by the same
        # undirected keys. Both the pair and dot product are symmetric.
        dual, uv = _topology
        f0, f1 = dual.T
    else:
        # Extract all half-edges -> sort by undirected (u, v)
        n_faces = len(faces)
        e0 = faces[:, [0, 1]]
        e1 = faces[:, [1, 2]]
        e2 = faces[:, [2, 0]]
        all_edges = np.vstack((e0, e1, e2))
        face_idx = np.tile(np.arange(n_faces, dtype=np.int32), 3)
        sorted_uv = np.sort(all_edges, axis=1)
        # Lexicographic sort by (u, v)
        key = sorted_uv[:, 0].astype(np.int64) * (int(len(vertices)) + 1) + sorted_uv[:, 1].astype(np.int64)
        order = np.argsort(key, kind="mergesort")
        key_s = key[order]
        uv_s = sorted_uv[order]
        f_s = face_idx[order]

        # Pairs of adjacent faces sharing an edge
        same = key_s[:-1] == key_s[1:]
        idx = np.flatnonzero(same)
        f0 = f_s[idx]
        f1 = f_s[idx + 1]
        uv = uv_s[idx]

    r0 = rids[f0]
    r1 = rids[f1]
    diff = r0 != r1
    if not np.any(diff):
        return []

    f0 = f0[diff]
    f1 = f1[diff]
    uv = uv[diff]
    r0 = r0[diff]
    r1 = r1[diff]

    ra = np.minimum(r0, r1)
    rb = np.maximum(r0, r1)

    dots = np.clip(np.einsum("ij,ij->i", face_normals[f0], face_normals[f1]), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))

    # Protected edge set
    prot_set: set[int] = set()
    stride = int(len(vertices)) + 1
    if protected_edges is not None and len(protected_edges) > 0:
        pe = np.asarray(protected_edges, dtype=np.int64)
        prot_set = set((pe[:, 0] * stride + pe[:, 1]).tolist())

    pair_edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    pair_angles: dict[tuple[int, int], list[float]] = {}
    pair_prot_count: dict[tuple[int, int], int] = {}

    for a, b, u, v, angle in zip(ra.tolist(), rb.tolist(), uv[:, 0].tolist(),
                                 uv[:, 1].tolist(), angles_deg.tolist()):
        pair = (a, b)
        pair_edges.setdefault(pair, []).append((u, v))
        pair_angles.setdefault(pair, []).append(angle)
        if (u * stride + v) in prot_set:
            pair_prot_count[pair] = pair_prot_count.get(pair, 0) + 1

    out: list[AdjacencySpec] = []
    for pair in sorted(pair_edges.keys()):
        edges = pair_edges[pair]
        ang_list = pair_angles[pair]
        mean_ang = (ang_list[0] if len(ang_list) == 1 else
                    (ang_list[0] + ang_list[1]) * .5 if len(ang_list) == 2 else
                    float(np.mean(ang_list)))
        prot_frac = pair_prot_count.get(pair, 0) / max(1, len(edges))
        is_sharp = bool(prot_frac >= 0.5 or mean_ang >= sharp_angle_deg)
        chains = ([list(edges[0])] if len(edges) == 1 and edges[0][0] < edges[0][1]
                  else _trace_vertex_chains(edges))
        out.append(
            AdjacencySpec(
                region_a=pair[0],
                region_b=pair[1],
                vertex_chains=chains,
                is_sharp=is_sharp,
                mean_dihedral_deg=mean_ang,
            )
        )
    return out
