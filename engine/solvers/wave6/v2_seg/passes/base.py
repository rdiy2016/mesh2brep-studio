# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""AtomicPass protocol, feature fingerprinting, and transactional rollback for Stage 1 `v2_seg`."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class SegPassExecutionRecord:
    """Telemetry record for one Stage 1 SegAtomicPass execution."""

    pass_name: str
    category: str
    phase: str
    version: str
    target_features: list[str] = field(default_factory=list)
    guard_matched: bool = False
    applied: int = 0
    rolled_back: int = 0
    wall_ms: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_seg_feature_tags(feat: Any) -> list[str]:
    """Extract fast Stage 1 geometric mesh fingerprints from MeshFeatures."""
    tags: set[str] = set()
    dihedral = np.asarray(getattr(feat, "dihedral_deg", ()), dtype=np.float64)
    sharp = np.asarray(getattr(feat, "is_sharp_barrier", ()), dtype=bool)
    k1 = np.abs(np.asarray(getattr(feat, "k1_smooth", ()), dtype=np.float64))

    if len(dihedral) > 0:
        if np.any(sharp):
            tags.add("seg_has_sharp_edges")
        smooth = ~sharp
        if np.any(smooth):
            sd = dihedral[smooth]
            if np.any(sd < 0.25):
                tags.add("seg_has_planar_facets")
            # Ruled cylindrical/conical CAD strips exhibit regular smooth bends (1..12 deg)
            n_strip = int(np.count_nonzero((sd >= 1.0) & (sd <= 12.0)))
            if n_strip >= 16:
                tags.add("seg_has_ruled_strips")
            if np.any(sd >= 0.5):
                tags.add("seg_has_smooth_curved")
    if len(k1) > 0 and float(np.percentile(k1, 90)) > 0.02:
        tags.add("seg_has_high_curvature")
    if int(getattr(feat, "num_smooth_ccs", 0)) > 0:
        tags.add("seg_has_smooth_ccs")
    return sorted(tags)


@dataclass
class SegPassContext:
    """Shared transactional state flowing through Stage 1 SegAtomicPasses."""

    phase: str
    feat: Any
    cfg: Any
    source_path: str = "<memory>"
    source_sha256: str = ""
    used_neural_priors: bool = False
    t0: float = 0.0
    remaining_ccs: list[np.ndarray] = field(default_factory=list)
    patches: list[Any] = field(default_factory=list)
    seg: Any = None
    feature_tags: list[str] = field(default_factory=list)
    pass_trace: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    face_pass_mask: Any = None
    pass_bit_names: list[str] = field(default_factory=list)


@runtime_checkable
class SegAtomicPass(Protocol):
    name: str
    category: str
    phase: str
    version: str
    priority: int
    target_features: tuple[str, ...]

    def guard(self, ctx: SegPassContext) -> bool: ...

    def apply(self, ctx: SegPassContext) -> dict[str, Any]: ...


def _verify_partition_coverage(ctx: SegPassContext) -> bool:
    """Verify every mesh triangle is accounted for exactly once across remaining_ccs + patches."""
    n_faces = len(ctx.feat.faces)
    chunks: list[np.ndarray] = []
    for arr in ctx.remaining_ccs:
        if len(arr) > 0:
            chunks.append(np.asarray(arr, dtype=np.int32))
    for p in ctx.patches:
        if len(p.faces) > 0:
            chunks.append(np.asarray(p.faces, dtype=np.int32))
    if not chunks:
        return n_faces == 0
    all_f = np.concatenate(chunks)
    if len(all_f) != n_faces:
        return False
    seen = np.zeros(n_faces, dtype=bool)
    seen[all_f] = True
    return bool(np.all(seen))


def _snapshot_face_signature(ctx: SegPassContext) -> tuple[np.ndarray, np.ndarray]:
    """Return `(patch_id_per_face, kind_code_per_face)` for automatic O(N) per-surface pass provenance."""
    n = len(ctx.feat.faces)
    pid = np.full(n, -1, dtype=np.int32)
    kcode = np.full(n, -1, dtype=np.int8)
    kmap = {"plane": 0, "cylinder": 1, "cone": 2, "sphere": 3, "torus": 4, "retained_facet": 5}
    for i, p in enumerate(ctx.patches):
        if len(p.faces) > 0:
            pid[p.faces] = i
            kcode[p.faces] = kmap.get(str(p.kind), 6)
    return pid, kcode


def _record_pass_provenance(
    ctx: SegPassContext,
    pass_name: str,
    before_sig: tuple[np.ndarray, np.ndarray],
    after_sig: tuple[np.ndarray, np.ndarray],
    phase: str,
) -> None:
    """Tag every mesh triangle whose assignment/kind/patch-size changed during this pass."""
    n = len(ctx.feat.faces)
    if ctx.face_pass_mask is None:
        ctx.face_pass_mask = np.zeros(n, dtype=np.uint32)
    if pass_name not in ctx.pass_bit_names:
        if len(ctx.pass_bit_names) >= 31:
            return
        ctx.pass_bit_names.append(pass_name)
    bit = np.uint32(1 << ctx.pass_bit_names.index(pass_name))
    b_pid, b_kc = before_sig
    a_pid, a_kc = after_sig

    if phase in ("pre_decompose", "decompose"):
        # Newly assigned from remaining_ccs (-1 -> >=0) or kind changed
        changed = ((b_pid < 0) & (a_pid >= 0)) | (b_kc != a_kc)
    elif phase in ("post_decompose", "merge"):
        # Kind changed OR patch size grew/shrunk (merged or re-clustered)
        b_cnt = np.bincount(np.maximum(b_pid, 0), minlength=max(int(b_pid.max()) + 1, 1))
        a_cnt = np.bincount(np.maximum(a_pid, 0), minlength=max(int(a_pid.max()) + 1, 1))
        b_sz = np.where(b_pid >= 0, b_cnt[np.maximum(b_pid, 0)], 0)
        a_sz = np.where(a_pid >= 0, a_cnt[np.maximum(a_pid, 0)], 0)
        changed = (b_kc != a_kc) | (b_sz != a_sz)
    else:
        changed = np.zeros(n, dtype=bool)

    if np.any(changed):
        ctx.face_pass_mask[changed] |= bit


class SegPassRegistry:
    """Priority-ordered Stage 1 SegAtomicPass registry with transactional rollback."""

    def __init__(self) -> None:
        self._passes: list[SegAtomicPass] = []

    def register(self, p: SegAtomicPass) -> None:
        self._passes = [x for x in self._passes if x.name != p.name]
        self._passes.append(p)
        self._passes.sort(key=lambda x: (int(getattr(x, "priority", 50)), str(x.name)))

    def replace(self, name: str, p: SegAtomicPass) -> None:
        self.remove(name)
        self.register(p)

    def remove(self, name: str) -> None:
        self._passes = [x for x in self._passes if x.name != name]

    def list_specs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": str(p.name),
                "category": str(p.category),
                "phase": str(p.phase),
                "version": str(p.version),
                "priority": int(p.priority),
                "target_features": list(getattr(p, "target_features", ())),
            }
            for p in self._passes
        ]

    def run_phase(self, phase: str, ctx: SegPassContext) -> list[SegPassExecutionRecord]:
        ctx.phase = phase
        records: list[SegPassExecutionRecord] = []
        for p in self._passes:
            if str(p.phase) != phase:
                continue
            t0 = time.perf_counter()
            matched = False
            try:
                matched = bool(p.guard(ctx))
            except Exception as exc:
                rec = SegPassExecutionRecord(
                    pass_name=str(p.name),
                    category=str(p.category),
                    phase=phase,
                    version=str(p.version),
                    target_features=list(getattr(p, "target_features", ())),
                    guard_matched=False,
                    applied=0,
                    rolled_back=1,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    notes=f"guard error: {exc}",
                )
                records.append(rec)
                ctx.pass_trace.append(rec.to_dict())
                continue

            if not matched:
                rec = SegPassExecutionRecord(
                    pass_name=str(p.name),
                    category=str(p.category),
                    phase=phase,
                    version=str(p.version),
                    target_features=list(getattr(p, "target_features", ())),
                    guard_matched=False,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
                records.append(rec)
                ctx.pass_trace.append(rec.to_dict())
                continue

            # Snapshot before transactional execution
            snap_ccs = [arr.copy() for arr in ctx.remaining_ccs]
            snap_patches = list(ctx.patches)
            snap_seg = ctx.seg
            before_sig = _snapshot_face_signature(ctx) if phase != "finalize" else None
            try:
                res = p.apply(ctx) or {}
                if phase in ("pre_decompose", "decompose", "post_decompose", "merge"):
                    if not _verify_partition_coverage(ctx):
                        raise RuntimeError("partition coverage invariant violated (dropped or duplicated faces)")
                    if before_sig is not None:
                        _record_pass_provenance(ctx, str(p.name), before_sig, _snapshot_face_signature(ctx), phase)
                rec = SegPassExecutionRecord(
                    pass_name=str(p.name),
                    category=str(p.category),
                    phase=phase,
                    version=str(p.version),
                    target_features=list(getattr(p, "target_features", ())),
                    guard_matched=True,
                    applied=int(res.get("applied", 0)),
                    rolled_back=int(res.get("rolled_back", 0)),
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    notes=str(res.get("notes", "")),
                )
            except Exception as exc:
                # Atomic rollback on any pass failure or invariant violation
                ctx.remaining_ccs = snap_ccs
                ctx.patches = snap_patches
                ctx.seg = snap_seg
                rec = SegPassExecutionRecord(
                    pass_name=str(p.name),
                    category=str(p.category),
                    phase=phase,
                    version=str(p.version),
                    target_features=list(getattr(p, "target_features", ())),
                    guard_matched=True,
                    applied=0,
                    rolled_back=1,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    notes=f"rolled back: {exc}",
                )
            records.append(rec)
            ctx.pass_trace.append(rec.to_dict())
        return records
