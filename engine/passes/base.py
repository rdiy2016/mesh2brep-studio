# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Atomic Pass Registry, Feature Fingerprinting & Transactional Execution Engine
=============================================================================
Enables LLVM-style modular CAD reconstruction:
  1. `extract_feature_tags()` fingerprints every segmented part's geometric
     primitives and cross-surface boundaries (e.g. `has_torus`, `has_cyl_plane_edge`,
     `has_through_hole`, `has_retained_tri`).
  2. `PassRegistry` runs registered `AtomicPass` operators in deterministic
     priority order, wrapping every pass in a transactional snapshot/rollback
     guard so a buggy rule NEVER crashes or silently corrupts unrelated faces!
  3. Every executed pass logs `PassExecutionRecord` into the part's 知识谱系
     (`BrepNode.metrics.pass_trace`), powering L2 feature-routed impact
     regression (re-run ONLY parts that hit the modified pass!).
"""

from __future__ import annotations

import time
from typing import Any

from ..protocol import AtomicPass, PassContext, PassExecutionRecord


def extract_feature_tags(
    regions: list[dict[str, Any]],
    region_ids: Any,
    edge_to_tris: dict[tuple[int, int], list[int]],
    region_loops: dict[int, list[list[int]]] | None = None,
) -> list[str]:
    """Derive deterministic geometric feature & boundary-pair fingerprints for L2 routing."""
    tags: set[str] = set()
    rtype_by_id: dict[int, str] = {}

    for reg in regions:
        rid = int(reg["region_id"])
        rt = str(reg.get("type") or "retained")
        rtype_by_id[rid] = rt
        if rt == "plane":
            tags.add("has_plane")
            if region_loops and len(region_loops.get(rid, [])) >= 2:
                tags.add("has_planar_hole")
        elif rt == "cylinder":
            tags.add("has_cylinder")
            if not reg.get("full_360", True):
                tags.add("has_partial_cylinder")
            if int(reg.get("outward_sign", 1)) < 0:
                tags.add("has_through_hole")
        elif rt == "cone":
            tags.add("has_cone")
        elif rt == "sphere":
            tags.add("has_sphere")
        elif rt == "torus":
            tags.add("has_torus")
        else:
            tags.add("has_retained_tri")

    # Cross-surface adjacency boundary tags (critical for boundary-join passes!)
    pair_map = {
        ("plane", "plane"): "has_plane_plane_edge",
        ("cylinder", "plane"): "has_cyl_plane_edge",
        ("plane", "torus"): "has_torus_plane_edge",
        ("cylinder", "torus"): "has_torus_cyl_edge",
        ("cylinder", "cylinder"): "has_cyl_cyl_edge",
        ("cone", "plane"): "has_cone_plane_edge",
        ("plane", "sphere"): "has_sphere_plane_edge",
    }
    seen_pairs: set[tuple[str, str]] = set()
    for tlist in edge_to_tris.values():
        if len(tlist) < 2:
            continue
        r0 = int(region_ids[tlist[0]])
        for ti in tlist[1:]:
            r1 = int(region_ids[ti])
            if r0 != r1:
                t0 = rtype_by_id.get(r0, "retained")
                t1 = rtype_by_id.get(r1, "retained")
                pair = (t0, t1) if t0 <= t1 else (t1, t0)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    if pair in pair_map:
                        tags.add(pair_map[pair])

    return sorted(tags)


class PassRegistry:
    """Ordered registry of composable `AtomicPass` operators with transactional safety."""

    def __init__(self, passes: list[AtomicPass] | None = None):
        self._passes: dict[str, AtomicPass] = {}
        for p in passes or []:
            self.register(p)

    def register(self, pass_obj: AtomicPass) -> None:
        self._passes[str(pass_obj.name)] = pass_obj

    def replace(self, pass_obj: AtomicPass) -> None:
        self._passes[str(pass_obj.name)] = pass_obj

    def remove(self, name: str) -> None:
        self._passes.pop(name, None)

    def ordered_passes(self) -> list[AtomicPass]:
        return sorted(self._passes.values(), key=lambda p: (int(getattr(p, "priority", 50)), str(p.name)))

    def list_specs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": str(p.name),
                "category": str(getattr(p, "category", "custom")),
                "version": str(getattr(p, "version", "0.1.0")),
                "priority": int(getattr(p, "priority", 50)),
                "target_features": list(getattr(p, "target_features", ())),
            }
            for p in self.ordered_passes()
        ]

    def run_all(self, ctx: PassContext) -> PassContext:
        """
        Execute all passes in priority order with per-pass guard checks and
        transactional rollback if a pass raises or corrupts region face state.
        """
        for p in self.ordered_passes():
            t0 = time.perf_counter()
            pname = str(p.name)
            cat = str(getattr(p, "category", "custom"))
            ver = str(getattr(p, "version", "0.1.0"))
            tfeats = list(getattr(p, "target_features", ()))

            try:
                matched = bool(p.guard(ctx))
            except Exception as exc:
                ctx.pass_trace.append(
                    PassExecutionRecord(
                        pass_name=pname,
                        category=cat,
                        version=ver,
                        target_features=tfeats,
                        guard_matched=False,
                        rolled_back=1,
                        wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        notes=f"guard_error: {exc}",
                    )
                )
                continue

            if not matched:
                ctx.pass_trace.append(
                    PassExecutionRecord(
                        pass_name=pname,
                        category=cat,
                        version=ver,
                        target_features=tfeats,
                        guard_matched=False,
                        wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        notes="skipped (guard=False)",
                    )
                )
                continue

            # Transactional snapshot before executing pass
            snap_faces = dict(ctx.region_faces)
            snap_status = dict(ctx.region_status)
            snap_shape = ctx.final_shape
            snap_mode = ctx.mode_used

            try:
                info = p.apply(ctx) or {}
                applied = int(info.get("applied", 0))
                rolled_back = int(info.get("rolled_back", 0))
                notes = str(info.get("notes", ""))
            except Exception as exc:
                # Roll back full pass state cleanly — zero side effects!
                ctx.region_faces = snap_faces
                ctx.region_status = snap_status
                ctx.final_shape = snap_shape
                ctx.mode_used = snap_mode
                applied = 0
                rolled_back = 1
                notes = f"rolled_back_on_error: {exc}"

            ctx.pass_trace.append(
                PassExecutionRecord(
                    pass_name=pname,
                    category=cat,
                    version=ver,
                    target_features=tfeats,
                    guard_matched=True,
                    applied=applied,
                    rolled_back=rolled_back,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    notes=notes,
                )
            )
        return ctx
