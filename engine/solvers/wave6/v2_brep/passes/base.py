"""AtomicPass protocol, feature fingerprinting, and transactional rollback for v2_brep."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import time
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class V2PassExecutionRecord:
    """Telemetry record for one AtomicPass execution in v2_brep."""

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


def extract_v2_feature_tags(seg: Any) -> list[str]:
    """Extract deterministic geometric & adjacency fingerprints from a SegmentationResult."""
    tags: set[str] = set()
    kind_by_id: dict[int, str] = {}

    for reg in getattr(seg, "regions", ()) or ():
        rid = int(reg.region_id)
        k = str(getattr(reg, "kind", "retained_facet")).lower()
        kind_by_id[rid] = k
        if k == "plane":
            tags.add("has_plane")
        elif k == "cylinder":
            tags.add("has_cylinder")
            params = getattr(reg, "params", {}) or {}
            if params.get("outward") is False:
                tags.add("has_through_hole")
        elif k == "cone":
            tags.add("has_cone")
        elif k == "sphere":
            tags.add("has_sphere")
        elif k == "torus":
            tags.add("has_torus")
        else:
            tags.add("has_retained_tri")

    pair_map = {
        ("plane", "plane"): "has_plane_plane_edge",
        ("cylinder", "plane"): "has_cyl_plane_edge",
        ("cone", "plane"): "has_cone_plane_edge",
        ("plane", "sphere"): "has_sphere_plane_edge",
        ("plane", "torus"): "has_torus_plane_edge",
        ("cylinder", "torus"): "has_torus_cyl_edge",
        ("cylinder", "cylinder"): "has_cyl_cyl_edge",
        ("cone", "cylinder"): "has_cyl_cone_edge",
        ("torus", "torus"): "has_torus_torus_edge",
    }
    for adj in getattr(seg, "adjacencies", ()) or ():
        ra = int(getattr(adj, "region_a", -1))
        rb = int(getattr(adj, "region_b", -1))
        ka = kind_by_id.get(ra, "retained_facet")
        kb = kind_by_id.get(rb, "retained_facet")
        pair = (ka, kb) if ka <= kb else (kb, ka)
        if pair in pair_map:
            tags.add(pair_map[pair])

    return sorted(tags)


@dataclass
class V2PassContext:
    """Shared transactional reconstruction state flowing through v2_brep AtomicPasses."""

    phase: str  # pre_build_resolve | post_build_precluster | post_build_compact | post_sew
    seg: Any
    source: Any
    cfg: Any
    feature_tags: list[str] = field(default_factory=list)
    pass_trace: list[dict[str, Any]] = field(default_factory=list)
    compaction: Counter[str] = field(default_factory=Counter)

    # Pre-build phase fields
    mesh: Any = None
    units: list[Any] = field(default_factory=list)
    retained_tris: Any = None
    region_bverts: dict[int, set[int]] = field(default_factory=dict)
    v_rids_map: dict[int, tuple[int, ...]] = field(default_factory=dict)
    vert_conflicts: dict[int, list[tuple[int, float]]] = field(default_factory=dict)
    retained_verts: set[int] = field(default_factory=set)
    rim_seeds: dict[int, np.ndarray] = field(default_factory=dict)
    cap_roots: dict[tuple[int, int], dict[int, np.ndarray]] = field(default_factory=dict)
    pair_groups: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    adj_dihedral: dict[tuple[int, int], float] = field(default_factory=dict)
    vertex_gap_cap: float = 0.0
    torus_network: set[int] = field(default_factory=set)
    changed: bool = False
    pre_round: int = 0
    vert_units: dict[int, set[int]] = field(default_factory=dict)
    demoted_rids: set[int] = field(default_factory=set)
    demotion_reasons: dict[int, str] = field(default_factory=dict)
    stage1_freeform_tris: set[int] = field(default_factory=set)
    stage1_freeform_tri_keys: set[tuple[int, int, int]] = field(default_factory=set)
    carved_counts: Counter[int] = field(default_factory=Counter)
    target_step_prec: float = 1e-5

    # Post-build phase fields
    verts: Any = None
    faces: Any = None
    verts_snap_arr: Any = None
    vertex_xyz: dict[int, np.ndarray] = field(default_factory=dict)
    analytic_faces: list[tuple[Any, Any]] = field(default_factory=list)
    ret_work_faces: Any = None
    split_ret_tris: set[int] = field(default_factory=set)
    split_ret_subtris: dict[int, list[tuple[int, int, int]]] = field(default_factory=dict)
    curved_subdiv_chains: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    ret_cands: list[Any] = field(default_factory=list)
    protected_parents: set[int] = field(default_factory=set)
    seam_regions: set[int] = field(default_factory=set)
    seam_vertices: set[int] = field(default_factory=set)
    tight_ret_corners: set[int] = field(default_factory=set)
    locked_exact_v: set[int] = field(default_factory=set)
    absorbed_edges: set[tuple[int, int]] = field(default_factory=set)
    analytic_boundary_edges: set[tuple[int, int]] = field(default_factory=set)
    directed_edge_owner: dict[tuple[int, int], int] = field(default_factory=dict)
    vert_units: dict[int, set[int]] = field(default_factory=dict)
    chord_cache: dict[tuple[int, int], Any] = field(default_factory=dict)
    v_cache: dict[int, Any] = field(default_factory=dict)
    strip_limits: dict[tuple[int, int], float] = field(default_factory=dict)
    strip_pcurve_refined: dict[tuple[int, int], bool] = field(default_factory=dict)
    exact_runs: dict[tuple[int, int, int], tuple[list[int], Any]] = field(default_factory=dict)
    prot_set: set[tuple[int, int]] = field(default_factory=set)
    target_step_prec: float = 1e-5
    effective_edge_tol_cap: float = 5e-3
    uv_over_refine_thresh: float = 1e-4
    preserve_network: bool = False
    exact_edge_count: int = 0
    single_tris: list[int] = field(default_factory=list)
    quads: list[list[int]] = field(default_factory=list)
    fitted: list[tuple[list[int], list[int]]] = field(default_factory=list)
    retained_faces: list[Any] = field(default_factory=list)
    consumed_ret_tris: set[int] = field(default_factory=set)
    helpers: dict[str, Any] = field(default_factory=dict)

    # Post-sew passes replace the solid and its exact, read-back-checked export together.
    final_shape: Any = None
    verified_step: bytes | None = None
    verified_deviation: tuple[float, float] | None = None
    unified_region_ids: tuple[int, ...] = ()


@runtime_checkable
class V2AtomicPass(Protocol):
    name: str
    category: str
    phase: str
    version: str
    priority: int
    target_features: tuple[str, ...]

    def guard(self, ctx: V2PassContext) -> bool: ...

    def apply(self, ctx: V2PassContext) -> dict[str, Any]: ...


class V2PassRegistry:
    """Ordered registry of composable v2_brep AtomicPasses with transactional rollback."""

    def __init__(self, passes: list[V2AtomicPass] | None = None):
        self._passes: dict[str, V2AtomicPass] = {}
        for p in passes or []:
            self.register(p)

    def register(self, pass_obj: V2AtomicPass) -> None:
        self._passes[str(pass_obj.name)] = pass_obj

    def replace(self, pass_obj: V2AtomicPass) -> None:
        self._passes[str(pass_obj.name)] = pass_obj

    def remove(self, name: str) -> None:
        self._passes.pop(name, None)

    def ordered_passes(self, phase: str | None = None) -> list[V2AtomicPass]:
        items = self._passes.values()
        if phase is not None:
            items = [p for p in items if str(getattr(p, "phase", "")) == phase]
        return sorted(items, key=lambda p: (int(getattr(p, "priority", 50)), str(p.name)))

    def list_specs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": str(p.name),
                "category": str(getattr(p, "category", "custom")),
                "phase": str(getattr(p, "phase", "post_build_compact")),
                "version": str(getattr(p, "version", "0.1.0")),
                "priority": int(getattr(p, "priority", 50)),
                "target_features": list(getattr(p, "target_features", ())),
            }
            for p in self.ordered_passes()
        ]

    @staticmethod
    def _snapshot(phase: str, ctx: V2PassContext) -> dict[str, Any]:
        if phase == "post_sew":
            return {key: getattr(ctx, key) for key in (
                "final_shape", "verified_step", "verified_deviation", "unified_region_ids"
            )}
        if phase == "pre_build_resolve":
            return {
                "unit_state": [(u.params, u.bundle) for u in ctx.units],
                "rim_seeds": dict(ctx.rim_seeds),
                "cap_roots": {k: dict(v) for k, v in ctx.cap_roots.items()},
                "torus_network": set(ctx.torus_network),
                "changed": ctx.changed,
            }
        return {
            "analytic_faces": list(ctx.analytic_faces),
            "v_cache": dict(ctx.v_cache),
            "chord_cache": dict(ctx.chord_cache),
            "strip_limits": dict(ctx.strip_limits),
            "strip_pcurve_refined": dict(ctx.strip_pcurve_refined),
            "ret_work_faces": ctx.ret_work_faces.copy() if ctx.ret_work_faces is not None else None,
            "single_tris": list(ctx.single_tris),
            "quads": list(ctx.quads),
            "fitted": list(ctx.fitted),
            "retained_faces": list(ctx.retained_faces),
            "consumed_ret_tris": set(ctx.consumed_ret_tris),
            "split_ret_tris": set(ctx.split_ret_tris),
            "split_ret_subtris": {k: list(v) for k, v in ctx.split_ret_subtris.items()},
            "curved_subdiv_chains": {k: list(v) for k, v in ctx.curved_subdiv_chains.items()},
            "vertex_xyz": dict(ctx.vertex_xyz),
            "verts_snap_arr": ctx.verts_snap_arr.copy() if ctx.verts_snap_arr is not None else None,
            "directed_edge_owner": dict(ctx.directed_edge_owner),
            "analytic_boundary_edges": set(ctx.analytic_boundary_edges),
            "prot_set": set(ctx.prot_set),
            "exact_edge_count": int(ctx.exact_edge_count),
            "compaction": Counter(ctx.compaction),
        }

    @staticmethod
    def _restore(phase: str, ctx: V2PassContext, snap: dict[str, Any]) -> None:
        if phase == "post_sew":
            for key, value in snap.items():
                setattr(ctx, key, value)
            return
        if phase == "pre_build_resolve":
            for u, (params, bundle) in zip(ctx.units, snap["unit_state"]):
                u.params = params
                u.bundle = bundle
            ctx.rim_seeds.clear()
            ctx.rim_seeds.update(snap["rim_seeds"])
            ctx.cap_roots.clear()
            ctx.cap_roots.update(snap["cap_roots"])
            ctx.torus_network.clear()
            ctx.torus_network.update(snap["torus_network"])
            ctx.changed = snap["changed"]
            return

        ctx.analytic_faces[:] = snap["analytic_faces"]
        ctx.v_cache.clear()
        ctx.v_cache.update(snap["v_cache"])
        ctx.chord_cache.clear()
        ctx.chord_cache.update(snap["chord_cache"])
        ctx.strip_limits.clear()
        ctx.strip_limits.update(snap["strip_limits"])
        ctx.strip_pcurve_refined.clear()
        ctx.strip_pcurve_refined.update(snap["strip_pcurve_refined"])
        ctx.ret_work_faces = snap["ret_work_faces"]
        ctx.single_tris[:] = snap["single_tris"]
        ctx.quads[:] = snap["quads"]
        ctx.fitted[:] = snap["fitted"]
        ctx.retained_faces[:] = snap["retained_faces"]
        ctx.consumed_ret_tris.clear()
        ctx.consumed_ret_tris.update(snap["consumed_ret_tris"])
        ctx.split_ret_tris.clear()
        ctx.split_ret_tris.update(snap["split_ret_tris"])
        ctx.split_ret_subtris.clear()
        ctx.split_ret_subtris.update(snap["split_ret_subtris"])
        ctx.curved_subdiv_chains.clear()
        ctx.curved_subdiv_chains.update(snap["curved_subdiv_chains"])
        ctx.vertex_xyz.clear()
        ctx.vertex_xyz.update(snap["vertex_xyz"])
        ctx.verts_snap_arr = snap["verts_snap_arr"]
        ctx.directed_edge_owner.clear()
        ctx.directed_edge_owner.update(snap["directed_edge_owner"])
        ctx.analytic_boundary_edges.clear()
        ctx.analytic_boundary_edges.update(snap["analytic_boundary_edges"])
        ctx.prot_set.clear()
        ctx.prot_set.update(snap["prot_set"])
        ctx.exact_edge_count = snap["exact_edge_count"]
        ctx.compaction.clear()
        ctx.compaction.update(snap["compaction"])

    def run_phase(self, phase: str, ctx: V2PassContext) -> list[dict[str, Any]]:
        """Execute all passes registered for `phase` in priority order with transactional safety."""
        records: list[dict[str, Any]] = []
        for p in self.ordered_passes(phase=phase):
            t0 = time.perf_counter()
            pname = str(p.name)
            cat = str(getattr(p, "category", "custom"))
            ver = str(getattr(p, "version", "0.1.0"))
            tfeats = list(getattr(p, "target_features", ()))

            try:
                matched = bool(p.guard(ctx))
            except Exception as exc:
                rec = V2PassExecutionRecord(
                    pass_name=pname,
                    category=cat,
                    phase=phase,
                    version=ver,
                    target_features=tfeats,
                    guard_matched=False,
                    rolled_back=1,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    notes=f"guard_error: {exc}",
                ).to_dict()
                ctx.pass_trace.append(rec)
                records.append(rec)
                continue

            if not matched:
                rec = V2PassExecutionRecord(
                    pass_name=pname,
                    category=cat,
                    phase=phase,
                    version=ver,
                    target_features=tfeats,
                    guard_matched=False,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    notes="skipped (guard=False)",
                ).to_dict()
                ctx.pass_trace.append(rec)
                records.append(rec)
                continue

            snap = self._snapshot(phase, ctx)
            try:
                info = p.apply(ctx) or {}
                applied = int(info.get("applied", 0))
                rolled_back = int(info.get("rolled_back", 0))
                notes = str(info.get("notes", ""))
            except Exception as exc:
                self._restore(phase, ctx, snap)
                applied = 0
                rolled_back = 1
                notes = f"rolled_back_on_error: {exc}"

            rec = V2PassExecutionRecord(
                pass_name=pname,
                category=cat,
                phase=phase,
                version=ver,
                target_features=tfeats,
                guard_matched=True,
                applied=applied,
                rolled_back=rolled_back,
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                notes=notes,
            ).to_dict()
            ctx.pass_trace.append(rec)
            records.append(rec)
        return records
