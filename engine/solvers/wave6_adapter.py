# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Wave 6 AtomicPass + Pure-CPU DiffGlobFit Adapter for Mesh2BRep Studio
================================================================================
Bridges the self-contained Wave 6.2 industrial analytic solver (`v2_seg` +
pure-CPU `DiffGlobFit v2` L-BFGS-B + GlobFit `regularizer` + exact/hybrid
`builder`) into
Mesh2BRep Studio's 3-Stage Protocol & 知识谱系 (Fact-Graph):
  - Stage 1 (`Wave6Segmenter`): saves lossless `.seg.json` + `.npz` snapshot
    so Stage 2 reuses cached Stage 1 `SegNode`s with zero re-segmentation.
  - Stage 2 (`Wave6Builder`): executes `pass_diffglobfit_lbfgs` ->
    `pass_globfit_regularizer` -> registered AtomicPasses inside
    `v2_brep/passes/` and logs real per-pass telemetry + `feature_tags` into
    the 知识谱系 for L2 feature-routed impact regression!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry_io import occt_available, read_stl_triangles
from ..protocol import PassExecutionRecord, Stage1Output, Stage2Output


KIND_TO_CODE = {
    "plane": 0,
    "cylinder": 1,
    "cone": 2,
    "sphere": 3,
    "torus": 4,
    "retained": 5,
    "retained_facet": 5,
    "unfitted": 5,
}


def wave6_available() -> bool:
    if not occt_available():
        return False
    try:
        import scipy.optimize  # noqa: F401
        import trimesh  # noqa: F401
        return True
    except Exception:
        return False


def _extract_wave6_feature_tags(seg: Any) -> list[str]:
    """Extract deterministic geometric & boundary-pair fingerprints from a SegmentationResult."""
    from .wave6.v2_brep.passes import extract_v2_feature_tags

    tags = set(extract_v2_feature_tags(seg))
    if "has_through_hole" in tags and "has_plane" in tags:
        tags.add("has_planar_hole")
    return sorted(tags)


def _map_wave6_face_labels(seg: Any, stl_path: Path) -> tuple[list[int], list[int], dict[str, int], int]:
    """Map Wave 6.2 region labels & region IDs cleanly onto source STL triangle ordering."""
    verts, _ = read_stl_triangles(stl_path)
    n_raw = len(verts) // 3
    code_by_id: dict[int, int] = {}
    for r in seg.regions:
        k = str(r.kind).lower()
        p_r = r.params or {}
        if k in ("retained", "retained_facet", "unfitted") and (
            p_r.get("is_helical_thread") or p_r.get("non_elementary")
        ):
            code_by_id[int(r.region_id)] = 8
        else:
            code_by_id[int(r.region_id)] = KIND_TO_CODE.get(k, 5)

    fids = np.asarray(seg.face_region_ids, dtype=np.int32)
    clean_labels = np.array([code_by_id.get(int(rid), 5) for rid in fids], dtype=np.int32)

    prim_counts: dict[str, int] = {}
    for r in seg.regions:
        k = str(r.kind).lower()
        p_r = r.params or {}
        if k in ("retained", "retained_facet", "unfitted"):
            key = "non_elementary" if (p_r.get("is_helical_thread") or p_r.get("non_elementary")) else "retained"
        else:
            key = k if k in KIND_TO_CODE else "retained"
        prim_counts[key] = prim_counts.get(key, 0) + len(r.face_indices)

    ret_tris = int(np.sum((clean_labels == 5) | (clean_labels == 8)))
    if len(clean_labels) == n_raw:
        return clean_labels.tolist(), fids.tolist(), prim_counts, ret_tris

    try:
        from scipy.spatial import cKDTree

        raw_cent = verts.reshape(n_raw, 3, 3).mean(axis=1)
        clean_cent = np.asarray(seg.vertices[seg.faces].mean(axis=1), dtype=np.float64)
        _, idx = cKDTree(clean_cent).query(raw_cent)
        return clean_labels[idx].tolist(), fids[idx].tolist(), prim_counts, ret_tris
    except Exception:
        padded_l = np.full(n_raw, 5, dtype=np.int32)
        padded_r = np.full(n_raw, -1, dtype=np.int32)
        m = min(n_raw, len(clean_labels))
        padded_l[:m] = clean_labels[:m]
        padded_r[:m] = fids[:m]
        return padded_l.tolist(), padded_r.tolist(), prim_counts, ret_tris


def _summarize_seg_regions(seg: Any) -> list[dict[str, Any]]:
    """Build compact per-region metadata + Stage 1 operator provenance for 3D picking & debugging."""
    prov_map = (seg.metadata or {}).get("region_provenance") or {}
    out: list[dict[str, Any]] = []
    for r in seg.regions:
        rid = int(r.region_id)
        fidx = r.face_indices
        if fidx is not None and len(fidx) > 0:
            cent = np.round(seg.vertices[seg.faces[fidx]].mean(axis=(0, 1)), 3).tolist()
        else:
            cent = [0.0, 0.0, 0.0]
        p_raw = dict(r.params or {})
        p_clean: dict[str, Any] = {}
        for k, v in p_raw.items():
            if isinstance(v, (int, float)):
                p_clean[k] = round(float(v), 5)
            elif isinstance(v, bool):
                p_clean[k] = v
            elif isinstance(v, (list, tuple)) and len(v) == 3:
                p_clean[k] = [round(float(x), 4) for x in v]
        if "half_angle" in p_raw:
            p_clean["half_angle_deg"] = round(float(np.degrees(float(p_raw["half_angle"]))), 3)
        out.append(
            {
                "region_id": rid,
                "kind": str(r.kind),
                "face_count": int(r.face_count),
                "area_mm2": round(float(r.area_mm2), 3),
                "max_vertex_error_mm": round(float(r.max_vertex_error_mm), 5),
                "max_interior_error_mm": round(float(r.max_interior_error_mm), 5),
                "max_normal_error_deg": round(float(r.max_normal_error_deg), 2),
                "centroid": cent,
                "params": p_clean,
                "stage1_passes": list(prov_map.get(str(rid)) or ["seg_strict_finalize_guard"]),
            }
        )
    return out


def wave6_pass_specs(operator_registry: Any | None = None) -> list[dict[str, Any]]:
    """Live declarative pass specs for Stage 1, DiffGlobFit and Stage 2 AtomicPasses (+ enabled user operator packs)."""
    from .wave6.v2_brep.passes import create_default_v2_registry
    from .wave6.v2_seg.passes import create_default_seg_registry

    specs: list[dict[str, Any]] = [
        {
            "name": "seg_heuristic_normal_denoise",
            "category": "seg_normal_filter",
            "version": "1.0.0",
            "priority": 5,
            "source": "builtin",
            "target_features": ["has_torus", "has_cylinder", "has_cone", "has_sphere"],
        }
    ]
    seg_reg = create_default_seg_registry()
    builtin_seg_names = {str(sp.get("name", "")) for sp in seg_reg.list_specs()}
    if operator_registry is not None and operator_registry.has_enabled_seg_hooks():
        try:
            operator_registry.apply_to_seg_registry(seg_reg)
        except Exception:
            pass
    for sp in seg_reg.list_specs():
        nm = str(sp.get("name", ""))
        specs.append(
            {
                "name": nm,
                "category": str(sp.get("category", "seg_custom")),
                "version": str(sp.get("version", "1.0.0")),
                "priority": int(sp.get("priority", 10)),
                "phase": sp.get("phase", ""),
                "source": "builtin" if nm in builtin_seg_names else "operator_pack",
                "target_features": list(sp.get("target_features") or []),
            }
        )

    specs.extend(
        [
            {
                "name": "pass_diffglobfit_lbfgs",
                "category": "plane_simplify",
                "version": "2.0.0-cpu",
                "priority": 105,
                "source": "builtin",
                "target_features": [
                    "has_plane",
                    "has_cylinder",
                    "has_cone",
                    "has_sphere",
                    "has_torus",
                    "has_cyl_plane_edge",
                    "has_torus_plane_edge",
                ],
            },
            {
                "name": "pass_globfit_regularizer",
                "category": "plane_simplify",
                "version": "6.2.0",
                "priority": 110,
                "source": "builtin",
                "target_features": [
                    "has_plane",
                    "has_cylinder",
                    "has_torus",
                    "has_cyl_plane_edge",
                    "has_torus_plane_edge",
                ],
            },
        ]
    )
    v2_reg = create_default_v2_registry()
    builtin_v2_names = {str(sp.get("name", "")) for sp in v2_reg.list_specs()}
    if operator_registry is not None and operator_registry.has_enabled_v2_hooks():
        try:
            operator_registry.apply_to_v2_registry(v2_reg)
        except Exception:
            pass
    for sp in v2_reg.list_specs():
        nm = str(sp.get("name", ""))
        specs.append(
            {
                "name": nm,
                "category": str(sp.get("category", "custom")),
                "version": str(sp.get("version", "6.2.0")),
                "priority": 100 + int(sp.get("priority", 50)),
                "phase": sp.get("phase", ""),
                "source": "builtin" if nm in builtin_v2_names else "operator_pack",
                "target_features": list(sp.get("target_features") or []),
            }
        )
    return specs


class Wave6Segmenter:
    plugin_id = "wave6_v2_seg"
    code_version = "6.2.0"

    def __init__(self, operator_registry: Any | None = None):
        self.operator_registry = operator_registry

    def run_stage1(
        self,
        stl_path: Path,
        out_dir: Path,
        *,
        options: dict[str, Any],
        neural_models: list[dict[str, Any]],
    ) -> Stage1Output:
        from .wave6.v2_seg import SegConfig, create_default_seg_registry, segment_stl
        from .wave6.v2_seg.schema import load_neural_priors, save_segmentation

        t0 = time.perf_counter()
        out_dir.mkdir(parents=True, exist_ok=True)
        tol = float(options.get("tolerance_mm", 0.02))
        fit_budget = float(options.get("fit_budget_mm", 0.010))
        cb = options.get("_progress_cb")
        if callable(cb):
            cb(0.10, "正在预处理网格并执行 Stage 1 原子分割流水线...", f"公差 {tol} mm · 拟合预算 {fit_budget} mm")

        priors = None
        priors_path = options.get("neural_priors_path")
        if priors_path and Path(str(priors_path)).exists():
            priors = load_neural_priors(priors_path)

        seg_pass_reg = None
        if self.operator_registry is not None and self.operator_registry.has_enabled_seg_hooks():
            seg_pass_reg = create_default_seg_registry()
            self.operator_registry.apply_to_seg_registry(seg_pass_reg)

        cfg = SegConfig(tolerance_mm=tol, fit_budget_mm=fit_budget)
        seg = segment_stl(stl_path, config=cfg, neural_priors=priors, pass_registry=seg_pass_reg)

        if callable(cb):
            th_rids = (seg.metadata or {}).get("helical_thread_region_ids") or []
            th_tris = int((seg.metadata or {}).get("helical_thread_faces_total") or 0)
            th_detail = f"🔩 已识别并保形跳过螺旋螺纹区（{th_tris:,} 片三角，零几何改动）" if th_rids else ""
            cb(0.75, f"Stage 1 曲面分割完成（识别 {len(seg.regions)} 个区域），正在保存分割缓存与算子溯源...", th_detail)

        seg_prefix = out_dir / "wave6_seg"
        save_segmentation(seg, seg_prefix)
        seg_json_path = out_dir / "wave6_seg.seg.json"

        face_labels, face_region_ids, prim_counts, ret_tris = _map_wave6_face_labels(seg, stl_path)
        n_regions = len(seg.regions)
        seg_pass_trace = list((seg.metadata or {}).get("seg_pass_trace") or [])
        seg_feature_tags = list((seg.metadata or {}).get("seg_feature_tags") or [])
        seg_regions_meta = _summarize_seg_regions(seg)
        applied_passes = [p["pass_name"] for p in seg_pass_trace if p.get("applied", 0) > 0]

        return Stage1Output(
            seg_artifact_path=str(seg_json_path),
            total_triangles=len(face_labels),
            retained_triangles=ret_tris,
            region_count=n_regions,
            primitive_counts=prim_counts,
            face_labels=face_labels,
            wall_seconds=round(time.perf_counter() - t0, 2),
            notes=(
                f"Wave 6.2 SegAtomicPass ({n_regions} regions, prims={prim_counts}, "
                f"passes={','.join(applied_passes)})"
            ),
            extra={
                "seg_feature_tags": seg_feature_tags,
                "seg_pass_trace": seg_pass_trace,
                "seg_regions_meta": seg_regions_meta,
                "seg_face_region_ids": face_region_ids,
            },
        )


def _humanize_fallback_reason(reason: str) -> str:
    """Replace internal legacy tolerance-vise prefixes with clear geometry labels for UI warnings."""
    if not reason:
        return ""
    replacements = (
        ("smlib_chord_gap_exceeded", "边线弦高缝隙超限 (strict_chord_gap)"),
        ("smlib_vert_gap_exceeded", "顶点贴合缝隙超限 (strict_vert_gap)"),
        ("smlib_chord_tol_vs_len", "短边容差占比超限 (strict_edge_ratio)"),
        ("smlib_uv_knot_overshoot", "曲面参数域越界 (uv_range_overshoot)"),
        ("smlib_face_edge_vise", "边界紧公差超限 (strict_edge_vise)"),
        ("smlib_face_vert_vise", "顶点紧公差超限 (strict_vert_vise)"),
        ("smlib_pinched_face_edges", "非邻边近距挤压 (pinched_edges)"),
        ("smlib_ret_tri_tol_vs_alt", "邻接窄三角高宽比超限 (sliver_alt)"),
        ("smlib_plane_tri_tol_vs_alt", "平面窄三角高宽比超限 (sliver_alt)"),
    )
    out = str(reason)
    for old, new in replacements:
        out = out.replace(old, new)
    return out


class Wave6Builder:
    plugin_id = "wave6_atomic_brep"
    code_version = "6.3.0"

    def __init__(self, operator_registry: Any | None = None):
        self.operator_registry = operator_registry

    def run_stage2(
        self,
        stl_path: Path,
        seg_artifact_path: Path,
        out_dir: Path,
        *,
        options: dict[str, Any],
    ) -> Stage2Output:
        from .wave6.diff_globfit_cpu import refine_segmentation_cpu
        from .wave6.v2_brep import BuilderConfig, RegularizerConfig, build_brep, regularize
        from .wave6.v2_brep.passes import create_default_v2_registry
        from .wave6.v2_seg import SegConfig, segment_stl
        from .wave6.v2_seg.schema import load_segmentation

        t0 = time.perf_counter()
        out_dir.mkdir(parents=True, exist_ok=True)
        tol = float(options.get("tolerance_mm", 0.02))
        cb = options.get("_progress_cb")

        seg_p = Path(seg_artifact_path)
        if seg_p.exists() and seg_p.name.endswith(".seg.json"):
            if callable(cb):
                cb(0.05, "正在载入已缓存的 Stage 1 分割快照...", seg_p.name)
            seg = load_segmentation(seg_p)
        else:
            if callable(cb):
                cb(0.05, "未找到分割缓存，正在重新执行 Stage 1 分割...", "")
            seg = segment_stl(stl_path, config=SegConfig(tolerance_mm=tol))

        feature_tags = _extract_wave6_feature_tags(seg)
        pass_trace: list[dict[str, Any]] = []

        # Pass 0: Pure-CPU DiffGlobFit v2 (FP64 Fixed-Vertex L-BFGS-B + Seam Polishers)
        enable_dgf = bool(options.get("enable_diffglobfit", True))
        dgf_audit: dict[str, Any] | None = None
        t_dgf = time.perf_counter()
        if enable_dgf:
            if callable(cb):
                cb(0.15, "正在执行 DiffGlobFit 纯 CPU 接缝与参数联合精修...", f"共 {len(seg.regions)} 个曲面区域")
            try:
                seg_work, dgf_audit = refine_segmentation_cpu(seg)
                dgf_applied = int(dgf_audit.get("params_accepted_after_validation", 0)) + int(
                    dgf_audit.get("plane_corner_limits", 0)
                    + dgf_audit.get("fillet_tangencies", 0)
                    + dgf_audit.get("star_offsets", 0)
                    + dgf_audit.get("balanced_chords", 0)
                    + dgf_audit.get("corner_tilts", 0)
                )
                dgf_reverted = int(dgf_audit.get("regions_reverted", 0))
                pass_trace.append(
                    PassExecutionRecord(
                        pass_name="pass_diffglobfit_lbfgs",
                        category="plane_simplify",
                        version="2.0.0-cpu",
                        target_features=["has_plane", "has_cylinder", "has_cone", "has_sphere", "has_torus"],
                        guard_matched=True,
                        applied=dgf_applied,
                        rolled_back=dgf_reverted,
                        wall_ms=round((time.perf_counter() - t_dgf) * 1000.0, 2),
                        notes=(
                            f"pure-CPU L-BFGS-B accepted={dgf_audit.get('params_accepted_after_validation', 0)}/"
                            f"{dgf_audit.get('regions_total', 0)}, "
                            f"bnd_rms={dgf_audit.get('before_bnd', {}).get('rms_mm')}->{dgf_audit.get('after_bnd', {}).get('rms_mm')}"
                        ),
                    ).to_dict()
                )
            except Exception as exc:
                seg_work = seg
                dgf_audit = {"error": str(exc)}
                pass_trace.append(
                    PassExecutionRecord(
                        pass_name="pass_diffglobfit_lbfgs",
                        category="plane_simplify",
                        version="2.0.0-cpu",
                        target_features=["has_plane", "has_cylinder", "has_cone", "has_sphere", "has_torus"],
                        guard_matched=True,
                        applied=0,
                        rolled_back=1,
                        wall_ms=round((time.perf_counter() - t_dgf) * 1000.0, 2),
                        notes=f"transactional rollback on error: {exc}",
                    ).to_dict()
                )
        else:
            seg_work = seg
            pass_trace.append(
                PassExecutionRecord(
                    pass_name="pass_diffglobfit_lbfgs",
                    category="plane_simplify",
                    version="2.0.0-cpu",
                    target_features=["has_plane", "has_cylinder", "has_cone", "has_sphere", "has_torus"],
                    guard_matched=False,
                    wall_ms=0.0,
                    notes="disabled via options.enable_diffglobfit=False",
                ).to_dict()
            )

        # Pass 1: GlobFit Exact Algebraic Regularizer
        t_reg = time.perf_counter()
        skip_reg = bool(options.get("skip_regularize", False))
        if not skip_reg and callable(cb):
            cb(0.32, "正在执行 GlobFit 全局几何约束正则化（同轴/垂直/共面）...", "")
        if skip_reg:
            reg_seg = seg_work
            audit_dict: dict[str, Any] | None = None
            pass_trace.append(
                PassExecutionRecord(
                    pass_name="pass_globfit_regularizer",
                    category="plane_simplify",
                    version="6.2.0",
                    target_features=["has_plane", "has_cylinder", "has_torus", "has_cyl_plane_edge"],
                    guard_matched=False,
                    wall_ms=0.0,
                    notes="skipped via options.skip_regularize",
                ).to_dict()
            )
        else:
            reg_seg, audit = regularize(seg_work, config=RegularizerConfig())
            audit_dict = audit.to_dict() if hasattr(audit, "to_dict") else {}
            n_applied = int((audit_dict or {}).get("relations_enforced", 0))
            n_reverted = int((audit_dict or {}).get("relations_reverted", 0))
            pass_trace.append(
                PassExecutionRecord(
                    pass_name="pass_globfit_regularizer",
                    category="plane_simplify",
                    version="6.2.0",
                    target_features=["has_plane", "has_cylinder", "has_torus", "has_cyl_plane_edge", "has_torus_plane_edge"],
                    guard_matched=True,
                    applied=n_applied,
                    rolled_back=n_reverted,
                    wall_ms=round((time.perf_counter() - t_reg) * 1000.0, 2),
                    notes=f"GlobFit enforced={n_applied}, reverted={n_reverted}",
                ).to_dict()
            )

        # Exact/hybrid builder with the registered Wave 6 passes.
        allow_bspline = bool(options.get("allow_bspline_freeform", False))
        if callable(cb):
            cb(
                0.45,
                "正在构建 OCCT 精确解析 B-Rep 实体与求交缝合" + ("（含非初等 B 样条拟合）..." if allow_bspline else "..."),
                f"公差 {float(getattr(reg_seg, 'tolerance_mm', tol))} mm",
            )
        step_out = out_dir / f"{stl_path.stem}.step"
        v2_pass_reg = None
        if self.operator_registry is not None and self.operator_registry.has_enabled_v2_hooks():
            v2_pass_reg = create_default_v2_registry()
            self.operator_registry.apply_to_v2_registry(v2_pass_reg)
        bcfg = BuilderConfig(
            tolerance_mm=float(getattr(reg_seg, "tolerance_mm", tol)),
            use_cell_partition=bool(options.get("use_cell_partition", True)),
            allow_bspline_freeform=allow_bspline,
            run_safe_unify_on_hybrid=bool(options.get("run_safe_unify_on_hybrid", True)),
            pass_registry=v2_pass_reg,
            progress_cb=cb if callable(cb) else None,
        )
        _, breport = build_brep(reg_seg, step_out=step_out, config=bcfg)
        bdict = breport.to_dict() if hasattr(breport, "to_dict") else {}
        if callable(cb):
            bs_n = int(bdict.get("bspline_surface_count", 0))
            cb(
                0.82,
                f"OCCT B-Rep 实体构建完成（共 {int(bdict.get('face_count', 0))} 个面）",
                f"路径={bdict.get('path_used', '')} · 解析保留={bdict.get('analytic_regions_kept', 0)} · 降级={len(bdict.get('analytic_regions_demoted') or [])}"
                + (f" · B样条面={bs_n}" if bs_n > 0 else ""),
            )

        if bdict.get("feature_tags"):
            feature_tags = sorted(set(feature_tags) | set(bdict["feature_tags"]))
        for rec in bdict.get("pass_trace") or []:
            pass_trace.append(dict(rec))

        n_analytic = int(bdict.get("analytic_regions_kept", 0))
        demoted_list = bdict.get("analytic_regions_demoted") or []
        n_demoted = len(demoted_list) if isinstance(demoted_list, list) else int(demoted_list)
        demotion_reasons = dict(bdict.get("demotion_reasons") or {})
        peeled_tris = int(bdict.get("peeled_fallback_triangles", 0))
        peeled_details = dict(bdict.get("peeled_region_details") or {})
        surf_types = dict(bdict.get("surface_types") or {})
        total_faces = int(bdict.get("face_count", sum(int(v) for v in surf_types.values())))
        torus_faces = int(surf_types.get("Torus", 0))
        curved_faces = sum(int(surf_types.get(k, 0)) for k in ("Cylinder", "Cone", "Sphere", "Torus"))
        path_used = str(bdict.get("path_used", "wave6_hybrid"))

        # Build per-region Stage 1 + Stage 2 operator provenance map for 3D B-Rep face inspection & debugging!
        seg_regions_meta = _summarize_seg_regions(seg)
        dgf_accepted = set(int(x) for x in (dgf_audit or {}).get("accepted_region_ids", []))
        demoted_set = set(int(x) for x in demoted_list) if isinstance(demoted_list, list) else set()
        peeled_by_rid = {int(k): v for k, v in peeled_details.items()}
        reg_enforced = int((audit_dict or {}).get("relations_enforced", 0))
        active_w6_passes = [p["pass_name"] for p in (bdict.get("pass_trace") or []) if int(p.get("applied", 0)) > 0]
        unified_ids = set(bdict.get("unified_region_ids") or [])
        region_operator_map: dict[str, dict[str, Any]] = {}
        fallback_warnings: list[str] = []

        for rm in seg_regions_meta:
            rid = int(rm["region_id"])
            kind = rm["kind"]
            s2_ops: list[str] = [f"builder:{path_used}"]
            if rid in dgf_accepted:
                s2_ops.append("pass_diffglobfit_lbfgs")
            if not skip_reg and kind != "retained_facet" and reg_enforced > 0:
                s2_ops.append("pass_globfit_regularizer")
            peel_info = peeled_by_rid.get(rid)
            peel_reason = ""
            if rid in demoted_set:
                dr = _humanize_fallback_reason(str(demotion_reasons.get(str(rid), demotion_reasons.get(rid, "fallback"))))
                s2_ops.append(f"demoted:{dr}")
                fallback_warnings.append(f"区域 R#{rid} ({kind}, {rm['face_count']} tris) 整区回退为碎面：{dr}")
            elif peel_info is not None:
                peel_reason = _humanize_fallback_reason(str(peel_info.get("reason", "partial_peel_fallback")))
                p_cnt = int(peel_info.get("peeled_triangles", 0))
                s2_ops.append(f"partial_peel({p_cnt} tris)")
                fallback_warnings.append(
                    f"区域 R#{rid} ({kind}) 发生局部回退（剥离 {p_cnt}/{rm['face_count']} 片三角为平面碎面）：{peel_reason}"
                )
            elif kind == "retained_facet":
                is_ne_reg = bool((rm.get("params") or {}).get("is_helical_thread") or (rm.get("params") or {}).get("non_elementary"))
                is_hel_reg = bool((rm.get("params") or {}).get("is_helical_thread"))
                if allow_bspline and not is_hel_reg and "pass_freeform_bspline_fit" in active_w6_passes:
                    s2_ops.append("pass_freeform_bspline_fit")
                elif is_ne_reg:
                    s2_ops.append("non_elementary_mesh_preserved")
                else:
                    s2_ops.append("retained_facet_subdivide")
                    for pn in active_w6_passes:
                        if any(k in pn.lower() for k in ("planar", "island", "rim", "circle_plane")):
                            s2_ops.append(pn)
            else:
                for pn in active_w6_passes:
                    if kind == "torus" and "torus" in pn.lower():
                        s2_ops.append(pn)
                    elif "corner" in pn.lower() or "rim" in pn.lower() or "circle_plane" in pn.lower():
                        s2_ops.append(pn)
            if rid in unified_ids:
                s2_ops.append("pass_periodic_surface_unify")
            rm_p = rm.get("params") or {}
            region_operator_map[str(rid)] = {
                "region_id": rid,
                "stage1_kind": kind,
                "stage1_passes": rm["stage1_passes"],
                "stage2_passes": s2_ops,
                "demotion_reason": _humanize_fallback_reason(str(demotion_reasons.get(str(rid), demotion_reasons.get(rid, "")))) if rid in demoted_set else "",
                "peel_reason": peel_reason,
                "peeled_triangles": int(peel_info.get("peeled_triangles", 0)) if peel_info else 0,
                "is_non_elementary": bool(kind == "retained_facet" and (rm_p.get("is_helical_thread") or rm_p.get("non_elementary"))),
                "is_helical_thread": bool(rm_p.get("is_helical_thread")),
                "centroid": rm["centroid"],
                "area_mm2": rm["area_mm2"],
                "params": rm["params"],
            }

        # Exact Stage 1 per-triangle centroids & region_ids for 100%-accurate B-Rep face provenance matching (in-memory only)
        s1_tri_centroids = None
        s1_tri_rids = None
        try:
            mv = np.asarray(seg.vertices, dtype=np.float64)
            mf = np.asarray(seg.faces, dtype=np.int64)
            if len(mf) > 0:
                s1_tri_centroids = mv[mf].mean(axis=1)
                rids_arr = np.full(len(mf), -1, dtype=np.int32)
                for reg in seg.regions:
                    fidx = np.asarray(reg.face_indices, dtype=np.int64)
                    fidx = fidx[(fidx >= 0) & (fidx < len(mf))]
                    rids_arr[fidx] = int(reg.region_id)
                s1_tri_rids = rids_arr
        except Exception:
            s1_tri_centroids = None
            s1_tri_rids = None

        rep_out = out_dir / "brep_report.json"
        rep_payload = {
            "engine": self.plugin_id,
            "diffglobfit": dgf_audit,
            "regularization": audit_dict,
            "brep_build": bdict,
            "feature_tags": feature_tags,
            "pass_trace": pass_trace,
            "fallback_warnings": fallback_warnings,
            "region_operator_map": region_operator_map,
        }
        rep_out.write_text(json.dumps(rep_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        return Stage2Output(
            step_path=str(step_out),
            report_path=str(rep_out),
            face_count=total_faces,
            retained_triangles=int(bdict.get("retained_triangles", 0)),
            retained_quads=int(bdict.get("retained_quads", 0)),
            torus_count=torus_faces,
            curved_faces=curved_faces,
            demoted_regions=n_demoted,
            demotion_reasons=demotion_reasons,
            peeled_triangles=peeled_tris,
            fallback_warnings=fallback_warnings,
            feature_tags=feature_tags,
            pass_trace=pass_trace,
            wall_seconds=round(time.perf_counter() - t0, 2),
            notes=(
                f"Wave {self.code_version} AtomicPass + DiffGlobFit B-Rep ({path_used}: "
                f"faces={total_faces}, analytic_kept={n_analytic}, demoted={n_demoted}, "
                f"peeled_tris={peeled_tris}, tori={torus_faces})"
            ),
            extra={
                "region_operator_map": region_operator_map,
                "seg_regions_meta": seg_regions_meta,
                "fallback_warnings": fallback_warnings,
                "stage1_tri_centroids": s1_tri_centroids,
                "stage1_tri_rids": s1_tri_rids,
            },
        )
