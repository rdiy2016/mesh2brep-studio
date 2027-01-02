# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Automatic Reconstruction Quality Report Generator (JSON + Markdown)
===================================================================
Produces a concise, engineer-friendly quality scorecard automatically after
Stage 2 / Stage 3 completes:
  - Overall grade (A+ / A / B / C / F) & verdict
  - Mesh -> B-Rep compression ratio & surface area breakdown
  - Topology health: watertightness, free edges, total topological edges,
    edge curve type breakdown (Circle/Line/Ellipse/BSplineCurve), tolerance stats,
    and automatic top high-edge-count face diagnostics
  - Fallback / demotion / partial-peel audit & non-elementary B-Spline summary
  - Stage 1 + Stage 2 AtomicPass execution summary
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


SURFACE_CN = {
    "plane": "平面 Plane",
    "cylinder": "圆柱 Cylinder",
    "cone": "圆锥 Cone",
    "sphere": "球面 Sphere",
    "torus": "环面 Torus",
    "bspline": "B样条自由面 BSpline",
    "non_elementary": "非初等原网格（未重建）Non-Elem",
    "retained": "残余三角面 Retained",
    "other": "其他曲面 Other",
}


_FREEFORM = "pass_freeform_bspline_fit"
_PERIODIC = "pass_periodic_surface_unify"
_UNITS = {
    "seg_heuristic_normal_denoise": "三角面",
    "seg_fast_single_primitive": "连通区",
    "seg_coaxial_meridian_split": "连通区",
    "seg_coaxial_narrow_arc_cone": "圆锥",
    "seg_composite_vsa_decompose": "连通区",
    "seg_hierarchical_merge": "合并",
    "seg_strict_finalize_guard": "区域",
    "pass_globfit_regularizer": "关系",
    "seg_anchored_quad": "条带",
    "seg_residual_strip": "条带",
    "pass_exact_curve_compact": "曲线链",
    _PERIODIC: "周期面组",
    _FREEFORM: "拟合面",
    "CornerPrevertV2Pass": "平面",
    "retained_island_cleanup": "凹口或扇区",
}


def _public_text(value, fallback="[已隐藏文件信息]"):
    """Avoid propagating source filenames or filesystem paths from diagnostics."""
    text = str(value or "")
    if re.search(r"(?i)(?:[a-z]:[\\/]|\\\\|(?:^|\s)/(?:home|users|tmp|var/folders|private/var|private/tmp)/|\.stl\b)", text):
        return fallback
    return text


def _eligible_spline(face):
    return (face.get("surface_type") == "bspline" and not face.get("is_fallback")
            and "bezier" not in str(face.get("occt_type")).lower()
            and face.get("stage1_kind") in (None, "", "retained_facet", "retained"))


def _passes(trace):
    """Keep the producer's actual identifier, including CamelCase and repeated rounds."""
    return [
        {
            "name": p.get("pass_name") or p.get("name"),
            "applied": int(p.get("applied") or 0),
            "rolled_back": int(p.get("rolled_back") or 0),
            "wall_ms": float(p.get("wall_ms") or 0.0),
            "notes": _public_text(p.get("notes")),
            "phase": p.get("phase"),
            "category": p.get("category"),
            "guard_matched": bool(p.get("guard_matched", True)),
        }
        for p in trace
    ]


def _operator_summary(passes, stage, faces, regions, unified):
    """Counts on mapped faces are provenance tags, not operation counts."""
    field = f"stage{stage}_passes"
    totals = {}
    for p in passes:
        name = p["name"]
        if not name:
            continue
        row = totals.setdefault(name, dict(unit=_UNITS.get(name, ""),
                                           runs=0, skipped=0, applied=0, rolled_back=0))
        row["runs" if p["guard_matched"] else "skipped"] += 1
        row["applied"] += p["applied"]
        row["rolled_back"] += p["rolled_back"]

    face_hits, region_hits = Counter(), Counter()
    for region in regions:
        region_hits.update(set(region.get(field) or []))
    for f in faces:
        rid = f.get("source_region_id")
        tags = set(f.get(field) or [])
        if stage == 2:
            # The adapter may label every retained region with a global hit.
            if not _eligible_spline(f):
                tags.discard(_FREEFORM)
            if unified is not None:
                tags.discard(_PERIODIC)
                if str(rid) in unified:
                    tags.add(_PERIODIC)
        face_hits.update(tags)
    for name in sorted(set(face_hits) | set(region_hits)):
        if name in _UNITS and name not in totals:
            totals[name] = dict(unit=_UNITS[name], runs=0, skipped=0, applied=0, rolled_back=0)
    for name, row in totals.items():
        mapped = faces and (name != "pass_exact_curve_compact" or face_hits[name])
        row["tagged_step_faces"] = face_hits[name] if mapped else None
        if stage == 1:
            row["tagged_regions"] = region_hits[name] if regions else None
    return totals


def _spline_audit(nodes, build, passes, faces, count):
    """The legacy OCCT counter includes all B-spline and Bezier surfaces."""
    explicit = None
    for node in nodes:
        metrics = node.get("metrics") or {}
        for src in (metrics, node, node.get("options") or {}, metrics.get("options") or {},
                    metrics.get("extra") or {}):
            flag = src.get("allow_bspline_freeform")
            if isinstance(flag, bool):
                explicit = flag
                break
        if explicit is not None:
            break
    if explicit is None and isinstance(build.get("allow_bspline_freeform"), bool):
        explicit = build["allow_bspline_freeform"]
    compaction = build.get("retained_compaction") or {}
    hits = [p for p in passes if p["name"] == _FREEFORM and p["guard_matched"]]
    fitted = compaction.get("bspline_freeform_faces")
    if fitted is not None:
        fitted = int(fitted)
    if fitted is None and hits:
        fitted = sum(p["applied"] for p in hits)
    # The pass guard requires the opt-in. A skipped pass or a surface label
    # alone never constitutes permission. Explicit False takes precedence.
    source = "explicit" if explicit is not None else "unknown"
    allowed = explicit
    if explicit is None and fitted and fitted > 0:
        allowed, source = True, "guarded_freeform_fit"
    ineligible = sum(f.get("surface_type") == "bspline" and not _eligible_spline(f) for f in faces)
    approved = max(0, count - ineligible) if allowed else 0
    if fitted is not None:
        approved = min(approved, max(0, int(fitted)))
    # There is no separate pass or success counter for adaptive fitting.
    # Smoothing reports accepted/rejected boundary curves in the final trace.
    curves = [re.search(r"\bcurves=(\d+), rejected=(\d+)", p["notes"]) for p in hits]
    curves = [match.groups() for match in curves if match]
    return {
        "bspline_smoothed_curves": sum(int(c[0]) for c in curves) if curves else None,
        "bspline_rejected_curves": sum(int(c[1]) for c in curves) if curves else None,
        "allow_bspline_freeform": allowed,
        "spline_policy_source": source,
        "allowed_bspline_faces": approved,
        "unexpected_spline_faces": count - approved,
        "fitted_freeform_faces": fitted,
        "bspline_consumed_triangles": compaction.get("bspline_consumed_tris"),
    }


def _read_artifact(node, field):
    path = (node or {}).get(field)
    if not path or not str(path).lower().endswith(".json"):
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def build_quality_report(
    part: dict[str, Any],
    seg_node: dict[str, Any] | None,
    brep_node: dict[str, Any] | None,
    verify_node: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble a structured Reconstruction Quality Report dictionary."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stl_tris = int(part.get("triangle_count") or 0)
    part_id = _public_text(part.get("part_id"), "anonymous")
    part_name = _public_text(part.get("display_name") or part_id, part_id)

    s1_m = (seg_node or {}).get("metrics") or {}
    s2_m = (brep_node or {}).get("metrics") or {}
    s3_m = (verify_node or {}).get("metrics") or {}

    bm = _read_artifact(brep_node, "mesh_json_path")
    brep_faces = bm.get("brep_faces") or []
    brep_edges = bm.get("brep_edges") or []
    brep_verts = bm.get("brep_vertices") or []
    br = _read_artifact(brep_node, "artifact_path")
    bb = br.get("brep_build") or {}
    vol_step = bb.get("volume_mm3")
    vol_mesh = bb.get("mesh_volume_mm3")
    exact_inter_edges = bb.get("exact_intersection_edges")
    chord_edges = bb.get("chord_edges")
    path_used = _public_text(bb.get("path_used"))

    extra = s1_m.get("extra") or {}
    regions = s1_m.get("seg_regions_meta") or extra.get("seg_regions_meta") or []
    trace = s1_m.get("pass_trace") or s1_m.get("seg_pass_trace") or extra.get("seg_pass_trace")
    if not regions or not trace:
        seg_mesh = _read_artifact(seg_node, "mesh_json_path")
        regions = regions or seg_mesh.get("seg_regions") or list((br.get("region_operator_map") or {}).values())
        trace = trace or seg_mesh.get("seg_pass_trace")
    s1_passes = _passes(trace or [])
    all_s2 = _passes(s2_m.get("pass_trace") or br.get("pass_trace") or bb.get("pass_trace") or [])
    s2_passes = [p for p in all_s2 if p["guard_matched"] or p["rolled_back"]]
    unified = set(map(str, bb["unified_region_ids"])) if bb.get("unified_region_ids") is not None else None
    operators = {
        "stage1": _operator_summary(s1_passes, 1, brep_faces, regions, None),
        "stage2": _operator_summary(all_s2, 2, brep_faces, [], unified),
    }

    total_faces = int(s2_m.get("faces") or s2_m.get("face_count") or len(brep_faces) or bb.get("face_count") or 0)
    retained_tris = int(s2_m.get("retained_triangles") or 0)
    demoted_regs = int(s2_m.get("demoted_regions") or 0)
    peeled_tris = int(s2_m.get("peeled_triangles") or 0)
    fb_faces_cnt = int(s2_m.get("fallback_face_count") or sum(1 for f in brep_faces if f.get("is_fallback")))
    fb_warnings = [_public_text(w) for w in (s2_m.get("fallback_warnings") or br.get("fallback_warnings") or [])]
    raw_splines = s2_m.get("forbidden_splines")
    if raw_splines is None:
        raw_splines = s3_m.get("forbidden_splines")
    observed = sum(f.get("surface_type") == "bspline" for f in brep_faces)
    bspline_cnt = max(int(raw_splines or 0), observed,
                      int((s2_m.get("surface_counts") or {}).get("bspline") or 0))
    if not brep_faces and raw_splines is None and not s2_m.get("surface_counts"):
        bspline_cnt = int(bb.get("bspline_surface_count") or 0)
    audit = _spline_audit((brep_node or {}, verify_node or {}), bb, all_s2, brep_faces, bspline_cnt)
    unexpected = audit["unexpected_spline_faces"]
    if unexpected:
        mode = "含未获授权或来源待核实的样条面"
    elif audit["allow_bspline_freeform"]:
        mode = "非初等 B 样条混合模式"
    else:
        mode = "严格纯解析零样条模式"

    free_edges = int(s3_m.get("free_edges", s2_m.get("free_edges", -1)))
    occt_valid = bool(s3_m.get("watertight_valid", s2_m.get("occt_valid", False)))
    verify_passed = bool(verify_node.get("passed")) if verify_node else None
    max_dev = float(s3_m.get("max_bidir_dev_mm", -1.0)) if verify_node else -1.0
    failure_reasons = [_public_text(w) for w in s3_m.get("failure_reasons") or []]

    compression_ratio = round(stl_tris / max(total_faces, 1), 1) if total_faces > 0 else 0.0

    # Surface breakdown (counts + area mm2)
    surf_cnt_map: Counter[str] = Counter()
    surf_area_map: dict[str, float] = {}
    total_area = 0.0
    if brep_faces:
        for f in brep_faces:
            st = str(f.get("surface_type") or "other")
            a = float(f.get("area_mm2") or 0.0)
            surf_cnt_map[st] += 1
            surf_area_map[st] = surf_area_map.get(st, 0.0) + a
            total_area += a
    else:
        for k, v in (s2_m.get("surface_counts") or {}).items():
            if int(v) > 0:
                surf_cnt_map[k] = int(v)

    surface_breakdown = []
    for k in ("plane", "cylinder", "cone", "sphere", "torus", "bspline", "retained", "other"):
        cnt = int(surf_cnt_map.get(k, 0))
        if cnt <= 0:
            continue
        area_v = round(surf_area_map.get(k, 0.0), 3)
        pct = round(100.0 * area_v / total_area, 1) if total_area > 1e-9 else 0.0
        surface_breakdown.append({
            "key": k,
            "label": SURFACE_CN.get(k, k),
            "count": cnt,
            "area_mm2": area_v,
            "area_pct": pct,
        })

    # Edge & tolerance health
    edge_curve_counts = dict(Counter(str(e.get("curve_type") or "Other") for e in brep_edges))
    total_edges = int(s2_m.get("non_seam_edges", s2_m.get("edge_count_brep") or len(brep_edges)))
    total_verts = int(s2_m.get("vertex_count_brep") or len(brep_verts))
    avg_edges_per_face = round(total_edges / max(total_faces, 1), 1) if total_faces > 0 else 0.0
    max_face_tol = max((float(f.get("tolerance_mm") or 0.0) for f in brep_faces), default=0.0)
    max_edge_tol = max((float(e.get("tolerance_mm") or 0.0) for e in brep_edges), default=0.0)
    max_edge_tol = float(s2_m.get("max_edge_tol_mm", max_edge_tol))
    max_vert_tol = max((float(v.get("tolerance_mm") or 0.0) for v in brep_verts), default=0.0)

    # Display up to six examples but report the total number of hotspots.
    high_edge_count = sum(int(f.get("n_edges") or 0) >= 40 for f in brep_faces)
    high_edge_faces = []
    for f in sorted(brep_faces, key=lambda x: -int(x.get("n_edges") or 0))[:6]:
        ne = int(f.get("n_edges") or 0)
        if ne >= 40:
            high_edge_faces.append({
                "face_id": f.get("face_id"),
                "surface_type": f.get("surface_type"),
                "n_edges": ne,
                "edge_types": f.get("edge_types") or {},
                "source_region_id": f.get("source_region_id"),
                "area_mm2": f.get("area_mm2"),
            })

    # Volume conservation %
    vol_diff_pct = None
    if vol_step is not None and vol_mesh is not None and abs(float(vol_mesh)) > 1e-6:
        vol_diff_pct = round(100.0 * abs(float(vol_step) - float(vol_mesh)) / abs(float(vol_mesh)), 4)

    # Overall Grade & Diagnostics
    diagnostics: list[dict[str, str]] = []
    has_fallback = (demoted_regs > 0) or (peeled_tris > 0) or (fb_faces_cnt > 0)

    if verify_passed is False or (free_edges > 0) or (not occt_valid and brep_node is not None):
        grade = "F"
        verdict_label = "❌ 几何/拓扑验证未通过"
        verdict_level = "red"
    elif unexpected:
        grade = "B"
        verdict_label = "⚠️ 存在未获授权或来源待核实的样条面"
        verdict_level = "amber"
    elif has_fallback:
        grade = "B"
        verdict_label = "⚠️ 偏差达标，但存在解析面回退碎面"
        verdict_level = "amber"
    elif retained_tris > 0 or (total_faces > 300 and bspline_cnt == 0):
        grade = "A"
        verdict_label = ("✅ 混合重建通过（含非初等面细分）" if bspline_cnt
                         else "✅ 严格纯解析零样条通过（含非初等面细分）")
        verdict_level = "green"
    else:
        grade = "A+"
        verdict_label = "🏆 优秀 · 水密无回退高质量 CAD 重建"
        verdict_level = "green"

    if verify_passed is False and failure_reasons:
        diagnostics.append({"level": "error", "text": f"验证未通过原因：{', '.join(failure_reasons)}"})
    if free_edges == 0 and occt_valid:
        diagnostics.append({"level": "success", "text": "水密实体校验通过：0 自由边，OCCT BRepCheck 完全合法。"})
    if has_fallback:
        diagnostics.append({
            "level": "warn",
            "text": f"检测到回退曲面：整区降级 {demoted_regs} 个 · 局部剥离 {peeled_tris} 片三角 · 共 {fb_faces_cnt} 个标红回退碎面。",
        })
    else:
        diagnostics.append({"level": "success", "text": "解析曲面零回退：0 整区降级、0 局部剥离碎面。"})

    if bspline_cnt > 0:
        bs_rids = sorted({str(f["source_region_id"]) for f in brep_faces
                          if f.get("surface_type") == "bspline" and f.get("source_region_id") is not None})
        diagnostics.append({
            "level": "warn" if unexpected else "info",
            "text": f"样条面共 {bspline_cnt} 张，允许的 B 样条自由面 {audit['allowed_bspline_faces']} 张，"
                    f"未获授权或待核实 {unexpected} 张。映射到的区域 "
                    + (", ".join(f"R#{x}" for x in bs_rids) or "未知") + "。",
        })
    if high_edge_faces:
        top_e = high_edge_faces[0]
        diagnostics.append({
            "level": "info",
            "text": f"边界细分热点提示：共 {high_edge_count} 个拓扑面边数 ≥ 40（最高 Face #{top_e['face_id']} {top_e['surface_type']} 含 {top_e['n_edges']} 条边，通常位于与非初等自由面/螺旋齿接壤的锯齿边界）。",
        })

    return {
        "schema": "mesh2brep.quality_report.v1",
        "generated_at": now_str,
        "part_id": part_id,
        "part_name": part_name,
        "grade": grade,
        "verdict_label": verdict_label,
        "verdict_level": verdict_level,
        "mode": mode,
        "operator_summary": operators,
        "path_used": path_used,
        "summary": {
            "stl_triangles": stl_tris,
            "seg_regions": int(s1_m.get("region_count") or len(regions)),
            "step_faces": total_faces,
            "compression_ratio": compression_ratio,
            "step_edges": total_edges,
            "topological_edges": s2_m.get("topological_edges"),
            "seam_edges": s2_m.get("seam_edges"),
            "non_seam_edges": total_edges,
            "degenerate_edges": s2_m.get("degenerate_edges"),
            "full_circle_edges": s2_m.get("full_circle_edges"),
            "step_vertices": total_verts,
            "avg_edges_per_face": avg_edges_per_face,
            "exact_intersection_edges": exact_inter_edges,
            "chord_edges": chord_edges,
            "free_edges": free_edges,
            "occt_valid": occt_valid,
            "verify_passed": verify_passed,
            "max_bidir_dev_mm": max_dev,
            "demoted_regions": demoted_regs,
            "peeled_triangles": peeled_tris,
            "fallback_faces": fb_faces_cnt,
            "retained_triangles": retained_tris,
            "bspline_faces": bspline_cnt,
            "raw_forbidden_splines": raw_splines,
            **audit,
            "volume_step_mm3": round(float(vol_step), 3) if vol_step is not None else None,
            "volume_stl_mm3": round(float(vol_mesh), 3) if vol_mesh is not None else None,
            "volume_diff_pct": vol_diff_pct,
            "max_face_tol_mm": float(f"{max_face_tol:.2e}") if max_face_tol > 0 else 0.0,
            "max_edge_tol_mm": float(f"{max_edge_tol:.2e}") if max_edge_tol > 0 else 0.0,
            "max_vert_tol_mm": float(f"{max_vert_tol:.2e}") if max_vert_tol > 0 else 0.0,
            "stage1_wall_sec": float(s1_m.get("wall_seconds") or 0.0),
            "stage2_wall_sec": float(s2_m.get("wall_seconds") or 0.0),
            "stage3_wall_sec": float(s3_m.get("wall_seconds") or 0.0),
        },
        "surface_breakdown": surface_breakdown,
        "edge_curve_counts": edge_curve_counts,
        "high_edge_faces": high_edge_faces,
        "fallback_warnings": fb_warnings,
        "diagnostics": diagnostics,
        "stage1_passes": s1_passes,
        "stage2_passes": s2_passes,
    }


def render_quality_report_markdown(rep: dict[str, Any]) -> str:
    """Render the structured quality report as a clean standalone Markdown document."""
    s = rep["summary"]
    lines = [
        f"# CAD 重建质量报告 — {rep['part_name']}",
        "",
        f"- **生成时间**：`{rep['generated_at']}`",
        f"- **综合评级**：**`{rep['grade']}`** — {rep['verdict_label']}",
        f"- **重建模式**：{rep['mode']}（路径：`{rep.get('path_used') or 'builtin'}`）",
        "",
        "## 1. 核心质量指标",
        "",
        "| 指标 | 实测结果 |",
        "| :--- | :--- |",
        f"| 网格压缩比 | `{s['stl_triangles']:,}` STL 三角 → **`{s['step_faces']}`** STEP 拓扑面（**{s['compression_ratio']}×**） |",
        f"| Stage 1 分割区域 | `{s['seg_regions']}` 个曲面区域（耗时 `{s['stage1_wall_sec']}s`） |",
        f"| 拓扑边 / 顶点 | `{s['step_edges']:,}` 条非接缝拓扑边（平均 `{s['avg_edges_per_face']}` 边/面） · `{s['step_vertices']:,}` 顶点 |",
        f"| 水密性与 OCCT 有效性 | `occt_valid={s['occt_valid']}` · 自由边 `{s['free_edges']}` |",
        f"| 双向最大偏差 (Hausdorff) | `{s['max_bidir_dev_mm']:.5f} mm`（验证：`{s['verify_passed']}`） |" if s["max_bidir_dev_mm"] >= 0 else "| 双向最大偏差 | 未运行 Stage 3 |",
        f"| 解析面回退统计 | 整区降级 `{s['demoted_regions']}` · 局部剥离 `{s['peeled_triangles']}` 三角 · 回退碎面 `{s['fallback_faces']}` |",
        f"| 非初等 B 样条面 / 残余三角 | B 样条 `{s['bspline_faces']}` 面 · 3 边残余三角 `{s['retained_triangles']}` |",
        f"| 容差峰值 (面 / 边 / 点) | `{s['max_face_tol_mm']}` / `{s['max_edge_tol_mm']}` / `{s['max_vert_tol_mm']}` mm |",
    ]
    if "allowed_bspline_faces" in s:
        lines.append(f"| 样条授权核对 | 允许 {s['allowed_bspline_faces']} 张 · 未获授权或待核实 "
                     f"{s['unexpected_spline_faces']} 张 · 依据 `{s['spline_policy_source']}` |")
        if s.get("bspline_consumed_triangles") is not None:
            lines.append(f"| 自由面拟合 | 消耗 {s['bspline_consumed_triangles']} 个非初等三角 |")
        if s.get("bspline_smoothed_curves") is not None:
            lines.append(f"| 自由面边界平滑 | 接受 {s['bspline_smoothed_curves']} 条 · "
                         f"拒绝 {s['bspline_rejected_curves']} 条 |")
    if s["volume_step_mm3"] is not None:
        lines.append(
            f"| 体积守恒 | STEP `{s['volume_step_mm3']}` mm³ vs STL `{s['volume_stl_mm3']}` mm³（差异 `{s['volume_diff_pct']}%`） |"
        )

    lines.extend(["", "## 2. 曲面类型构成", "", "| 曲面类型 | 面数 | 总面积 (mm²) | 面积占比 |", "| :--- | ---: | ---: | ---: |"])
    for row in rep.get("surface_breakdown") or []:
        lines.append(f"| {row['label']} | {row['count']} | {row['area_mm2']} | {row['area_pct']}% |")

    if rep.get("edge_curve_counts"):
        ec_str = " · ".join(f"`{k}`: {v}" for k, v in sorted(rep["edge_curve_counts"].items(), key=lambda x: -x[1]))
        lines.extend(["", "## 3. 拓扑边曲线构成", "", ec_str])

    lines.extend(["", "## 4. 自动诊断与告警", ""])
    for d in rep.get("diagnostics") or []:
        icon = {"success": "✅", "warn": "⚠️", "error": "❌", "info": "ℹ️"}.get(d["level"], "•")
        lines.append(f"- {icon} {d['text']}")
    for w in rep.get("fallback_warnings") or []:
        lines.append(f"- ⚠️ {w}")

    if s.get("topological_edges") is not None:
        lines.append(
            f"\n拓扑边共 {s['topological_edges']} 条，其中接缝 {s['seam_edges']} 条，"
            f"退化边 {s['degenerate_edges']} 条。可见边中有 {s['full_circle_edges']} 条完整圆。"
        )
    if rep.get("high_edge_faces"):
        lines.extend(["", "### 边数热点面 (≥ 40 边)", "", "| STEP 面 | 类型 | 边数 | 来源 Stage 1 | 曲线构成 |", "| :--- | :--- | ---: | :--- | :--- |"])
        for hf in rep["high_edge_faces"]:
            lines.append(
                f"| Face #{hf['face_id']} | `{hf['surface_type']}` | {hf['n_edges']} | R#{hf['source_region_id']} | `{hf['edge_types']}` |"
            )

    if rep.get("stage1_passes") or rep.get("stage2_passes"):
        lines.extend(["", "## 5. 算子流水线执行记录", "", "| 阶段 | 算子名称 | 命中/生效 | 回滚 | 耗时 (ms) |", "| :--- | :--- | ---: | ---: | ---: |"])
        for stage in (1, 2):
            for p in rep.get(f"stage{stage}_passes") or []:
                lines.append(f"| Stage {stage} | `{p['name']}` | {p['applied']} | {p['rolled_back']} | {p['wall_ms']} |")
        if rep.get("operator_summary"):
            lines.extend(["", "### 算子溯源汇总", "",
                          "生效数按各算子的单位累计。同一面可有多个来源标签，标签数不等于实际改面数。"
                          "未提供映射时记为 —。", "",
                          "| 阶段 | 算子 | 生效合计 | 回滚 | 跳过 | 区域标签 | STEP 面标签 |",
                          "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
            for stage, summary in rep["operator_summary"].items():
                for name, row in summary.items():
                    reg, face = row.get("tagged_regions"), row["tagged_step_faces"]
                    lines.append(f"| {stage} | `{name}` | {row['applied']} {row['unit']} | "
                                 f"{row['rolled_back']} | {row['skipped']} | "
                                 f"{reg if reg is not None else '—'} | {face if face is not None else '—'} |")
            for p in rep.get("stage2_passes") or []:
                if p["name"] in _UNITS and p.get("notes"):
                    lines.extend(["", f"- `{p['name']}` · {p['notes']}"])

    lines.append("")
    return "\n".join(lines)


def write_quality_report_files(
    part: dict[str, Any],
    seg_node: dict[str, Any] | None,
    brep_node: dict[str, Any] | None,
    verify_node: dict[str, Any] | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Generate and persist `quality_report.json` + `quality_report.md` inside `out_dir`."""
    rep = build_quality_report(part, seg_node, brep_node, verify_node)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "quality_report.json"
    md_path = out_dir / "quality_report.md"
    json_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_quality_report_markdown(rep), encoding="utf-8")
    rep["report_json_path"] = str(json_path)
    rep["report_md_path"] = str(md_path)
    return rep
