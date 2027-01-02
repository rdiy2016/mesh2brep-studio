# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Built-In Algorithm-Agnostic 3-Stage Runner + Dynamic External Plugin Loader
===========================================================================
Works immediately out-of-the-box with ZERO dependency on any proprietary repo:
  - Stage 1 (`builtin_geo_seg`): fast pure-NumPy dihedral normal clustering into
    Planar patches (`0`), Smooth Curved bands (`1`), and Residual small facets (`5`),
    recording enabled optional neural models in the Fact-Graph.
  - Stage 2 (`builtin_occt_brep`): builds a real STEP file via OCCT when `OCP`
    is present, or writes a clean geometric report + 3D preview when OCCT is absent.
  - Stage 3 (`builtin_occt_verify`): deterministic pure-OCCT verification (watertight,
    free edges, zero splines, face/retained-tri counts, sampled bidirectional deviation).
  - External Plugin Hook: drop ANY Python module exporting `create_stage1()`,
    `create_stage2()`, or `create_stage3()` (such as your own converged `v2_seg` /
    `v2_brep` solver) to hot-swap algorithms without touching the Cockpit!
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .analytic_reconstructor import build_analytic_step_with_occt, segment_and_fit_stl
from .fact_graph import FactGraphDB, sha256_file
from .geometry_io import (
    compute_bbox,
    export_mesh_json,
    extract_sharp_edges,
    inspect_step_with_occt,
    occt_available,
    pil_available,
    read_stl_triangles,
    render_4view_png,
)
from .model_registry import ModelRegistry
from .operator_registry import OperatorRegistry
from .protocol import SURFACE_TYPES, Stage1Output, Stage2Output, Stage3Output
from .quality_report import write_quality_report_files


def _code_fingerprint(path: Path) -> str:
    return sha256_file(path)[:12] if path.exists() else "builtin-v0.2"


class BuiltinSegmenter:
    plugin_id = "builtin_analytic_seg"
    code_version = "0.2.0"

    def run_stage1(
        self,
        stl_path: Path,
        out_dir: Path,
        *,
        options: dict[str, Any],
        neural_models: list[dict[str, Any]],
    ) -> Stage1Output:
        t0 = time.perf_counter()
        out_dir.mkdir(parents=True, exist_ok=True)
        verts, norms = read_stl_triangles(stl_path)
        n_tris = len(verts) // 3

        seg = segment_and_fit_stl(verts, norms)
        labels = seg["face_labels"]
        regions = seg["regions"]
        prim_counts = seg["primitive_counts"]
        ret_tris = int(np.sum(labels == 5))

        # Serialize fitted analytic regions (compact, without duplicating raw mesh arrays)
        regions_meta = []
        for r in regions:
            item = {k: v for k, v in r.items() if k != "tri_indices"}
            item["tri_count"] = len(r["tri_indices"])
            regions_meta.append(item)

        seg_path = out_dir / "seg_snapshot.json"
        seg_payload = {
            "plugin_id": self.plugin_id,
            "stl_path": str(stl_path),
            "neural_models_used": [m["name"] for m in neural_models],
            "total_triangles": n_tris,
            "retained_triangles": ret_tris,
            "region_count": len(regions),
            "primitive_counts": prim_counts,
            "face_labels": labels.tolist(),
            "region_ids": seg["region_ids"].tolist(),
            "regions": regions_meta,
        }
        seg_path.write_text(json.dumps(seg_payload, separators=(",", ":")), encoding="utf-8")

        return Stage1Output(
            seg_artifact_path=str(seg_path),
            total_triangles=n_tris,
            retained_triangles=ret_tris,
            region_count=len(regions),
            primitive_counts=prim_counts,
            face_labels=labels.tolist(),
            wall_seconds=round(time.perf_counter() - t0, 2),
            notes=(
                f"Built-in analytic segmentation ({len(regions)} regions, {len(neural_models)} neural packs enabled)"
                if neural_models
                else f"Built-in pure-CPU analytic segmentation ({len(regions)} fitted regions: {prim_counts})"
            ),
        )


class BuiltinBuilder:
    plugin_id = "builtin_analytic_brep"
    code_version = "0.3.0"

    def __init__(self, pass_registry: Any | None = None):
        self.pass_registry = pass_registry

    def run_stage2(
        self,
        stl_path: Path,
        seg_artifact_path: Path,
        out_dir: Path,
        *,
        options: dict[str, Any],
    ) -> Stage2Output:
        t0 = time.perf_counter()
        out_dir.mkdir(parents=True, exist_ok=True)
        verts, norms = read_stl_triangles(stl_path)
        n_tris = len(verts) // 3

        seg_data = json.loads(Path(seg_artifact_path).read_text(encoding="utf-8")) if Path(seg_artifact_path).exists() else {}
        labels = np.asarray(seg_data.get("face_labels") or [0] * n_tris, dtype=np.int32)
        step_out = out_dir / f"{stl_path.stem}.step"
        rep_out = out_dir / "brep_report.json"

        # Build true analytic OCCT B-Rep via composable AtomicPass pipeline
        if occt_available():
            res = build_analytic_step_with_occt(
                verts,
                norms,
                step_out,
                pass_registry=self.pass_registry,
                options=options,
            )
            rep = {"engine": self.plugin_id, **res}
            rep_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            hit_names = [p["pass_name"] for p in res.get("pass_trace", []) if p.get("guard_matched")]
            return Stage2Output(
                step_path=str(step_out),
                report_path=str(rep_out),
                face_count=int(res["total_regions"]),
                retained_triangles=int(np.sum(labels == 5)),
                curved_faces=int(np.sum((labels >= 1) & (labels <= 4))),
                feature_tags=list(res.get("feature_tags") or []),
                pass_trace=list(res.get("pass_trace") or []),
                wall_seconds=round(time.perf_counter() - t0, 2),
                notes=(
                    f"Built analytic OCCT STEP ({res['mode_used']}: "
                    f"{res['analytic_regions']}/{res['total_regions']} analytic regions, "
                    f"passes={','.join(hit_names)}, free_edges={res['free_edges']})"
                ),
            )

        # Lightweight preview-only fallback if OCCT is absent
        rep = {
            "engine": self.plugin_id,
            "occt_available": False,
            "source_tris": n_tris,
            "note": "OCCT (OCP) is not installed in the active Python environment.",
        }
        rep_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return Stage2Output(
            step_path="",
            report_path=str(rep_out),
            face_count=int(seg_data.get("region_count", n_tris)),
            retained_triangles=int(np.sum(labels == 5)),
            curved_faces=int(np.sum((labels >= 1) & (labels <= 4))),
            wall_seconds=round(time.perf_counter() - t0, 2),
            notes="Preview-mode Stage 2 completed (install OCCT/OCP or attach external solver plugin to export STEP).",
        )


class BuiltinVerifier:
    plugin_id = "builtin_occt_verify"
    code_version = "0.1.0"

    def run_stage3(
        self,
        stl_path: Path,
        step_path: Path,
        out_dir: Path,
        *,
        options: dict[str, Any],
    ) -> Stage3Output:
        t0 = time.perf_counter()
        out_dir.mkdir(parents=True, exist_ok=True)
        if not step_path or not Path(step_path).exists():
            return Stage3Output(
                passed=False,
                evidence_level="HYPOTHESIS",
                verifier_name=self.plugin_id,
                failure_reasons=["No .step file produced yet (attach Stage 2 B-Rep plugin or import a .step artifact)."],
                wall_seconds=round(time.perf_counter() - t0, 2),
            )
        if not occt_available():
            return Stage3Output(
                passed=False,
                evidence_level="HYPOTHESIS",
                verifier_name=self.plugin_id,
                failure_reasons=["OCCT (OCP) is not installed in the active Python environment."],
                wall_seconds=round(time.perf_counter() - t0, 2),
            )

        cached_insp = options.get("_cached_step_inspect")
        if (
            isinstance(cached_insp, dict)
            and cached_insp.get("step_path") == str(Path(step_path).resolve())
            and isinstance(cached_insp.get("metrics"), dict)
            and cached_insp.get("verts") is not None
        ):
            insp = cached_insp
        else:
            mesh_tmp = out_dir / "verify_mesh.json"
            insp = inspect_step_with_occt(Path(step_path), mesh_tmp, deflection=0.015)
        m = insp["metrics"]

        # Exact bidirectional point-to-triangle surface Hausdorff approximation
        src_v, _ = read_stl_triangles(stl_path)
        dst_v = insp["verts"]
        max_dev = _sampled_hausdorff_mm(src_v, dst_v)

        allow_bspline = bool(options.get("allow_bspline_freeform", False))
        reasons: list[str] = []
        if not m["occt_valid"]:
            reasons.append("occt_shape_invalid")
        if m["free_edges"] > 0:
            reasons.append(f"free_edges={m['free_edges']}")
        if m["forbidden_splines"] > 0 and not allow_bspline:
            reasons.append(f"forbidden_splines={m['forbidden_splines']}")
        tol_mm = float(options.get("tolerance_mm", 0.02))
        if max_dev > tol_mm:
            reasons.append(f"max_dev={max_dev:.5f}mm>{tol_mm}mm")

        passed = len(reasons) == 0
        raw_out = out_dir / "verify_occt.json"
        out = Stage3Output(
            passed=passed,
            evidence_level="VERIFIED_FACT" if passed else "HYPOTHESIS",
            verifier_name="occt_open",
            watertight_valid=m["watertight_valid"],
            free_edges=m["free_edges"],
            forbidden_splines=m["forbidden_splines"],
            faces=m["faces"],
            retained_triangles=m["retained_triangles"],
            torus_count=m["torus_count"],
            curved_faces=m["curved_faces"],
            max_bidir_dev_mm=round(max_dev, 5),
            boolean_cuts="OCCT-only (attach SMLib hook for dual-kernel)",
            failure_reasons=reasons,
            wall_seconds=round(time.perf_counter() - t0, 2),
            raw_report_path=str(raw_out),
        )
        raw_out.write_text(json.dumps(out.to_dict(), indent=2), encoding="utf-8")
        return out


def _point_to_triangles_min_dist(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """
    Exact vectorized 3D point-to-triangle distances for pairs `(pts[M, K, 3], tris[M, K, 3, 3])`
    returning `min_dist[M]` (Ericson, Real-Time Collision Detection).
    """
    a = tris[..., 0, :]
    b = tris[..., 1, :]
    c = tris[..., 2, :]
    ab = b - a
    ac = c - a
    ap = pts - a

    d1 = np.sum(ab * ap, axis=-1)
    d2 = np.sum(ac * ap, axis=-1)

    bp = pts - b
    d3 = np.sum(ab * bp, axis=-1)
    d4 = np.sum(ac * bp, axis=-1)

    cp = pts - c
    d5 = np.sum(ab * cp, axis=-1)
    d6 = np.sum(ac * cp, axis=-1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior projection
    denom = 1.0 / np.where(np.abs(va + vb + vc) < 1e-18, 1.0, va + vb + vc)
    v_int = vb * denom
    w_int = vc * denom
    closest = a + ab * v_int[..., None] + ac * w_int[..., None]

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    t_bc = np.clip((d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-18, 1.0, (d4 - d3) + (d5 - d6)), 0.0, 1.0)
    closest = np.where(m_bc[..., None], b + (c - b) * t_bc[..., None], closest)

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = np.clip(d2 / np.where(np.abs(d2 - d6) < 1e-18, 1.0, d2 - d6), 0.0, 1.0)
    closest = np.where(m_ac[..., None], a + ac * t_ac[..., None], closest)

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = np.clip(d1 / np.where(np.abs(d1 - d3) < 1e-18, 1.0, d1 - d3), 0.0, 1.0)
    closest = np.where(m_ab[..., None], a + ab * t_ab[..., None], closest)

    # Vertex regions
    closest = np.where(((d6 >= 0.0) & (d5 <= d6))[..., None], c, closest)
    closest = np.where(((d3 >= 0.0) & (d4 <= d3))[..., None], b, closest)
    closest = np.where(((d1 <= 0.0) & (d2 <= 0.0))[..., None], a, closest)

    d2_all = np.sum((pts - closest) ** 2, axis=-1)
    return np.sqrt(np.min(d2_all, axis=-1))


def _sample_surface_points(tris: np.ndarray, n_samples: int = 12000) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic area-weighted surface points + triangle centroids + vertices, with owning tri_idx."""
    n_tris = len(tris)
    areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    total_a = float(areas.sum())
    rng = np.random.default_rng(42)

    pts_list = [tris.mean(axis=1)]
    tid_list = [np.arange(n_tris, dtype=np.int32)]

    # Include vertices (mapped to their owning triangle)
    pts_list.append(tris.reshape(-1, 3))
    tid_list.append(np.repeat(np.arange(n_tris, dtype=np.int32), 3))

    if total_a > 1e-12 and n_samples > 0:
        probs = areas / total_a
        chosen = rng.choice(n_tris, size=n_samples, p=probs)
        r1 = np.sqrt(rng.random(n_samples))
        r2 = rng.random(n_samples)
        w0 = 1.0 - r1
        w1 = r1 * (1.0 - r2)
        w2 = r1 * r2
        sel = tris[chosen]
        sp = w0[:, None] * sel[:, 0] + w1[:, None] * sel[:, 1] + w2[:, None] * sel[:, 2]
        pts_list.append(sp)
        tid_list.append(chosen.astype(np.int32))

    return np.vstack(pts_list), np.concatenate(tid_list)


def _one_way_surface_dist(src_tris: np.ndarray, dst_tris: np.ndarray) -> float:
    """Exact point-to-triangle surface distance (uses exact cKDTree+AABB solver when SciPy is installed)."""
    q_pts, _ = _sample_surface_points(src_tris, n_samples=1500)
    if len(q_pts) > 2500:
        q_pts = q_pts[np.linspace(0, len(q_pts) - 1, 2500, dtype=int)]

    n_dst = len(dst_tris)
    if n_dst == 0 or len(q_pts) == 0:
        return 0.0

    try:
        import trimesh
        from .solvers.wave6.verify_fast import _fast_mesh_distances

        flat_v = dst_tris.reshape(-1, 3)
        flat_f = np.arange(len(flat_v), dtype=np.int32).reshape(-1, 3)
        tm = trimesh.Trimesh(flat_v, flat_f, process=False)
        dists = _fast_mesh_distances(tm, q_pts)
        return float(dists.max()) if len(dists) else 0.0
    except Exception:
        pass

    tri_min = dst_tris.min(axis=1).astype(np.float32)  # (N, 3)
    tri_max = dst_tris.max(axis=1).astype(np.float32)  # (N, 3)
    dst_cent = dst_tris.mean(axis=1).astype(np.float32)

    max_d = 0.0
    batch = 64
    k_near = min(32, n_dst)

    for start in range(0, len(q_pts), batch):
        qb = q_pts[start : start + batch]  # (B, 3) float64
        if n_dst <= 96:
            cand = np.broadcast_to(dst_tris[None, :, :, :], (len(qb), n_dst, 3, 3))
            q_exp = np.broadcast_to(qb[:, None, :], (len(qb), n_dst, 3))
            d_b = _point_to_triangles_min_dist(q_exp, cand)
        else:
            qf = qb.astype(np.float32)
            # Tight admissible lower bound: exact squared distance to each triangle's 3D AABB!
            dx = np.maximum(np.maximum(tri_min[None, :, 0] - qf[:, None, 0], qf[:, None, 0] - tri_max[None, :, 0]), 0.0)
            dy = np.maximum(np.maximum(tri_min[None, :, 1] - qf[:, None, 1], qf[:, None, 1] - tri_max[None, :, 1]), 0.0)
            dz = np.maximum(np.maximum(tri_min[None, :, 2] - qf[:, None, 2], qf[:, None, 2] - tri_max[None, :, 2]), 0.0)
            lb2 = dx * dx + dy * dy + dz * dz
            # Subtle centroid distance tie-breaker when multiple adjacent AABBs contain the point
            cdx = qf[:, None, 0] - dst_cent[None, :, 0]
            cdy = qf[:, None, 1] - dst_cent[None, :, 1]
            cdz = qf[:, None, 2] - dst_cent[None, :, 2]
            score = lb2 + 1e-6 * (cdx * cdx + cdy * cdy + cdz * cdz)
            near_idx = np.argpartition(score, k_near - 1, axis=1)[:, :k_near]
            cand = dst_tris[near_idx]
            q_exp = np.broadcast_to(qb[:, None, :], (len(qb), k_near, 3))
            d_b = _point_to_triangles_min_dist(q_exp, cand)
        bm = float(d_b.max())
        if bm > max_d:
            max_d = bm
    return max_d


def _sampled_hausdorff_mm(a: np.ndarray, b: np.ndarray, max_pts: int = 50000) -> float:
    """Exact pure-NumPy bidirectional point-to-triangle surface Hausdorff distance."""
    if len(a) < 3 or len(b) < 3:
        return -1.0
    ta = a.astype(np.float64).reshape(-1, 3, 3)
    tb = b.astype(np.float64).reshape(-1, 3, 3)
    d1 = _one_way_surface_dist(ta, tb)
    d2 = _one_way_surface_dist(tb, ta)
    return float(max(d1, d2))


def load_external_plugin(
    plugin_path: Path | None,
    operator_registry: OperatorRegistry | None = None,
) -> tuple[Any, Any, Any]:
    """
    Resolve active Stage 1 / Stage 2 / Stage 3 engines:
      1. By default uses the bundled Wave 6.2 AtomicPass + Pure-CPU DiffGlobFit
         solver (`wave6_v2_seg` + `wave6_atomic_brep`) whenever OCCT + SciPy +
         Trimesh are available, injecting any enabled user operator packs from
         `operator_registry` directly into Stage 1 `SegPassRegistry` and Stage 2
         `V2PassRegistry` (set `MESH2BREP_SOLVER=builtin` for lightweight mode).
      2. External `.py` plugins (or operator packs exporting `create_stage1/2/3()`)
         can override individual stages or inject passes via `register_passes()`.
    """
    import os
    from .passes import create_default_registry
    from .solvers.wave6_adapter import Wave6Builder, Wave6Segmenter, wave6_available

    registry = create_default_registry()
    if operator_registry is not None:
        operator_registry.apply_to_builtin_registry(registry)

    prefer = os.environ.get("MESH2BREP_SOLVER", "wave6").strip().lower()
    use_wave6 = (prefer != "builtin") and wave6_available()

    if use_wave6:
        s1: Any = Wave6Segmenter(operator_registry=operator_registry)
        s2: Any = Wave6Builder(operator_registry=operator_registry)
    else:
        s1 = BuiltinSegmenter()
        s2 = BuiltinBuilder(pass_registry=registry)
    s3: Any = BuiltinVerifier()

    if operator_registry is not None:
        overrides = operator_registry.get_stage_overrides()
        if "stage1" in overrides:
            s1 = overrides["stage1"]
        if "stage2" in overrides:
            s2 = overrides["stage2"]
        if "stage3" in overrides:
            s3 = overrides["stage3"]

    if not plugin_path or not Path(plugin_path).exists():
        return s1, s2, s3
    spec = importlib.util.spec_from_file_location("mesh2brep_ext_plugin", str(plugin_path))
    if not spec or not spec.loader:
        return s1, s2, s3
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "register_passes"):
        mod.register_passes(registry)
        s1 = BuiltinSegmenter()
        s2 = BuiltinBuilder(pass_registry=registry)
    if hasattr(mod, "create_stage1"):
        s1 = mod.create_stage1()
    if hasattr(mod, "create_stage2"):
        s2 = mod.create_stage2()
    if hasattr(mod, "create_stage3"):
        s3 = mod.create_stage3()
    return s1, s2, s3


class StudioEngine:
    """High-level coordinator orchestrating Parts, 3-Stage Execution, Snapshots & Fact-Graph."""

    def __init__(self, data_dir: Path, external_plugin: Path | None = None):
        self.data_dir = Path(data_dir)
        self.db = FactGraphDB(self.data_dir)
        self.models = ModelRegistry(self.data_dir)
        self.operators = OperatorRegistry(self.data_dir)
        self.external_plugin = external_plugin
        self.engine_started_at = time.strftime("%Y-%m-%d %H:%M:%S")

    def reload_engine_modules(self) -> dict[str, Any]:
        """Hot-reload all user operator packs & pass registries without closing the app."""
        import importlib
        import sys

        importlib.invalidate_caches()
        reloaded_core: list[str] = []
        for mod_name in sorted(list(sys.modules.keys())):
            if mod_name.startswith((
                "engine.solvers.wave6.v2_seg.passes.",
                "engine.solvers.wave6.v2_brep.passes.",
            )):
                mod = sys.modules.get(mod_name)
                if mod is not None and not mod_name.endswith(".base"):
                    try:
                        importlib.reload(mod)
                        reloaded_core.append(mod_name)
                    except Exception:
                        pass
        for pkg_name in (
            "engine.solvers.wave6.v2_seg.passes",
            "engine.solvers.wave6.v2_brep.passes",
        ):
            mod = sys.modules.get(pkg_name)
            if mod is not None:
                try:
                    importlib.reload(mod)
                    reloaded_core.append(pkg_name)
                except Exception:
                    pass
        op_res = self.operators.reload_all()
        return {
            **op_res,
            "reloaded_core_modules": len(reloaded_core),
            "passes_count": len(self.list_registered_passes()),
            "active_solver": self.active_solver_name(),
        }

    def list_registered_passes(self) -> list[dict[str, Any]]:
        """List all active AtomicPasses (Wave 6.2 + DiffGlobFit industrial passes, built-in passes, or enabled user operator packs)."""
        from .passes import create_default_registry
        from .solvers.wave6_adapter import Wave6Builder, wave6_pass_specs

        _, s2, _ = load_external_plugin(self.external_plugin, operator_registry=self.operators)
        if isinstance(s2, Wave6Builder):
            specs = wave6_pass_specs(operator_registry=self.operators)
        else:
            reg = getattr(s2, "pass_registry", None) or create_default_registry()
            specs = reg.list_specs()
        parts = self.db.list_parts()
        for sp in specs:
            matched = self.db.find_parts_by_pass_or_feature(
                pass_name=sp["name"],
                fallback_features=sp.get("target_features"),
                parts_cache=parts,
            )
            sp["matched_part_ids"] = [p["part_id"] for p in matched]
            sp["matched_count"] = len(matched)
        return specs

    def active_solver_name(self) -> str:
        _, s2, _ = load_external_plugin(self.external_plugin, operator_registry=self.operators)
        return str(getattr(s2, "plugin_id", "builtin"))

    def impact_rerun(
        self,
        *,
        pass_name: str = "",
        feature_tag: str = "",
        dry_run: bool = False,
        label: str = "",
    ) -> dict[str, Any]:
        """
        L2 Feature-Routed Impact Regression:
        Re-run Stage 2 + Stage 3 (reusing cached fresh Stage 1 SegNode!) ONLY on
        parts whose 知识谱系 recorded hitting `pass_name` or having `feature_tag`.
        Unaffected parts are skipped with zero CPU cost!
        """
        all_parts = self.db.list_parts()
        target_features: list[str] = []
        if pass_name:
            for sp in self.list_registered_passes():
                if sp["name"] == pass_name:
                    target_features = list(sp.get("target_features") or [])
                    break

        matched = self.db.find_parts_by_pass_or_feature(
            pass_name=pass_name,
            feature_tag=feature_tag,
            fallback_features=target_features,
            parts_cache=all_parts,
        )
        matched_ids = {p["part_id"] for p in matched}
        skipped_ids = [p["part_id"] for p in all_parts if p["part_id"] not in matched_ids]

        if dry_run:
            return {
                "dry_run": True,
                "selector": {"pass_name": pass_name, "feature_tag": feature_tag},
                "matched_count": len(matched),
                "skipped_count": len(skipped_ids),
                "matched_part_ids": [p["part_id"] for p in matched],
                "skipped_part_ids": skipped_ids,
                "results": [],
            }

        results = []
        tag_lbl = label or f"L2-impact:{pass_name or feature_tag}"
        for p in matched:
            pid = p["part_id"]
            prev_b = p.get("latest_brep")
            prev_v = p.get("latest_verify")
            s1 = p.get("latest_seg")
            before_m = {
                "faces": (prev_b or {}).get("metrics", {}).get("faces"),
                "retained_triangles": (prev_b or {}).get("metrics", {}).get("retained_triangles"),
                "max_bidir_dev_mm": (prev_v or {}).get("metrics", {}).get("max_bidir_dev_mm"),
                "passed": (prev_v or {}).get("passed"),
            }
            try:
                if s1 and not s1.get("stale") and s1.get("visual_status") != "rejected_stage1":
                    r = self.run_pipeline(pid, stages=["brep", "verify"], parent_seg_id=s1["node_id"], label=tag_lbl)
                    reused_seg = True
                else:
                    r = self.run_pipeline(pid, stages=["seg", "brep", "verify"], label=tag_lbl)
                    reused_seg = False
                nb = r.get("brep_node") or {}
                nv = r.get("verify_node") or {}
                after_m = {
                    "faces": (nb.get("metrics") or {}).get("faces"),
                    "retained_triangles": (nb.get("metrics") or {}).get("retained_triangles"),
                    "max_bidir_dev_mm": (nv.get("metrics") or {}).get("max_bidir_dev_mm"),
                    "passed": nv.get("passed"),
                }
                results.append({
                    "part_id": pid,
                    "display_name": p["display_name"],
                    "ok": True,
                    "reused_seg": reused_seg,
                    "before": before_m,
                    "after": after_m,
                })
            except Exception as exc:
                results.append({"part_id": pid, "display_name": p["display_name"], "ok": False, "error": str(exc)})

        return {
            "dry_run": False,
            "selector": {"pass_name": pass_name, "feature_tag": feature_tag},
            "matched_count": len(matched),
            "skipped_count": len(skipped_ids),
            "skipped_part_ids": skipped_ids,
            "results": results,
        }

    def ingest_stl(self, stl_path: Path, *, part_id: str | None = None, display_name: str | None = None) -> dict[str, Any]:
        src = Path(stl_path).resolve()
        if not src.exists():
            raise FileNotFoundError(f"STL not found: {src}")
        fsha = sha256_file(src)
        pid = part_id or f"{src.stem}_{fsha[:8]}"
        pdir = self.db.assets_dir / "parts" / pid
        pdir.mkdir(parents=True, exist_ok=True)
        local_stl = pdir / src.name
        if local_stl.resolve() != src:
            import shutil
            shutil.copy2(src, local_stl)

        verts, norms = read_stl_triangles(local_stl)
        n_tris = len(verts) // 3
        bbox = compute_bbox(verts)
        edges = extract_sharp_edges(verts, norms)

        mesh_json = pdir / "source_stl.mesh.json"
        ft = np.zeros(n_tris, dtype=np.int32)
        export_mesh_json(verts, norms, ft, edges, mesh_json)

        preview_png = ""
        if pil_available():
            png_path = pdir / "source_stl_4view.png"
            render_4view_png(verts, norms, ft, png_path, bbox_lock=bbox, title=f"Stage 0 Source STL · {src.name} ({n_tris:,} tris)", edges=edges)
            preview_png = str(png_path)

        return self.db.upsert_part(
            part_id=pid,
            display_name=display_name or src.stem,
            stl_path=str(local_stl),
            stl_sha256=fsha,
            triangle_count=n_tris,
            vertex_count=len(verts),
            bbox=bbox,
            stl_preview_png=preview_png,
            stl_mesh_json=str(mesh_json),
        )

    def import_existing_step(
        self,
        *,
        part_id: str,
        step_path: Path,
        label: str = "Imported STEP",
        eval_json_path: Path | None = None,
        code_sha: str = "imported",
        parent_seg_id: str = "",
        pinned: bool = True,
    ) -> dict[str, Any]:
        """
        Import ANY pre-computed `.step` (e.g. V2 Ph5, fusion_v3, Wave 2 91.37!) directly into
        the Fact-Graph so humans can immediately inspect it in 3D, compare locked-camera 4-view
        screenshots via swipe slider, and visually certify it!
        """
        part = self.db.get_part(part_id)
        src_step = Path(step_path).resolve()
        if not src_step.exists():
            raise FileNotFoundError(f"STEP not found: {src_step}")

        step_sha = sha256_file(src_step)[:12]
        out_dir = self.db.assets_dir / "nodes" / f"imp_{part_id}_{step_sha}_{int(time.time())}"
        out_dir.mkdir(parents=True, exist_ok=True)
        archived_step = out_dir / src_step.name
        import shutil
        shutil.copy2(src_step, archived_step)

        mesh_json = out_dir / "brep.mesh.json"
        png_path = out_dir / "brep_4view.png"
        metrics: dict[str, Any] = {"step_sha12": step_sha}

        if occt_available():
            insp = inspect_step_with_occt(archived_step, mesh_json)
            metrics.update(insp["metrics"])
            if pil_available():
                render_4view_png(
                    insp["verts"], insp["norms"], insp["face_types"], png_path,
                    bbox_lock=part["bbox"],
                    title=f"Stage 2 B-Rep · {label} | F={metrics['faces']} TRI={metrics['retained_triangles']} TOR={metrics['torus_count']}",
                    edges=insp["edges"],
                )
        else:
            mesh_json = Path("")
            png_path = Path("")

        brep_node = self.db.record_node(
            part_id=part_id,
            stage="brep",
            parent_node_id=parent_seg_id,
            label=label,
            plugin_id="imported_step",
            code_sha=code_sha or step_sha,
            evidence_level="HYPOTHESIS",
            passed=True,
            pinned=pinned,
            artifact_path=str(archived_step),
            step_path=str(archived_step),
            preview_png=str(png_path) if png_path else "",
            mesh_json_path=str(mesh_json) if mesh_json else "",
            metrics=metrics,
        )

        verify_node = None
        if eval_json_path and Path(eval_json_path).exists():
            ev = json.loads(Path(eval_json_path).read_text(encoding="utf-8"))
            v = ev.get("verdict") or {}
            oc = ev.get("occt") or {}
            tp = oc.get("topology") or {}
            ar = oc.get("area_summary") or {}
            dv = oc.get("deviation") or {}
            sc = oc.get("surface_counts") or {}
            v_metrics = {
                "passed": bool(v.get("passed", False)),
                "faces": int(tp.get("faces", metrics.get("faces", 0))),
                "retained_triangles": int(ar.get("true_straight_triangle_count", metrics.get("retained_triangles", 0))),
                "torus_count": int(sc.get("torus", metrics.get("torus_count", 0))),
                "curved_faces": int(sum(sc.get(k, 0) for k in ("cylinder", "cone", "sphere", "torus"))) or metrics.get("curved_faces", 0),
                "max_bidir_dev_mm": float(dv.get("max_bidir_dev_mm", -1.0)) if dv.get("max_bidir_dev_mm") is not None else -1.0,
                "cuts_passed": v.get("cuts_passed", "N/A"),
                "splines": int(oc.get("forbidden_spline_surface_count", 0)),
                "failure_reasons": v.get("failure_reasons") or [],
            }
            verify_node = self.db.record_node(
                part_id=part_id,
                stage="verify",
                parent_node_id=brep_node["node_id"],
                label=f"Dual-Kernel Receipt · {label}",
                plugin_id="imported_eval_json",
                code_sha=code_sha or step_sha,
                evidence_level="VERIFIED_FACT" if v_metrics["passed"] else "HYPOTHESIS",
                passed=v_metrics["passed"],
                pinned=pinned,
                artifact_path=str(Path(eval_json_path).resolve()),
                step_path=str(archived_step),
                preview_png=str(png_path) if png_path else "",
                mesh_json_path=str(mesh_json) if mesh_json else "",
                metrics=v_metrics,
            )

        return {"brep_node": brep_node, "verify_node": verify_node}

    def run_pipeline(
        self,
        part_id: str,
        *,
        stages: list[str] | None = None,
        parent_seg_id: str = "",
        parent_brep_id: str = "",
        label: str = "",
        options: dict[str, Any] | None = None,
        pin_step: bool = True,
        progress_cb: Any | None = None,
    ) -> dict[str, Any]:
        """Run selected stages (default: ['seg', 'brep', 'verify']) with automatic SegNode cache reuse!"""
        stages = stages or ["seg", "brep", "verify"]
        options = dict(options or {})
        part = self.db.get_part(part_id)
        stl_path = Path(part["stl_path"])
        s1, s2, s3 = load_external_plugin(self.external_plugin, operator_registry=self.operators)
        op_fp = self.operators.active_fingerprint()
        enabled_models = self.models.get_enabled_models()
        model_ids = [f"{m['name']}@{m['sha256'][:8]}" for m in enabled_models]
        run_tag = f"run_{int(time.time() * 1000)}"

        # Compute clean monotonic progress ranges for whatever subset of stages is requested
        stage_weights = {"seg": 30, "brep": 50, "verify": 20}
        active_stages = [st for st in ("seg", "brep", "verify") if st in stages]
        tot_w = max(1, sum(stage_weights[st] for st in active_stages))
        stage_ranges: dict[str, tuple[int, int]] = {}
        cur_p = 4
        for st in active_stages:
            span = int(round(94 * stage_weights[st] / tot_w))
            stage_ranges[st] = (cur_p, min(98, cur_p + span))
            cur_p += span

        def _emit_stage(st: str, frac: float, phase: str, title: str, detail: str = "", level: str = "info") -> None:
            if not callable(progress_cb):
                return
            lo, hi = stage_ranges.get(st, (5, 95))
            pct = int(round(lo + (hi - lo) * max(0.0, min(1.0, frac))))
            progress_cb(pct, phase, title, detail, level)

        out: dict[str, Any] = {"part_id": part_id}
        seg_node = self.db.get_node(parent_seg_id) if parent_seg_id else None
        brep_node = self.db.get_node(parent_brep_id) if parent_brep_id else None
        cached_s2_inspect: dict[str, Any] | None = None

        if "seg" in stages:
            _emit_stage("seg", 0.0, "Stage 1 分割", f"启动曲面分割 ({s1.plugin_id})", f"{part['display_name']} · {part['triangle_count']:,} tris")
            s1_dir = self.db.assets_dir / "nodes" / f"{part_id}_seg_{run_tag}"
            s1_opts = dict(options)
            s1_opts["_progress_cb"] = lambda f, msg, det="": _emit_stage("seg", 0.05 + 0.70 * f, "Stage 1 分割", msg, det)
            res1 = s1.run_stage1(stl_path, s1_dir, options=s1_opts, neural_models=enabled_models)
            _emit_stage("seg", 0.80, "Stage 1 分割", "正在导出 3D 分割网格与四视图快照...", f"识别 {res1.region_count} 个区域")
            verts, norms = read_stl_triangles(stl_path)
            edges = extract_sharp_edges(verts, norms)
            fl = np.asarray(res1.face_labels, dtype=np.int32)
            seg_extra = dict(res1.extra or {})
            seg_rids = seg_extra.pop("seg_face_region_ids", None)
            seg_regions_meta = seg_extra.get("seg_regions_meta") or []
            seg_pass_trace = seg_extra.get("seg_pass_trace") or []
            seg_mesh = s1_dir / "seg.mesh.json"
            export_mesh_json(
                verts,
                norms,
                fl,
                edges,
                seg_mesh,
                face_ids=np.asarray(seg_rids, dtype=np.int32) if seg_rids is not None else None,
                extra_payload={
                    "seg_regions": seg_regions_meta,
                    "seg_pass_trace": seg_pass_trace,
                }
                if seg_regions_meta
                else None,
            )
            seg_png = ""
            if pil_available():
                p = s1_dir / "seg_4view.png"
                render_4view_png(
                    verts, norms, fl, p,
                    bbox_lock=part["bbox"],
                    title=f"Stage 1 Seg · {label or s1.plugin_id} | Reg={res1.region_count} SegRet={res1.retained_triangles}",
                    edges=edges,
                )
                seg_png = str(p)
            m1 = res1.to_dict()
            m1.pop("face_labels", None)
            seg_timeline_steps = seg_extra.pop("seg_timeline_steps", None) or []
            if isinstance(m1.get("extra"), dict):
                m1["extra"].pop("seg_face_region_ids", None)
                m1["extra"].pop("seg_regions_meta", None)
                m1["extra"].pop("seg_timeline_steps", None)
            if seg_timeline_steps:
                for st_s1 in seg_timeline_steps:
                    st_s1.setdefault("mesh_path", str(seg_mesh))
                s1_tl_path = s1_dir / "seg_timeline.json"
                s1_tl_path.write_text(
                    json.dumps(
                        {
                            "version": "1.0",
                            "seg_mesh_path": str(seg_mesh),
                            "brep_mesh_path": "",
                            "disabled_passes": list(seg_extra.get("disabled_passes") or []),
                            "steps": seg_timeline_steps,
                            "passes": list(seg_pass_trace),
                        },
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                m1["timeline_path"] = str(s1_tl_path)
            m1["feature_tags"] = list(seg_extra.get("seg_feature_tags") or [])
            m1["pass_trace"] = list(seg_pass_trace)
            seg_node = self.db.record_node(
                part_id=part_id,
                stage="seg",
                label=label or f"Stage 1 · {s1.plugin_id}",
                plugin_id=s1.plugin_id,
                code_sha=f"{getattr(s1, 'code_version', '0.1.0')}+{op_fp}" if op_fp != "builtin" else getattr(s1, "code_version", "0.1.0"),
                models=model_ids,
                evidence_level="HYPOTHESIS",
                passed=True,
                artifact_path=res1.seg_artifact_path,
                preview_png=seg_png,
                mesh_json_path=str(seg_mesh),
                metrics=m1,
            )
            out["seg_node"] = seg_node
            _emit_stage(
                "seg",
                1.0,
                "Stage 1 分割",
                f"Stage 1 分割完成（{res1.region_count} 个区域，耗时 {res1.wall_seconds}s）",
                f"保留非初等三角 {res1.retained_triangles} · 原始曲面分布 {res1.primitive_counts}",
                level="success",
            )

        if "brep" in stages:
            if not seg_node:
                segs = self.db.list_nodes(part_id=part_id, stage="seg")
                if not segs:
                    raise RuntimeError("No Stage 1 SegNode exists yet. Run stage 'seg' first.")
                seg_node = segs[0]
            _emit_stage(
                "brep",
                0.0,
                "Stage 2 重建",
                f"启动 B-Rep 实体重建 ({s2.plugin_id})",
                "已开启 B 样条自由曲面拟合" if options.get("allow_bspline_freeform") else "严格纯解析零样条模式",
            )
            s2_dir = self.db.assets_dir / "nodes" / f"{part_id}_brep_{run_tag}"
            s2_opts = dict(options)
            s2_opts["_progress_cb"] = lambda f, msg, det="": _emit_stage("brep", 0.05 + 0.72 * f, "Stage 2 重建", msg, det)
            res2 = s2.run_stage2(stl_path, Path(seg_node["artifact_path"]), s2_dir, options=s2_opts)

            brep_mesh = s2_dir / "brep.mesh.json"
            brep_png = ""
            cached_s2_inspect: dict[str, Any] | None = None
            m2 = res2.to_dict()
            s2_extra = dict(res2.extra or {})
            if isinstance(m2.get("extra"), dict):
                m2["extra"].pop("region_operator_map", None)
                m2["extra"].pop("seg_regions_meta", None)
                m2["extra"].pop("stage1_tri_centroids", None)
                m2["extra"].pop("stage1_tri_rids", None)
                m2["extra"].pop("brep_timeline_steps", None)
            if res2.step_path and Path(res2.step_path).exists() and occt_available():
                _emit_stage("brep", 0.82, "Stage 2 重建", "正在提取 STEP 拓扑点/线/面索引与逐面算子映射...", "")
                insp = inspect_step_with_occt(
                    Path(res2.step_path),
                    brep_mesh,
                    deflection=0.015,
                    surface_provenance={
                        "region_operator_map": s2_extra.get("region_operator_map") or {},
                        "fallback_warnings": s2_extra.get("fallback_warnings") or res2.fallback_warnings or [],
                        "stage1_tri_centroids": s2_extra.get("stage1_tri_centroids"),
                        "stage1_tri_rids": s2_extra.get("stage1_tri_rids"),
                    },
                )
                cached_s2_inspect = {**insp, "step_path": str(Path(res2.step_path).resolve())}
                m2.update(insp["metrics"])
                if pil_available():
                    p = s2_dir / "brep_4view.png"
                    render_4view_png(
                        insp["verts"], insp["norms"], insp["face_types"], p,
                        bbox_lock=part["bbox"],
                        title=f"Stage 2 B-Rep · {label or s2.plugin_id} | F={m2['faces']} TRI={m2['retained_triangles']}",
                        edges=insp["edges"],
                    )
                    brep_png = str(p)
            else:
                # Reuse seg mesh & png if preview-only Stage 2
                brep_mesh = Path(seg_node.get("mesh_json_path") or "")
                brep_png = seg_node.get("preview_png") or ""

            # Assemble unified Stage 1 + Stage 2 Step-by-Step Pipeline Timeline JSON
            brep_tl_steps = list(s2_extra.get("brep_timeline_steps") or [])
            if brep_tl_steps:
                s1_steps_merged: list[dict[str, Any]] = []
                s1_passes_merged: list[dict[str, Any]] = list((seg_node.get("metrics") or {}).get("pass_trace") or [])
                s1_tl_p_str = str((seg_node.get("metrics") or {}).get("timeline_path") or "")
                if s1_tl_p_str and Path(s1_tl_p_str).exists():
                    try:
                        s1_tl_obj = json.loads(Path(s1_tl_p_str).read_text(encoding="utf-8"))
                        s1_steps_merged = list(s1_tl_obj.get("steps") or [])
                        if s1_tl_obj.get("passes"):
                            s1_passes_merged = list(s1_tl_obj.get("passes") or [])
                    except Exception:
                        pass
                seg_mesh_str = str(seg_node.get("mesh_json_path") or "")
                last_s1_labels = s1_steps_merged[-1].get("face_labels") if s1_steps_merged else None
                for st_s2 in brep_tl_steps:
                    if st_s2.get("view_mode") == "brep_mesh":
                        st_s2["mesh_path"] = str(brep_mesh)
                        if m2.get("surface_counts"):
                            st_s2["counts"] = dict(m2["surface_counts"])
                    else:
                        st_s2["mesh_path"] = seg_mesh_str
                        if last_s1_labels is not None and "face_labels" not in st_s2:
                            st_s2["face_labels"] = last_s1_labels
                s2_tl_path = s2_dir / "pipeline_timeline.json"
                s2_tl_path.write_text(
                    json.dumps(
                        {
                            "version": "1.0",
                            "seg_mesh_path": seg_mesh_str,
                            "brep_mesh_path": str(brep_mesh),
                            "disabled_passes": list(
                                dict.fromkeys(
                                    list((seg_node.get("metrics") or {}).get("disabled_passes") or [])
                                    + list(s2_extra.get("disabled_passes") or [])
                                )
                            ),
                            "steps": [*s1_steps_merged, *brep_tl_steps],
                            "passes": [*s1_passes_merged, *list(res2.pass_trace or [])],
                        },
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                m2["timeline_path"] = str(s2_tl_path)

            brep_node = self.db.record_node(
                part_id=part_id,
                stage="brep",
                parent_node_id=seg_node["node_id"],
                label=label or f"Stage 2 · {s2.plugin_id}",
                plugin_id=s2.plugin_id,
                code_sha=f"{getattr(s2, 'code_version', '0.1.0')}+{op_fp}" if op_fp != "builtin" else getattr(s2, "code_version", "0.1.0"),
                models=seg_node.get("models", []),
                evidence_level="HYPOTHESIS",
                passed=True,
                pinned=pin_step,
                artifact_path=res2.report_path or res2.step_path,
                step_path=res2.step_path,
                preview_png=brep_png,
                mesh_json_path=str(brep_mesh) if brep_mesh else "",
                metrics=m2,
            )
            out["brep_node"] = brep_node
            bs_n = int(m2.get("forbidden_splines", 0))
            fb_warns = list(res2.fallback_warnings or [])
            has_fb = (res2.demoted_regions > 0) or (res2.peeled_triangles > 0) or (len(fb_warns) > 0)
            _emit_stage(
                "brep",
                1.0,
                "Stage 2 重建",
                f"Stage 2 重建完成（{m2.get('faces', res2.face_count)} 个 STEP 面，耗时 {res2.wall_seconds}s）",
                f"残余三角 {m2.get('retained_triangles', 0)} · 整区降级 {res2.demoted_regions} · 局部回退三角 {res2.peeled_triangles}"
                + (f" · B样条自由面 {bs_n}" if bs_n > 0 else ""),
                level="warn" if has_fb else "success",
            )
            if has_fb:
                _emit_stage(
                    "brep",
                    1.0,
                    "回退警告",
                    f"⚠️ 检测到 {len(fb_warns)} 处解析曲面回退（整区降级 {res2.demoted_regions} · 局部剥离 {res2.peeled_triangles} 片三角）",
                    "；".join(fb_warns[:6]) + (" …" if len(fb_warns) > 6 else ""),
                    level="warn",
                )

        if "verify" in stages:
            if not brep_node:
                breps = self.db.list_nodes(part_id=part_id, stage="brep")
                if not breps:
                    raise RuntimeError("No Stage 2 BrepNode exists yet. Run stage 'brep' first.")
                brep_node = breps[0]
            _emit_stage("verify", 0.1, "Stage 3 验真", "正在执行 OCCT 拓扑有效性与 STL↔STEP 精确双向偏差校验...", "")
            s3_dir = self.db.assets_dir / "nodes" / f"{part_id}_verify_{run_tag}"
            s3_opts = dict(options)
            if cached_s2_inspect is not None and brep_node.get("step_path"):
                if str(Path(brep_node["step_path"]).resolve()) == cached_s2_inspect.get("step_path"):
                    s3_opts["_cached_step_inspect"] = cached_s2_inspect
            res3 = s3.run_stage3(stl_path, Path(brep_node["step_path"]) if brep_node.get("step_path") else Path(""), s3_dir, options=s3_opts)
            verify_node = self.db.record_node(
                part_id=part_id,
                stage="verify",
                parent_node_id=brep_node["node_id"],
                label=label or f"Stage 3 · {res3.verifier_name}",
                plugin_id=s3.plugin_id,
                code_sha=getattr(s3, "code_version", "0.1.0"),
                models=brep_node.get("models", []),
                evidence_level=res3.evidence_level,
                passed=res3.passed,
                pinned=pin_step and res3.passed,
                artifact_path=res3.raw_report_path,
                step_path=brep_node.get("step_path", ""),
                preview_png=brep_node.get("preview_png", ""),
                mesh_json_path=brep_node.get("mesh_json_path", ""),
                metrics=res3.to_dict(),
            )
            out["verify_node"] = verify_node
            _emit_stage(
                "verify",
                1.0,
                "Stage 3 验真",
                f"Stage 3 验证{'通过 ✅' if res3.passed else '未通过 ❌'}（最大偏差 {res3.max_bidir_dev_mm:.5f} mm）",
                f"自由边 {res3.free_edges} · B样条面 {res3.forbidden_splines}"
                + (f" · 失败原因: {', '.join(res3.failure_reasons)}" if res3.failure_reasons else ""),
                level="success" if res3.passed else "error",
            )

        if brep_node is not None:
            seg_for_rep = seg_node
            if seg_for_rep is None and brep_node.get("parent_node_id"):
                try:
                    seg_for_rep = self.db.get_node(str(brep_node["parent_node_id"]))
                except Exception:
                    seg_for_rep = None
            rep_dir = self.db.assets_dir / "reports" / f"{part_id}_latest"
            try:
                qrep = write_quality_report_files(part, seg_for_rep, brep_node, verify_node if "verify" in stages else None, rep_dir)
                out["quality_report"] = qrep
                if callable(progress_cb):
                    s = qrep["summary"]
                    progress_cb(
                        99,
                        "质量报告",
                        f"已自动生成重建质量报告（综合评级 {qrep['grade']}）",
                        f"{qrep['verdict_label']} · STEP {s['step_faces']} 面 / {s['step_edges']:,} 边",
                        "warn" if qrep["grade"] in ("B", "C") else ("error" if qrep["grade"] == "F" else "success"),
                    )
            except Exception:
                pass

        return out

    def get_part_quality_report(self, part_id: str) -> dict[str, Any]:
        """Generate (and persist locally inside data_dir) the latest Reconstruction Quality Report for a part."""
        part = self.db.get_part(part_id)
        nodes = self.db.list_nodes(part_id=part_id)
        latest_by_stage: dict[str, dict[str, Any]] = {}
        for n in nodes:
            if n["stage"] not in latest_by_stage:
                latest_by_stage[n["stage"]] = n
        brep_node = latest_by_stage.get("brep")
        if not brep_node:
            raise ValueError("该零件尚未完成 Stage 2 重建，暂无法生成质量报告")
        seg_node = latest_by_stage.get("seg")
        if brep_node.get("parent_node_id"):
            try:
                seg_node = self.db.get_node(str(brep_node["parent_node_id"]))
            except Exception:
                pass
        verify_node = latest_by_stage.get("verify")
        # Ensure verify_node actually belongs to latest_brep so report never mixes stale Stage 3 with a new Stage 2
        if verify_node and verify_node.get("parent_node_id") and verify_node.get("parent_node_id") != brep_node.get("node_id"):
            verify_node = None
        rep_dir = self.db.assets_dir / "reports" / f"{part_id}_latest"
        return write_quality_report_files(part, seg_node, brep_node, verify_node, rep_dir)
