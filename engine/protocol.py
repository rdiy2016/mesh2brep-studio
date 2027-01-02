# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Algorithm-Agnostic 3-Stage Reconstruction Plugin Protocol
=========================================================
Decouples the Desktop App & Fact-Graph Cockpit completely from any specific
segmentation, B-Rep builder, neural network, or commercial CAD kernel.

Any external research repo (or community PR) can plug into Mesh2BRep Studio by
implementing one or more of the 3 clean stage interfaces below.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass
class Stage1Output:
    """Output of Stage 1: Primitive Segmentation & Optional Neural Priors."""

    seg_artifact_path: str
    total_triangles: int
    retained_triangles: int
    region_count: int
    primitive_counts: dict[str, int] = field(default_factory=dict)
    face_labels: list[int] = field(default_factory=list)  # per-triangle surface type id (0=plane,1=cyl,2=cone,3=sphere,4=torus,5=retained)
    wall_seconds: float = 0.0
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Keep large per-face arrays out of lightweight JSON summaries when desired
        return d


@dataclass
class PassExecutionRecord:
    """Per-pass telemetry recorded into the 知识谱系 (Fact-Graph) for L2 impact routing."""

    pass_name: str
    category: str
    version: str
    target_features: list[str] = field(default_factory=list)
    guard_matched: bool = False
    applied: int = 0
    rolled_back: int = 0
    wall_ms: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PassContext:
    """Shared transactional reconstruction state flowing through an AtomicPass pipeline."""

    mesh: dict[str, Any]
    regions: list[dict[str, Any]]
    region_ids: Any  # np.ndarray (T,)
    diag: float
    tol: float
    region_loops: dict[int, list[list[int]]] = field(default_factory=dict)
    region_faces: dict[int, Any] = field(default_factory=dict)  # region_id -> TopoDS_Face (or list of faces)
    region_status: dict[int, str] = field(default_factory=dict)  # region_id -> 'pending' | 'analytic' | 'simplified' | 'fallback'
    feature_tags: list[str] = field(default_factory=list)
    pass_trace: list[PassExecutionRecord] = field(default_factory=list)
    final_shape: Any = None
    mode_used: str = "analytic_exact"
    free_edges: int = -1
    occt_valid: bool = False
    options: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AtomicPass(Protocol):
    """
    Atomic, composable CAD reconstruction operator (LLVM-Pass style).
    Each contributor or AI agent can add ONE self-contained pass (e.g. a new
    cylinder-plane boundary solver or planar decimation rule) with a strict
    `guard(ctx)` precondition and transactional `apply(ctx)` without touching
    the monolithic pipeline!
    """

    name: str
    category: str  # 'plane_simplify' | 'surface_fit' | 'boundary_join' | 'sew_finalize' | 'custom'
    version: str
    priority: int  # Lower runs earlier: 10=planes, 20=cyls, 30=tori, 40=spheres, 50-89=custom/joins, 100=sew
    target_features: tuple[str, ...]

    def guard(self, ctx: PassContext) -> bool: ...

    def apply(self, ctx: PassContext) -> dict[str, Any]: ...


@dataclass
class Stage2Output:
    """Output of Stage 2: Analytic Regularization & B-Rep Sewing/Simplification."""

    step_path: str
    report_path: str = ""
    face_count: int = 0
    retained_triangles: int = 0
    retained_quads: int = 0
    torus_count: int = 0
    curved_faces: int = 0
    demoted_regions: int = 0
    demotion_reasons: dict[str, int] = field(default_factory=dict)
    peeled_triangles: int = 0
    fallback_warnings: list[str] = field(default_factory=list)
    feature_tags: list[str] = field(default_factory=list)
    pass_trace: list[dict[str, Any]] = field(default_factory=list)
    wall_seconds: float = 0.0
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Stage3Output:
    """Output of Stage 3: Deterministic Read-Only Verification."""

    passed: bool
    evidence_level: str = "VERIFIED_FACT"  # "HYPOTHESIS" (fast screen) | "VERIFIED_FACT" (full deterministic check)
    verifier_name: str = "occt_open"
    watertight_valid: bool = False
    free_edges: int = -1
    forbidden_splines: int = 0
    faces: int = 0
    retained_triangles: int = 0
    torus_count: int = 0
    curved_faces: int = 0
    max_bidir_dev_mm: float = -1.0
    boolean_cuts: str = "N/A"
    failure_reasons: list[str] = field(default_factory=list)
    wall_seconds: float = 0.0
    raw_report_path: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class Stage1Segmenter(Protocol):
    plugin_id: str
    code_version: str

    def run_stage1(
        self,
        stl_path: Path,
        out_dir: Path,
        *,
        options: dict[str, Any],
        neural_models: list[dict[str, Any]],
    ) -> Stage1Output: ...


@runtime_checkable
class Stage2Builder(Protocol):
    plugin_id: str
    code_version: str

    def run_stage2(
        self,
        stl_path: Path,
        seg_artifact_path: Path,
        out_dir: Path,
        *,
        options: dict[str, Any],
    ) -> Stage2Output: ...


@runtime_checkable
class Stage3Verifier(Protocol):
    plugin_id: str
    code_version: str

    def run_stage3(
        self,
        stl_path: Path,
        step_path: Path,
        out_dir: Path,
        *,
        options: dict[str, Any],
    ) -> Stage3Output: ...


# Surface type integer codes shared between Engine, 4-View Renderer & Three.js Viewer
SURFACE_TYPES = {
    0: {"key": "plane", "label": "Plane / 平面", "rgb": (160, 174, 192), "hex": "#94a3b8"},
    1: {"key": "cylinder", "label": "Cylinder / 圆柱", "rgb": (56, 189, 248), "hex": "#38bdf8"},
    2: {"key": "cone", "label": "Cone / 圆锥", "rgb": (34, 211, 238), "hex": "#22d3ee"},
    3: {"key": "sphere", "label": "Sphere / 球面", "rgb": (52, 211, 153), "hex": "#34d399"},
    4: {"key": "torus", "label": "Torus / 环面", "rgb": (167, 139, 250), "hex": "#a78bfa"},
    5: {"key": "retained", "label": "Retained Tri / 残余三角", "rgb": (244, 63, 94), "hex": "#f43f5e"},
    6: {"key": "bspline", "label": "Spline (Forbidden) / 样条", "rgb": (251, 191, 36), "hex": "#fbbf24"},
    7: {"key": "other", "label": "Other / 其他", "rgb": (148, 163, 184), "hex": "#cbd5e1"},
    8: {"key": "non_elementary", "label": "Non-Elementary Mesh / 非初等原网格（未重建）", "rgb": (249, 115, 22), "hex": "#f97316"},
}
