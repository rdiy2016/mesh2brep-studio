"""V2 Global Constrained Primitive Regularizer (GlobFit) & Exact-Intersection B-Rep Builder."""
from __future__ import annotations

from engine.solvers.wave6.v2_seg.schema import (
    ANALYTIC_KINDS,
    SCHEMA_VERSION,
    VALID_KINDS,
    AdjacencySpec,
    RegionSpec,
    SegmentationResult,
    compute_adjacencies,
    load_prepared_mesh,
    load_segmentation,
    save_segmentation,
)

from .builder import BuildReport, BuilderConfig, build_brep
from .geometry import (
    OCCTSurfaceBundle,
    build_occt_surface,
    evaluate_region_errors,
    intersect_analytic_surfaces,
    normalize_params,
    outward_normals,
    project_points,
    signed_distance,
    solve_junction_point,
    surface_uv,
)
from .pipeline_v2 import run_v2_from_segmentation, run_v2_from_stl
from .regularizer import (
    GeometricRelation,
    RegularizationAudit,
    RegularizerConfig,
    measure_seam_gaps,
    regularize,
)

__all__ = [
    "ANALYTIC_KINDS",
    "SCHEMA_VERSION",
    "VALID_KINDS",
    "AdjacencySpec",
    "BuildReport",
    "BuilderConfig",
    "GeometricRelation",
    "OCCTSurfaceBundle",
    "RegionSpec",
    "RegularizationAudit",
    "RegularizerConfig",
    "SegmentationResult",
    "build_brep",
    "build_occt_surface",
    "compute_adjacencies",
    "evaluate_region_errors",
    "intersect_analytic_surfaces",
    "load_prepared_mesh",
    "load_segmentation",
    "measure_seam_gaps",
    "normalize_params",
    "outward_normals",
    "project_points",
    "regularize",
    "run_v2_from_segmentation",
    "run_v2_from_stl",
    "save_segmentation",
    "signed_distance",
    "solve_junction_point",
    "surface_uv",
]
