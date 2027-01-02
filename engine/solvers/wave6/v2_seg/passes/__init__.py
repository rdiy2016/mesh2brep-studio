# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Registry of modular Stage 1 SegAtomicPass operators for `v2_seg`."""
from __future__ import annotations

import os
from typing import Any

from .anti_strip_shredding_pass import AntiStripShreddingPass
from .base import (
    SegAtomicPass,
    SegPassContext,
    SegPassExecutionRecord,
    SegPassRegistry,
    extract_seg_feature_tags,
)
from .coaxial_meridian_split_pass import CoaxialMeridianSplitPass
from .coaxial_narrow_arc_cone_pass import CoaxialNarrowArcConePass
from .core_pipeline_passes import (
    CompositeVsaDecomposePass,
    HierarchicalMergePass,
    StrictFinalizeAndGuardPass,
)
from .coplanar_recovery_passes import (
    AnchoredPlanarFacetPass,
    CoplanarSubfacetPass,
    CreaseSplitAnalyticPass,
)
from .fast_single_primitive_pass import FastSinglePrimitivePass
from .helical_thread_bypass_pass import HelicalThreadBypassPass
from .residual_strip_pass import ResidualStripPass
from .smooth_cc_completeness_pass import SmoothCCCompletenessPass
from .anchored_quad_pass import AnchoredQuadPass
from .soft_crease_recovery_passes import (
    AnchoredSliverPlanePass,
    SoftCreaseAnalyticPass,
)


def create_default_seg_registry(extra_passes: list[Any] | None = None) -> SegPassRegistry:
    """Create the default Stage 1 SegAtomicPass registry.

    Toggle individual passes via `WAVE6_SEG_DISABLED_PASSES` (comma-separated pass names)
    for instant A/B ablation without editing core segmentation code.
    """
    reg = SegPassRegistry()
    disabled = {
        s.strip()
        for s in os.environ.get("WAVE6_SEG_DISABLED_PASSES", "").split(",")
        if s.strip()
    }
    builtin = (
        FastSinglePrimitivePass(),
        HelicalThreadBypassPass(),
        CoaxialMeridianSplitPass(),
        CoaxialNarrowArcConePass(),
        CompositeVsaDecomposePass(),
        AntiStripShreddingPass(),
        HierarchicalMergePass(),
        StrictFinalizeAndGuardPass(),
        AnchoredQuadPass(),
        ResidualStripPass(),
        CreaseSplitAnalyticPass(),
        AnchoredPlanarFacetPass(),
        CoplanarSubfacetPass(),
        SoftCreaseAnalyticPass(),
        AnchoredSliverPlanePass(),
        SmoothCCCompletenessPass(),
    )
    for ep in (*builtin, *(extra_passes or [])):
        if str(getattr(ep, "name", "")) not in disabled:
            reg.register(ep)
    return reg


__all__ = [
    "AnchoredPlanarFacetPass",
    "AnchoredQuadPass",
    "AnchoredSliverPlanePass",
    "AntiStripShreddingPass",
    "CoaxialMeridianSplitPass",
    "CoaxialNarrowArcConePass",
    "CompositeVsaDecomposePass",
    "CoplanarSubfacetPass",
    "CreaseSplitAnalyticPass",
    "FastSinglePrimitivePass",
    "HelicalThreadBypassPass",
    "HierarchicalMergePass",
    "ResidualStripPass",
    "SegAtomicPass",
    "SegPassContext",
    "SegPassExecutionRecord",
    "SegPassRegistry",
    "SmoothCCCompletenessPass",
    "SoftCreaseAnalyticPass",
    "StrictFinalizeAndGuardPass",
    "create_default_seg_registry",
    "extract_seg_feature_tags",
]
