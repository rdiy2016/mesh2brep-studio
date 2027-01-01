"""Registry of Wave 6+ AtomicPass operators for v2_brep."""
from __future__ import annotations

import os
from typing import Any

from .base import V2AtomicPass, V2PassContext, V2PassExecutionRecord, V2PassRegistry, extract_v2_feature_tags


class _DefaultRegistry(V2PassRegistry):
    def run_phase(self, phase: str, ctx: V2PassContext) -> list[dict[str, Any]]:
        """Keep the legacy finalizer result first in the post-sew summary.

        The builder consumes ctx.pass_trace, which remains in execution order.
        Callers using the returned summary historically read periodic closure
        and rollback counts from its first entry.
        """
        records = super().run_phase(phase, ctx)
        if phase == "post_sew":
            records.sort(key=lambda r: r["pass_name"] != "pass_periodic_surface_unify")
        return records


def create_default_v2_registry(extra_passes: list[Any] | None = None) -> V2PassRegistry:
    """Create the active v2_brep AtomicPass registry.

    Individual Wave 6+ pass modules can register here or be toggled via
    `WAVE6_DISABLED_PASSES` (comma-separated pass names) for instant A/B ablation.
    """
    reg = _DefaultRegistry()
    disabled = {
        s.strip()
        for s in os.environ.get("WAVE6_DISABLED_PASSES", "").split(",")
        if s.strip()
    }
    from .circle_plane_join_pass import CirclePlaneJoinPass
    from .corner_prevert_pass import CornerPrevertPass
    from .corner_prevert_v2_pass import CornerPrevertV2Pass
    from .exact_curve_compact_pass import ExactCurveCompactPass
    from .freeform_bspline_pass import FreeformBSplinePass
    from .periodic_surface_unify_pass import PeriodicSurfaceUnifyPass
    from .planar_compaction_pass import PlanarCompactionPass
    from .planar_compaction_v2_pass import PlanarCompactionV2Pass
    from .retained_island_cleanup_pass import RetainedIslandCleanupPass
    from .rim_join_v2_pass import RimJoinV2Pass
    from .torus_fillet_rescue_pass import TorusFilletRescuePass

    # The original post-sew opt-out disables the complete finalization
    # stage. Compaction also has its own independent ablation switch.
    if PeriodicSurfaceUnifyPass.name in disabled:
        disabled.add(ExactCurveCompactPass.name)

    builtin = (
        CornerPrevertPass(),
        CornerPrevertV2Pass(),
        TorusFilletRescuePass(),
        FreeformBSplinePass(),
        CirclePlaneJoinPass(),
        RimJoinV2Pass(),
        PlanarCompactionPass(),
        RetainedIslandCleanupPass(),
        PlanarCompactionV2Pass(),
        ExactCurveCompactPass(),
        PeriodicSurfaceUnifyPass(),
    )
    for ep in (*builtin, *(extra_passes or [])):
        if str(getattr(ep, "name", "")) not in disabled:
            reg.register(ep)
    return reg


__all__ = [
    "V2AtomicPass",
    "V2PassContext",
    "V2PassExecutionRecord",
    "V2PassRegistry",
    "create_default_v2_registry",
    "extract_v2_feature_tags",
]
