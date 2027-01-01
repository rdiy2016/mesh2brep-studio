"""End-to-end V2 STL-to-STEP pipeline: v2_seg -> GlobFit regularizer -> exact B-Rep builder -> STEP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from engine.solvers.wave6.v2_seg.schema import (
    SegmentationResult,
    load_segmentation,
    save_segmentation,
)

from .builder import BuildReport, BuilderConfig, build_brep
from .regularizer import RegularizationAudit, RegularizerConfig, regularize


def run_v2_from_segmentation(
    seg: SegmentationResult,
    step_out: str | Path,
    *,
    reg_config: RegularizerConfig | None = None,
    build_config: BuilderConfig | None = None,
    skip_regularize: bool = False,
    save_reg_seg_prefix: str | Path | None = None,
    report_json_out: str | Path | None = None,
) -> dict[str, Any]:
    """Run GlobFit regularization + exact/hybrid B-Rep construction from a SegmentationResult."""
    t0 = perf_counter()
    if skip_regularize:
        reg_seg = seg
        audit: RegularizationAudit | None = None
    else:
        reg_seg, audit = regularize(seg, config=reg_config)

    if save_reg_seg_prefix is not None:
        save_segmentation(reg_seg, save_reg_seg_prefix)

    bcfg = build_config or BuilderConfig(tolerance_mm=float(reg_seg.tolerance_mm))
    _, breport = build_brep(reg_seg, step_out=step_out, config=bcfg)

    payload: dict[str, Any] = {
        "source_path": str(reg_seg.source_path),
        "source_sha256": str(reg_seg.source_sha256),
        "step_out": str(Path(step_out).resolve()),
        "segmentation_summary": reg_seg.summary(),
        "regularization": None if audit is None else audit.to_dict(),
        "brep_build": breport.to_dict(),
        "total_wall_seconds": round(perf_counter() - t0, 4),
    }

    if report_json_out is not None:
        rpath = Path(report_json_out)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def run_v2_from_stl(
    stl_path: str | Path,
    step_out: str | Path,
    *,
    tolerance_mm: float = 0.02,
    fit_budget_mm: float = 0.010,
    neural_priors_path: str | Path | None = None,
    reg_config: RegularizerConfig | None = None,
    build_config: BuilderConfig | None = None,
    skip_regularize: bool = False,
    save_seg_prefix: str | Path | None = None,
    report_json_out: str | Path | None = None,
) -> dict[str, Any]:
    """Run full V2 pipeline directly from an STL file (uses bundled ``v2_seg`` engine)."""
    from engine.solvers.wave6 import v2_seg

    t0 = perf_counter()
    seg_fn = getattr(v2_seg, "segment_stl", None)
    if seg_fn is None:
        raise RuntimeError("v2_seg.segment_stl is not available yet")

    seg_cfg_cls = getattr(v2_seg, "SegConfig", None)
    kwargs: dict[str, Any] = {}
    if seg_cfg_cls is not None:
        kwargs["config"] = seg_cfg_cls(tolerance_mm=tolerance_mm, fit_budget_mm=fit_budget_mm)
    else:
        kwargs["tolerance_mm"] = tolerance_mm
        kwargs["fit_budget_mm"] = fit_budget_mm
    if neural_priors_path is not None:
        from engine.solvers.wave6.v2_seg.schema import load_neural_priors

        kwargs["neural_priors"] = load_neural_priors(neural_priors_path)
    seg = seg_fn(stl_path, **kwargs)

    if save_seg_prefix is not None:
        save_segmentation(seg, save_seg_prefix)

    bcfg = build_config or BuilderConfig(tolerance_mm=tolerance_mm)
    res = run_v2_from_segmentation(
        seg,
        step_out=step_out,
        reg_config=reg_config,
        build_config=bcfg,
        skip_regularize=skip_regularize,
        report_json_out=report_json_out,
    )
    res["total_wall_seconds"] = round(perf_counter() - t0, 4)
    if report_json_out is not None:
        Path(report_json_out).write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--seg", type=Path, help="Input .seg.json / prefix from v2_seg")
    src.add_argument("--stl", type=Path, help="Input .stl file (runs v2_seg + regularizer + builder)")
    parser.add_argument("--out", type=Path, required=True, help="Output .step file path")
    parser.add_argument("--report", type=Path, default=None, help="Output JSON audit report")
    parser.add_argument("--tolerance", type=float, default=0.02, help="Bidirectional tolerance (mm)")
    parser.add_argument("--no-regularize", action="store_true", help="Skip GlobFit regularization")
    parser.add_argument("--no-cell-partition", action="store_true", help="Force hybrid exact builder")
    parser.add_argument("--priors", type=Path, default=None, help="Optional neural_priors.npz path")
    args = parser.parse_args(argv)

    bcfg = BuilderConfig(
        tolerance_mm=args.tolerance,
        use_cell_partition=not args.no_cell_partition,
    )
    if args.seg is not None:
        seg = load_segmentation(args.seg)
        res = run_v2_from_segmentation(
            seg,
            args.out,
            build_config=bcfg,
            skip_regularize=args.no_regularize,
            report_json_out=args.report,
        )
    else:
        res = run_v2_from_stl(
            args.stl,
            args.out,
            tolerance_mm=args.tolerance,
            neural_priors_path=args.priors,
            build_config=bcfg,
            skip_regularize=args.no_regularize,
            report_json_out=args.report,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
