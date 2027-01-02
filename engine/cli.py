# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Unified CLI for Mesh2BRep Studio Offline Engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .builtin_pipeline import StudioEngine
from .mcp_bridge import run_mcp
from .operator_report import default_operator_report_template, validate_operator_report_file
from .server import run_server
from .synthetic_bench import generate_public_benchmark_suite


def main() -> int:
    ap = argparse.ArgumentParser(prog="mesh2brep", description="Mesh2BRep Studio Offline Engine (Apache-2.0)")
    ap.add_argument("--data-dir", type=Path, default=Path.cwd() / "studio_data")
    ap.add_argument("--plugin", type=Path, default=None, help="Optional external Stage 1/2/3 Python plugin")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Run strict 127.0.0.1 HTTP API + static UI server")
    p_srv.add_argument("--port", type=int, default=18765)
    p_srv.add_argument("--static-dir", type=Path, default=None)

    sub.add_parser("mcp", help="Run offline stdio MCP server for AI debugging agents")

    p_gen = sub.add_parser("generate-bench", help="Generate zero-copyright synthetic CAD test STLs")
    p_gen.add_argument("--out-dir", type=Path, default=None)

    p_run = sub.add_parser("run", help="Ingest an STL and run 3 stages offline")
    p_run.add_argument("stl", type=Path)
    p_run.add_argument("--label", type=str, default="")

    p_imp = sub.add_parser("import-step", help="Import an existing STEP (+ optional eval.json) for visual certification")
    p_imp.add_argument("--part-id", required=True)
    p_imp.add_argument("--step", type=Path, required=True)
    p_imp.add_argument("--eval-json", type=Path, default=None)
    p_imp.add_argument("--label", type=str, default="Imported STEP")

    p_val = sub.add_parser("validate-report", help="Validate an OPERATOR_REPORT.md against docs/OPERATOR_REPORT_SPEC.md")
    p_val.add_argument("report", type=Path)

    p_init = sub.add_parser("init-operator-report", help="Generate a standard OPERATOR_REPORT.md template")
    p_init.add_argument("--out", type=Path, default=Path("OPERATOR_REPORT.md"))
    p_init.add_argument("--name", type=str, default="pass_custom_operator")
    p_init.add_argument("--stage", type=str, default="stage2_brep", choices=["stage1_seg", "stage2_brep", "both"])
    p_init.add_argument(
        "--visual-mode",
        type=str,
        default="public_images",
        choices=["public_images", "redacted_private_with_synthetic_proof"],
    )

    p_op = sub.add_parser("install-operator", help="Install a .py or .oppack.zip operator pack into local data_dir")
    p_op.add_argument("pack", type=Path)

    args = ap.parse_args()

    if args.cmd == "serve":
        run_server(data_dir=args.data_dir, port=args.port, static_dir=args.static_dir, external_plugin=args.plugin)
        return 0
    if args.cmd == "mcp":
        run_mcp(args.data_dir, args.plugin)
        return 0
    if args.cmd == "generate-bench":
        eng = StudioEngine(args.data_dir, args.plugin)
        out = args.out_dir or (args.data_dir / "synthetic_bench")
        stls = generate_public_benchmark_suite(out)
        parts = [eng.ingest_stl(p) for p in stls]
        print(json.dumps({"generated": [p["part_id"] for p in parts]}, indent=2))
        return 0
    if args.cmd == "run":
        eng = StudioEngine(args.data_dir, args.plugin)
        part = eng.ingest_stl(args.stl)
        res = eng.run_pipeline(part["part_id"], label=args.label)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "import-step":
        eng = StudioEngine(args.data_dir, args.plugin)
        res = eng.import_existing_step(
            part_id=args.part_id,
            step_path=args.step,
            label=args.label,
            eval_json_path=args.eval_json,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "validate-report":
        res = validate_operator_report_file(args.report)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["valid"] else 1
    if args.cmd == "init-operator-report":
        md = default_operator_report_template(
            operator_name=args.name,
            stage=args.stage,
            visual_mode=args.visual_mode,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(json.dumps({"ok": True, "path": str(args.out.resolve())}, ensure_ascii=False))
        return 0
    if args.cmd == "install-operator":
        eng = StudioEngine(args.data_dir, args.plugin)
        entry = eng.operators.install_from_path(args.pack)
        print(json.dumps(entry, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
