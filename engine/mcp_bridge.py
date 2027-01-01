# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Offline Stdio MCP Bridge for External AI Agents (Codex / Claude Code / AGY)
===========================================================================
Exposes 8 clean debugging & orchestration tools backed directly by the same
SQLite Fact-Graph used by the Mesh2BRep Studio Desktop App:
  1. `cad_get_status`         — Check engine health, OCCT availability, counts & storage
  2. `cad_list_assets`        — List parts, latest 3-stage nodes & bottleneck attribution
  3. `cad_get_fact_graph`     — Inspect full DAG lineage, STALE flags & SHA-256 pointers
  4. `cad_run_stage`          — Run Stage 1 / 2 / 3 (reusing SegNode cache!)
  5. `cad_get_human_feedback` — Fetch open human visual rejection tickets & screenshots
  6. `cad_resolve_ticket`     — Mark a visual rejection ticket resolved / wontfix
  7. `cad_list_models`        — List user-installed optional offline neural model packs
  8. `cad_import_step`        — Register an externally built .step + .eval.json for human visual certification

Protocol Hardening:
  `run_mcp()` duplicates OS FD 1 for exclusive JSON-RPC output and redirects FD 1
  to FD 2 (`stderr`), so native C/C++ libraries (such as OCCT `STEPControl_Writer`)
  can NEVER pollute or corrupt the stdio JSON-RPC stream!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

from . import __version__
from .builtin_pipeline import StudioEngine
from .geometry_io import occt_available, pil_available


TOOLS = [
    {
        "name": "cad_get_status",
        "description": "Return offline Mesh2BRep Studio status: version, OCCT/PIL readiness, part/node/open-ticket counts, active external plugin, and storage stats.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cad_list_assets",
        "description": "List all STL parts in Mesh2BRep Studio with their latest Stage 1/2/3 metrics, visual certification state, and automatic bottleneck stage attribution.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cad_get_fact_graph",
        "description": "Return the Danus-style 3-stage Fact-Graph (nodes, parent depends_on edges, STALE cascade flags, screenshot paths) for a part or whole workspace.",
        "inputSchema": {"type": "object", "properties": {"part_id": {"type": "string"}}},
    },
    {
        "name": "cad_run_stage",
        "description": "Run selected stages ('seg', 'brep', 'verify') for a part. Omit 'seg' and pass parent_seg_id to reuse cached Stage 1 segmentation!",
        "inputSchema": {
            "type": "object",
            "required": ["part_id"],
            "properties": {
                "part_id": {"type": "string"},
                "stages": {"type": "array", "items": {"type": "string"}},
                "parent_seg_id": {"type": "string"},
                "parent_brep_id": {"type": "string"},
                "label": {"type": "string"},
                "options": {"type": "object"},
            },
        },
    },
    {
        "name": "cad_get_human_feedback",
        "description": "Fetch open human visual certification rejection tickets (with blame_stage: stage1_seg | stage2_brep, human notes, and 4-view PNG screenshot paths).",
        "inputSchema": {"type": "object", "properties": {"status": {"type": "string", "enum": ["open", "resolved", "all"]}}},
    },
    {
        "name": "cad_resolve_ticket",
        "description": "Resolve (or mark wontfix) a human visual rejection ticket after fixing and re-verifying the offending stage.",
        "inputSchema": {
            "type": "object",
            "required": ["ticket_id"],
            "properties": {
                "ticket_id": {"type": "integer"},
                "status": {"type": "string", "enum": ["resolved", "wontfix"]},
            },
        },
    },
    {
        "name": "cad_list_models",
        "description": "List optional user-installed offline neural model packs (.onnx / .cadmodel.zip) and their enabled status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cad_import_step",
        "description": "Import an externally generated .step (and optional eval.json receipt) into the Cockpit to auto-render locked-camera 4-view PNGs for human visual certification.",
        "inputSchema": {
            "type": "object",
            "required": ["part_id", "step_path"],
            "properties": {
                "part_id": {"type": "string"},
                "step_path": {"type": "string"},
                "label": {"type": "string"},
                "eval_json_path": {"type": "string"},
                "code_sha": {"type": "string"},
            },
        },
    },
    {
        "name": "cad_list_passes",
        "description": "List all registered AtomicPass operators (built-in + external plugin register_passes) with their priority, target geometric feature tags, and matched part counts in the 知识谱系.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "cad_impact_rerun",
        "description": "L2 Feature-Routed Impact Regression: re-run Stage 2+3 (reusing cached Stage 1 SegNodes) ONLY on parts whose 知识谱系 hit the specified `pass_name` or `feature_tag`, skipping unaffected parts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pass_name": {"type": "string", "description": "AtomicPass name (e.g. 'pass_torus_faces', 'pass_plane_faces')"},
                "feature_tag": {"type": "string", "description": "Geometric fingerprint tag (e.g. 'has_torus', 'has_cyl_plane_edge', 'has_through_hole')"},
                "dry_run": {"type": "boolean", "description": "If true, only list matched vs skipped parts without executing"},
                "label": {"type": "string"},
            },
        },
    },
]


def _ok(text: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "structuredContent": data, "isError": False}


def _err(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": True}


def handle_tool(eng: StudioEngine, name: str, args: dict[str, Any]) -> dict[str, Any]:
    args = args or {}
    if name == "cad_get_status":
        parts = eng.db.list_parts()
        open_t = eng.db.list_tickets(status="open")
        st = eng.db.storage_stats()
        payload = {
            "ok": True,
            "version": __version__,
            "offline_only": True,
            "occt_available": occt_available(),
            "pil_available": pil_available(),
            "data_dir": str(eng.data_dir),
            "external_plugin": str(eng.external_plugin or ""),
            "parts_count": len(parts),
            "open_tickets_count": len(open_t),
            "storage": st,
        }
        return _ok(
            f"Mesh2BRep Studio v{__version__} | OCCT={payload['occt_available']} | "
            f"parts={len(parts)} | open_tickets={len(open_t)} | nodes={st['node_count']} ({st['asset_mb']} MB)",
            payload,
        )

    if name == "cad_list_assets":
        parts = eng.db.list_parts()
        lines = [f"Mesh2BRep Studio: {len(parts)} parts indexed."]
        for p in parts[:30]:
            bn = p["bottleneck"]
            lines.append(f"- `{p['part_id']}` ({p['display_name']}, {p['triangle_count']} tris) -> [{bn['stage']}] {bn['label']}")
        return _ok("\n".join(lines), {"parts": parts})

    if name == "cad_get_fact_graph":
        pid = str(args.get("part_id") or "").strip() or None
        fg = eng.db.get_fact_graph(part_id=pid)
        stale_cnt = sum(1 for n in fg["nodes"] if n["stale"])
        return _ok(
            f"Fact-Graph ({pid or 'all'}): {len(fg['nodes'])} nodes ({stale_cnt} STALE), {len(fg['edges'])} edges, {len(fg['tickets'])} open visual tickets.",
            fg,
        )

    if name == "cad_run_stage":
        res = eng.run_pipeline(
            part_id=str(args["part_id"]),
            stages=args.get("stages") or ["seg", "brep", "verify"],
            parent_seg_id=str(args.get("parent_seg_id") or ""),
            parent_brep_id=str(args.get("parent_brep_id") or ""),
            label=str(args.get("label") or ""),
            options=args.get("options") or {},
        )
        return _ok(f"Executed stages for `{args['part_id']}`: {list(res.keys())}", res)

    if name == "cad_get_human_feedback":
        st = str(args.get("status") or "open")
        tickets = eng.db.list_tickets(status=None if st == "all" else st)
        lines = [f"Human visual tickets (status={st}): {len(tickets)}"]
        for t in tickets[:20]:
            lines.append(f"- #{t['id']} [{t['blame_stage']}] `{t['part_id']}` ({t['node_id']}): {t['summary']} | png={t['screenshot_path']}")
        return _ok("\n".join(lines), {"tickets": tickets})

    if name == "cad_resolve_ticket":
        tid = int(args["ticket_id"])
        st = str(args.get("status") or "resolved")
        if st not in ("resolved", "wontfix"):
            return _err(f"Invalid status '{st}'. Use 'resolved' or 'wontfix'.")
        eng.db.resolve_ticket(tid, st)
        tickets = eng.db.list_tickets(status="open")
        return _ok(f"Marked visual ticket #{tid} as `{st}`. Remaining open tickets: {len(tickets)}.", {"ok": True, "ticket_id": tid, "status": st, "open_tickets": tickets})

    if name == "cad_list_models":
        ms = eng.models.list_models()
        return _ok(f"Installed optional neural models: {len(ms)}", {"models": ms})

    if name == "cad_import_step":
        res = eng.import_existing_step(
            part_id=str(args["part_id"]),
            step_path=Path(str(args["step_path"])),
            label=str(args.get("label") or "AI Candidate STEP"),
            eval_json_path=Path(args["eval_json_path"]) if args.get("eval_json_path") else None,
            code_sha=str(args.get("code_sha") or "ai-pr"),
        )
        return _ok(f"Imported STEP for `{args['part_id']}` -> node `{res['brep_node']['node_id']}`, preview={res['brep_node']['preview_png']}", res)

    if name == "cad_list_passes":
        passes = eng.list_registered_passes()
        lines = [f"Registered AtomicPasses ({len(passes)}):"]
        for sp in passes:
            lines.append(
                f"- [p={sp['priority']}] `{sp['name']}` ({sp['category']}) | targets={sp['target_features']} | matched_parts={sp['matched_count']}"
            )
        return _ok("\n".join(lines), {"passes": passes})

    if name == "cad_impact_rerun":
        res = eng.impact_rerun(
            pass_name=str(args.get("pass_name") or ""),
            feature_tag=str(args.get("feature_tag") or ""),
            dry_run=bool(args.get("dry_run", False)),
            label=str(args.get("label") or ""),
        )
        return _ok(
            f"L2 Impact Rerun ({res['selector']}): matched={res['matched_count']}, skipped={res['skipped_count']} (dry_run={res['dry_run']})",
            res,
        )

    return _err(f"Unknown tool: {name}")


def run_mcp(data_dir: Path, external_plugin: Path | None = None) -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    # CRITICAL P0 FIX: Preserve real OS FD 1 for exclusive JSON-RPC protocol frames and
    # redirect FD 1 -> FD 2 (stderr) so C/C++ OCCT banners NEVER corrupt stdio MCP!
    sys.stdout.flush()
    sys.stderr.flush()
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr

    eng = StudioEngine(data_dir=data_dir, external_plugin=external_plugin)

    def send(obj: dict[str, Any]) -> None:
        proto_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proto_out.flush()

    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            req = json.loads(line)
            rid = req.get("id")
            if rid is None:
                continue
            method = req.get("method", "")
            params = req.get("params") or {}
            try:
                if method == "initialize":
                    send({
                        "jsonrpc": "2.0",
                        "id": rid,
                        "result": {
                            "protocolVersion": params.get("protocolVersion") or "2025-06-18",
                            "capabilities": {"tools": {"listChanged": False}},
                            "serverInfo": {"name": "mesh2brep-studio", "version": __version__},
                        },
                    })
                elif method == "ping":
                    send({"jsonrpc": "2.0", "id": rid, "result": {}})
                elif method == "tools/list":
                    send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
                elif method == "tools/call":
                    send({"jsonrpc": "2.0", "id": rid, "result": handle_tool(eng, str(params.get("name") or ""), params.get("arguments") or {})})
                else:
                    send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}})
            except Exception as e:
                sys.stderr.write(f"[mesh2brep-mcp] {e}\n{traceback.format_exc()}\n")
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": str(e)}})
    finally:
        proto_out.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Mesh2BRep Studio Offline MCP Bridge")
    ap.add_argument("--data-dir", type=Path, default=Path.cwd() / "studio_data")
    ap.add_argument("--plugin", type=Path, default=None)
    args = ap.parse_args()
    run_mcp(args.data_dir, args.plugin)


if __name__ == "__main__":
    main()
