# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Strict 127.0.0.1-ONLY Offline HTTP JSON API & Static Frontend Server
====================================================================
Serves BOTH:
  1. The Tauri v2 Desktop UI (and standalone local browser fallback);
  2. External AI Debugging Agents (Codex / Claude Code / AGY) on loopback ONLY!

Security & Privacy Guarantees:
- Hard-bound to `127.0.0.1` ONLY (never `0.0.0.0`, zero outbound network calls).
- File download endpoint strictly sandboxed inside `data_dir`.
- Zero external third-party Python web frameworks required (stdlib `http.server`).
"""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import traceback
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _is_within(child: Path, parent: Path) -> bool:
    """Strict path containment check immune to sibling-prefix tricks (e.g. data_dir_evil)."""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False

from . import __version__
from .builtin_pipeline import StudioEngine
from .geometry_io import occt_available, pil_available
from .job_manager import JobManager
from .operator_report import default_operator_report_template, validate_operator_report
from .protocol import SURFACE_TYPES
from .synthetic_bench import generate_public_benchmark_suite


class StudioHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: StudioEngine,
        static_dir: Path | None = None,
        ai_debug_enabled: bool = True,
    ):
        super().__init__(server_address, StudioRequestHandler)
        self.engine = engine
        self.static_dir = static_dir
        self.ai_debug_enabled = ai_debug_enabled
        self.jobs = JobManager()
        self.jobs.emit(
            "系统",
            "离线本地引擎就绪（127.0.0.1 零联网）",
            level="info",
            detail=f"求解器={engine.active_solver_name()} · OCCT={'可用' if occt_available() else '未挂接'}",
        )


class StudioRequestHandler(BaseHTTPRequestHandler):
    server: StudioHTTPServer  # type: ignore[assignment]

    def log_message(self, fmt: str, *args: Any) -> None:
        if os.environ.get("MESH2BREP_HTTP_LOG") == "1":
            print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

    def _send_cors(self) -> None:
        # Allow local Tauri WebView (tauri://localhost / http://tauri.localhost / http://127.0.0.1)
        origin = self.headers.get("Origin", "")
        if origin.startswith(("http://127.0.0.1", "http://localhost", "tauri://", "http://tauri.localhost", "https://tauri.localhost")):
            self.send_header("Access-Control-Allow-Origin", origin)
        else:
            self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Filename")

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path, download_name: str = "") -> None:
        if not path.exists() or not path.is_file():
            self._send_json({"error": "File not found"}, 404)
            return
        raw = path.read_bytes()
        ctype, _ = mimetypes.guess_type(str(path))
        if path.suffix.lower() == ".json":
            ctype = "application/json; charset=utf-8"
        elif path.suffix.lower() == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif path.suffix.lower() == ".css":
            ctype = "text/css; charset=utf-8"
        elif not ctype:
            ctype = "application/octet-stream"
        self.send_response(200)
        self._send_cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors()
        self.end_headers()

    def do_GET(self) -> None:
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            eng = self.server.engine

            if path == "/api/health":
                ops = eng.operators.list_operators()
                enabled_ops = [o for o in ops if o.get("enabled") and o.get("exists")]
                self._send_json({
                    "ok": True,
                    "app": "Mesh2BRep Studio",
                    "version": __version__,
                    "license": "Apache-2.0",
                    "offline_only": True,
                    "bind_host": "127.0.0.1",
                    "port": self.server.server_port,
                    "engine_pid": os.getpid(),
                    "engine_started_at": eng.engine_started_at,
                    "reload_generation": eng.operators.reload_generation,
                    "operator_pack_count": len(ops),
                    "enabled_operator_pack_count": len(enabled_ops),
                    "operator_fingerprint": eng.operators.active_fingerprint(),
                    "occt_available": occt_available(),
                    "pil_available": pil_available(),
                    "active_solver": eng.active_solver_name(),
                    "ai_debug_enabled": self.server.ai_debug_enabled,
                    "external_plugin": str(eng.external_plugin or ""),
                    "data_dir": str(eng.data_dir),
                    "python_exe": sys.executable,
                    "repo_root": str(Path(__file__).resolve().parent.parent),
                    "storage": eng.db.storage_stats(),
                    "surface_types": SURFACE_TYPES,
                })
                return

            if path == "/api/parts":
                self._send_json({"parts": eng.db.list_parts()})
                return

            if path.startswith("/api/parts/") and path.endswith("/quality-report"):
                pid = urllib.parse.unquote(path.split("/")[3])
                try:
                    rep = eng.get_part_quality_report(pid)
                    self._send_json(rep)
                except ValueError as ve:
                    self._send_json({"error": str(ve)}, 400)
                except KeyError as ke:
                    self._send_json({"error": str(ke)}, 404)
                return

            if path == "/api/fact-graph":
                pid = (qs.get("part_id") or [""])[0] or None
                self._send_json(eng.db.get_fact_graph(part_id=pid))
                return

            if path == "/api/tickets":
                st = (qs.get("status") or [""])[0] or None
                self._send_json({"tickets": eng.db.list_tickets(status=st)})
                return

            if path == "/api/models":
                self._send_json({"models": eng.models.list_models()})
                return

            if path == "/api/passes":
                self._send_json({"passes": eng.list_registered_passes()})
                return

            if path == "/api/operators":
                self._send_json({
                    "operators": eng.operators.list_operators(),
                    "reload_generation": eng.operators.reload_generation,
                    "active_fingerprint": eng.operators.active_fingerprint(),
                })
                return

            if path == "/api/operators/report-template":
                op_name = (qs.get("operator_name") or ["pass_custom_operator"])[0]
                stage = (qs.get("stage") or ["stage2_brep"])[0]
                vmode = (qs.get("visual_mode") or ["public_images"])[0]
                md = default_operator_report_template(
                    operator_name=op_name,
                    stage=stage,
                    visual_mode=vmode,
                )
                self._send_json({"filename": "OPERATOR_REPORT.md", "markdown": md})
                return

            if path.startswith("/api/operators/") and path.endswith("/report"):
                oid = urllib.parse.unquote(path.split("/")[3])
                self._send_json(eng.operators.get_operator_report(oid))
                return

            if path == "/api/jobs/status":
                since_id = int((qs.get("since_id") or ["0"])[0] or 0)
                self._send_json(self.server.jobs.get_snapshot(since_id=since_id))
                return

            if path == "/api/files":
                rel_or_abs = (qs.get("path") or [""])[0]
                dl = (qs.get("download") or [""])[0]
                if not rel_or_abs:
                    self._send_json({"error": "path required"}, 400)
                    return
                target = Path(rel_or_abs).resolve()
                root_data = eng.data_dir.resolve()
                if not _is_within(target, root_data):
                    self._send_json({"error": "Access outside data_dir denied"}, 403)
                    return
                self._send_file(target, download_name=target.name if dl else "")
                return

            # Serve built offline static frontend if present
            if self.server.static_dir and self.server.static_dir.exists():
                rel = path.lstrip("/") or "index.html"
                cand = (self.server.static_dir / rel).resolve()
                if _is_within(cand, self.server.static_dir) and cand.is_file():
                    self._send_file(cand)
                    return
                idx = self.server.static_dir / "index.html"
                if idx.exists():
                    self._send_file(idx)
                    return

            self._send_json({"error": f"Not found: {path}"}, 404)
        except Exception as e:
            self._send_json({"error": str(e), "trace": traceback.format_exc()[-600:]}, 500)

    def do_POST(self) -> None:
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            eng = self.server.engine

            # Binary drag-and-drop upload for STL / STEP / optional Neural Model Pack!
            if path == "/api/upload":
                qs = urllib.parse.parse_qs(parsed.query)
                kind = (qs.get("kind") or ["stl"])[0]
                fname = urllib.parse.unquote(self.headers.get("X-Filename") or (qs.get("filename") or ["upload.bin"])[0])
                safe_name = Path(fname).name
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > 500 * 1024 * 1024:
                    self._send_json({"error": f"Invalid upload size: {length}"}, 400)
                    return
                up_dir = eng.data_dir / "uploads"
                up_dir.mkdir(parents=True, exist_ok=True)
                dest = up_dir / safe_name
                with dest.open("wb") as f:
                    remaining = length
                    while remaining > 0:
                        chunk = self.rfile.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)

                if kind == "operator" or dest.suffix.lower() == ".py" or dest.name.lower().endswith(".oppack.zip"):
                    entry = eng.operators.install_from_path(dest)
                    self.server.jobs.emit(
                        "算子",
                        f"已导入并热加载算子包：{entry['display_name']} (v{entry['version']})",
                        level="success",
                        detail=f"阶段={entry['stage']} · 算子数={len(entry.get('provided_passes') or [])} · 无需重启软件",
                    )
                    self._send_json({
                        "kind": "operator",
                        "operator": entry,
                        "operators": eng.operators.list_operators(),
                    })
                elif kind == "model" or dest.suffix.lower() in (".onnx", ".pt", ".pth", ".safetensors"):
                    role = (qs.get("role") or ["custom"])[0]
                    entry = eng.models.install_from_path(dest, role=role)
                    self._send_json({"kind": "model", "model": entry})
                elif dest.suffix.lower() == ".zip":
                    # Auto-detect whether a generic .zip is an operator pack or a neural model pack
                    import zipfile as _zf
                    is_op_zip = False
                    try:
                        with _zf.ZipFile(dest, "r") as z:
                            names = [n.lower() for n in z.namelist()]
                            is_op_zip = any(
                                n.endswith("operator_pack.json") or n.endswith(".py")
                                for n in names
                            )
                    except Exception:
                        is_op_zip = False
                    if is_op_zip:
                        entry = eng.operators.install_from_path(dest)
                        self.server.jobs.emit(
                            "算子",
                            f"已导入并热加载算子包：{entry['display_name']} (v{entry['version']})",
                            level="success",
                            detail=f"阶段={entry['stage']} · 算子数={len(entry.get('provided_passes') or [])} · 无需重启软件",
                        )
                        self._send_json({
                            "kind": "operator",
                            "operator": entry,
                            "operators": eng.operators.list_operators(),
                        })
                    else:
                        role = (qs.get("role") or ["custom"])[0]
                        entry = eng.models.install_from_path(dest, role=role)
                        self._send_json({"kind": "model", "model": entry})
                elif kind == "step" or dest.suffix.lower() in (".step", ".stp"):
                    pid = (qs.get("part_id") or [""])[0]
                    lbl = (qs.get("label") or [dest.stem])[0]
                    if not pid:
                        self._send_json({"error": "part_id required when importing STEP"}, 400)
                        return
                    res = eng.import_existing_step(part_id=pid, step_path=dest, label=lbl)
                    self.server.jobs.emit("导入", f"已导入 STEP 模型：{dest.name}", level="success", part_id=pid)
                    self._send_json({"kind": "step", **res})
                else:
                    part = eng.ingest_stl(dest)
                    self.server.jobs.emit(
                        "导入",
                        f"已导入 STL 零件：{part['display_name']}",
                        level="success",
                        detail=f"{part['triangle_count']:,} tris · {part['vertex_count']:,} 顶点",
                        part_id=part["part_id"],
                    )
                    self._send_json({"kind": "stl", "part": part})
                return

            body = self._read_json_body()

            if path == "/api/parts/import-path":
                src = Path(str(body.get("stl_path") or ""))
                part = eng.ingest_stl(src, part_id=body.get("part_id"), display_name=body.get("display_name"))
                self._send_json({"part": part})
                return

            if path == "/api/parts/generate-synthetic":
                sdir = eng.data_dir / "synthetic_bench"
                stls = generate_public_benchmark_suite(sdir)
                parts = [eng.ingest_stl(p) for p in stls]
                self.server.jobs.emit("导入", f"已手动生成 {len(parts)} 件合成测试示例", level="info")
                self._send_json({"parts": parts})
                return

            if path == "/api/jobs/run":
                job = self.server.jobs.start_pipeline_job(
                    eng,
                    part_id=str(body.get("part_id") or ""),
                    stages=body.get("stages") or ["seg", "brep", "verify"],
                    parent_seg_id=str(body.get("parent_seg_id") or ""),
                    parent_brep_id=str(body.get("parent_brep_id") or ""),
                    label=str(body.get("label") or ""),
                    options=body.get("options") or {},
                    pin_step=bool(body.get("pin_step", True)),
                )
                self._send_json(job, status=202)
                return

            if path == "/api/jobs/clear-logs":
                self.server.jobs.clear_events()
                self._send_json({"ok": True})
                return

            if path == "/api/artifacts/import-step":
                res = eng.import_existing_step(
                    part_id=str(body.get("part_id") or ""),
                    step_path=Path(str(body.get("step_path") or "")),
                    label=str(body.get("label") or "Imported STEP"),
                    eval_json_path=Path(body["eval_json_path"]) if body.get("eval_json_path") else None,
                    code_sha=str(body.get("code_sha") or "imported"),
                    parent_seg_id=str(body.get("parent_seg_id") or ""),
                    pinned=bool(body.get("pinned", True)),
                )
                self._send_json(res)
                return

            if path == "/api/pipeline/run":
                res = eng.run_pipeline(
                    part_id=str(body.get("part_id") or ""),
                    stages=body.get("stages") or ["seg", "brep", "verify"],
                    parent_seg_id=str(body.get("parent_seg_id") or ""),
                    parent_brep_id=str(body.get("parent_brep_id") or ""),
                    label=str(body.get("label") or ""),
                    options=body.get("options") or {},
                    pin_step=bool(body.get("pin_step", True)),
                )
                self._send_json(res)
                return

            if path.startswith("/api/nodes/") and path.endswith("/certify"):
                nid = path.split("/")[3]
                res = eng.db.certify_node(
                    node_id=nid,
                    status=str(body.get("status") or "certified"),
                    note=str(body.get("note") or ""),
                )
                self._send_json(res)
                return

            if path.startswith("/api/nodes/") and path.endswith("/pin"):
                nid = path.split("/")[3]
                node = eng.db.toggle_pin(nid, bool(body.get("pinned", True)))
                self._send_json({"node": node})
                return

            if path.startswith("/api/tickets/") and path.endswith("/resolve"):
                tid = int(path.split("/")[3])
                eng.db.resolve_ticket(tid, str(body.get("status") or "resolved"))
                self._send_json({"ok": True, "tickets": eng.db.list_tickets()})
                return

            if path == "/api/models/install-path":
                entry = eng.models.install_from_path(
                    Path(str(body.get("path") or "")),
                    role=str(body.get("role") or "custom"),
                    display_name=str(body.get("name") or ""),
                )
                self._send_json({"model": entry, "models": eng.models.list_models()})
                return

            if path.startswith("/api/models/") and path.endswith("/toggle"):
                mid = path.split("/")[3]
                m = eng.models.toggle_model(mid, bool(body.get("enabled", True)))
                self._send_json({"model": m, "models": eng.models.list_models()})
                return

            if path == "/api/pipeline/batch-rerun-stale":
                parts = eng.db.list_parts()
                requested = set(body.get("part_ids") or [])
                results = []
                for p in parts:
                    pid = p["part_id"]
                    if requested and pid not in requested:
                        continue
                    s1 = p.get("latest_seg")
                    s2 = p.get("latest_brep")
                    s3 = p.get("latest_verify")
                    needs_rerun = bool(requested) or (
                        (s2 and s2.get("stale"))
                        or (s3 and (s3.get("stale") or not s3.get("passed")))
                        or (s1 and not s2)
                    )
                    if not needs_rerun:
                        continue
                    try:
                        if s1 and not s1.get("stale") and s1.get("visual_status") != "rejected_stage1":
                            r = eng.run_pipeline(pid, stages=["brep", "verify"], parent_seg_id=s1["node_id"], label="batch-rerun")
                        else:
                            r = eng.run_pipeline(pid, stages=["seg", "brep", "verify"], label="batch-rerun")
                        results.append({"part_id": pid, "ok": True, "passed": bool((r.get("verify_node") or {}).get("passed", True))})
                    except Exception as ex:
                        results.append({"part_id": pid, "ok": False, "error": str(ex)})
                self._send_json({"count": len(results), "results": results})
                return

            if path == "/api/pipeline/impact-rerun":
                res = eng.impact_rerun(
                    pass_name=str(body.get("pass_name") or ""),
                    feature_tag=str(body.get("feature_tag") or ""),
                    dry_run=bool(body.get("dry_run", False)),
                    label=str(body.get("label") or ""),
                )
                self._send_json(res)
                return

            if path == "/api/operators/install-path":
                entry = eng.operators.install_from_path(
                    Path(str(body.get("path") or "")),
                    display_name=str(body.get("name") or ""),
                    enable=bool(body.get("enable", True)),
                )
                self.server.jobs.emit(
                    "算子",
                    f"已安装并热加载算子包：{entry['display_name']}",
                    level="success",
                    detail=f"阶段={entry['stage']} · 算子数={len(entry.get('provided_passes') or [])}",
                )
                self._send_json({"operator": entry, "operators": eng.operators.list_operators()})
                return

            if path.startswith("/api/operators/") and path.endswith("/toggle"):
                oid = urllib.parse.unquote(path.split("/")[3])
                op = eng.operators.toggle_operator(oid, bool(body.get("enabled", True)))
                self.server.jobs.emit(
                    "算子",
                    f"已{'启用' if op['enabled'] else '禁用'}算子包并热重载：{op['display_name']}",
                    level="info",
                )
                self._send_json({"operator": op, "operators": eng.operators.list_operators()})
                return

            if path == "/api/operators/reload":
                res = eng.operators.reload_all()
                self.server.jobs.emit(
                    "算子",
                    f"已完成算子热重载（第 {res['reload_generation']} 代，已激活 {res['loaded_count']} 个算子包）",
                    level="warn" if res.get("errors") else "success",
                )
                self._send_json({**res, "operators": eng.operators.list_operators(), "passes": eng.list_registered_passes()})
                return

            if path == "/api/operators/validate-report":
                md_text = str(body.get("markdown") or "")
                res = validate_operator_report(md_text)
                self._send_json(res)
                return

            if path == "/api/engine/reload":
                snap = self.server.jobs.get_snapshot(since_id=0)
                if snap.get("active_job") and snap["active_job"].get("status") == "running":
                    self._send_json({"error": "当前有重建任务正在运行，请等待完成后再重载引擎"}, 409)
                    return
                res = eng.reload_engine_modules()
                self.server.jobs.emit(
                    "系统",
                    f"引擎核心算子与扩展包已热重载（无需重启软件 · PID={os.getpid()}）",
                    level="success",
                    detail=f"重载核心模块 {res['reloaded_core_modules']} 个 · 激活算子包 {res['loaded_count']} 个 · 活跃算子 {res['passes_count']} 个",
                )
                self._send_json({"ok": True, "engine_pid": os.getpid(), **res})
                return

            if path == "/api/storage/cleanup":
                res = eng.db.cleanup_unpinned_nodes()
                self._send_json(res)
                return

            if path == "/api/settings/ai-debug":
                if "ai_debug_enabled" in body:
                    self.server.ai_debug_enabled = bool(body["ai_debug_enabled"])
                if "external_plugin" in body:
                    ep = str(body["external_plugin"] or "").strip()
                    eng.external_plugin = Path(ep) if ep else None
                self._send_json({
                    "ai_debug_enabled": self.server.ai_debug_enabled,
                    "external_plugin": str(eng.external_plugin or ""),
                })
                return

            self._send_json({"error": f"Not found: {path}"}, 404)
        except ValueError as e:
            self._send_json({"error": str(e)}, 400)
        except (FileNotFoundError, KeyError) as e:
            self._send_json({"error": str(e)}, 404)
        except Exception as e:
            self._send_json({"error": str(e), "trace": traceback.format_exc()[-600:]}, 500)

    def do_DELETE(self) -> None:
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            eng = self.server.engine
            if path.startswith("/api/models/"):
                mid = path.split("/")[3]
                eng.models.delete_model(mid)
                self._send_json({"ok": True, "models": eng.models.list_models()})
                return
            if path.startswith("/api/operators/"):
                oid = urllib.parse.unquote(path.split("/")[3])
                eng.operators.delete_operator(oid)
                self.server.jobs.emit("算子", f"已卸载算子包并热重载：{oid}", level="info")
                self._send_json({"ok": True, "operators": eng.operators.list_operators()})
                return
            if path.startswith("/api/parts/"):
                pid = urllib.parse.unquote(path.split("/")[3])
                res = eng.db.delete_part(pid)
                self.server.jobs.emit("系统", f"已移除零件：{res['display_name']}", level="info")
                self._send_json({"ok": True, **res})
                return
            self._send_json({"error": f"Not found: {path}"}, 404)
        except Exception as e:
            self._send_json({"error": str(e)}, 500)


def run_server(
    *,
    data_dir: Path,
    port: int = 18765,
    static_dir: Path | None = None,
    external_plugin: Path | None = None,
) -> None:
    eng = StudioEngine(data_dir=data_dir, external_plugin=external_plugin)
    srv = StudioHTTPServer(("127.0.0.1", port), engine=eng, static_dir=static_dir)
    # Machine-readable ready signal for Tauri Rust Sidecar launcher!
    print(json.dumps({"event": "ready", "host": "127.0.0.1", "port": srv.server_port, "data_dir": str(data_dir)}), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
