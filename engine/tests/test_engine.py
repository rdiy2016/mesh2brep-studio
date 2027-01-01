# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Comprehensive Unit & E2E Tests for Mesh2BRep Studio Offline Engine."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.builtin_pipeline import StudioEngine
from engine.geometry_io import occt_available, pil_available
from engine.server import StudioHTTPServer
from engine.synthetic_bench import generate_public_benchmark_suite


class TestMesh2BRepStudioEngine(unittest.TestCase):
    def test_01_synthetic_3stage_and_danus_stale_cascade(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eng = StudioEngine(td_p / "data")
            stls = generate_public_benchmark_suite(td_p / "stls")
            self.assertEqual(len(stls), 3)

            part = eng.ingest_stl(stls[0])
            self.assertGreater(part["triangle_count"], 100)
            self.assertTrue(Path(part["stl_mesh_json"]).exists())
            if pil_available():
                self.assertTrue(Path(part["stl_preview_png"]).exists())

            # Run full 3-stage pipeline
            run1 = eng.run_pipeline(part["part_id"], stages=["seg", "brep", "verify"], label="v1-base")
            self.assertIn("seg_node", run1)
            self.assertIn("brep_node", run1)
            self.assertIn("verify_node", run1)
            self.assertEqual(run1["brep_node"]["parent_node_id"], run1["seg_node"]["node_id"])
            self.assertEqual(run1["verify_node"]["parent_node_id"], run1["brep_node"]["node_id"])
            self.assertFalse(run1["brep_node"]["stale"])

            # Human rejects Stage 1 -> MUST cascade STALE to both BrepNode & VerifyNode AND open ticket!
            rej = eng.db.certify_node(
                node_id=run1["verify_node"]["node_id"],
                status="rejected_stage1",
                note="Top cylinder rim fragmented into small planes",
            )
            self.assertGreaterEqual(rej["cascaded_stale"], 2)
            self.assertIsNotNone(rej["ticket_id"])
            b_after = eng.db.get_node(run1["brep_node"]["node_id"])
            v_after = eng.db.get_node(run1["verify_node"]["node_id"])
            self.assertTrue(b_after["stale"])
            self.assertTrue(v_after["stale"])

            # Re-run Stage 1 -> new SegNode is fresh, reuse it for Stage 2 + Certify!
            run2_seg = eng.run_pipeline(part["part_id"], stages=["seg"], label="v2-fixed-seg")
            run2_b = eng.run_pipeline(
                part["part_id"],
                stages=["brep"],
                parent_seg_id=run2_seg["seg_node"]["node_id"],
                label="v2-reused-seg-brep",
            )
            self.assertEqual(run2_b["brep_node"]["parent_node_id"], run2_seg["seg_node"]["node_id"])
            self.assertFalse(run2_b["brep_node"]["stale"])
            cert = eng.db.certify_node(node_id=run2_b["brep_node"]["node_id"], status="certified", note="Looks crisp!")
            self.assertEqual(cert["node"]["visual_status"], "certified")
            self.assertTrue(cert["node"]["pinned"])

    def test_02_optional_neural_model_pack_drag_drop_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eng = StudioEngine(td_p / "data")

            # Pack a fake lightweight .onnx + manifest into .cadmodel.zip
            fake_onnx = td_p / "neudiffgeo_demo.onnx"
            fake_onnx.write_bytes(b"ONNX_OFFLINE_WEIGHTS_DEMO_PAYLOAD_V1")
            from engine.model_registry import sha256_file
            digest = sha256_file(fake_onnx)

            zpath = td_p / "neudiffgeo_demo.cadmodel.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.write(fake_onnx, arcname="neudiffgeo_demo.onnx")
                zf.writestr(
                    "model_manifest.json",
                    json.dumps({
                        "name": "NeuDiffGeoNet-Lite",
                        "role": "normal_denoiser",
                        "version": "1.0.0",
                        "weights": "neudiffgeo_demo.onnx",
                        "expected_sha256": digest,
                        "license": "Apache-2.0",
                    }),
                )

            entry = eng.models.install_from_path(zpath)
            self.assertEqual(entry["name"], "NeuDiffGeoNet-Lite")
            self.assertEqual(entry["sha256"], digest)
            self.assertTrue(entry["enabled"])
            self.assertEqual(len(eng.models.get_enabled_models()), 1)

            eng.models.toggle_model(entry["id"], False)
            self.assertEqual(len(eng.models.get_enabled_models()), 0)

            # Corrupt SHA test must be rejected AND clean up target_dir!
            bad_zip = td_p / "bad.cadmodel.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.write(fake_onnx, arcname="neudiffgeo_demo.onnx")
                zf.writestr("model_manifest.json", json.dumps({"weights": "neudiffgeo_demo.onnx", "expected_sha256": "0" * 64}))
            with self.assertRaises(ValueError):
                eng.models.install_from_path(bad_zip)

            # Zip-Slip traversal must be rejected AND leave zero orphan directories!
            before_dirs = {p.name for p in (td_p / "data" / "models").iterdir() if p.is_dir()}
            evil_zip = td_p / "evil_zipslip.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../../escaped.onnx", b"EVIL")
            with self.assertRaises(ValueError):
                eng.models.install_from_path(evil_zip)
            after_dirs = {p.name for p in (td_p / "data" / "models").iterdir() if p.is_dir()}
            self.assertEqual(before_dirs, after_dirs)

    def test_03_loopback_http_api_and_stdio_mcp_bridge(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eng = StudioEngine(td_p / "data")
            srv = StudioHTTPServer(("127.0.0.1", 0), engine=eng)
            port = srv.server_port
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            part_id = ""
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
                    h = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(h["ok"] and h["offline_only"] and h["license"] == "Apache-2.0")
                    self.assertTrue(h["python_exe"] and h["repo_root"] and "storage" in h)

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/parts/generate-synthetic",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as r:
                    gen = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(len(gen["parts"]), 3)
                    part_id = gen["parts"][0]["part_id"]

                # Zip-Slip via HTTP upload must return HTTP 400 (not 500!)
                evil_zip = td_p / "http_evil.zip"
                with zipfile.ZipFile(evil_zip, "w") as zf:
                    zf.writestr("../escape.onnx", b"EVIL")
                up_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/upload?kind=model&filename=http_evil.zip",
                    data=evil_zip.read_bytes(),
                    headers={"Content-Type": "application/octet-stream"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(up_req, timeout=10)
                self.assertEqual(ctx.exception.code, 400)

                # Sibling-prefix path sandbox check must return HTTP 403!
                sibling = td_p / "data_evil" / "secret.txt"
                sibling.parent.mkdir(parents=True, exist_ok=True)
                sibling.write_text("secret", encoding="utf-8")
                with self.assertRaises(urllib.error.HTTPError) as ctx2:
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/api/files?path={urllib.parse.quote(str(sibling))}",
                        timeout=5,
                    )
                self.assertEqual(ctx2.exception.code, 403)
            finally:
                srv.shutdown()
                srv.server_close()

            # Test stdio MCP bridge INCLUDING cad_run_stage (P0-1 regression: OCCT stdout must NOT corrupt JSON-RPC!)
            proc = subprocess.Popen(
                [sys.executable, "-m", "engine.mcp_bridge", "--data-dir", str(td_p / "data")],
                cwd=str(ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
            try:
                def rpc(rid, method, params=None):
                    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}) + "\n")
                    proc.stdin.flush()
                    raw_line = proc.stdout.readline()
                    self.assertTrue(raw_line.startswith("{"), f"Non-JSON stdout frame detected: {raw_line!r}")
                    return json.loads(raw_line)

                r1 = rpc(1, "initialize", {"protocolVersion": "2025-06-18"})
                self.assertEqual(r1["result"]["serverInfo"]["name"], "mesh2brep-studio")
                r2 = rpc(2, "tools/list")
                self.assertEqual(len(r2["result"]["tools"]), 10)
                r3 = rpc(3, "tools/call", {"name": "cad_get_status", "arguments": {}})
                self.assertEqual(r3["result"]["structuredContent"]["parts_count"], 3)
                r4 = rpc(4, "tools/call", {"name": "cad_list_assets", "arguments": {}})
                self.assertEqual(len(r4["result"]["structuredContent"]["parts"]), 3)
                # Trigger OCCT STEP writing right inside stdio MCP!
                r5 = rpc(5, "tools/call", {"name": "cad_run_stage", "arguments": {"part_id": part_id, "stages": ["seg", "brep", "verify"]}})
                self.assertFalse(r5["result"]["isError"])
                vnode = r5["result"]["structuredContent"]["verify_node"]["node_id"]
                rej = eng.db.certify_node(node_id=vnode, status="rejected_stage1", note="MCP loop test")
                r6 = rpc(6, "tools/call", {"name": "cad_resolve_ticket", "arguments": {"ticket_id": rej["ticket_id"], "status": "resolved"}})
                self.assertTrue(r6["result"]["structuredContent"]["ok"])
            finally:
                proc.stdin.close()
                proc.wait(timeout=10)

            # Test unpinned storage cleanup protects latest & pinned nodes while reclaiming obsolete unpinned nodes
            eng.run_pipeline(part_id, stages=["seg", "brep", "verify"], label="old-unpinned", pin_step=False)
            eng.run_pipeline(part_id, stages=["seg", "brep", "verify"], label="newest-pinned", pin_step=True)
            gc = eng.db.cleanup_unpinned_nodes()
            self.assertGreaterEqual(gc["deleted_nodes"], 1)


if __name__ == "__main__":
    unittest.main()
