# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Tests for offline operator pack import/hot-reload, report spec validation & HTTP API."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from pathlib import Path

from engine.builtin_pipeline import StudioEngine
from engine.operator_report import (
    default_operator_report_template,
    validate_operator_report,
    validate_operator_report_file,
)
from engine.server import StudioHTTPServer
from engine.synthetic_bench import generate_public_benchmark_suite


SAMPLE_V2_PASS_PY = '''"""Sample Stage 2 operator pack for unit tests."""

class DemoHotPass:
    name = "pass_demo_hot_v2"
    phase = "post_sew"
    category = "custom"
    version = "1.0.0"
    priority = 115
    target_features = ("has_plane",)

    def guard(self, ctx):
        return True

    def apply(self, ctx):
        return {"applied": 1, "rolled_back": 0, "notes": "demo_hot_v2_ok"}


def register_v2_passes(registry):
    registry.register(DemoHotPass())
'''

SAMPLE_SEG_PASS_PY = '''"""Sample Stage 1 operator pack for unit tests."""

class DemoSegPass:
    name = "seg_demo_hot_s1"
    phase = "post_select"
    category = "seg_custom"
    version = "1.0.0"
    priority = 95
    target_features = ("has_plane",)

    def guard(self, ctx):
        return True

    def apply(self, ctx):
        return {"applied": 1, "rolled_back": 0, "notes": "demo_seg_ok"}


def register_seg_passes(registry):
    registry.register(DemoSegPass())
'''


class TestOperatorReportSpec(unittest.TestCase):
    def test_public_images_template_passes_with_local_png(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_dir = root / "images"
            img_dir.mkdir()
            for name in ("before_4view.png", "after_4view.png", "zoom_compare.png"):
                (img_dir / name).write_bytes(b"\x89PNG\r\n\x1a\n")
            rep = root / "OPERATOR_REPORT.md"
            rep.write_text(
                default_operator_report_template(operator_name="pass_test_demo", visual_mode="public_images"),
                encoding="utf-8",
            )
            res = validate_operator_report_file(rep)
            self.assertTrue(res["valid"], f"Expected valid report, got errors={res['errors']}")
            self.assertEqual(res["visual_evidence_mode"], "public_images")
            self.assertEqual(len(res["local_images"]), 3)
            self.assertEqual(res["privacy_leaks"], [])

    def test_redacted_private_mode_allows_no_images(self):
        md = default_operator_report_template(
            operator_name="pass_private_demo",
            visual_mode="redacted_private_with_synthetic_proof",
        )
        res = validate_operator_report(md)
        self.assertTrue(res["valid"], f"Expected valid redacted report, got errors={res['errors']}")
        self.assertEqual(res["visual_evidence_mode"], "redacted_private_with_synthetic_proof")
        self.assertEqual(res["local_images"], [])

    def test_rejects_missing_images_external_url_and_privacy_leak(self):
        md_pub = default_operator_report_template(visual_mode="public_images")
        # Remove local images
        md_no_img = "\n".join(line for line in md_pub.splitlines() if "![" not in line)
        res_no_img = validate_operator_report(md_no_img)
        self.assertFalse(res_no_img["valid"])

        # External image URL violates 100% offline rule
        md_http = md_pub.replace("images/before_4view.png", "https://example.com/a.png")
        res_http = validate_operator_report(md_http)
        self.assertFalse(res_http["valid"])

        # Local path leak must be caught
        md_leak = default_operator_report_template(visual_mode="redacted_private_with_synthetic_proof")
        md_leak += "\n- Debug file: C:\\Users\\alice\\secret_part.stl\n"
        res_leak = validate_operator_report(md_leak)
        self.assertFalse(res_leak["valid"])
        self.assertTrue(len(res_leak["privacy_leaks"]) >= 1)


class TestOperatorPackRegistryAndHotReload(unittest.TestCase):
    def test_install_toggle_hot_reload_and_zip_pack(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = StudioEngine(root / "data")

            # 1. Reject invalid .py without hooks
            bad_py = root / "bad.py"
            bad_py.write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                eng.operators.install_from_path(bad_py)

            # 2. Install valid Stage 1 + Stage 2 .py packs
            s1_py = root / "demo_s1.py"
            s1_py.write_text(SAMPLE_SEG_PASS_PY, encoding="utf-8")
            e1 = eng.operators.install_from_path(s1_py)
            self.assertEqual(e1["stage"], "stage1_seg")
            self.assertTrue(eng.operators.has_enabled_seg_hooks())

            # 3. Install full .oppack.zip with manifest, report, and local PNG
            zpath = root / "demo_v2.oppack.zip"
            manifest = {
                "schema": "mesh2brep.operator_pack.v1",
                "name": "demo_v2_pack",
                "display_name": "测试二阶段算子包",
                "version": "1.2.3",
                "stage": "stage2_brep",
                "entry": "demo_v2.py",
                "report": "OPERATOR_REPORT.md",
                "ablation_env": "WAVE6_DEMO_HOT_V2",
                "author": "tester",
                "license": "Apache-2.0",
            }
            rep_md = default_operator_report_template(
                operator_name="pass_demo_hot_v2",
                visual_mode="public_images",
            )
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("operator_pack.json", json.dumps(manifest, ensure_ascii=False))
                zf.writestr("demo_v2.py", SAMPLE_V2_PASS_PY)
                zf.writestr("OPERATOR_REPORT.md", rep_md)
                zf.writestr("images/before_4view.png", b"\x89PNG\r\n\x1a\n")
                zf.writestr("images/after_4view.png", b"\x89PNG\r\n\x1a\n")
                zf.writestr("images/zoom_compare.png", b"\x89PNG\r\n\x1a\n")

            e2 = eng.operators.install_from_path(zpath)
            self.assertEqual(e2["version"], "1.2.3")
            self.assertTrue(e2["report_validation"]["valid"])
            self.assertTrue(eng.operators.has_enabled_v2_hooks())

            # Verify pass appears in registered passes list
            passes = eng.list_registered_passes()
            pass_names = {p["name"]: p for p in passes}
            self.assertIn("seg_demo_hot_s1", pass_names)
            self.assertIn("pass_demo_hot_v2", pass_names)
            self.assertEqual(pass_names["pass_demo_hot_v2"].get("source"), "operator_pack")

            # Verify bundled report + images API payload
            rep_payload = eng.operators.get_operator_report(e2["id"])
            self.assertTrue(rep_payload["has_report"])
            self.assertEqual(len(rep_payload["images"]), 3)

            # 4. Hot-reload after editing installed .py version on disk (no restart!)
            gen_before = eng.operators.reload_generation
            entry_file = Path(e2["entry_path"])
            entry_file.write_text(SAMPLE_V2_PASS_PY.replace('version = "1.0.0"', 'version = "2.0.0"'), encoding="utf-8")
            rel = eng.reload_engine_modules()
            self.assertGreater(rel["reload_generation"], gen_before)
            updated_passes = {p["name"]: p for p in eng.list_registered_passes()}
            self.assertEqual(updated_passes["pass_demo_hot_v2"]["version"], "2.0.0")

            # 5. Run real 3-stage pipeline with enabled operator packs and confirm zero breakage!
            stls = generate_public_benchmark_suite(root / "stls")
            part = eng.ingest_stl(stls[0])
            res = eng.run_pipeline(
                part["part_id"],
                stages=["seg", "brep", "verify"],
                options={"use_cell_partition": False},
            )
            self.assertTrue(res["verify_node"]["passed"])
            s1_trace = [p["pass_name"] for p in res["seg_node"]["metrics"].get("pass_trace", [])]
            s2_trace = [p["pass_name"] for p in res["brep_node"]["metrics"].get("pass_trace", [])]
            self.assertIn("seg_demo_hot_s1", s1_trace)
            self.assertIn("pass_demo_hot_v2", s2_trace)

            # 6. Toggle off & uninstall cleanly
            eng.operators.toggle_operator(e2["id"], False)
            self.assertFalse(eng.operators.has_enabled_v2_hooks())
            eng.operators.delete_operator(e1["id"])
            eng.operators.delete_operator(e2["id"])
            self.assertEqual(eng.operators.list_operators(), [])

    def test_zip_slip_archive_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = StudioEngine(root / "data")
            evil_zip = root / "evil.oppack.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../../escape.py", SAMPLE_V2_PASS_PY)
            with self.assertRaises(ValueError):
                eng.operators.install_from_path(evil_zip)

    def test_http_operator_upload_reload_and_validate_endpoints(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = StudioEngine(root / "data")
            srv = StudioHTTPServer(("127.0.0.1", 0), engine=eng)
            port = srv.server_port
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # Upload .py operator
                req = urllib.request.Request(
                    f"{base}/api/upload?kind=operator&filename=demo_v2.py",
                    data=SAMPLE_V2_PASS_PY.encode("utf-8"),
                    headers={"Content-Type": "application/octet-stream", "X-Filename": "demo_v2.py"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as r:
                    up = json.loads(r.read().decode("utf-8"))
                self.assertEqual(up["kind"], "operator")
                op_id = up["operator"]["id"]

                # Health reports pid & enabled operator pack count
                with urllib.request.urlopen(f"{base}/api/health", timeout=10) as r:
                    h = json.loads(r.read().decode("utf-8"))
                self.assertGreater(h["engine_pid"], 0)
                self.assertEqual(h["enabled_operator_pack_count"], 1)

                # In-process engine reload endpoint works cleanly
                req_rel = urllib.request.Request(
                    f"{base}/api/engine/reload",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_rel, timeout=10) as r:
                    rel = json.loads(r.read().decode("utf-8"))
                self.assertTrue(rel["ok"])
                self.assertEqual(rel["loaded_count"], 1)

                # Template & validator endpoints work cleanly
                with urllib.request.urlopen(
                    f"{base}/api/operators/report-template?visual_mode=redacted_private_with_synthetic_proof",
                    timeout=10,
                ) as r:
                    tpl = json.loads(r.read().decode("utf-8"))
                req_val = urllib.request.Request(
                    f"{base}/api/operators/validate-report",
                    data=json.dumps({"markdown": tpl["markdown"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_val, timeout=10) as r:
                    vres = json.loads(r.read().decode("utf-8"))
                self.assertTrue(vres["valid"])

                # Delete operator
                req_del = urllib.request.Request(f"{base}/api/operators/{op_id}", method="DELETE")
                with urllib.request.urlopen(req_del, timeout=10) as r:
                    dres = json.loads(r.read().decode("utf-8"))
                self.assertTrue(dres["ok"])
                self.assertEqual(dres["operators"], [])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
