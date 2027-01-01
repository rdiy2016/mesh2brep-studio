# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Tests for async JobManager progress reporting, part deletion, and FreeformBSplinePass."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from engine.builtin_pipeline import StudioEngine
from engine.job_manager import JobManager
from engine.synthetic_bench import generate_public_benchmark_suite


class TestJobsAndPartLifecycle(unittest.TestCase):
    def test_01_async_job_progress_and_delete_part(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            eng = StudioEngine(root / "data")
            # Fresh workspace MUST start with 0 parts (never auto-load example files!)
            self.assertEqual(len(eng.db.list_parts()), 0)

            stls = generate_public_benchmark_suite(root / "stls")
            part = eng.ingest_stl(stls[0])
            pid = part["part_id"]
            self.assertEqual(len(eng.db.list_parts()), 1)

            jm = JobManager()
            info = jm.start_pipeline_job(
                eng,
                part_id=pid,
                stages=["seg", "brep", "verify"],
                options={"allow_bspline_freeform": False},
            )
            self.assertEqual(info["status"], "running")

            # Wait cleanly until background thread finishes
            deadline = time.perf_counter() + 60.0
            snap = jm.get_snapshot()
            while snap["active_job"] is not None and time.perf_counter() < deadline:
                time.sleep(0.1)
                snap = jm.get_snapshot()

            self.assertIsNone(snap["active_job"])
            self.assertIsNotNone(snap["last_job"])
            self.assertEqual(snap["last_job"]["status"], "done")
            self.assertEqual(snap["last_job"]["percent"], 100)
            self.assertGreaterEqual(len(snap["events"]), 5)
            phases = {e["phase"] for e in snap["events"]}
            self.assertIn("Stage 1 分割", phases)
            self.assertIn("Stage 2 重建", phases)
            self.assertIn("Stage 3 验真", phases)
            self.assertIn("质量报告", phases)
            self.assertIn(snap["last_job"]["result"]["quality_grade"], ("A+", "A", "B", "F"))

            # Verify automatic Quality Report files & StudioEngine API
            qrep = eng.get_part_quality_report(pid)
            self.assertEqual(qrep["schema"], "mesh2brep.quality_report.v1")
            self.assertEqual(qrep["part_id"], pid)
            self.assertTrue(Path(qrep["report_json_path"]).exists())
            self.assertTrue(Path(qrep["report_md_path"]).exists())
            md_txt = Path(qrep["report_md_path"]).read_text(encoding="utf-8")
            self.assertIn("# CAD 重建质量报告", md_txt)
            self.assertGreater(qrep["summary"]["step_faces"], 0)
            self.assertGreater(qrep["summary"]["step_edges"], 0)

            # Verify HTTP GET /api/parts/{part_id}/quality-report endpoint
            import json
            import threading
            import urllib.request
            from engine.server import StudioHTTPServer

            srv = StudioHTTPServer(("127.0.0.1", 0), engine=eng)
            port = srv.server_port
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/parts/{pid}/quality-report", timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(payload["grade"], qrep["grade"])
                    self.assertEqual(payload["summary"]["step_faces"], qrep["summary"]["step_faces"])
            finally:
                srv.shutdown()
                srv.server_close()

            # Verify part deletion removes part + nodes cleanly
            del_res = eng.db.delete_part(pid)
            self.assertEqual(del_res["deleted"], pid)
            self.assertEqual(len(eng.db.list_parts()), 0)


if __name__ == "__main__":
    unittest.main()
