# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Structured Progress & Activity Job Manager for Mesh2BRep Studio
================================================================
Runs Stage 1 / 2 / 3 reconstruction jobs asynchronously on a local worker thread
and emits clean, human-readable structured progress milestones and run events
(never exposing raw CLI stdout/stderr streams to the user).
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from datetime import datetime
from typing import Any, Callable


ProgressCallback = Callable[[int, str, str, str, str], None]


class JobManager:
    """Thread-safe async pipeline runner and structured run-log ring buffer."""

    def __init__(self, max_events: int = 240):
        self._lock = threading.Lock()
        self._seq = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self._active_job: dict[str, Any] | None = None
        self._last_job: dict[str, Any] | None = None

    def emit(
        self,
        phase: str,
        title: str,
        *,
        level: str = "info",
        detail: str = "",
        part_id: str = "",
        progress: int | None = None,
    ) -> dict[str, Any]:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._seq += 1
            ev = {
                "id": self._seq,
                "time": ts,
                "level": level,
                "phase": phase,
                "title": title,
                "detail": detail,
                "part_id": part_id,
                "progress": progress,
            }
            self._events.append(ev)
            if self._active_job is not None and (not part_id or self._active_job.get("part_id") == part_id):
                if progress is not None:
                    self._active_job["percent"] = max(0, min(100, int(progress)))
                self._active_job["phase"] = phase
                self._active_job["message"] = title
                if detail:
                    self._active_job["detail"] = detail
            return ev

    def clear_events(self) -> None:
        with self._lock:
            self._events.clear()

    def get_snapshot(self, since_id: int = 0) -> dict[str, Any]:
        now = time.perf_counter()
        with self._lock:
            active = None
            if self._active_job is not None:
                active = dict(self._active_job)
                active["elapsed_sec"] = round(now - float(active.get("_t0", now)), 1)
                active.pop("_t0", None)
            last = None
            if self._last_job is not None:
                last = dict(self._last_job)
                last.pop("_t0", None)
            evs = [e for e in self._events if int(e["id"]) > since_id]
            return {
                "active_job": active,
                "last_job": last,
                "events": evs,
                "latest_event_id": self._seq,
            }

    def start_pipeline_job(
        self,
        engine: Any,
        *,
        part_id: str,
        stages: list[str],
        parent_seg_id: str = "",
        parent_brep_id: str = "",
        label: str = "",
        options: dict[str, Any] | None = None,
        pin_step: bool = True,
    ) -> dict[str, Any]:
        part = engine.db.get_part(part_id)
        part_name = str(part.get("display_name") or part_id)
        opts = dict(options or {})
        allow_bs = bool(opts.get("allow_bspline_freeform", False))

        with self._lock:
            if self._active_job is not None and self._active_job.get("status") == "running":
                raise RuntimeError("已有重建任务正在运行，请等待当前任务完成后再启动新任务")
            job_id = f"job_{uuid.uuid4().hex[:10]}"
            t0 = time.perf_counter()
            job = {
                "job_id": job_id,
                "part_id": part_id,
                "part_name": part_name,
                "stages": list(stages),
                "allow_bspline_freeform": allow_bs,
                "status": "running",
                "percent": 2,
                "phase": "准备",
                "message": f"启动 {part_name}（{' → '.join(stages)}）",
                "detail": "B样条自由曲面拟合：开启" if allow_bs else "模式：严格纯解析零样条",
                "started_at": datetime.now().strftime("%H:%M:%S"),
                "elapsed_sec": 0.0,
                "result": None,
                "error": "",
                "_t0": t0,
            }
            self._active_job = job

        self.emit(
            "准备",
            f"开始执行 {part_name}（{' → '.join(stages)}）",
            level="info",
            detail=(
                f"输入网格 {part.get('triangle_count', 0):,} tris · "
                + ("已开启非初等曲面 B 样条拟合" if allow_bs else "严格纯解析零样条模式")
            ),
            part_id=part_id,
            progress=2,
        )

        def _cb(pct: int, phase: str, title: str, detail: str = "", level: str = "info") -> None:
            self.emit(phase, title, level=level, detail=detail, part_id=part_id, progress=pct)

        def _worker() -> None:
            try:
                res = engine.run_pipeline(
                    part_id=part_id,
                    stages=stages,
                    parent_seg_id=parent_seg_id,
                    parent_brep_id=parent_brep_id,
                    label=label,
                    options=opts,
                    pin_step=pin_step,
                    progress_cb=_cb,
                )
                elapsed = round(time.perf_counter() - t0, 1)
                summary_bits: list[str] = []
                if res.get("seg_node"):
                    m1 = res["seg_node"].get("metrics") or {}
                    summary_bits.append(f"分割区 {m1.get('region_count', '?')}")
                if res.get("brep_node"):
                    m2 = res["brep_node"].get("metrics") or {}
                    summary_bits.append(f"STEP 面 {m2.get('faces', '?')}")
                    bs_cnt = int(m2.get("forbidden_splines", 0))
                    if bs_cnt > 0:
                        summary_bits.append(f"B样条面 {bs_cnt}")
                    ret_cnt = int(m2.get("retained_triangles", 0))
                    if ret_cnt > 0:
                        summary_bits.append(f"残余三角 {ret_cnt}")
                if res.get("verify_node"):
                    vn = res["verify_node"]
                    mv = vn.get("metrics") or {}
                    dev = mv.get("max_bidir_dev_mm")
                    if dev is not None and float(dev) >= 0:
                        summary_bits.append(f"最大偏差 {float(dev):.4f} mm")
                    summary_bits.append("验证通过" if vn.get("passed") else "验证未通过")
                if res.get("quality_report"):
                    qr = res["quality_report"]
                    summary_bits.insert(0, f"评级 {qr.get('grade', '?')}")
                summary_bits.append(f"耗时 {elapsed}s")
                summary_str = " · ".join(summary_bits)

                with self._lock:
                    if self._active_job and self._active_job.get("job_id") == job_id:
                        self._active_job["status"] = "done"
                        self._active_job["percent"] = 100
                        self._active_job["phase"] = "完成"
                        self._active_job["message"] = f"{part_name} 运行完成"
                        self._active_job["detail"] = summary_str
                        self._active_job["elapsed_sec"] = elapsed
                        self._active_job["result"] = {
                            "part_id": part_id,
                            "seg_node_id": (res.get("seg_node") or {}).get("node_id", ""),
                            "brep_node_id": (res.get("brep_node") or {}).get("node_id", ""),
                            "verify_node_id": (res.get("verify_node") or {}).get("node_id", ""),
                            "verify_passed": (res.get("verify_node") or {}).get("passed"),
                            "quality_grade": (res.get("quality_report") or {}).get("grade", ""),
                            "report_md_path": (res.get("quality_report") or {}).get("report_md_path", ""),
                        }
                        self._last_job = dict(self._active_job)
                        self._active_job = None

                self.emit(
                    "完成",
                    f"{part_name} 流水线执行完成",
                    level="success",
                    detail=summary_str,
                    part_id=part_id,
                    progress=100,
                )
            except Exception as exc:
                elapsed = round(time.perf_counter() - t0, 1)
                err_msg = str(exc) or exc.__class__.__name__
                with self._lock:
                    if self._active_job and self._active_job.get("job_id") == job_id:
                        self._active_job["status"] = "error"
                        self._active_job["phase"] = "异常"
                        self._active_job["message"] = f"{part_name} 运行失败"
                        self._active_job["error"] = err_msg
                        self._active_job["elapsed_sec"] = elapsed
                        self._last_job = dict(self._active_job)
                        self._active_job = None
                self.emit(
                    "异常",
                    f"{part_name} 运行中断",
                    level="error",
                    detail=f"{err_msg}（耗时 {elapsed}s）",
                    part_id=part_id,
                )

        th = threading.Thread(target=_worker, name=f"studio-{job_id}", daemon=True)
        th.start()
        return {
            "job_id": job_id,
            "status": "running",
            "part_id": part_id,
            "part_name": part_name,
        }
