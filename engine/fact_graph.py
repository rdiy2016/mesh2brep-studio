# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Danus-Inspired Content-Addressed 3-Stage CAD Fact-Graph (SQLite WAL)
====================================================================
Manages the causal dependency chain:
    Part (source STL)
      └── Stage 1: SegNode    (depends on STL + v2_seg SHA + optional neural models)
            └── Stage 2: BrepNode   (depends on SegNode + v2_brep SHA)
                  └── Stage 3: VerifyNode (depends on BrepNode + verifier SHA)

Key Guarantees:
1. Content-addressed node IDs (SHA-256) prevent silent overwrites & enable SegNode cache reuse.
2. Automatic STALE cascade invalidation:
   - If a human rejects a SegNode (❌ Stage 1), all downstream BrepNodes & VerifyNodes
     depending on it are automatically flagged `stale=1`!
   - If a newer SegNode replaces the active segmentation for a part, older downstream
     conclusions are flagged `stale=1` so AI agents never trust outdated diagnostics.
3. Visual Screenshot Certification Gate:
   - Separate objective verifier pass (`HYPOTHESIS` vs `VERIFIED_FACT`) from
     Human Visual Certification (`pending` | `certified` | `rejected_stage1` | `rejected_stage2`).
4. Structured Rejection Tickets for external AI agents (Codex / Claude Code / AGY).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS parts (
    part_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    stl_path TEXT NOT NULL,
    stl_sha256 TEXT NOT NULL,
    triangle_count INTEGER NOT NULL DEFAULT 0,
    vertex_count INTEGER NOT NULL DEFAULT 0,
    bbox_json TEXT NOT NULL DEFAULT '{}',
    stl_preview_png TEXT NOT NULL DEFAULT '',
    stl_mesh_json TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fact_nodes (
    node_id TEXT PRIMARY KEY,
    part_id TEXT NOT NULL,
    stage TEXT NOT NULL,              -- 'seg' | 'brep' | 'verify'
    parent_node_id TEXT DEFAULT '',
    label TEXT NOT NULL DEFAULT '',
    plugin_id TEXT NOT NULL DEFAULT 'builtin',
    code_sha TEXT NOT NULL DEFAULT '',
    models_json TEXT NOT NULL DEFAULT '[]',
    evidence_level TEXT NOT NULL DEFAULT 'HYPOTHESIS',  -- 'HYPOTHESIS' | 'VERIFIED_FACT'
    passed INTEGER NOT NULL DEFAULT 1,
    stale INTEGER NOT NULL DEFAULT 0,
    stale_reason TEXT NOT NULL DEFAULT '',
    visual_status TEXT NOT NULL DEFAULT 'pending', -- 'pending' | 'certified' | 'rejected_stage1' | 'rejected_stage2'
    visual_note TEXT NOT NULL DEFAULT '',
    pinned INTEGER NOT NULL DEFAULT 0,             -- Keep .step permanently when pinned=1
    artifact_path TEXT NOT NULL DEFAULT '',
    step_path TEXT NOT NULL DEFAULT '',
    preview_png TEXT NOT NULL DEFAULT '',
    mesh_json_path TEXT NOT NULL DEFAULT '',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY(part_id) REFERENCES parts(part_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_nodes_part_stage ON fact_nodes(part_id, stage, created_at);
CREATE INDEX IF NOT EXISTS idx_nodes_parent ON fact_nodes(parent_node_id);

CREATE TABLE IF NOT EXISTS visual_tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    part_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    blame_stage TEXT NOT NULL,       -- 'stage1_seg' | 'stage2_brep' | 'stage3_verify'
    severity TEXT NOT NULL DEFAULT 'high',
    summary TEXT NOT NULL,
    screenshot_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open', -- 'open' | 'resolved' | 'wontfix'
    created_at TEXT NOT NULL,
    resolved_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_tickets_status ON visual_tickets(status, blame_stage);
"""


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_node_id(stage: str, *parts: str) -> str:
    h = hashlib.sha256("|".join([stage, *parts]).encode("utf-8")).hexdigest()[:16]
    return f"{stage}_{h}"


class FactGraphDB:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.data_dir / "asset_store"
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "cad_fact_graph.sqlite"
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # ---------------- Parts ----------------

    def upsert_part(
        self,
        *,
        part_id: str,
        display_name: str,
        stl_path: str,
        stl_sha256: str,
        triangle_count: int,
        vertex_count: int,
        bbox: dict[str, Any],
        stl_preview_png: str = "",
        stl_mesh_json: str = "",
    ) -> dict[str, Any]:
        ts = now_str()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM parts WHERE part_id = ?", (part_id,)).fetchone()
            if existing:
                conn.execute(
                    """UPDATE parts SET display_name=?, stl_path=?, stl_sha256=?,
                       triangle_count=?, vertex_count=?, bbox_json=?,
                       stl_preview_png=COALESCE(NULLIF(?, ''), stl_preview_png),
                       stl_mesh_json=COALESCE(NULLIF(?, ''), stl_mesh_json)
                       WHERE part_id=?""",
                    (
                        display_name, stl_path, stl_sha256, triangle_count, vertex_count,
                        json.dumps(bbox), stl_preview_png, stl_mesh_json, part_id,
                    ),
                )
            else:
                conn.execute(
                    """INSERT INTO parts
                       (part_id, display_name, stl_path, stl_sha256, triangle_count, vertex_count,
                        bbox_json, stl_preview_png, stl_mesh_json, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        part_id, display_name, stl_path, stl_sha256, triangle_count, vertex_count,
                        json.dumps(bbox), stl_preview_png, stl_mesh_json, ts,
                    ),
                )
        return self.get_part(part_id)

    def get_part(self, part_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM parts WHERE part_id = ?", (part_id,)).fetchone()
            if not r:
                raise KeyError(f"Part not found: {part_id}")
            d = dict(r)
            d["bbox"] = json.loads(d.pop("bbox_json") or "{}")
            return d

    def delete_part(self, part_id: str) -> dict[str, Any]:
        """Remove a part and its nodes/tickets/assets cleanly from the local database."""
        part = self.get_part(part_id)
        nodes = self.list_nodes(part_id=part_id)
        with self._connect() as conn:
            conn.execute("DELETE FROM visual_tickets WHERE part_id = ?", (part_id,))
            conn.execute("DELETE FROM fact_nodes WHERE part_id = ?", (part_id,))
            conn.execute("DELETE FROM parts WHERE part_id = ?", (part_id,))
        # Clean up owned asset directories safely inside assets_dir
        removed_dirs = 0
        for p_dir in (self.assets_dir / "parts" / part_id, self.assets_dir / "reports" / f"{part_id}_latest"):
            if p_dir.exists() and p_dir.is_dir():
                shutil.rmtree(p_dir, ignore_errors=True)
                removed_dirs += 1
        for n in nodes:
            for key in ("mesh_json_path", "preview_png", "step_path", "artifact_path"):
                fp = n.get(key) or ""
                if not fp:
                    continue
                try:
                    parent = Path(fp).resolve().parent
                    if parent.parent == (self.assets_dir / "nodes").resolve() and parent.exists():
                        shutil.rmtree(parent, ignore_errors=True)
                        removed_dirs += 1
                except Exception:
                    pass
        return {"deleted": part_id, "display_name": part.get("display_name", part_id), "removed_dirs": removed_dirs}

    def list_parts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM parts ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["bbox"] = json.loads(d.pop("bbox_json") or "{}")
            nodes = self.list_nodes(part_id=d["part_id"])
            latest_by_stage: dict[str, dict[str, Any]] = {}
            for n in nodes:
                if n["stage"] not in latest_by_stage:
                    latest_by_stage[n["stage"]] = n
            d["latest_seg"] = latest_by_stage.get("seg")
            d["latest_brep"] = latest_by_stage.get("brep")
            d["latest_verify"] = latest_by_stage.get("verify")
            d["node_count"] = len(nodes)
            d["bottleneck"] = self._infer_bottleneck(latest_by_stage)
            out.append(d)
        return out

    @staticmethod
    def _infer_bottleneck(latest: dict[str, dict[str, Any]]) -> dict[str, str]:
        seg = latest.get("seg")
        brep = latest.get("brep")
        ver = latest.get("verify")
        if not seg:
            return {"stage": "stage1_seg", "label": "待运行 Stage 1 分割", "level": "muted"}
        if seg.get("visual_status") == "rejected_stage1":
            return {"stage": "stage1_seg", "label": "❌ 人工打回：Stage 1 分割缺陷", "level": "red"}
        seg_ret = int((seg.get("metrics") or {}).get("retained_triangles", 0))
        seg_tot = max(1, int((seg.get("metrics") or {}).get("total_triangles", 1)))
        seg_ratio = seg_ret / seg_tot
        if seg_ratio > 0.35:
            return {"stage": "stage1_seg", "label": f"Stage 1 分割残留高 ({seg_ratio*100:.0f}%)", "level": "amber"}
        if not brep:
            return {"stage": "stage2_brep", "label": "待运行 Stage 2 重建", "level": "blue"}
        if brep.get("stale"):
            return {"stage": "stage2_brep", "label": "⚠️ 上游已更新 (STALE)", "level": "amber"}
        if brep.get("visual_status") == "rejected_stage2" or (ver and ver.get("visual_status") == "rejected_stage2"):
            return {"stage": "stage2_brep", "label": "❌ 人工打回：Stage 2 重建瑕疵", "level": "red"}
        brep_ret = int((brep.get("metrics") or {}).get("retained_triangles", 0))
        demoted = int((brep.get("metrics") or {}).get("demoted_regions", 0))
        if ver and not ver.get("passed"):
            return {"stage": "stage3_verify", "label": "❌ Stage 3 验证未通过", "level": "red"}
        if brep_ret > max(200, seg_ret * 2) or demoted > 20:
            return {"stage": "stage2_brep", "label": f"Stage 2 降级/保留三角偏高 ({brep_ret})", "level": "amber"}
        if ver and ver.get("visual_status") == "certified":
            return {"stage": "done", "label": "✅ 双重认证通过", "level": "green"}
        if ver and ver.get("passed"):
            return {"stage": "stage3_verify", "label": "⏳ 自动通过 · 待人工截图认证", "level": "blue"}
        return {"stage": "stage3_verify", "label": "待运行 Stage 3 验证", "level": "muted"}

    # ---------------- Fact Nodes & Cascade Invalidation ----------------

    def record_node(
        self,
        *,
        part_id: str,
        stage: str,
        parent_node_id: str = "",
        label: str = "",
        plugin_id: str = "builtin",
        code_sha: str = "",
        models: list[str] | None = None,
        evidence_level: str = "HYPOTHESIS",
        passed: bool = True,
        pinned: bool = False,
        artifact_path: str = "",
        step_path: str = "",
        preview_png: str = "",
        mesh_json_path: str = "",
        metrics: dict[str, Any] | None = None,
        node_id: str | None = None,
        invalidate_older_siblings: bool = True,
    ) -> dict[str, Any]:
        if stage not in ("seg", "brep", "verify"):
            raise ValueError(f"Invalid stage: {stage}")
        models_list = list(models or [])
        nid = node_id or make_node_id(
            stage, part_id, parent_node_id, plugin_id, code_sha,
            ",".join(sorted(models_list)), str(int(time.time() * 1000)),
        )
        ts = now_str()
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO fact_nodes
                   (node_id, part_id, stage, parent_node_id, label, plugin_id, code_sha,
                    models_json, evidence_level, passed, stale, stale_reason,
                    visual_status, visual_note, pinned, artifact_path, step_path,
                    preview_png, mesh_json_path, metrics_json, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,0,'','pending','',?,?,?,?,?,?,?)""",
                (
                    nid, part_id, stage, parent_node_id or "", label or f"{stage} ({plugin_id})",
                    plugin_id, code_sha, json.dumps(models_list, ensure_ascii=False),
                    evidence_level, 1 if passed else 0, 1 if pinned else 0,
                    artifact_path, step_path, preview_png, mesh_json_path,
                    json.dumps(metrics or {}, ensure_ascii=False), ts,
                ),
            )
            # Danus-style cascade: when a new Stage 1 SegNode lands, mark older SegNodes' descendants STALE!
            if invalidate_older_siblings and stage == "seg":
                old_segs = conn.execute(
                    "SELECT node_id FROM fact_nodes WHERE part_id=? AND stage='seg' AND node_id!=?",
                    (part_id, nid),
                ).fetchall()
                for row in old_segs:
                    self._mark_descendants_stale(
                        conn,
                        row["node_id"],
                        f"上游 Stage 1 已更新为新分割快照 {nid}，依赖旧分割的下游结论需重新验证",
                    )
        return self.get_node(nid)

    def _mark_descendants_stale(self, conn: sqlite3.Connection, root_node_id: str, reason: str) -> int:
        """BFS cascade marking every downstream dependent node as STALE."""
        marked = 0
        frontier = [root_node_id]
        visited = {root_node_id}
        while frontier:
            cur = frontier.pop(0)
            children = conn.execute(
                "SELECT node_id FROM fact_nodes WHERE parent_node_id = ?", (cur,)
            ).fetchall()
            for ch in children:
                cid = ch["node_id"]
                if cid not in visited:
                    visited.add(cid)
                    frontier.append(cid)
                    conn.execute(
                        "UPDATE fact_nodes SET stale = 1, stale_reason = ? WHERE node_id = ?",
                        (reason, cid),
                    )
                    marked += 1
        return marked

    def get_node(self, node_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM fact_nodes WHERE node_id = ?", (node_id,)).fetchone()
            if not r:
                raise KeyError(f"Node not found: {node_id}")
            return self._row_to_node(r)

    def list_nodes(self, part_id: str | None = None, stage: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM fact_nodes WHERE 1=1"
        params: list[Any] = []
        if part_id:
            q += " AND part_id = ?"
            params.append(part_id)
        if stage:
            q += " AND stage = ?"
            params.append(stage)
        q += " ORDER BY created_at DESC, rowid DESC"
        with self._connect() as conn:
            rows = conn.execute(q, params).fetchall()
        return [self._row_to_node(r) for r in rows]

    @staticmethod
    def _row_to_node(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["models"] = json.loads(d.pop("models_json") or "[]")
        d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
        d["passed"] = bool(d["passed"])
        d["stale"] = bool(d["stale"])
        d["pinned"] = bool(d["pinned"])
        return d

    def toggle_pin(self, node_id: str, pinned: bool) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute("UPDATE fact_nodes SET pinned = ? WHERE node_id = ?", (1 if pinned else 0, node_id))
        return self.get_node(node_id)

    # ---------------- Human Visual Certification & Rejection Tickets ----------------

    def certify_node(
        self,
        *,
        node_id: str,
        status: str,
        note: str = "",
    ) -> dict[str, Any]:
        """
        Human Visual Gate:
          - 'certified': human inspected screenshot/3D and signed off (also auto-pins STEP!).
          - 'rejected_stage1': human found segmentation defect -> cascades STALE to downstream & opens ticket!
          - 'rejected_stage2': human found B-Rep sewing/simplification defect -> opens Stage 2 ticket!
          - 'pending': reset status.
        """
        if status not in ("pending", "certified", "rejected_stage1", "rejected_stage2"):
            raise ValueError(f"Invalid visual_status: {status}")
        node = self.get_node(node_id)
        cascaded = 0
        ticket = None
        with self._connect() as conn:
            if status == "certified":
                conn.execute(
                    "UPDATE fact_nodes SET visual_status=?, visual_note=?, pinned=1 WHERE node_id=?",
                    (status, note.strip(), node_id),
                )
            else:
                conn.execute(
                    "UPDATE fact_nodes SET visual_status=?, visual_note=? WHERE node_id=?",
                    (status, note.strip(), node_id),
                )

            if status == "rejected_stage1":
                # Find Stage 1 ancestor (or self) and cascade STALE downstream!
                seg_id = node_id
                cur = node
                while cur["stage"] != "seg" and cur.get("parent_node_id"):
                    cur = self.get_node(cur["parent_node_id"])
                    seg_id = cur["node_id"]
                conn.execute(
                    "UPDATE fact_nodes SET visual_status='rejected_stage1', visual_note=? WHERE node_id=?",
                    (note.strip() or "人类目检打回 Stage 1 分割", seg_id),
                )
                cascaded = self._mark_descendants_stale(
                    conn, seg_id, f"人类视觉打回 Stage 1 ({seg_id}): {note.strip() or '分割质量不达标'}"
                )
                cur_t = conn.execute(
                    """INSERT INTO visual_tickets
                       (part_id, node_id, blame_stage, severity, summary, screenshot_path, status, created_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (
                        node["part_id"], seg_id, "stage1_seg", "high",
                        note.strip() or f"人工目检打回 {node['part_id']} Stage 1 分割",
                        node.get("preview_png", ""), "open", now_str(),
                    ),
                )
                ticket = cur_t.lastrowid
            elif status == "rejected_stage2":
                cur_t = conn.execute(
                    """INSERT INTO visual_tickets
                       (part_id, node_id, blame_stage, severity, summary, screenshot_path, status, created_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (
                        node["part_id"], node_id, "stage2_brep", "high",
                        note.strip() or f"人工目检打回 {node['part_id']} Stage 2 重建",
                        node.get("preview_png", ""), "open", now_str(),
                    ),
                )
                ticket = cur_t.lastrowid

        return {"node": self.get_node(node_id), "cascaded_stale": cascaded, "ticket_id": ticket}

    def list_tickets(self, status: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM visual_tickets"
        params: list[Any] = []
        if status:
            q += " WHERE status = ?"
            params.append(status)
        q += " ORDER BY id DESC"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(q, params).fetchall()]

    def resolve_ticket(self, ticket_id: int, status: str = "resolved") -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE visual_tickets SET status=?, resolved_at=? WHERE id=?",
                (status, now_str(), int(ticket_id)),
            )

    def get_fact_graph(self, part_id: str | None = None) -> dict[str, Any]:
        nodes = self.list_nodes(part_id=part_id)
        edges = [
            {"from": n["parent_node_id"], "to": n["node_id"], "stale": n["stale"]}
            for n in nodes
            if n.get("parent_node_id")
        ]
        return {
            "nodes": nodes,
            "edges": edges,
            "tickets": self.list_tickets(status="open"),
        }

    def find_parts_by_pass_or_feature(
        self,
        *,
        pass_name: str = "",
        feature_tag: str = "",
        fallback_features: list[str] | None = None,
        parts_cache: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query the 知识谱系 to find ONLY parts impacted by a given AtomicPass
        (`guard_matched=True` in `pass_trace`) or geometric feature fingerprint
        (`feature_tag` in `feature_tags`), enabling fast L2 scoped regression!
        """
        parts = parts_cache if parts_cache is not None else self.list_parts()
        pname = pass_name.strip()
        ftag = feature_tag.strip()
        fb_feats = set(fallback_features or [])
        if not pname and not ftag:
            return parts

        matched: list[dict[str, Any]] = []
        for p in parts:
            brep = p.get("latest_brep") or {}
            m = brep.get("metrics") or {}
            ptags = set(m.get("feature_tags") or [])
            ptrace = m.get("pass_trace") or []

            hit = False
            if ftag and ftag in ptags:
                hit = True
            if pname:
                seen_in_trace = False
                for rec in ptrace:
                    if rec.get("pass_name") == pname:
                        seen_in_trace = True
                        if rec.get("guard_matched"):
                            hit = True
                        break
                # If a brand-new pass wasn't in older trace yet, route via its declared target_features!
                if not seen_in_trace and fb_feats and (ptags & fb_feats):
                    hit = True
            if hit:
                matched.append(p)
        return matched

    def _cleanable_node_ids(self) -> list[dict[str, Any]]:
        """Find non-pinned historical nodes that are neither latest per (part, stage) nor ancestors of protected nodes."""
        all_nodes = self.list_nodes()
        protected: set[str] = set()
        seen_latest: set[tuple[str, str]] = set()
        by_id = {n["node_id"]: n for n in all_nodes}

        # Protect latest node of every (part_id, stage) AND every pinned/certified node
        for n in all_nodes:
            key = (n["part_id"], n["stage"])
            if key not in seen_latest:
                seen_latest.add(key)
                protected.add(n["node_id"])
            if n.get("pinned") or n.get("visual_status") == "certified":
                protected.add(n["node_id"])

        # Protect ancestor chain of all protected nodes so Fact-Graph edges never dangle
        stack = list(protected)
        while stack:
            nid = stack.pop()
            parent = (by_id.get(nid) or {}).get("parent_node_id")
            if parent and parent in by_id and parent not in protected:
                protected.add(parent)
                stack.append(parent)

        return [n for n in all_nodes if n["node_id"] not in protected]

    def storage_stats(self) -> dict[str, Any]:
        all_nodes = self.list_nodes()
        cleanable = self._cleanable_node_ids()
        total_bytes = 0
        if self.assets_dir.exists():
            for p in self.assets_dir.rglob("*"):
                if p.is_file():
                    try:
                        total_bytes += p.stat().st_size
                    except OSError:
                        pass
        return {
            "asset_mb": round(total_bytes / (1024 * 1024), 2),
            "node_count": len(all_nodes),
            "pinned_count": sum(1 for n in all_nodes if n.get("pinned")),
            "cleanable_count": len(cleanable),
        }

    def cleanup_unpinned_nodes(self) -> dict[str, Any]:
        """Safely delete obsolete unpinned historical nodes and reclaim their disk directories."""
        import shutil

        cleanable = self._cleanable_node_ids()
        nodes_root = (self.assets_dir / "nodes").resolve()
        freed_bytes = 0
        deleted_ids: list[str] = []

        for n in cleanable:
            deleted_ids.append(n["node_id"])
            for k in ("artifact_path", "step_path", "preview_png", "mesh_json_path"):
                fp = str(n.get(k) or "").strip()
                if not fp:
                    continue
                p = Path(fp).resolve()
                try:
                    rel = p.relative_to(nodes_root)
                except ValueError:
                    continue
                # Remove the per-node directory inside asset_store/nodes/<node_dir>
                if len(rel.parts) >= 2:
                    ndir = nodes_root / rel.parts[0]
                    if ndir.exists() and ndir.is_dir():
                        for f in ndir.rglob("*"):
                            if f.is_file():
                                try:
                                    freed_bytes += f.stat().st_size
                                except OSError:
                                    pass
                        shutil.rmtree(ndir, ignore_errors=True)
                        break

        if deleted_ids:
            with self._connect() as conn:
                conn.executemany("DELETE FROM fact_nodes WHERE node_id = ?", [(nid,) for nid in deleted_ids])

        return {
            "deleted_nodes": len(deleted_ids),
            "freed_mb": round(freed_bytes / (1024 * 1024), 2),
            "storage": self.storage_stats(),
        }
