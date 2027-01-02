import React, { useEffect, useMemo, useState } from "react";
import { api } from "../api";
import type { BrepFaceInfo, FactNode, MeshPayload, PartRecord, SegRegionInfo } from "../types";

interface Props {
  part: PartRecord | null;
  nodes: FactNode[];
  onRefresh: () => void;
  onSelectForCompare: () => void;
  onOpenOperatorManager?: () => void;
  onToast: (msg: string) => void;
}

interface PassSpec {
  name: string;
  category: string;
  version: string;
  priority: number;
  phase?: string;
  source?: string;
  target_features: string[];
  matched_part_ids: string[];
  matched_count: number;
}

const KIND_COLOR: Record<string, string> = {
  plane: "#94a3b8",
  cylinder: "#38bdf8",
  cone: "#22d3ee",
  sphere: "#34d399",
  torus: "#a78bfa",
  retained: "#f43f5e",
  retained_facet: "#f43f5e",
  non_elementary: "#f97316",
  bspline: "#fbbf24",
  other: "#cbd5e1",
};

function summarizeParamInline(params: Record<string, any> | undefined): string {
  if (!params) return "";
  const parts: string[] = [];
  if (params.radius_mm !== undefined && params.radius_mm !== null) {
    parts.push(`R=${Number(params.radius_mm).toFixed(3)}`);
  }
  if (params.major_radius_mm !== undefined && params.minor_radius_mm !== undefined) {
    parts.push(`R=${Number(params.major_radius_mm).toFixed(2)}, r=${Number(params.minor_radius_mm).toFixed(2)}`);
  }
  if (params.semi_angle_deg !== undefined && params.semi_angle_deg !== null) {
    parts.push(`α=${Number(params.semi_angle_deg).toFixed(2)}°`);
  } else if (params.half_angle_deg !== undefined && params.half_angle_deg !== null) {
    parts.push(`α=${Number(params.half_angle_deg).toFixed(2)}°`);
  }
  if (Array.isArray(params.normal) && params.normal.length === 3) {
    parts.push(`n=(${params.normal.map((x: number) => Number(x).toFixed(2)).join(",")})`);
  } else if (Array.isArray(params.axis) && params.axis.length === 3) {
    parts.push(`a=(${params.axis.map((x: number) => Number(x).toFixed(2)).join(",")})`);
  }
  return parts.join(" · ");
}

export const FactGraphView: React.FC<Props> = ({ part, nodes, onRefresh, onSelectForCompare, onOpenOperatorManager, onToast }) => {
  const [stepPath, setStepPath] = useState("");
  const [evalPath, setEvalPath] = useState("");
  const [impLabel, setImpLabel] = useState("外部候选 STEP (如 Wave 2 / Wave 3)");
  const [importing, setImporting] = useState(false);
  const [passes, setPasses] = useState<PassSpec[]>([]);
  const [runningPass, setRunningPass] = useState("");

  // Per-Surface Operator Provenance Inspector state
  const [segMesh, setSegMesh] = useState<MeshPayload | null>(null);
  const [brepMesh, setBrepMesh] = useState<MeshPayload | null>(null);
  const [surfTab, setSurfTab] = useState<"seg" | "brep">("brep");
  const [surfTypeFilter, setSurfTypeFilter] = useState<string>("all");
  const [surfPassFilter, setSurfPassFilter] = useState<string>("all");
  const [surfQuery, setSurfQuery] = useState<string>("");
  const [rowLimit, setRowLimit] = useState<number>(80);

  const loadPasses = () => {
    api
      .listPasses()
      .then((r) => setPasses(r.passes || []))
      .catch(() => {});
  };

  useEffect(() => {
    loadPasses();
  }, [nodes.length]);

  const segMeshPath = part?.latest_seg?.mesh_json_path || "";
  const brepMeshPath = part?.latest_brep?.mesh_json_path || "";

  useEffect(() => {
    let alive = true;
    setRowLimit(80);
    if (segMeshPath) {
      api
        .fetchMesh(segMeshPath)
        .then((d) => alive && setSegMesh(d))
        .catch(() => alive && setSegMesh(null));
    } else {
      setSegMesh(null);
    }
    if (brepMeshPath) {
      api
        .fetchMesh(brepMeshPath)
        .then((d) => alive && setBrepMesh(d))
        .catch(() => alive && setBrepMesh(null));
    } else {
      setBrepMesh(null);
    }
    return () => {
      alive = false;
    };
  }, [segMeshPath, brepMeshPath]);

  const segRegions: SegRegionInfo[] = segMesh?.seg_regions || [];
  const brepFaces: BrepFaceInfo[] = brepMesh?.brep_faces || [];
  const segPassTrace: any[] = segMesh?.seg_pass_trace || [];

  const allOperators = useMemo(() => {
    const s = new Set<string>();
    if (surfTab === "seg") {
      for (const r of segRegions) {
        for (const p of r.stage1_passes || []) s.add(p);
      }
    } else {
      for (const f of brepFaces) {
        for (const p of f.stage1_passes || []) s.add(p);
        for (const p of f.stage2_passes || []) s.add(p);
      }
    }
    return Array.from(s).sort();
  }, [surfTab, segRegions, brepFaces]);

  const filteredSegRegions = useMemo(() => {
    const q = surfQuery.trim().toLowerCase();
    return segRegions.filter((r) => {
      if (surfTypeFilter !== "all" && r.kind !== surfTypeFilter) return false;
      if (surfPassFilter !== "all" && !(r.stage1_passes || []).includes(surfPassFilter)) return false;
      if (q) {
        const hay = `${r.region_id} ${r.kind} ${(r.stage1_passes || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [segRegions, surfTypeFilter, surfPassFilter, surfQuery]);

  const filteredBrepFaces = useMemo(() => {
    const q = surfQuery.trim().toLowerCase();
    return brepFaces.filter((f) => {
      if (surfTypeFilter === "demoted") {
        if (!f.demotion_reason && !f.is_fallback) return false;
      } else if (surfTypeFilter === "retained_src") {
        if (f.stage1_kind !== "retained_facet" && !f.is_retained_tri && !f.demotion_reason && !f.is_fallback) return false;
      } else if (surfTypeFilter !== "all" && f.surface_type !== surfTypeFilter) {
        return false;
      }
      if (
        surfPassFilter !== "all" &&
        !(f.stage1_passes || []).includes(surfPassFilter) &&
        !(f.stage2_passes || []).includes(surfPassFilter)
      ) {
        return false;
      }
      if (q) {
        const hay = `${f.face_id} r${f.source_region_id ?? ""} ${f.surface_type} ${f.stage1_kind} ${f.demotion_reason} ${(f.stage1_passes || []).join(" ")} ${(f.stage2_passes || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [brepFaces, surfTypeFilter, surfPassFilter, surfQuery]);

  const byStage = {
    seg: nodes.filter((n) => n.stage === "seg"),
    brep: nodes.filter((n) => n.stage === "brep"),
    verify: nodes.filter((n) => n.stage === "verify"),
  };

  // Cross-Version Metric Diff Table (chronological oldest -> newest so Δ shows progression!)
  const versionHistory = useMemo(() => {
    const verifyByParent = new Map<string, FactNode>();
    for (const v of byStage.verify) {
      if (v.parent_node_id && !verifyByParent.has(v.parent_node_id)) {
        verifyByParent.set(v.parent_node_id, v);
      }
    }
    const orderedBreps = [...byStage.brep].reverse();
    return orderedBreps.map((b, idx) => {
      const v = verifyByParent.get(b.node_id);
      const faces = Number(b.metrics?.faces ?? b.metrics?.face_count ?? v?.metrics?.faces ?? 0);
      const retained = Number(b.metrics?.retained_triangles ?? v?.metrics?.retained_triangles ?? 0);
      const torus = Number(b.metrics?.torus_count ?? v?.metrics?.torus_count ?? 0);
      const dev = v?.metrics?.max_bidir_dev_mm ?? -1;
      const passed = v ? v.passed : null;
      return { idx: idx + 1, brep: b, verify: v, faces, retained, torus, dev: Number(dev), passed };
    });
  }, [byStage.brep, byStage.verify]);

  const handleImportExternalStep = async () => {
    if (!part || !stepPath.trim()) {
      onToast("请填写已有 .step 文件的本地路径");
      return;
    }
    setImporting(true);
    try {
      await api.importExistingStep({
        part_id: part.part_id,
        step_path: stepPath.trim(),
        label: impLabel.trim() || "Imported STEP",
        eval_json_path: evalPath.trim() || undefined,
      });
      onToast("✅ 已导入外部 STEP 并自动生成锁相机四视图与 3D 网格！");
      setStepPath("");
      setEvalPath("");
      onRefresh();
    } catch (e: any) {
      onToast("导入失败: " + (e.message || e));
    } finally {
      setImporting(false);
    }
  };

  const handleImpactRerun = async (selector: { pass_name?: string; feature_tag?: string }) => {
    const key = selector.pass_name || selector.feature_tag || "";
    setRunningPass(key);
    try {
      const res = await api.impactRerun(selector);
      const okCnt = res.results.filter((r) => r.ok).length;
      onToast(
        `⚡ L2 定向回归 [${key}] 完成：重跑命中 ${res.matched_count} 件（成功 ${okCnt} 件，复用 Stage 1 缓存），智能跳过无关 ${res.skipped_count} 件！`
      );
      onRefresh();
      loadPasses();
    } catch (e: any) {
      onToast("L2 定向回归失败: " + (e?.message || e));
    } finally {
      setRunningPass("");
    }
  };

  const renderDelta = (cur: number, prev: number | undefined, lowerIsBetter = true) => {
    if (prev === undefined || cur === prev) return null;
    const diff = cur - prev;
    const good = lowerIsBetter ? diff < 0 : diff > 0;
    const txt = (diff > 0 ? "+" : "") + (Number.isInteger(diff) ? String(diff) : diff.toFixed(4));
    return (
      <span style={{ marginLeft: 4, fontSize: 10.5, color: good ? "var(--green)" : "var(--red)", fontWeight: 700 }}>
        ({txt})
      </span>
    );
  };

  const renderNodeCard = (n: FactNode) => {
    const cls = n.stale
      ? "stale"
      : n.visual_status === "certified"
      ? "certified"
      : n.visual_status.startsWith("rejected")
      ? "rejected"
      : "";
    const featureTags: string[] = Array.isArray(n.metrics?.feature_tags) ? n.metrics.feature_tags : [];
    const passTrace: any[] = Array.isArray(n.metrics?.pass_trace) ? n.metrics.pass_trace : [];
    const hitPasses = passTrace.filter((p) => p.guard_matched);

    return (
      <div key={n.node_id} className={`dag-node ${cls}`} onClick={onSelectForCompare}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4, marginBottom: 4, flexWrap: "wrap" }}>
          <strong className="mono" style={{ fontSize: 11.5 }}>{n.node_id}</strong>
          <div style={{ display: "flex", gap: 4 }}>
            <span className={`badge ${n.evidence_level === "VERIFIED_FACT" ? "green" : "blue"}`}>
              {n.evidence_level === "VERIFIED_FACT" ? "铁证" : "猜想"}
            </span>
            {n.stale && <span className="badge amber">STALE</span>}
            {n.pinned && <span className="badge purple">📌</span>}
          </div>
        </div>
        <div style={{ fontWeight: 600, fontSize: 12, marginBottom: 3 }}>{n.label}</div>
        <div className="muted mono" style={{ fontSize: 10.5 }}>
          plugin={n.plugin_id} · sha={n.code_sha.slice(0, 10)} · {n.created_at.slice(5, 16)}
          {n.parent_node_id ? ` · depends_on=${n.parent_node_id}` : ""}
        </div>

        {hitPasses.length > 0 && (
          <div style={{ marginTop: 5, display: "flex", gap: 4, flexWrap: "wrap" }}>
            {hitPasses.map((hp) => (
              <span
                key={hp.pass_name}
                className="badge green mono"
                title={`原子算子命中：applied=${hp.applied}, rolled_back=${hp.rolled_back}, ${hp.wall_ms}ms`}
              >
                ⚛ {hp.pass_name} ({hp.applied})
              </span>
            ))}
          </div>
        )}

        {featureTags.length > 0 && (
          <div style={{ marginTop: 4, display: "flex", gap: 4, flexWrap: "wrap" }}>
            {featureTags.map((ft) => (
              <span key={ft} className="badge blue mono" style={{ fontSize: 10 }}>
                #{ft}
              </span>
            ))}
          </div>
        )}

        {n.stale && n.stale_reason && (
          <div style={{ marginTop: 5, fontSize: 11, color: "var(--amber)" }}>⚠️ {n.stale_reason}</div>
        )}
        {n.visual_note && (
          <div style={{ marginTop: 5, fontSize: 11, color: "var(--accent)" }}>👁️ 人工备注：{n.visual_note}</div>
        )}
      </div>
    );
  };

  const demotedCount = brepFaces.filter((f) => Boolean(f.demotion_reason) || Boolean(f.is_fallback)).length;

  return (
    <div>
      {part && (
        <div className="card">
          <div className="card-hd">
            <h3>🔎 逐曲面算子追踪台（{part.display_name} · 查看每个曲面经过了哪些分割 &amp; 重建算子）</h3>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              <button
                className={surfTab === "seg" ? "primary" : ""}
                onClick={() => {
                  setSurfTab("seg");
                  setSurfTypeFilter("all");
                  setSurfPassFilter("all");
                  setRowLimit(80);
                }}
              >
                Stage 1 分割曲面 ({segRegions.length})
              </button>
              <button
                className={surfTab === "brep" ? "primary" : ""}
                onClick={() => {
                  setSurfTab("brep");
                  setSurfTypeFilter("all");
                  setSurfPassFilter("all");
                  setRowLimit(80);
                }}
              >
                Stage 2 STEP 拓扑面 ({brepFaces.length})
                {demotedCount > 0 ? ` · ❌降级 ${demotedCount}` : ""}
              </button>
            </div>
          </div>

          {/* Stage 1 Pass Pipeline Execution Trace Strip */}
          {surfTab === "seg" && segPassTrace.length > 0 && (
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
              {segPassTrace.map((pt: any, i: number) => (
                <span
                  key={`${pt.pass_name}-${i}`}
                  className={`badge mono ${pt.applied > 0 ? "green" : ""}`}
                  title={JSON.stringify(pt.details || {})}
                >
                  P{pt.priority} {pt.pass_name} ({pt.applied}) · {pt.wall_ms}ms
                </span>
              ))}
            </div>
          )}

          {/* Filter bar */}
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 8, alignItems: "center" }}>
            <select value={surfTypeFilter} onChange={(e) => setSurfTypeFilter(e.target.value)}>
              <option value="all">全部曲面类型</option>
              <option value="cylinder">圆柱 Cylinder</option>
              <option value="cone">圆锥 Cone</option>
              <option value="torus">环面 Torus</option>
              <option value="sphere">球面 Sphere</option>
              <option value="plane">平面 Plane</option>
              {surfTab === "seg" ? (
                <option value="retained_facet">保留非初等面 Retained</option>
              ) : (
                <>
                  <option value="bspline">B样条自由面 BSpline</option>
                  <option value="non_elementary">🟠 非初等原网格（未重建）</option>
                  <option value="retained">残余三角面 (3边)</option>
                  <option value="demoted">⚠️ 仅看回退/降级面 ({demotedCount})</option>
                  <option value="retained_src">🔴 仅看回退或非初等来源面</option>
                </>
              )}
            </select>

            <select value={surfPassFilter} onChange={(e) => setSurfPassFilter(e.target.value)}>
              <option value="all">全部算子 ({allOperators.length})</option>
              {allOperators.map((op) => (
                <option key={op} value={op}>
                  {op}
                </option>
              ))}
            </select>

            <input
              type="text"
              value={surfQuery}
              onChange={(e) => setSurfQuery(e.target.value)}
              placeholder="搜索 ID / 算子名 / 降级原因..."
              style={{ minWidth: 190 }}
            />
            <span className="muted" style={{ fontSize: 11.5 }}>
              命中{" "}
              <strong className="mono">
                {surfTab === "seg" ? filteredSegRegions.length : filteredBrepFaces.length}
              </strong>{" "}
              项（也可在 3D 视图直接单击模型面高亮查看）
            </span>
          </div>

          {surfTab === "seg" ? (
            segRegions.length === 0 ? (
              <div className="muted" style={{ padding: "8px 2px" }}>
                当前 Stage 1 快照暂无逐曲面算子记录，请重新运行一次 Stage 1 分割即可生成完整追踪表。
              </div>
            ) : (
              <div style={{ maxHeight: 360, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 7 }}>
                <table>
                  <thead>
                    <tr>
                      <th>Region</th>
                      <th>识别曲面 &amp; 拟合参数</th>
                      <th>三角 / 面积</th>
                      <th>拟合误差 (mm / °)</th>
                      <th>应用的 Stage 1 分割算子</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredSegRegions.slice(0, rowLimit).map((r) => (
                      <tr key={r.region_id}>
                        <td className="mono" style={{ whiteSpace: "nowrap" }}>
                          <strong>R#{r.region_id}</strong>
                        </td>
                        <td>
                          <span className="swatch" style={{ background: KIND_COLOR[r.kind] || "#cbd5e1" }} />
                          <strong className="mono">{r.kind}</strong>{" "}
                          <span className="muted mono" style={{ fontSize: 11 }}>
                            {summarizeParamInline(r.params)}
                          </span>
                        </td>
                        <td className="mono" style={{ whiteSpace: "nowrap" }}>
                          {r.face_count} tris · {r.area_mm2.toFixed(2)} mm²
                        </td>
                        <td className="mono" style={{ whiteSpace: "nowrap", fontSize: 11 }}>
                          v={r.max_vertex_error_mm.toFixed(4)} · i={r.max_interior_error_mm.toFixed(4)} · {r.max_normal_error_deg.toFixed(1)}°
                        </td>
                        <td>
                          <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                            {(r.stage1_passes || []).map((p) => (
                              <span key={p} className="badge blue mono" style={{ fontSize: 10 }}>
                                {p}
                              </span>
                            ))}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {filteredSegRegions.length > rowLimit && (
                  <div style={{ padding: 8, textAlign: "center" }}>
                    <button onClick={() => setRowLimit((n) => n + 100)}>
                      显示更多（已展示 {rowLimit} / {filteredSegRegions.length}）
                    </button>
                  </div>
                )}
              </div>
            )
          ) : brepFaces.length === 0 ? (
            <div className="muted" style={{ padding: "8px 2px" }}>
              当前 Stage 2 快照暂无逐曲面算子记录，请重新运行一次 Stage 2 重建即可生成完整追踪表。
            </div>
          ) : (
            <div style={{ maxHeight: 360, overflowY: "auto", border: "1px solid var(--border)", borderRadius: 7 }}>
              <table>
                <thead>
                  <tr>
                    <th>STEP 面</th>
                    <th>OCCT 曲面 &amp; 参数</th>
                    <th>面积 / 边数</th>
                    <th>Stage 1 分割算子</th>
                    <th>Stage 2 重建算子 &amp; 降级原因</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredBrepFaces.slice(0, rowLimit).map((f) => (
                    <tr key={f.face_id}>
                      <td className="mono" style={{ whiteSpace: "nowrap" }}>
                        <strong>F#{f.face_id}</strong>
                        {f.source_region_id !== null && f.source_region_id !== undefined && (
                          <div className="muted" style={{ fontSize: 10 }}>
                            ← R#{f.source_region_id} ({f.stage1_kind || "?"})
                          </div>
                        )}
                      </td>
                      <td>
                        <span className="swatch" style={{ background: KIND_COLOR[f.surface_type] || "#cbd5e1" }} />
                        <strong className="mono">{f.surface_type}</strong>{" "}
                        <span className="muted mono" style={{ fontSize: 11 }}>
                          {summarizeParamInline(f.params)}
                        </span>
                      </td>
                      <td className="mono" style={{ whiteSpace: "nowrap", fontSize: 11 }}>
                        {f.area_mm2.toFixed(3)} mm²
                        <div className="muted">{f.n_edges} 边</div>
                      </td>
                      <td>
                        <div style={{ display: "flex", gap: 3, flexWrap: "wrap" }}>
                          {(f.stage1_passes || []).map((p) => (
                            <span key={p} className="badge blue mono" style={{ fontSize: 10 }}>
                              {p}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td>
                        <div style={{ display: "flex", gap: 3, flexWrap: "wrap" }}>
                          {(f.stage2_passes || []).map((p) => (
                            <span
                              key={p}
                              className={`badge mono ${p.includes("demoted") || p.includes("retained") ? "red" : "green"}`}
                              style={{ fontSize: 10 }}
                            >
                              {p}
                            </span>
                          ))}
                        </div>
                        {f.demotion_reason && (
                          <div className="mono" style={{ color: "var(--red)", fontSize: 10.5, marginTop: 3 }}>
                            ❌ {f.demotion_reason}
                          </div>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {filteredBrepFaces.length > rowLimit && (
                <div style={{ padding: 8, textAlign: "center" }}>
                  <button onClick={() => setRowLimit((n) => n + 100)}>
                    显示更多（已展示 {rowLimit} / {filteredBrepFaces.length}）
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {part && (
        <div className="card">
          <div className="card-hd">
            <h3>📥 导入已有中间 .step / .eval.json 进入驾驶舱（免重跑算法，立刻 3D 检视与卷帘对比！）</h3>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 8 }}>
            <input
              type="text"
              value={stepPath}
              onChange={(e) => setStepPath(e.target.value)}
              placeholder="本地 .step 绝对路径（如 V2 Ph5 / fusion_v3 / Wave 2 产物）"
            />
            <input
              type="text"
              value={evalPath}
              onChange={(e) => setEvalPath(e.target.value)}
              placeholder="可选：对应 .eval.json 双内核回执路径"
            />
            <input
              type="text"
              value={impLabel}
              onChange={(e) => setImpLabel(e.target.value)}
              placeholder="版本标签（如 Wave2-91.37）"
            />
            <button className="primary" disabled={importing} onClick={handleImportExternalStep}>
              {importing ? "解析中..." : "+ 导入并生成快照"}
            </button>
          </div>
        </div>
      )}

      {/* AtomicPass Registry + L2 Feature-Routed Impact Regression */}
      {passes.length > 0 && (
        <div className="card">
          <div className="card-hd">
            <h3>⚛️ 原子算子流水线（AtomicPass）&amp; L2 特征路由定向回归</h3>
            <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
              {onOpenOperatorManager && (
                <button className="purple" onClick={onOpenOperatorManager}>
                  + 导入 / 管理新算子包
                </button>
              )}
              <span className="muted" style={{ fontSize: 11.5 }}>
                改了某条规则不必重跑整个 Bench：点对应算子仅重跑知识谱系里命中该算子的零件（自动复用 Stage 1 缓存）！
              </span>
            </div>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {passes.map((sp) => (
              <div
                key={sp.name}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  flexWrap: "wrap",
                  gap: 6,
                  background: "var(--bg)",
                  border: "1px solid var(--border)",
                  borderRadius: 7,
                  padding: "7px 10px",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <span className="badge mono">P{sp.priority}</span>
                  <strong className="mono" style={{ fontSize: 12 }}>{sp.name}</strong>
                  {sp.source === "operator_pack" && <span className="badge green">外部热导入</span>}
                  <span className="badge purple">{sp.category}</span>
                  {sp.target_features.map((ft) => (
                    <button
                      key={ft}
                      style={{ padding: "1px 6px", fontSize: 10.5 }}
                      disabled={Boolean(runningPass)}
                      title={`点击按特征 #${ft} 触发 L2 定向回归`}
                      onClick={() => handleImpactRerun({ feature_tag: ft })}
                    >
                      #{ft}
                    </button>
                  ))}
                </div>
                <button
                  className="primary"
                  disabled={Boolean(runningPass) || sp.matched_count === 0}
                  onClick={() => handleImpactRerun({ pass_name: sp.name })}
                >
                  {runningPass === sp.name ? "L2 重跑中..." : `⚡ L2 定向重跑 (${sp.matched_count} 件)`}
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Cross-Version Metric Diff Table */}
      {versionHistory.length >= 2 && (
        <div className="card">
          <div className="card-hd">
            <h3>📈 跨版本重建指标 Δ 演化对比（{part?.display_name} · 共 {versionHistory.length} 版）</h3>
            <span className="muted" style={{ fontSize: 11.5 }}>绿字=改进 · 红字=退化，一眼识破伪优化！</span>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>版本</th>
                  <th>标签 / 节点</th>
                  <th>总面数 (Δ)</th>
                  <th>残余三角 (Δ)</th>
                  <th>环面 (Δ)</th>
                  <th>最大偏差 mm (Δ)</th>
                  <th>验证 / 视觉状态</th>
                </tr>
              </thead>
              <tbody>
                {versionHistory.map((row, i) => {
                  const prev = i > 0 ? versionHistory[i - 1] : undefined;
                  return (
                    <tr key={row.brep.node_id} onClick={onSelectForCompare} style={{ cursor: "pointer" }}>
                      <td className="mono">#{row.idx}</td>
                      <td>
                        <strong>{row.brep.label}</strong>{" "}
                        <span className="mono muted" style={{ fontSize: 10.5 }}>{row.brep.node_id.slice(-8)}</span>
                        {row.brep.stale && <span className="badge amber" style={{ marginLeft: 5 }}>STALE</span>}
                      </td>
                      <td className="mono">
                        {row.faces}
                        {renderDelta(row.faces, prev?.faces, true)}
                      </td>
                      <td className="mono">
                        {row.retained}
                        {renderDelta(row.retained, prev?.retained, true)}
                      </td>
                      <td className="mono">
                        {row.torus}
                        {renderDelta(row.torus, prev?.torus, false)}
                      </td>
                      <td className="mono">
                        {row.dev >= 0 ? row.dev.toFixed(5) : "-"}
                        {row.dev >= 0 && prev && prev.dev >= 0 ? renderDelta(row.dev, prev.dev, true) : null}
                      </td>
                      <td style={{ whiteSpace: "nowrap" }}>
                        {row.passed !== null ? (
                          <span className={`badge ${row.passed ? "green" : "red"}`}>{row.passed ? "PASS" : "FAIL"}</span>
                        ) : (
                          <span className="badge">未验证</span>
                        )}{" "}
                        <span className="badge blue">{row.verify?.visual_status || row.brep.visual_status}</span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-hd">
          <h3>🧬 三阶段内容寻址知识谱系（{part ? part.display_name : "全部零件"}）</h3>
          <span className="muted" style={{ fontSize: 11.5 }}>
            规则：上游 Stage 1 更新或被人工打回 → 全部依赖该旧分割的下游节点自动标黄 <strong>STALE</strong>
          </span>
        </div>

        <div className="grid-3">
          <div className="dag-col">
            <h4 style={{ margin: "0 0 8px", color: "var(--accent)" }}>Stage 1 · 分割快照 SegNode ({byStage.seg.length})</h4>
            {byStage.seg.length ? byStage.seg.map(renderNodeCard) : <div className="muted">暂无 Stage 1 节点</div>}
          </div>
          <div className="dag-col">
            <h4 style={{ margin: "0 0 8px", color: "var(--purple)" }}>Stage 2 · 重建快照 BrepNode ({byStage.brep.length})</h4>
            {byStage.brep.length ? byStage.brep.map(renderNodeCard) : <div className="muted">暂无 Stage 2 节点</div>}
          </div>
          <div className="dag-col">
            <h4 style={{ margin: "0 0 8px", color: "var(--green)" }}>Stage 3 · 验真与认证 VerifyNode ({byStage.verify.length})</h4>
            {byStage.verify.length ? byStage.verify.map(renderNodeCard) : <div className="muted">暂无 Stage 3 节点</div>}
          </div>
        </div>
      </div>
    </div>
  );
};
