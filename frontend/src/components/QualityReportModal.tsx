import React from "react";
import { exportLocalFile } from "../api";
import type { QualityReport } from "../types";

interface Props {
  open: boolean;
  loading: boolean;
  report: QualityReport | null;
  error: string;
  onClose: () => void;
  onToast: (msg: string) => void;
}

const CURVE_CN: Record<string, string> = {
  Circle: "圆弧 Circle",
  Line: "直线 Line",
  Ellipse: "椭圆 Ellipse",
  BSplineCurve: "B样条曲线 BSpline",
  Hyperbola: "双曲线",
  Parabola: "抛物线",
};

const SURF_BAR_COLOR: Record<string, string> = {
  plane: "#94a3b8",
  cylinder: "#38bdf8",
  cone: "#22d3ee",
  sphere: "#34d399",
  torus: "#a78bfa",
  bspline: "#fbbf24",
  non_elementary: "#f97316",
  retained: "#f43f5e",
  other: "#cbd5e1",
};

export const QualityReportModal: React.FC<Props> = ({
  open,
  loading,
  report,
  error,
  onClose,
  onToast,
}) => {
  if (!open) return null;

  const handleExport = async (path: string | undefined, suffix: string, label: string) => {
    if (!path || !report) {
      onToast(`暂无可导出的 ${label}`);
      return;
    }
    try {
      const res = await exportLocalFile(path, `${report.part_name}${suffix}`);
      if (res.status === "saved") onToast(`✅ 已导出 ${label}：${res.path}`);
    } catch (e: any) {
      onToast(`导出 ${label} 失败: ${e?.message || e}`);
    }
  };

  const s = report?.summary;
  const gradeColor =
    report?.verdict_level === "green"
      ? "var(--green)"
      : report?.verdict_level === "amber"
      ? "var(--amber)"
      : "var(--red)";

  const hasFallback = Boolean(
    s && (s.demoted_regions > 0 || s.peeled_triangles > 0 || s.fallback_faces > 0)
  );

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-hd">
          <div style={{ display: "flex", alignItems: "center", gap: 10, minWidth: 0, flexWrap: "wrap" }}>
            {report && (
              <span
                className="grade-pill"
                style={{
                  borderColor: gradeColor,
                  color: gradeColor,
                  background: `color-mix(in srgb, ${gradeColor} 14%, transparent)`,
                }}
              >
                {report.grade}
              </span>
            )}
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 800, fontSize: 15 }}>
                📊 重建质量报告 {report ? `— ${report.part_name}` : ""}
              </div>
              {report && (
                <div className="muted" style={{ fontSize: 11.5, display: "flex", gap: 8, flexWrap: "wrap", marginTop: 2 }}>
                  <span>{report.verdict_label}</span>
                  <span>·</span>
                  <span>{report.mode}</span>
                  <span>·</span>
                  <span className="mono">{report.generated_at}</span>
                </div>
              )}
            </div>
          </div>

          <div style={{ display: "flex", gap: 6, flexShrink: 0, flexWrap: "wrap" }}>
            {report?.report_md_path && (
              <button
                className="green"
                onClick={() => handleExport(report.report_md_path, "_quality_report.md", "Markdown 质量报告")}
              >
                💾 导出 .md 报告
              </button>
            )}
            {report?.report_json_path && (
              <button
                onClick={() => handleExport(report.report_json_path, "_quality_report.json", "JSON 数据报告")}
              >
                📄 导出 JSON
              </button>
            )}
            <button onClick={onClose}>✕ 关闭</button>
          </div>
        </div>

        <div className="modal-body">
          {loading && <div className="muted" style={{ padding: 20, textAlign: "center" }}>⏳ 正在汇总重建质量指标...</div>}
          {!loading && error && (
            <div className="card" style={{ borderColor: "var(--red)", color: "var(--red)" }}>
              ❌ 获取质量报告失败：{error}
            </div>
          )}
          {!loading && report && s && (
            <>
              {/* 4 Headline KPI Tiles */}
              <div className="kpi-grid">
                <div className="kpi-tile">
                  <div className="kpi-label">网格压缩比 / STEP 面数</div>
                  <div className="kpi-val mono">
                    {s.step_faces} <span style={{ fontSize: 12, fontWeight: 600 }}>面</span>
                  </div>
                  <div className="muted" style={{ fontSize: 11 }}>
                    {s.stl_triangles.toLocaleString()} 三角 → <strong>{s.compression_ratio}×</strong> 压缩（S1 {s.seg_regions} 区）
                  </div>
                </div>

                <div className="kpi-tile">
                  <div className="kpi-label">STL ↔ STEP 双向最大偏差</div>
                  <div
                    className="kpi-val mono"
                    style={{
                      color:
                        s.verify_passed === true
                          ? "var(--green)"
                          : s.verify_passed === false
                          ? "var(--red)"
                          : "var(--accent)",
                    }}
                  >
                    {s.max_bidir_dev_mm >= 0 ? `${s.max_bidir_dev_mm.toFixed(5)} mm` : "未校验"}
                  </div>
                  <div className="muted" style={{ fontSize: 11 }}>
                    {s.verify_passed === true
                      ? "✅ OCCT 几何+拓扑验真通过"
                      : s.verify_passed === false
                      ? "❌ 未通过 Stage 3 验真"
                      : "仅完成 Stage 2，尚未跑 Stage 3"}
                  </div>
                </div>

                <div className="kpi-tile">
                  <div className="kpi-label">拓扑边数 &amp; 水密性</div>
                  <div className="kpi-val mono">
                    {s.step_edges.toLocaleString()} <span style={{ fontSize: 12, fontWeight: 600 }}>边</span>
                  </div>
                  <div className="muted" style={{ fontSize: 11 }}>
                    均 {s.avg_edges_per_face} 边/面 · 顶点 {s.step_vertices.toLocaleString()} · 自由边{" "}
                    <strong style={{ color: s.free_edges === 0 ? "var(--green)" : "var(--red)" }}>{s.free_edges}</strong>
                  </div>
                </div>

                <div className="kpi-tile">
                  <div className="kpi-label">解析面回退 &amp; 自由面</div>
                  <div
                    className="kpi-val"
                    style={{ color: hasFallback ? "var(--amber)" : "var(--green)", fontSize: 17 }}
                  >
                    {hasFallback ? `⚠️ ${s.fallback_faces || s.demoted_regions} 处回退` : "✅ 解析零回退"}
                  </div>
                  <div className="muted" style={{ fontSize: 11 }}>
                    降级 {s.demoted_regions} · 剥离 {s.peeled_triangles} · B样条 {s.bspline_faces} · 残余 {s.retained_triangles}
                  </div>
                </div>
              </div>

              {/* Diagnostics & Warnings */}
              <div className="card" style={{ marginBottom: 10 }}>
                <div className="card-hd">
                  <h3>🩺 自动诊断与告警</h3>
                  <span className="muted mono" style={{ fontSize: 11 }}>
                    总耗时 {(s.stage1_wall_sec + s.stage2_wall_sec + s.stage3_wall_sec).toFixed(2)}s（S1 {s.stage1_wall_sec}s / S2 {s.stage2_wall_sec}s / S3 {s.stage3_wall_sec}s）
                  </span>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                  {report.diagnostics.map((d, idx) => (
                    <div key={idx} className={`run-event-row lvl-${d.level === "error" ? "error" : d.level === "warn" ? "warn" : d.level === "success" ? "success" : "info"}`}>
                      <span>
                        {d.level === "success" ? "✅" : d.level === "warn" ? "⚠️" : d.level === "error" ? "❌" : "ℹ️"}
                      </span>
                      <span style={{ fontSize: 12 }}>{d.text}</span>
                    </div>
                  ))}
                  {report.fallback_warnings.map((w, idx) => (
                    <div key={`fw-${idx}`} className="run-event-row lvl-warn">
                      <span>⚠️</span>
                      <span className="mono" style={{ fontSize: 11.5 }}>{w}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Surface Breakdown + Edge/Tolerance/Volume Stats */}
              <div className="grid-2" style={{ marginBottom: 10 }}>
                <div className="card" style={{ marginBottom: 0 }}>
                  <div className="card-hd">
                    <h3>🎨 曲面类型构成</h3>
                  </div>
                  <table>
                    <thead>
                      <tr>
                        <th>曲面类型</th>
                        <th style={{ textAlign: "right" }}>面数</th>
                        <th style={{ textAlign: "right" }}>面积 (mm²)</th>
                        <th style={{ width: 95 }}>面积占比</th>
                      </tr>
                    </thead>
                    <tbody>
                      {report.surface_breakdown.map((row) => (
                        <tr key={row.key}>
                          <td>
                            <span className="swatch" style={{ background: SURF_BAR_COLOR[row.key] || "#94a3b8" }} />
                            {row.label}
                          </td>
                          <td className="mono" style={{ textAlign: "right", fontWeight: 700 }}>{row.count}</td>
                          <td className="mono muted" style={{ textAlign: "right" }}>{row.area_mm2}</td>
                          <td>
                            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                              <div className="bar-track" style={{ flex: 1 }}>
                                <div
                                  className="bar-fill"
                                  style={{
                                    width: `${Math.min(100, Math.max(0, row.area_pct))}%`,
                                    background: SURF_BAR_COLOR[row.key] || "var(--accent)",
                                  }}
                                />
                              </div>
                              <span className="mono muted" style={{ fontSize: 10.5, width: 34, textAlign: "right" }}>
                                {row.area_pct}%
                              </span>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="card" style={{ marginBottom: 0 }}>
                  <div className="card-hd">
                    <h3>📐 拓扑边构成、容差与体积守恒</h3>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 10 }}>
                    {Object.entries(report.edge_curve_counts)
                      .sort((a, b) => b[1] - a[1])
                      .map(([k, v]) => (
                        <span key={k} className={`badge ${k === "Circle" ? "green" : k === "BSplineCurve" ? "amber" : "blue"} mono`}>
                          {CURVE_CN[k] || k}: {v}
                        </span>
                      ))}
                  </div>
                  <div className="vp-kv-grid">
                    {s.exact_intersection_edges != null && (
                      <>
                        <span className="vp-kv-k">解析交线 / 折线边</span>
                        <span className="vp-kv-v">
                          精确解析交线 <strong>{s.exact_intersection_edges}</strong> · 离散折线 <strong>{s.chord_edges ?? "-"}</strong>
                        </span>
                      </>
                    )}
                    <span className="vp-kv-k">最大面容差</span>
                    <span className="vp-kv-v">{s.max_face_tol_mm} mm</span>
                    <span className="vp-kv-k">最大边容差</span>
                    <span className="vp-kv-v">{s.max_edge_tol_mm} mm</span>
                    <span className="vp-kv-k">最大点容差</span>
                    <span className="vp-kv-v">{s.max_vert_tol_mm} mm</span>
                    {s.volume_step_mm3 != null && (
                      <>
                        <span className="vp-kv-k">实体体积守恒</span>
                        <span className="vp-kv-v">
                          STEP {s.volume_step_mm3} vs STL {s.volume_stl_mm3} mm³（差异 {s.volume_diff_pct}%）
                        </span>
                      </>
                    )}
                    <span className="vp-kv-k">内部构建路径</span>
                    <span className="vp-kv-v">{report.path_used || "wave6_atomic_brep"}</span>
                  </div>
                </div>
              </div>

              {/* High-Edge-Count Hotspot Faces */}
              {report.high_edge_faces.length > 0 && (
                <div className="card" style={{ marginBottom: 10 }}>
                  <div className="card-hd">
                    <h3>🔎 高边数拓扑面热点（单面边数 ≥ 40）</h3>
                    <span className="muted" style={{ fontSize: 11 }}>
                      便于快速定位为什么 STEP 边数偏高（例如螺旋自由面交界处锯齿边）
                    </span>
                  </div>
                  <table>
                    <thead>
                      <tr>
                        <th>STEP 面</th>
                        <th>曲面类型</th>
                        <th style={{ textAlign: "right" }}>边数</th>
                        <th>来源 Stage 1 区</th>
                        <th>曲线构成</th>
                      </tr>
                    </thead>
                    <tbody>
                      {report.high_edge_faces.map((hf) => (
                        <tr key={hf.face_id}>
                          <td className="mono" style={{ fontWeight: 700 }}>Face #{hf.face_id}</td>
                          <td><span className="badge blue">{hf.surface_type}</span></td>
                          <td className="mono" style={{ textAlign: "right", fontWeight: 700, color: hf.n_edges >= 200 ? "var(--amber)" : "var(--fg)" }}>
                            {hf.n_edges}
                          </td>
                          <td className="mono">{hf.source_region_id != null ? `R#${hf.source_region_id}` : "-"}</td>
                          <td className="mono muted" style={{ fontSize: 11 }}>
                            {Object.entries(hf.edge_types).map(([k, v]) => `${k}:${v}`).join(" · ")}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Stage 1 + Stage 2 Operator Pipeline Execution Summary */}
              {(report.stage1_passes.length > 0 || report.stage2_passes.length > 0) && (
                <div className="card" style={{ marginBottom: 0 }}>
                  <div className="card-hd">
                    <h3>🧩 算子流水线执行摘要</h3>
                  </div>
                  <table>
                    <thead>
                      <tr>
                        <th>阶段</th>
                        <th>算子名称</th>
                        <th style={{ textAlign: "right" }}>生效/命中</th>
                        <th style={{ textAlign: "right" }}>回滚</th>
                        <th style={{ textAlign: "right" }}>耗时 (ms)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {report.stage1_passes.map((p, i) => (
                        <tr key={`s1-${i}`}>
                          <td><span className="badge blue">Stage 1</span></td>
                          <td className="mono">{p.name}</td>
                          <td className="mono" style={{ textAlign: "right" }}>{p.applied}</td>
                          <td className="mono muted" style={{ textAlign: "right" }}>{p.rolled_back}</td>
                          <td className="mono muted" style={{ textAlign: "right" }}>{p.wall_ms}</td>
                        </tr>
                      ))}
                      {report.stage2_passes.map((p, i) => (
                        <tr key={`s2-${i}`}>
                          <td><span className="badge purple">Stage 2</span></td>
                          <td className="mono">{p.name}</td>
                          <td className="mono" style={{ textAlign: "right" }}>{p.applied}</td>
                          <td className="mono muted" style={{ textAlign: "right" }}>{p.rolled_back}</td>
                          <td className="mono muted" style={{ textAlign: "right" }}>{p.wall_ms}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
