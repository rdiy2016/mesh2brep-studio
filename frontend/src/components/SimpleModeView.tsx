import React, { useEffect, useState } from "react";
import { exportLocalFile } from "../api";
import type { PartRecord, QualityReport, TimelineStep } from "../types";
import { PipelineTimelineBar } from "./PipelineTimelineBar";
import { Viewport3D } from "./Viewport3D";

interface Props {
  parts: PartRecord[];
  selectedPart: PartRecord | null;
  qualityReport: QualityReport | null;
  busy: boolean;
  allowBspline: boolean;
  onToggleAllowBspline: (val: boolean) => void;
  onSelectPart: (pid: string) => void;
  onDeletePart: (pid: string, name: string) => void;
  onUploadFiles: (files: FileList | File[]) => void;
  onGenerateSynthetic: () => void;
  onRunPipeline: (
    partId: string,
    stages: string[],
    reuseSegId?: string,
    disabledPasses?: string[]
  ) => Promise<void> | void;
  onOpenReport: (partId: string) => void;
  onToast: (msg: string) => void;
}

export const SimpleModeView: React.FC<Props> = ({
  parts,
  selectedPart,
  qualityReport,
  busy,
  allowBspline,
  onToggleAllowBspline,
  onSelectPart,
  onDeletePart,
  onUploadFiles,
  onGenerateSynthetic,
  onRunPipeline,
  onOpenReport,
  onToast,
}) => {
  // Default to Stage 0 (Source STL with visible triangle facets!) so user immediately sees the input mesh
  const [viewLayer, setViewLayer] = useState<"stl" | "seg" | "brep">("stl");
  const [activeTimelineStep, setActiveTimelineStep] = useState<TimelineStep | null>(null);
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    setActiveTimelineStep(null);
  }, [selectedPart?.part_id, selectedPart?.latest_brep?.node_id, selectedPart?.latest_seg?.node_id]);
  const [partQuery, setPartQuery] = useState("");
  const [partFilter, setPartFilter] = useState<"all" | "fail" | "stale" | "pending">("all");

  const filteredParts = parts.filter((p) => {
    if (partQuery.trim() && !p.display_name.toLowerCase().includes(partQuery.trim().toLowerCase())) return false;
    if (partFilter === "fail") return Boolean(p.latest_verify && !p.latest_verify.passed) || p.bottleneck.level === "red";
    if (partFilter === "stale") return Boolean(p.latest_brep?.stale || p.latest_verify?.stale);
    if (partFilter === "pending") {
      const vs = p.latest_verify?.visual_status || p.latest_brep?.visual_status || "pending";
      return vs === "pending";
    }
    return true;
  });

  const runAndFocus = async (
    partId: string,
    stages: string[],
    reuseSegId?: string,
    disabledPasses?: string[]
  ) => {
    setActiveTimelineStep(null);
    await onRunPipeline(partId, stages, reuseSegId, disabledPasses);
    if (stages.includes("brep")) setViewLayer("brep");
    else if (stages.includes("seg")) setViewLayer("seg");
  };

  const effectiveLayer: "stl" | "seg" | "brep" = (() => {
    if (!selectedPart) return "stl";
    if (activeTimelineStep) {
      return activeTimelineStep.view_mode === "brep_mesh" ? "brep" : "seg";
    }
    if (viewLayer === "brep" && selectedPart.latest_brep?.mesh_json_path) return "brep";
    if (viewLayer === "seg" && selectedPart.latest_seg?.mesh_json_path) return "seg";
    return "stl";
  })();

  const activeMeshPath = (() => {
    if (!selectedPart) return "";
    if (activeTimelineStep) {
      if (activeTimelineStep.view_mode === "brep_mesh") {
        return activeTimelineStep.mesh_path || selectedPart.latest_brep?.mesh_json_path || "";
      }
      return activeTimelineStep.mesh_path || selectedPart.latest_seg?.mesh_json_path || "";
    }
    if (effectiveLayer === "brep") return selectedPart.latest_brep!.mesh_json_path;
    if (effectiveLayer === "seg") return selectedPart.latest_seg!.mesh_json_path;
    return selectedPart.stl_mesh_json;
  })();

  const activeTitle = (() => {
    if (!selectedPart) return "";
    if (activeTimelineStep) return `🔬 算子显微镜 · ${activeTimelineStep.title}`;
    if (effectiveLayer === "brep" && selectedPart.latest_brep) return `Stage 2 重建 STEP · ${selectedPart.latest_brep.label}`;
    if (effectiveLayer === "seg" && selectedPart.latest_seg) return `Stage 1 分割着色 · ${selectedPart.latest_seg.label}`;
    return `Stage 0 原始 STL · ${selectedPart.display_name}`;
  })();

  const activeTimelinePath = String(
    selectedPart?.latest_brep?.metrics?.timeline_path ||
      selectedPart?.latest_seg?.metrics?.timeline_path ||
      ""
  );

  const activeStepPath = selectedPart?.latest_verify?.step_path || selectedPart?.latest_brep?.step_path || "";
  const activePngPath = selectedPart?.latest_brep?.preview_png || selectedPart?.latest_seg?.preview_png || selectedPart?.stl_preview_png || "";

  const handleExport = async (absPath: string, suggestedName: string, kindLabel: string) => {
    try {
      const res = await exportLocalFile(absPath, suggestedName);
      if (res.status === "saved") {
        onToast(`✅ 已导出 ${kindLabel}：${res.path}`);
      } else {
        onToast(`已取消导出 ${kindLabel}`);
      }
    } catch (e: any) {
      onToast(`导出 ${kindLabel} 失败: ${e?.message || e}`);
    }
  };

  return (
    <div className="workspace-split">
      {/* Left Column: Drag-Drop + Parts List + Controls */}
      <div className="workspace-sidebar">
        <div
          className={`drop-box ${dragOver ? "over" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            if (e.dataTransfer.files?.length) onUploadFiles(e.dataTransfer.files);
          }}
          onClick={() => {
            const inp = document.createElement("input");
            inp.type = "file";
            inp.multiple = true;
            inp.accept = ".stl,.step,.stp";
            inp.onchange = () => {
              if (inp.files?.length) onUploadFiles(inp.files);
            };
            inp.click();
          }}
        >
          <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 4 }}>📥 拖入 STL 零件或 STEP 模型</div>
          <div className="muted" style={{ fontSize: 11.5 }}>
            支持 <code>.stl</code> 纯解析重建、<code>.step</code> 拓扑点线面检视与四视图比对
          </div>
        </div>

        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-hd">
            <h3>📂 零件列表 ({filteredParts.length}/{parts.length})</h3>
            <button onClick={onGenerateSynthetic} disabled={busy} style={{ padding: "3px 7px", fontSize: 11 }} title="按需手动生成 3 件零版权合成机械测试 STL（默认不自动加载）">
              ✨ 加载示例件
            </button>
          </div>
          {parts.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 5, marginBottom: 7 }}>
              <input
                type="text"
                value={partQuery}
                onChange={(e) => setPartQuery(e.target.value)}
                placeholder="🔍 搜索零件名..."
                style={{ width: "100%", padding: "4px 8px", fontSize: 11.5 }}
              />
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                {(
                  [
                    ["all", "全部"],
                    ["fail", "失败/打回"],
                    ["stale", "STALE"],
                    ["pending", "待认证"],
                  ] as const
                ).map(([k, lbl]) => (
                  <button
                    key={k}
                    className={partFilter === k ? "primary" : ""}
                    style={{ padding: "2px 7px", fontSize: 11 }}
                    onClick={() => setPartFilter(k)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
          )}
          <div style={{ maxHeight: 220, overflowY: "auto" }}>
            {filteredParts.length === 0 ? (
              <div className="muted" style={{ fontSize: 12 }}>
                {parts.length === 0 ? (
                  <>
                    暂无零件。直接拖入任意 <code>.stl</code> 零件开始重建（默认不预加载示例文件，需要时可点右上角「加载示例件」）。
                  </>
                ) : (
                  "没有匹配当前筛选条件的零件"
                )}
              </div>
            ) : (
              filteredParts.map((p) => (
                <div
                  key={p.part_id}
                  role="button"
                  tabIndex={0}
                  className={`part-item ${selectedPart?.part_id === p.part_id ? "active" : ""}`}
                  onClick={() => onSelectPart(p.part_id)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") onSelectPart(p.part_id);
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", width: "100%", alignItems: "center", gap: 5, minWidth: 0 }}>
                    <strong className="mono" style={{ fontSize: 12, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", minWidth: 0, flex: 1 }}>
                      {p.display_name}
                    </strong>
                    <span className={`badge ${p.bottleneck.level}`} style={{ flexShrink: 0 }}>
                      {p.triangle_count.toLocaleString()} tris
                    </span>
                    <button
                      type="button"
                      disabled={busy}
                      title={`移除零件 ${p.display_name}`}
                      style={{ padding: "1px 5px", fontSize: 10.5, flexShrink: 0, borderColor: "transparent", background: "transparent", color: "var(--muted)" }}
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeletePart(p.part_id, p.display_name);
                      }}
                    >
                      ✕
                    </button>
                  </div>
                  <div className="muted" style={{ fontSize: 11, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {p.bottleneck.label}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-hd">
            <h3>⚡ 三阶段手动重建控制台</h3>
          </div>
          <label className={`opt-toggle-box ${allowBspline ? "active" : ""}`} style={{ marginBottom: 8 }}>
            <input
              type="checkbox"
              checked={allowBspline}
              disabled={busy}
              onChange={(e) => onToggleAllowBspline(e.target.checked)}
              style={{ marginTop: 2, accentColor: "var(--amber)" }}
            />
            <div style={{ minWidth: 0 }}>
              <div style={{ fontWeight: 700, fontSize: 12 }}>
                🎨 允许非初等曲面 B 样条拟合
                <span className={`badge ${allowBspline ? "amber" : ""}`} style={{ marginLeft: 5, fontSize: 10 }}>
                  {allowBspline ? "已开启" : "默认关闭"}
                </span>
              </div>
              <div className="muted" style={{ fontSize: 10.5, marginTop: 2 }}>
                {allowBspline
                  ? "对螺旋齿/自由曲面自动拟合光滑 B-Spline 曲面，显著消除碎面并放行验证"
                  : "当前严格纯解析零样条（仅平面/圆柱/圆锥/球/环面）"}
              </div>
            </div>
          </label>
          {selectedPart ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
              <button
                className="primary"
                disabled={busy}
                style={{ justifyContent: "center" }}
                onClick={() => runAndFocus(selectedPart.part_id, ["seg", "brep", "verify"])}
              >
                🚀 全流程重建（Stage 1 分割 → 2 重建 → 3 验证）
              </button>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                <button disabled={busy} onClick={() => runAndFocus(selectedPart.part_id, ["seg"])}>
                  ① 仅跑分割
                </button>
                <button
                  disabled={busy || !selectedPart.latest_seg}
                  title="复用已缓存的 Stage 1 分割快照，省掉重复分割时间！"
                  onClick={() =>
                    runAndFocus(selectedPart.part_id, ["brep", "verify"], selectedPart.latest_seg?.node_id)
                  }
                >
                  ②③ 复用分割重跑
                </button>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginTop: 4 }}>
                <button
                  className="green"
                  disabled={!activeStepPath}
                  onClick={() =>
                    handleExport(
                      activeStepPath,
                      `${selectedPart.display_name}.step`,
                      "STEP 模型"
                    )
                  }
                >
                  💾 导出 STEP
                </button>
                <button
                  disabled={!activePngPath}
                  onClick={() =>
                    handleExport(
                      activePngPath,
                      `${selectedPart.display_name}_4view.png`,
                      "四视图截图"
                    )
                  }
                >
                  📸 导出四视图
                </button>
              </div>
              <button
                className="purple"
                disabled={!selectedPart.latest_brep}
                style={{ justifyContent: "center" }}
                onClick={() => onOpenReport(selectedPart.part_id)}
              >
                📊 查看自动重建质量报告{qualityReport && qualityReport.part_id === selectedPart.part_id ? `（评级 ${qualityReport.grade}）` : ""}
              </button>
            </div>
          ) : (
            <div className="muted" style={{ fontSize: 12 }}>先选中或拖入一个零件</div>
          )}
        </div>
      </div>

      {/* Right Column: Interactive 3D Viewport + Stage Switcher */}
      <div className="workspace-main">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6, flexShrink: 0 }}>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button
              className={!activeTimelineStep && effectiveLayer === "stl" ? "primary" : ""}
              onClick={() => {
                setActiveTimelineStep(null);
                setViewLayer("stl");
              }}
            >
              Stage 0 · 原始 STL
            </button>
            <button
              className={!activeTimelineStep && effectiveLayer === "seg" ? "primary" : ""}
              disabled={!selectedPart?.latest_seg}
              onClick={() => {
                setActiveTimelineStep(null);
                setViewLayer("seg");
              }}
            >
              Stage 1 · 分割着色 {selectedPart?.latest_seg ? `(残留 ${selectedPart.latest_seg.metrics.retained_triangles ?? "-"})` : ""}
            </button>
            <button
              className={!activeTimelineStep && effectiveLayer === "brep" ? "primary" : ""}
              disabled={!selectedPart?.latest_brep}
              onClick={() => {
                setActiveTimelineStep(null);
                setViewLayer("brep");
              }}
            >
              Stage 2 · 重建 STEP {selectedPart?.latest_brep ? `(面 ${selectedPart.latest_brep.metrics.faces ?? selectedPart.latest_brep.metrics.face_count ?? "-"})` : ""}
            </button>
          </div>

          {(selectedPart?.latest_verify || selectedPart?.latest_brep) && (() => {
            const ver = selectedPart.latest_verify;
            const brep = selectedPart.latest_brep;
            const vis = ver?.visual_status || brep?.visual_status || "pending";
            const fbWarns: string[] = Array.isArray(brep?.metrics?.fallback_warnings) ? brep!.metrics.fallback_warnings : [];
            const fbCount = Number(brep?.metrics?.fallback_face_count ?? 0);
            const peeledTris = Number(brep?.metrics?.peeled_triangles ?? 0);
            const demotedRegs = Number(brep?.metrics?.demoted_regions ?? 0);
            const hasFallback = fbWarns.length > 0 || fbCount > 0 || peeledTris > 0 || demotedRegs > 0;
            return (
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {ver ? (
                  <>
                    <span className={`badge ${ver.passed ? "green" : "red"}`}>
                      {ver.passed ? "✅ OCCT 验证通过" : "❌ 验证未通过"}
                    </span>
                    {ver.metrics.max_bidir_dev_mm >= 0 && (
                      <span className="badge blue mono">dev={ver.metrics.max_bidir_dev_mm}mm</span>
                    )}
                  </>
                ) : (
                  <span className="badge blue">📦 外部导入 STEP（待验证）</span>
                )}
                {hasFallback && (
                  <span
                    className="badge amber"
                    title={fbWarns.length > 0 ? fbWarns.join("\n") : `整区降级=${demotedRegs}, 局部回退三角=${peeledTris}, 回退碎面=${fbCount}`}
                  >
                    ⚠️ 含 {fbWarns.length || demotedRegs || fbCount} 处回退曲面
                  </span>
                )}
                <span className={`badge ${vis === "certified" ? "green" : vis.startsWith("rejected") ? "red" : "amber"}`}>
                  {vis === "certified" ? "👁️ 已视觉认证" : vis.startsWith("rejected") ? "❌ 人工已打回" : "⏳ 待视觉认证"}
                </span>
                {brep && (
                  <button
                    className="purple"
                    style={{ padding: "2px 8px", fontSize: 11 }}
                    onClick={() => onOpenReport(selectedPart.part_id)}
                    title="查看本次重建的自动质量报告（支持一键导出 Markdown / JSON）"
                  >
                    📊 {qualityReport && qualityReport.part_id === selectedPart.part_id ? `评级 ${qualityReport.grade} · 质量报告` : "质量报告"}
                  </button>
                )}
              </div>
            );
          })()}
        </div>

        {/* Inline Auto-Generated Quality Summary Strip (visible immediately after Stage 2/3!) */}
        {selectedPart &&
          qualityReport &&
          qualityReport.part_id === selectedPart.part_id &&
          selectedPart.latest_brep && (
            <div className={`quality-strip lvl-${qualityReport.verdict_level}`}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0, flexWrap: "wrap", flex: 1 }}>
                <span className={`badge ${qualityReport.verdict_level === "green" ? "green" : qualityReport.verdict_level === "amber" ? "amber" : "red"}`} style={{ fontWeight: 800 }}>
                  评级 {qualityReport.grade}
                </span>
                <span style={{ fontWeight: 700, fontSize: 12 }}>{qualityReport.verdict_label}</span>
                <span className="muted mono" style={{ fontSize: 11 }}>
                  {qualityReport.summary.step_faces} 面 ({qualityReport.summary.compression_ratio}×) ·{" "}
                  {qualityReport.summary.step_edges.toLocaleString()} 边 ·{" "}
                  {qualityReport.summary.max_bidir_dev_mm >= 0
                    ? `偏差 ${qualityReport.summary.max_bidir_dev_mm.toFixed(4)}mm`
                    : "待验真"}{" "}
                  · 自由边 {qualityReport.summary.free_edges}
                </span>
              </div>
              <div style={{ display: "flex", gap: 5, flexShrink: 0 }}>
                <button
                  className="primary"
                  style={{ padding: "2px 8px", fontSize: 11 }}
                  onClick={() => onOpenReport(selectedPart.part_id)}
                >
                  📊 完整报告
                </button>
                {qualityReport.report_md_path && (
                  <button
                    style={{ padding: "2px 8px", fontSize: 11 }}
                    onClick={() =>
                      handleExport(
                        qualityReport.report_md_path!,
                        `${selectedPart.display_name}_quality_report.md`,
                        "Markdown 质量报告"
                      )
                    }
                  >
                    💾 导出 .md
                  </button>
                )}
              </div>
            </div>
          )}

        {effectiveLayer === "brep" && selectedPart?.latest_brep && (() => {
          const m = selectedPart.latest_brep!.metrics || {};
          const fbWarns: string[] = Array.isArray(m.fallback_warnings) ? m.fallback_warnings : [];
          const fbFaces = Number(m.fallback_face_count ?? 0);
          const peeled = Number(m.peeled_triangles ?? 0);
          const demoted = Number(m.demoted_regions ?? 0);
          if (fbWarns.length === 0 && fbFaces === 0 && peeled === 0 && demoted === 0) return null;
          return (
            <div
              style={{
                flexShrink: 0,
                background: "rgba(245,158,11,.12)",
                border: "1px solid rgba(245,158,11,.55)",
                borderRadius: 8,
                padding: "6px 10px",
                fontSize: 11.5,
                display: "flex",
                flexDirection: "column",
                gap: 3,
              }}
            >
              <div style={{ fontWeight: 700, color: "var(--amber)" }}>
                ⚠️ 回退曲面警告：整区降级 {demoted} 个 · 局部剥离回退 {peeled} 片三角（对应 {fbFaces} 个标红碎面，已禁止转成 B 样条）
              </div>
              {fbWarns.length > 0 && (
                <div className="muted mono" style={{ fontSize: 10.5, maxHeight: 54, overflowY: "auto" }}>
                  {fbWarns.map((w, idx) => (
                    <div key={idx}>• {w}</div>
                  ))}
                </div>
              )}
            </div>
          );
        })()}

        {selectedPart && activeTimelinePath && (
          <PipelineTimelineBar
            partId={selectedPart.part_id}
            timelinePath={activeTimelinePath}
            busy={busy}
            activeStepId={activeTimelineStep?.step_id || null}
            onSelectStep={(st) => setActiveTimelineStep(st)}
            onRerunWithDisabledPasses={(disabled) =>
              runAndFocus(selectedPart.part_id, ["seg", "brep", "verify"], undefined, disabled)
            }
          />
        )}

        <div style={{ flex: 1, minHeight: 0 }}>
          <Viewport3D
            meshPath={activeMeshPath}
            title={activeTitle}
            layer={effectiveLayer}
            stlTriangleCount={selectedPart?.triangle_count}
            brepFaceCount={selectedPart?.latest_brep?.metrics?.faces ?? selectedPart?.latest_brep?.metrics?.face_count}
            brepSurfaceCounts={selectedPart?.latest_brep?.metrics?.surface_counts}
            faceTypesOverride={
              activeTimelineStep && activeTimelineStep.view_mode === "seg_labels"
                ? activeTimelineStep.face_labels || null
                : null
            }
            overrideSurfaceCounts={
              activeTimelineStep && activeTimelineStep.view_mode === "seg_labels"
                ? activeTimelineStep.counts || null
                : null
            }
          />
        </div>
      </div>
    </div>
  );
};
