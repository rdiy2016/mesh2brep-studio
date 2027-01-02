import React, { useEffect, useMemo, useState } from "react";
import { fileUrl } from "../api";
import { SURFACE_COLORS, type PipelineTimelinePayload, type TimelineStep } from "../types";

interface Props {
  partId: string;
  timelinePath: string;
  busy: boolean;
  activeStepId: string | null;
  onSelectStep: (step: TimelineStep | null) => void;
  onRerunWithDisabledPasses: (disabledPasses: string[]) => Promise<void> | void;
}

const KEY_TO_HEX: Record<string, string> = Object.fromEntries(
  Object.values(SURFACE_COLORS).map((v) => [v.key, v.hex])
);

const KEY_TO_SHORT: Record<string, string> = {
  plane: "平面",
  cylinder: "圆柱",
  cone: "圆锥",
  sphere: "球面",
  torus: "环面",
  non_elementary: "非初等原网格",
  retained: "残余/降级",
  bspline: "B样条",
  other: "待分解",
};

const CORE_TOGGLE_PASSES: Array<{ name: string; label: string; stage: "Stage 1" | "Stage 2" }> = [
  { name: "seg_helical_thread_bypass", label: "螺旋螺纹整区旁路", stage: "Stage 1" },
  { name: "seg_smooth_cc_completeness", label: "光滑区完整性门禁 (All-or-Nothing)", stage: "Stage 1" },
  { name: "seg_heuristic_normal_denoise", label: "法向保边去噪", stage: "Stage 1" },
  { name: "pass_diffglobfit_lbfgs", label: "DiffGlobFit 参数精修", stage: "Stage 2" },
  { name: "pass_globfit_regularizer", label: "GlobFit 全局约束正则化", stage: "Stage 2" },
  { name: "w26_merge_coaxial_cylinders", label: "同轴圆柱合体 (W26)", stage: "Stage 2" },
  { name: "w25_circumcircle_snap", label: "外接圆半径锚定 (W25)", stage: "Stage 2" },
  { name: "w26_preserve_non_elementary", label: "非初等原网格禁拼合保护 (W26)", stage: "Stage 2" },
  { name: "pass_periodic_surface_unify", label: "周期曲面无缝闭环", stage: "Stage 2" },
  { name: "planar_compaction_v2", label: "残余平面压实 v2", stage: "Stage 2" },
];

export const PipelineTimelineBar: React.FC<Props> = ({
  partId,
  timelinePath,
  busy,
  activeStepId,
  onSelectStep,
  onRerunWithDisabledPasses,
}) => {
  const [timeline, setTimeline] = useState<PipelineTimelinePayload | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [abDrawerOpen, setAbDrawerOpen] = useState(false);
  const [disabledSet, setDisabledSet] = useState<Set<string>>(new Set());

  useEffect(() => {
    if (!timelinePath) {
      setTimeline(null);
      return;
    }
    let alive = true;
    fetch(fileUrl(timelinePath))
      .then((r) => (r.ok ? r.json() : null))
      .then((data: PipelineTimelinePayload | null) => {
        if (!alive) return;
        setTimeline(data);
        setDisabledSet(new Set(data?.disabled_passes || []));
      })
      .catch(() => {
        if (alive) setTimeline(null);
      });
    return () => {
      alive = false;
    };
  }, [timelinePath, partId]);

  const activeStep = useMemo(() => {
    if (!timeline || !activeStepId) return null;
    return timeline.steps.find((s) => s.step_id === activeStepId) || null;
  }, [timeline, activeStepId]);

  const passMap = useMemo(() => {
    const m = new Map<string, NonNullable<PipelineTimelinePayload["passes"]>[number]>();
    for (const p of timeline?.passes || []) {
      if (p.pass_name) m.set(p.pass_name, p);
    }
    return m;
  }, [timeline]);

  if (!timeline || !timeline.steps || timeline.steps.length === 0) return null;

  const togglePass = (name: string) => {
    setDisabledSet((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  };

  return (
    <div
      style={{
        flexShrink: 0,
        background: "var(--panel)",
        border: `1px solid ${activeStep ? "var(--accent)" : "var(--border)"}`,
        borderRadius: 8,
        padding: "6px 10px",
        fontSize: 11.5,
        display: "flex",
        flexDirection: "column",
        gap: 6,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <button
            className={expanded || activeStep ? "primary" : ""}
            style={{ padding: "2px 8px", fontSize: 11 }}
            onClick={() => setExpanded((v) => !v)}
          >
            🔬 算子显微镜 ({timeline.steps.length} 步){expanded ? " ▾" : " ▸"}
          </button>
          {activeStep ? (
            <>
              <span className="badge blue mono">{activeStep.title}</span>
              <span className="muted" style={{ fontSize: 11 }}>
                {activeStep.summary}
              </span>
              <button
                style={{ padding: "1px 7px", fontSize: 10.5 }}
                onClick={() => onSelectStep(null)}
              >
                ✕ 退出回放
              </button>
            </>
          ) : (
            <span className="muted" style={{ fontSize: 11 }}>
              点击展开，即可在 3D 视口逐算子回放中间态，或开关单个算子 A/B 重跑对比
            </span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {disabledSet.size > 0 && (
            <span className="badge amber mono">已禁用 {disabledSet.size} 个算子</span>
          )}
          <button
            className={abDrawerOpen ? "purple" : ""}
            style={{ padding: "2px 8px", fontSize: 11 }}
            onClick={() => {
              setExpanded(true);
              setAbDrawerOpen((v) => !v);
            }}
          >
            ⚙️ 算子开关 A/B 对照
          </button>
        </div>
      </div>

      {expanded && (
        <>
          {/* Clickable Milestone Timeline Stepper */}
          <div style={{ display: "flex", gap: 5, flexWrap: "wrap", alignItems: "center" }}>
            {timeline.steps.map((st, idx) => {
              const isSel = activeStepId === st.step_id;
              return (
                <React.Fragment key={st.step_id}>
                  <button
                    className={isSel ? "primary" : ""}
                    style={{
                      padding: "3px 8px",
                      fontSize: 11,
                      borderColor: isSel ? "var(--accent)" : undefined,
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 4,
                    }}
                    title={`${st.summary} (${st.wall_ms} ms)`}
                    onClick={() => onSelectStep(isSel ? null : st)}
                  >
                    <span>{st.title}</span>
                    {st.rolled_back > 0 && (
                      <span className="badge amber mono" style={{ fontSize: 9.5, padding: "0 4px" }}>
                        撤{st.rolled_back}
                      </span>
                    )}
                  </button>
                  {idx < timeline.steps.length - 1 && <span className="muted">→</span>}
                </React.Fragment>
              );
            })}
          </div>

          {/* Active Step Surface Breakdown */}
          {activeStep && activeStep.counts && Object.keys(activeStep.counts).length > 0 && (
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center", fontSize: 11 }}>
              <span className="muted">当前快照分布：</span>
              {Object.entries(activeStep.counts).map(([k, v]) => {
                if (!v) return null;
                const keyLow = k.toLowerCase();
                return (
                  <span key={k} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <span className="swatch" style={{ background: KEY_TO_HEX[keyLow] || "#94a3b8", marginRight: 0 }} />
                    <span>{KEY_TO_SHORT[keyLow] || k}:</span>
                    <strong className="mono">{Number(v).toLocaleString()}</strong>
                  </span>
                );
              })}
              {activeStep.wall_ms > 0 && (
                <span className="muted mono" style={{ marginLeft: "auto" }}>
                  耗时 {activeStep.wall_ms >= 1000 ? `${(activeStep.wall_ms / 1000).toFixed(2)}s` : `${activeStep.wall_ms.toFixed(1)}ms`}
                </span>
              )}
            </div>
          )}

          {/* Collapsible Operator Toggle A/B Comparison Drawer */}
          {abDrawerOpen && (
            <div
              style={{
                borderTop: "1px solid var(--border)",
                paddingTop: 6,
                display: "flex",
                flexDirection: "column",
                gap: 6,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                <span style={{ fontWeight: 600 }}>
                  勾选/取消单个算子，然后重跑对比（遵循 <span className="mono">OPERATOR_ARCHITECTURE_SPEC</span> 消融契约）：
                </span>
                <div style={{ display: "flex", gap: 6 }}>
                  {disabledSet.size > 0 && (
                    <button style={{ padding: "2px 8px", fontSize: 11 }} onClick={() => setDisabledSet(new Set())}>
                      恢复全部默认开启
                    </button>
                  )}
                  <button
                    className="primary"
                    style={{ padding: "2px 10px", fontSize: 11 }}
                    disabled={busy}
                    onClick={() => onRerunWithDisabledPasses(Array.from(disabledSet))}
                  >
                    {busy ? "⏳ 运行中..." : "🚀 按当前算子开关重跑对比"}
                  </button>
                </div>
              </div>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fill, minmax(230px, 1fr))",
                  gap: 4,
                }}
              >
                {CORE_TOGGLE_PASSES.map((op) => {
                  const enabled = !disabledSet.has(op.name);
                  const rec = passMap.get(op.name);
                  return (
                    <label
                      key={op.name}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 6,
                        padding: "3px 6px",
                        borderRadius: 6,
                        border: `1px solid ${enabled ? "var(--border)" : "rgba(245,158,11,.55)"}`,
                        background: enabled ? "transparent" : "rgba(245,158,11,.08)",
                        cursor: "pointer",
                        fontSize: 11,
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={enabled}
                        onChange={() => togglePass(op.name)}
                      />
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                          <span style={{ fontWeight: 600, opacity: enabled ? 1 : 0.65 }}>{op.label}</span>
                          <span className="badge mono" style={{ fontSize: 9.5, padding: "0 4px" }}>
                            {op.stage}
                          </span>
                        </div>
                        <div className="muted mono" style={{ fontSize: 10, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {op.name}
                          {rec ? ` · app=${rec.applied ?? 0} · ${rec.wall_ms ?? 0}ms` : ""}
                        </div>
                      </div>
                    </label>
                  );
                })}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
