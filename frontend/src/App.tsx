import React, { useCallback, useEffect, useRef, useState } from "react";
import { api, initEngineBase, restartLocalEngine } from "./api";
import { AiDebugPanel } from "./components/AiDebugPanel";
import { CockpitMatrix } from "./components/CockpitMatrix";
import { FactGraphView } from "./components/FactGraphView";
import { OperatorManagerModal } from "./components/OperatorManagerModal";
import { QualityReportModal } from "./components/QualityReportModal";
import { RunStatusPanel } from "./components/RunStatusPanel";
import { SimpleModeView } from "./components/SimpleModeView";
import { VisualCompare } from "./components/VisualCompare";
import type { ActivityEvent, FactNode, HealthInfo, JobInfo, OperatorPack, PartRecord, QualityReport, VisualTicket } from "./types";

export default function App() {
  const [mode, setMode] = useState<"simple" | "cockpit">("simple");
  const [cockpitTab, setCockpitTab] = useState<"matrix" | "compare" | "graph" | "ai">("matrix");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [parts, setParts] = useState<PartRecord[]>([]);
  const [selectedPartId, setSelectedPartId] = useState<string>("");
  const [partNodes, setPartNodes] = useState<FactNode[]>([]);
  const [tickets, setTickets] = useState<VisualTicket[]>([]);
  const [busy, setBusy] = useState(false);
  const [toastMsg, setToastMsg] = useState("");
  const [globalDrag, setGlobalDrag] = useState(false);

  // Optional Freeform B-Spline Surface Fitting Toggle (default OFF = strict pure-analytic zero-spline)
  const [allowBspline, setAllowBspline] = useState<boolean>(false);

  // Structured Run Status, Progress Bar & Collapsible Run Info Drawer
  const [activeJob, setActiveJob] = useState<JobInfo | null>(null);
  const [lastJob, setLastJob] = useState<JobInfo | null>(null);
  const [runEvents, setRunEvents] = useState<ActivityEvent[]>([]);
  const [logDrawerOpen, setLogDrawerOpen] = useState<boolean>(false);
  const pendingJobResolveRef = useRef<((ok: boolean) => void) | null>(null);
  const activeJobIdRef = useRef<string>("");

  // Auto-Generated Reconstruction Quality Report State
  const [qualityReport, setQualityReport] = useState<QualityReport | null>(null);
  const [reportModalOpen, setReportModalOpen] = useState<boolean>(false);
  const [reportLoading, setReportLoading] = useState<boolean>(false);
  const [reportError, setReportError] = useState<string>("");

  // Offline Hot-Pluggable Operator Packs & Engine-Only Restart State
  const [operators, setOperators] = useState<OperatorPack[]>([]);
  const [operatorModalOpen, setOperatorModalOpen] = useState<boolean>(false);
  const [restartingEngine, setRestartingEngine] = useState<boolean>(false);

  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      return localStorage.getItem("mesh2brep_theme") === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("mesh2brep_theme", theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const toast = useCallback((msg: string) => {
    setToastMsg(msg);
    setTimeout(() => setToastMsg((cur) => (cur === msg ? "" : cur)), 3800);
  }, []);

  const syncJobsOnce = useCallback(async () => {
    try {
      const snap = await api.getJobStatus(0);
      setActiveJob(snap.active_job);
      setLastJob(snap.last_job);
      setRunEvents(snap.events || []);
      return snap;
    } catch {
      return null;
    }
  }, []);

  const refreshAll = useCallback(
    async (preferPartId?: string) => {
      try {
        const [h, pRes, tRes, opRes, jSnap] = await Promise.all([
          api.health(),
          api.listParts(),
          api.listTickets(),
          api.listOperators().catch(() => ({ operators: [], reload_generation: 1, active_fingerprint: "builtin" })),
          api.getJobStatus(0).catch(() => null),
        ]);
        setHealth(h);
        setParts(pRes.parts);
        setTickets(tRes.tickets);
        setOperators(opRes.operators || []);
        if (jSnap) {
          setActiveJob(jSnap.active_job);
          setLastJob(jSnap.last_job);
          setRunEvents(jSnap.events || []);
        }
        const existsCur = pRes.parts.some((p) => p.part_id === selectedPartId);
        const nextPid =
          preferPartId && pRes.parts.some((p) => p.part_id === preferPartId)
            ? preferPartId
            : existsCur
            ? selectedPartId
            : pRes.parts[0]?.part_id || "";
        if (nextPid !== selectedPartId) setSelectedPartId(nextPid);
        if (nextPid) {
          const fg = await api.getFactGraph(nextPid);
          setPartNodes(fg.nodes);
          const nextPart = pRes.parts.find((p) => p.part_id === nextPid);
          if (nextPart?.latest_brep) {
            api
              .getQualityReport(nextPid)
              .then((qr) => setQualityReport(qr))
              .catch(() => setQualityReport(null));
          } else {
            setQualityReport(null);
          }
        } else {
          setPartNodes([]);
          setQualityReport(null);
        }
      } catch (e: any) {
        toast("连接本地离线引擎失败: " + (e.message || e));
      }
    },
    [selectedPartId, toast]
  );

  useEffect(() => {
    initEngineBase().then(() => refreshAll());
  }, []);

  useEffect(() => {
    if (!selectedPartId) {
      setPartNodes([]);
      setQualityReport(null);
      return;
    }
    api.getFactGraph(selectedPartId).then((fg) => setPartNodes(fg.nodes)).catch(() => {});
    const sp = parts.find((p) => p.part_id === selectedPartId);
    if (sp?.latest_brep) {
      api
        .getQualityReport(selectedPartId)
        .then((qr) => setQualityReport(qr))
        .catch(() => setQualityReport(null));
    } else {
      setQualityReport(null);
    }
  }, [selectedPartId, parts]);

  const handleOpenReport = useCallback(async (partId: string) => {
    setReportModalOpen(true);
    setReportLoading(true);
    setReportError("");
    try {
      const qr = await api.getQualityReport(partId);
      setQualityReport(qr);
    } catch (e: any) {
      setReportError(e?.message || String(e));
    } finally {
      setReportLoading(false);
    }
  }, []);

  // Smooth live progress polling ONLY while a backend reconstruction job is running
  useEffect(() => {
    if (!activeJob || activeJob.status !== "running") return;
    const jid = activeJob.job_id;
    activeJobIdRef.current = jid;
    const timer = window.setInterval(async () => {
      const snap = await syncJobsOnce();
      if (!snap) return;
      if (!snap.active_job) {
        window.clearInterval(timer);
        setBusy(false);
        const fin = snap.last_job;
        if (fin && fin.job_id === jid) {
          if (fin.status === "done") {
            toast(`✅ ${fin.message}${fin.detail ? `（${fin.detail}）` : ""}`);
            await refreshAll(fin.part_id);
            pendingJobResolveRef.current?.(true);
          } else {
            toast(`❌ ${fin.message}: ${fin.error || "未知异常"}`);
            setLogDrawerOpen(true);
            await refreshAll(fin.part_id);
            pendingJobResolveRef.current?.(false);
          }
          pendingJobResolveRef.current = null;
        }
      }
    }, 450);
    return () => window.clearInterval(timer);
  }, [activeJob?.job_id, activeJob?.status, syncJobsOnce, refreshAll, toast]);

  const handleUploadFiles = async (files: FileList | File[]) => {
    const arr = Array.from(files);
    if (!arr.length) return;
    setBusy(true);
    let lastPid = selectedPartId;
    try {
      for (const f of arr) {
        const lower = f.name.toLowerCase();
        if (lower.endsWith(".py") || lower.endsWith(".oppack.zip") || lower.endsWith(".zip")) {
          const res = await api.uploadFile(f, "operator");
          const op = res.operator;
          toast(`⚛️ 已导入并即时热加载算子包：${op?.display_name || f.name}（无需重启软件）`);
          setOperatorModalOpen(true);
        } else if (lower.endsWith(".step") || lower.endsWith(".stp")) {
          if (!lastPid) {
            toast("导入 .step 前请先拖入或选中对应的源 .stl 零件！");
          } else {
            await api.uploadFile(f, "step", { part_id: lastPid, label: f.name });
            toast(`📦 已导入 STEP 并生成四视图快照：${f.name}`);
          }
        } else if (lower.endsWith(".stl")) {
          const res = await api.uploadFile(f, "stl");
          lastPid = res.part.part_id;
          toast(`📥 已导入 STL：${res.part.display_name} (${res.part.triangle_count.toLocaleString()} tris)`);
        } else {
          toast(`跳过不支持的文件格式（支持 .stl / .step / .py / .oppack.zip）：${f.name}`);
        }
      }
      await refreshAll(lastPid);
    } catch (e: any) {
      toast("导入失败: " + (e.message || e));
    } finally {
      setBusy(false);
    }
  };

  const handleGenerateSynthetic = async () => {
    setBusy(true);
    try {
      const res = await api.generateSynthetic();
      toast(`✨ 已手动载入 ${res.parts.length} 件零版权开源测试示例 STL！`);
      await refreshAll(res.parts[0]?.part_id);
    } catch (e: any) {
      toast("生成失败: " + (e.message || e));
    } finally {
      setBusy(false);
    }
  };

  const handleDeletePart = async (partId: string, displayName: string) => {
    setBusy(true);
    try {
      await api.deletePart(partId);
      toast(`🗑️ 已移除零件：${displayName}`);
      await refreshAll(selectedPartId === partId ? "" : selectedPartId);
    } catch (e: any) {
      toast("移除零件失败: " + (e.message || e));
    } finally {
      setBusy(false);
    }
  };

  const handleRunPipeline = async (
    partId: string,
    stages: string[],
    reuseSegId?: string,
    disabledPasses?: string[]
  ) => {
    setBusy(true);
    try {
      const job = await api.startJob({
        part_id: partId,
        stages,
        parent_seg_id: reuseSegId || "",
        options: {
          allow_bspline_freeform: allowBspline,
          ...(disabledPasses && disabledPasses.length > 0 ? { disabled_passes: disabledPasses } : {}),
        },
      });
      await syncJobsOnce();
      await new Promise<boolean>((resolve) => {
        pendingJobResolveRef.current = resolve;
      });
      void job;
    } catch (e: any) {
      setBusy(false);
      toast("启动任务失败: " + (e.message || e));
    }
  };

  const handleRestartEngine = async () => {
    if (activeJob?.status === "running") {
      toast("⚠️ 当前有重建任务正在运行，请等待完成后再重启引擎");
      return;
    }
    setRestartingEngine(true);
    try {
      const res = await restartLocalEngine();
      await refreshAll(selectedPartId);
      toast(`⚡ ${res.detail}`);
    } catch (e: any) {
      toast("重启引擎失败: " + (e?.message || e));
    } finally {
      setRestartingEngine(false);
    }
  };

  const selectedPart = parts.find((p) => p.part_id === selectedPartId) || null;
  const openTicketCnt = tickets.filter((t) => t.status === "open").length;
  const enabledOpCnt = operators.filter((o) => o.enabled && o.exists).length;
  const effectiveBusy = busy || restartingEngine || activeJob?.status === "running";

  return (
    <div
      className="shell"
      onDragOver={(e) => {
        e.preventDefault();
        setGlobalDrag(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setGlobalDrag(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setGlobalDrag(false);
        if (e.dataTransfer.files?.length) handleUploadFiles(e.dataTransfer.files);
      }}
    >
      <header className="topbar">
        <div className="brand">
          <span>🧊 Mesh2BRep Studio</span>
          <span className="badge green">🔒 100% 离线零联网</span>
          <span className="badge blue">Apache-2.0</span>
          {health && (
            <span className={`badge ${health.occt_available ? "green" : "amber"}`}>
              {health.occt_available
                ? health.active_solver === "wave6_atomic_brep"
                  ? "OCCT · Wave 6.2 原子内核 + DiffGlobFit 就绪"
                  : `OCCT 就绪 (${health.active_solver || "builtin"})`
                : "纯网格预览模式 (未挂 OCCT)"}
            </span>
          )}
        </div>

        <div className="mode-switch">
          <button className={`mode-btn ${mode === "simple" ? "active" : ""}`} onClick={() => setMode("simple")}>
            🧭 简洁重建模式
          </button>
          <button className={`mode-btn ${mode === "cockpit" ? "active" : ""}`} onClick={() => setMode("cockpit")}>
            🔬 AI 调试与视觉认证驾驶舱 {openTicketCnt > 0 ? `(${openTicketCnt})` : ""}
          </button>
        </div>

        <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
          <button
            className={enabledOpCnt > 0 ? "purple" : ""}
            onClick={() => setOperatorModalOpen(true)}
            title="离线导入、启停或热重载新算子（.py / .oppack.zip），查看算子改进报告规范"
          >
            ⚛️ 算子库{enabledOpCnt > 0 ? ` (${enabledOpCnt})` : ""}
          </button>
          <button
            onClick={handleRestartEngine}
            disabled={effectiveBusy}
            title="不关闭桌面窗口，仅重启后台 Python/OCCT 引擎并重新加载全部算子"
          >
            {restartingEngine ? "⏳ 重启引擎..." : "⚡ 重启引擎"}
          </button>
          <button
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            title="切换白天 / 夜晚 CAD 工作台主题"
          >
            {theme === "dark" ? "☀️ 白天" : "🌙 夜晚"}
          </button>
          <button onClick={() => refreshAll()} disabled={effectiveBusy}>🔄 刷新</button>
        </div>
      </header>

      <main className="main-area">
        {mode === "simple" ? (
          <SimpleModeView
            parts={parts}
            selectedPart={selectedPart}
            qualityReport={qualityReport}
            busy={effectiveBusy}
            allowBspline={allowBspline}
            onToggleAllowBspline={setAllowBspline}
            onSelectPart={setSelectedPartId}
            onDeletePart={handleDeletePart}
            onUploadFiles={handleUploadFiles}
            onGenerateSynthetic={handleGenerateSynthetic}
            onRunPipeline={handleRunPipeline}
            onOpenReport={handleOpenReport}
            onToast={toast}
          />
        ) : (
          <div>
            <div className="tabs">
              <button className={`tab ${cockpitTab === "matrix" ? "active" : ""}`} onClick={() => setCockpitTab("matrix")}>
                📊 三阶段瓶颈矩阵 ({parts.length})
              </button>
              <button className={`tab ${cockpitTab === "compare" ? "active" : ""}`} onClick={() => setCockpitTab("compare")}>
                📸 卷帘对比 &amp; 截图认证
              </button>
              <button className={`tab ${cockpitTab === "graph" ? "active" : ""}`} onClick={() => setCockpitTab("graph")}>
                🧬 知识谱系 ({partNodes.length})
              </button>
              <button className={`tab ${cockpitTab === "ai" ? "active" : ""}`} onClick={() => setCockpitTab("ai")}>
                🤖 AI 调试接口 &amp; 工单池 ({openTicketCnt} 工单)
              </button>
            </div>

            {cockpitTab === "matrix" && (
              <CockpitMatrix
                parts={parts}
                selectedPartId={selectedPartId}
                busy={effectiveBusy}
                onSelectAndInspect={(pid, tab) => {
                  setSelectedPartId(pid);
                  setCockpitTab(tab);
                }}
                onBatchRerunStale={async () => {
                  setBusy(true);
                  try {
                    const res = await api.batchRerunStale();
                    const okCnt = res.results.filter((r) => r.ok).length;
                    toast(`⚡ 批量重跑完成：处理 ${res.count} 件（成功 ${okCnt} 件，已自动复用新鲜 Stage 1 缓存）`);
                    await refreshAll(selectedPartId);
                  } catch (e: any) {
                    toast("批量重跑失败: " + (e?.message || e));
                  } finally {
                    setBusy(false);
                  }
                }}
              />
            )}
            {cockpitTab === "compare" && (
              <VisualCompare part={selectedPart} nodes={partNodes} onCertified={() => refreshAll(selectedPartId)} onToast={toast} />
            )}
            {cockpitTab === "graph" && (
              <FactGraphView
                part={selectedPart}
                nodes={partNodes}
                onRefresh={() => refreshAll(selectedPartId)}
                onSelectForCompare={() => setCockpitTab("compare")}
                onOpenOperatorManager={() => setOperatorModalOpen(true)}
                onToast={toast}
              />
            )}
            {cockpitTab === "ai" && (
              <AiDebugPanel
                health={health}
                tickets={tickets}
                onRefresh={() => refreshAll(selectedPartId)}
                onJumpToPartCompare={(pid) => {
                  setSelectedPartId(pid);
                  setCockpitTab("compare");
                }}
                onToast={toast}
              />
            )}
          </div>
        )}
      </main>

      <RunStatusPanel
        activeJob={activeJob}
        lastJob={lastJob}
        events={runEvents}
        selectedPartId={selectedPartId}
        open={logDrawerOpen}
        onToggleOpen={() => setLogDrawerOpen((v) => !v)}
        onClearEvents={async () => {
          await api.clearJobLogs().catch(() => {});
          setRunEvents([]);
        }}
      />

      {globalDrag && (
        <div className="drop-overlay">
          <div style={{ textAlign: "center" }}>
            <div style={{ fontSize: 24, fontWeight: 800, color: "var(--accent)", marginBottom: 8 }}>
              松开即可本地离线导入
            </div>
            <div className="muted">支持 .stl 网格零件 / .step 重建模型 / .py 与 .oppack.zip 新算子包（100% 离线热加载）</div>
          </div>
        </div>
      )}

      <OperatorManagerModal
        open={operatorModalOpen}
        health={health}
        operators={operators}
        busy={effectiveBusy}
        restartingEngine={restartingEngine}
        onClose={() => setOperatorModalOpen(false)}
        onOperatorsChanged={() => refreshAll(selectedPartId)}
        onRestartEngine={handleRestartEngine}
        onToast={toast}
      />

      <QualityReportModal
        open={reportModalOpen}
        loading={reportLoading}
        report={qualityReport}
        error={reportError}
        onClose={() => setReportModalOpen(false)}
        onToast={toast}
      />

      {toastMsg && <div className="toast">{toastMsg}</div>}
    </div>
  );
}
