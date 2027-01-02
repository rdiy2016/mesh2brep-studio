import React, { useEffect, useState } from "react";
import { api, fileUrl } from "../api";
import type { HealthInfo, OperatorPack, OperatorReportPayload, OperatorReportValidation } from "../types";

interface Props {
  open: boolean;
  health: HealthInfo | null;
  operators: OperatorPack[];
  busy: boolean;
  restartingEngine: boolean;
  onClose: () => void;
  onOperatorsChanged: () => Promise<void> | void;
  onRestartEngine: () => Promise<void> | void;
  onToast: (msg: string) => void;
}

const STAGE_LABEL: Record<string, string> = {
  stage1_seg: "Stage 1 分割算子",
  stage2_brep: "Stage 2 重建算子",
  both: "Stage 1+2 双阶段",
  stage3_verify: "Stage 3 验证扩展",
};

function downloadTextAsFile(content: string, filename: string) {
  const blob = new Blob([content], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export const OperatorManagerModal: React.FC<Props> = ({
  open,
  health,
  operators,
  busy,
  restartingEngine,
  onClose,
  onOperatorsChanged,
  onRestartEngine,
  onToast,
}) => {
  const [tab, setTab] = useState<"packs" | "spec">("packs");
  const [dragOver, setDragOver] = useState(false);
  const [working, setWorking] = useState(false);
  const [activeReport, setActiveReport] = useState<OperatorReportPayload | null>(null);
  const [reportDraft, setReportDraft] = useState("");
  const [validationRes, setValidationRes] = useState<OperatorReportValidation | null>(null);

  useEffect(() => {
    if (!open) {
      setActiveReport(null);
    }
  }, [open]);

  if (!open) return null;

  const handleImportOperatorFiles = async (files: FileList | File[]) => {
    const arr = Array.from(files);
    if (!arr.length) return;
    setWorking(true);
    try {
      for (const f of arr) {
        const lower = f.name.toLowerCase();
        if (!lower.endsWith(".py") && !lower.endsWith(".zip")) {
          onToast(`跳过不支持的算子格式（仅支持 .py / .oppack.zip / .zip）：${f.name}`);
          continue;
        }
        const res = await api.uploadFile(f, "operator");
        const op: OperatorPack | undefined = res.operator;
        if (op) {
          const repStatus = op.report_validation
            ? op.report_validation.valid
              ? " · 报告合规 ✅"
              : ` · 报告有 ${op.report_validation.errors.length} 项待补`
            : "";
          onToast(`⚛️ 已导入并即时热加载：${op.display_name} (v${op.version}${repStatus}，无需重启软件)`);
        }
      }
      await onOperatorsChanged();
    } catch (e: any) {
      onToast("导入算子失败: " + (e?.message || e));
    } finally {
      setWorking(false);
    }
  };

  const handleHotReload = async () => {
    setWorking(true);
    try {
      const res = await api.reloadOperators();
      if (res.errors?.length) {
        onToast(`⚠️ 算子热重载完成（第 ${res.reload_generation} 代），有 ${res.errors.length} 个报错：${res.errors[0].error}`);
      } else {
        onToast(`🔄 算子热重载完成（第 ${res.reload_generation} 代，已激活 ${res.loaded_count} 个扩展算子包，无需重启软件）`);
      }
      await onOperatorsChanged();
    } catch (e: any) {
      onToast("算子热重载失败: " + (e?.message || e));
    } finally {
      setWorking(false);
    }
  };

  const handleToggle = async (op: OperatorPack) => {
    setWorking(true);
    try {
      await api.toggleOperator(op.id, !op.enabled);
      onToast(`${!op.enabled ? "✅ 已启用" : "⏸️ 已停用"}算子包并热生效：${op.display_name}`);
      await onOperatorsChanged();
    } catch (e: any) {
      onToast("切换算子状态失败: " + (e?.message || e));
    } finally {
      setWorking(false);
    }
  };

  const handleDelete = async (op: OperatorPack) => {
    setWorking(true);
    try {
      await api.deleteOperator(op.id);
      if (activeReport?.id === op.id) setActiveReport(null);
      onToast(`🗑️ 已卸载算子包并热重载：${op.display_name}`);
      await onOperatorsChanged();
    } catch (e: any) {
      onToast("卸载算子包失败: " + (e?.message || e));
    } finally {
      setWorking(false);
    }
  };

  const handleOpenBundledReport = async (op: OperatorPack) => {
    setWorking(true);
    try {
      const rep = await api.getOperatorReport(op.id);
      setActiveReport(rep);
    } catch (e: any) {
      onToast("读取算子报告失败: " + (e?.message || e));
    } finally {
      setWorking(false);
    }
  };

  const handleDownloadTemplate = async (mode: "public_images" | "redacted_private_with_synthetic_proof") => {
    try {
      const res = await api.getOperatorReportTemplate(mode);
      const fname = mode === "public_images" ? "OPERATOR_REPORT.md" : "OPERATOR_REPORT_redacted.md";
      downloadTextAsFile(res.markdown, fname);
      setReportDraft(res.markdown);
      onToast(`💾 已导出标准算子改进报告模板：${fname}`);
    } catch (e: any) {
      onToast("获取报告模板失败: " + (e?.message || e));
    }
  };

  const handleValidateDraft = async () => {
    if (!reportDraft.trim()) {
      onToast("请先粘贴报告 Markdown 或导入本地 OPERATOR_REPORT.md");
      return;
    }
    setWorking(true);
    try {
      const res = await api.validateOperatorReport(reportDraft);
      setValidationRes(res);
      onToast(res.valid ? "✅ 算子改进报告格式与隐私检查全部通过！" : `⚠️ 发现 ${res.errors.length} 项格式或隐私问题`);
    } catch (e: any) {
      onToast("校验失败: " + (e?.message || e));
    } finally {
      setWorking(false);
    }
  };

  const disableOps = busy || working || restartingEngine;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-hd">
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <strong style={{ fontSize: 15 }}>⚛️ 离线算子扩展库 &amp; 改进报告规范中心</strong>
            <span className="badge blue mono">
              PID {health?.engine_pid ?? "-"} · 热重载代次 #{health?.reload_generation ?? 1}
            </span>
            <span className="badge green">
              已启用 {operators.filter((o) => o.enabled && o.exists).length}/{operators.length} 包
            </span>
          </div>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button onClick={handleHotReload} disabled={disableOps} title="即时重新加载全部外部算子 .py，无需重启进程">
              🔄 算子热重载
            </button>
            <button
              className="amber"
              onClick={onRestartEngine}
              disabled={disableOps}
              title="不关闭软件窗口，彻底重启后台 Python/OCCT 引擎进程并清空全部缓存"
            >
              {restartingEngine ? "⏳ 重启引擎中..." : "⚡ 仅重启引擎（不关软件）"}
            </button>
            <button onClick={onClose}>✕ 关闭</button>
          </div>
        </div>

        <div style={{ padding: "10px 16px 0", borderBottom: "1px solid var(--border)", display: "flex", gap: 8 }}>
          <button className={`tab ${tab === "packs" ? "active" : ""}`} onClick={() => setTab("packs")}>
            📦 算子导入与管理 ({operators.length})
          </button>
          <button className={`tab ${tab === "spec" ? "active" : ""}`} onClick={() => setTab("spec")}>
            📄 算子改进报告格式规范 &amp; 离线校验
          </button>
        </div>

        <div className="modal-body" style={{ padding: 16, overflowY: "auto", display: "flex", flexDirection: "column", gap: 12 }}>
          {tab === "packs" ? (
            <>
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
                  if (e.dataTransfer.files?.length) handleImportOperatorFiles(e.dataTransfer.files);
                }}
                onClick={() => {
                  if (disableOps) return;
                  const inp = document.createElement("input");
                  inp.type = "file";
                  inp.multiple = true;
                  inp.accept = ".py,.zip";
                  inp.onchange = () => {
                    if (inp.files?.length) handleImportOperatorFiles(inp.files);
                  };
                  inp.click();
                }}
              >
                <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 4 }}>
                  📥 拖入或点击导入新算子（<code>.py</code> 单文件 或 <code>.oppack.zip</code> 完整算子包）
                </div>
                <div className="muted" style={{ fontSize: 11.5 }}>
                  旧版本用户无需重新下载整个安装包！导入后立刻<strong>热加载生效</strong>（自动注入 Stage 1 / Stage 2 流水线）；若手动修改了底层引擎源码，点右上角<strong>「⚡ 仅重启引擎」</strong>即可不关闭软件无缝重载。
                </div>
              </div>

              {activeReport && (
                <div className="card" style={{ marginBottom: 0, borderColor: "var(--accent)" }}>
                  <div className="card-hd">
                    <h3>📄 附带算子改进报告：{activeReport.name}</h3>
                    <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                      {activeReport.validation && (
                        <span className={`badge ${activeReport.validation.valid ? "green" : "amber"}`}>
                          {activeReport.validation.valid
                            ? `✅ 规范校验通过 (${activeReport.validation.visual_evidence_mode})`
                            : `⚠️ ${activeReport.validation.errors.length} 项待完善`}
                        </span>
                      )}
                      <button onClick={() => setActiveReport(null)}>收起报告</button>
                    </div>
                  </div>
                  {activeReport.validation && activeReport.validation.errors.length > 0 && (
                    <div style={{ fontSize: 11.5, color: "var(--amber)", marginBottom: 8 }}>
                      {activeReport.validation.errors.map((err, i) => (
                        <div key={i}>• {err}</div>
                      ))}
                    </div>
                  )}
                  {activeReport.images.length > 0 && (
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8, marginBottom: 10 }}>
                      {activeReport.images.map((im) => (
                        <div key={im.rel} style={{ background: "var(--bg2)", border: "1px solid var(--border)", borderRadius: 7, padding: 6 }}>
                          <img
                            src={fileUrl(im.abs_path)}
                            alt={im.rel}
                            style={{ width: "100%", height: "auto", borderRadius: 5, display: "block" }}
                          />
                          <div className="mono muted" style={{ fontSize: 10.5, marginTop: 4 }}>{im.rel}</div>
                        </div>
                      ))}
                    </div>
                  )}
                  <pre className="code" style={{ maxHeight: 260, overflowY: "auto", whiteSpace: "pre-wrap", fontSize: 11.5 }}>
                    {activeReport.markdown || "(该算子包未附带 OPERATOR_REPORT.md)"}
                  </pre>
                </div>
              )}

              {operators.length === 0 ? (
                <div className="muted" style={{ padding: "14px 4px", fontSize: 12.5 }}>
                  尚未导入外部算子包，当前运行内置 Wave 6.2 全套原子算子。将社区发布的 <code>.py</code> 或 <code>.oppack.zip</code> 拖到上方区域（或软件主窗口任意处）即可即时启用，无需重启软件。
                </div>
              ) : (
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {operators.map((op) => {
                    const rv = op.report_validation;
                    return (
                      <div
                        key={op.id}
                        style={{
                          background: "var(--bg2)",
                          border: "1px solid var(--border)",
                          borderLeft: `3px solid ${op.enabled ? "var(--green)" : "var(--muted)"}`,
                          borderRadius: 8,
                          padding: "10px 12px",
                          display: "flex",
                          flexDirection: "column",
                          gap: 6,
                        }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                            <strong style={{ fontSize: 13 }}>{op.display_name}</strong>
                            <span className="badge mono">v{op.version}</span>
                            <span className="badge blue">{STAGE_LABEL[op.stage] || op.stage}</span>
                            <span className={`badge ${op.enabled ? "green" : ""}`}>{op.enabled ? "已启用 · 热生效" : "已停用"}</span>
                            {op.has_report ? (
                              <span className={`badge ${rv?.valid ? "green" : "amber"}`}>
                                {rv?.valid
                                  ? rv.visual_evidence_mode === "public_images"
                                    ? "📄 含图报告合规 ✅"
                                    : "📄 脱敏报告合规 ✅"
                                  : "⚠️ 报告不完整"}
                              </span>
                            ) : (
                              <span className="badge">无附带报告</span>
                            )}
                          </div>
                          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                            {op.has_report && (
                              <button onClick={() => handleOpenBundledReport(op)} disabled={disableOps}>
                                📄 查看报告
                              </button>
                            )}
                            <button className={op.enabled ? "" : "primary"} onClick={() => handleToggle(op)} disabled={disableOps}>
                              {op.enabled ? "⏸️ 停用" : "▶️ 启用"}
                            </button>
                            <button onClick={() => handleDelete(op)} disabled={disableOps} style={{ color: "var(--red)" }}>
                              🗑️ 卸载
                            </button>
                          </div>
                        </div>

                        {op.description && <div style={{ fontSize: 12 }}>{op.description}</div>}

                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", fontSize: 11 }}>
                          <span className="muted mono">
                            作者 {op.author} · {op.license} · {op.size_kb} KB · SHA {op.sha256.slice(0, 10)}
                          </span>
                          {op.ablation_env && <span className="badge purple mono">开关 {op.ablation_env}</span>}
                          {(op.provided_passes || []).map((p) => (
                            <span key={p.name} className="badge green mono">
                              ⚛ P{p.priority} {p.name}
                            </span>
                          ))}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </>
          ) : (
            <>
              <div className="card" style={{ marginBottom: 0 }}>
                <div className="card-hd">
                  <h3>📐 《算子改进报告规范 v1》（<code>docs/OPERATOR_REPORT_SPEC.md</code>）</h3>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    <button className="primary" onClick={() => handleDownloadTemplate("public_images")}>
                      💾 下载模板（公开含图版）
                    </button>
                    <button onClick={() => handleDownloadTemplate("redacted_private_with_synthetic_proof")}>
                      🔒 下载模板（隐私脱敏无图版）
                    </button>
                  </div>
                </div>
                <div style={{ fontSize: 12, lineHeight: 1.65 }}>
                  <div>提交新算子 PR 或分发 <code>.oppack.zip</code> 算子包时，需随附标准 <strong><code>OPERATOR_REPORT.md</code></strong>（顶部 YAML 元数据 + 7 大必填章节 + A/B 量化表 + 隐私零泄露自检）：</div>
                  <ul style={{ margin: "6px 0 4px 18px", padding: 0 }}>
                    <li>
                      <strong>模式 A（<code>public_images</code>，推荐）</strong>：对公开/合成零件附带本地 <code>images/</code> 锁定相机前后四视图与 2×–4× 局部放大对照 PNG（严禁外网图床）。
                    </li>
                    <li>
                      <strong>模式 B（<code>redacted_private_with_synthetic_proof</code>，涉密脱敏豁免）</strong>：若测试件为私有/保密工业模型，<strong>允许不附原件截图</strong>，但必须匿名编号、给出完整量化 A/B 表与本地视觉复核声明，并在第 6 节附可公开复现等价退化的合成微单测。
                    </li>
                    <li>
                      <strong>CLI 离线自检</strong>：<code className="mono">python -m engine.cli validate-report OPERATOR_REPORT.md</code>
                    </li>
                  </ul>
                </div>
              </div>

              <div className="card" style={{ marginBottom: 0 }}>
                <div className="card-hd">
                  <h3>🧪 在线（本地离线）校验算子改进报告</h3>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    <button
                      onClick={() => {
                        const inp = document.createElement("input");
                        inp.type = "file";
                        inp.accept = ".md,.txt";
                        inp.onchange = async () => {
                          const f = inp.files?.[0];
                          if (!f) return;
                          const txt = await f.text();
                          setReportDraft(txt);
                          const res = await api.validateOperatorReport(txt);
                          setValidationRes(res);
                        };
                        inp.click();
                      }}
                    >
                      📂 载入本地 .md 校验
                    </button>
                    <button className="primary" onClick={handleValidateDraft} disabled={disableOps}>
                      ✅ 立即校验格式与隐私
                    </button>
                  </div>
                </div>
                <textarea
                  value={reportDraft}
                  onChange={(e) => setReportDraft(e.target.value)}
                  placeholder="可粘贴 OPERATOR_REPORT.md 内容，或点击上方「载入本地 .md 校验」 / 「下载模板」..."
                  rows={9}
                  style={{
                    width: "100%",
                    fontFamily: "ui-monospace, Consolas, monospace",
                    fontSize: 11.5,
                    background: "var(--bg)",
                    color: "var(--text)",
                    border: "1px solid var(--border)",
                    borderRadius: 7,
                    padding: 8,
                    resize: "vertical",
                  }}
                />
                {validationRes && (
                  <div
                    style={{
                      marginTop: 10,
                      padding: "9px 12px",
                      borderRadius: 8,
                      background: "var(--bg2)",
                      border: `1px solid ${validationRes.valid ? "var(--green)" : "var(--amber)"}`,
                      fontSize: 12,
                    }}
                  >
                    <div style={{ fontWeight: 700, marginBottom: 5 }}>
                      {validationRes.valid ? "✅ 校验通过：完全符合 mesh2brep.operator_report.v1 规范！" : `❌ 校验未通过：共 ${validationRes.errors.length} 项必填问题`}
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
                      <span className="badge blue mono">视觉模式：{validationRes.visual_evidence_mode}</span>
                      <span className="badge mono">已识别章节：{validationRes.sections_found.length}/7</span>
                      <span className={`badge ${validationRes.has_ab_table ? "green" : "red"}`}>
                        A/B 量化表：{validationRes.has_ab_table ? "已具备" : "缺失"}
                      </span>
                      <span className={`badge ${validationRes.privacy_leaks.length === 0 ? "green" : "red"}`}>
                        隐私扫描：{validationRes.privacy_leaks.length === 0 ? "leaks=0" : `${validationRes.privacy_leaks.length} 处泄露`}
                      </span>
                    </div>
                    {validationRes.errors.map((e, i) => (
                      <div key={i} style={{ color: "var(--red)", fontSize: 11.5 }}>• {e}</div>
                    ))}
                    {validationRes.warnings.map((w, i) => (
                      <div key={i} style={{ color: "var(--amber)", fontSize: 11.5 }}>ℹ️ {w}</div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
