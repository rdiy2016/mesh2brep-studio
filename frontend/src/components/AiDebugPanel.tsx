import React, { useState } from "react";
import { api, getEngineBase } from "../api";
import type { HealthInfo, VisualTicket } from "../types";

interface Props {
  health: HealthInfo | null;
  tickets: VisualTicket[];
  onRefresh: () => void;
  onJumpToPartCompare?: (partId: string) => void;
  onToast: (msg: string) => void;
}

export const AiDebugPanel: React.FC<Props> = ({
  health,
  tickets,
  onRefresh,
  onJumpToPartCompare,
  onToast,
}) => {
  const [pluginPath, setPluginPath] = useState(health?.external_plugin || "");
  const [cleaning, setCleaning] = useState(false);

  // P1-1 FIX: Populate real `python_exe` (with OCCT!) and `cwd` (repo root) so pasting works cold-start!
  const mcpSnippet = JSON.stringify(
    {
      mcpServers: {
        "mesh2brep-studio": {
          command: health?.python_exe || "python",
          args: ["-m", "engine.mcp_bridge", "--data-dir", health?.data_dir || "./studio_data"],
          ...(health?.repo_root ? { cwd: health.repo_root } : {}),
        },
      },
    },
    null,
    2
  );

  const copyText = async (txt: string, msg: string) => {
    try {
      await navigator.clipboard.writeText(txt);
      onToast(msg);
    } catch {
      onToast("复制失败，请手动选中复制");
    }
  };

  const handleCleanup = async () => {
    setCleaning(true);
    try {
      const res = await api.cleanupStorage();
      onToast(`🧹 已安全清理 ${res.deleted_nodes} 个未锁定历史节点，释放 ${res.freed_mb} MB（锁定节点 100% 保留）`);
      onRefresh();
    } catch (e: any) {
      onToast("清理失败: " + (e?.message || e));
    } finally {
      setCleaning(false);
    }
  };

  const openTickets = tickets.filter((t) => t.status === "open");
  const st = health?.storage;

  return (
    <div className="grid-2">
      {/* Left: Local AI Debugging API, MCP Config, Storage GC & Neural Packs */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12, minWidth: 0 }}>
        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-hd">
            <h3>🤖 面向外部 AI 的本地调试接口（严格 127.0.0.1 离线）</h3>
            <span className="badge green">零外网请求</span>
          </div>
          <div style={{ fontSize: 12, marginBottom: 8, overflowWrap: "anywhere" }}>
            <div>HTTP 调试基址：<code className="mono">{getEngineBase()}/api/*</code></div>
            <div className="muted">
              内置 10 个标准 MCP 工具（含 <code>cad_get_status</code> / <code>cad_list_passes</code> / <code>cad_impact_rerun</code> / <code>cad_run_stage</code> / <code>cad_get_human_feedback</code> / <code>cad_resolve_ticket</code>），已做底层 FD 1 隔离防 OCCT 横幅污染！
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap", marginTop: 10 }}>
            <strong style={{ fontSize: 12 }}>标准 MCP Server 配置（已自动填入本机 OCCT Python 与 cwd）：</strong>
            <button className="primary" onClick={() => copyText(mcpSnippet, "已复制即插即用 MCP 配置 JSON！")}>📋 复制 MCP 配置</button>
          </div>
          <pre className="code">{mcpSnippet}</pre>

          <div style={{ marginTop: 12 }}>
            <strong style={{ fontSize: 12 }}>热插拔外部三阶段算法插件（.py 路径）：</strong>
            <div className="muted" style={{ fontSize: 11, marginBottom: 5 }}>
              驾驶舱完全不绑死具体算法——填入导出 <code>create_stage1/2/3()</code> 的插件路径即可无缝替换底座算法！
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              <input
                type="text"
                value={pluginPath}
                onChange={(e) => setPluginPath(e.target.value)}
                placeholder="可选：外部 Stage1/2/3 插件 .py 绝对路径（留空用内置开源底座）"
                style={{ flex: 1, minWidth: 180 }}
              />
              <button
                className="primary"
                onClick={async () => {
                  await api.updateAiDebugSettings({ external_plugin: pluginPath.trim() });
                  onToast(pluginPath.trim() ? "已挂载外部算法插件！" : "已切回内置纯开源底座");
                  onRefresh();
                }}
              >
                保存插件
              </button>
            </div>
          </div>
        </div>

        {/* P2-4: Fact-Graph Disk Space & Safe Unpinned GC */}
        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-hd">
            <h3>🧹 资产库空间管理与未锁定历史清理</h3>
            <button
              className="amber"
              disabled={cleaning || !st || st.cleanable_count === 0}
              title="安全删除旧的、未锁定的（pinned=0）历史中间产物；所有最新节点、已认证节点及其依赖血缘均 100% 保留"
              onClick={handleCleanup}
            >
              {cleaning ? "清理中..." : `清理非锁定历史 (${st?.cleanable_count ?? 0})`}
            </button>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", fontSize: 11.5 }}>
            <span className="badge blue mono">占用 {st?.asset_mb ?? 0} MB</span>
            <span className="badge mono">总节点 {st?.node_count ?? 0}</span>
            <span className="badge purple mono">📌 已锁定 {st?.pinned_count ?? 0}</span>
            <span className="badge amber mono">可安全回收 {st?.cleanable_count ?? 0}</span>
          </div>
        </div>
      </div>

      {/* Right: Human Visual Rejection Tickets for AI Agents */}
      <div className="card" style={{ marginBottom: 0, minWidth: 0 }}>
        <div className="card-hd">
          <h3>🎫 人类视觉打回工单池（供外部 AI 精准定向修补 · {openTickets.length} 待处理）</h3>
          {openTickets.length > 0 && (
            <button
              className="primary"
              onClick={() => {
                const md =
                  "【Mesh2BRep Studio 人类视觉打回修复任务单】\n" +
                  openTickets
                    .map(
                      (t) =>
                        `- 工单 #${t.id} | 归因阶段: ${t.blame_stage} | 零件: ${t.part_id} (${t.node_id})\n  问题描述: ${t.summary}\n  认证截图: ${t.screenshot_path}`
                    )
                    .join("\n");
                copyText(md, "已复制全部待处理视觉打回工单，可直接贴给 Codex / AGY！");
              }}
            >
              📋 一键导出 AI 修复工单
            </button>
          )}
        </div>

        {tickets.length === 0 ? (
          <div className="muted" style={{ padding: 16 }}>
            暂无视觉打回工单。在「卷帘对比与截图认证」中点 ❌ 打回 Stage 1 / Stage 2 时会自动沉淀到这里，外部 AI 通过 MCP 工具 <code>cad_get_human_feedback</code> / <code>cad_resolve_ticket</code> 即可完成全闭环！
          </div>
        ) : (
          tickets.map((t) => (
            <div
              key={t.id}
              style={{
                background: "var(--bg)",
                border: "1px solid var(--border)",
                borderLeft: `3px solid ${t.status === "open" ? (t.blame_stage === "stage1_seg" ? "var(--red)" : "var(--amber)") : "var(--green)"}`,
                borderRadius: 7,
                padding: 9,
                marginBottom: 8,
                minWidth: 0,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6, marginBottom: 4 }}>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 5, flexWrap: "wrap", minWidth: 0 }}>
                  <strong className="mono">#{t.id}</strong>
                  <span className={`badge ${t.blame_stage === "stage1_seg" ? "red" : "amber"}`}>{t.blame_stage}</span>
                  <span className="mono" style={{ overflowWrap: "anywhere" }}>{t.part_id}</span>
                </span>
                <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                  {onJumpToPartCompare && (
                    <button className="primary" onClick={() => onJumpToPartCompare(t.part_id)}>
                      🔍 定位到卷帘对比
                    </button>
                  )}
                  {t.status === "open" ? (
                    <button
                      className="green"
                      onClick={async () => {
                        await api.resolveTicket(t.id, "resolved");
                        onRefresh();
                      }}
                    >
                      标为已修复
                    </button>
                  ) : (
                    <span className="badge green">已解决</span>
                  )}
                </div>
              </div>
              <div style={{ fontSize: 12, overflowWrap: "anywhere" }}>{t.summary}</div>
              {t.screenshot_path && (
                <div className="mono muted" style={{ fontSize: 10.5, marginTop: 3, overflowWrap: "anywhere", wordBreak: "break-all" }}>
                  📎 {t.screenshot_path}
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
};
