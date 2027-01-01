import React, { useEffect, useRef, useState } from "react";
import type { ActivityEvent, JobInfo } from "../types";

interface Props {
  activeJob: JobInfo | null;
  lastJob: JobInfo | null;
  events: ActivityEvent[];
  selectedPartId: string;
  open: boolean;
  onToggleOpen: () => void;
  onClearEvents: () => void;
}

const LEVEL_META: Record<ActivityEvent["level"], { icon: string; badge: string }> = {
  info: { icon: "ℹ️", badge: "blue" },
  success: { icon: "✅", badge: "green" },
  warn: { icon: "⚠️", badge: "amber" },
  error: { icon: "❌", badge: "red" },
};

export const RunStatusPanel: React.FC<Props> = ({
  activeJob,
  lastJob,
  events,
  selectedPartId,
  open,
  onToggleOpen,
  onClearEvents,
}) => {
  const [filter, setFilter] = useState<"all" | "warn_err" | "part">("all");
  const listRef = useRef<HTMLDivElement | null>(null);

  const visibleEvents = events.filter((ev) => {
    if (filter === "warn_err") return ev.level === "warn" || ev.level === "error";
    if (filter === "part" && selectedPartId) return !ev.part_id || ev.part_id === selectedPartId;
    return true;
  });

  useEffect(() => {
    if (open && listRef.current) {
      listRef.current.scrollTop = listRef.current.scrollHeight;
    }
  }, [open, visibleEvents.length]);

  const isRunning = activeJob?.status === "running";
  const displayJob = activeJob || lastJob;
  const pct = isRunning ? activeJob!.percent : lastJob?.status === "done" ? 100 : 0;
  const warnErrCount = events.filter((e) => e.level === "warn" || e.level === "error").length;

  const statusDotClass = isRunning
    ? "status-dot running"
    : lastJob?.status === "error"
    ? "status-dot error"
    : "status-dot ready";

  return (
    <div className="run-dock">
      {open && (
        <div className="run-drawer">
          <div className="run-drawer-hd">
            <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
              <strong style={{ fontSize: 12.5 }}>📋 程序运行信息与阶段日志</strong>
              <span className="muted" style={{ fontSize: 11 }}>
                共 {visibleEvents.length} 条记录
              </span>
              <div style={{ display: "flex", gap: 4 }}>
                <button
                  className={filter === "all" ? "primary" : ""}
                  style={{ padding: "2px 7px", fontSize: 11 }}
                  onClick={() => setFilter("all")}
                >
                  全部
                </button>
                <button
                  className={filter === "warn_err" ? "amber" : ""}
                  style={{ padding: "2px 7px", fontSize: 11 }}
                  onClick={() => setFilter("warn_err")}
                >
                  警告/异常 {warnErrCount > 0 ? `(${warnErrCount})` : ""}
                </button>
                {selectedPartId && (
                  <button
                    className={filter === "part" ? "primary" : ""}
                    style={{ padding: "2px 7px", fontSize: 11 }}
                    onClick={() => setFilter("part")}
                  >
                    仅当前零件
                  </button>
                )}
              </div>
            </div>
            <div style={{ display: "flex", gap: 5 }}>
              <button style={{ padding: "2px 8px", fontSize: 11 }} onClick={onClearEvents}>
                清空
              </button>
              <button style={{ padding: "2px 8px", fontSize: 11 }} onClick={onToggleOpen}>
                收起 ▾
              </button>
            </div>
          </div>

          <div ref={listRef} className="run-drawer-body">
            {visibleEvents.length === 0 ? (
              <div className="muted" style={{ padding: "12px 6px", textAlign: "center", fontSize: 12 }}>
                暂无运行记录。导入 STL 或点击重建后，这里会实时展示各阶段进度、算子命中与指标摘要。
              </div>
            ) : (
              visibleEvents.map((ev) => {
                const lm = LEVEL_META[ev.level] || LEVEL_META.info;
                return (
                  <div key={ev.id} className={`run-event-row lvl-${ev.level}`}>
                    <span className="mono muted" style={{ fontSize: 10.5, flexShrink: 0 }}>
                      {ev.time}
                    </span>
                    <span className={`badge ${lm.badge}`} style={{ flexShrink: 0, fontSize: 10.5 }}>
                      {lm.icon} {ev.phase}
                    </span>
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <span style={{ fontWeight: 600, fontSize: 12 }}>{ev.title}</span>
                      {ev.detail && (
                        <span className="muted mono" style={{ marginLeft: 8, fontSize: 11 }}>
                          {ev.detail}
                        </span>
                      )}
                    </div>
                    {ev.progress !== null && ev.progress !== undefined && (
                      <span className="mono muted" style={{ fontSize: 10.5, flexShrink: 0 }}>
                        {ev.progress}%
                      </span>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>
      )}

      {/* Always-visible slim CAD status & progress bar */}
      <div className="run-statusbar">
        <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0, flex: "1 1 260px" }}>
          <span className={statusDotClass} />
          <span className={`badge ${isRunning ? "blue" : lastJob?.status === "error" ? "red" : "green"}`} style={{ flexShrink: 0 }}>
            {isRunning ? activeJob!.phase : displayJob ? displayJob.phase : "就绪"}
          </span>
          <span
            style={{
              fontSize: 12,
              fontWeight: isRunning ? 600 : 500,
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
              minWidth: 0,
            }}
            title={displayJob ? `${displayJob.message}${displayJob.detail ? " — " + displayJob.detail : ""}` : "等待导入或重建"}
          >
            {isRunning
              ? activeJob!.message
              : displayJob
              ? `${displayJob.message}${displayJob.detail ? ` · ${displayJob.detail}` : ""}`
              : "离线引擎就绪 · 拖入 .stl 即可开始重建"}
          </span>
        </div>

        {(isRunning || (lastJob && lastJob.status === "done")) && (
          <div className="run-progress-wrap">
            <div className="run-progress-track">
              <div
                className={`run-progress-fill ${isRunning ? "animated" : "done"}`}
                style={{ width: `${Math.max(isRunning ? 4 : 0, Math.min(100, pct))}%` }}
              />
            </div>
            <span className="mono" style={{ fontSize: 11, minWidth: 36, textAlign: "right" }}>
              {pct}%
            </span>
            <span className="mono muted" style={{ fontSize: 11, minWidth: 42 }}>
              {(displayJob?.elapsed_sec ?? 0).toFixed(1)}s
            </span>
          </div>
        )}

        <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
          <button
            className={open ? "primary" : warnErrCount > 0 ? "amber" : ""}
            style={{ padding: "3px 9px", fontSize: 11.5 }}
            onClick={onToggleOpen}
          >
            📋 运行信息 ({events.length}) {open ? "▾" : "▴"}
          </button>
        </div>
      </div>
    </div>
  );
};
