import React, { useMemo, useState } from "react";
import type { PartRecord } from "../types";

interface Props {
  parts: PartRecord[];
  selectedPartId: string;
  busy?: boolean;
  onSelectAndInspect: (pid: string, targetTab: "compare" | "graph") => void;
  onBatchRerunStale?: () => void;
}

export const CockpitMatrix: React.FC<Props> = ({
  parts,
  selectedPartId,
  busy = false,
  onSelectAndInspect,
  onBatchRerunStale,
}) => {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"all" | "fail" | "stale" | "retained" | "pending">("all");
  const [sortBy, setSortBy] = useState<"default" | "retained" | "faces" | "dev">("default");

  const certifiedCnt = parts.filter(
    (p) => p.latest_verify?.visual_status === "certified" || p.latest_brep?.visual_status === "certified"
  ).length;
  const staleCnt = parts.filter((p) => p.latest_brep?.stale || p.latest_verify?.stale).length;
  const failCnt = parts.filter((p) => p.latest_verify && !p.latest_verify.passed).length;

  const visibleParts = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = parts.filter((p) => {
      if (q && !p.display_name.toLowerCase().includes(q) && !p.part_id.toLowerCase().includes(q)) return false;
      if (filter === "fail") return Boolean(p.latest_verify && !p.latest_verify.passed) || p.bottleneck.level === "red";
      if (filter === "stale") return Boolean(p.latest_brep?.stale || p.latest_verify?.stale);
      if (filter === "retained") return Number(p.latest_brep?.metrics?.retained_triangles || 0) > 0;
      if (filter === "pending") {
        const vis = p.latest_verify?.visual_status || p.latest_brep?.visual_status || "pending";
        return vis === "pending";
      }
      return true;
    });

    if (sortBy === "retained") {
      list.sort((a, b) => Number(b.latest_brep?.metrics?.retained_triangles || 0) - Number(a.latest_brep?.metrics?.retained_triangles || 0));
    } else if (sortBy === "faces") {
      list.sort((a, b) => Number(b.latest_brep?.metrics?.faces || 0) - Number(a.latest_brep?.metrics?.faces || 0));
    } else if (sortBy === "dev") {
      list.sort((a, b) => Number(b.latest_verify?.metrics?.max_bidir_dev_mm || -1) - Number(a.latest_verify?.metrics?.max_bidir_dev_mm || -1));
    }
    return list;
  }, [parts, query, filter, sortBy]);

  return (
    <div className="card">
      <div className="card-hd">
        <div>
          <h3>📊 三阶段瓶颈归因热力矩阵（Stage 1 分割 → Stage 2 重建 → Stage 3 验证与视觉认证）</h3>
          <div className="muted" style={{ fontSize: 11.5 }}>
            一眼定位瓶颈在“上游分割坏了”还是“下游重建降级”，支持 20+ 工业零件筛选、排序与批量重跑 STALE！
          </div>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
          <span className="badge blue">总零件 {parts.length}</span>
          <span className="badge green">已截图认证 {certifiedCnt}/{parts.length}</span>
          {staleCnt > 0 && <span className="badge amber">⚠️ 过期 STALE: {staleCnt}</span>}
          {failCnt > 0 && <span className="badge red">❌ 未通过: {failCnt}</span>}
          {onBatchRerunStale && (
            <button
              className="primary"
              disabled={busy || (staleCnt === 0 && failCnt === 0)}
              title="自动复用各零件最新的新鲜 Stage 1 分割缓存，批量重跑所有 STALE 或验证失败零件的 Stage 2+3"
              onClick={onBatchRerunStale}
            >
              ⚡ 批量重跑 STALE/失败件 ({staleCnt + failCnt})
            </button>
          )}
        </div>
      </div>

      {/* Filter & Sort Toolbar for 20+ Industrial Parts */}
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", marginBottom: 10 }}>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="🔍 按零件名搜索..."
          style={{ width: 180 }}
        />
        {(
          [
            ["all", "全部"],
            ["fail", "失败/打回"],
            ["stale", "过期 STALE"],
            ["retained", "含残余三角"],
            ["pending", "待目检"],
          ] as const
        ).map(([k, lbl]) => (
          <button key={k} className={filter === k ? "primary" : ""} onClick={() => setFilter(k)}>
            {lbl}
          </button>
        ))}
        <select value={sortBy} onChange={(e) => setSortBy(e.target.value as any)} style={{ marginLeft: "auto" }}>
          <option value="default">排序：最新导入</option>
          <option value="retained">排序：残余三角从多到少</option>
          <option value="faces">排序：B-Rep 面数从多到少</option>
          <option value="dev">排序：最大偏差从大到小</option>
        </select>
      </div>

      <div style={{ overflowX: "auto" }}>
        <table>
          <thead>
            <tr>
              <th>零件名称</th>
              <th>源 STL</th>
              <th>Stage 1 分割</th>
              <th>Stage 2 B-Rep</th>
              <th>Stage 3 门禁</th>
              <th>视觉认证</th>
              <th>瓶颈归因</th>
              <th style={{ whiteSpace: "nowrap" }}>操作</th>
            </tr>
          </thead>
          <tbody>
            {visibleParts.length === 0 ? (
              <tr>
                <td colSpan={8} className="muted" style={{ textAlign: "center", padding: 20 }}>
                  {parts.length === 0
                    ? "暂无零件资产。请先切到「简洁模式」拖入 STL 或点击「合成示例件」，或在「知识谱系」导入已有 STEP！"
                    : "当前筛选条件下暂无匹配零件。"}
                </td>
              </tr>
            ) : (
              visibleParts.map((p) => {
                const s1 = p.latest_seg;
                const s2 = p.latest_brep;
                const s3 = p.latest_verify;
                const vis = s3?.visual_status || s2?.visual_status || s1?.visual_status || "pending";
                const visBadge =
                  vis === "certified" ? (
                    <span className="badge green">✅ 已认证</span>
                  ) : vis === "rejected_stage1" ? (
                    <span className="badge red">❌ 打回 S1</span>
                  ) : vis === "rejected_stage2" ? (
                    <span className="badge red">❌ 打回 S2</span>
                  ) : (
                    <span className="badge">⏳ 待目检</span>
                  );

                return (
                  <tr key={p.part_id} className={p.part_id === selectedPartId ? "active" : ""}>
                    <td className="mono" style={{ fontWeight: 700, whiteSpace: "nowrap" }}>{p.display_name}</td>
                    <td className="mono" style={{ whiteSpace: "nowrap" }}>{p.triangle_count.toLocaleString()}</td>
                    <td className="mono" style={{ whiteSpace: "nowrap" }}>
                      {s1 ? (
                        <>
                          {s1.metrics.region_count ?? "-"}区 /{" "}
                          <span style={{ color: (s1.metrics.retained_triangles || 0) > 300 ? "var(--amber)" : "var(--green)" }}>
                            {s1.metrics.retained_triangles ?? "-"}
                          </span>
                        </>
                      ) : (
                        <span className="muted">未运行</span>
                      )}
                    </td>
                    <td className="mono" style={{ whiteSpace: "nowrap" }}>
                      {s2 ? (
                        <>
                          {s2.metrics.faces ?? s2.metrics.face_count ?? "-"}F /{" "}
                          <span style={{ color: "var(--red)" }}>{s2.metrics.retained_triangles ?? "-"}</span>T /{" "}
                          <span style={{ color: "var(--purple)" }}>{s2.metrics.torus_count ?? 0}</span>Tor
                          {s2.stale && <span className="badge amber" style={{ marginLeft: 4 }}>STALE</span>}
                        </>
                      ) : (
                        <span className="muted">未运行</span>
                      )}
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      {s3 ? (
                        <span className={`badge ${s3.passed ? (s3.evidence_level === "VERIFIED_FACT" ? "green" : "blue") : "red"}`}>
                          {s3.passed ? (s3.evidence_level === "VERIFIED_FACT" ? "铁证 PASS" : "快筛 PASS") : "FAIL"}
                        </span>
                      ) : (
                        <span className="muted">待验</span>
                      )}
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>{visBadge}</td>
                    <td>
                      <span className={`badge ${p.bottleneck.level}`}>{p.bottleneck.label}</span>
                    </td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      <div style={{ display: "flex", gap: 5, flexWrap: "nowrap" }}>
                        <button className="primary" style={{ whiteSpace: "nowrap" }} onClick={() => onSelectAndInspect(p.part_id, "compare")}>
                          📸 卷帘认证
                        </button>
                        <button style={{ whiteSpace: "nowrap" }} onClick={() => onSelectAndInspect(p.part_id, "graph")}>
                          🧬 知识谱系
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
};
