import React, { useEffect, useMemo, useState } from "react";
import { api, fileUrl } from "../api";
import type { FactNode, PartRecord } from "../types";
import { Viewport3D } from "./Viewport3D";

interface Props {
  part: PartRecord | null;
  nodes: FactNode[];
  onCertified: () => void;
  onToast: (msg: string) => void;
}

type QuadMode = "all" | "front" | "right" | "top" | "iso";

export const VisualCompare: React.FC<Props> = ({ part, nodes, onCertified, onToast }) => {
  const [sliderPct, setSliderPct] = useState(50);
  const [note, setNote] = useState("");
  const [show3D, setShow3D] = useState(false);
  const [zoomImg, setZoomImg] = useState<{ title: string; url: string } | null>(null);
  const [zoomQuad, setZoomQuad] = useState<QuadMode>("all");

  // Note: `nodes` arrives from FactGraphDB in `created_at DESC` (newest FIRST!).
  const imageChoices = useMemo(() => {
    if (!part) return [];
    const list: { id: string; label: string; png: string; mesh: string; node?: FactNode }[] = [];
    if (part.stl_preview_png) {
      list.push({
        id: "src_stl",
        label: `Stage 0 · 原始 STL (${part.display_name})`,
        png: part.stl_preview_png,
        mesh: part.stl_mesh_json,
      });
    }
    for (const n of nodes) {
      if (n.preview_png) {
        const shortId = n.node_id.slice(-8);
        const hm = (n.created_at || "").slice(11, 16);
        list.push({
          id: n.node_id,
          label: `[${n.stage.toUpperCase()}] ${n.label} · ${shortId}${hm ? ` @${hm}` : ""}${n.stale ? " ⚠️STALE" : ""}`,
          png: n.preview_png,
          mesh: n.mesh_json_path,
          node: n,
        });
      }
    }
    return list;
  }, [part, nodes]);

  const [leftId, setLeftId] = useState("");
  const [rightId, setRightId] = useState("");

  // Reset selections cleanly whenever switching parts so stale IDs never linger
  useEffect(() => {
    setLeftId("");
    setRightId("");
    setZoomImg(null);
  }, [part?.part_id]);

  // P0-2 FIX: Default candidate (`rightItem`) MUST be the NEWEST verify/brep node (NOT the oldest last element!),
  // so signing off here immediately stays 100% in sync with CockpitMatrix `latest_*`!
  const defaultRight = useMemo(() => {
    const newestVerifyOrBrep = imageChoices.find(
      (c) => c.node && (c.node.stage === "verify" || c.node.stage === "brep")
    );
    return newestVerifyOrBrep || imageChoices[1] || imageChoices[0] || null;
  }, [imageChoices]);

  const leftItem = imageChoices.find((x) => x.id === leftId) || imageChoices[0] || null;
  const rightItem = imageChoices.find((x) => x.id === rightId) || defaultRight;
  const targetNode =
    rightItem?.node ||
    nodes.find((n) => n.stage === "verify") ||
    nodes.find((n) => n.stage === "brep") ||
    nodes[0] ||
    null;

  // P1-4 FIX: Only allow "Reject Stage 1" when an upstream Stage 1 SegNode actually exists!
  const hasUpstreamSeg = useMemo(() => {
    if (!part) return false;
    return Boolean(part.latest_seg || nodes.some((n) => n.stage === "seg"));
  }, [part, nodes]);

  const doCertify = async (status: FactNode["visual_status"]) => {
    if (!targetNode) return;
    // P1-5 FIX: Blur any focused text input before async re-render to avoid Range.setEnd IndexSizeError
    if (document.activeElement instanceof HTMLElement) {
      document.activeElement.blur();
    }
    try {
      const res = await api.certifyNode(targetNode.node_id, status, note);
      if (status === "certified") {
        onToast(`✅ 已通过人工截图认证并永久锁定 STEP (${targetNode.node_id})！`);
      } else if (status === "rejected_stage1") {
        onToast(`❌ 已打回 Stage 1 分割！自动将 ${res.cascaded_stale} 个下游节点标为 STALE 并生成 AI 工单 #${res.ticket_id}`);
      } else if (status === "rejected_stage2") {
        onToast(`❌ 已打回 Stage 2 重建！已生成结构化 AI 修复工单 #${res.ticket_id}`);
      }
      setNote("");
      onCertified();
    } catch (e: any) {
      onToast("操作失败: " + (e.message || e));
    }
  };

  const openZoom = (title: string, pngPath: string, initialQuad: QuadMode = "all") => {
    if (!pngPath) return;
    setZoomQuad(initialQuad);
    setZoomImg({ title, url: fileUrl(pngPath) });
  };

  // Pure CSS quadrant crop/zoom on the 2x2 locked-camera 4-view PNG!
  const quadTransform = (q: QuadMode): React.CSSProperties => {
    if (q === "front") return { transform: "scale(1.96) translate(24%, 23%)", transformOrigin: "center center" };
    if (q === "right") return { transform: "scale(1.96) translate(-24%, 23%)", transformOrigin: "center center" };
    if (q === "top") return { transform: "scale(1.96) translate(24%, -25%)", transformOrigin: "center center" };
    if (q === "iso") return { transform: "scale(1.96) translate(-24%, -25%)", transformOrigin: "center center" };
    return { transform: "scale(1)", transformOrigin: "center center" };
  };

  if (!part) {
    return <div className="card muted">请先在「三阶段热力矩阵」或「简洁模式」选择一个零件进入视觉对比与截图认证。</div>;
  }

  return (
    <div>
      {/* 3-Stage Side-by-Side Locked-Camera Strip */}
      <div className="card">
        <div className="card-hd">
          <h3>🎞️ 同相机三阶段对比全景（{part.display_name}）</h3>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button className={show3D ? "primary" : ""} onClick={() => setShow3D((v) => !v)}>
              {show3D ? "🖼️ 返回静态四视图" : "🧊 开启 3D 交互检视中间 STEP"}
            </button>
          </div>
        </div>

        {show3D ? (
          <div style={{ height: "60vh", minHeight: 340 }}>
            <Viewport3D
              meshPath={rightItem?.mesh || part.stl_mesh_json}
              title={`3D 检视 · ${rightItem?.label || part.display_name}`}
              layer={
                rightItem?.node?.stage === "brep" || rightItem?.node?.stage === "verify"
                  ? "brep"
                  : rightItem?.node?.stage === "seg"
                  ? "seg"
                  : "stl"
              }
              stlTriangleCount={part.triangle_count}
              brepFaceCount={rightItem?.node?.metrics?.faces ?? rightItem?.node?.metrics?.face_count}
              brepSurfaceCounts={rightItem?.node?.metrics?.surface_counts}
            />
          </div>
        ) : (
          <div className="grid-3">
            {[
              { title: "Stage 0 · 原始 STL", png: part.stl_preview_png, meta: `${part.triangle_count.toLocaleString()} tris` },
              {
                title: "Stage 1 · 分割着色（红=未分割）",
                png: part.latest_seg?.preview_png || "",
                meta: part.latest_seg ? `区域=${part.latest_seg.metrics.region_count ?? "-"} · SegRet=${part.latest_seg.metrics.retained_triangles ?? "-"}` : "未运行",
              },
              {
                title: "Stage 2 · 重建 STEP（深线=拓扑边，红=残余三角）",
                png: part.latest_brep?.preview_png || "",
                meta: part.latest_brep ? `F=${part.latest_brep.metrics.faces ?? "-"} · TRI=${part.latest_brep.metrics.retained_triangles ?? "-"}` : "未运行",
              },
            ].map((col, idx) => (
              <div key={idx} style={{ background: "var(--bg)", border: "1px solid var(--border)", borderRadius: 8, padding: 8 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4, marginBottom: 6, fontSize: 11.5 }}>
                  <strong>{col.title}</strong>
                  <span className="mono muted">{col.meta}</span>
                </div>
                {col.png ? (
                  <img
                    src={fileUrl(col.png)}
                    alt={col.title}
                    title="点击放大并支持 FRONT / RIGHT / TOP / ISO 单象限特写"
                    onClick={() => openZoom(`${part.display_name} · ${col.title}`, col.png)}
                    style={{ width: "100%", borderRadius: 6, display: "block", cursor: "zoom-in" }}
                  />
                ) : (
                  <div className="muted" style={{ padding: 36, textAlign: "center" }}>暂无快照</div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Interactive Swipe-Slider Diff + Human Screenshot Certification Gate */}
      <div className="card">
        <div className="card-hd">
          <h3>↔️ 锁相机像素级左右卷帘对比 & 人工截图认证门禁</h3>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <span className="muted">左图(基准):</span>
            <select value={leftItem?.id || ""} onChange={(e) => setLeftId(e.target.value)} style={{ maxWidth: 250 }}>
              {imageChoices.map((c) => (
                <option key={c.id} value={c.id}>{c.label}</option>
              ))}
            </select>
            <span className="muted">右图(候选):</span>
            <select value={rightItem?.id || ""} onChange={(e) => setRightId(e.target.value)} style={{ maxWidth: 250 }}>
              {imageChoices.map((c) => (
                <option key={c.id} value={c.id}>{c.label}</option>
              ))}
            </select>
            {rightItem && (
              <button onClick={() => openZoom(`特写放大 · ${rightItem.label}`, rightItem.png, "iso")}>
                🔍 象限放大
              </button>
            )}
          </div>
        </div>

        {leftItem && rightItem ? (
          <>
            <div className="swipe-box">
              <img src={fileUrl(rightItem.png)} alt="Right Candidate" />
              <div className="swipe-overlay" style={{ clipPath: `inset(0 ${100 - sliderPct}% 0 0)` }}>
                <img src={fileUrl(leftItem.png)} alt="Left Baseline" />
              </div>
              <div className="swipe-divider" style={{ left: `${sliderPct}%` }} />
            </div>
            <div style={{ maxWidth: 780, margin: "8px auto 14px", display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <span className="badge blue">左: {leftItem.label.slice(0, 30)}</span>
              <input
                type="range"
                min={0}
                max={100}
                value={sliderPct}
                onChange={(e) => setSliderPct(Number(e.target.value))}
                style={{ flex: 1, minWidth: 140 }}
              />
              <span className="badge purple">右: {rightItem.label.slice(0, 30)}</span>
            </div>
          </>
        ) : (
          <div className="muted" style={{ padding: 14 }}>至少生成 2 张阶段/版本快照后即可使用左右卷帘对比。</div>
        )}

        {/* Human Gate Bar */}
        {targetNode && (
          <div style={{ background: "var(--bg)", border: "1px solid var(--border)", borderRadius: 8, padding: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
              <span>
                <strong>当前签收目标节点：</strong>
                <span className="badge blue mono">{targetNode.node_id}</span>{" "}
                <span className="muted">{targetNode.label}</span>
              </span>
              <span className={`badge ${targetNode.visual_status === "certified" ? "green" : targetNode.visual_status.startsWith("rejected") ? "red" : "amber"}`}>
                当前状态: {targetNode.visual_status}
              </span>
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <input
                type="text"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="填写目检备注（例如：侧壁环面碎成 4 块 / 倒角完整干净）..."
                style={{ flex: 1, minWidth: 200 }}
              />
              <button className="green" onClick={() => doCertify("certified")}>
                ✅ 截图认证通过（锁定 STEP）
              </button>
              <button
                className="danger"
                disabled={!hasUpstreamSeg}
                title={
                  hasUpstreamSeg
                    ? "打回上游 Stage 1 分割，并自动把所有依赖它的下游 B-Rep/Verify 节点标为 STALE"
                    : "当前零件为直接导入的外部 STEP，尚无上游 Stage 1 分割节点"
                }
                onClick={() => doCertify("rejected_stage1")}
              >
                ❌ 打回 Stage 1 分割（级联标废下游）
              </button>
              <button className="amber" onClick={() => doCertify("rejected_stage2")}>
                ❌ 打回 Stage 2 重建
              </button>
            </div>
          </div>
        )}
      </div>

      {/* P2-3: 4-View Quadrant Zoom Lightbox */}
      {zoomImg && (
        <div
          onClick={() => setZoomImg(null)}
          style={{
            position: "fixed",
            inset: 0,
            zIndex: 120,
            background: "rgba(5,9,18,.88)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 18,
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              background: "var(--bg2)",
              border: "1px solid var(--border)",
              borderRadius: 12,
              padding: 12,
              maxWidth: 860,
              width: "100%",
              maxHeight: "92vh",
              display: "flex",
              flexDirection: "column",
              gap: 10,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
              <strong style={{ fontSize: 13 }}>{zoomImg.title}</strong>
              <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                {(
                  [
                    ["all", "四视全览"],
                    ["front", "FRONT 前视放大"],
                    ["right", "RIGHT 右视放大"],
                    ["top", "TOP 顶视放大"],
                    ["iso", "ISO 等轴放大"],
                  ] as const
                ).map(([q, lbl]) => (
                  <button
                    key={q}
                    className={zoomQuad === q ? "primary" : ""}
                    onClick={() => setZoomQuad(q)}
                  >
                    {lbl}
                  </button>
                ))}
                <button className="danger" onClick={() => setZoomImg(null)}>
                  ✕ 关闭
                </button>
              </div>
            </div>
            <div
              style={{
                overflow: "hidden",
                borderRadius: 8,
                border: "1px solid var(--border)",
                background: "#0e131d",
                maxHeight: "76vh",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <img
                src={zoomImg.url}
                alt={zoomImg.title}
                style={{
                  width: "100%",
                  maxHeight: "75vh",
                  objectFit: "contain",
                  display: "block",
                  transition: "transform .2s ease",
                  ...quadTransform(zoomQuad),
                }}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
