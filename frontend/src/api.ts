import type {
  FactNode,
  HealthInfo,
  JobsSnapshot,
  MeshPayload,
  NeuralModelPack,
  OperatorPack,
  OperatorReportPayload,
  OperatorReportValidation,
  PartRecord,
  QualityReport,
  VisualTicket,
} from "./types";

let ENGINE_BASE = "http://127.0.0.1:18765";

export async function initEngineBase(): Promise<string> {
  // 1. Inside Tauri v2 shell, query the dynamically assigned loopback port from Rust!
  const w = window as any;
  const invokeFn = w.__TAURI__?.core?.invoke || w.__TAURI_INTERNALS__?.invoke;
  if (typeof invokeFn === "function") {
    try {
      const url: string = await invokeFn("get_engine_url");
      if (url && url.startsWith("http://127.0.0.1:")) {
        ENGINE_BASE = url;
        return ENGINE_BASE;
      }
    } catch {
      // fall through
    }
  }
  // 2. When served directly from the Python engine static dir on 127.0.0.1
  if (window.location.hostname === "127.0.0.1" && window.location.port && window.location.port !== "1420") {
    ENGINE_BASE = window.location.origin;
  }
  return ENGINE_BASE;
}

export function getEngineBase(): string {
  return ENGINE_BASE;
}

export function setEngineBase(url: string): void {
  if (url && url.startsWith("http://127.0.0.1:")) {
    ENGINE_BASE = url;
  }
}

export async function restartLocalEngine(): Promise<{ mode: "tauri_process_restart" | "in_process_reload"; url: string; detail: string }> {
  const w = window as any;
  const invokeFn = w.__TAURI__?.core?.invoke || w.__TAURI_INTERNALS__?.invoke;

  // 1. Inside Tauri v2 desktop app: terminate old Python child process and spawn a fresh one WITHOUT closing the window!
  if (typeof invokeFn === "function") {
    const newUrl: string = await invokeFn("restart_engine");
    if (newUrl && newUrl.startsWith("http://127.0.0.1:")) {
      ENGINE_BASE = newUrl;
    }
    // Wait briefly until /api/health responds cleanly on the new port
    let lastErr = "";
    for (let i = 0; i < 20; i++) {
      try {
        const h = await reqJson<HealthInfo>("/api/health");
        return {
          mode: "tauri_process_restart",
          url: ENGINE_BASE,
          detail: `全新本地引擎进程就绪（PID=${h.engine_pid ?? "?"} · 端口 ${h.port} · 已加载 ${h.enabled_operator_pack_count ?? 0} 个算子包）`,
        };
      } catch (e: any) {
        lastErr = e?.message || String(e);
        await new Promise((r) => setTimeout(r, 200));
      }
    }
    throw new Error(`新引擎启动后健康检查失败: ${lastErr}`);
  }

  // 2. Browser-served fallback: hot-reload core pass modules + all imported operator packs in place
  const res = await reqJson<{
    ok: boolean;
    engine_pid: number;
    loaded_count: number;
    reloaded_core_modules: number;
    passes_count: number;
  }>("/api/engine/reload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: "{}",
  });
  return {
    mode: "in_process_reload",
    url: ENGINE_BASE,
    detail: `已热重载引擎核心模块 (${res.reloaded_core_modules}) 与 ${res.loaded_count} 个外部算子包（PID=${res.engine_pid}，无需关闭页面）`,
  };
}

export function fileUrl(absPath: string, download = false): string {
  if (!absPath) return "";
  const q = new URLSearchParams({ path: absPath });
  if (download) q.set("download", "1");
  return `${ENGINE_BASE}/api/files?${q.toString()}`;
}

export async function exportLocalFile(
  absPath: string,
  suggestedName?: string
): Promise<{ status: "saved" | "cancelled"; path?: string }> {
  if (!absPath) throw new Error("没有可导出的文件");
  const fallbackName = suggestedName || absPath.split(/[\\/]/).pop() || "export.step";
  const w = window as any;
  const invokeFn = w.__TAURI__?.core?.invoke || w.__TAURI_INTERNALS__?.invoke;

  // 1. Inside Tauri v2 desktop app: open native Windows "Save As" dialog and copy file directly!
  if (typeof invokeFn === "function") {
    const res: string = await invokeFn("export_file_dialog", {
      srcPath: absPath,
      suggestedName: fallbackName,
    });
    if (res === "cancelled") {
      return { status: "cancelled" };
    }
    return { status: "saved", path: res };
  }

  // 2. Standalone browser fallback: fetch Blob and trigger <a download>
  const resp = await fetch(fileUrl(absPath, true));
  if (!resp.ok) throw new Error(`下载失败 (HTTP ${resp.status})`);
  const blob = await resp.blob();
  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = objUrl;
  a.download = fallbackName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(objUrl), 5000);
  return { status: "saved", path: fallbackName };
}

async function reqJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${ENGINE_BASE}${path}`, init);
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data?.error || `HTTP ${res.status}`);
  }
  return data as T;
}

export const api = {
  health: () => reqJson<HealthInfo>("/api/health"),
  listParts: () => reqJson<{ parts: PartRecord[] }>("/api/parts"),
  generateSynthetic: () =>
    reqJson<{ parts: PartRecord[] }>("/api/parts/generate-synthetic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  importStlPath: (stl_path: string) =>
    reqJson<{ part: PartRecord }>("/api/parts/import-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stl_path }),
    }),
  uploadFile: async (file: File, kind: "stl" | "step" | "model" | "operator", extra?: Record<string, string>) => {
    const q = new URLSearchParams({ kind, filename: file.name, ...(extra || {}) });
    const buf = await file.arrayBuffer();
    const res = await fetch(`${ENGINE_BASE}/api/upload?${q.toString()}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(file.name) },
      body: buf,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data?.error || `Upload failed (${res.status})`);
    return data;
  },
  runPipeline: (payload: {
    part_id: string;
    stages?: string[];
    parent_seg_id?: string;
    parent_brep_id?: string;
    label?: string;
    options?: Record<string, any>;
    pin_step?: boolean;
  }) =>
    reqJson<{ part_id: string; seg_node?: FactNode; brep_node?: FactNode; verify_node?: FactNode }>("/api/pipeline/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  startJob: (payload: {
    part_id: string;
    stages?: string[];
    parent_seg_id?: string;
    parent_brep_id?: string;
    label?: string;
    options?: Record<string, any>;
    pin_step?: boolean;
  }) =>
    reqJson<{ job_id: string; status: string; part_id: string; part_name: string }>("/api/jobs/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getJobStatus: (since_id = 0) =>
    reqJson<JobsSnapshot>(since_id > 0 ? `/api/jobs/status?since_id=${since_id}` : "/api/jobs/status"),
  clearJobLogs: () =>
    reqJson<{ ok: boolean }>("/api/jobs/clear-logs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  deletePart: (part_id: string) =>
    reqJson<{ ok: boolean; deleted: string; display_name: string }>(`/api/parts/${encodeURIComponent(part_id)}`, {
      method: "DELETE",
    }),
  getQualityReport: (part_id: string) =>
    reqJson<QualityReport>(`/api/parts/${encodeURIComponent(part_id)}/quality-report`),
  importExistingStep: (payload: {
    part_id: string;
    step_path: string;
    label: string;
    eval_json_path?: string;
    code_sha?: string;
  }) =>
    reqJson<{ brep_node: FactNode; verify_node?: FactNode }>("/api/artifacts/import-step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getFactGraph: (part_id?: string) =>
    reqJson<{ nodes: FactNode[]; edges: { from: string; to: string; stale: boolean }[]; tickets: VisualTicket[] }>(
      part_id ? `/api/fact-graph?part_id=${encodeURIComponent(part_id)}` : "/api/fact-graph"
    ),
  certifyNode: (node_id: string, status: FactNode["visual_status"], note: string) =>
    reqJson<{ node: FactNode; cascaded_stale: number; ticket_id: number | null }>(`/api/nodes/${encodeURIComponent(node_id)}/certify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status, note }),
    }),
  togglePin: (node_id: string, pinned: boolean) =>
    reqJson<{ node: FactNode }>(`/api/nodes/${encodeURIComponent(node_id)}/pin`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pinned }),
    }),
  listTickets: (status?: string) =>
    reqJson<{ tickets: VisualTicket[] }>(status ? `/api/tickets?status=${encodeURIComponent(status)}` : "/api/tickets"),
  resolveTicket: (ticket_id: number, status = "resolved") =>
    reqJson<{ ok: boolean; tickets: VisualTicket[] }>(`/api/tickets/${ticket_id}/resolve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    }),
  listModels: () => reqJson<{ models: NeuralModelPack[] }>("/api/models"),
  toggleModel: (model_id: string, enabled: boolean) =>
    reqJson<{ model: NeuralModelPack; models: NeuralModelPack[] }>(`/api/models/${encodeURIComponent(model_id)}/toggle`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    }),
  deleteModel: (model_id: string) =>
    reqJson<{ ok: boolean; models: NeuralModelPack[] }>(`/api/models/${encodeURIComponent(model_id)}`, {
      method: "DELETE",
    }),
  updateAiDebugSettings: (payload: { ai_debug_enabled?: boolean; external_plugin?: string }) =>
    reqJson<{ ai_debug_enabled: boolean; external_plugin: string }>("/api/settings/ai-debug", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listPasses: () =>
    reqJson<{
      passes: {
        name: string;
        category: string;
        version: string;
        priority: number;
        phase?: string;
        source?: "builtin" | "operator_pack" | string;
        target_features: string[];
        matched_part_ids: string[];
        matched_count: number;
      }[];
    }>("/api/passes"),
  listOperators: () =>
    reqJson<{ operators: OperatorPack[]; reload_generation: number; active_fingerprint: string }>("/api/operators"),
  toggleOperator: (op_id: string, enabled: boolean) =>
    reqJson<{ operator: OperatorPack; operators: OperatorPack[] }>(
      `/api/operators/${encodeURIComponent(op_id)}/toggle`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled }),
      }
    ),
  deleteOperator: (op_id: string) =>
    reqJson<{ ok: boolean; operators: OperatorPack[] }>(`/api/operators/${encodeURIComponent(op_id)}`, {
      method: "DELETE",
    }),
  reloadOperators: () =>
    reqJson<{
      reload_generation: number;
      loaded_count: number;
      errors: { id: string; name: string; error: string }[];
      active_fingerprint: string;
      operators: OperatorPack[];
    }>("/api/operators/reload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }),
  getOperatorReport: (op_id: string) =>
    reqJson<OperatorReportPayload>(`/api/operators/${encodeURIComponent(op_id)}/report`),
  getOperatorReportTemplate: (visual_mode: "public_images" | "redacted_private_with_synthetic_proof" = "public_images") =>
    reqJson<{ filename: string; markdown: string }>(
      `/api/operators/report-template?visual_mode=${encodeURIComponent(visual_mode)}`
    ),
  validateOperatorReport: (markdown: string) =>
    reqJson<OperatorReportValidation>("/api/operators/validate-report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ markdown }),
    }),
  impactRerun: (payload: { pass_name?: string; feature_tag?: string; dry_run?: boolean; label?: string }) =>
    reqJson<{
      dry_run: boolean;
      selector: { pass_name: string; feature_tag: string };
      matched_count: number;
      skipped_count: number;
      skipped_part_ids: string[];
      results: { part_id: string; display_name: string; ok: boolean; reused_seg?: boolean; error?: string }[];
    }>("/api/pipeline/impact-rerun", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  batchRerunStale: (part_ids?: string[]) =>
    reqJson<{ count: number; results: { part_id: string; ok: boolean; passed?: boolean; error?: string }[] }>(
      "/api/pipeline/batch-rerun-stale",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(part_ids ? { part_ids } : {}),
      }
    ),
  cleanupStorage: () =>
    reqJson<{ deleted_nodes: number; freed_mb: number; storage: { asset_mb: number; node_count: number; pinned_count: number; cleanable_count: number } }>(
      "/api/storage/cleanup",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      }
    ),
  fetchMesh: async (meshPath: string): Promise<MeshPayload> => {
    const res = await fetch(fileUrl(meshPath));
    if (!res.ok) throw new Error(`Failed loading mesh (${res.status})`);
    return (await res.json()) as MeshPayload;
  },
};
