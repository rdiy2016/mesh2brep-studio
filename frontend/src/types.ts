export interface BBox {
  min: [number, number, number];
  max: [number, number, number];
  size: [number, number, number];
  center: [number, number, number];
  diag: number;
}

export interface FactNode {
  node_id: string;
  part_id: string;
  stage: "seg" | "brep" | "verify";
  parent_node_id: string;
  label: string;
  plugin_id: string;
  code_sha: string;
  models: string[];
  evidence_level: "HYPOTHESIS" | "VERIFIED_FACT";
  passed: boolean;
  stale: boolean;
  stale_reason: string;
  visual_status: "pending" | "certified" | "rejected_stage1" | "rejected_stage2";
  visual_note: string;
  pinned: boolean;
  artifact_path: string;
  step_path: string;
  preview_png: string;
  mesh_json_path: string;
  metrics: Record<string, any>;
  created_at: string;
}

export interface BottleneckInfo {
  stage: string;
  label: string;
  level: "green" | "blue" | "amber" | "red" | "muted";
}

export interface PartRecord {
  part_id: string;
  display_name: string;
  stl_path: string;
  stl_sha256: string;
  triangle_count: number;
  vertex_count: number;
  bbox: BBox;
  stl_preview_png: string;
  stl_mesh_json: string;
  created_at: string;
  latest_seg: FactNode | null;
  latest_brep: FactNode | null;
  latest_verify: FactNode | null;
  node_count: number;
  bottleneck: BottleneckInfo;
}

export interface VisualTicket {
  id: number;
  part_id: string;
  node_id: string;
  blame_stage: "stage1_seg" | "stage2_brep" | "stage3_verify";
  severity: string;
  summary: string;
  screenshot_path: string;
  status: "open" | "resolved" | "wontfix";
  created_at: string;
  resolved_at: string;
}

export interface NeuralModelPack {
  id: string;
  name: string;
  role: string;
  version: string;
  runtime: string;
  description: string;
  license: string;
  weights_path: string;
  sha256: string;
  size_mb: number;
  enabled: boolean;
  exists: boolean;
  installed_at: string;
}

export interface SegRegionInfo {
  region_id: number;
  kind: string;
  face_count: number;
  area_mm2: number;
  max_vertex_error_mm: number;
  max_interior_error_mm: number;
  max_normal_error_deg: number;
  centroid: [number, number, number];
  params: Record<string, any>;
  stage1_passes: string[];
}

export interface BrepFaceInfo {
  face_id: number;
  surface_type: string;
  code: number;
  is_retained_tri: boolean;
  is_fallback?: boolean;
  area_mm2: number;
  tolerance_mm: number;
  n_edges: number;
  edge_types: Record<string, number>;
  centroid: [number, number, number];
  params: Record<string, any>;
  source_region_id: number | null;
  stage1_kind: string;
  stage1_passes: string[];
  stage2_passes: string[];
  demotion_reason: string;
}

export interface BrepEdgeInfo {
  edge_id: number;
  curve_type: string;
  length_mm: number;
  radius_mm: number | null;
  tolerance_mm: number;
  adjacent_faces: number[];
  is_free: boolean;
  is_retained: boolean;
  pts: number[];
}

export interface BrepVertexInfo {
  vertex_id: number;
  xyz: [number, number, number];
  tolerance_mm: number;
  valence: number;
}

export interface MeshPayload {
  schema: string;
  triangle_count: number;
  original_triangle_count: number;
  bbox: BBox;
  surface_counts: Record<string, number>;
  brep_surface_counts?: Record<string, number>;
  brep_face_count?: number;
  positions: number[];
  normals: number[];
  face_types: number[];
  face_ids?: number[];
  edges: number[];
  retained_edges?: number[];
  seg_regions?: SegRegionInfo[];
  seg_pass_trace?: any[];
  brep_faces?: BrepFaceInfo[];
  brep_edges?: BrepEdgeInfo[];
  brep_vertices?: BrepVertexInfo[];
  fallback_face_count?: number;
  fallback_warnings?: string[];
}

export interface StorageStats {
  asset_mb: number;
  node_count: number;
  pinned_count: number;
  cleanable_count: number;
}

export interface ActivityEvent {
  id: number;
  time: string;
  level: "info" | "success" | "warn" | "error";
  phase: string;
  title: string;
  detail: string;
  part_id: string;
  progress: number | null;
}

export interface JobInfo {
  job_id: string;
  part_id: string;
  part_name: string;
  stages: string[];
  allow_bspline_freeform?: boolean;
  status: "running" | "done" | "error";
  percent: number;
  phase: string;
  message: string;
  detail?: string;
  started_at: string;
  elapsed_sec: number;
  result?: {
    part_id: string;
    seg_node_id?: string;
    brep_node_id?: string;
    verify_node_id?: string;
    verify_passed?: boolean | null;
    quality_grade?: string;
    report_md_path?: string;
  } | null;
  error?: string;
}

export interface JobsSnapshot {
  active_job: JobInfo | null;
  last_job: JobInfo | null;
  events: ActivityEvent[];
  latest_event_id: number;
}

export interface QualityReport {
  schema: string;
  generated_at: string;
  part_id: string;
  part_name: string;
  grade: "A+" | "A" | "B" | "C" | "F" | string;
  verdict_label: string;
  verdict_level: "green" | "amber" | "red";
  mode: string;
  path_used: string;
  report_json_path?: string;
  report_md_path?: string;
  summary: {
    stl_triangles: number;
    seg_regions: number;
    step_faces: number;
    compression_ratio: number;
    step_edges: number;
    step_vertices: number;
    avg_edges_per_face: number;
    exact_intersection_edges: number | null;
    chord_edges: number | null;
    free_edges: number;
    occt_valid: boolean;
    verify_passed: boolean | null;
    max_bidir_dev_mm: number;
    demoted_regions: number;
    peeled_triangles: number;
    fallback_faces: number;
    retained_triangles: number;
    bspline_faces: number;
    volume_step_mm3: number | null;
    volume_stl_mm3: number | null;
    volume_diff_pct: number | null;
    max_face_tol_mm: number;
    max_edge_tol_mm: number;
    max_vert_tol_mm: number;
    stage1_wall_sec: number;
    stage2_wall_sec: number;
    stage3_wall_sec: number;
  };
  surface_breakdown: {
    key: string;
    label: string;
    count: number;
    area_mm2: number;
    area_pct: number;
  }[];
  edge_curve_counts: Record<string, number>;
  high_edge_faces: {
    face_id: number;
    surface_type: string;
    n_edges: number;
    edge_types: Record<string, number>;
    source_region_id: number | null;
    area_mm2: number;
  }[];
  fallback_warnings: string[];
  diagnostics: { level: "success" | "warn" | "error" | "info" | string; text: string }[];
  stage1_passes: { name: string; applied: number; rolled_back: number; wall_ms: number; notes: string }[];
  stage2_passes: { name: string; applied: number; rolled_back: number; wall_ms: number; notes: string }[];
}

export interface OperatorReportValidation {
  valid: boolean;
  schema: string;
  metadata: Record<string, string>;
  visual_evidence_mode: string;
  local_images: string[];
  sections_found: number[];
  has_ab_table: boolean;
  privacy_leaks: string[];
  errors: string[];
  warnings: string[];
  report_path?: string;
}

export interface OperatorPassBrief {
  name: string;
  stage: string;
  phase: string;
  category: string;
  version: string;
  priority: number;
  target_features: string[];
}

export interface OperatorPack {
  id: string;
  name: string;
  display_name: string;
  version: string;
  stage: "stage1_seg" | "stage2_brep" | "both" | "stage3_verify" | string;
  pack_kind: "single_py" | "zip_pack" | string;
  author: string;
  license: string;
  ablation_env: string;
  description: string;
  entry_path: string;
  report_path: string;
  has_report?: boolean;
  report_validation?: OperatorReportValidation | null;
  hooks: string[];
  provided_passes: OperatorPassBrief[];
  removed_passes: string[];
  sha256: string;
  size_kb: number;
  enabled: boolean;
  exists: boolean;
  installed_at: string;
}

export interface OperatorReportPayload {
  id: string;
  name: string;
  has_report: boolean;
  report_path?: string;
  markdown: string;
  validation: OperatorReportValidation | null;
  images: { rel: string; abs_path: string }[];
}

export interface HealthInfo {
  ok: boolean;
  app: string;
  version: string;
  license: string;
  offline_only: boolean;
  bind_host: string;
  port: number;
  engine_pid?: number;
  engine_started_at?: string;
  reload_generation?: number;
  operator_pack_count?: number;
  enabled_operator_pack_count?: number;
  operator_fingerprint?: string;
  occt_available: boolean;
  pil_available: boolean;
  active_solver?: string;
  ai_debug_enabled: boolean;
  external_plugin: string;
  data_dir: string;
  python_exe?: string;
  repo_root?: string;
  storage?: StorageStats;
}

export interface TimelineStep {
  step_id: string;
  stage: "stage1" | "stage2";
  phase: string;
  pass_name: string;
  title: string;
  summary: string;
  wall_ms: number;
  applied: number;
  rolled_back: number;
  view_mode: "seg_labels" | "brep_mesh";
  mesh_path?: string;
  counts?: Record<string, number>;
  face_labels?: number[];
}

export interface PipelineTimelinePayload {
  version: string;
  seg_mesh_path: string;
  brep_mesh_path: string;
  disabled_passes: string[];
  steps: TimelineStep[];
  passes: Array<{
    pass_name: string;
    phase?: string;
    category?: string;
    guard_matched?: boolean;
    applied?: number;
    rolled_back?: number;
    wall_ms?: number;
    notes?: string;
  }>;
}

export const SURFACE_COLORS: Record<number, { key: string; label: string; hex: string }> = {
  0: { key: "plane", label: "平面 Plane", hex: "#94a3b8" },
  1: { key: "cylinder", label: "圆柱 Cylinder", hex: "#38bdf8" },
  2: { key: "cone", label: "圆锥 Cone", hex: "#22d3ee" },
  3: { key: "sphere", label: "球面 Sphere", hex: "#34d399" },
  4: { key: "torus", label: "环面 Torus", hex: "#a78bfa" },
  5: { key: "retained", label: "残余三角 Retained", hex: "#f43f5e" },
  6: { key: "bspline", label: "B样条自由面 BSpline", hex: "#fbbf24" },
  7: { key: "other", label: "其他 Other", hex: "#cbd5e1" },
  8: { key: "non_elementary", label: "非初等原网格 Non-Elem", hex: "#f97316" },
};
