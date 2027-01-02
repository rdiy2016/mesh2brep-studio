# AGENTS.md — AI Contributor & Debugging Constitution (Mesh2BRep Studio)

Welcome, AI agent! This repository (`Mesh2BRep Studio`, Apache-2.0) is designed from day one for **human + multi-agent collaborative CAD reconstruction research**. Follow these strict rules before modifying any algorithm or submitting a PR:

## 1. Strict Privacy & Offline-Only Law
- **NEVER add outbound HTTP calls, CDN links, telemetry, analytics, or auto-updaters** to `frontend/`, `src-tauri/`, or `engine/`.
- All UI dependencies (React, Three.js, CSS) must be bundled locally. The desktop shell enforces strict CSP (`default-src 'self'; connect-src 'self' http://127.0.0.1:*`).
- Never commit private/copyrighted STL files or commercial CAD kernel binaries/licenses.

## 2. Three-Stage Separation & Fact-Graph Discipline
Mesh2BRep reconstruction is strictly decoupled into 3 stages backed by a Danus-style content-addressed Fact-Graph (`engine/fact_graph.py`):
1. **Stage 1 (`seg`)**: Primitive segmentation & optional drag-and-drop neural priors (`engine/protocol.py: Stage1Segmenter`).
2. **Stage 2 (`brep`)**: Analytic regularization, vertex resolution, B-Rep sewing & QEM/N-gon simplification (`Stage2Builder`).
3. **Stage 3 (`verify`)**: Deterministic read-only OCCT verification (`Stage3Verifier`) + locked-camera 4-view visual certification screenshots + optional external verifier hooks.

**Causality Rules**:
- Never patch Stage 2 to mask a broken Stage 1 segmentation! Check the part's Stage 1 `seg_4view.png` and human feedback tickets first.
- When Stage 1 changes (`seg_code_sha` changes), downstream Stage 2/3 nodes referencing the old `SegNode` are automatically marked **`STALE`** by the Fact-Graph — re-verify them before claiming gains.
- Distinguish **`HYPOTHESIS`** (fast/OCCT-only screening) from **`VERIFIED_FACT`** (full deterministic verification + human visual certification `✅`).

## 3. Universal Geometric Invariants & Operator Report Spec (Anti-Overfit)
- **STRICTLY FORBIDDEN**: Branching on filename, `part_id`, region index, or hardcoded bounding-box thresholds tuned to a single benchmark part.
- Every new/updated operator PR or `.oppack.zip` release MUST obey **`docs/OPERATOR_ARCHITECTURE_SPEC.md`** (5-stage contract, one-operator-one-file registry rule, metadata immutability, Smooth-CC All-or-Nothing law, and non-elementary read-only passthrough — enforced by `engine/tests/test_operator_architecture_contracts.py`) and include a compliant `OPERATOR_REPORT.md` following `docs/OPERATOR_REPORT_SPEC.md` (verified via `python -m engine.cli validate-report <path>`):
  - **Public/Synthetic Parts (`public_images`, recommended)**: attach locked-camera before/after 4-view + zoom PNG comparisons locally under `images/`.
  - **Confidential/Private Parts (`redacted_private_with_synthetic_proof`)**: screenshots of proprietary parts may be omitted, PROVIDED sample IDs are anonymized (`PRIVACY_SCAN: leaks=0`), full A/B quantitative tables + local visual verification statements are included, and a public synthetic micro-fixture unit test proves the fix.

## 4. How to Talk to the Local Debugging Cockpit
When the user turns on **AI Debug Mode** in Mesh2BRep Studio (loopback `127.0.0.1` only), you can either:
- Connect via **MCP (`stdio`)**: `<python_exe> -m engine.mcp_bridge --data-dir <workspace_data>` (with `cwd` set to the repository root; copy the exact ready-to-use JSON snippet from the UI's *AI 调试接口* tab).
  - **10 Standard MCP Tools** (stdout FD 1 isolated against OCCT C++ banners):
    - `cad_get_status` — Engine health, OCCT readiness, part/ticket counts & storage stats
    - `cad_list_assets` — All parts with latest 3-stage metrics & bottleneck attribution
    - `cad_get_fact_graph` — 3-stage 知识谱系 DAG, STALE cascade flags, hit AtomicPasses & feature tags
    - `cad_run_stage` — Execute Stage 1/2/3 (pass `parent_seg_id` to reuse cached Stage 1!)
    - `cad_get_human_feedback` — Open human visual rejection tickets & screenshot paths
    - `cad_resolve_ticket` — Mark a visual rejection ticket `resolved` or `wontfix`
    - `cad_list_models` — Installed optional offline neural model packs
    - `cad_import_step` — Register externally built `.step` + `.eval.json` for visual certification
    - `cad_list_passes` — List registered `AtomicPass` operators & matched part counts
    - `cad_impact_rerun` — L2 feature-routed impact regression (re-run ONLY parts hitting a pass/feature!)
- Or call the local HTTP API (`http://127.0.0.1:18765/api/...`):
  - `GET /api/health`, `/api/parts`, `/api/passes`, `/api/fact-graph?part_id=...`, `/api/tickets?status=open`, `/api/models`, `/api/files?path=...`
  - `POST /api/upload?kind=stl|step|model`, `/api/parts/generate-synthetic`, `/api/parts/import-path`, `/api/artifacts/import-step`, `/api/pipeline/run`, `/api/pipeline/batch-rerun-stale`, `/api/pipeline/impact-rerun`, `/api/nodes/{id}/certify`, `/api/nodes/{id}/pin`, `/api/tickets/{id}/resolve`, `/api/models/{id}/toggle`, `/api/storage/cleanup`, `/api/settings/ai-debug`
- For writing modular Stage 2 geometric rules (`AtomicPass`) and running L1/L2/L3 tiered regression, see `docs/ATOMIC_PASS_GUIDE.md`.
- Always read `cad_get_human_feedback` and `docs/TOMBSTONES.md` before proposing a new algorithm change!
