# Mesh2BRep Studio — System Architecture

## 1. Strict Privacy & Offline-Only Boundary
- **Frontend (`frontend/`)**: React + TypeScript + Three.js, statically bundled into `frontend/dist/` with **zero external CDN links, zero analytics, zero telemetry**.
- **Desktop Shell (`src-tauri/`)**: Tauri v2 thin Rust shell enforcing strict Content Security Policy:
  ```text
  default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline';
  img-src 'self' data: blob: http://127.0.0.1:*;
  connect-src 'self' http://127.0.0.1:*;
  ```
- **Local Engine (`engine/`)**: Pure-Python `ThreadingHTTPServer` bound strictly to `127.0.0.1` loopback, plus a zero-dependency `stdio` MCP bridge (`engine/mcp_bridge.py`).

## 2. Danus-Style 3-Stage Content-Addressed Fact-Graph
```text
Source STL (Part, sha256)
  └── Stage 1: SegNode    (depends_on: STL + seg_code_sha + enabled optional neural packs)
        │  - Caches seg_snapshot / seg_opt.pkl for downstream reuse
        │  - Renders locked-camera 4-view `seg_4view.png` (Red = unsegmented residuals)
        │  - Rejecting Stage 1 or producing a new SegNode auto-marks old descendants STALE!
        ▼
      Stage 2: BrepNode   (depends_on: SegNode + brep_code_sha)
        │  - Produces `.step` (pinned for milestones/certified nodes) + 3D WebGL `brep.mesh.json`
        │  - Renders locked-camera 4-view `brep_4view.png` (Dark topology edges + Red retained tris)
        ▼
      Stage 3: VerifyNode (depends_on: BrepNode + verifier_sha)
           - Objective Gate: `HYPOTHESIS` (fast screen) vs `VERIFIED_FACT` (deterministic OCCT/dual-kernel)
           - Human Visual Gate: `pending` -> `certified ✅` | `rejected_stage1 ❌` | `rejected_stage2 ❌`
           - Rejections automatically emit structured tickets into `visual_tickets` for external AI agents!
```

## 3. Algorithm-Agnostic Plugin Protocol (`engine/protocol.py`)
Mesh2BRep Studio does **not** hardcode any proprietary reconstruction algorithm or commercial CAD kernel. Any external Python module exporting one or more factory functions:
- `create_stage1() -> Stage1Segmenter`
- `create_stage2() -> Stage2Builder`
- `create_stage3() -> Stage3Verifier`

can be hot-mounted via `--plugin <path.py>` or in the **AI Debug Panel** UI.

## 4. Optional Drag-and-Drop Neural Model Packs (`engine/model_registry.py`)
- Base app ships with **0 neural weights** and **0 PyTorch dependency** (~compact pure-CPU analytical baseline).
- Users optionally download `.cadmodel.zip` (containing `model_manifest.json` + `.onnx` weights) and drag it straight into the app window.
- Studio verifies archive safety (Zip-Slip guard) and exact SHA-256 digest before enabling the local toggle switch.
