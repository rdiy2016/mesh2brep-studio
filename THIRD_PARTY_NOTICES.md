# Third-Party Open-Source Notices

`Mesh2BRep Studio` is licensed under the **Apache License 2.0** (`LICENSE`).
It relies strictly on open-source components with zero proprietary CAD kernels,
zero bundled commercial binaries, and zero outbound network telemetry.

---

## 1. Python Reconstruction & Verification Engine

| Component | License | Usage & Compliance Notes |
| :--- | :--- | :--- |
| **Open CASCADE Technology (OCCT)** | **LGPL-2.1 with OCCT Exception** | Dynamically loaded at runtime via `OCP` (never statically linked into closed-source binaries). Source & license: https://dev.opencascade.org/resources/licensing |
| **OCP (CadQuery Python bindings for OCCT)** | Apache-2.0 | Runtime Python wrapper for OCCT: https://github.com/CadQuery/OCP |
| **NumPy** | BSD-3-Clause | Core numerical geometry & Z-buffer rasterizer: https://numpy.org |
| **SciPy** | BSD-3-Clause | Nonlinear least-squares, FP64 L-BFGS-B (`DiffGlobFit v2` pure-CPU port) & sparse solvers (used by Wave 6.2 industrial solver): https://scipy.org |
| **Trimesh** | MIT | Watertight triangle mesh preprocessing (used by Wave 6.2 industrial solver): https://trimesh.org |
| **Pillow (PIL)** | MIT-CMU / HPND | Optional offline locked-camera 4-view PNG snapshot renderer: https://python-pillow.org |

*(All other engine modules use the Python Standard Library: `sqlite3`, `http.server`, `zipfile`, `json`, `pathlib`, etc.)*

---

## 2. Frontend Web UI (Bundled 100% Offline)

| Component | License | Usage |
| :--- | :--- | :--- |
| **React & React DOM** | MIT | Desktop & Cockpit UI framework: https://react.dev |
| **Three.js** | MIT | Offline WebGL interactive 3D CAD & mesh viewport: https://threejs.org |
| **Vite & TypeScript** *(build-time only)* | MIT / Apache-2.0 | Offline frontend static bundler & type checker |

---

## 3. Native Cross-Platform Desktop Shell

| Component | License | Usage |
| :--- | :--- | :--- |
| **Tauri v2** | MIT / Apache-2.0 | Lightweight native window shell & IPC bridge: https://v2.tauri.app |
| **serde / serde_json** | MIT / Apache-2.0 | Local configuration & IPC serialization |

*(On Windows, the desktop shell uses system-provided WebView2 Runtime and Win32 `comdlg32` for native Save As dialogs.)*

---

## 4. Open Standards, Algorithms & Design Acknowledgements

- **Model Context Protocol (MCP)**: Standard JSON-RPC 2.0 stdio protocol specification (implemented directly via Python stdlib with zero third-party SDK dependencies).
- **Danus**: The 3-stage content-addressed knowledge lineage (`知识谱系` / Fact-Graph) and upstream-change `STALE` cascade invalidation pattern were inspired by Danus.
- **GlobFit & Elementary Geometric Primitives**: Plane / cylinder / cone / sphere / torus fitting and coaxial/coplanar/tangent regularization draw on standard computational geometry literature (Li et al., *GlobFit*, SIGGRAPH 2011; Christer Ericson, *Real-Time Collision Detection* for exact point-to-triangle projection).
