# Mesh2BRep Studio (Apache-2.0)

> **100% 离线零联网 · 纯 CPU 开箱即用 · 面向人类工程师与多 Agent 协作共研的开源 STL → STEP 逆向重建工作台与视觉认证驾驶舱**

---

## 核心亮点

1. **🏭 纯 CPU 解析级 STL → STEP 重建内核（零 PyTorch、零显卡、零商用内核依赖）**
   - 内置自包含开源求解器 `engine/solvers/wave6/`：
     - **神经网络蒸馏法线去噪（`seg_heuristic_normal_denoise`）**：仅 241 行纯 NumPy/SciPy、零权重、严格 SO(3) 旋转与尺度不变，基于三角不等式证明 0 特征棱翻转，显著提升圆角环面识别并自动带全分割守卫回滚。
     - **全解耦 Stage 1 & Stage 2 原子算子流水线（LLVM-Pass 风格）**：涵盖微拔模同轴子午线分割（`seg_coaxial_meridian_split`）、窄弧倒角圆锥拟合（`seg_coaxial_narrow_arc_cone`）、纯 CPU FP64 `DiffGlobFit v2` + `GlobFit` 约束正则化、全 360° 周期圆柱/圆锥无缝单面合并（`pass_periodic_surface_unify`）、精确二次曲线与异面交线压缩（`pass_exact_curve_compact`）及局部剥离/降级救援等完整算子链（详见 [docs/ATOMIC_PASS_GUIDE.md](./docs/ATOMIC_PASS_GUIDE.md)）。
     - **严格隔离的可选非初等 B 样条拟合开关**：默认**严格纯解析零样条**（仅平面、圆柱、圆锥、球面、环面）；遇到螺旋齿或双曲鞍面等真实非初等曲面时可手动勾选开启，严格与解析回退碎面隔离，绝不滥用样条掩盖解析缺陷。
     - **可选 Cython/LAPACK 拟合加速**：源码提供 `engine/solvers/wave6/v2_seg/_fit_kernels.pyx` 与 `build_kernels.py`；未编译时自动无缝回退纯 NumPy。

2. **🔍 专业 CAD 级 3D 点线面交互检视 + 自动重建质量报告**
   - 拖入 `.stl` 默认显示原始三角面，支持白天/夜晚双主题、Stage 0 原始网格 / Stage 1 分割着色 / Stage 2 重建 STEP 一键切换、实时进度条与结构化「运行信息」抽屉（不暴露黑框命令行）。
   - **3D 视口直接点选任意面、拓扑边或顶点**：实时查看几何类型、半径/锥角/容差、来源 Stage 1 区域与逐面算子溯源；若出现解析面回退自动标红并弹告警。
   - **重建完成自动生成质量报告**（`quality_report.json` + `.md`）：提供 `A+ / A / B / F` 综合评级、网格压缩比、STL↔STEP 双向 Hausdorff 偏差、水密性与自由边、体积守恒、曲面面积占比、高边数热点面排查表及算子耗时明细，支持系统原生对话框一键导出 `.step`、锁相机四视图 `.png` 与 `.md / .json` 质量报告。

3. **🔒 100% 离线零联网与隐私边界**
   - 前端（React + TypeScript + Three.js）全量本地静态打包，零 CDN、零遥测、双重 CSP 锁死（`default-src 'self'; connect-src 'self' http://127.0.0.1:*`）。
   - 后端仅监听 `127.0.0.1` 本地回环，文件下载接口严格沙箱限制在本地 `data_dir` 内。

4. **🧬 三阶段知识谱系 + 真 Z-Buffer 四视图卷帘认证 + AI 开放调试驾驶舱**
   - 严格隔离 **Stage 1 分割 (`SegNode`) → Stage 2 重建 (`BrepNode`) → Stage 3 验真 (`VerifyNode`)**；上游变更或人工视觉打回自动级联标记下游 **`STALE`**，下游迭代自动复用缓存 `SegNode`，并支持按命中算子/特征指纹做 **L2 定向回归**。
   - **锁相机四视图卷帘对比与人工视觉打回**：一键生成结构化 AI 修复工单并附带截图指针。
   - **本地 AI 开放调试接口（10 工具标准 Stdio MCP + Loopback HTTP API）**：支持任何本地 AI 编程代理（Codex / Claude Code / Antigravity 等）接入排查瓶颈、编写独立 `AtomicPass` 算子并经 L1/L2/L3 回归验证后向社区贡献 PR（详见 [AGENTS.md](./AGENTS.md)）。

---

## 快速开始

### 1. 安装 Python 依赖（推荐 Python 3.11+）
```powershell
pip install -r requirements.txt
```
*(可选：如需进一步加速 Stage 1 拟合，可在本机编译 Cython 扩展 `python engine/solvers/wave6/v2_seg/build_kernels.py`；不编译也能全功能运行并通过全部单测。)*

### 2. 运行自动化单元测试（212 项全链路校验）
```powershell
python -m unittest discover -s engine/tests -v
```

### 3. 启动桌面应用 / 编译跨平台原生程序
- **Windows 快速启动**：运行 [`scripts/Mesh2BRep-Studio.cmd`](./scripts/Mesh2BRep-Studio.cmd)（已编译 Tauri `.exe` 时直接拉起原生窗体，否则自动启动本地离线引擎并用独立应用窗口打开）。
- **从源码编译 Tauri v2 原生桌面程序**：
  ```powershell
  npm --prefix frontend install
  npm --prefix frontend run build
  cargo build --manifest-path src-tauri/Cargo.toml --release
  ```
  *(Windows / Linux / macOS 三端构建与全量单测由 [`.github/workflows/build-release.yml`](./.github/workflows/build-release.yml) 在 GitHub Actions 自动校验。)*

---

## 仓库结构
- `engine/`：本地离线 HTTP 服务、三阶段流水线、知识谱系 SQLite、自动质量报告、Stdio MCP 桥接与 `solvers/wave6/` 原子重建内核；
- `engine/tests/`：212 项覆盖 Stage 1/2/3 原子算子、SO(3) 不变量、事务回滚、质量报告与 HTTP/MCP 接口的自动化测试；
- `frontend/`：React + TypeScript + Three.js 离线前端（简洁重建模式 + AI 调试与视觉认证驾驶舱）；
- `src-tauri/`：Tauri v2 轻量跨平台原生桌面壳；
- `docs/`：[系统架构](./docs/ARCHITECTURE.md)、[AtomicPass 算子开发与三级回归指南](./docs/ATOMIC_PASS_GUIDE.md)、[算子改进报告规范 v1](./docs/OPERATOR_REPORT_SPEC.md)、[工程墓碑防踩坑录](./docs/TOMBSTONES.md)、[12 小时多路 Codex 算子优化实录](./docs/CODEX_12H_OPTIMIZATION_REPORT.md)、[3 小时多路 AGY 算子优化实录](./docs/AGY_3H_OPTIMIZATION_REPORT.md)。

---

## 开源协议与致谢
- 本项目基于 **Apache License 2.0** 开源，详见 [LICENSE](./LICENSE)、[NOTICE](./NOTICE) 与 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
- 核心开源依赖：React / Three.js / Trimesh（MIT）、Tauri v2 / serde（MIT / Apache-2.0）、NumPy / SciPy（BSD-3-Clause）、Pillow（HPND）、Open CASCADE Technology（LGPL-2.1 with OCCT Exception）与 OCP（Apache-2.0）。
- 设计灵感致谢：三阶段内容寻址知识谱系与上游变更 `STALE` 级联失效思想受 Danus 系统启发；本地 AI 调试桥遵循开放 MCP（Model Context Protocol）JSON-RPC 规范（零第三方 SDK 依赖）。
