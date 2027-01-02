# Mesh2BRep Studio 算子架构与开发红线规范（Operator Architecture Spec v1.0）

> 适用对象：所有人类开发者、社区 PR 贡献者，以及 Codex / Antigravity / 其他 AI Agent。
> 目标：把几何重建内核从“散落在几千行大文件里的隐式补丁”治理为**人类看得懂、界面看得见、单测守得住、AI 改不乱**的模块化算子流水线。

---

## 1. 为什么必须有这份规范？

在早期多轮探索中，为了快速验证想法，部分逻辑以 `if os.getenv("WAVE6_..._W23")` 和内联函数的形式直接写进了 `builder.py` / `segmenter.py` 主干中，带来三类工程隐患：

1. **黑盒不可观测**：人类无法一眼看出“到底是哪一个算子把大圆筒切成了 10 块”或“哪一个算子把非初等齿面抠成了 13 个碎平面”。
2. **上游语义被静默破坏**：例如正则化阶段重置 `params = {}` 时，会无声清空上游算子标注的 `is_helical_thread` / `non_elementary` 标签。
3. **非初等区“半截重建”**：自适应拆分器从螺旋螺纹、螺旋斜坡、渐开线齿面等数学上不可用初等解析面表达的光滑区里，零星抠出 1–10 片三角的假平面/假圆锥/假圆柱，导致 STEP 既不干净又频繁触发 Stage 2 降级。

本规范建立 **五段式契约 + 六条红线 + 自动化契约单测 + 驾驶舱算子时间轴**，从架构层面根治上述问题。

---

## 2. 五段式流水线契约（5-Stage Pipeline Contract）

每个算子必须明确归属以下五个阶段之一，**严禁跨阶段越权**：

| 阶段 | 所属大阶段 | 职责边界（做什么） | 明确禁止（不做什么） |
| --- | --- | --- | --- |
| **1A · 预处理与锐边提取** | Stage 1 (`pre_filter`) | 法向保边去噪、确定真实几何折边（`protected_edges`）、清理退化零面积微边 | 禁止捏造不存在的曲面类型 |
| **1B · 非初等整区拦截** | Stage 1 (`pre_decompose` & `post_select`) | 识别螺旋螺纹（`HelicalThreadBypassPass`）；对锐边围成的光滑连通区执行 **All-or-Nothing 完整性门禁**（`SmoothCCCompletenessPass`），整块标注 `non_elementary=True` | **严禁**从非初等光滑区里抠出零星 1–10 片三角的假平面/假圆柱/假圆锥 |
| **1C · 初等拟合与同族合体** | Stage 1 (`decompose` / `merge` / `finalize`) + Stage 2 前置合并 | 拟合 5 类初等解析面（`plane` / `cylinder` / `cone` / `sphere` / `torus`），合并共面平面与同轴圆柱，锚定外接圆半径 | 禁止跨真实锐边（`protected_edges`）强行合并 |
| **2A · 约束精修与水密求交** | Stage 2 (`pre_build_resolve` / `build`) | DiffGlobFit / GlobFit 正则化、顶点求交解析、OCCT 精确交线构建与水密缝合 | **严禁**清空或篡改上游 `RegionSpec.params` 元信息；**严禁**对 `non_elementary` 区做平面拼合或顶点挪动 |
| **2B · 周期闭环与只读透传** | Stage 2 (`post_build_compact` / `post_sew`) | 同域周期面（360° 圆柱/圆锥/环面/球面）无缝闭环、精确圆弧/椭圆交线压缩、对普通残余平坦碎面压实 | `non_elementary` 区域必须**只读透传**为纯 3 边三角面（`code=8`，`#f97316` 橙色），绝不伪装成灰色平面 |

---

## 3. 六条硬红线（All Contributors & AI Agents MUST Obey）

### 红线 1 · 一算子一文件，必须注册进 Registry
- 所有新增几何能力必须以独立模块实现 `SegAtomicPass`（`engine/solvers/wave6/v2_seg/passes/`）或 `V2AtomicPass`（`engine/solvers/wave6/v2_brep/passes/`），并在对应 `create_default_*_registry()` 中注册。
- 必须完整声明：`name`、`category`、`phase`、`version`、`priority`、`target_features`、`guard(ctx)`、`apply(ctx)`。
- 必须提供独立消融开关（支持环境变量 `WAVE6_SEG_DISABLED_PASSES` / `WAVE6_V2_DISABLED_PASSES` 或专属环境变量一键关闭做 A/B 对照）。
- **禁止**继续向 `builder.py` / `segmenter.py` 主干追加未封装的匿名内联补丁（存量遗留逻辑逐步迁出）。

### 红线 2 · 元信息不可破坏契约（Metadata Immutability）
- 任何中间算子（`DiffGlobFit`、`Regularizer`、微边折叠、共面/同轴合体、QEM 减面等）在重建 `RegionSpec` 时，**必须完整保留**未被改写区域的 `params` 字典（特别是 `is_helical_thread`、`non_elementary`、`smooth_cc_rollback` 等语义标签）。
- 违反此契约将直接被自动化测试 [test_operator_architecture_contracts.py](../engine/tests/test_operator_architecture_contracts.py) 拦下。

### 红线 3 · 光滑连通区“全重建或全保留”铁律（Smooth-CC All-or-Nothing Law）
- 对每一个由真实几何锐边（二面角 ≥ `protected_edge_deg`，默认 25°）围成的光滑连通区 `CC`：
  - **要么**能被有几何支撑的初等解析面可靠覆盖（例如大圆柱 + 切向环面圆角 + 平面）；
  - **要么**当该光滑区大部分面积仍为未拟合残余（≥ 50%）且其中拆出的全是没有几何支撑的微小碎块（每块面积 < 20% 且 ≤ 16 片三角）时，**必须整区回滚**为单一完整的 `non_elementary` 区域，撤销内部所有假平面/假圆锥/假圆柱。
- 严禁针对特定零件特征名（如“齿”“齿轮”“凸轮”）写特例，必须基于纯几何曲率、二面角与面积占比实现。

### 红线 4 · 非初等区只读透传与独立着色标注
- 默认零样条模式下，STEP 保持封闭水密（`free_edges == 0`），但所有 `non_elementary=True` 区域**禁止**进入 `merge_coplanar_retained_quads`、共面多边形聚类、`_planarize_retained_pairs`、`planar_compaction`、`retained_island_cleanup` 与 `planar_compaction_v2`。
- 在 `protocol.py`、`geometry_io.py`、质量报告与 3D 视口中，非初等原网格拥有独立类型码 **`code = 8` (`non_elementary`, 橙色 `#f97316`)**，与灰色 `plane (0)`、红色 `retained / fallback (5)` 严格区隔。

### 红线 5 · 严禁过拟合，必须保持姿态 / 尺度 / 索引顺序不变性
- 严禁按文件名、`part_id`、固定 region 编号或针对单一零件调死的绝对尺寸阈值写分支。
- 所有阈值优先表达为与 `tolerance_mm`、`fit_budget_mm`、区域面积占比或无量纲角度相关的比例量，并在任意 SO(3) 旋转、平移与均匀缩放下行为一致。

### 红线 6 · 强制可观测与可回放
- 每个算子的 `apply(ctx)` 必须返回规范遥测：`{"applied": int, "rolled_back": int, "notes": str}`，且 `notes` 禁止泄露本机路径或私有文件名。
- 关键里程碑必须产出轻量级阶段快照，接入桌面端「算子显微镜（Pipeline Step Timeline）」，支持人类工程师**无需读代码**即可在 3D 视口中逐步骤切换观察，并支持勾选禁用单个算子一键重跑对比。

---

## 4. 新增算子自检清单（PR / AI 交付前必核）

1. [ ] 算子为独立文件并注册在 `v2_seg/passes/__init__.py` 或 `v2_brep/passes/__init__.py`；
2. [ ] 通过全量契约单测：`python -m unittest engine.tests.test_operator_architecture_contracts -v`；
3. [ ] 为新算子补齐合成微样本单元测试（含正向验证、负向防误杀、消融开关 A/B 对照）；
4. [ ] 通过全量 `engine/tests` 回归与 `PRIVACY_SCAN: leaks=0`；
5. [ ] 附带符合 `docs/OPERATOR_REPORT_SPEC.md` 的改进报告与锁定视角 4 视图核验结论。
