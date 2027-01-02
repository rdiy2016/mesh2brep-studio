# AtomicPass 原子算子开发与三层分级回归指南（Mesh2BRep Studio）

`Mesh2BRep Studio` 将 **Stage 1 分割引擎（`SegAtomicPass`）与 Stage 2 重建引擎（`AtomicPass`）** 全面解耦为 **LLVM-Pass 风格的可组合原子算子流水线**，让人类工程师与多路 AI 贡献者可以针对特定几何工况（如微台阶同轴圆柱分割、防条带碎裂、平面减面、圆与平面交界、圆角环面）编写独立算子，而无需修改数千行主流程。

## 0. Stage 1 分割原子算子槽位（`v2_seg/passes/`，可通过 `WAVE6_SEG_DISABLED_PASSES` 开关消融）

| 优先级 | 阶段 (`phase`) | 内置 Stage 1 算子 | 核心职责 |
| :--- | :--- | :--- | :--- |
| `5` | `pre_filter` | `seg_heuristic_normal_denoise` | 神经网络蒸馏自适应双边曲面法线去噪（纯 NumPy/SciPy、SO(3)+尺度不变、三角不等式保证 0 棱边翻转，显著提升圆角环面识别并自动带全分割守卫回滚） |
| `10` | `pre_decompose` | `seg_fast_single_primitive` | 单一平面/解析曲面快速拟合（含 $L_\infty$ 切比雪夫半径居中与边缘剥离） |
| `20` | `pre_decompose` | `seg_coaxial_meridian_split` | 同轴微台阶/微锥面沿轴向法线跳变 $\Delta(n \cdot a)$ 精准切分（彻底根治微拔模圆柱被剁碎成假平面） |
| `30` | `pre_decompose` | `seg_coaxial_narrow_arc_cone` | 共轴窄弧段倒角圆锥 2-DOF 子午线 + $L_\infty$ 切比雪夫拟合（彻底根治凸台 15°~30° 窄弧倒角锥被 VSA 剁成碎平面） |
| `50` | `decompose` | `seg_composite_vsa_decompose` | 复合光滑曲面曲率播种 + IRLS + VSA + 自适应切分 |
| `60` | `post_decompose` | `seg_anti_strip_shredding` | 防止细长 2-三角规则条带被误拆为上百张假平面的兜底回收守卫 |
| `70` | `merge` | `seg_hierarchical_merge` | 全局共面/同轴跨缝层次合并 |
| `90` | `finalize` | `seg_strict_finalize_guard` | 严格公差门控、残余碎片释放、拓扑保护边与邻接图封盘 |

---

## 1. Stage 2 优先级槽位划分（Priority Slots）

| 优先级 | 内置 / 扩展定位 | 示例算子 |
| :--- | :--- | :--- |
| `10` | `plane_simplify` 共面合并与多边形/孔洞平面重建 | `pass_plane_faces` |
| `20` | `surface_fit` 圆柱 / 圆孔解析拟合 | `pass_cylinder_faces` |
| `30` | `surface_fit` 环面 / 圆角解析拟合 | `pass_torus_faces` |
| `40` | `surface_fit` 球面解析拟合 | `pass_sphere_faces` |
| **`50 ~ 89`** | **社区与算法团队自定义扩展槽位**（交界求交、锥面、斜切圆-面交界、平面 QEM 减面、角点精修） | `pass_cyl_plane_join` / `pass_cone_bevel` / `pass_planar_qem` |
| `100` | `sew_finalize` 残余三角兜底、水密缝合、共面统一与实体升级（含全局安全回滚） | `pass_fallback_sew` |
| `110` | Wave 6 混合构建的 `post_sew` 阶段，实体定向完成后、最终 STEP 写出前 | `pass_periodic_surface_unify` |

### 周期曲面合并

`v2_brep/passes/__init__.py` 将 `PeriodicSurfaceUnifyPass` 注册到 `V2PassRegistry`。本地优先级为 110，`wave6_pass_specs()` 对 Stage 2 注册项统一加 100，驾驶舱中显示 210。目标特征为 `has_cylinder`、`has_cone`、`has_torus` 和 `has_sphere`。纯解析单元分区路径 `cell_partition` 已直接生成闭面，跳过此阶段。

* 默认启用。传入 `BuilderConfig(run_safe_unify_on_hybrid=False)` 或将管道同名选项设为 `false` 可关闭执行并保留 guard 记录。将 `pass_periodic_surface_unify` 加入 `WAVE6_DISABLED_PASSES` 可从注册表移除。对照试验应复用相同的 Stage 1 快照。
* 保留初建拆分。仅对同源、同向、解析参数一致且共享内部切边的连通组操作。源网格保护边与单元边界逐段核对。默认用 `KeepShape` 锁住全部非目标边，关闭边合并，保留邻面的圆弧分段、侧孔与凸耳裁剪。
* 同域合并未能闭合或产生无效形状时，可对经完整圆环和面积验证的圆柱带、圆锥带重建闭面。无外边界的整球或整环面可直接使用自然参数域。开放弧、缺口和孔洞不能按矩形参数域补面。
* 每次在原始实体的深副本上重放已接受组与候选组。整批失败时二分定位，单组失败保留此前结果。内存与 STEP 读回均检查实体、壳、自由边、闭面及各类曲面数、相对体积差（≤ 1e-4）、各级最大容差（增长 ≤ 1%）。两套双向偏差均须达标，单向增长限于请求公差的 5%。最终输出复用通过验证的 STEP 字节，保留接缝的双 PCurve。
* `applied` 和 `rolled_back` 按组计数，`notes` 记录策略、闭面类型、减少面数和失败原因。整步异常由注册表回滚。报告中的 `unified_region_ids` 追溯到 Stage 1 区域。`step_edges` 沿用非接缝边口径，`topological_edges` 包括接缝边和退化边。单张闭面仍可由多段精确圆弧围成。

运行 `python -m unittest engine.tests.test_periodic_unify -v` 可覆盖真实混合构建、读回、点选及故障注入。完整验证还需检查锁定相机的前后四视图，人工认证仍单独进行。

---

## 2. 极简原子算子模板（外部插件零侵入挂载）

任何外部 `.py` 文件只要实现 `register_passes(registry)`，在驾驶舱「AI 调试接口」或 CLI `--plugin my_passes.py` 挂入即可热插拔生效：

```python
from typing import Any
from engine.protocol import PassContext

class CylPlaneBevelPass:
    name = "pass_cyl_plane_bevel"
    category = "boundary_join"       # 'plane_simplify' | 'surface_fit' | 'boundary_join' | 'sew_finalize' | 'custom'
    version = "0.1.0"
    priority = 55                    # 位于基础曲面拟合(10~40)之后、水密缝合(100)之前
    target_features = ("has_cyl_plane_edge", "has_partial_cylinder")

    def guard(self, ctx: PassContext) -> bool:
        """快速前置判断：无关零件直接返回 False（0 副作用、0 算力浪费）"""
        return "has_cyl_plane_edge" in ctx.feature_tags

    def apply(self, ctx: PassContext) -> dict[str, Any]:
        """事务性执行：仅操作目标区域；若抛出异常，PassRegistry 自动回滚整步状态！"""
        applied = 0
        rolled_back = 0
        # 读取 ctx.regions / ctx.region_loops / ctx.region_faces / ctx.mesh
        # 构造或升级特定 region_id 的 TopoDS_Face 并写入 ctx.region_faces[rid]
        return {"applied": applied, "rolled_back": rolled_back, "notes": f"refined {applied} joins"}

def register_passes(registry) -> None:
    registry.register(CylPlaneBevelPass())
    # 也可以用 registry.replace(...) 覆盖某个内置算子，或 registry.remove(...) 禁用它
```

---

## 3. 事务回滚契约 & 知识谱系追踪

- **单步异常自动回滚**：`PassRegistry.run_all(ctx)` 在调用每个 `pass.apply(ctx)` 前自动快照 `region_faces / region_status / final_shape`，一旦算子抛错当场回滚并记录 `rolled_back=1`，绝不拖垮其他特征。
- **自动写入知识谱系**：每个零件的 `BrepNode.metrics` 自动记录：
  - `feature_tags`：几何特征与跨面交界指纹（如 `has_torus`、`has_cyl_plane_edge`、`has_through_hole`、`has_retained_tri`）。
  - `pass_trace`：每个算子的 `guard_matched / applied / rolled_back / wall_ms`。

---

## 4. 三层分级回归纪律（告别“改一行跑全套 Bench”）

1. **L1 · 算子级微单测（`< 0.5s`，日常 90% 调试只跑这层）**
   - 运行 `python -m unittest engine/tests/test_atomic_passes.py -v`。
   - 每个新算子配套 2~5 个极简局部合成测试块（Micro-Fixture），秒级验证边界条件与回滚安全性。
2. **L2 · 特征路由定向回归（`3~10s`，只重跑受影响零件）**
   - 驾驶舱「知识谱系」点击对应算子旁的 **`⚡ L2 定向重跑`**，或由 AI 调用 MCP 工具 `cad_impact_rerun(pass_name="pass_torus_faces")` / HTTP `POST /api/pipeline/impact-rerun`。
   - 自动筛选知识谱系里命中该算子或特征指纹的零件，**跳过所有无关零件**，且直接复用新鲜的 Stage 1 分割缓存。
3. **L3 · 合入主干前全量 Bench 门禁（PR 合并前跑 1 次）**
   - 专门防范“Guard 条件写宽误命中无辜零件”的隐蔽回归。

---

## 5. 社区算子热分发（`.py` / `.oppack.zip`）与算子改进报告规范

- **旧版客户端免重装热导入**：
  - 将新算子导出 `register_seg_passes(registry)`（Stage 1）或 `register_v2_passes(registry)`（Stage 2），可直接作为单个 `.py` 或打成标准 `.oppack.zip`（含 `operator_pack.json` + 算子 `.py` + `OPERATOR_REPORT.md` + 可选 `images/*.png`）分发。
  - 用户在软件顶部点 **「⚛️ 算子库」** 或直接拖入窗口即可离线导入并**即时热重载生效**，无需重新下载安装包或重启软件；如需彻底清空 Python/OCCT 进程缓存，点顶部 **「⚡ 重启引擎」** 即可在不关闭软件窗口的情况下单独重启后台引擎。
- **算子改进报告格式要求**：
  - 每次提交新算子 PR 或发布 `.oppack.zip`，须随附符合 [`docs/OPERATOR_REPORT_SPEC.md`](./OPERATOR_REPORT_SPEC.md) 的 `OPERATOR_REPORT.md`（支持公开含图模式 `public_images` 与涉密脱敏无图模式 `redacted_private_with_synthetic_proof`）。
  - 离线校验命令：`python -m engine.cli validate-report OPERATOR_REPORT.md`。
