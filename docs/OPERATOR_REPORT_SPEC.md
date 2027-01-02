# Mesh2BRep Studio — 算子改进报告规范（Operator Improvement Report Spec v1）

为保证 **Mesh2BRep Studio** 社区贡献的新算子（`SegAtomicPass` / `V2AtomicPass` / `.oppack.zip` 便携算子包）具备**可复现、可量化、可视觉核验且零隐私泄露**的工程质量，所有提交新算子或修改现有算子的 PR / 算子发布包均需随附一份标准格式的 **`OPERATOR_REPORT.md`**。

> 可使用内置校验命令离线自检（通过后即可在软件「⚛️ 算子库」获得「报告合规 ✅」标识）：
> ```powershell
> python -m engine.cli validate-report path/to/OPERATOR_REPORT.md
> ```
> 或一键生成标准空白模板：
> ```powershell
> python -m engine.cli init-operator-report --out OPERATOR_REPORT.md
> ```

---

## 一、交付物清单（算子包结构）

社区分发给旧版客户端直接热导入的算子包支持以下两种形态（通过软件顶部 **「⚛️ 算子库 → 导入算子」** 或直接拖入窗口即可离线生效，**无需重装软件**）：

1. **轻量单文件算子（`my_pass.py`）**：
   - 导出以下任一标准注册入口即可自动挂载：
     - `register_seg_passes(registry)`：向 Wave 6.2 Stage 1 `SegPassRegistry` 注册/替换 `SegAtomicPass`
     - `register_v2_passes(registry)`：向 Wave 6.2 Stage 2 `V2PassRegistry` 注册/替换 `V2AtomicPass`
     - `register_passes(registry)`：兼容 Stage 1/2 自动识别或通用 `PassRegistry`
2. **标准完整算子包（`my_pass.oppack.zip` / `.zip`，推荐社区发布格式）**：
   ```text
   my_fillet_pass-v1.0.0.oppack.zip
   ├── operator_pack.json          # 算子包清单（名称、版本、阶段、入口 .py、消融开关、作者、协议）
   ├── my_fillet_pass.py           # 算子 Python 源码（零外网请求、纯 CPU）
   ├── OPERATOR_REPORT.md          # 标准算子改进报告（本规范定义）
   └── images/                     # 可选：公开/合成零件锁相机四视图与局部放大对照图
       ├── before_4view.png
       ├── after_4view.png
       └── zoom_compare.png
   ```

### `operator_pack.json` 最小示例
```json
{
  "schema": "mesh2brep.operator_pack.v1",
  "name": "pass_fillet_rim_rescue",
  "display_name": "圆角过渡带局部救援算子",
  "version": "1.0.0",
  "stage": "stage2_brep",
  "entry": "my_fillet_pass.py",
  "report": "OPERATOR_REPORT.md",
  "ablation_env": "WAVE6_FILLET_RIM_RESCUE",
  "author": "your-github-handle",
  "license": "Apache-2.0",
  "min_studio_version": "0.1.0",
  "description": "使用通用几何不变量修复窄圆角与圆柱切点处的局部剥离问题。"
}
```

---

## 二、`OPERATOR_REPORT.md` 必填元数据头（YAML Front-Matter）

报告文件顶部必须包含 `---` 包裹的结构化元数据块，供软件导入校验器与 CI 自动解析：

```yaml
---
schema: mesh2brep.operator_report.v1
operator_name: pass_your_operator_name
stage: stage2_brep              # stage1_seg | stage2_brep | both
phase: post_sew                 # pre_decompose | decompose | merge | finalize | pre_build | post_sew 等
priority: 108                   # 整数槽位优先级
version: 1.0.0
ablation_env: WAVE6_YOUR_PASS_ENABLED   # 必须提供一键开关环境变量做 A/B 对照
author: your-github-handle
license: Apache-2.0
visual_evidence_mode: public_images     # public_images | redacted_private_with_synthetic_proof
privacy_scan: leaks=0                   # 必须确认无本机路径、用户名与私有零件名泄露
---
```

---

## 三、双轨视觉证据规范（兼顾直观图片审阅与严格隐私保护）

为避免“只降面数却破面/起波浪”的假优化，同时保护企业/个人涉密 STL 零件不外泄，本规范设立**双轨合规制度**，提交者必须二选一并在 Front-Matter 的 `visual_evidence_mode` 中明确声明：

### 模式 A：`public_images`（公开/开源/合成零件图片报告，强烈推荐）
- 在 `## 5. 视觉认证证据` 章节中以标准 Markdown 图片链接（`![说明](images/xxx.png)`）附带：
  1. **同相机锁定视角前后四视图对照**（改进前 vs 改进后）；
  2. **关键退化区域 2×～4× 局部放大对照图**（证明破面/红碎面/波浪已消除，且邻接圆弧/棱线锐利完整）。
- 所有配图均须本地打包于 `images/` 目录（严禁外部图床 URL，保证 100% 离线可阅）。

### 模式 B：`redacted_private_with_synthetic_proof`（涉密/私有零件无图脱敏模式）
- 当测试模型为涉密或无版权公开许可的私有工业 STL 时，**允许不附私有零件截图**，但必须同时满足以下三项硬门槛：
  1. **彻底匿名化**：正文与表格仅使用匿名代号（如 `part_001`、`lib_014`），严禁出现本机绝对路径（`C:\Users\...`、`/Users/...`）或真实私有文件名；
  2. **完整量化 A/B 与人工视觉核验声明**：在 `## 4` 给出完整 A/B 对比表（含双向最大偏差 `Dev` 与水密/自由边），并在 `## 5` 明确写明“已在本地完成同视角四视图与局部放大视觉复核（零破面/零特征丢失/零波浪），因原始几何保密未附原件截图”；
  3. **公开微单测 / 合成件复现证明**：在 `## 6` 给出可公开运行的最小合成几何单测（构造同构几何退化场景）以证明算子生效且无副作用（鼓励额外附一张合成测试块的对比图）。

---

## 四、7 个必填正文结构

报告正文必须按顺序包含以下 7 个二级标题（`## 1.` ~ `## 7.`）：

1. **`## 1. 问题描述与几何根因`**
   - 清楚说明触发退化的几何/拓扑根因（如切点弦高超限、微拔模斜率误切、异面交线折线化），禁止只写“某零件效果不好”。
2. **`## 2. 通用几何不变量与防退化护栏`**
   - 给出数学判据、容差边界、旋转/尺度不变性说明，以及与 `docs/TOMBSTONES.md`（TB-001 ~ TB-006）的防踩坑对齐说明；明确声明**零文件名/零区域编号硬编码特判**。
3. **`## 3. 算子实现与消融开关`**
   - 列出新增/改动文件、优先级槽位、Guard 前置过滤条件、事务回滚策略与 A/B 消融环境变量（默认开，设 `0` 可一键还原）。
4. **`## 4. 量化 A/B 对比指标表`**
   - 必须提供 Markdown 表格，至少覆盖以下列：样本（匿名或公开名）、模式（`analytic` / `bspline`）、面数 `F`、非接缝边 `E`、残余三角 `Ret`、降级/剥离 `Dem/Peel`、双向最大偏差 `Dev (mm)`、自由边 `Free`、耗时 `(s)`。
5. **`## 5. 视觉认证证据`**
   - 按上文模式 A（内嵌本地对照图片）或模式 B（隐私脱敏声明 + 人工复核记录 + 合成块复现说明）填写。
6. **`## 6. 单元测试与三级回归记录`**
   - 记录 L1 算子微单测、L2 特征路由定向回归、L3 全量 `python -m unittest discover -s engine/tests -v` 通过数与耗时，以及 `forbidden_splines = 0`（严格解析模式）确认。
7. **`## 7. 隐私、边界局限与开源合规声明`**
   - 记录 `PRIVACY_SCAN: leaks=0`、无外网请求、Apache-2.0 许可声明，并**诚实列出本算子仍未覆盖的边界工况或曾被视觉门禁打回的激进试验**（沉淀新墓碑，避免后来者重踩）。
