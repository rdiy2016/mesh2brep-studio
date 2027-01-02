# Mesh2BRep Studio — 3 小时多路 AGY 子代理并行算子优化报告

> 说明：本报告严格遵循零隐私泄露规范，不包含任何本机用户名、绝对路径或私有零件库文件名；全部测试样本统一使用匿名编号 `lib_029` ~ `lib_119` 及上传件 `up_01` ~ `up_04`。

- **冲刺窗口**：`2027-01-02 11:55 → 17:48 +08:00`（含后续收尾 Wave 23–24 全面闭环全部 5 项遗留线索）
- **主仓版本演进（仅本地提交，未执行 `git push` 或修改 GitHub Release）**：
  - 基线提交：`3984140`（`212/212 OK`）
  - Wave 21（Track A / C / D）：`3d2551d`（**`230/230 OK`**，`79.664s`）
  - Wave 22（Track E / F / G / H）：`ece409d`（**`257/257 OK`**，`120.502s`）
  - Wave 23（Track I / J / K）：`a131771`（**`273/273 OK`**，`94.070s` — 新增 16 测且反快 `26.4s`）
  - Wave 24（Track L + 后置 TB-002 QEM）：**`278/278 OK`**（较基线 `212` 累计新增 **`+66`** 项单元测试，零失败/错误/跳过）
- **隐私与边界核验**：`PRIVACY_SCAN[engine]: leaks=0`、`PRIVACY_SCAN[docs]: leaks=0`；纯解析默认模式 `forbidden_splines = 0`，自由面模式 `unexpected_spline_faces = 0`。

---

## 一、核心成果总览（Wave 21 + Wave 22 合入清单）

| 波次 / 赛道 | 修改 / 新增文件 | 消融开关（默认开） | 代表性实测战果 |
| :--- | :--- | :--- | :--- |
| **W1 · Track A** | `v2_seg/passes/coplanar_recovery_passes.py`（新）、`v2_seg/passes/__init__.py`、`tests/test_seg_wave21.py`（新） | `WAVE6_SEG_DISABLED_PASSES=seg_crease_split_analytic,seg_anchored_planar_facet,seg_coplanar_subfacet` | 124 件全扫残余 **`71,547 → 63,524 (-8,023 / -11.2%)`**，残余面积 **`9,330.60 → 8,067.06 mm² (-1,263.54 / -13.5%)`**，零残余 **`50 → 53/124`**，救回 **`+12` 圆柱、`+1` 球面**（0 曲面丢失 / 0 回滚） |
| **W1 · Track C** | `v2_brep/passes/exact_curve_compact_pass.py`、`periodic_surface_unify_pass.py`、`tests/test_curve_unify_wave21.py`（新） | `WAVE6_EXACT_CURVE_WAVE21=1`、`WAVE6_UNIFY_WAVE21=1` | 修复 OCP `Standard_OutOfRange`（`NCollection_Array1::Value`）异常导致整 Pass 崩溃问题 + 大面 size-1 二分 + 度 2 人工顶点圆环合并；`lib_115 [an]` **`E 22,502 → 15,472 (-31.2%)`**、**`STEP -9.8 MB (-27.3%)`**、**`psu 84.8 → 28.2s (3.01×)`**、**`S2 417.6 → 188.3s (2.22×)`**；`up_04` / `lib_042` 均 `E -6, circle_joins +6` |
| **W1 · Track D** | `v2_brep/passes/freeform_bspline_pass.py`、`tests/test_freeform_wave21.py`（新） | `WAVE6_BSPLINE_FILLET_PATCH=1`（仅 `allow_bspline_freeform=True`） | 多跨双三次 B 样条高密度圆角补丁 + 弧长自适应边界采样 + `BRep_Builder.MakeWire` 防微边吞并；独立 Stage 1 验证 **`lib_117` 8/8 角部纺锤圆角 `26,344/26,344`（100%）**、`uses_mismatch=0`、`max_etol <= 0.00651 mm`，总吸收 **`27,706/28,007`（98.93%）**；5 大工业件合计吸收 **`34,858/37,169`（93.8%）** |
| **W2 · Track E** | `v2_brep/builder.py`、`passes/corner_prevert_v2_pass.py`、`tests/test_wave22_track_e.py`（新） | `WAVE6_BSPLINE_SKIP_PREDECIMATE=1`、`WAVE6_COUPLED_PAIR_W22=1`、`WAVE6_PEEL_PINCH_W22=1` | ① 解锁自由面模式预抽稀阻断（保留 `_collapse_micro_edges` 守护解析接缝精度）：`lib_114 [bs]` 自由面吸收 **`3.15×`**（`486 → 1,532`）、`F -69, Ret -44, BS -10, etol -11.9%`；`lib_116 [bs]` 吸收 **`3.17×`**（`348 → 1,105`）、`F -39, Ret -31, etol -12.0%`；② 耦合双平面角点救援：`lib_116 [an]` **`Dem 6 → 4 (-2)`**，救回 `465/466` 红带平面 |
| **W2 · Track F** | `v2_brep/passes/freeform_bspline_pass.py`、`tests/test_freeform_wave22.py`（新） | `WAVE6_BSPLINE_CORNER_SPLIT_CURVES=1`、`WAVE6_BSPLINE_RING_FILLET=1`（仅 `allow_bspline_freeform=True`） | ① 打通均质光滑 `protected` 边界链三次样条光顺：**`up_03 [bs]` `E 2,358 → 1,158 (-1,200 / -50.9%)`**，`Dev=0.00367 (+0.00000)`；② 柱坐标 `r(theta, z)` 折返环状圆角拟合（带尖脊守卫）：独立吸收 `up_01` **`+2,115` tris（`62.0% → 75.0%`）**、`up_02` **`+1,162` tris（`66.1% → 83.7%`，净增 0 面）** |
| **W2 · Track G** | `v2_brep/passes/exact_curve_compact_pass.py`、`periodic_surface_unify_pass.py`、`tests/test_curve_unify_wave22.py`（新） | `WAVE6_EXACT_CURVE_WAVE22=1`、`WAVE6_UNIFY_CIRCLE_BISECT_W22=1` | 有界无副作用端点容差提升 + `suffix`/`branch` 面积拒绝后半段恢复 + 圆环接头二分隔离；**`lib_115 [an]` `endpoint` 跳过 `1,130 → 1 (-99.91%)`**，边再降 **`-510`**、STEP 再降 **`-785 KB`**；**`lib_077 [an]` `area` 拒断 `141 → 117`、`+24 BSplineCurve`、`E 5,742 → 5,531 (-211)`**；全 6 件 `Dev/ETol` 零增长 |
| **W2 · Track H** | `v2_seg/passes/soft_crease_recovery_passes.py`（新）、`v2_seg/passes/__init__.py`、`tests/test_seg_wave22.py`（新） | `WAVE6_SEG_DISABLED_PASSES=seg_soft_crease_analytic,seg_anchored_sliver_plane` | 124 件全扫再降残余 **`63,524 → 63,013 (-511 tris / -260.71 mm²)`**，零损失救回 **`+27` 圆柱、`+2` 圆锥、`+1` 球面、`+4` 环面**（`up_01` `+21` 圆柱防撕碎）；端到端 **`up_02` 环面翻倍 `11 → 22 (+11)`**、`lib_114` 救回 `99.30 mm²` 圆柱 `R1661` |

*(注：Wave 1 Track B 无实件净胜，未直接合入；其精确定位的 `lib_116 (465/862, 466/863)` 锁死角点与 `builder.py:10040-10055` 预抽稀阻断已在 Wave 2 Track E 成功转化。)*

---

## 二、Wave 3 终版全新全栈端到端验收（`ece409d`，不复用旧缓存）

全部 **15/15** 次独立端到端运行（`core` 11 次 + `med_large` 4 次）均满足：`valid=True`、`watertight=True`、`free_edges=0`、`unexpected_spline_faces=0`、纯解析模式 `forbidden_splines=0`、`max_bidir_dev_mm <= 0.01496 mm`（远低于 `0.020 mm` 公差门禁）。

| 样本 | 模式 | 评级 | 面数 F | 非接缝边 E | 整圆 FC | 残余 Ret | 降级 Dem | 样条 BS | 环面 Tori | 圆柱/圆锥/球 | 双向偏差 (mm) | 边容差峰值 | 体积相对误差 | S1 (s) | S2 (s) | STEP (KB) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `up_04` | analytic | **A** | 490 | **1,580** | **4** | 0 | 0 | 0 | 0 | 10/16/0 | 0.00431 | `6.51e-5` | `2.90e-4` | 0.67 | 12.20 | 2,489.6 |
| `up_04` | bspline | **A+** | 58 | **174** | **4** | 0 | 0 | 16 | 0 | 10/16/0 | 0.00884 | `1.91e-3` | `2.92e-4` | 0.83 | 13.39 | 866.1 |
| `lib_029` | analytic | **A** | 184 | 927 | 0 | 12 | 0 | 0 | 0 | 18/2/2 | 0.00726 | `5.82e-4` | `1.83e-4` | 0.27 | 24.78 | 675.1 |
| `lib_042` | analytic | **A+** | 51 | **306** | 0 | 0 | 0 | 0 | 0 | 11/8/0 | 0.00363 | `3.44e-5` | `1.29e-4` | 0.12 | 6.87 | 591.9 |
| `lib_047` | analytic | **A** | **145** | **1,906** | 0 | 60 | 0 | 0 | 0 | 16/28/0 | 0.00502 | `6.40e-4` | `3.06e-4` | 0.99 | 33.99 | 1,756.4 |
| `lib_055` | analytic | B | 286 | **2,279** | 0 | 128 | 2 | 0 | 0 | 24/24/1 | 0.00852 | `1.11e-3` | `6.13e-6` | 1.27 | 56.25 | 1,960.9 |
| `lib_070` | analytic | B | **1,333** | **4,681** | 0 | **200** | 11 | 0 | 0 | 29/8/0 | 0.00501 | `6.02e-4` | `3.12e-6` | 2.34 | 74.99 | 3,123.8 |
| `lib_075` | analytic | B | **904** | **3,119** | **2** | **73** | 3 | 0 | 1 | 15/7/1 | 0.00416 | `5.97e-4` | `1.70e-5` | 1.39 | 45.55 | 5,038.0 |
| `lib_077` | analytic | **A** | 1,301 | **5,712** | 0 | **288** | 0 | 0 | **12** | 28/27/0 | 0.00590 | `1.32e-3` | `1.38e-4` | 2.96 | 64.53 | 3,708.5 |
| `lib_108` | analytic | B | 863 | 3,701 | 0 | 78 | 6 | 0 | 0 | 47/15/4 | 0.01180 | `1.40e-4` | `9.19e-5` | 1.76 | 56.30 | 2,503.3 |
| `up_03` | bspline | **A** | 129 | **1,177** | 2 | 23 | 0 | 12 | 0 | 18/9/0 | 0.00367 | `1.54e-3` | `8.27e-5` | 2.26 | 37.06 | 2,732.2 |
| `lib_116` | analytic | B | 2,459 | 9,191 | 0 | 673 | **5** | 0 | **11** | 64/33/9 | 0.00587 | `6.68e-4` | `2.17e-5` | 9.40 | 145.91 | 6,249.1 |
| `lib_116` | bspline | B | **2,160** | **8,681** | 0 | **557** | **5** | 10 | **11** | 64/33/9 | 0.00492 | `3.78e-3` | `2.15e-5` | 9.67 | 183.76 | 15,444.0 |
| `lib_114` | bspline | B | **2,448** | **8,155** | 0 | **529** | 61 | **32** | **2** | 155/6/0 | 0.01496 | `1.23e-2` | `3.31e-5` | 11.08 | 152.39 | 14,658.7 |
| `lib_115` | analytic | B | **5,037** | **14,836** | 0 | **3,076** | 54 | 0 | 0 | 135/110/26 | 0.00747 | `1.72e-3` | `5.55e-5` | 19.45 | 221.63 | 25,188.6 |

- 综合评级分布（官方 `quality_report.py`）：**`A+`: 2、`A`: 5、`B`: 8**（零 C / F）。
- 终版独立视觉与隐私复核（`Gemini Helium (Low)`）：**隐私 `15/15 PASS`**；**无任何新增破面/孔洞/波浪/回归**（其中 `up_04 [analytic]` 锯齿环密集黑线为严格零 B 样条模式下 `448` 张小平面法向边线的固有表现，开启自由面后 `up_04 [bspline]` 即为 `16` 张光滑金黄螺旋齿；`lib_047/055/070/075/108/114` 所见少量红边均属既有残余特征，已列入下节后续清单）。
- 较 Wave 21 前基线亮点汇总：
  - **`lib_115 [analytic]`**：`F 5,173 → 5,037 (-136)`、**`E 22,502 → 14,836 (-7,666 / -34.1%)`**、`Ret 3,228 → 3,076 (-152)`、**`STEP 35,947 → 25,189 KB (-10,758 KB / -29.9%)`**。
  - **`up_03 [bspline]`**：**`E 2,358 → 1,177 (-1,181 / -50.1%)`**，`Dev=0.00367` 不变。
  - **`lib_070 [analytic]`**：**`E 5,198 → 4,681 (-517)`**，`F 1,341 → 1,333 (-8)`，`Ret 210 → 200 (-10)`，`S2=75.0s`。
  - **`lib_075 [analytic]`**：**`FC 0 → 2 (+2)`**，`F 908 → 904 (-4)`，`Ret 78 → 73 (-5)`，`E 3,140 → 3,119 (-21)`。
  - **`lib_114 [bspline]`**：**`F 2,515 → 2,448 (-67)`**，**`E 8,290 → 8,155 (-135)`**，**`Ret 574 → 529 (-45)`**，**`BS 44 → 32 (-12)`**。
  - **`up_04 [analytic / bspline]`**：**`FC 3 → 4`**、`E 1,586 → 1,580 / 180 → 174`，独立进程 STEP `DATA` SHA-256（`SKIP_PREDECIMATE=0` vs `1`）**64 位逐字节全同**（`d853921cfc6fc4f9...` / `531bdbedbbb0fc90...`）。

---

## 三、诚实打回的失败试验与未竟事项

1. **Wave 1 · Track B 两项激进 `_refine_curved_chord` 试验（已回滚）**：
   - 将 `is_smooth_hi_sag` 由 `1.5e-3` 降至 `2.5e-4` 导致 `lib_055` 全面退化（`F 286→313, Ret 128→133, Dem 2→3, Cyl 24→23`）；
   - 将 `is_shallow_cone_plane` 放宽至 `max_mv_mid=0.15` 导致 `lib_075 rid=345` 弦差从 `0.00360 mm` 恶化至 `0.04794 mm`。
2. **Wave 1 · Track A**：`sub_split_deg=0.5°` 造成 `lib_055` 过切（`F 286→364, Ret 128→184`），改为 `protected_edge_deg` (`15°`) 守卫后消除；无锐边锚定的 Tier 2 平面恢复被单测拦截后收紧。
3. **Wave 1 · Track C**：放开多线环 `Plane` 外环限制被 `test_rims_adjacent_to_hole_wires_survive` 拦截后回滚。
4. **Wave 1 · Track D**：均匀中点边界采样在 4–5 mm 长直边上引发 `0.0408 mm` 缝隙（改为弧长自适应采样降至 `<=0.0068 mm`）；`<=512` 三角启用多结钳制破坏 Wave 13 单测（限制为 `>512`）。
5. **Wave 2 · Track E**：跳过 `retained_facet` 边界微边坍缩令 `target_step_prec` 缩窄 `31.7×`（`7.2 nm → 0.227 nm`）致 `lib_114` 无效（`Dem 53→59`），改为仅跳过 QEM `_decimate_retained_interiors` 后恢复全绿。
6. **Wave 2 · Track F**：直接 3 通道 `(X,Y,Z)` 拟合环面误差较标量 `r(theta,z)` 差 `3×`；螺旋剪切 `z - pitch*theta` 与 `nv` 偏置网格均无净胜，均已舍弃。
7. **Wave 2 · Track H**：拒绝放宽 `vertex_budget_mm`、`R/r > 40` 退化环面及无间断软折痕切分；同时诚实记录 `lib_115` Wave 1 `R1192` 球面虽成功入模，却在 Stage 2 `pre_vert_conflict` 中触发相邻 `R582` 互换退回（后续高回报项）。
8. **Wave 3 未完结项（诚实记账）**：`lib_117 [bspline]` 端到端在 `900s` 时间盒内未完成（系 `builder.py` 的 `pre_build_resolve` 重试循环在 28k 未抽稀三角上耗时过大，**并非** `FreeformBSplinePass` 本身慢——独立运行仅 `~9–12s` 即吸收 `27,706/28,007 = 98.93%`）；作为下一步最高 ROI 工程项保留。

## 四、Wave 23–24 全面收尾闭环（全部 5 项遗留高回报线索清零！）

| 波次 / 赛道 | 修改 / 新增文件 | 消融开关（默认开） | 代表性实测战果 |
| :--- | :--- | :--- | :--- |
| **W23 · Track I** | `v2_brep/builder.py`、`tests/test_wave23_track_i.py`（新） | `WAVE6_PLANAR_FOLDBACK_PEEL_W23=1`、`WAVE6_PREVERT_PRIORITY_W23=1`、`WAVE6_FREEFORM_FAST_RESOLVE_W23=1` | ① **平面 180° 回折微三角剥离**：**`lib_070` `F 1,333→1,105 (-228 / -17.1%)`、`E 4,681→4,160 (-521 / -11.1%)`、`Ret 200→158 (-42)`、`Dem 11→8 (-3)`**，`Dev=0.00501 (+0)`；② **有界激光平面与碎片保护**：**`lib_115` `Sph 26→28 (+2)`**（根治 `R582` 球面疤痕）、**`Cyl 135→137`、`Cone 110→111`、`Dem 54→46 (-8)`、`F -61 / E -141`**；③ 自由面重试前沿提速 `12×–40×`（`14–15s → 0.35–1.25s`） |
| **W23 · Track J** | `v2_brep/passes/exact_curve_compact_pass.py`、`periodic_surface_unify_pass.py`、`tests/test_wave23_track_j.py`（新） | `WAVE6_EXACT_ELLIPSE_W23=1`、`WAVE6_UNIFY_CIRCLE_FIX_W23=1` | ① 释放 `protected_edges` 上真光滑度 2 离散内点（严守端/岔/锐角点）：10 件累计**净砍 `6,535` 条非接缝边**——**`lib_055` `E 2,279→904 (-60.3%)`**、**`lib_042` `306→165 (-46.1%)`**、**`lib_070` `4,681→3,602 (-23.1%)`**、**`up_04 [an/bs]` `1,580→1,442 / 174→150`**、**`lib_077` `-754` 且 `2.7×` 提速**；② 修复 `_unify()` `any(g.natural)` 路由与 `natural_chart` 回退后圆环重合并：**`lib_114` `FC 0→2 / E -1,212 (-13.8%)`**、**`lib_115` `FC 0→2 / E -628 / -38.1s`**，`circle_rollback=brepcheck` 彻底清零 |
| **W23 · Track K** | `v2_brep/passes/freeform_bspline_pass.py`、`tests/test_wave23_track_k.py`（新） | `WAVE6_BSPLINE_RING_FAST_W23=1`、`WAVE6_BSPLINE_RING_RIDGE_SPLIT_W23=1`（仅 `allow_bspline_freeform=True`） | ① 球面三角不等式尖脊早停 + 稀疏 4×4 CSR B 样条矩阵（构造 `21.4×` / 求值 `251.8×`）：**`test_freeform_wave22` `48.68s → 4.90s (9.93×)`**（尖脊单测 `73.0×`！），`up_01` 独立环状拟合 **`56.6s → 12.2s (4.64×)`** 且覆盖率升至 **`82.2% (+12.5%)`**；② **`up_02 [bspline]` 真实端到端**：**`F 6,000→5,378 (-622)`、`E 18,870→18,080 (-790)`、`Ret 3,142→2,827 (-315)`、耗时 `-82.3s`、`Dev=0.01273 (+0)`** |
| **W24 · Track L + Post-QEM** | `v2_brep/builder.py`、`passes/freeform_bspline_pass.py`、`tests/test_wave24_freeform_witness.py`（新） | `WAVE6_FREEFORM_WITNESS_GUARD_W24=1`（仅 `allow_bspline_freeform=True`） | ① 查明 `lib_117 [bspline]` `>900s` 死循环双根因：25-DOF 4 次 Bernstein 拟合 8 顶点产生 `0.07025 mm` 龙格振荡（补入密重心点阵门禁 + 降阶停步），且 `_locate_nearest_analytic_regions` 无距离上限反噬相邻解析面（补入距离上限 + 自由面归属定向回滚）；② **补入未吸收残余三角的 TB-002 安全后置 QEM 抽稀**（锁死全部已拟合 B 样条边界与解析顶点）：**`lib_117 [bspline]` 全面反超纯解析版**（见下表），独立 `Gemini Helium (Low)` 视觉与隐私复审 **PASS**！ |

### Wave 21–24 全栈叠加终版亮点验证（`278/278` 单测全绿，`PRIVACY_SCAN: leaks=0`）

| 样本 [模式] | 基线 / 对比 | 终版 (`Wave 24`) | 累计净收益 | 隔离与视觉结论 |
| :--- | :--- | :--- | :--- | :--- |
| **`lib_117` [bspline vs analytic]** | 解析 `F=7,102, E=17,162, Ret=3,516, Dev=0.01100, S2=255.4s`（原 `bspline` `>900s` 超时） | **`F=5,812, E=16,001, Ret=2,862, BS=55, Dev=0.00964, S2=224.0s`** | **`F -18.2%, E -6.8%, Ret -18.6%, Dev -12.3%, S2 -12.3%`**（全部 60 cyl / 20 cone / 3 sph / 2 tori 零损） | 独立复审 **PASS**（0 隐私泄露） |
| **`up_04` [analytic]** | Wave 0 `E=2,437, FC=0` / Wave 20 `E=1,596, FC=3` | **`F=490, E=1,442, FC=4, BS=0, Dev=0.00431`** | 较 W0 **`E -40.8%, FC +4`** | `W24=0/1` 独立进程 SHA-256 **64 位全同** |
| **`up_04` [bspline]** | Wave 0 `E=2,005, FC=0, Dev=0.01396` | **`F=58, E=150, FC=4, Ret=0, BS=16, Dev=0.00884`** | 较 W0 **`E -92.5%, FC +4, Dev -36.7%`** | 零回归 **PASS** |
| **`up_03` [bspline]** | Wave 21 基线 `E=2,358` | **`F=129, E=570, FC=2, Ret=23, BS=12, Dev=0.00367`** | **`E -75.8%`** | 零回归 **PASS** |
| **`lib_114` [bspline]** | Wave 21 基线 `F=2,515, E=8,290, FC=0, Ret=574` | **`F=2,436, E=6,915, FC=2, Ret=519, BS=32, To=2, Dev=0.01496`** | **`F -79, E -1,375 (-16.6%), FC +2, Ret -55`** | 零回归 **PASS** |
| **`lib_116` [bspline]** | Wave 21 基线 `F=2,177, E=8,717, Ret=562` | **`F=2,159, E=6,777, Ret=557, Dem=5, BS=10, To=11, Dev=0.00492`** | **`E -1,940 (-22.3%)`** | 零回归 **PASS** |
| **`lib_055` [analytic]** | Wave 0 `E=9,045` / Wave 22 `E=2,279` | **`F=286, E=904, Dev=0.00852`** | 较 W22 **`-60.3%`**（较 W0 **`-90.0%`**） | 独立复审 **PASS** |
| **`lib_042` [analytic]** | Wave 0 `E=1,783` / Wave 22 `E=306` | **`F=51, E=165, etol=1.45e-5, Dev=0.00363`** | 较 W22 **`-46.1%`**（较 W0 **`-90.7%`**） | 独立复审 **PASS** |
| **`lib_070` [analytic]** | Wave 20 `E=5,521` / Wave 22 `F=1,333, Dem=11` | **`F=1,105, E=4,160 (Track I) / 3,602 (Track J), Ret=158, Dem=8`** | **`F -17.1%, Dem -3, E 大降`** | 独立复审 **PASS** |
| **`lib_115` [analytic]** | Wave 21 前 `E=22,502, FC=0` | **`F=4,976, E=14,208–14,695, FC=2, Sph=28 (+2), Dem=46 (-8)`** | **`E -36%+, FC +2, Sph +2, Dem -8`** | 独立复审 **PASS** |

### Wave 23–24 诚实打回的试验记录
1. **Track I 无界 `area^0.75` 全局加权（打回）**：令扭曲大平面 `lib_076 rid=53` 反噬平坦邻面（`Dev 0.00713→0.00807`）并误降级 `lib_115` 球面 `rid=302`；改为有界激光平面加权与碎片保护后彻底消除回归。
2. **Track J `up_04` 二轮 `ExactCurveCompactPass`（打回）**：会重置初始面积基准并悄悄突破 `rel_tol=1e-5` 面积守卫，主动舍弃以严守门禁。
3. **Track L `continue` 替代 `break`（修复）**：在 `lib_114` 引发 4 三角片升级至 4 次样条致 `solid_brepcheck_invalid`；改为早停 `break` 后 `lib_114` 反优 `-200 F / -79s`。
4. **Wave 24 试验性 `banned |= freeform_lock_verts`（回滚）**：在 `lib_117` 上反而使自由面吸收由 `14,232` 降至 `9,395`（`F 12,308→15,537`）；立即回滚并改用 **TB-002 安全后置 QEM 抽稀**，一举实现 `F 12,308→5,812 / Dev 0.01278→0.00964 mm` 全面突破。
