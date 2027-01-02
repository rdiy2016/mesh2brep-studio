# Mesh2BRep Studio — 3 小时多路 AGY 子代理并行算子优化报告

> 说明：本报告严格遵循零隐私泄露规范，不包含任何本机用户名、绝对路径或私有零件库文件名；全部测试样本统一使用匿名编号 `lib_029` ~ `lib_119` 及上传件 `up_01` ~ `up_04`。

- **冲刺窗口**：`2027-01-02 11:55 → 14:25 +08:00`（提前收官，预留 ~28 分钟缓冲于额度重置前）
- **主仓版本演进（仅本地提交，未执行 `git push` 或修改 GitHub Release）**：
  - 基线提交：`3984140`（`212/212 OK`）
  - Wave 21（Track A / C / D）：`3d2551d`（**`230/230 OK`**，`79.664s`）
  - Wave 22（Track E / F / G / H）：`ece409d`（**`257/257 OK`**，`120.502s`，新增 **`+45`** 项单元测试，零失败/错误/跳过）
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

## 四、后续高回报接力线索（Next Sprint Backlog）
1. **Stage 2 `pre_vert_conflict` 面积/平整度加权裁决**：Wave 2 Track H 在 `lib_076`、`lib_115`、`lib_114` 三件上复现同一根因——微小新面片触发 `gap > 0.0000072 mm` 反过来降级了相邻更大更平的解析面；加入面积与误差权重即可一次性把 3 件转为纯单调净胜。
2. **优化 `lib_117` 上 `pre_build_resolve` 重试循环**：让 `lib_117 [bspline]` 端到端在 `< 240s` 内跑通，彻底释放 8/8 角部纺锤圆角（`26,344` 三角）全链路收益。
3. **`lib_114 / lib_115` `circle_rollback=brepcheck` 排查**：二分已成功绕过 `Courbes non jointives`，下一步定位 `ShapeUpgrade_UnifySameDomain` 局部接缝 PCurve 容差引发的 `BRepCheck` 状态即可解锁大量整圆 `FC`。
4. **`up_04` 160 条残余 `Cylinder-Plane` 精确椭圆边**：Track G 证实这 160 条 2 边链的 `Geom_Ellipse` `max_dist = 0.0`。
5. **`lib_070 rid=268/270/271` 平面切点回折夹捏**：仅剥离相邻切边上的 1–3 片回折微三角，避免连带降级整张 87 三角平面。
