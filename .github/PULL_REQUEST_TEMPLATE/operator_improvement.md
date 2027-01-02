---
schema: mesh2brep.operator_report.v1
operator_name: pass_example_name
stage: stage2_brep
phase: post_sew
priority: 108
version: 1.0.0
ablation_env: WAVE6_EXAMPLE_PASS
author: your-github-handle
license: Apache-2.0
visual_evidence_mode: public_images
privacy_scan: leaks=0
---

# 算子改进报告 — `pass_example_name`

> 请遵循 `docs/OPERATOR_REPORT_SPEC.md` 填写，提交前运行 `python -m engine.cli validate-report <报告路径>` 确认全部门禁通过。
> 若测试件涉及私有/保密几何，可将上方 `visual_evidence_mode` 改为 `redacted_private_with_synthetic_proof` 并按第 5 节脱敏要求说明，无需上传涉密截图。

## 1. 问题描述与几何根因
- 退化现象：
- 几何/拓扑根因：

## 2. 通用几何不变量与防退化护栏
- 数学判据 / 阈值依据：
- 不变性（SO(3) 旋转、平移、尺度）与 `docs/TOMBSTONES.md` 对齐（TB-001 ~ TB-006）：
- 确认无任何按文件名、`part_id` 或固定区域 ID 的硬编码特判。

## 3. 算子实现与消融开关
- 改动/新增文件：
- 阶段与优先级槽位：
- Guard 前置条件与失败事务回滚机制：
- 消融开关（默认开启，设为 `0` 可一键对照关闭）：`WAVE6_EXAMPLE_PASS=1`

## 4. 量化 A/B 对比指标表

| 样本（公开或匿名） | 模式 | 面数 F（前→后） | 非接缝边 E（前→后） | 残余 Ret（前→后） | 降级/剥离 Dem/Peel | 最大偏差 Dev (mm) | 自由边 Free | 耗时 (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_flange` | analytic | 0 → 0 | 0 → 0 | 0 → 0 | 0 / 0 | 0.00000 → 0.00000 | 0 | 0.00 → 0.00 |

## 5. 视觉认证证据
- **模式 A（公开/合成件图片报告）**：请附上本地锁定相机前后四视图与局部放大对照图：
  - `![改进前四视图](images/before_4view.png)`
  - `![改进后四视图](images/after_4view.png)`
  - `![局部放大对比](images/zoom_compare.png)`
- **模式 B（隐私脱敏无图模式，仅当 `visual_evidence_mode: redacted_private_with_synthetic_proof` 时填写）**：
  - 脱敏说明：测试件属私有几何故不附原件截图；已在本地完成同相机四视图及 2×–4× 局部放大视觉复核（零破面、零特征丢失、零波浪畸变），并已在第 6 节提供公开合成微单测复现等价几何特征。

## 6. 单元测试与三级回归记录
- **L1 算子微单测**：`python -m unittest engine/tests/test_xxx.py -v` → PASS
- **L2 特征路由定向回归**：命中 N 件，跳过 M 件，0 回归
- **L3 全量单测**：`python -m unittest discover -s engine/tests -v` → `XXX/XXX OK`
- 严格解析模式确认：`forbidden_splines = 0`，`valid = True`，`watertight = True`

## 7. 隐私、边界局限与开源合规声明
- `PRIVACY_SCAN: leaks=0`（无本机绝对路径、无用户名、无私有零件原名、无外网请求）
- 开源协议确认：Apache-2.0 兼容
- 已知边界局限 / 被视觉门禁主动打回的试验记录：
