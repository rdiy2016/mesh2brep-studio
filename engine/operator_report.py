# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Operator Improvement Report Template & Offline Format Validator
===============================================================
Enforces `docs/OPERATOR_REPORT_SPEC.md` (`mesh2brep.operator_report.v1`) for
community PRs and drop-in `.oppack.zip` operator packs:
  - Machine-readable YAML front-matter (operator name, stage, priority, version,
    ablation env var, author, license, visual evidence mode, privacy scan).
  - Required 7 sections + quantitative A/B markdown table.
  - Dual-track visual evidence policy:
      1. `public_images`: requires local Markdown image references (forbids remote HTTP URLs).
      2. `redacted_private_with_synthetic_proof`: allows omitting private screenshots when
         explicitly redacted, requiring privacy-redaction rationale + synthetic/unit test proof.
  - Built-in offline privacy leak detector (blocks local drive/home paths & sensitive markers).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

REPORT_SCHEMA = "mesh2brep.operator_report.v1"

VALID_STAGES = {"stage1_seg", "stage2_brep", "both"}
VALID_VISUAL_MODES = {"public_images", "redacted_private_with_synthetic_proof"}

REQUIRED_FRONTMATTER_KEYS = (
    "schema",
    "operator_name",
    "stage",
    "priority",
    "version",
    "ablation_env",
    "author",
    "license",
    "visual_evidence_mode",
    "privacy_scan",
)

REQUIRED_SECTIONS = (
    (1, "问题描述"),
    (2, "通用几何不变量"),
    (3, "算子实现"),
    (4, "量化"),
    (5, "视觉"),
    (6, "单元测试"),
    (7, "隐私"),
)

_PRIVACY_PATTERNS = (
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s`\"']+", re.IGNORECASE)),
    ("windows_user_posix_path", re.compile(r"[A-Za-z]:/Users/[^/\s`\"']+", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"(?<!\w)/(?:Users|home)/[A-Za-z0-9._-]+/")),
    ("external_image_url", re.compile(r"!\[[^\]]*\]\(\s*https?://", re.IGNORECASE)),
)


def default_operator_report_template(
    operator_name: str = "pass_custom_operator",
    stage: str = "stage2_brep",
    phase: str = "post_sew",
    priority: int = 108,
    ablation_env: str = "WAVE6_CUSTOM_OPERATOR",
    visual_mode: str = "public_images",
) -> str:
    """Return a ready-to-fill compliant `OPERATOR_REPORT.md` template."""
    st = stage if stage in VALID_STAGES else "stage2_brep"
    vm = visual_mode if visual_mode in VALID_VISUAL_MODES else "public_images"
    visual_block = (
        "- 锁定相机前后四视图与局部放大对照（本地相对路径，随 `.oppack.zip` 离线打包）：\n"
        "  - ![改进前四视图](images/before_4view.png)\n"
        "  - ![改进后四视图](images/after_4view.png)\n"
        "  - ![关键区域放大对比](images/zoom_compare.png)\n"
        "- 视觉核验结论：零破面、零特征丢失、零波浪畸变。"
        if vm == "public_images"
        else "- 隐私脱敏说明：本次工业验证件属私有/保密几何，故不附原件图片；全部样本已匿名编号。\n"
        "- 本地视觉复核结论：已完成同相机四视图与 2x-4x 局部放大人工核验（零破面、零特征丢失、零波浪畸变）。\n"
        "- 公开复现证明：已在第 6 节提供公开合成微单测复现等价几何退化特征。"
    )
    return f"""---
schema: {REPORT_SCHEMA}
operator_name: {operator_name}
stage: {st}
phase: {phase}
priority: {priority}
version: 1.0.0
ablation_env: {ablation_env}
author: contributor
license: Apache-2.0
visual_evidence_mode: {vm}
privacy_scan: leaks=0
---

# 算子改进报告 — `{operator_name}`

## 1. 问题描述与几何根因
- 退化现象：请描述具体曲面/拓扑缺陷（如局部剥离、折线边过多、窄圆角未识别）。
- 几何根因：请说明算法层面的数学/拓扑原因。

## 2. 通用几何不变量与防退化护栏
- 通用判据与阈值依据：
- 不变性与防踩坑对齐（SO(3) 旋转/尺度不变性、`docs/TOMBSTONES.md` TB-001~TB-006）：
- 确认零文件名、零 `part_id`、零固定区域 ID 硬编码特判。

## 3. 算子实现与消融开关
- 算子文件与入口：`{operator_name}.py`（导出 `register_v2_passes` 或 `register_seg_passes`）
- 阶段与优先级：`{st}` / `phase={phase}` / `priority={priority}`
- 消融开关（默认开启，设为 `0` 一键关闭对照）：`{ablation_env}=1`

## 4. 量化 A/B 对比指标表

| 样本（公开或匿名） | 模式 | 面数 F（前→后） | 非接缝边 E（前→后） | 残余 Ret（前→后） | 降级/剥离 Dem/Peel | 最大偏差 Dev (mm) | 自由边 Free | 耗时 (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_part_01` | analytic | 24 → 12 | 120 → 36 | 12 → 0 | 1 / 0 → 0 / 0 | 0.00420 → 0.00310 | 0 | 1.20 → 0.95 |

## 5. 视觉认证证据
{visual_block}

## 6. 单元测试与三级回归记录
- L1 算子微单测：`python -m unittest engine/tests/test_{operator_name}.py -v`（PASS，含公开合成微单测）
- L2 特征路由定向回归：命中 N 件，跳过 M 件，0 回归
- L3 全量单测：`python -m unittest discover -s engine/tests -v`（PASS）
- 严格解析模式：`forbidden_splines = 0`，`valid = True`，`watertight = True`

## 7. 隐私、边界局限与开源合规声明
- `PRIVACY_SCAN: leaks=0`（无本机绝对路径、无外网请求、无私有文件名泄露）
- 协议声明：Apache-2.0
- 已知边界局限与主动打回的试验记录：
"""


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse minimal YAML key: value front-matter without external PyYAML dependency."""
    s = text.lstrip("\ufeff")
    if not s.startswith("---"):
        return {}, text
    lines = s.splitlines()
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text
    meta: dict[str, str] = {}
    for raw in lines[1:end_idx]:
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        # Strip inline YAML comments outside quotes
        val = v.strip()
        if val and val[0] not in ('"', "'") and " #" in val:
            val = val.split(" #", 1)[0].strip()
        val = val.strip('"').strip("'")
        meta[k.strip()] = val
    body = "\n".join(lines[end_idx + 1 :])
    return meta, body


def validate_operator_report(
    text: str,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate a Markdown operator improvement report against `mesh2brep.operator_report.v1`."""
    errors: list[str] = []
    warnings: list[str] = []
    meta, body = _parse_frontmatter(text)

    if not meta:
        errors.append("缺少顶部 YAML Front-Matter 元数据块（必须以 --- 包裹，参考 docs/OPERATOR_REPORT_SPEC.md）")
    else:
        for k in REQUIRED_FRONTMATTER_KEYS:
            if not meta.get(k):
                errors.append(f"Front-Matter 缺少必填字段: {k}")
        if meta.get("schema") and meta["schema"] != REPORT_SCHEMA:
            errors.append(f"schema 不匹配：期望 '{REPORT_SCHEMA}'，实际 '{meta['schema']}'")
        if meta.get("stage") and meta["stage"] not in VALID_STAGES:
            errors.append(f"stage 非法：'{meta['stage']}'（允许值：{', '.join(sorted(VALID_STAGES))}）")
        if meta.get("priority"):
            try:
                int(meta["priority"])
            except ValueError:
                errors.append(f"priority 必须为整数，当前为 '{meta['priority']}'")
        if meta.get("visual_evidence_mode") and meta["visual_evidence_mode"] not in VALID_VISUAL_MODES:
            errors.append(
                f"visual_evidence_mode 非法：'{meta['visual_evidence_mode']}'（允许值：public_images | redacted_private_with_synthetic_proof）"
            )
        if meta.get("privacy_scan") and "leaks=0" not in meta["privacy_scan"].lower():
            errors.append("privacy_scan 必须确认为 'leaks=0'")

    # Check 7 required H2 sections
    headings = [m.group(1).strip() for m in re.finditer(r"^##\s+(.+)$", body, flags=re.MULTILINE)]
    found_sections: list[int] = []
    for sec_num, kw in REQUIRED_SECTIONS:
        matched = any(
            re.match(rf"^{sec_num}\s*[\.\、\)\:]", h) or kw in h
            for h in headings
        )
        if matched:
            found_sections.append(sec_num)
        else:
            errors.append(f"缺少必填二级标题：## {sec_num}. {kw}...")

    # Check quantitative A/B markdown table presence
    has_ab_table = bool(re.search(r"^\|\s*[^|\n]+\|.*\n\|\s*:?-{2,}:?\s*\|", body, flags=re.MULTILINE))
    if not has_ab_table:
        errors.append("第 4 节缺少标准 Markdown 量化 A/B 对比表格（至少需含表头与分隔行）")

    # Visual evidence mode rules
    vmode = meta.get("visual_evidence_mode", "")
    image_refs = [m.group(1).strip() for m in re.finditer(r"!\[[^\]]*\]\(([^)\s]+)", body)]
    local_images: list[str] = []
    missing_images: list[str] = []
    for ref in image_refs:
        if ref.lower().startswith(("http://", "https://")):
            errors.append(f"禁止引用外网图床图片（违反 100% 离线规范）：{ref}")
        else:
            local_images.append(ref)
            if base_dir is not None:
                cand = (base_dir / ref).resolve()
                try:
                    cand.relative_to(base_dir.resolve())
                except ValueError:
                    errors.append(f"图片路径越界：{ref}")
                    continue
                if not cand.exists():
                    missing_images.append(ref)

    if vmode == "public_images":
        if not local_images:
            errors.append("visual_evidence_mode=public_images 时，第 5 节必须附带至少 1 张本地前后对比图片（![...](images/...)）")
        if missing_images:
            errors.append(f"报告引用的本地图片文件不存在：{', '.join(missing_images)}")
    elif vmode == "redacted_private_with_synthetic_proof":
        lower_body = body.lower()
        has_redaction_note = any(
            tok in body or tok in lower_body
            for tok in ("脱敏", "私有", "保密", "隐私", "redacted", "confidential", "private")
        )
        has_synthetic_proof = any(
            tok in body or tok in lower_body
            for tok in ("合成", "微单测", "unittest", "synthetic", "micro-fixture", "fixture")
        )
        if not has_redaction_note:
            errors.append("无图隐私脱敏模式必须在第 5 节写明私有/保密脱敏说明与本地人工视觉复核结论")
        if not has_synthetic_proof:
            errors.append("无图隐私脱敏模式必须在第 5/6 节提供公开合成件或微单测（unittest）复现证明")
        if not local_images:
            warnings.append("当前采用无图隐私脱敏模式（合规）；建议有条件时补充一张公开合成测试块对比图以便社区直观看懂。")

    # Privacy leak check
    privacy_leaks: list[str] = []
    for label, pat in _PRIVACY_PATTERNS:
        for m in pat.finditer(text):
            privacy_leaks.append(f"{label}: {m.group(0)[:60]}")
    if privacy_leaks:
        errors.append(f"隐私扫描未通过（发现 {len(privacy_leaks)} 处本机路径或外网图床泄露）：{privacy_leaks[0]}")

    return {
        "valid": len(errors) == 0,
        "schema": REPORT_SCHEMA,
        "metadata": meta,
        "visual_evidence_mode": vmode or "unspecified",
        "local_images": local_images,
        "sections_found": found_sections,
        "has_ab_table": has_ab_table,
        "privacy_leaks": privacy_leaks,
        "errors": errors,
        "warnings": warnings,
    }


def validate_operator_report_file(path: Path) -> dict[str, Any]:
    p = Path(path).resolve()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Operator report not found: {p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    res = validate_operator_report(text, base_dir=p.parent)
    res["report_path"] = str(p)
    return res
