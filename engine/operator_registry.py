# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Offline Hot-Pluggable Operator Pack Registry (`.py` & `.oppack.zip`)
====================================================================
Allows users on ANY packaged version of Mesh2BRep Studio to import, toggle,
inspect, hot-reload, or remove community Stage 1 (`SegAtomicPass`) and
Stage 2 (`V2AtomicPass` / `AtomicPass`) operators WITHOUT re-downloading
the full desktop installer or restarting the application!

Supported formats (100% offline, local SHA-256 + Zip-Slip protected):
  1. Single `.py` operator module exporting one or more standard hooks:
       - `register_seg_passes(registry)`  -> Wave 6.2 Stage 1 `SegPassRegistry`
       - `register_v2_passes(registry)`   -> Wave 6.2 Stage 2 `V2PassRegistry`
       - `register_passes(registry)`      -> Auto-routed / builtin `PassRegistry`
       - `create_stage1()` / `create_stage2()` / `create_stage3()`
  2. Standard `.oppack.zip` / `.zip` operator bundle containing:
       - `operator_pack.json` (optional manifest)
       - `<entry>.py` (operator source code)
       - `OPERATOR_REPORT.md` (optional improvement report, auto-validated
         against `docs/OPERATOR_REPORT_SPEC.md`!)
       - `images/*.png` (optional offline locked-camera 4-view comparison PNGs)
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from .operator_report import validate_operator_report_file

VALID_HOOKS = (
    "register_seg_passes",
    "register_v2_passes",
    "register_passes",
    "create_stage1",
    "create_stage2",
    "create_stage3",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _ProbeRegistry:
    """Minimal duck-typed registry used to inspect what passes a plugin registers."""

    def __init__(self) -> None:
        self.registered: list[Any] = []
        self.removed: list[str] = []

    def register(self, pass_obj: Any) -> None:
        self.registered.append(pass_obj)

    def replace(self, pass_obj: Any) -> None:
        self.registered.append(pass_obj)

    def remove(self, name: str) -> None:
        self.removed.append(str(name))


def _pass_obj_to_spec(p: Any, default_stage: str) -> dict[str, Any]:
    phase = str(getattr(p, "phase", "") or "")
    stage = default_stage
    if not stage:
        if phase in ("pre_filter", "pre_decompose", "decompose", "post_decompose", "merge", "finalize", "post_select"):
            stage = "stage1_seg"
        else:
            stage = "stage2_brep"
    return {
        "name": str(getattr(p, "name", type(p).__name__)),
        "stage": stage,
        "phase": phase,
        "category": str(getattr(p, "category", "custom")),
        "version": str(getattr(p, "version", "1.0.0")),
        "priority": int(getattr(p, "priority", 50)),
        "target_features": [str(x) for x in (getattr(p, "target_features", ()) or ())],
    }


def _looks_like_seg_pass(p: Any) -> bool:
    phase = str(getattr(p, "phase", "") or "")
    if phase in ("pre_filter", "pre_decompose", "decompose", "post_decompose", "merge", "finalize", "post_select"):
        return True
    name = str(getattr(p, "name", "") or "")
    return name.startswith("seg_")


def _looks_like_v2_pass(p: Any) -> bool:
    phase = str(getattr(p, "phase", "") or "")
    if phase in ("pre_build", "pre_sew", "post_sew", "post_build", "regularize", "freeform", "compact"):
        return True
    return False


class OperatorRegistry:
    """Manages local user-imported operator packs inside `<data_dir>/operators/`."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.operators_dir = self.data_dir / "operators"
        self.operators_dir.mkdir(parents=True, exist_ok=True)
        self.registry_file = self.operators_dir / "registry.json"
        self.reload_generation = 1
        self._module_cache: dict[str, tuple[int, Any]] = {}

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.registry_file.exists():
            return {}
        try:
            data = json.loads(self.registry_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save(self, reg: dict[str, dict[str, Any]]) -> None:
        tmp = self.registry_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.registry_file)

    def _load_module(self, op_id: str, entry_path: Path, *, force_reload: bool = False) -> Any:
        cached = self._module_cache.get(op_id)
        if cached and not force_reload and cached[0] == self.reload_generation:
            return cached[1]
        entry = Path(entry_path).resolve()
        if not entry.exists():
            raise FileNotFoundError(f"Operator entry script not found: {entry}")
        mod_name = f"mesh2brep_op_{op_id}_g{self.reload_generation}"
        pack_dir = str(entry.parent)
        added_sys_path = False
        if pack_dir not in sys.path:
            sys.path.insert(0, pack_dir)
            added_sys_path = True
        try:
            importlib.invalidate_caches()
            try:
                pyc_path = Path(importlib.util.cache_from_source(str(entry)))
                if pyc_path.exists():
                    pyc_path.unlink()
            except Exception:
                pass
            spec = importlib.util.spec_from_file_location(mod_name, str(entry))
            if not spec or not spec.loader:
                raise RuntimeError(f"Unable to load Python module spec from {entry}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            self._module_cache[op_id] = (self.reload_generation, mod)
            return mod
        finally:
            if added_sys_path:
                try:
                    sys.path.remove(pack_dir)
                except ValueError:
                    pass

    def _inspect_module(self, op_id: str, entry_path: Path) -> dict[str, Any]:
        """Validate entry script and extract exported hooks + pass specs without mutating live registries."""
        mod = self._load_module(op_id, entry_path, force_reload=True)
        hooks = [h for h in VALID_HOOKS if callable(getattr(mod, h, None))]
        if not hooks:
            raise ValueError(
                "算子文件未导出任何标准入口函数！请至少实现以下之一："
                "register_seg_passes(registry)、register_v2_passes(registry)、"
                "register_passes(registry) 或 create_stage1/2/3()。"
            )

        provided_passes: list[dict[str, Any]] = []
        removed_passes: list[str] = []
        has_seg = "register_seg_passes" in hooks or "create_stage1" in hooks
        has_v2 = "register_v2_passes" in hooks or "create_stage2" in hooks

        if "register_seg_passes" in hooks:
            pr = _ProbeRegistry()
            mod.register_seg_passes(pr)
            for p in pr.registered:
                provided_passes.append(_pass_obj_to_spec(p, "stage1_seg"))
            removed_passes.extend(pr.removed)

        if "register_v2_passes" in hooks:
            pr = _ProbeRegistry()
            mod.register_v2_passes(pr)
            for p in pr.registered:
                provided_passes.append(_pass_obj_to_spec(p, "stage2_brep"))
            removed_passes.extend(pr.removed)

        if "register_passes" in hooks:
            pr = _ProbeRegistry()
            mod.register_passes(pr)
            for p in pr.registered:
                st = "stage1_seg" if _looks_like_seg_pass(p) else "stage2_brep"
                if st == "stage1_seg":
                    has_seg = True
                else:
                    has_v2 = True
                provided_passes.append(_pass_obj_to_spec(p, st))
            removed_passes.extend(pr.removed)

        if has_seg and has_v2:
            stage = "both"
        elif has_seg:
            stage = "stage1_seg"
        elif has_v2:
            stage = "stage2_brep"
        else:
            stage = "stage3_verify"

        doc = (inspect.getdoc(mod) or "").splitlines()
        summary = doc[0].strip() if doc else ""

        return {
            "hooks": hooks,
            "stage": stage,
            "provided_passes": provided_passes,
            "removed_passes": removed_passes,
            "doc_summary": summary,
        }

    def list_operators(self) -> list[dict[str, Any]]:
        reg = self._load()
        out: list[dict[str, Any]] = []
        for oid, info in reg.items():
            entry_p = Path(info.get("entry_path", ""))
            rep_p = Path(info.get("report_path", "")) if info.get("report_path") else None
            item = dict(info)
            item["id"] = oid
            item["exists"] = entry_p.exists()
            item["has_report"] = bool(rep_p and rep_p.exists())
            out.append(item)
        out.sort(key=lambda x: x.get("installed_at", ""), reverse=True)
        return out

    def get_operator(self, op_id: str) -> dict[str, Any]:
        reg = self._load()
        if op_id not in reg:
            raise KeyError(f"Operator pack not found: {op_id}")
        item = dict(reg[op_id])
        item["id"] = op_id
        item["exists"] = Path(item.get("entry_path", "")).exists()
        return item

    def install_from_path(
        self,
        src_path: Path,
        *,
        display_name: str = "",
        enable: bool = True,
    ) -> dict[str, Any]:
        """Install a `.py` operator module or `.oppack.zip` / `.zip` operator bundle locally."""
        src = Path(src_path).resolve()
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Operator file not found: {src}")

        suffix = src.suffix.lower()
        if suffix not in (".py", ".zip"):
            raise ValueError(f"不支持的算子文件格式 '{suffix}'，请导入 .py 单文件算子或 .oppack.zip / .zip 算子包。")

        file_sha = sha256_file(src)
        short_id = f"op_{file_sha[:12]}"
        target_dir = self.operators_dir / short_id
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.mkdir(parents=True, exist_ok=True)

        manifest: dict[str, Any] = {
            "name": display_name or src.stem.replace(".oppack", ""),
            "display_name": display_name or src.stem.replace(".oppack", ""),
            "version": "1.0.0",
            "author": "community",
            "license": "Apache-2.0",
            "ablation_env": "",
            "description": "",
            "min_studio_version": "0.1.0",
        }
        entry_path: Path | None = None
        report_path: Path | None = None
        pack_kind = "zip_pack" if suffix == ".zip" else "single_py"

        try:
            if suffix == ".zip":
                with zipfile.ZipFile(src, "r") as zf:
                    root_resolved = target_dir.resolve()
                    for member in zf.infolist():
                        dest = (target_dir / member.filename).resolve()
                        try:
                            dest.relative_to(root_resolved)
                        except ValueError as exc:
                            raise ValueError(f"压缩包内存在越界路径（已拦截）: {member.filename}") from exc
                        if member.is_dir():
                            dest.mkdir(parents=True, exist_ok=True)
                        else:
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            with zf.open(member) as src_f, dest.open("wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f)

                # Locate manifest (allow either root or single top-level folder inside zip)
                mf_cands = list(target_dir.glob("operator_pack.json")) + list(target_dir.glob("*/operator_pack.json"))
                pack_root = mf_cands[0].parent if mf_cands else target_dir
                if mf_cands:
                    m_raw = json.loads(mf_cands[0].read_text(encoding="utf-8"))
                    if isinstance(m_raw, dict):
                        for k in ("name", "display_name", "version", "author", "license", "ablation_env", "description", "min_studio_version", "stage"):
                            if m_raw.get(k):
                                manifest[k] = m_raw[k]
                        if m_raw.get("entry"):
                            cand = (pack_root / str(m_raw["entry"])).resolve()
                            cand.relative_to(target_dir.resolve())
                            if cand.exists() and cand.is_file():
                                entry_path = cand
                        if m_raw.get("report"):
                            rcand = (pack_root / str(m_raw["report"])).resolve()
                            rcand.relative_to(target_dir.resolve())
                            if rcand.exists() and rcand.is_file():
                                report_path = rcand
                        if m_raw.get("expected_sha256") and entry_path is not None:
                            actual = sha256_file(entry_path)
                            if actual.lower() != str(m_raw["expected_sha256"]).lower():
                                raise ValueError(
                                    f"算子入口 SHA-256 校验失败：期望 {str(m_raw['expected_sha256'])[:12]}，实际 {actual[:12]}"
                                )

                if entry_path is None:
                    py_files = [
                        p for p in sorted(target_dir.rglob("*.py"))
                        if not p.name.startswith("test_") and "__pycache__" not in p.parts
                    ]
                    # Prefer a .py file declaring a standard hook
                    for cand in py_files:
                        txt = cand.read_text(encoding="utf-8", errors="ignore")
                        if any(f"def {h}" in txt for h in VALID_HOOKS):
                            entry_path = cand
                            break
                    if entry_path is None and py_files:
                        entry_path = py_files[0]
                if entry_path is None:
                    raise ValueError("算子压缩包内未找到任何 .py 算子入口文件。")

                if report_path is None:
                    for pat in ("OPERATOR_REPORT.md", "*/OPERATOR_REPORT.md", "*report*.md", "*REPORT*.md"):
                        found = list(target_dir.glob(pat))
                        if found:
                            report_path = found[0]
                            break
            else:
                entry_path = target_dir / src.name
                shutil.copy2(src, entry_path)
                # Check if sibling OPERATOR_REPORT.md exists next to source (not copied unless bundled)

            inspected = self._inspect_module(short_id, entry_path)
            report_validation: dict[str, Any] | None = None
            if report_path is not None and report_path.exists():
                report_validation = validate_operator_report_file(report_path)
                rmeta = report_validation.get("metadata") or {}
                if rmeta.get("operator_name") and manifest["name"] == src.stem.replace(".oppack", ""):
                    manifest["name"] = rmeta["operator_name"]
                if rmeta.get("version") and manifest["version"] == "1.0.0":
                    manifest["version"] = rmeta["version"]
                if rmeta.get("ablation_env") and not manifest.get("ablation_env"):
                    manifest["ablation_env"] = rmeta["ablation_env"]
                if rmeta.get("author") and manifest["author"] == "community":
                    manifest["author"] = rmeta["author"]

            if not manifest.get("description"):
                manifest["description"] = inspected.get("doc_summary") or "用户本地导入的离线算子扩展包"

            total_bytes = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
            entry_rec: dict[str, Any] = {
                "id": short_id,
                "name": str(manifest["name"]),
                "display_name": str(manifest.get("display_name") or manifest["name"]),
                "version": str(manifest.get("version", "1.0.0")),
                "stage": str(manifest.get("stage") or inspected["stage"]),
                "pack_kind": pack_kind,
                "author": str(manifest.get("author", "community")),
                "license": str(manifest.get("license", "Apache-2.0")),
                "ablation_env": str(manifest.get("ablation_env", "")),
                "description": str(manifest.get("description", "")),
                "entry_path": str(entry_path),
                "report_path": str(report_path) if report_path else "",
                "report_validation": report_validation,
                "hooks": inspected["hooks"],
                "provided_passes": inspected["provided_passes"],
                "removed_passes": inspected["removed_passes"],
                "sha256": sha256_file(entry_path),
                "size_kb": round(total_bytes / 1024.0, 2),
                "enabled": bool(enable),
                "installed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            reg = self._load()
            reg[short_id] = entry_rec
            self._save(reg)
            self.reload_all()
            return entry_rec
        except Exception:
            shutil.rmtree(target_dir, ignore_errors=True)
            raise

    def toggle_operator(self, op_id: str, enabled: bool) -> dict[str, Any]:
        reg = self._load()
        if op_id not in reg:
            raise KeyError(f"Operator pack not found: {op_id}")
        reg[op_id]["enabled"] = bool(enabled)
        self._save(reg)
        self.reload_all()
        return self.get_operator(op_id)

    def delete_operator(self, op_id: str) -> None:
        reg = self._load()
        info = reg.pop(op_id, None)
        self._save(reg)
        if info:
            d = self.operators_dir / op_id
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
        self.reload_all()

    def reload_all(self) -> dict[str, Any]:
        """Hot-reload all installed operator packs without restarting the desktop app."""
        self.reload_generation += 1
        self._module_cache.clear()
        for k in list(sys.modules.keys()):
            if k.startswith("mesh2brep_op_"):
                sys.modules.pop(k, None)
        for cache_dir in self.operators_dir.rglob("__pycache__"):
            if cache_dir.is_dir():
                shutil.rmtree(cache_dir, ignore_errors=True)
        importlib.invalidate_caches()

        reg = self._load()
        loaded = 0
        errors: list[dict[str, str]] = []
        changed = False
        for oid, info in reg.items():
            entry_p = Path(info.get("entry_path", ""))
            if not entry_p.exists():
                if info.get("enabled"):
                    errors.append({"id": oid, "name": info.get("name", oid), "error": "entry_path missing"})
                continue
            if not info.get("enabled"):
                continue
            try:
                insp = self._inspect_module(oid, entry_p)
                info["hooks"] = insp["hooks"]
                info["provided_passes"] = insp["provided_passes"]
                info["removed_passes"] = insp["removed_passes"]
                info["sha256"] = sha256_file(entry_p)
                if info.get("report_path") and Path(info["report_path"]).exists():
                    info["report_validation"] = validate_operator_report_file(Path(info["report_path"]))
                loaded += 1
                changed = True
            except Exception as exc:
                errors.append({"id": oid, "name": info.get("name", oid), "error": str(exc)})
        if changed:
            self._save(reg)
        return {
            "reload_generation": self.reload_generation,
            "loaded_count": loaded,
            "errors": errors,
            "active_fingerprint": self.active_fingerprint(),
        }

    def get_enabled_operators(self) -> list[dict[str, Any]]:
        return [op for op in self.list_operators() if op.get("enabled") and op.get("exists")]

    def active_fingerprint(self) -> str:
        enabled = self.get_enabled_operators()
        if not enabled:
            return "builtin"
        raw = "|".join(f"{op['id']}:{op.get('sha256', '')[:12]}" for op in sorted(enabled, key=lambda x: x["id"]))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def has_enabled_seg_hooks(self) -> bool:
        for op in self.get_enabled_operators():
            hooks = set(op.get("hooks") or [])
            if "register_seg_passes" in hooks:
                return True
            if "register_passes" in hooks and any(p.get("stage") == "stage1_seg" for p in (op.get("provided_passes") or [])):
                return True
        return False

    def has_enabled_v2_hooks(self) -> bool:
        for op in self.get_enabled_operators():
            hooks = set(op.get("hooks") or [])
            if "register_v2_passes" in hooks:
                return True
            if "register_passes" in hooks and any(p.get("stage") != "stage1_seg" for p in (op.get("provided_passes") or [])):
                return True
        return False

    def apply_to_seg_registry(self, seg_registry: Any) -> list[dict[str, Any]]:
        """Inject all enabled Stage 1 operator packs into a `SegPassRegistry`."""
        applied: list[dict[str, Any]] = []
        for op in self.get_enabled_operators():
            hooks = set(op.get("hooks") or [])
            if "register_seg_passes" not in hooks and "register_passes" not in hooks:
                continue
            mod = self._load_module(op["id"], Path(op["entry_path"]))
            if "register_seg_passes" in hooks:
                mod.register_seg_passes(seg_registry)
                applied.append({"pack_id": op["id"], "pack_name": op["name"], "hook": "register_seg_passes"})
            elif "register_passes" in hooks:
                pr = _ProbeRegistry()
                mod.register_passes(pr)
                seg_objs = [p for p in pr.registered if _looks_like_seg_pass(p)]
                if seg_objs:
                    for p in seg_objs:
                        seg_registry.register(p)
                    applied.append({"pack_id": op["id"], "pack_name": op["name"], "hook": "register_passes"})
        return applied

    def apply_to_v2_registry(self, v2_registry: Any) -> list[dict[str, Any]]:
        """Inject all enabled Stage 2 operator packs into a `V2PassRegistry`."""
        applied: list[dict[str, Any]] = []
        for op in self.get_enabled_operators():
            hooks = set(op.get("hooks") or [])
            if "register_v2_passes" not in hooks and "register_passes" not in hooks:
                continue
            mod = self._load_module(op["id"], Path(op["entry_path"]))
            if "register_v2_passes" in hooks:
                mod.register_v2_passes(v2_registry)
                applied.append({"pack_id": op["id"], "pack_name": op["name"], "hook": "register_v2_passes"})
            elif "register_passes" in hooks:
                pr = _ProbeRegistry()
                mod.register_passes(pr)
                v2_objs = [p for p in pr.registered if _looks_like_v2_pass(p) or not _looks_like_seg_pass(p)]
                if v2_objs:
                    for p in v2_objs:
                        if not getattr(p, "phase", None):
                            setattr(p, "phase", "post_sew")
                        v2_registry.register(p)
                    applied.append({"pack_id": op["id"], "pack_name": op["name"], "hook": "register_passes"})
        return applied

    def apply_to_builtin_registry(self, builtin_registry: Any) -> list[dict[str, Any]]:
        applied: list[dict[str, Any]] = []
        for op in self.get_enabled_operators():
            hooks = set(op.get("hooks") or [])
            if "register_passes" not in hooks:
                continue
            mod = self._load_module(op["id"], Path(op["entry_path"]))
            mod.register_passes(builtin_registry)
            applied.append({"pack_id": op["id"], "pack_name": op["name"], "hook": "register_passes"})
        return applied

    def get_stage_overrides(self) -> dict[str, Any]:
        """Return any `create_stage1/2/3()` overrides exported by enabled operator packs."""
        overrides: dict[str, Any] = {}
        for op in self.get_enabled_operators():
            hooks = set(op.get("hooks") or [])
            if not (hooks & {"create_stage1", "create_stage2", "create_stage3"}):
                continue
            mod = self._load_module(op["id"], Path(op["entry_path"]))
            for key, fn in (("stage1", "create_stage1"), ("stage2", "create_stage2"), ("stage3", "create_stage3")):
                if fn in hooks:
                    overrides[key] = getattr(mod, fn)()
        return overrides

    def get_operator_report(self, op_id: str) -> dict[str, Any]:
        """Return the bundled `OPERATOR_REPORT.md` markdown text + validation + resolved image paths."""
        op = self.get_operator(op_id)
        rp = Path(op.get("report_path") or "")
        if not rp or not rp.exists():
            return {
                "id": op_id,
                "name": op["name"],
                "has_report": False,
                "markdown": "",
                "validation": None,
                "images": [],
            }
        text = rp.read_text(encoding="utf-8", errors="replace")
        val = validate_operator_report_file(rp)
        resolved_images: list[dict[str, str]] = []
        base = rp.parent.resolve()
        for rel in val.get("local_images") or []:
            cand = (base / rel).resolve()
            try:
                cand.relative_to(base)
            except ValueError:
                continue
            if cand.exists() and cand.is_file():
                resolved_images.append({"rel": rel, "abs_path": str(cand)})
        return {
            "id": op_id,
            "name": op["name"],
            "has_report": True,
            "report_path": str(rp),
            "markdown": text,
            "validation": val,
            "images": resolved_images,
        }
