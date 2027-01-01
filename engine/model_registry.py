# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""
Optional Drag-and-Drop Neural Model Pack Registry (Offline-Only)
================================================================
Base Mesh2BRep Studio requires ZERO neural weights and ZERO multi-GB PyTorch!
Users who want optional neural acceleration (e.g., FaceDualGNN, NeuDiffGeoNet)
download lightweight `.cadmodel.zip` or `.onnx` files separately and drag-and-drop
them directly into the desktop app.

Security & Integrity:
- Pure local file copy + SHA-256 verification (ZERO network calls!).
- Safe zip extraction (guards against Zip-Slip path traversal).
- Persists enable/disable state in local `models/registry.json`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any


VALID_ROLES = {"normal_denoiser", "primitive_classifier", "seam_predictor", "globfit_refiner", "custom"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    def __init__(self, data_dir: Path):
        self.models_dir = Path(data_dir) / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.registry_file = self.models_dir / "registry.json"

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

    def list_models(self) -> list[dict[str, Any]]:
        reg = self._load()
        out = []
        for mid, info in reg.items():
            p = Path(info.get("weights_path", ""))
            item = dict(info)
            item["id"] = mid
            item["exists"] = p.exists()
            out.append(item)
        out.sort(key=lambda x: x.get("installed_at", ""), reverse=True)
        return out

    def install_from_path(self, src_path: Path, *, role: str = "custom", display_name: str = "") -> dict[str, Any]:
        """Install an optional `.cadmodel.zip` / `.zip` / `.onnx` / `.pt` model pack locally."""
        src = Path(src_path).resolve()
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Model file not found: {src}")

        suffix = src.suffix.lower()
        if suffix not in (".zip", ".onnx", ".pt", ".pth", ".safetensors"):
            raise ValueError(f"Unsupported model file type '{suffix}'. Use .cadmodel.zip, .onnx, or .pt.")

        file_sha = sha256_file(src)
        short_id = f"mdl_{file_sha[:12]}"
        target_dir = self.models_dir / short_id
        target_dir.mkdir(parents=True, exist_ok=True)

        manifest: dict[str, Any] = {
            "name": display_name or src.stem,
            "role": role if role in VALID_ROLES else "custom",
            "version": "1.0.0",
            "runtime": "onnxruntime" if suffix == ".onnx" else "external_python",
            "description": "User-imported optional neural model pack (100% offline)",
            "license": "Check model card",
        }
        weights_path: Path | None = None

        if suffix == ".zip":
            try:
                with zipfile.ZipFile(src, "r") as zf:
                    root_resolved = target_dir.resolve()
                    for member in zf.infolist():
                        # Strict Path.relative_to Zip-Slip path traversal guard
                        dest = (target_dir / member.filename).resolve()
                        try:
                            dest.relative_to(root_resolved)
                        except ValueError as exc:
                            raise ValueError(f"Unsafe path in archive: {member.filename}") from exc
                        if member.is_dir():
                            dest.mkdir(parents=True, exist_ok=True)
                        else:
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            with zf.open(member) as src_f, dest.open("wb") as dst_f:
                                shutil.copyfileobj(src_f, dst_f)

                mf = target_dir / "model_manifest.json"
                if mf.exists():
                    m_raw = json.loads(mf.read_text(encoding="utf-8"))
                    manifest.update({k: v for k, v in m_raw.items() if k in manifest or k in ("weights", "expected_sha256", "input_spec")})
                    if m_raw.get("weights"):
                        cand = (target_dir / str(m_raw["weights"])).resolve()
                        try:
                            cand.relative_to(root_resolved)
                        except ValueError as exc:
                            raise ValueError(f"Unsafe weights path in manifest: {m_raw['weights']}") from exc
                        if cand.exists():
                            weights_path = cand
                if weights_path is None:
                    for ext in ("*.onnx", "*.safetensors", "*.pt", "*.pth"):
                        found = list(target_dir.rglob(ext))
                        if found:
                            weights_path = found[0]
                            break
                if weights_path is None:
                    raise ValueError("Zip archive does not contain any .onnx / .pt / .safetensors weights file.")
                if manifest.get("expected_sha256"):
                    actual = sha256_file(weights_path)
                    if actual.lower() != str(manifest["expected_sha256"]).lower():
                        raise ValueError(f"SHA-256 mismatch! Expected {manifest['expected_sha256'][:12]}, got {actual[:12]}")
                if weights_path.suffix.lower() == ".onnx":
                    manifest["runtime"] = "onnxruntime"
            except Exception:
                shutil.rmtree(target_dir, ignore_errors=True)
                raise
        else:
            weights_path = target_dir / src.name
            shutil.copy2(src, weights_path)

        size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2)
        entry = {
            "id": short_id,
            "name": str(manifest["name"]),
            "role": str(manifest.get("role", "custom")),
            "version": str(manifest.get("version", "1.0.0")),
            "runtime": str(manifest.get("runtime", "onnxruntime")),
            "description": str(manifest.get("description", "")),
            "license": str(manifest.get("license", "")),
            "weights_path": str(weights_path),
            "sha256": sha256_file(weights_path),
            "size_mb": size_mb,
            "enabled": True,
            "installed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        reg = self._load()
        reg[short_id] = entry
        self._save(reg)
        return entry

    def toggle_model(self, model_id: str, enabled: bool) -> dict[str, Any]:
        reg = self._load()
        if model_id not in reg:
            raise KeyError(f"Model not found: {model_id}")
        reg[model_id]["enabled"] = bool(enabled)
        self._save(reg)
        return reg[model_id]

    def delete_model(self, model_id: str) -> None:
        reg = self._load()
        info = reg.pop(model_id, None)
        self._save(reg)
        if info:
            d = self.models_dir / model_id
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)

    def get_enabled_models(self) -> list[dict[str, Any]]:
        return [m for m in self.list_models() if m.get("enabled") and m.get("exists")]
