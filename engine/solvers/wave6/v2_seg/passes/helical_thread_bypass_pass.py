# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Pass 1.5: Conformal Helical Thread Bypass (`seg_helical_thread_bypass`).

Detects dense multi-turn helical thread smooth connected components using strictly
SO(3)- and scale-invariant geometric criteria (full azimuthal wrap, >=2 radial
oscillation turns per angular sector, symmetric opposing angled flank normals, and
cross-sector helical phase anti-correlation distinguishing true helices from
axisymmetric grooves).

Plan A (Zero Geometry Alteration):
- Removes the helical thread smooth_cc from `ctx.remaining_ccs` so Stage 1 skips
  costly VSA/decompose/merge shredding (preventing 30k-65k thread triangles from
  being shattered into ~1,000 fake tiny planes/tori).
- Emits the thread intact as a tagged `retained_facet` (`params["is_helical_thread"] = True`)
  so Stage 2 preserves the exact 3D thread geometry watertight within tolerance while
  keeping adjacent analytic cylinders completely clean and fast!
- Toggle off anytime via `WAVE6_SEG_THREAD_BYPASS=0` (or `WAVE6_SEG_DISABLED_PASSES`).
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from .base import SegPassContext


def _detect_helical_thread_cc(
    feat: Any,
    cc_faces: np.ndarray,
    *,
    min_tris: int = 400,
) -> dict[str, Any] | None:
    """Return helical thread descriptor dict if `cc_faces` is a true multi-turn helical thread."""
    if len(cc_faces) < min_tris:
        return None

    pts = feat.face_centroids[cc_faces]
    fn = feat.face_normals[cc_faces]
    areas = feat.face_areas[cc_faces]
    w = np.maximum(areas, 1e-12)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return None

    c0 = np.average(pts, axis=0, weights=w)
    rel0 = pts - c0
    cov_p = (rel0 * w[:, None]).T @ rel0 / w_sum
    _, vecs_p = np.linalg.eigh(cov_p)
    cov_n = (fn * w[:, None]).T @ fn / w_sum
    _, vecs_n = np.linalg.eigh(cov_n)

    best: dict[str, Any] | None = None
    for cand in list(vecs_p.T) + list(vecs_n.T):
        norm_c = float(np.linalg.norm(cand))
        if norm_c < 1e-12:
            continue
        ax = cand / norm_c
        z = rel0 @ ax
        r_vec = rel0 - z[:, None] * ax[None, :]
        r = np.linalg.norm(r_vec, axis=1)
        r_mean = float(r.mean())
        if r_mean < 1e-3:
            continue
        r_std = float(r.std() / r_mean)
        if not (0.005 < r_std < 0.16):
            continue
        z_min = float(z.min())
        z_max = float(z.max())
        z_span = z_max - z_min
        if z_span < 0.15 * r_mean:
            continue

        na = fn @ ax
        pos_f = float(np.mean((na > 0.18) & (na < 0.88)))
        neg_f = float(np.mean((na < -0.18) & (na > -0.88)))
        if pos_f < 0.22 or neg_f < 0.22:
            continue
        if min(pos_f, neg_f) / max(pos_f, neg_f) < 0.55:
            continue

        # Orthonormal basis perpendicular to axis
        u = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = u - float(u @ ax) * ax
        u /= float(np.linalg.norm(u))
        v = np.cross(ax, u)
        theta = np.arctan2(r_vec @ v, r_vec @ u)

        th_bins = np.unique(np.floor((theta + np.pi) / (2.0 * np.pi) * 24.0).astype(np.int32) % 24)
        th_cov = len(th_bins) / 24.0
        if th_cov < 0.75:
            continue

        # Radial oscillation count per 45-degree angular sector
        n_zbins = 48
        turns_list: list[float] = []
        sector_profiles: dict[int, np.ndarray] = {}
        inv_span = 1.0 / max(z_span, 1e-9)
        for q in range(8):
            lo = -np.pi + q * (np.pi * 0.25)
            hi = lo + (np.pi * 0.25)
            qm = (theta >= lo) & (theta < hi)
            if int(np.count_nonzero(qm)) < 24:
                continue
            zq = z[qm]
            rq = r[qm]
            bi = np.clip(np.floor((zq - z_min) * inv_span * n_zbins).astype(np.int32), 0, n_zbins - 1)
            sums = np.bincount(bi, weights=rq, minlength=n_zbins)
            cnts = np.bincount(bi, minlength=n_zbins)
            valid = cnts > 0
            if int(np.count_nonzero(valid)) < 10:
                continue
            rm = sums[valid] / cnts[valid]
            rm_med = float(np.median(rm))
            rm_c = rm - rm_med
            db = 0.25 * float(np.std(rm_c))
            if db < 1e-6:
                continue
            sgn = np.where(rm_c > db, 1, np.where(rm_c < -db, -1, 0))
            nz = sgn[sgn != 0]
            flips = int(np.sum(nz[1:] != nz[:-1])) if len(nz) > 1 else 0
            turns_list.append(flips * 0.5)
            prof = np.full(n_zbins, np.nan, dtype=np.float64)
            prof[valid] = rm_c
            sector_profiles[q] = prof

        if len(turns_list) < 6:
            continue
        med_turns = float(np.median(turns_list))
        if med_turns < 2.0:
            continue

        # Helical phase anti-correlation across opposite (180 deg) or quadrature (90 deg) sectors:
        # distinguishes genuine helices from axisymmetric concentric grooves/bellows (corr ~ +1.0).
        opp_corrs: list[float] = []
        for q in range(4):
            a = sector_profiles.get(q)
            b = sector_profiles.get(q + 4)
            if a is not None and b is not None:
                m = np.isfinite(a) & np.isfinite(b)
                if int(np.count_nonzero(m)) >= 12 and np.std(a[m]) > 1e-6 and np.std(b[m]) > 1e-6:
                    opp_corrs.append(float(np.corrcoef(a[m], b[m])[0, 1]))
        opp_corr = float(np.median(opp_corrs)) if opp_corrs else 1.0

        quad_corrs: list[float] = []
        for q in range(6):
            a = sector_profiles.get(q)
            b = sector_profiles.get(q + 2)
            if a is not None and b is not None:
                m = np.isfinite(a) & np.isfinite(b)
                if int(np.count_nonzero(m)) >= 12 and np.std(a[m]) > 1e-6 and np.std(b[m]) > 1e-6:
                    quad_corrs.append(float(np.corrcoef(a[m], b[m])[0, 1]))
        quad_corr = float(np.median(quad_corrs)) if quad_corrs else 1.0

        if min(opp_corr, quad_corr) >= 0.65:
            continue

        info = {
            "is_helical_thread": True,
            "non_elementary": True,
            "thread_axis": [round(float(x), 5) for x in ax],
            "thread_origin": [round(float(x), 4) for x in c0],
            "thread_r_min": round(float(r.min()), 4),
            "thread_r_max": round(float(r.max()), 4),
            "thread_z_span": round(z_span, 4),
            "thread_turns": round(med_turns, 2),
            "thread_opp_corr": round(opp_corr, 3),
            "face_count": int(len(cc_faces)),
        }
        if best is None or info["thread_turns"] > best["thread_turns"]:
            best = info

    return best


class HelicalThreadBypassPass:
    """Bypass dense multi-turn helical threads cleanly without altering 3D thread geometry."""

    name = "seg_helical_thread_bypass"
    category = "seg_thread_bypass"
    phase = "pre_decompose"
    version = "1.0.0"
    priority = 15
    target_features = ("seg_has_smooth_curved", "seg_has_high_curvature")

    def guard(self, ctx: SegPassContext) -> bool:
        if os.environ.get("WAVE6_SEG_THREAD_BYPASS", "1") == "0":
            return False
        return len(ctx.remaining_ccs) > 0

    def apply(self, ctx: SegPassContext) -> dict[str, Any]:
        from ..segmenter import _ProxyPatch

        feat = ctx.feat
        old_whole_fits = ctx.metadata.get("whole_fits") or {}
        next_remaining: list[np.ndarray] = []
        next_whole_fits: dict[int, Any] = {}
        bypassed_bands: list[dict[str, Any]] = list(ctx.metadata.get("helical_thread_bands") or [])
        bypassed_cc_cnt = 0
        bypassed_tris = 0

        for idx, cc_faces in enumerate(ctx.remaining_ccs):
            info = _detect_helical_thread_cc(feat, cc_faces)
            if info is not None:
                ctx.patches.append(_ProxyPatch(faces=cc_faces, kind="retained_facet", params=info))
                bypassed_bands.append({"faces": set(int(f) for f in cc_faces.tolist()), "info": info})
                bypassed_cc_cnt += 1
                bypassed_tris += int(len(cc_faces))
                continue
            if idx in old_whole_fits:
                next_whole_fits[len(next_remaining)] = old_whole_fits[idx]
            next_remaining.append(cc_faces)

        ctx.remaining_ccs = next_remaining
        ctx.metadata["whole_fits"] = next_whole_fits
        if bypassed_bands:
            ctx.metadata["helical_thread_bands"] = bypassed_bands
            if "seg_has_helical_thread" not in ctx.feature_tags:
                ctx.feature_tags.append("seg_has_helical_thread")

        return {
            "applied": bypassed_cc_cnt,
            "notes": (
                f"bypassed_thread_ccs={bypassed_cc_cnt}, tris={bypassed_tris}"
                if bypassed_cc_cnt > 0
                else "no multi-turn helical thread detected"
            ),
        }
