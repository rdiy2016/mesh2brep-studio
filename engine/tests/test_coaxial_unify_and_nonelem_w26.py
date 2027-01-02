# Copyright 2026 Mesh2BRep Studio Contributors
# Licensed under the Apache License, Version 2.0
"""Unit tests for Wave 26: coaxial cylinder unification, regularizer metadata preservation & non-elementary triangle protection."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import trimesh

from engine.geometry_io import inspect_step_with_occt
from engine.solvers.wave6.v2_brep import RegularizerConfig, regularize
from engine.solvers.wave6.v2_brep.builder import (
    BuilderConfig,
    _merge_coaxial_adjacent_cylinders,
    build_brep,
)
from engine.solvers.wave6.v2_seg.schema import RegionSpec, SegmentationResult, compute_adjacencies
from engine.solvers.wave6.v2_seg.segmenter import SegConfig, segment_mesh


def _build_cylinder_mesh(radius: float = 10.0, height: float = 20.0, n_seg: int = 96) -> trimesh.Trimesh:
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    zs = [0.0, 0.5 * height, height]
    verts: list[list[float]] = []
    for z in zs:
        for th in thetas:
            verts.append([radius * float(np.cos(th)), radius * float(np.sin(th)), z])
    bot_c = len(verts)
    verts.append([0.0, 0.0, 0.0])
    top_c = len(verts)
    verts.append([0.0, 0.0, height])
    v_arr = np.asarray(verts, dtype=np.float64)

    faces: list[list[int]] = []
    for r_i in range(2):
        row0 = r_i * n_seg
        row1 = (r_i + 1) * n_seg
        for it in range(n_seg):
            it2 = (it + 1) % n_seg
            a, b = row0 + it, row0 + it2
            c, d = row1 + it, row1 + it2
            faces.append([a, b, d])
            faces.append([a, d, c])
    for it in range(n_seg):
        it2 = (it + 1) % n_seg
        faces.append([bot_c, it2, it])
    row_top = 2 * n_seg
    for it in range(n_seg):
        it2 = (it + 1) % n_seg
        faces.append([top_c, row_top + it, row_top + it2])
    mesh = trimesh.Trimesh(vertices=v_arr, faces=np.asarray(faces, dtype=np.int32), process=False)
    assert mesh.is_watertight
    return mesh


def _split_cylinder_seg_into_sectors(seg: SegmentationResult, n_sectors: int = 4) -> SegmentationResult:
    """Split the cylinder region in `seg` into `n_sectors` adjacent coaxial regions (simulating bowtie splits)."""
    seg.populate_face_indices()
    cyl_r = next(r for r in seg.regions if r.kind == "cylinder")
    verts = seg.vertices
    faces = seg.faces
    new_rids = seg.face_region_ids.copy()
    new_regions: list[RegionSpec] = []
    rid_cursor = 0

    for r in seg.regions:
        if r.region_id != cyl_r.region_id:
            fidx = r.face_indices
            new_rids[fidx] = rid_cursor
            new_regions.append(replace(r, region_id=rid_cursor))
            rid_cursor += 1
            continue
        fidx = r.face_indices
        cent = verts[faces[fidx]].mean(axis=1)
        angs = np.mod(np.arctan2(cent[:, 1], cent[:, 0]), 2.0 * np.pi)
        bins = np.floor(angs / (2.0 * np.pi / n_sectors)).astype(np.int32)
        bins = np.clip(bins, 0, n_sectors - 1)
        for s_i in range(n_sectors):
            sub_f = fidx[bins == s_i]
            if len(sub_f) == 0:
                continue
            # Introduce tiny 20 nm radius drift across sectors (like per-region L-BFGS/snap drift)
            p_sub = dict(r.params, radius=float(r.params["radius"]) + (s_i - 1.5) * 2.0e-5)
            new_rids[sub_f] = rid_cursor
            new_regions.append(
                replace(
                    r,
                    region_id=rid_cursor,
                    params=p_sub,
                    face_count=int(len(sub_f)),
                    face_indices=sub_f.astype(np.int32),
                )
            )
            rid_cursor += 1

    mesh = trimesh.Trimesh(verts, faces, process=False)
    adjs = compute_adjacencies(verts, faces, new_rids, seg.protected_edges, face_normals=mesh.face_normals)
    return replace(seg, face_region_ids=new_rids, regions=new_regions, adjacencies=adjs)


class TestCoaxialUnifyAndNonElemW26(unittest.TestCase):
    def test_merge_coaxial_adjacent_cylinders_unifies_split_barrel_and_ablates(self):
        mesh = _build_cylinder_mesh(radius=10.0, height=20.0, n_seg=96)
        seg = segment_mesh(mesh, SegConfig(tolerance_mm=0.02))
        split_seg = _split_cylinder_seg_into_sectors(seg, n_sectors=4)
        self.assertEqual(sum(1 for r in split_seg.regions if r.kind == "cylinder"), 4)

        merged_seg = _merge_coaxial_adjacent_cylinders(split_seg, tol_mm=0.02)
        self.assertEqual(sum(1 for r in merged_seg.regions if r.kind == "cylinder"), 1)

        cfg = BuilderConfig(tolerance_mm=0.02, use_cell_partition=False)
        with mock.patch.dict(os.environ, {"WAVE6_MERGE_COAXIAL_CYL_W26": "1"}):
            _, rep_on = build_brep(split_seg, config=cfg)
        self.assertTrue(rep_on.is_valid)
        self.assertEqual(rep_on.free_edge_count, 0)
        self.assertEqual(rep_on.surface_types.get("Cylinder", 0), 1)

        with mock.patch.dict(os.environ, {"WAVE6_MERGE_COAXIAL_CYL_W26": "0"}):
            _, rep_off = build_brep(split_seg, config=cfg)
        self.assertTrue(rep_off.is_valid)
        self.assertEqual(rep_off.free_edge_count, 0)
        self.assertGreaterEqual(rep_off.surface_types.get("Cylinder", 0), 4)

    def test_regularizer_preserves_retained_facet_non_elementary_metadata(self):
        mesh = _build_cylinder_mesh(radius=10.0, height=20.0, n_seg=96)
        seg = segment_mesh(mesh, SegConfig(tolerance_mm=0.02))
        seg.populate_face_indices()
        # Convert the cylinder region into a tagged non-elementary helical-thread retained_facet
        cyl_i = next(i for i, r in enumerate(seg.regions) if r.kind == "cylinder")
        new_regs = list(seg.regions)
        new_regs[cyl_i] = replace(
            new_regs[cyl_i],
            kind="retained_facet",
            params={"is_helical_thread": True, "non_elementary": True, "thread_turns": 3.5},
        )
        tagged_seg = replace(seg, regions=new_regs)
        reg_seg, _ = regularize(tagged_seg, config=RegularizerConfig())
        out_r = reg_seg.regions[cyl_i]
        self.assertEqual(out_r.kind, "retained_facet")
        self.assertTrue(out_r.params.get("is_helical_thread"))
        self.assertTrue(out_r.params.get("non_elementary"))

    def test_non_elementary_triangles_preserved_without_plane_compaction_and_labeled_distinctly(self):
        # Watertight box with subdivided coplanar quads on one side marked as non_elementary retained_facet
        box = trimesh.creation.box(extents=[20.0, 20.0, 20.0])
        box = box.subdivide()
        seg = segment_mesh(box, SegConfig(tolerance_mm=0.02))
        seg.populate_face_indices()
        # Tag one planar region as a non-elementary retained_facet (simulating bypassed non-elementary zone)
        target_i = 0
        new_regs = list(seg.regions)
        target_r = new_regs[target_i]
        new_regs[target_i] = replace(
            target_r,
            kind="retained_facet",
            params={"is_helical_thread": True, "non_elementary": True},
        )
        tagged_seg = replace(seg, regions=new_regs)
        tagged_seg.populate_face_indices()
        expected_ne_tris = int(target_r.face_count)
        self.assertGreaterEqual(expected_ne_tris, 4)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            step_on = td_p / "on.step"
            cfg = BuilderConfig(
                tolerance_mm=0.02,
                use_cell_partition=False,
                decimate_retained_tol_mm=0.0,
                verify_bidirectional=False,
            )
            with mock.patch.dict(os.environ, {"WAVE6_PRESERVE_NONELEM_TRIS_W26": "1"}):
                _, rep_on = build_brep(tagged_seg, step_out=step_on, config=cfg)

            self.assertTrue(rep_on.is_valid)
            self.assertEqual(rep_on.free_edge_count, 0)
            self.assertEqual(rep_on.retained_quads, 0)
            self.assertEqual(rep_on.retained_triangles, expected_ne_tris)

            # Verify inspect_step_with_occt classifies preserved non-elementary faces as code 8 (`non_elementary`),
            # completely distinct from grey analytic planes (`plane`) and crimson fallback (`retained`).
            s1_tri_cent = tagged_seg.vertices[tagged_seg.faces].mean(axis=1)
            reg_op_map = {
                str(r.region_id): {
                    "region_id": int(r.region_id),
                    "stage1_kind": r.kind,
                    "is_non_elementary": bool(r.params.get("non_elementary")),
                    "is_helical_thread": bool(r.params.get("is_helical_thread")),
                    "params": dict(r.params),
                    "stage1_passes": [],
                    "stage2_passes": ["non_elementary_mesh_preserved"] if r.kind == "retained_facet" else [],
                    "demotion_reason": "",
                    "peel_reason": "",
                }
                for r in tagged_seg.regions
            }
            insp = inspect_step_with_occt(
                step_on,
                td_p / "mesh.json",
                surface_provenance={
                    "region_operator_map": reg_op_map,
                    "stage1_tri_centroids": s1_tri_cent,
                    "stage1_tri_rids": tagged_seg.face_region_ids,
                },
            )
            sc = insp["metrics"]["surface_counts"]
            self.assertEqual(sc["non_elementary"], expected_ne_tris)
            self.assertEqual(sc["plane"], len(tagged_seg.regions) - 1)
            self.assertEqual(sc["retained"], 0)

            # Ablation: when WAVE6_PRESERVE_NONELEM_TRIS_W26=0, coplanar compaction merges them into fewer faces
            with mock.patch.dict(os.environ, {"WAVE6_PRESERVE_NONELEM_TRIS_W26": "0"}):
                _, rep_off = build_brep(tagged_seg, config=cfg)
            self.assertTrue(rep_off.is_valid)
            self.assertLess(rep_off.face_count, rep_on.face_count)


if __name__ == "__main__":
    unittest.main()
