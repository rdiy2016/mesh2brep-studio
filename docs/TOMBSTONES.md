# Mesh2BRep Studio — Open-Source Engineering Tombstones (Do Not Repeat!)

Every falsified hypothesis, silent failure mode, and verified geometric invariant discovered by human engineers or AI agents is recorded here so future contributors never burn compute on known dead ends.

## Geometry & B-Rep Invariants
1. **[TB-001 · Tangent-Cusp Pinching]**: When subdividing a curved chord near a Cylinder-Plane tangent cusp of radius $R$, shortening the first chord $s_2$ until its normal sag $y(s_2) = s_2^2/(2R)$ falls below $1.6U$ triggers commercial kernel edge-pinching (`pinched_face_edges`). Always guard chord subdivision with an explicit normal-gap invariant check rather than filename-based overrides.
2. **[TB-002 · Unconstrained QEM Deviation Creep]**: Dropping analytic boundary plane constraints (`v_planes`) during retained-triangle QEM simplification at tolerances near `0.0085 mm` causes bidirectional max deviation to creep right up to the `0.020 mm` failure boundary (`0.01998 mm`). Preserve tangent/boundary plane constraints (`v_planes`) to keep max deviation growth near `+0.00000 mm`.
3. **[TB-003 · Scalar Curvature Injection Poisoning]**: Injecting raw neural-predicted scalar curvature (`k1`/`k2`) directly into downstream primitive fitting degrades torus/cylinder classification accuracy. Restrict neural geometric priors to gated surface normals (`dot >= 0` orientation check + geodesic angle clamp `<= 15°`) and leave curvature estimation to exact local quadratic/analytic fits.
4. **[TB-004 · Seam Ensemble Torus Loss]**: Naively ensembling edge-seam probabilities (`50/50`) can lower face counts superficially while silently destroying valid tori and curved analytic regions. Every neural/heuristic module MUST pass additive A/B ablation verifying zero torus/curved-surface regression before merging.

## System & Multi-Agent Operations
5. **[TB-005 · CPU Oversubscription Thrashing]**: Launching more concurrent OCCT/B-Rep Python builds than physical CPU cores causes severe L3 cache thrashing and `1.5×–2×` per-part slowdown. Enforce `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `BELOW_NORMAL_PRIORITY_CLASS`, and a global concurrent slot limit (`<= physical_cores / 2`).
6. **[TB-006 · Cache Stage 1 Before Tuning Stage 2]**: Stage 1 segmentation + neural refinement often consumes `15%–30%` of total per-part runtime. Always content-address and cache `SegNode` outputs so Stage 2 (`builder`/`regularizer`) sweeps skip redundant segmentation.
