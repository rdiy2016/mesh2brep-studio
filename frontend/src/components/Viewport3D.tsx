import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { api } from "../api";
import {
  SURFACE_COLORS,
  type BrepEdgeInfo,
  type BrepFaceInfo,
  type BrepVertexInfo,
  type MeshPayload,
  type SegRegionInfo,
} from "../types";

interface Props {
  meshPath: string;
  title?: string;
  layer?: "stl" | "seg" | "brep";
  stlTriangleCount?: number;
  brepFaceCount?: number;
  brepSurfaceCounts?: Record<string, number>;
  faceTypesOverride?: number[] | null;
  overrideSurfaceCounts?: Record<string, number> | null;
}

type PickMode = "face" | "edge" | "vertex" | "off";

type PickedEntity =
  | { kind: "seg_region"; id: number; info: SegRegionInfo | null; triCount: number }
  | { kind: "brep_face"; id: number; info: BrepFaceInfo | null; triCount: number }
  | { kind: "brep_edge"; id: number; info: BrepEdgeInfo }
  | { kind: "brep_vertex"; id: number; info: BrepVertexInfo };

interface SceneHandles {
  scene?: THREE.Scene;
  darkGrid?: THREE.GridHelper;
  lightGrid?: THREE.GridHelper;
  normMesh?: THREE.Mesh;
  normMat?: THREE.MeshStandardMaterial;
  retMesh?: THREE.Mesh;
  retMat?: THREE.MeshStandardMaterial;
  edgeLines?: THREE.LineSegments;
  edgeMat?: THREE.LineBasicMaterial;
  retEdgeLines?: THREE.LineSegments;
  retEdgeMat?: THREE.LineBasicMaterial;
  facetLines?: THREE.LineSegments;
  facetMat?: THREE.LineBasicMaterial;
  wireGroup?: THREE.Group;
  highlightGroup?: THREE.Group;
  normTriOrigIdx?: number[];
  retTriOrigIdx?: number[];
  diag?: number;
}

const KIND_LABELS: Record<string, { label: string; color: string }> = {
  plane: { label: "平面 Plane", color: "#94a3b8" },
  cylinder: { label: "圆柱 Cylinder", color: "#38bdf8" },
  cone: { label: "圆锥 Cone", color: "#22d3ee" },
  sphere: { label: "球面 Sphere", color: "#34d399" },
  torus: { label: "环面 Torus", color: "#a78bfa" },
  retained: { label: "残余三角 Retained", color: "#f43f5e" },
  retained_facet: { label: "保留自由/非初等面 Retained", color: "#f43f5e" },
  non_elementary: { label: "非初等原网格（未重建）Non-Elem", color: "#f97316" },
  bspline: { label: "样条 Spline", color: "#fbbf24" },
  other: { label: "其他曲面 Other", color: "#cbd5e1" },
};

const CURVE_LABELS: Record<string, string> = {
  Line: "直线 Line",
  Circle: "圆/圆弧 Circle",
  Ellipse: "椭圆弧 Ellipse",
  BSpline: "B样条交线 BSpline",
  Hyperbola: "双曲线 Hyperbola",
  Parabola: "抛物线 Parabola",
  Bezier: "贝塞尔曲线 Bezier",
  Offset: "偏置曲线 Offset",
  Other: "其他曲线 Other",
};

function fmtVec(v: any, digits = 3): string {
  if (!Array.isArray(v) || v.length < 3) return "-";
  return `(${Number(v[0]).toFixed(digits)}, ${Number(v[1]).toFixed(digits)}, ${Number(v[2]).toFixed(digits)})`;
}

function formatParams(params: Record<string, any> | undefined): Array<[string, string]> {
  if (!params) return [];
  const rows: Array<[string, string]> = [];
  if (params.radius_mm !== undefined && params.radius_mm !== null) {
    rows.push(["半径 R", `${Number(params.radius_mm).toFixed(4)} mm`]);
  }
  if (params.major_radius_mm !== undefined && params.major_radius_mm !== null) {
    rows.push(["主半径 R", `${Number(params.major_radius_mm).toFixed(4)} mm`]);
  }
  if (params.minor_radius_mm !== undefined && params.minor_radius_mm !== null) {
    rows.push(["管半径 r", `${Number(params.minor_radius_mm).toFixed(4)} mm`]);
  }
  if (params.semi_angle_deg !== undefined && params.semi_angle_deg !== null) {
    rows.push(["半顶角 α", `${Number(params.semi_angle_deg).toFixed(3)}°`]);
  } else if (params.half_angle_deg !== undefined && params.half_angle_deg !== null) {
    rows.push(["半顶角 α", `${Number(params.half_angle_deg).toFixed(3)}°`]);
  }
  if (params.normal) {
    rows.push(["法向量 n", fmtVec(params.normal, 4)]);
  }
  if (params.axis) {
    rows.push(["轴方向 a", fmtVec(params.axis, 4)]);
  }
  if (params.center) {
    rows.push(["中心/轴点", fmtVec(params.center, 3)]);
  }
  if (params.apex) {
    rows.push(["圆锥顶点", fmtVec(params.apex, 3)]);
  }
  if (params.d !== undefined && params.d !== null) {
    rows.push(["平面截距 d", `${Number(params.d).toFixed(4)} mm`]);
  }
  return rows;
}

function distPointToSeg2D(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
): { dist: number; t: number } {
  const vx = bx - ax;
  const vy = by - ay;
  const len2 = vx * vx + vy * vy;
  if (len2 <= 1e-9) {
    return { dist: Math.hypot(px - ax, py - ay), t: 0 };
  }
  let t = ((px - ax) * vx + (py - ay) * vy) / len2;
  t = Math.max(0, Math.min(1, t));
  const cx = ax + t * vx;
  const cy = ay + t * vy;
  return { dist: Math.hypot(px - cx, py - cy), t };
}

function disposeGroup(group: THREE.Group) {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    const obj = child as any;
    if (obj.geometry && typeof obj.geometry.dispose === "function") {
      obj.geometry.dispose();
    }
    if (obj.material) {
      if (Array.isArray(obj.material)) {
        obj.material.forEach((m: any) => m && typeof m.dispose === "function" && m.dispose());
      } else if (typeof obj.material.dispose === "function") {
        obj.material.dispose();
      }
    }
  }
}

export const Viewport3D: React.FC<Props> = ({
  meshPath,
  title,
  layer = "stl",
  stlTriangleCount,
  brepFaceCount,
  brepSurfaceCounts,
  faceTypesOverride = null,
  overrideSurfaceCounts = null,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [meshData, setMeshData] = useState<MeshPayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");

  const [showEdges, setShowEdges] = useState(layer !== "stl");
  const [showTriMesh, setShowTriMesh] = useState(layer === "stl");
  const [wireframe, setWireframe] = useState(false);
  const [isolateRetained, setIsolateRetained] = useState(false);
  const [pickMode, setPickMode] = useState<PickMode>(layer === "stl" ? "off" : "face");
  const [selectedEntity, setSelectedEntity] = useState<PickedEntity | null>(null);
  const [isLightTheme, setIsLightTheme] = useState(
    () => document.documentElement.getAttribute("data-theme") === "light"
  );

  useEffect(() => {
    const sync = () => setIsLightTheme(document.documentElement.getAttribute("data-theme") === "light");
    sync();
    const mo = new MutationObserver(sync);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => mo.disconnect();
  }, []);

  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const sphericalRef = useRef({ theta: -Math.PI / 4, phi: 1.02, radius: 100 });
  const targetRef = useRef(new THREE.Vector3(0, 0, 0));
  const baseRadiusRef = useRef(100);
  const handlesRef = useRef<SceneHandles>({});
  const pickModeRef = useRef<PickMode>(pickMode);
  const layerRef = useRef(layer);
  const meshDataRef = useRef<MeshPayload | null>(meshData);

  pickModeRef.current = pickMode;
  layerRef.current = layer;
  meshDataRef.current = meshData;

  const isBrepLayer = layer === "brep";
  const hasFaceIds = Boolean(meshData?.face_ids && meshData.face_ids.length > 0);
  const hasBrepEdges = Boolean(meshData?.brep_edges && meshData.brep_edges.length > 0);
  const hasBrepVertices = Boolean(meshData?.brep_vertices && meshData.brep_vertices.length > 0);

  // Auto-adapt defaults when switching between Stage 0 STL / Stage 1 Seg / Stage 2 STEP or changing part mesh
  useEffect(() => {
    setWireframe(false);
    setIsolateRetained(false);
    setSelectedEntity(null);
    if (layer === "stl") {
      setShowTriMesh(true);
      setShowEdges(false);
      setPickMode("off");
    } else if (layer === "seg") {
      setShowTriMesh(false);
      setShowEdges(true);
      setPickMode("face");
    } else {
      setShowTriMesh(false);
      setShowEdges(true);
      setPickMode("face");
    }
  }, [layer, meshPath]);

  const applyCamera = () => {
    const cam = cameraRef.current;
    if (!cam) return;
    const { theta, phi, radius } = sphericalRef.current;
    const clampedPhi = Math.max(0.05, Math.min(Math.PI - 0.05, phi));
    sphericalRef.current.phi = clampedPhi;
    const x = radius * Math.sin(clampedPhi) * Math.cos(theta);
    const y = radius * Math.sin(clampedPhi) * Math.sin(theta);
    const z = radius * Math.cos(clampedPhi);
    cam.position.set(targetRef.current.x + x, targetRef.current.y + y, targetRef.current.z + z);
    cam.up.set(0, 0, 1);
    cam.lookAt(targetRef.current);
  };

  const setPreset = (preset: "iso" | "front" | "right" | "top") => {
    const r = baseRadiusRef.current;
    if (preset === "iso") sphericalRef.current = { theta: -Math.PI / 4, phi: 1.02, radius: r };
    else if (preset === "front") sphericalRef.current = { theta: -Math.PI / 2, phi: Math.PI / 2, radius: r };
    else if (preset === "right") sphericalRef.current = { theta: 0, phi: Math.PI / 2, radius: r };
    else if (preset === "top") sphericalRef.current = { theta: -Math.PI / 2, phi: 0.05, radius: r };
    applyCamera();
  };

  const selectBrepFaceById = (fid: number) => {
    const md = meshDataRef.current;
    if (!md) return;
    let triCount = 0;
    if (md.face_ids) {
      for (let i = 0; i < md.face_ids.length; i++) {
        if (md.face_ids[i] === fid) triCount++;
      }
    }
    const info = md.brep_faces?.find((f) => f.face_id === fid) || null;
    setPickMode("face");
    setSelectedEntity({ kind: "brep_face", id: fid, info, triCount });
  };

  const applyVisualStyle = (
    edgesOn: boolean,
    triMeshOn: boolean,
    wireOn: boolean,
    isolate: boolean,
    brepMode: boolean,
    lightMode: boolean
  ) => {
    const h = handlesRef.current;

    if (h.scene) {
      h.scene.background = new THREE.Color(lightMode ? "#e4ebf4" : "#0d131f");
    }
    if (h.darkGrid) h.darkGrid.visible = !lightMode;
    if (h.lightGrid) h.lightGrid.visible = lightMode;

    if (h.normMat && h.normMesh) {
      h.normMesh.visible = !wireOn;
      h.normMat.transparent = isolate;
      h.normMat.opacity = isolate ? 0.16 : 1.0;
      h.normMat.depthWrite = !isolate;
      h.normMat.needsUpdate = true;
    }

    if (h.retMat && h.retMesh) {
      h.retMesh.visible = !wireOn;
      h.retMat.emissive.set(isolate ? "#9f1239" : "#3b0714");
      h.retMat.needsUpdate = true;
    }

    if (h.edgeLines && h.edgeMat) {
      if (brepMode) {
        h.edgeLines.visible = wireOn || edgesOn;
        h.edgeMat.color.set(wireOn ? (lightMode ? 0x0369a1 : 0x38bdf8) : 0x020617);
        h.edgeMat.opacity = wireOn ? (isolate ? 0.22 : 0.95) : isolate ? 0.22 : 0.94;
      } else {
        h.edgeLines.visible = !wireOn && edgesOn;
        h.edgeMat.color.set(0x020617);
        h.edgeMat.opacity = isolate ? 0.22 : 0.92;
      }
      h.edgeMat.needsUpdate = true;
    }

    if (h.retEdgeLines && h.retEdgeMat) {
      h.retEdgeLines.visible = brepMode && (wireOn || edgesOn || isolate);
      h.retEdgeMat.color.set(wireOn || isolate ? (lightMode ? 0xe11d48 : 0xfb7185) : 0xbe123c);
      h.retEdgeMat.opacity = 0.98;
      h.retEdgeMat.needsUpdate = true;
    }

    if (h.facetLines && h.facetMat) {
      h.facetLines.visible = !brepMode && !wireOn && triMeshOn;
      h.facetMat.opacity = isolate ? 0.14 : lightMode ? 0.36 : 0.42;
      h.facetMat.needsUpdate = true;
    }

    if (h.wireGroup) {
      h.wireGroup.visible = !brepMode && wireOn;
      h.wireGroup.children.forEach((child) => {
        const mesh = child as THREE.Mesh;
        const mat = mesh.material as THREE.MeshBasicMaterial;
        if (mesh.name === "wire_norm") {
          mat.vertexColors = !lightMode;
          mat.color.set(lightMode ? 0x334155 : 0xffffff);
          mat.opacity = isolate ? 0.14 : 0.85;
          mat.needsUpdate = true;
        }
      });
    }
  };

  useEffect(() => {
    let alive = true;
    if (!meshPath) {
      setMeshData(null);
      return;
    }
    setLoading(true);
    setErr("");
    api
      .fetchMesh(meshPath)
      .then((d) => {
        if (alive) setMeshData(d);
      })
      .catch((e) => {
        if (alive) setErr(String(e.message || e));
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [meshPath]);

  // Build scene ONCE per meshData change — toggling display or pick mode NEVER resets camera!
  useEffect(() => {
    const container = hostRef.current;
    if (!container || !meshData) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0d131f");

    const w = Math.max(container.clientWidth, 160);
    const h = Math.max(container.clientHeight, 160);
    const camera = new THREE.PerspectiveCamera(40, w / h, 0.05, 100000);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    // Three-point CAD studio lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.68));
    const d1 = new THREE.DirectionalLight(0xffffff, 0.92);
    d1.position.set(1, -1, 1.5);
    scene.add(d1);
    const d2 = new THREE.DirectionalLight(0x93c5fd, 0.45);
    d2.position.set(-1.2, 1.1, -0.6);
    scene.add(d2);

    const nTris = meshData.triangle_count;
    const pos = new Float32Array(meshData.positions);
    const nrm = new Float32Array(meshData.normals);
    const ft =
      faceTypesOverride && faceTypesOverride.length === nTris
        ? faceTypesOverride
        : meshData.face_types;
    const fidsAll = meshData.face_ids || [];
    const fallbackFaceIdSet = new Set<number>();
    if (meshData.brep_faces) {
      for (const bf of meshData.brep_faces) {
        if (bf.is_fallback || Boolean(bf.demotion_reason)) {
          fallbackFaceIdSet.add(bf.face_id);
        }
      }
    }

    const normPos: number[] = [];
    const normNrm: number[] = [];
    const normCol: number[] = [];
    const normTriOrigIdx: number[] = [];
    const retPos: number[] = [];
    const retNrm: number[] = [];
    const retTriOrigIdx: number[] = [];
    const colorCache: Record<number, THREE.Color> = {};
    for (const [k, v] of Object.entries(SURFACE_COLORS)) {
      colorCache[Number(k)] = new THREE.Color(v.hex);
    }

    for (let t = 0; t < nTris; t++) {
      const code = ft[t] ?? 0;
      const fidT = fidsAll[t];
      const isFbTri = code === 5 || (fidT !== undefined && fallbackFaceIdSet.has(fidT));
      const base = t * 9;
      if (isFbTri) {
        retTriOrigIdx.push(t);
        for (let k = 0; k < 9; k++) {
          retPos.push(pos[base + k]);
          retNrm.push(nrm[base + k]);
        }
      } else {
        normTriOrigIdx.push(t);
        const c = colorCache[code] || colorCache[0];
        for (let k = 0; k < 9; k++) {
          normPos.push(pos[base + k]);
          normNrm.push(nrm[base + k]);
        }
        for (let v = 0; v < 3; v++) {
          normCol.push(c.r, c.g, c.b);
        }
      }
    }

    const bb = meshData.bbox;
    const diag = Math.max(bb.diag || 10, 1);

    const handles: SceneHandles = {
      scene,
      normTriOrigIdx,
      retTriOrigIdx,
      diag,
    };
    const wireGroup = new THREE.Group();
    handles.wireGroup = wireGroup;

    if (normPos.length > 0) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(normPos, 3));
      g.setAttribute("normal", new THREE.Float32BufferAttribute(normNrm, 3));
      g.setAttribute("color", new THREE.Float32BufferAttribute(normCol, 3));
      const mat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.46,
        metalness: 0.12,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1.5,
        polygonOffsetUnits: 1.5,
      });
      const mesh = new THREE.Mesh(g, mat);
      scene.add(mesh);
      handles.normMesh = mesh;
      handles.normMat = mat;

      const wMat = new THREE.MeshBasicMaterial({
        vertexColors: true,
        wireframe: true,
        transparent: true,
        opacity: 0.85,
      });
      const wMesh = new THREE.Mesh(g, wMat);
      wMesh.name = "wire_norm";
      wireGroup.add(wMesh);
    }

    if (retPos.length > 0) {
      const gr = new THREE.BufferGeometry();
      gr.setAttribute("position", new THREE.Float32BufferAttribute(retPos, 3));
      gr.setAttribute("normal", new THREE.Float32BufferAttribute(retNrm, 3));
      const matR = new THREE.MeshStandardMaterial({
        color: new THREE.Color("#f43f5e"),
        emissive: new THREE.Color("#3b0714"),
        roughness: 0.4,
        metalness: 0.08,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1.2,
        polygonOffsetUnits: 1.2,
      });
      const meshR = new THREE.Mesh(gr, matR);
      scene.add(meshR);
      handles.retMesh = meshR;
      handles.retMat = matR;

      const wMatR = new THREE.MeshBasicMaterial({
        color: new THREE.Color("#fb7185"),
        wireframe: true,
        transparent: true,
        opacity: 0.95,
      });
      const wMeshR = new THREE.Mesh(gr, wMatR);
      wMeshR.name = "wire_ret";
      wireGroup.add(wMeshR);
    }

    scene.add(wireGroup);

    // Real STL triangle facet overlay (used ONLY on Stage 0 STL / Stage 1 Seg)
    const fullGeo = new THREE.BufferGeometry();
    fullGeo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    const wfGeo = new THREE.WireframeGeometry(fullGeo);
    const facetMat = new THREE.LineBasicMaterial({
      color: 0x0f172a,
      transparent: true,
      opacity: 0.42,
    });
    const facetLines = new THREE.LineSegments(wfGeo, facetMat);
    facetLines.renderOrder = 1;
    scene.add(facetLines);
    handles.facetLines = facetLines;
    handles.facetMat = facetMat;

    // True STEP B-Rep topological face boundaries (analytic faces)
    if (meshData.edges && meshData.edges.length >= 6) {
      const eg = new THREE.BufferGeometry();
      eg.setAttribute("position", new THREE.Float32BufferAttribute(meshData.edges, 3));
      const em = new THREE.LineBasicMaterial({
        color: 0x020617,
        transparent: true,
        opacity: 0.94,
      });
      const lines = new THREE.LineSegments(eg, em);
      lines.renderOrder = 2;
      scene.add(lines);
      handles.edgeLines = lines;
      handles.edgeMat = em;
    }

    // True STEP edges of any un-reconstructed retained triangle faces or free edges!
    if (meshData.retained_edges && meshData.retained_edges.length >= 6) {
      const reg = new THREE.BufferGeometry();
      reg.setAttribute("position", new THREE.Float32BufferAttribute(meshData.retained_edges, 3));
      const rem = new THREE.LineBasicMaterial({
        color: 0xbe123c,
        transparent: true,
        opacity: 0.98,
      });
      const rLines = new THREE.LineSegments(reg, rem);
      rLines.renderOrder = 3;
      scene.add(rLines);
      handles.retEdgeLines = rLines;
      handles.retEdgeMat = rem;
    }

    // Dedicated highlight overlay group for interactive Point / Edge / Face picking
    const highlightGroup = new THREE.Group();
    highlightGroup.renderOrder = 6;
    scene.add(highlightGroup);
    handles.highlightGroup = highlightGroup;

    targetRef.current.set(bb.center[0], bb.center[1], bb.center[2]);
    baseRadiusRef.current = diag * 1.45;
    camera.near = Math.max(0.01, diag * 0.002);
    camera.far = diag * 40;
    camera.updateProjectionMatrix();

    const darkGrid = new THREE.GridHelper(diag * 2.2, 16, 0x25334d, 0x162033);
    darkGrid.rotation.x = Math.PI / 2;
    darkGrid.position.set(bb.center[0], bb.center[1], bb.min[2] - diag * 0.02);
    scene.add(darkGrid);
    handles.darkGrid = darkGrid;

    const lightGrid = new THREE.GridHelper(diag * 2.2, 16, 0x94a3b8, 0xcbd5e1);
    lightGrid.rotation.x = Math.PI / 2;
    lightGrid.position.set(bb.center[0], bb.center[1], bb.min[2] - diag * 0.02);
    scene.add(lightGrid);
    handles.lightGrid = lightGrid;

    handlesRef.current = handles;
    applyVisualStyle(showEdges, showTriMesh, wireframe, isolateRetained, isBrepLayer, isLightTheme);

    setPreset("iso");

    const raycaster = new THREE.Raycaster();
    const ndcPt = new THREE.Vector2();
    const projA = new THREE.Vector3();
    const projB = new THREE.Vector3();

    const handlePick = (clientX: number, clientY: number) => {
      const mode = pickModeRef.current;
      const curLayer = layerRef.current;
      const md = meshDataRef.current;
      if (mode === "off" || !md || curLayer === "stl") return;

      const rect = renderer.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const px = clientX - rect.left;
      const py = clientY - rect.top;
      ndcPt.x = (px / rect.width) * 2 - 1;
      ndcPt.y = -(py / rect.height) * 2 + 1;

      camera.updateMatrixWorld();
      raycaster.setFromCamera(ndcPt, camera);
      const targets: THREE.Object3D[] = [];
      if (handles.normMesh) targets.push(handles.normMesh);
      if (handles.retMesh) targets.push(handles.retMesh);
      const hits = targets.length > 0 ? raycaster.intersectObjects(targets, false) : [];

      let frontNdcZ = 1.0;
      if (hits.length > 0) {
        const hp = hits[0].point.clone().project(camera);
        frontNdcZ = hp.z;
      }

      if (mode === "face") {
        if (hits.length === 0 || !md.face_ids || md.face_ids.length === 0) {
          setSelectedEntity(null);
          return;
        }
        const hit = hits[0];
        const fi = hit.faceIndex;
        if (fi === undefined || fi === null) return;
        const origTri =
          hit.object === handles.normMesh
            ? handles.normTriOrigIdx?.[fi]
            : hit.object === handles.retMesh
            ? handles.retTriOrigIdx?.[fi]
            : undefined;
        if (origTri === undefined) return;
        const fid = md.face_ids[origTri];
        if (fid === undefined || fid < 0) {
          setSelectedEntity(null);
          return;
        }
        let triCount = 0;
        for (let i = 0; i < md.face_ids.length; i++) {
          if (md.face_ids[i] === fid) triCount++;
        }
        if (curLayer === "seg") {
          const info = md.seg_regions?.find((r) => r.region_id === fid) || null;
          setSelectedEntity({ kind: "seg_region", id: fid, info, triCount });
        } else {
          const info = md.brep_faces?.find((f) => f.face_id === fid) || null;
          setSelectedEntity({ kind: "brep_face", id: fid, info, triCount });
        }
        return;
      }

      if (mode === "edge" && curLayer === "brep") {
        const edges = md.brep_edges || [];
        if (edges.length === 0) return;
        const rw = rect.width;
        const rh = rect.height;
        let bestEdge: BrepEdgeInfo | null = null;
        let bestScore = Infinity;

        for (let ei = 0; ei < edges.length; ei++) {
          const ed = edges[ei];
          const pts = ed.pts;
          if (!pts || pts.length < 6) continue;
          const nPts = Math.floor(pts.length / 3);
          projA.set(pts[0], pts[1], pts[2]).project(camera);
          let ax = (projA.x * 0.5 + 0.5) * rw;
          let ay = (-projA.y * 0.5 + 0.5) * rh;
          let az = projA.z;

          for (let pi = 1; pi < nPts; pi++) {
            const idx = pi * 3;
            projB.set(pts[idx], pts[idx + 1], pts[idx + 2]).project(camera);
            const bx = (projB.x * 0.5 + 0.5) * rw;
            const by = (-projB.y * 0.5 + 0.5) * rh;
            const bz = projB.z;

            if (az >= -1 && az <= 1 && bz >= -1 && bz <= 1) {
              const { dist, t } = distPointToSeg2D(px, py, ax, ay, bx, by);
              if (dist <= 14) {
                const segZ = az + (bz - az) * t;
                const occPenalty = hits.length > 0 && segZ > frontNdcZ + 0.012 ? 11 : 0;
                const score = dist + occPenalty + segZ * 0.25;
                if (score < bestScore) {
                  bestScore = score;
                  bestEdge = ed;
                }
              }
            }
            ax = bx;
            ay = by;
            az = bz;
          }
        }
        if (bestEdge) {
          setSelectedEntity({ kind: "brep_edge", id: bestEdge.edge_id, info: bestEdge });
        } else {
          setSelectedEntity(null);
        }
        return;
      }

      if (mode === "vertex" && curLayer === "brep") {
        const verts = md.brep_vertices || [];
        if (verts.length === 0) return;
        const rw = rect.width;
        const rh = rect.height;
        let bestV: BrepVertexInfo | null = null;
        let bestScore = Infinity;

        for (let vi = 0; vi < verts.length; vi++) {
          const v = verts[vi];
          projA.set(v.xyz[0], v.xyz[1], v.xyz[2]).project(camera);
          if (projA.z < -1 || projA.z > 1) continue;
          const sx = (projA.x * 0.5 + 0.5) * rw;
          const sy = (-projA.y * 0.5 + 0.5) * rh;
          const dist = Math.hypot(px - sx, py - sy);
          if (dist <= 16) {
            const occPenalty = hits.length > 0 && projA.z > frontNdcZ + 0.012 ? 13 : 0;
            const score = dist + occPenalty + projA.z * 0.25;
            if (score < bestScore) {
              bestScore = score;
              bestV = v;
            }
          }
        }
        if (bestV) {
          setSelectedEntity({ kind: "brep_vertex", id: bestV.vertex_id, info: bestV });
        } else {
          setSelectedEntity(null);
        }
      }
    };

    let dragMode: "none" | "orbit" | "pan" = "none";
    let downX = 0;
    let downY = 0;
    let downBtn = 0;
    let lastX = 0;
    let lastY = 0;
    const dom = renderer.domElement;

    const onDown = (e: PointerEvent) => {
      dragMode = e.button === 2 || e.shiftKey ? "pan" : "orbit";
      downX = e.clientX;
      downY = e.clientY;
      downBtn = e.button;
      lastX = e.clientX;
      lastY = e.clientY;
      dom.setPointerCapture(e.pointerId);
    };
    const onMove = (e: PointerEvent) => {
      if (dragMode === "none") return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (dragMode === "orbit") {
        sphericalRef.current.theta -= dx * 0.0075;
        sphericalRef.current.phi -= dy * 0.0075;
        applyCamera();
      } else {
        const panScale = sphericalRef.current.radius * 0.0014;
        const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0);
        const up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1);
        targetRef.current.addScaledVector(right, -dx * panScale);
        targetRef.current.addScaledVector(up, dy * panScale);
        applyCamera();
      }
    };
    const onUp = (e: PointerEvent) => {
      const moved = Math.hypot(e.clientX - downX, e.clientY - downY);
      dragMode = "none";
      if (downBtn === 0 && !e.shiftKey && moved <= 5) {
        handlePick(e.clientX, e.clientY);
      }
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.12 : 0.89;
      sphericalRef.current.radius = Math.max(diag * 0.15, Math.min(diag * 12, sphericalRef.current.radius * factor));
      applyCamera();
    };
    const onCtx = (e: MouseEvent) => e.preventDefault();

    dom.addEventListener("pointerdown", onDown);
    dom.addEventListener("pointermove", onMove);
    dom.addEventListener("pointerup", onUp);
    dom.addEventListener("wheel", onWheel, { passive: false });
    dom.addEventListener("contextmenu", onCtx);

    let raf = 0;
    const renderLoop = () => {
      raf = requestAnimationFrame(renderLoop);
      renderer.render(scene, camera);
    };
    renderLoop();

    const ro = new ResizeObserver(() => {
      const nw = Math.max(container.clientWidth, 120);
      const nh = Math.max(container.clientHeight, 120);
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    });
    ro.observe(container);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      dom.removeEventListener("pointerdown", onDown);
      dom.removeEventListener("pointermove", onMove);
      dom.removeEventListener("pointerup", onUp);
      dom.removeEventListener("wheel", onWheel);
      dom.removeEventListener("contextmenu", onCtx);
      disposeGroup(highlightGroup);
      fullGeo.dispose();
      wfGeo.dispose();
      handlesRef.current = {};
      renderer.dispose();
    };
  }, [meshData, faceTypesOverride]);

  // Instant style & theme update without rebuilding WebGL or resetting camera!
  useEffect(() => {
    applyVisualStyle(showEdges, showTriMesh, wireframe, isolateRetained, isBrepLayer, isLightTheme);
  }, [showEdges, showTriMesh, wireframe, isolateRetained, isBrepLayer, isLightTheme]);

  // Rebuild 3D highlight mesh/edge/vertex overlay whenever selection changes!
  useEffect(() => {
    const h = handlesRef.current;
    const group = h.highlightGroup;
    if (!group) return;
    disposeGroup(group);
    if (!selectedEntity || !meshData) return;

    const diag = h.diag || Math.max(meshData.bbox?.diag || 10, 1);

    if (selectedEntity.kind === "seg_region" || selectedEntity.kind === "brep_face") {
      const fids = meshData.face_ids || [];
      const pos = meshData.positions;
      const nrm = meshData.normals;
      const selPos: number[] = [];
      const selNrm: number[] = [];
      const targetId = selectedEntity.id;

      for (let t = 0; t < fids.length; t++) {
        if (fids[t] === targetId) {
          const base = t * 9;
          for (let k = 0; k < 9; k++) {
            selPos.push(pos[base + k]);
            selNrm.push(nrm[base + k]);
          }
        }
      }

      if (selPos.length >= 9) {
        const sg = new THREE.BufferGeometry();
        sg.setAttribute("position", new THREE.Float32BufferAttribute(selPos, 3));
        sg.setAttribute("normal", new THREE.Float32BufferAttribute(selNrm, 3));
        const sm = new THREE.MeshStandardMaterial({
          color: 0xfbbf24,
          emissive: 0xd97706,
          emissiveIntensity: 0.72,
          roughness: 0.35,
          metalness: 0.1,
          transparent: true,
          opacity: 0.72,
          side: THREE.DoubleSide,
          polygonOffset: true,
          polygonOffsetFactor: -2,
          polygonOffsetUnits: -2,
          depthWrite: false,
        });
        const mesh = new THREE.Mesh(sg, sm);
        mesh.renderOrder = 6;
        group.add(mesh);

        if (selectedEntity.kind === "seg_region") {
          const eg = new THREE.EdgesGeometry(sg, 28);
          const em = new THREE.LineBasicMaterial({
            color: 0xfef08a,
            transparent: true,
            opacity: 0.85,
          });
          const contour = new THREE.LineSegments(eg, em);
          contour.renderOrder = 7;
          group.add(contour);
        }
      }

      // Highlight exact OCCT topological boundary edges of the selected B-Rep face!
      if (selectedEntity.kind === "brep_face" && meshData.brep_edges) {
        const segPts: number[] = [];
        for (const ed of meshData.brep_edges) {
          if (ed.adjacent_faces.includes(targetId) && ed.pts.length >= 6) {
            const nPts = Math.floor(ed.pts.length / 3);
            for (let i = 0; i < nPts - 1; i++) {
              const a = i * 3;
              const b = (i + 1) * 3;
              segPts.push(ed.pts[a], ed.pts[a + 1], ed.pts[a + 2], ed.pts[b], ed.pts[b + 1], ed.pts[b + 2]);
            }
          }
        }
        if (segPts.length >= 6) {
          const beg = new THREE.BufferGeometry();
          beg.setAttribute("position", new THREE.Float32BufferAttribute(segPts, 3));
          const bem = new THREE.LineBasicMaterial({
            color: 0xfacc15,
            depthTest: false,
            transparent: true,
            opacity: 0.98,
          });
          const lines = new THREE.LineSegments(beg, bem);
          lines.renderOrder = 9;
          group.add(lines);
        }
      }
      return;
    }

    if (selectedEntity.kind === "brep_edge") {
      const pts = selectedEntity.info.pts;
      if (pts.length >= 6) {
        const lg = new THREE.BufferGeometry();
        lg.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
        const lm = new THREE.LineBasicMaterial({
          color: 0xfacc15,
          depthTest: false,
          transparent: true,
          opacity: 1.0,
        });
        const line = new THREE.Line(lg, lm);
        line.renderOrder = 10;
        group.add(line);

        const endRadius = diag * 0.008;
        const n = pts.length;
        const endpoints: Array<[number, number, number]> = [
          [pts[0], pts[1], pts[2]],
          [pts[n - 3], pts[n - 2], pts[n - 1]],
        ];
        for (const ep of endpoints) {
          const spg = new THREE.SphereGeometry(endRadius, 14, 14);
          const spm = new THREE.MeshBasicMaterial({ color: 0xf97316, depthTest: false });
          const sp = new THREE.Mesh(spg, spm);
          sp.position.set(ep[0], ep[1], ep[2]);
          sp.renderOrder = 11;
          group.add(sp);
        }
      }
      return;
    }

    if (selectedEntity.kind === "brep_vertex") {
      const [x, y, z] = selectedEntity.info.xyz;
      const coreGeo = new THREE.SphereGeometry(diag * 0.012, 18, 18);
      const coreMat = new THREE.MeshBasicMaterial({ color: 0xfacc15, depthTest: false });
      const core = new THREE.Mesh(coreGeo, coreMat);
      core.position.set(x, y, z);
      core.renderOrder = 12;
      group.add(core);

      const haloGeo = new THREE.SphereGeometry(diag * 0.022, 18, 18);
      const haloMat = new THREE.MeshBasicMaterial({
        color: 0xf97316,
        transparent: true,
        opacity: 0.35,
        depthTest: false,
      });
      const halo = new THREE.Mesh(haloGeo, haloMat);
      halo.position.set(x, y, z);
      halo.renderOrder = 11;
      group.add(halo);
    }
  }, [selectedEntity, meshData]);

  const effectiveBrepCounts = meshData?.brep_surface_counts || brepSurfaceCounts;
  const effectiveBrepFaces = meshData?.brep_face_count || brepFaceCount;

  const renderInspector = () => {
    if (!selectedEntity) return null;

    if (selectedEntity.kind === "seg_region") {
      const info = selectedEntity.info;
      const kMeta = KIND_LABELS[info?.kind || "other"] || KIND_LABELS.other;
      const paramRows = formatParams(info?.params);
      return (
        <div
          className="vp-inspector"
          onPointerDown={(e) => e.stopPropagation()}
          onWheel={(e) => e.stopPropagation()}
        >
          <div className="vp-inspector-hd">
            <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
              <span className="swatch" style={{ background: kMeta.color, marginRight: 0 }} />
              <strong className="mono">Stage 1 · Region #{selectedEntity.id}</strong>
            </div>
            <button style={{ padding: "1px 6px", fontSize: 11 }} onClick={() => setSelectedEntity(null)}>
              ✕
            </button>
          </div>
          <div className="vp-inspector-body">
            <div className="vp-kv-grid">
              <span className="vp-kv-k">识别曲面</span>
              <span className="vp-kv-v" style={{ color: kMeta.color, fontWeight: 700 }}>
                {kMeta.label}
              </span>
              <span className="vp-kv-k">三角片数</span>
              <span className="vp-kv-v">
                {info?.face_count ?? selectedEntity.triCount} tris
                {info ? ` · 面积 ${info.area_mm2.toFixed(3)} mm²` : ""}
              </span>
              {paramRows.map(([k, v]) => (
                <React.Fragment key={k}>
                  <span className="vp-kv-k">{k}</span>
                  <span className="vp-kv-v">{v}</span>
                </React.Fragment>
              ))}
              {info && (
                <>
                  <span className="vp-kv-k">顶点/内误差</span>
                  <span className="vp-kv-v">
                    vtx={info.max_vertex_error_mm.toFixed(4)} mm · int={info.max_interior_error_mm.toFixed(4)} mm
                  </span>
                  <span className="vp-kv-k">法向误差</span>
                  <span className="vp-kv-v">{info.max_normal_error_deg.toFixed(2)}°</span>
                </>
              )}
            </div>
            <div>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 4 }}>
                Stage 1 分割算子（按执行顺序）：
              </div>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                {info && info.stage1_passes.length > 0 ? (
                  info.stage1_passes.map((p) => (
                    <span key={p} className="badge blue mono" style={{ fontSize: 10 }}>
                      {p}
                    </span>
                  ))
                ) : (
                  <span className="muted">无记录</span>
                )}
              </div>
            </div>
          </div>
        </div>
      );
    }

    if (selectedEntity.kind === "brep_face") {
      const info = selectedEntity.info;
      const kMeta = KIND_LABELS[info?.surface_type || "other"] || KIND_LABELS.other;
      const paramRows = formatParams(info?.params);
      const edgeSummary = info?.edge_types
        ? Object.entries(info.edge_types)
            .map(([k, v]) => `${k}×${v}`)
            .join(", ")
        : "";

      return (
        <div
          className="vp-inspector"
          onPointerDown={(e) => e.stopPropagation()}
          onWheel={(e) => e.stopPropagation()}
        >
          <div className="vp-inspector-hd">
            <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
              <span className="swatch" style={{ background: kMeta.color, marginRight: 0 }} />
              <strong className="mono">STEP · Face #{selectedEntity.id}</strong>
              {info?.source_region_id !== null && info?.source_region_id !== undefined && (
                <span className="badge mono" style={{ fontSize: 10 }}>
                  ← R#{info.source_region_id}
                </span>
              )}
            </div>
            <button style={{ padding: "1px 6px", fontSize: 11 }} onClick={() => setSelectedEntity(null)}>
              ✕
            </button>
          </div>
          <div className="vp-inspector-body">
            {(info?.is_fallback || info?.demotion_reason) && (
              <div
                style={{
                  background: "rgba(244,63,94,.14)",
                  border: "1px solid rgba(244,63,94,.55)",
                  borderRadius: 6,
                  padding: "5px 7px",
                  color: "var(--red)",
                  fontSize: 11,
                }}
              >
                <strong>⚠️ 回退曲面警告：</strong>
                <span className="mono">{info.demotion_reason || "Stage 2 解析构建回退为平面碎面（已禁止被 B 样条吞并）"}</span>
              </div>
            )}
            {info && !info.is_fallback && !info.demotion_reason && info.surface_type === "bspline" && (
              <div
                style={{
                  background: "rgba(245,158,11,.13)",
                  border: "1px solid rgba(245,158,11,.5)",
                  borderRadius: 6,
                  padding: "5px 7px",
                  color: "var(--amber)",
                  fontSize: 11,
                }}
              >
                🎨 非初等自由曲面 B 样条拟合（来源 Stage 1 <span className="mono">Region #{info.source_region_id ?? "?"}</span>，仅限非初等面启用）
              </div>
            )}
            {info && !info.is_fallback && !info.demotion_reason && info.surface_type === "non_elementary" && (
              <div
                style={{
                  background: "rgba(249,115,22,.14)",
                  border: "1px solid rgba(249,115,22,.55)",
                  borderRadius: 6,
                  padding: "5px 7px",
                  color: "#fb923c",
                  fontSize: 11,
                }}
              >
                🧩 非初等原网格（未重建 · 来源 Stage 1 <span className="mono">Region #{info.source_region_id ?? "?"}</span>）：已跳过解析与平面拼合，原样保留三角面以维持水密实体
              </div>
            )}
            {info && !info.is_fallback && !info.demotion_reason && info.surface_type !== "bspline" && info.surface_type !== "non_elementary" && info.stage1_kind === "retained_facet" && (
              <div
                style={{
                  background: "rgba(245,158,11,.13)",
                  border: "1px solid rgba(245,158,11,.45)",
                  borderRadius: 6,
                  padding: "5px 7px",
                  color: "var(--amber)",
                  fontSize: 11,
                }}
              >
                ℹ️ 来源 Stage 1 <span className="mono">Region #{info.source_region_id}</span> 为非初等自由/螺旋曲面（零样条模式下以平面细分保留）
              </div>
            )}
            <div className="vp-kv-grid">
              <span className="vp-kv-k">OCCT 曲面</span>
              <span className="vp-kv-v" style={{ color: kMeta.color, fontWeight: 700 }}>
                {kMeta.label}
                {info?.stage1_kind ? ` (S1: ${info.stage1_kind})` : ""}
              </span>
              {info && (
                <>
                  <span className="vp-kv-k">面积 / 容差</span>
                  <span className="vp-kv-v">
                    {info.area_mm2.toFixed(4)} mm² · tol={info.tolerance_mm.toExponential(2)}
                  </span>
                  <span className="vp-kv-k">边界拓扑边</span>
                  <span className="vp-kv-v">
                    {info.n_edges} 条 {edgeSummary ? `(${edgeSummary})` : ""}
                  </span>
                </>
              )}
              {paramRows.map(([k, v]) => (
                <React.Fragment key={k}>
                  <span className="vp-kv-k">{k}</span>
                  <span className="vp-kv-v">{v}</span>
                </React.Fragment>
              ))}
            </div>

            <div>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>
                Stage 1 分割算子：
              </div>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                {info && info.stage1_passes.length > 0 ? (
                  info.stage1_passes.map((p) => (
                    <span key={p} className="badge blue mono" style={{ fontSize: 10 }}>
                      {p}
                    </span>
                  ))
                ) : (
                  <span className="muted">无匹配记录</span>
                )}
              </div>
            </div>

            <div>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>
                Stage 2 重建算子：
              </div>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                {info && info.stage2_passes.length > 0 ? (
                  info.stage2_passes.map((p) => (
                    <span
                      key={p}
                      className={`badge mono ${p.includes("demoted") || p.includes("retained") ? "red" : "green"}`}
                      style={{ fontSize: 10 }}
                    >
                      {p}
                    </span>
                  ))
                ) : (
                  <span className="muted">无匹配记录</span>
                )}
              </div>
            </div>
          </div>
        </div>
      );
    }

    if (selectedEntity.kind === "brep_edge") {
      const info = selectedEntity.info;
      return (
        <div
          className="vp-inspector"
          onPointerDown={(e) => e.stopPropagation()}
          onWheel={(e) => e.stopPropagation()}
        >
          <div className="vp-inspector-hd">
            <strong className="mono">STEP · 拓扑边 Edge #{info.edge_id}</strong>
            <button style={{ padding: "1px 6px", fontSize: 11 }} onClick={() => setSelectedEntity(null)}>
              ✕
            </button>
          </div>
          <div className="vp-inspector-body">
            <div className="vp-kv-grid">
              <span className="vp-kv-k">曲线类型</span>
              <span className="vp-kv-v" style={{ color: "var(--accent)", fontWeight: 700 }}>
                {CURVE_LABELS[info.curve_type] || info.curve_type}
              </span>
              <span className="vp-kv-k">边长</span>
              <span className="vp-kv-v">{info.length_mm.toFixed(4)} mm</span>
              {info.radius_mm !== null && info.radius_mm !== undefined && (
                <>
                  <span className="vp-kv-k">圆弧半径</span>
                  <span className="vp-kv-v">{info.radius_mm.toFixed(4)} mm</span>
                </>
              )}
              <span className="vp-kv-k">拓扑状态</span>
              <span className="vp-kv-v">
                {info.is_free ? (
                  <span className="badge red">🔴 自由边 / 开口边 (邻面={info.adjacent_faces.length})</span>
                ) : (
                  <span className="badge green">🟢 闭合流形边 (邻面={info.adjacent_faces.length})</span>
                )}
              </span>
              <span className="vp-kv-k">OCCT 容差</span>
              <span className="vp-kv-v">{info.tolerance_mm.toExponential(2)} mm</span>
            </div>
            {info.adjacent_faces.length > 0 && (
              <div>
                <div className="muted" style={{ fontSize: 10.5, marginBottom: 4 }}>
                  点击跳转到相邻 STEP 拓扑面：
                </div>
                <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                  {info.adjacent_faces.map((fid) => (
                    <button
                      key={fid}
                      style={{ padding: "2px 7px", fontSize: 11 }}
                      onClick={() => selectBrepFaceById(fid)}
                    >
                      Face #{fid}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      );
    }

    // brep_vertex
    const vInfo = selectedEntity.info;
    return (
      <div
        className="vp-inspector"
        onPointerDown={(e) => e.stopPropagation()}
        onWheel={(e) => e.stopPropagation()}
      >
        <div className="vp-inspector-hd">
          <strong className="mono">STEP · 拓扑顶点 Vertex #{vInfo.vertex_id}</strong>
          <button style={{ padding: "1px 6px", fontSize: 11 }} onClick={() => setSelectedEntity(null)}>
            ✕
          </button>
        </div>
        <div className="vp-inspector-body">
          <div className="vp-kv-grid">
            <span className="vp-kv-k">精确坐标</span>
            <span className="vp-kv-v">
              X = {vInfo.xyz[0].toFixed(4)} mm
              <br />
              Y = {vInfo.xyz[1].toFixed(4)} mm
              <br />
              Z = {vInfo.xyz[2].toFixed(4)} mm
            </span>
            <span className="vp-kv-k">连接边数</span>
            <span className="vp-kv-v">{vInfo.valence} 条拓扑边</span>
            <span className="vp-kv-k">OCCT 容差</span>
            <span className="vp-kv-v">{vInfo.tolerance_mm.toExponential(2)} mm</span>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="viewport-wrap">
      <div className="vp-toolbar">
        <div style={{ display: "flex", gap: 5, flexWrap: "wrap", alignItems: "center" }}>
          {title && <span className="badge blue">{title}</span>}
          <button onClick={() => setPreset("iso")}>等轴 ISO</button>
          <button onClick={() => setPreset("front")}>前视</button>
          <button onClick={() => setPreset("right")}>右视</button>
          <button onClick={() => setPreset("top")}>顶视</button>
        </div>

        {/* Interactive Point / Edge / Face Picking Mode Controls */}
        {layer !== "stl" && (
          <div style={{ display: "flex", gap: 4, flexWrap: "wrap", alignItems: "center" }}>
            <button
              className={pickMode === "face" ? "amber" : ""}
              disabled={!hasFaceIds}
              title={layer === "seg" ? "单击选中任意分割区域，查看识别出的曲面类型与 Stage 1 算子" : "单击选中任意 STEP 拓扑面，查看几何参数、降级原因与算子流水"}
              onClick={() => {
                setPickMode((m) => (m === "face" ? "off" : "face"));
                setSelectedEntity(null);
              }}
            >
              👆 选面
            </button>
            {isBrepLayer && (
              <>
                <button
                  className={pickMode === "edge" ? "amber" : ""}
                  disabled={!hasBrepEdges}
                  title="单击选中任意 STEP 拓扑边（直线/圆弧/椭圆/交线），检查是否自由边及相邻面"
                  onClick={() => {
                    setPickMode((m) => (m === "edge" ? "off" : "edge"));
                    setSelectedEntity(null);
                  }}
                >
                  ╱ 选边
                </button>
                <button
                  className={pickMode === "vertex" ? "amber" : ""}
                  disabled={!hasBrepVertices}
                  title="单击选中任意 STEP 拓扑顶点，查看精确 XYZ 坐标、容差与连接度"
                  onClick={() => {
                    setPickMode((m) => (m === "vertex" ? "off" : "vertex"));
                    setSelectedEntity(null);
                  }}
                >
                  • 选点
                </button>
              </>
            )}
          </div>
        )}

        <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
          {isBrepLayer ? (
            <>
              <button
                className={!wireframe && showEdges ? "primary" : ""}
                title="显示/隐藏真实 STEP 拓扑面边界（含所有解析面边界与未重建残余三角边界，已剔除圆柱接缝线）"
                onClick={() => {
                  if (wireframe) {
                    setWireframe(false);
                    setShowEdges(true);
                  } else {
                    setShowEdges((v) => !v);
                  }
                }}
              >
                拓扑边线
              </button>
              <button
                className={wireframe ? "primary" : ""}
                title="真实 CAD 拓扑线框（仅显示 STEP 真实面边界线，绝不显示 GPU 渲染细分三角）"
                onClick={() => setWireframe((v) => !v)}
              >
                CAD 线框
              </button>
            </>
          ) : (
            <>
              <button
                className={!wireframe && showTriMesh ? "primary" : ""}
                title="在实体表面叠加显示原始 STL 真实三角面网格"
                onClick={() => {
                  if (wireframe) {
                    setWireframe(false);
                    setShowTriMesh(true);
                  } else {
                    setShowTriMesh((v) => !v);
                  }
                }}
              >
                三角面线
              </button>
              <button
                className={!wireframe && showEdges ? "primary" : ""}
                title="显示/隐藏模型锐利特征边线"
                onClick={() => {
                  if (wireframe) {
                    setWireframe(false);
                    setShowEdges(true);
                  } else {
                    setShowEdges((v) => !v);
                  }
                }}
              >
                特征边线
              </button>
              <button
                className={wireframe ? "primary" : ""}
                title="纯三角网格线框透视"
                onClick={() => setWireframe((v) => !v)}
              >
                网格线框
              </button>
            </>
          )}
          {layer !== "stl" && (
            <button className={isolateRetained ? "danger" : ""} onClick={() => setIsolateRetained((v) => !v)}>
              🔴 仅看残余/回退面
            </button>
          )}
        </div>
      </div>

      <div className="vp-canvas-stage" style={{ cursor: pickMode !== "off" && layer !== "stl" ? "crosshair" : "grab" }}>
        <div ref={hostRef} style={{ width: "100%", height: "100%" }} />

        {meshData && layer !== "stl" && !selectedEntity && (
          <div className="vp-hint-pill">
            {!hasFaceIds
              ? "ℹ️ 当前快照为旧格式，重新运行一次即可启用点/线/面检视"
              : pickMode === "face"
              ? `👆 单击模型选中${layer === "seg" ? "分割曲面" : "STEP 拓扑面"}（拖动仍旋转）`
              : pickMode === "edge"
              ? "╱ 单击边线选中 STEP 拓扑边（检查圆弧/交线/自由边）"
              : pickMode === "vertex"
              ? "• 单击角点选中 STEP 拓扑顶点（查看精确坐标）"
              : "检视选择已关闭（点上方「选面/选边/选点」开启）"}
          </div>
        )}

        {renderInspector()}

        {!meshPath && (
          <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", padding: 16, textAlign: "center", color: "var(--muted)", pointerEvents: "none" }}>
            拖入任意 .stl 文件或点击左侧「合成示例件」即可进入 3D 交互视图
          </div>
        )}
        {loading && (
          <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", background: "var(--overlay-bg)" }}>
            <span className="badge blue">正在加载离线 3D 网格...</span>
          </div>
        )}
        {err && (
          <div style={{ position: "absolute", top: 12, left: 12, right: 12 }}>
            <span className="badge red">3D 加载异常: {err}</span>
          </div>
        )}
      </div>

      {meshData && (
        <div className="vp-legend">
          {layer === "stl" ? (
            <span>
              <span className="swatch" style={{ background: "#94a3b8" }} />
              原始 STL 三角面: <strong className="mono">{(stlTriangleCount || meshData.original_triangle_count).toLocaleString()} tris</strong>
            </span>
          ) : layer === "brep" && effectiveBrepCounts ? (
            <>
              {effectiveBrepFaces && stlTriangleCount ? (
                <span className="badge green" style={{ padding: "1px 6px" }}>
                  {stlTriangleCount.toLocaleString()} STL 三角 → {effectiveBrepFaces} 个真实 STEP 拓扑面
                </span>
              ) : null}
              {(meshData.fallback_face_count || 0) > 0 && (
                <span className="badge red" style={{ padding: "1px 6px" }}>
                  ⚠️ 含 {meshData.fallback_face_count} 个解析回退碎面（已标红，不参与 B 样条拟合）
                </span>
              )}
              {Object.entries(SURFACE_COLORS).map(([code, info]) => {
                const cnt = effectiveBrepCounts[info.key] || 0;
                if (!cnt) return null;
                return (
                  <span key={code}>
                    <span className="swatch" style={{ background: info.hex }} />
                    {info.label}: <strong className="mono">{cnt.toLocaleString()} 面</strong>
                  </span>
                );
              })}
              {wireframe && <span className="muted">（CAD 线框仅绘制 STEP 真实拓扑面边界，含未重建残余三角红边）</span>}
            </>
          ) : (
            <>
              {meshData.seg_regions && meshData.seg_regions.length > 0 && (
                <span className="badge blue" style={{ padding: "1px 6px" }}>
                  共 {meshData.seg_regions.length} 个分割曲面区（单击检视参数与算子）
                </span>
              )}
              {Object.entries(SURFACE_COLORS).map(([code, info]) => {
                const countsSrc = overrideSurfaceCounts || meshData.surface_counts;
                const cnt = countsSrc[info.key] || 0;
                if (!cnt) return null;
                return (
                  <span key={code}>
                    <span className="swatch" style={{ background: info.hex }} />
                    {info.label}: <strong className="mono">{cnt.toLocaleString()} tris</strong>
                  </span>
                );
              })}
            </>
          )}
          <span className="muted">左键旋转/单击检视 · 右键/Shift平移 · 滚轮缩放</span>
        </div>
      )}
    </div>
  );
};
