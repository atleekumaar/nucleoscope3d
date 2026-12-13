"use client";

import React, { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface NucleusInstance3D {
  label_id: number;
  voxel_count: number;
  volume_um3: number;
  centroid_zyx: number[];
  bbox_zyx: number[];
  extent: number;
  solidity: number;
  surface_voxels?: number;
  boundary_confidence?: number;
  nn_distance_um?: number;
  nearest_neighbor_um?: number;
  sphericity?: number;
  nc_ratio?: number | null;
  cell_cycle_state?: string;
  condensation_index?: number;
  color_rgb: number[];
  points_xyz: number[][];
}

export type ColorMode3D = "instance" | "volume" | "glass";

interface Nucleus3DViewerProps {
  instances: NucleusInstance3D[];
  hiddenIds: Set<number>;
  selectedId: number | null;
  onSelectInstance?: (labelId: number | null) => void;
  colorMode: ColorMode3D;
  opacity: number;
  pointSize: number;
  showPackingLinks?: boolean;
}

function volumeToRgb(vol: number, minV: number, maxV: number): [number, number, number] {
  const t = maxV > minV ? Math.max(0, Math.min(1, (vol - minV) / (maxV - minV))) : 0.5;
  // Scientific Cyan (#00e5ff) -> Emerald (#34d399) -> Amber (#ffb300)
  if (t < 0.5) {
    const u = t * 2.0;
    return [
      (0 + u * 52) / 255,
      (229 + u * (211 - 229)) / 255,
      (255 + u * (153 - 255)) / 255,
    ];
  }
  const u = (t - 0.5) * 2.0;
  return [
    (52 + u * (255 - 52)) / 255,
    (211 + u * (179 - 211)) / 255,
    (153 + u * (0 - 153)) / 255,
  ];
}

export default function Nucleus3DViewer({
  instances,
  hiddenIds,
  selectedId,
  onSelectInstance,
  colorMode,
  opacity,
  pointSize,
  showPackingLinks = false,
}: Nucleus3DViewerProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const onSelectRef = useRef(onSelectInstance);
  onSelectRef.current = onSelectInstance;

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 500;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x040811);

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.05, 100);
    camera.position.set(1.85, 1.45, 2.15);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    const boxGeo = new THREE.BoxGeometry(2.05, 2.05, 2.05);
    const edges = new THREE.EdgesGeometry(boxGeo);
    const boxLine = new THREE.LineSegments(
      edges,
      new THREE.LineBasicMaterial({ color: 0x1e3a5f, transparent: true, opacity: 0.5 })
    );
    scene.add(boxLine);
    scene.add(new THREE.AxesHelper(1.15));

    const visibleInstances = instances.filter((inst) => !hiddenIds.has(inst.label_id));
    const totalPts = visibleInstances.reduce((acc, inst) => acc + inst.points_xyz.length, 0);

    const vols = instances.map((i) => i.volume_um3);
    const minVol = vols.length ? Math.min(...vols) : 0;
    const maxVol = vols.length ? Math.max(...vols) : 1;

    let pointsMesh: THREE.Points | null = null;
    const pointIndexToLabel = new Int32Array(totalPts);

    if (totalPts > 0) {
      const positions = new Float32Array(totalPts * 3);
      const colors = new Float32Array(totalPts * 3);
      let offset = 0;

      for (const inst of visibleInstances) {
        const isSelected = selectedId === inst.label_id;
        const dimFactor = selectedId !== null && !isSelected ? 0.22 : 1.0;

        let cr: number;
        let cg: number;
        let cb: number;
        if (colorMode === "volume") {
          [cr, cg, cb] = volumeToRgb(inst.volume_um3, minVol, maxVol);
        } else if (colorMode === "glass") {
          if (isSelected) {
            [cr, cg, cb] = [1.0, 0.7, 0.0]; // Amber highlight
          } else {
            [cr, cg, cb] = [0.0, 0.88, 1.0]; // Translucent cyan shell
          }
        } else {
          [cr, cg, cb] = [inst.color_rgb[0] / 255, inst.color_rgb[1] / 255, inst.color_rgb[2] / 255];
        }

        for (const [x, y, z] of inst.points_xyz) {
          positions[offset * 3] = x;
          positions[offset * 3 + 1] = y;
          positions[offset * 3 + 2] = z;
          colors[offset * 3] = cr * dimFactor;
          colors[offset * 3 + 1] = cg * dimFactor;
          colors[offset * 3 + 2] = cb * dimFactor;
          pointIndexToLabel[offset] = inst.label_id;
          offset += 1;
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

      const effectiveOpacity = colorMode === "glass" ? Math.min(opacity, 0.42) : opacity;
      const mat = new THREE.PointsMaterial({
        size: pointSize,
        vertexColors: true,
        transparent: true,
        opacity: effectiveOpacity,
        depthWrite: colorMode !== "glass",
        sizeAttenuation: true,
      });
      pointsMesh = new THREE.Points(geo, mat);
      scene.add(pointsMesh);
    }

    // Optional 3D Nearest-Neighbor Packing Links
    let linksLines: THREE.LineSegments | null = null;
    if (showPackingLinks && visibleInstances.length > 1) {
      const centers = visibleInstances.map((inst) => {
        const pts = inst.points_xyz;
        if (pts.length === 0) return [0, 0, 0];
        let sx = 0, sy = 0, sz = 0;
        for (const [x, y, z] of pts) {
          sx += x; sy += y; sz += z;
        }
        return [sx / pts.length, sy / pts.length, sz / pts.length];
      });
      const linkVerts = new Float32Array(centers.length * 6);
      for (let i = 0; i < centers.length; i++) {
        let bestJ = -1;
        let bestD = Infinity;
        for (let j = 0; j < centers.length; j++) {
          if (i === j) continue;
          const d =
            (centers[i][0] - centers[j][0]) ** 2 +
            (centers[i][1] - centers[j][1]) ** 2 +
            (centers[i][2] - centers[j][2]) ** 2;
          if (d < bestD) {
            bestD = d;
            bestJ = j;
          }
        }
        if (bestJ >= 0) {
          linkVerts[i * 6] = centers[i][0];
          linkVerts[i * 6 + 1] = centers[i][1];
          linkVerts[i * 6 + 2] = centers[i][2];
          linkVerts[i * 6 + 3] = centers[bestJ][0];
          linkVerts[i * 6 + 4] = centers[bestJ][1];
          linkVerts[i * 6 + 5] = centers[bestJ][2];
        }
      }
      const linkGeo = new THREE.BufferGeometry();
      linkGeo.setAttribute("position", new THREE.BufferAttribute(linkVerts, 3));
      const linkMat = new THREE.LineBasicMaterial({ color: 0x00e5ff, transparent: true, opacity: 0.45 });
      linksLines = new THREE.LineSegments(linkGeo, linkMat);
      scene.add(linksLines);
    }

    // Raycaster for clicking a 3D nucleus directly in the viewport
    const raycaster = new THREE.Raycaster();
    raycaster.params.Points.threshold = Math.max(0.05, pointSize * 1.6);
    const pointer = new THREE.Vector2();
    let downPos = { x: 0, y: 0 };

    const handlePointerDown = (e: PointerEvent) => {
      downPos = { x: e.clientX, y: e.clientY };
    };

    const handlePointerUp = (e: PointerEvent) => {
      const dist = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
      if (dist > 5 || !pointsMesh || !onSelectRef.current) return;

      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObject(pointsMesh);
      if (hits.length > 0 && hits[0].index !== undefined) {
        const hitLabel = pointIndexToLabel[hits[0].index];
        onSelectRef.current(hitLabel === selectedId ? null : hitLabel);
      }
    };

    renderer.domElement.addEventListener("pointerdown", handlePointerDown);
    renderer.domElement.addEventListener("pointerup", handlePointerUp);

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || width;
      const h = container.clientHeight || height;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", handleResize);
      renderer.domElement.removeEventListener("pointerdown", handlePointerDown);
      renderer.domElement.removeEventListener("pointerup", handlePointerUp);
      controls.dispose();
      if (pointsMesh) {
        pointsMesh.geometry.dispose();
        (pointsMesh.material as THREE.Material).dispose();
      }
      if (linksLines) {
        linksLines.geometry.dispose();
        (linksLines.material as THREE.Material).dispose();
      }
      boxGeo.dispose();
      edges.dispose();
      renderer.dispose();
    };
  }, [instances, hiddenIds, selectedId, colorMode, opacity, pointSize, showPackingLinks]);

  return (
    <div
      ref={mountRef}
      style={{
        width: "100%",
        height: "680px",
        borderRadius: "10px",
        overflow: "hidden",
        border: "1px solid rgba(56, 189, 248, 0.22)",
        cursor: "grab",
      }}
    />
  );
}
