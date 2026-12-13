"use client";

import React, { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface NucleusInstance3D {
  label_id: number;
  voxel_count: number;
  volume_um3: number;
  surface_voxels?: number;
  boundary_confidence?: number;
  centroid_zyx: number[];
  bbox_zyx: number[];
  extent: number;
  solidity: number;
  color_rgb: number[];
  points_xyz: number[][];
}

interface Nucleus3DViewerProps {
  instances: NucleusInstance3D[];
  hiddenIds: Set<number>;
  selectedId: number | null;
  onSelectNucleus?: (id: number | null) => void;
  opacity: number;
  pointSize: number;
  glassMode: boolean;
  colorByVolume: boolean;
}

function volumeToColor(norm: number): [number, number, number] {
  // Scientific Cyan (#00e5ff) -> Emerald (#34d399) -> Amber (#ffb300)
  const t = Math.max(0, Math.min(1, norm));
  if (t < 0.5) {
    const u = t * 2;
    return [
      0 + (52 / 255) * u,
      (229 / 255) + ((211 - 229) / 255) * u,
      1.0 + ((153 - 255) / 255) * u,
    ];
  }
  const u = (t - 0.5) * 2;
  return [
    (52 / 255) + ((255 - 52) / 255) * u,
    (211 / 255) + ((179 - 211) / 255) * u,
    (153 / 255) * (1 - u),
  ];
}

export default function Nucleus3DViewer({
  instances,
  hiddenIds,
  selectedId,
  onSelectNucleus,
  opacity,
  pointSize,
  glassMode,
  colorByVolume,
}: Nucleus3DViewerProps) {
  const mountRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 520;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x040811);

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.05, 100);
    camera.position.set(1.42, 1.08, 1.58);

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
    scene.add(new THREE.AxesHelper(1.12));

    const visibleInstances = instances.filter((inst) => !hiddenIds.has(inst.label_id));
    const totalPts = visibleInstances.reduce((acc, inst) => acc + inst.points_xyz.length, 0);
    const pointToLabelId = new Int32Array(totalPts);

    const minVol = visibleInstances.length
      ? Math.min(...visibleInstances.map((i) => i.volume_um3))
      : 0;
    const maxVol = visibleInstances.length
      ? Math.max(...visibleInstances.map((i) => i.volume_um3))
      : 1;
    const volSpan = Math.max(1e-3, maxVol - minVol);

    let pointsMesh: THREE.Points | null = null;
    if (totalPts > 0) {
      const positions = new Float32Array(totalPts * 3);
      const colors = new Float32Array(totalPts * 3);
      let offset = 0;

      for (const inst of visibleInstances) {
        const isSelected = selectedId === inst.label_id;
        const dimFactor = selectedId !== null && !isSelected ? 0.22 : 1.0;

        let r: number, g: number, b: number;
        if (glassMode) {
          if (isSelected) {
            [r, g, b] = [1.0, 0.7, 0.0]; // Amber highlight for selected glass shell
          } else {
            [r, g, b] = [0.0, 0.85, 1.0]; // Translucent cyan shell
          }
        } else if (colorByVolume) {
          [r, g, b] = volumeToColor((inst.volume_um3 - minVol) / volSpan);
        } else {
          [r, g, b] = [inst.color_rgb[0] / 255, inst.color_rgb[1] / 255, inst.color_rgb[2] / 255];
        }

        for (const [x, y, z] of inst.points_xyz) {
          positions[offset * 3] = x;
          positions[offset * 3 + 1] = y;
          positions[offset * 3 + 2] = z;
          colors[offset * 3] = r * dimFactor;
          colors[offset * 3 + 1] = g * dimFactor;
          colors[offset * 3 + 2] = b * dimFactor;
          pointToLabelId[offset] = inst.label_id;
          offset += 1;
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

      const mat = new THREE.PointsMaterial({
        size: pointSize,
        vertexColors: true,
        transparent: true,
        opacity: glassMode ? Math.min(opacity, 0.42) : opacity,
        depthWrite: !glassMode,
        blending: glassMode ? THREE.AdditiveBlending : THREE.NormalBlending,
        sizeAttenuation: true,
      });
      pointsMesh = new THREE.Points(geo, mat);
      scene.add(pointsMesh);
    }

    // Raycaster for clicking a nucleus directly in 3D
    const raycaster = new THREE.Raycaster();
    raycaster.params.Points.threshold = Math.max(0.035, pointSize * 1.4);
    const pointerDownPos = { x: 0, y: 0 };

    const onPointerDown = (e: PointerEvent) => {
      pointerDownPos.x = e.clientX;
      pointerDownPos.y = e.clientY;
    };

    const onPointerUp = (e: PointerEvent) => {
      if (!pointsMesh || !onSelectNucleus) return;
      const dx = e.clientX - pointerDownPos.x;
      const dy = e.clientY - pointerDownPos.y;
      if (Math.hypot(dx, dy) > 5) return; // ignore orbit drag

      const rect = renderer.domElement.getBoundingClientRect();
      const ndc = new THREE.Vector2(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1
      );
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObject(pointsMesh);
      if (hits.length > 0 && hits[0].index !== undefined) {
        const hitId = pointToLabelId[hits[0].index];
        onSelectNucleus(selectedId === hitId ? null : hitId);
      }
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointerup", onPointerUp);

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
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      controls.dispose();
      if (pointsMesh) {
        pointsMesh.geometry.dispose();
        (pointsMesh.material as THREE.Material).dispose();
      }
      boxGeo.dispose();
      edges.dispose();
      renderer.dispose();
    };
  }, [instances, hiddenIds, selectedId, onSelectNucleus, opacity, pointSize, glassMode, colorByVolume]);

  return (
    <div
      ref={mountRef}
      style={{
        width: "100%",
        height: "100%",
        minHeight: "510px",
        borderRadius: "10px",
        overflow: "hidden",
        border: "1px solid rgba(56, 189, 248, 0.22)",
        cursor: "grab",
        boxSizing: "border-box",
      }}
    />
  );
}
