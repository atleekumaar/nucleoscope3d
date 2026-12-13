"use client";

import React, { useEffect, useMemo, useState } from "react";
import dynamic from "next/dynamic";
import {
  Activity,
  Box,
  Download,
  Eye,
  EyeOff,
  Layers,
  Microscope,
  Sparkles,
} from "lucide-react";
import type { NucleusInstance3D } from "@/components/Nucleus3DViewer";

const Nucleus3DViewer = dynamic(() => import("@/components/Nucleus3DViewer"), {
  ssr: false,
  loading: () => (
    <div className="card mono" style={{ height: 520, display: "grid", placeItems: "center" }}>
      Initializing WebGL 3D Viewport...
    </div>
  ),
});

interface ZSliceEntry {
  z: number;
  raw: string;
  membrane?: string;
  gt?: string;
  fg?: string;
  bd?: string;
  labels: string;
  error?: string;
}

interface DatasetEntry {
  name: string;
  volume_id: string;
  shape_zyx: number[];
  spacing_zyx: number[];
  num_nuclei?: number;
  gt_nuclei?: number;
  best_detected_nuclei?: number;
  has_membrane_channel: boolean;
  z_slices: ZSliceEntry[];
  xz_raw: string;
  yz_raw: string;
  xz_labels: string;
  yz_labels: string;
  comparison_slices?: Record<string, string>;
  instances_3d_url: string;
}

interface BenchmarkRow {
  method: string;
  dice: number;
  iou: number;
  aji: number;
  pq: number;
  precision: number;
  recall: number;
  f1: number;
  detected_nuclei: number;
  gt_nuclei: number;
  latency_ms: number;
  peak_vram_mb: number;
  params: number;
}

interface BenchmarkSummary {
  hardware: { gpu: string; torch_version: string; fp16_amp: boolean };
  training_history: { train_loss: number[]; val_loss: number[] };
  cells3d: DatasetEntry;
  celegans: DatasetEntry;
  benchmark_volume: DatasetEntry;
  benchmarks: BenchmarkRow[];
}

type DatasetKey = "cells3d" | "celegans" | "benchmark_volume";
type ViewTab = "research" | "comparison" | "analytics";

export default function NucleoScopeResearchViewer() {
  const [data, setData] = useState<BenchmarkSummary | null>(null);
  const [activeDataset, setActiveDataset] = useState<DatasetKey>("cells3d");
  const [activeTab, setActiveTab] = useState<ViewTab>("research");

  const [instances, setInstances] = useState<NucleusInstance3D[]>([]);
  const [hiddenIds, setHiddenIds] = useState<Set<number>>(new Set());
  const [selectedId, setSelectedId] = useState<number | null>(null);

  // 3D viewport controls
  const [opacity, setOpacity] = useState<number>(0.9);
  const [pointSize, setPointSize] = useState<number>(0.032);
  const [glassMode, setGlassMode] = useState<boolean>(false);
  const [colorByVolume, setColorByVolume] = useState<boolean>(false);

  // Synchronized orthogonal slice & Napari-style layer controls
  const [zIdx, setZIdx] = useState<number>(3);
  const [showRaw, setShowRaw] = useState<boolean>(true);
  const [showMembrane, setShowMembrane] = useState<boolean>(false);
  const [showFg, setShowFg] = useState<boolean>(false);
  const [showBd, setShowBd] = useState<boolean>(false);
  const [showLabels, setShowLabels] = useState<boolean>(true);
  const [showError, setShowError] = useState<boolean>(false);
  const [labelOpacity, setLabelOpacity] = useState<number>(0.72);
  const [splitCompare, setSplitCompare] = useState<number>(50);

  useEffect(() => {
    fetch("/data/benchmark_results.json")
      .then((r) => r.json())
      .then((json: BenchmarkSummary) => setData(json))
      .catch((err) => console.error("Failed to load benchmark_results.json", err));
  }, []);

  useEffect(() => {
    if (!data) return;
    const ds = data[activeDataset];
    setSelectedId(null);
    setHiddenIds(new Set());
    setZIdx(Math.floor(ds.z_slices.length / 2));
    fetch(ds.instances_3d_url)
      .then((r) => r.json())
      .then((inst: NucleusInstance3D[]) => setInstances(inst))
      .catch((err) => console.error("Failed to load 3D instances", err));
  }, [data, activeDataset]);

  const selectedInstance = useMemo(
    () => instances.find((i) => i.label_id === selectedId) ?? null,
    [instances, selectedId]
  );

  const volumeHistogram = useMemo(() => {
    if (instances.length === 0) return [];
    const vols = instances.map((i) => i.volume_um3);
    const minV = Math.min(...vols);
    const maxV = Math.max(...vols);
    const bins = 8;
    const step = Math.max(1e-3, (maxV - minV) / bins);
    const counts = Array.from({ length: bins }, (_, idx) => ({
      label: `${Math.round(minV + idx * step)}`,
      count: 0,
    }));
    for (const v of vols) {
      const b = Math.min(bins - 1, Math.floor((v - minV) / step));
      counts[b].count += 1;
    }
    return counts;
  }, [instances]);

  const exportCsv = () => {
    const header = [
      "label_id",
      "voxel_count",
      "volume_um3",
      "surface_voxels",
      "boundary_confidence",
      "centroid_z",
      "centroid_y",
      "centroid_x",
      "extent",
      "solidity",
    ].join(",");
    const rows = instances.map((i) =>
      [
        i.label_id,
        i.voxel_count,
        i.volume_um3.toFixed(2),
        i.surface_voxels ?? 0,
        i.boundary_confidence ?? 0,
        i.centroid_zyx[0],
        i.centroid_zyx[1],
        i.centroid_zyx[2],
        i.extent,
        i.solidity,
      ].join(",")
    );
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `nucleoscope3d_${activeDataset}_morphology.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const toggleHide = (id: number) => {
    setHiddenIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  if (!data) {
    return (
      <main className="container">
        <div className="panel mono">Loading NucleoScope3D Research Viewer...</div>
      </main>
    );
  }

  const ds = data[activeDataset];
  const currentSlice = ds.z_slices[Math.min(zIdx, ds.z_slices.length - 1)];
  const zPct = ((currentSlice?.z ?? 0) / Math.max(1, ds.shape_zyx[0] - 1)) * 100;

  return (
    <main className="container" style={{ maxWidth: 1520 }}>
      {/* Header */}
      <header
        className="panel"
        style={{
          marginBottom: "0.9rem",
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "0.85rem",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
            <Microscope size={22} color="#00e5ff" />
            <h1 style={{ fontSize: "1.3rem", fontWeight: 700, letterSpacing: "-0.02em" }}>
              NucleoScope3D · Research Viewer
            </h1>
            <span
              className="mono"
              style={{
                fontSize: "0.72rem",
                padding: "0.15rem 0.55rem",
                borderRadius: "999px",
                background: "rgba(0, 229, 255, 0.12)",
                color: "#00e5ff",
                border: "1px solid rgba(0, 229, 255, 0.3)",
              }}
            >
              PyTorch + MONAI · FP16
            </span>
          </div>
          <p style={{ color: "var(--text-muted)", fontSize: "0.82rem", marginTop: "0.2rem" }}>
            {data.hardware.gpu} · Shape {ds.shape_zyx.join("×")} · Spacing{" "}
            {ds.spacing_zyx.join("×")} µm · {instances.length} 3D Nuclei
          </p>
        </div>

        {/* Dataset Switcher */}
        <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
          <button
            className={`btn ${activeDataset === "cells3d" ? "btn-active" : ""}`}
            onClick={() => setActiveDataset("cells3d")}
          >
            Real 3D Confocal (cells3d)
          </button>
          <button
            className={`btn ${activeDataset === "celegans" ? "btn-active" : ""}`}
            onClick={() => setActiveDataset("celegans")}
          >
            C. elegans ({data.celegans.num_nuclei} nuclei)
          </button>
          <button
            className={`btn ${activeDataset === "benchmark_volume" ? "btn-active" : ""}`}
            onClick={() => setActiveDataset("benchmark_volume")}
          >
            Touching-Nuclei Benchmark
          </button>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav className="tab-bar" style={{ marginBottom: "0.9rem" }}>
        <button
          className={`btn ${activeTab === "research" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("research")}
        >
          <Box size={15} /> 3-Column Research Viewer (3D + Orthogonal + Layers)
        </button>
        <button
          className={`btn ${activeTab === "comparison" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("comparison")}
        >
          <Layers size={15} /> NISNet3D Comparison &amp; Benchmarks
        </button>
        <button
          className={`btn ${activeTab === "analytics" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("analytics")}
        >
          <Activity size={15} /> Nucleus Analytics &amp; CSV
        </button>
      </nav>

      {/* PRIMARY: 3-COLUMN RESEARCH VIEWER */}
      {activeTab === "research" && currentSlice && (
        <div className="research-grid">
          {/* LEFT: MICROSCOPY EXPLORER + SYNCHRONIZED ORTHOGONAL PLANES */}
          <div
            className="panel"
            style={{
              display: "flex",
              flexDirection: "column",
              gap: "0.7rem",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "0.5rem",
              }}
            >
              <h2
                style={{
                  fontSize: "0.88rem",
                  fontWeight: 600,
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                }}
              >
                Microscopy Explorer (XY / XZ / YZ)
              </h2>
              <span
                className="mono"
                style={{
                  fontSize: "0.73rem",
                  color: "#00e5ff",
                  whiteSpace: "nowrap",
                  flexShrink: 0,
                  padding: "0.1rem 0.45rem",
                  borderRadius: "6px",
                  background: "rgba(0, 229, 255, 0.1)",
                  border: "1px solid rgba(0, 229, 255, 0.25)",
                }}
              >
                Z = {currentSlice.z} / {ds.shape_zyx[0] - 1}
              </span>
            </div>

            {/* Z-Slice Slider (updates XY image + XZ/YZ crosshair) */}
            <label
              style={{
                display: "flex",
                flexDirection: "column",
                gap: "0.25rem",
                fontSize: "0.78rem",
                color: "var(--text-muted)",
              }}
            >
              <span>Synchronized Z-Slice Position</span>
              <input
                type="range"
                min={0}
                max={ds.z_slices.length - 1}
                value={zIdx}
                onChange={(e) => setZIdx(parseInt(e.target.value, 10))}
                style={{ width: "100%", margin: 0 }}
              />
            </label>

            {/* Layered XY View (Napari-style compositing) */}
            <div
              style={{
                position: "relative",
                width: "100%",
                aspectRatio: "1 / 1",
                background: "#040811",
                borderRadius: 8,
                overflow: "hidden",
                border: "1px solid rgba(56, 189, 248, 0.2)",
                flexShrink: 0,
              }}
            >
              {showRaw && (
                <img
                  src={currentSlice.raw}
                  alt="Raw XY"
                  style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain" }}
                />
              )}
              {showMembrane && currentSlice.membrane && (
                <img
                  src={currentSlice.membrane}
                  alt="Membrane XY"
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    objectFit: "contain",
                    opacity: 0.65,
                    mixBlendMode: "screen",
                  }}
                />
              )}
              {showFg && currentSlice.fg && (
                <img
                  src={currentSlice.fg}
                  alt="Foreground Prob"
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    objectFit: "contain",
                    opacity: 0.6,
                    mixBlendMode: "screen",
                  }}
                />
              )}
              {showBd && currentSlice.bd && (
                <img
                  src={currentSlice.bd}
                  alt="Boundary Prob"
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    objectFit: "contain",
                    opacity: 0.75,
                    mixBlendMode: "screen",
                  }}
                />
              )}
              {showLabels && (
                <img
                  src={currentSlice.labels}
                  alt="Instance Labels"
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    objectFit: "contain",
                    opacity: labelOpacity,
                    mixBlendMode: "screen",
                  }}
                />
              )}
              {showError && currentSlice.error && (
                <img
                  src={currentSlice.error}
                  alt="Error Map"
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    objectFit: "contain",
                    opacity: 0.85,
                  }}
                />
              )}
            </div>

            {/* XZ & YZ Orthogonal Planes with Shared Z Crosshair */}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.5rem" }}>
              <div className="card" style={{ padding: "0.45rem", position: "relative" }}>
                <div className="mono" style={{ fontSize: "0.7rem", color: "var(--text-muted)", marginBottom: 3 }}>
                  XZ Plane
                </div>
                <div style={{ position: "relative", width: "100%", height: 88, background: "#040811", overflow: "hidden", borderRadius: 6 }}>
                  <img
                    src={showLabels ? ds.xz_labels : ds.xz_raw}
                    alt="XZ"
                    style={{ width: "100%", height: "100%", objectFit: "fill" }}
                  />
                  <div
                    style={{
                      position: "absolute",
                      left: 0,
                      right: 0,
                      top: `${zPct}%`,
                      height: 1.5,
                      background: "#00e5ff",
                      boxShadow: "0 0 6px #00e5ff",
                    }}
                  />
                </div>
              </div>
              <div className="card" style={{ padding: "0.45rem", position: "relative" }}>
                <div className="mono" style={{ fontSize: "0.7rem", color: "var(--text-muted)", marginBottom: 3 }}>
                  YZ Plane
                </div>
                <div style={{ position: "relative", width: "100%", height: 88, background: "#040811", overflow: "hidden", borderRadius: 6 }}>
                  <img
                    src={showLabels ? ds.yz_labels : ds.yz_raw}
                    alt="YZ"
                    style={{ width: "100%", height: "100%", objectFit: "fill" }}
                  />
                  <div
                    style={{
                      position: "absolute",
                      left: 0,
                      right: 0,
                      top: `${zPct}%`,
                      height: 1.5,
                      background: "#ffb300",
                      boxShadow: "0 0 6px #ffb300",
                    }}
                  />
                </div>
              </div>
            </div>

            {/* Napari-style Layer Controls */}
            <div className="card" style={{ padding: "0.75rem", display: "flex", flexDirection: "column", gap: "0.55rem" }}>
              <div style={{ fontSize: "0.78rem", fontWeight: 600 }}>
                Napari-Style Layers
              </div>
              <div className="layer-grid">
                <label className="layer-item">
                  <input type="checkbox" checked={showRaw} onChange={(e) => setShowRaw(e.target.checked)} />
                  <span>Raw Nuclei</span>
                </label>
                <label className="layer-item">
                  <input type="checkbox" checked={showLabels} onChange={(e) => setShowLabels(e.target.checked)} />
                  <span>Instance Labels</span>
                </label>
                {currentSlice.membrane && (
                  <label className="layer-item">
                    <input type="checkbox" checked={showMembrane} onChange={(e) => setShowMembrane(e.target.checked)} />
                    <span>Membrane Channel</span>
                  </label>
                )}
                {currentSlice.fg && (
                  <label className="layer-item">
                    <input type="checkbox" checked={showFg} onChange={(e) => setShowFg(e.target.checked)} />
                    <span>Foreground Prob</span>
                  </label>
                )}
                {currentSlice.bd && (
                  <label className="layer-item">
                    <input type="checkbox" checked={showBd} onChange={(e) => setShowBd(e.target.checked)} />
                    <span>Boundary Prob</span>
                  </label>
                )}
                {currentSlice.error && (
                  <label className="layer-item">
                    <input type="checkbox" checked={showError} onChange={(e) => setShowError(e.target.checked)} />
                    <span>Error Map</span>
                  </label>
                )}
              </div>
              <label
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: "0.25rem",
                  fontSize: "0.75rem",
                  color: "var(--text-muted)",
                  paddingTop: "0.15rem",
                }}
              >
                <span>Overlay Opacity ({labelOpacity.toFixed(2)})</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={labelOpacity}
                  onChange={(e) => setLabelOpacity(parseFloat(e.target.value))}
                  style={{ width: "100%", margin: 0 }}
                />
              </label>
            </div>
          </div>

          {/* CENTER: 3D INSTANCE VIEWPORT */}
          <div
            className="panel"
            style={{
              display: "flex",
              flexDirection: "column",
              gap: "0.7rem",
              overflow: "hidden",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
              <h2 style={{ fontSize: "0.94rem", fontWeight: 600 }}>
                3D Instance Scene ({instances.length - hiddenIds.size} nuclei)
              </h2>
              <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                <button
                  className={`btn ${glassMode ? "btn-active" : ""}`}
                  style={{ padding: "0.3rem 0.6rem", fontSize: "0.76rem" }}
                  onClick={() => setGlassMode((v) => !v)}
                >
                  <Sparkles size={13} /> Glass Shells
                </button>
                <button
                  className={`btn ${colorByVolume ? "btn-active" : ""}`}
                  style={{ padding: "0.3rem 0.6rem", fontSize: "0.76rem" }}
                  onClick={() => {
                    setColorByVolume((v) => !v);
                    setGlassMode(false);
                  }}
                >
                  Colour by Volume
                </button>
              </div>
            </div>

            <div style={{ flex: 1, minHeight: 510, display: "flex" }}>
              <Nucleus3DViewer
                instances={instances}
                hiddenIds={hiddenIds}
                selectedId={selectedId}
                onSelectNucleus={setSelectedId}
                opacity={opacity}
                pointSize={pointSize}
                glassMode={glassMode}
                colorByVolume={colorByVolume}
              />
            </div>

            <div
              className="card"
              style={{
                padding: "0.65rem 0.8rem",
                display: "flex",
                flexDirection: "column",
                gap: "0.45rem",
              }}
            >
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1rem", fontSize: "0.77rem" }}>
                <label style={{ display: "flex", flexDirection: "column", gap: "0.25rem", color: "var(--text-primary)" }}>
                  <span>3D Opacity ({opacity.toFixed(2)})</span>
                  <input
                    type="range"
                    min={0.2}
                    max={1.0}
                    step={0.05}
                    value={opacity}
                    onChange={(e) => setOpacity(parseFloat(e.target.value))}
                    style={{ width: "100%", margin: 0 }}
                  />
                </label>
                <label style={{ display: "flex", flexDirection: "column", gap: "0.25rem", color: "var(--text-primary)" }}>
                  <span>Point Size ({pointSize.toFixed(3)})</span>
                  <input
                    type="range"
                    min={0.015}
                    max={0.075}
                    step={0.005}
                    value={pointSize}
                    onChange={(e) => setPointSize(parseFloat(e.target.value))}
                    style={{ width: "100%", margin: 0 }}
                  />
                </label>
              </div>
              <div style={{ fontSize: "0.75rem", color: "var(--text-muted)", textAlign: "left" }}>
                Click any nucleus in 3D to inspect · Drag to rotate · Scroll to zoom
              </div>
            </div>
          </div>

          {/* RIGHT: SELECTED NUCLEUS INSPECTOR */}
          <div
            className="panel"
            style={{
              display: "flex",
              flexDirection: "column",
              gap: "0.55rem",
              overflow: "hidden",
              maxHeight: "740px",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexShrink: 0 }}>
              <h2 style={{ fontSize: "0.9rem", fontWeight: 600 }}>Selected Nucleus</h2>
              {selectedId !== null && (
                <button
                  className="btn"
                  style={{ padding: "0.2rem 0.5rem", fontSize: "0.72rem" }}
                  onClick={() => setSelectedId(null)}
                >
                  Clear
                </button>
              )}
            </div>

            {selectedInstance ? (
              <div className="card" style={{ borderColor: "#00e5ff", padding: "0.7rem", flexShrink: 0 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.45rem" }}>
                  <span className="mono" style={{ fontSize: "0.95rem", fontWeight: 700, color: "#00e5ff" }}>
                    Nucleus #{String(selectedInstance.label_id).padStart(3, "0")}
                  </span>
                  <button
                    className="btn"
                    style={{ padding: "0.2rem 0.45rem", fontSize: "0.72rem" }}
                    onClick={() => toggleHide(selectedInstance.label_id)}
                  >
                    {hiddenIds.has(selectedInstance.label_id) ? <Eye size={13} /> : <EyeOff size={13} />}
                    {hiddenIds.has(selectedInstance.label_id) ? "Show" : "Hide"}
                  </button>
                </div>
                <div className="mono" style={{ display: "grid", gap: "0.3rem", fontSize: "0.76rem" }}>
                  <div>Volume: <span style={{ color: "#ffb300" }}>{selectedInstance.volume_um3.toFixed(2)} µm³</span></div>
                  <div>Voxels: {selectedInstance.voxel_count}</div>
                  <div>Surface Voxels: {selectedInstance.surface_voxels ?? "—"}</div>
                  <div>Boundary Conf: <span style={{ color: "#34d399" }}>{selectedInstance.boundary_confidence ?? "—"}</span></div>
                  <div>Centroid (Z,Y,X): {selectedInstance.centroid_zyx.join(", ")}</div>
                  <div>Solidity: {selectedInstance.solidity} · Extent: {selectedInstance.extent}</div>
                </div>
              </div>
            ) : (
              <div className="card" style={{ fontSize: "0.78rem", color: "var(--text-muted)", padding: "0.65rem 0.75rem", flexShrink: 0 }}>
                Click any 3D nucleus in the center viewport or select one from the list below.
              </div>
            )}

            <div className="scroll-list" style={{ flex: 1, display: "grid", gap: "0.35rem", alignContent: "start" }}>
              {instances.slice(0, 60).map((inst) => {
                const isHidden = hiddenIds.has(inst.label_id);
                const isSel = selectedId === inst.label_id;
                return (
                  <div
                    key={inst.label_id}
                    className="card"
                    style={{
                      padding: "0.42rem 0.6rem",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: "0.4rem",
                      borderColor: isSel ? "#00e5ff" : undefined,
                      opacity: isHidden ? 0.45 : 1,
                      cursor: "pointer",
                    }}
                    onClick={() => setSelectedId(isSel ? null : inst.label_id)}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", minWidth: 0 }}>
                      <span
                        style={{
                          width: 9,
                          height: 9,
                          borderRadius: "50%",
                          background: `rgb(${inst.color_rgb.join(",")})`,
                          display: "inline-block",
                          flexShrink: 0,
                        }}
                      />
                      <span className="mono" style={{ fontSize: "0.78rem", whiteSpace: "nowrap" }}>
                        #{String(inst.label_id).padStart(3, "0")}
                      </span>
                      <span style={{ fontSize: "0.72rem", color: "var(--text-muted)", whiteSpace: "nowrap" }}>
                        {inst.volume_um3.toFixed(0)} µm³
                      </span>
                    </div>
                    <button
                      className="btn"
                      style={{ padding: "0.2rem 0.38rem", flexShrink: 0 }}
                      onClick={(e) => {
                        e.stopPropagation();
                        toggleHide(inst.label_id);
                      }}
                    >
                      {isHidden ? <EyeOff size={12} /> : <Eye size={12} />}
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: NISNET3D SPLIT COMPARISON + MODEL BENCHMARKS */}
      {activeTab === "comparison" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          {/* Interactive Split-Screen Raw vs Instance Labels */}
          {currentSlice && (
            <div className="panel">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.75rem" }}>
                <div>
                  <h2 style={{ fontSize: "1rem", fontWeight: 600 }}>
                    NISNet3D-Style Split Comparison (Raw Fluorescence vs Instance Labels)
                  </h2>
                  <p style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                    Drag the split slider to compare raw microscopy signal against separated 3D instance masks.
                  </p>
                </div>
                <label className="mono" style={{ fontSize: "0.78rem" }}>
                  Split ({splitCompare}%){" "}
                  <input type="range" min={0} max={100} value={splitCompare} onChange={(e) => setSplitCompare(parseInt(e.target.value, 10))} />
                </label>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1rem" }}>
                <div style={{ position: "relative", aspectRatio: "1 / 1", maxHeight: 360, margin: "0 auto", width: "100%", background: "#040811", borderRadius: 8, overflow: "hidden" }}>
                  <img src={currentSlice.raw} alt="Raw" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain" }} />
                  <div style={{ position: "absolute", inset: 0, clipPath: `inset(0 ${100 - splitCompare}% 0 0)` }}>
                    <img src={currentSlice.labels} alt="Labels" style={{ width: "100%", height: "100%", objectFit: "contain" }} />
                  </div>
                  <div style={{ position: "absolute", top: 0, bottom: 0, left: `${splitCompare}%`, width: 2, background: "#00e5ff" }} />
                </div>
                <div className="grid-2" style={{ gridTemplateColumns: "1fr 1fr", gap: "0.6rem" }}>
                  {data.benchmark_volume.comparison_slices &&
                    [
                      { title: "Ground Truth", src: data.benchmark_volume.comparison_slices.xy_gt },
                      { title: "Classical Watershed", src: data.benchmark_volume.comparison_slices.xy_classical },
                      { title: "MONAI SegResNet3D", src: data.benchmark_volume.comparison_slices.xy_monai },
                      { title: "Boundary-Aware ResUNet3D", src: data.benchmark_volume.comparison_slices.xy_boundary_ws },
                    ].map((c) => (
                      <div className="card" key={c.title} style={{ padding: "0.5rem" }}>
                        <div style={{ fontSize: "0.76rem", fontWeight: 600, marginBottom: "0.3rem" }}>{c.title}</div>
                        <img src={c.src} alt={c.title} className="slice-img" />
                      </div>
                    ))}
                </div>
              </div>
            </div>
          )}

          {/* Real Benchmark Table */}
          <div className="panel" style={{ overflowX: "auto" }}>
            <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.35rem" }}>
              Measured Benchmark: Classical vs MONAI SegResNet3D vs ResUNet3D
            </h2>
            <p style={{ fontSize: "0.8rem", color: "var(--text-muted)", marginBottom: "0.8rem" }}>
              Measured on {data.hardware.gpu} with PyTorch {data.hardware.torch_version} (FP16 AMP).
            </p>
            <table>
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Dice</th>
                  <th>AJI</th>
                  <th>PQ</th>
                  <th>F1</th>
                  <th>Detected / GT</th>
                  <th>Latency (ms)</th>
                  <th>Peak VRAM (MB)</th>
                  <th>Params</th>
                </tr>
              </thead>
              <tbody className="mono">
                {data.benchmarks.map((row) => (
                  <tr key={row.method}>
                    <td style={{ fontFamily: "inherit", fontWeight: 600 }}>{row.method}</td>
                    <td style={{ color: "#00e5ff" }}>{row.dice.toFixed(4)}</td>
                    <td style={{ color: "#ffb300" }}>{row.aji.toFixed(4)}</td>
                    <td style={{ color: "#34d399" }}>{row.pq.toFixed(4)}</td>
                    <td>{row.f1.toFixed(4)}</td>
                    <td>{row.detected_nuclei} / {row.gt_nuclei}</td>
                    <td>{row.latency_ms}</td>
                    <td>{row.peak_vram_mb}</td>
                    <td>{row.params.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* TAB 3: NUCLEUS ANALYTICS */}
      {activeTab === "analytics" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="panel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div>
              <h2 style={{ fontSize: "1rem", fontWeight: 600 }}>
                Quantitative Morphological Analytics ({instances.length} Nuclei)
              </h2>
              <p style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                Physical volume (µm³), surface voxels, boundary confidence, centroids, and solidity.
              </p>
            </div>
            <button className="btn btn-active" onClick={exportCsv}>
              <Download size={15} /> Export CSV
            </button>
          </div>

          <div className="panel">
            <h3 style={{ fontSize: "0.9rem", fontWeight: 600, marginBottom: "0.6rem" }}>
              Instance Volume Distribution (µm³)
            </h3>
            <div style={{ display: "flex", alignItems: "flex-end", gap: "0.6rem", height: 130 }}>
              {volumeHistogram.map((bin, idx) => {
                const maxC = Math.max(1, ...volumeHistogram.map((b) => b.count));
                return (
                  <div key={idx} style={{ flex: 1, textAlign: "center" }}>
                    <div className="mono" style={{ fontSize: "0.7rem", color: "#ffb300", marginBottom: 4 }}>
                      {bin.count}
                    </div>
                    <div
                      style={{
                        height: `${Math.max(6, (bin.count / maxC) * 90)}px`,
                        background: "linear-gradient(180deg, #ffb300, rgba(255,179,0,0.2))",
                        borderRadius: "4px 4px 0 0",
                      }}
                    />
                    <div className="mono" style={{ fontSize: "0.68rem", color: "var(--text-muted)", marginTop: 4 }}>
                      ≥{bin.label}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="panel" style={{ overflowX: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Voxels</th>
                  <th>Volume (µm³)</th>
                  <th>Surface</th>
                  <th>Boundary Conf</th>
                  <th>Centroid (Z, Y, X)</th>
                  <th>Solidity</th>
                </tr>
              </thead>
              <tbody className="mono">
                {instances.slice(0, 60).map((inst) => (
                  <tr key={inst.label_id}>
                    <td>#{String(inst.label_id).padStart(3, "0")}</td>
                    <td>{inst.voxel_count}</td>
                    <td style={{ color: "#00e5ff" }}>{inst.volume_um3.toFixed(1)}</td>
                    <td>{inst.surface_voxels ?? "—"}</td>
                    <td style={{ color: "#34d399" }}>{inst.boundary_confidence ?? "—"}</td>
                    <td>{inst.centroid_zyx.join(", ")}</td>
                    <td>{inst.solidity}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </main>
  );
}
