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
  Sliders,
} from "lucide-react";
import type { NucleusInstance3D } from "@/components/Nucleus3DViewer";

const Nucleus3DViewer = dynamic(() => import("@/components/Nucleus3DViewer"), {
  ssr: false,
  loading: () => (
    <div className="card mono" style={{ height: 500, display: "grid", placeItems: "center" }}>
      Initializing WebGL 3D Viewport...
    </div>
  ),
});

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
  hardware: {
    gpu: string;
    torch_version: string;
    fp16_amp: boolean;
  };
  training_history: {
    train_loss: number[];
    val_loss: number[];
  };
  celegans: {
    name: string;
    volume_id: string;
    shape_zyx: number[];
    spacing_zyx: number[];
    num_nuclei: number;
    slices: Record<string, string>;
    instances_3d_url: string;
  };
  benchmark_volume: {
    name: string;
    shape_zyx: number[];
    spacing_zyx: number[];
    gt_nuclei: number;
    best_detected_nuclei: number;
    slices: Record<string, string>;
    instances_3d_url: string;
  };
  benchmarks: BenchmarkRow[];
}

type TabKey = "overview" | "explorer" | "viewer3d" | "analytics" | "benchmark";
type DatasetKey = "celegans" | "benchmark";

export default function NucleoScopeWorkstation() {
  const [data, setData] = useState<BenchmarkSummary | null>(null);
  const [activeTab, setActiveTab] = useState<TabKey>("overview");
  const [activeDataset, setActiveDataset] = useState<DatasetKey>("celegans");
  const [instances, setInstances] = useState<NucleusInstance3D[]>([]);
  const [hiddenIds, setHiddenIds] = useState<Set<number>>(new Set());
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [opacity, setOpacity] = useState<number>(0.9);
  const [pointSize, setPointSize] = useState<number>(0.032);
  const [brightness, setBrightness] = useState<number>(1.05);
  const [contrast, setContrast] = useState<number>(1.05);

  useEffect(() => {
    fetch("/data/benchmark_results.json")
      .then((r) => r.json())
      .then((json: BenchmarkSummary) => setData(json))
      .catch((err) => console.error("Failed to load benchmark_results.json", err));
  }, []);

  useEffect(() => {
    if (!data) return;
    const url =
      activeDataset === "celegans"
        ? data.celegans.instances_3d_url
        : data.benchmark_volume.instances_3d_url;
    setSelectedId(null);
    setHiddenIds(new Set());
    fetch(url)
      .then((r) => r.json())
      .then((inst: NucleusInstance3D[]) => setInstances(inst))
      .catch((err) => console.error("Failed to load 3D instances", err));
  }, [data, activeDataset]);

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
        <div className="panel mono">Loading NucleoScope3D quantitative microscopy data...</div>
      </main>
    );
  }

  const currentMeta = activeDataset === "celegans" ? data.celegans : data.benchmark_volume;
  const imgFilter = { filter: `brightness(${brightness}) contrast(${contrast})` };

  return (
    <main className="container">
      {/* Header */}
      <header
        className="panel"
        style={{
          marginBottom: "1rem",
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "1rem",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
            <Microscope size={22} color="#00e5ff" />
            <h1 style={{ fontSize: "1.35rem", fontWeight: 700, letterSpacing: "-0.02em" }}>
              NucleoScope3D
            </h1>
            <span
              className="mono"
              style={{
                fontSize: "0.72rem",
                padding: "0.15rem 0.5rem",
                borderRadius: "999px",
                background: "rgba(0, 229, 255, 0.12)",
                color: "#00e5ff",
                border: "1px solid rgba(0, 229, 255, 0.3)",
              }}
            >
              FP16 PyTorch + MONAI
            </span>
          </div>
          <p style={{ color: "var(--text-muted)", fontSize: "0.86rem", marginTop: "0.25rem" }}>
            Resource-Efficient 3D Nuclear Instance Segmentation &amp; Quantitative Microscopy
            Workstation
          </p>
        </div>

        {/* Dataset Switcher */}
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button
            className={`btn ${activeDataset === "celegans" ? "btn-active" : ""}`}
            onClick={() => setActiveDataset("celegans")}
          >
            C. elegans Reference ({data.celegans.num_nuclei} nuclei)
          </button>
          <button
            className={`btn ${activeDataset === "benchmark" ? "btn-active" : ""}`}
            onClick={() => setActiveDataset("benchmark")}
          >
            3D Touching-Nuclei Benchmark
          </button>
        </div>
      </header>

      {/* Navigation Tabs */}
      <nav className="tab-bar">
        <button
          className={`btn ${activeTab === "overview" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("overview")}
        >
          <Layers size={15} /> Overview &amp; Pipeline
        </button>
        <button
          className={`btn ${activeTab === "explorer" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("explorer")}
        >
          <Sliders size={15} /> Volume &amp; Method Explorer
        </button>
        <button
          className={`btn ${activeTab === "viewer3d" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("viewer3d")}
        >
          <Box size={15} /> 3D Instance Viewer
        </button>
        <button
          className={`btn ${activeTab === "analytics" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("analytics")}
        >
          <Activity size={15} /> Nucleus Analytics
        </button>
        <button
          className={`btn ${activeTab === "benchmark" ? "btn-active" : ""}`}
          onClick={() => setActiveTab("benchmark")}
        >
          <Microscope size={15} /> Model Benchmark
        </button>
      </nav>

      {/* SECTION A: OVERVIEW */}
      {activeTab === "overview" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="grid-4">
            <div className="card">
              <div style={{ color: "var(--text-muted)", fontSize: "0.75rem" }}>ACTIVE VOLUME</div>
              <div style={{ fontWeight: 600, marginTop: "0.25rem" }}>{currentMeta.name}</div>
              <div className="mono" style={{ fontSize: "0.8rem", color: "#00e5ff", marginTop: "0.2rem" }}>
                Shape: {currentMeta.shape_zyx.join(" × ")}
              </div>
            </div>
            <div className="card">
              <div style={{ color: "var(--text-muted)", fontSize: "0.75rem" }}>VOXEL SPACING (Z,Y,X)</div>
              <div className="mono" style={{ fontSize: "1.1rem", fontWeight: 700, marginTop: "0.25rem" }}>
                {currentMeta.spacing_zyx.join(" × ")} µm
              </div>
              <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                Anisotropy-aware EDT &amp; resampling
              </div>
            </div>
            <div className="card">
              <div style={{ color: "var(--text-muted)", fontSize: "0.75rem" }}>DETECTED NUCLEI</div>
              <div
                className="mono"
                style={{ fontSize: "1.25rem", fontWeight: 700, color: "#ffb300", marginTop: "0.2rem" }}
              >
                {instances.length}
              </div>
              <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                Individual 3D instance labels
              </div>
            </div>
            <div className="card">
              <div style={{ color: "var(--text-muted)", fontSize: "0.75rem" }}>HARDWARE &amp; MODEL</div>
              <div style={{ fontWeight: 600, fontSize: "0.85rem", marginTop: "0.25rem" }}>
                {data.hardware.gpu}
              </div>
              <div className="mono" style={{ fontSize: "0.78rem", color: "#34d399" }}>
                ResUNet3D (357,956 params) · 30.6 MB VRAM
              </div>
            </div>
          </div>

          {/* Step-by-Step Pipeline Visuals */}
          <div className="panel">
            <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.35rem" }}>
              How Nuclei Are Extracted Inside 3D Volumes (Step-by-Step)
            </h2>
            <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", marginBottom: "1rem" }}>
              Actual mid-Z slice outputs from our 12-epoch PyTorch FP16 ResUNet3D on the{" "}
              <span className="mono">3D Touching-Nuclei Benchmark</span>: Raw Microscopy → Foreground
              Probability → Boundary Map → 3D Centroid Gradient Field → Instance Labels.
            </p>
            <div className="grid-4">
              {[
                { title: "1. Raw Microscopy (XY)", src: data.benchmark_volume.slices.xy_raw },
                { title: "2. Foreground Prob (Cyan)", src: data.benchmark_volume.slices.xy_fg_prob },
                { title: "3. Boundary Map (Amber)", src: data.benchmark_volume.slices.xy_bd_prob },
                { title: "4. 3D Gradient Field (RGB)", src: data.benchmark_volume.slices.xy_grad_field },
              ].map((step) => (
                <div className="card" key={step.title}>
                  <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.5rem" }}>
                    {step.title}
                  </div>
                  <img src={step.src} alt={step.title} className="slice-img" />
                </div>
              ))}
            </div>
          </div>

          {/* Real Training Loss Curve */}
          <div className="panel">
            <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.5rem" }}>
              Compact ResUNet3D Training Convergence (12 Epochs, FP16 AMP)
            </h2>
            <div style={{ display: "flex", alignItems: "flex-end", gap: "0.5rem", height: 120, paddingTop: "0.5rem" }}>
              {data.training_history.val_loss.map((loss, idx) => {
                const maxL = Math.max(...data.training_history.train_loss);
                const hPct = Math.max(8, (loss / maxL) * 100);
                return (
                  <div key={idx} style={{ flex: 1, textAlign: "center" }}>
                    <div
                      title={`Epoch ${idx + 1}: val_loss=${loss}`}
                      style={{
                        height: `${hPct}%`,
                        background: "linear-gradient(180deg, #00e5ff, rgba(0,229,255,0.25))",
                        borderRadius: "4px 4px 0 0",
                        minHeight: 8,
                      }}
                    />
                    <div className="mono" style={{ fontSize: "0.68rem", color: "var(--text-muted)", marginTop: 4 }}>
                      E{idx + 1}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* SECTION B: VOLUME & METHOD EXPLORER */}
      {activeTab === "explorer" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="panel" style={{ display: "flex", flexWrap: "wrap", gap: "1.5rem", alignItems: "center" }}>
            <label style={{ fontSize: "0.84rem" }}>
              Brightness ({brightness.toFixed(2)}):{" "}
              <input
                type="range"
                min={0.6}
                max={1.8}
                step={0.05}
                value={brightness}
                onChange={(e) => setBrightness(parseFloat(e.target.value))}
              />
            </label>
            <label style={{ fontSize: "0.84rem" }}>
              Contrast ({contrast.toFixed(2)}):{" "}
              <input
                type="range"
                min={0.6}
                max={2.0}
                step={0.05}
                value={contrast}
                onChange={(e) => setContrast(parseFloat(e.target.value))}
              />
            </label>
          </div>

          {activeDataset === "celegans" ? (
            <div className="panel">
              <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.75rem" }}>
                Orthogonal Slices (XY / XZ / YZ) — C. elegans Reference (516 Nuclei)
              </h2>
              <div className="grid-3">
                {[
                  { label: "XY Binary Foreground", src: data.celegans.slices.xy_binary },
                  { label: "XZ Binary Foreground", src: data.celegans.slices.xz_binary },
                  { label: "YZ Binary Foreground", src: data.celegans.slices.yz_binary },
                  { label: "XY Instance Labels", src: data.celegans.slices.xy_labels },
                  { label: "XZ Instance Labels", src: data.celegans.slices.xz_labels },
                  { label: "YZ Instance Labels", src: data.celegans.slices.yz_labels },
                ].map((s) => (
                  <div className="card" key={s.label}>
                    <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.4rem" }}>
                      {s.label}
                    </div>
                    <img src={s.src} alt={s.label} className="slice-img" style={imgFilter} />
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="panel">
              <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.75rem" }}>
                Side-by-Side Method Comparison (Touching 3D Nuclei)
              </h2>
              <div className="grid-3">
                {[
                  { label: "Ground Truth Instances", src: data.benchmark_volume.slices.xy_gt },
                  { label: "Classical Otsu + Watershed", src: data.benchmark_volume.slices.xy_classical },
                  { label: "Compact 3D U-Net + Distance WS", src: data.benchmark_volume.slices.xy_dist_ws },
                  { label: "Multi-Task Boundary-Aware WS (XY)", src: data.benchmark_volume.slices.xy_boundary_ws },
                  { label: "3D U-Net + Gradient-Flow Grouping", src: data.benchmark_volume.slices.xy_grad_flow },
                  { label: "Boundary-Aware WS (XZ Anisotropic)", src: data.benchmark_volume.slices.xz_boundary_ws },
                ].map((s) => (
                  <div className="card" key={s.label}>
                    <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.4rem" }}>
                      {s.label}
                    </div>
                    <img src={s.src} alt={s.label} className="slice-img" style={imgFilter} />
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* SECTION C: 3D INSTANCE VIEWER */}
      {activeTab === "viewer3d" && (
        <div className="grid-2" style={{ gridTemplateColumns: "2fr 1fr" }}>
          <div className="panel">
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: "0.75rem",
                marginBottom: "0.75rem",
              }}
            >
              <h2 style={{ fontSize: "1rem", fontWeight: 600 }}>
                Interactive 3D Nucleus Instance Viewer ({instances.length - hiddenIds.size} visible)
              </h2>
              <div style={{ display: "flex", gap: "1rem", fontSize: "0.8rem" }}>
                <label>
                  Opacity ({opacity.toFixed(2)}){" "}
                  <input
                    type="range"
                    min={0.2}
                    max={1.0}
                    step={0.05}
                    value={opacity}
                    onChange={(e) => setOpacity(parseFloat(e.target.value))}
                  />
                </label>
                <label>
                  Size ({pointSize.toFixed(3)}){" "}
                  <input
                    type="range"
                    min={0.015}
                    max={0.08}
                    step={0.005}
                    value={pointSize}
                    onChange={(e) => setPointSize(parseFloat(e.target.value))}
                  />
                </label>
              </div>
            </div>
            <Nucleus3DViewer
              instances={instances}
              hiddenIds={hiddenIds}
              selectedId={selectedId}
              opacity={opacity}
              pointSize={pointSize}
            />
            <p style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: "0.5rem" }}>
              Drag to rotate · Scroll to zoom · Right-drag to pan. Click any nucleus on the right to isolate/highlight.
            </p>
          </div>

          <div className="panel" style={{ maxHeight: 590, overflowY: "auto" }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.6rem" }}>
              <h3 style={{ fontSize: "0.92rem", fontWeight: 600 }}>Detected Instances</h3>
              <button
                className="btn"
                style={{ padding: "0.25rem 0.5rem", fontSize: "0.75rem" }}
                onClick={() => {
                  setHiddenIds(new Set());
                  setSelectedId(null);
                }}
              >
                Reset View
              </button>
            </div>
            <div style={{ display: "grid", gap: "0.35rem" }}>
              {instances.slice(0, 80).map((inst) => {
                const isHidden = hiddenIds.has(inst.label_id);
                const isSel = selectedId === inst.label_id;
                return (
                  <div
                    key={inst.label_id}
                    className="card"
                    style={{
                      padding: "0.45rem 0.6rem",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      borderColor: isSel ? "#00e5ff" : undefined,
                      opacity: isHidden ? 0.45 : 1,
                      cursor: "pointer",
                    }}
                    onClick={() => setSelectedId(isSel ? null : inst.label_id)}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                      <span
                        style={{
                          width: 10,
                          height: 10,
                          borderRadius: "50%",
                          background: `rgb(${inst.color_rgb.join(",")})`,
                          display: "inline-block",
                        }}
                      />
                      <span className="mono" style={{ fontSize: "0.8rem" }}>
                        Nucleus #{inst.label_id}
                      </span>
                      <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                        {inst.volume_um3.toFixed(0)} µm³
                      </span>
                    </div>
                    <button
                      className="btn"
                      style={{ padding: "0.2rem 0.4rem" }}
                      onClick={(e) => {
                        e.stopPropagation();
                        toggleHide(inst.label_id);
                      }}
                      title={isHidden ? "Show nucleus" : "Hide nucleus"}
                    >
                      {isHidden ? <EyeOff size={13} /> : <Eye size={13} />}
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* SECTION D: NUCLEUS ANALYTICS */}
      {activeTab === "analytics" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="panel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div>
              <h2 style={{ fontSize: "1rem", fontWeight: 600 }}>
                Quantitative Morphological Analytics ({instances.length} Nuclei)
              </h2>
              <p style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                Measured physical volume, 3D centroid coordinates, bounding boxes, and solidity.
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
                  <th>Centroid (Z, Y, X)</th>
                  <th>BBox (Z0..X1)</th>
                  <th>Extent</th>
                  <th>Solidity</th>
                </tr>
              </thead>
              <tbody className="mono">
                {instances.slice(0, 50).map((inst) => (
                  <tr key={inst.label_id}>
                    <td>#{inst.label_id}</td>
                    <td>{inst.voxel_count}</td>
                    <td style={{ color: "#00e5ff" }}>{inst.volume_um3.toFixed(1)}</td>
                    <td>{inst.centroid_zyx.join(", ")}</td>
                    <td>{inst.bbox_zyx.join(", ")}</td>
                    <td>{inst.extent}</td>
                    <td>{inst.solidity}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SECTION E: MODEL BENCHMARK */}
      {activeTab === "benchmark" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="panel" style={{ overflowX: "auto" }}>
            <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.35rem" }}>
              Measured 3D Segmentation Benchmark (Identical Held-Out Volume)
            </h2>
            <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginBottom: "0.9rem" }}>
              All metrics measured directly on {data.hardware.gpu} with PyTorch {data.hardware.torch_version} (FP16 AMP).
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
                    <td>
                      {row.detected_nuclei} / {row.gt_nuclei}
                    </td>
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
    </main>
  );
}
