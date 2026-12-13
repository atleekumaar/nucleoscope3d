"use client";

import React, { useEffect, useMemo, useState } from "react";
import dynamic from "next/dynamic";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  Box,
  Cpu,
  Download,
  Eye,
  EyeOff,
  Layers,
  Microscope,
  Pause,
  Play,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import type { ColorMode3D, NucleusInstance3D } from "@/components/Nucleus3DViewer";

const Nucleus3DViewer = dynamic(() => import("@/components/Nucleus3DViewer"), {
  ssr: false,
  loading: () => (
    <div className="card mono" style={{ height: 520, display: "grid", placeItems: "center" }}>
      Initializing WebGL 3D Viewport...
    </div>
  ),
});

interface ZSliceItem {
  z: number;
  raw: string;
  membrane?: string;
  gt?: string;
  fg?: string;
  bd?: string;
  labels: string;
  error?: string;
}

interface VolumeMeta {
  name: string;
  volume_id?: string;
  shape_zyx: number[];
  spacing_zyx: number[];
  num_nuclei?: number;
  gt_nuclei?: number;
  best_detected_nuclei?: number;
  has_membrane_channel?: boolean;
  z_slices: ZSliceItem[];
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
  ctc_seg?: number;
  ctc_det?: number;
}

interface TrackingSummary {
  frames: number;
  num_tracks: number;
  mitosis_events: Array<{
    frame_t: number;
    parent_label: number;
    daughter_labels: number[];
    parent_track_id: number;
    daughter_track_ids: number[];
  }>;
  links: Array<{
    frame_t: number;
    track_id: number;
    parent_label: number;
    child_label: number;
    displacement_um: number;
    iou: number;
  }>;
}

interface LowSnrRow {
  method: string;
  dice: number;
  aji: number;
  pq: number;
  detected_nuclei: number;
}

interface StressTestRow {
  condition: string;
  method: string;
  dice: number;
  aji: number;
  pq: number;
  f1: number;
  detected_nuclei: number;
  gt_nuclei: number;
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
  cells3d: VolumeMeta;
  celegans: VolumeMeta;
  benchmark_volume: VolumeMeta;
  benchmarks: BenchmarkRow[];
  low_snr_stress_test?: LowSnrRow[];
  stress_tests?: StressTestRow[];
  stress_test_slices?: Record<string, string>;
  tracking_3dt?: TrackingSummary;
}

type DatasetKey = "cells3d" | "celegans" | "benchmark";
type ViewTab = "workstation" | "comparison" | "benchmark";
type AppView = "home" | "workstation";

export default function NucleoScopeWorkstation() {
  const [data, setData] = useState<BenchmarkSummary | null>(null);
  const [view, setView] = useState<AppView>("home");
  const [activeTab, setActiveTab] = useState<ViewTab>("workstation");
  const [activeDataset, setActiveDataset] = useState<DatasetKey>("cells3d");
  const [instances, setInstances] = useState<NucleusInstance3D[]>([]);
  const [hiddenIds, setHiddenIds] = useState<Set<number>>(new Set());
  const [selectedId, setSelectedId] = useState<number | null>(null);

  // 3D Viewport controls
  const [colorMode, setColorMode] = useState<ColorMode3D>("instance");
  const [opacity, setOpacity] = useState<number>(0.92);
  const [pointSize, setPointSize] = useState<number>(0.032);
  const [filterMode, setFilterMode] = useState<"all" | "mitotic" | "low_conf">("all");
  const [showPackingLinks, setShowPackingLinks] = useState<boolean>(false);

  // Synchronized Z-slice, Raw/Overlay Wipe & Napari-style layers
  const [sliceIdx, setSliceIdx] = useState<number>(3);
  const [isPlayingZ, setIsPlayingZ] = useState<boolean>(false);
  const [wipeEnabled, setWipeEnabled] = useState<boolean>(false);
  const [wipePct, setWipePct] = useState<number>(50);
  const [showRaw, setShowRaw] = useState<boolean>(true);
  const [showMembraneOrGt, setShowMembraneOrGt] = useState<boolean>(false);
  const [showLabels, setShowLabels] = useState<boolean>(true);
  const [showBoundary, setShowBoundary] = useState<boolean>(false);
  const [showError, setShowError] = useState<boolean>(false);
  const [labelOpacity, setLabelOpacity] = useState<number>(0.72);
  const [boundaryOpacity, setBoundaryOpacity] = useState<number>(0.65);

  useEffect(() => {
    fetch("/data/benchmark_results.json")
      .then((r) => r.json())
      .then((json: BenchmarkSummary) => setData(json))
      .catch((err) => console.error("Failed to load benchmark_results.json", err));
  }, []);

  const currentMeta: VolumeMeta | null = useMemo(() => {
    if (!data) return null;
    if (activeDataset === "cells3d") return data.cells3d;
    if (activeDataset === "celegans") return data.celegans;
    return data.benchmark_volume;
  }, [data, activeDataset]);

  useEffect(() => {
    if (!currentMeta) return;
    setSelectedId(null);
    setHiddenIds(new Set());
    setIsPlayingZ(false);
    setSliceIdx(Math.floor((currentMeta.z_slices?.length || 1) / 2));
    fetch(currentMeta.instances_3d_url)
      .then((r) => r.json())
      .then((inst: NucleusInstance3D[]) => setInstances(inst))
      .catch((err) => console.error("Failed to load 3D instances", err));
  }, [currentMeta]);

  useEffect(() => {
    if (!isPlayingZ || !currentMeta?.z_slices?.length) return;
    const total = currentMeta.z_slices.length;
    const timer = window.setInterval(() => {
      setSliceIdx((prev) => (prev + 1) % total);
    }, 160);
    return () => window.clearInterval(timer);
  }, [isPlayingZ, currentMeta]);

  const selectedNucleus = useMemo(
    () => instances.find((i) => i.label_id === selectedId) || null,
    [instances, selectedId]
  );

  const effectiveHiddenIds = useMemo(() => {
    const next = new Set(hiddenIds);
    if (filterMode === "mitotic") {
      for (const inst of instances) {
        if (inst.cell_cycle_state !== "mitotic_condensed") next.add(inst.label_id);
      }
    } else if (filterMode === "low_conf") {
      for (const inst of instances) {
        if ((inst.boundary_confidence ?? 1.0) >= 0.85) next.add(inst.label_id);
      }
    }
    return next;
  }, [instances, hiddenIds, filterMode]);

  const handleSelectNucleus = (id: number | null) => {
    setSelectedId(id);
    if (id !== null && currentMeta?.z_slices?.length) {
      const inst = instances.find((i) => i.label_id === id);
      if (inst) {
        const targetZ = inst.centroid_zyx[0];
        let bestIdx = 0;
        let bestDiff = Infinity;
        currentMeta.z_slices.forEach((s, idx) => {
          const diff = Math.abs(s.z - targetZ);
          if (diff < bestDiff) {
            bestDiff = diff;
            bestIdx = idx;
          }
        });
        setSliceIdx(bestIdx);
      }
    }
  };

  const exportCsv = () => {
    const header = [
      "label_id",
      "voxel_count",
      "volume_um3",
      "surface_voxels",
      "nn_distance_um",
      "boundary_confidence",
      "centroid_z",
      "centroid_y",
      "centroid_x",
      "solidity",
    ].join(",");
    const rows = instances.map((i) =>
      [
        i.label_id,
        i.voxel_count,
        i.volume_um3.toFixed(2),
        i.surface_voxels ?? 0,
        i.nn_distance_um ?? 0,
        i.boundary_confidence ?? 0,
        i.centroid_zyx[0],
        i.centroid_zyx[1],
        i.centroid_zyx[2],
        i.solidity,
      ].join(",")
    );
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `nucleoscope3d_${activeDataset}_phenotyping.csv`;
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

  const launchWorkstation = (
    tab: ViewTab = "workstation",
    dataset?: DatasetKey,
    scrollTargetId?: string
  ) => {
    if (dataset) setActiveDataset(dataset);
    setActiveTab(tab);
    setView("workstation");
    if (scrollTargetId) {
      setTimeout(() => {
        const el = document.getElementById(scrollTargetId);
        if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 80);
    } else {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  if (!data || !currentMeta) {
    return (
      <main className="container">
        <div className="panel mono">Loading NucleoScope3D Research Viewer...</div>
      </main>
    );
  }

  const zList = currentMeta.z_slices || [];
  const activeSlice = zList[Math.min(sliceIdx, Math.max(0, zList.length - 1))];
  const zPct = activeSlice
    ? (activeSlice.z / Math.max(1, currentMeta.shape_zyx[0] - 1)) * 100
    : 50;

  if (view === "home") {
    return (
      <div>
        {/* Top Navigation Bar */}
        <nav className="landing-nav">
          <div className="landing-nav-inner">
            <div style={{ display: "flex", alignItems: "center", gap: "0.65rem", flexWrap: "wrap" }}>
              <Microscope size={22} color="#14B8A6" />
              <span style={{ fontSize: "1.15rem", fontWeight: 700, letterSpacing: "-0.02em" }}>
                NucleoScope3D
              </span>
              <span
                className="mono"
                style={{
                  fontSize: "0.7rem",
                  padding: "0.15rem 0.55rem",
                  borderRadius: "999px",
                  background: "rgba(20, 184, 166, 0.12)",
                  color: "#14B8A6",
                  border: "1px solid rgba(20, 184, 166, 0.3)",
                }}
              >
                Quantitative 3D Microscopy · FP16 MONAI + PyTorch
              </span>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "1.25rem", flexWrap: "wrap" }}>
              <a href="#why-nucleoscope" style={{ color: "var(--text-muted)", fontSize: "0.85rem", textDecoration: "none" }}>
                Why NucleoScope3D
              </a>
              <a href="#core-modules" style={{ color: "var(--text-muted)", fontSize: "0.85rem", textDecoration: "none" }}>
                Core Modules
              </a>
              <a href="#key-highlights" style={{ color: "var(--text-muted)", fontSize: "0.85rem", textDecoration: "none" }}>
                Key Highlights
              </a>
              <button className="btn-primary-cta" onClick={() => launchWorkstation("workstation")}>
                Launch Workstation <ArrowRight size={15} />
              </button>
            </div>
          </div>
        </nav>

        <main className="container" style={{ maxWidth: 1280, display: "grid", gap: "3rem", paddingTop: "2.25rem", paddingBottom: "3.5rem" }}>
          {/* Hero Section */}
          <section className="hero-grid">
            <div style={{ display: "grid", gap: "1.15rem" }}>
              <div
                className="mono"
                style={{
                  display: "inline-flex",
                  width: "fit-content",
                  fontSize: "0.74rem",
                  padding: "0.22rem 0.7rem",
                  borderRadius: "999px",
                  background: "rgba(16, 185, 129, 0.12)",
                  color: "#14B8A6",
                  border: "1px solid rgba(16, 185, 129, 0.3)",
                }}
              >
                3D+T Fluorescence Microscopy · Quantitative Morphometrics
              </div>
              <h1 style={{ fontSize: "2.35rem", fontWeight: 800, lineHeight: 1.15, letterSpacing: "-0.03em" }}>
                Quantitative 3D Nuclear Instance Segmentation &amp; Mitosis Tracking
              </h1>
              <p style={{ color: "var(--text-muted)", fontSize: "1rem", lineHeight: 1.6 }}>
                Built for dense touching-nuclei separation, anisotropic Z-stacks (2×0.5×0.5 µm), and
                low-laser phototoxicity (σ=0.14) in live-cell 3D fluorescence imaging. Runs in{" "}
                <span className="mono" style={{ color: "#e2e8f0" }}>44.12 MB</span> FP16 VRAM with{" "}
                <span className="mono" style={{ color: "#e2e8f0" }}>357.9K</span> parameters—3.2× lighter
                than MONAI SegResNet3D.
              </p>

              <div style={{ display: "flex", gap: "0.8rem", flexWrap: "wrap", paddingTop: "0.25rem" }}>
                <button className="btn-primary-cta" onClick={() => launchWorkstation("workstation")}>
                  Open 3D Research Workstation <ArrowRight size={16} />
                </button>
                <button className="btn-secondary-cta" onClick={() => launchWorkstation("benchmark")}>
                  Explore Benchmarks &amp; Stress Tests
                </button>
              </div>

              <div id="key-highlights" className="grid-3" style={{ gap: "0.75rem", paddingTop: "0.4rem" }}>
                <div className="card" style={{ padding: "0.75rem" }}>
                  <div className="mono" style={{ fontSize: "1.2rem", fontWeight: 700, color: "#14B8A6" }}>0.7566 Best PQ</div>
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>Gradient-Flow Grouping</div>
                </div>
                <div className="card" style={{ padding: "0.75rem" }}>
                  <div className="mono" style={{ fontSize: "1.2rem", fontWeight: 700, color: "#14B8A6" }}>357.9K Parameters</div>
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>3.2× lighter than SegResNet3D</div>
                </div>
                <div className="card" style={{ padding: "0.75rem" }}>
                  <div className="mono" style={{ fontSize: "1.2rem", fontWeight: 700, color: "#F59E0B" }}>44.12 MB Peak VRAM</div>
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>FP16 AMP on RTX 4050</div>
                </div>
              </div>
            </div>

            {/* Right Column: Quick-Launch Card */}
            <div className="panel" style={{ display: "grid", gap: "0.85rem" }}>
              <div className="mono" style={{ fontSize: "0.74rem", color: "#14B8A6", letterSpacing: "0.06em", fontWeight: 600 }}>
                AVAILABLE DATASETS &amp; MODULES
              </div>
              <button
                className="dataset-launch-card"
                onClick={() => launchWorkstation("workstation", "cells3d")}
              >
                <div>
                  <div style={{ fontWeight: 600, fontSize: "0.95rem" }}>3D Confocal (cells3d)</div>
                  <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: 2 }}>
                    Dual-channel Nuclei + Membrane · {data.cells3d.shape_zyx.join("×")} · {data.cells3d.num_nuclei} nuclei
                  </div>
                </div>
                <ArrowRight size={16} color="#14B8A6" />
              </button>

              <button
                className="dataset-launch-card"
                onClick={() => launchWorkstation("workstation", "celegans")}
              >
                <div>
                  <div style={{ fontWeight: 600, fontSize: "0.95rem" }}>C. elegans ({data.celegans.num_nuclei})</div>
                  <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: 2 }}>
                    Dense embryonic nuclei · {data.celegans.shape_zyx.join("×")} · {data.celegans.num_nuclei} instances
                  </div>
                </div>
                <ArrowRight size={16} color="#14B8A6" />
              </button>

              <button
                className="dataset-launch-card"
                onClick={() => launchWorkstation("workstation", "benchmark")}
              >
                <div>
                  <div style={{ fontWeight: 600, fontSize: "0.95rem" }}>Touching-Nuclei Benchmark</div>
                  <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: 2 }}>
                    Anisotropic 2×0.5×0.5 µm · {data.benchmark_volume.shape_zyx.join("×")} · Ground Truth + Error Maps
                  </div>
                </div>
                <ArrowRight size={16} color="#14B8A6" />
              </button>
            </div>
          </section>

          {/* Why NucleoScope3D? */}
          <section id="why-nucleoscope" style={{ display: "grid", gap: "1rem" }}>
            <div>
              <h2 style={{ fontSize: "1.45rem", fontWeight: 700, letterSpacing: "-0.02em" }}>
                Why NucleoScope3D?
              </h2>
              <p style={{ color: "var(--text-muted)", fontSize: "0.9rem" }}>
                Engineered for real computational microscopy constraints—dense packing, low laser power, and laptop-grade VRAM.
              </p>
            </div>
            <div className="grid-3">
              <div className="panel" style={{ display: "grid", gap: "0.5rem" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", color: "#14B8A6", fontWeight: 600 }}>
                  <Layers size={18} /> Touching Nuclei Separation
                </div>
                <p style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
                  Classical Otsu + Watershed merges adjacent nuclei (<span className="mono">11/14</span> detected).
                  Multi-Task Boundary-Aware ResUNet3D separates <span className="mono">13/14</span> (<span className="mono" style={{ color: "#F59E0B" }}>0.7475 AJI</span>),
                  while Gradient-Flow Grouping reaches <span className="mono" style={{ color: "#14B8A6" }}>0.7566 PQ</span>.
                </p>
              </div>
              <div className="panel" style={{ display: "grid", gap: "0.5rem" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", color: "#14B8A6", fontWeight: 600 }}>
                  <ShieldCheck size={18} /> Low-Phototoxicity Resilience
                </div>
                <p style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
                  Under low-SNR live-cell noise (<span className="mono">σ=0.14</span>), classical watershed shatters into{" "}
                  <span className="mono">593</span> fragments (<span className="mono">0.0144 PQ</span>). Multi-Task ResUNet3D
                  holds <span className="mono" style={{ color: "#14B8A6" }}>0.7558 PQ</span> across <span className="mono">13</span> nuclei.
                </p>
              </div>
              <div className="panel" style={{ display: "grid", gap: "0.5rem" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", color: "#F59E0B", fontWeight: 600 }}>
                  <Cpu size={18} /> Lightweight 3D+T Efficiency
                </div>
                <p style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
                  Only <span className="mono">357,956</span> params and <span className="mono">44.12 MB</span> peak VRAM vs{" "}
                  <span className="mono">1,176,186</span> params in MONAI SegResNet3D, maintaining{" "}
                  <span className="mono" style={{ color: "#14B8A6" }}>0.7323 PQ</span> under 2× Z-downsampling.
                </p>
              </div>
            </div>
          </section>

          {/* Inside the Research Workstation */}
          <section id="core-modules" style={{ display: "grid", gap: "1rem" }}>
            <div>
              <h2 style={{ fontSize: "1.45rem", fontWeight: 700, letterSpacing: "-0.02em" }}>
                Inside the Research Workstation
              </h2>
              <p style={{ color: "var(--text-muted)", fontSize: "0.9rem" }}>
                Jump directly into any interactive inspection, comparison, or benchmarking module.
              </p>
            </div>
            <div className="grid-2">
              {[
                {
                  title: "3D Research Workstation & Phenotyping Export",
                  desc: "Interactive Three.js WebGL 3D nuclei (Glass Shells, Colour-by-Volume, click-to-select), synchronized XY/XZ/YZ crosshairs, Napari-style layers, and CSV export.",
                  action: () => launchWorkstation("workstation", "cells3d"),
                },
                {
                  title: "NISNet3D & 5-Method Instance Benchmark",
                  desc: "Side-by-side mid-Z comparison and quantitative Dice, AJI, PQ, CTC SEG/DET, latency, and VRAM across Classical, MONAI SegResNet3D, and ResUNet3D.",
                  action: () => launchWorkstation("comparison", "benchmark"),
                },
                {
                  title: "3D+T Time-Lapse Tracking & Mitosis Detection",
                  desc: "Hungarian 3D centroid + IoU matching across time frames with automatic 1 → 2 mitotic division detection and track displacement in µm.",
                  action: () => launchWorkstation("benchmark", "benchmark", "tracking-section"),
                },
                {
                  title: "Live-Imaging Stress Test Suite",
                  desc: "Evaluates robustness under low-laser phototoxicity (σ=0.14) and 2× anisotropic Z-downsampling (dz = 4.0 µm) with visual slice inspection.",
                  action: () => launchWorkstation("benchmark", "benchmark", "stress-test-section"),
                },
              ].map((mod) => (
                <div className="panel" key={mod.title} style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "0.85rem" }}>
                  <div>
                    <h3 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.35rem" }}>{mod.title}</h3>
                    <p style={{ fontSize: "0.84rem", color: "var(--text-muted)" }}>{mod.desc}</p>
                  </div>
                  <button
                    className="btn"
                    style={{ width: "fit-content", color: "#14B8A6", borderColor: "rgba(20, 184, 166, 0.35)" }}
                    onClick={mod.action}
                  >
                    Open Module <ArrowRight size={14} />
                  </button>
                </div>
              ))}
            </div>
          </section>

          {/* Bottom CTA Banner */}
          <section
            className="panel"
            style={{
              display: "flex",
              flexWrap: "wrap",
              justifyContent: "space-between",
              alignItems: "center",
              gap: "1rem",
              background: "linear-gradient(135deg, rgba(20, 184, 166, 0.12), rgba(16, 185, 129, 0.1))",
              borderColor: "rgba(20, 184, 166, 0.35)",
            }}
          >
            <div>
              <h2 style={{ fontSize: "1.2rem", fontWeight: 700 }}>Ready to inspect 3D nuclear segmentations?</h2>
              <p style={{ fontSize: "0.86rem", color: "var(--text-muted)" }}>
                Explore 179 confocal nuclei, 516 C. elegans instances, and full live-imaging stress-test benchmarks.
              </p>
            </div>
            <button className="btn-primary-cta" onClick={() => launchWorkstation("workstation")}>
              Enter NucleoScope3D Workstation <ArrowRight size={16} />
            </button>
          </section>
        </main>
      </div>
    );
  }

  return (
    <div>
      {/* Sticky Return Bar in Workstation */}
      <div className="sticky-return-bar">
        <button className="btn" onClick={() => setView("home")}>
          <ArrowLeft size={14} /> Back to Overview
        </button>
        <div className="mono" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
          NucleoScope3D Workstation · {currentMeta.name}
        </div>
      </div>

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
          <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", flexWrap: "wrap" }}>
            <Microscope size={22} color="#14B8A6" />
            <h1 style={{ fontSize: "1.35rem", fontWeight: 700, letterSpacing: "-0.02em" }}>
              NucleoScope3D
            </h1>
            <span
              className="mono"
              style={{
                fontSize: "0.72rem",
                padding: "0.15rem 0.5rem",
                borderRadius: "999px",
                background: "rgba(20, 184, 166, 0.12)",
                color: "#14B8A6",
                border: "1px solid rgba(20, 184, 166, 0.3)",
              }}
            >
              3D Bio-Imaging Research Viewer · FP16 MONAI + PyTorch
            </span>
          </div>
          <p style={{ color: "var(--text-muted)", fontSize: "0.84rem", marginTop: "0.2rem" }}>
            {currentMeta.name} · Shape {currentMeta.shape_zyx.join("×")} · Spacing{" "}
            {currentMeta.spacing_zyx.join("×")} µm · {instances.length} 3D Nuclei
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
          <button
            className={`btn ${activeDataset === "cells3d" ? "btn-active" : ""}`}
            onClick={() => setActiveDataset("cells3d")}
          >
            3D Confocal (cells3d)
          </button>
          <button
            className={`btn ${activeDataset === "celegans" ? "btn-active" : ""}`}
            onClick={() => setActiveDataset("celegans")}
          >
            C. elegans ({data.celegans.num_nuclei})
          </button>
          <button
            className={`btn ${activeDataset === "benchmark" ? "btn-active" : ""}`}
            onClick={() => setActiveDataset("benchmark")}
          >
            Touching-Nuclei Benchmark
          </button>
        </div>
      </header>

      {/* Navigation */}
      <nav className="tab-bar" style={{ justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button
            className={`btn ${activeTab === "workstation" ? "btn-active" : ""}`}
            onClick={() => setActiveTab("workstation")}
          >
            <Box size={15} /> 3D Research Workstation
          </button>
          <button
            className={`btn ${activeTab === "comparison" ? "btn-active" : ""}`}
            onClick={() => setActiveTab("comparison")}
          >
            <Layers size={15} /> NISNet3D Method Comparison
          </button>
          <button
            className={`btn ${activeTab === "benchmark" ? "btn-active" : ""}`}
            onClick={() => setActiveTab("benchmark")}
          >
            <Activity size={15} /> Benchmark &amp; Low-SNR Stress Test
          </button>
        </div>

        <button className="btn" onClick={exportCsv}>
          <Download size={15} /> Export Phenotyping CSV
        </button>
      </nav>

      {/* TAB 1: 50/50 FULL-SCREEN WORKSTATION + INSPECTOR BELOW */}
      {activeTab === "workstation" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="workstation-split">
            {/* LEFT 50%: Synchronized Orthogonal Explorer + Napari Layers */}
            <section className="panel" style={{ display: "grid", gap: "0.85rem", alignContent: "start" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <h2 style={{ fontSize: "1rem", fontWeight: 600 }}>Orthogonal Explorer (XY / XZ / YZ)</h2>
                <span className="mono" style={{ fontSize: "0.78rem", color: "#14B8A6" }}>
                  Z = {activeSlice?.z ?? 0} / {currentMeta.shape_zyx[0] - 1}
                </span>
              </div>

              {zList.length > 1 && (
                <div style={{ display: "grid", gridTemplateColumns: "auto 1fr auto", gap: "0.65rem", alignItems: "center" }}>
                  <button
                    className={`btn ${isPlayingZ ? "btn-active" : ""}`}
                    style={{ padding: "0.38rem 0.7rem", fontSize: "0.76rem" }}
                    onClick={() => setIsPlayingZ((v) => !v)}
                  >
                    {isPlayingZ ? <><Pause size={13} /> Pause</> : <><Play size={13} /> Play Z</>}
                  </button>
                  <label style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                    Synchronized Z-Slice Crosshair ({zList.length} slices)
                    <input
                      type="range"
                      min={0}
                      max={zList.length - 1}
                      value={sliceIdx}
                      onChange={(e) => {
                        setIsPlayingZ(false);
                        setSliceIdx(parseInt(e.target.value, 10));
                      }}
                      style={{ width: "100%", marginTop: 4 }}
                    />
                  </label>
                  <button
                    className={`btn ${wipeEnabled ? "btn-active" : ""}`}
                    style={{ padding: "0.35rem 0.65rem", fontSize: "0.75rem" }}
                    onClick={() => setWipeEnabled((v) => !v)}
                  >
                    {wipeEnabled ? `Wipe Split (${wipePct}%)` : "Raw/Overlay Wipe"}
                  </button>
                </div>
              )}
              {wipeEnabled && (
                <label style={{ fontSize: "0.76rem", color: "#14B8A6" }}>
                  Curtain Wipe Position: Raw (Left) ↔ Segmentation Overlay (Right) — {wipePct}%
                  <input
                    type="range"
                    min={5}
                    max={95}
                    value={wipePct}
                    onChange={(e) => setWipePct(parseInt(e.target.value, 10))}
                    style={{ width: "100%", marginTop: 2 }}
                  />
                </label>
              )}

              {/* Large XY Plane (Left) + Stacked XZ & YZ Planes (Right) */}
              <div style={{ display: "grid", gridTemplateColumns: "1.65fr 1fr", gap: "0.65rem", alignItems: "start" }}>
                {activeSlice && (
                  <div style={{ position: "relative", width: "100%", aspectRatio: "1/1", background: "#0B0F19", borderRadius: 10, overflow: "hidden", border: "1px solid rgba(20, 184, 166,0.25)" }}>
                    {showRaw && (
                      <img
                        src={activeSlice.raw}
                        alt="XY Raw"
                        style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain" }}
                      />
                    )}
                    <div
                      style={{
                        position: "absolute",
                        inset: 0,
                        clipPath: wipeEnabled ? `inset(0 0 0 ${wipePct}%)` : undefined,
                      }}
                    >
                      {showMembraneOrGt && (activeSlice.membrane || activeSlice.gt) && (
                        <img
                          src={activeSlice.membrane || activeSlice.gt}
                          alt="Channel/GT"
                          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain", opacity: 0.6, mixBlendMode: "screen" }}
                        />
                      )}
                      {showLabels && (
                        <img
                          src={activeSlice.labels}
                          alt="XY Labels"
                          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain", opacity: labelOpacity, mixBlendMode: "screen" }}
                        />
                      )}
                      {showBoundary && activeSlice.bd && (
                        <img
                          src={activeSlice.bd}
                          alt="XY Boundary"
                          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain", opacity: boundaryOpacity, mixBlendMode: "screen" }}
                        />
                      )}
                      {showError && activeSlice.error && (
                        <img
                          src={activeSlice.error}
                          alt="XY Error"
                          style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain", opacity: 0.85 }}
                        />
                      )}
                    </div>
                    {wipeEnabled && (
                      <div
                        style={{
                          position: "absolute",
                          top: 0,
                          bottom: 0,
                          left: `${wipePct}%`,
                          width: 2,
                          background: "#14B8A6",
                          boxShadow: "0 0 8px #14B8A6",
                          pointerEvents: "none",
                        }}
                      />
                    )}
                    {selectedNucleus && (
                      <>
                        <div
                          style={{
                            position: "absolute",
                            left: 0,
                            right: 0,
                            top: `${(selectedNucleus.centroid_zyx[1] / currentMeta.shape_zyx[1]) * 100}%`,
                            height: 1,
                            background: "rgba(245, 158, 11, 0.75)",
                            pointerEvents: "none",
                          }}
                        />
                        <div
                          style={{
                            position: "absolute",
                            top: 0,
                            bottom: 0,
                            left: `${(selectedNucleus.centroid_zyx[2] / currentMeta.shape_zyx[2]) * 100}%`,
                            width: 1,
                            background: "rgba(245, 158, 11, 0.75)",
                            pointerEvents: "none",
                          }}
                        />
                      </>
                    )}
                    <span className="mono" style={{ position: "absolute", top: 8, left: 10, fontSize: "0.72rem", background: "rgba(11, 15, 25,0.8)", padding: "2px 7px", borderRadius: 4 }}>
                      XY Plane
                    </span>
                  </div>
                )}

                <div style={{ display: "grid", gap: "0.65rem" }}>
                  <div style={{ position: "relative", aspectRatio: "1/1", background: "#0B0F19", borderRadius: 10, overflow: "hidden", border: "1px solid rgba(255,255,255,0.12)" }}>
                    <img
                      src={showLabels ? currentMeta.xz_labels : currentMeta.xz_raw}
                      alt="XZ Plane"
                      style={{ width: "100%", height: "100%", objectFit: "contain" }}
                    />
                    <div style={{ position: "absolute", left: 0, right: 0, top: `${zPct}%`, height: 1.5, background: "#14B8A6", boxShadow: "0 0 6px #14B8A6" }} />
                    <span className="mono" style={{ position: "absolute", top: 6, left: 8, fontSize: "0.68rem", background: "rgba(11, 15, 25,0.8)", padding: "1px 5px", borderRadius: 3 }}>
                      XZ
                    </span>
                  </div>
                  <div style={{ position: "relative", aspectRatio: "1/1", background: "#0B0F19", borderRadius: 10, overflow: "hidden", border: "1px solid rgba(255,255,255,0.12)" }}>
                    <img
                      src={showLabels ? currentMeta.yz_labels : currentMeta.yz_raw}
                      alt="YZ Plane"
                      style={{ width: "100%", height: "100%", objectFit: "contain" }}
                    />
                    <div style={{ position: "absolute", left: 0, right: 0, top: `${zPct}%`, height: 1.5, background: "#14B8A6", boxShadow: "0 0 6px #14B8A6" }} />
                    <span className="mono" style={{ position: "absolute", top: 6, left: 8, fontSize: "0.68rem", background: "rgba(11, 15, 25,0.8)", padding: "1px 5px", borderRadius: 3 }}>
                      YZ
                    </span>
                  </div>
                </div>
              </div>

              {/* Compact Napari-Style Layer Toggles */}
              <div className="card" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))", gap: "0.55rem 1rem", fontSize: "0.8rem" }}>
                <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span>Raw Fluorescence</span>
                  <input type="checkbox" checked={showRaw} onChange={(e) => setShowRaw(e.target.checked)} />
                </label>
                {(activeSlice?.membrane || activeSlice?.gt) && (
                  <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span>{currentMeta.has_membrane_channel ? "Membrane Shell (Ch0)" : "Ground Truth"}</span>
                    <input
                      type="checkbox"
                      checked={showMembraneOrGt}
                      onChange={(e) => setShowMembraneOrGt(e.target.checked)}
                    />
                  </label>
                )}
                <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span>Labels ({Math.round(labelOpacity * 100)}%)</span>
                  <input type="checkbox" checked={showLabels} onChange={(e) => setShowLabels(e.target.checked)} />
                </label>
                {showLabels && (
                  <input
                    type="range"
                    min={0.1}
                    max={1}
                    step={0.05}
                    value={labelOpacity}
                    onChange={(e) => setLabelOpacity(parseFloat(e.target.value))}
                  />
                )}
                {activeSlice?.bd && (
                  <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span>Boundary (Amber)</span>
                    <input
                      type="checkbox"
                      checked={showBoundary}
                      onChange={(e) => setShowBoundary(e.target.checked)}
                    />
                  </label>
                )}
                {showBoundary && activeSlice?.bd && (
                  <input
                    type="range"
                    min={0.1}
                    max={1}
                    step={0.05}
                    value={boundaryOpacity}
                    onChange={(e) => setBoundaryOpacity(parseFloat(e.target.value))}
                  />
                )}
                {activeSlice?.error && (
                  <label style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span>Error Map</span>
                    <input
                      type="checkbox"
                      checked={showError}
                      onChange={(e) => setShowError(e.target.checked)}
                    />
                  </label>
                )}
              </div>
            </section>

            {/* RIGHT 50%: Hero 3D Interactive Scene */}
            <section className="panel" style={{ display: "grid", gap: "0.75rem", alignContent: "start" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
                <h2 style={{ fontSize: "1rem", fontWeight: 600 }}>
                  3D Instance Scene ({instances.length - effectiveHiddenIds.size} visible)
                </h2>
                <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
                  {(["instance", "glass", "volume"] as ColorMode3D[]).map((mode) => (
                    <button
                      key={mode}
                      className={`btn ${colorMode === mode ? "btn-active" : ""}`}
                      style={{ padding: "0.32rem 0.65rem", fontSize: "0.76rem" }}
                      onClick={() => setColorMode(mode)}
                    >
                      {mode === "instance" && "Individual Colors"}
                      {mode === "glass" && "Glass Shells"}
                      {mode === "volume" && "Color by Volume"}
                    </button>
                  ))}
                </div>
              </div>

              {/* Biological Phenotype & QC Filter Pills */}
              <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap", alignItems: "center" }}>
                <button
                  className={`btn ${filterMode === "all" ? "btn-active" : ""}`}
                  style={{ padding: "0.25rem 0.55rem", fontSize: "0.74rem" }}
                  onClick={() => setFilterMode("all")}
                >
                  All Nuclei
                </button>
                <button
                  className={`btn ${filterMode === "mitotic" ? "btn-active" : ""}`}
                  style={{ padding: "0.25rem 0.55rem", fontSize: "0.74rem" }}
                  onClick={() => setFilterMode("mitotic")}
                >
                  Mitotic / Condensed
                </button>
                <button
                  className={`btn ${filterMode === "low_conf" ? "btn-active" : ""}`}
                  style={{ padding: "0.25rem 0.55rem", fontSize: "0.74rem" }}
                  onClick={() => setFilterMode("low_conf")}
                >
                  Low Conf (&lt;0.85)
                </button>
                <button
                  className={`btn ${showPackingLinks ? "btn-active" : ""}`}
                  style={{ padding: "0.25rem 0.55rem", fontSize: "0.74rem" }}
                  onClick={() => setShowPackingLinks((v) => !v)}
                >
                  Packing Links (3D)
                </button>
              </div>

              <Nucleus3DViewer
                instances={instances}
                hiddenIds={effectiveHiddenIds}
                selectedId={selectedId}
                onSelectInstance={handleSelectNucleus}
                colorMode={colorMode}
                opacity={opacity}
                pointSize={pointSize}
                showPackingLinks={showPackingLinks}
              />

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", fontSize: "0.8rem", color: "var(--text-muted)" }}>
                <span>Click any nucleus in 3D to inspect · Drag to rotate · Scroll to zoom</span>
                <div style={{ display: "flex", gap: "0.85rem" }}>
                  <label>
                    Opacity ({opacity.toFixed(2)}){" "}
                    <input
                      type="range"
                      min={0.2}
                      max={1}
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
                      max={0.075}
                      step={0.005}
                      value={pointSize}
                      onChange={(e) => setPointSize(parseFloat(e.target.value))}
                    />
                  </label>
                </div>
              </div>
            </section>
          </div>

          {/* BOTTOM FULL-WIDTH: Selected Nucleus Inspector & Instance Grid */}
          <section className="panel" style={{ display: "grid", gap: "0.75rem" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h2 style={{ fontSize: "0.95rem", fontWeight: 600 }}>Nucleus Inspector &amp; Instance List</h2>
              <button
                className="btn"
                style={{ padding: "0.25rem 0.55rem", fontSize: "0.74rem" }}
                onClick={() => {
                  handleSelectNucleus(null);
                  setHiddenIds(new Set());
                  setFilterMode("all");
                }}
              >
                Reset Selection
              </button>
            </div>

            {selectedNucleus ? (
              <div className="card" style={{ borderColor: "#14B8A6", display: "grid", gap: "0.4rem", fontSize: "0.8rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span className="mono" style={{ fontWeight: 700, color: "#14B8A6", fontSize: "0.92rem" }}>
                    Nucleus #{String(selectedNucleus.label_id).padStart(3, "0")}
                  </span>
                  <span className="mono" style={{ fontSize: "0.72rem", color: "#F59E0B" }}>
                    Conf: {selectedNucleus.boundary_confidence ?? 0.92}
                  </span>
                </div>
                <div className="mono" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: "0.45rem", fontSize: "0.78rem" }}>
                  <div>Volume: <b>{selectedNucleus.volume_um3.toFixed(1)} µm³</b></div>
                  <div>Sphericity: <b>{selectedNucleus.sphericity ?? "—"}</b></div>
                  <div>NN Dist: <b>{selectedNucleus.nearest_neighbor_um ?? selectedNucleus.nn_distance_um ?? "—"} µm</b></div>
                  <div>Solidity: <b>{selectedNucleus.solidity}</b></div>
                  <div>Extent: <b>{selectedNucleus.extent}</b></div>
                  {selectedNucleus.cell_cycle_state && (
                    <div>State: <b style={{ color: "#F59E0B" }}>{selectedNucleus.cell_cycle_state}</b></div>
                  )}
                  {selectedNucleus.nc_ratio !== undefined && selectedNucleus.nc_ratio !== null && (
                    <div>N/C Ratio: <b style={{ color: "#14B8A6" }}>{selectedNucleus.nc_ratio}</b></div>
                  )}
                </div>
                <div className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                  Centroid (Z,Y,X): {selectedNucleus.centroid_zyx.join(", ")}
                </div>
              </div>
            ) : (
              <div className="card" style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                <Sparkles size={14} style={{ display: "inline", marginRight: 6, color: "#F59E0B" }} />
                Click any nucleus in the 3D scene or list below to inspect its 3D morphology.
              </div>
            )}

            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(175px, 1fr))", gap: "0.45rem", maxHeight: 240, overflowY: "auto" }}>
              {instances.slice(0, 60).map((inst) => {
                const isHidden = hiddenIds.has(inst.label_id);
                const isSel = selectedId === inst.label_id;
                return (
                  <div
                    key={inst.label_id}
                    className="card"
                    style={{
                      padding: "0.42rem 0.55rem",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      borderColor: isSel ? "#14B8A6" : undefined,
                      opacity: isHidden ? 0.45 : 1,
                      cursor: "pointer",
                    }}
                    onClick={() => handleSelectNucleus(isSel ? null : inst.label_id)}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
                      <span
                        style={{
                          width: 9,
                          height: 9,
                          borderRadius: "50%",
                          background: `rgb(${inst.color_rgb.join(",")})`,
                        }}
                      />
                      <span className="mono" style={{ fontSize: "0.78rem" }}>
                        #{String(inst.label_id).padStart(3, "0")}
                      </span>
                      <span style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                        {inst.volume_um3.toFixed(1)} µm³
                      </span>
                    </div>
                    <button
                      className="btn"
                      style={{ padding: "0.18rem 0.35rem" }}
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
          </section>
        </div>
      )}

      {/* TAB 2: NISNet3D SIDE-BY-SIDE METHOD COMPARISON */}
      {activeTab === "comparison" && data.benchmark_volume.comparison_slices && (
        <div className="panel">
          <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.35rem" }}>
            Touching-Nuclei Separation Comparison (Identical Mid-Z Slice)
          </h2>
          <p style={{ fontSize: "0.84rem", color: "var(--text-muted)", marginBottom: "1rem" }}>
            Comparing Ground Truth against Classical Watershed, MONAI SegResNet3D (SlidingWindowInferer), Compact ResUNet3D + Distance WS, Boundary-Aware ResUNet3D, and Gradient-Flow Grouping.
          </p>
          <div className="grid-3">
            {[
              { label: "Ground Truth Instances", src: data.benchmark_volume.comparison_slices.xy_gt },
              { label: "Classical Otsu + Watershed", src: data.benchmark_volume.comparison_slices.xy_classical },
              { label: "MONAI SegResNet3D (SlidingWindow)", src: data.benchmark_volume.comparison_slices.xy_monai },
              { label: "Compact ResUNet3D + Distance WS", src: data.benchmark_volume.comparison_slices.xy_dist_ws },
              { label: "Multi-Task Boundary-Aware ResUNet3D", src: data.benchmark_volume.comparison_slices.xy_boundary_ws },
              { label: "3D Gradient Field (RGB)", src: data.benchmark_volume.comparison_slices.xy_grad_field },
            ].map((item) => (
              <div className="card" key={item.label}>
                <div style={{ fontSize: "0.8rem", fontWeight: 600, marginBottom: "0.45rem" }}>{item.label}</div>
                <img src={item.src} alt={item.label} className="slice-img" />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* TAB 3: BENCHMARK & LOW-SNR STRESS TEST */}
      {activeTab === "benchmark" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="panel" style={{ overflowX: "auto" }}>
            <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.35rem" }}>
              3D Instance Segmentation Benchmark ({data.hardware.gpu}, FP16 AMP)
            </h2>
            <table>
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Dice</th>
                  <th>AJI</th>
                  <th>PQ</th>
                  <th>CTC SEG</th>
                  <th>CTC DET</th>
                  <th>Detected / GT</th>
                  <th>Latency (ms)</th>
                  <th>Peak VRAM (MB)</th>
                  <th>Params</th>
                </tr>
              </thead>
              <tbody className="mono">
                {data.benchmarks.map((row) => {
                  const isWinner =
                    row.method.includes("Boundary-Aware") ||
                    row.method.includes("Gradient-Flow");
                  return (
                  <tr key={row.method} className={isWinner ? "row-winner" : undefined}>
                    <td style={{ fontFamily: "inherit", fontWeight: 600 }}>{row.method}</td>
                    <td style={{ color: "#14B8A6" }}>{row.dice.toFixed(4)}</td>
                    <td style={{ color: "#F59E0B" }}>{row.aji.toFixed(4)}</td>
                    <td style={{ color: "#14B8A6" }}>{row.pq.toFixed(4)}</td>
                    <td style={{ color: "#14B8A6" }}>{row.ctc_seg !== undefined ? row.ctc_seg.toFixed(4) : "—"}</td>
                    <td style={{ color: "#14B8A6" }}>{row.ctc_det !== undefined ? row.ctc_det.toFixed(4) : "—"}</td>
                    <td>{row.detected_nuclei} / {row.gt_nuclei}</td>
                    <td>{row.latency_ms}</td>
                    <td>{row.peak_vram_mb}</td>
                    <td>{row.params.toLocaleString()}</td>
                  </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {data.tracking_3dt && (
            <div id="tracking-section" className="panel" style={{ overflowX: "auto" }}>
              <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.35rem" }}>
                3D+T Time-Lapse Tracking &amp; Mitosis Detection ({data.tracking_3dt.frames} Frames, {data.tracking_3dt.num_tracks} Tracks)
              </h2>
              <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginBottom: "0.75rem" }}>
                Hungarian 3D centroid + IoU matching across t → t+1 with automatic 1 → 2 mitotic split detection.
              </p>
              <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
                {data.tracking_3dt.mitosis_events.map((m, idx) => (
                  <div className="card mono" key={idx} style={{ borderColor: "#F59E0B", fontSize: "0.8rem" }}>
                    <b style={{ color: "#F59E0B" }}>Mitosis Detected (t={m.frame_t} → t={m.frame_t + 1}):</b>{" "}
                    Parent #{m.parent_label} (Track {m.parent_track_id}) → Daughters #{m.daughter_labels.join(" & #")}
                  </div>
                ))}
              </div>
              <table>
                <thead>
                  <tr>
                    <th>Frame (t → t+1)</th>
                    <th>Track ID</th>
                    <th>Parent → Child</th>
                    <th>Displacement (µm)</th>
                    <th>3D IoU</th>
                  </tr>
                </thead>
                <tbody className="mono">
                  {data.tracking_3dt.links.map((l, idx) => (
                    <tr key={idx}>
                      <td>t={l.frame_t} → {l.frame_t + 1}</td>
                      <td>Track #{l.track_id}</td>
                      <td>#{l.parent_label} → #{l.child_label}</td>
                      <td style={{ color: "#14B8A6" }}>{l.displacement_um} µm</td>
                      <td style={{ color: "#14B8A6" }}>{l.iou}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {data.stress_tests && data.stress_test_slices && (
            <div id="stress-test-section" className="panel" style={{ display: "grid", gap: "0.9rem" }}>
              <div>
                <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.25rem" }}>
                  Live-Imaging Stress Test: Low-Phototoxicity (Low-SNR) &amp; 2× Z-Anisotropy
                </h2>
                <p style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                  Evaluated under reduced laser power (Poisson-Gaussian noise σ=0.14) and coarser Z-stepping (dz = 4.0 µm).
                </p>
              </div>
              <div className="grid-4">
                {[
                  { title: "Low-SNR Raw (σ=0.14)", src: data.stress_test_slices.xy_low_snr_raw },
                  { title: "Classical Watershed", src: data.stress_test_slices.xy_low_snr_classical },
                  { title: "MONAI SegResNet3D", src: data.stress_test_slices.xy_low_snr_monai },
                  { title: "Boundary-Aware ResUNet3D", src: data.stress_test_slices.xy_low_snr_resunet },
                ].map((c) => (
                  <div className="card" key={c.title} style={{ padding: "0.55rem" }}>
                    <div style={{ fontSize: "0.76rem", fontWeight: 600, marginBottom: "0.35rem" }}>{c.title}</div>
                    <img src={c.src} alt={c.title} className="slice-img" />
                  </div>
                ))}
              </div>
              <div style={{ overflowX: "auto" }}>
                <table>
                  <thead>
                    <tr>
                      <th>Condition</th>
                      <th>Method</th>
                      <th>Dice</th>
                      <th>AJI</th>
                      <th>PQ</th>
                      <th>F1</th>
                      <th>Detected / GT</th>
                    </tr>
                  </thead>
                  <tbody className="mono">
                    {data.stress_tests.map((row, idx) => {
                      const isWinner = row.method.includes("ResUNet3D");
                      return (
                      <tr key={idx} className={isWinner ? "row-winner" : undefined}>
                        <td style={{ fontFamily: "inherit" }}>{row.condition}</td>
                        <td style={{ fontFamily: "inherit", fontWeight: 600 }}>{row.method}</td>
                        <td style={{ color: "#14B8A6" }}>{row.dice.toFixed(4)}</td>
                        <td style={{ color: "#F59E0B" }}>{row.aji.toFixed(4)}</td>
                        <td style={{ color: "#14B8A6" }}>{row.pq.toFixed(4)}</td>
                        <td>{row.f1.toFixed(4)}</td>
                        <td>{row.detected_nuclei} / {row.gt_nuclei}</td>
                      </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {data.low_snr_stress_test && (
            <div className="panel" style={{ overflowX: "auto" }}>
              <h2 style={{ fontSize: "1rem", fontWeight: 600, marginBottom: "0.35rem" }}>
                Low-Phototoxicity / Low-SNR Live-Cell Stress Test
              </h2>
              <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginBottom: "0.75rem" }}>
                Evaluated under heavy Poisson-Gaussian noise simulating low-laser-power live-cell fluorescence microscopy.
              </p>
              <table>
                <thead>
                  <tr>
                    <th>Method</th>
                    <th>Dice (Low SNR)</th>
                    <th>AJI (Low SNR)</th>
                    <th>PQ (Low SNR)</th>
                    <th>Detected Nuclei</th>
                  </tr>
                </thead>
                <tbody className="mono">
                  {data.low_snr_stress_test.map((row) => {
                    const isWinner = row.method.includes("ResUNet3D");
                    return (
                    <tr key={row.method} className={isWinner ? "row-winner" : undefined}>
                      <td style={{ fontFamily: "inherit", fontWeight: 600 }}>{row.method}</td>
                      <td style={{ color: "#14B8A6" }}>{row.dice.toFixed(4)}</td>
                      <td style={{ color: "#F59E0B" }}>{row.aji.toFixed(4)}</td>
                      <td style={{ color: "#14B8A6" }}>{row.pq.toFixed(4)}</td>
                      <td>{row.detected_nuclei}</td>
                    </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
      </main>
    </div>
  );
}
