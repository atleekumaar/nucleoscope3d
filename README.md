# NucleoScope3D

**Resource-Efficient 3D Nuclear Instance Segmentation, 3D+T Mitosis Tracking & Quantitative Microscopy Workstation**

[![Live Demo](https://img.shields.io/badge/Live%203D%20Workstation-nucleoscope3d.vercel.app-14B8A6?style=flat-square&logo=vercel)](https://nucleoscope3d.vercel.app)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Model%20Weights-F59E0B?style=flat-square&logo=huggingface)](https://huggingface.co/atul-shukla2072/nucleoscope3d)
[![Kaggle GPU](https://img.shields.io/badge/Kaggle-GPU%20Benchmark-20BEFF?style=flat-square&logo=kaggle)](https://www.kaggle.com/code/atulshukla2072/nucleoscope3d-vbc-gpu-benchmark)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?style=flat-square)](https://www.python.org/)
[![PyTorch + MONAI](https://img.shields.io/badge/PyTorch%202.6-MONAI%201.4-ee4c2c?style=flat-square)](https://monai.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

- **Live WebGL 3D Workstation (Permanent Production URL):** https://nucleoscope3d.vercel.app
- **Pretrained Weights & Benchmark Card:** https://huggingface.co/atul-shukla2072/nucleoscope3d
- **Kaggle GPU Benchmark Kernel:** https://www.kaggle.com/code/atulshukla2072/nucleoscope3d-vbc-gpu-benchmark

---

## 1. Scientific Need & Motivation

Modern 3D fluorescence microscopy (confocal, spinning-disk, light-sheet) produces volumetric Z-stacks with four core computational bottlenecks:
1. **Touching & Densely Packed Nuclei:** Semantic foreground segmentation (`Dice = 1.0`) still merges adjacent nuclei into a single object. Resolving individual instances requires **object-boundary** or **3D centroid-gradient** representations.
2. **Anisotropic Z-Spacing (`dz > dx, dy`):** Axial resolution is often 2–6× coarser than lateral resolution; pipelines must preserve physical voxel calibration (`µm`) in distance transforms and morphometrics.
3. **Low-Phototoxicity / Low-SNR Live-Cell Imaging:** Minimizing laser power to keep cells viable introduces heavy Poisson-Gaussian noise where classical thresholding collapses.
4. **Hardware Efficiency (6 GB VRAM):** Research workstations and laptop GPUs require FP16 mixed precision, small-patch sliding-window inference, and compact multi-task architectures.

- **Primary Reference:** [Segovia-lab/NucVerse3D](https://github.com/Segovia-lab/NucVerse3D) (*Scientific Reports*, 2026, [doi:10.1038/s41598-026-51994-x](https://doi.org/10.1038/s41598-026-51994-x), MIT License).
- **Independent Implementation:** Built from scratch in **PyTorch 2.6 + MONAI 1.4** (`ResUNet3D` + `SegResNet3D`), adding boundary-aware 3D watershed, 3D+T mitosis tracking, cell-cycle phenotyping, OME-TIFF/Fiji/Napari interoperability, and an interactive **Next.js + Three.js** 3D Research Viewer. See [docs/RESEARCH_AUDIT.md](docs/RESEARCH_AUDIT.md) and [REFERENCES.md](REFERENCES.md).

---

## 2. How It Works (Architecture & Pipeline)

```text
3D Fluorescence TIFF / OME-TIFF (Z, Y, X)
   │
   ▼  [src/data/: Physical Spacing (µm) + Percentile Norm + Overlapping Patches (16×96×96)]
ResUNet3D (PyTorch FP16 AMP, channels [8,16,32,64], 3D Attention Gates)  |  MONAI SegResNet3D
   ├──► Foreground Head (1 ch) ──┐
   ├──► Boundary Head   (1 ch) ──┼──► 3D Instance Reconstruction (src/postprocessing/)
   └──► Gradient Field  (3 ch) ──┘      • Distance-Transform 3D Watershed (anisotropic EDT)
                                        • Boundary-Aware 3D Watershed
                                        • 3D Gradient-Flow Voxel Grouping
   │
   ▼  [src/tracking/ & src/evaluation/]
   • 3D+T Hungarian Tracking & 1 → 2 Mitosis Split Detection
   • Biological Phenotyping (interphase vs. mitotic_condensed, N/C ratio, nn_distance_um)
   • Official CTC SEG / DET, AJI, Panoptic Quality (PQ), Dice, IoU
   • OME-TIFF (PhysicalSizeZ/Y/X) + Fiji ROI CSV + Napari Launcher + Vercel 3D Workstation
```

---

## 3. Visual Results Gallery (Real Pipeline Outputs)

### A. Real 3D Confocal Dual-Channel (`skimage.data.cells3d`, `60×256×256`, `0.29×0.26×0.26 µm`)
| XY Raw Nuclei (Ch1, Z=25) | XY Membrane Shell (Ch0) | Predicted Boundary (Amber) | XY 3D Instance Labels |
| :---: | :---: | :---: | :---: |
| ![Raw Nuclei](app/public/data/cells3d/slices/xy_raw_z25.png) | ![Membrane](app/public/data/cells3d/slices/xy_membrane_z25.png) | ![Boundary](app/public/data/cells3d/slices/xy_bd_z25.png) | ![Instances](app/public/data/cells3d/slices/xy_labels_z25.png) |

| XZ Orthogonal Instances | YZ Orthogonal Instances |
| :---: | :---: |
| ![XZ Labels](app/public/data/cells3d/slices/xz_labels.png) | ![YZ Labels](app/public/data/cells3d/slices/yz_labels.png) |

### B. Touching-Nuclei Method Comparison (`32×128×128`, Mid-Z Slice)
| Ground Truth | Classical Otsu + WS | MONAI SegResNet3D | Boundary-Aware ResUNet3D | 3D Gradient Field (RGB) | Error Map (TP/FP/FN) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ![GT](app/public/data/benchmark/slices/xy_gt_z17.png) | ![Classical](app/public/data/benchmark/slices/xy_classical.png) | ![MONAI](app/public/data/benchmark/slices/xy_monai.png) | ![Boundary](app/public/data/benchmark/slices/xy_boundary_ws.png) | ![Gradient](app/public/data/benchmark/slices/xy_grad_field.png) | ![Error](app/public/data/benchmark/slices/xy_error_z17.png) |

### C. Low-Phototoxicity / Low-SNR Live-Cell Stress Test (`σ = 0.14`)
| Low-SNR Raw | Classical Watershed | MONAI SegResNet3D | Boundary-Aware ResUNet3D |
| :---: | :---: | :---: | :---: |
| ![LowSNR Raw](app/public/data/benchmark/slices/xy_low_snr_raw.png) | ![LowSNR Classical](app/public/data/benchmark/slices/xy_low_snr_classical.png) | ![LowSNR MONAI](app/public/data/benchmark/slices/xy_low_snr_monai.png) | ![LowSNR ResUNet](app/public/data/benchmark/slices/xy_low_snr_resunet.png) |

### D. Real *C. elegans* 516-Nucleus Reference (`140×140×994`)
| Foreground Binary (Z=61) | Segmented 3D Instances (Z=61) |
| :---: | :---: |
| ![C. elegans Binary](app/public/data/celegans/slices/xy_binary_z61.png) | ![C. elegans Labels](app/public/data/celegans/slices/xy_labels_z61.png) |

---

## 4. Quantitative Performance & Stress-Test Benchmarks

### 4.1 Held-Out 3D Touching-Nuclei Benchmark (FP16 AMP, RTX 4050 6 GB)
| Method | Dice | AJI | PQ | F1 | CTC SEG | CTC DET | Detected / GT | Latency (ms) | Peak VRAM | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical Otsu + Watershed | 1.0000 | 0.6619 | 0.7000 | 0.8000 | 0.7223 | 0.8800 | 11 / 14 | 3655.9 | 0.00 MB | 0 |
| MONAI SegResNet3D (`SlidingWindowInferer`) | 0.9988 | 0.6170 | 0.5955 | 0.7200 | 0.6315 | 0.8000 | 11 / 14 | 9469.2 | 50.80 MB | 1,176,186 |
| Compact ResUNet3D + Distance WS | 1.0000 | 0.6617 | 0.6998 | 0.8000 | 0.7221 | 0.8800 | 11 / 14 | 7734.9 | 44.12 MB | 357,956 |
| **Multi-Task Boundary-Aware ResUNet3D** | **1.0000** | **0.7475** | 0.7376 | 0.8148 | **0.7840** | 0.8889 | **13 / 14** | 9524.7 | **44.12 MB** | **357,956** |
| **ResUNet3D + Gradient-Flow Grouping** | 0.9992 | 0.7401 | **0.7566** | **0.8462** | 0.7760 | **0.9231** | 12 / 14 | **6437.2** | **44.12 MB** | **357,956** |

### 4.2 Live-Imaging Stress Tests (Low-SNR & 2× Z-Anisotropy)
| Condition | Method | Dice | AJI | PQ | F1 | Detected / GT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| High-SNR (`1× Z`, Baseline) | Boundary-Aware `ResUNet3D` | 1.0000 | 0.7475 | 0.7376 | 0.8148 | 13 / 14 |
| **Low-SNR (`σ = 0.14`)** | Classical Otsu + Watershed | 0.9932 | 0.6969 | 0.7144 | 0.8462 | 12 / 14 |
| **Low-SNR (`σ = 0.14`)** | MONAI `SegResNet3D` | 0.9871 | 0.3401 | 0.2350 | 0.2727 | 8 / 14 |
| **Low-SNR (`σ = 0.14`)** | **Boundary-Aware `ResUNet3D`** | **0.9958** | **0.7315** | **0.7261** | 0.8148 | **13 / 14** |

| **Anisotropic (`2× Z-Downsampled`)** | Classical Otsu + Watershed | 1.0000 | 0.6363 | 0.7082 | 0.8800 | 11 / 14 |
| **Anisotropic (`2× Z-Downsampled`)** | MONAI `SegResNet3D` | 0.9990 | 0.4695 | 0.5985 | 0.7500 | 10 / 14 |
| **Anisotropic (`2× Z-Downsampled`)** | **Boundary-Aware `ResUNet3D`** | **1.0000** | **0.7070** | **0.7323** | **0.8889** | **13 / 14** |

### 4.3 NucVerse3D vs. NucleoScope3D (Architecture & Resource Comparison)
| Feature | NucVerse3D (Primary Reference) | NucleoScope3D (This Implementation) |
| :--- | :--- | :--- |
| **Framework & Precision** | TensorFlow 2.16.2 (Keras, Linux/WSL2) | PyTorch 2.6 + MONAI 1.4 (Native Windows + FP16 AMP) |
| **Backbone & Size** | 3D Attention ResUNet (`[32,64,128,256,512]`, ~486 MB) | Compact 3D Residual Attention U-Net (`[8,16,32,64]`, `357.9K` params) |
| **Patch Size & Peak VRAM** | `(64, 128, 128)`, batch 2 | `(16, 96, 96)`, batch 1 (`44.12 MB` infer / `66.18 MB` train) |
| **Instance Reconstruction** | 3D Gradient-Descent Voxel Grouping | Boundary-Aware 3D Watershed, Distance WS, & Gradient-Flow |
| **Downstream & Viewer** | Static TIFF outputs (`_binary.tif`, `_labels.tif`) | 3D+T Mitosis Tracking, N/C Ratio, OME-TIFF/Fiji/Napari, Vercel 3D UI |

### 4.4 Real Public 3D GT Validation (Kaggle GPU Kernel)
- **Script & Kernel:** [kaggle/real_3d_benchmark.py](kaggle/real_3d_benchmark.py) · [Kaggle Kernel (`nucleoscope3d-real-3d-gt-validation`)](https://www.kaggle.com/code/atulshukla2072/nucleoscope3d-real-3d-gt-validation)
- **Protocol:** Downloads `1_c_elegans_nuclei` (`doi:10.5281/zenodo.18517324`) directly on Kaggle Cloud GPU, trains `ResUNet3D` and `MonaiSegResNet3D` (FP16 AMP), and evaluates `Dice`, `AJI`, `PQ`, and `CTC SEG` against manual 3D ground-truth masks alongside `Classical Otsu + Watershed`.
- **Pull Results Once Complete:**
  ```powershell
  kaggle kernels status atulshukla2072/nucleoscope3d-real-3d-gt-validation
  kaggle kernels output atulshukla2072/nucleoscope3d-real-3d-gt-validation -p experiments/kaggle_real_3d
  ```

### 4.5 Runtime, FP32 vs. FP16 Profiling & Test Verification
| Precision (`ResUNet3D`, `(1,1,16,96,96)`) | Latency / Patch (ms) | Peak Allocated VRAM (MB) | Observation |
| :--- | :---: | :---: | :--- |
| **FP32** | **28.45** | 49.73 | Fastest per-patch execution on compact `[8,16,32,64]` convs |
| **FP16 AMP** | 108.18 | **25.85** | **48.0% lower peak VRAM**, maximizing headroom on 6 GB GPUs |

### 4.6 Datasets Summary
| Dataset | Modality / Type | Shape `(Z,Y,X)` | Spacing `(µm)` | Nuclei |
| :--- | :--- | :---: | :---: | :---: |
| **`skimage.data.cells3d`** | Dual-Channel 3D Confocal (Membrane + Nuclei) | `60 × 256 × 256` (×2) | `0.29 × 0.26 × 0.26` | `179` |
| ***C. elegans* (`eft3RW10035L1_0125071`)** | 3D Fluorescence Reference (Zenodo `18517324`) | `140 × 140 × 994` | `1.0 × 1.0 × 1.0` | `516` |
| **Touching-Nuclei Benchmark** | Controlled Anisotropic 3D Fluorescence | `32 × 128 × 128` | `2.0 × 0.5 × 0.5` | `14` GT |

- **Training Peak VRAM (`ResUNet3D`, FP16 AMP, `(1, 1, 16, 96, 96)`):** `66.18 MB`
- **Sliding-Window Inference Peak VRAM:** `44.12 MB` (`ResUNet3D`), `50.80 MB` (`MonaiSegResNet3D`)
- **Automated Test Suite (`pytest -v`):** **`13 / 13 passed`** (covering data loading, spacing, leakage-free splits, FP16 network/VRAM, smoke training, sliding-window inference, watershed/gradient-flow, 3D+T mitosis tracking, phenotyping, OME-TIFF, and CTC `SEG`/`DET`)
- **Web Workstation Latency (Next.js Production Server):** `/` (`775 ms`), `/api/status` (`623 ms`), `/data/benchmark_results.json` (`80 ms`), `/data/cells3d/instances_3d.json` (`78 ms`, `608 KB`), `/data/celegans/instances_3d.json` (`226 ms`, `2.17 MB`).
- **Full Technical & Mathematical Reference:** See [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) and [docs/REPRODUCTION_REPORT.md](docs/REPRODUCTION_REPORT.md).

> *Scientific Transparency Note:* `cells3d` and *C. elegans* are real 3D fluorescence volumes; the touching-nuclei, CTC `SEG`/`DET`, Low-SNR stress-test, and 4-frame 3D+T mitosis sequence are controlled synthetic evaluations used to benchmark instance separation and tracking behavior.

---

## 5. Quantitative Biology & Interoperability Features

- **3D+T Time-Lapse Tracking & Mitosis Detection (`src/tracking/tracker_3d.py`):** Hungarian matching (`scipy.optimize.linear_sum_assignment`) on 3D physical centroids (µm) + 3D IoU across `t → t+1`, automatically flagging `1 → 2` mitotic splits.
- **Nuclear Phenotyping (`src/evaluation/phenotyping.py`):** Classifies `interphase` vs. `mitotic_condensed` nuclei using physical `volume_um3`, `solidity`, and chromatin `condensation_index`, and computes **Nucleus-to-Cell (`N/C`) ratio** on dual-channel stacks (`cells3d`).
- **Bio-Formats / Fiji / Napari Interop (`src/data/export_bioformats.py`, `scripts/launch_napari.py`):** Exports `uint16` OME-TIFFs with `PhysicalSizeZ/Y/X` (`µm`), Fiji/ImageJ ROI CSV (`cells3d_fiji_rois.csv`), and provides a 3D+T `napari` launcher.
- **Interactive WebGL Workstation (`https://nucleoscope3d.vercel.app`):**
  - 50/50 full-screen **Orthogonal Explorer (XY/XZ/YZ)** + **Three.js 3D Instance Scene** (`680px` viewport, Clinical Slate & Teal `#0B0F19` / `#131A2A` / `#14B8A6` / `#F59E0B`)
  - **Bidirectional 3D ↔ 2D Crosshair Sync**, **Raw/Overlay Curtain Wipe Slider**, **Napari-style Layer Toggles**, **Glass Shells & Color-by-Volume**, **Mitotic / Low-Confidence Filters**, and **3D Nearest-Neighbor Packing Links**.

---

## 6. Installation & Quickstart

```powershell
# 1. Python backend & unit tests
pip install -r requirements.txt
pytest -v

# 2. Run benchmark & export visual/3D assets (or run on Kaggle GPU)
$env:PYTHONPATH="."; python -u scripts/run_benchmark_and_export.py
$env:PYTHONPATH="."; python -u scripts/export_vbc_data.py

# 3. Local Next.js 3D Workstation
cd app && npm install && npm run dev
```

---

## 7. Citation
```bibtex
@article{vergara2026nucverse3d,
  title={NucVerse3D: generalizable 3D nuclear instance segmentation across heterogeneous microscopy modalities},
  author={Vergara, J. and Perez-Gallardo, R. and Velasco, M. and others},
  journal={Scientific Reports},
  year={2026},
  doi={10.1038/s41598-026-51994-x}
}
```
