# Systematic Technical & Scientific Documentation: Resource-Efficient 3D Nuclear Instance Segmentation, 3D+T Mitosis Tracking & Quantitative Microscopy (`NucleoScope3D`)

- **Primary Research Initiative:** Computational Microscopy, Resource-Efficient 3D Deep Learning & Quantitative Morphometrics
- **Primary Prior Reference:** Vergara et al., *NucVerse3D: generalizable 3D nuclear instance segmentation across heterogeneous microscopy modalities*, *Scientific Reports* (2026), DOI: `10.1038/s41598-026-51994-x` ([Segovia-lab/NucVerse3D](https://github.com/Segovia-lab/NucVerse3D), MIT License)
- **Datasets & Reference Volumes:**
  - Dual-Channel 3D Confocal (`skimage.data.cells3d`: `60×2×256×256`, `0.29×0.26×0.26 µm`, `179` nuclei)
  - *C. elegans* 3D Reference (`eft3RW10035L1_0125071`: `140×140×994`, `516` nuclei, Zenodo DOI `10.5281/zenodo.18517324`)
  - Anisotropic 3D Touching-Nuclei Benchmark (`32×128×128`, `2.0×0.5×0.5 µm`, `14` touching ground-truth nuclei)
- **Live WebGL Workstation:** https://nucleoscope3d.vercel.app
- **Model Weights & Card:** https://huggingface.co/atul-shukla2072/nucleoscope3d
- **Kaggle GPU Benchmark & Real 3D GT Kernel:** https://www.kaggle.com/code/atulshukla2072/nucleoscope3d-vbc-gpu-benchmark · https://www.kaggle.com/code/atulshukla2072/nucleoscope3d-real-3d-gt-validation
- **Repository:** https://github.com/atleekumaar/nucleoscope3d

---

## 1. Executive Summary & Scientific Rationale

### 1.1 Biological & Microscopy Background
Modern 3D fluorescence microscopy (confocal, spinning-disk, two-photon, and light-sheet microscopy) generates large volumetric Z-stacks across developmental biology, cell-cycle research, and quantitative tissue phenotyping. Extracting quantitative single-cell biology—such as nuclear volume distributions, mitotic condensation states, spatial packing density, and cell-lineage trajectories—requires **3D instance segmentation**: assigning a distinct integer label to every individual nucleus, even when nuclei are tightly packed or physically touching.

### 1.2 The Computational & Imaging Dilemma
Deploying 3D deep learning models in wet-lab and core-facility workflows faces four interconnected bottlenecks:
1. **Touching Nuclei Merging:** Binary semantic segmentation (`Dice = 1.0`) fails to separate adjacent nuclei into distinct objects. Resolving touching instances requires **object-boundary** or **3D centroid-gradient** representations.
2. **Anisotropic Axial Resolution ($dz > dx, dy$):** Live-cell 3D Z-stacks are frequently acquired with coarser axial step sizes (e.g., `2.0 × 0.5 × 0.5 µm`) to preserve temporal resolution. Algorithms that ignore physical voxel calibration distort Euclidean distance transforms and morphological descriptors.
3. **Low-Phototoxicity / Low-SNR Acquisition:** Reducing laser power to keep cells viable introduces substantial Poisson-Gaussian shot/readout noise, causing classical intensity-thresholding pipelines (e.g., Otsu + Watershed) to over-segment or fragment.
4. **Hardware Constraints (6 GB VRAM):** Standard 3D U-Net / Attention ResUNet models (such as NucVerse3D's ~486 MB weights with `[32, 64, 128, 256, 512]` channels and `(64, 128, 128)` patches) exceed typical 6 GB laptop GPU memory budgets during training and require Linux/WSL2 for TensorFlow GPU.

### 1.3 Core Research Objectives
NucleoScope3D provides an independent, reproducible PyTorch 2.6 + MONAI 1.4 implementation designed to answer three core engineering and bio-imaging questions:
1. **Compact Multi-Task Precision vs. Classical & MONAI Baselines:** Can a lightweight `[8, 16, 32, 64]` 3D Residual Attention U-Net (`357,956` parameters) with explicit foreground, boundary, and 3D gradient heads outperform Classical Otsu + Watershed and a heavier `MONAI SegResNet3D` (`1,176,186` parameters) on touching-nuclei separation (`AJI`, `PQ`, `CTC SEG`, `CTC DET`) while staying under `70 MB` peak VRAM?
2. **Live-Imaging Robustness:** How do deep multi-task boundary representations degrade compared to classical thresholding under **low-SNR phototoxicity noise ($\sigma = 0.14$)** and **2× Z-downsampled anisotropy ($dz = 4.0\ \mu\text{m}$)**?
3. **End-to-End Quantitative Interoperability:** Can segmented 3D instances be seamlessly coupled to 3D+T mitosis tracking, biological phenotyping (`Sphericity`, `NND`, `N/C Ratio`), OME-TIFF/Fiji/Napari exports, and a zero-setup Vercel WebGL 3D workstation?

---

## 2. Dataset Curation, Voxel Calibration & Data Architecture

### 2.1 Volume Loading & Physical Spacing Preservation
Implemented in [src/data/loader.py](src/data/loader.py):
- **3D TIFF & Metadata Parsing:** `load_volume` and `load_volume_pair` ingest 3D TIFF stacks via `tifffile.TiffFile`, automatically extracting physical voxel spacing $(dz, dy, dx)$ in micrometers ($\mu\text{m}$) from **OME-XML** (`PhysicalSizeZ/Y/X`), **ImageJ** metadata (`spacing`), or standard TIFF `XResolution`/`YResolution` tags, with safe fallback to `(1.0, 1.0, 1.0)`.
- **Leakage-Free Dataset Splitting:** `split_volume_paths` performs deterministic splitting strictly at the **whole-volume level** (`seed=42`) before patch extraction, guaranteeing that overlapping 3D patches from the same original volume never leak across training and validation sets.

### 2.2 Preprocessing, Patching & Augmentation
Implemented in [src/data/preprocessing.py](src/data/preprocessing.py), [src/data/patch_extraction.py](src/data/patch_extraction.py), and [src/data/augmentation.py](src/data/augmentation.py):
- **Percentile Intensity Normalization:** Clips raw fluorescence intensities at $[P_{1.0}, P_{99.8}]$ and rescales to $[0.0, 1.0]$ (`float32`), mitigating hot-pixel outliers across imaging modalities.
- **Anisotropic Resampling:** `resample_anisotropic_volume` uses linear interpolation (`order=1`) for fluorescence intensities and **nearest-neighbor interpolation (`order=0`)** for integer instance masks so object IDs are never corrupted.
- **Overlapping 3D Patch Extraction:** Extracts `(16, 96, 96)` patches (`stride=(12, 64, 64)`) with reflect padding for small volumes and optional foreground-fraction filtering (`min_foreground_fraction`).
- **Z-Anisotropy-Safe Augmentation:** `augment_volume_pair` applies 3D axis flips, **XY-plane 90° rotations** (preserving axial Z-anisotropy), multiplicative brightness/contrast jitter, and mild Gaussian noise.

### 2.3 Datasets Included in NucleoScope3D
| Dataset | Modality / Type | Dimensions `(Z, Y, X)` | Voxel Spacing `(µm)` | Nuclei Count | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`skimage.data.cells3d`** | Dual-Channel 3D Confocal (Membrane + Nuclei) | `60 × 256 × 256` (×2 ch) | `0.29 × 0.26 × 0.26` | `179` segmented | Real confocal showcase + N/C ratio |
| ***C. elegans* (`eft3RW10035L1_0125071`)** | 3D Fluorescence Reference (Zenodo `18517324`) | `140 × 140 × 994` | `1.0 × 1.0 × 1.0` | `516` instances | Large-volume 3D WebGL inspection |
| **Touching-Nuclei Benchmark** | Controlled Anisotropic 3D Fluorescence | `32 × 128 × 128` | `2.0 × 0.5 × 0.5` | `14` GT nuclei | Ablation, Low-SNR, & 2× Z stress tests |

---

## 3. Mathematical Formulations & Quantitative Morphometrics

### 3.1 Multi-Task Training Objective
Implemented in [src/training/losses.py](src/training/losses.py), the network optimizes a weighted multi-task objective across three heads:

$$\mathcal{L}_{\text{total}} = w_{\text{dice}} \mathcal{L}_{\text{Dice}}(\hat{y}_{\text{fg}}, y_{\text{fg}}) + w_{\text{bce}} \mathcal{L}_{\text{BCE}}(\hat{y}_{\text{fg}}, y_{\text{fg}}) + w_{\text{bd}} \mathcal{L}_{\text{Boundary}}(\hat{y}_{\text{bd}}, y_{\text{bd}}) + w_{\text{grad}} \mathcal{L}_{\text{Grad}}(\hat{\mathbf{g}}, \mathbf{g}, y_{\text{fg}})$$

- **Soft 3D Binary Dice Loss:**
  $$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum p_i y_i + \epsilon}{\sum p_i + \sum y_i + \epsilon}, \quad p_i = \sigma(\hat{y}_i)$$
- **Class-Imbalance-Aware Boundary Loss (`BoundaryLoss`):** Combines Soft Dice with positive-weighted BCE (`pos_weight = 4.0`) against inner 3D instance boundaries (`skimage.segmentation.find_boundaries(..., mode="inner")`).
- **3D Centroid Gradient-Field Loss (`GradientFieldLoss`):** For each ground-truth nucleus $k$ with centroid $\mathbf{c}_k$, target unit vectors $\mathbf{g}(\mathbf{x}) = \frac{\mathbf{c}_k - \mathbf{x}}{\|\mathbf{c}_k - \mathbf{x}\|_2 + \epsilon}$ are supervised inside the foreground mask via masked MSE.

### 3.2 Quantitative Instance & Tracking Metrics
Implemented in [src/evaluation/metrics.py](src/evaluation/metrics.py) and [src/evaluation/ctc_metrics.py](src/evaluation/ctc_metrics.py):
- **Aggregated Jaccard Index (AJI):** Penalizes both false-positive splits and missed/merged nuclei:
  $$\text{AJI} = \frac{\sum_{i=1}^{N_{\text{GT}}} |G_i \cap P_{j^*(i)}|}{\sum_{i=1}^{N_{\text{GT}}} |G_i \cup P_{j^*(i)}| + \sum_{k \notin \text{matched}} |P_k|}$$
- **Panoptic Quality (PQ):** Decomposes instance accuracy into Segmentation Quality ($\text{SQ}$) and Recognition Quality ($\text{RQ} = F_1$) at $\text{IoU} \ge 0.5$:
  $$\text{PQ} = \underbrace{\frac{\sum_{(G,P)\in \text{TP}} \text{IoU}(G,P)}{|\text{TP}|}}_{\text{SQ}} \times \underbrace{\frac{|\text{TP}|}{|\text{TP}| + \frac{1}{2}|\text{FP}| + \frac{1}{2}|\text{FN}|}}_{\text{RQ}}$$
- **Cell Tracking Challenge (`CTC SEG` & `CTC DET`):** Official overlap criterion ($|G_i \cap P_j| > 0.5 |G_i|$) and Acyclic Oriented Graph Matching (AOGM) detection proxy.

### 3.3 Biology-Relevant Phenotyping Descriptors
Implemented in [src/evaluation/metrics.py](src/evaluation/metrics.py) and [src/evaluation/phenotyping.py](src/evaluation/phenotyping.py):
- **Physical Volume ($\mu\text{m}^3$):** $V = N_{\text{voxels}} \cdot (dz \cdot dy \cdot dx)$
- **3D Sphericity ($\Psi$):** Computed via Marching Cubes mesh surface area $A$ with physical `spacing=spacing_zyx`:
  $$\Psi = \min\!\left(1.0, \frac{\pi^{1/3} (6V)^{2/3}}{A}\right)$$
- **Nearest-Neighbor Distance ($\text{NND}$, $\mu\text{m}$):** Minimum pairwise Euclidean distance between physical 3D centroids $(c_z \cdot dz, c_y \cdot dy, c_x \cdot dx)$ to quantify nuclear packing density.
- **Nucleus-to-Cell (`N/C`) Ratio:** On dual-channel volumes (`cells3d`), seeded 3D watershed on the membrane channel (`Ch0`) expands each nucleus (`Ch1`) to its enclosing cell membrane to compute $V_{\text{nucleus}} / V_{\text{cell}}$.
- **Cell-Cycle State:** Classifies `interphase` vs. `mitotic_condensed` using volume, solidity, and chromatin condensation index.

---

## 4. Multi-Method Segmentation & Instance Reconstruction Framework

```text
3D Fluorescence TIFF / OME-TIFF (Z, Y, X)
   │
   ▼  [src/data/: Physical Spacing (µm) + Percentile Norm + Patches (16×96×96)]
   ├──► Classical Baseline: Otsu Threshold + Anisotropic EDT + 3D Watershed
   ├──► MONAI Baseline: SegResNet3D (init_filters=8, SlidingWindowInferer)
   └──► NucleoScope3D: Compact ResUNet3D (channels [8,16,32,64], 3D Attention Gates)
           ├──► Foreground Head (1 ch) ──┐
           ├──► Boundary Head   (1 ch) ──┼──► 3D Instance Reconstruction (src/postprocessing/)
           └──► Gradient Field  (3 ch) ──┘      • Method A: Distance-Transform 3D Watershed
                                                • Method B: Boundary-Aware 3D Watershed
                                                • Method C: 3D Gradient-Flow Voxel Grouping
```

### 4.1 Evaluated Pipelines
1. **Classical Otsu + Distance Watershed (`distance_watershed_3d`):** Non-deep-learning baseline using Otsu thresholding and anisotropic Euclidean distance transform (`ndi.distance_transform_edt(..., sampling=spacing_zyx)`) + `peak_local_max` seeded 3D watershed.
2. **MONAI `SegResNet3D` (`src/networks/monai_baseline.py`):** `monai.networks.nets.SegResNet(spatial_dims=3, init_filters=8, out_channels=2)` (`1,176,186` parameters) evaluated via `monai.inferers.SlidingWindowInferer` with Gaussian patch blending and FP16 AMP.
3. **Compact `ResUNet3D` + Distance WS:** Uses only the foreground head of `ResUNet3D` (`357,956` parameters) with distance-transform watershed.
4. **Multi-Task Boundary-Aware `ResUNet3D` (`boundary_aware_watershed_3d`):** Extracts clean interior seeds (`mask & (boundary_prob < 0.55)`) and floods a boundary-penalized energy surface $E = w_{\text{bd}} \cdot P_{\text{bd}} - \tilde{D}$.
5. **`ResUNet3D` + 3D Gradient-Flow Grouping (`gradient_flow_grouping_3d`):** Inspired by NucVerse3D; advects foreground voxels along the predicted 3D centroid vector field for `n_iter=35` steps and clusters converged sinks via 3D connected components.

---

## 5. Visual Results, Quantitative Benchmarks & Failure-Mode Analysis

### 5.0 Visual Results Gallery (Real Pipeline Outputs)

#### A. Real 3D Confocal Dual-Channel (`skimage.data.cells3d`, `60×256×256`, `0.29×0.26×0.26 µm`)
| XY Raw Nuclei (Ch1, Z=25) | XY Membrane Shell (Ch0) | Predicted Boundary (Amber) | XY 3D Instance Labels |
| :---: | :---: | :---: | :---: |
| ![Raw Nuclei](app/public/data/cells3d/slices/xy_raw_z25.png) | ![Membrane](app/public/data/cells3d/slices/xy_membrane_z25.png) | ![Boundary](app/public/data/cells3d/slices/xy_bd_z25.png) | ![Instances](app/public/data/cells3d/slices/xy_labels_z25.png) |

| XZ Orthogonal Instances | YZ Orthogonal Instances |
| :---: | :---: |
| ![XZ Labels](app/public/data/cells3d/slices/xz_labels.png) | ![YZ Labels](app/public/data/cells3d/slices/yz_labels.png) |

#### B. Touching-Nuclei Method Comparison (`32×128×128`, Mid-Z Slice)
| Ground Truth | Classical Otsu + WS | MONAI SegResNet3D | Boundary-Aware ResUNet3D | 3D Gradient Field (RGB) | Error Map (TP/FP/FN) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| ![GT](app/public/data/benchmark/slices/xy_gt_z17.png) | ![Classical](app/public/data/benchmark/slices/xy_classical.png) | ![MONAI](app/public/data/benchmark/slices/xy_monai.png) | ![Boundary](app/public/data/benchmark/slices/xy_boundary_ws.png) | ![Gradient](app/public/data/benchmark/slices/xy_grad_field.png) | ![Error](app/public/data/benchmark/slices/xy_error_z17.png) |

#### C. Low-Phototoxicity / Low-SNR Live-Cell Stress Test (`σ = 0.14`)
| Low-SNR Raw | Classical Watershed | MONAI SegResNet3D | Boundary-Aware ResUNet3D |
| :---: | :---: | :---: | :---: |
| ![LowSNR Raw](app/public/data/benchmark/slices/xy_low_snr_raw.png) | ![LowSNR Classical](app/public/data/benchmark/slices/xy_low_snr_classical.png) | ![LowSNR MONAI](app/public/data/benchmark/slices/xy_low_snr_monai.png) | ![LowSNR ResUNet](app/public/data/benchmark/slices/xy_low_snr_resunet.png) |

#### D. Real *C. elegans* 516-Nucleus Reference (`140×140×994`)
| Foreground Binary (Z=61) | Segmented 3D Instances (Z=61) |
| :---: | :---: |
| ![C. elegans Binary](app/public/data/celegans/slices/xy_binary_z61.png) | ![C. elegans Labels](app/public/data/celegans/slices/xy_labels_z61.png) |

### 5.1 Held-Out 3D Touching-Nuclei Benchmark (RTX 4050 6 GB, FP16 AMP)
| Method | Dice | AJI | PQ | F1 | CTC SEG | CTC DET | Detected / GT | Latency (ms) | Peak VRAM | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical Otsu + Watershed | 1.0000 | 0.6619 | 0.7000 | 0.8000 | 0.7223 | 0.8800 | 11 / 14 | 3655.9 | 0.00 MB | 0 |
| MONAI SegResNet3D (`SlidingWindowInferer`) | 0.9988 | 0.6170 | 0.5955 | 0.7200 | 0.6315 | 0.8000 | 11 / 14 | 9469.2 | 50.80 MB | 1,176,186 |
| Compact ResUNet3D + Distance WS | 1.0000 | 0.6617 | 0.6998 | 0.8000 | 0.7221 | 0.8800 | 11 / 14 | 7734.9 | 44.12 MB | 357,956 |
| **Multi-Task Boundary-Aware ResUNet3D** | **1.0000** | **0.7475** | 0.7376 | 0.8148 | **0.7840** | 0.8889 | **13 / 14** | 9524.7 | **44.12 MB** | **357,956** |
| **ResUNet3D + Gradient-Flow Grouping** | 0.9992 | 0.7401 | **0.7566** | **0.8462** | 0.7760 | **0.9231** | 12 / 14 | **6437.2** | **44.12 MB** | **357,956** |

### 5.2 Live-Imaging Stress Tests (Low-SNR & 2× Z-Anisotropy)
| Condition | Method | Dice | AJI | PQ | F1 | Detected / GT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| High-SNR (`1× Z`, Baseline) | Boundary-Aware `ResUNet3D` | 1.0000 | 0.7475 | 0.7376 | 0.8148 | 13 / 14 |
| **Low-SNR (`σ = 0.14`)** | Classical Otsu + Watershed | 0.9932 | 0.6969 | 0.7144 | 0.8462 | 12 / 14 |
| **Low-SNR (`σ = 0.14`)** | MONAI `SegResNet3D` | 0.9871 | 0.3401 | 0.2350 | 0.2727 | 8 / 14 |
| **Low-SNR (`σ = 0.14`)** | **Boundary-Aware `ResUNet3D`** | **0.9958** | **0.7315** | **0.7261** | **0.8148** | **13 / 14** |
| **Anisotropic (`2× Z-Downsampled`)** | Classical Otsu + Watershed | 1.0000 | 0.6363 | 0.7082 | 0.8800 | 11 / 14 |
| **Anisotropic (`2× Z-Downsampled`)** | MONAI `SegResNet3D` | 0.9990 | 0.4695 | 0.5985 | 0.7500 | 10 / 14 |
| **Anisotropic (`2× Z-Downsampled`)** | **Boundary-Aware `ResUNet3D`** | **1.0000** | **0.7070** | **0.7323** | **0.8889** | **13 / 14** |

### 5.3 FP32 vs. FP16 AMP Hardware Profiling (RTX 4050 6 GB, `(1, 1, 16, 96, 96)`)
| Precision | Latency / Patch (ms) | Peak Allocated VRAM (MB) | Engineering Observation |
| :--- | :---: | :---: | :--- |
| **FP32** | **28.45** | 49.73 | Fastest per-patch execution on small `[8,16,32,64]` convolutions |
| **FP16 AMP** | 108.18 | **25.85** | **48.0% lower peak VRAM**, maximizing headroom on 6 GB GPUs |

### 5.4 Failure-Mode Analysis
1. **Why Foreground-Only `Distance WS` Under-Splits Touching Nuclei:** Even at `Dice = 1.0000`, purely distance-based watershed merges touching ellipsoids whose centers lie closer than `min_distance` or share a flat saddle (`11/14` detected, `AJI = 0.6617`). Adding the explicit **Boundary Head** raises `AJI` to `0.7475` (`13/14` detected).
2. **Low-SNR Sensitivity in Larger Backbones:** `MONAI SegResNet3D` (`1.18M` params) degraded sharply under heavy `σ = 0.14` noise (`PQ: 0.5955 → 0.2350`) when trained on limited patches, whereas the compact `ResUNet3D` with InstanceNorm + multi-task boundary regularization retained `PQ = 0.7261`.

---

## 6. 3D+T Time-Lapse Tracking, Mitosis Detection & Interoperability

- **3D+T Tracking (`src/tracking/tracker_3d.py`):** Links segmented 3D nuclei across consecutive time frames $t \rightarrow t+1$ via Hungarian assignment (`scipy.optimize.linear_sum_assignment`) over physical centroid distance ($\mu\text{m}$) and 3D IoU, automatically detecting `1 → 2` mitotic divisions.
- **Bio-Formats & Fiji/Napari Interop:**
  - [src/data/export_bioformats.py](src/data/export_bioformats.py) writes `uint16` OME-TIFFs preserving `PhysicalSizeZ/Y/X` (`µm`) and exports Fiji/ImageJ-compatible ROI CSVs.
  - [scripts/launch_napari.py](scripts/launch_napari.py) opens 3D+T stacks directly in `napari` with raw, boundary, and instance label layers.
- **Vercel WebGL 3D Workstation (`app/`):** Interactive Next.js + Three.js Research Viewer featuring a scientific Overview Landing Page, 50/50 Orthogonal Explorer (XY/XZ/YZ with shared crosshairs) + 3D Instance Scene (Glass Shells, Colour-by-Volume, click-to-select), Napari-style layer toggles, NISNet3D split-screen comparison, and CSV phenotyping export.

---

## 7. Master Deliverables & File Manifest

| Deliverable File / Directory | Nature | Description & Contents |
| :--- | :--- | :--- |
| [README.md](README.md) | Markdown Documentation | Executive overview, embedded visual gallery, benchmark tables, quickstart, and citation. |
| [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) | Markdown Documentation | This comprehensive technical, mathematical, and engineering reference manual. |
| [docs/RESEARCH_AUDIT.md](docs/RESEARCH_AUDIT.md) | Markdown Audit | Detailed Phase 0 audit of `Segovia-lab/NucVerse3D` and independent PyTorch design decisions. |
| [docs/REPRODUCTION_REPORT.md](docs/REPRODUCTION_REPORT.md) | Markdown Report | Ablation study, FP32 vs. FP16 profiling, and architectural trade-off report. |
| [REFERENCES.md](REFERENCES.md) | Markdown Bibliography | Prior research, datasets, and metric citations. |
| [src/data/](src/data/) | Python Package | 3D TIFF/OME-XML loader, percentile norm, anisotropic resampling, patching, augmentation, Bio-Formats export. |
| [src/networks/](src/networks/) | Python Package | Compact `ResUNet3D` (`[8,16,32,64]`) and `MonaiSegResNet3D` baseline. |
| [src/training/](src/training/) | Python Package | Dice, BCE, Boundary, & 3D Gradient-Field losses; FP16 AMP `Trainer` with gradient accumulation. |
| [src/inference/sliding_window.py](src/inference/sliding_window.py) | Python Module | Hann-blended FP16 sliding-window inference & MONAI `SlidingWindowInferer` wrapper. |
| [src/postprocessing/instance_reconstruction.py](src/postprocessing/instance_reconstruction.py) | Python Module | Distance-Transform WS, Boundary-Aware WS, and 3D Gradient-Flow Voxel Grouping. |
| [src/evaluation/](src/evaluation/) | Python Package | Dice, IoU, AJI, PQ, CTC `SEG`/`DET`, Sphericity, NND, N/C Ratio, and Cell-Cycle Phenotyping. |
| [src/tracking/tracker_3d.py](src/tracking/tracker_3d.py) | Python Module | 3D+T Hungarian tracking and `1 → 2` mitosis split detection. |
| [scripts/run_benchmark_and_export.py](scripts/run_benchmark_and_export.py) | Python Script | End-to-end training, 5-method benchmarking, and visual/3D JSON export to `app/public/data/`. |
| [scripts/run_vbc_stress_test_and_export.py](scripts/run_vbc_stress_test_and_export.py) | Python Script | Low-SNR + `2×` Z-anisotropy stress test and biology phenotyping exporter. |
| [kaggle/real_3d_benchmark.py](kaggle/real_3d_benchmark.py) | Kaggle GPU Script | Self-contained Kaggle GPU validation on Zenodo `1_c_elegans_nuclei` manual GT masks. |
| [tests/](tests/) | Pytest Suite | 13 automated unit & GPU VRAM tests covering all backend modules. |
| [app/](app/) | Next.js + Three.js App | Vercel-deployable 3D Research Workstation (`https://nucleoscope3d.vercel.app`). |

---

## 8. Step-by-Step Execution, Kaggle GPU Validation & Deployment Guide

### 8.1 Environment Setup & Test Verification
```powershell
git clone https://github.com/atleekumaar/nucleoscope3d.git
cd nucleoscope3d
pip install -r requirements.txt
pytest -v
```

### 8.2 Re-running Benchmarks & Visual Exports
```powershell
$env:PYTHONPATH="."
python -u scripts/run_benchmark_and_export.py
python -u scripts/run_vbc_stress_test_and_export.py
```

### 8.3 Running Heavy GPU Validation on Kaggle Cloud
```powershell
kaggle kernels push -p kaggle
kaggle kernels status atulshukla2072/nucleoscope3d-real-3d-gt-validation
kaggle kernels output atulshukla2072/nucleoscope3d-real-3d-gt-validation -p experiments/kaggle_real_3d
```

### 8.4 Launching the WebGL 3D Workstation Locally
```powershell
cd app
npm install
npm run dev
# Open http://localhost:3000
```

---

## 9. References & Scientific Standards
1. Vergara J, Perez-Gallardo R, Velasco M, et al. *NucVerse3D: generalizable 3D nuclear instance segmentation across heterogeneous microscopy modalities*. *Scientific Reports* (2026). DOI: `10.1038/s41598-026-51994-x`.
2. Çiçek Ö, Abdulkadir A, Lienkamp SS, Brox T, Ronneberger O. *3D U-Net: learning dense volumetric segmentation from sparse annotation*. *MICCAI* (2016).
3. Cardoso MJ, et al. *MONAI: An open-source framework for deep learning in healthcare*. *arXiv:2211.02701* (2022).
4. Kirillov A, He K, Girshick R, Rother C, Dollár P. *Panoptic Segmentation*. *CVPR* (2019).
5. Kumar N, Verma R, Sharma S, Bhargava S, Vahadane A, Sethi A. *A Dataset and a Technique for Generalized Nuclear Segmentation for Computational Pathology*. *IEEE TMI* (2017) — Aggregated Jaccard Index (AJI).
6. Ulman V, Maška M, et al. *An objective comparison of cell-tracking algorithms*. *Nature Methods* (2017) — Cell Tracking Challenge (`SEG` / `DET`).
