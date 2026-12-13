# NucleoScope3D — Reproduction & Ablation Report

**Primary Reference:** Vergara, Perez-Gallardo, Velasco et al. (*Scientific Reports*, 2026, `doi:10.1038/s41598-026-51994-x`), [Segovia-lab/NucVerse3D](https://github.com/Segovia-lab/NucVerse3D) (MIT License).

---

## 1. Architectural Deviations from NucVerse3D

| Dimension | NucVerse3D (Original) | NucleoScope3D (This Repo) | Engineering Rationale |
| :--- | :--- | :--- | :--- |
| **Deep Learning Stack** | TensorFlow 2.16.2 / Keras (Linux/WSL2) | PyTorch 2.6 + CUDA 12.4 + MONAI 1.4 | Native Windows 11 GPU support + `torch.amp` FP16 |
| **Backbone** | 3D Attention ResUNet (`[32,64,128,256,512]`, ~486 MB) | Compact 3D Residual Attention U-Net (`[8,16,32,64]`, `357,956` params) | Fits comfortably inside 6 GB VRAM (`44.12 MB` inference, `66.18 MB` training) |
| **Patch Geometry** | `(64, 128, 128)`, batch size `2` | `(16, 96, 96)`, batch size `1` + grad accum | ~8× lower activation footprint; adapts to anisotropic Z-spacing |
| **Prediction Heads** | Binary mask + 3D gradient field | Foreground + Boundary + 3D Centroid Gradient Field | Enables direct boundary-aware 3D watershed alongside gradient-flow grouping |
| **Losses** | `FocalTverskyLoss` + `10 × MSE` | Weighted `Dice + BCE` (fg) + `BoundaryLoss` + masked `GradientFieldLoss` | Smooth convergence on small/medium datasets without class-collapse |
| **Post-Processing** | 200-iter cubic `map_coordinates` gradient descent | (A) Distance WS, (B) Boundary-Aware WS, (C) Gradient-Flow Grouping | Fast, deterministic, independently testable instance baselines |

---

## 2. Ablation Study (Identical Held-Out 3D Volume, 14 Touching Nuclei)

| Method Variant | Dice | AJI | PQ | F1 | CTC SEG | CTC DET | Detected / GT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical Otsu + Distance WS (No DL) | 1.0000 | 0.6619 | 0.7000 | 0.8000 | 0.7223 | 0.8800 | 11 / 14 |
| Compact ResUNet3D + Distance WS (No Boundary Head) | 1.0000 | 0.6617 | 0.6998 | 0.8000 | 0.7221 | 0.8800 | 11 / 14 |
| **Multi-Task Boundary-Aware ResUNet3D** | **1.0000** | **0.7475** | 0.7376 | 0.8148 | **0.7840** | 0.8889 | **13 / 14** |
| **ResUNet3D + Gradient-Flow Grouping** | 0.9992 | 0.7401 | **0.7566** | **0.8462** | 0.7760 | **0.9231** | 12 / 14 |
| MONAI `SegResNet3D` (`SlidingWindowInferer`, `1.18M` params) | 0.9988 | 0.6170 | 0.5955 | 0.7200 | 0.6315 | 0.8000 | 11 / 14 |

**Key Takeaway:** Adding the explicit **Boundary Head** (`Boundary-Aware ResUNet3D`) improves `AJI` from `0.6617 → 0.7475` (+8.58 pts) and `CTC SEG` from `0.7221 → 0.7840`, while the **3D Gradient Field** (`Gradient-Flow Grouping`) achieves the highest `PQ` (`0.7566`) and `CTC DET` (`0.9231`) at `44.12 MB` peak VRAM.

---

## 3. Live-Imaging Robustness (Low-SNR & 2× Z-Anisotropy)

| Condition | Method | Dice | AJI | PQ | F1 | Detected / GT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| High-SNR (`1× Z`, Baseline) | Boundary-Aware `ResUNet3D` | 1.0000 | 0.7475 | 0.7376 | 0.8148 | 13 / 14 |
| Low-SNR (`σ = 0.14`) | Classical Otsu + Watershed | 0.9932 | 0.6969 | 0.7144 | 0.8462 | 12 / 14 |
| Low-SNR (`σ = 0.14`) | MONAI `SegResNet3D` | 0.9871 | 0.3401 | 0.2350 | 0.2727 | 8 / 14 |
| **Low-SNR (`σ = 0.14`)** | **Boundary-Aware `ResUNet3D`** | **0.9958** | **0.7315** | **0.7261** | **0.8148** | **13 / 14** |
| Anisotropic (`2× Z-Downsampled`) | Classical Otsu + Watershed | 1.0000 | 0.6363 | 0.7082 | 0.8800 | 11 / 14 |
| Anisotropic (`2× Z-Downsampled`) | MONAI `SegResNet3D` | 0.9990 | 0.4695 | 0.5985 | 0.7500 | 10 / 14 |
| **Anisotropic (`2× Z-Downsampled`)** | **Boundary-Aware `ResUNet3D`** | **1.0000** | **0.7070** | **0.7323** | **0.8889** | **13 / 14** |

---

## 4. FP32 vs. FP16 AMP Profiling (RTX 4050 6 GB, `(1, 1, 16, 96, 96)` Patch)

| Precision | Latency / Patch (ms) | Peak Allocated VRAM (MB) | Observation |
| :--- | :---: | :---: | :--- |
| **FP32** | **28.45** | 49.73 | Fastest per-patch inference on tiny `[8,16,32,64]` kernels |
| **FP16 AMP** | 108.18 | **25.85** | **48.0% lower peak VRAM**, enabling larger volumes on 6 GB GPUs |

---

## 5. Limitations & Trade-Offs
- **Model Capacity:** The `[8, 16, 32, 64]` architecture (`357.9K` params) is intentionally lightweight for 6 GB VRAM laptops; multi-organ heterogeneous generalization (like NucVerse3D's 40,000-nucleus combined model) requires larger capacity and multi-modality training.
- **Boundary Threshold Sensitivity:** Boundary-aware watershed relies on `boundary_threshold` (`0.55` default) to separate touching cores cleanly without over-splitting.
