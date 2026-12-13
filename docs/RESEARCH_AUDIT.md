# Phase 0 — Research Audit: NucVerse3D vs. NucleoScope3D

## 1. Primary Reference
- **Paper:** Vergara, Perez-Gallardo, Velasco et al., *"NucVerse3D: generalizable 3D nuclear instance segmentation across heterogeneous microscopy modalities"*, *Scientific Reports* (2026), DOI: `10.1038/s41598-026-51994-x`.
- **Official Repository:** `https://github.com/Segovia-lab/NucVerse3D` (MIT License).
- **Archived Data & Weights:** Zenodo DOI `10.5281/zenodo.18517324` (contains multi-modality raw/annotated TIFFs including *C. elegans*, mouse liver control/HCC, mesoSPIM, NucMM-M, NucMM-Z, *Drosophila* denoised, plus pre-trained `.h5` weights).

---

## 2. Audit of NucVerse3D Implementation

### 2.1 Architecture (`src/keras_models/attention_unet_3d.py`)
- **Framework:** TensorFlow 2.16.2 / Keras (Linux or WSL2 required; native Windows GPU is unsupported by TF > 2.10).
- **Backbone:** `Attention_ResUNet_3D` with `FILTER_NUM = 32` (channel progression `[32, 64, 128, 256, 512]`), residual conv blocks, 3D attention gates, `BatchNormalization`, `Dropout(0.2)`.
- **Input Patch Shape:** `(64, 128, 128, 1)` (D, H, W, C) with `BATCH_SIZE = 2`.
- **Dual Outputs:**
  1. Binary nuclear foreground probability mask.
  2. 3D gradient vector field `(dz, dy, dx)` pointing toward nuclear centroids.
- **Model Footprint:** ~486 MB (`best_model.weights.h5`), which is heavy for a 6 GB VRAM laptop GPU during 3D training with `(64, 128, 128)` patches.

### 2.2 Loss Functions (`src/utils/loss_functions.py`)
- `FocalTverskyLoss` (`alpha=0.8, gamma=2, alpha_tversky=0.3, beta_tversky=0.7`) for the binary foreground mask.
- `MSE_loss` scaled by `10x` for the 3D gradient field.
- Also includes `bce_loss`, `dice_coef`, `FocalLoss`, `TverskyLoss`.

### 2.3 Preprocessing (`src/preprocessing/image_preprocessing.py`, `src/config.py`)
- Uneven slice illumination correction (`correct_intensity_per_slice_uneven`: downscale + Gaussian blur + division).
- Blind 2D slice-by-slice Wiener-Hunt deconvolution (`parallel_deconvolution` via `skimage.restoration.unsupervised_wiener`).
- Percentile intensity normalization (`normalize_image` via `skimage.exposure.rescale_intensity`).
- Isotropic/radius-based scale normalization (`AVG_RADIUS = 10.0`).
- Training data stored as monolithic HDF5 (`data_train.hdf5` / `data_val.hdf5`).

### 2.4 Post-processing (`src/postprocessing/segmentation_postprocessing.py`)
- Reversible 3D gradient-descent voxel grouping (`gradient_descent`, `grad_point` using `scipy.ndimage.map_coordinates` with cubic interpolation, `n_iter=200`, `learn_rate=0.1`).
- Also includes Sobel + multi-Otsu thresholding helpers.

---

## 3. NucleoScope3D: Independent Design & Deviations

NucleoScope3D is **not** a fork or port of NucVerse3D. It is an independent, resource-efficient PyTorch + MONAI implementation tailored for **native Windows 11 + 6 GB VRAM (RTX 4050 Laptop GPU)**:

| Component | NucVerse3D (Original) | NucleoScope3D (Independent) | Rationale |
| :--- | :--- | :--- | :--- |
| **Framework** | TensorFlow 2.16.2 (Keras) | PyTorch 2.6 + CUDA 12.4 + MONAI | Native Windows GPU support, `torch.amp` FP16, MONAI 3D primitives |
| **Backbone** | 3D Attention ResUNet (`[32, 64, 128, 256, 512]`) | Compact 3D Residual U-Net (`[8, 16, 32, 64]`) | Fits comfortably in 6 GB VRAM with fast iteration |
| **Patch Size** | `(64, 128, 128)`, batch 2 | `(16, 96, 96)` (configurable), batch 1 + grad accum | ~8x lower activation memory; adapts to anisotropic Z-spacing |
| **Prediction Heads** | Binary mask + 3D gradient field | Foreground + Boundary head (+ optional 3D centroid-direction head) | Direct boundary-aware watershed; avoids expensive 200-iter cubic `map_coordinates` on CPU |
| **Losses** | `FocalTverskyLoss` + `10 * MSE` | Weighted `Dice + BCE` (foreground) + `Boundary Loss` | Smooth gradients, class-imbalance robustness, explicit boundary sharpness |
| **Data Storage** | Monolithic HDF5 | Direct 3D TIFF + metadata-preserving lazy/cached patch sampling | Lower disk overhead, preserves TIFF voxel spacing (`ImageJ`/OME metadata) |
| **Instance Reconstruction** | Gradient-descent voxel grouping | (A) Distance transform + 3D watershed, (B) Boundary-aware 3D watershed | Independently testable, fast, deterministic baselines for touching nuclei |
| **Visualization** | Static TIFF outputs (`_binary.tif`, `_labels.tif`) | Interactive Streamlit 3D workstation (orthogonal slices, 3D instances, morphometrics, benchmarks) | Quantitative microscopy inspection without external tools |

---

## 4. What We Reproduce vs. Independently Implement

- **Conceptual Inspiration (Cited):** End-to-end 3D volumetric nuclear segmentation, percentile-based microscopy intensity normalization, scale/spacing awareness, and optional 3D centroid-direction field.
- **Independently Implemented:**
  - PyTorch/MONAI compact 3D Residual Multi-Task U-Net (`[8, 16, 32, 64]`).
  - Volume-level deterministic train/val splitting (strictly preventing patch leakage).
  - Distance-transform and boundary-aware 3D watershed pipelines.
  - Full instance evaluation suite (Dice, IoU, AJI, Panoptic Quality, Precision/Recall/F1, VRAM & latency).
  - Interactive Streamlit + Plotly 3D quantitative microscopy workstation.
