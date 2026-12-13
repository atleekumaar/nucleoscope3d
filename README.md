# NucleoScope3D

**Resource-Efficient 3D Nuclear Instance Segmentation, 3D+T Mitosis Tracking & Quantitative Microscopy Workstation**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch 2.6 + MONAI](https://img.shields.io/badge/PyTorch-2.6%20%7C%20MONAI%201.4-ee4c2c.svg)](https://monai.io/)
[![Next.js 14 + Three.js](https://img.shields.io/badge/WebGL-Next.js%20%2B%20Three.js-14B8A6.svg)](https://nextjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Model Weights (Hugging Face):** [huggingface.co/atul-shukla2072/nucleoscope3d](https://huggingface.co/atul-shukla2072/nucleoscope3d)  
> **Kaggle GPU Benchmark:** [kaggle.com/code/atulshukla2072/nucleoscope3d-vbc-gpu-benchmark](https://www.kaggle.com/code/atulshukla2072/nucleoscope3d-vbc-gpu-benchmark)

---

## 1. Scientific Motivation & Prior Research

3D fluorescence microscopy volumes (confocal, spinning-disk, light-sheet) exhibit anisotropic Z-spacing (`dz > dx, dy`), low-phototoxicity noise, and densely packed or touching nuclei. Semantic foreground segmentation alone merges adjacent nuclei—resolving individual 3D instances requires boundary-aware or centroid-direction representations paired with instance reconstruction.

- **Primary Reference:** [Segovia-lab/NucVerse3D](https://github.com/Segovia-lab/NucVerse3D) (*Scientific Reports*, 2026, [doi:10.1038/s41598-026-51994-x](https://doi.org/10.1038/s41598-026-51994-x), MIT License) — 3D Residual Attention U-Net predicting a binary mask and 3D gradient field.
- **Independent Implementation (NucleoScope3D):** Built independently in **PyTorch + MONAI** for **low-VRAM (6 GB) GPUs** with FP16 AMP, a compact `[8, 16, 32, 64]` multi-task residual U-Net (`357,956` parameters), explicit boundary + 3D centroid-gradient heads, 3D+T mitosis tracking, biological phenotyping, OME-TIFF/Fiji interoperability, and an interactive **Three.js WebGL Research Viewer** (`Clinical Slate & Teal`). See [docs/RESEARCH_AUDIT.md](docs/RESEARCH_AUDIT.md) and [REFERENCES.md](REFERENCES.md).

---

## 2. System Architecture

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
   • 3D+T Hungarian Tracking & 1→2 Mitosis Detection
   • Phenotyping (interphase vs. mitotic_condensed, N/C ratio, nn_distance_um)
   • Official CTC SEG / DET, AJI, Panoptic Quality (PQ), Dice, IoU
   • OME-TIFF (PhysicalSizeZ/Y/X) + Fiji ROI CSV + Napari Launcher + Next.js/Three.js Viewer
```

---

## 3. Visual Results

### A. Real 3D Confocal Dual-Channel (`skimage.data.cells3d`, `60×256×256`, `0.29×0.26×0.26 µm`)
| Raw Nuclei (Ch1, Z=25) | Membrane Shell (Ch0, Z=25) | Predicted Boundary (Amber) | 3D Instance Labels |
| :---: | :---: | :---: | :---: |
| ![Raw Nuclei](app/public/data/cells3d/slices/xy_raw_z25.png) | ![Membrane](app/public/data/cells3d/slices/xy_membrane_z25.png) | ![Boundary](app/public/data/cells3d/slices/xy_bd_z25.png) | ![Instances](app/public/data/cells3d/slices/xy_labels_z25.png) |

### B. Touching-Nuclei Method Comparison (Mid-Z Slice, `32×128×128`)
| Ground Truth | Classical Otsu + WS | MONAI SegResNet3D | Boundary-Aware ResUNet3D | 3D Gradient Field (RGB) |
| :---: | :---: | :---: | :---: | :---: |
| ![GT](app/public/data/benchmark/slices/xy_gt_z17.png) | ![Classical](app/public/data/benchmark/slices/xy_classical.png) | ![MONAI](app/public/data/benchmark/slices/xy_monai.png) | ![Boundary](app/public/data/benchmark/slices/xy_boundary_ws.png) | ![Gradient](app/public/data/benchmark/slices/xy_grad_field.png) |

### C. Low-Phototoxicity / Low-SNR Live-Cell Stress Test (`σ = 0.14`)
| Low-SNR Raw | Classical Watershed | MONAI SegResNet3D | Boundary-Aware ResUNet3D |
| :---: | :---: | :---: | :---: |
| ![LowSNR Raw](app/public/data/benchmark/slices/xy_low_snr_raw.png) | ![LowSNR Classical](app/public/data/benchmark/slices/xy_low_snr_classical.png) | ![LowSNR MONAI](app/public/data/benchmark/slices/xy_low_snr_monai.png) | ![LowSNR ResUNet](app/public/data/benchmark/slices/xy_low_snr_resunet.png) |

### D. Real *C. elegans* 516-Nucleus Reference (NucVerse3D Output)
| Foreground Binary (Z=61) | Segmented 3D Instances (Z=61) |
| :---: | :---: |
| ![C. elegans Binary](app/public/data/celegans/slices/xy_binary_z61.png) | ![C. elegans Labels](app/public/data/celegans/slices/xy_labels_z61.png) |

---

## 4. Measured Benchmarks (FP16 AMP, Identical Held-Out 3D Volume)

| Method | Dice | AJI | PQ | CTC SEG | CTC DET | Detected / GT | Peak VRAM | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical Otsu + Watershed | 1.0000 | 0.6619 | 0.7000 | 0.7223 | 0.8800 | 11 / 14 | 0.00 MB | 0 |
| MONAI SegResNet3D (`SlidingWindowInferer`) | 0.9988 | 0.6170 | 0.5955 | 0.6315 | 0.8000 | 11 / 14 | 50.80 MB | 1,176,186 |
| Compact ResUNet3D + Distance WS | 1.0000 | 0.6617 | 0.6998 | 0.7221 | 0.8800 | 11 / 14 | 44.12 MB | 357,956 |
| **Multi-Task Boundary-Aware ResUNet3D** | **1.0000** | **0.7475** | 0.7376 | **0.7840** | 0.8889 | **13 / 14** | **44.12 MB** | **357,956** |
| **ResUNet3D + Gradient-Flow Grouping** | 0.9992 | 0.7401 | **0.7566** | 0.7760 | **0.9231** | 12 / 14 | **44.12 MB** | **357,956** |

> *Note:* `cells3d` and *C. elegans* are real 3D fluorescence volumes; the touching-nuclei, CTC `SEG`/`DET`, and Low-SNR stress-test metrics are measured on a controlled anisotropic synthetic benchmark (`32×128×128`, `2.0×0.5×0.5 µm`).

---

## 5. Interactive WebGL Research Workstation (`app/`)

- **50/50 Full-Screen Split:** Synchronized **Orthogonal Explorer (XY/XZ/YZ)** + **Three.js 3D Instance Scene** (`680px` viewport).
- **3D ↔ 2D Crosshair Sync:** Click any nucleus in 3D to snap the Z-slice slider and 2D crosshairs to its centroid.
- **3D Modes:** Individual Colors, Translucent Glass Shells, Color-by-Volume, and **3D Nearest-Neighbor Packing Links**.
- **QC & Layer Controls:** Raw/Overlay Curtain Wipe Slider, Napari-style layer toggles & opacity sliders, Mitotic/Low-Confidence filters, and Phenotyping CSV export.

---

## 6. Installation & Usage

### Python Backend & Tests
```powershell
pip install -r requirements.txt
pytest -v
```

### Kaggle GPU Benchmark & Visual Export
```powershell
kaggle kernels push -p notebooks
# Or locally:
$env:PYTHONPATH="."; python -u scripts/run_benchmark_and_export.py
$env:PYTHONPATH="."; python -u scripts/export_vbc_data.py
```

### Web Workstation (Next.js / Vercel)
```powershell
cd app
npm install
npm run dev
```

### Napari Local 3D+T Viewer (Optional)
```powershell
python scripts/launch_napari.py --image path/to/raw.tif --labels experiments/sample_exports/cells3d_nuclei.ome.tif
```

---

## 7. Datasets & Licensing
- **Real 3D Confocal (`skimage.data.cells3d`):** CC0 / BSD public confocal stack (Membrane + Nuclei).
- **NucVerse3D Zenodo Archive:** `doi:10.5281/zenodo.18517324` (CC-BY / open research subsets).
- **BBBC035 / Cell Tracking Challenge:** Openly licensed 3D nuclear benchmarks.

---

## 8. Limitations
- Compact `[8, 16, 32, 64]` channels prioritize 6 GB VRAM efficiency (`<55 MB` inference peak) over multi-modality capacity.
- The 3D+T mitosis sequence in `benchmark_results.json` is a 4-frame synthetic proof-of-concept validating `track_nuclei_3dt`.

---

## 9. Citation
```bibtex
@article{vergara2026nucverse3d,
  title={NucVerse3D: generalizable 3D nuclear instance segmentation across heterogeneous microscopy modalities},
  author={Vergara, J. and Perez-Gallardo, R. and Velasco, M. and others},
  journal={Scientific Reports},
  year={2026},
  doi={10.1038/s41598-026-51994-x}
}
```
