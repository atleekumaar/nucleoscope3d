# NucleoScope3D

**Resource-Efficient 3D Nuclear Instance Segmentation & Quantitative Microscopy**

NucleoScope3D is an independent PyTorch + MONAI + Next.js/WebGL implementation inspired by **NucVerse3D** (*Scientific Reports*, 2026, [doi:10.1038/s41598-026-51994-x](https://doi.org/10.1038/s41598-026-51994-x)), engineered specifically for **native Windows 11 + 6 GB VRAM laptop GPUs** (e.g., NVIDIA RTX 4050) and **Vercel-deployable interactive 3D visualization**.

---

## Scientific Motivation & Prior Research

3D fluorescence microscopy volumes (confocal, two-photon, light-sheet) frequently exhibit anisotropic Z-spacing, uneven illumination, and densely touching nuclei. Semantic foreground segmentation alone merges adjacent nuclei; resolving individual 3D instances requires boundary-aware or centroid-direction representations paired with instance reconstruction.

- **Primary Reference:** [Segovia-lab/NucVerse3D](https://github.com/Segovia-lab/NucVerse3D) (MIT License) — introduced a 3D Residual Attention U-Net predicting a binary mask and 3D gradient field with gradient-descent voxel grouping.
- **Independent Implementation (NucleoScope3D):** Built from scratch in PyTorch 2.6 + MONAI with FP16 mixed precision, a lightweight `[8, 16, 32, 64]` multi-task residual U-Net (`357,956` parameters), explicit boundary + centroid-gradient heads, and both 3D watershed and gradient-flow reconstruction methods. See [docs/RESEARCH_AUDIT.md](docs/RESEARCH_AUDIT.md) and [REFERENCES.md](REFERENCES.md).

---

## Architecture

```text
3D TIFF Volume (Z, Y, X)
   │
   ▼  [src/data/: Percentile Norm + Anisotropic Resampling + Overlapping Patches (16x96x96)]
ResUNet3D (PyTorch FP16 AMP, channels [8, 16, 32, 64], 3D Attention Gates)
   ├──► Foreground Head (1 ch) ──┐
   ├──► Boundary Head   (1 ch) ──┼──► 3D Instance Reconstruction (src/postprocessing/)
   └──► Gradient Field  (3 ch) ──┘      • Distance-Transform 3D Watershed
                                        • Boundary-Aware 3D Watershed
                                        • 3D Gradient-Flow Voxel Grouping
```

---

## Installation

### Python Backend (Windows 11 + CUDA)
```powershell
pip install -r requirements.txt
pytest -v
```

### Web Visualization Workstation (Vercel / Next.js + Three.js)
```powershell
cd app
npm install
npm run dev
```

---

## Running the Benchmark & Visual Export

```powershell
$env:PYTHONPATH="."
python scripts/run_benchmark_and_export.py
```
This trains `ResUNet3D` in `small` mode (12 epochs, FP16 AMP), evaluates Classical Watershed, Distance Watershed, Boundary-Aware Watershed, and Gradient-Flow Grouping on an identical held-out 3D volume, and exports real slices, 3D nucleus point clouds, and metrics to `app/public/data/`.

---

## Datasets & Licensing
- **NucVerse3D Zenodo Archive:** `doi:10.5281/zenodo.18517324` (CC-BY / open research subsets such as *C. elegans*, mouse liver, *Drosophila*).
- **BBBC035 / NucMM:** Openly licensed 3D nuclear benchmarks (CC0 / CC-BY).
- Large datasets, model checkpoints, and generated TIFFs are excluded from Git via `.gitignore`.

---

## Limitations
- The compact `[8, 16, 32, 64]` model prioritizes 6 GB VRAM efficiency (`~30.6–66.2 MB` peak VRAM) over maximum capacity on multi-modality datasets.
- Boundary-aware watershed sensitivity depends on `boundary_threshold` and training duration when nuclei are tightly packed.

---

## Citation
If you use this repository or reference NucVerse3D, please cite:
```bibtex
@article{vergara2026nucverse3d,
  title={NucVerse3D: generalizable 3D nuclear instance segmentation across heterogeneous microscopy modalities},
  author={Vergara, J. and Perez-Gallardo, R. and Velasco, M. and others},
  journal={Scientific Reports},
  year={2026},
  doi={10.1038/s41598-026-51994-x}
}
```
