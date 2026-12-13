"""Lightweight Napari 3D+T launcher for local BioOptics inspection."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data import load_volume


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Napari on 3D TIFF image and label stacks.")
    parser.add_argument("--image", type=Path, required=True, help="Path to 3D fluorescence TIFF")
    parser.add_argument("--labels", type=Path, required=False, help="Path to 3D instance labels TIFF")
    args = parser.parse_args()

    try:
        import napari
    except ImportError as exc:
        raise SystemExit(
            "Napari is not installed. Install optional viewer dependencies with: pip install napari[all]"
        ) from exc

    img = load_volume(args.image, is_label=False)
    viewer = napari.Viewer(ndisplay=3, title="NucleoScope3D — Napari BioOptics Inspector")
    viewer.add_image(img.array, name="Fluorescence", scale=img.spacing_zyx, colormap="cyan")

    if args.labels is not None:
        lbl = load_volume(args.labels, is_label=True)
        viewer.add_labels(lbl.array, name="Nuclei Instances", scale=img.spacing_zyx)

    napari.run()


if __name__ == "__main__":
    main()
