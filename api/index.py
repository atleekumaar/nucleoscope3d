"""Lightweight internal Python API service for NucleoScope3D on Vercel."""

from fastapi import FastAPI

app = FastAPI(title="NucleoScope3D Internal API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "nucleoscope3d-python-api"}


@app.get("/info")
def info() -> dict[str, object]:
    return {
        "project": "NucleoScope3D",
        "backbone": "ResUNet3D (8,16,32,64) + MONAI SegResNet3D",
        "datasets": ["cells3d", "celegans", "benchmark"],
    }
