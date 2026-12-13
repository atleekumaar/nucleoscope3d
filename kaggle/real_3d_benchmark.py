"""Kaggle GPU kernel: Real Public 3D GT Validation (1_c_elegans_nuclei from Zenodo 18517324) + FP32 vs FP16 benchmark."""

import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import label as cc_label
from skimage.morphology import remove_small_objects
from skimage.segmentation import find_boundaries, watershed
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Install MONAI if not preinstalled in Kaggle image
try:
    import monai
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "monai==1.4.0"])
from monai.inferers import SlidingWindowInferer
from monai.networks.nets import SegResNet


# ---------------------------------------------------------------------------
# 1. Download ONLY 1_c_elegans_nuclei from Zenodo 18517324 on Kaggle server
# ---------------------------------------------------------------------------
DATA_DIR = Path("/kaggle/working/data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = DATA_DIR / "raw.zip"

if not (DATA_DIR / "1_c_elegans_nuclei").exists():
    print("Downloading Zenodo raw.zip on Kaggle cloud...")
    subprocess.check_call(
        ["curl", "-L", "-sS", "-o", str(ZIP_PATH), "https://zenodo.org/api/records/18517324/files/raw.zip/content"]
    )
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        members = [m for m in zf.namelist() if "1_c_elegans_nuclei/" in m]
        zf.extractall(DATA_DIR, members=members)
    ZIP_PATH.unlink(missing_ok=True)

ROOT = next(DATA_DIR.rglob("1_c_elegans_nuclei"))
print("Found dataset at:", ROOT)


def load_pair(img_p: Path, lbl_p: Path):
    img = np.squeeze(tifffile.imread(img_p)).astype(np.float32)
    lbl = np.squeeze(tifffile.imread(lbl_p)).astype(np.int32)
    lo, hi = np.percentile(img, 1.0), np.percentile(img, 99.8)
    img = np.clip((img - lo) / max(1e-6, hi - lo), 0.0, 1.0).astype(np.float32)
    return img, lbl


train_imgs = sorted((ROOT / "train" / "images").glob("*.tif*"))
train_lbls = sorted((ROOT / "train" / "masks").glob("*.tif*"))
test_imgs = sorted((ROOT / "test" / "images").glob("*.tif*"))
test_lbls = sorted((ROOT / "test" / "masks").glob("*.tif*"))
print(f"Train pairs: {len(train_imgs)}, Test pairs: {len(test_imgs)}")


# ---------------------------------------------------------------------------
# 2. Compact ResUNet3D & MONAI SegResNet3D
# ---------------------------------------------------------------------------
class ResidualBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True)
        self.skip = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm3d(out_ch, affine=True)) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.act(self.norm2(self.conv2(self.act(self.norm1(self.conv1(x))))) + self.skip(x))


class AttentionGate3D(nn.Module):
    def __init__(self, g_ch, s_ch, i_ch):
        super().__init__()
        self.wg = nn.Conv3d(g_ch, i_ch, 1, bias=False)
        self.wx = nn.Conv3d(s_ch, i_ch, 1, bias=False)
        self.psi = nn.Sequential(nn.Conv3d(i_ch, 1, 1), nn.Sigmoid())

    def forward(self, g, s):
        g1 = F.interpolate(self.wg(g), size=s.shape[2:], mode="trilinear", align_corners=False) if g.shape[2:] != s.shape[2:] else self.wg(g)
        return s * self.psi(F.relu(g1 + self.wx(s), inplace=True))


class ResUNet3D(nn.Module):
    def __init__(self, channels=(8, 16, 32, 64)):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev = 1
        for c in channels[:-1]:
            self.encoders.append(ResidualBlock3D(prev, c))
            self.pools.append(nn.MaxPool3d(2))
            prev = c
        self.bottleneck = ResidualBlock3D(prev, channels[-1])
        self.upconvs = nn.ModuleList()
        self.attns = nn.ModuleList()
        self.decs = nn.ModuleList()
        dec_in = channels[-1]
        for sc in reversed(channels[:-1]):
            self.upconvs.append(nn.ConvTranspose3d(dec_in, sc, 2, stride=2))
            self.attns.append(AttentionGate3D(sc, sc, max(4, sc // 2)))
            self.decs.append(ResidualBlock3D(sc * 2, sc))
            dec_in = sc
        self.fg_head = nn.Conv3d(channels[0], 1, 1)
        self.bd_head = nn.Conv3d(channels[0], 1, 1)

    def forward(self, x):
        skips = []
        f = x
        for e, p in zip(self.encoders, self.pools):
            f = e(f)
            skips.append(f)
            f = p(f)
        f = self.bottleneck(f)
        for i, (u, a, d) in enumerate(zip(self.upconvs, self.attns, self.decs)):
            s = skips[-(i + 1)]
            f = u(f)
            if f.shape[2:] != s.shape[2:]:
                f = F.interpolate(f, size=s.shape[2:], mode="trilinear", align_corners=False)
            f = d(torch.cat([f, a(f, s)], dim=1))
        return {"foreground": self.fg_head(f), "boundary": self.bd_head(f)}


class MonaiSegResNet3D(nn.Module):
    def __init__(self, init_filters=8):
        super().__init__()
        self.net = SegResNet(spatial_dims=3, init_filters=init_filters, in_channels=1, out_channels=2, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1))

    def forward(self, x):
        out = self.net(x)
        return {"foreground": out[:, 0:1], "boundary": out[:, 1:2]}


# ---------------------------------------------------------------------------
# 3. Patch Dataset & Training
# ---------------------------------------------------------------------------
def extract_patches(img, lbl, patch=(16, 96, 96), stride=(12, 64, 64)):
    pz, py, px = patch
    sz, sy, sx = stride
    pad = [(0, max(0, p - s)) for s, p in zip(img.shape, patch)]
    img_p = np.pad(img, pad, mode="reflect")
    lbl_p = np.pad(lbl, pad, mode="constant")
    items = []
    for z in range(0, max(1, img_p.shape[0] - pz + 1), sz):
        for y in range(0, max(1, img_p.shape[1] - py + 1), sy):
            for x in range(0, max(1, img_p.shape[2] - px + 1), sx):
                lp = lbl_p[z : z + pz, y : y + py, x : x + px]
                if np.mean(lp > 0) < 0.01:
                    continue
                ip = img_p[z : z + pz, y : y + py, x : x + px]
                bd = find_boundaries(lp, connectivity=1, mode="inner").astype(np.float32)
                items.append((ip, (lp > 0).astype(np.float32), bd))
    return items


class PatchDS(Dataset):
    def __init__(self, pairs):
        self.data = []
        for ip, lp in pairs:
            img, lbl = load_pair(ip, lp)
            self.data.extend(extract_patches(img, lbl))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        i, f, b = self.data[idx]
        return torch.from_numpy(i[None]), torch.from_numpy(f[None]), torch.from_numpy(b[None])


def dice_loss(logits, targets):
    p = torch.sigmoid(logits)
    inter = (p * targets).sum(dim=(1, 2, 3, 4))
    union = p.sum(dim=(1, 2, 3, 4)) + targets.sum(dim=(1, 2, 3, 4))
    return (1.0 - (2.0 * inter + 1e-5) / (union + 1e-5)).mean()


def train_model(model, loader, epochs=12, device="cuda"):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    pw = torch.tensor([4.0], device=device)
    for ep in range(epochs):
        model.train()
        for x, fg, bd in loader:
            x, fg, bd = x.to(device), fg.to(device), bd.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out = model(x)
                loss = dice_loss(out["foreground"], fg) + 0.5 * F.binary_cross_entropy_with_logits(out["foreground"], fg) + 0.8 * (dice_loss(out["boundary"], bd) + F.binary_cross_entropy_with_logits(out["boundary"], bd, pos_weight=pw))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    return model


# ---------------------------------------------------------------------------
# 4. Evaluation Metrics & Postprocessing
# ---------------------------------------------------------------------------
def boundary_ws(fg_prob, bd_prob, fg_th=0.5, bd_th=0.55, min_dist=4, min_vox=25):
    mask = fg_prob >= fg_th
    if not np.any(mask):
        return np.zeros(fg_prob.shape, dtype=np.int32)
    cores = mask & (bd_prob < bd_th)
    dist = ndi.distance_transform_edt(mask)
    cdist = ndi.distance_transform_edt(cores)
    coords = peak_local_max(cdist if np.any(cores) else dist, min_distance=min_dist, labels=(cores if np.any(cores) else mask).astype(np.int32), exclude_border=False)
    markers = np.zeros(fg_prob.shape, dtype=np.int32)
    if len(coords) > 0:
        for i, (z, y, x) in enumerate(coords, 1):
            markers[z, y, x] = i
    else:
        markers = cc_label(cores if np.any(cores) else mask, connectivity=1)
    lbl = watershed(2.0 * bd_prob - dist / (dist.max() + 1e-6), markers=markers, mask=mask)
    try:
        lbl = remove_small_objects(lbl.astype(np.int32), max_size=min_vox - 1)
    except TypeError:
        lbl = remove_small_objects(lbl.astype(np.int32), min_size=min_vox)
    out = np.zeros_like(lbl, dtype=np.int32)
    for nid, uid in enumerate([u for u in np.unique(lbl) if u > 0], 1):
        out[lbl == uid] = nid
    return out


def eval_metrics(pred, gt):
    p, g = pred > 0, gt > 0
    dice = 2.0 * np.logical_and(p, g).sum() / max(1.0, p.sum() + g.sum())
    g_ids = [int(i) for i in np.unique(gt) if i > 0]
    p_ids = [int(i) for i in np.unique(pred) if i > 0]
    if not g_ids or not p_ids:
        return {"dice": float(dice), "aji": 0.0, "pq": 0.0, "ctc_seg": 0.0}
    g_masks = {i: (gt == i) for i in g_ids}
    p_masks = {j: (pred == j) for j in p_ids}
    iou_m = np.zeros((len(g_ids), len(p_ids)))
    inter_m = np.zeros_like(iou_m)
    union_m = np.zeros_like(iou_m)
    for i, gi in enumerate(g_ids):
        gm = g_masks[gi]
        for j, pj in enumerate(p_ids):
            pm = p_masks[pj]
            inter = np.logical_and(gm, pm).sum()
            if inter == 0:
                continue
            union = np.logical_or(gm, pm).sum()
            inter_m[i, j], union_m[i, j], iou_m[i, j] = inter, union, inter / union
    c_sum = u_sum = 0.0
    matched_p = set()
    seg_scores = []
    for i, gi in enumerate(g_ids):
        bj = int(np.argmax(iou_m[i]))
        if iou_m[i, bj] > 0:
            c_sum += inter_m[i, bj]
            u_sum += union_m[i, bj]
            matched_p.add(bj)
        else:
            u_sum += g_masks[gi].sum()
        # CTC SEG: overlap > 0.5 * |GT|
        best_seg = 0.0
        for j, pj in enumerate(p_ids):
            if inter_m[i, j] > 0.5 * g_masks[gi].sum():
                best_seg = max(best_seg, iou_m[i, j])
        seg_scores.append(best_seg)
    for j, pj in enumerate(p_ids):
        if j not in matched_p:
            u_sum += p_masks[pj].sum()
    aji = c_sum / max(1.0, u_sum)
    cands = sorted([(iou_m[i, j], i, j) for i in range(len(g_ids)) for j in range(len(p_ids)) if iou_m[i, j] >= 0.5], reverse=True)
    ug, up, tp, isum = set(), set(), 0, 0.0
    for val, i, j in cands:
        if i not in ug and j not in up:
            ug.add(i); up.add(j); tp += 1; isum += val
    f1 = (2 * tp) / max(1, len(g_ids) + len(p_ids))
    pq = (isum / tp if tp > 0 else 0.0) * f1
    return {"dice": float(dice), "aji": float(aji), "pq": float(pq), "ctc_seg": float(np.mean(seg_scores))}


device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "CPU")

train_ds = PatchDS(list(zip(train_imgs, train_lbls)))
train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
print("Training patches:", len(train_ds))

resunet = train_model(ResUNet3D(), train_loader, epochs=12, device=device)
monai_net = train_model(MonaiSegResNet3D(), train_loader, epochs=12, device=device)

inferer = SlidingWindowInferer(roi_size=(16, 96, 96), sw_batch_size=1, overlap=0.25, mode="gaussian")

results = {"classical": [], "monai": [], "resunet": []}
for ip, lp in zip(test_imgs, test_lbls):
    img, gt = load_pair(ip, lp)
    # Classical
    th = threshold_otsu(img)
    pred_cl = boundary_ws((img >= th).astype(np.float32), np.zeros_like(img), min_dist=4, min_vox=25)
    results["classical"].append(eval_metrics(pred_cl, gt))

    vol_t = torch.from_numpy(img[None, None]).to(device)
    with torch.no_grad(), torch.amp.autocast("cuda"):
        out_m = inferer(vol_t, lambda x: torch.cat([torch.sigmoid(monai_net(x)["foreground"]), torch.sigmoid(monai_net(x)["boundary"])], dim=1)).squeeze(0).cpu().numpy()
        out_r = inferer(vol_t, lambda x: torch.cat([torch.sigmoid(resunet(x)["foreground"]), torch.sigmoid(resunet(x)["boundary"])], dim=1)).squeeze(0).cpu().numpy()

    results["monai"].append(eval_metrics(boundary_ws(out_m[0], out_m[1]), gt))
    results["resunet"].append(eval_metrics(boundary_ws(out_r[0], out_r[1]), gt))

summary = {
    "dataset": "NucVerse3D 1_c_elegans_nuclei (Real Annotated Test Split)",
    "n_test_volumes": len(test_imgs),
    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
    "methods": {
        k: {m: round(float(np.mean([r[m] for r in v])), 4) for m in ["dice", "aji", "pq", "ctc_seg"]}
        for k, v in results.items()
    },
}

# FP32 vs FP16 VRAM & latency micro-benchmark on (1, 1, 16, 96, 96)
x_bench = torch.randn(1, 1, 16, 96, 96, device=device)
fp_bench = {}
for label, use_amp in [("fp32", False), ("fp16", True)]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            _ = resunet(x_bench)
    torch.cuda.synchronize()
    fp_bench[label] = {
        "latency_ms_per_patch": round((time.perf_counter() - t0) * 100.0, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
    }
summary["fp32_vs_fp16"] = fp_bench

out_file = Path("/kaggle/working/real_3d_validation.json")
out_file.write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
