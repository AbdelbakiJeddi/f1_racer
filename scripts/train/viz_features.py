"""Visualise what each convolution layer of TrackCNN produces.

For a few exemplar frames (centred, left, right, sharp corner) this saves:
  - one channel grid per layer (every filter response, post-ELU)
  - an overview where each layer's 64/32 channels are compressed to RGB via PCA,
    so you can see how the representation shifts as the car moves off-centre
  - a 2-D PCA of the final 3072-d feature vector coloured by true e_lat

Run (from the repo root, unused GPU memory is fine):
    .venv/bin/python scripts/train/viz_features.py
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--data", default=str(ROOT / "outputs/cnn_data"))
parser.add_argument("--ckpt", default=str(ROOT / "outputs/cnn/model.pt"))
parser.add_argument("--seed", default="101")
parser.add_argument("--out", default=str(ROOT / "outputs/cnn/features"))
parser.add_argument("--pca_frames", type=int, default=400)
args = parser.parse_args()

spec = importlib.util.spec_from_file_location("cnn", ROOT / "src/leatherback_racer/vision/cnn.py")
cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cnn)
dev = "cuda" if torch.cuda.is_available() else "cpu"

model = cnn.TrackCNN().to(dev).eval()
model.load_state_dict(torch.load(args.ckpt, map_location=dev))

# raw conv outputs (pre-ELU): indices 0, 2, 4, 6 of the Sequential
LAYERS = [(0, "conv1  5x5/2"), (2, "conv2  3x3/2"), (4, "conv3  3x3/2"), (6, "conv4  3x3/2")]
acts: dict[int, torch.Tensor] = {}
hooks = [model.features[i].register_forward_hook(lambda m, inp, out, k=i: acts.__setitem__(k, out)) for i, _ in LAYERS]

d = np.load(Path(args.data) / f"seed_{args.seed}.npz")
frames, lat, head = d["frames"], d["lat_norm"], d["heading"]

# four exemplars: centre, right of centre, left of centre, sharp corner
def pick(mask: np.ndarray) -> int:
    idx = np.where(mask)[0]
    return int(idx[len(idx) // 2]) if len(idx) else 0

exemplars = {
    "centred": pick(np.abs(lat) < 0.03),
    "right": pick((lat > 0.45) & (lat < 0.65)),
    "left": pick((lat < -0.45) & (lat > -0.65)),
    "corner": pick(np.abs(head) > 0.35),
}
print({k: (round(float(lat[i]), 2), round(float(np.degrees(head[i])), 1)) for k, i in exemplars.items()})

# ---- fit PCA per layer on a random sample of frames, reuse for every exemplar ----
rng = np.random.default_rng(0)
sample = rng.choice(len(frames), size=min(args.pca_frames, len(frames)), replace=False)
sample = np.sort(sample)
pca: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
with torch.no_grad():
    for k, _ in LAYERS:
        chunks = []
        for start in range(0, len(sample), 64):
            model(torch.from_numpy(frames[sample[start : start + 64]]).to(dev))
            chunks.append(acts[k].cpu().numpy())
        x = np.concatenate(chunks)  # (N, C, H, W)
        n, c, h, w = x.shape
        flat = x.transpose(0, 2, 3, 1).reshape(-1, c)
        mean = flat.mean(axis=0)
        u, s, vt = np.linalg.svd(flat - mean, full_matrices=False)
        proj = (flat - mean) @ vt[:3].T
        lo = np.percentile(proj, 1, axis=0)
        hi = np.percentile(proj, 99, axis=0)
        pca[k] = (mean, vt[:3], lo, hi)
        print(f"layer {k}: {c}x{h}x{w}  PC1-3 variance {100 * (s[:3] ** 2).sum() / (s ** 2).sum():.1f}%")

# ---- capture per-exemplar activations and render ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

stats = []
with torch.no_grad():
    for name, idx in exemplars.items():
        model(torch.from_numpy(frames[idx : idx + 1]).to(dev))
        fig, axes = plt.subplots(5, 1, figsize=(10, 13))
        axes[0].imshow(frames[idx, model.crop_top :])
        axes[0].set_title(f"{name}  e_lat {lat[idx]:+.2f}  e_head {np.degrees(head[idx]):+.1f}°  (input crop, sky removed)")
        axes[0].axis("off")
        for row, (k, label) in enumerate(LAYERS, start=1):
            a = acts[k][0].cpu().numpy()  # (C, H, W)
            c, h, w = a.shape
            mean, vt, lo, hi = pca[k]
            p = ((a.transpose(1, 2, 0).reshape(-1, c) - mean) @ vt.T - lo) / (hi - lo + 1e-9)
            axes[row].imshow(np.clip(p.reshape(h, w, 3), 0, 1))
            axes[row].set_title(f"{label} (pre-ELU)  ->  {c}×{h}×{w}   (RGB = top-3 PCA directions)")
            axes[row].axis("off")
        fig.tight_layout()
        fig.savefig(out / f"overview_{name}.png", dpi=150)
        plt.close(fig)

# ---- channel grid for one off-centre exemplar ----
name = "left"
idx = exemplars[name]
with torch.no_grad():
    model(torch.from_numpy(frames[idx : idx + 1]).to(dev))
for k, label in LAYERS:
    a = acts[k][0].cpu().numpy()
    c, h, w = a.shape
    vmax = np.percentile(np.abs(a), 99.5)
    cols = 8
    rows = int(np.ceil(c / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.7 * rows))
    for j, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if j >= c:
            continue
        im = ax.imshow(a[j], cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(str(j), fontsize=8)
    fig.suptitle(f"{label} (pre-ELU)  —  all {c} channels, frame '{name}' (e_lat {lat[idx]:+.2f})", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / f"channels_{label.split()[0]}.png", dpi=150)
    plt.close(fig)
    stats.append((label, c, h, w, float(np.mean(np.abs(a)))))

# ---- 2-D PCA of the final feature vector, coloured by e_lat ----
with torch.no_grad():
    feats = []
    for start in range(0, len(sample), 128):
        model(torch.from_numpy(frames[sample[start : start + 128]]).to(dev))
        feats.append(torch.flatten(acts[6], 1).cpu())
X = torch.cat(feats).numpy()
mu = X.mean(axis=0)
u, s, vt = np.linalg.svd(X - mu, full_matrices=False)
p = (X - mu) @ vt[:2].T
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
for ax, (vals, vlim, name) in zip(axes, ((lat[sample], 0.8, "e_lat"), (head[sample] * 57.3, 40, "e_heading (deg)"))):
    sc = ax.scatter(p[:, 0], p[:, 1], c=vals, cmap="coolwarm", s=8, alpha=0.8, vmin=-vlim, vmax=vlim)
    fig.colorbar(sc, ax=ax, label=name)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
fig.suptitle(f"conv4 features ({X.shape[1]}-d) projected to 2-D, {len(X)} frames — "
             f"PC1 corr {np.corrcoef(p[:, 0], lat[sample])[0, 1]:+.2f}, "
             f"PC2 corr {np.corrcoef(p[:, 1], head[sample])[0, 1]:+.2f}")
fig.tight_layout()
fig.savefig(out / "feature_pca.png", dpi=150)

print(f"\n{'layer':14s}{'out':12s}{'params':>8s}{'RF px':>7s}{'mean|act|':>11s}")
params = {0: 3 * 32 * 5 * 5 + 32, 2: 32 * 32 * 3 * 3 + 32, 4: 32 * 64 * 3 * 3 + 64, 6: 64 * 64 * 3 * 3 + 64}
rf = {0: 5, 2: 9, 4: 17, 6: 33}
for label, c, h, w, mean_act in stats:
    k = 2 * (int(label.split()[0][-1]) - 1)
    print(f"{label:14s}{f'{c}x{h}x{w}':12s}{params[k]:>8,}{rf[k]:>6d}{mean_act:>9.3f}")

print(f"\nsaved to {out}")
