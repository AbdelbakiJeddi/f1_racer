"""Evaluate a trained TrackCNN checkpoint against the classical detector on held-out tracks.

No training: loads outputs/cnn/model.pt and reports the same metrics as train_cnn.py,
plus a per-track breakdown and comparison plots.

Run (from the repo root):
    .venv/bin/python scripts/train/eval_cnn.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--data", default=str(ROOT / "outputs/cnn_data"))
parser.add_argument("--ckpt", default=str(ROOT / "outputs/cnn/model.pt"))
parser.add_argument("--test", default="100,101")
parser.add_argument("--out", default=str(ROOT / "outputs/cnn"))
parser.add_argument("--off_centre", type=float, default=0.4)
args = parser.parse_args()

spec = importlib.util.spec_from_file_location("cnn", ROOT / "src/leatherback_racer/vision/cnn.py")
cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cnn)

dev = "cuda" if torch.cuda.is_available() else "cpu"


def metrics(pred_lat: np.ndarray, pred_head: np.ndarray, lat: np.ndarray, head: np.ndarray) -> dict:
    off = np.abs(lat) > args.off_centre
    err = np.abs(pred_lat - lat)
    wrong = off & (np.sign(pred_lat) != np.sign(lat))
    return {
        "lat_corr": float(np.corrcoef(pred_lat, lat)[0, 1]),
        "lat_mae": float(err.mean()),
        "lat_rmse": float(np.sqrt((err**2).mean())),
        "head_mae_deg": float(np.degrees(np.abs(pred_head - head).mean())),
        "head_corr": float(np.corrcoef(pred_head, head)[0, 1]),
        "wrong_side": int(wrong.sum()),
        "off_centre_frames": int(off.sum()),
        "wrong_side_pct": float(100.0 * wrong.sum() / max(off.sum(), 1)),
    }


@torch.no_grad()
def predict(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    means, lvs = [], []
    for i in range(0, len(frames), 1024):
        m, lv = model(torch.from_numpy(frames[i : i + 1024]).to(dev))
        means.append(m.cpu()); lvs.append(lv.cpu())
    return torch.cat(means).numpy(), torch.cat(lvs).numpy()


model = cnn.TrackCNN().to(dev)
model.load_state_dict(torch.load(args.ckpt, map_location=dev))
print(f"checkpoint {args.ckpt}  params {sum(p.numel() for p in model.parameters()):,}  device {dev}")

results, arrays = {}, {}
for seed in args.test.split(","):
    d = np.load(Path(args.data) / f"seed_{seed}.npz")
    pred, lv = predict(d["frames"])
    det = d["detector"]
    results[f"seed_{seed}"] = {
        "frames": int(len(d["lat_norm"])),
        "cnn": metrics(pred[:, 0], pred[:, 1], d["lat_norm"], d["heading"]),
        "detector": metrics(det[:, 0], det[:, 1], d["lat_norm"], d["heading"]),
        "cnn_sigma_vs_error_corr": float(np.corrcoef(np.exp(0.5 * lv[:, 0]), np.abs(pred[:, 0] - d["lat_norm"]))[0, 1]),
    }
    arrays[seed] = (pred, det, d["lat_norm"], d["heading"])
    r = results[f"seed_{seed}"]
    print(f"seed {seed}: {r['frames']} frames  cnn MAE {r['cnn']['lat_mae']:.4f}  det MAE {r['detector']['lat_mae']:.4f}")

lat = np.concatenate([a[2] for a in arrays.values()])
head = np.concatenate([a[3] for a in arrays.values()])
pred = np.concatenate([a[0] for a in arrays.values()])
det = np.concatenate([a[1] for a in arrays.values()])
results["overall"] = {
    "frames": int(len(lat)),
    "cnn": metrics(pred[:, 0], pred[:, 1], lat, head),
    "detector": metrics(det[:, 0], det[:, 1], lat, head),
}

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
json.dump(results, open(out / "eval.json", "w"), indent=2)

# ---- plots -----------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, p) in zip(axes[:2], (("CNN", pred), ("Detector", det))):
    ax.hexbin(lat, p[:, 0], gridsize=60, cmap="viridis", mincnt=1)
    ax.plot([-1, 1], [-1, 1], "r--", lw=1, label="perfect")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.set_xlabel("ground truth e_lat (normalised)")
    ax.set_ylabel("predicted e_lat")
    r = results["overall"][name.lower()]
    ax.set_title(f"{name}: corr {r['lat_corr']:.3f}, MAE {r['lat_mae']:.3f}")
    ax.legend(loc="upper left")
axes[2].hist(np.abs(pred[:, 0] - lat), bins=60, alpha=0.6, label="CNN", color="tab:blue")
axes[2].hist(np.abs(det[:, 0] - lat), bins=60, alpha=0.6, label="Detector", color="tab:orange")
axes[2].set_xlabel("|e_lat error|"); axes[2].set_ylabel("frames"); axes[2].set_title("Error distribution")
axes[2].legend()
fig.suptitle(f"CNN vs detector on unseen tracks {args.test}")
fig.tight_layout()
fig.savefig(out / "cnn_vs_detector.png", dpi=150)

seed = args.test.split(",")[0]
p, dd, gt, _ = arrays[seed]
fig, ax = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
ax[0].plot(gt, label="ground truth", lw=1)
ax[0].plot(p[:, 0], label="CNN", lw=1, alpha=0.8)
ax[0].plot(dd[:, 0], label="detector", lw=1, alpha=0.8)
ax[0].set_ylabel("e_lat"); ax[0].legend(); ax[0].set_title(f"Track {seed}")
ax[1].plot(np.abs(p[:, 0] - gt), label="CNN |error|", lw=1)
ax[1].plot(np.abs(dd[:, 0] - gt), label="detector |error|", lw=1)
ax[1].set_ylabel("|e_lat error|"); ax[1].set_xlabel("frame"); ax[1].legend()
fig.tight_layout()
fig.savefig(out / "cnn_vs_detector_timeseries.png", dpi=150)

# ---- report ----------------------------------------------------------------
print(f"\n{'':10s}{'lat corr':>10s}{'lat MAE':>9s}{'lat RMSE':>10s}{'wrong side':>12s}{'head MAE°':>11s}{'head corr':>11s}")
for name in ("cnn", "detector"):
    r = results["overall"][name]
    print(f"{name:10s}{r['lat_corr']:10.3f}{r['lat_mae']:9.4f}{r['lat_rmse']:10.4f}"
          f"{r['wrong_side']:6d}/{r['off_centre_frames']:<5d}{r['head_mae_deg']:11.2f}{r['head_corr']:11.3f}")
print(f"\nsaved {out / 'eval.json'}, {out / 'cnn_vs_detector.png'}, {out / 'cnn_vs_detector_timeseries.png'}")
