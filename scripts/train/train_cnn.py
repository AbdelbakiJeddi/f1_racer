"""Train the CNN track-state estimator on recorded frames and benchmark it against the detector.

Data: outputs/cnn_data/seed_<s>.npz from scripts/data/record_cnn_dataset.py.
Split by track, so validation and test tracks were never seen in training.

Run (from f1_racer/):
    f1_racer_rl/.venv/bin/python scripts/train/train_cnn.py
    f1_racer_rl/.venv/bin/python scripts/train/train_cnn.py --train 0,1,2,3,4,5,6 --val 7 --test 100,101 --epochs 30
Output: outputs/cnn/model.pt, outputs/cnn/metrics.json
"""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--data", default=str(ROOT / "outputs/cnn_data"))
parser.add_argument("--train", default="0,1,2,3,4,5,6")
parser.add_argument("--val", default="7")
parser.add_argument("--test", default="100,101")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--out", default=str(ROOT / "outputs/cnn"))
parser.add_argument("--off_centre", type=float, default=0.4, help="|lat_norm| above this counts for wrong-side")
args = parser.parse_args()

# load the model file directly: the vision package __init__ pulls in Isaac-only modules
spec = importlib.util.spec_from_file_location("cnn", ROOT / "src/leatherback_racer/vision/cnn.py")
cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cnn)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def load(seeds: str) -> dict:
    parts = [np.load(Path(args.data) / f"seed_{s}.npz") for s in seeds.split(",")]
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("frames", "lat_norm", "heading", "detector")}
    d["y"] = np.stack([d["lat_norm"], d["heading"]], axis=1).astype(np.float32)
    return d


def augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror half the batch (labels change sign) and jitter brightness / contrast / noise."""
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(2), x)
    y = torch.where(flip[:, None], -y, y)
    xf = x.float()
    gain = 0.75 + 0.5 * torch.rand(len(x), 1, 1, 1, device=x.device)
    bias = 20.0 * (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5)
    xf = xf * gain + bias + 4.0 * torch.randn_like(xf)
    return xf.clamp(0, 255).to(torch.uint8), y


def loss_fn(mean, log_var, y):
    """Huber on the means; Gaussian NLL trains the variance head on detached means."""
    fit = F.smooth_l1_loss(mean, y, beta=0.05)
    nll = 0.5 * (log_var + (y - mean.detach()) ** 2 / log_var.exp()).mean()
    return fit + 0.05 * nll, fit


def predict(model, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    means, lvs = [], []
    with torch.no_grad():
        for i in range(0, len(frames), 1024):
            m, lv = model(torch.from_numpy(frames[i:i + 1024]).to(dev))
            means.append(m.cpu()); lvs.append(lv.cpu())
    return torch.cat(means).numpy(), torch.cat(lvs).numpy()


def scores(pred_lat: np.ndarray, pred_head: np.ndarray | None, d: dict) -> dict:
    t = d["lat_norm"]
    off = np.abs(t) > args.off_centre
    out = {"lat_corr": float(np.corrcoef(pred_lat, t)[0, 1]),
           "wrong_side": int((off & (np.sign(pred_lat) != np.sign(t))).sum()), "off_centre_frames": int(off.sum())}
    if pred_head is not None:
        out["lat_mae"] = float(np.abs(pred_lat - t).mean())
        out["head_mae_deg"] = float(np.degrees(np.abs(pred_head - d["heading"]).mean()))
        out["head_corr"] = float(np.corrcoef(pred_head, d["heading"])[0, 1])
    return out


def main() -> None:
    tr, va, te = load(args.train), load(args.val), load(args.test)
    print(f"frames: train {len(tr['y'])}  val {len(va['y'])}  test {len(te['y'])}")
    model = cnn.TrackCNN().to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(tr["y"]) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    xs, ys = torch.from_numpy(tr["frames"]), torch.from_numpy(tr["y"])
    best, out = float("inf"), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for ep in range(args.epochs):
        model.train()
        t0, perm, run = time.time(), torch.randperm(len(ys)), 0.0
        for i in range(len(ys) // args.batch):
            idx = perm[i * args.batch:(i + 1) * args.batch]
            x, y = augment(xs[idx].to(dev, non_blocking=True), ys[idx].to(dev))
            loss, fit = loss_fn(*model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            run += fit.item()
        vm, _ = predict(model, va["frames"])
        val = float(np.abs(vm - va["y"]).mean())
        if val < best:
            best = val
            torch.save(model.state_dict(), out / "model.pt")
        print(f"epoch {ep:2d}  train huber {run / (i + 1):.4f}  val MAE {val:.4f}  ({time.time() - t0:.0f} s)")

    model.load_state_dict(torch.load(out / "model.pt"))
    tm, tlv = predict(model, te["frames"])
    res = {"cnn": scores(tm[:, 0], tm[:, 1], te),
           "detector": scores(te["detector"][:, 0], te["detector"][:, 1], te),
           "cnn_uncertainty_vs_error_corr": float(np.corrcoef(np.exp(0.5 * tlv[:, 0]), np.abs(tm[:, 0] - te["lat_norm"]))[0, 1])}
    json.dump(res, open(out / "metrics.json", "w"), indent=2)
    print(f"\ntest tracks {args.test}  ({res['cnn']['off_centre_frames']} off-centre frames)")
    print(f"{'':10s}{'lat corr':>10s}{'wrong side':>12s}{'lat MAE':>9s}{'head MAE°':>11s}{'head corr':>11s}")
    for k in ("cnn", "detector"):
        r = res[k]
        print(f"{k:10s}{r['lat_corr']:10.3f}{r['wrong_side']:12d}{r['lat_mae']:9.3f}{r['head_mae_deg']:11.2f}{r['head_corr']:11.3f}")
    print(f"CNN predicted σ vs actual |error| correlation: {res['cnn_uncertainty_vs_error_corr']:.3f}")


if __name__ == "__main__":
    main()
