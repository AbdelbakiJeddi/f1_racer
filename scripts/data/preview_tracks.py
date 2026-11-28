"""Draw a grid of procedural tracks (top-down) to pick a seed. No Isaac Sim needed.

Run (from f1_racer/):
    f1_racer_rl/.venv/bin/python scripts/data/preview_tracks.py --track_type f1 --seeds 0-11
Output: outputs/track_preview_<type>.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from leatherback_racer.track.procedural import ProceduralTrack, TrackConfig  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--track_type", default="f1")
parser.add_argument("--seeds", default="0-11", help="range a-b or comma list")
parser.add_argument("--lap_length", type=float, default=45.0)
args = parser.parse_args()

if "-" in args.seeds:
    a, b = map(int, args.seeds.split("-"))
    seeds = list(range(a, b + 1))
else:
    seeds = [int(s) for s in args.seeds.split(",")]

cols = 4
rows = (len(seeds) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
for ax, seed in zip(np.ravel(axes), seeds):
    track = ProceduralTrack(TrackConfig(track_type=args.track_type, seed=seed, lap_length=args.lap_length))
    c = track.centerline
    curv = ProceduralTrack.f1_curvature(c)
    length = float(np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1).sum())
    ax.plot(*track.left_line.T, color="#e0a800", lw=1)
    ax.plot(*track.right_line.T, color="#e0a800", lw=1)
    ax.scatter(*c.T, c=curv, cmap="magma_r", s=2, vmin=0, vmax=0.5)
    ax.plot(*c[0], "o", color="#2f9e44", ms=6)
    ax.set_title(f"seed {seed} | lap {length:.1f} m | min R {1 / curv.max():.2f} m", fontsize=9)
    ax.set_aspect("equal")
    ax.axis("off")
for ax in np.ravel(axes)[len(seeds):]:
    ax.axis("off")

out = ROOT / f"outputs/track_preview_{args.track_type}.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(out, dpi=90)
print(f"saved {out}")
