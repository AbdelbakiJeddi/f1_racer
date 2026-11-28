"""CNN track-state estimator: camera frame -> [e_lat, e_heading] plus their uncertainty.

Drop-in replacement for the hand-written detector's output. Trained on oracle labels with
scripts/train_cnn.py. Only depends on torch, so it loads outside Isaac Sim.
"""

from __future__ import annotations

import torch
from torch import nn


class TrackCNN(nn.Module):
    """Input (N, H, W, 3) uint8 frames. Output (N, 2) means and (N, 2) log-variances.

    The sky above the horizon carries no track information, so rows [crop_top, H) are used.
    Features are flattened, not pooled: where a line sits in the image is the signal.
    """

    def __init__(self, height: int = 128, width: int = 128, crop_top: int = 40):
        super().__init__()
        self.crop_top = crop_top
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ELU(),
        )
        with torch.no_grad():
            flat = self.features(torch.zeros(1, 3, height - crop_top, width)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(flat, 128), nn.ELU(), nn.Linear(128, 4))

    def preprocess(self, frames: torch.Tensor) -> torch.Tensor:
        x = frames[:, self.crop_top:].permute(0, 3, 1, 2).float() / 255.0
        return x - 0.5

    def forward(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.head(self.features(self.preprocess(frames)))
        return out[:, :2], out[:, 2:].clamp(-10.0, 5.0)

    @staticmethod
    def confidence(log_var: torch.Tensor) -> torch.Tensor:
        """Map the predicted lateral log-variance to a 0..1 confidence, like the detector's."""
        # TODO(human): turn log_var[:, 0] (log of the variance of e_lat, in normalised units)
        # into a (N, 1) confidence in [0, 1]: 1 = sure, 0 = no idea.
        raise NotImplementedError

    @torch.no_grad()
    def detect(self, frames: torch.Tensor) -> torch.Tensor:
        """(N, 3) [e_lat, e_heading, confidence], the detector's output layout."""
        mean, log_var = self(frames)
        return torch.cat([mean[:, :1].clamp(-1.0, 1.0), mean[:, 1:], self.confidence(log_var)], dim=-1)
