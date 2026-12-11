import torch
from torch import nn


class UInt8ToSigned(nn.Module):
    """Map a uint8 image in [0, 255] to float in [-1, 1]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) uint8. Returns float32 of the same shape."""
        return x.float() / 127.5 - 1.0


class UInt8ToUnit(nn.Module):
    """Map a uint8 map in [0, 255] to float in [0, 1] (e.g. alpha)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) uint8. Returns float32 of the same shape."""
        return x.float() / 255.0
