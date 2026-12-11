import torch
from torch import nn


class NormalizeImage(nn.Module):
    """
    Normalize an RGB image from [-1, 1] with per-channel `mean` and `std`.

    The image is first mapped to [0, 1], then standardized (ImageNet statistics by default).

    Parameters
    ----------
    mean : list[float] | tuple[float, ...], optional
        Per-channel mean of the RGB image, in [0, 1] scale.
    std : list[float] | tuple[float, ...], optional
        Per-channel std of the RGB image, in [0, 1] scale.
    """

    def __init__(
        self,
        mean: list[float] | tuple[float, ...],
        std: list[float] | tuple[float, ...],
    ) -> None:
        super().__init__()
        self.register_buffer('mean', torch.tensor(list(mean)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(list(std)).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) in [-1, 1]. Returns the normalized tensor of the same shape."""
        return ((x + 1.0) / 2.0 - self.mean) / self.std  # ty:ignore[unsupported-operator]
