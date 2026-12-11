from typing import Any, Literal

import torch
import torch.nn.functional as F

from .base import BaseMetric


class _PerImageMean(BaseMetric):
    """
    A metric computed per image and averaged over all images since the last reset,
    so every image weighs the same regardless of its watermark size.
    """

    def __init__(self, name: str | None = None) -> None:
        super().__init__(name=name)
        self.reset()

    def per_image(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Metric value of every image in the batch, shape (B,)."""
        raise NotImplementedError

    @torch.no_grad()
    def __call__(self, **batch) -> torch.Tensor:
        return self.per_image(**batch).mean()

    @torch.no_grad()
    def update(self, **batch) -> None:
        values = self.per_image(**batch)
        self._sum = self._sum + values.sum()
        self._count += values.numel()

    def compute(self) -> torch.Tensor | float:
        return self._sum / self._count if self._count > 0 else 0.0

    def reset(self) -> None:
        self._sum: torch.Tensor | float = 0.0
        self._count = 0


class AlphaMAE(_PerImageMean):
    """
    Mean absolute error of the predicted alpha inside a region of the image.

    region='watermark'  — pixels with GT alpha > eps: how well the watermark is found;
    region='background' — the other pixels, beyond a band of `band` px around the watermark:
                          false positives that would damage a clean image;
    region='all'        — every pixel.
    Images without pixels in the region are skipped.
    """

    def __init__(
        self,
        region: Literal['watermark', 'background', 'all'] = 'watermark',
        eps: float = 0.02,
        band: int = 2,
        name: str | None = None,
    ) -> None:
        assert region in ('watermark', 'background', 'all'), region
        self.region, self.eps, self.band = region, eps, band
        super().__init__(name=name)

    def per_image(self, alpha: torch.Tensor, alpha_hat: torch.Tensor, **kwargs) -> torch.Tensor:
        alpha, alpha_hat = alpha.float(), alpha_hat.float()
        err = (alpha_hat - alpha).abs()
        wm = (alpha > self.eps).float()
        if self.region == 'watermark':
            mask = wm
        elif self.region == 'background':
            r = self.band
            mask = 1 - F.max_pool2d(wm, 2 * r + 1, stride=1, padding=r)
        else:
            mask = torch.ones_like(alpha)
        area = mask.flatten(1).sum(1)
        values = (err * mask).flatten(1).sum(1) / area.clamp_min(1)
        return values[area > 0]


class RemovalPSNR(_PerImageMean):
    """
    PSNR (on [0, 1] scale) of the image restored by inverting J = (1 - a) * X + a * W,
    against the clean image:

        X_rec = (J - a * W) / (1 - a)

    source='pred'  — with the predicted alpha and W (the model quality);
    source='gt'    — with GT alpha and W: the ceiling of the inversion, below infinity because
                     `corrupted` is degraded after compositing and opaque pixels (a -> 1) carry no
                     information about X;
    source='input' — the corrupted image itself, without removal (the floor).
    1 - a is clamped to `min_transmission`, X_rec to the valid range.
    """

    def __init__(
        self,
        source: Literal['pred', 'gt', 'input'] = 'pred',
        min_transmission: float = 0.05,
        name: str | None = None,
    ) -> None:
        assert source in ('pred', 'gt', 'input'), source
        self.source, self.min_transmission = source, min_transmission
        super().__init__(name=name)

    def per_image(
        self,
        corrupted: torch.Tensor,
        clean: torch.Tensor,
        alpha: torch.Tensor,
        watermark: torch.Tensor,
        alpha_hat: torch.Tensor,
        watermark_hat: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        J, X = corrupted.float(), clean.float()
        if self.source == 'input':
            X_rec = J
        else:
            a, W = (alpha_hat, watermark_hat) if self.source == 'pred' else (alpha, watermark)
            a, W = a.float(), W.float()
            X_rec = (J - a * W) / (1 - a).clamp_min(self.min_transmission)
        X_rec = X_rec.clamp(-1, 1)
        # [-1, 1] -> [0, 1]: the squared error is divided by 4
        mse = ((X_rec - X) ** 2).flatten(1).mean(1) / 4
        return -10 * torch.log10(mse.clamp_min(1e-10))
