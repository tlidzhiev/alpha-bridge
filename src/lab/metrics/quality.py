"""Per-image qualitative image restoration metrics.

All metrics follow the `PerImageMetric` API (`per_image`, `update`, `compute`, `reset`, `__call__`)
and operate on RGB tensors in `[-1, 1]`, reporting values on the standard `[0, 1]` scale:

- `ImagePSNR`  — PSNR (dB) over `'all'`, `'watermark'`, or `'background'` pixels
- `ImageMAE`   — MAE over `'all'`, `'watermark'`, or `'background'` pixels
- `ImageRMSE`  — RMSE over `'all'`, `'watermark'`, or `'background'` pixels
- `ImageSSIM`  — full-image SSIM
- `ImageLPIPS` — full-image LPIPS (`'alex'`, `'vgg'`, or `'squeeze'`)
"""

from typing import Any, Literal

import torch
import torch.nn.functional as F
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from .base import PerImageMetric

type Region = Literal['all', 'watermark', 'background']
type LpipsNet = Literal['alex', 'vgg', 'squeeze']


def _to_unit(x: torch.Tensor) -> torch.Tensor:
    """Convert an RGB tensor from [-1, 1] to [0, 1] in float32."""
    return ((x.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def _region_mask(
    alpha: torch.Tensor | None,
    region: Region,
    eps: float,
    band: int,
) -> torch.Tensor | None:
    """Build a (B, 1, H, W) float mask for `region`, or return None if alpha is missing."""
    if alpha is None:
        return None
    alpha_f = alpha.float()
    if alpha_f.ndim == 3:
        alpha_f = alpha_f.unsqueeze(1)
    wm = (alpha_f > eps).float()
    if region == 'watermark':
        return wm
    if band > 0:
        return 1.0 - F.max_pool2d(wm, kernel_size=2 * band + 1, stride=1, padding=band)
    return 1.0 - wm


class _ImageRegionMetric(PerImageMetric):
    """
    Base class for pixel-wise image restoration metrics computed over a region:

    region='all'        — every pixel;
    region='watermark'  — pixels with GT alpha > eps;
    region='background' — pixels outside the watermark dilated by `band` px.
    Images without pixels in the region (or without `alpha`) are marked as NaN and skipped.
    """

    def __init__(
        self,
        region: Region = 'all',
        eps: float = 0.02,
        band: int = 2,
        pred_key: str = 'restored',
        target_key: str = 'clean',
        name: str | None = None,
    ) -> None:
        if region not in ('all', 'watermark', 'background'):
            raise ValueError(f'Unsupported region: {region!r}')
        self.region: Region = region
        self.eps = eps
        self.band = band
        self.pred_key = pred_key
        self.target_key = target_key
        super().__init__(name=name)

    def _masked_mean(self, err: torch.Tensor, alpha: torch.Tensor | None) -> torch.Tensor:
        if self.region == 'all':
            return err.flatten(1).mean(1)
        mask = _region_mask(alpha, self.region, self.eps, self.band)
        if mask is None:
            return torch.full((err.shape[0],), torch.nan, device=err.device, dtype=torch.float32)
        area = mask.flatten(1).sum(1)
        denom = (area * err.shape[1]).clamp_min(1.0)
        values = (err * mask).flatten(1).sum(1) / denom
        return torch.where(area > 0, values, torch.nan)


class ImagePSNR(_ImageRegionMetric):
    """PSNR (dB, on [0, 1] scale) between `pred_key` and `target_key` in `region`."""

    def per_image(self, **batch: Any) -> torch.Tensor:
        pred = _to_unit(batch[self.pred_key])
        target = _to_unit(batch[self.target_key])
        mse = self._masked_mean((pred - target).square(), batch.get('alpha'))
        return -10.0 * torch.log10(mse.clamp_min(1e-10))


class ImageMAE(_ImageRegionMetric):
    """MAE (on [0, 1] scale) between `pred_key` and `target_key` in `region`."""

    def per_image(self, **batch: Any) -> torch.Tensor:
        pred = _to_unit(batch[self.pred_key])
        target = _to_unit(batch[self.target_key])
        return self._masked_mean((pred - target).abs(), batch.get('alpha'))


class ImageRMSE(_ImageRegionMetric):
    """RMSE (on [0, 1] scale) between `pred_key` and `target_key` in `region`."""

    def per_image(self, **batch: Any) -> torch.Tensor:
        pred = _to_unit(batch[self.pred_key])
        target = _to_unit(batch[self.target_key])
        mse = self._masked_mean((pred - target).square(), batch.get('alpha'))
        return mse.sqrt()


class ImageSSIM(PerImageMetric):
    """Full-image SSIM (on [0, 1] scale) between `pred_key` and `target_key`."""

    def __init__(
        self,
        pred_key: str = 'restored',
        target_key: str = 'clean',
        name: str | None = None,
    ) -> None:
        self.pred_key = pred_key
        self.target_key = target_key
        super().__init__(name=name)

    def per_image(self, **batch: Any) -> torch.Tensor:
        pred = _to_unit(batch[self.pred_key])
        target = _to_unit(batch[self.target_key])
        ssim = structural_similarity_index_measure(pred, target, data_range=1.0, reduction='none')
        assert isinstance(ssim, torch.Tensor)
        return ssim.reshape(-1)


class ImageLPIPS(PerImageMetric):
    """Full-image LPIPS perceptual distance between `pred_key` and `target_key`."""

    def __init__(
        self,
        net_type: LpipsNet = 'alex',
        pred_key: str = 'restored',
        target_key: str = 'clean',
        name: str | None = None,
    ) -> None:
        if net_type not in ('alex', 'vgg', 'squeeze'):
            raise ValueError(f'Unsupported LPIPS net_type: {net_type!r}')
        self.net_type: LpipsNet = net_type
        self.pred_key = pred_key
        self.target_key = target_key
        self._lpips: LearnedPerceptualImagePatchSimilarity | None = None
        super().__init__(name=name)

    def _get_lpips(self, device: torch.device) -> LearnedPerceptualImagePatchSimilarity:
        if self._lpips is None:
            self._lpips = LearnedPerceptualImagePatchSimilarity(
                net_type=self.net_type,
                reduction='none',
                normalize=False,
            ).eval()
        if next(self._lpips.parameters()).device != device:
            self._lpips = self._lpips.to(device)
        return self._lpips

    def per_image(self, **kwargs) -> torch.Tensor:
        pred = kwargs[self.pred_key].float().clamp(-1.0, 1.0)
        target = kwargs[self.target_key].float().clamp(-1.0, 1.0)
        lpips = self._get_lpips(pred.device)
        lpips.reset()
        lpips.update(pred, target)
        return lpips.compute().reshape(-1)
