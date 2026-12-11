from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file

from lab.utils.io import get_root

from ..base import BaseModel
from ..mask import paste_back, prepare_inpaint_mask
from .adm import UNetModel


def make_beta_schedule(interval: int, beta_max: float) -> torch.Tensor:
    """
    Symmetric I2SB beta schedule (i2sb/runner.py): the first half of a linear-in-sqrt schedule
    from 1e-4 to beta_max / interval, mirrored.
    """
    betas = torch.linspace(1e-4**0.5, (beta_max / interval) ** 0.5, interval, dtype=torch.float64)
    betas = betas**2
    half = betas[: interval // 2]
    return torch.cat([half, half.flip(0)])


def gaussian_product_coef(
    sigma1: torch.Tensor, sigma2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """N(x|x0, s1^2) * N(x|x1, s2^2) = N(x | coef1 * x0 + coef2 * x1, var) (i2sb/diffusion.py)."""
    denom = sigma1**2 + sigma2**2
    return sigma2**2 / denom, sigma1**2 / denom, sigma1**2 * sigma2**2 / denom


def space_indices(num_steps: int, count: int) -> list[int]:
    """`count` evenly spaced integer steps in [0, num_steps - 1] (i2sb/util.py)."""
    assert count <= num_steps
    stride = 1.0 if count <= 1 else (num_steps - 1) / (count - 1)
    return [round(i * stride) for i in range(count)]


class I2SB(BaseModel):
    """
    Pretrained I2SB (Liu et al., 2023) inpainting checkpoint, zero-shot.

    The official checkpoints are trained on ImageNet 256x256 with free-form masks, so the image is
    downscaled to `resolution`, inpainted and upscaled back; the pixels outside the mask are kept.
    The sampler follows the official code: the bridge starts from the image with noise in the
    hole, and after every step the known pixels are reset to the input (`ddpm_sampling` with
    a mask).

    Forward contract:
        corrupted : (B, 3, H, W) in [0, 1]
        mask      : (B, 1, H, W) binary {0, 1}, where 1 marks pixels to inpaint

    Output:
        restored : (B, 3, H, W) in [0, 1] — `mask * generated + (1 - mask) * corrupted`

    The network is the ADM UNet (vendored in `adm/`); the converted checkpoint is made by
    `scripts/download_i2sb.py`.
    """

    # Buffers of the bridge, registered in __init__
    std_fwd: torch.Tensor
    std_sb: torch.Tensor
    noise_levels: torch.Tensor

    def __init__(
        self,
        checkpoint_dir: str | Path = 'checkpoints/i2sb/inpaint-freeform2030',
        nfe: int = 100,
        clip_denoise: bool = True,
        use_fp16: bool = False,
        mask_dilate: int = 0,
        seed: int = 42,
    ) -> None:
        """
        Parameters
        ----------
        checkpoint_dir : str or Path
            Directory with `model.safetensors` (EMA weights) and `config.yaml` written by
            `scripts/download_i2sb.py`, relative to the project root.
        nfe : int
            Number of network evaluations (the official default is interval - 1 = 999).
        clip_denoise : bool
            Clamp the predicted clean image to [-1, 1] at every step (`--clip-denoise`).
        use_fp16 : bool
            Run the UNet in float16 (CUDA only), as `sample.py --use-fp16`.
        mask_dilate : int
            Dilate the mask by this many pixels before inpainting.
        seed : int
            Seed of the noise in the hole (and of the sampling noise if not OT-ODE).
        """
        super().__init__()
        ckpt_dir = get_root() / checkpoint_dir
        config_path, weights_path = ckpt_dir / 'config.yaml', ckpt_dir / 'model.safetensors'
        if not (config_path.is_file() and weights_path.is_file()):
            raise FileNotFoundError(
                f'I2SB checkpoint not found in {ckpt_dir}: run scripts/download_i2sb.py'
            )
        with config_path.open() as f:
            cfg = yaml.safe_load(f)

        net = UNetModel(**cfg['unet_kwargs'], use_fp16=use_fp16)
        net.load_state_dict(load_file(str(weights_path), device='cpu'), strict=True)
        if use_fp16:
            net.convert_to_fp16()  # as `sample.py --use-fp16`: convolutions in float16
        self.net = net.eval()
        for p in self.parameters():
            p.requires_grad_(False)

        self.corrupt: str = cfg['corrupt']
        self.interval: int = cfg['interval']
        self.ot_ode: bool = cfg['ot_ode']
        self.cond_x1: bool = cfg['cond_x1']
        self.resolution: int = cfg['unet_kwargs']['image_size']
        assert 0 < nfe < self.interval, f'nfe must be in (0, {self.interval}), got {nfe}'
        self.nfe = nfe
        self.clip_denoise = clip_denoise
        self.mask_dilate = mask_dilate
        self.seed = seed
        self._generator: torch.Generator | None = None

        # Diffusion constants of the bridge (i2sb/diffusion.py), float32 as in the official code
        betas = make_beta_schedule(self.interval, cfg['beta_max'])
        std_fwd = betas.cumsum(0).sqrt()
        std_bwd = betas.flip(0).cumsum(0).flip(0).sqrt()
        _, _, var = gaussian_product_coef(std_fwd, std_bwd)
        self.register_buffer('std_fwd', std_fwd.float(), persistent=False)
        self.register_buffer('std_sb', var.sqrt().float(), persistent=False)
        # Network time of each step (i2sb/runner.py)
        noise_levels = torch.linspace(cfg['t0'], cfg['T'], self.interval) * self.interval
        self.register_buffer('noise_levels', noise_levels, persistent=False)

    def __repr__(self) -> str:
        return (
            f'{type(self).__name__}(corrupt={self.corrupt!r}, resolution={self.resolution}, '
            f'nfe={self.nfe}, ot_ode={self.ot_ode})'
        )

    def _randn_like(self, x: torch.Tensor) -> torch.Tensor:
        """Seeded noise: one generator per run, the noise depends only on the batch order."""
        if self._generator is None or self._generator.device != x.device:
            self._generator = torch.Generator(device=x.device).manual_seed(self.seed)
        return torch.randn(x.shape, generator=self._generator, device=x.device, dtype=x.dtype)

    @torch.no_grad()
    def sample(self, x1: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Bridge sampling from x1 (the image with noise in the hole, in [-1, 1]) to x0.

        A port of `Runner.ddpm_sampling` + `Diffusion.ddpm_sampling` of the official code.
        """
        cond = x1 if self.cond_x1 else None
        steps = space_indices(self.interval, self.nfe + 1)[::-1]
        xt = x1
        for prev_step, step in zip(steps[1:], steps[:-1], strict=True):
            # Network output -> predicted x0 (Runner.compute_pred_x0)
            t = self.noise_levels[step].expand(xt.shape[0])
            net_in = xt if cond is None else torch.cat([xt, cond], dim=1)
            out = self.net(net_in, t)
            std_n, std_prev = self.std_fwd[step], self.std_fwd[prev_step]
            pred_x0 = xt - std_n * out
            if self.clip_denoise:
                pred_x0 = pred_x0.clamp(-1.0, 1.0)

            # p(x_prev | x_n, x0) (Diffusion.p_posterior)
            std_delta = (std_n**2 - std_prev**2).sqrt()
            mu_x0, mu_xn, var = gaussian_product_coef(std_prev, std_delta)
            xt = mu_x0 * pred_x0 + mu_xn * xt
            if not self.ot_ode and prev_step > 0:
                xt = xt + var.sqrt() * self._randn_like(xt)

            # Reset the known pixels to the input, noised to the level of prev_step
            xt_true = x1
            if not self.ot_ode:
                xt_true = x1 + self.std_sb[prev_step] * self._randn_like(x1)
            xt = (1.0 - mask) * xt_true + mask * xt
        return xt

    @torch.no_grad()
    def inpaint(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Inpaint (B, 3, H, W) images in [0, 1] with a binary (B, 1, H, W) mask at the model
        resolution; returns the generated image at the input size.
        """
        h, w = image.shape[-2:]
        size = (self.resolution, self.resolution)
        x = F.interpolate(image.float() * 2 - 1, size=size, mode='bilinear', antialias=True)
        # A low-res pixel is a hole if any of its high-res pixels is
        m = (F.adaptive_max_pool2d(mask.float(), size) > 0).float()
        x1 = (1.0 - m) * x + m * self._randn_like(x)

        x0 = self.sample(x1, m).float().clamp(-1.0, 1.0)
        generated = F.interpolate((x0 + 1) / 2, size=(h, w), mode='bicubic').clamp(0.0, 1.0)
        return generated.to(image.dtype)

    def forward(
        self,
        corrupted: torch.Tensor,
        mask: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        mask = prepare_inpaint_mask(mask, self.mask_dilate).to(corrupted.dtype)
        restored = corrupted.clone()

        # Images with an empty mask (the 'clean' scenario) would come back unchanged: skip them
        todo = mask.flatten(1).amax(1) > 0
        if todo.any():
            generated = self.inpaint(corrupted[todo], mask[todo])
            restored[todo] = paste_back(generated, corrupted[todo], mask[todo])
        return {'restored': restored}
