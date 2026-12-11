from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from lab.utils.io import get_root

from ..base import BaseModel
from .ffc import FFCResNetGenerator


class LaMa(BaseModel):
    """
    Big-LaMa inpainting model adapted to the alpha-bridge tensor conventions.

    Forward contract:
        corrupted : (B, 3, H, W) in [-1, 1] (H, W divisible by 8)
        mask      : (B, 1, H, W) or (B, H, W) in [0, 1], where 1 marks pixels to inpaint

    Output:
        inpainted : (B, 3, H, W) in [-1, 1] — `mask * predicted + (1 - mask) * corrupted`
        predicted : (B, 3, H, W) in [-1, 1] — raw generator output before compositing

    For standalone inference in LaMa's native [0, 1] range, use `inpaint(image, mask)`.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        mask_threshold: float = 0.02,
        binarize_mask: bool = True,
        mask_dilate: int = 0,
        freeze: bool = False,
    ) -> None:
        super().__init__()
        self.mask_threshold = mask_threshold
        self.binarize_mask = binarize_mask
        self.mask_dilate = mask_dilate
        self.generator = FFCResNetGenerator()

        if checkpoint_path is not None:
            self.load_pretrained(checkpoint_path)

        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    def load_pretrained(self, path: str | Path) -> None:
        """Load generator weights from a `.safetensors` file."""
        resolved = get_root() / path
        if not resolved.is_file():
            raise FileNotFoundError(f'LaMa checkpoint not found: {resolved}')

        state_dict = load_file(str(resolved), device='cpu')
        self.generator.load_state_dict(state_dict, strict=True)

    def _prepare_mask(self, mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        mask = mask.float()
        if self.binarize_mask:
            mask = (mask > self.mask_threshold).float()
        else:
            mask = mask.clamp(0.0, 1.0)
        if self.mask_dilate > 0:
            r = self.mask_dilate
            mask = F.max_pool2d(mask, kernel_size=2 * r + 1, stride=1, padding=r)
        return mask

    def inpaint(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run Big-LaMa in its native [0, 1] range.

        Parameters
        ----------
        image : torch.Tensor
            RGB image tensor of shape (B, 3, H, W) in [0, 1] (H, W divisible by 8).
        mask : torch.Tensor
            Mask tensor of shape (B, 1, H, W) or (B, H, W) in [0, 1], where 1 marks pixels
            to inpaint.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            `(predicted, inpainted)` tensors of shape (B, 3, H, W) in [0, 1].
        """
        mask_proc = self._prepare_mask(mask).to(device=image.device, dtype=image.dtype)
        masked_image = image * (1.0 - mask_proc)
        model_input = torch.cat((masked_image, mask_proc), dim=1)

        predicted = self.generator(model_input)
        inpainted = mask_proc * predicted + (1.0 - mask_proc) * image
        return predicted, inpainted

    def forward(
        self,
        corrupted: torch.Tensor,
        mask: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        image_01 = ((corrupted + 1.0) * 0.5).clamp(0.0, 1.0)
        predicted_01, inpainted_01 = self.inpaint(image_01, mask)
        return {
            'inpainted': inpainted_01 * 2.0 - 1.0,
            'predicted': predicted_01 * 2.0 - 1.0,
        }
