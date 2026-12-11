import torch
import torch.nn.functional as F


def prepare_inpaint_mask(mask: torch.Tensor, dilate: int = 0) -> torch.Tensor:
    """
    Inpainting mask as float (B, 1, H, W) in {0, 1}, optionally dilated by `dilate` px.

    1 marks pixels to inpaint. A (B, H, W) mask gets the channel dimension.
    """
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    mask = mask.float()
    if dilate > 0:
        mask = F.max_pool2d(mask, kernel_size=2 * dilate + 1, stride=1, padding=dilate)
    return mask


def paste_back(generated: torch.Tensor, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Generated pixels inside the mask, the original image outside it."""
    return mask * generated + (1.0 - mask) * image
