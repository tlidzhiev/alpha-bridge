import torch
import torch.nn.functional as F

from ..base import BaseModel
from ..mask import paste_back, prepare_inpaint_mask


class SDXLInpaint(BaseModel):
    """
    Pretrained SDXL-Inpainting (diffusers/stable-diffusion-xl-1.0-inpainting-0.1), zero-shot.

    A baseline like LaMa: the model gets the inpainting mask, the pixels outside it are kept.
    SDXL works at 1024x1024, so the image is resized to `resolution`, inpainted and resized back.

    Forward contract:
        corrupted : (B, 3, H, W) in [0, 1]
        mask      : (B, 1, H, W) binary {0, 1}, where 1 marks pixels to inpaint

    Output:
        restored : (B, 3, H, W) in [0, 1] — `mask * generated + (1 - mask) * corrupted`
    """

    def __init__(
        self,
        model_id: str = 'diffusers/stable-diffusion-xl-1.0-inpainting-0.1',
        revision: str | None = None,
        variant: str | None = 'fp16',
        dtype: str = 'float16',
        resolution: int = 1024,
        num_inference_steps: int = 20,
        strength: float = 0.99,
        guidance_scale: float = 8.0,
        prompt: str = '',
        negative_prompt: str = '',
        mask_dilate: int = 0,
        seed: int = 42,
    ) -> None:
        """
        Parameters
        ----------
        model_id, revision, variant : str
            Hugging Face repo, its commit and weights variant ('fp16' or None for fp32 weights).
        dtype : str
            torch dtype of the pipeline ('float16', 'bfloat16' or 'float32').
        resolution : int
            Side of the square the image is resized to for SDXL (multiple of 8).
        num_inference_steps, strength, guidance_scale : int, float, float
            Sampling settings; the defaults are the ones of the model card.
        prompt, negative_prompt : str
            Text prompts, the same for every image.
        mask_dilate : int
            Dilate the mask by this many pixels before inpainting.
        seed : int
            Seed of the sampling noise.
        """
        super().__init__()
        from diffusers import StableDiffusionXLInpaintPipeline

        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            model_id,
            revision=revision,
            variant=variant,
            torch_dtype=getattr(torch, dtype),
        )
        pipe.set_progress_bar_config(disable=True)

        # Register the networks as submodules, so `.to(device)` and parameter counting see them;
        # the pipeline itself is not an nn.Module and refers to the same module objects.
        self.unet = pipe.unet
        self.vae = pipe.vae
        self.text_encoder = pipe.text_encoder
        self.text_encoder_2 = pipe.text_encoder_2
        self.pipe = pipe
        for p in self.parameters():
            p.requires_grad_(False)

        self.model_id = model_id
        self.resolution = resolution
        self.num_inference_steps = num_inference_steps
        self.strength = strength
        self.guidance_scale = guidance_scale
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.mask_dilate = mask_dilate
        self.seed = seed
        self._generator: torch.Generator | None = None

    def __repr__(self) -> str:
        # The full module tree of SDXL is thousands of lines long
        return f'{type(self).__name__}(model_id={self.model_id!r}, resolution={self.resolution})'

    def _get_generator(self, device: torch.device) -> torch.Generator:
        """One generator per run, seeded once: the noise depends only on the batch order."""
        if self._generator is None or self._generator.device != device:
            self._generator = torch.Generator(device=device).manual_seed(self.seed)
        return self._generator

    @torch.no_grad()
    def inpaint(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Inpaint (B, 3, H, W) images in [0, 1] with a binary (B, 1, H, W) mask.
        """
        h, w = image.shape[-2:]
        size = (self.resolution, self.resolution)
        image_hr = F.interpolate(image.float(), size=size, mode='bicubic').clamp(0.0, 1.0)
        mask_hr = F.interpolate(mask, size=size, mode='nearest')

        batch_size = image.shape[0]
        generated = self.pipe(
            prompt=[self.prompt] * batch_size,
            negative_prompt=[self.negative_prompt] * batch_size,
            image=image_hr,
            mask_image=mask_hr,
            height=self.resolution,
            width=self.resolution,
            strength=self.strength,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            generator=self._get_generator(image.device),
            output_type='pt',
        ).images
        generated = F.interpolate(
            generated.float(), size=(h, w), mode='bicubic', antialias=True
        ).clamp(0.0, 1.0)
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
