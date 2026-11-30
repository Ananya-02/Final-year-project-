"""Harmless regeneration: a Stable Diffusion VAE round trip, without a prompt or a content edit.

The VAE changes textures and can distort small faces and text, so "harmless" is an assumption. It is
checked with contact sheets and CLIP deltas. It is also a narrower class than full diffusion
regeneration, which must be stated with the results.
"""
import numpy as np
from PIL import Image, ImageFilter
import torch

BLUR_RADIUS = 4  # same feather radius as the mid-sem pipeline


def pad_to_multiple(arr: np.ndarray, multiple: int = 8) -> np.ndarray:
    """Edge-pad the bottom and right of [H, W, C]. Crop back to the old size afterwards."""
    h, w = arr.shape[:2]
    return np.pad(arr, ((0, -h % multiple), (0, -w % multiple), (0, 0)), mode="edge")


def splice(original: Image.Image, regenerated: Image.Image, mask: np.ndarray) -> Image.Image:
    """Keep the regenerated pixels only inside the mask, with a soft edge.

    The mask may have another size than the images. It is resized to match. Pixels more than a few
    blur radii outside the mask stay exactly as in the original.
    """
    if original.size != regenerated.size:
        raise ValueError("the original and the regenerated image must have the same size")
    soft = Image.fromarray(mask.astype(np.uint8) * 255).resize(original.size, Image.Resampling.BILINEAR)
    soft = soft.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    return Image.composite(regenerated, original, soft)


class VaeRoundTrip:
    def __init__(self, name: str) -> None:
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained(name).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, img: Image.Image) -> Image.Image:
        """img must already be canonical. Uses the latent mean, so the result is repeatable."""
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        h, w = arr.shape[:2]
        x = torch.from_numpy(pad_to_multiple(arr)).permute(2, 0, 1).unsqueeze(0)
        out = self.vae.decode(self.vae.encode(x).latent_dist.mode()).sample
        out = out[0, :, :h, :w].permute(1, 2, 0).clamp(-1, 1).numpy()
        return Image.fromarray(np.round((out + 1) * 127.5).astype(np.uint8))
