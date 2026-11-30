"""Frozen DINOv2 features: one CLS token and a grid of patch tokens per image."""
import numpy as np
from PIL import Image
import torch

from is_mlph.data.images import model_input


class DinoBackbone:
    def __init__(self, name: str = "facebook/dinov2-small", size: int = 224) -> None:
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(name).eval().requires_grad_(False)
        self.size = size
        self.patch = self.model.config.patch_size
        if size % self.patch:
            raise ValueError(f"input size {size} is not a multiple of the patch size {self.patch}")
        self.grid = size // self.patch
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def preprocess(self, images: list[Image.Image]) -> torch.Tensor:
        """Images must already have been through canonical() and any benign change."""
        arr = np.stack([np.asarray(model_input(im, self.size), dtype=np.float32) for im in images])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2) / 255.0
        return (x - self.mean) / self.std

    def tokens_from_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """Differentiable. pixels: [N, 3, size, size] from 0 to 1, before normalisation (white-box test)."""
        return self.model(pixel_values=(pixels - self.mean) / self.std).last_hidden_state

    @torch.inference_mode()
    def extract(self, images: list[Image.Image]) -> np.ndarray:
        """Returns fp16 [N, 1 + grid*grid, dim]. Index 0 is CLS. The model itself runs in fp32."""
        tokens = self.model(pixel_values=self.preprocess(images)).last_hidden_state
        expected = 1 + self.grid ** 2
        if tokens.shape[1] != expected:
            raise ValueError(f"got {tokens.shape[1]} tokens, expected {expected}")
        return tokens.numpy().astype(np.float16)
