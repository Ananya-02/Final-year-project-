"""DINOv2 at a fixed version, on CPU or GPU, with the same preprocessing as v2 and v3.

On a GPU, TF32 is switched off so that the model computes in full fp32, as on the CPU. Results from the two
machines are still not bit-identical, so v4 compares models only with a baseline made on the same machine.
"""
import torch

from is_mlph.models.backbone import DinoBackbone

DINO = ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056")   # the version v3 used


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    return device


class Backbone(DinoBackbone):
    def __init__(self, size: int = 448, device: str = "auto", name: str = DINO[0], revision: str = DINO[1]):
        from transformers import AutoModel

        self.device = pick_device(device)
        self.model = AutoModel.from_pretrained(name, revision=revision).eval().requires_grad_(False)
        self.model.to(self.device)
        self.size = size
        self.patch = self.model.config.patch_size
        if size % self.patch:
            raise ValueError(f"input size {size} is not a multiple of the patch size {self.patch}")
        self.grid = size // self.patch
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @torch.inference_mode()
    def tokens(self, images) -> torch.Tensor:
        """Last hidden state [N, 1 + grid*grid, D] on the CPU, in fp32."""
        x = self.preprocess(images).to(self.device)
        return self.model(pixel_values=x).last_hidden_state.float().cpu()
