"""MADPHash-lite: a REDUCED REIMPLEMENTATION, written only from the project's short description.

EfficientNet-B0, a 64-value real hash, L2 distance, two triplet losses (margins 1 and 5) and a tamper
head. The original paper and code were not checked, and training is much smaller. Its scores say
nothing about the published MADPHash and must always be called a reduced reimplementation.

Choices made here, because the description does not give them:
- margin 1: the benign copy must be closer to its reference than an edit of the same photo;
- margin 5: the benign copy must be closer to its reference than a different photo;
- the tamper head sees the absolute difference of the two hashes (edit = 1, benign = 0).
"""
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from is_mlph.data.images import model_input

HASH_VALUES = 64
STORED_BITS = HASH_VALUES * 32   # stored as 32-bit numbers
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_batch(images: list[Image.Image]) -> torch.Tensor:
    """The images must already be canonical, as for every other method."""
    arr = np.stack([np.asarray(model_input(im), dtype=np.float32) for im in images]) / 255.0
    return (torch.from_numpy(arr).permute(0, 3, 1, 2) - MEAN) / STD


class MadpHashLite(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        net.classifier = nn.Identity()
        self.backbone = net
        self.hash_layer = nn.Linear(1280, HASH_VALUES)
        self.tamper = nn.Sequential(nn.Linear(HASH_VALUES, 32), nn.ReLU(), nn.Linear(32, 1))

    def train(self, mode: bool = True) -> "MadpHashLite":
        """Batch-norm statistics stay frozen, because the batches are very small."""
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def hashes(self, x: torch.Tensor) -> torch.Tensor:
        return self.hash_layer(self.backbone(x))

    def tamper_logit(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.tamper((a - b).abs()).squeeze(-1)


def triplet_losses(model: MadpHashLite, ref: torch.Tensor, benign: torch.Tensor, edit: torch.Tensor,
                   margin_edit: float = 1.0, margin_other: float = 5.0) -> dict[str, torch.Tensor]:
    """Hashes of matching rows. The 'different photo' is the next row, so every row is another photo."""
    if len(ref) < 2:
        raise ValueError("at least two photos are needed")
    other = ref.roll(1, 0)
    edit_term = F.triplet_margin_loss(ref, benign, edit, margin=margin_edit)
    other_term = F.triplet_margin_loss(ref, benign, other, margin=margin_other)
    logits = torch.cat([model.tamper_logit(benign, ref), model.tamper_logit(edit, ref)])
    target = torch.cat([torch.zeros(len(ref)), torch.ones(len(ref))])
    tamper = F.binary_cross_entropy_with_logits(logits, target)
    return {"edit": edit_term, "other": other_term, "tamper": tamper,
            "total": edit_term + other_term + tamper}
