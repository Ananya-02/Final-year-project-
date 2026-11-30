"""Why does a MADPHash-lite layer get no gradient? Random against pretrained weights, made-up images."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines.madphash_lite import MadpHashLite, to_batch, triplet_losses  # noqa: E402


def picture(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
    big = np.asarray(Image.fromarray(small).resize((512, 384), Image.Resampling.BICUBIC), dtype=np.float32)
    return Image.fromarray(np.clip(big + rng.normal(0, 8, big.shape), 0, 255).astype(np.uint8))


def main() -> None:
    torch.set_num_threads(4)
    batch = to_batch([picture(i) for i in range(6)])
    for pretrained in (False, True):
        torch.manual_seed(0)
        model = MadpHashLite(pretrained=pretrained)
        for seed in (0, 1, 2):
            # new tamper heads: shows whether the result depends on one unlucky random start
            torch.manual_seed(seed)
            for layer in model.tamper:
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
            model.train()
            model.zero_grad()
            features = model.backbone(batch)
            h = model.hash_layer(features)
            triplet_losses(model, *h.split(2))["total"].backward()
            grads = {"backbone first layer": next(model.backbone.parameters()).grad,
                     "hash layer": model.hash_layer.weight.grad,
                     "tamper first layer": model.tamper[0].weight.grad,
                     "tamper last layer": model.tamper[2].weight.grad}
            diff = (h[:2] - h[2:4]).abs().detach()
            active = (model.tamper[0](diff) > 0).float().mean()
            print(f"pretrained={pretrained} head seed={seed}: feature std over images "
                  f"{float(features.detach().std(0).mean()):.2e}, mean hash difference {float(diff.mean()):.2e}, "
                  f"active tamper units {float(active):.2f}")
            print("   gradient sums: " + ", ".join(f"{k} {float(g.abs().sum()):.2e}" for k, g in grads.items()))


if __name__ == "__main__":
    main()
