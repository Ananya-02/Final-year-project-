"""Raw CLIP semantic delta: 1 - cosine similarity of the edited region, reference against query."""
import numpy as np
from PIL import Image
import torch


def mask_box(mask: np.ndarray, margin: float = 0.15, min_side: float = 0.1) -> tuple[float, ...] | None:
    """Box around the mask in 0-1 coordinates (left, top, right, bottom), or None for an empty mask.

    Each side grows by margin * box size. Very small boxes are widened to min_side, so CLIP gets
    some context. Relative coordinates let the same box be used on images of different sizes.
    """
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    out = []
    for low, high, size in ((xs.min(), xs.max() + 1, mask.shape[1]), (ys.min(), ys.max() + 1, mask.shape[0])):
        a, b = low / size, high / size
        centre = (a + b) / 2
        half = max((b - a) * (0.5 + margin), min_side / 2)
        out.append((float(max(0.0, centre - half)), float(min(1.0, centre + half))))
    (left, right), (top, bottom) = out
    return left, top, right, bottom


def crop_box(img: Image.Image, box: tuple[float, ...]) -> Image.Image:
    left, top, right, bottom = box
    x0, y0 = int(left * img.width), int(top * img.height)
    x1 = max(x0 + 1, int(np.ceil(right * img.width)))
    y1 = max(y0 + 1, int(np.ceil(bottom * img.height)))
    return img.crop((x0, y0, min(x1, img.width), min(y1, img.height)))


class ClipDelta:
    """CLIP ViT-B/16 image encoder. It is not the DINOv2 backbone, so the labels are independent of it."""

    def __init__(self, name: str, pretrained: str) -> None:
        import open_clip

        model, _, self.preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
        self.model = model.eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, refs: list[Image.Image], queries: list[Image.Image]) -> np.ndarray:
        # Resize to a square first. CLIP's own centre crop could cut the edited area out of a long box.
        batch = torch.stack([self.preprocess(im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))
                             for im in refs + queries])
        emb = torch.nn.functional.normalize(self.model.encode_image(batch), dim=-1)
        a, b = emb[:len(refs)], emb[len(refs):]
        return (1 - (a * b).sum(-1)).clamp(min=0).numpy()
