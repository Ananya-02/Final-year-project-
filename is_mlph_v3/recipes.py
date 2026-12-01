"""Every v3 image is described by a short recipe string and made in memory. No variant is stored on disk.

A recipe depends only on its text and the source files, so it always gives the same image:
  ref                      the canonical reference
  v2:<op>                  a benign variant of v2 (for example v2:jpeg50)
  benign:<family>:<seed>   a wider benign change (augment.py)
  hard:<name>              a fixed strong benign change, for validation and tests
  file                     the canonical query file (an edit or a stored harmless copy)
  edit+:<seed>             the query file after ordinary processing (the mask still fits)
  ai:<model>:full          an AI round trip of the whole reference (harmless)
  ai:<model>:spliced       the same, used only inside the mask (harmless)
  made:<seed>              a made-up edit that uses an object from the donor photo
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from is_mlph.data import images as im_ops
from is_mlph.data.masks import load_mask, mask_grid
from is_mlph.data.vae_regen import splice
from is_mlph.utils.config import ROOT
from is_mlph_v3 import augment

HARD = {
    "blur2": lambda im: im_ops.blur(im, 2.0), "resize25": lambda im: im_ops.resize_back(im, 0.25),
    "crop25": lambda im: im_ops.crop_lines(im, 25), "crop50": lambda im: im_ops.crop_lines(im, 50),
    "noise8": lambda im: im_ops.noise(im, 8), "jpeg40": lambda im: im_ops.jpeg(im, 40),
}


def open_image(path: str) -> Image.Image:
    with Image.open(ROOT / path) as im:
        im.load()
        return im.convert("RGB")


def safe_mask(path: str, kind: str) -> np.ndarray:
    mask = load_mask(Path(ROOT / path), kind)
    if not mask.any():
        raise ValueError(f"empty mask: {path}")
    return mask


@dataclass
class Job:
    """One image to make. mask_* belong to the query, donor_* only to made-up edits."""
    image_id: str
    recipe: str
    query_path: str = ""
    mask_path: str = ""
    mask_kind: str = ""
    donor_path: str = ""
    donor_mask: str = ""
    donor_mask_kind: str = ""


@dataclass
class Made:
    image: Image.Image
    mask: np.ndarray | None     # only for edits; None means that no area is known to be edited


class Maker:
    """Makes the images of one photo. `models` maps names such as 'taesd' to AI round trips."""

    def __init__(self, ref_path: str, models: dict | None = None) -> None:
        self.raw = open_image(ref_path)
        self.ref = im_ops.canonical(self.raw)
        self.models = models or {}
        self._trips: dict[str, Image.Image] = {}

    def trip(self, name: str) -> Image.Image:
        if name not in self._trips:
            self._trips[name] = self.models[name](self.ref)
        return self._trips[name]

    def make(self, job: Job) -> Made | None:
        """None means that no visible edit could be made. This happens only for made-up edits."""
        kind, _, rest = job.recipe.partition(":")
        if kind == "ref":
            return Made(self.ref, None)
        if kind == "v2":
            return Made(im_ops.make_variant(self.raw, rest, self.ref), None)
        if kind == "benign":
            family, seed = rest.split(":")
            return Made(augment.benign(self.ref, family, np.random.default_rng(int(seed))), None)
        if kind == "hard":
            return Made(HARD[rest](self.ref), None)
        if kind in ("file", "edit+"):
            image = im_ops.canonical(open_image(job.query_path))
            if kind == "edit+":
                image, _ = augment.process_edit(image, np.random.default_rng(int(rest)))
            return Made(image, safe_mask(job.mask_path, job.mask_kind) if job.mask_path else None)
        if kind == "ai":
            name, where = rest.split(":")
            if where == "full":
                return Made(self.trip(name), None)
            if where == "spliced":
                return Made(splice(self.ref, self.trip(name), safe_mask(job.mask_path, job.mask_kind)), None)
        if kind == "made":
            donor = im_ops.canonical(open_image(job.donor_path))
            regen = self.models.get("taesd")
            out = augment.made_up_edit(self.ref, donor, safe_mask(job.donor_mask, job.donor_mask_kind),
                                       np.random.default_rng(int(rest)), regen)
            return None if out is None else Made(out[0], out[1])
        raise ValueError(f"unknown recipe: {job.recipe}")


def grid_of(made: Made, grid: int) -> np.ndarray | None:
    return None if made.mask is None else mask_grid(made.mask, grid)


SDXL_VAE = ("stabilityai/sdxl-vae", "6f5909a7e596173e25d4e97b07fd19cdf9611c76")      # MIT


def sdxl_round_trip():
    """v2's round-trip class with one fixed version of the SDXL VAE. Only for tests, never for training."""
    from huggingface_hub import snapshot_download

    from is_mlph.data.vae_regen import VaeRoundTrip

    name, revision = SDXL_VAE
    return VaeRoundTrip(snapshot_download(name, revision=revision, token=False, allow_patterns=[
        "config.json", "diffusion_pytorch_model.safetensors"]))


class TinyRoundTrip:
    """TAESD, a small autoencoder (MIT licence). A second kind of harmless AI copy, used in training."""

    def __init__(self, name: str = "madebyollin/taesd", revision: str | None = None) -> None:
        from diffusers import AutoencoderTiny

        self.model = AutoencoderTiny.from_pretrained(name, revision=revision).eval().requires_grad_(False)

    def __call__(self, img: Image.Image) -> Image.Image:
        import torch

        from is_mlph.data.vae_regen import pad_to_multiple

        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        h, w = arr.shape[:2]
        x = torch.from_numpy(pad_to_multiple(arr)).permute(2, 0, 1).unsqueeze(0)
        with torch.inference_mode():
            out = self.model.decode(self.model.encode(x).latents).sample
        out = out[0, :, :h, :w].permute(1, 2, 0).clamp(-1, 1).numpy()
        return Image.fromarray(np.round((out + 1) * 127.5).astype(np.uint8))
