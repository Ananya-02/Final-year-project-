"""v3's recipes plus the base-paper settings (Steinebach and Yannikos, ARES 2025): every JPEG quality and crop.

  base:jpeg<Q>   JPEG of the canonical reference at quality Q (as v2:jpeg50 and hard:jpeg40 in v3)
  base:crop<N>   N lines removed at the upper left, scaled from a 1024-pixel image (as v2:crop10, hard:crop25)

Every other recipe is made by v3's Maker, unchanged. base:jpeg50 is the same image as v2:jpeg50, and
base:crop25 the same as hard:crop25, which R4 uses as a check. On a canonical image (long side 512), crop 1
and crop 2 both remove one line, so they are the same image and are reported as one setting.
"""
from is_mlph.data import images as im_ops
from is_mlph_v3.recipes import Job, Made, Maker

BASE_JPEG = (100, 90, 85, 80, 75, 70, 60, 50)     # the qualities listed in the base paper (as scripts/reproduce_base.py)
BASE_CROP = (1, 2, 5, 10, 25, 50)
BASE_OPS = tuple(f"jpeg{q}" for q in BASE_JPEG) + tuple(f"crop{n}" for n in BASE_CROP)


class V4Maker(Maker):
    def make(self, job: Job) -> Made | None:
        kind, _, rest = job.recipe.partition(":")
        if kind != "base":
            return super().make(job)
        if rest not in BASE_OPS:
            raise ValueError(f"unknown base-paper setting: {job.recipe}")
        level = int(rest[4:])
        image = im_ops.jpeg(self.ref, level) if rest.startswith("jpeg") else im_ops.crop_lines(self.ref, level)
        return Made(image, None)
