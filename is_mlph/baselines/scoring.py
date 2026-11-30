"""Baseline scores for one reference and its queries. A higher score means a larger change."""
import cv2
import numpy as np
from PIL import Image

from is_mlph.baselines.classical import BASELINES
from is_mlph.data.images import model_input

# Stored size in bits. The PhotoDNA approximation stores 144 bytes. Sharpness is not a hash.
BITS = {"blockhash": 256, "rhash": 256, "iscc": 64, "photodna_approx": 144 * 8, "pdq": 256,
        "dino_cls_sign": 384, "dino_patch_sign": 256 * 384, "sharpness": None}
# No legitimate model files were provided, so it is not run and nothing is used in its place.
NOT_AVAILABLE = ("neuralhash",)


def sharpness(img: Image.Image) -> float:
    gray = np.asarray(model_input(img).convert("L"), dtype=np.float32)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var()) + 1e-3


class PhotoScorer:
    """Hashes one reference once and scores any number of queries against it."""

    def __init__(self, ref: Image.Image, ref_tokens: np.ndarray) -> None:
        self.methods = {name: cls() for name, cls in BASELINES.items()}
        self.ref_hash = {name: m.hash(ref) for name, m in self.methods.items()}
        self.ref_sharpness = sharpness(ref)
        self.ref_signs = np.asarray(ref_tokens) > 0

    def score(self, query: Image.Image, query_tokens: np.ndarray) -> dict[str, float]:
        """The images must be canonical. The tokens are [1 + patches, dim] from the feature cache."""
        out = {name: m.distance(self.ref_hash[name], m.hash(query)) for name, m in self.methods.items()}
        differs = (np.asarray(query_tokens) > 0) != self.ref_signs
        out["dino_cls_sign"] = float(differs[0].mean())
        out["dino_patch_sign"] = float(differs[1:].mean())  # same position, no shift tolerance
        out["sharpness"] = abs(float(np.log(sharpness(query) / self.ref_sharpness)))
        return out
