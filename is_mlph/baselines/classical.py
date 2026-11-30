"""Classical perceptual hashes. Each baseline has hash(img) and distance(a, b); img is a PIL image.

Implemented from the short descriptions in the base paper (Steinebach & Yannikos, 2025, section 3.1).
The authors' code was not available, so absolute distances can differ from the paper's tables.
"""
import cv2
import numpy as np
from PIL import Image


def _gray(img: Image.Image, size: int) -> np.ndarray:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    # INTER_AREA averages when shrinking, so small results do not alias
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


class _BitHash:
    bits: int

    @staticmethod
    def distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.count_nonzero(a != b))


class Blockhash(_BitHash):
    """16x16 grayscale, each value compared with the global median."""
    bits = 256

    def hash(self, img: Image.Image) -> np.ndarray:
        g = _gray(img, 16)
        return (g > np.median(g)).ravel()


class RHash(_BitHash):
    """Like Blockhash, but each 8x8 quadrant uses its own median."""
    bits = 256

    def hash(self, img: Image.Image) -> np.ndarray:
        g = _gray(img, 16)
        out = np.zeros((16, 16), dtype=bool)
        for y in (0, 8):
            for x in (0, 8):
                q = g[y:y + 8, x:x + 8]
                out[y:y + 8, x:x + 8] = q > np.median(q)
        return out.ravel()


class ISCCImage(_BitHash):
    """32x32 grayscale DCT, top-left 8x8 coefficients compared with their median.

    Follows the base paper's description. It is not the official iscc-core implementation.
    """
    bits = 64

    def hash(self, img: Image.Image) -> np.ndarray:
        low = cv2.dct(_gray(img, 32))[:8, :8]
        return (low > np.median(low)).ravel()


class PhotoDNAApprox:
    """Sobel-based approximation of PhotoDNA, which is proprietary. NOT the real algorithm.

    26x26 grayscale -> 6x6 overlapping blocks of 6x6 pixels (step 4) -> sums of the positive and
    negative horizontal and vertical gradients -> 144 values, normalised, clipped, scaled to bytes.
    Distances are Euclidean. The mid-sem code was not available, so these distances must not be
    compared with the mid-sem slide values or with the base paper's PhotoDNA values.
    """
    dims = 144

    def hash(self, img: Image.Image) -> np.ndarray:
        g = _gray(img, 26)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        parts = [np.maximum(gx, 0), np.maximum(-gx, 0), np.maximum(gy, 0), np.maximum(-gy, 0)]
        feats = np.array([p[y:y + 6, x:x + 6].sum()
                          for y in range(0, 21, 4) for x in range(0, 21, 4) for p in parts], dtype=np.float32)
        for _ in range(2):  # normalise, limit dominant edges, normalise again
            norm = float(np.linalg.norm(feats))
            if norm < 1e-6:
                return np.zeros(self.dims, dtype=np.uint8)
            feats = np.minimum(feats / norm, 0.25)
        return np.round(feats / 0.25 * 255).astype(np.uint8)

    @staticmethod
    def distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a.astype(np.float32) - b.astype(np.float32)))


class PDQ(_BitHash):
    """Meta's PDQ through the pdqhash package."""
    bits = 256

    def hash(self, img: Image.Image) -> np.ndarray:
        import pdqhash

        vector, _quality = pdqhash.compute(np.ascontiguousarray(np.asarray(img.convert("RGB"))))
        return np.asarray(vector).astype(bool)


BASELINES = {"blockhash": Blockhash, "rhash": RHash, "iscc": ISCCImage,
             "photodna_approx": PhotoDNAApprox, "pdq": PDQ}
