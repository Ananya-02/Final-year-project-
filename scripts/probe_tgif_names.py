"""List file names and image sizes inside the TGIF2 test archives, to see how they match.

Archives are read as streams and nothing is unpacked or saved. Large ones are closed after a few images.
"""
from collections import Counter
from pathlib import PurePosixPath
import io
import re
import tarfile

import numpy as np
from PIL import Image
import requests

TIMEOUT = (10, 60)
BASE = "https://cloud.ilabt.imec.be/index.php/s/{}/download"
TGIF, FLUX, RANDOM = "xEeAzrY7ES9KA8o", "KG48tLZZzifC5WE", "GDGewtTFcHccaNj"

# (share, folder, archive, images to look at; None means the whole archive, used for small mask files)
ARCHIVES = [
    (FLUX, "masks-flux", "masks-flux_testing.tar.gz", None),
    (RANDOM, "masks-flux", "masks-flux_testing.tar.gz", None),
    (TGIF, "masks", "masks_testing.tar.gz", None),
    (FLUX, "orig-flux", "orig-flux_testing.tar.gz", 4),
    (FLUX, "flux1filldev-sp", "flux1filldev-sp_testing.tar.gz", 8),
    (RANDOM, "flux1filldev-sp", "flux1filldev-sp_testing.tar.gz", 6),
]


def pattern(name: str) -> str:
    """File name with the COCO id and the variation number replaced, so that names can be grouped."""
    base = PurePosixPath(name).name
    base = re.sub(r"^\d+", "<id>", base)
    return re.sub(r"_[012]\.png$", "_<var>.png", base)


def look(token: str, folder: str, name: str, limit: int | None) -> None:
    print(f"\n=== {folder}/{name}", flush=True)
    patterns, ids, shown, count = Counter(), set(), Counter(), 0
    with requests.get(BASE.format(token), params={"path": f"/{folder}", "files": name},
                      timeout=TIMEOUT, stream=True) as r:
        if r.status_code != 200:
            print(f"HTTP {r.status_code}")
            return
        with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
            for member in tar:
                if not member.isfile() or member.size > 50_000_000:
                    continue
                count += 1
                kind = pattern(member.name)
                patterns[kind] += 1
                found = re.match(r"\d+", PurePosixPath(member.name).name)
                if found:
                    ids.add(found.group())
                if shown[kind] < 2 or limit is not None:
                    shown[kind] += 1
                    with Image.open(io.BytesIO(tar.extractfile(member).read())) as im:
                        arr = np.asarray(im.convert("L"))
                        line = f"  {member.name} {im.size} {im.mode}"
                        if "mask" in folder:
                            line += f" white={(arr > 127).mean():.3f} values={len(np.unique(arr))}"
                        print(line, flush=True)
                if limit is not None and count >= limit:
                    break
    print(f"files seen={count} photo ids={len(ids)} patterns={dict(patterns)}", flush=True)


if __name__ == "__main__":
    for archive in ARCHIVES:
        try:
            look(*archive)
        except (requests.RequestException, tarfile.TarError, OSError) as exc:
            print(f"{type(exc).__name__}: {str(exc)[:200]}", flush=True)
