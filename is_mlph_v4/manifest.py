"""A small record of where and how a job ran, saved next to its results (needed to compare machines)."""
from datetime import datetime, timezone
from pathlib import Path
import json
import platform
import subprocess
import sys


def commit(root: Path) -> str:
    try:
        from is_mlph_v3.frozen import find_git

        out = subprocess.run([find_git(), "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
        dirty = subprocess.run([find_git(), "-C", str(root), "status", "--porcelain", "--", "is_mlph_v4",
                                "scripts_v4", "configs_v4"], capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("+uncommitted" if dirty else "")
    except (SystemExit, OSError):
        return "unknown"


def environment() -> dict:
    import torch

    info = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "machine": "colab" if "google.colab" in sys.modules or Path("/content").is_dir() else "pc"}
    for name in ("transformers", "diffusers", "PIL", "numpy", "cv2"):
        try:
            info[name] = __import__(name).__version__
        except ImportError:
            info[name] = None
    return info


def write(folder: Path, root: Path, job: str, args: dict, extra: dict | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = folder / f"manifest_{job}_{stamp}.json"
    record = {"job": job, "utc": stamp, "commit": commit(root), "args": args, **environment(), **(extra or {})}
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return path
