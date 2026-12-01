"""Final tests may start only when the design is frozen: committed to git and not changed since.

Every script that makes features of test images, scores them, evaluates them or attacks them calls
require_frozen() first. FROZEN.md says what was decided. frozen.json holds the models, thresholds and
cut-offs, and the evaluation reads them only from there. The v3 code must be committed too, so that a result
can always be traced to one version of the code.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess

from is_mlph.utils.config import ROOT

NEEDED = ("docs_v3/FROZEN.md", "configs_v3/frozen.json")
UNCHANGED = (*NEEDED, "configs_v3", "is_mlph_v3", "scripts_v3", "is_mlph")


def find_git() -> str:
    found = shutil.which("git")
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Git" / "cmd" / "git.exe"
    if found:
        return found
    if local.is_file():
        return str(local)
    raise SystemExit("git was not found, so it cannot be checked that the design is frozen")


def git(root: Path, *args: str) -> str:
    res = subprocess.run([find_git(), "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        raise SystemExit(f"git {args[0]} failed, so it cannot be checked that the design is frozen: "
                         f"{res.stderr.strip()[:200]}")
    return res.stdout


def require_frozen(root: Path = ROOT) -> dict:
    """The committed content of frozen.json. Stops if anything that decides the results is not committed."""
    for name in NEEDED:
        if not (root / name).is_file():
            raise SystemExit(f"test images may be used only after {name} is committed")
        if not git(root, "ls-files", "--", name).strip():
            raise SystemExit(f"test images may be used only after {name} is committed (it is not in git)")
    changed = git(root, "status", "--porcelain", "--untracked-files=all", "--", *UNCHANGED).strip()
    if changed:
        raise SystemExit("these files are not committed, so test images may not be used:\n" + changed)
    return json.loads((root / "configs_v3" / "frozen.json").read_text(encoding="utf-8"))


def guard(splits, root: Path = ROOT) -> None:
    """Training and validation images are always allowed. Anything else needs a frozen design."""
    if not set(splits) <= {"train", "val"}:
        require_frozen(root)
