"""v4 may use only training and validation images until its design is frozen and committed.

The fresh test set (split "fresh_test") and every other test split need docs_v4/FROZEN_v4.md and
configs_v4/frozen_v4.json committed, with no uncommitted change in the v4 code. Post-hoc tests of the frozen
v3 run with v3's own scripts and v3's own guard, never through v4.
"""
from pathlib import Path

from is_mlph.utils.config import ROOT
from is_mlph_v3.frozen import git

NEEDED = ("docs_v4/FROZEN_v4.md", "configs_v4/frozen_v4.json")
UNCHANGED = (*NEEDED, "configs_v4", "is_mlph_v4", "scripts_v4", "is_mlph_v3", "scripts_v3", "is_mlph")


def require_frozen_v4(root: Path = ROOT) -> None:
    for name in NEEDED:
        if not (root / name).is_file() or not git(root, "ls-files", "--", name).strip():
            raise SystemExit(f"v4 may use test images only after {name} is committed")
    changed = git(root, "status", "--porcelain", "--untracked-files=all", "--", *UNCHANGED).strip()
    if changed:
        raise SystemExit("these v4 files are not committed, so test images may not be used:\n" + changed)


def guard_v4(splits, root: Path = ROOT) -> None:
    if not set(splits) <= {"train", "val"}:
        require_frozen_v4(root)
