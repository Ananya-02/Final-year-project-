"""v4 may use only training and validation images until its design is frozen and committed.

The fresh test set (split "fresh_test") and every other test split need docs_v4/FROZEN_v4.md and
configs_v4/frozen_v4.json committed, with no uncommitted change in the v4 code.

One exception, for post-hoc tests of the FROZEN v3 (R4, A1-A4 in docs_v4/PLAN_v4.md): v3's test images may be
made and scored with v3's frozen models after v3's own guard (require_frozen) has passed. Their features go
only to stores whose name starts with "posthoc_v3_", and nothing that trains or chooses v4 may read such a
store (refuse_posthoc). The fresh test is never allowed here.
"""
from pathlib import Path

from is_mlph.utils.config import ROOT
from is_mlph_v3.frozen import git, require_frozen

NEEDED = ("docs_v4/FROZEN_v4.md", "configs_v4/frozen_v4.json")
UNCHANGED = (*NEEDED, "configs_v4", "is_mlph_v4", "scripts_v4", "is_mlph_v3", "scripts_v3", "is_mlph")
POSTHOC = "posthoc_v3_"
V3_TESTS = {"new_test", "old_test"}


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


def guard_posthoc_v3(splits, store: str, root: Path = ROOT) -> dict:
    """For post-hoc tests of the frozen v3 only. Returns v3's committed frozen.json."""
    splits = set(splits)
    if "fresh_test" in splits:
        raise SystemExit("the fresh test is used only once, for the final v4 test, after the v4 freeze")
    if not splits <= V3_TESTS:
        raise SystemExit(f"post-hoc tests of v3 use only v3's test images, not {sorted(splits - V3_TESTS)}")
    if not Path(store).name.startswith(POSTHOC):
        raise SystemExit(f"post-hoc features go only to a store named {POSTHOC}*, not {store}")
    return require_frozen(root)


def refuse_posthoc(path) -> None:
    """Called by everything that trains or chooses v4: it may never read post-hoc test features."""
    if Path(path).name.startswith(POSTHOC) or POSTHOC in Path(path).as_posix():
        raise SystemExit(f"{path} holds post-hoc test features of v3; v4 may not train or choose on them")
