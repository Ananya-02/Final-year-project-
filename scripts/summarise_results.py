"""Write the measured final results into RESULTS.md (only between the AUTO markers).

python scripts/summarise_results.py           # exit code 1 if any part is missing
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.eval.summary import build, insert  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402


def main() -> None:
    configs = sorted(p.stem for p in (ROOT / "configs").glob("*.yaml") if p.stem.startswith(("ablate_", "bits_")))
    block, missing = build(ROOT, ["main", *configs, "median_rule"])
    path = ROOT / "RESULTS.md"
    path.write_text(insert(path.read_text(encoding="utf-8"), block), encoding="utf-8")
    print(f"RESULTS.md updated, missing parts: {missing or 'none'}")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
