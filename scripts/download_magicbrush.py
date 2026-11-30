"""Download the MagicBrush TEST split only (external test set, never used for training). Resumable."""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    out = ROOT / load_config()["paths"]["data"] / "magicbrush"
    start = time.perf_counter()
    snapshot_download("osunlp/MagicBrush", repo_type="dataset", local_dir=out,
                      allow_patterns=["data/test-*.parquet"], max_workers=2)
    files = sorted((out / "data").glob("test-*.parquet"))
    rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    print(f"DONE files={len(files)} rows={rows} (the dataset card lists 1053) "
          f"{sum(f.stat().st_size for f in files) / 1e9:.2f}GB {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
