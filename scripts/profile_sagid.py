"""Profile the SAGI-D index: split, generator, type and variants per source image."""
from pathlib import Path
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    folder = ROOT / "data" / "sagi_d"
    candidates = [folder / "sagid.csv", folder / "sagid.csv.download"]
    index = next((p for p in candidates if p.exists()), None)
    if index is None:
        raise SystemExit(f"SAGI-D index not found in {folder}")

    start = time.perf_counter()
    df = pd.read_csv(index)
    print(f"index={index.name} rows={len(df)} unique_sources={df['src_path'].nunique()}", flush=True)
    for col in ("split", "inpainting_model", "diffusion_model", "type"):
        print(f"\n--- {col}\n{df[col].value_counts(dropna=False).head(14).to_string()}", flush=True)

    origin = df["src_path"].str.split("\\", regex=False).str[1:3].str.join("/")
    print(f"\n--- source folder\n{origin.value_counts().to_string()}")
    per_source = df.groupby("src_path").size()
    print(f"\n--- variants per source\n{per_source.value_counts().sort_index().to_string()}")
    crossing = int((df.groupby("src_path")["split"].nunique() > 1).sum())
    print(f"\nsources appearing in more than one split: {crossing}")
    print(f"elapsed: {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
