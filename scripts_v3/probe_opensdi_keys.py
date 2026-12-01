"""How many OpenSDI test pairs (fake and real with the same id) exist per generator? Reads only the key column."""
import collections
import pathlib
import time

from huggingface_hub import HfApi, HfFileSystem
import pyarrow.parquet as pq

REPO = "nebula/OpenSDI_test"
files = sorted(f for f in HfApi(token=False).list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))
print(dict(collections.Counter(pathlib.Path(f).name.split("-")[0] for f in files)), flush=True)
ids = collections.defaultdict(set)
start = time.perf_counter()
for n, f in enumerate(files, 1):
    fs = HfFileSystem(token=False, block_size=2 ** 18)
    with fs.open(f"datasets/{REPO}/{f}", "rb", cache_type="readahead") as fh:
        for key in pq.ParquetFile(fh).read(columns=["key"], use_threads=False)["key"].to_pylist():
            kind, generator, label = key.split("/")[:3]
            ids[kind, generator, label].add(pathlib.Path(key).stem)
    print(f"{n}/{len(files)} {time.perf_counter() - start:.0f}s", flush=True)
for key, values in sorted(ids.items()):
    print(key, len(values))
generators = {g for _, g, _ in ids}
flux = ids["partial", "flux", "fake"] & ids["partial", "flux", "real"]
for g in sorted(generators):
    pair = ids["partial", g, "fake"] & ids["partial", g, "real"]
    print(f"{g}: pairs={len(pair)}, also a FLUX pair id (already tested)={len(pair & flux)}")
print("DONE")
