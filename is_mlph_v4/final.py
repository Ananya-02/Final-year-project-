"""Scoring with the frozen v4 models: the same output as scripts_v3/predict.score, with M2's search if it was kept.

Column names of v4 models start with "v4~" so that they never mix with v3's models of the same run name.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from is_mlph.utils.config import ROOT
from is_mlph_v3.model import edit_score
from is_mlph_v3.store import to_float
from is_mlph_v3.training import build, pick
from is_mlph_v4.changes import crop_moves, move_codes

PREFIX = "v4~"


def model_path(run: str, root: Path = ROOT) -> Path:
    """Checkpoint of a v3 run, or of a frozen v4 run (name starting with v4~, file from frozen_v4.json)."""
    if run.startswith(PREFIX):
        return root / json.loads((root / "configs_v4" / "frozen_v4.json").read_text(encoding="utf-8"))["files"][run]
    return root / "outputs" / "v3" / "checkpoints" / run / "best.pt"


def frozen_runs(root: Path = ROOT) -> tuple[dict, list[str]]:
    """For attacks on v4: (frozen_v4.json, every v3 and v4 run). Stops unless v3 and v4 are frozen and every model
    file is the frozen one. v4 runs use no check-time search (none was kept), which is checked here."""
    import hashlib

    from is_mlph_v3.frozen import require_frozen
    from is_mlph_v4.guard import require_frozen_v4

    require_frozen(root)
    require_frozen_v4(root)
    fz = json.loads((root / "configs_v4" / "frozen_v4.json").read_text(encoding="utf-8"))
    if any(v for v in fz["search"].values()):
        raise SystemExit("a frozen v4 model uses M2's search; the attack scripts do not support it")
    runs = [r for names in fz["models"].values() for r in names]
    for r in runs:
        if hashlib.sha256(model_path(r, root).read_bytes()).hexdigest() != fz["checkpoints"][r]:
            raise SystemExit(f"{r} is not the model file that was frozen")
    return fz, runs


def load_checkpoint(path: Path):
    state = torch.load(path, weights_only=True)
    net, head = build(json.loads(state["config"])["model"])
    net.load_state_dict(state["net"])
    head.load_state_dict(state["head"])
    return net.eval(), head.eval()


@torch.no_grad()
def score(net, head, queries: pd.DataFrame, store, shares=None, batch: int = 256) -> pd.DataFrame:
    """queries: image_id and ref_id. hash, head (log-odds), cls and the edit map as bytes, as v3's predict."""
    moves = crop_moves(shares) if shares else []
    parts = []
    for start in range(0, len(queries), batch):
        q = queries.iloc[start:start + batch]
        ids = q["image_id"].tolist() + q["ref_id"].tolist()
        unique = list(dict.fromkeys(ids))
        at = {name: k for k, name in enumerate(unique)}
        out = net(to_float(np.stack([store.get(i) for i in unique])))
        codes = {k: v for k, v in out.items() if k.endswith("code")}
        n = len(q)
        qc = pick(codes, torch.tensor([at[i] for i in ids[:n]]))
        rc = pick(codes, torch.tensor([at[i] for i in ids[n:]]))
        pred = head(qc, rc)
        best, loc, cls = edit_score(pred["logits"]), pred["loc"], pred["logits"].argmax(1)
        for c, ox, oy in moves:
            p = head(qc, {**rc, "cell_code": move_codes(rc["cell_code"], c, ox, oy)})
            s = edit_score(p["logits"])
            lower = s < best
            best = torch.where(lower, s, best)
            loc = torch.where(lower[:, None, None], p["loc"], loc)
            cls = torch.where(lower, p["logits"].argmax(1), cls)
        maps = torch.sigmoid(loc).numpy()
        parts.append(pd.DataFrame({
            "image_id": q["image_id"].to_numpy(), "hash": pred["distance"].numpy(), "head": best.numpy(),
            "cls": cls.numpy(), "map": [np.round(m * 255).astype(np.uint8).tobytes() for m in maps]}))
    return pd.concat(parts, ignore_index=True)


def v4_models(frozen: dict) -> dict[str, tuple[Path, list | None]]:
    """column prefix -> (checkpoint, M2 shares or None), from frozen_v4.json."""
    out = {}
    for model, runs in frozen["models"].items():
        if not model.startswith("v4"):
            continue
        shares = frozen["search"].get(model)
        for r in runs:
            out[r] = (ROOT / frozen["files"][r], shares)
    return out
