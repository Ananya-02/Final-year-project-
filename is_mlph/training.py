"""Pair tables, batches, the total loss and prediction for IS-MLPH."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from is_mlph.losses import (LossConfig, balance_loss, hard_loss, localization_loss, order_loss,
                            pick_hardest, pull_loss, soft_distance)
from is_mlph.models.hashnet import DecisionHead, HashConfig, HashNet, global_hamming, hamming_map

LABELS = {"benign": 0, "harmless_regen": 1, "semantic_edit": 2}
BENIGN, HARMLESS, SEMANTIC = 0, 1, 2


def build_models(cfg: dict) -> tuple[HashNet, DecisionHead]:
    return HashNet(HashConfig(**cfg["model"])), DecisionHead(classes=cfg["train"]["classes"])


def loss_config(cfg: dict, tau_scaled: float) -> LossConfig:
    names = ("margin_a", "m0", "m1", "scaled_margin", "top_fraction", "global_weight")
    return LossConfig(tau=tau_scaled, **{n: cfg["loss"][n] for n in names})


@dataclass
class PairTable:
    """Pairs of one split. features holds one row per image, query and ref index into it."""
    features: np.ndarray
    query: np.ndarray
    ref: np.ndarray
    label: np.ndarray
    delta: np.ndarray      # scaled 0-1, 0 for benign pairs
    target: np.ndarray     # [N, grid, grid], zero unless the pair is a semantic edit
    frame: pd.DataFrame    # the matching rows, in the same order

    @classmethod
    def build(cls, df: pd.DataFrame, load, grids: dict[str, np.ndarray], grid: int = 8) -> "PairTable":
        """load(list of ids) returns the compact features. Ambiguous edits are left out."""
        frame = df[df["label"].isin(list(LABELS))].reset_index(drop=True)
        if frame.empty:
            raise ValueError("no labelled pairs")
        ids = list(dict.fromkeys([*frame["ref_id"], *frame["image_id"]]))
        row = {name: i for i, name in enumerate(ids)}
        label = frame["label"].map(LABELS).to_numpy()
        target = np.zeros((len(frame), grid, grid), dtype=np.float32)
        for i in np.flatnonzero(label == SEMANTIC):
            target[i] = grids[frame["image_id"].iloc[i]]
        return cls(features=load(ids), query=frame["image_id"].map(row).to_numpy(),
                   ref=frame["ref_id"].map(row).to_numpy(), label=label,
                   delta=frame["semantic_delta"].fillna(0.0).to_numpy(dtype=np.float32),
                   target=target, frame=frame)

    def __len__(self) -> int:
        return len(self.label)


class BatchMaker:
    """Batches of whole photos: some benign variants, plus every harmless copy and semantic edit."""

    def __init__(self, table: PairTable, refs_per_batch: int, benign_per_ref: int) -> None:
        self.size, self.n_benign = refs_per_batch, benign_per_ref
        self.groups = []
        for ref in np.unique(table.ref):
            rows = np.flatnonzero(table.ref == ref)
            benign = table.label[rows] == BENIGN
            self.groups.append((rows[benign], rows[~benign]))

    def epoch(self, rng: np.random.Generator):
        order = rng.permutation(len(self.groups))
        for start in range(0, len(order), self.size):
            chosen = order[start:start + self.size]
            if len(chosen) < 2:      # the different-photo term needs at least two photos
                continue
            rows = []
            for g in chosen:
                benign, other = self.groups[g]
                rows += [rng.permutation(benign)[:self.n_benign], other]
            yield np.concatenate(rows)


def forward_pairs(net: HashNet, table: PairTable, rows: np.ndarray):
    """Hash every image once. Returns (query outputs, reference outputs, all outputs, reference slots)."""
    images, slot = np.unique(np.concatenate([table.query[rows], table.ref[rows]]), return_inverse=True)
    out = net.forward_compact(torch.from_numpy(table.features[images]))
    q_slot = torch.from_numpy(slot[:len(rows)])
    r_slot = torch.from_numpy(slot[len(rows):])
    return ({k: v[q_slot] for k, v in out.items()}, {k: v[r_slot] for k, v in out.items()}, out, r_slot)


def class_targets(label: torch.Tensor, classes: int) -> torch.Tensor:
    return label if classes == 3 else (label == SEMANTIC).long()


def total_loss(net: HashNet, head: DecisionHead, table: PairTable, rows: np.ndarray, lc: LossConfig,
               cfg: dict) -> dict[str, torch.Tensor]:
    """Every loss term, unweighted, plus 'total'."""
    q, r, every, r_slot = forward_pairs(net, table, rows)
    label = torch.from_numpy(table.label[rows])
    delta = torch.from_numpy(table.delta[rows])
    target = torch.from_numpy(table.target[rows])
    d = soft_distance(q, r, lc)
    benign, harmless, semantic = (label == c for c in (BENIGN, HARMLESS, SEMANTIC))
    terms = {"pull": pull_loss(d[benign]),
             "order": order_loss(d[benign], d[harmless], d[semantic], delta[semantic], lc)}

    # Hardest-of-N with the current weights. Every edit of a photo is in the batch, so N is its full pool.
    s_dist, s_delta, s_ref = d[semantic], delta[semantic], r_slot[semantic]
    picks = pick_hardest(s_dist, s_delta, s_ref, lc.tau)
    if len(picks):
        # compared with the largest benign distance of the same photo
        limit = torch.stack([d[benign & (r_slot == ref)].max() for ref in s_ref[picks]])
        terms["hard"] = hard_loss(s_dist[picks], limit, s_delta[picks], lc)
    else:
        terms["hard"] = d.sum() * 0

    ref_slots = r_slot.unique()
    refs = {k: v[ref_slots] for k, v in every.items()}
    others = {k: v.roll(1, 0) for k, v in refs.items()}
    terms["negative"] = F.relu(cfg["loss"]["negative_margin"] - soft_distance(refs, others, lc)).mean()

    out = head(q["global_code"], q["cell_code"], r["global_code"], r["cell_code"])
    goal = class_targets(label, cfg["train"]["classes"])
    ce = F.cross_entropy(out["logits"], goal, reduction="none")
    terms["cls"] = torch.stack([ce[goal == c].mean() for c in goal.unique()]).mean()  # classes count equally
    terms["loc"] = localization_loss(out["loc_logits"], target)
    terms["balance"] = balance_loss(refs["global_pre"]) + balance_loss(refs["cell_pre"].flatten(0, 2))
    weights = cfg["loss"]["weights"]
    terms["total"] = sum(weights[name] * value for name, value in terms.items())
    return terms


@torch.no_grad()
def predict(net: HashNet, head: DecisionHead, table: PairTable, lc: LossConfig, batch: int = 256) -> dict:
    """Exact hashes only. hash_score is the Hamming version of soft_distance, head_score is P(semantic)."""
    net.eval()
    head.eval()
    parts = []
    for start in range(0, len(table), batch):
        q, r, _, _ = forward_pairs(net, table, np.arange(start, min(start + batch, len(table))))
        out = head(q["global_code"], q["cell_code"], r["global_code"], r["cell_code"])
        cells = hamming_map(q["cell_code"], r["cell_code"]).flatten(1)
        k = max(1, round(lc.top_fraction * cells.shape[1]))
        hash_score = (lc.global_weight * global_hamming(q["global_code"], r["global_code"])
                      + (1 - lc.global_weight) * cells.topk(k, 1).values.mean(1))
        prob = out["logits"].softmax(-1)
        parts.append({"hash_score": hash_score, "head_score": prob[:, -1], "prob": prob,
                      "loc_prob": torch.sigmoid(out["loc_logits"])})
    return {k: torch.cat([p[k] for p in parts]).numpy() for k in parts[0]}
