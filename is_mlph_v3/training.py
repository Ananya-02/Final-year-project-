"""v3 pairs, batches, losses, prediction and validation numbers. Test data is never loaded here."""
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from is_mlph.eval.metrics import auc, fit_threshold, flag_rate, localization_scores
from is_mlph.losses import balance_loss
from is_mlph_v3.model import HashNet, Head, ModelConfig, align, edit_score, hash_distance
from is_mlph_v3.store import Store, to_float

LABELS = {"benign": 0, "harmless_regen": 1, "semantic_edit": 2}
BENIGN, HARMLESS, SEMANTIC = 0, 1, 2
AREAS = [(0.0, 0.03, "small"), (0.03, 0.15, "medium"), (0.15, 1.01, "large")]


@dataclass
class TrainConfig:
    seed: int = 2522
    epochs: int = 12
    photos_per_batch: int = 24
    benign_per_photo: int = 4
    edits_per_photo: int = 4
    lr: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    weights: dict = field(default_factory=lambda: {"cls": 1.0, "rank": 0.5, "loc": 1.0, "dist": 1.0,
                                                   "negative": 0.5, "balance": 0.1})
    rank_top: float = 0.1          # the part of the non-edits with the highest scores
    margin: float = 0.25           # edits should be this much further away than the furthest non-edit of a photo
    negative_margin: float = 0.3   # different photos should be at least this far apart
    feature_attack: float = 0.0    # size of the worst-case change of the edit's features (0 = off)
    # what to leave out, for the ablations: datasets, or recipe kinds such as "made", "edit+" or "ai"
    drop_datasets: tuple = ()
    drop_recipes: tuple = ()

    def to_dict(self) -> dict:
        return asdict(self)


class Pairs:
    """Pairs of one split. Features stay on disk (memory-mapped) and are read batch by batch."""

    def __init__(self, items: pd.DataFrame, store: Store, grid: int) -> None:
        self.store = store
        missing = [i for i in items["image_id"] if i not in store]
        if missing:
            raise KeyError(f"{len(missing)} images are not stored, for example {missing[:2]}")
        items = items[~items["image_id"].isin(store.missing)]
        queries = items[items["label"].isin(list(LABELS))].reset_index(drop=True)
        stored_refs = set(items.loc[items["label"] == "ref", "image_id"])
        if not set(queries["ref_id"]) <= stored_refs:
            raise KeyError("some references are not stored")
        self.frame = queries
        self.label = queries["label"].map(LABELS).to_numpy()
        n = len(queries)
        self.target = np.zeros((n, grid, grid), dtype=np.float32)
        self.known = self.label != SEMANTIC          # non-edits: nothing is edited, so all cells are known
        self.area = np.zeros(n, dtype=np.float32)
        for i in np.flatnonzero(self.label == SEMANTIC):
            share = store.grid(queries["image_id"].iloc[i])
            if share is None:
                self.area[i] = np.nan
                continue
            self.area[i] = share.mean()
            self.target[i] = pool_mask(share, grid)
            self.known[i] = True
        self.groups = [g.to_numpy() for _, g in
                       pd.Series(np.arange(n)).groupby(queries["ref_id"].to_numpy(), sort=True)]

    def __len__(self) -> int:
        return len(self.label)

    def load(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(features of the distinct images, query positions, reference positions)."""
        ids = self.frame["image_id"].to_numpy()[rows].tolist() + self.frame["ref_id"].to_numpy()[rows].tolist()
        unique = list(dict.fromkeys(ids))
        at = {name: k for k, name in enumerate(unique)}
        place = torch.tensor([at[i] for i in ids])
        feats = to_float(np.stack([self.store.get(i) for i in unique]))
        return feats, place[:len(rows)], place[len(rows):]


def pool_mask(share: np.ndarray, grid: int) -> np.ndarray:
    f = share.shape[0] // grid
    return share.reshape(grid, f, grid, f).mean((1, 3))


def keep_rows(items: pd.DataFrame, drop_datasets=(), drop_recipes=()) -> pd.DataFrame:
    """Applies the ablation switches. A reference is kept only if its photo still has other images."""
    kind = items["recipe"].str.split(":").str[0]
    out = items[~items["dataset"].isin(drop_datasets) & ~kind.isin(drop_recipes)]
    used = set(out.loc[out["label"].isin(list(LABELS)), "ref_id"])
    return out[out["ref_id"].isin(used)]


def epoch_batches(pairs: Pairs, cfg: TrainConfig, rng: np.random.Generator):
    """Whole photos. Every photo gives some benign images, all harmless copies and some edits."""
    order = rng.permutation(len(pairs.groups))
    for start in range(0, len(order), cfg.photos_per_batch):
        chosen = order[start:start + cfg.photos_per_batch]
        if len(chosen) < 2:
            continue
        rows = []
        for g in chosen:
            group = pairs.groups[g]
            label = pairs.label[group]
            rows += [rng.permutation(group[label == BENIGN])[:cfg.benign_per_photo],
                     group[label == HARMLESS],
                     rng.permutation(group[label == SEMANTIC])[:cfg.edits_per_photo]]
        yield np.concatenate(rows)


def pick(out: dict, index: torch.Tensor) -> dict:
    return {k: v[index] for k, v in out.items()}


def soft_distance(q: dict, r: dict, cfg: ModelConfig) -> torch.Tensor:
    """The hash score on values before the sign step, so that its gradient is smooth."""
    qc, rc = F.normalize(q["cell_pre"], dim=-1), F.normalize(r["cell_pre"], dim=-1)
    scale = qc.shape[-1]
    _, smallest, _ = align(qc * scale ** 0.5, rc * scale ** 0.5)   # mean of products = cosine
    glob = (1 - F.cosine_similarity(q["global_pre"], r["global_pre"], dim=-1)) / 2
    return hash_distance(smallest, glob, cfg)


def rank_loss(score: torch.Tensor, label: torch.Tensor, top: float) -> torch.Tensor:
    """Edits should score above the non-edits with the highest scores. These decide TPR at a 1% FPR."""
    neg, pos = score[label != SEMANTIC], score[label == SEMANTIC]
    if not len(neg) or not len(pos):
        return score.sum() * 0
    hard = neg.topk(max(1, round(top * len(neg)))).values
    return F.softplus(hard[None, :] - pos[:, None] + 1.0).mean()


def loc_loss(logits: torch.Tensor, target: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Focal-style BCE on every pair with a known area, plus Dice on edits with a known area.

    Dice is not used on non-edits: its value there depends mostly on the smoothing constant.
    """
    if not known.any():
        return logits.sum() * 0
    logits, target = logits[known], target[known]
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = torch.sigmoid(logits)
    focal = ((prob - target).abs().detach().pow(1.5) * bce).mean() * 4
    edited = target.flatten(1).sum(1) > 0
    if not edited.any():
        return focal
    p, t = prob[edited].flatten(1), target[edited].flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + 0.1) / (p.sum(1) + t.sum(1) + 0.1)
    return focal + dice.mean()


def distance_loss(d: torch.Tensor, label: torch.Tensor, ref: torch.Tensor, margin: float) -> torch.Tensor:
    """Non-edits close to their reference, and each edit further away than the furthest non-edit of its photo."""
    quiet = label != SEMANTIC
    total = d[quiet].mean() if quiet.any() else d.sum() * 0
    gaps = [F.relu(margin + d[quiet & (ref == r)].max() - d[~quiet & (ref == r)])
            for r in ref[~quiet].unique() if (quiet & (ref == r)).any()]
    return total + (torch.cat(gaps).mean() if gaps else d.sum() * 0)


def class_loss(logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """Every class that is present counts the same."""
    ce = F.cross_entropy(logits, label, reduction="none")
    return torch.stack([ce[label == c].mean() for c in label.unique()]).mean()


def total_loss(net: HashNet, head: Head, pairs: Pairs, rows: np.ndarray, cfg: TrainConfig) -> dict:
    feats, q_at, r_at = pairs.load(rows)
    label = torch.from_numpy(pairs.label[rows])
    target, known = torch.from_numpy(pairs.target[rows]), torch.from_numpy(pairs.known[rows])
    out = net(feats)
    q, r = pick(out, q_at), pick(out, r_at)
    pred = head(q, r)
    d = soft_distance(q, r, net.cfg)
    terms = {"cls": class_loss(pred["logits"], label),
             "rank": rank_loss(edit_score(pred["logits"]), label, cfg.rank_top),
             "loc": loc_loss(pred["loc"], target, known),
             "dist": distance_loss(d, label, r_at, cfg.margin)}
    refs = pick(out, r_at.unique())
    others = {k: v.roll(1, 0) for k, v in refs.items()}
    terms["negative"] = F.relu(cfg.negative_margin - soft_distance(refs, others, net.cfg)).mean()
    terms["balance"] = balance_loss(refs["global_pre"]) + balance_loss(refs["cell_pre"].flatten(0, 2))
    total = sum(cfg.weights[k] * v for k, v in terms.items())
    if cfg.feature_attack > 0 and (label == SEMANTIC).any():
        edits = torch.nonzero(label == SEMANTIC).flatten()
        attacked = attack_features(net, head, feats[q_at[edits]], pick(r, edits), cfg.feature_attack)
        q_adv = net(attacked)
        p_adv = head(q_adv, pick(r, edits))
        d_adv = soft_distance(q_adv, pick(r, edits), net.cfg)
        terms["attack"] = F.softplus(-edit_score(p_adv["logits"])).mean() + F.relu(
            cfg.margin + d[label != SEMANTIC].mean().detach() - d_adv).mean()
        total = total + terms["attack"]
    terms["total"] = total
    return terms


def attack_features(net: HashNet, head: Head, feats: torch.Tensor, ref: dict, eps: float) -> torch.Tensor:
    """One worst-case step on the stored features of edits (each value changes by at most eps).

    A cheap stand-in for an attack on the pixels. It does not guarantee robustness to one, so the
    pixel attack is still measured separately.
    """
    start = feats.detach()
    x = (start + torch.empty_like(start).uniform_(-eps, eps)).requires_grad_(True)
    fixed = {k: v.detach() for k, v in ref.items()}
    q = net(x)
    value = edit_score(head(q, fixed)["logits"]).mean() + 4 * soft_distance(q, fixed, net.cfg).mean()
    grad, = torch.autograd.grad(value, x)
    return (x.detach() - eps * grad.sign()).clamp(start - eps, start + eps)


@torch.no_grad()
def predict(net: HashNet, head: Head, pairs: Pairs, batch: int = 256) -> dict:
    """Exact hashes only. hash_score is the Hamming score, head_score is the log-odds of an edit."""
    net.eval()
    head.eval()
    parts = []
    for start in range(0, len(pairs), batch):
        feats, q_at, r_at = pairs.load(np.arange(start, min(start + batch, len(pairs))))
        out = net(feats)
        codes = {k: v for k, v in out.items() if k.endswith("code")}
        pred = head(pick(codes, q_at), pick(codes, r_at))
        parts.append({"hash_score": pred["distance"], "head_score": edit_score(pred["logits"]),
                      "predicted_class": pred["logits"].argmax(1), "loc_prob": torch.sigmoid(pred["loc"])})
    return {k: torch.cat([p[k] for p in parts]).numpy() for k in parts[0]}


def validation_report(pairs: Pairs, pred: dict, max_fpr: float = 0.01) -> dict:
    """Thresholds are fitted on these same validation pairs, so the values are only for choosing settings.

    `selection` is the mean over datasets of the TPR on their real edits, so that a large dataset cannot
    decide alone. Made-up edits are reported but not part of it: they show our own recipe, not real edits.
    """
    f, out = pairs.frame, {}
    made = f["recipe"].str.startswith("made").to_numpy()
    edit = pairs.label == SEMANTIC
    real = edit & ~made
    benign = pairs.label == BENIGN
    for name in ("head_score", "hash_score"):
        score = pred[name]
        cut = fit_threshold(score[benign], max_fpr)
        short = name.split("_")[0]
        out[f"{short}_threshold"] = cut
        tprs = []
        for dataset in sorted(f["dataset"].unique()):
            rows = real & (f["dataset"] == dataset).to_numpy()
            if rows.any():
                tprs.append(flag_rate(score[rows], cut))
                out[f"{short}_tpr_{dataset}"] = tprs[-1]
                out[f"{short}_auc_{dataset}"] = auc(score[benign], score[rows])
        out[f"{short}_selection"] = float(np.mean(tprs))
        if made.any():
            out[f"{short}_tpr_made_up"] = flag_rate(score[made & edit], cut)
        for low, high, size in AREAS:
            rows = real & (pairs.area >= low) & (pairs.area < high)
            if rows.any():
                out[f"{short}_tpr_{size}"] = flag_rate(score[rows], cut)
        harmless = pairs.label == HARMLESS
        if harmless.any():
            out[f"{short}_fpr_harmless"] = flag_rate(score[harmless], cut)
        for hard in ("blur2", "resize25", "crop25", "crop50", "noise8"):
            rows = (f["recipe"] == f"hard:{hard}").to_numpy()
            if rows.any():
                out[f"{short}_fpr_{hard}"] = flag_rate(score[rows], cut)
    located = real & pairs.known & (pairs.target >= 0.5).any((1, 2))
    if located.any():
        out["iou"] = localization_scores(pred["loc_prob"][located] >= 0.5, pairs.target[located] >= 0.5)["iou"]
    return out


def build(model: dict) -> tuple[HashNet, Head]:
    cfg = ModelConfig(**model)
    return HashNet(cfg), Head(cfg)
