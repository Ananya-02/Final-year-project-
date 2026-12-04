"""v4 changes M4, M6 (training) and M2 (check time). With no change on, total_loss is v3's loss exactly.

The settings are in configs_v4/changes.yaml. v3's files are not changed: the v3 loss is repeated here with
two hooks, and tests/v4 checks that it equals v3's loss when every change is off.
"""
import numpy as np
import torch
import torch.nn.functional as F

from is_mlph.losses import balance_loss
from is_mlph_v3.model import edit_score
from is_mlph_v3.training import (SEMANTIC, Pairs, TrainConfig, attack_features, class_loss, distance_loss, pick,
                                 rank_loss, soft_distance)


def loc_loss_weighted(logits: torch.Tensor, target: torch.Tensor, known: torch.Tensor,
                      weight: torch.Tensor) -> torch.Tensor:
    """v3's loc_loss with a weight per pair. With all weights 1 it is v3's loc_loss exactly."""
    if not known.any():
        return logits.sum() * 0
    logits, target, weight = logits[known], target[known], weight[known]
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = torch.sigmoid(logits)
    per_pair = ((prob - target).abs().detach().pow(1.5) * bce).flatten(1).mean(1)
    focal = (weight * per_pair).sum() / weight.sum() * 4
    edited = target.flatten(1).sum(1) > 0
    if not edited.any():
        return focal
    p, t, w = prob[edited].flatten(1), target[edited].flatten(1), weight[edited]
    dice = 1 - (2 * (p * t).sum(1) + 0.1) / (p.sum(1) + t.sum(1) + 0.1)
    return focal + (w * dice).sum() / w.sum()


def standardise(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / (x.std() + 1e-6)


def make_loss(changes: dict):
    """A drop-in for is_mlph_v3.training.total_loss. `changes` maps a switch name to its settings."""
    m6, m4 = changes.get("M6_small_edit_iou_loss"), changes.get("M4_distil_hash")

    def total_loss(net, head, pairs: Pairs, rows: np.ndarray, cfg: TrainConfig) -> dict:
        feats, q_at, r_at = pairs.load(rows)
        label = torch.from_numpy(pairs.label[rows])
        target, known = torch.from_numpy(pairs.target[rows]), torch.from_numpy(pairs.known[rows])
        out = net(feats)
        q, r = pick(out, q_at), pick(out, r_at)
        pred = head(q, r)
        d = soft_distance(q, r, net.cfg)
        score = edit_score(pred["logits"])
        if m6:
            area = torch.from_numpy(np.nan_to_num(pairs.area[rows], nan=1.0))
            small = (label == SEMANTIC) & (area < m6["small_area"])
            weight = torch.where(small, torch.tensor(float(m6["small_weight"])), torch.tensor(1.0))
            loc = loc_loss_weighted(pred["loc"], target, known, weight)
        else:
            loc = loc_loss_weighted(pred["loc"], target, known, torch.ones(len(rows)))
        terms = {"cls": class_loss(pred["logits"], label), "rank": rank_loss(score, label, cfg.rank_top),
                 "loc": loc, "dist": distance_loss(d, label, r_at, cfg.margin)}
        refs = pick(out, r_at.unique())
        others = {k: v.roll(1, 0) for k, v in refs.items()}
        terms["negative"] = F.relu(cfg.negative_margin - soft_distance(refs, others, net.cfg)).mean()
        terms["balance"] = balance_loss(refs["global_pre"]) + balance_loss(refs["cell_pre"].flatten(0, 2))
        total = sum(cfg.weights[k] * v for k, v in terms.items())
        if m4:
            terms["distil"] = (standardise(d) - standardise(score.detach())).pow(2).mean()
            total = total + m4["weight"] * terms["distil"]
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

    return total_loss


def crop_moves(shares) -> list[tuple[float, float, float]]:
    """(share, x offset, y offset): a crop that keeps 1 - share of each side, at 9 places."""
    out = []
    for c in shares:
        for oy in (0.0, c / 2, c):
            for ox in (0.0, c / 2, c):
                out.append((float(c), ox, oy))
    return out


def move_codes(codes: torch.Tensor, share: float, ox: float, oy: float) -> torch.Tensor:
    """Reference cell codes [B, H, W, C] seen through a crop: query position x (0..1) is reference o + (1-c) x.

    The codes are interpolated between cell centres and signed again (0 becomes +1)."""
    b, h, w, c = codes.shape
    ys = (torch.arange(h) + 0.5) / h
    xs = (torch.arange(w) + 0.5) / w
    ry, rx = oy + (1 - share) * ys, ox + (1 - share) * xs
    gy, gx = torch.meshgrid(ry * 2 - 1, rx * 2 - 1, indexing="ij")
    grid = torch.stack([gx, gy], -1)[None].expand(b, -1, -1, -1).to(codes.dtype)
    moved = F.grid_sample(codes.permute(0, 3, 1, 2), grid, mode="bilinear", padding_mode="border",
                          align_corners=False).permute(0, 2, 3, 1)
    return torch.where(moved >= 0, 1.0, -1.0).to(codes.dtype)


@torch.no_grad()
def predict_search(net, head, pairs: Pairs, shares, batch: int = 256) -> dict:
    """Like is_mlph_v3.training.predict, with M2's search over moved references (lowest head score wins)."""
    net.eval()
    head.eval()
    moves = crop_moves(shares)
    parts = []
    for start in range(0, len(pairs), batch):
        feats, q_at, r_at = pairs.load(np.arange(start, min(start + batch, len(pairs))))
        out = net(feats)
        codes = {k: v for k, v in out.items() if k.endswith("code")}
        q, r = pick(codes, q_at), pick(codes, r_at)
        pred = head(q, r)
        best, loc, dist = edit_score(pred["logits"]), pred["loc"], pred["distance"]
        cls = pred["logits"].argmax(1)
        for c, ox, oy in moves:
            p = head(q, {**r, "cell_code": move_codes(r["cell_code"], c, ox, oy)})
            s = edit_score(p["logits"])
            lower = s < best
            best = torch.where(lower, s, best)
            loc = torch.where(lower[:, None, None], p["loc"], loc)
            cls = torch.where(lower, p["logits"].argmax(1), cls)
        parts.append({"hash_score": dist, "head_score": best, "predicted_class": cls, "loc_prob": torch.sigmoid(loc)})
    return {k: torch.cat([p[k] for p in parts]).numpy() for k in parts[0]}
