"""Training losses. All distances are between 0 and 1. Semantic deltas are normalised to 0-1."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from is_mlph.models.hashnet import cosine_map


@dataclass
class LossConfig:
    margin_a: float = 0.1       # benign to harmless_regen
    m0: float = 0.1             # harmless_regen to semantic_edit: m0 + m1 * semantic_delta
    m1: float = 0.4
    tau: float = 0.5            # placeholder: Phase 1 sets it (median SAGI-D train delta), then validation tunes it
    top_fraction: float = 0.1   # share of cells with the largest distances used for the local part
    global_weight: float = 0.5
    scaled_margin: bool = True  # False: use the fixed margin m0 (ablation)

    def semantic_margin(self, delta: torch.Tensor) -> torch.Tensor:
        return self.m0 + self.m1 * delta if self.scaled_margin else torch.full_like(delta, self.m0)


def soft_distance(query: dict, ref: dict, cfg: LossConfig) -> torch.Tensor:
    """Differentiable pair distance [B], from HashNet outputs (values before the sign step).

    The local part averages only the most different cells. Averaging all 64 cells would hide a small edit.
    """
    glob = (1 - F.cosine_similarity(query["global_pre"], ref["global_pre"], dim=-1)) / 2
    cells = cosine_map(query["cell_pre"], ref["cell_pre"]).flatten(1)
    k = max(1, round(cfg.top_fraction * cells.shape[1]))
    local = cells.topk(k, dim=1).values.mean(1)
    return cfg.global_weight * glob + (1 - cfg.global_weight) * local


def _mean(values: torch.Tensor) -> torch.Tensor:
    """Mean that is 0 (and still differentiable) when there is nothing to average."""
    return values.mean() if values.numel() else values.sum()


def pull_loss(d_benign: torch.Tensor) -> torch.Tensor:
    return _mean(d_benign)


def order_loss(d_benign, d_harmless, d_semantic, delta, cfg: LossConfig) -> torch.Tensor:
    """d_benign + margin_a < d_harmless, and d_harmless + margin_b(delta) < d_semantic.

    Every value in one group is compared with every value in the next. delta belongs to d_semantic.
    """
    first = F.relu(d_benign[:, None] + cfg.margin_a - d_harmless[None, :])
    margin_b = cfg.semantic_margin(delta)
    second = F.relu(d_harmless[:, None] + margin_b[None, :] - d_semantic[None, :])
    return _mean(first.flatten()) + _mean(second.flatten())


@torch.no_grad()
def pick_hardest(distance: torch.Tensor, delta: torch.Tensor, ref_index: torch.Tensor, tau: float) -> torch.Tensor:
    """Per reference, the position of the closest edit with delta >= tau. References without one are skipped.

    With a pool of one edit per reference, this simply returns that edit, so N must be reported.
    """
    picks = []
    for ref in ref_index.unique():
        pool = torch.nonzero((ref_index == ref) & (delta >= tau)).flatten()
        if pool.numel():
            picks.append(pool[distance[pool].argmin()])
    return torch.stack(picks) if picks else torch.empty(0, dtype=torch.long)


def hard_loss(d_hard: torch.Tensor, d_benign_same_ref: torch.Tensor, delta: torch.Tensor,
              cfg: LossConfig) -> torch.Tensor:
    """Push each picked edit past the benign distance of the same reference.

    The gap is margin_a + margin_b(delta), the total gap that order_loss asks for between the two.
    """
    return _mean(F.relu(d_benign_same_ref + cfg.margin_a + cfg.semantic_margin(delta) - d_hard))


def localization_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Dice + BCE against the edited fraction of each cell [B, H, W]. Benign pairs use an all-zero target."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits).flatten(1)
    goal = target.flatten(1)
    dice = 1 - (2 * (prob * goal).sum(1) + eps) / (prob.sum(1) + goal.sum(1) + eps)
    return bce + dice.mean()


def balance_loss(pre: torch.Tensor) -> torch.Tensor:
    """Each bit should be +1 about half the time, and different bits should not repeat each other.

    pre: [N, bits], values before the sign step. Flatten the cells first, so N = batch * cells.
    """
    soft = torch.tanh(pre)
    balance = soft.mean(0).pow(2).mean()
    if soft.shape[0] < 2:
        return balance
    z = (soft - soft.mean(0)) / (soft.std(0, unbiased=False) + 1e-4)
    corr = z.T @ z / z.shape[0]
    off = corr - torch.diag(torch.diagonal(corr))
    bits = pre.shape[1]
    return balance + off.pow(2).sum() / max(1, bits * (bits - 1))
