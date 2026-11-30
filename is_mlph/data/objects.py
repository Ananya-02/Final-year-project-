"""Pseudo-objects: deterministic k-means over the patch tokens of one image.

The same function is used for references, benign variants and edits, because a hash must depend on
one image only. Cluster numbers have no meaning. HashNet.object_vectors only uses the groups.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def cluster_patches(patches: torch.Tensor, k: int = 6, iters: int = 10) -> torch.Tensor:
    """[B, N, D] patch tokens -> [B, N] int64 cluster ids from 0 to k-1 (some may stay unused).

    Cosine k-means. It starts from the patch closest to the image mean and then repeatedly adds the
    patch that is least similar to the centres chosen so far. There are no random choices.
    """
    b, n, _ = patches.shape
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and {n}")
    x = F.normalize(patches.float(), dim=-1)
    rows = torch.arange(b)
    mean = F.normalize(x.mean(1), dim=-1)
    centres = [x[rows, (x @ mean.unsqueeze(-1)).squeeze(-1).argmax(1)]]
    best = (x @ centres[0].unsqueeze(-1)).squeeze(-1)
    for _ in range(k - 1):
        centres.append(x[rows, best.argmin(1)])
        best = torch.maximum(best, (x @ centres[-1].unsqueeze(-1)).squeeze(-1))
    centre = torch.stack(centres, 1)

    ids = (x @ centre.transpose(1, 2)).argmax(-1)
    for _ in range(iters):
        member = F.one_hot(ids, k).to(x.dtype)
        total = member.transpose(1, 2) @ x
        used = member.sum(1) > 0
        # an empty cluster keeps its old centre
        centre = torch.where(used.unsqueeze(-1), F.normalize(total, dim=-1), centre)
        new_ids = (x @ centre.transpose(1, 2)).argmax(-1)
        if torch.equal(new_ids, ids):
            break
        ids = new_ids
    return ids
