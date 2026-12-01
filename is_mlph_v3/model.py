"""IS-MLPH v3: hash network and a decision head that still sees only the two hashes.

Changes from v2, each with a switch so that it can be tested on its own:
- `grid` 16 instead of 8, so a small edit fills a larger part of a cell
- `mixer`: each cell can use its neighbours (conv) or the whole image (attention, a learned replacement for
  the k-means object groups), or neither
- `rich_head`: the head sees which bits differ, not only one distance per cell
- the global hash also uses the mean of all patches, not only CLS
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
import torch.nn.functional as F

from is_mlph.models.hashnet import global_hamming, neighbours, sign_ste


@dataclass
class ModelConfig:
    dim: int = 384
    feature_grid: int = 16     # grid of the stored features
    grid: int = 16             # grid of the hash
    hidden: int = 192
    global_bits: int = 128
    cell_bits: int = 4
    mixer: str = "conv"        # none, conv or attention
    rich_head: bool = True
    head_channels: int = 64
    classes: int = 3
    top_fraction: float = 0.02  # part of the cells used by the hash score (v2: 0.1 of 64 cells)
    global_weight: float = 0.2  # v2: 0.5, which can hide a small edit

    @property
    def total_bits(self) -> int:
        return self.global_bits + self.grid ** 2 * self.cell_bits

    def to_dict(self) -> dict:
        return asdict(self)


class Mixer(nn.Module):
    def __init__(self, kind: str, dim: int) -> None:
        super().__init__()
        self.kind = kind
        self.norm = nn.LayerNorm(dim)
        if kind == "conv":
            self.depthwise = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
            self.point = nn.Linear(dim, dim)
        elif kind == "attention":
            self.attention = nn.MultiheadAttention(dim, 4, batch_first=True)
        elif kind != "none":
            raise ValueError(f"unknown mixer: {kind}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, W, C] -> the same shape, with a residual connection."""
        if self.kind == "none":
            return x
        y = self.norm(x)
        if self.kind == "conv":
            y = self.point(F.gelu(self.depthwise(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)))
        else:
            b, h, w, c = y.shape
            flat = y.reshape(b, h * w, c)
            y = self.attention(flat, flat, flat, need_weights=False)[0].reshape(b, h, w, c)
        return x + y


class HashNet(nn.Module):
    """Stored features [B, 1 + feature_grid^2, D] -> global and cell codes. It uses one image at a time."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.feature_grid % cfg.grid:
            raise ValueError("the hash grid must divide the feature grid")
        h = cfg.hidden
        self.scale = nn.Parameter(torch.ones(cfg.dim))
        self.bias = nn.Parameter(torch.zeros(cfg.dim))
        self.global_proj = nn.Linear(2 * cfg.dim, h)
        self.local_proj = nn.Linear(cfg.dim, h)
        self.context = nn.Linear(h, h)
        self.gate = nn.Linear(2 * h, h)
        self.mixer = Mixer(cfg.mixer, h)
        self.global_hash = nn.Linear(h, cfg.global_bits)
        self.cell_hash = nn.Linear(h, cfg.cell_bits)

    def forward(self, features: torch.Tensor) -> dict:
        cfg = self.cfg
        x = features * self.scale + self.bias
        b, cells = len(x), x[:, 1:]
        g = F.gelu(self.global_proj(torch.cat([x[:, 0], cells.mean(1)], -1)))
        f, d = cfg.feature_grid, cfg.dim
        grid = cells.transpose(1, 2).reshape(b, d, f, f)
        if f != cfg.grid:
            grid = F.avg_pool2d(grid, f // cfg.grid)
        local = F.gelu(self.local_proj(grid.permute(0, 2, 3, 1)))
        context = F.gelu(self.context(g))[:, None, None].expand_as(local)
        gate = torch.sigmoid(self.gate(torch.cat([local, context], -1)))
        fused = self.mixer(gate * local + (1 - gate) * context)
        global_pre, cell_pre = self.global_hash(g), self.cell_hash(fused)
        return {"global_pre": global_pre, "cell_pre": cell_pre,
                "global_code": sign_ste(global_pre), "cell_code": sign_ste(cell_pre)}


def align(query: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(distance at the same cell, smallest distance in the 3x3 area, code of that closest reference cell)."""
    patches, valid = neighbours(ref)                      # [B, H, W, 9, C]
    dist = (1 - (query.unsqueeze(3) * patches).mean(-1)) / 2
    dist = dist.masked_fill(~valid, 2.0)
    best = dist.detach().argmin(-1)                       # the choice is fixed, the values pass gradients
    smallest = dist.gather(-1, best.unsqueeze(-1)).squeeze(-1)
    index = best[..., None, None].expand(-1, -1, -1, 1, query.shape[-1])
    closest = patches.gather(3, index).squeeze(3)
    return dist[..., 4], smallest, closest


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(8, channels)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.out(F.gelu(self.norm(self.conv(x))))


class Head(nn.Module):
    """Two hashes in; class scores and an edit map out. It never sees pixels or features."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c, n = cfg.cell_bits, cfg.head_channels
        self.stem = nn.Conv2d(3 + (4 * c if cfg.rich_head else 0), n, 1)
        self.blocks = nn.Sequential(ResBlock(n, 1), ResBlock(n, 2), ResBlock(n, 1))
        self.loc = nn.Conv2d(n, 1, 1)
        self.cls = nn.Sequential(nn.Linear(3 * n + 1, n), nn.GELU(), nn.Linear(n, cfg.classes))

    def forward(self, q: dict, r: dict) -> dict:
        same, smallest, closest = align(q["cell_code"], r["cell_code"])
        glob = global_hamming(q["global_code"], r["global_code"])
        maps = [same, smallest, glob[:, None, None].expand_as(same)]
        x = torch.stack(maps, 1)
        if self.cfg.rich_head:
            code, ref = q["cell_code"], r["cell_code"]
            bits = torch.cat([code * closest, code * ref, code, closest], -1)
            x = torch.cat([x, bits.permute(0, 3, 1, 2)], 1)
        x = self.blocks(F.gelu(self.stem(x)))
        loc = self.loc(x).squeeze(1)
        weight = torch.softmax(loc.flatten(1), 1).unsqueeze(1)      # looks where the head sees an edit
        focus = (x.flatten(2) * weight).sum(-1)
        pooled = torch.cat([x.mean((2, 3)), x.amax((2, 3)), focus, glob[:, None]], -1)
        return {"logits": self.cls(pooled), "loc": loc, "distance": hash_distance(smallest, glob, self.cfg)}


def hash_distance(cell_map: torch.Tensor, glob: torch.Tensor, cfg: ModelConfig) -> torch.Tensor:
    """The hash score: a weighted global distance plus the mean of the most different cells."""
    flat = cell_map.flatten(1)
    k = max(1, round(cfg.top_fraction * flat.shape[1]))
    return cfg.global_weight * glob + (1 - cfg.global_weight) * flat.topk(k, 1).values.mean(1)


def edit_score(logits: torch.Tensor) -> torch.Tensor:
    """log-odds of "semantic edit". Unlike a probability it does not saturate, so thresholds stay usable."""
    return logits[:, -1] - torch.logsumexp(logits[:, :-1], 1)


def pack_bits(code: torch.Tensor) -> bytes:
    """One image's code in {-1, +1} as real bytes, to check the stored hash size."""
    import numpy as np

    return np.packbits((code.detach().flatten().numpy() > 0).astype(np.uint8)).tobytes()
