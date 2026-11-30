"""IS-MLPH hash network and the decision head that sees only the two hashes."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def sign_ste(x: torch.Tensor) -> torch.Tensor:
    """Signs in {-1, +1} going forward (0 becomes +1), the gradient of tanh going backward."""
    soft = torch.tanh(x)
    hard = torch.where(x >= 0, 1.0, -1.0)
    return soft + (hard - soft).detach()


def neighbours(cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, H, W, C] -> 3x3 neighbours [B, H, W, 9, C] and a mask that is False outside the grid."""
    b, h, w, c = cells.shape
    patches = F.unfold(cells.permute(0, 3, 1, 2), kernel_size=3, padding=1)
    patches = patches.view(b, c, 9, h, w).permute(0, 3, 4, 2, 1)
    ones = torch.ones(1, 1, h, w, dtype=cells.dtype, device=cells.device)
    valid = F.unfold(ones, kernel_size=3, padding=1).view(1, 9, h, w).permute(0, 2, 3, 1) > 0.5
    return patches, valid.expand(b, h, w, 9)


def hamming_map(query: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Fraction of differing bits per query cell, smallest over the 3x3 reference cells. [B, H, W].

    Inputs are codes in {-1, +1}. With sign_ste codes this also passes gradients.
    """
    patches, valid = neighbours(ref)
    dist = (1 - (query.unsqueeze(3) * patches).mean(-1)) / 2
    return dist.masked_fill(~valid, 2.0).amin(-1)  # 2.0 is above any real distance (maximum 1)


def cosine_map(query: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Training version of hamming_map, on the values before the sign step. Range 0 to 1."""
    return hamming_map_from_unit(F.normalize(query, dim=-1), F.normalize(ref, dim=-1))


def hamming_map_from_unit(query: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    patches, valid = neighbours(ref)
    dist = (1 - (query.unsqueeze(3) * patches).sum(-1)) / 2
    return dist.masked_fill(~valid, 2.0).amin(-1)


def global_hamming(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (1 - (a * b).mean(-1)) / 2


@dataclass
class HashConfig:
    dim: int = 384          # DINOv2-S
    hidden: int = 192
    global_bits: int = 128
    cell_bits: int = 8
    grid: int = 8
    max_objects: int = 8
    use_object: bool = True
    use_local: bool = True
    gated: bool = True      # False: concatenation (ablation)

    @property
    def total_bits(self) -> int:
        return self.global_bits + self.grid ** 2 * self.cell_bits


class HashNet(nn.Module):
    """Cached DINOv2 tokens (and object ids per patch) -> global code and cell codes."""

    def __init__(self, cfg: HashConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or HashConfig()
        # LayerNorm split in two: the fixed part is fixed_norm(), and these two are its trained part.
        # The trained part is linear, so it gives the same result before or after averaging tokens.
        self.norm_scale = nn.Parameter(torch.ones(cfg.dim))
        self.norm_bias = nn.Parameter(torch.zeros(cfg.dim))
        self.global_proj = nn.Linear(cfg.dim, cfg.hidden)
        self.object_proj = nn.Linear(cfg.dim, cfg.hidden) if cfg.use_object else None
        self.local_proj = nn.Linear(cfg.dim, cfg.hidden) if cfg.use_local else None
        n_parts = 1 + int(cfg.use_object) + int(cfg.use_local)
        n_context = n_parts - int(cfg.use_local)
        self.context = nn.Linear(n_context * cfg.hidden, cfg.hidden)
        self.gate = nn.Linear(n_parts * cfg.hidden, cfg.hidden) if cfg.gated and cfg.use_local else None
        self.concat = nn.Linear(n_parts * cfg.hidden, cfg.hidden) if not cfg.gated else None
        self.global_hash = nn.Linear(cfg.hidden, cfg.global_bits)
        self.cell_hash = nn.Linear(cfg.hidden, cfg.cell_bits)

    def to_grid(self, patches: torch.Tensor) -> torch.Tensor:
        """[B, N, D] on a square token grid -> average-pooled [B, grid, grid, D]."""
        b, n, d = patches.shape
        side = int(n ** 0.5)
        if side * side != n:
            raise ValueError(f"{n} patch tokens do not form a square grid")
        x = patches.transpose(1, 2).reshape(b, d, side, side)
        return F.adaptive_avg_pool2d(x, self.cfg.grid).permute(0, 2, 3, 1)

    def object_vectors(self, patches: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Average the tokens of each object and give that vector back to its patches.

        ids [B, N]: 0..max_objects-1, or -1 for patches in no object (these get a zero vector).
        """
        member = F.one_hot(ids.clamp(min=0), self.cfg.max_objects).to(patches.dtype)
        member = member * (ids >= 0).unsqueeze(-1)
        means = member.transpose(1, 2) @ patches / member.sum(1).clamp(min=1).unsqueeze(-1)
        return member @ means

    @torch.no_grad()
    def compact(self, tokens: torch.Tensor, object_ids: torch.Tensor | None = None) -> torch.Tensor:
        """compact_with_grad without gradients, for cached features."""
        return self.compact_with_grad(tokens, object_ids)

    def compact_with_grad(self, tokens: torch.Tensor, object_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Everything forward_compact needs: [B, 1 + 2 * grid * grid, dim]. Gradients reach the tokens.

        Order: CLS, local cells, object cells. It has no trained parameters, so it can be computed once.
        The object cells are zero when object_ids is None. Patches with id -1 also count as zero.
        """
        cells = self.cfg.grid ** 2
        tokens = F.layer_norm(tokens.float(), (tokens.shape[-1],))
        patches = tokens[:, 1:]
        local = self.to_grid(patches).reshape(len(tokens), cells, -1)
        if object_ids is None:
            objects = torch.zeros_like(local)
        else:
            objects = self.to_grid(self.object_vectors(patches, object_ids)).reshape(len(tokens), cells, -1)
        return torch.cat([tokens[:, :1], local, objects], 1)

    def forward(self, tokens: torch.Tensor, object_ids: torch.Tensor | None = None) -> dict:
        if self.cfg.use_object and object_ids is None:
            raise ValueError("object_ids are needed when use_object is True")
        return self.forward_compact(self.compact(tokens, object_ids))

    def forward_compact(self, compact: torch.Tensor) -> dict:
        cfg = self.cfg
        cells = cfg.grid ** 2
        x = compact.float() * self.norm_scale + self.norm_bias

        def as_grid(part: torch.Tensor) -> torch.Tensor:
            return part.reshape(len(x), cfg.grid, cfg.grid, -1)

        g = F.gelu(self.global_proj(x[:, 0]))
        parts = [g[:, None, None, :].expand(-1, cfg.grid, cfg.grid, -1)]
        if self.object_proj is not None:
            parts.append(F.gelu(self.object_proj(as_grid(x[:, 1 + cells:1 + 2 * cells]))))
        context_parts = list(parts)
        local = None
        if self.local_proj is not None:
            local = F.gelu(self.local_proj(as_grid(x[:, 1:1 + cells])))
            parts.append(local)

        if self.concat is not None:
            fused = self.concat(torch.cat(parts, -1))
        else:
            fused = self.context(torch.cat(context_parts, -1))
            if self.gate is not None:
                gate = torch.sigmoid(self.gate(torch.cat(parts, -1)))
                fused = gate * local + (1 - gate) * fused
        global_pre, cell_pre = self.global_hash(g), self.cell_hash(fused)
        return {"global_pre": global_pre, "cell_pre": cell_pre,
                "global_code": sign_ste(global_pre), "cell_code": sign_ste(cell_pre)}


class DecisionHead(nn.Module):
    """Two hashes in, 3-class logits and localization logits out. It never sees pixels or tokens."""

    def __init__(self, channels: int = 32, classes: int = 3) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(2, channels, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(channels, channels, 3, padding=1), nn.GELU())
        self.loc = nn.Conv2d(channels, 1, 1)
        self.cls = nn.Linear(2 * channels, classes)

    def forward(self, query_global, query_cells, ref_global, ref_cells) -> dict:
        cell_map = hamming_map(query_cells, ref_cells)
        dist = global_hamming(query_global, ref_global)
        x = self.body(torch.stack([cell_map, dist[:, None, None].expand_as(cell_map)], 1))
        pooled = torch.cat([x.mean((2, 3)), x.amax((2, 3))], -1)
        return {"logits": self.cls(pooled), "loc_logits": self.loc(x).squeeze(1),
                "map": cell_map, "global_distance": dist}
