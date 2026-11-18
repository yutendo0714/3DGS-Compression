"""Set-R's labels (E030): the rank of each offset within its anchor, which picks the render MLP row it uses.

The offsets of an anchor are ordered by the projection of their world displacement (offset * scaling[:3] in the
Scaffold-GS stage; in COSA's isotropic coordinates the displacement has the same direction) on a fixed generic
direction; ties (the all-zero initial offsets) in slot order. A decoder can compute the rank from the decoded
offsets alone. No side effects on import (gsclab.models.scaffold_rank patches the renderer).
"""
import torch

DIRECTION = (1.0, 2.0 ** 0.5, 3.0 ** 0.5)          # normalised below; generic, so ties are measure-zero


def direction(like: torch.Tensor) -> torch.Tensor:
    u = torch.tensor(DIRECTION, dtype=like.dtype, device=like.device)
    return u / u.norm()


@torch.no_grad()
def offset_rank(offsets: torch.Tensor, scaling: torch.Tensor) -> torch.Tensor:
    """(N, K) rank of every offset within its anchor along DIRECTION of the world displacement; ties in slot order.

    offsets (N, K, 3); scaling (N, 3) or (N, 6), of which the first three scale the offsets."""
    key = (offsets * scaling[:, None, :3]) @ direction(offsets)
    order = torch.argsort(key, dim=1, stable=True)
    rank = torch.empty_like(order)
    return rank.scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand_as(order).contiguous())


def by_rank(rows: torch.Tensor, rank: torch.Tensor, width: int) -> torch.Tensor:
    """Per-offset values (N*K, width) from per-row MLP outputs (N, K*width): offset k of anchor i gets row rank[i, k]."""
    n, k = rank.shape
    rows = rows.reshape(n, k, width)
    return rows.gather(1, rank[:, :, None].expand(n, k, width)).reshape(n * k, width)


@torch.no_grad()
def relabelled_share(offsets: torch.Tensor, scaling: torch.Tensor) -> float:
    """Share of offsets whose rank differs from their slot index (whether the rank labels did anything)."""
    rank = offset_rank(offsets, scaling)
    return float((rank != torch.arange(rank.shape[1], device=rank.device)).float().mean())


@torch.no_grad()
def active_rank(offsets: torch.Tensor, scaling: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """(N, K) ranks with the active offsets first, ranked among themselves, then the inactive ones; each group
    along DIRECTION of the displacement offsets * scaling (scaling (N, 1) or (N, >=3)), ties in slot order.

    A decoder that has only the active offsets of an anchor computes their ranks 0..K_active-1 from them."""
    scale = scaling[:, None, :3] if scaling.shape[1] >= 3 else scaling[:, None, :1]
    key = (offsets * scale) @ direction(offsets)
    order = torch.argsort(key, dim=1, stable=True)
    inactive = (~active.bool()).gather(1, order).to(torch.int64)
    order = order.gather(1, torch.argsort(inactive, dim=1, stable=True))
    rank = torch.empty_like(order)
    return rank.scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand_as(order).contiguous())
