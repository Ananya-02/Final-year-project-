"""White-box Variant A: PGD on the pixels of an edited image, to lower a differentiable distance.

This is a robustness test of the project's own hash on public research images. It runs at the model
input size (224x224). Variant B (optimising diffusion latents) is not feasible on this CPU.
"""
from collections.abc import Callable

import torch


def to_8bit(x: torch.Tensor) -> torch.Tensor:
    """Round to values that an ordinary 8-bit image can store."""
    return torch.round(x.clamp(0, 1) * 255) / 255


def pgd_minimise(start: torch.Tensor, distance: Callable[[torch.Tensor], torch.Tensor], eps: float,
                 step: float, steps: int) -> torch.Tensor:
    """Lower distance(x) inside an L-infinity ball of size eps around start, values 0 to 1.

    start is one 8-bit image [1, 3, H, W] and distance returns a scalar. There is no random start, so
    the result is repeatable. Every iterate is rounded to 8 bits before it is compared, and the
    unchanged image is a candidate too. The result is therefore never worse than start on this
    distance, and it is always a real 8-bit image inside the ball.
    """
    start = start.detach()
    if not torch.allclose(start, to_8bit(start), atol=1e-6):
        raise ValueError("start must hold 8-bit values between 0 and 1")
    eps = int(eps * 255 + 1e-6) / 255   # whole 8-bit steps, so rounding cannot leave the ball
    low, high = (start - eps).clamp(0, 1), (start + eps).clamp(0, 1)
    x, best = start.clone(), start.clone()
    with torch.no_grad():
        best_value = float(distance(start))
    for _ in range(steps):
        x = x.detach().requires_grad_(True)
        grad, = torch.autograd.grad(distance(x), x)
        x = torch.minimum(torch.maximum(x.detach() - step * grad.sign(), low), high)
        candidate = to_8bit(x)
        with torch.no_grad():
            value = float(distance(candidate))
        if value < best_value:
            best, best_value = candidate.clone(), value
    return best
