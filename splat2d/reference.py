"""The same renderer in a few lines of plain PyTorch.

Slow and memory-hungry, but easy to trust: autograd derives its backward pass. The kernels are
tested against it.
"""

import torch

CUTOFF = 3.0


def render_reference(params: torch.Tensor, width: int, height: int, background=(0.0, 0.0, 0.0)) -> torch.Tensor:
    """params (N, 9): mx, my, log_sx, log_sy, theta, r, g, b, opacity. Returns (height, width, 3)."""
    y, x = torch.meshgrid(
        torch.arange(height, dtype=params.dtype, device=params.device) + 0.5,
        torch.arange(width, dtype=params.dtype, device=params.device) + 0.5,
        indexing="ij",
    )
    mx, my, log_sx, log_sy, theta = (params[:, i, None, None] for i in range(5))
    colour, opacity = params[:, 5:8], params[:, 8, None, None]
    dx, dy = x - mx, y - my
    u = (theta.cos() * dx + theta.sin() * dy) * (-log_sx).exp()
    v = (theta.cos() * dy - theta.sin() * dx) * (-log_sy).exp()
    q = u**2 + v**2
    alpha = torch.where(q < CUTOFF**2, opacity * (-0.5 * q).exp(), 0.0)  # (N, H, W)
    # Light that reaches each Gaussian: everything the ones in front let through.
    through = torch.cat([torch.ones_like(alpha[:1]), (1 - alpha).cumprod(0)])
    image = torch.einsum("nhw,nc->hwc", through[:-1] * alpha, colour)
    return image + through[-1][..., None] * torch.as_tensor(background, dtype=params.dtype, device=params.device)
