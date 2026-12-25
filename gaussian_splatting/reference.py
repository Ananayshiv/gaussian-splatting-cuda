"""The same maths in a few lines of plain PyTorch.

Slow and memory-hungry, but easy to trust: autograd derives its backward pass. The kernels are
tested against it.
"""

import torch

CUTOFF = 3.0
MIN_BLUR = 0.1


def render_reference(params: torch.Tensor, width: int, height: int, background=(0.0, 0.0, 0.0)) -> torch.Tensor:
    """params (N, 9): mx, my, sxx, sxy, syy, r, g, b, opacity. Returns (height, width, 3)."""
    y, x = torch.meshgrid(
        torch.arange(height, dtype=params.dtype, device=params.device) + 0.5,
        torch.arange(width, dtype=params.dtype, device=params.device) + 0.5,
        indexing="ij",
    )
    mx, my, sxx, sxy, syy = (params[:, i, None, None] for i in range(5))
    colour, opacity = params[:, 5:8], params[:, 8, None, None]
    dx, dy = x - mx, y - my
    q = (syy * dx**2 - 2 * sxy * dx * dy + sxx * dy**2) / (sxx * syy - sxy**2)
    alpha = torch.where(q < CUTOFF**2, opacity * (-0.5 * q).exp(), 0.0)  # (N, H, W)
    # Light that reaches each Gaussian: everything the ones in front let through.
    through = torch.cat([torch.ones_like(alpha[:1]), (1 - alpha).cumprod(0)])
    image = torch.einsum("nhw,nc->hwc", through[:-1] * alpha, colour)
    return image + through[-1][..., None] * torch.as_tensor(background, dtype=params.dtype, device=params.device)


def rotations(quaternions: torch.Tensor) -> torch.Tensor:
    """(N, 4) as w, x, y, z, any length -> (N, 3, 3)."""
    w, x, y, z = (quaternions / quaternions.norm(dim=1, keepdim=True)).unbind(1)
    rows = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return torch.stack(rows, 1).view(-1, 3, 3)


def project_reference(shapes: torch.Tensor, camera) -> torch.Tensor:
    """Like ops.project, for Gaussians in view of the camera. Returns the 2D shapes (N, 5)."""
    W, t = camera.rotation.to(shapes), camera.translation.to(shapes)
    x, y, z = (shapes[:, :3] @ W.T + t).unbind(1)
    zero = torch.zeros_like(z)
    J = torch.stack([camera.fx / z, zero, -camera.fx * x / z**2, zero, camera.fy / z, -camera.fy * y / z**2], 1).view(-1, 2, 3)
    M = rotations(shapes[:, 6:]) * shapes[:, None, 3:6].exp()
    S = J @ W @ M @ M.mT @ W.T @ J.mT
    mean = torch.stack([camera.fx * x / z + camera.cx, camera.fy * y / z + camera.cy], 1)
    return torch.cat([mean, S[:, :1, 0] + MIN_BLUR, S[:, :1, 1], S[:, 1:, 1] + MIN_BLUR], 1)
