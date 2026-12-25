"""Fit Gaussians to a picture by gradient descent."""

import math

import torch

from .ops import MAX_OPACITY, render


def to_params(raw: torch.Tensor) -> torch.Tensor:
    """Unconstrained numbers (N, 9): centre, log sizes, angle, colour, opacity -> renderer parameters.

    Optimising sizes and an angle instead of the covariance itself keeps every ellipse valid.
    """
    c, s = raw[:, 4].cos(), raw[:, 4].sin()
    a, b = (2 * raw[:, 2:4]).exp().unbind(1)
    covariance = torch.stack([c * c * a + s * s * b, c * s * (a - b), s * s * a + c * c * b], 1)
    return torch.cat([raw[:, :2], covariance, raw[:, 5:8].sigmoid(), MAX_OPACITY * raw[:, 8:].sigmoid()], 1)


def psnr(image: torch.Tensor, target: torch.Tensor) -> float:
    return -10 * math.log10((image - target).square().mean().item())


def start(target: torch.Tensor, n: int, generator: torch.Generator) -> torch.Tensor:
    """Random positions, each with the colour of the picture there, sized to cover it about once."""
    h, w = target.shape[:2]
    raw = torch.zeros(n, 9)
    raw[:, 0], raw[:, 1] = torch.rand(n, generator=generator) * w, torch.rand(n, generator=generator) * h
    raw[:, 2:4] = math.log(math.sqrt(w * h / n) / 2)
    raw[:, 4] = torch.rand(n, generator=generator) * math.pi
    colour = target.cpu()[raw[:, 1].long().clamp(max=h - 1), raw[:, 0].long().clamp(max=w - 1)]
    raw[:, 5:8] = torch.logit(colour.clamp(0.02, 0.98))
    raw[:, 8] = 1.0
    return raw


def fit(target: torch.Tensor, n: int, steps: int, seed: int = 0, on_step=None) -> torch.Tensor:
    """target (H, W, 3) in 0..1, on the device to use. Returns the fitted parameters (n, 9)."""
    h, w = target.shape[:2]
    raw = start(target, n, torch.Generator().manual_seed(seed)).to(target.device)
    # Each kind of parameter gets its own step size: pixels, log-pixels, radians, logits.
    groups = {"position": (0, 2, 0.4), "scale": (2, 4, 0.02), "angle": (4, 5, 0.02), "colour": (5, 9, 0.04)}
    parts = {k: raw[:, a:b].clone().requires_grad_() for k, (a, b, _) in groups.items()}
    opt = torch.optim.Adam([dict(params=[parts[k]], lr=lr, base=lr) for k, (_, _, lr) in groups.items()])
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = group["base"] * 0.05 ** (step / steps)
        image = render(to_params(torch.cat(list(parts.values()), 1)), w, h)
        loss = (image - target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            parts["scale"].clamp_(math.log(0.3), math.log(max(h, w) / 4))
        if on_step:
            on_step(step, image.detach())
    return to_params(torch.cat(list(parts.values()), 1)).detach()
