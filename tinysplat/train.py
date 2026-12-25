"""Rebuild a 3D scene from photos: fit 3D Gaussians so that their renders match."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .colmap import View
from .ops import MAX_OPACITY, Camera, render_3d
from .reference import rotations

RATES = {"position": 1.6e-4, "log_size": 5e-3, "quaternion": 1e-3, "colour": 1e-2, "opacity": 5e-2}


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Structural similarity of two (H, W, 3) images: compares local mean, contrast and pattern."""
    ramp = torch.arange(11, dtype=a.dtype, device=a.device) - 5
    k = (-(ramp**2) / (2 * 1.5**2)).exp()
    k = k / k.sum()

    def blur(x):
        x = F.conv2d(x, k.view(1, 1, 1, -1).expand(x.shape[1], 1, 1, -1), padding=(0, 5), groups=x.shape[1])
        return F.conv2d(x, k.view(1, 1, -1, 1).expand(x.shape[1], 1, -1, 1), padding=(5, 0), groups=x.shape[1])

    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    ma, mb, aa, bb, ab = blur(torch.cat([a, b, a * a, b * b, a * b], 1)).split(3, 1)
    va, vb, cab = aa - ma**2, bb - mb**2, ab - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * cab + 9e-4)) / ((ma**2 + mb**2 + 1e-4) * (va + vb + 9e-4))).mean()


def psnr(image: torch.Tensor, target: torch.Tensor) -> float:
    return -10 * math.log10((image.clamp(0, 1) - target).square().mean().item())


class Scene:
    """The Gaussians, as unconstrained tensors, together with their Adam state.

    Adam is written out here because Gaussians come and go during training, and their running
    averages have to come and go with them.
    """

    def __init__(self, positions: torch.Tensor, colours: torch.Tensor, device: str):
        # Start each point as a ball about as large as the gaps to its three nearest neighbours.
        points = positions.numpy().astype(np.float64)
        gaps = cKDTree(points).query(points, k=4)[0][:, 1:]
        size = torch.from_numpy(np.sqrt((gaps**2).mean(1))).float().clamp_min(1e-7)
        n = len(positions)
        self.p = {
            "position": positions.clone(),
            "log_size": size.log()[:, None].repeat(1, 3),
            "quaternion": torch.tensor([1.0, 0, 0, 0]).repeat(n, 1),
            "colour": torch.logit(colours.clamp(0.01, 0.99)),
            "opacity": torch.full((n, 1), math.log(0.1 / 0.9)),
        }
        self.p = {k: v.to(device).requires_grad_() for k, v in self.p.items()}
        self.mean = {k: torch.zeros_like(v) for k, v in self.p.items()}
        self.square = {k: torch.zeros_like(v) for k, v in self.p.items()}
        self.steps = 0

    def __len__(self):
        return len(self.p["position"])

    def render(self, camera: Camera, flat_shapes=None) -> torch.Tensor:
        p = self.p
        shapes = torch.cat([p["position"], p["log_size"], p["quaternion"]], 1)
        return render_3d(shapes, p["colour"].sigmoid(), MAX_OPACITY * p["opacity"].sigmoid(), camera, flat_shapes=flat_shapes)

    @torch.no_grad()
    def step(self, rates: dict[str, float], b1=0.9, b2=0.999):
        self.steps += 1
        for k, x in self.p.items():
            self.mean[k].lerp_(x.grad, 1 - b1)
            self.square[k].lerp_(x.grad.square(), 1 - b2)
            mean, square = self.mean[k] / (1 - b1**self.steps), self.square[k] / (1 - b2**self.steps)
            x -= rates[k] * mean / (square.sqrt() + 1e-15)
            x.grad = None

    @torch.no_grad()
    def replace(self, keep: torch.Tensor, new: dict[str, torch.Tensor]):
        """Drop the Gaussians not in `keep` and add `new` ones, which start with empty Adam averages."""
        for k in self.p:
            self.p[k] = torch.cat([self.p[k][keep], new[k]]).requires_grad_()
            for state in (self.mean, self.square):
                state[k] = torch.cat([state[k][keep], torch.zeros_like(new[k])])

    @torch.no_grad()
    def densify(self, pull: torch.Tensor, extent: float, threshold: float, limit: int):
        """Add detail where it is missing, and remove what is not used.

        `pull` (N,) is how strongly the loss wants to move each Gaussian on the screen. A strong pull means one
        Gaussian is covering for several. Small ones are cloned; large ones are split in two smaller ones.
        """
        size = self.p["log_size"].exp().amax(1)
        visible = self.p["opacity"].sigmoid()[:, 0] > 0.005
        wanted = (pull > threshold) & visible
        room = limit - int(visible.sum())
        if wanted.sum() > room:
            order = pull.masked_fill(~wanted, 0).argsort(descending=True)
            wanted = torch.zeros_like(wanted).index_fill_(0, order[: max(0, room)], True)
        large = size > 0.01 * extent
        clone, split = wanted & ~large, wanted & large
        copies = {k: v[clone] for k, v in self.p.items()}
        halves = {k: v[split].repeat(2, *[1] * (v.ndim - 1)) for k, v in self.p.items()}
        # The two halves land at random places inside the Gaussian they came from.
        offset = torch.randn_like(halves["position"]) * halves["log_size"].exp()
        halves["position"] = halves["position"] + (rotations(halves["quaternion"]) @ offset[..., None])[..., 0]
        halves["log_size"] = halves["log_size"] - math.log(1.6)
        keep = visible & ~split & (size < 0.5 * extent)
        self.replace(keep, {k: torch.cat([copies[k], halves[k]]) for k in self.p})


def scene_extent(views: list[View]) -> float:
    centres = torch.stack([v.camera.centre for v in views])
    return 1.1 * float((centres - centres.mean(0)).norm(dim=1).max())


def train(
    scene: Scene, views: list[View], steps: int, limit: int = 1_000_000, threshold: float = 2e-4, seed: int = 0, on_step=None
):
    device = scene.p["position"].device
    rng, extent = np.random.default_rng(seed), scene_extent(views)
    torch.manual_seed(seed)
    photos = [v.photo.to(device) for v in views]
    pull, seen = torch.zeros(len(scene), device=device), torch.zeros(len(scene), device=device)
    queue = []
    for step in range(1, steps + 1):
        queue = queue or rng.permutation(len(views)).tolist()
        i = queue.pop()
        camera, target, flat = views[i].camera, photos[i].float() / 255, []
        image = scene.render(camera, flat)
        flat[0].retain_grad()
        loss = 0.8 * (image - target).abs().mean() + 0.2 * (1 - ssim(image, target))
        loss.backward()
        rates = dict(RATES)
        rates["position"] *= extent * 0.01 ** (step / steps)
        scene.step(rates)

        if step <= steps // 2:
            # In units of half the image, so the threshold does not depend on the resolution.
            moved = flat[0].grad[:, :2] * torch.tensor([camera.width / 2, camera.height / 2], device=device)
            pull += moved.norm(dim=1)
            seen += moved.any(1)
            if step >= 500 and step % 100 == 0:
                scene.densify(pull / seen.clamp_min(1), extent, threshold, limit)
                pull, seen = torch.zeros(len(scene), device=device), torch.zeros(len(scene), device=device)
        if on_step:
            on_step(step, loss)


@torch.no_grad()
def evaluate(scene: Scene, views: list[View]) -> dict[str, float]:
    device = scene.p["position"].device
    scores = []
    for v in views:
        target, image = v.photo.to(device).float() / 255, scene.render(v.camera)
        scores.append((psnr(image, target), ssim(image.clamp(0, 1), target).item()))
    return dict(zip(("psnr", "ssim"), np.mean(scores, 0).round(4).tolist()))
