"""Rebuild a 3D scene from photos, test it on photos it never saw, and film it.

    python scripts/download_scene.py garden
    python scripts/train_scene.py data/garden --out out/garden

Writes metrics.json, scene.pt, orbit.mp4, orbit.gif and compare_*.jpg (real photo | render).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaussian_splatting import Camera, available
from gaussian_splatting.colmap import load_scene
from gaussian_splatting.train import Scene, evaluate, train

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("scene", type=Path)
ap.add_argument("--images", default="images_4")
ap.add_argument("--steps", type=int, default=15_000)
ap.add_argument("--limit", type=int, default=1_000_000, help="most Gaussians allowed")
ap.add_argument("--threshold", type=float, default=2e-4, help="lower adds more Gaussians")
ap.add_argument("--device", default="cuda" if available("cuda") else "cpu")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--frames", type=int, default=180, help="length of the orbit film")
ap.add_argument("--out", type=Path, default=Path("out/scene"))
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)


def to_uint8(image):
    return (image.clamp(0, 1) * 255).round().byte().cpu().numpy()


def orbit(views, frames):
    """Cameras on a circle through the average position of the real ones, all looking at what those look at."""
    centres = torch.stack([v.camera.centre for v in views]).double()
    forward = torch.stack([v.camera.rotation[2] for v in views]).double()
    up = -torch.stack([v.camera.rotation[1] for v in views]).double().mean(0)
    up /= up.norm()
    # The point closest to all viewing directions, by least squares.
    across = torch.eye(3, dtype=torch.float64) - forward[:, :, None] * forward[:, None, :]
    target = torch.linalg.solve(across.sum(0), (across @ centres[:, :, None]).sum(0))[:, 0]
    offset = centres - target
    height = (offset @ up).median()
    radius = (offset - (offset @ up)[:, None] * up).norm(dim=1).median()
    side = torch.linalg.cross(up, forward[0])
    side /= side.norm()
    front = torch.linalg.cross(side, up)
    like = views[0].camera
    for angle in torch.arange(frames, dtype=torch.float64) * 2 * torch.pi / frames:
        eye = target + height * up + radius * (angle.cos() * front + angle.sin() * side)
        z = (target - eye) / (target - eye).norm()
        x = torch.linalg.cross(z, up)
        x /= x.norm()
        rotation = torch.stack([x, torch.linalg.cross(z, x), z])
        yield Camera(rotation.float(), (-rotation @ eye).float(), like.fx, like.fy, like.cx, like.cy, like.width, like.height)


views, points, colours = load_scene(args.scene, args.images)
# The usual split for this dataset: every eighth photo is held out.
testing, training = views[::8], [v for i, v in enumerate(views) if i % 8]
size = views[0].camera
print(f"{len(training)} training and {len(testing)} test photos of {size.width}x{size.height}, {len(points)} points", flush=True)
scene = Scene(points, colours, args.device)
history, begin = [], time.time()


def report(step, loss):
    if step % max(1, args.steps // 15) == 0:
        history.append(dict(step=step, seconds=round(time.time() - begin, 1), gaussians=len(scene), loss=round(loss.item(), 4)))
        print(json.dumps(history[-1]), flush=True)


train(scene, training, args.steps, args.limit, args.threshold, args.seed, report)
seconds = time.time() - begin
result = dict(
    scene=args.scene.name, images=args.images, steps=args.steps, seconds=round(seconds, 1), gaussians=len(scene),
    device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
    test=evaluate(scene, testing), train=evaluate(scene, training[:: max(1, len(training) // 24)]), history=history,
)  # fmt: skip
print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)
(args.out / "metrics.json").write_text(json.dumps(result, indent=1) + "\n")
# Half precision is plenty, except for positions.
torch.save({k: (v if k == "position" else v.half()).detach().cpu() for k, v in scene.p.items()}, args.out / "scene.pt")

with torch.no_grad():
    for i in np.linspace(0, len(testing) - 1, 4).astype(int):
        pair = np.hstack([testing[i].photo.numpy(), to_uint8(scene.render(testing[i].camera))])
        Image.fromarray(pair).save(args.out / f"compare_{i}.jpg", quality=92)
    w, h = size.width // 2 * 2, size.height // 2 * 2
    film, gif = cv2.VideoWriter(str(args.out / "orbit.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h)), []
    for i, camera in enumerate(orbit(views, args.frames)):
        frame = to_uint8(scene.render(camera))[:h, :w]
        film.write(frame[..., ::-1])
        if i % 3 == 0:
            gif.append(Image.fromarray(cv2.resize(frame, (480, 480 * h // w), interpolation=cv2.INTER_AREA)))
    film.release()
gif[0].save(args.out / "orbit.gif", save_all=True, append_images=gif[1:], duration=90, loop=0)
