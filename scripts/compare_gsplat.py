"""Compare with gsplat, the widely used CUDA library, on a scene trained by train_scene.py.

    pip install gsplat
    python scripts/compare_gsplat.py data/garden out/garden/scene.pt

Both render the same Gaussians from the same cameras. Two small differences remain: gsplat widens each Gaussian a
little more (0.3 instead of 0.1 pixels^2) and cuts it off a little later.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import gsplat
import torch
from gsplat import rasterization

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaussian_splatting import MAX_OPACITY, render_3d
from gaussian_splatting.colmap import load_scene
from gaussian_splatting.train import psnr

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("scene", type=Path)
ap.add_argument("gaussians", type=Path)
ap.add_argument("--images", default="images_4")
ap.add_argument("--out", type=Path)
args = ap.parse_args()

p = {k: v.float().cuda() for k, v in torch.load(args.gaussians).items()}
colours, opacities = p["colour"].sigmoid(), MAX_OPACITY * p["opacity"].sigmoid()
shapes = torch.cat([p["position"], p["log_size"], p["quaternion"]], 1)
views = load_scene(args.scene, args.images)[0][::8]


def ours(camera, inputs):
    return render_3d(*inputs, camera)


def theirs(camera, inputs):
    shapes, colours, opacities = inputs
    pose = torch.eye(4)
    pose[:3, :3], pose[:3, 3] = camera.rotation, camera.translation
    k = torch.tensor([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1.0]])
    return rasterization(
        shapes[:, :3], shapes[:, 6:], shapes[:, 3:6].exp(), opacities[:, 0], colours, pose[None].cuda(), k[None].cuda(),
        camera.width, camera.height, near_plane=0.01, far_plane=1e10,
    )[0][0]  # fmt: skip


def milliseconds(draw, backward):
    times = []
    for repeat in range(4):
        for v in views:
            inputs = [t.detach().requires_grad_(backward) for t in (shapes, colours, opacities)]
            torch.cuda.synchronize()
            begin = time.perf_counter()
            with torch.set_grad_enabled(backward):
                image = draw(v.camera, inputs)
                if backward:
                    image.square().mean().backward()
            torch.cuda.synchronize()
            if repeat:  # the first round warms up
                times.append(1000 * (time.perf_counter() - begin))
    return round(statistics.median(times), 2)


inputs, camera = (shapes, colours, opacities), views[0].camera
report = dict(
    device=torch.cuda.get_device_name(), gsplat_version=gsplat.__version__, gaussians=len(shapes),
    width=camera.width, height=camera.height,
)  # fmt: skip
methods = {"ours": ours, "gsplat": theirs}
with torch.no_grad():
    agreement = [psnr(ours(v.camera, inputs), theirs(v.camera, inputs).clamp(0, 1)) for v in views]
    report["psnr between the two renders"] = round(statistics.mean(agreement), 2)
    for name, draw in methods.items():
        scores = [psnr(draw(v.camera, inputs), v.photo.cuda().float() / 255) for v in views]
        report[name] = {"test psnr": round(statistics.mean(scores), 3)}
for name, draw in methods.items():
    report[name] |= {"forward ms": milliseconds(draw, False), "forward+backward ms": milliseconds(draw, True)}
print(json.dumps(report, indent=1))
if args.out:
    args.out.write_text(json.dumps(report, indent=1) + "\n")
