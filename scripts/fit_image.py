"""Turn a picture into Gaussians.

    python scripts/fit_image.py photo.jpg --gaussians 20000 --out out/

Writes result.png (target | result), progress.gif and gaussians.pt.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaussian_splatting import available, render
from gaussian_splatting.fit import fit, psnr

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("image", type=Path)
ap.add_argument("--gaussians", type=int, default=20_000)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--size", type=int, default=512, help="longest side in pixels")
ap.add_argument("--device", default="cuda" if available("cuda") else "cpu")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", type=Path, default=Path("out"))
args = ap.parse_args()

picture = Image.open(args.image).convert("RGB")
picture.thumbnail((args.size, args.size), Image.Resampling.LANCZOS)
target = torch.from_numpy(np.array(picture)).to(args.device).float() / 255
h, w = target.shape[:2]
# More frames early on, when more changes.
keep = {int(args.steps * (i / 40) ** 2.5) for i in range(40)} | {args.steps - 1}
frames = []


def to_uint8(image):
    return (image.clamp(0, 1) * 255).round().byte().cpu().numpy()


def record(step, image):
    if step in keep:
        frames.append(Image.fromarray(to_uint8(image)))
        print(f"step {step:5d}  PSNR {psnr(image, target):.2f} dB", flush=True)


begin = time.time()
params = fit(target, args.gaussians, args.steps, args.seed, record)
result = render(params, w, h)
seconds = time.time() - begin
print(f"{len(params)} Gaussians, {w}x{h}, {args.steps} steps in {seconds:.1f} s on {args.device}")
print(f"PSNR {psnr(result, target):.2f} dB")

args.out.mkdir(parents=True, exist_ok=True)
Image.fromarray(np.hstack([to_uint8(target), to_uint8(result)])).save(args.out / "result.png")
frames[0].save(args.out / "progress.gif", save_all=True, append_images=frames[1:] + [frames[-1]] * 12, duration=90, loop=0)
torch.save(params.cpu(), args.out / "gaussians.pt")
