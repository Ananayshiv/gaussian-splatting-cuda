"""Time each version on random scenes and write a JSON file.

    python scripts/benchmark.py --out results/benchmark.json

Reports the median over many runs, waiting for the GPU before reading the clock.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gaussian_splatting import available, bin_tiles, render, render_naive, render_reference

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--device", default="cuda" if available("cuda") else "cpu")
ap.add_argument("--size", type=int, default=512)
ap.add_argument("--counts", type=int, nargs="+", default=[100, 1_000, 10_000, 100_000])
ap.add_argument("--seconds", type=float, default=1.5, help="time spent on each measurement")
ap.add_argument("--out", type=Path)
args = ap.parse_args()
size, device = args.size, args.device


def scene(n):
    """Random Gaussians whose size shrinks as their number grows, so the picture stays about equally covered."""
    g = torch.Generator().manual_seed(0)
    r = torch.rand(n, 9, generator=g)
    r[:, :2] *= size
    a, b = (size / n**0.5 * (0.3 + 0.7 * r[:, 2:4])).square().unbind(1)
    c, s = (r[:, 4] * 6.28).cos(), (r[:, 4] * 6.28).sin()
    r[:, 2], r[:, 3], r[:, 4] = c * c * a + s * s * b, c * s * (a - b), s * s * a + c * c * b
    r[:, 8] = 0.1 + 0.8 * r[:, 8]
    return r.to(device)


def wait():
    if device == "cuda":
        torch.cuda.synchronize()


def timed(run):
    """Median milliseconds, or None if it runs out of memory."""
    try:
        for _ in range(3):
            run()
        times, begin = [], time.perf_counter()
        while len(times) < 5 or (time.perf_counter() - begin < args.seconds and len(times) < 1000):
            wait()
            t = time.perf_counter()
            run()
            wait()
            times.append(1000 * (time.perf_counter() - t))
        return round(statistics.median(times), 4)
    except torch.OutOfMemoryError:
        return None
    finally:
        if device == "cuda":
            torch.cuda.empty_cache()


def both_ways(draw, params):
    def run():
        p = params.detach().requires_grad_()
        draw(p).square().sum().backward()

    return run


report = dict(device=torch.cuda.get_device_name() if device == "cuda" else "cpu", torch=torch.__version__, size=size, ms={})
for n in args.counts:
    p = scene(n)
    row = {
        "pytorch forward": timed(lambda: render_reference(p, size, size)),
        "naive forward": timed(lambda: render_naive(p, size, size)),
        "binning only": timed(lambda: bin_tiles(p, size, size)),
        "tiled forward": timed(lambda: render(p, size, size)),
        "tiled forward, no early stop": timed(lambda: render(p, size, size, min_light=0)),
        "pytorch forward+backward": timed(both_ways(lambda q: render_reference(q, size, size), p)),
        "tiled forward+backward, atomics": timed(both_ways(lambda q: render(q, size, size, warp_sum=False), p)),
        "tiled forward+backward, warp sums": timed(both_ways(lambda q: render(q, size, size), p)),
    }
    bins = bin_tiles(p, size, size)
    report["ms"][n] = row
    report.setdefault("gaussians_per_tile", {})[n] = round(len(bins.ids) / (len(bins.offsets) - 1), 1)
    print(n, json.dumps(row), flush=True)
if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
