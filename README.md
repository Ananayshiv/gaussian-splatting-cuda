# splat2d

A small, differentiable 2D Gaussian renderer written in CUDA, with a hand-derived backward pass. It turns a picture into
thousands of soft coloured ellipses by gradient descent. This is the 2D core of 3D Gaussian Splatting, built to understand how it works.

![A cat appearing out of Gaussians](assets/progress.gif)

*3,000 Gaussians fitted to a 451×300 photo. PSNR: 30.4 dB with 1,000 Gaussians, 33.6 dB with 3,000, 38.7 dB with 10,000 (1,500 steps).*

![Photo on the left, 3,000 Gaussians on the right](assets/result.png)

- **CUDA kernels** for tile binning, front-to-back blending and the backward pass ([`src/splat.cu`](src/splat.cu), about 220 lines).
- **Gradients derived by hand** ([`src/splat.h`](src/splat.h)) and checked against PyTorch autograd in double precision.
- **Works as a PyTorch function**, so any loss and optimiser can be used.
- **A CPU build from the same maths**, so everything can be tested without a GPU.

## Run it

Needs PyTorch, Pillow, and `nvcc` for the GPU version. A free Kaggle GPU notebook has all of them.

```bash
make            # or: make cpu
python -m pytest -q
python scripts/fit_image.py assets/cat.png --gaussians 3000
python scripts/benchmark.py --out results/mine.json
```

```python
from splat2d import render
image = render(params, width, height)  # params: (N, 9) = mx, my, log_sx, log_sy, theta, r, g, b, opacity
image.square().mean().backward()       # runs the CUDA backward kernel
```

## How it works

1. **Prepare**: compute sines, cosines and inverse sizes once per Gaussian.
2. **Bin**: find the 16×16 tiles each Gaussian touches. Count, prefix sum, write (tile, Gaussian) pairs, then a *stable* radix
   sort by tile keeps each tile's list in depth order. The scan and sort come from NVIDIA's CUB library.
3. **Render**: one 256-thread block per tile. Each thread blends its pixel front to back.
4. **Backward**: each thread walks its list back to front, undoing the blending one Gaussian at a time, so nothing is stored per pixel.
   The 32 pixels of a warp add up their gradients before touching shared memory.

## Speed

Milliseconds on a Tesla T4, 512×512, median, random scenes. Raw numbers: [`results/benchmark_t4.json`](results/benchmark_t4.json).

| Gaussians | 100 | 1,000 | 10,000 | 100,000 |
|---|---:|---:|---:|---:|
| Plain PyTorch, forward | 20.7 | 204 | out of memory | out of memory |
| CUDA, every pixel visits every Gaussian | 0.36 | 3.3 | 35.9 | 366 |
| **CUDA, tiled** (binning included) | **0.28** | **0.29** | **0.41** | **1.1** |
| *of which binning* | *0.20* | *0.18* | *0.18* | *0.24* |
| Forward + backward, one atomic add per pixel | 5.2 | 2.6 | 2.5 | 4.1 |
| **Forward + backward, summed per warp** | **0.93** | **1.1** | **1.5** | **3.9** |

What I take from this:

- **Tiles matter more than anything else**: 330× at 100,000 Gaussians against the same maths without them.
- **Summing per warp helps when Gaussians are large** (5.6× at 100), because hundreds of pixels fight over the same few numbers.
  At 100,000 a Gaussian covers few pixels, there is little to combine, and the gain is only 7%.
- **Stopping at opaque pixels gained nothing here**: these random scenes rarely become opaque enough.
- The PyTorch row is the simple reference used for testing. It is not an optimised baseline, so don't read it as "CUDA is 700× faster than PyTorch".

## Limits

- Depth order is fixed: the optimiser cannot move a Gaussian in front of another.
- The number of Gaussians is fixed; there is no splitting or pruning as in the 3D Gaussian Splatting paper.
- No 3D: that would add a camera, projection of 3D covariances, and sorting by depth.
- Not compared with established renderers such as gsplat, which should be expected to be faster and do far more.

[`LEARN.md`](LEARN.md) explains the maths and the CUDA step by step, with exercises.

Test photo: "Chelsea" by Stéfan van der Walt (CC0), from scikit-image. Method: Kerbl et al., *3D Gaussian Splatting for
Real-Time Radiance Field Rendering*, 2023.
