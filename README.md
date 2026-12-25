# 3D Gaussian Splatting in CUDA

A small 3D Gaussian Splatting renderer and trainer in CUDA, with a hand-derived backward pass. Give it photos of a place, and it rebuilds
a 3D scene you can look at from new angles. It is a learning project, built with AI assistance (Claude Code), to understand how the
method works all the way down to the GPU.

![A camera circling a garden table, rendered from 3D Gaussians](assets/garden.gif)

*A garden rebuilt from 161 photos. No photo was taken from this camera path.*

- **CUDA kernels** for projection, tile binning, front-to-back blending and the backward pass ([`src/splat.cu`](src/splat.cu)).
- **Gradients derived by hand** ([`src/splat.h`](src/splat.h)), from pixel colours back to 3D position, size and rotation. Tested against
  PyTorch autograd in double precision.
- **A complete trainer**: reads COLMAP scenes, adds and removes Gaussians as it learns, and is scored on photos it never saw.
- **A CPU build from the same maths**, so everything can be tested without a GPU.

## Result

Mip-NeRF 360 "garden", 1297×840, 15,000 steps on one Tesla T4. The 24 test photos (every eighth) were not used for training.

| Gaussians | Test PSNR | Test SSIM | Training photos PSNR | Training time |
|---:|---:|---:|---:|---:|
| 250,000 | 25.0 dB | 0.743 | 25.5 dB | 11 min |
| 1,000,000 | **26.0 dB** | **0.808** | 27.1 dB | 17 min |

![Real photo on the left, render on the right](assets/garden_compare.jpg)

*A test photo (left) and the render from the same place (right).*

## Run it

Needs PyTorch, SciPy, OpenCV, Pillow, and `nvcc` for the GPU version. A free Kaggle GPU notebook has all of them.

```bash
make            # or: make cpu
python -m pytest -q
python scripts/download_scene.py garden
python scripts/train_scene.py data/garden --out out/garden
```

It also works in 2D, turning one picture into Gaussians:

```bash
python scripts/fit_image.py assets/cat.png --gaussians 3000
```

![A cat appearing out of 2D Gaussians](assets/progress.gif)

## How it works

1. **Project** every 3D Gaussian to a 2D one, using a first-order approximation of the camera, and sort by depth (PyTorch's sort).
2. **Bin**: find the 16×16 tiles each Gaussian touches. Count, prefix sum, write (tile, Gaussian) pairs, then a *stable* radix sort by
   tile keeps each tile's list in depth order. This scan and sort come from NVIDIA's CUB library.
3. **Render**: one 256-thread block per tile. Each thread blends its pixel front to back.
4. **Backward**: each thread walks its list back to front, undoing the blending one Gaussian at a time, so nothing is stored per pixel.
   The 32 pixels of a warp add up their gradients before touching shared memory.
5. **Train** with L1 + SSIM loss and Adam. Where the loss pulls hard on a Gaussian, it is cloned or split; invisible ones are removed.

## Speed of the 2D renderer

Milliseconds on a Tesla T4, 512×512, median, random scenes. Raw numbers: [`results/benchmark_t4.json`](results/benchmark_t4.json).

| Gaussians | 100 | 1,000 | 10,000 | 100,000 |
|---|---:|---:|---:|---:|
| Plain PyTorch, forward | 18.7 | 184 | out of memory | out of memory |
| CUDA, every pixel visits every Gaussian | 0.34 | 3.2 | 34.6 | 363 |
| **CUDA, tiled** (binning included) | **0.26** | **0.27** | **0.39** | **1.2** |
| *of which binning* | *0.19* | *0.17* | *0.16* | *0.25* |
| Forward + backward, one atomic add per pixel | 5.5 | 2.7 | 2.5 | 4.3 |
| **Forward + backward, summed per warp** | **0.88** | **1.0** | **1.4** | **4.0** |

- **Tiles matter more than anything else**: about 310× at 100,000 Gaussians against the same maths without them.
- **Summing per warp helps when Gaussians are large** (6.3× at 100), because many pixels fight over the same few numbers. At 100,000 a
  Gaussian covers few pixels, there is little to combine, and the gain is only 7%.
- **Stopping at opaque pixels gained nothing here**: these random scenes rarely become opaque enough.
- The PyTorch row is the simple reference used for testing, not an optimised baseline.

## Compared with gsplat

[gsplat](https://github.com/nerfstudio-project/gsplat) is the widely used CUDA library for this. Both render the same trained garden (1M
Gaussians, 1297×840) from the 24 test cameras on a Tesla T4. Median times, including projection and sorting:

| | Render | Render + backward |
|---|---:|---:|
| gsplat | **9.6 ms** | **36.9 ms** |
| This project | 12.1 ms | 43.4 ms |

gsplat is faster: this project takes about 25% longer to render and 18% longer for a training pass. gsplat also does much more, such as
view-dependent colour, lens distortion and several training strategies.

The two pictures agree to 32.7 dB. They are not identical because gsplat blurs each Gaussian slightly more and cuts it off later. The scene
was trained with this renderer's settings, so it scores 26.0 dB on the test photos here and 25.2 dB in gsplat. That does **not** mean this
renderer has better quality; a fair quality test would train separately with each. Reproduce with `scripts/compare_gsplat.py`.

## Limits

- Each Gaussian has one colour from every side, so reflections and shine are wrong. The original uses spherical harmonics.
- Trained for 15,000 steps with at most 1M Gaussians; the original paper uses 30,000 steps and more Gaussians.
- Only undistorted pinhole cameras. Camera poses must come from COLMAP.

[`LEARN.md`](LEARN.md) explains the maths and the CUDA step by step, with questions and exercises.

## Credits

Method: Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, 2023. Garden photos: Barron et al., *Mip-NeRF 360*,
2022 ([dataset](https://jonbarron.info/mipnerf360/)). Cat photo: "Chelsea" by Stéfan van der Walt (CC0), from scikit-image.
