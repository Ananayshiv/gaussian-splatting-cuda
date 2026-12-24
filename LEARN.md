# Understanding this code

Read `src/splat.h` first, then `src/splat.cu` from top to bottom. This page explains the parts that are not obvious.

## 1. One Gaussian

A Gaussian with centre `m`, size `(sx, sy)` and angle `θ` has alpha

    a(p) = opacity · exp(-q/2),    q = dᵀ Σ⁻¹ d,    d = p - m,    Σ = R(θ) diag(sx², sy²) R(θ)ᵀ

This is the exponent of a bivariate normal. Instead of building `Σ⁻¹`, rotate `d` into the Gaussian's own axes and divide by the sizes:

    u = ( cosθ·dx + sinθ·dy) / sx
    v = (-sinθ·dx + cosθ·dy) / sy        q = u² + v²

## 2. Blending

Front to back, with `T` the light still getting through:

    C += T · a · colour        T *= 1 - a

## 3. The backward pass

Let `g = dL/dC` for one pixel. Seen from Gaussian `i`, everything behind it has already merged into one colour `B`:

    C = (in front) + T · ( a·c + (1 - a)·B )

so

    dL/dc = g · T · a
    dL/da = T · g·(c - B)

Then the chain rule: `da/dq = -a/2`, and

    dq/dmx     = -2 (cosθ·u/sx - sinθ·v/sy)      dq/dlog sx = -2u²
    dq/dmy     = -2 (sinθ·u/sx + cosθ·v/sy)      dq/dlog sy = -2v²
    dq/dθ      = 2uv (sy/sx - sx/sy)             da/dopacity = a / opacity

Derive `dq/dθ` yourself: use `du/dθ = v·sy/sx` and `dv/dθ = -u·sx/sy`. It also makes sense: for a circle (`sx = sy`) it is zero.

**The memory trick.** Storing `T` for every pixel and Gaussian would be huge. Instead, the first loop finds the final `T`, and the second
walks back to front dividing by `(1 - a)` to recover each earlier value, while `B` grows from the background. The price: `a` may never
reach 1, which is why opacity is capped at 0.999.

## 4. Binning, for people who do competitive programming

You would write this as a counting sort: count, prefix sum, fill. On a GPU the "fill" is the problem: thousands of threads append to the
same tile at once, which loses the depth order. So:

1. each Gaussian counts its tiles, and a prefix sum gives it a private range to write to;
2. each Gaussian writes `(tile, id)` pairs into its range, in id order;
3. a **stable** sort by tile groups the pairs without disturbing the id order;
4. a binary search finds where every tile starts.

## 5. The GPU ideas

- **Warp**: 32 threads that execute together. If they need different work, they wait for each other. That is why a warp here covers an
  8×4 patch instead of a 32×1 row: neighbours hit the same Gaussians.
- **Race**: two threads doing `grad += x` can lose an update. `atomicAdd` fixes it, but threads that hit the same address queue up.
- **Warp sum**: `__shfl_down_sync` passes values between a warp's threads through registers. Five rounds (16, 8, 4, 2, 1) sum 32 values,
  so one atomic add replaces up to 32.
- **Order**: atomic adds arrive in any order and float addition is not associative, so gradients differ in the last digits between runs.

## 6. Questions you should be able to answer

1. Why must the sort be stable? What would you see if it were not?
2. Why does binning take about 0.2 ms almost regardless of the number of Gaussians?
3. Why does the warp sum give 5.6× with 100 Gaussians but only 7% with 100,000?
4. Why does every thread have to stay in the loop when using `__shfl_down_sync`? What breaks if one leaves early?
5. The 3-sigma cutoff makes the image slightly discontinuous. What does the backward pass ignore because of it?
6. What happens in the backward pass when `a` is very close to 1?
7. What would change for 3D?

## 7. Exercises, easiest first

1. **Break it.** Remove one minus sign in `add_gradient` and see which test fails. Then find a sign you can break without a failure, if any.
2. **Tile size.** Try 8 and 32. Predict the effect at 100 and at 100,000 Gaussians before you measure. (The pixel layout in `Pixel` and
   `BLOCK` must change too.)
3. **Tile sums.** Add up gradients over the whole 256-thread block in shared memory instead of per warp. Is it faster? When?
4. **Prune and split.** Every 200 steps, delete nearly invisible Gaussians and duplicate those with the largest position gradients. How
   many Gaussians do you save at the same PSNR?
5. **Go 3D.** Add a pinhole camera, project 3D covariances to 2D and sort by depth. The tile renderer can stay as it is.

The best way to learn it: close this folder and write `render_naive_kernel` from memory, then the tiled version. Exercises 3 and 4 are
open questions here, so whatever you find is your own result.
