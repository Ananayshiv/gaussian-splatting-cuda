# Understanding this code

Read `src/splat.h` first, then `src/splat.cu` from top to bottom. This page explains the parts that are not obvious.

## 1. One 2D Gaussian

A Gaussian with centre `m` and covariance `S` (2×2, in pixels²) has alpha

    a(p) = opacity · exp(-q/2),    q = dᵀ S⁻¹ d,    d = p - m

This is the exponent of a bivariate normal. The code computes `w = S⁻¹ d` first, because `q = d·w` and the backward pass needs `w` again.
The box around the 3-sigma ellipse is simply `m ± 3·√Sxx` by `± 3·√Syy`: how far a Gaussian reaches along x depends only on its variance in x.

## 2. Blending

Front to back, with `T` the light still getting through:

    C += T · a · colour        T *= 1 - a

## 3. The backward pass

Let `g = dL/dC` for one pixel. Seen from Gaussian `i`, everything behind it has already merged into one colour `B`:

    C = (in front) + T · ( a·c + (1 - a)·B )

so

    dL/dc = g · T · a
    dL/da = T · g·(c - B)

Then the chain rule: `da/dq = -a/2`, `da/dopacity = a / opacity`, and

    dq/dm = -2 w        dq/dS = -w wᵀ

The second one comes from `d(S⁻¹) = -S⁻¹ dS S⁻¹`. Check it once on paper; it is the heart of the method.

**The memory trick.** Storing `T` for every pixel and Gaussian would be huge. Instead, the first loop finds the final `T`, and the second
walks back to front dividing by `(1 - a)` to recover each earlier value, while `B` grows from the background. The price: `a` may never
reach 1, which is why opacity is capped at 0.999.

## 4. From 3D to 2D

A 3D Gaussian has a position, three sizes and a rotation (a quaternion). Its covariance is `M Mᵀ` with `M = R · diag(size)`, which is always
valid, whatever the optimiser does to the numbers. That is why nobody optimises the covariance matrix directly.

A linear map `A` turns covariance `Σ` into `A Σ Aᵀ`. The camera rotation `W` is linear, but dividing by depth is not, so it is replaced
by its derivative `J` at the centre:

    J = [ fx/z   0    -fx·x/z² ]          S = J W Σ Wᵀ Jᵀ
        [  0    fy/z  -fy·y/z² ]

It is an approximation: good for small Gaussians, bad for large ones close to the camera or far off to the side.

**Backward.** Write `B = J W M` (2×3), so `S = B Bᵀ`, and go back one product at a time. For `Y = P Q`, the rule is
`dL/dP = dL/dY · Qᵀ` and `dL/dQ = Pᵀ · dL/dY`. Two things are easy to miss:

- `J` contains the position, so moving a Gaussian also changes its shape on the screen. That gradient must be added.
- The quaternion is normalised first, so the part of its gradient along the quaternion itself has to be removed.

**Depth.** Gaussians are sorted once per image by the depth of their centres. When two swap places the image can jump ("popping").

## 5. Binning, for people who do competitive programming

You would write this as a counting sort: count, prefix sum, fill. On a GPU the "fill" is the problem: thousands of threads append to the
same tile at once, which loses the depth order. So:

1. each Gaussian counts its tiles, and a prefix sum gives it a private range to write to;
2. each Gaussian writes `(tile, id)` pairs into its range, in id order;
3. a **stable** sort by tile groups the pairs without disturbing the id order;
4. a binary search finds where every tile starts.

## 6. The GPU ideas

- **Warp**: 32 threads that execute together. If they need different work, they wait for each other. That is why a warp here covers an
  8×4 patch instead of a 32×1 row: neighbours hit the same Gaussians.
- **Race**: two threads doing `grad += x` can lose an update. `atomicAdd` fixes it, but threads that hit the same address queue up.
- **Warp sum**: `__shfl_down_sync` passes values between a warp's threads through registers. Five rounds (16, 8, 4, 2, 1) sum 32 values,
  so one atomic add replaces up to 32.
- **Order**: atomic adds arrive in any order and float addition is not associative, so gradients differ in the last digits between runs.

## 7. Questions you should be able to answer

1. Why must the sort be stable? What would you see if it were not?
2. Why does binning take about 0.2 ms almost regardless of the number of Gaussians?
3. Why does the warp sum give 6.3× with 100 Gaussians but only 7% with 100,000?
4. Why does every thread have to stay in the loop when using `__shfl_down_sync`? What breaks if one leaves early?
5. The 3-sigma cutoff makes the image slightly discontinuous. What does the backward pass ignore because of it?
6. What happens in the backward pass when `a` is very close to 1?
7. Why optimise a rotation and sizes instead of the covariance matrix?
8. Why does training need photos the model never sees, and what would the numbers look like if it memorised the training photos?
9. Why start from COLMAP's points instead of random ones?

## 8. Exercises, easiest first

1. **Break it.** Remove one minus sign in `add_gradient` and see which test fails. Then find a sign you can break without a failure, if any.
2. **Tile size.** Try 8 and 32. Predict the effect at 100 and at 100,000 Gaussians before you measure. (The pixel layout in `Pixel` and
   `BLOCK` must change too.)
3. **Tile sums.** Add up gradients over the whole 256-thread block in shared memory instead of per warp. Is it faster? When?
4. **Colour that depends on the viewing angle.** Here a Gaussian has one colour from every side, so the shiny metal balls in the garden cannot
   be right. Add degree-1 spherical harmonics (3 more numbers per colour channel) and measure the test PSNR.
5. **Your own scene.** Take 50–100 overlapping photos of an object, run COLMAP, and train on them.
6. **A backward pass with less waiting.** Profile a training step first. Where does the time really go?

The best way to learn it: close this folder and write `render_naive_kernel` from memory, then the tiled version. Exercises 3, 4 and 6 are
open questions here, so whatever you find is your own result.
