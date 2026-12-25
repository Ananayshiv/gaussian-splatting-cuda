// Tile-based Gaussian renderer and its hand-written backward pass.
//
// Memory is owned by PyTorch: every function takes raw device pointers and returns 0 or a CUDA
// error code. Gaussians are blended front to back in index order (Gaussian 0 is in front).
//
//   (3D only) project -> sort by depth, in PyTorch
//   prepare -> count tiles per Gaussian -> prefix sum -> write (tile, Gaussian) pairs
//           -> stable sort by tile -> render / backward, one 256-thread block per tile
#include <cub/cub.cuh>

#include "splat.h"

namespace {

constexpr int BLOCK = 256;

// ---------- projecting 3D Gaussians ----------

__global__ void project_kernel(const float* shapes, int n, Camera camera, float* out, float* depth) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) project_one(shapes + i * SHAPE, camera, out + i * 5, depth + i);
}

__global__ void project_backward_kernel(const float* shapes, int n, Camera camera, const float* in, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) project_one_backward(shapes + i * SHAPE, camera, in + i * 5, out + i * SHAPE);
}

// ---------- binning ----------

__global__ void prepare_kernel(const float* params, Splat* splats, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) splats[i] = prepare(params + i * PARAMS);
}

__global__ void count_kernel(const Splat* splats, int n, int width, int height, int* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) counts[i] = tile_box(splats[i], width, height).count();
    if (i == n) counts[i] = 0;  // one extra slot, so the prefix sum ends with the total
}

// first[i] is where Gaussian i writes its pairs, so no two threads write to the same place.
__global__ void pairs_kernel(const Splat* splats, int n, int width, int height, const int* first, int* tiles, int* ids) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const TileBox box = tile_box(splats[i], width, height);
    if (!box.count()) return;
    const int across = (width + TILE - 1) / TILE;
    int k = first[i];
    for (int ty = box.y0; ty <= box.y1; ty++)
        for (int tx = box.x0; tx <= box.x1; tx++, k++) {
            tiles[k] = ty * across + tx;
            ids[k] = i;
        }
}

// offsets[t] = first pair whose tile is >= t, by binary search in the sorted list.
__global__ void offsets_kernel(const int* tiles, int pairs, int n_tiles, int* offsets) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t > n_tiles) return;
    int lo = 0, hi = pairs;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (tiles[mid] < t) lo = mid + 1; else hi = mid;
    }
    offsets[t] = lo;
}

// ---------- rendering ----------

// Where this thread's pixel is. A warp (32 threads) covers a compact 8x4 patch, not a long row, so
// its threads tend to hit the same Gaussians.
struct Pixel {
    int x, y;
    bool inside;
    __device__ Pixel(int width, int height) {
        const int across = (width + TILE - 1) / TILE, t = threadIdx.x;
        x = (blockIdx.x % across) * TILE + t % 8 + 8 * (t / 32 % 2);
        y = (blockIdx.x / across) * TILE + t / 8 % 4 + 4 * (t / 64);
        inside = x < width && y < height;
    }
};

__global__ void render_kernel(const Splat* splats, const int* ids, const int* offsets, int width, int height,
                              float br, float bg, float bb, float min_light, float* image) {
    const Pixel p(width, height);
    if (!p.inside) return;
    float r = 0, g = 0, b = 0, light = 1, wx, wy;
    const int end = offsets[blockIdx.x + 1];
    for (int k = offsets[blockIdx.x]; k < end && light > min_light; k++) {
        const Splat& s = splats[ids[k]];
        const float a = alpha_at(s, p.x + 0.5f, p.y + 0.5f, wx, wy);
        if (a == 0) continue;
        const float w = light * a;
        r += w * s.r, g += w * s.g, b += w * s.b;
        light *= 1 - a;
    }
    float* out = image + 3 * (p.y * width + p.x);
    out[0] = r + light * br, out[1] = g + light * bg, out[2] = b + light * bb;
}

// The version to beat: every pixel looks at every Gaussian.
__global__ void render_naive_kernel(const Splat* splats, int n, int width, int height, float br, float bg, float bb,
                                    float* image) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) return;
    float r = 0, g = 0, b = 0, light = 1, wx, wy;
    for (int k = 0; k < n; k++) {
        const float a = alpha_at(splats[k], i % width + 0.5f, i / width + 0.5f, wx, wy);
        const float w = light * a;
        r += w * splats[k].r, g += w * splats[k].g, b += w * splats[k].b;
        light *= 1 - a;
    }
    image[3 * i] = r + light * br, image[3 * i + 1] = g + light * bg, image[3 * i + 2] = b + light * bb;
}

// ---------- backward ----------

// Many pixels add to the same Gaussian. WARP_SUM decides how:
//   false: every pixel does 9 atomic adds
//   true:  the 32 pixels of a warp are summed first, then the warp does 9 atomic adds
template <bool WARP_SUM>
__global__ void backward_kernel(const Splat* splats, const int* ids, const int* offsets, int width, int height,
                                float br, float bg, float bb, float min_light, const float* image_grad, float* grad) {
    const Pixel p(width, height);
    const int begin = offsets[blockIdx.x], end = offsets[blockIdx.x + 1];
    float light = 1, wx, wy;
    int stop = begin;  // the first pair this pixel did not look at
    if (p.inside)
        for (; stop < end && light > min_light; stop++)
            light *= 1 - alpha_at(splats[ids[stop]], p.x + 0.5f, p.y + 0.5f, wx, wy);

    float gr = 0, gg = 0, gb = 0;
    if (p.inside) {
        const float* in = image_grad + 3 * (p.y * width + p.x);
        gr = in[0], gg = in[1], gb = in[2];
    }
    // Walk back to front. `light` is undone one Gaussian at a time, and (br, bg, bb) grows into the
    // colour of everything behind, so no per-pixel list has to be stored.
    for (int k = end - 1; k >= begin; k--) {
        const Splat& s = splats[ids[k]];
        const float a = k < stop ? alpha_at(s, p.x + 0.5f, p.y + 0.5f, wx, wy) : 0.0f;
        if (WARP_SUM ? !__any_sync(0xffffffffu, a > 0) : a == 0) continue;
        float d[PARAMS] = {};
        if (a > 0) {
            light /= 1 - a;
            add_gradient(s, a, wx, wy, light, gr, gg, gb, br, bg, bb, d);
            br = a * s.r + (1 - a) * br, bg = a * s.g + (1 - a) * bg, bb = a * s.b + (1 - a) * bb;
        }
        if (WARP_SUM)
            for (int half = 16; half; half /= 2)
                for (float& x : d) x += __shfl_down_sync(0xffffffffu, x, half);
        if (!WARP_SUM || threadIdx.x % 32 == 0)
            for (int j = 0; j < PARAMS; j++) atomicAdd(&grad[ids[k] * PARAMS + j], d[j]);
    }
}

int blocks(int items) { return (items + BLOCK - 1) / BLOCK; }
int tile_count(int width, int height) { return ((width + TILE - 1) / TILE) * ((height + TILE - 1) / TILE); }

int bits_for(int values) {
    int bits = 1;
    while (bits < 31 && (1 << bits) < values) bits++;
    return bits;
}

}  // namespace

extern "C" {

const char* splat_error(int code) { return cudaGetErrorString((cudaError_t)code); }

int splat_project(const float* shapes, int n, const float* camera, float* out, float* depth) {
    if (n) project_kernel<<<blocks(n), BLOCK>>>(shapes, n, *(const Camera*)camera, out, depth);
    return cudaGetLastError();
}

int splat_project_backward(const float* shapes, int n, const float* camera, const float* in, float* out) {
    if (n) project_backward_kernel<<<blocks(n), BLOCK>>>(shapes, n, *(const Camera*)camera, in, out);
    return cudaGetLastError();
}

int splat_prepare(const float* params, int n, float* splats) {
    if (n) prepare_kernel<<<blocks(n), BLOCK>>>(params, (Splat*)splats, n);
    return cudaGetLastError();
}

// Bytes of scratch memory that splat_count (pairs = 0) or splat_bin (pairs > 0) needs.
long long splat_scratch(int n, int pairs, int width, int height) {
    size_t bytes = 0;
    if (!pairs) {
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, (int*)nullptr, (int*)nullptr, n + 1);
    } else {
        cub::DoubleBuffer<int> keys, values;
        cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, values, pairs, 0, bits_for(tile_count(width, height)));
    }
    return (long long)bytes;
}

// first: int[n + 1]. Afterwards first[i] is where Gaussian i's pairs start, and *pairs is the total.
int splat_count(const float* splats, int n, int width, int height, int* first, void* scratch, long long bytes, int* pairs) {
    count_kernel<<<blocks(n + 1), BLOCK>>>((const Splat*)splats, n, width, height, first);
    size_t size = bytes;
    cudaError_t err = cub::DeviceScan::ExclusiveSum(scratch, size, first, first, n + 1);
    if (err) return err;
    return cudaMemcpy(pairs, first + n, sizeof(int), cudaMemcpyDeviceToHost);
}

// tiles, ids: int[2 * pairs], both halves used while sorting. offsets: int[tiles + 1].
// *half says which half of `ids` holds the result (0 or 1).
int splat_bin(const float* splats, int n, int width, int height, const int* first, int pairs, int* tiles, int* ids,
              int* offsets, void* scratch, long long bytes, int* half) {
    const int n_tiles = tile_count(width, height);
    pairs_kernel<<<blocks(n), BLOCK>>>((const Splat*)splats, n, width, height, first, tiles, ids);
    cub::DoubleBuffer<int> keys(tiles, tiles + pairs), values(ids, ids + pairs);
    size_t size = bytes;
    // Radix sort is stable: within a tile, Gaussians stay in depth order. Only the bits that a tile
    // number can use are sorted.
    cudaError_t err = cub::DeviceRadixSort::SortPairs(scratch, size, keys, values, pairs, 0, bits_for(n_tiles));
    if (err) return err;
    *half = values.Current() == ids ? 0 : 1;
    offsets_kernel<<<blocks(n_tiles + 1), BLOCK>>>(keys.Current(), pairs, n_tiles, offsets);
    return cudaGetLastError();
}

int splat_render(const float* splats, const int* ids, const int* offsets, int width, int height, const float* background,
                 float min_light, float* image) {
    render_kernel<<<tile_count(width, height), BLOCK>>>((const Splat*)splats, ids, offsets, width, height, background[0],
                                                        background[1], background[2], min_light, image);
    return cudaGetLastError();
}

int splat_render_naive(const float* splats, int n, int width, int height, const float* background, float* image) {
    render_naive_kernel<<<blocks(width * height), BLOCK>>>((const Splat*)splats, n, width, height, background[0],
                                                           background[1], background[2], image);
    return cudaGetLastError();
}

// grad: float[n * 9], zeroed by the caller.
int splat_backward(const float* splats, const int* ids, const int* offsets, int width, int height, const float* background,
                   float min_light, const float* image_grad, int warp_sum, float* grad) {
    auto kernel = warp_sum ? backward_kernel<true> : backward_kernel<false>;
    kernel<<<tile_count(width, height), BLOCK>>>((const Splat*)splats, ids, offsets, width, height, background[0],
                                                 background[1], background[2], min_light, image_grad, grad);
    return cudaGetLastError();
}

}  // extern "C"
