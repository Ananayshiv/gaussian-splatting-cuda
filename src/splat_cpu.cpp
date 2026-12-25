// The same functions on the CPU, using the same splat.h. It exists so the maths can be tested on a
// machine without a GPU. It favours simplicity over speed.
#include <algorithm>
#include <numeric>
#include <vector>

#include "splat.h"

static int across(int width) { return (width + TILE - 1) / TILE; }

extern "C" {

const char* splat_error(int) { return "CPU error"; }

int splat_project(const float* shapes, int n, const float* camera, float* out, float* depth) {
    for (int i = 0; i < n; i++) project_one(shapes + i * SHAPE, *(const Camera*)camera, out + i * 5, depth + i);
    return 0;
}

int splat_project_backward(const float* shapes, int n, const float* camera, const float* in, float* out) {
    for (int i = 0; i < n; i++) project_one_backward(shapes + i * SHAPE, *(const Camera*)camera, in + i * 5, out + i * SHAPE);
    return 0;
}

int splat_prepare(const float* params, int n, float* splats) {
    for (int i = 0; i < n; i++) ((Splat*)splats)[i] = prepare(params + i * PARAMS);
    return 0;
}

long long splat_scratch(int, int, int, int) { return 1; }

int splat_count(const float* splats, int n, int width, int height, int* first, void*, long long, int* pairs) {
    first[0] = 0;
    for (int i = 0; i < n; i++) first[i + 1] = first[i] + tile_box(((const Splat*)splats)[i], width, height).count();
    *pairs = first[n];
    return 0;
}

int splat_bin(const float* splats, int n, int width, int height, const int*, int, int*, int* ids, int* offsets, void*,
              long long, int* half) {
    // Counting sort: count, prefix sum, fill. Going through Gaussians in order keeps it stable.
    const int tiles = across(width) * across(height);
    std::fill(offsets, offsets + tiles + 1, 0);
    auto each = [&](auto visit) {
        for (int i = 0; i < n; i++) {
            const TileBox b = tile_box(((const Splat*)splats)[i], width, height);
            for (int y = b.y0; y <= b.y1; y++)
                for (int x = b.x0; x <= b.x1; x++) visit(y * across(width) + x, i);
        }
    };
    each([&](int t, int) { offsets[t + 1]++; });
    std::partial_sum(offsets, offsets + tiles + 1, offsets);
    std::vector<int> next(offsets, offsets + tiles);
    each([&](int t, int i) { ids[next[t]++] = i; });
    *half = 0;
    return 0;
}

int splat_render(const float* data, const int* ids, const int* offsets, int width, int height, const float* background,
                 float min_light, float* image) {
    const Splat* splats = (const Splat*)data;
#pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            const int t = (y / TILE) * across(width) + x / TILE;
            float r = 0, g = 0, b = 0, light = 1, wx, wy;
            for (int k = offsets[t]; k < offsets[t + 1] && light > min_light; k++) {
                const Splat& s = splats[ids[k]];
                const float a = alpha_at(s, x + 0.5f, y + 0.5f, wx, wy), w = light * a;
                r += w * s.r, g += w * s.g, b += w * s.b, light *= 1 - a;
            }
            float* out = image + 3 * (y * width + x);
            out[0] = r + light * background[0], out[1] = g + light * background[1], out[2] = b + light * background[2];
        }
    return 0;
}

int splat_render_naive(const float* splats, int n, int width, int height, const float* background, float* image) {
#pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            float c[3] = {0, 0, 0}, light = 1, wx, wy;
            for (int k = 0; k < n; k++) {
                const Splat& s = ((const Splat*)splats)[k];
                const float a = alpha_at(s, x + 0.5f, y + 0.5f, wx, wy), w = light * a;
                c[0] += w * s.r, c[1] += w * s.g, c[2] += w * s.b, light *= 1 - a;
            }
            for (int j = 0; j < 3; j++) image[3 * (y * width + x) + j] = c[j] + light * background[j];
        }
    return 0;
}

int splat_backward(const float* data, const int* ids, const int* offsets, int width, int height, const float* background,
                   float min_light, const float* image_grad, int, float* grad) {
    const Splat* splats = (const Splat*)data;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            const int t = (y / TILE) * across(width) + x / TILE;
            float light = 1, wx, wy, r = background[0], g = background[1], b = background[2];
            int stop = offsets[t];
            for (; stop < offsets[t + 1] && light > min_light; stop++)
                light *= 1 - alpha_at(splats[ids[stop]], x + 0.5f, y + 0.5f, wx, wy);
            const float* in = image_grad + 3 * (y * width + x);
            for (int k = stop - 1; k >= offsets[t]; k--) {
                const Splat& s = splats[ids[k]];
                const float a = alpha_at(s, x + 0.5f, y + 0.5f, wx, wy);
                if (a == 0) continue;
                light /= 1 - a;
                add_gradient(s, a, wx, wy, light, in[0], in[1], in[2], r, g, b, grad + ids[k] * PARAMS);
                r = a * s.r + (1 - a) * r, g = a * s.g + (1 - a) * g, b = a * s.b + (1 - a) * b;
            }
        }
    return 0;
}

}  // extern "C"
