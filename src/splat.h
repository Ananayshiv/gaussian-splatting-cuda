// The maths of one Gaussian at one pixel, shared by the CUDA and CPU renderers.
//
// A Gaussian is 9 numbers:  mx my | log_sx log_sy | theta | r g b | opacity
// Its alpha at pixel p is   opacity * exp(-q/2),   q = u^2 + v^2
// where (u, v) is p - m, rotated by -theta and divided by (sx, sy). That is the usual
// d^T Sigma^-1 d with Sigma = R diag(sx^2, sy^2) R^T, without ever building Sigma.
#pragma once
#include <math.h>

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

constexpr int PARAMS = 9;
constexpr int TILE = 16;           // pixels per tile side
constexpr float CUTOFF = 3.0f;     // a Gaussian ends at 3 standard deviations

// What the pixel loop needs, computed once per Gaussian.
struct Splat {
    float mx, my, cos, sin, inv_sx, inv_sy, r, g, b, opacity;
};
constexpr int SPLAT_FLOATS = sizeof(Splat) / sizeof(float);

HD Splat prepare(const float* p) {
    return {p[0], p[1], cosf(p[4]), sinf(p[4]), expf(-p[2]), expf(-p[3]), p[5], p[6], p[7], p[8]};
}

// Alpha at a pixel centre, and the (u, v) the backward pass needs. Zero outside the cutoff.
HD float alpha_at(const Splat& s, float x, float y, float& u, float& v) {
    const float dx = x - s.mx, dy = y - s.my;
    u = (s.cos * dx + s.sin * dy) * s.inv_sx;
    v = (s.cos * dy - s.sin * dx) * s.inv_sy;
    const float q = u * u + v * v;
    return q < CUTOFF * CUTOFF ? s.opacity * expf(-0.5f * q) : 0.0f;
}

// d(loss)/d(params) of one Gaussian at one pixel.
//   a, u, v   from alpha_at             T         light left when the ray reaches this Gaussian
//   gr gg gb  d(loss)/d(pixel colour)   br bg bb  colour of everything behind this Gaussian
//
// Pixel colour = (in front) + T * (a * c + (1 - a) * behind), so
//   dL/dc = g * T * a      dL/da = T * g . (c - behind)
// and a = opacity * exp(-q/2) gives da/dq = -a/2. The rest is the chain rule through u and v.
HD void add_gradient(const Splat& s, float a, float u, float v, float T, float gr, float gg, float gb,
                     float br, float bg, float bb, float* out) {
    const float dc = T * a;
    const float da = T * (gr * (s.r - br) + gg * (s.g - bg) + gb * (s.b - bb));
    const float dq = -0.5f * a * da;
    const float ux = u * s.inv_sx, vy = v * s.inv_sy;
    out[0] += dq * -2.0f * (s.cos * ux - s.sin * vy);
    out[1] += dq * -2.0f * (s.sin * ux + s.cos * vy);
    out[2] += dq * -2.0f * u * u;
    out[3] += dq * -2.0f * v * v;
    out[4] += dq * 2.0f * u * v * (s.inv_sx / s.inv_sy - s.inv_sy / s.inv_sx);
    out[5] += dc * gr;
    out[6] += dc * gg;
    out[7] += dc * gb;
    out[8] += da * a / s.opacity;
}

// Tiles touched by the bounding box of the 3-sigma ellipse: x0..x1, y0..y1, inclusive.
// Empty (x1 < x0) if it is off the screen.
struct TileBox {
    int x0, y0, x1, y1;
    HD int count() const { return x1 < x0 || y1 < y0 ? 0 : (x1 - x0 + 1) * (y1 - y0 + 1); }
};

HD int clamp_int(float v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : (int)v; }

HD TileBox tile_box(const Splat& s, int width, int height) {
    const float sx = CUTOFF / s.inv_sx, sy = CUTOFF / s.inv_sy;
    const float hx = sqrtf(s.cos * s.cos * sx * sx + s.sin * s.sin * sy * sy);
    const float hy = sqrtf(s.sin * s.sin * sx * sx + s.cos * s.cos * sy * sy);
    // Written so that a NaN also counts as off the screen.
    if (!(s.mx + hx > 0 && s.mx - hx < width && s.my + hy > 0 && s.my - hy < height)) return {0, 0, -1, -1};
    const int tx = (width + TILE - 1) / TILE, ty = (height + TILE - 1) / TILE;
    return {clamp_int(floorf((s.mx - hx) / TILE), 0, tx - 1), clamp_int(floorf((s.my - hy) / TILE), 0, ty - 1),
            clamp_int(floorf((s.mx + hx) / TILE), 0, tx - 1), clamp_int(floorf((s.my + hy) / TILE), 0, ty - 1)};
}
