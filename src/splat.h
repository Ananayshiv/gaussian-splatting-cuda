// The maths, shared by the CUDA and CPU versions.
//
// Part 1: one 2D Gaussian at one pixel, forward and backward.
// Part 2: one 3D Gaussian projected to a 2D one, forward and backward.
#pragma once
#include <math.h>

#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

// ---------- part 1: a 2D Gaussian at a pixel ----------
//
// A 2D Gaussian is 9 numbers:  mx my | sxx sxy syy | r g b | opacity
// where S = [sxx sxy; sxy syy] is its covariance in pixels^2. With d = p - m, its alpha at pixel p is
//   opacity * exp(-q/2),   q = d^T S^-1 d

constexpr int PARAMS = 9;
constexpr int TILE = 16;        // pixels per tile side
constexpr float CUTOFF = 3.0f;  // a Gaussian ends at 3 standard deviations

// What the pixel loop needs, computed once per Gaussian.
struct Splat {
    float mx, my, pxx, pxy, pyy;  // centre and S^-1
    float hx, hy;                 // half size of the box around the 3-sigma ellipse
    float r, g, b, opacity;
};
constexpr int SPLAT_FLOATS = sizeof(Splat) / sizeof(float);

HD Splat prepare(const float* p) {
    const float k = 1.0f / (p[2] * p[4] - p[3] * p[3]);
    return {p[0], p[1], p[4] * k, -p[3] * k, p[2] * k, CUTOFF * sqrtf(p[2]), CUTOFF * sqrtf(p[4]), p[5], p[6], p[7], p[8]};
}

// Alpha at a pixel centre, and w = S^-1 d, which the backward pass needs. Zero outside the cutoff.
HD float alpha_at(const Splat& s, float x, float y, float& wx, float& wy) {
    const float dx = x - s.mx, dy = y - s.my;
    wx = s.pxx * dx + s.pxy * dy;
    wy = s.pxy * dx + s.pyy * dy;
    const float q = dx * wx + dy * wy;
    return q < CUTOFF * CUTOFF ? s.opacity * expf(-0.5f * q) : 0.0f;
}

// d(loss)/d(params) of one Gaussian at one pixel.
//   a, wx, wy  from alpha_at            T         light left when the ray reaches this Gaussian
//   gr gg gb   d(loss)/d(pixel colour)  br bg bb  colour of everything behind this Gaussian
//
// Pixel colour = (in front) + T * (a * c + (1 - a) * behind), so
//   dL/dc = g * T * a      dL/da = T * g . (c - behind)      da/dq = -a/2
//   dq/dm = -2 w           dq/dS = -w w^T   (sxy appears twice in S, so it gets a factor 2)
HD void add_gradient(const Splat& s, float a, float wx, float wy, float T, float gr, float gg, float gb, float br, float bg,
                     float bb, float* out) {
    const float dc = T * a;
    const float da = T * (gr * (s.r - br) + gg * (s.g - bg) + gb * (s.b - bb));
    const float dq = -0.5f * a * da;
    out[0] += dq * -2.0f * wx;
    out[1] += dq * -2.0f * wy;
    out[2] += dq * -wx * wx;
    out[3] += dq * -2.0f * wx * wy;
    out[4] += dq * -wy * wy;
    out[5] += dc * gr;
    out[6] += dc * gg;
    out[7] += dc * gb;
    out[8] += da * a / s.opacity;
}

// Tiles touched by the box around the 3-sigma ellipse: x0..x1, y0..y1, inclusive.
// Empty (x1 < x0) if it is off the screen.
struct TileBox {
    int x0, y0, x1, y1;
    HD int count() const { return x1 < x0 || y1 < y0 ? 0 : (x1 - x0 + 1) * (y1 - y0 + 1); }
};

HD int clamp_int(float v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : (int)v; }

HD TileBox tile_box(const Splat& s, int width, int height) {
    // Written so that a NaN also counts as off the screen.
    if (!(s.mx + s.hx > 0 && s.mx - s.hx < width && s.my + s.hy > 0 && s.my - s.hy < height)) return {0, 0, -1, -1};
    const int tx = (width + TILE - 1) / TILE, ty = (height + TILE - 1) / TILE;
    return {clamp_int(floorf((s.mx - s.hx) / TILE), 0, tx - 1), clamp_int(floorf((s.my - s.hy) / TILE), 0, ty - 1),
            clamp_int(floorf((s.mx + s.hx) / TILE), 0, tx - 1), clamp_int(floorf((s.my + s.hy) / TILE), 0, ty - 1)};
}

// ---------- part 2: projecting a 3D Gaussian ----------
//
// The shape of a 3D Gaussian is 10 numbers:  position (3) | log size (3) | quaternion w x y z (4)
// Its covariance is M M^T with M = R diag(size), R the rotation of the quaternion.
//
// Perspective is not linear, so a projected Gaussian is not exactly a Gaussian. As in the 3D Gaussian
// Splatting paper, the camera is replaced by its first-order approximation J at the centre:
//   S = J W (M M^T) W^T J^T = B B^T,   B = J W M   (2x3)
// where W is the camera rotation. Keeping B instead of S makes the backward pass short: dL/dB = 2 G B.

constexpr int SHAPE = 10;
constexpr float NEAR = 0.01f;     // closer than this is not drawn
constexpr float MIN_BLUR = 0.1f;  // added to sxx and syy (pixels^2), so nothing is thinner than a pixel can show

struct Camera {
    float W[9], t[3];      // world to camera: x_cam = W x + t   (x right, y down, z forward)
    float fx, fy, cx, cy;  // pixels
};

struct Projection {
    float x, y, z;       // centre in camera space
    float q[4], norm;    // unit quaternion, and the length before normalising
    float size[3];
    float M[9];          // R diag(size)
    float J[4];          // the non-zero entries: J00, J02, J11, J12
    float A[6], B[6];    // J W and J W M
};

// Returns false if the Gaussian is behind the camera or far outside its view.
HD bool project(const float* g, const Camera& c, Projection& p) {
    const float* W = c.W;
    p.x = W[0] * g[0] + W[1] * g[1] + W[2] * g[2] + c.t[0];
    p.y = W[3] * g[0] + W[4] * g[1] + W[5] * g[2] + c.t[1];
    p.z = W[6] * g[0] + W[7] * g[1] + W[8] * g[2] + c.t[2];
    // Far off to the side the first-order approximation breaks down and smears Gaussians over the image.
    if (!(p.z > NEAR && fabsf(p.x) * c.fx < 3 * c.cx * p.z && fabsf(p.y) * c.fy < 3 * c.cy * p.z)) return false;

    p.norm = sqrtf(g[6] * g[6] + g[7] * g[7] + g[8] * g[8] + g[9] * g[9]);
    for (int i = 0; i < 4; i++) p.q[i] = g[6 + i] / p.norm;
    const float w = p.q[0], x = p.q[1], y = p.q[2], z = p.q[3];
    const float R[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
                        2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
    for (int k = 0; k < 3; k++) {
        p.size[k] = expf(g[3 + k]);
        for (int i = 0; i < 3; i++) p.M[3 * i + k] = R[3 * i + k] * p.size[k];
    }
    p.J[0] = c.fx / p.z, p.J[1] = -c.fx * p.x / (p.z * p.z);
    p.J[2] = c.fy / p.z, p.J[3] = -c.fy * p.y / (p.z * p.z);
    for (int i = 0; i < 3; i++) {
        p.A[i] = p.J[0] * W[i] + p.J[1] * W[6 + i];
        p.A[3 + i] = p.J[2] * W[3 + i] + p.J[3] * W[6 + i];
    }
    for (int r = 0; r < 2; r++)
        for (int k = 0; k < 3; k++)
            p.B[3 * r + k] = p.A[3 * r] * p.M[k] + p.A[3 * r + 1] * p.M[3 + k] + p.A[3 * r + 2] * p.M[6 + k];
    return true;
}

// The first five numbers of the 2D Gaussian.
HD void projected_shape(const Projection& p, const Camera& c, float* out) {
    const float* B = p.B;
    out[0] = c.fx * p.x / p.z + c.cx;
    out[1] = c.fy * p.y / p.z + c.cy;
    out[2] = B[0] * B[0] + B[1] * B[1] + B[2] * B[2] + MIN_BLUR;
    out[3] = B[0] * B[3] + B[1] * B[4] + B[2] * B[5];
    out[4] = B[3] * B[3] + B[4] * B[4] + B[5] * B[5] + MIN_BLUR;
}

// Given d(loss)/d(the five numbers), d(loss)/d(the ten).
HD void project_backward(const Projection& p, const Camera& c, const float* in, float* out) {
    float dB[6], dA[6] = {}, dM[9], dR[9];
    for (int k = 0; k < 3; k++) {  // S = B B^T
        dB[k] = 2 * in[2] * p.B[k] + in[3] * p.B[3 + k];
        dB[3 + k] = in[3] * p.B[k] + 2 * in[4] * p.B[3 + k];
    }
    for (int i = 0; i < 3; i++)  // B = A M
        for (int k = 0; k < 3; k++) {
            dM[3 * i + k] = p.A[i] * dB[k] + p.A[3 + i] * dB[3 + k];
            dA[i] += dB[k] * p.M[3 * i + k];
            dA[3 + i] += dB[3 + k] * p.M[3 * i + k];
        }
    for (int k = 0; k < 3; k++) {  // M = R diag(size)
        out[3 + k] = 0;
        for (int i = 0; i < 3; i++) {
            out[3 + k] += dM[3 * i + k] * p.M[3 * i + k];
            dR[3 * i + k] = dM[3 * i + k] * p.size[k];
        }
    }

    // A = J W, and J depends on the position too.
    const float* W = c.W;
    const float dJ00 = dA[0] * W[0] + dA[1] * W[1] + dA[2] * W[2], dJ02 = dA[0] * W[6] + dA[1] * W[7] + dA[2] * W[8];
    const float dJ11 = dA[3] * W[3] + dA[4] * W[4] + dA[5] * W[5], dJ12 = dA[3] * W[6] + dA[4] * W[7] + dA[5] * W[8];
    const float iz = 1 / p.z;
    const float dx = in[0] * p.J[0] - dJ02 * p.J[0] * iz;
    const float dy = in[1] * p.J[2] - dJ12 * p.J[2] * iz;
    const float dz = in[0] * p.J[1] + in[1] * p.J[3] - (dJ00 * p.J[0] + dJ11 * p.J[2] + 2 * dJ02 * p.J[1] + 2 * dJ12 * p.J[3]) * iz;
    for (int i = 0; i < 3; i++) out[i] = W[i] * dx + W[3 + i] * dy + W[6 + i] * dz;

    // R from the unit quaternion, then undo the normalisation: only the part across q counts.
    const float w = p.q[0], x = p.q[1], y = p.q[2], z = p.q[3];
    const float d[4] = {
        2 * (-z * dR[1] + y * dR[2] + z * dR[3] - x * dR[5] - y * dR[6] + x * dR[7]),
        2 * (y * dR[1] + z * dR[2] + y * dR[3] - 2 * x * dR[4] - w * dR[5] + z * dR[6] + w * dR[7] - 2 * x * dR[8]),
        2 * (-2 * y * dR[0] + x * dR[1] + w * dR[2] + x * dR[3] + z * dR[5] - w * dR[6] + z * dR[7] - 2 * y * dR[8]),
        2 * (-2 * z * dR[0] - w * dR[1] + x * dR[2] + w * dR[3] - 2 * z * dR[4] + y * dR[5] + x * dR[6] + y * dR[7])};
    const float along = d[0] * w + d[1] * x + d[2] * y + d[3] * z;
    for (int i = 0; i < 4; i++) out[6 + i] = (d[i] - along * p.q[i]) / p.norm;
}

// What both back ends do for Gaussian i. A Gaussian that is not visible is parked far off the screen.
HD void project_one(const float* shape, const Camera& c, float* out, float* depth) {
    Projection p;
    if (project(shape, c, p)) {
        projected_shape(p, c, out);
        *depth = p.z;
    } else {
        out[0] = out[1] = -1e9f, out[2] = out[4] = 1, out[3] = 0;
        *depth = 1e9f;
    }
}

HD void project_one_backward(const float* shape, const Camera& c, const float* in, float* out) {
    Projection p;
    if (project(shape, c, p)) {
        project_backward(p, c, in, out);
    } else {
        for (int i = 0; i < SHAPE; i++) out[i] = 0;
    }
}
