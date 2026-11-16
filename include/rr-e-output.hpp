#pragma once
#include "rr-e-kernel.hpp"

namespace RRE {
// Preset-E reset-only HKPN structure, expressed per output pixel for the scalar
// backend. Equations checked against d4r engine/rr/hkpn.comp at 793a100.
// This is the DLAA (input==output), zero-jitter, unit-exposure contract. The
// complete temporal kernel is intentionally NOT represented by a made-up blend.
inline void numeric_probe_element(const Args &a, uint32_t i) {
    float x = decode(uint8_t(i));
    uint16_t h = half_bits(x);
    a.arena[4 * i] = encode(x);
    a.arena[4 * i + 1] = uint8_t(h);
    a.arena[4 * i + 2] = uint8_t(h >> 8);
    a.arena[4 * i + 3] = encode(hround(absolute(x) * 0.5f + 0.125f));
    float *row = a.scratch + 64 * i;
    for (uint32_t k = 0; k < 32; ++k)
        row[k] = decode(a.features[32 * i + k]);
    float scale = norm_scale(row, 32);
    for (uint32_t k = 0; k < 32; ++k)
        row[32 + k] = qround(h_mul(row[k], h_mul(scale, wh(a, a.stage[0], Gain0, k))));
    float projected = dot(row + 32, 32, a, a.stage[0], QK, i % 64);
    uint16_t result = half_bits(projected);
    a.arena[4096 + 4 * i] = encode(projected);
    a.arena[4096 + 4 * i + 1] = uint8_t(result);
    a.arena[4096 + 4 * i + 2] = uint8_t(result >> 8);
    a.arena[4096 + 4 * i + 3] = encode(softmax_numerator(projected));
    a.completed[i] = 1;
}
inline bool finite(float x) {
    return (bits(x) & 0x7fffffffu) < 0x7f800000u;
}
inline float tanh_scalar(float x) {
    return clamp(2 / (1 + exp2_scalar(-2.8853900818f * x)) - 1, -1, 1);
}
inline float output_parameter(const Args &a, int x, int y, uint32_t c) {
    x = x < 0 ? 0 : x >= int(a.padded_width) ? int(a.padded_width) - 1 : x;
    y = y < 0 ? 0 : y >= int(a.padded_height) ? int(a.padded_height) - 1 : y;
    return decode(a.arena[region(a, 1536) + 8 * (uint32_t(y) * a.padded_width + uint32_t(x)) + c]);
}
inline float output_log(float x) {
    return 0.36f * (log2_scalar(maximum(x * 100 + 1, 1e-4f)) * 0.30102999566f);
}
inline void hkpn_reset_pixel(const Args &a, uint32_t pixel) {
    int x = int(pixel % a.width), y = int(pixel / a.width);
    uint32_t W = a.padded_width, H = a.padded_height;
    float sa = 1.7f / (1 + exp2_scalar(-1.442695041f * output_parameter(a, x, y, 4))) + 0.17f;
    float sb = 1.7f / (1 + exp2_scalar(-1.442695041f * output_parameter(a, x, y, 5))) + 0.17f;
    float rho = 0.95f * tanh_scalar(output_parameter(a, x, y, 6));
    float sa2 = sa * sa, sb2 = sb * sb, inv = -1 / (sa2 * sb2 * (1 - rho * rho)),
          cross = 2 * rho * square_root(sa2 * sb2);
    float sum = 0, L[3] = {0, 0, 0}, S[3] = {0, 0, 0};
    for (int dx = -2; dx <= 2; ++dx)
        for (int dy = -2; dy <= 2; ++dy) {
            int xx = x + dx, yy = y + dy;
            int ax = xx < 0 ? 0 : xx >= int(a.width) ? int(a.width) - 1 : xx;
            int ay = yy < 0 ? 0 : yy >= int(a.height) ? int(a.height) - 1 : yy;
            float exponent = inv * ((cross * float(dx)) * float(dy) -
                                    float(dx) * (sb2 * float(dx)) - float(dy) * (sa2 * float(dy)));
            float weight = exp2_scalar(-0.7213475204f * exponent);
            sum += weight;
            float alb[3];
            for (uint32_t c = 0; c < 3; ++c)
                alb[c] = image(a, 25, W, H, ax, ay, c) + image(a, 26, W, H, ax, ay, c);
            float alb_sum = (alb[0] + alb[1]) + alb[2];
            for (uint32_t c = 0; c < 3; ++c) {
                float d = image(a, 17, W, H, xx, yy, c);
                if (alb_sum != 0)
                    d *= maximum(alb[c], 0.005f);
                L[c] += weight * hround(output_log(d));
                S[c] += weight * sigmoid(output_parameter(a, xx, yy, c));
            }
        }
    for (uint32_t c = 0; c < 3; ++c) {
        L[c] /= sum;
        S[c] /= sum;
    }
    float blend = clamp(sum * 0.1f * S[0], 0, 1), fA = (1 - S[1]) * blend + S[1],
          fB = (1 - S[2]) * blend + S[2];
    float alpha = 1 - fA;
    for (uint32_t c = 0; c < 3; ++c) {
        float noisy = output_log(image(a, 24, W, H, x, y, c));
        float log_value = L[c] * fA + noisy * (1 - fA), linear_log = L[c] * fB + noisy * (1 - fB);
        if (!finite(log_value)) {
            log_value = L[c];
            alpha = 0;
        }
        if (!finite(linear_log))
            linear_log = L[c];
        linear_log = clamp(linear_log, 1e-4f, 3);
        float linear = (exp2_scalar((linear_log / 0.36f) * 3.3219280949f) - 1) * 0.01f;
        store_image(a, 27, W, x, y, c, log_value);
        store_image(a, 28, W, x, y, c, linear);
    }
    store_image(a, 27, W, x, y, 3, alpha);
    store_image(a, 28, W, x, y, 3, 1);
}
} // namespace RRE
