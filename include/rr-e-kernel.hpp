#pragma once
#include "rr-e-model.hpp"

namespace RRE {
inline float mlp_norm_scale(const float *x, uint32_t c) {
    float h[4][2];
    for (uint32_t t = 0; t < 4; ++t)
        for (uint32_t half = 0; half < 2; ++half) {
            float ev[10], od[10];
            uint32_t ne = 0, no = 0;
            const uint32_t tiles = c / 8;
            if (tiles % 4 == 0) {
                for (uint32_t j = 0; j < tiles; j += 4) {
                    const uint32_t k = 8 * j + 2 * t + half;
                    ev[ne++] = h_add(h_mul(x[k], x[k]), h_mul(x[k + 16], x[k + 16]));
                    od[no++] = h_add(h_mul(x[k + 8], x[k + 8]), h_mul(x[k + 24], x[k + 24]));
                }
            } else {
                for (uint32_t j = 0; j < tiles; j += 2) {
                    uint32_t k = 8 * j + 2 * t + half;
                    ev[ne++] = h_mul(x[k], x[k]);
                    od[no++] = h_mul(x[k + 8], x[k + 8]);
                }
            }
            h[t][half] = h_add(reduction(ev, ne), reduction(od, no));
        }
    float s[2];
    for (uint32_t p = 0; p < 2; ++p)
        s[p] = h_add(h_add(h[0][p], h[1][p]), h_add(h[2][p], h[3][p]));
    return hround(1 / square_root(h_add(h_add(s[0], s[1]), 0.0001220703125f)));
}
inline float softmax_sum(const float *e) {
    float s[4][2];
    for (uint32_t t = 0; t < 4; ++t)
        for (uint32_t p = 0; p < 2; ++p) {
            auto at = [&](uint32_t j) { return e[8 * j + 2 * t + p]; };
            float ev = h_add(h_add(h_add(at(0), at(2)), h_add(at(4), at(6))), h_add(at(8), at(10)));
            float od = h_add(h_add(h_add(at(1), at(3)), h_add(at(5), at(7))), h_add(at(9), at(11)));
            s[t][p] = h_add(ev, od);
        }
    return h_add(h_add(h_add(s[0][0], s[1][0]), h_add(s[2][0], s[3][0])),
                 h_add(h_add(s[0][1], s[1][1]), h_add(s[2][1], s[3][1])));
}
inline float image(const Args &a, uint32_t slot, uint32_t w, uint32_t h, int x, int y, uint32_t c) {
    x = x < 0 ? 0 : x >= int(w) ? int(w) - 1 : x;
    y = y < 0 ? 0 : y >= int(h) ? int(h) - 1 : y;
    return from_half(a.surfaces[slot * a.surface_stride + 4 * (uint32_t(y) * w + uint32_t(x)) + c]);
}
inline float bilinear(const Args &a, uint32_t slot, uint32_t w, uint32_t h, int x, int y,
                      uint32_t c) {
    int ix = x / 2, iy = y / 2;
    int x0 = (x & 1) ? ix : ix - 1, y0 = (y & 1) ? iy : iy - 1;
    float wx = (x & 1) ? 0.25f : 0.75f, wy = (y & 1) ? 0.25f : 0.75f;
    return hround((1 - wy) * ((1 - wx) * image(a, slot, w, h, x0, y0, c) +
                              wx * image(a, slot, w, h, x0 + 1, y0, c)) +
                  wy * ((1 - wx) * image(a, slot, w, h, x0, y0 + 1, c) +
                        wx * image(a, slot, w, h, x0 + 1, y0 + 1, c)));
}
inline void store_image(const Args &a, uint32_t slot, uint32_t w, int x, int y, uint32_t c,
                        float value) {
    a.surfaces[slot * a.surface_stride + 4 * (uint32_t(y) * w + uint32_t(x)) + c] =
        half_bits(value);
}
inline void image_head(const Args &a, uint32_t si, const float *head, int x, int y, uint32_t w,
                       uint32_t h) {
    const uint32_t level = a.stage[si].level;
    float e[9], m = head[0];
    for (uint32_t k = 1; k < 9; ++k)
        m = maximum(m, head[k]);
    float total = 0;
    for (uint32_t k = 0; k < 9; ++k) {
        e[k] = exp2_scalar(hround(head[k] - m) * 1.442695041f);
        total += e[k];
    }
    const float reciprocal = hround(1 / total);
    for (uint32_t c = 0; c < 3; ++c) {
        float f = 0;
        for (uint32_t k = 0; k < 9; ++k) {
            int xx = x + int(k % 3) - 1, yy = y + int(k / 3) - 1;
            // The encoder-0 filter input is part of the captured frontend contract.
            // Slot22 supplies that signal; generated fixtures label it explicitly.
            float t;
            if (si == 0)
                t = image(a, 22, w, h, xx, yy, c);
            else if (si < 6)
                t = image(a, 12 + level - 1, w, h, xx, yy, c);
            else
                t = bilinear(a, si == 6 ? 5 : 17 + level + 1, w / 2, h / 2, xx, yy, c);
            f = hround(t * h_mul(hround(e[k]), reciprocal) + f);
        }
        if (si < 6) {
            if (si == 5) {
                store_image(a, level, w, x, y, c, f);
                continue;
            }
            float gated = h_mul(sigmoid(head[9 + c]), f);
            store_image(a, level, w, x, y, c, hround(f - gated));
            store_image(a, 6 + level, w, x, y, c, gated);
        } else {
            float g = sigmoid(head[9]);
            float mixed = hround(image(a, level, w, h, x, y, c) * hround(1 - g) + h_mul(f, g));
            mixed = h_add(mixed, image(a, 6 + level, w, h, x, y, c));
            store_image(a, 17 + level, w, x, y, c, mixed);
        }
    }
}
inline void window(const Args &a, uint32_t si, uint32_t wi) {
    const Stage &s = a.stage[si];
    const uint32_t C = s.channels, W = width(a, si), H = height(a, si);
    const int x0 = 8 * int(wi % grid_x(a, si)) - int(shift_x(a, si));
    const int y0 = 8 * int(wi / grid_x(a, si)) - int(shift_y(a, si));
    float *X = a.scratch + uint64_t(wi) * workspace(C, s.next_channels);
    float *N = X + 96 * C;
    float *R = N + 96 * C;
    float *Q = R + 64 * C;
    float *Vv = Q + 96 * 32;
    float *P = Vv + 96 * 32;
    float *O = P + 64 * 96;
    float *Hidden = O + 64 * 32;
    float *Expanded = Hidden + 64 * 32;
    float *Embed = Expanded + 48 * 4 * C;
    if (si >= 6) {
        for (uint32_t row = 0; row < 48; ++row)
            for (uint32_t out = 0; out < 4 * C; ++out) {
                float sum = wh(a, s, ExpandBias, out);
                for (uint32_t k = 0; k < s.next_channels; k += 32) {
                    float acc = sum;
                    for (uint32_t j = k; j < k + 32; ++j) {
                        uint32_t c = inter(j);
                        float v = row < 36
                                      ? token(a, s.input, W / 2, H / 2, x0 / 2 - 1 + int(row % 6),
                                              y0 / 2 - 1 + int(row / 6), c)
                                      : 0;
                        acc += v * wb(a, s, Expand, out * s.next_channels + c);
                    }
                    sum = hround(acc);
                }
                Expanded[row * 4 * C + out] = qround(sum);
            }
    }
    for (uint32_t row = 0; row < 96; ++row) {
        int x, y;
        key(row, x0, y0, x, y);
        if (si == 0) {
            uint32_t pixel = uint32_t(mirror(y, int(H))) * W + uint32_t(mirror(x, int(W)));
            for (uint32_t out = 0; out < 32; ++out) {
                float sum = wh(a, s, Embed1Bias, out);
                for (uint32_t k = 0; k < 32; ++k) {
                    uint32_t c = inter(k);
                    sum += decode(a.features[a.features_window_major ? (wi * 96 + row) * 32 + c
                                                                     : 32 * pixel + c]) *
                           wb(a, s, Embed1, out * 32 + c);
                }
                Embed[row * 32 + out] = qround(maximum(hround(sum), 0));
            }
            for (uint32_t c = 0; c < C; ++c)
                X[row * C + c] =
                    dot(Embed + row * 32, 32, a, s, Embed2, c, wh(a, s, Embed2Bias, c));
        } else if (si < 6) {
            for (uint32_t c = 0; c < C; ++c)
                X[row * C + c] = token(a, s.input, W, H, x, y, c);
        } else {
            // Negative origins are even for preset E's shifts. Division here is
            // exactly by two; key border coordinates use mathematical floor.
            int xx = x >= 0 ? x / 2 : -((-x + 1) / 2), yy = y >= 0 ? y / 2 : -((-y + 1) / 2);
            uint32_t r = uint32_t((yy - (y0 / 2 - 1)) * 6 + xx - (x0 / 2 - 1)),
                     sub = 2 * (uint32_t(y) & 1) + (uint32_t(x) & 1);
            for (uint32_t c = 0; c < C; ++c)
                X[row * C + c] =
                    h_add(Expanded[r * 4 * C + sub * C + c], token(a, s.skip, W, H, x, y, c));
        }
        float scale = norm_scale(X + row * C, C);
        for (uint32_t c = 0; c < C; ++c)
            N[row * C + c] = qround(h_mul(X[row * C + c], h_mul(scale, wh(a, s, Gain0, c))));
    }
    for (uint32_t r = 0; r < 64; ++r)
        for (uint32_t c = 0; c < C; ++c)
            R[r * C + c] = h_add(X[r * C + c], wh(a, s, Table0, c));
    for (uint32_t head = 0; head < s.heads; ++head) {
        for (uint32_t r = 0; r < 96; ++r)
            for (uint32_t c = 0; c < 32; ++c) {
                Q[r * 32 + c] = qround(dot(N + r * C, C, a, s, QK, head * 32 + c));
                Vv[r * 32 + c] = qround(dot(N + r * C, C, a, s, V, head * 32 + c));
            }
        for (uint32_t r = 0; r < 64; ++r) {
            for (uint32_t k = 0; k < 96; ++k) {
                float sum = wh(a, s, Bias, (head * 64 + r) * 96 + k);
                for (uint32_t j = 0; j < 32; ++j) {
                    uint32_t c = inter(j);
                    sum += Q[r * 32 + c] * Q[k * 32 + c];
                }
                P[r * 96 + k] = softmax_numerator(hround(sum));
            }
            float inv = hround(1 / softmax_sum(P + r * 96));
            for (uint32_t k = 0; k < 96; ++k)
                P[r * 96 + k] = qround(h_mul(P[r * 96 + k], inv));
            for (uint32_t c = 0; c < 32; ++c) {
                float sum = 0;
                for (uint32_t k = 0; k < 96; k += 32) {
                    float acc = sum;
                    for (uint32_t j = k; j < k + 32; ++j) {
                        uint32_t t = inter(j);
                        acc += P[r * 96 + t] * Vv[t * 32 + c];
                    }
                    sum = hround(acc);
                }
                O[r * 32 + c] = qround(sum);
            }
        }
        for (uint32_t r = 0; r < 64; ++r)
            for (uint32_t c = 0; c < C; ++c)
                R[r * C + c] = dot(O + r * 32, 32, a, s, Out, head * C + c, R[r * C + c]);
    }
    for (uint32_t r = 0; r < 64; ++r) {
        float scale = mlp_norm_scale(R + r * C, C);
        for (uint32_t c = 0; c < C; ++c) {
            N[r * C + c] = qround(h_mul(R[r * C + c], h_mul(scale, wh(a, s, Gain1, c))));
            R[r * C + c] = h_add(R[r * C + c], wh(a, s, Table1, c));
        }
    }
    for (uint32_t branch = 0; branch < C / 8; ++branch) {
        for (uint32_t r = 0; r < 64; ++r)
            for (uint32_t c = 0; c < 32; ++c)
                Hidden[r * 32 + c] = qround(activation(dot(N + r * C, C, a, s, Up, branch * 32 + c,
                                                           wh(a, s, UpBias, branch * 32 + c))));
        for (uint32_t r = 0; r < 64; ++r)
            for (uint32_t c = 0; c < C; ++c) {
                float sum = R[r * C + c];
                for (uint32_t j = 0; j < 32; ++j) {
                    uint32_t k = inter(j);
                    sum += Hidden[r * 32 + k] * wb(a, s, Down, c * (4 * C) + branch * 32 + k);
                }
                R[r * C + c] = hround(sum);
            }
    }
    for (uint32_t r = 0; r < 64; ++r) {
        int x = x0 + int(r % 8), y = y0 + int(r / 8);
        if (x < 0 || y < 0 || x >= int(W) || y >= int(H))
            continue;
        if (si == 10) {
            const uint32_t channels[] = {12, 13, 18, 19, 20, 21, 22, 23};
            for (uint32_t c = 0; c < 8; ++c)
                a.arena[region(a, s.output) + 8 * (uint32_t(y) * W + uint32_t(x)) + c] =
                    encode(R[r * C + channels[c]]);
            // Recurrent head is kept explicitly as FP16 values in surface slot23;
            // its SNORM quantization requires a separate verified adapter.
            for (uint32_t c = 0; c < 4; ++c) {
                float z = R[r * C + 14 + c];
                float t = 2 / (1 + exp2_scalar(-2.8853900818f * z)) - 1;
                store_image(a, 23, W, x, y, c, t);
            }
            image_head(a, si, R + r * C, x, y, W, H);
        } else {
            for (uint32_t c = 0; c < C; ++c)
                a.arena[region(a, s.output) + plane_index(W, H, uint32_t(x), uint32_t(y), c)] =
                    encode(R[r * C + c]);
            for (uint32_t c = 0; c < 16; ++c)
                Hidden[r * 16 + c] = 0;
            for (uint32_t c = 0; c < C; ++c)
                O[c] = qround(R[r * C + c]);
            for (uint32_t c = 0; c < 16; ++c)
                Hidden[r * 16 + c] = dot(O, C, a, s, Head, c, wh(a, s, HeadBias, c));
            image_head(a, si, Hidden + r * 16, x, y, W, H);
        }
    }
    if (si < 5) {
        for (uint32_t my = 0; my < 4; ++my)
            for (uint32_t mx = 0; mx < 4; ++mx) {
                int x = x0 / 2 + int(mx), y = y0 / 2 + int(my);
                if (x < 0 || y < 0 || x >= int(W / 2) || y >= int(H / 2))
                    continue;
                for (uint32_t c = 0; c < s.next_channels; ++c) {
                    float sum = wh(a, s, MergeBias, c);
                    for (uint32_t j = 0; j < 4 * C; j += 32) {
                        float acc = sum;
                        for (uint32_t k = j; k < j + 32; ++k) {
                            uint32_t n = inter(k), b = n / C, ic = n % C;
                            uint32_t row = (2 * my + b / 2) * 8 + 2 * mx + b % 2;
                            acc += qround(R[row * C + ic]) * wb(a, s, Merge, c * 4 * C + n);
                        }
                        sum = hround(acc);
                    }
                    a.arena[region(a, s.merged) +
                            plane_index(W / 2, H / 2, uint32_t(x), uint32_t(y), c)] = encode(sum);
                }
            }
    }
    a.completed[si * a.padded_width * a.padded_height + wi] = 1;
}
} // namespace RRE
