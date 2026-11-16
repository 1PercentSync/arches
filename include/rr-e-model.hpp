#pragma once
#include "rr-e-numeric.hpp"

// Structural source: countervolts/d4r 793a1004b8b5b12030eb315af83dcebb89e8ce30,
// engine/rr/{dll_weights,swin_ref,enc0_ref,dec0_ref}.py and runtime_rr.inc.
// Independently expressed scalar C++ backend. The complete guide gather and
// temporal HKPN are external contracts; this backend never fabricates them.
namespace RRE {
constexpr uint32_t stage_count = 11;
constexpr uint32_t max_channels = 160;
enum Weight : uint32_t {
    Gain0,
    Table0,
    Gain1,
    Table1,
    QK,
    V,
    Out,
    Bias,
    Up,
    UpBias,
    Down,
    Merge,
    MergeBias,
    Expand,
    ExpandBias,
    Head,
    HeadBias,
    Embed1,
    Embed1Bias,
    Embed2,
    Embed2Bias,
    WeightCount
};
struct Stage {
    uint32_t channels, heads, next_channels, level;
    uint32_t input, skip, output, merged;
    uint32_t weight[WeightCount];
};
static_assert(sizeof(Stage) == 116, "RREW0001 descriptor layout changed");
inline const char *name(uint32_t i) {
    const char *names[] = {"enc0", "enc1", "enc2", "enc3", "enc4", "enc5",
                           "dec4", "dec3", "dec2", "dec1", "dec0"};
    return names[i];
}
inline Stage specification(uint32_t i) {
    const uint32_t c[] = {32, 64, 96, 128, 160, 160, 160, 128, 96, 64, 32};
    const uint32_t heads[] = {2, 2, 4, 4, 8, 8, 8, 4, 4, 2, 2};
    const uint32_t next[] = {64, 96, 128, 160, 160, 0, 160, 160, 128, 96, 64};
    const uint32_t level[] = {0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0};
    const uint32_t unused = ~0u;
    const uint32_t arena[][4] = {
        {unused, unused, 0, 1024},  {1024, unused, 1536, 2048}, {2048, unused, 1024, 1216},
        {1216, unused, 1280, 1344}, {1344, unused, 1216, 1236}, {1236, unused, 1241, unused},
        {1241, 1216, 1344, unused}, {1344, 1280, 1216, unused}, {1216, 1024, 2048, unused},
        {2048, 1536, 1024, unused}, {1024, 0, 1536, unused}};
    Stage s{};
    s.channels = c[i];
    s.heads = heads[i];
    s.next_channels = next[i];
    s.level = level[i];
    s.input = arena[i][0];
    s.skip = arena[i][1];
    s.output = arena[i][2];
    s.merged = arena[i][3];
    return s;
}
struct Args {
    uint32_t width, height, padded_width, padded_height;
    uint32_t workers, tps, slots, first_stage, stages, frame, window_limit, reset_output,
        numeric_probe, features_window_major;
    Stage stage[stage_count];
    const uint8_t *weights;
    const uint8_t *features; // natural channel order: pixel fixture or captured [window][96][32]
    uint8_t *arena;          // NGX's 70*P0 byte plane arena
    float *scratch;          // explicitly modeled global scalar-workspace, NOT a free host array
    uint32_t scratch_stride; // maximum stage workspace; window offsets use
                             // workspace(stage.channels)
    uint16_t *surfaces; // s112[6],s120[6],s128[5],d112[5], all padded full-size slots
    uint32_t surface_stride;
    uint32_t *completed; // windows completed per stage (one counter per window)
};
inline uint32_t width(const Args &a, uint32_t i) {
    return a.padded_width >> a.stage[i].level;
}
inline uint32_t height(const Args &a, uint32_t i) {
    return a.padded_height >> a.stage[i].level;
}
inline uint32_t shift_x(const Args &a, uint32_t i) {
    return i == 5 ? 0 : ((((a.frame & 1) == 0) == (i < 6)) ? 2 : 6);
}
inline uint32_t shift_y(const Args &a, uint32_t i) {
    return i == 5 ? 0 : ((((a.frame & 1) == 0) == (i < 6)) ? 6 : 2);
}
inline uint32_t grid_x(const Args &a, uint32_t i) {
    return (width(a, i) + shift_x(a, i) + 7) / 8;
}
inline uint32_t windows(const Args &a, uint32_t i) {
    const uint32_t n = grid_x(a, i) * ((height(a, i) + shift_y(a, i) + 7) / 8);
    return a.window_limit && a.window_limit < n ? a.window_limit : n;
}
inline uint32_t region(const Args &a, uint32_t units) {
    return units * (a.padded_width * a.padded_height / 32);
}
inline uint32_t plane_index(uint32_t w, uint32_t h, uint32_t x, uint32_t y, uint32_t c) {
    return (c / 32) * w * h * 32 + (y * w + x) * 32 + inverse_inter(c) % 32;
}
inline float token(const Args &a, uint32_t offset, uint32_t w, uint32_t h, int x, int y,
                   uint32_t c) {
    return decode(
        a.arena[region(a, offset) + plane_index(w, h, mirror(x, int(w)), mirror(y, int(h)), c)]);
}
inline float wh(const Args &a, const Stage &s, Weight field, uint32_t index) {
    const uint8_t *p = a.weights + s.weight[field] + 2 * index;
    return from_half(uint16_t(p[0]) | uint16_t(p[1]) << 8);
}
inline float wb(const Args &a, const Stage &s, Weight field, uint32_t index) {
    return decode(a.weights[s.weight[field] + index]);
}
inline void key(uint32_t k, int x0, int y0, int &x, int &y) {
    if (k < 64) {
        x = x0 + int(k % 8);
        y = y0 + int(k / 8);
    } else if (k < 72) {
        x = x0 + int(k - 64);
        y = y0 - 1;
    } else if (k < 80) {
        x = x0 + int(k - 72);
        y = y0 + 8;
    } else if (k < 88) {
        x = x0 - 1;
        y = y0 + int(k - 80);
    } else {
        x = x0 + 8;
        y = y0 + int(k - 88);
    }
}
inline float reduction(float *values, uint32_t n) {
    if (n == 1)
        return values[0];
    uint32_t half = 1;
    while (half * 2 < n)
        half *= 2;
    return h_add(reduction(values, half), reduction(values + half, n - half));
}
inline float norm_scale(const float *x, uint32_t c) {
    float sq[4][2];
    for (uint32_t t = 0; t < 4; ++t)
        for (uint32_t h = 0; h < 2; ++h) {
            float v[5];
            for (uint32_t p = 0; p < c / 32; ++p) {
                uint32_t k = 32 * p + 4 * t + h;
                float a =
                    h_add(h_mul(x[inter(k)], x[inter(k)]), h_mul(x[inter(k + 2)], x[inter(k + 2)]));
                // Input norm folds planes before the two 16-channel halves.
                v[p] = a;
            }
            float first = reduction(v, c / 32);
            for (uint32_t p = 0; p < c / 32; ++p) {
                uint32_t k = 32 * p + 4 * t + h + 16;
                v[p] =
                    h_add(h_mul(x[inter(k)], x[inter(k)]), h_mul(x[inter(k + 2)], x[inter(k + 2)]));
            }
            sq[t][h] = h_add(first, reduction(v, c / 32));
        }
    float a[2], b[2];
    for (uint32_t h = 0; h < 2; ++h) {
        a[h] = h_add(sq[0][h], sq[1][h]);
        b[h] = h_add(sq[2][h], sq[3][h]);
    }
    float s = h_add(h_add(a[0], b[0]), h_add(a[1], b[1]));
    return hround(1 / square_root(h_add(s, 0.0001220703125f)));
}
// Scratch count is derived per stage so every array is a normal simulated-memory
// access. No large private stack arrays or host-side unmodeled matrix calls.
inline uint32_t workspace(uint32_t c, uint32_t low) {
    return 2 * 96 * c + 64 * c + 2 * 96 * 32 + 64 * 96 + 2 * 64 * 32 + 48 * 4 * c + 96 * 32;
}
inline float dot(const float *x, uint32_t n, const Args &a, const Stage &s, Weight field,
                 uint32_t row, float bias = 0) {
    float result = bias;
    for (uint32_t k = 0; k < n; k += 32) {
        float acc = result;
        for (uint32_t j = k; j < k + 32 && j < n; ++j)
            acc += x[inter(j)] * wb(a, s, field, row * n + inter(j));
        result = hround(acc);
    }
    return result;
}
// Executes the complete token body and image heads of a single stage window.
// The per-pixel feature gather is supplied through Args::features, not guessed.
void window(const Args &a, uint32_t si, uint32_t wi);
} // namespace RRE
