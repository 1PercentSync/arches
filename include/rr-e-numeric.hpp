#pragma once
#include <cstdint>
#ifndef __riscv
#include <cmath>
#endif

// Scalar numeric contract for the d4r preset-E structural backend. No host-only
// math or hidden host computation: the same operations compile into the RV ELF.
namespace RRE {
inline uint32_t bits(float x) {
    union {
        float f;
        uint32_t u;
    } v;
    v.f = x;
    return v.u;
}
inline float real(uint32_t x) {
    union {
        float f;
        uint32_t u;
    } v;
    v.u = x;
    return v.f;
}
inline float absolute(float x) {
    return real(bits(x) & 0x7fffffffu);
}
inline float minimum(float a, float b) {
    return a < b ? a : b;
}
inline float maximum(float a, float b) {
    return a > b ? a : b;
}
inline float clamp(float x, float a, float b) {
    return minimum(maximum(x, a), b);
}
inline uint32_t rounded_shift(uint32_t x, uint32_t n) {
    if (n > 31)
        return 0;
    const uint32_t q = x >> n, mask = (1u << n) - 1u, r = x & mask, half = 1u << (n - 1);
    return q + (r > half || (r == half && (q & 1)));
}
inline uint16_t half_bits(float x) {
    uint32_t u = bits(x), sign = (u >> 16) & 0x8000u, e = (u >> 23) & 255u, m = u & 0x7fffffu;
    if (e == 255)
        return uint16_t(sign | 0x7c00u | (m ? 0x200u : 0u));
    int he = int(e) - 112;
    if (he >= 31)
        return uint16_t(sign | 0x7c00u);
    if (he <= 0) {
        if (he < -10)
            return uint16_t(sign);
        return uint16_t(sign | rounded_shift(m | 0x800000u, uint32_t(14 - he)));
    }
    uint32_t hm = rounded_shift(m, 13);
    if (hm == 1024) {
        hm = 0;
        ++he;
    }
    return uint16_t(sign | (uint32_t(he) << 10) | hm);
}
inline float from_half(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 31)
        return real(sign | 0x7f800000u | (m << 13));
    if (!e) {
        if (!m)
            return real(sign);
        int exp = -14;
        while (!(m & 1024)) {
            m <<= 1;
            --exp;
        }
        return real(sign | (uint32_t(exp + 127) << 23) | ((m & 1023) << 13));
    }
    return real(sign | ((e + 112) << 23) | (m << 13));
}
inline float hround(float x) {
    return from_half(half_bits(x));
}
inline float h_add(float a, float b) {
    return hround(a + b);
}
inline float h_mul(float a, float b) {
    return hround(a * b);
}
inline float decode(uint8_t b) {
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    float x;
    if (e == 15 && m == 7)
        x = real(0x7fc00000u);
    else if (!e)
        x = float(m) * (1.0f / 512.0f);
    else
        x = real(((e + 120u) << 23) | (m << 20));
    return b & 128 ? -x : x;
}
inline uint8_t encode(float value) {
    float x = hround(value);
    uint32_t u = bits(x), sign = (u >> 24) & 128u;
    if ((u & 0x7fffffffu) > 0x7f800000u)
        return 127;
    x = absolute(x);
    if (x >= 448.0f)
        return uint8_t(sign | 126u);
    if (x < 0.015625f) {
        float t = x * 512.0f;
        uint32_t k = uint32_t(t);
        float r = t - float(k);
        return uint8_t(sign | uint32_t(k + (r > 0.5f || (r == 0.5f && (k & 1)))));
    }
    uint32_t exp = ((bits(x) >> 23) & 255u) - 120u;
    uint32_t m = rounded_shift(bits(x) & 0x7fffffu, 20);
    if (m == 8) {
        m = 0;
        ++exp;
    }
    return uint8_t(sign | (exp << 3) | m);
}
inline float qround(float x) {
    return decode(encode(x));
}
inline float square_root(float x) {
#ifdef __riscv
    float result;
    asm volatile("fsqrt.s %0, %1" : "=f"(result) : "f"(x));
    return result;
#else
    return std::sqrt(x);
#endif
}
// Explicit, deterministic scalar approximations for auxiliary image filters.
// They are NOT a claim of matching a GPU's approximate exp2/log2 instruction.
inline float exp2_scalar(float x) {
    x = clamp(x, -120.0f, 120.0f);
    int n = int(x);
    if (float(n) > x)
        --n;
    float f = x - float(n);
    float p = 0.0013333558f;
    p = p * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.240226507f;
    p = p * f + 0.693147181f;
    p = p * f + 1.0f;
    return p * real(uint32_t(n + 127) << 23);
}
inline float log2_scalar(float x) {
    x = maximum(x, 1e-30f);
    uint32_t u = bits(x);
    int e = int((u >> 23) & 255) - 127;
    float m = real((u & 0x7fffffu) | 0x3f800000u), z = (m - 1) / (m + 1), z2 = z * z;
    return float(e) +
           (2.8853900818f * z) * (1 + z2 * (1.0f / 3 + z2 * (1.0f / 5 + z2 * (1.0f / 7 + z2 / 9))));
}
inline float sigmoid(float x) {
    return hround(1 / (1 + exp2_scalar(-1.442695041f * x)));
}
inline float activation(float x) {
    float y = clamp(x, -2, 2);
    return h_mul(x,
                 h_add(0.5f, h_mul(y, hround(0.412109375f - h_mul(0.0810546875f, absolute(y))))));
}
inline int mirror(int p, int n) {
    if (n <= 1)
        return 0;
    const int period = 2 * (n - 1);
    p %= period;
    if (p < 0)
        p += period;
    return p < n ? p : period - p;
}
inline uint32_t inter(uint32_t k) {
    return (k / 32) * 32 + 2 * ((k % 32) / 4) + (k % 2) + ((k % 4) / 2) * 16;
}
inline uint32_t inverse_inter(uint32_t k) {
    uint32_t p = k % 32;
    return (k / 32) * 32 + 4 * ((p % 16) / 2) + (p % 2) + (p / 16) * 2;
}
inline float softmax_numerator(float x) {
    float m = clamp(h_mul(x, 0.017181396484375f), -0.55615234375f, 0.55615234375f);
    // f16 FMA: these tiny products are exact in binary64 on the native oracle;
    // RV f32 has sufficient mantissa here except rare midpoint cases, reported
    // separately by validation rather than called NVIDIA bit-exact arithmetic.
    float t = hround(0.92724609375f - m * m), v = hround(1.375f + m * t);
    return from_half(uint16_t((uint32_t(half_bits(v)) << 5) & 0x7fe0u));
}
} // namespace RRE
