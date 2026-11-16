#pragma once
#include "rr-e-output.hpp"
#include "custom-instr.hpp"

inline void rr_downsample(const RRE::Args &a, uint32_t si, uint32_t index) {
    const auto &s = a.stage[si];
    uint32_t w = RRE::width(a, si), h = RRE::height(a, si), x = index % (w / 2),
             y = index / (w / 2);
    for (uint32_t c = 0; c < 3; ++c) {
        float sum = 0;
        for (uint32_t dy = 0; dy < 2; ++dy)
            for (uint32_t dx = 0; dx < 2; ++dx)
                sum = RRE::h_add(
                    sum, RRE::image(a, 6 + s.level, w, h, int(2 * x + dx), int(2 * y + dy), c));
        RRE::store_image(a, 12 + s.level, w / 2, int(x), int(y), c, RRE::h_mul(sum, 0.25f));
    }
}
inline void rr_e_kernel(const TRaXKernelArgs &args) {
    const auto &a = args.rr;
    uint32_t id = thrdid();
    const uint32_t rank = (tm_index(id) * a.tps + tp_index(id)) * a.slots + thread_index(id);
    if (a.numeric_probe) {
        for (uint32_t i = rank; i < 256; i += a.workers)
            RRE::numeric_probe_element(a, i);
        barrier();
        return;
    }
    for (uint32_t si = a.first_stage; si < a.first_stage + a.stages; ++si) {
        for (uint32_t wi = rank; wi < RRE::windows(a, si); wi += a.workers)
            RRE::window(a, si, wi);
        barrier();
        if (si < 5 && !a.window_limit)
            for (uint32_t p = rank; p < RRE::width(a, si) * RRE::height(a, si) / 4; p += a.workers)
                rr_downsample(a, si, p);
        barrier();
    }
    if (a.reset_output && a.first_stage + a.stages == 11 && !a.window_limit) {
        for (uint32_t p = rank; p < a.width * a.height; p += a.workers)
            RRE::hkpn_reset_pixel(a, p);
        barrier();
    }
}
