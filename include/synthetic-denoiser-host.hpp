#pragma once
#include "synthetic-denoiser.hpp"
#include "parallel-layout.hpp"
#include "sim-config.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace Arches {

inline ParallelLayout make_parallel_layout(const SimulationConfig& c, uint32_t tms, uint32_t tps, uint32_t threads)
{
    ParallelLayout l;
    l.tms=tms; l.tps=tps; l.threads=threads;
    l.split=c.get_string("parallel-split")=="thread" ? 1 : 0;
    const uint32_t units=l.split ? threads : tms;
    if(units<2) throw std::invalid_argument("parallel split requires at least two allocation units");
    l.pt_units=std::max(1u,std::min(units-1,(units*c.get_int("pt-share")+50)/100));
    l.pt_workers=l.split ? tms*tps*l.pt_units : l.pt_units*tps*threads;
    l.den_workers=tms*tps*threads-l.pt_workers;
    return l;
}

struct DenoiserMetrics
{
    uint64_t cycles = 0, dram_loads = 0, dram_stores = 0, dram_read_bytes = 0, dram_write_bytes = 0;
    uint64_t l1_hits = 0, l1_misses = 0, l1_half_misses = 0;
    uint64_t l2_hits = 0, l2_misses = 0, l2_half_misses = 0;
    uint64_t l1_uncached=0, l2_uncached=0;
};

struct DenoiserHost
{
    static constexpr uint32_t guard = 8; //one cache sector, separate from payload
    static constexpr float float_guard = -12345.25f;
    static constexpr uint32_t count_guard = 0xdeadbeefu;
    SyntheticDenoiserArgs args{};
    std::vector<float> input, mixing, weights, intermediate, output;
    std::vector<uint32_t> completed;
    uint64_t macs = 0, storage_bytes = 0;

    static uint32_t positive(const SimulationConfig& c, const char* name)
    {
        int v = c.get_int(name);
        if(v <= 0) throw std::invalid_argument(std::string(name) + " must be positive");
        return static_cast<uint32_t>(v);
    }

    DenoiserHost(const SimulationConfig& c, uint32_t workers, uint32_t tps, uint32_t threads)
    {
        const uint64_t h = positive(c, "denoiser-height");
        const uint64_t w = positive(c, "denoiser-width");
        const uint64_t side = positive(c, "denoiser-window");
        const uint64_t channels = positive(c, "denoiser-channels");
        //Bound dimensions before products; all subsequent device indices fit uint32_t.
        if(h > 4096 || w > 4096 || side > 64 || channels > 1024 || h % side || w % side)
            throw std::invalid_argument("denoiser dimensions exceed limits or are not divisible by window");
        if(!workers || !tps || !threads || workers > 1048576)
            throw std::invalid_argument("invalid denoiser worker topology");
        const uint64_t elements = h * w * channels, tokens = side * side;
        storage_bytes = 4 * (3 * elements + tokens * tokens + channels * channels
                            + 2ull * workers + 12 * guard);
        if(storage_bytes > 128ull * 1024 * 1024)
            throw std::invalid_argument("denoiser guarded buffers exceed 128 MiB budget");
        args.windows = static_cast<uint32_t>((h / side) * (w / side));
        args.tokens = static_cast<uint32_t>(tokens);
        args.channels = static_cast<uint32_t>(channels);
        args.elements = static_cast<uint32_t>(elements);
        args.worker_count = workers;
        args.num_tps_per_tm = tps;
        args.num_threads_per_tp = threads;
        macs = elements * (tokens + channels);
        const auto pattern = c.get_string("denoiser-pattern");
        if(pattern != "random" && pattern != "identity")
            throw std::invalid_argument("denoiser-pattern must be random or identity");
        if(c.get_int("denoiser-seed") < 0)
            throw std::invalid_argument("denoiser-seed must be nonnegative");
        uint32_t state = static_cast<uint32_t>(c.get_int("denoiser-seed"));
        auto random = [&]() {
            state = 1664525u * state + 1013904223u;
            return (static_cast<int>((state >> 16) % 257) - 128) / 128.0f;
        };
        input.assign(elements + 2 * guard, float_guard);
        mixing.assign(tokens * tokens + 2 * guard, float_guard);
        weights.assign(channels * channels + 2 * guard, float_guard);
        intermediate.assign(elements + 2 * guard, float_guard);
        output.assign(elements + 2 * guard, float_guard);
        completed.assign(2ull * workers + 2 * guard, count_guard);
        for(uint32_t i = 0; i < args.elements; ++i)
        {
            input[guard + i] = random();
            intermediate[guard + i] = output[guard + i] = std::numeric_limits<float>::quiet_NaN();
        }
        for(uint32_t i = 0; i < tokens * tokens; ++i)
            mixing[guard + i] = pattern == "identity" ? (i / tokens == i % tokens ? 1.0f : 0.0f)
                                                       : random() / static_cast<float>(tokens);
        for(uint32_t i = 0; i < channels * channels; ++i)
            weights[guard + i] = pattern == "identity" ? (i / channels == i % channels ? 1.0f : 0.0f)
                                                        : random() / static_cast<float>(channels);
        std::fill(completed.begin() + guard, completed.end() - guard, 0);
        args.input = input.data() + guard;
        args.mixing_weights = mixing.data() + guard;
        args.channel_weights = weights.data() + guard;
        args.intermediate = intermediate.data() + guard;
        args.output = output.data() + guard;
        args.completed = completed.data() + guard;
    }

    uint64_t active_workers() const { return std::min(args.worker_count, args.elements); }
    uint64_t expected_stores() const { return 2ull * args.elements + 2 * active_workers(); }

    bool validate(const SyntheticDenoiserArgs& actual, const DenoiserMetrics& m, const char* backend, bool report = true, float scale = 1.0f) const
    {
        //Independent double-precision reference, with explicit loops over windows/tokens/channels.
        std::vector<double> ref_u(args.elements), ref_y(args.elements);
        for(uint32_t w = 0; w < args.windows; ++w)
            for(uint32_t t = 0; t < args.tokens; ++t)
                for(uint32_t c = 0; c < args.channels; ++c)
                {
                    double sum = 0;
                    for(uint32_t s = 0; s < args.tokens; ++s)
                        sum += double(mixing[guard + t * args.tokens + s])
                             * input[guard + (w * args.tokens + s) * args.channels + c];
                    ref_u[(w * args.tokens + t) * args.channels + c] = sum * scale;
                }
        for(uint32_t w = 0; w < args.windows; ++w)
            for(uint32_t t = 0; t < args.tokens; ++t)
                for(uint32_t o = 0; o < args.channels; ++o)
                {
                    double sum = 0;
                    for(uint32_t c = 0; c < args.channels; ++c)
                        sum += double(weights[guard + o * args.channels + c])
                             * ref_u[(w * args.tokens + t) * args.channels + c];
                    ref_y[(w * args.tokens + t) * args.channels + o] = sum;
                }
        uint64_t errors = 0, done_mix = 0, done_project = 0;
        double max_error = 0, checksum = 0;
        auto check_guards = [&](const float* p, size_t size) {
            for(uint32_t i = 0; i < guard; ++i)
                if(p[int(i) - int(guard)] != float_guard || p[size + i] != float_guard) ++errors;
        };
        check_guards(actual.input, args.elements);
        check_guards(actual.mixing_weights, args.tokens * args.tokens);
        check_guards(actual.channel_weights, args.channels * args.channels);
        check_guards(actual.intermediate, args.elements);
        check_guards(actual.output, args.elements);
        if(std::memcmp(actual.input, args.input, args.elements * sizeof(float))) ++errors;
        if(std::memcmp(actual.mixing_weights, args.mixing_weights, args.tokens * args.tokens * sizeof(float))) ++errors;
        if(std::memcmp(actual.channel_weights, args.channel_weights, args.channels * args.channels * sizeof(float))) ++errors;
        for(uint32_t i = 0; i < args.elements; ++i)
        {
            const double u_error = std::abs(double(actual.intermediate[i]) - ref_u[i]);
            const double y_error = std::abs(double(actual.output[i]) - ref_y[i]);
            if(!std::isfinite(actual.intermediate[i]) || !std::isfinite(actual.output[i])
               || u_error > 1e-5 + 1e-4 * std::abs(ref_u[i])
               || y_error > 1e-5 + 1e-4 * std::abs(ref_y[i])) ++errors;
            max_error = std::max(max_error, std::max(u_error, y_error));
            if(std::isfinite(actual.output[i])) checksum += actual.output[i];
        }
        for(uint32_t i = 0; i < guard; ++i)
            if(actual.completed[int(i) - int(guard)] != count_guard
               || actual.completed[2ull * args.worker_count + i] != count_guard) ++errors;
        for(uint32_t rank = 0; rank < args.worker_count; ++rank)
        {
            const uint32_t expected = rank < args.elements ? 1 + (args.elements - 1 - rank) / args.worker_count : 0;
            if(actual.completed[2 * rank] != expected || actual.completed[2 * rank + 1] != expected) ++errors;
            done_mix += actual.completed[2 * rank];
            done_project += actual.completed[2 * rank + 1];
        }
        if(m.cycles && (m.dram_stores != expected_stores() || m.dram_write_bytes != 4 * expected_stores())) ++errors;
        const bool ok = errors == 0;
        if(!report) return ok;
        printf("Denoiser validation: %s\n", ok ? "PASS" : "FAIL");
        printf("Denoiser elements: %u; workers: %u; active: %llu\n", args.elements, args.worker_count, (unsigned long long)active_workers());
        printf("Denoiser completed: mix=%llu project=%llu; MACs=%llu\n", (unsigned long long)done_mix, (unsigned long long)done_project, (unsigned long long)macs);
        printf("Denoiser max absolute error: %.9g; errors: %llu\n", max_error, (unsigned long long)errors);
        std::ofstream out("denoiser-result.json");
        if(!out) throw std::runtime_error("cannot write denoiser-result.json");
        out.precision(17);
        out << "{\n  \"backend\": \"" << backend << "\",\n  \"passed\": " << (ok ? "true" : "false")
            << ",\n  \"elements\": " << args.elements << ",\n  \"workers\": " << args.worker_count
            << ",\n  \"active_workers\": " << active_workers() << ",\n  \"completed_mix\": " << done_mix
            << ",\n  \"completed_project\": " << done_project << ",\n  \"expected_macs\": " << macs
            << ",\n  \"nominal_scalar_loads\": " << 2 * macs << ",\n  \"expected_stores\": " << expected_stores()
            << ",\n  \"storage_bytes\": " << storage_bytes << ",\n  \"cycles\": " << m.cycles
            << ",\n  \"dram_loads\": " << m.dram_loads << ",\n  \"dram_stores\": " << m.dram_stores
            << ",\n  \"dram_read_bytes\": " << m.dram_read_bytes << ",\n  \"dram_write_bytes\": " << m.dram_write_bytes
            << ",\n  \"l1_hits\": " << m.l1_hits << ",\n  \"l1_misses\": " << m.l1_misses
            << ",\n  \"l1_half_misses\": " << m.l1_half_misses << ",\n  \"l2_hits\": " << m.l2_hits
            << ",\n  \"l2_misses\": " << m.l2_misses << ",\n  \"l2_half_misses\": " << m.l2_half_misses
            << ",\n  \"max_abs_error\": " << max_error << ",\n  \"checksum\": " << checksum << "\n}\n";
        return ok;
    }
};
}
