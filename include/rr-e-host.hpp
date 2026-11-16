#pragma once
#include "rr-e-output.hpp"
#include "sim-config.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <cstdio>
#include <filesystem>
#include <ostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace Arches {
struct RREHost {
    RRE::Args args{};
    std::vector<uint8_t> weights, features, arena;
    std::vector<float> scratch;
    std::vector<uint16_t> surfaces;
    std::vector<uint32_t> completed;
    uint32_t state = 1;
    uint64_t storage_bytes = 0;
    std::string feature_source;
    uint32_t random_bits() {
        state = 1664525u * state + 1013904223u;
        return state;
    }
    float random(float scale) {
        return (float(int((random_bits() >> 16) % 257) - 128) / 128.0f) * scale;
    }
    uint32_t matrix(uint32_t n, uint32_t inputs) {
        uint32_t at = uint32_t(weights.size());
        float scale = 0.25f / RRE::square_root(float(std::max(inputs, 1u)));
        for (uint32_t i = 0; i < n; ++i)
            weights.push_back(RRE::encode(random(scale)));
        return at;
    }
    uint32_t halves(uint32_t n, float value, bool jitter = false) {
        if (weights.size() & 1)
            weights.push_back(0);
        uint32_t at = uint32_t(weights.size());
        for (uint32_t i = 0; i < n; ++i) {
            uint16_t h = RRE::half_bits(jitter ? random(value) : value);
            weights.push_back(uint8_t(h));
            weights.push_back(uint8_t(h >> 8));
        }
        return at;
    }
    static uint64_t hash(const void *p, size_t n) {
        uint64_t x = 1469598103934665603ull;
        auto *b = static_cast<const uint8_t *>(p);
        for (size_t i = 0; i < n; ++i)
            x = (x ^ b[i]) * 1099511628211ull;
        return x;
    }
    static void read_exact(const std::string &path, void *p, size_t n) {
        std::ifstream f(path, std::ios::binary);
        if (!f || !f.read(static_cast<char *>(p), std::streamsize(n)) || f.peek() != EOF)
            throw std::invalid_argument("RR file has wrong size or cannot be read: " + path);
    }
    uint32_t position_bias(uint32_t heads) {
        if (weights.size() & 1)
            weights.push_back(0);
        uint32_t at = uint32_t(weights.size());
        for (uint32_t h = 0; h < heads; ++h) {
            std::array<float, 361> table{};
            for (auto &v : table)
                v = random(0.0625f);
            for (uint32_t q = 0; q < 64; ++q)
                for (uint32_t k = 0; k < 96; ++k) {
                    int x, y;
                    RRE::key(k, 0, 0, x, y);
                    int dx = x - int(q % 8), dy = y - int(q / 8);
                    uint16_t v = RRE::half_bits(table[(dy + 9) * 19 + dx + 9]);
                    weights.push_back(uint8_t(v));
                    weights.push_back(uint8_t(v >> 8));
                }
        }
        return at;
    }
    void random_weights() {
        for (uint32_t i = 0; i < RRE::stage_count; ++i) {
            auto &s = args.stage[i];
            uint32_t c = s.channels, h = s.heads;
            s.weight[RRE::Gain0] = halves(c, RRE::square_root(float(c)));
            s.weight[RRE::Table0] = halves(c, 0.015625f, true);
            s.weight[RRE::Gain1] = halves(c, RRE::square_root(float(c)));
            s.weight[RRE::Table1] = halves(c, 0.015625f, true);
            s.weight[RRE::QK] = matrix(h * 32 * c, c);
            s.weight[RRE::V] = matrix(h * 32 * c, c);
            s.weight[RRE::Out] = matrix(h * c * 32, 32);
            s.weight[RRE::Bias] = position_bias(h);
            s.weight[RRE::Up] = matrix(4 * c * c, c);
            s.weight[RRE::UpBias] = halves(4 * c, 0.015625f, true);
            s.weight[RRE::Down] = matrix(4 * c * c, 4 * c);
            if (i < 5) {
                s.weight[RRE::Merge] = matrix(s.next_channels * 4 * c, 4 * c);
                s.weight[RRE::MergeBias] = halves(s.next_channels, 0.015625f, true);
            }
            if (i >= 6) {
                s.weight[RRE::Expand] = matrix(4 * c * s.next_channels, s.next_channels);
                s.weight[RRE::ExpandBias] = halves(4 * c, 0.015625f, true);
            }
            if (i != 10) {
                s.weight[RRE::Head] = matrix(16 * c, c);
                s.weight[RRE::HeadBias] = halves(16, 0.015625f, true);
            }
            if (i == 0) {
                s.weight[RRE::Embed1] = matrix(32 * 32, 32);
                s.weight[RRE::Embed1Bias] = halves(32, 0.015625f, true);
                s.weight[RRE::Embed2] = matrix(32 * 32, 32);
                s.weight[RRE::Embed2Bias] = halves(32, 0.015625f, true);
            }
        }
    }
    // RREW0001 contains only scalar-model weights and shape descriptors. Official
    // weights may be imported locally; no NVIDIA DLL/data is compiled into code.
    void load_weights(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        char magic[8];
        uint32_t bytes = 0;
        std::array<RRE::Stage, RRE::stage_count> stages{};
        if (!f.read(magic, 8) || std::string(magic, 8) != "RREW0001" ||
            !f.read(reinterpret_cast<char *>(&bytes), 4) || bytes > 64u * 1024 * 1024 ||
            !f.read(reinterpret_cast<char *>(stages.data()), sizeof(stages)))
            throw std::invalid_argument("invalid RREW0001 weight package");
        for (uint32_t i = 0; i < RRE::stage_count; ++i) {
            auto wanted = RRE::specification(i);
            const auto &s = stages[i];
            if (s.channels != wanted.channels || s.heads != wanted.heads ||
                s.next_channels != wanted.next_channels || s.level != wanted.level ||
                s.input != wanted.input || s.skip != wanted.skip || s.output != wanted.output ||
                s.merged != wanted.merged)
                throw std::invalid_argument("weight package is not the supported RR-E topology");
            uint32_t c = s.channels, h = s.heads;
            uint64_t length[RRE::WeightCount] = {2 * c,
                                                 2 * c,
                                                 2 * c,
                                                 2 * c,
                                                 h * 32 * c,
                                                 h * 32 * c,
                                                 h * c * 32,
                                                 2 * h * 64 * 96,
                                                 4 * c * c,
                                                 8 * c,
                                                 4 * c * c,
                                                 i < 5 ? s.next_channels * 4 * c : 0u,
                                                 i < 5 ? 2 * s.next_channels : 0u,
                                                 i >= 6 ? 4 * c * s.next_channels : 0u,
                                                 i >= 6 ? 8 * c : 0u,
                                                 i != 10 ? 16 * c : 0u,
                                                 i != 10 ? 32u : 0u,
                                                 i == 0 ? 1024u : 0u,
                                                 i == 0 ? 64u : 0u,
                                                 i == 0 ? 1024u : 0u,
                                                 i == 0 ? 64u : 0u};
            for (uint32_t k = 0; k < RRE::WeightCount; ++k)
                if (length[k] && uint64_t(s.weight[k]) + length[k] > bytes)
                    throw std::invalid_argument("RR weight field exceeds package");
            args.stage[i] = s;
        }
        weights.resize(bytes);
        if (!f.read(reinterpret_cast<char *>(weights.data()), bytes) || f.peek() != EOF)
            throw std::invalid_argument("truncated or trailing RR weight data");
    }
    explicit RREHost(const SimulationConfig &cfg, uint32_t workers = 1, uint32_t tps = 1,
                     uint32_t slots = 1) {
        int w = cfg.get_int("rr-width"), h = cfg.get_int("rr-height");
        if (w < 64 || h < 64 || w > 4096 || h > 4096)
            throw std::invalid_argument("RR dimensions must be 64..4096");
        int first = cfg.get_int("rr-first-stage"), count = cfg.get_int("rr-stage-count"),
            limit = cfg.get_int("rr-window-limit");
        if (first < 0 || first >= 11 || count < 1 || count > 11 || first + count > 11 ||
            limit < 0 || !workers)
            throw std::invalid_argument("invalid RR stage/window selection");
        if (limit && count != 1)
            throw std::invalid_argument("RR window-limit is an isolated-stage debug mode only");
        if (cfg.get_int("rr-frame-index") < 0 || cfg.get_int("rr-seed") < 0 ||
            (cfg.get_int("rr-numeric-probe") != 0 && cfg.get_int("rr-numeric-probe") != 1) ||
            (cfg.get_int("rr-reset-output") != 0 && cfg.get_int("rr-reset-output") != 1))
            throw std::invalid_argument(
                "RR seed/frame must be nonnegative and flags must be 0 or 1");
        args.width = uint32_t(w);
        args.height = uint32_t(h);
        args.padded_width = (uint32_t(w) + 31) & ~31u;
        args.padded_height = (uint32_t(h) + 31) & ~31u;
        args.workers = workers;
        args.tps = tps;
        args.slots = slots;
        args.first_stage = uint32_t(first);
        args.stages = uint32_t(count);
        args.window_limit = uint32_t(limit);
        args.numeric_probe = cfg.get_int("rr-numeric-probe") ? 1u : 0u;
        args.reset_output = cfg.get_int("rr-reset-output") ? 1u : 0u;
        args.frame = uint32_t(cfg.get_int("rr-frame-index"));
        state = uint32_t(cfg.get_int("rr-seed"));
        for (uint32_t i = 0; i < 11; ++i)
            args.stage[i] = RRE::specification(i);
        const auto layout = cfg.get_string("rr-features-layout");
        if (layout != "pixel" && layout != "window")
            throw std::invalid_argument("rr-features-layout must be pixel or window");
        args.features_window_major = layout == "window";
        if (args.features_window_major && args.numeric_probe)
            throw std::invalid_argument("numeric probe requires pixel fixture layout");
        random_weights();
        if (!cfg.get_string("rr-weights").empty())
            load_weights(cfg.get_string("rr-weights"));
        const uint64_t pixels = uint64_t(args.padded_width) * args.padded_height;
        uint64_t max_scratch = 0;
        for (uint32_t i = args.first_stage; i < args.first_stage + args.stages; ++i)
            max_scratch = std::max(
                max_scratch,
                uint64_t(RRE::workspace(args.stage[i].channels, args.stage[i].next_channels)) *
                    RRE::windows(args, i));
        // One uniform per-window stride, large enough for every selected stage.
        uint32_t max_stride = 0;
        for (uint32_t i = args.first_stage; i < args.first_stage + args.stages; ++i) {
            max_stride = std::max(
                max_stride, RRE::workspace(args.stage[i].channels, args.stage[i].next_channels));
        }
        args.scratch_stride = max_stride;
        args.surface_stride = uint32_t(pixels * 4);
        const uint64_t scratch_values = max_scratch;
        const uint64_t feature_bytes =
            args.features_window_major ? uint64_t(RRE::windows(args, 0)) * 96 * 32 : pixels * 32;
        storage_bytes =
            weights.size() + feature_bytes + pixels * (70 + 29 * 8 + 11 * 4) + 4 * scratch_values;
        if (storage_bytes > 192ull * 1024 * 1024)
            throw std::invalid_argument("RR scalar workspace exceeds 192 MiB; use smaller geometry "
                                        "(no silent shape changes)");
        features.resize(size_t(feature_bytes));
        arena.resize(size_t(pixels * 70));
        surfaces.resize(size_t(pixels * 29 * 4));
        completed.resize(size_t(pixels * 11), 0);
        scratch.resize(size_t(scratch_values), 0);
        for (auto &v : features)
            v = RRE::encode(random(0.5f));
        for (auto &v : arena)
            v = RRE::encode(random(0.25f));
        for (auto &v : surfaces)
            v = RRE::half_bits(0.125f + random(0.03125f));
        const auto &feature_file = cfg.get_string("rr-features");
        feature_source =
            feature_file.empty() ? "generated-core-fixture" : "external-gathered-features";
        if (!feature_file.empty())
            read_exact(feature_file, features.data(), features.size());
        if (!cfg.get_string("rr-arena-input").empty())
            read_exact(cfg.get_string("rr-arena-input"), arena.data(), arena.size());
        if (!cfg.get_string("rr-surfaces-input").empty())
            read_exact(cfg.get_string("rr-surfaces-input"), surfaces.data(), surfaces.size() * 2);
        if (args.reset_output && args.first_stage + args.stages == 11 && !args.window_limit &&
            !args.numeric_probe)
            std::fill(surfaces.begin() + 27ull * args.surface_stride, surfaces.end(),
                      uint16_t(0x7e00));
        bind();
    }
    void bind() {
        args.weights = weights.data();
        args.features = features.data();
        args.arena = arena.data();
        args.scratch = scratch.data();
        args.surfaces = surfaces.data();
        args.completed = completed.data();
    }
    static void downsample(const RRE::Args &a, uint32_t si, uint32_t index) {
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
    void run(const std::string &snapshot_directory = {}) {
        if (args.numeric_probe) {
            for (uint32_t i = 0; i < 256; ++i)
                RRE::numeric_probe_element(args, i);
            return;
        }
        if (!snapshot_directory.empty())
            std::filesystem::create_directories(snapshot_directory);
        for (uint32_t i = args.first_stage; i < args.first_stage + args.stages; ++i) {
            for (uint32_t w = 0; w < RRE::windows(args, i); ++w)
                RRE::window(args, i, w);
            if (i < 5 && !args.window_limit)
                for (uint32_t p = 0; p < RRE::width(args, i) * RRE::height(args, i) / 4; ++p)
                    downsample(args, i, p);
            if (!snapshot_directory.empty()) {
                std::ofstream snapshot(std::filesystem::path(snapshot_directory) /
                                           (std::string(RRE::name(i)) + ".bin"),
                                       std::ios::binary);
                if (!snapshot.write(reinterpret_cast<const char *>(arena.data()),
                                    std::streamsize(arena.size())))
                    throw std::runtime_error("cannot write RR stage snapshot");
            }
        }
        if (args.reset_output && args.first_stage + args.stages == 11 && !args.window_limit)
            for (uint32_t p = 0; p < args.width * args.height; ++p)
                RRE::hkpn_reset_pixel(args, p);
    }
    bool validate(const RRE::Args &actual) const {
        if (args.numeric_probe) {
            for (uint32_t i = 0; i < 256; ++i)
                if (actual.completed[i] != 1)
                    return false;
            return true;
        }
        for (uint32_t i = args.first_stage; i < args.first_stage + args.stages; ++i)
            for (uint32_t w = 0; w < RRE::windows(args, i); ++w)
                if (actual.completed[i * args.padded_width * args.padded_height + w] != 1)
                    return false;
        if (args.reset_output && args.first_stage + args.stages == 11 && !args.window_limit)
            for (uint32_t y = 0; y < args.height; ++y)
                for (uint32_t x = 0; x < args.width; ++x)
                    for (uint32_t c = 0; c < 4; ++c)
                        if (!RRE::finite(RRE::image(actual, 28, args.padded_width,
                                                    args.padded_height, int(x), int(y), c)))
                            return false;
        return true;
    }
    void report(std::ostream &out, const RRE::Args &actual, uint64_t cycles = 0,
                const char *comparison = "not-run") const {
        out << "{\"numeric_probe\":" << (args.numeric_probe ? "true" : "false")
            << ",\"model\":\"rr-preset-e-core\",\"reference_commit\":"
               "\"793a1004b8b5b12030eb315af83dcebb89e8ce30\","
            << "\"reference_comparison\":\"" << comparison
            << "\",\"scope\":\"token-core-and-structural-image-heads\",\"complete_dlss_rr\":false,"
               "\"numeric_mode\":\"scalar-fp8-fp16\","
            << "\"workspace\":\"uncached-global-scalar\",\"image_filter_mode\":\"structural-"
               "approximation\","
            << "\"temporal_hkpn\":false,\"guide_gather_implemented\":false,\"hkpn_reset_"
               "available\":true,\"feature_source\":\""
            << feature_source << "\",\"width\":" << args.width << ",\"height\":" << args.height
            << ",\"storage_bytes\":" << storage_bytes << ",\"cycles\":" << cycles
            << ",\"passed_completion\":" << (validate(actual) ? "true" : "false")
            << ",\"arena_hash\":" << hash(actual.arena, arena.size()) << ",\"stages\":[";
        if (args.numeric_probe) {
            out << "]}\n";
            return;
        }
        for (uint32_t i = args.first_stage; i < args.first_stage + args.stages; ++i) {
            if (i != args.first_stage)
                out << ',';
            const auto &s = args.stage[i];
            out << "{\"name\":\"" << RRE::name(i) << "\",\"channels\":" << s.channels
                << ",\"heads\":" << s.heads << ",\"windows\":" << RRE::windows(args, i) << '}';
        }
        if (args.reset_output && args.first_stage + args.stages == 11 && !args.window_limit)
            out << ",{\"name\":\"hkpn-reset-scalar\",\"pixels\":" << args.width * args.height
                << "}";
        out << "]}\n";
    }
    void dump(const std::string &dir) const {
        if (dir.empty())
            return;
        std::filesystem::create_directories(dir);
        auto save = [&](const char *name, const void *p, size_t n) {
            std::ofstream f(std::filesystem::path(dir) / name, std::ios::binary);
            if (!f.write(static_cast<const char *>(p), std::streamsize(n)))
                throw std::runtime_error("cannot write RR dump");
        };
        save("arena.bin", arena.data(), arena.size());
        save("features.bin", features.data(), features.size());
        save("surfaces.bin", surfaces.data(), surfaces.size() * 2);
        save("weights.bin", weights.data(), weights.size());
        save("stages.bin", args.stage, sizeof(args.stage));
        save("scratch.bin", scratch.data(), scratch.size() * 4);
    }
};
} // namespace Arches
