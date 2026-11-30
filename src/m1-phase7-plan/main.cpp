#include "parallel-layout.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
// Defaults describe the current Turing preset; they are not runtime discovery.
struct PlanConfig {
    uint32_t tms = 46;
    uint32_t tps = 64;
    uint32_t preset_threads = 8;
    uint32_t max_threads = 4;
};
constexpr std::array<uint32_t, 3> shares = {25, 50, 75};

uint32_t positive_integer(std::string_view text) {
    uint32_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if(error != std::errc{} || end != text.data() + text.size() || value == 0)
        throw std::invalid_argument("option value must be a positive integer");
    return value;
}

PlanConfig parse(int argc, char** argv) {
    PlanConfig cfg;
    for(int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto equal = arg.find('=');
        if(equal == std::string_view::npos)
            throw std::invalid_argument("expected --name=value; use --help for options");
        const auto name = arg.substr(0, equal);
        const auto value = positive_integer(arg.substr(equal + 1));
        if(name == "--num-tms") cfg.tms = value;
        else if(name == "--tps-per-tm") cfg.tps = value;
        else if(name == "--preset-threads") cfg.preset_threads = value;
        else if(name == "--max-threads") cfg.max_threads = value;
        else throw std::invalid_argument("unknown option: " + std::string(name));
    }
    if(cfg.tms < 2 || cfg.tms > 1024 || cfg.tps > 1024 ||
       cfg.preset_threads < 2 || cfg.preset_threads > 16 ||
       cfg.max_threads < 2 || cfg.max_threads > 16)
        throw std::invalid_argument("need 2..1024 TMs, 1..1024 TPs, and 2..16 thread slots/limits");
    return cfg;
}

void validate_distinct_partitions(uint32_t units, std::string_view mode) {
    std::set<uint32_t> allocations;
    for(const auto share : shares)
        allocations.insert(parallel_pt_units(units, share));
    if(allocations.size() != shares.size())
        throw std::invalid_argument(std::string(mode) +
            ": 25/50/75 requests collapse to fewer than three actual partitions; "
            "increase available units (thread mode needs at least four effective slots)");
}

void print_parallel_case(const PlanConfig& cfg, uint32_t threads,
                         ParallelSplit split, uint32_t share) {
    const bool by_tm = split == ParallelSplit::ByTM;
    const auto units = by_tm ? cfg.tms : threads;
    const auto pt = parallel_pt_units(units, share);
    const ParallelLayout layout{cfg.tms, cfg.tps, threads, split, pt};
    const auto mode = by_tm ? "tm" : "thread";
    std::cout << ",\n    {\"id\":\"" << mode << '-' << share
              << "\",\"mode\":\"" << mode << "\",\"baseline\":\"serial-2\",\"buffer_count\":2"
              << ",\"requested_pt_share_percent\":" << share
              << ",\"allocation_units\":" << units << ",\"pt_units\":" << pt
              << ",\"denoiser_units\":" << units - pt
              << ",\"actual_pt_share_percent\":" << (100.0 * pt / units)
              << ",\"pt_workers\":" << layout.pt_worker_count()
              << ",\"denoiser_workers\":" << layout.denoiser_worker_count() << '}';
}
} // namespace

int main(int argc, char** argv) {
    if(argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "Phase 7 configuration planner; does not run the simulator.\n"
                  << "Options: --num-tms=46 --tps-per-tm=64 --preset-threads=8 --max-threads=4\n"
                  << "Topology is declared, not measured. JSON is written to stdout.\n";
        return 0;
    }
    try {
        const auto cfg = parse(argc, argv);
        const auto threads = std::min(cfg.preset_threads, cfg.max_threads);
        // Validate all cases before emitting JSON; a rejected plan has no partial output.
        validate_distinct_partitions(cfg.tms, "tm");
        validate_distinct_partitions(threads, "thread");
        const auto workers = cfg.tms * cfg.tps * threads;
        std::cout.precision(12);
        std::cout << "{\n  \"schema_version\":1,\"phase\":\"7.2\","
                  << "\"status\":\"configuration-only\",\"simulation_executed\":false,"
                  << "\"execution_ready\":false,\"baseline_validation\":\"structural-checks-only;runtime-comparison-pending-7.3\",\n"
                  << "  \"workload\":\"M1-synthetic-denoiser\",\n"
                  << "  \"profile\":{\"id\":\"phase6-small-candidate\","
                  << "\"scene\":\"cornell-box\",\"pt_width\":16,\"pt_height\":16,"
                  << "\"bounces\":2,\"frames\":3,\"den_width\":16,\"den_height\":16,"
                  << "\"den_channels\":8,\"den_passes\":1,\"den_window\":8,\"heap_base\":1048576},\n"
                  << "  \"hardware\":{\"verification\":\"declared-not-runtime-probed\","
                  << "\"num_tms\":" << cfg.tms << ",\"tps_per_tm\":" << cfg.tps
                  << ",\"preset_threads_per_tp\":" << cfg.preset_threads
                  << ",\"max_threads\":" << cfg.max_threads
                  << ",\"effective_threads_per_tp\":" << threads << "},\n"
                  << "  \"comparison_contract\":{\"primary_baseline\":\"serial-2\","
                  << "\"control\":\"serial-1\",\"immutable_input_and_weights\":true,"
                  << "\"pt_frames\":3,\"denoiser_frames\":3,\"pt_pixels\":768,\"denoiser_windows\":12},\n"
                  << "  \"cases\":[";
        for(uint32_t buffers = 1; buffers <= 2; ++buffers) {
            if(buffers > 1) std::cout << ',';
            std::cout << "\n    {\"id\":\"serial-" << buffers << "\",\"mode\":\"serial\","
                      << "\"baseline\":\"serial-2\",\"buffer_count\":" << buffers
                      << ",\"control_only\":" << (buffers == 1 ? "true" : "false")
                      << ",\"allocation\":\"full-machine-in-sequence\","
                      << "\"requested_pt_share_percent\":null,\"actual_pt_share_percent\":null,"
                      << "\"pt_workers\":" << workers << ",\"denoiser_workers\":" << workers << '}';
        }
        for(const auto split : {ParallelSplit::ByTM, ParallelSplit::ByThread})
            for(const auto share : shares)
                print_parallel_case(cfg, threads, split, share);
        std::cout << "\n  ]\n}\n";
        return 0;
    } catch(const std::exception& error) {
        std::cerr << "Phase 7 plan rejected: " << error.what() << '\n';
        return 2;
    }
}
