#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace M1Metrics {
enum Counter : std::size_t {
    Cycles, Rays, DramLoads, DramStores, DramReadBytes, DramWriteBytes,
    L1Hits, L1HalfMisses, L1Misses, L1Uncached,
    L2Hits, L2HalfMisses, L2Misses, L2Uncached,
    PtIssue, DenoiserIssue, OverlapIssue, CounterCount
};
using Counts = std::array<uint64_t, CounterCount>;
inline constexpr std::array<const char*, CounterCount> names = {
    "cycles", "rays", "dram_loads", "dram_stores", "dram_read_bytes", "dram_write_bytes",
    "l1_hits", "l1_half_misses", "l1_misses", "l1_uncached",
    "l2_hits", "l2_half_misses", "l2_misses", "l2_uncached",
    "pt_issue_cycles", "denoiser_issue_cycles", "overlap_issue_cycles"
};

inline uint64_t checked_add(uint64_t a, uint64_t b) {
    if(b > std::numeric_limits<uint64_t>::max() - a)
        throw std::overflow_error("M1 metric counter overflow");
    return a + b;
}

inline Counts difference(const Counts& now, const Counts& before) {
    Counts result{};
    for(std::size_t i = 0; i < CounterCount; ++i) {
        if(now[i] < before[i])
            throw std::runtime_error(std::string("M1 metric counter decreased: ") + names[i]);
        result[i] = now[i] - before[i];
    }
    return result;
}

inline Counts sum(const Counts& a, const Counts& b) {
    Counts result{};
    for(std::size_t i = 0; i < CounterCount; ++i) result[i] = checked_add(a[i], b[i]);
    return result;
}

inline std::optional<double> hit_rate(uint64_t hits, uint64_t half, uint64_t misses) {
    const auto requests = checked_add(checked_add(hits, half), misses);
    if(!requests) return std::nullopt;
    return double(hits) / requests;
}

inline std::optional<double> bandwidth_gbs(uint64_t bytes, uint64_t cycles, double clock_hz) {
    if(!std::isfinite(clock_hz) || clock_hz <= 0)
        throw std::invalid_argument("M1 metrics require a positive finite core clock");
    if(!cycles) return std::nullopt;
    const double value = double(bytes) / double(cycles) * (clock_hz / 1e9);
    if(!std::isfinite(value)) throw std::overflow_error("M1 metric bandwidth overflow");
    return value;
}

inline void write_counts(std::ostream& out, const Counts& counts) {
    out << '{';
    for(std::size_t i = 0; i < CounterCount; ++i) {
        if(i) out << ',';
        out << '"' << names[i] << "\":" << counts[i];
    }
    out << '}';
}

inline void write_optional(std::ostream& out, std::optional<double> value) {
    if(value) out << *value;
    else out << "null";
}

class Ledger {
    struct Interval { std::string label; uint32_t index; Counts counts; };
    Counts last_{};
    Counts interval_totals_{};
    std::vector<Interval> intervals_;
public:
    void record(const char* label, uint32_t index, const Counts& now) {
        const auto delta = difference(now, last_);
        interval_totals_ = sum(interval_totals_, delta);
        intervals_.push_back({label, index, delta});
        last_ = now;
    }

    Counts tail(const Counts& total) const {
        const auto remainder = difference(total, last_);
        if(sum(interval_totals_, remainder) != total)
            throw std::runtime_error("M1 interval/tail reconciliation failed");
        return remainder;
    }

    void write_json(std::ostream& out, const char* mode, bool issue_tracking,
                    double clock_hz, const Counts& total) const {
        const auto remainder = tail(total);
        // Validate the clock even for an empty zero-cycle record.
        const auto read_gbs = bandwidth_gbs(total[DramReadBytes], total[Cycles], clock_hz);
        out << std::setprecision(17)
            << "{\"schema_version\":1,\"scope\":\"whole-simulation\",\"mode\":\"" << mode
            << "\",\"core_clock_hz\":" << clock_hz << ",\"issue_tracking\":" << (issue_tracking ? "true" : "false")
            << ",\"bandwidth_unit\":\"decimal-GB/s\",\"rate_time_scope\":\"whole-simulation\",\"intervals\":[";
        for(std::size_t i = 0; i < intervals_.size(); ++i) {
            if(i) out << ',';
            out << "{\"label\":\"" << intervals_[i].label << "\",\"index\":" << intervals_[i].index << ",\"counts\":";
            write_counts(out, intervals_[i].counts);
            out << '}';
        }
        out << "],\"interval_totals\":"; write_counts(out, interval_totals_);
        out << ",\"tail\":"; write_counts(out, remainder);
        out << ",\"totals\":"; write_counts(out, total);
        out << ",\"derived\":{\"l1_hit_rate\":";
        write_optional(out, hit_rate(total[L1Hits], total[L1HalfMisses], total[L1Misses]));
        out << ",\"l2_hit_rate\":";
        write_optional(out, hit_rate(total[L2Hits], total[L2HalfMisses], total[L2Misses]));
        out << ",\"dram_read_GBps\":"; write_optional(out, read_gbs);
        out << ",\"dram_write_GBps\":";
        write_optional(out, bandwidth_gbs(total[DramWriteBytes], total[Cycles], clock_hz));
        out << ",\"dram_total_GBps\":";
        write_optional(out, bandwidth_gbs(checked_add(total[DramReadBytes], total[DramWriteBytes]), total[Cycles], clock_hz));
        out << "}}";
    }
};
} // namespace M1Metrics
