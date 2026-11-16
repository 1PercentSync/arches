#pragma once
#include "stdafx.hpp"

namespace Arches {

namespace Units
{
	class UnitBase;
}

class Simulator
{
private:
	struct UnitGroup
	{
		uint start;
		uint end;

		UnitGroup() = default;
		UnitGroup(uint start, uint end) : start(start), end(end) {}
	};

	std::vector<UnitGroup> _unit_groups;
	std::vector<Units::UnitBase*> _units;

public:
	std::atomic_uint units_executing{0};
	//Stores are fire-and-forget: the issuing TP may halt while the store is still queued in a cache or the crossbar,
	//none of which count as executing. Track them separately so the simulation does not end before they reach DRAM.
	std::atomic_uint stores_in_flight{0};
	cycles_t current_cycle{0};
    std::function<cycles_t(uint32_t)> barrier_observer;
    std::atomic_uint boundary_request{0}, boundary_done{0};
    uint32_t boundary_active{0};
    cycles_t boundary_ready_cycle{0};
    void service_barrier_observer();
    std::atomic_uint denoiser_stores_in_flight{0};
    std::vector<std::pair<uint64_t,uint64_t>> denoiser_write_ranges, denoiser_read_ranges;
    std::vector<std::pair<uint64_t,uint64_t>> rr_scalar_uncached_ranges;
    bool parallel_enabled=false;
    uint64_t pt_framebuffer_address[2]{};
    uint32_t pt_framebuffer_pixels=0;
    std::unique_ptr<std::atomic_uint[]> pt_pixel_writes; //host-side validation only, no modeled memory traffic
    std::atomic_bool pt_issued{false}, den_issued{false};
    uint64_t pt_issue_cycles=0, den_issue_cycles=0, overlap_issue_cycles=0;
    std::function<cycles_t(uint32_t)> group_observer;
    std::atomic_uint group_request{0}, group_done{0};
    uint32_t group_active=0;
    cycles_t group_ready_cycle=0;
    static bool contains(const std::vector<std::pair<uint64_t,uint64_t>>& ranges, uint64_t addr)
    { for(const auto& r:ranges) if(addr>=r.first && addr<r.second) return true; return false; }
    void service_group_observer();

	Simulator() { _unit_groups.emplace_back(0u, 0u); }

	void register_unit(Units::UnitBase* unit);
	void new_unit_group();
	void execute(uint epsilon = 0, std::function<void()> interval_logger = nullptr);
};

}