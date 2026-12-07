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
	std::atomic_uint group_stores_in_flight[2]{{0}, {0}};
	cycles_t current_cycle{0};
	struct ParallelIssueCycles
	{
		cycles_t pt{}, secondary{}, overlap{};
	};
	bool track_parallel_issue{false};
	std::atomic_uint parallel_issue_mask{0};
	ParallelIssueCycles parallel_issue_cycles;
    //Memory a TP writes and the matrix unit then reads (M2.6b). TP stores here are acknowledged and drop stale
    //cache copies on their way to DRAM; a thread's mma waits for its own acknowledgements (UnitTP).
    std::vector<std::pair<uint64_t,uint64_t>> mma_ordered_ranges;
    static bool contains(const std::vector<std::pair<uint64_t,uint64_t>>& ranges, uint64_t addr)
    { for(const auto& r:ranges) if(addr>=r.first && addr<r.second) return true; return false; }

	Simulator() { _unit_groups.emplace_back(0u, 0u); }

	void register_unit(Units::UnitBase* unit);
	void new_unit_group();
	void execute(uint epsilon = 0, std::function<void()> interval_logger = nullptr);
};

}