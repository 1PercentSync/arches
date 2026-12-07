#pragma once
#include <cstdint>

enum class ParallelSplit : uint32_t
{
	ByTM,
	ByThread
};

enum class ParallelIssueRole : uint32_t
{
	Inactive = 0,
	PT = 1,
	Secondary = 2
};

struct ParallelWorker
{
	bool is_pt;
	uint32_t rank;
};

struct ParallelWork
{
	uint32_t first;
	uint32_t stride;
};

// Preconditions: units >= 2 and 1 <= requested_percent <= 99.
// Keep planning and simulation on the same integer allocation rule.
constexpr uint32_t parallel_pt_units(uint32_t units, uint32_t requested_percent)
{
    const uint32_t rounded = static_cast<uint32_t>(
        (uint64_t(units) * requested_percent + 50u) / 100u);
    return rounded < 1u ? 1u : (rounded >= units ? units - 1u : rounded);
}

//Host and kernel use the same layout. pt_units counts either TMs or thread slots per TP.
struct ParallelLayout
{
	uint32_t num_tms;
	uint32_t tps_per_tm;
	uint32_t threads_per_tp;
	ParallelSplit split;
	uint32_t pt_units;

	uint32_t worker_count() const
	{
		return num_tms * tps_per_tm * threads_per_tp;
	}

	uint32_t pt_worker_count() const
	{
		if(split == ParallelSplit::ByTM) return pt_units * tps_per_tm * threads_per_tp;
		return num_tms * tps_per_tm * pt_units;
	}

	uint32_t secondary_worker_count() const
	{
		return worker_count() - pt_worker_count();
	}

	uint32_t thread_index(uint32_t tm, uint32_t tp, uint32_t slot) const
	{
		return (tm * tps_per_tm + tp) * threads_per_tp + slot;
	}

	ParallelWork work(const ParallelWorker& worker) const
	{
		if(worker.is_pt) return {worker.rank, pt_worker_count()};

		//Spread work items across secondary-group TMs before moving to the next lane within a TM.
		const uint32_t secondary_tms = split == ParallelSplit::ByTM ? num_tms - pt_units : num_tms;
		const uint32_t secondary_workers = secondary_worker_count();
		const uint32_t workers_per_tm = secondary_workers / secondary_tms;
		const uint32_t tm = worker.rank / workers_per_tm;
		const uint32_t lane = worker.rank % workers_per_tm;
		return {lane * secondary_tms + tm, secondary_workers};
	}

	ParallelWorker worker(uint32_t tm, uint32_t tp, uint32_t slot) const
	{
		if(split == ParallelSplit::ByTM)
		{
			const bool is_pt = tm < pt_units;
			const uint32_t local_tm = is_pt ? tm : tm - pt_units;
			return {is_pt, thread_index(local_tm, tp, slot)};
		}

		//The integer quotient counts PT slots before this slot. Its increase marks a PT slot.
		const uint32_t pt_before = slot * pt_units / threads_per_tp;
		const bool is_pt = (slot + 1) * pt_units / threads_per_tp != pt_before;
		const uint32_t tp_index = tm * tps_per_tm + tp;
		if(is_pt) return {true, tp_index * pt_units + pt_before};
		return {false, tp_index * (threads_per_tp - pt_units) + slot - pt_before};
	}
};
