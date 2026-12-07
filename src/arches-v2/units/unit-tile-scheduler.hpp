#pragma once
#include "stdafx.hpp"

#include "unit-base.hpp"
#include "unit-memory-base.hpp"
#include "unit-atomic-reg-file.hpp"
#include "util/bit-manipulation.hpp"
#include "scratchpad.hpp"

#include <array>
#include <deque>

namespace Arches {
namespace Units {

//Per-TM front end for the global atomic register file. Serves two kernel instructions:
//
//  fchthrd (address 0): hands out work indices. Blocks of `block_size` indices are claimed from
//  atomic register REG_WORK with one AMO_ADD and then handed to the TM's threads one per request.
//
//  barrier (address 4): parks the request until every hardware thread in the machine has issued
//  one, then returns to all of them. Arrivals are counted locally first, so the register file sees
//  one AMO_ADD per TM instead of one per thread. The last TM to arrive waits for every store still
//  in flight to reach DRAM, resets the arrival count and the work index, and bumps the generation
//  register; the other TMs poll the generation and release their threads when it changes. Because
//  the work index is reset, fchthrd() after a barrier starts again from 0, so a kernel can run
//  several work loops separated by barriers.
//
//  tm_barrier (address 12, M2.7c): the same local count, but released as soon as every thread of this TM
//  has arrived: no register file, no store drain, no work-index reset. The TP issues every barrier only
//  after the thread's scratchpad and fenced stores are acknowledged (UnitTP), so a released tm_barrier
//  orders the TM scratchpad between its threads. Its count is this TM's own and is not in log.barriers.
//
//  tm_named_barrier (address 16, M2.7e, after PTX bar.sync id, count): Scratchpad::NAMED_BARRIERS independent
//  barriers per TM. The request carries count << 4 | id; barrier id releases its waiters as soon as `count` of
//  them have arrived, without waiting for the TM's other threads. They have their own waiter lists, so a team can
//  go through named barriers while other threads of the TM are parked at barrier(), barrier_group or tm_barrier.
//  Every arrival of one round must carry the same count, between 1 and the TM's thread count, or the run aborts.
//
//  A barrier only completes when all `num_tps * num_threads` threads of every TM arrive, so a
//  kernel that uses it must keep every thread alive until after its last barrier. The barrier does
//  not invalidate caches: data written before it is in DRAM afterwards, but a cache line that was
//  read before the write still holds the old value.
class UnitThreadScheduler : public UnitMemoryBase
{
public:
	const static paddr_t FCHTHRD_ADDRESS = 0x0;
	const static paddr_t BARRIER_ADDRESS = 0x4;
	const static paddr_t GROUP_BARRIER_ADDRESS = 0x8;
	const static paddr_t TM_BARRIER_ADDRESS = 0xC;
	const static paddr_t NAMED_BARRIER_ADDRESS = 0x10;

	//Atomic register file layout
	const static uint REG_WORK = 0;                //next work index
	const static uint REG_BARRIER_COUNT = 1;       //TMs arrived at the current global barrier
	const static uint REG_BARRIER_GEN = 2;         //global barriers completed
	const static uint REG_GROUP_BARRIER_COUNT = 3; //TMs arrived at the current group barrier
	const static uint REG_GROUP_BARRIER_GEN = 4;   //group barriers completed

private:
	enum class BarrierState
	{
		IDLE,
		READ_GEN,    //load the generation we are entering
		ARRIVE,      //AMO_ADD the arrival count; the TM that sees num_tms - 1 is last
		DRAIN,       //last TM: wait for every in-flight store to land in DRAM
		RESET_COUNT, //last TM: arrival count = 0
		RESET_WORK,  //last TM: work index = 0
		BUMP_GEN,    //last TM: generation + 1
		POLL_GEN,    //other TMs: reload the generation until it moves
		RELEASE,     //return to every parked thread
	};

	UnitAtomicRegfile* _atomic_regs;

	Cascade<MemoryRequest> _request_network;
	FIFOArray<MemoryReturn> _return_network;

	bool _current_request_valid{false};
	MemoryRequest _current_request;

	bool _atomic_pending{false}; //one request to the register file outstanding (block fetch or barrier step)

	uint _num_tp;
	uint _num_tms;
	uint _group_tms;
	uint8_t _store_group;
	uint _tm_index;

	uint _block_size;
	uint _current_block;
	uint _current_offset;

	uint _barrier_expected;
	BarrierState _barrier_state{BarrierState::IDLE};
	std::vector<MemoryRequest> _barrier_waiters;
	std::vector<bool> _barrier_released;
	uint _barrier_num_released{0};
	uint32_t _barrier_gen{0};
	bool _boundary_requested{false};
	bool _barrier_is_group{false};
	bool _barrier_is_tm{false};      //the current waiters are at a tm_barrier
	uint32_t _tm_barrier_count{0};   //tm_barriers this TM has completed

	//M2.7e named TM barriers: one waiter list per id, and the returns of released rounds waiting for a free port
	struct NamedBarrier
	{
		uint32_t count{0};      //threads this round waits for (set by its first arrival)
		uint32_t completed{0};  //rounds this id has completed in this TM
		cycles_t first_arrival{0};
		std::vector<MemoryRequest> waiters;
	};
	std::array<NamedBarrier, Scratchpad::NAMED_BARRIERS> _named;
	std::deque<MemoryReturn> _named_returns;

public:
	struct Log
	{
		uint64_t barriers{0};
		uint64_t barrier_wait_cycles{0}; //cycles from the first local arrival to release, summed over barriers
		uint64_t tm_barriers{0}, tm_barrier_wait_cycles{0}; //the same for tm_barrier, kept apart
		uint64_t named_barriers{0}, named_barrier_wait_cycles{0}; //completed rounds of every named barrier id (M2.7e)
		void reset() { *this = Log(); }
	}
	log;

private:
	cycles_t _barrier_first_arrival{0};

public:
	UnitThreadScheduler(uint num_tp, uint num_threads, uint num_tms, uint tm_index, UnitAtomicRegfile* atomic_regs, uint block_size,
		uint group_tms = 0, uint8_t store_group = 0) : UnitMemoryBase(),
		_block_size(block_size), _request_network(num_tp, 1), _return_network(num_tp), _num_tp(num_tp), _num_tms(num_tms),
		_group_tms(group_tms ? group_tms : num_tms), _store_group(store_group), _tm_index(tm_index), _atomic_regs(atomic_regs),
		_barrier_expected(num_tp * num_threads)
	{
		_current_offset = _block_size;
		_barrier_waiters.reserve(_barrier_expected);
	}

	void clock_rise() override
	{
		_request_network.clock();

		if(_atomic_pending)
		{
			if(_atomic_regs->return_port_read_valid(_tm_index))
			{
				const MemoryReturn ret = _atomic_regs->read_return(_tm_index);
				_atomic_pending = false;
				_on_atomic_return(ret.data_u32);
			}
		}
		//Already released threads may enter the next generation immediately. Keep their
		//requests queued until the old waiter list has been completely released and cleared.
		else if(_barrier_state != BarrierState::RELEASE && _request_network.is_read_valid(0) && !_current_request_valid)
		{
			MemoryRequest request = _request_network.read(0);
			if(request.type == MemoryRequest::Type::BARRIER && request.paddr == NAMED_BARRIER_ADDRESS)
			{
				_arrive_named(request);
			}
			else if(request.type == MemoryRequest::Type::BARRIER)
			{
				_assert(request.paddr == BARRIER_ADDRESS || request.paddr == GROUP_BARRIER_ADDRESS || request.paddr == TM_BARRIER_ADDRESS);
				const bool is_group = (request.paddr == GROUP_BARRIER_ADDRESS);
				const bool is_tm = (request.paddr == TM_BARRIER_ADDRESS);
				if(_barrier_waiters.empty())
				{
					_barrier_first_arrival = simulator->current_cycle;
					_barrier_is_group = is_group;
					_barrier_is_tm = is_tm;
				}
				else if(_barrier_is_group != is_group || _barrier_is_tm != is_tm)
				{
					printf("Thread scheduler %u: threads of one TM reached different kinds of barrier (tm_barrier, barrier, barrier_group)\n", _tm_index);
					std::abort();
				}
				_barrier_waiters.push_back(request);
			}
			else
			{
				_current_request = request;
				_current_request_valid = true;
			}
		}
	}

	void clock_fall() override
	{
		if(!_atomic_pending)
		{
			if(_barrier_state != BarrierState::IDLE || _barrier_waiters.size() >= _barrier_expected)
				_barrier_step();
			else if(_current_request_valid)
				_serve_fchthrd();
		}

		//Released named-barrier rounds: each waiter's return goes out as soon as its port has room.
		for(auto it = _named_returns.begin(); it != _named_returns.end();)
		{
			if(_return_network.is_write_valid(it->port))
			{
				_return_network.write(*it, it->port);
				it = _named_returns.erase(it);
			}
			else ++it;
		}

		_return_network.clock();
	}

	bool request_port_write_valid(uint port_index) override
	{
		return _request_network.is_write_valid(port_index);
	}

	void write_request(const MemoryRequest& request) override
	{
		_request_network.write(request, request.port);
	}

	bool return_port_read_valid(uint port_index) override
	{
		return _return_network.is_read_valid(port_index);
	}

	const MemoryReturn& peek_return(uint port_index) override
	{
		return _return_network.peek(port_index);
	}

	const MemoryReturn read_return(uint port_index) override
	{
		return _return_network.read(port_index);
	}

private:
	//M2.7e: one arrival at a named TM barrier. The round's last arrival releases all of its waiters at once.
	void _arrive_named(const MemoryRequest& request)
	{
		const uint32_t id = request.data_u32 & 15u, count = request.data_u32 >> 4;
		if(count == 0 || count > _barrier_expected)
		{
			printf("Thread scheduler %u: tm_named_barrier %u with count %u (this TM has %u threads)\n", _tm_index, id, count, _barrier_expected);
			std::abort();
		}
		NamedBarrier& b = _named[id];
		if(b.waiters.empty())
		{
			b.count = count;
			b.first_arrival = simulator->current_cycle;
		}
		else if(b.count != count)
		{
			printf("Thread scheduler %u: tm_named_barrier %u with count %u, but this round started with %u\n", _tm_index, id, count, b.count);
			std::abort();
		}
		b.waiters.push_back(request);
		if(b.waiters.size() < b.count) return;
		++b.completed;
		for(const MemoryRequest& w : b.waiters) _named_returns.push_back(MemoryReturn(w, &b.completed));
		b.waiters.clear();
		log.named_barriers++;
		log.named_barrier_wait_cycles += simulator->current_cycle - b.first_arrival;
	}

	//Issue one request to the register file. Returns false if the port is busy this cycle.
	bool _send_atomic(MemoryRequest::Type type, uint reg, uint32_t value)
	{
		if(!_atomic_regs->request_port_write_valid(_tm_index)) return false;

		MemoryRequest request;
		request.type = type;
		request.size = sizeof(uint32_t);
		request.port = _tm_index;
		request.paddr = reg * sizeof(uint32_t);
		request.data_u32 = value;
		_atomic_regs->write_request(request);

		_atomic_pending = type != MemoryRequest::Type::STORE; //stores are not acknowledged
		return true;
	}

	void _on_atomic_return(uint32_t value)
	{
		switch(_barrier_state)
		{
		case BarrierState::IDLE: //block fetch for fchthrd
			_current_block = value;
			_current_offset = 0;
			break;

		case BarrierState::READ_GEN:
			_barrier_gen = value;
			_barrier_state = BarrierState::ARRIVE;
			break;

		case BarrierState::ARRIVE:
			_barrier_state = (value == (_barrier_is_group ? _group_tms : _num_tms) - 1) ? BarrierState::DRAIN : BarrierState::POLL_GEN;
			break;

		case BarrierState::BUMP_GEN:
			_barrier_state = BarrierState::RELEASE;
			break;

		case BarrierState::POLL_GEN:
			if(value != _barrier_gen) _barrier_state = BarrierState::RELEASE;
			break;

		default:
			_assert(false);
		}
	}

	void _serve_fchthrd()
	{
		if(_current_offset == _block_size)
		{
			_send_atomic(MemoryRequest::Type::AMO_ADD, REG_WORK, _block_size);
		}
		else if(_return_network.is_write_valid(_current_request.port))
		{
			uint32_t index = _current_block + _current_offset;
			MemoryReturn ret(_current_request, &index);
			_return_network.write(ret, ret.port);

			_current_offset++;
			_current_request_valid = false;
		}
	}

	void _barrier_step()
	{
		switch(_barrier_state)
		{
		case BarrierState::IDLE:
			_assert(_barrier_waiters.size() == _barrier_expected);
			if(_barrier_is_tm)
			{
				//Every thread of this TM has arrived: nothing else to wait for.
				++_tm_barrier_count;
				_barrier_state = BarrierState::RELEASE;
				break;
			}
			_barrier_state = BarrierState::READ_GEN;
			[[fallthrough]];

		case BarrierState::READ_GEN:
			_send_atomic(MemoryRequest::Type::LOAD, _barrier_is_group ? REG_GROUP_BARRIER_GEN : REG_BARRIER_GEN, 0);
			break;

		case BarrierState::ARRIVE:
			_send_atomic(MemoryRequest::Type::AMO_ADD, _barrier_is_group ? REG_GROUP_BARRIER_COUNT : REG_BARRIER_COUNT, 1);
			break;

		case BarrierState::DRAIN:
			if(_barrier_is_group)
			{
				if(simulator->group_stores_in_flight[_store_group] != 0) break;
				_barrier_state = BarrierState::RESET_COUNT;
				break;
			}
			//Every thread in the machine is parked, so nothing new can be issued and this only decreases.
			if(simulator->stores_in_flight != 0) break;
			if(!simulator->barrier_observer) _barrier_state = BarrierState::RESET_COUNT;
			else if(!_boundary_requested)
			{
				_boundary_requested = true;
				simulator->boundary_request.store(_barrier_gen + 1);
			}
			else if(simulator->boundary_done.load() == _barrier_gen + 1)
			{
				_boundary_requested = false;
				_barrier_state = BarrierState::RESET_COUNT;
			}
			break;

		case BarrierState::RESET_COUNT:
			if(_send_atomic(MemoryRequest::Type::STORE, _barrier_is_group ? REG_GROUP_BARRIER_COUNT : REG_BARRIER_COUNT, 0))
				_barrier_state = _barrier_is_group ? BarrierState::BUMP_GEN : BarrierState::RESET_WORK;
			break;

		case BarrierState::RESET_WORK:
			if(_send_atomic(MemoryRequest::Type::STORE, REG_WORK, 0)) _barrier_state = BarrierState::BUMP_GEN;
			break;

		case BarrierState::BUMP_GEN:
			_send_atomic(MemoryRequest::Type::AMO_ADD, _barrier_is_group ? REG_GROUP_BARRIER_GEN : REG_BARRIER_GEN, 1);
			break;

		case BarrierState::POLL_GEN:
			_send_atomic(MemoryRequest::Type::LOAD, _barrier_is_group ? REG_GROUP_BARRIER_GEN : REG_BARRIER_GEN, 0);
			break;

		case BarrierState::RELEASE:
		{
			if(_barrier_released.empty())
			{
				_barrier_released.assign(_barrier_waiters.size(), false);
				_barrier_num_released = 0;
				if(!_barrier_is_group && !_barrier_is_tm) _current_offset = _block_size; //drop the cached work block: the index was reset
			}

			uint32_t generation = _barrier_is_tm ? _tm_barrier_count : _barrier_gen + 1;
			for(uint i = 0; i < _barrier_waiters.size(); ++i)
			{
				if(_barrier_released[i] || !_return_network.is_write_valid(_barrier_waiters[i].port)) continue;
				MemoryReturn ret(_barrier_waiters[i], &generation);
				_return_network.write(ret, ret.port);
				_barrier_released[i] = true;
				_barrier_num_released++;
			}

			if(_barrier_num_released == _barrier_waiters.size())
			{
				if(_barrier_is_tm)
				{
					log.tm_barriers++;
					log.tm_barrier_wait_cycles += simulator->current_cycle - _barrier_first_arrival;
				}
				else
				{
					log.barriers++;
					log.barrier_wait_cycles += simulator->current_cycle - _barrier_first_arrival;
				}
				_barrier_waiters.clear();
				_barrier_released.clear();
				_barrier_state = BarrierState::IDLE;
			}
			break;
		}
		}
	}
};

}
}
