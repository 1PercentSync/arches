#pragma once
#include "stdafx.hpp"

#include "unit-base.hpp"
#include "unit-memory-base.hpp"
#include "unit-atomic-reg-file.hpp"
#include "unit-denoiser-barrier.hpp"
#include "util/bit-manipulation.hpp"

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
//  A barrier only completes when all `num_tps * num_threads` threads of every TM arrive, so a
//  kernel that uses it must keep every thread alive until after its last barrier. The barrier does
//  not invalidate caches: data written before it is in DRAM afterwards, but a cache line that was
//  read before the write still holds the old value.
class UnitThreadScheduler : public UnitMemoryBase
{
public:
	const static paddr_t FCHTHRD_ADDRESS = 0x0;
	const static paddr_t BARRIER_ADDRESS = 0x4;
    const static paddr_t GROUP_ADDRESS = 0x8;

	//Atomic register file layout
	const static uint REG_WORK = 0;         //next work index
	const static uint REG_BARRIER_COUNT = 1; //TMs arrived at the current barrier
	const static uint REG_BARRIER_GEN = 2;   //barriers completed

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
    UnitDenoiserBarrier* _group=nullptr;
    uint _group_expected=0, _group_value=0, _group_released_count=0;
    bool _group_sent=false, _group_releasing=false;
    std::vector<MemoryRequest> _group_waiters;
    std::vector<bool> _group_released;

public:
	struct Log
	{
		uint64_t barriers{0};
		uint64_t barrier_wait_cycles{0}; //cycles from the first local arrival to release, summed over barriers
		void reset() { barriers = 0; barrier_wait_cycles = 0; }
	}
	log;

private:
	cycles_t _barrier_first_arrival{0};

public:
	UnitThreadScheduler(uint num_tp, uint num_threads, uint num_tms, uint tm_index, UnitAtomicRegfile* atomic_regs, uint block_size) : UnitMemoryBase(),
		_block_size(block_size), _request_network(num_tp, 1), _return_network(num_tp), _num_tp(num_tp), _num_tms(num_tms), _tm_index(tm_index), _atomic_regs(atomic_regs),
		_barrier_expected(num_tp * num_threads)
	{
		_current_offset = _block_size;
		_barrier_waiters.reserve(_barrier_expected);
	}

    void configure_group(UnitDenoiserBarrier* group, uint local_workers)
    { _group=group; _group_expected=local_workers; }

	void clock_rise() override
	{
		_request_network.clock();
        if(_group_sent && !_group_releasing && _group->return_port_read_valid(_tm_index))
        {
            _group_value=_group->read_return(_tm_index).data_u32;
            _group_releasing=true;
            _group_released.assign(_group_waiters.size(),false);
            _group_released_count=0;
        }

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
		else if(!_group_releasing && _barrier_state != BarrierState::RELEASE && _request_network.is_read_valid(0) && !_current_request_valid)
		{
			MemoryRequest request = _request_network.read(0);
			if(request.type == MemoryRequest::Type::BARRIER && request.paddr==GROUP_ADDRESS)
            {
                _assert(_group && _group_expected && !_group_sent);
                _group_waiters.push_back(request);
            }
            else if(request.type == MemoryRequest::Type::BARRIER)
			{
				_assert(request.paddr == BARRIER_ADDRESS);
				if(_barrier_waiters.empty()) _barrier_first_arrival = simulator->current_cycle;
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
        if(_group && _group_expected && !_group_sent && _group_waiters.size()==_group_expected &&
           _group->request_port_write_valid(_tm_index))
        {
            MemoryRequest req;
            req.type=MemoryRequest::Type::BARRIER; req.paddr=GROUP_ADDRESS;
            req.size=4; req.port=_tm_index;
            _group->write_request(req); _group_sent=true;
        }
        if(_group_releasing)
        {
            for(uint i=0;i<_group_waiters.size();++i)
                if(!_group_released[i] && _return_network.is_write_valid(_group_waiters[i].port))
                {
                    MemoryReturn ret(_group_waiters[i],&_group_value);
                    _return_network.write(ret,ret.port);
                    _group_released[i]=true; ++_group_released_count;
                }
            if(_group_released_count==_group_waiters.size())
            {
                _group_waiters.clear(); _group_released.clear();
                _group_sent=false; _group_releasing=false;
            }
        }
		if(!_atomic_pending)
		{
			if(_barrier_state != BarrierState::IDLE || _barrier_waiters.size() >= _barrier_expected)
				_barrier_step();
			else if(_current_request_valid)
				_serve_fchthrd();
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
			_barrier_state = (value == _num_tms - 1) ? BarrierState::DRAIN : BarrierState::POLL_GEN;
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
			_barrier_state = BarrierState::READ_GEN;
			[[fallthrough]];

		case BarrierState::READ_GEN:
			_send_atomic(MemoryRequest::Type::LOAD, REG_BARRIER_GEN, 0);
			break;

		case BarrierState::ARRIVE:
			_send_atomic(MemoryRequest::Type::AMO_ADD, REG_BARRIER_COUNT, 1);
			break;

		case BarrierState::DRAIN:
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
			if(_send_atomic(MemoryRequest::Type::STORE, REG_BARRIER_COUNT, 0)) _barrier_state = BarrierState::RESET_WORK;
			break;

		case BarrierState::RESET_WORK:
			if(_send_atomic(MemoryRequest::Type::STORE, REG_WORK, 0)) _barrier_state = BarrierState::BUMP_GEN;
			break;

		case BarrierState::BUMP_GEN:
			_send_atomic(MemoryRequest::Type::AMO_ADD, REG_BARRIER_GEN, 1);
			break;

		case BarrierState::POLL_GEN:
			_send_atomic(MemoryRequest::Type::LOAD, REG_BARRIER_GEN, 0);
			break;

		case BarrierState::RELEASE:
		{
			if(_barrier_released.empty())
			{
				_barrier_released.assign(_barrier_waiters.size(), false);
				_barrier_num_released = 0;
				_current_offset = _block_size; //drop the cached work block: the index was reset
			}

			uint32_t generation = _barrier_gen + 1;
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
				log.barriers++;
				log.barrier_wait_cycles += simulator->current_cycle - _barrier_first_arrival;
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
