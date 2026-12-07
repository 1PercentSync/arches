#include "unit-tp.hpp"
#include "mma-desc.hpp"
#include "scratchpad.hpp"

#include <cstdlib>

namespace Arches {
namespace Units {

//#define ENABLE_TP_DEBUG_PRINTS (_tp_index == 4 && _tm_index == 22 && this->simulator->current_cycle > 0)
//#define ENABLE_TP_DEBUG_PRINTS (unit_id == 0x00000000000014a4 && thread_id == 0)
#define TP_PRINT_STALL_CYCLES (true)

#ifndef ENABLE_TP_DEBUG_PRINTS 
#define ENABLE_TP_DEBUG_PRINTS (false)
#endif

UnitTP::UnitTP(const Configuration& config) :
	_unit_table(*config.unit_table), 
	_unique_mems(*config.unique_mems), 
	_unique_sfus(*config.unique_sfus), 
	_cheat_memory(config.cheat_memory),
	_num_threads(config.num_threads), 
	_thread_exec_arbiter(config.num_threads),
	_thread_data(config.num_threads),
	_stack_mask(generate_nbit_mask(log2i(config.stack_size))),
	_tp_index(config.tp_index),
	_tm_index(config.tm_index),
	_num_tps_per_i_cache(config.num_tps_per_i_cache),
	_mma_descriptor_check(config.mma_descriptor_check),
	_mma_store_fence(config.mma_store_fence),
	_scratchpad(config.scratchpad),
	_scratch_bytes(config.scratch_bytes),
	_store_group(config.store_group),
	log()
{
	for(uint i = 0; i < _thread_data.size(); i++)
	{
		ThreadData& thread = _thread_data[i];
		thread.stack_mem.resize(config.stack_size);
	}
}

void UnitTP::reset()
{
	log.reset();

	_num_halted_threads = 0;
	_last_thread_id = 0;

	for(uint i = 0; i < _thread_data.size(); i++)
	{
		ThreadData& thread = _thread_data[i];
		thread.int_regs.zero.u64 = 0ull;
		thread.int_regs.ra.u64 = 0ull;
		thread.int_regs.sp.u64 = 0ull;
		thread.instr.data = 0;
		thread.i_buffer.paddr = 0;
		thread.halted = false;
		thread.barrier_waiting = false;
		thread.stores_awaiting_ack = 0;
		thread.parallel_issue_role = ParallelIssueRole::Inactive;

		for(uint i = 0; i < 32; ++i)
		{
			thread.int_regs_pending[i] = 0;
			thread.float_regs_pending[i] = 0;
		}

		thread.instr.data = reinterpret_cast<uint32_t*>(_cheat_memory)[thread.pc / 4];
		thread.instr_info = thread.instr.get_info();
		if(_check_dependancies(i) == 0)
			_thread_exec_arbiter.add(i);
	}

	simulator->units_executing++;
}

void UnitTP::set_entry_point(uint64_t entry_point)
{
	for(uint i = 0; i < _thread_data.size(); i++)
	{
		ThreadData& thread = _thread_data[i];
		thread.pc = entry_point;
		thread.instr.data = reinterpret_cast<uint32_t*>(_cheat_memory)[thread.pc / 4];
		thread.instr_info = thread.instr.get_info();
	}
}

void UnitTP::_clear_register_pending(uint thread_id, ISA::RISCV::DstReg dst)
{
	if(ENABLE_TP_DEBUG_PRINTS)
	{
		printf("%02d           \t                \tret \t%s       \t\n", thread_id, dst.mnemonic().c_str());
	}

	ThreadData& thread = _thread_data[thread_id];
	if (is_int(dst.type)) thread.int_regs_pending[dst.index] = 0;
	else                  thread.float_regs_pending[dst.index] = 0;

	if(!thread.halted && !thread.barrier_waiting && _check_dependancies(thread_id) == 0)
		 _thread_exec_arbiter.add(thread_id);
}

//A load or store at or above Scratchpad::BASE goes to the TM scratchpad (M2.7b). Only plain loads and stores:
//custom requests carry other meanings in vaddr (an mma carries its A address). The cheap register test first,
//so ordinary accesses never build a request here; rs1 + imm can reach 2 KiB below the base register.
bool UnitTP::_is_scratch_access(const ThreadData& thread) const
{
	const auto type = thread.instr_info.instr_type;
	if(type != ISA::RISCV::InstrType::LOAD && type != ISA::RISCV::InstrType::STORE) return false;
	const uint64_t base = thread.int_regs.registers[thread.instr.rs1].u64;
	if(base + 2048 < Scratchpad::BASE || base >= (~0x0ull << 20)) return false;
	ISA::RISCV::ExecutionItem item = {thread.pc, const_cast<ISA::RISCV::IntegerRegisterFile*>(&thread.int_regs),
		const_cast<ISA::RISCV::FloatingPointRegisterFile*>(&thread.float_regs), _tm_index, _tp_index, 0};
	const MemoryRequest req = thread.instr_info.generate_request(item, thread.instr);
	return req.vaddr >= Scratchpad::BASE && req.vaddr < (~0x0ull << 20);
}

void UnitTP::_process_load_return(const MemoryReturn& ret)
{
	BitStack58 dst = ret.dst;
	uint ret_thread_id = dst.pop(4);
	ThreadData& ret_thread = _thread_data[ret_thread_id];
	//Acknowledgement of a store into mma_ordered_ranges (M2.6b): no data, no register; it may release an mma.
	//Its dst holds only the thread (a store has no destination register), so it is handled before the register
	//is popped. Only write_ack marks it: traceray and sample2d are STORE-type requests too, and return results.
	if(ret.type == MemoryRequest::Type::STORE && ret.flags.write_ack)
	{
		if(ret_thread.stores_awaiting_ack == 0)
		{
			printf("UnitTP %u.%u: store acknowledgement for thread %u without an outstanding store (paddr 0x%llx, size %u)\n",
				_tm_index, _tp_index, ret_thread_id, (unsigned long long)ret.paddr, (uint)ret.size);
			std::abort();
		}
		ret_thread.stores_awaiting_ack--;
		return;
	}
	ISA::RISCV::DstReg dst_reg(dst.pop(9));
	if(ret.type == MemoryRequest::Type::BARRIER)
	{
		_assert(ret_thread.barrier_waiting);
		ret_thread.barrier_waiting = false;
	}
	for(uint offset = 0, i = 0; offset < ret.size; ++i)
	{
		//x0 is architecturally constant, including asynchronous and barrier returns.
		if(!is_int(dst_reg.type) || dst_reg.index != 0)
			write_register(&ret_thread.int_regs, &ret_thread.float_regs, dst_reg, ret.data + offset);
		_clear_register_pending(ret_thread_id, dst_reg);
		offset += size(dst_reg.type);
		dst_reg.index++;
	}
}

uint8_t UnitTP::_check_dependancies(uint thread_id)
{
	ThreadData& thread = _thread_data[thread_id];

	const ISA::RISCV::Instruction& instr = thread.instr;
	const ISA::RISCV::InstructionInfo& instr_info = thread.instr_info;

	//A barrier cannot arrive ahead of an older asynchronous load/SFU result.
	if(instr_info.instr_type == ISA::RISCV::InstrType::CUSTOM5 && instr_info.encoding == ISA::RISCV::Encoding::U)
	{
		for(uint i = 1; i < 32; ++i)
			if(thread.int_regs_pending[i]) return thread.int_regs_pending[i];
		for(uint i = 0; i < 32; ++i)
			if(thread.float_regs_pending[i]) return thread.float_regs_pending[i];
	}

	//mma reads its descriptor from six consecutive integer registers starting at rs1 (include/mma-desc.hpp).
	//The I-type case below only checks rs1, so wait here until none of the six is pending.
	if(_mma_descriptor_check && instr_info.instr_type == ISA::RISCV::InstrType::CUSTOM8)
	{
		for(uint i = instr.rs1; i < instr.rs1 + MMADesc::REGISTERS && i < 32; ++i)
			if(thread.int_regs_pending[i]) return thread.int_regs_pending[i];
	}

	uint8_t* dst_pending = instr_info.dst_reg_type == ISA::RISCV::RegFile::INT ? thread.int_regs_pending : thread.float_regs_pending;
	uint8_t* src_pending = instr_info.src_reg_type == ISA::RISCV::RegFile::INT ? thread.int_regs_pending : thread.float_regs_pending;

	switch (thread.instr_info.encoding)
	{
	case ISA::RISCV::Encoding::R:
		if (dst_pending[instr.rd]) return dst_pending[instr.rd];
		if (src_pending[instr.rs1]) return src_pending[instr.rs1];
		if (src_pending[instr.rs2]) return src_pending[instr.rs2];
		break;

	case ISA::RISCV::Encoding::R4:
		if (dst_pending[instr.rd]) return dst_pending[instr.rd];
		if (src_pending[instr.rs1]) return src_pending[instr.rs1];
		if (src_pending[instr.rs2]) return src_pending[instr.rs2];
		if (src_pending[instr.rs3]) return src_pending[instr.rs3];
		break;

	case ISA::RISCV::Encoding::I:
		if (dst_pending[instr.rd]) return dst_pending[instr.rd];
		if (src_pending[instr.rs1]) return src_pending[instr.rs1];
		break;

	case ISA::RISCV::Encoding::S:
		if (dst_pending[instr.rs2]) return dst_pending[instr.rs2];
		if (src_pending[instr.rs1]) return src_pending[instr.rs1];
		break;

	case ISA::RISCV::Encoding::B:
		if (src_pending[instr.rs1]) return src_pending[instr.rs1];
		if (src_pending[instr.rs2]) return src_pending[instr.rs2];
		break;

	case ISA::RISCV::Encoding::U:
		if (dst_pending[instr.rd]) return dst_pending[instr.rd];
		break;

	case ISA::RISCV::Encoding::J:
		if (dst_pending[instr.rd]) return dst_pending[instr.rd];
		break;
	}

	thread.int_regs_pending[0] = 0;
	return 0;
}

void UnitTP::_set_dependancies(uint thread_id)
{
	ThreadData& thread = _thread_data[thread_id];
	const ISA::RISCV::Instruction& instr = thread.instr;
	const ISA::RISCV::InstructionInfo& instr_info = thread.instr_info;

	uint8_t* dst_pending = instr_info.dst_reg_type == ISA::RISCV::RegFile::INT ? thread.int_regs_pending : thread.float_regs_pending;
	if ((instr_info.encoding == ISA::RISCV::Encoding::B) || (instr_info.encoding == ISA::RISCV::Encoding::S)) return;
	dst_pending[instr.rd] = (uint8_t)instr_info.instr_type;
}

void UnitTP::_log_instruction_issue(uint thread_id)
{
	ThreadData& thread = _thread_data[thread_id];
	log.log_instruction_issue(thread.instr_info.instr_type, thread.pc);

#if 1
	if (ENABLE_TP_DEBUG_PRINTS)
	{
		printf("%02d  %05I64x: \t%08x          \t", thread_id, thread.pc, thread.instr.data);
		thread.instr_info.print_instr(thread.instr);
		printf("\n");
	}
#endif
}

bool UnitTP::_decode(uint thread_id)
{
	DecodePhase phase;
	ISA::RISCV::InstrType type;
	return _decode(thread_id, type, phase);
}

bool UnitTP::_decode(uint thread_id, ISA::RISCV::InstrType& stalling_instr_type, DecodePhase& phase)
{
	ThreadData& thread = _thread_data[thread_id];

	if(thread.barrier_waiting)
	{
		phase = DecodePhase::DATA_HAZARD;
		stalling_instr_type = ISA::RISCV::InstrType::CUSTOM5;
		return false;
	}

	//Check for data hazards
	ISA::RISCV::InstrType type = (ISA::RISCV::InstrType)_check_dependancies(thread_id);
	if(type != ISA::RISCV::InstrType::NA)
	{
		phase = DecodePhase::DATA_HAZARD;
		stalling_instr_type = (ISA::RISCV::InstrType)type;
		return false;
	}

    // Conservative scalar-workspace ordering. This is a functional backend,
    // not the future matrix/scratch performance model. All stores drain before
    // an uncached workspace load can observe a preceding result.
    if(thread.instr_info.instr_type==ISA::RISCV::InstrType::LOAD && simulator->stores_in_flight.load()!=0 && !simulator->rr_scalar_uncached_ranges.empty()) {
        ISA::RISCV::ExecutionItem item={thread.pc,&thread.int_regs,&thread.float_regs,_tm_index,_tp_index,thread_id};
        auto req=thread.instr_info.generate_request(item,thread.instr);
        if(Simulator::contains(simulator->rr_scalar_uncached_ranges,req.vaddr)){
            phase=DecodePhase::DATA_HAZARD;stalling_instr_type=ISA::RISCV::InstrType::LOAD;return false;
        }
    }
	//M2.6b store fence: the matrix unit must see this thread's earlier stores into mma_ordered_ranges, so an mma
	//waits until DRAM has acknowledged all of them. The thread stays in the arbiter and retries, like the
	//workspace-load stall above; the stall is charged to STORE, not to CUSTOM8 (that counts status waits).
	if(thread.instr_info.instr_type == ISA::RISCV::InstrType::CUSTOM8 && thread.stores_awaiting_ack != 0)
	{
		phase = DecodePhase::DATA_HAZARD;
		stalling_instr_type = ISA::RISCV::InstrType::STORE;
		return false;
	}

	//check for pipline hazards
	if(_unit_table[(uint)thread.instr_info.instr_type])
	{
		if(thread.instr_info.exec_type == ISA::RISCV::ExecType::EXECUTABLE)
		{
			//check for pipline hazard
			UnitSFU* sfu = (UnitSFU*)_unit_table[(uint)thread.instr_info.instr_type];
			if(!sfu->request_port_write_valid(_tp_index))
			{
				phase = DecodePhase::PIPLINE_HAZARD;
				stalling_instr_type = thread.instr_info.instr_type;
				return false;
			}
		}
		else if(thread.instr_info.exec_type == ISA::RISCV::ExecType::MEMORY)
		{
			//U-type custom requests (fchthrd, barrier) carry no base register: the rs1 bits are part of
			//the immediate, so they always go to a unit. mma always goes to its unit too: a bad address in
			//its descriptor is answered with a status, not treated as a stack access. Everything else may
			//target the thread stack.
			bool to_unit = thread.instr_info.encoding == ISA::RISCV::Encoding::U || thread.instr_info.instr_type == ISA::RISCV::InstrType::CUSTOM8 || thread.int_regs.registers[thread.instr.rs1].u64 < (~0x0ull << 20);
			if(to_unit)
			{
				//check for pipline hazard; scratchpad accesses wait for the scratchpad's port, not the L1's
				UnitMemoryBase* mem = _is_scratch_access(thread) && _scratchpad ? _scratchpad : (UnitMemoryBase*)_unit_table[(uint)thread.instr_info.instr_type];
				if(!mem->request_port_write_valid(_tp_index))
				{
					phase = DecodePhase::PIPLINE_HAZARD;
					stalling_instr_type = thread.instr_info.instr_type;
					return false;
				}
			}
		}
	}

	//no hazards found
	return true;
}

void UnitTP::clock_rise()
{
	for (auto& unit : _unique_mems)
	{
		if (!unit->return_port_read_valid(_tp_index)) continue;
		const MemoryReturn ret = unit->read_return(_tp_index);
		_process_load_return(ret);
	}

	for (auto& unit : _unique_sfus)
	{
		if (!unit->return_port_read_valid(_tp_index)) continue;
		SFURequest ret = unit->read_return(_tp_index);
		uint thread_id = ret.dst.pop(4);
		ISA::RISCV::DstReg dst_reg(ret.dst.pop(9));
		_clear_register_pending(thread_id, dst_reg);
	}
}

void UnitTP::clock_fall()
{
	uint thread_id = _thread_exec_arbiter.get_index();
	if(thread_id == ~0u)
	{
		//No thread can issue this cycle. Charge the stall to the thread that ran last, unless it has halted:
		//re-running a halted thread would count it as halted again every cycle and release the TP while other
		//threads are still waiting on memory. Fall back to any live thread instead, or do nothing if none remain.
		thread_id = _last_thread_id;
		if(_thread_data[thread_id].halted)
		{
			thread_id = ~0u;
			for(uint i = 0; i < _thread_data.size(); ++i)
				if(!_thread_data[i].halted) { thread_id = i; break; }
			if(thread_id == ~0u) return;
		}
	}
	ThreadData& thread = _thread_data[thread_id];

	DecodePhase stall_phase;
	ISA::RISCV::InstrType stall_type;
	if(!_decode(thread_id, stall_type, stall_phase))
	{
		//log stall
		if(stall_phase == DecodePhase::DATA_HAZARD)
		{
			log.log_data_stall(stall_type, thread.pc);
			//An mma held back by one of its descriptor registers (rs1..rs1+5), as opposed to its rd.
			if(thread.instr_info.instr_type == ISA::RISCV::InstrType::CUSTOM8)
				for(uint i = thread.instr.rs1; i < thread.instr.rs1 + MMADesc::REGISTERS && i < 32; ++i)
					if(i != 0 && thread.int_regs_pending[i]) { log.mma_descriptor_stalls++; break; }
			if(thread.instr_info.instr_type == ISA::RISCV::InstrType::CUSTOM8 && stall_type == ISA::RISCV::InstrType::STORE)
				log.mma_store_fence_stalls++;
		}
		else if(stall_phase == DecodePhase::PIPLINE_HAZARD)
		{
			log.log_resource_stall(stall_type, thread.pc);
		}

		if (ENABLE_TP_DEBUG_PRINTS && TP_PRINT_STALL_CYCLES)
		{
			printf("\033[31m%02d  %05I64x: \t%08x          \t", thread_id, thread.pc, thread.instr.data);
			thread.instr_info.print_instr(thread.instr);
			     if(stall_phase == DecodePhase::DATA_HAZARD)    printf("\t%s data hazard!",    ISA::RISCV::InstructionTypeNameDatabase::get_instance()[stall_type].c_str());
			else if(stall_phase == DecodePhase::PIPLINE_HAZARD) printf("\t%s pipline hazard!", ISA::RISCV::InstructionTypeNameDatabase::get_instance()[stall_type].c_str());
			printf("\033[0m\n");
		}

		if(_thread_exec_arbiter.num_pending() != 0)
		{
			_thread_exec_arbiter.remove(thread_id);
			_thread_exec_arbiter.add(thread_id);
		}

		return;
	}

	_log_instruction_issue(thread_id);
	if(simulator->track_parallel_issue)
	{
		if(thread.instr_info.instr_type == ISA::RISCV::InstrType::CUSTOM6)
		{
			thread.parallel_issue_role = static_cast<ParallelIssueRole>(thread.instr.i.imm_11_0);
		}
		else if(thread.parallel_issue_role != ParallelIssueRole::Inactive)
		{
			const auto role = static_cast<uint32_t>(thread.parallel_issue_role);
			auto& mask = simulator->parallel_issue_mask;
			if(!(mask.load(std::memory_order_relaxed) & role))
				mask.fetch_or(role, std::memory_order_relaxed);
		}
	}
	ISA::RISCV::ExecutionItem exec_item = {thread.pc, &thread.int_regs, &thread.float_regs, _tm_index, _tp_index, thread_id};

	//Execute
	bool jump = false;
	if (thread.instr_info.exec_type == ISA::RISCV::ExecType::CONTROL_FLOW) //SYS is the first non memory instruction type so this divides mem and non mem ops
	{
		if(thread.instr_info.execute_branch(exec_item, thread.instr))
		{
			jump = true;
			thread.pc = exec_item.pc;
		}
	}
	else if (thread.instr_info.exec_type == ISA::RISCV::ExecType::EXECUTABLE)
	{
		thread.instr_info.execute(exec_item, thread.instr);
		
		//Because of forwarding instruction with latency 1 don't cause stalls so we don't need to set the pending bit
		UnitSFU* sfu = (UnitSFU*)_unit_table[(uint)thread.instr_info.instr_type];
		if (sfu)
		{
			//Issue to SFU
			SFURequest req;
			ISA::RISCV::DstReg dst_reg(thread.instr.rd, (thread.instr_info.dst_reg_type == ISA::RISCV::RegFile::FLOAT) ? ISA::RISCV::RegType::FLOAT32 : ISA::RISCV::RegType::UINT32);
			req.dst.push(dst_reg.u9, 9);
			req.dst.push(thread_id, 4);
			req.port = _tp_index;

			_set_dependancies(thread_id);
			sfu->write_request(req);
		} 
	}
	else if (thread.instr_info.exec_type == ISA::RISCV::ExecType::MEMORY)
	{
		MemoryRequest req = thread.instr_info.generate_request(exec_item, thread.instr);
		const bool plain_access = thread.instr_info.instr_type == ISA::RISCV::InstrType::LOAD || thread.instr_info.instr_type == ISA::RISCV::InstrType::STORE;
		if (plain_access && req.vaddr >= Scratchpad::BASE && req.vaddr < (~0x0ull << 20))
		{
			//M2.7b TM scratchpad: never cached, not counted in stores_in_flight. A store is acknowledged by the
			//scratchpad (write_ack), so the thread's mma, tm_barrier and barriers can wait for it (stores_awaiting_ack).
			if(!_scratchpad || !Scratchpad::contains(req.vaddr, req.size, _scratch_bytes))
			{
				printf("UnitTP %u.%u: scratchpad access 0x%llx size %u outside the %llu-byte window at pc 0x%llx\n", _tm_index, _tp_index,
					(unsigned long long)req.vaddr, (uint)req.size, (unsigned long long)_scratch_bytes, (unsigned long long)thread.pc);
				std::abort();
			}
			req.dst.push(thread_id, 4);
			req.port = _tp_index;
			if(thread.instr_info.instr_type == ISA::RISCV::InstrType::STORE)
			{
				req.flags.write_ack = 1;
				thread.stores_awaiting_ack++;
				log.scratch_stores++;
			}
			else log.scratch_loads++;
			_set_dependancies(thread_id);
			_scratchpad->write_request(req);
		}
		else if (req.vaddr < (~0x0ull << 20))
		{
			_assert(req.vaddr < 4ull * 1024ull * 1024ull * 1024ull);
			req.dst.push(thread_id, 4);
			req.port = _tp_index;
			if(thread.instr_info.instr_type == ISA::RISCV::InstrType::STORE)
			{
				req.flags.omit_cache = 0b1111;
				req.flags.store_group = _store_group;
				simulator->stores_in_flight++;
				simulator->group_stores_in_flight[_store_group]++;
                if(simulator->global_store_observer)
                    simulator->global_store_observer(req.vaddr, req.size);
				if(_mma_store_fence && !simulator->mma_ordered_ranges.empty() && Simulator::contains(simulator->mma_ordered_ranges, req.vaddr))
				{
					req.flags.write_ack = 1; //drop stale copies in this TM's L1 and the L2, and acknowledge from DRAM
					thread.stores_awaiting_ack++;
					log.mma_ordered_stores++;
				}
			}
            if(req.type==MemoryRequest::Type::LOAD && Simulator::contains(simulator->rr_scalar_uncached_ranges,req.vaddr))
                req.flags.omit_cache=0b1111;
			_set_dependancies(thread_id);
			if(req.type == MemoryRequest::Type::BARRIER)
				thread.barrier_waiting = true;

			UnitMemoryBase* mem = (UnitMemoryBase*)_unit_table[(uint)thread.instr_info.instr_type];
			if(!mem)
			{
				//e.g. an mma issued while no matrix unit is configured
				printf("No unit attached for instruction type %s at pc 0x%llx\n", ISA::RISCV::InstructionTypeNameDatabase::get_instance()[thread.instr_info.instr_type].c_str(), (unsigned long long)thread.pc);
				std::abort();
			}
			mem->write_request(req);
		}
		else
		{
			if ((req.vaddr | _stack_mask) != ~0x0ull) printf("STACK OVERFLOW!!!\n"), _assert(false);
			if (thread.instr_info.instr_type == ISA::RISCV::InstrType::LOAD)
			{
				//Because of forwarding instruction with latency 1 don't cause stalls so we don't need to set pending bit
				paddr_t buffer_addr = req.vaddr & _stack_mask;
				write_register(&thread.int_regs, &thread.float_regs, req.dst.pop(9), &thread.stack_mem[buffer_addr]);
			}
			else if (thread.instr_info.instr_type == ISA::RISCV::InstrType::STORE)
			{
				paddr_t buffer_addr = req.vaddr & _stack_mask;
				std::memcpy(&thread.stack_mem[buffer_addr], req.data, req.size);
			}
			else _assert(false);
		}
	}
	else _assert(false);

	if(!jump) thread.pc += 4;
	thread.int_regs.zero.u64 = 0x0ull; //Compilers generate instructions with zero register as target so we need to zero the register every cycle

	if(thread.pc == 0x0ull)
	{
		thread.instr.data = 0;
		_thread_exec_arbiter.remove(thread_id);
		if(!thread.halted)
		{
			thread.halted = true;
			if(++_num_halted_threads == _num_threads)
				--simulator->units_executing;
		}
	}
	else
	{
		thread.instr.data = reinterpret_cast<uint32_t*>(_cheat_memory)[thread.pc / 4];
		thread.instr_info = thread.instr.get_info();
		if(thread.barrier_waiting || _check_dependancies(thread_id) != 0)
			_thread_exec_arbiter.remove(thread_id);
	}

	_last_thread_id = thread_id;
}

}
}