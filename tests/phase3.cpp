#include "units/unit-tp.hpp"
#include "units/unit-tile-scheduler.hpp"
#include <stdexcept>

using namespace Arches;
using namespace Arches::ISA::RISCV;

static void require(bool condition, const char* message)
{
    if(!condition) throw std::runtime_error(message);
}

class ParkedRequest : public Units::UnitMemoryBase
{
public:
    std::vector<MemoryRequest> requests;
    void clock_rise() override {}
    void clock_fall() override {}
    bool request_port_write_valid(uint) override { return true; }
    void write_request(const MemoryRequest& req) override { requests.push_back(req); }
    bool return_port_read_valid(uint) override { return false; }
    const MemoryReturn& peek_return(uint) override { return unused; }
    const MemoryReturn read_return(uint) override { return unused; }
private:
    MemoryReturn unused;
};

class InspectTP : public Units::UnitTP
{
public:
    using Units::UnitTP::UnitTP;
    using Units::UnitTP::_process_load_return;
    bool waiting() const { return _thread_data[0].barrier_waiting; }
    void clear_result() { _thread_data[0].int_regs.registers[9].u64 = 0; }
    uint64_t value(uint reg) const { return _thread_data[0].int_regs.registers[reg].u64; }
    void pending_load(uint reg) { _thread_data[0].int_regs_pending[reg] = static_cast<uint8_t>(InstrType::LOAD); }
};

static void test_thread_park(uint rd)
{
    //The instructions after barrier have no dependency on rd, including rd=x0.
    uint32_t program[] = {0, (32u << 12) | (rd << 7) | 0x0bu,
                          0x00700493u, //addi x9,x0,7
                          0x00008067u}; //ret
    ParkedRequest scheduler;
    std::vector<Units::UnitBase*> table(static_cast<size_t>(InstrType::NUM_TYPES), nullptr);
    table[static_cast<uint>(InstrType::CUSTOM5)] = &scheduler;
    std::vector<Units::UnitSFU*> sfus;
    std::vector<Units::UnitMemoryBase*> mems{&scheduler};
    Units::UnitTP::Configuration config;
    config.cheat_memory = reinterpret_cast<uint8_t*>(program);
    config.num_threads = 1;
    config.unit_table = &table;
    config.unique_sfus = &sfus;
    config.unique_mems = &mems;
    Simulator sim;
    InspectTP tp(config);
    tp.simulator = &sim;
    tp.set_entry_point(4);
    tp.reset();
    tp.clear_result();
    tp.clock_fall();
    require(tp.waiting() && scheduler.requests.size() == 1, "barrier did not park thread");
    for(int i = 0; i < 20; ++i) tp.clock_fall();
    require(tp.value(9) == 0 && sim.units_executing == 1,
            "independent instruction or ret crossed barrier");
    //An unrelated older return must not wake the barrier waiter.
    MemoryRequest load;
    load.type = MemoryRequest::Type::LOAD;
    load.size = 4;
    load.dst.push(DstReg(10, RegType::UINT32).u9, 9);
    load.dst.push(0, 4);
    uint32_t value = 99;
    tp._process_load_return(MemoryReturn(load, &value));
    tp.clock_fall();
    require(tp.waiting() && tp.value(9) == 0, "ordinary load return released barrier");
    value = 1;
    tp._process_load_return(MemoryReturn(scheduler.requests.front(), &value));
    require(!tp.waiting(), "barrier return did not wake thread");
    tp.clock_fall();
    require(tp.value(9) == 7, "thread did not resume after barrier");
    tp.clock_fall();
    require(sim.units_executing == 0, "thread could not exit after barrier");
}

static void test_prior_load()
{
    uint32_t program[] = {0, (32u << 12) | (5u << 7) | 0x0bu, 0x00008067u};
    ParkedRequest scheduler;
    std::vector<Units::UnitBase*> table(static_cast<size_t>(InstrType::NUM_TYPES), nullptr);
    table[static_cast<uint>(InstrType::CUSTOM5)] = &scheduler;
    std::vector<Units::UnitSFU*> sfus;
    std::vector<Units::UnitMemoryBase*> mems{&scheduler};
    Units::UnitTP::Configuration config;
    config.cheat_memory = reinterpret_cast<uint8_t*>(program);
    config.num_threads = 1;
    config.unit_table = &table;
    config.unique_sfus = &sfus;
    config.unique_mems = &mems;
    Simulator sim;
    InspectTP tp(config);
    tp.simulator = &sim;
    tp.set_entry_point(4);
    tp.reset();
    tp.pending_load(6);
    tp.clock_fall();
    require(scheduler.requests.empty(), "barrier arrived ahead of older load");
    MemoryRequest load;
    load.type = MemoryRequest::Type::LOAD;
    load.size = 4;
    load.dst.push(DstReg(6, RegType::UINT32).u9, 9);
    load.dst.push(0, 4);
    uint32_t data = 42;
    tp._process_load_return(MemoryReturn(load, &data));
    tp.clock_fall();
    require(scheduler.requests.size() == 1, "barrier remained blocked after prior load");
}

static MemoryRequest waiter(uint port, uint thread)
{
    MemoryRequest req;
    req.type = MemoryRequest::Type::BARRIER;
    req.paddr = Units::UnitThreadScheduler::BARRIER_ADDRESS;
    req.size = 4;
    req.port = port;
    req.dst.push(DstReg(5, RegType::UINT32).u9, 9);
    req.dst.push(thread, 4);
    return req;
}

static void test_generations(bool observe = false)
{
    constexpr uint tms = 2, tps = 2, threads = 2, rounds = 12;
    uint32_t observed = 0;
    Simulator sim;
    if(observe) sim.barrier_observer = [&](uint32_t generation) -> cycles_t {
        require(generation == ++observed, "observer generation missing or repeated");
        require(sim.stores_in_flight == 0, "observer ran before store drain");
        return 19;
    };
    Units::UnitAtomicRegfile atomic(tms);
    atomic.simulator = &sim;
    Units::UnitThreadScheduler a(tps, threads, tms, 0, &atomic, 32);
    Units::UnitThreadScheduler b(tps, threads, tms, 1, &atomic, 32);
    std::vector<Units::UnitThreadScheduler*> schedulers{&a, &b};
    for(auto* s : schedulers) s->simulator = &sim;
    uint done[tms][tps][threads]{};
    bool sent[tms][tps][threads]{};
    uint arrivals[rounds + 1]{};
    uint returns = 0;
    sim.stores_in_flight = 1;
    atomic.iregs[0] = 128;
    //Leave a partially consumed task block in TM 0 before entering the barrier.
    MemoryRequest old_work;
    old_work.type = MemoryRequest::Type::LOAD;
    old_work.size = 4;
    a.write_request(old_work);
    bool warmed = false;
    for(uint tick = 0; tick < 100; ++tick)
    {
        atomic.clock_rise(); a.clock_rise(); b.clock_rise();
        atomic.clock_fall(); a.clock_fall(); b.clock_fall();
        if(a.return_port_read_valid(0))
        {
            require(a.read_return(0).data_u32 == 128, "task-block warmup failed");
            warmed = true;
            break;
        }
    }
    require(warmed, "task-block warmup timed out");
    for(uint tick = 0; tick < 20000 && returns < tms * tps * threads * rounds; ++tick)
    {
        if(tick == 120) sim.stores_in_flight = 0;
        atomic.clock_rise();
        for(auto* s : schedulers) s->clock_rise();
        atomic.clock_fall();
        for(auto* s : schedulers) s->clock_fall();
        for(uint tm = 0; tm < tms; ++tm)
            for(uint tp = 0; tp < tps; ++tp)
            {
                auto* s = schedulers[tm];
                //Different consumers drain at different rates, allowing generations to overlap at the input.
                if(s->return_port_read_valid(tp) && (tp == 0 || tick % 7 == 0))
                {
                    MemoryReturn ret = s->read_return(tp);
                    uint thread = ret.dst.pop(4);
                    require(thread < threads && sent[tm][tp][thread], "unexpected barrier return");
                    uint generation = ++done[tm][tp][thread];
                    require(ret.data_u32 == generation, "mixed barrier generations");
                    require(arrivals[generation] == tms * tps * threads, "released before all threads arrived");
                    require(sim.stores_in_flight == 0, "released before stores drained");
                    if(observe) require(sim.boundary_done.load() >= generation &&
                                        sim.current_cycle >= sim.boundary_ready_cycle,
                                        "released before charged maintenance completed");
                    require(atomic.iregs[0] == 0, "global work index was not reset");
                    sent[tm][tp][thread] = false;
                    ++returns;
                }
                if(!s->request_port_write_valid(tp)) continue;
                for(uint thread = 0; thread < threads; ++thread)
                {
                    if(sent[tm][tp][thread] || done[tm][tp][thread] == rounds) continue;
                    if(tm == 1 && tp == 1 && thread == 1 && tick < 80) continue;
                    s->write_request(waiter(tp, thread));
                    sent[tm][tp][thread] = true;
                    ++arrivals[done[tm][tp][thread] + 1];
                    break;
                }
            }
        ++sim.current_cycle;
        sim.service_barrier_observer();
    }
    require(returns == tms * tps * threads * rounds, "barrier generations deadlocked");
    require(a.log.barriers == rounds && b.log.barriers == rounds, "barrier completion count wrong");
    //The first task of the next stage must be reclaimed from the reset global index.
    MemoryRequest work;
    work.type = MemoryRequest::Type::LOAD;
    work.paddr = 0;
    work.size = 4;
    a.write_request(work);
    for(uint tick = 0; tick < 100; ++tick)
    {
        atomic.clock_rise(); a.clock_rise(); b.clock_rise();
        atomic.clock_fall(); a.clock_fall(); b.clock_fall();
        if(a.return_port_read_valid(0))
        {
            require(a.read_return(0).data_u32 == 0, "local task block survived reset");
            return;
        }
    }
    throw std::runtime_error("work allocation did not resume");
}

static void test_atomic_backpressure()
{
    Units::UnitAtomicRegfile atomic(1);
    uint sent = 0, received = 0;
    constexpr uint requests = 200;
    for(uint tick = 0; tick < 10000 && received < requests; ++tick)
    {
        atomic.clock_rise(); atomic.clock_fall();
        if(tick >= 300 && atomic.return_port_read_valid(0))
            require(atomic.read_return(0).data_u32 == received++, "atomic request lost under backpressure");
        if(sent < requests && atomic.request_port_write_valid(0))
        {
            MemoryRequest req;
            req.type = MemoryRequest::Type::AMO_ADD;
            req.size = 4;
            req.data_u32 = 1;
            atomic.write_request(req);
            ++sent;
        }
    }
    require(received == requests && atomic.iregs[0] == requests, "atomic backpressure deadlocked");
}

int main()
{
    try
    {
        isa[CUSTOM_OPCODE0] = InstructionInfo(0, "barrier", InstrType::CUSTOM5, Encoding::U,
            RegFile::INT, MEM_REQ_DECL {
                MemoryRequest req;
                req.type = MemoryRequest::Type::BARRIER;
                req.paddr = Units::UnitThreadScheduler::BARRIER_ADDRESS;
                req.size = 4;
                req.dst.push(DstReg(instr.rd, RegType::UINT32).u9, 9);
                return req;
            });
        test_thread_park(5);
        std::cout << "PASS: unused barrier result blocks independent instructions\n";
        test_thread_park(0);
        std::cout << "PASS: rd=x0 still blocks the whole thread\n";
        test_prior_load();
        std::cout << "PASS: older asynchronous result completes before arrival\n";
        test_generations();
        std::cout << "PASS: 12 generations, late arrival, store drain, uneven release, work reset\n";
        test_generations(true);
        std::cout << "PASS: 12 observed generations wait for charged cache maintenance\n";
        test_atomic_backpressure();
        std::cout << "PASS: atomic request survives return-path backpressure\n";
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
