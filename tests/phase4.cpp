#include "stdafx.hpp"
#include "synthetic-denoiser-host.hpp"
#include <iostream>

using namespace Arches;

static void require(bool value, const char* message)
{
    if(!value) throw std::runtime_error(message);
}

static SimulationConfig config(int h, int w, int c, int window, const char* pattern)
{
    SimulationConfig result;
    result.set_param("denoiser-height", h);
    result.set_param("denoiser-width", w);
    result.set_param("denoiser-channels", c);
    result.set_param("denoiser-window", window);
    result.set_param("denoiser-pattern", pattern);
    return result;
}

static void execute_case(SimulationConfig c, uint32_t workers, bool identity)
{
    DenoiserHost data(c, workers, 3, 2);
    std::vector<uint32_t> coverage(data.args.elements);
    for(uint32_t rank = 0; rank < workers; ++rank)
        for(uint32_t i = rank; i < data.args.elements; i += workers)
        {
            denoiser_mix_element(data.args, i);
            ++data.args.completed[2 * rank];
            ++coverage[i];
        }
    for(uint32_t rank = 0; rank < workers; ++rank)
        for(uint32_t i = rank; i < data.args.elements; i += workers)
        {
            denoiser_project_element(data.args, i);
            ++data.args.completed[2 * rank + 1];
        }
    for(auto count : coverage) require(count == 1, "task ownership is not unique and complete");
    require(data.validate(data.args, {}, "unit", false), "double reference mismatch");
    if(identity)
        for(uint32_t i = 0; i < data.args.elements; ++i)
            require(data.args.output[i] == data.args.input[i], "identity stage changed input");
    float saved = data.args.output[0];
    data.args.output[0] = std::numeric_limits<float>::quiet_NaN();
    require(!data.validate(data.args, {}, "unit", false), "unwritten/NaN output accepted");
    data.args.output[0] = saved;
    data.args.output[-1] = 0;
    require(!data.validate(data.args, {}, "unit", false), "guard corruption accepted");
    data.args.output[-1] = DenoiserHost::float_guard;
    ++data.args.completed[0];
    require(!data.validate(data.args, {}, "unit", false), "incorrect completion count accepted");
}

int main()
{
    try
    {
        execute_case(config(1, 1, 1, 1, "identity"), 32, true);
        execute_case(config(16, 16, 4, 4, "identity"), 7, true);
        execute_case(config(6, 9, 3, 3, "random"), 7, false);
        execute_case(config(16, 16, 8, 4, "random"), 12, false);
        auto c = config(4, 4, 4, 2, "random");
        DenoiserHost topology(c, 12, 3, 2);
        uint32_t rank = 0;
        for(uint32_t tm = 0; tm < 2; ++tm)
            for(uint32_t tp = 0; tp < 3; ++tp)
                for(uint32_t thread = 0; thread < 2; ++thread)
                    require(denoiser_worker_rank(topology.args, tm, tp, thread) == rank++, "hardware rank has gaps");
        for(const auto& bad : std::vector<SimulationConfig>{
                config(0, 4, 4, 2, "random"), config(7, 8, 4, 4, "random"),
                config(4096, 4096, 1024, 64, "random"), config(4, 4, 4, 2, "invalid")})
        {
            bool rejected = false;
            try { DenoiserHost unused(bad, 12, 3, 2); }
            catch(const std::invalid_argument&) { rejected = true; }
            require(rejected, "invalid shape or pattern accepted");
        }
        std::cout << "PASS: identity, random, non-power-of-two shapes, idle workers, rank coverage, guards, NaNs, completion counts and invalid configurations\n";
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
