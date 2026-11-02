#pragma once
#include "include.hpp"
#include "custom-instr.hpp"

//Every hardware thread participates in both barriers, including idle workers.
//Serial mode reuses these addresses; its global mix barrier performs selective cache maintenance.
inline void run_synthetic_denoiser(const SyntheticDenoiserArgs& a,
                                   uint32_t rank, uint32_t workers, float scale = 1.0f)
{
    uint32_t count = 0;
    for(uint32_t task = rank; task < a.elements; task += workers)
    {
        denoiser_mix_element(a, task, scale);
        ++count;
    }
    if(count) a.completed[2 * rank] = count;
    barrier();

    count = 0;
    for(uint32_t task = rank; task < a.elements; task += workers)
    {
        denoiser_project_element(a, task);
        ++count;
    }
    if(count) a.completed[2 * rank + 1] = count;
    barrier();
}

inline void denoiser_kernel(const TRaXKernelArgs& args)
{
    const uint32_t id = thrdid();
    const auto& a = args.denoiser;
    const uint32_t rank = denoiser_worker_rank(a, tm_index(id), tp_index(id), thread_index(id));
    run_synthetic_denoiser(a, rank, a.worker_count);
}
