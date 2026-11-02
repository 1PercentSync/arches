#pragma once
#include <cstdint>

//Synthetic window-local workload, not a trained denoiser or full Swin attention.
//Activations: [window][token][channel]. A: [target token][source token].
//Projection weights are output-major: [output channel][input channel].
struct SyntheticDenoiserArgs
{
    uint32_t windows, tokens, channels, elements;
    uint32_t num_tps_per_tm, num_threads_per_tp, worker_count;
    const float* input;
    const float* mixing_weights;
    const float* channel_weights;
    float* intermediate;
    float* output;
    uint32_t* completed; //two counts per worker: intermediate and output elements
};

inline uint32_t denoiser_worker_rank(const SyntheticDenoiserArgs& a,
                                    uint32_t tm, uint32_t tp, uint32_t thread)
{
    return (tm * a.num_tps_per_tm + tp) * a.num_threads_per_tp + thread;
}

inline void denoiser_mix_element(const SyntheticDenoiserArgs& a, uint32_t task, float scale = 1.0f)
{
    const uint32_t channel = task % a.channels;
    const uint32_t token = (task / a.channels) % a.tokens;
    const uint32_t window = task / (a.channels * a.tokens);
    float sum = 0.0f;
    for(uint32_t source = 0; source < a.tokens; ++source)
        sum += a.mixing_weights[token * a.tokens + source]
             * a.input[(window * a.tokens + source) * a.channels + channel];
    a.intermediate[task] = sum * scale;
}

inline void denoiser_project_element(const SyntheticDenoiserArgs& a, uint32_t task)
{
    const uint32_t channel = task % a.channels;
    const uint32_t base = task - channel;
    float sum = 0.0f;
    for(uint32_t source = 0; source < a.channels; ++source)
        sum += a.channel_weights[channel * a.channels + source]
             * a.intermediate[base + source];
    a.output[task] = sum;
}
