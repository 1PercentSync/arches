# 项目背景

## 起因

此前开发一个以实时为目标的 OptiX path tracer 时，用过一个 ping-pong buffer 方案：两套 buffer，一套用于累积，一套用于 present，以一帧延迟为代价，让 path tracing 的累积不必停下来。这在帧率很高时是有效的，因为此时 present（包括 swapchain、tonemapping 等功能，尤其是 swapchain 相关的阻塞）会成为瓶颈。

后来加入了 DLSS RR，作为呈现侧的一部分。本意是让 DLSS RR 和 path tracing 的累积并行，提升总吞吐。但实际测下来，串行的吞吐反而比并行更高。经过 profiling 发现，两者之间出现了严重的缓存争用。调整了 path tracing 侧部分缓存的优先级之后，问题有所缓解，两种方式的吞吐变得相当，并行甚至略胜一筹。

当时的环境和观察：
- 硬件 RTX 4070 Ti Super（L2 48 MB），1080p DLAA。
- 串行测得 DLSS RR 会把 path tracing 侧的缓存内容全部驱逐。
- 降低渲染分辨率，性能改善超过分辨率缩放的比例，应是争用略有缓解。
- DLSS 侧的缓存行为不可调。调整的是 path tracing 侧：把一些不会重读的资源降低了缓存优先级。

不过，当时预计后续的优化会打破这个趋势，让串行更有优势；同时预计帧率也不会高到值得为并行多承担一帧延迟。因此最终放弃了并行方案。

## 动机

这段经历说明：在 AI workload，尤其是 AI denoiser 基本成为实时 path tracing 必需品的当下，模拟 path tracing 不能只模拟 path tracing 本身，还需要模拟 path tracing 和 AI 推理的混合 workload。

## 项目目标

本期末项目的目标，是把 arches 往支持 AI 推理混合 workload 的方向推进。

这是一个很大的目标，因此会划分多个 fallback 和 milestone，使任意一个节点都能作为期末的实际提交。
