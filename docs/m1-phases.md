# M1 展开

## Phase 1 · PT 侧多次弹射

打开现有 kernel 的路径循环，跑通多次弹射的模拟，确认光线发散后缓存行为的变化（L1/L2 命中率应显著下降）。

需要：无新特性，现有代码改动。

## Phase 2 · 线程身份

线程能在运行时得知自己的 TM index 和 TP index。

需要：自定义指令。

## Phase 3 · 全局 barrier

所有参与的线程到齐后才继续执行。

需要：同步原语（自定义指令 + 硬件支持）。

## Phase 4 · 合成 denoiser kernel

模仿 Swin stage 访存形状的 kernel：按 window 分块读激活、流式读权重、写输出。标量 f32，随机权重，小规模。单独跑通并确认访存统计合理。

需要：Phase 2（按 id 分配 window）。

## Phase 5 · 串行混合

PT 和 denoiser 在同一个 ELF 里，分相执行：PT → barrier → denoiser → barrier → 下一帧 PT……连续多帧。

需要：Phase 1–4。

## Phase 6 · 并行混合

按 TM 分区或 TP 内交错，PT 和 denoiser 同时跑。ping-pong：第 N 帧 denoiser 与第 N+1 帧 PT 共跑，多帧。

需要：Phase 2、4。并行模式下帧间同步也依赖 Phase 3。

[运行串行与并行对照](m1-phase6.md)

## Phase 7 · 实验矩阵

两种分流方式 × 至少 3 个分区比例 × 串行 vs 并行，记周期、各级缓存命中率、DRAM 带宽。每个数据点能用脚本重跑。
