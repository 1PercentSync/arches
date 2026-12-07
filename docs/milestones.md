# Milestone

每一级都能作为期末的实际提交，下一级没完成就交上一级。每级结束时要有代码、能重跑出结果的脚本、一页说明。

## M0 · 环境可复现

arches 在本机从源码构建，用课堂数据集渲染出一帧，统计落盘；测出模拟器吞吐，作为后续各级实验规模的依据。遇到的问题记进 known-issues。

硬件配置先用 main.cpp 现有的 2080 预设，只是临时措施。

## M1 · 最小混合负载

证明 arches 能跑 PT + denoiser 形状负载的混合负载，拿到第一组串行 vs 并行的干扰数据。保底提交。

- PT 侧要有多次弹射：弹射后的光线发散是 PT 缓存问题的主要来源。
- denoiser 侧是合成的、只有访存和计算形状的 kernel，随机权重，不出图。
- 两种分流方式都是目标：按 TM 分区、TP 内线程交错。线程靠一条新加的自定义指令得知自己的角色。
- 串行基线要真实模拟：同一 kernel 内分相、连续多帧，捕捉相之间的缓存驱逐。并行是 ping-pong，同样多帧。
- 测量：周期、各负载完成量、各级缓存命中率、DRAM 带宽；扫分区比例。

## M2 · 矩阵单元

给 arches 加 tensor core 的对应物和配套指令，让 denoiser 的耗时形状接近真实硬件，同时把模拟量压到可行范围。

- 操作数通路先做内存到内存，再演进到 TM 内的 scratch（shared memory 的对应物）。scratch 是目标形态：此前经验是争用主要在 L2，内存到内存会高估 L1 争用。
- 每 TM 一个单元池，数量和吞吐是参数。
- 用它重跑 M1 的实验。

## M3 · 真实开源 AI 超分网络（Arm NSS v1）

> 调整说明：期末前性能与工期不足以完整实现 DLSS RR（原计划 preset E + guide buffer + HKPN），因此将 M3 的 AI 负载切换为开源的 **Arm Neural Super Sampling (NSS) v1（Low 档）**，加载真实预训练权重并产出可验证的 1080p 超分图，详见 `docs/nss-plan.md`。

- PT 侧与超分分辨率严格对应：PT 渲染 `960×540`（多弹射 Sponza），NSS 2× 放大至 `1920×1080`（神经网络半分辨率 `480×272`，14 层 3×3 卷积全部跑在 `UnitMMA` 上）。
- 不改 PT kernel 额外输出 aux texture；NSS 侧直接载入 Arm 官方推理示例的单帧输入资源做多帧回放，设备端完整执行 `PreProcess + AutoEncoderV1 + PostProcess`（仅离线预计算 32 KB `disocclusion_mask_lq` 绕开原子写）。
- 对照范围精简为贴近现实 GPU Async Compute 的两组：**串行（`serial-nss`）** vs **并行 ping-pong（`parallel-nss`，ByTM 50/50 + 分组 barrier）**，不做分区比例扫参。
- 后续待 M2.7 TM scratchpad + `tm_barrier()` 落地后，直接将 NSS 卷积内核切换为 scratchpad 协作版重跑正式全尺寸对照（现有 mem-to-mem 数据保留作基线参考）。

## M4 · 探索

用这套东西回答什么条件下并行赢、哪些架构旋钮能改变结论。开放式，到时候看着办。候选：缓存策略（复现当年的调法；模拟器才能做的 L2 分区）、L2 容量和 DRAM 带宽、MMA 操作数通路、分辨率、MMA 数量。
