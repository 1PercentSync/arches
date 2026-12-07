# M2.7 scratch 与 NSS 的冲突分析

2026-12-07，Andy。依据：`origin/Milestone_2` @ `a32bfa5`（M2.14）与 `origin/nss` @ `3a64c17` 的源码，只读核对。

把 M2.7 做成 TM 内 scratch，会改掉 NSS 卷积内核依赖的操作数通路；动手前需要先定方案。

## 背景

- `docs/milestones.md`：操作数通路先做内存到内存，再演进到 TM 内的 scratch（shared memory 的对应物），scratch 是目标形态。
- `nss` 分支用 Arm NSS v1 替代 DLSS RR 做 M3，14 层卷积全部跑在 UnitMMA 上（`docs/nss-plan.md`）。
- 依据的代码：`src/trax-kernel/nss.hpp` 的 `nss_conv_layer_tile`、`nss_thread_ws_slot`、`nss_run_frame_strided`，`include/nss-v1.hpp` 的 tile 常量。

## NSS 现在怎么用矩阵单元

每层卷积的每个空间 tile 由一个硬件线程跑 `nss_conv_layer_tile`，tile 为 M_TILE = 32 像素、N_TILE = 64 输出通道、K_TILE = 64，按 K 分块循环：

1. **私有全局 workspace**：每个硬件线程 12 KB（A 区 4 KB + D 区 8 KB），全部登记进 `mma_ordered_ranges`。
2. **im2col**：TP 从全局内存读输入激活（经 L1），用 64 位 store 写进 A 区；这些 store 都带 M2.10 的 store fence，要等 DRAM 回 ack，并沿途失效 L1、L2 的旧行。
3. **mma**：A、D 在 workspace，Bt 是全局权重；C 首块用 `zero_tile`，之后原地累加（D == C）；D 写回带 `write_ack`。
4. **epilogue**：`mma_wait` 后 TP 读回 D。D 的旧行刚被失效，这次读一般要到 L2 或 DRAM；再加 bias、过激活、转 FP16，写进本层输出缓冲。
5. **层间同步**：`barrier()`；并行模式用 `barrier_group()` 和按组计数的 `stores_in_flight`。

这套做法依赖三样东西：

- 全局地址的 workspace；
- M2.10 的 store fence 与 `write_ack`；
- M2.4c 的「D 写完才算完成」语义。

## 换成 scratch 要动什么

最难的是容量：NSS 按线程分 workspace，每 TM 约 3 MB，装不进 SM 级 64 KB 的 scratch，卷积内核得改成 TM 内协作。

| 改动点 | 现在 | 换成 scratch 后 | 影响 |
| --- | --- | --- | --- |
| 寻址与描述符检查 | A、D 是全局地址；`MMADesc::check` 对非全局地址回 BadAddress | scratch 要有独立地址窗口或专用 load/store；描述符要能指向 scratch | ISA 与 mma 合约要改；NSS 里所有 `ws_a`、`ws_d` 地址计算跟着改 |
| 容量 | 每线程 12 KB；2080 预设每 TM 64 TP × 4 线程 = 256 线程，约 3 MB | 真实 SM shared memory 是 64 KB 量级 | 必须改成同 TM 线程共用 tile（合作搬 A、读 D，Bt 每 TM 搬一次）；需要 TM 内同步原语（类似 `__syncthreads`），现在没有；`nss_conv_layer_tile` 的划分和数据流基本重写 |
| 顺序机制 | TP 写全局 workspace，靠 M2.10 fence（DRAM ack）+ L1/L2 失效 | TP 写 scratch、单元读 scratch 在 TM 内即可保证先后 | scratch 数据不再需要 fence 和 `mma_ordered_ranges`，只留给仍走全局的数据；NSS 的登记和 fence 停顿逻辑失效 |
| 实验数据 | M2.6e 实测内存到内存使 DRAM 写入 12 倍、L2 命中下降、PT 变慢；NSS 每个 tile 都写 A、写 D、再从 DRAM 读回 D | D 不再绕 DRAM | NSS 要测的正是 PT 与 NSS 在 L2/DRAM 上的争用，这部分额外流量混在结论里；scratch 前后的周期与争用数据不能直接比 |
| 合并冲突 | `nss` 已改 `unit-mma.hpp`、`unit-tp.cpp`、`main.cpp`（加 `store_group`） | scratch 要改同一批文件的操作数和 store 路径 | 会冲突；`MemoryRequest::Flags` 剩余位已被 `write_ack`、`store_group` 用满 |

M2.6e 数据出处：用 `scripts/m2/m2-6e-phase7-mma.py` 重跑 M1 Phase 7 矩阵（Cornell 16×16、3 帧、denoiser 16×16 C=8），serial-2 的 DRAM 写入从 27,648 B 增至 340,992 B，PT 阶段合计从 28,631 周期增至 31,151 周期；矩阵单元参数为占位值，未校准。

## 方案对比与建议

建议先走 A，时间够再做 B，且等 NSS 合进 Milestone_2 之后开工；不建议 C。

| 方案 | 做法 | 好处 | 代价 |
| --- | --- | --- | --- |
| A. 先不做 scratch | M2 停在内存到内存，等 NSS 的 M3 实验跑完再说 | NSS 的数据和代码不受影响，期末风险最小 | M2 达不到 `milestones.md` 的目标形态；报告里要写明争用被高估 |
| B. scratch 做成可选通路 | 加参数，默认关闭，内存到内存照常可用；NSS 以后要用再单写一版 scratch 内核 | 不打断 NSS；`milestones.md` 的 M4 候选本就有「MMA 操作数通路」，两条通路可作对照实验 | M2 这边工作量最大（scratch 单元、地址窗口、TM 内同步、测试）；改的文件与 `nss` 重叠，要约好合并顺序 |
| C. 直接换成 scratch | 取代内存到内存 | 结构最干净 | NSS 内核要大改，已有数据作废；期末前风险最高 |

## 需要确认的事项（已拍板，2026-12-07）

- [x] **不用做"可选开关"，直接推进 scratchpad 目标形态（方案 C）**：
  - 现有 mem-to-mem 版本已留在 git 历史里，且已编好二进制正在跑全尺寸 `960×540 -> 1920×1080` 串/并行保底基线，不值得为了向后兼容给 `UnitMMA` 增加双通路开关与维护复杂度。
  - Andy 可以直接按最干净的设计推进 M2.7 scratchpad。
- [x] **NSS 侧会直接重写成 scratchpad 协作卷积内核**：`PreProcess`、`PostProcess`、14 层拓扑和 Host 加载器都不用动，只改 `nss_conv_layer_tile` 一个函数（约 100 行，~15 分钟，TM 内多线程协作共用 64 KB scratchpad：4 组并行 tile × 12 KB = 48 KB 喂满 4 个 MMA engine，余下空间可缓存权重）。需要 Andy 的 M2.7 提供：
  1. 每 TM 的 64 KB scratchpad 地址窗口（TP 可读写，`UnitMMA` 支持从 scratchpad 读/写 `A/C/D`，`Bt` 权重继续走全局或一并走 scratchpad 由 Andy 按最简方式定接口）；
  2. TM 内局部同步指令 `tm_barrier()`（仅同步本 TM 内线程，不碰全局原子寄存器）。
- [x] **合并顺序**：`nss` 分支（已通过全尺寸 `960×540 -> 1920×1080` 模拟校验、45,587/45,587 MMA ok、`128×64` 串/并行 SHA-256 一致以及全部 M2 MMA 单元测试）**已合入 `origin/Milestone_2`**，Andy 可直接在最新 `Milestone_2` 上开工 M2.7，无合并冲突。
- [x] **`docs/milestones.md` 的 M3**：已同步更新为 Arm NSS v1。

## 给 M2.7 的前置请求：请先提交接口头文件

为方便两边并行推进（底层硬件实现完全不影响内核逻辑），**请 Andy 优先先定并提交 M2.7 的公共接口头文件**（参考 M2.2 先定 `include/mma-desc.hpp` 和 `src/trax-kernel/custom-instr.hpp` 包装的做法）。头文件落盘后，NSS 侧可立即按真实接口重写 `nss_conv_layer_tile` 并在原生 `trax` 跑通 1080p 验证，等硬件实现完成直接编译上模拟器即可。

头文件只需明确以下 4 项软件可见约定：

1. **Scratchpad 地址窗口与容量**：每 TM 的 scratchpad 基址与大小常量（建议 `>= 64 KB/TM`，足以容纳 4 个并行 tile `4 × (4 KB A + 8 KB D) = 48 KB` + `8 KB` 共享 `Bt`），以及 TP 侧访问方式（是否直接通过该地址窗口的普通 load/store 指针读写）。
2. **`mma()` 操作数域与检查规则**：明确 `a`、`bt`、`c`、`d` 各自允许指向 scratchpad 还是全局内存（例如是否允许 `Bt` 留全局或也要求搬进 scratchpad；是否继续支持 `C == D` 原地累加；零初值 `C` 是否仍需提供或支持传空指针/零块），以及地址对齐和 `MMADesc::check` 规则。
3. **TM 内局部同步 `tm_barrier()`**：自定义指令编码和 `custom-instr.hpp` 包装签名，明确语义为同步本 TM 全部活跃线程（`num_tp * num_threads`），且保证本 TM 在 barrier 前写入 scratchpad 的数据对同 TM 后续 load 与 `mma()` 均可见（不涉及全局原子寄存器、不阻塞其它 TM）。
4. **原生 `trax`（`#ifndef __riscv`）桩实现**：在头文件/包装里约定好宿主机原生编译时的 scratch 地址与 `tm_barrier()` 退化行为，确保同一份 NSS kernel 两端都能直接编译验证。
