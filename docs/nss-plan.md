# Arm NSS v1 推理与 PT 混合负载方案

## 1. 背景与目标

期末前性能与工期均不足以完成 DLSS RR，因此将 M3 的 AI 负载切换为开源的 **Arm Neural Super Sampling (NSS) v1**，基于 Andy 在 `origin/Milestone_2`（`530fea9`，M2.13）已定型的矩阵单元（`UnitMMA`）接口推进。

核心目标：
1. **证明权重推理能力**：加载 Arm 官方开源的 NSS v1 预训练权重与单帧真实输入资源，在 Arches + `UnitMMA` 上跑出正确且可校验的超分输出图。
2. **对比串行 vs 并行 ping-pong**：测 **PT + NSS 串行** 与 **PT + NSS 并行（ping-pong）** 两组（不做分区比例扫参），并行采用贴近现实 GPU Async Compute 的固定混合方式。
3. **适配模拟器现状、最小化新增特性**：尽量复用 `origin/Milestone_2` 已有能力，仅在必要处补极小特性（供 Andy 后续合回主线）。

## 2. 路径与分支约定

- 开发分支：`~/arches` 的 `nss` 分支（切自 `origin/Milestone_2` `530fea9`，不改动 `master`）。
- 外部参考资料（不进 git）：`/root/references/nss/`
  - `hf-neural-super-sampling/`：权重（`nss_v1_0_1_high_fp32.pt` 等）、官方 GLSL（`scenario/`）、单帧测试资源（`scenario/assets/960x540_1920x1080/*.dds` 与 `*.npy`）、论文 `2025-neural-super-sampling.pdf`。
  - `neural-graphics-model-gym/`：PyTorch 完整网络定义 `src/ng_model_gym/usecases/nss/model/model_blocks_v1.py` 与纯 Torch 前/后处理参考 `model_v1.py`、`torch_preprocess/`、`torch_postprocess/`。
  - `neural-graphics-sdk-for-game-engines/`、`neural-graphics-model-gym-examples/`。
- 离线脚本、导出的二进制资产、黄金参考与实验日志（不进 git）：`/root/work/nss/`。

## 3. 已确认的设计决策

### 3.1 质量档位与精度
- 采用最轻的 **NSS v1 Low 档**（2× 放大：`960×540 -> 1920×1080`，神经网络输入降半为 `480×272`，4×4 = 16ch KPN，双线性历史采样）。
- 权重来源于 `nss_v1_0_1_high_fp32.pt`，按官方 `get_kpn_prune_indices((6, 6), (4, 4))` 裁剪 KPN 输出头后转为 **FP16 权重 + FP32 bias**，直接匹配现有 `UnitMMA`（`D = A × B^T + C`，`A/Bt` 为 FP16，`C/D` 为 FP32，单 tile 上限 `64×64×64`），**不改 `UnitMMA`**。

### 3.2 单帧回放与设备端范围
- 不修改 PT kernel 输出 aux texture；NSS 侧读取官方单帧输入资产在多帧中做回放。
- **跳过（离线预计算）**：`0_depth_scatter_init` + `0_depth_scatter` + `0_disocclusion_mask_lq`。
  - 原因：这两步合计仅占独特表面访存的 ~11%，且是全流水线唯一用到 `imageAtomicMin`（Arches 未接通 `InstrType::ATOMIC`）和 `powf` 的阶段。离线直接生成 `out_disocclusion_mask_lq`（`240×135`，仅 32 KB）随回放包加载。
- **设备端 kernel 执行**：
  1. `1_pre_process`（Low 档，`480×272`）：无原子、无 `powf`，含 1080p 历史帧 warp 采样（约占全帧独特表面访存 ~25%）。
  2. `2_nss`（`AutoEncoderV1` 全部 14 层 3×3 卷积，全部走 `UnitMMA`）：含全部 142,676 个真实权重（1.43 GMAC）。
  3. `3_post_process`（Low 档，`1920×1080`）：4-tap KPN 空间滤波 + 双线性历史帧 warp + AABB clamp 与时间混合，产出真实高分 RGB 图像。
  - 上述三段覆盖约 **89%** 的原始独特表面访存流量。

### 3.3 分辨率绑定关系
- 模拟真实的 2× 超分关系：**PT 渲染分辨率 = NSS 低分输入分辨率**，**NSS 输出分辨率 = 2× PT 分辨率**。
- 正式实验直接跑官方原尺寸：**PT `960×540` + NSS `960×540 -> 1920×1080`**（NN 内部 `480×272`）。
- Kernel 全参数化，开发调试期支持从官方 540p/1080p 单帧同步裁剪（Crop）小区域（如 `256×144 -> 512×288`）做快速验证。

### 3.4 实验对照与混合模式
- 仅测 **2 组**：
  1. **串行（Serial）**：全机先跑一帧 PT，barrier，再跑一帧 NSS，barrier，循环多帧。
  2. **并行（Parallel ping-pong）**：第 N 帧 NSS 与第 N+1 帧 PT 并发，采用 **按 TM 50/50 分区（ByTM）**（RTX 2080 预设 46 TM → 23 TM 跑 PT，23 TM 跑 NSS）。
- 选择 ByTM 50/50 的原因：真实 GPU 上 OptiX PT 与 AI 卷积 CTA 各自占满单个 SM 的寄存器/资源，Async Compute 下主要按 SM 空间分摊、争用集中在 **L2 和 DRAM**（与 `docs/project-background.md` 观察一致）。

### 3.5 模拟器最小改动与缓存一致性策略
- **唯一新增的模拟器特性：分组 Barrier（Group Barrier）**
  - 现有 `UnitThreadScheduler` 的 `barrier()` 同步全机所有 TM 并等待全局 `stores_in_flight == 0`。
  - 并行模式下 NSS 内部有 16 个串行 pass（`PreProcess -> 14 层 Conv -> PostProcess`），不能每层停下 PT 线程。
  - 改动：在 `UnitThreadScheduler` 与 `UnitAtomicRegfile` 增加分组 barrier 槽位（仅同步指定 TM 子集，如 NSS 的 23 个 TM），并在 `Simulator`/`UnitTP`/`UnitMMA`/`UnitDRAM` 维护按组区分的 `stores_in_flight` 计数（仅等待本组在途 store 落地）。串行模式和帧间同步仍用全局 `barrier()`。
- **不改 `UnitCache`、不改 `UnitTexture`、不接 `AMO`、不改 `UnitMMA`**：
  - **贴图格式**：Host 加载回放包时将官方 DDS（`B10G11R11`、`R16G16F`、`R8G8B8A8_SNORM` 等）预解码为紧凑 FP16/FP32 平面数组，kernel 用常规访存 + 软件双线性采样。
  - **MMA workspace 一致性**：按硬件线程 `thrdid()` 分配私有 workspace（`M=8, N=32, K<=64`：`A` 1 KB + `D` 1 KB = 2 KB/线程，128 B 对齐，23,552 线程共约 46 MB）。每个槽位只被固定单个 TM 读写，注册进 `mma_ordered_ranges`，由 Andy 现有的 `mma_store_fence` + `UnitMMA write_ack` 保证单 TM 的 L1+L2 一致。
  - **层间激活一致性**：单帧内 14 层输出使用互不重叠的独立缓冲（480×272 下总计 10.58 MB FP16），每层写入前从未被任何 TM 读过，无跨 TM L1 脏读；多帧回放同一输入（或双槽分配），跨帧也无错算。

## 4. NSS v1 Low 精确规格

### 4.1 表面与输入/输出（`960×540 -> 1920×1080`）

| 名称 | 尺寸 | 说明 |
|---|---|---|
| `in_colour` | `960×540×3` (FP16) | 当前低分线性色（离线从 `B10G11R11` 解码） |
| `in_depth` | `960×540×1` (FP32) | 当前低分深度 |
| `in_motion` | `960×540×2` (FP16) | 当前低分运动矢量（低分像素单位） |
| `in_history` | `1920×1080×3` (FP16) | 上一帧高分线性色（~11.9 MB FP16，或保持 4B `R11G11B10` 7.9 MB） |
| `in_temporal_tm1` | `480×272×4` (FP16) | 上一帧时间反馈（已反量化到 `[0,1]`，或保留 SNORM 字节） |
| `in_derivative_tm1` | `480×272×4` (FP16) | 上一帧导数状态 |
| `in_disocclusion_mask_lq` | `240×135×1` (FP32/FP16) | 离线预计算的去遮挡掩码 |
| `out_input_tensor` | `480×272×12` (FP16) | `PreProcess` 写出，直接供 `AutoEncoderV1`（NHWC） |
| `out_derivative` | `480×272×4` (FP16) | `PreProcess` 写出（更新后的导数状态） |
| `out_nearest_depth_offset` | `480×272×2` (uint8) | `PreProcess` 写出（RG8 打包 2×2 最近深度偏移，供 `PostProcess`） |
| `out_kpn_params` | `120×68×16` (FP16) | `AutoEncoderV1` 输出 1（Sigmoid 后 `[0,1]`） |
| `out_temporal_params` | `480×272×4` (FP16) | `AutoEncoderV1` 输出 2（Sigmoid 后 `[0,1]`） |
| `out_colour` | `1920×1080×4` (RGBA8/FP16) | `PostProcess` 最终高分输出（双缓冲） |

> 注：如果总内存逼近 `vec_mem` 当前硬编码的 `256 MiB` 上限，将 `vec_mem` 上限调大（如 `512 MiB`）即可，DRAM 本身配置为 8×1 GB。

### 4.2 `AutoEncoderV1` 14 层拓扑（Low 档，`480×272` 输入）

所有卷积均为 **3×3 Conv2d，padding=1（zero-padding）**；布局采用 **NHWC FP16**，权重预转置为 `B^T` 形状 `[C_out, 9 * C_in]` FP16 + `bias[C_out]` FP32。

| # | 层名 | 输入来源 | `C_in -> C_out` | Stride | 输出尺寸 | 激活 | 参数量 | MACs | 输出(FP16) |
|---:|---|---|---|---:|---|---|---:|---:|---:|
| 0 | `conv2d_0` (E0) | `input` | `12 -> 32` | 2 | `240×136` | ReLU | 3,488 | 112.80M | 1.99 MB |
| 1 | `conv2d_1` (E0, **skip1**) | L0 | `32 -> 32` | 1 | `240×136` | ReLU | 9,248 | 300.81M | 1.99 MB |
| 2 | `conv2d_2` (E1) | L1 | `32 -> 32` | 2 | `120×68` | ReLU | 9,248 | 75.20M | 0.50 MB |
| 3 | `conv2d_3` (E1, **skip2**) | L2 | `32 -> 32` | 1 | `120×68` | ReLU | 9,248 | 75.20M | 0.50 MB |
| 4 | `conv2d_4` (E2) | L3 | `32 -> 64` | 2 | `60×34` | ReLU | 18,496 | 37.60M | 0.25 MB |
| 5 | `conv2d_5` (E2) | L4 | `64 -> 64` | 1 | `60×34` | ReLU | 36,928 | 75.20M | 0.25 MB |
| 6 | `conv2d_6` (B) | L5 | `64 -> 32` | 1 | `60×34` | ReLU | 18,464 | 37.60M | 0.12 MB |
| 7 | `conv2d_7` (D2) | `upsample2x(L6)` | `32 -> 16` | 1 | `120×68` | ReLU | 4,624 | 37.60M | 0.25 MB |
| 8 | `conv2d_8` (D2) | `concat(L7, skip2)` | `48 -> 32` | 1 | `120×68` | ReLU | 13,856 | 112.80M | 0.50 MB |
| 9 | `kpn_params` | L8 | `32 -> 16` | 1 | `120×68` | **Sigmoid** | 4,624 | 37.60M | 0.25 MB |
| 10 | `conv2d_9` (D1) | `upsample2x(L8)` | `32 -> 16` | 1 | `240×136` | ReLU | 4,624 | 150.41M | 1.00 MB |
| 11 | `conv2d_10` (D1) | `concat(L10, skip1)` | `48 -> 16` | 1 | `240×136` | ReLU | 6,928 | 225.61M | 1.00 MB |
| 12 | `conv2d_11` (D0) | L11 | `16 -> 16` | 1 | `240×136` | ReLU | 2,320 | 75.20M | 1.00 MB |
| 13 | `temporal_params_out_conv` | `upsample2x(L12)` | `16 -> 4` | 1 | `480×272` | **Sigmoid** | 580 | 75.20M | 1.00 MB |
| | **合计** | | | | | | **142,676** | **1.429 GMAC** | **10.58 MB** |

> 技巧：`upsample2x` 与 `concat` 不必单独开 pass，可在下一层卷积的 `im2col` 读取坐标映射里直接融合（`src_x = x >> 1, src_y = y >> 1`；concat 时通道 `0..15` 读分支 A、`16..47` 读 skip），省去 5 个无谓的搬运 pass 和 barrier。

### 4.3 卷积到 `UnitMMA` 的映射
- 每个工作项处理输出特征图的一个空间 tile（例如 `M = 8` 个相邻输出像素）。
- 通道维度 `N = C_out` 按最大 `32` 切块（仅 L4/L5 的 `C_out=64` 切 2 块，其余 1 块）。
- 规约维度 `K_total = 9 * C_in` 按 `64` 切块：
  - TP 在本线程私有 workspace 的 `A`（FP16 `[M][K_chunk]`）里填充当前 `K_chunk` 的 im2col 数据（按 8 字节打包 `sd` 写以减少 `mma_store_fence` 次数）；
  - 首块 `C` 指向预置的 `bias` 广播块（或零矩阵后手动加 bias），后续块原地累加 `C == D`；
  - 调用 `mma()` + `mma_wait()`；
  - 全部 `K_chunk` 完成后，TP 读出 `D`（FP32），加 `bias`，过 ReLU 或内联 `sigmoid`，转 FP16 写回当前层独立输出缓冲。

## 5. 实施步骤与进度追踪

- [x] **Step 0 · 资料与分支准备**：拉取 Arm NSS 仓库与 LFS 权重/单帧资源到 `/root/references/nss/`；在 `~/arches` 基于 `origin/Milestone_2`（`530fea9`）切出 `nss` 分支；落盘本设计文档。
- [x] **Step 1 · 离线导出与黄金参考**（`/root/work/nss/`）：
  - 用 `uv` 环境运行 PyTorch 解析 `nss_v1_0_1_high_fp32.pt`（按 Low 档裁剪 KPN 头）与官方 `960×540` / `1920×1080` DDS + push constants；
  - 跑出官方 `preprocess_torch`、`AutoEncoderV1`、`postprocess_torch` 的逐阶段黄金参考与参考超分图（FP16 权重 vs FP32 权重 Karis 域 PSNR = 82.54 dB）；
  - 导出二进制权重包、全尺寸回放包（`960×540 -> 1920×1080`）以及联调裁剪回放包（`128×64 -> 256×128`）。
- [x] **Step 2 · NSS Kernel（`PreProcess` + 14 层 MMA `AutoEncoderV1` + `PostProcess`）与 Host 接线**：
  - 新增 `include/nss-v1.hpp`、`include/nss-v1-host.hpp`、`src/trax-kernel/nss.hpp`（无除法按 tap 分块 64-bit `im2col`，`N_TILE=64`，TM 均匀分摊）；
  - 扩展 `TRaXKernelArgs`、`sim-config.hpp`、`src/arches-v2/main.cpp` 与 `src/trax-kernel/main.cpp`，支持 `nss` / `serial-nss` / `parallel-nss` 与 PNG/raw 导出；
  - 补齐 ByTM 分组 barrier（`barrier_group` + 按组 `stores_in_flight`）并合并 Andy 的 `origin/Milestone_2`（`a32bfa5` M2.14）。
- [x] **Step 3 · 推理正确性验证**：
  - [x] 原生 `trax`（`mma-ref.hpp`）全尺寸 `960×540 -> 1920×1080` 验证通过（722 ms，`PreProcess` MAE 0.00002，`AutoEncoderV1` MAE 0.00020~0.00047，清晰度较双线性提升 ~3×）；
  - [x] Arches 模拟器单帧 `nss` 验证通过：
    - `128×64 -> 256×128`：2,860/2,860 MMA ok，与原生输出 100.00% 像素一致；
    - 全尺寸 `960×540 -> 1920×1080`：45,587/45,587 MMA ok（1.429 GMAC），15,903,085 周期（10.5 ms，模拟 1,015 s @ 15.67 KHz），1080p 出图与原生均值差 `0.005/255`（98.48% 像素完全一致），清晰度 890.6 vs 双线性 296.9（3.0×）。
- [x] **Step 4 · 串行 / 并行对照实验（mem-to-mem 基线）**：
  - [x] `128×64 -> 256×128`（Sponza 2 bounces 2 帧）验证通过：`serial-nss` 2,653,402 周期 vs `parallel-nss`（ByTM 50/50）2,026,415 周期（1.309×），PT 与 NSS 输出 SHA-256 逐字节一致，分组 barrier 与 L1/L2 行为符合预期；
  - [x] 全尺寸 `960×540 -> 1920×1080`（Sponza 2 bounces 2 帧）mem-to-mem 基线对照完成：
    - **串行 (`serial-nss`)**：`36,974,857` 周期（24.4 ms，12.2 ms/帧，实跑 43.4 min），91,174/91,174 MMA ok（2.858 GMAC），L1 命中率 **80.54%**，L2 命中率 **69.59%**，DRAM Loads `41.95M`（55.0 GB/s），DRAM Stores `65,849,280`；
    - **并行 (`parallel-nss`, ByTM 50/50)**：`29,946,117` 周期（19.8 ms，实跑 37.1 min，加速 **1.235×**），91,174/91,174 MMA ok，L1 命中率 **80.10%**，L2 命中率 **68.36%**（-1.23 pp，共享 L2 争用导致 DRAM Loads 增至 `43.75M` / +4.3%，DRAM Read 升至 70.8 GB/s），DRAM Stores `65,849,280`（完全一致），PT/NSS 发射重叠 `5,397,588` 周期（占 PT 发射周期 65.8%）；
    - **输出一致性**：串/并行 540p PT PNG 与 1080p NSS PNG 的 SHA-256 **100% 逐字节一致**。
- [ ] **Step 5 · M2.7 64 KB TM Scratchpad 主线迁移与重跑**：
  - [x] 按 Andy M2.15（`d44feab`）接口完成 TM 协作版 64 KB scratchpad 卷积内核（`nss_conv_layer_scratch`，56 KB/TM，4 tile 共享 `Bt`，`c = nullptr`），原生 `trax --nss-scratch=1` 全尺寸 1080p 与原版 `max_abs = 0`（100% 像素一致），3 个 RISC-V `*-scratch` ELF 编译通过；
  - [ ] 等 Andy 完成 M2.7c–d（`tm_barrier()` + `UnitMMA` scratchpad/null C 路径，M2.16 `UnitScratchpad` 已合入）后，在本机运行全尺寸 `960×540 -> 1920×1080` scratchpad 串/并行主线对照并与 mem-to-mem 基线对比。
