# M1 Phase 4 · 合成 denoiser kernel

模仿 DLSS RR 的 Swin stage 访存形状。标量 f32，随机权重，所有参数（通道数 C、网格大小、层数、头数、MLP 分支数）可配。单独跑通并确认访存统计合理。

**独立 kernel**：和 PT kernel 分开，用 `#if TRAX_KERNEL_TEST_DENOISER` 选入口，makefile 加 `riscv/denoiser-test` target。做法同 `thrdid-test` 和 `barrier-test`。与 PT 合并是 Phase 5 的事。

参考实现：`~/references/d4r/engine/rr/` 下的 `enc1_ref.py`（通用 Swin block）和 `swin_ref.py`（多层泛化）。

## 决定

- **工作区**：加大线程栈（denoiser 跑低 occupancy，比如 4 线程/TP，栈 64–256 KB）。栈访存不产生缓存流量，测的是层间激活和权重的缓存行为，不是窗口内 scratch 争用。M2 的 scratch 单元再补后者。
- **barrier 缓存作废**：给 barrier 加 L1 invalidate，让多遍之间的 ping-pong 缓冲正确。做不动退回每遍新缓冲。
- **规模**：直接用 C=32（降 C 省不了多少计算量），先跑 32×32 网格测速率，再决定网格放多大。
- **参数化**：C、网格大小、层数等全部从命令行传入，一次编译多种配置。

## 步骤

### 4.1 定规格

- [x] 选定默认参数（C=32、2 头、4 MLP 分支、8×8 窗口、96 个 key）
- [x] 算出每个窗口的预期访存量：token 读次数、权重读次数、token 写次数、乘加次数
- [x] 写成一张表，作为后面"访存统计合理"的对照基准

结果见下方"规格"一节。

### 4.2 主机侧缓冲区和参数

- [x] `TRaXKernelArgs` 加 token 区域指针、权重指针、block 配置（C、头数、网格宽高、遍数、区域数）；MLP 分支数不设字段，kernel 里用 C/8
- [x] 加命令行参数（`--den-channels`、`--den-width`、`--den-height`、`--den-passes`，定义在 `include/sim-config.hpp`，模拟器和原生程序共用）；头数按 C 查表填（32/64 → 2，96/128 → 4，160 → 8）；区域数固定填 2
- [x] `initilize_buffers` 分配 token 区域和权重缓冲（每一遍一套权重），填随机 float
- [x] 写一个测试 kernel（`riscv/den-args-test`）：把配置、全部 token 和全部权重逐个写进 framebuffer，和原生运行逐像素比较
- [x] 验证：`scripts/m1/phase4-args.sh` 通过（默认配置，模拟和原生 102,400 个像素零差异）

### 4.3 窗口工作区

- [x] 加命令行参数控制栈大小和每 TP 线程数（`--stack-size`、`--max-threads`，0 表示用硬件预设的值）
- [x] 写一个测试 kernel（`riscv/stack-test`，`scripts/m1/phase4-stack.sh`）：在栈上开大数组，写满再读回，结果正确
- [ ] 记录不同栈大小下的主机内存占用
- [ ] 验证：测试 kernel 通过，内存占用在预期范围内

### 4.4 读入、归一化、写出

一个 Swin block 的骨架，不含注意力和 MLP。

- [ ] 取工作项：`i = fchthrd()`，`i % 32 != 0` 的跳过，窗口编号是 `i / 32`（让窗口分散到各 TM，见规格）
- [ ] 窗口编号 → 96 个 key 的坐标（含一圈边框、图像边缘镜像）
- [ ] 从 arena 读 96 个 token（每个 C 个 float）到栈上
- [ ] RMS 归一化（rsqrt 用 `fsqrt` + `fdiv`）
- [ ] 把 64 个 token 写回 arena
- [ ] 验证：原生和模拟的输出一致；load/store 次数等于 4.1 的预期

### 4.5 注意力

- [ ] QK 投影：96×C 的 token × C×32 的权重 → 96×32（矩阵乘，逐元素循环）
- [ ] V 投影：同上
- [ ] 打分：64×96 的点积矩阵（逐行算，不全存，省栈空间）
- [ ] 加位置偏置（从权重缓冲读一张 64×96 的常数表）
- [ ] 多项式 softmax（三次近似，不需要 exp）
- [ ] 加权求和：softmax 权重 × V → 64×32
- [ ] 输出投影：64×32 × 32×C → 64×C，加到残差上
- [ ] 多头：以上按头数重复，每头用不同权重
- [ ] 验证：原生和模拟一致；权重读取次数等于预期

### 4.6 MLP

- [ ] RMS 归一化
- [ ] 每个分支：C→32 矩阵乘 + 偏置 + 激活函数 + 32→C 矩阵乘，结果加到残差
- [ ] 激活函数：`x·(0.5 + y·(0.412 − 0.081·|y|))`，y = clamp(x, −2, 2)
- [ ] 按分支数重复
- [ ] 验证：原生和模拟一致。到这里一个完整 Swin block 跑通

### 4.7 多遍串联

- [ ] barrier 加 L1 invalidate（`UnitThreadScheduler` 在放行时触发本 TM 的 L1 作废），或退回每遍新缓冲
- [ ] 同一个 Swin block 连跑多遍，barrier 分隔，上一遍输出是下一遍输入
- [ ] 验证：原生和模拟一致；每个 barrier 后 DRAM store 数等于预期

### 4.8 测量和记录

- [ ] 写 `scripts/m1/phase4-sweep.sh`，扫真实各层的配置（见规格表），按计算量从小到大跑，再扫网格大小和遍数；跑不动的配置记下实测速率和原因
- [ ] 收每个配置的 L1/L2 命中率、DRAM 带宽、周期数
- [ ] 和 4.1 的预期对照，对不上的写原因
- [ ] 结果记进 `m1-progress.md`
- [ ] 每个数据点能用脚本重跑

## 规格（4.1 的结果）

默认取真实 DLSS RR 第 0 层的 block：C=32 通道、NH=2 个头、NB=C/8=4 个 MLP 分支、头维度和分支宽度 D=32、每窗口 Q=64 个 token、K=96 个 key。

访存约定：

- token 区域按 `[H][W][C]` 排 f32，token (x, y) 在 `base + (y·W + x)·C·4`。
- 每个窗口把 K 个 key 各读一次、每个权重元素各读一次、Q 个 token 各写一次。中间结果都在栈上，不产生访存。
- 同一遍里所有窗口读同一套权重；每一遍有自己的一套（第 p 遍读第 p 套），和真实模型里每层各有权重一致。
- 边框落在图像外的 token 做镜像，每个窗口都读满 K 个。
- 窗口位置固定，不逐帧偏移；W、H 取 8 的倍数，一遍有 (W/8)·(H/8) 个窗口。

每个窗口的预期值：

- 权重元素个数 = 4C + NH·(3CD + QK) + NB·(2CD + D)
  （增益和残差偏置；每个头三个投影矩阵加一张位置偏置表；每个分支两个矩阵加一个偏置）
- load 次数 = K·C + 权重元素个数
- store 次数 = Q·C
- 乘加次数 = NH·(2KCD + 2QKD + QDC) + 2·NB·Q·C·D
- 栈上活跃数据 ≈ (K·C + 2·K·D + Q·C + C·D)·4 字节

| 配置 | load | store | 乘加 | 权重大小 | 栈需求 |
|---|---|---|---|---|---|
| **C=32，NH=2，NB=4（默认）** | **29,952** | **2,048** | **1,835,008** | **105 KB** | **48 KB** |
| C=64，NH=2，NB=8 | 64,000 | 4,096 | 3,932,160 | 226 KB | 72 KB |
| C=96，NH=4，NB=12 | 145,152 | 6,144 | 9,437,184 | 531 KB | 96 KB |
| C=128，NH=4，NB=16 | 218,112 | 8,192 | 14,155,776 | 804 KB | 120 KB |
| C=160，NH=8，NB=20 | 393,472 | 10,240 | 26,738,688 | 1.44 MB | 144 KB |

五行对应真实模型第 0 到第 4/5 层。栈大小必须是 2 的幂：C=32 用 64 KB，C=64/96/128 用 128 KB，C=160 用 256 KB。

对照模拟器日志：

- L1 的 `Total` ≥ 窗口数 × load 次数（`TRaXKernelArgs` 字段和 `.sdata` 里的常量也走 L1，会略多）。
- DRAM 的 `Stores` = 窗口数 × store 次数，再加最后一遍写 framebuffer 的次数。

解读结果时注意：

- f32 权重是真实格式（FP8 加 f16）的 2.7 倍，C=32 时 105 KB 已接近单个 TM 的 L1（128 KB），L1 命中率比真实情况悲观。
- `fchthrd` 按 32 个一块把编号发给 TM。kernel 只让每块的第一个编号对应一个窗口（`i % 32 == 0`，窗口编号 `i / 32`），这样每个 TM 一次只领到一个窗口，窗口在 TM 之间轮流分配，模拟器不用改。窗口数少于 TM 数时仍有 TM 空闲。

## 验收方式

kernel 最后一遍把每个 token 的若干通道打包写进 framebuffer，原生（`std::thread` 多线程）和模拟各出一张 PNG 逐像素比较。做法同 Phase 3 的 `barrier-test`。

## 不在 Phase 4 范围内

- FP8 格式和 tensor core（M2）
- TM 内 scratch / shared memory 单元（M2）
- enc0 的特征采集和 hkpn 的输出滤波（M3）
- 和 PT 的混合运行（Phase 5/6）
