# M1 Phase 4 · 合成 denoiser kernel

模仿 DLSS RR 的 Swin stage 访存形状。标量 f32，随机权重，所有参数（通道数 C、网格大小、层数、头数、MLP 分支数）可配。单独跑通并确认访存统计合理。

**独立 kernel**：和 PT kernel 分开，用 `#if TRAX_KERNEL_TEST_DENOISER` 选入口，makefile 加 `riscv/denoiser-test` target。做法同 `thrdid-test` 和 `barrier-test`。与 PT 合并是 Phase 5 的事。

参考实现：`~/references/d4r/engine/rr/` 下的 `enc1_ref.py`（通用 Swin block）和 `swin_ref.py`（多层泛化）。

## 决定

- **工作区**：加大线程栈（denoiser 跑低 occupancy，比如 4 线程/TP，栈 64–256 KB）。栈访存不产生缓存流量，测的是层间激活和权重的缓存行为，不是窗口内 scratch 争用。M2 的 scratch 单元再补后者。
- **DRAM partition**：缩到 64–128 MB/partition（不影响结果，省主机内存）。
- **barrier 缓存作废**：给 barrier 加 L1 invalidate，让多遍之间的 ping-pong 缓冲正确。做不动退回每遍新缓冲。
- **规模**：先跑 C=16、32×32 网格测速率，再决定是否放大。
- **参数化**：C、网格大小、层数等全部从命令行传入，一次编译多种配置。

## 步骤

### 4.1 定规格

- [ ] 选定默认参数（C=32、2 头、4 MLP 分支、8×8 窗口、96 个 key）
- [ ] 算出每个窗口的预期访存量：token 读次数、权重读次数、token 写次数、乘加次数
- [ ] 写成一张表，作为后面"访存统计合理"的对照基准

### 4.2 主机侧缓冲区和参数

- [ ] `TRaXKernelArgs` 加 arena 指针、权重指针、层配置（C、头数、MLP 分支数、网格宽高）
- [ ] `main.cpp` 加命令行参数（`--den-channels`、`--den-width`、`--den-height`、`--den-layers` 等）
- [ ] `initilize_buffers` 分配 arena 和权重缓冲，填随机 float
- [ ] 缩 DRAM partition（`dram_config.size`）
- [ ] 写一个最小测试 kernel：从 arena 和权重各读一个值写进 framebuffer，原生和模拟一致
- [ ] 验证：测试 kernel 通过

### 4.3 窗口工作区

- [ ] 加命令行参数控制栈大小和每 TP 线程数（`--stack-size`、`--max-threads`）
- [ ] 写一个测试 kernel：在栈上开大数组，写满再读回，结果正确
- [ ] 记录不同栈大小下的主机内存占用
- [ ] 验证：测试 kernel 通过，内存占用在预期范围内

### 4.4 读入、归一化、写出

一个 Swin block 的骨架，不含注意力和 MLP。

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

- [ ] 写 `scripts/m1/phase4-sweep.sh`，扫几种配置（C=16/32、不同网格大小、1/2/3 遍）
- [ ] 收每个配置的 L1/L2 命中率、DRAM 带宽、周期数
- [ ] 和 4.1 的预期对照，对不上的写原因
- [ ] 结果记进 `m1-progress.md`
- [ ] 每个数据点能用脚本重跑

## 验收方式

kernel 最后一遍把每个 token 的若干通道打包写进 framebuffer，原生（`std::thread` 多线程）和模拟各出一张 PNG 逐像素比较。做法同 Phase 3 的 `barrier-test`。

## 不在 Phase 4 范围内

- FP8 格式和 tensor core（M2）
- TM 内 scratch / shared memory 单元（M2）
- enc0 的特征采集和 hkpn 的输出滤波（M3）
- 和 PT 的混合运行（Phase 5/6）
