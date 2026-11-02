# Review: phase1_Andy 分支（3becbb4, e93bb20）

## 总体

两个提交完成了 M1 Phase 3 补强到 Phase 7 的全部工作。barrier 修复了真实 bug，denoiser 的骨架选择正确，串行/并行/分流的执行框架完整，测试覆盖了关键正确性边界。代码能跑，结果可重现。

以下反馈分三类：需要修的问题、建议简化的部分、和实验设计上的顾虑。

---

## 1. 需要修的

### 1.1 barrier 修复（接受，已确认是真 bug）

以下四处修的是我们 Phase 3 的真实缺陷，应合入 master：

- **`MemoryRequest::Type::BARRIER` + `barrier_waiting`**：我们原来只靠 rd 的 pending 位挂起线程。如果 barrier 后面的指令不读 rd（比如 rd=x0），线程会越过 barrier。独立的整线程等待状态才是正确的。
- **RELEASE 期间暂停接收新请求**：快线程的下一轮到达会混入正在释放的列表。
- **`asm volatile` 加 `"memory"` clobber**：否则编译器可以把普通访存重排过同步点。
- **atomic regfile 背压保护**：返回路径满时不应覆盖未取走的请求。

### 1.2 denoiser 形状与实验规模

当前 denoiser 和实验的尺寸不足以产生有意义的缓存争用数据。详见第 3 节。

---

## 2. 建议简化的

以下不影响正确性，但增加了维护成本和阅读难度。

### 2.1 三个相同的 ELF

`riscv/serial`、`riscv/parallel`、`riscv/denoiser` 和 `riscv/kernel` 用同一条编译命令、同样的源、没有 define 差异，workload 是运行时参数。模拟器还加了逻辑去按 workload 名找这三个文件。建议只保留一个 `riscv/kernel`，删掉重复目标和自动选择逻辑。

### 2.2 TP 里的验证钩子

TP 的 store 路径上每次都对两个 framebuffer 槽做地址范围检查、对 denoiser 读写范围做线性扫描，维护主机侧的每像素写入计数。这让硬件单元认识了工作负载的概念。`fchthrd` 的语义已经保证每个像素只分配一次；如果需要额外检查，在主机侧对最终图像做逐像素校验即可（模拟结束后从 DRAM 读回），不需要嵌入 TP 的时钟路径。

### 2.3 完成计数 store

kernel 里每个 worker 每阶段写一次完成计数到模拟内存。这些是真实的 store，改变了被测的 DRAM 写流量，需要额外字段 `completion_store_bytes` 来解释差异。线程完成了多少个元素可以在主机侧从 `fchthrd` 的分配逻辑直接算出，不需要额外的模拟访存。

### 2.4 多层验证

guard 值、NaN 预填、只读输入 memcmp、逐帧 framebuffer 哈希比对、每个 barrier 处四套 log 快照核对 store 数、JSON 的 `tail_metrics` 做"阶段加尾部等于全程"的对账、`m1_metrics.py` 再校验一遍。这些层层叠加，一两层就够了。建议保留 double 参考比较和最终的 DRAM store 数核对，删掉其余。

### 2.5 参数墙

`DenoiserHost` 里 H/W ≤ 4096、C ≤ 1024、总量 ≤ 128 MiB，`sim-config.hpp` 里 frames 限 2 到 1024、pt-share 限 1 到 99。整除性检查合理，其余是拍脑袋的上限，不需要。

### 2.6 缓存失效的成本模型

"每周期广播一个 32 字节地址"这个模型是假设的，不是来自任何真实硬件的数据。作为占位可以接受，但它贯穿了 observer 机制、JSON 字段和三份文档，耦合度太高。建议简化为一个可配置的固定惩罚周期数，和失效本身的正确性逻辑解耦。

### 2.7 文档

四份 phase 文档加总结加进度接近 700 行。每段都带"不代表真实 RR 性能""不能据此宣称""仅说明已测条件"之类的对冲句。实质内容压缩到三分之一不会丢任何信息。

### 2.8 脚本的可追溯性仪式

`phase7-matrix.py` 算源码摘要、资产 sha、comparisons.csv 配对表。manifest 有用，其余可以删。

### 2.9 代码风格

第二个提交大面积使用 4 空格缩进、`a=b` 不留空格、一行多语句，和仓库的 tab 风格不一致。

---

## 3. 实验设计的顾虑

### 3.1 denoiser 的形状和 DLSS RR 的差距

d4r 文档（`docs/native-kernels.md`、`docs/rr-engine.md`）给出的 RR 结构：

- 6 个 Swin 编码器加 5 个解码器的 U-Net。
- 每个 Swin 块：norm → QV 投影（C×C）→ 仅位置注意力（bias + Q·Qᵀ）→ softmax → PV → 残差 → norm → MLP（C → 4C → C）→ 残差。
- 编码器之间 2×2 patch merge，解码器 patch expand 加 skip。
- 通道数从 32（enc0，像素分辨率，4×4 窗口）到 256（深层），逐层翻倍。
- 1080p 下 enc0 的激活就有 1920×1080×32 通道 ≈ 66 MB（FP8），远超任何预设的 L2。

当前合成 denoiser 的差距：

| 特征 | RR | 当前 |
|---|---|---|
| 层数 | 11 层 U-Net | 1 层 |
| 每层操作 | QV投影 + 注意力 + MLP(C→4C→C) | token 混合 + 通道投影(C→C) |
| 激活规模 | enc0 ≈ 66 MB (FP8, 1080p) | 最大 0.25 MB (f32, 64×64×16) |
| 权重流量 | 每层各自的权重，每帧读 11 遍 | 1 份混合 + 1 份投影 |
| 金字塔 | patch merge/expand 跨分辨率 | 无 |

Phase 4 文档里写了"不能据此宣称已经复现大型 RR 网络的 L2 争用"，这是对的。但 Phase 7 在同样的尺寸上做了实验并报了加速比，这些数字缺乏实际意义。

### 3.2 PT 的工作量太小

Phase 7 的 pressure 档 PT 是 sponza 64×64，只有 4096 个像素。2080 预设有 23552 个硬件线程，大部分线程在 PT 阶段没活干。Phase 1 的弹射扫描已经证明，1024×1024 的 sponza 才有明显的缓存压力（L1 从 93% 降到 69%，DRAM 从 25% 升到 44%）。在 64×64 上测混合负载的干扰，拿不到有意义的数据。

### 3.3 加速比的归因

pressure 档报的 1.45× 加速更可能来自负载均衡（PT 填不满机器，把线程让给 denoiser 等于白送吞吐），而不是缓存干扰的减少。要区分这两者，至少需要把 PT 的像素数提到远超线程数，让所有线程在 PT 阶段都有活干。

### 3.4 建议

- 保留当前尺寸作为快速回归测试（几十秒能跑完的冒烟用例）。
- 在有意义的尺寸上重跑 Phase 7：PT 至少 256×256（sponza, bounces=2），denoiser 至少三级金字塔、激活超过 L2。
- milestones.md 要求 M1 是"最小混合负载"和"保底提交"，不要求精确对齐 RR。上述调整在 M1 的范围内。

---

## 4. 有用的新增件清单

以下是建议保留或合入的部分：

- barrier 的四处修复（1.1 节）
- `synthetic-denoiser.hpp`（计算 helpers）
- `denoiser.hpp`（kernel 侧入口）
- `parallel-layout.hpp`（分流逻辑）
- `UnitCacheBase::invalidate_range`（缓存失效原语）
- `UnitDenoiserBarrier`（组内 barrier 单元）
- kernel 的 `serial_kernel` 和 `parallel_kernel` 入口
- `denoiser_barrier()` 指令和原生侧的 condvar 实现
- Phase 7 的 `phase7-matrix.py`（实验矩阵脚本骨架）
