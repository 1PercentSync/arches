# Phase 6：分流、组内同步与多帧 ping-pong

## 范围与文档对应

对应 `docs/m1-phases.md` 的 Phase 6：按 TM 分区或 TP 内线程交错，让第 N 帧 denoiser 与第 N+1 帧 PT 同时运行，连续多帧。本次保留现有合成 denoiser 的 window mixing 与 channel projection，不改成真实 RR 网络。

两种模式都在一个 `riscv/parallel` ELF、同一次模拟中运行。现有 PT、独立 denoiser 和 serial 模式继续可用。正式入口为 `--workload=parallel --parallel-split=tm|thread --pt-share=百分比 --frames=N`。

## 执行顺序与缓冲生命周期

`src/trax-kernel/main.cpp` 的 `parallel_kernel()` 使用以下流水线：

| 轮次 | PT 角色 | denoiser 角色 | 轮次结束 |
|---|---|---|---|
| 启动 | PT 0 | 等待 | 全机 barrier |
| 1 | PT 1 | mixing 0 → 组内 barrier → projection 0 | 全机 barrier |
| 2 | PT 2 | mixing 1 → 组内 barrier → projection 1 | 全机 barrier |
| 3 | PT 3 | mixing 2 → 组内 barrier → projection 2 | 全机 barrier |
| 收尾 | 等待 | mixing 3 → 组内 barrier → projection 3 | 全机 barrier |

启动与收尾都计入总周期。F 帧恰好有 F 次 PT、F 次 denoiser、F 次组内 barrier、F+1 次全机 barrier。启动阶段也只让 PT 角色工作，角色分配在整个运行期间保持固定。

关键代码：

```cpp
if(pt) pt_kernel(args, args.framebuffer);
barrier();
for(uint32_t frame = 0; frame < args.frames; ++frame)
{
    if(pt)
    {
        if(frame + 1 < args.frames)
            pt_kernel(args, ((frame + 1) & 1)
                           ? args.framebuffer_other : args.framebuffer);
    }
    else
    {
        //按 denoiser 组内的连续 rank 分配全部 mixing 元素
        //写 U 与 mixing 完成计数
        denoiser_barrier();
        //按同一套 rank 分配全部 projection 元素
        //写 Y 与 projection 完成计数
    }
    barrier();
}
```

两份 framebuffer，以及两份 U、Y、完成计数使用 `frame & 1` 选择。X、mixing 权重和 projection 权重是只读共享数据，不重复上传。组内同步选择当前帧对应的 U 做维护；全机轮次结束后，两组线程才进入下一轮，保证旧帧已检查完，再覆盖复用槽。

当前合成 denoiser 仍读取固定 X，mixing 输出乘 `1 + frame/8`，逐帧产生不同 U/Y，便于检出旧缓存。PT 相机和随机种子固定，各帧应产生相同图像。PT framebuffer 和合成输入之间还没有实际 guide 数据连接，ping-pong 实现的是帧调度与存储生命周期，真实 RR 数据依赖属于 M3。

## 两种分流与真实资源比例

角色逻辑集中于 `include/parallel-layout.hpp`，主机和设备使用同一实现。

### TM 分区

前 K 个 TM 承担 PT，其余 TM 承担 denoiser：

```cpp
bool pt = tm < pt_units;
den_rank = ((tm - pt_units) * tps + tp) * threads + slot;
```

RTX 2080 预设为 46 TM × 64 TP × 8 线程。50% 时 K=23，两组各有 11776 个线程。每个 TM 有独立 L1，因此两类工作使用不同 TM 的 L1，继续共享 L2、互连和 DRAM。RT core 也按 TM 创建，PT 只能使用 PT TM 的 RT core。

### TP 内线程交错

每个 TP 的八个槽位分配 K 个给 PT，剩余槽位给 denoiser。使用整数公式均匀散布 PT 槽位：

```cpp
bool pt = ((slot + 1) * K / threads != slot * K / threads);
```

例如 K=4：

```text
slot： 0  1  2  3  4  5  6  7
角色：DN PT DN PT DN PT DN PT
```

每个 TM 都有 PT 线程，可以向本 TM 的 RT core 发工作；两类线程共享 TP 发射机会、TM 资源及 L1。与 TM 分区相同的线程占比，并不代表相同的 RT core 分布或相同的资源隔离程度。

denoiser 的编号在角色组内连续：

```cpp
den_rank = (tm * tps + tp) * (threads - K)
         + slot - slot * K / threads;
```

任务仍采用 `task = rank; task < elements; task += den_workers`，确保子集线程覆盖全部元素。空闲 worker 也参加组内和全机同步。

`pt-share` 必须为 1..99。分配单元数量按最接近的整数取整，再限制为至少一个、至多总单元数减一个，确保两组均非空。日志记录实际 worker 数和实际比例：

- TM 的 25% 请求分配为 12/46，实际 26.0869565%。
- TM 的 75% 请求分配为 35/46，实际 76.0869565%。
- TP 槽位的 25%/50%/75% 分别精确为 2/8、4/8、6/8。

## 为什么新增 denoiser 组内 barrier

原 `barrier()` 必须等全机所有线程，还会重置 `fchthrd()` 的任务编号。在并行轮次里，denoiser 完成 mixing 时，PT 可能仍在领取像素任务，因此不能调用现有全机 barrier 来完成这个局部交接。

新增 `denoiser_barrier()` 使用 custom-0、funct3=0、子表第 5 槽，包装为：

```cpp
asm volatile(".insn u 0x0b, %0, 40\n\t"
             : "=r"(value) : : "memory");
```

该指令生成 `MemoryRequest::Type::BARRIER`，地址为 scheduler 的 `GROUP_ADDRESS=8`。TP 沿用整线程停车、等待较早异步结果、匹配 barrier 返回再唤醒的机制。地址 4 的原全机 barrier 继续独立工作。

硬件分两级：

1. 每个 TM 的 `UnitThreadScheduler` 收集本 TM 应到达的 denoiser worker。TM 分区中 PT TM 的预期人数为零；线程交错中每个 TM 的预期人数为 `64*(8-K)`。
2. 每个参与 TM 到齐后，向新增 `UnitDenoiserBarrier` 发一个请求。中央控制器等参与 TM 全到达、本组 store 排空、维护延迟到期，再向各 TM 返回代数，由本地 scheduler 唤醒组员。

请求网络、返回网络与逐周期状态机都真实参与模拟。组内同步不会写全局工作寄存器，也不会丢弃 TM 内尚未用完的 PT 任务块。每轮结束的全机 barrier 才重置下一帧 PT 的工作编号。

本地释放组内等待者时暂缓读取新请求，避免下一代请求混入旧等待列表；等待下一代期间仍按正常路径服务 PT 的任务分配。

## 组内写入排空与缓存可见性

不能让 denoiser 的组内 fence 等待所有 PT store。模拟器在初始化时登记两套 U、Y、完成计数的可写地址范围。普通 STORE 在 TP 发出时判断地址，设置 `denoiser_store` 标记，并增加独立的 `denoiser_stores_in_flight`。该标记跟随请求穿过缓存与 crossbar，即使地址已变成分区局部地址也不丢失。

DRAM 接受该 store 并更新后端数据后，分别减少全机 store 计数和被标记的 denoiser store 计数。组内 barrier 只等待后者归零；全机 barrier 仍等待全机计数归零。这里的“排空”沿用项目已有语义，表示 DRAM 接口已接受并更新后端数据，不表示全部物理 DRAM 命令执行完毕。

组内到齐后，模拟器在一个周期所有 unit 并行更新结束的位置，对当前槽的 U 选择性失效 L1/L2 sector。所有 denoiser 线程此时仍停在组内 barrier，PT 继续执行。L2 先按 crossbar 分区边界分块并转换为分区局部地址。

延迟与 Phase 5 一致：每周期广播一个 32-byte 地址，组员等待扫描成本到期后才放行。这个简化模型把广播维护当作独立辅助机制，没有额外占用普通 cache 请求端口；维护吞吐和端口假设未对真实 GPU 校准。PT 不访问 U，因此不会与 U 的消费者在数据生命周期上重叠。

双缓冲不会自动保证缓存一致。第三帧复用槽 0 时，仍需要上述维护；反向验证能直接检出这一点。

## 正确性检查与统计含义

每轮全机同步后，两组都停止，store 已更新 DRAM，主机读取相应帧的数据并检查：

- **PT 唯一覆盖**：设备每次发出 framebuffer store，模拟器侧按槽位和像素累加原子计数；对应帧完成时，每个像素必须恰好写一次，再清零该槽的计数。这些计数只用于主机验证，不产生模拟访存或指令。
- PT 的 alpha、各帧 hash 必须正确，最终 PNG 与同 ELF 独立硬件 PT 的 PNG 字节完全一致。
- 每一帧的 U/Y 都与独立 double 参考比较，检查只读输入/权重、全部 guard 和逐 worker 的完成计数。
- 每轮 DRAM store 和写字节严格等于该轮 PT 像素写入，以及该帧 denoiser 的张量/完成量写入之和。
- 检查 F+1 个全机边界、F 个组内代数，最终本组在途 store 为零。

每个 `parallel-result.json` 保存轮次的 PT 帧号、denoiser 帧号、工作量、实际光线数、周期、L1/L2 hit/miss/half-miss 原始计数、DRAM 读写字节、hash 与 checksum。首轮表示启动，最后一轮表示收尾，`-1` 表示该轮没有对应角色的帧工作。

轮次周期从上次观察边界算到本次，包含上一次 barrier 释放和当前轮次同步等成本。最后一次边界之后的释放与退出计为 `tail_cycles`。轮次周期之和加 tail 必须严格等于总周期。维护成本已包含在总周期，不能重复相加。

缓存/DRAM 计数是该重叠轮次的合计，不把共用资源流量错误归因给某一个负载。周期统计取累计快照，不影响原有 interval logger。

**实际重叠证据**：记录每个周期是否有 TP 发出 PT `traceray` 请求，以及是否发出合成张量范围内的 load/store。两者同时出现，`overlap_issue_cycles` 加一。它是严格的“请求同周期发出”计数，是存在执行重叠的证据；它不是总重叠时长、利用率或加速比。两种负载在不同周期发出请求时，也可能仍在同时等待或执行。

原生 parallel 使用 4 个虚拟 TM × 1 TP × 8 线程，共 32 个 std::thread，按相同角色公式执行，并检查两槽最后保留的帧。原生用于数值/同步验证，不与模拟器的硬件周期或主机运行时间比较。原生与硬件 PT 多次弹射图像的既有差异仍未定位，不能宣称原生 PT 逐像素对照通过。

## 2026-11-02 验证结果

RTX 2080 预设，1.515 GHz；PT 为 Cornell-box、32×32、bounces=2，每帧 1024 像素、2751 条光线。以下是功能/重叠用例，不代表真实 RR 网络性能：

| 模式 | 请求 PT 比例 | 实际 PT 比例 | 帧数 | 合成张量 | 周期 | 请求同周期计数 |
|---|---:|---:|---:|---|---:|---:|
| 同 ELF 串行 | 全机分相 | 全机分相 | 4 | 16×16 C4 random | 82611 | 0 |
| TM | 50% | 50% | 4 | 16×16 C4 random | 65006 | 2339 |
| thread | 50% | 50% | 4 | 16×16 C4 random | 52990 | 3520 |
| TM | 25% | 26.09% | 3 | 6×9 C3 random | 39779 | 1652 |
| thread | 25% | 25% | 3 | 6×9 C3 random | 39951 | 1501 |
| TM | 75% | 76.09% | 4 | 32×32 C8 random | 98242 | 2033 |
| thread | 75% | 75% | 4 | 32×32 C8 random | 63616 | 4589 |
| thread | 50% | 50% | 2 | 16×16 C4 identity | 36946 | 1470 |

相同四帧小用例下，串行/两种并行模式的 PT、张量计算和实际完成计数写入总量相同；TM 相对本次串行基线约 1.27×，thread 约 1.56×。这仅是当前小场景和合成尺寸的结果。串行使用原 Phase 5 单套可变张量，parallel 使用两套 ping-pong 可变张量；资源分布和缓冲生命周期均属于模式差异。Phase 7 做归因分析时需说明这些条件。

这里重新测量了同一 ELF 的当前串行基线。PT 函数抽取和 ELF 指令布局会改变少量执行开销，不能拿旧版本 Phase 5 的历史周期直接作为当前比较基准。

关闭 `--serial-cache-maintenance=0` 的四帧 TM 50% 反向用例：第 0/1 帧使用不同的新槽，均通过；第 2 帧首次复用槽 0 时读到旧 U，校验失败且程序返回非零。启用维护则四帧全部通过。

Phase 3–6 四组 CTest 全部通过。新增硬件测试覆盖 12 轮组内同步、迟到 TM、本组 store 排空、全机仍有 PT store 时继续放行、维护延迟，以及全局和 TM 本地 PT 任务状态不被重置。角色测试覆盖两种布局、1/25/50/75/99% 请求比例，逐个检查连续 rank 唯一覆盖。独立 denoiser 和原串行 ELF 的端到端回归也通过。

## 构建与重跑

在桌面项目的 WSL shell 中：

```bash
export RISCV_CXX=/opt/riscv/bin/riscv64-unknown-elf-g++
cmake -S . -B build/linux-release -DCMAKE_BUILD_TYPE=Release -DARCHES_BUILD_TESTS=ON
cmake --build build/linux-release --target arches trax phase3-tests phase4-tests phase5-tests phase6-tests --parallel 8
ctest --test-dir build/linux-release --output-on-failure
python3 scripts/m1/phase6-parallel.py \
  --dataset-dir=/mnt/e/Arches/datasets/datasets/datasets --suite=full
```

脚本只依赖 Python 标准库、make 和已安装工具链。`smoke` 跑两种 50% 四帧模式、同 ELF 串行基线和旧槽反向验证；`full` 再增加非二次幂形状、其他比例、奇数帧数和单位矩阵。结果写入 `results/m1-phase6` 的逐配置 JSON、summary.csv、manifest.json，临时日志和 PNG 自动清理。可用 `--binary`、`--native`、`--output` 和 `--timeout` 自定义路径/超时。

单次运行示例：

```bash
make -C src/trax-kernel riscv/parallel
./build/release/arches --workload=parallel --parallel-split=thread \
  --pt-share=50 --frames=4 \
  --dataset-dir=/mnt/e/Arches/datasets/datasets/datasets \
  --scene-name=cornell-box --framebuffer-width=32 --framebuffer-height=32 \
  --bounces=2 --denoiser-height=16 --denoiser-width=16 \
  --denoiser-window=4 --denoiser-channels=4
```

输出 `parallel-result.json` 和最后一帧的 `arches-out.png`。framebuffer 宽必须是 4 的倍数、高必须是 8 的倍数；frames 为 2..1024；张量尺寸继续采用 Phase 4 限制。

本次保留正式源码、测试、文档、可运行程序和实验记录；编辑脚本、中间构建、日志及对照图在验证后清理。Phase 7 的完整性能实验与归因分析尚未作为本次完成项。
