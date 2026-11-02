# Phase 5：同一个 ELF 内的串行多帧混合

## 对应的文档要求

`docs/m1-phases.md` 的 Phase 5：PT 和 denoiser 放在同一个 ELF，按 PT → barrier → denoiser → barrier → 下一帧 PT 的顺序连续运行多帧。

按用户要求保留 Phase 4 的合成计算结构：window mixing + channel projection。本阶段完成串行混合基线，不把它称为真实 DLSS RR，也没有让合成张量读取 PT 的图像或 guide。它们共享同一套硬件、缓存和 DRAM，但两套计算输入仍然独立。

## 为什么一定要同一个 ELF、同一次模拟

如果先启动一次 arches 跑 PT，退出后再启动一次 arches 跑 denoiser，第二次运行会重新创建缓存，观察不到 PT 留在缓存里的场景数据与 denoiser 的激活/权重相互替换的影响。把两个独立运行的周期相加，也不能得到连续帧的真实串行基线。

现在 `--workload=serial` 自动选择 `src/trax-kernel/riscv/serial`。一个 ELF 包含 PT 和合成 denoiser，模拟器只初始化一次。场景、BVH、权重、张量、framebuffer 各分配一次；每帧复用相同地址，L1/L2 替换状态继续保留。

## kernel 的实际执行顺序

`src/trax-kernel/main.cpp` 中新增：

```cpp
inline static void serial_kernel(const TRaXKernelArgs& args)
{
    const uint32_t id = thrdid();
    const auto& a = args.denoiser;
    const uint32_t rank = denoiser_worker_rank(
        a, tm_index(id), tp_index(id), thread_index(id));
    for(uint32_t frame = 0; frame < args.frames; ++frame)
    {
        kernel(args);
        barrier();
        run_synthetic_denoiser(a, rank, a.worker_count,
                               1.0f + frame * 0.125f);
    }
}
```

`kernel(args)` 就是既有多次弹射 PT。它仍然用 `fchthrd()` 动态领取像素工作。PT 的相机与随机种子在各帧相同，便于比较固定工作量下的冷缓存、后续帧缓存和负载干扰；这不是相机运动实验。

`rank` 是当前硬件线程在线性 worker 空间里的编号。合成 denoiser 的元素任务为 `rank, rank+worker_count, ...`，任务数小于硬件线程数时，空闲线程不做张量计算，但仍执行同步。

`run_synthetic_denoiser()` 内部已有两个 barrier，因此完整一帧是：

```text
PT
  → barrier A：全机 PT 完成，store 已落到 DRAM
window mixing：U = scale(frame) × A × X
  → barrier B：U 写完；串行模式对 U 执行选择性缓存失效
channel projection：Y = U × W
  → barrier C：本帧完成，允许下一帧 PT 开始
```

每帧三次全机 barrier，四帧共十二次。外层没有额外重复添加 denoiser 结束 barrier。每次同步仍重置全局工作编号并丢弃每个 TM 缓存的旧任务块，因此下一帧 PT 的 `fchthrd()` 从零重新领取。

必须让全机线程执行相同帧数和相同 barrier 顺序。一个没有任务的线程提前退出，也会让其余线程永远等不到它。

## 多帧正确性的关键：同步不等于缓存一致

原有普通 store 绕过 L1/L2，写入 DRAM 时不更新缓存内的旧副本。第一次投影读取 U 后，U 的数据留在缓存里；第二帧 mixing 在相同地址写入新 U，即使 barrier 等到所有 store 落地，第二次投影仍可能从缓存读到上一帧 U。

这有三个不同条件：

1. 线程都完成了阶段计算。
2. 发出的 store 已更新 DRAM 后端数据。
3. 后续 load 不会命中旧缓存副本。

Phase 3 的 barrier 保证前两项。Phase 5 必须另外处理第三项。这里没有清空整个缓存，也没有每帧换新地址：只在 barrier B 对 U 对应的 sector 做失效，保留 BVH、材质、X、A、W 等缓存和替换状态。Y、完成计数、framebuffer 在本工作负载中只有设备写入和主机检查，没有设备端后续读取，所以不需要同样的失效操作；今后增加消费者时必须重新审查。

`UnitCacheBase::invalidate_range(begin, bytes)` 查找范围覆盖的 sector，清除匹配 tag 的 valid 位。它不写入新值、不修改 DRAM，也不清除相邻未覆盖 sector。下一次真正 load U 时仍需经过正常 miss 路径，从 DRAM 取回新值。L2 的地址已去掉 crossbar partition bits，因此先按分区边界分块，再对对应 L2 的局部地址失效。

## 缓存维护在哪里执行、成本怎么算

最后到达的 TM 在 DRAIN 状态等 `stores_in_flight == 0` 后，请求一个可选的阶段观察回调。回调在模拟器当前周期的所有并行 unit 更新完成之后执行，此时全机线程仍停在 barrier，不会与 cache 更新线程同时修改 tag。这个接口在普通 PT 和独立 denoiser 模式中没有启用。

回调读取统计和输出，检查结果，并在 mixing 边界选择性失效 U。随后模拟器继续走模拟周期；scheduler 必须等待维护延迟到期，才能重置工作编号、增加 barrier 代数并释放线程。

维护延迟使用明确的模型假设：**每周期广播一个 32-byte sector 地址到各缓存**，各缓存并行执行对应 tag 检查。U 的地址按 sector 对齐，所以每帧维护周期为 `ceil(4*elements/32)`，首次没有旧 U 也要支付扫描成本。这是同步点维护辅助机制的简化时序模型，不是测得的 NVIDIA 缓存维护吞吐量，也没有新增一条 RISC-V flush 指令。未来 Phase 6/7 做公平性能比较时，需要保持相同的可见性规则和成本假设，或一致地替换整个模型。

主机 double 参考、JSON 写入和 direct_read 的耗时仅增加运行本模拟器的真实等待时间，不计入被模拟程序周期。维护延迟和 barrier 释放延迟都计入模拟周期。各阶段统计取累计计数快照，不重置普通 interval logger 的计数。

## 为什么让各帧的合成结果变化

如果每帧 X 和计算完全一样，第二帧读到旧 U 也可能得到正确的 Y，测试就无法发现缓存问题。这里保持地址、权重和源 X 不变，在 mixing 写 U 前乘以：

```cpp
scale(frame) = 1.0f + frame * 0.125f;
```

四帧分别为 1、1.125、1.25、1.375。它们可以被二进制浮点精确表示。相对于原来的 mix 循环，只增加每个输出元素一次标量乘法，不增加每帧上传输入或重新分配缓冲。

主机参考计算也接收该 scale。每一帧的 U 和 Y 都与独立 double 参考比较，而不只检查最后一帧。随机权重仍是固定种子生成的合成权重，不是训练结果。

## 实际检查了什么

模拟器在每次全机同步、store 排空之后取快照，报告 `serial-result.json`：

- PT：本阶段 DRAM store 必须等于像素数，RGBA alpha 必须全部写入；固定输入下各帧 framebuffer hash 必须相同；记录真实 RT core 光线数。
- mixing / projection：每阶段 store 必须等于 `elements + active_workers`，其中后者是逐 worker 的完成量写入；写字节数必须等于 store 数乘四。
- 每帧 projection 结束：检查全部 U/Y、全部输入和权重未被篡改、全部 guard、逐 worker mixing/project 完成量。
- 保存每阶段周期和 L1/L2 hit/miss/half-miss 原始计数、DRAM 读写字节、维护周期与实际失效 sector 数、输出 checksum。
- 最终必须恰好得到 `frames*3` 个阶段边界，任何校验失败使程序返回非零。

原生 serial 程序执行同样的多帧循环并验证最后一帧张量，重跑脚本再对照模拟最后一帧 checksum。模拟器的逐帧验证更严格。

额外运行同一 ELF 的独立 `--workload=pt`，输出 PNG 必须与混合模式的 PT PNG 字节完全相同，防止混合执行改变原有硬件 PT 的结果。

当前 Cornell-box、32×32、bounces=2 用例中，原生软件 PT 与硬件 PT 的图像存在差异；混合 PT 与独立硬件 PT 完全一致。这说明该差异不由多帧混合循环引入，但尚未定位它在多次弹射路径中的具体来源，不能宣称已通过原生 PT 的逐像素正确性校验。JSON 用 `native_pt_png_matches` 明确记录这个限制，不用宽松像素误差阈值掩盖它。

## 2026-11-02 本机验证结果

RTX 2080 预设：46 TM × 64 TP × 8 线程，23552 个 worker。PT 使用 Cornell-box、32×32、bounces=2。所有用例的 PT 每帧完成 1024 像素、发出 2751 条光线；mix/project 阶段没有 PT 光线。

| 合成张量 | 帧数 | 总周期 | 其中维护周期 | DRAM 读字节 | DRAM 写字节 |
|---|---:|---:|---:|---:|---:|
| random 16×16、C=4、window=4 | 2 | 50319 | 256 | 129312 | 40960 |
| random 32×32、C=8、window=4 | 4 | 103865 | 4096 | 281120 | 540672 |
| random 6×9、C=3、window=3 | 4 | 53145 | 84 | 119712 | 26752 |
| identity 16×16、C=4、window=4 | 2 | 50319 | 256 | 129312 | 40960 |

这几组用于正确性与串行基线验证，不足以代表大型真实 RR 网络的压力；后续性能实验仍需按文档选择适当场景和张量规模。

两帧随机小用例的阶段明细：

| 帧编号 | PT 周期 | mix 周期 | project 周期 | Y checksum |
|---|---:|---:|---:|---:|
| 0 | 16210 | 9135 | 4874 | 0.43635936081409454 |
| 1 | 8723 | 5860 | 4809 | 0.4909043041989207 |

冷启动帧保留在总周期中。第一帧阶段之和为 30219，第二帧为 19392，末次 barrier 释放与退出尾部为 708，合计 50319。阶段周期从上一个观察边界到本次观察边界，包含前一 barrier 的释放成本；mix 后的维护时间计入随后的 project 区间。`maintenance_cycles_after_boundary` 是成本发生的位置说明，已经包含在总周期中，不能再加一遍。第一段 PT 还包含启动成本，阶段列不能直接当成纯计算函数成本。

反向验证设置 `--serial-cache-maintenance=0`：第一帧通过，第二帧 projection 仍得到第一帧 checksum `0.43635936081409454`，与第二帧参考不符，程序返回失败。启用维护后得到 `0.4909043041989207` 并通过。说明测试确实检出了同地址复用的旧缓存问题。

硬件/单元回归三组全部通过：原 Phase 3 线程停车、异步结果、12 轮同步与背压；新增 12 轮带维护延迟的 barrier；Phase 4 的参考和尺寸；Phase 5 的部分 sector/跨块失效保留邻居、四帧复用和拒绝旧结果。

## 如何重跑

在桌面项目仓库根目录的 WSL shell 中：

```bash
export RISCV_CXX=/opt/riscv/bin/riscv64-unknown-elf-g++
cmake -S . -B build/linux-release -DCMAKE_BUILD_TYPE=Release -DARCHES_BUILD_TESTS=ON
cmake --build build/linux-release --target arches trax phase3-tests phase4-tests phase5-tests --parallel 8
ctest --test-dir build/linux-release --output-on-failure
python3 scripts/m1/phase5-serial.py \
  --dataset-dir=/mnt/e/Arches/datasets/datasets/datasets --suite=full
```

脚本使用 Python 标准库、make 和已有 C++ 工具链；不下载模型或软件包。每个用例执行原生 mixed、模拟 mixed、独立硬件 PT，并执行一次禁用维护的预期失败用例。`--suite=smoke` 只运行两帧随机用例与反向验证。输出正式的逐阶段 JSON、`summary.csv` 和准确命令 `manifest.json`；脚本自身的运行日志和对照图使用自动清理的临时目录。

手动单次运行：

```bash
make -C src/trax-kernel riscv/serial
./build/release/arches --workload=serial --frames=4 \
  --dataset-dir=/mnt/e/Arches/datasets/datasets/datasets \
  --scene-name=cornell-box --framebuffer-width=32 --framebuffer-height=32 \
  --bounces=2 --denoiser-height=16 --denoiser-width=16 \
  --denoiser-window=4 --denoiser-channels=4
```

该命令在当前目录写 `serial-result.json` 和末帧 `arches-out.png`。`--frames` 在 serial 模式必须为 2..1024；现有 PT 采用 4×8 tile，serial 模式要求 framebuffer 宽是 4 的倍数、高是 8 的倍数。张量仍使用 Phase 4 的形状限制。

## 下一阶段的边界

Phase 5 使用所有线程先 PT 后 denoiser；这里没有 TM 分区、TP 交错或 ping-pong。Phase 6 必须给两个任务分配线程子集，并重做任务编号及同步安排，不能只让部分线程直接调用现在包含全机 barrier 的 `run_synthetic_denoiser()`。本阶段保留的总周期和逐阶段计数是之后比较并行收益的串行基线。
