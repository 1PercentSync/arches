# Phase 7：固定工作量的实验矩阵与 M1 交付

## 对应要求与范围

`m1-phases.md` 要求两种分流方式 × 至少三个分区比例 × 串行/并行，记录周期、各级缓存命中率和 DRAM 带宽，每个数据点能用脚本重跑。`milestones.md` 要求 M1 给出首组混合干扰数据、脚本和一页说明。

本阶段保持 Phase 4–6 的合成 window mixing/channel projection、标量 f32、随机权重和当前硬件模型。没有接入真实 DLSS RR 或 PT guide，也没有新增矩阵单元。新增实验组织、全程统计、匹配缓冲数量的控制组、校验、可追溯记录和图表。

## 实验矩阵

每套 profile 内固定场景、PT 分辨率、弹射、帧数、张量尺寸、窗口、种子、BVH 参数、硬件和缓存维护。只扫描分流方式和 PT 比例。Phase 6 的不同尺寸功能测试不作为比例曲线混用。

| profile | 场景 / PT | 合成张量 | 帧数 | 弹射 |
|---|---|---|---:|---:|
| small | Cornell-box / 32×32 | 16×16 C4，window=4 | 6 | 2 |
| pressure | Sponza / 64×64 | 64×64 C16，window=4 | 6 | 2 |

两套均 seed=1，random 权重，pregen-rays=0，bvh-preset=0，bvh-merging=0，开启 U 选择性维护。pressure 表示较大的场景/合成工作负载，并不预先假定 DRAM 已经饱和。

当前 PT 各帧的相机与每像素路径种子固定，属于重复视图的多帧工作量。denoiser 的源 X 和权重固定，输出按帧缩放以检出旧缓存；这不等同于运动场景或真实视频输入。

每套 profile 运行：

- 全机串行，单套可变缓冲，保留 Phase 5 的生命周期。
- 全机串行，双缓冲，作为主要比较基线。
- TM 分区，PT 请求比例 25%、50%、75%。
- TP 内线程交错，PT 请求比例 25%、50%、75%。

每套八个不同配置，两套共十六个主数据点。每套有六个串并行配对；共享同工作量的双缓冲串行基线，共十二个配对，避免把重复使用的串行结果伪装成不同配置。`comparisons.csv` 逐个列出两份对应的原始 JSON。

TM 的实际比例是 12/46、23/46、35/46，即约 26.09%、50%、76.09%；线程方式是 2/8、4/8、6/8。图表横轴使用实际比例，原始数据同时记录请求比例。

## 双缓冲串行控制

新增 `--serial-buffers=1|2`，默认仍为 1。`serial_kernel()` 在每帧根据配置和奇偶号选择 framebuffer 与 denoiser 张量，算法、全机分相方式和三个 barrier/帧保持原有语义：

```cpp
const bool other = args.serial_buffers == 2 && (frame & 1);
const auto& current = other ? args.denoiser_other : args.denoiser;
pt_kernel(args, other ? args.framebuffer_other : args.framebuffer);
barrier();
run_synthetic_denoiser(current, rank, current.worker_count,
                      1.0f + frame * 0.125f);
```

双缓冲串行与并行都交替使用两套 framebuffer、U、Y、完成计数，固定输入和权重共享。主要 speedup 统一相对双缓冲串行。单缓冲控制组用于观察生命周期差异，不能在不同点任意更换分母。

不同角色 worker 数仍会改变完成计数的分配和写入开销，分流也会改变资源分布；双缓冲控制不等于隔离了所有影响因素。表中记录 `completion_store_bytes`，不把全部差异直接归因为缓存。

## 完整统计与退出尾部

原先的阶段/轮次记录停在最后一个观察边界，仍有 barrier 释放、循环退出和参数读取。现在两种混合模式都输出 schema_version=2：

- `hardware`：core/DRAM 时钟、TM/TP/slot 数、L1 和 L2 容量。
- `work`：总像素、实际光线数、mix/project 元素、名义 MAC、张量与完成计数写字节。
- `totals`：全程 L1/L2 hit、half-miss、miss、uncached，以及 DRAM 请求数和读写字节。
- `tail_metrics`：最后观察边界之后的缓存与 DRAM 计数差值。
- 保留逐阶段/轮次和现有顶层周期、维护周期等字段。

报告在最终 master logs 汇总后生成，不影响硬件执行，不重置 interval logger。串行模式也增加模拟器侧的逐像素唯一写入检查，避免相同图像掩盖重复或遗漏任务。这个检查不增加模拟访存。

脚本核对缓存原始计数、DRAM 读写字节和周期满足：

```python
sum(stage_or_round_counter) + tail_counter == total_counter
sum(stage_or_round_cycles) + tail_cycles == total_cycles
```

命中率先累计原始计数，再计算：

```python
hit_rate = hits / (hits + half_misses + misses)
```

不平均各阶段百分比，不把 half-miss 当作普通 hit，不把 uncached 写入混进这个分母。分母为零时返回无定义值，而不是伪造 100%。

平均带宽使用该数据点记录的实际 core 时钟：

```python
seconds = total_cycles / core_clock_hz
dram_GBs = (read_bytes + write_bytes) / seconds / 1e9
speedup = serial_two_buffer_cycles / parallel_cycles
```

这些是 DRAM 接口的数据请求字节，不是包括全部物理协议开销的总线带宽。带宽变高可能来自相近数据更快完成，不能仅凭平均 GB/s 判断流量增多或硬件饱和。

## 正确性和相同工作量的门槛

每个模拟数据点先通过内置逐帧 double 参考、guard、完成量、每个像素唯一写入、实际 store/字节和 barrier 代数校验，再进入汇总。

额外检查：

1. 每套 profile 单独运行同 ELF 的独立硬件 PT，所有串行/并行 PNG 的 SHA-256 必须与它一致。
2. 原生双缓冲串行检查数值，两种模拟模式最后一帧的 checksum 与其对照；每帧数值仍由模拟器独立参考检查。
3. 所有点的 PT 像素、实际 rays、mix/project 元素、MAC、张量写字节、硬件配置和维护成本必须一致。
4. worker 完成计数写入单独核算，允许其随角色数改变；实际 DRAM 总写入必须严格等于 PT + 张量 + 完成计数。
5. 每套 profile 把 TM 50% 配置重新启动一次独立模拟进程，原始 JSON 的全部字段必须完全一致。它是固定模拟器的确定性检查，不是实机测量的置信区间。

原生软件 PT 与硬件 PT 的已有图像差异没有在本阶段解决；不能把原生张量参考通过解释成原生 PT 图像也通过。主要 PT 集成对照始终是同 ELF 独立硬件 PT。

## 脚本、原始数据和版本记录

`scripts/m1/phase7-matrix.py` 负责完整实验；`m1_metrics.py` 负责独立校验和聚合；`phase7-plots.py` 用 matplotlib 从 CSV 生成 PNG/SVG，无需重新模拟。

正式输出位于 `results/m1-phase7/`：

- `raw/*.json`：每个数据点、原生参考和重复点的原始结果。
- `summary.csv`：完整工作量、周期、缓存计数/比率、DRAM 字节/GB/s、维护与重叠指标。
- `comparisons.csv`：串并行配对。
- `manifest.json`：完整参数和可直接执行的命令、真实运行耗时、结果摘要哈希、校验状态及版本指纹。
- `small.png/.svg`、`pressure.png/.svg`：各比例的加速比、L1/L2 hit、带宽、读流量和完成计数开销。
- `report.md`：全矩阵结果和解释边界。
- `m1-summary.md`：M1 一页说明；正式副本为 `docs/m1-summary.md`。

指纹包括 arches/native/ELF、相关 source tree、Git HEAD/工作区状态与 diff 哈希、DRAM 配置，以及场景 OBJ/MTL、引用的 albedo 纹理和存在的 BVH 缓存。路径严格遵循 `Mesh::swap_path`：MTL 取文件名放在场景目录，albedo 纹理取文件名放在场景的 `textures/` 中。矩阵结束时重新核对，代码、二进制、配置或数据在运行中改变会拒绝完成；实际引用的资源不存在也拒绝继续。此次 Sponza 指纹包含 24 张 albedo 纹理。

结果以 manifest 的 `complete=true` 为完整运行标志；失败数据不会写入最终汇总。每次运行都是新进程和新硬件实例，各自包含冷启动；不会把前一个数据点的模拟缓存当作后一个的热缓存。

## 构建和重跑

在桌面项目根目录的 WSL shell 中：

```bash
export RISCV_CXX=/opt/riscv/bin/riscv64-unknown-elf-g++
export PYTHONDONTWRITEBYTECODE=1
cmake -S . -B build/linux-release -DCMAKE_BUILD_TYPE=Release -DARCHES_BUILD_TESTS=ON
cmake --build build/linux-release --target arches trax phase3-tests phase4-tests phase5-tests phase6-tests --parallel 8
ctest --test-dir build/linux-release --output-on-failure
python3 scripts/m1/phase7-matrix.py \
  --dataset-dir=/mnt/e/Arches/datasets/datasets/datasets --suite=full
```

图表依赖 matplotlib，本机已安装；其他矩阵逻辑只使用 Python 标准库。缺少绘图库时可先安装系统包 `python3-matplotlib`，或用 `--no-plots` 仅生成数据，再运行：

```bash
python3 scripts/m1/phase7-plots.py results/m1-phase7
```

`--suite=smoke` 运行 small 的完整八点矩阵；`--profile=pressure` 可单独重跑较大负载。可指定 `--binary`、`--native`、`--output` 和单进程 `--timeout`。某一个具体数据点的完整独立 arches 命令保存在 manifest，不需要猜测参数。

## 结论的适用范围

本机已测结果（主加速比相对同 profile 的双缓冲串行）：

| 负载 | 双缓冲串行周期 | 已测并行配置 | 并行周期 | 加速比 |
|---|---:|---|---:|---:|
| small | 127370 | thread 75% | 67365 | 1.891× |
| pressure | 607861 | thread 25% | 420023 | 1.447× |
| pressure | 607861 | TM 50% | 420181 | 1.447× |
| pressure | 607861 | thread 75% | 657278 | 0.925× |

Sponza 中 thread 25% 和 TM 50% 只相差 158 周期，约 0.04%，应视为这组已测条件下非常接近的结果，不能扩大为普遍架构优劣。小负载偏向 thread 75%，较大负载的优选比例不同；pressure 的两个 75% PT 点都慢于串行。

pressure 相对 small，PT 像素工作增为 4 倍，denoiser 名义 MAC 增为 102.4 倍，负载平衡确实发生了明显改变。这个事实与资源比例选择变化相符，但还没有隔离各执行与存储因素的独立贡献。

例如 pressure 的 TM 75% 相比串行，L1 命中率更高、DRAM 读流量更少，但总周期仍更多。现有数据足以说明单个命中率或带宽指标不能单独决定整体性能。详细计数、流量和完成计数写入开销见图表与原始 CSV。

数值和图表见[正式报告](../results/m1-phase7/report.md)，M1 交付摘要见[一页说明](m1-summary.md)。本实验只说明当前两套工作负载、三个已测比例、六帧和当前模拟模型的结果，不能声称找到了所有比例的全局最优或无限长流水线稳态吞吐。

分流同时改变发射机会、RT core 分布、缓存共享、同步和完成计数成本。当前数据可以呈现这些条件下的总体收益与存储行为，不能单靠命中率证明单一因果。缓存维护仍是每周期广播一个 32-byte 地址的独立辅助通路，未对实际 GPU 校准；合成输入尚未连接 PT guide。

本次编辑脚本、中间构建、测试日志和对照图在验证后清理，正式代码、文档、可运行程序、原始实验数据及导出图表保留。
