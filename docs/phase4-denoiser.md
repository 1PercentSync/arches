# M1 Phase 4 · 独立合成 denoiser

## 范围

这是窗口局部的合成标量 f32 负载，不是训练过的降噪网络，也不是完整 Swin attention 或 DLSS RR。输入直接按窗口排列，不计算图像打包、Q/K/V、softmax、shifted-window、归一化或矩阵单元。当前只运行一个新鲜 stage，不运行 PT 混合、多帧或旧地址复用。

## 计算与布局

设窗口边长为 M，S=M*M，通道数 C。H/W 必须被 M 整除，窗口数为 (H/M)*(W/M)，元素数 E=H*W*C。输入 X、中间 U、输出 Y 使用 `[window][token][channel]` 布局。A 使用 `[target token][source token]`；W 为连续读取单个输出通道所需权重的 `[output channel][input channel]`。

```
U[w,t,c] = sum_s A[t,s] * X[w,s,c]
Y[w,t,o] = sum_c W[o,c] * U[w,t,c]
```

A/W 都是输入无关的固定随机矩阵，因此这里只模拟局部位置混合与通道投影的访存形状。没有非线性、发光或图像质量含义。`identity` 模式令 A/W 为单位矩阵，应精确复现 X。

纯计算 helpers 在 `include/synthetic-denoiser.hpp`。`src/trax-kernel/denoiser.hpp` 用 `thrdid()` 解包 TM/TP/线程身份并转为连续 rank，按 `task=rank; task<E; task+=workers` 分配每个输出元素。所有线程（包括空闲线程）经过两次全机 barrier。激活和权重在模拟全局内存，不使用大型私有栈数组或未模拟的 scratch。

宿主端固定种子生成 [-1,1] 输入，位置混合权重按 S 缩放，通道权重按 C 缩放。每个缓冲两侧各有 8 个元素的 guard。U/Y 初始为 NaN，完成计数初始为 0。每个活跃 worker 每阶段写一次完成量；这部分控制流量也计入模拟耗时。

## 工作量与校验

- MAC 数：E*(S+C)；按乘法和加法各算一次则为两倍 FLOP。
- 名义标量读取数：2*MAC。这是源级公式计数，不等同于编译后 load 数，更不等同于 DRAM 字节数。
- 张量 store：2*E；完成量 store：2*min(E,workers)。当前 kernel 普通 store 都是 4 字节，实测 DRAM stores/bytes 必须与这两个量的和严格一致。
- 宿主用独立的三维循环和 double 累加计算 U/Y 参考值，逐元素比较，容差为 `1e-5 + 1e-4*abs(reference)`。
- 检查所有结果有限、未写元素、所有 guard、只读输入/权重，以及每个 worker 的精确完成量。
- 输出 `denoiser-result.json`，包括完成量、MAC、校验误差、周期、缓存计数、DRAM 读写和校验和；不生成 PNG。原生报告 cycles=0 表示没有被模拟的周期统计，不表示 CPU 零开销。

## 构建与运行（已验证 WSL/Linux）

```bash
export RISCV_CXX=/opt/riscv/bin/riscv64-unknown-elf-g++
cmake -S . -B build/linux-release -DCMAKE_BUILD_TYPE=Release -DARCHES_BUILD_TESTS=ON
cmake --build build/linux-release --target arches trax phase3-tests phase4-tests --parallel 8
ctest --test-dir build/linux-release --output-on-failure
python3 scripts/m1/phase4-denoiser.py --suite full
```

脚本只依赖 Python 标准库和 make，不下载模型或 Python 包，不需要场景数据。它编译独立的 `riscv/denoiser` ELF，不覆盖已提交的 PT kernel；逐配置运行原生和模拟，校验完整结果，并生成 `summary.csv` 和包含准确运行命令的 `manifest.json`。默认结果目录为 `results/m1-phase4`，可用 `--output` 改写。`--binary`、`--native` 可指定程序路径，`--timeout` 为每次运行的超时。

单次手动运行：

```bash
make -C src/trax-kernel riscv/denoiser
./build/release/arches --workload=denoiser --denoiser-height=16 --denoiser-width=16 --denoiser-window=4 --denoiser-channels=4 --denoiser-pattern=random --denoiser-seed=1
```

模拟器自动寻找源码目录旁的 denoiser ELF，也可用 `--kernel-path` 显式指定。`--workload=pt` 是默认模式。尺寸必须为正且整除窗口，H/W≤4096、窗口边长≤64、C≤1024，带 guard 的总分配≤128 MiB，并受模拟器 256 MiB 读回地址窗口约束。超限或无效配置返回失败。

## 2026-11-01 本机实测

RTX 2080 预设，46 TM * 64 TP * 8 线程，共 23552 个 worker。所有配置的原生与模拟都通过 double 参考校验；单位矩阵误差为零。数字包含全机启动、两个 barrier、参数访问和完成量记录，不是纯矩阵计算成本。

| 配置 | 元素数 | MAC 数 | 模拟周期 | L1 hit% | L2 hit% | DRAM 读字节 | DRAM 写字节 | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| identity-16x16-c4-w4 | 1024 | 20480 | 15688 | 95.41 | 49.78 | 9376 | 16384 | 0 |
| random-6x9-c3-w3 | 162 | 1944 | 7729 | 97.42 | 58.02 | 1856 | 2592 | 3.51e-08 |
| random-16x16-c4-w4 | 1024 | 20480 | 15688 | 95.41 | 49.78 | 9376 | 16384 | 0 |
| random-32x32-c8-w4 | 8192 | 196608 | 20719 | 91.52 | 52.93 | 66944 | 131072 | 7.45e-09 |
| random-64x64-c16-w4 | 65536 | 2097152 | 47358 | 90.80 | 52.29 | 526560 | 712704 | 5.59e-09 |

最大配置的 mix/project 各完成 65536 个元素，活跃 worker 为 23552；总 MAC 为 2097152。DRAM 写请求为 `2*65536 + 2*23552 = 178176`，字节数为 712704，与实测严格相同。源级名义读取为 4194304 个 float，实际 DRAM 读取 526560 字节，反映缓存复用而非每次源级读取都访问 DRAM。

这些规模用于验证和建立独立基线；最大配置带 guard 的分配为 977280 字节，仍小于当前 4 MiB L2，不能据此宣称已经复现大型 RR 网络的 L2 争用。

回归覆盖：Phase 3 硬件同步测试仍通过；Phase 4 单位矩阵、随机/非二次幂尺寸、空闲 worker、身份 rank 覆盖、NaN、guard、错误完成量及无效配置均通过。额外验证原生和模拟在不存在的数据集路径下仍可独立运行且不输出图像；无效窗口尺寸返回 1；原有 PT 模式仍能输出完整 64×64 图像。

## 后续集成边界

当前 barrier 不作废 L1/L2。新鲜 U 缓冲在写入之前没有被读取，所以本阶段可正确交接；多帧或多层复用同一地址仍需缓存可见性设计。`run_synthetic_denoiser` 内含两次全机 barrier，不能直接只让一个线程子集调用它；Phase 5/6 必须协调所有参与者的同步顺序，并重新定义子集的连续 rank/count。计算 helpers 可独立复用。

本次中间构建、临时脚本、实验日志和图像验证后清理；正式源码、测试、重跑脚本、可运行构建产物及本节实测摘要保留。
