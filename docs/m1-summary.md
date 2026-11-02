# M1：PT 与合成 denoiser 混合负载

实现：多次弹射 PT、线程身份、全机同步、window mixing/channel projection、连续多帧串行，以及 TM 分区/TP 内线程交错的 ping-pong 并行。权重固定随机，全部 f32 标量计算。

实验：2 套固定负载，每套两个串行控制组和两种分流×三个比例，共 16 个主数据点。主对照统一使用双缓冲串行；25/50/75% 比例记录实际硬件分配。

| 负载 | 双缓冲串行周期 | 最快已测并行点 | 周期 | 加速比 |
|---|---:|---|---:|---:|
| pressure | 607861 | thread-25 | 420023 | 1.447× |
| small | 127370 | thread-75 | 67365 | 1.891× |

正确性：逐帧 U/Y double 参考、guard、完成量、每像素唯一写入、实际 store/字节与硬件 PT 图像检查；核对缓存计数、DRAM 字节和周期的“阶段+退出尾部=全程”。每套负载重复一个独立进程数据点，检查原始指标确定性。

指标：总周期/每帧周期、L1/L2 hit/half-miss/miss/uncached、DRAM 读写字节及平均 GB/s、工作量、维护周期、同周期 PT/张量请求证据。全程包含启动与收尾。

结论范围：表中只说明已测场景、张量、比例与六帧条件。分流同时改变资源位置与完成计数开销，尚不能把加速全部归因于缓存。合成网络未接 guide；维护吞吐未校准；原生/硬件 PT 图像差异仍未定位。

重跑（WSL，项目根目录，先构建 arches/trax）：

```bash
export RISCV_CXX=/opt/riscv/bin/riscv64-unknown-elf-g++
python3 scripts/m1/phase7-matrix.py --dataset-dir=/mnt/e/Arches/datasets/datasets/datasets --suite=full
```

详细数据、图表和全部命令：`results/m1-phase7/report.md`、`summary.csv`、`manifest.json`。
