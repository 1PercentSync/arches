# M1 Phase 5 · 串行基线

这组实验在同一个 serial ELF 上对比两种运行方式。混合组每帧执行 PT、同步、单遍合成 denoiser、同步。PT-only 组跳过 denoiser，保留两个同步点。每组在一次模拟内连续跑多帧，并保留帧间的缓存状态。

先在 WSL 或 Linux 下用 CMake 构建 Release 版 Arches，并准备 RISC-V 交叉编译器和课堂数据集。脚本用 Python 3 标准库，运行时用 Git 读取提交信息，用 Make 编译 serial ELF。

```bash
export RISCV_CXX=/opt/riscv/bin/riscv64-unknown-elf-g++
python3 scripts/m1/phase5-serial.py \
  --dataset-dir=/mnt/e/Arches/datasets/datasets/datasets
```

默认跑 Cornell Box 两帧，PT 分辨率为 16×16、最多两次额外弹射，denoiser 输入网格为 16×16、8 通道。可用 `--arches-bin` 指定其它 Release 构建，用 `--frames`、`--pt-width`、`--pt-height`、`--den-width`、`--den-height` 和 `--den-channels` 调整规模。默认每 TP 一个线程和 64 KiB 栈。增大通道数时，按 Phase 4 的栈需求调整 `--stack-size`。[Phase 4 规格](m1-phase4.md)

每次运行在 `results/m1-phase5-serial/` 下新建一个目录。可用 `--out` 改父目录。目录里会留下这些文件。

| 文件 | 用途 |
|---|---|
| `manifest.json` | 两组的命令和工作目录、当前 Git 状态、模拟器和 serial ELF 的 SHA-256，以及运行是否完整 |
| `serial.elf`、`build.log` | 两组共用的 ELF 和构建日志 |
| `pt-only/run.log`、`mixed/run.log` | 原始日志。两组各自保留最后一帧的 `arches-out.png` |
| `stages.csv` | 每帧两个阶段的原始计数，包含 L1/L2、DRAM 和阶段周期 |
| `pt-comparison.csv` | 按同一帧编号比较 PT 周期、L1/L2 miss 和 DRAM 读取量。`delta_*` 为混合组减去 PT-only |

脚本核对阶段顺序、两组每帧的 PT 像素和 RT 光线数，以及末帧 PT 图像。校验通过后才生成比较表，并把 `manifest.json` 的状态标为 `complete`。失败时先看保存下来的日志。`git_status` 有记录时，提交号对应的是运行时的基准提交，未提交改动需要另行保留。

第 0 帧标为冷启动。判断跨帧影响时，对照两组从第 1 帧起的同编号 PT 阶段。阶段周期包含同步开销。默认规模和当前 QK/V 投影用于验证串行基线的流程。要评估缓存干扰的大小，需要在完整 denoiser 和足够大的工作负载上再跑。
