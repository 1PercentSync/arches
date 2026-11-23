# M1 Phase 6 · 串行与并行对照

在 WSL 或 Linux 下构建包含 Phase 6.4 的 Release 模拟器，准备 RISC-V 交叉编译器和课堂数据集，然后从仓库根目录运行。

```bash
export RISCV_CXX=/opt/riscv/bin/riscv64-unknown-elf-g++
python3 scripts/m1/phase6-parallel.py \
  --dataset-dir=/mnt/e/Arches/datasets/datasets/datasets
```

默认场景为 Cornell Box，连续跑 3 帧。PT 为 16×16，最多两次额外反弹。Denoiser 为 16×16 token 网格、8 通道，每帧执行一次。三组都用每 TP 两个线程和 64 KiB 栈。两种并行模式都请求给 PT 分配 50% 的 TM 或线程槽。实际划分按硬件单位取整。

用 `--arches-bin` 指定其它 Release 构建。脚本默认使用可执行文件旁的 `config-files`，也可以用 `--config-dir` 指定。用 `--frames`、`--pt-width`、`--pt-height`、`--den-width`、`--den-height`、`--den-channels`、`--pt-share` 和 `--max-threads` 调整单次对照的参数。线程交错至少需要每 TP 两个线程。提高通道数时，按模拟器提示调大 `--stack-size`。

每次运行在 `results/m1-phase6-parallel/` 下创建唯一目录。用 `--out` 可以指定其它父目录。

| 文件 | 内容 |
|---|---|
| `manifest.json` | Git 提交和工作区状态、模拟器和场景 OBJ 的 SHA-256、配置和 ELF 的 SHA-256、编译及三组运行的参数和工作目录 |
| `config-files/`、`serial.elf`、`parallel.elf`、`build.log` | 本次使用的 DRAM 配置副本、两个实际执行的 ELF 和编译日志 |
| `serial/`、`tm/`、`thread/` | 各组原始 `run.log` 和末帧 PT 图像 `arches-out.png` |
| `serial-stages.csv`、`parallel-rounds.csv` | 串行逐阶段、并行逐轮的原始计数 |
| `comparison.csv` | 总周期、相对串行的加速比、发射重叠周期、L1D/L2 计数和命中率、DRAM 字节数和带宽 |

脚本校验串行阶段顺序和并行轮次、barrier 数量、ping-pong 槽、匹配帧的像素数和 RT 光线数、denoiser 窗口数和 DRAM 写入量，再核对三组末帧 PT 图像的 SHA-256。重叠周期必须同时落在两组各自的发射周期内。首尾轮只有一个角色发射指令，重叠为零。中间轮的重叠值由实际发射统计给出。校验全部通过后才生成 CSV，并把 `manifest.json` 标为 `complete`。运行失败时可查看保留的构建或模拟日志。

`speedup_vs_serial` 用串行总模拟周期除以本组总模拟周期。缓存命中率用累计 hit 除以 hit、half miss 和 miss 的总和，CSV 中以 0–1 小数表示。DRAM 带宽用从启动到最后一个 barrier 的累计字节除以对应模拟时长。并行重叠只统计两组工作指令在同一周期发射的情况。重跑时使用相同版本的模拟器和数据集。配置和 ELF 可从运行目录取回，完整数据集仍由 `--dataset-dir` 提供。
