# M1 进度

各 phase 的定义见 `m1-phases.md`。实验日志和输出图在 `/root/work/m1/`，不进仓库；每个数据点都能用 `scripts/m1/` 下的脚本重跑。

## Phase 1 · PT 侧多次弹射（完成）

kernel 加了路径循环，`--bounces=N` 控制每条路径最多继续 N 段。第 0 段是相机光线；之后每段从命中点沿几何法线做余弦采样继续。天空为黑，走完最后一段仍存活的路径贡献累积的 throughput，所以 `--bounces=0` 和原来的首次命中图逐像素相同。

验证：bounces=0 的命中掩码与改动前一致；原生和模拟一致；每种材质用不同纯色渲染时原生和模拟 65536 个像素零差异，说明 RT core 返回的命中三角形和软件遍历一致。

顺手修了 mtl 解析器（Kd 从来没读进 `Material::albedo`，详见 known-issues）。

数据（2080 预设，1024×1024，`scripts/m1/phase1-bounces.sh`，提交 `f539f87`）：

| 场景 | bounces | 周期 | L1 hit% | L1 miss% | L2 hit% | L2 miss% | DRAM 占用% | TP 发射% | RT core 发射% |
|---|---|---|---|---|---|---|---|---|---|
| cornell-box | 0 | 393k | 99.4 | 0.2 | 54.5 | 43.5 | 1.3 | 13.0 | 11.9 |
| cornell-box | 1 | 418k | 98.3 | 1.5 | 89.4 | 10.5 | 3.1 | 25.5 | 25.7 |
| cornell-box | 2 | 437k | 96.9 | 2.7 | 93.3 | 6.6 | 4.6 | 33.8 | 35.2 |
| cornell-box | 3 | 460k | 95.7 | 3.6 | 94.6 | 5.4 | 5.7 | 39.5 | 41.7 |
| sponza | 0 | 517k | 93.4 | 2.7 | 50.5 | 47.2 | 25.4 | 11.6 | 49.6 |
| sponza | 1 | 2154k | 82.7 | 13.4 | 67.9 | 31.5 | 41.9 | 6.1 | 27.2 |
| sponza | 2 | 4911k | 73.8 | 21.2 | 67.7 | 31.8 | 43.6 | 4.1 | 18.2 |
| sponza | 3 | 7648k | 68.6 | 25.5 | 67.7 | 31.9 | 44.3 | 3.5 | 15.4 |

结论：

- 弹射后 L1 命中率显著下降，sponza 从 93% 降到 69%，DRAM 带宽占用从 25% 升到 44%。预期的"光线发散打坏缓存"成立。
- cornell-box 太小（2188 个三角形），弹射 3 次 DRAM 也只用 6%，缓存压力不够。后续混合负载实验用 sponza。
- sponza 的周期数随弹射次数近似线性增长，每多一段约 250 万周期；1024×1024 三次弹射一帧要 13 分钟模拟时间，做实验矩阵时要控制分辨率或弹射次数。
- L2 命中率在弹射后反而上升（cornell 54% → 95%，sponza 50% → 68%）。bounces=0 时 L2 的请求几乎都是冷启动 miss；弹射后请求量涨了一到两个数量级，工作集在 L2 装得下，命中率自然上来。真正的瓶颈在 L1。

## Phase 2 · 线程身份（完成）

新自定义指令 `thrdid`：custom-0 opcode、funct3 0、子表第 3 槽，kernel 侧 `thrdid()` 用 `.insn u 0x0b, rd, 24` 发出。返回值打包为 `[31:16]` TM 编号、`[15:8]` TM 内 TP 编号、`[7:0]` TP 内线程编号，`tm_index()`/`tp_index()`/`thread_index()` 解包。在 TP 内联执行，占一个发射槽，不产生访存。原生程序里每个 `std::thread` 得到一个唯一的 TP 编号，按 id 分配工作的逻辑两边通用。

实现：`ExecutionItem` 加了三个身份字段，TP 执行指令前填入；`src/arches-v2/main.cpp` 的 custom0 子表加了一项。

验证：`make riscv/thrdid-test` 编一个测试 kernel，每个工作项把自己线程的 id 写进 framebuffer；`scripts/m1/phase2-thrdid.sh` 在 2080 预设上跑它并检查。结果 65536 个像素里正好 23552 个不同 id，等于 46 TM × 64 TP × 8 线程，没有越界，每个 TM 恰好 512 个。

## Phase 3 · 全局 barrier（完成）

新自定义指令 `barrier`：custom-0 子表第 4 槽，kernel 侧 `barrier()` 用 `.insn u 0x0b, rd, 32` 发出。和 `fchthrd` 一样是访存型请求，路由到本 TM 的 thread scheduler；线程发出后挂在目标寄存器的 pending 位上，TP 不 halt，模拟不会提前结束。

两级计数：scheduler 先在本地攒够 `TP 数 × 每 TP 线程数` 个请求，才向全局 atomic register file 做一次 AMO_ADD（寄存器 1，到达 TM 数），所以 2080 预设下全局寄存器只承受 46 次到达操作而不是 23552 次。代际协议支持连续使用：scheduler 到齐后先读寄存器 2（代数），再做到达计数；AMO 旧值等于 TM 数减一的那个是最后到的，由它等待 `stores_in_flight` 归零（在途 store 全部落到 DRAM）、把到达计数和工作索引（寄存器 0）清零、再把代数加一；其余 scheduler 轮询代数，变了就放行本地所有线程，并作废自己缓存的工作索引块。因此 barrier 之后 `fchthrd()` 从 0 重新开始，kernel 可以写成 `for 帧 { PT 循环; barrier(); denoiser 循环; barrier(); }`。

约定：barrier 等的是全机所有硬件线程，用它的 kernel 必须让每个线程都走过最后一个 barrier 才退出。barrier 不刷缓存：barrier 之前写的数据之后一定在 DRAM 里，但 L1/L2 里在写之前就缓存过的那条行还是旧值（见 known-issues）。

实现：`UnitThreadScheduler` 加了状态机和两个日志字段（barrier 次数、从本 TM 第一个线程到达到放行的周期数），构造参数加了每 TP 线程数和 TM 数；模拟器汇总多了 "Thread Scheduler" 一段。TP 解码时 U 型自定义指令不再用 rs1 位判断是否访问栈（`barrier` 的立即数会让 rs1 位非零）。原生程序用 mutex 加条件变量实现同样语义，参与数是它启动的线程数，最后到的线程重置原生的 fchthrd 计数器。

验证：`make riscv/barrier-test` 编一个三阶段、两个 barrier 的测试 kernel：阶段一所有像素写 1；阶段二下半区读上半区（必须是 1）后写 2；阶段三上半区读下半区（必须是 2）后写 4。读的都是别的线程在上一阶段写的值，任何一个 barrier 没等齐、store 没落地、索引没重置或两次 barrier 串了，都会出现错误值。`scripts/m1/phase3-barrier.sh` 在模拟器和原生程序上各跑一遍：两边都是下半区 32768 个 2、上半区 32768 个 4，没有错误值。256×256 下整个测试 17949 周期，每个 barrier 平均 4324 周期（含等最慢 TM 的时间）。

另：日志里的 `Threads Launched` 读的是寄存器 0，barrier 重置后只反映当前阶段。
