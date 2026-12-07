# M2.7 TM scratchpad 接口约定

2026-12-07，Andy。基于 `origin/Milestone_2` @ `c2d091f`（已含 `nss`）。本文是 NSS 协作卷积内核与 M2.7 实现之间的接口约定；scratchpad 的模拟器实现由 M2 负责。

每个 TM 有一块 64 KB 私有 scratchpad：TP 用普通 load/store 读写，`mma()` 的 A、Bt、C、D 可直接指向它，同 TM 线程之间用 `tm_barrier()` 同步。

## 优先级与交付顺序

| 顺序 | 内容 | 谁用 |
| --- | --- | --- |
| M2.7a | 本接口 + `include/scratchpad.hpp` + `custom-instr.hpp` 里的 `scratch_base()`、`tm_barrier()`（含 native 实现）+ 参考实现支持 null C | NSS 先在 native 上把协作内核跑对 |
| M2.7b–d | 模拟器：scratchpad 单元与 TP 路由、`tm_barrier`、UnitMMA 读写 scratchpad、描述符检查 | NSS 在模拟器上跑新内核 |
| M2.7e–f | M2 自己的 denoiser 迁到 scratchpad，重跑 M1 Phase 7（标量 / 内存到内存 / scratchpad） | M2 结论 |

## 内核端 API（`src/trax-kernel/custom-instr.hpp`）

```cpp
uint8_t* scratch_base();   // 本 TM 的 scratchpad 起点
uint32_t tm_barrier();     // 本 TM 内同步；返回本 TM 已完成的 tm_barrier 次数
uint32_t mma(const uint16_t* a, const uint16_t* bt, const float* c, float* d,
             uint32_t m, uint32_t n, uint32_t k, uint32_t lda, uint32_t ldb, uint32_t ldc, uint32_t ldd); // 签名不变
```

| API | 模拟器（RISC-V） | native |
| --- | --- | --- |
| `scratch_base()` | 固定地址 `Scratchpad::BASE = 0x1_0000_0000`；每个 TM 用同一地址，各自看到自己的一块 | 每个 native TM（`thrdid()` 的 `tm_index`）一块 64 KB 主机缓冲 |
| `tm_barrier()` | custom-0 U 型子表第 6 槽：`.insn u 0x0b, rd, 48`（第 5 槽是 `barrier_group`） | 同一 `tm_index` 的 native 线程之间的屏障 |
| `mma()` | 每个操作数按地址分派：在 scratchpad 窗口内读写本 TM scratchpad，否则走 L1 | `MMARef::mma`，指针直接可用 |

内核只能写 `scratch_base() + 偏移`，不能写死地址：同一份代码才能在 native 和模拟器上都跑。

`include/scratchpad.hpp` 的常量：`Scratchpad::BASE`（0x1_0000_0000）、`Scratchpad::BYTES`（65536）、`Scratchpad::ALIGN`（128，建议的 tile 对齐）、`Scratchpad::TM_BARRIER_SLOT`（6），以及 `Scratchpad::contains(addr, size)`。

**当前状态（M2.7a）**：native 上 `scratch_base()`、`tm_barrier()`、scratchpad 操作数和 null C 都已可用；模拟器上要等 M2.7b–d，在那之前不要在模拟器上调用 `tm_barrier()` 或把 mma 操作数放进 scratchpad。

## 规则

1. **容量**：保证每 TM 64 KB（`Scratchpad::BYTES = 65536`）。模拟器参数 `scratch-bytes` 默认 65536，只为实验可加大；内核不应超过 64 KB。窗口内越界访问，模拟器打印错误并 abort。
2. **初值与生命周期**：程序开始时全为 0；跨 `barrier`、跨帧保留，不会被清空。内核不应依赖初值。
3. **TP 访问**：所有 RISC-V load/store 都可用（`lb`…`ld`、`sb`…`sd`、`flw`/`fsw`），要求自然对齐、整体落在窗口内。不经 L1/L2/DRAM，不计入 DRAM 统计。
4. **可见性**：
   - 同一线程内按程序顺序。
   - 同一线程先写 scratchpad 再发 `mma`，mma 一定读到刚写的数据，不需要额外同步。
   - 同 TM 其他线程写的数据，双方都过了 `tm_barrier()` 之后才可见；`barrier()`、`barrier_group()` 有同样效果。
   - mma 写进 scratchpad 的 D：发起线程 `mma_wait` 后可读；其他线程要等发起线程 `mma_wait` 之后再一起过一次 `tm_barrier()`。
   - 不同 TM 之间不可见：每个 TM 的 scratchpad 私有。
5. **mma 描述符**：
   - 每个操作数整体落在一个空间：本 TM scratchpad 窗口，或 4 GiB 以下的全局内存；四个操作数可以混用。
   - 对齐不变：A、Bt 2 字节，C、D 4 字节；`D == C` 规则不变（同基址且 `ldc == ldd`）。
   - `c` 可以传 `nullptr`，表示 C = 0（从 +0 开始累加，`ldc` 不检查、不使用），不用再准备零矩阵；bias 照旧在 epilogue 里加。
   - 重叠（alias）检查只在同一空间内进行。
   - 越出窗口或指向线程栈的操作数返回 `BadAddress`。
   - 完成语义不变：status 返回时 D 已全部写完。
6. **`tm_barrier` 限制**：本 TM 每个线程调用次数必须一致（与 `barrier()` 相同），提前退出的线程会让其他线程永远等待。thread 分流模式下同 TM 里有不调用它的 PT 线程，不能用；ByTM 分流可以用。
7. **性能参数**（占位，未校准）：`scratch-latency`（访问延迟，周期）、`scratch-banks`（每周期可服务的 ≤ 32 B 请求数）。建议 tile 按 128 B 对齐。`mma-engines` 默认 1，用 4 个 engine 要显式传 `--mma-engines=4`。

## 不变的部分

- 全局内存上的 mma（内存到内存）照常可用，按地址自动判断，没有模式开关；现有 M2 测试与 M2.6 结果仍可复现。
- M2.10 的 store fence 只对仍走全局内存、登记在 `mma_ordered_ranges` 里的数据起作用；scratchpad 数据不需要登记。
