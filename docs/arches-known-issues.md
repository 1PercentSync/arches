# arches 已知问题

以下问题最初基于 `1PercentSync/arches` 的 `1466426` 提交记录，在合并上游 `Utah-Graphics-Lab/arches` 的 `a8d6820`（本地合并提交 `94295d2`）后逐条复核过。上游这次合并重做了 CMake（改用系统包的 TBB、yaml-cpp、spdlog，Linux 下用根目录 `make release` 构建，产物在 `build/release/`），并把 `SimulationConfig` 移到了 `include/sim-config.hpp`，原生程序 `trax` 也改用和模拟器相同的 `--key=value` 参数。

## 断言失败时看起来像被 Ctrl-C 中断

在 Linux 下，`_assert` 失败时会调用 `raise(SIGINT)`（`src/arches-v2/stdafx.hpp:169`），所以进程会以退出码 130 结束，和手动按 Ctrl-C 一样。输出重定向到文件时，缓冲区里还没写出的内容会丢失，日志看起来像被截断了。

要找出是哪个断言失败，可以用 `RelWithDebInfo` 构建一份，在 gdb 下运行，触发后用 `bt` 查看调用栈。

## OBJ 没有材质时，光线一命中就会越界访存

如果 OBJ 文件里没有 `mtllib` 和 `usemtl`，加载后每个面的材质索引都是 `~0u`（`include/rtm/mesh.hpp:306`）。kernel 在光线命中后会按这个索引读取材质，地址越界，触发 `src/arches-v2/units/unit-tp.cpp:334` 的断言。

所以场景的 OBJ 至少要引用一个材质。

## 只有一个三角形的场景，所有光线都打不中

场景里只放一个三角形时，模拟能正常结束，但输出图全黑，统计显示每条光线都没有测试任何三角形。构建 BVH 时日志里出现了 `Node Fullness: -nan`，推测是 BVH 退化了，但还没有验证。换成多个三角形后命中正常。

## 模拟提前结束：线程还在跑就退出，像素没写入（已修）

模拟循环的终止条件是 `units_executing == 0`（`src/arches-v2/simulator/simulator.cpp`）。这个计数只由 TP（全部线程 halt 时减一）和 DRAM（请求流水线里有东西时算忙）维护。原来有两个漏洞叠在一起：

**1. TP 对已 halt 的线程重复计数（主因）。** `UnitTP::clock_fall` 在仲裁器里没有可发射线程时，会退回去执行 `_last_thread_id`。如果上一个执行的线程已经 halt（pc 为 0），它每个周期都被重新"执行"一次，`_num_halted_threads` 每周期加一，8 个周期后 TP 就把 `units_executing` 减掉，而其余 7 个线程还在等访存。160×160 下 2944 个 TP 在第 10837 到 15358 周期之间全部提前减完，之后模拟只靠 DRAM 忙碌维持，DRAM 一空闲就退出（第 17399 周期），当时还有线程没跑完。顺带把这些空转也记成了发射指令，污染 Issue Cycles 和 MSIPS。

**2. 在途的 store 不计入。** kernel 对 framebuffer 的 store 是 uncached 的、发出后不等回执，要经 L1、crossbar、L2 才到 DRAM（追踪到的延迟是 200 到 700 周期），DRAM 入队时才写进后备内存。L1、L2 的转发队列和 crossbar 里的请求不计入 `units_executing`，所以最后一个 TP halt 后还在路上的 store 会丢。

症状（2080 预设，合并上游后的 `94295d2`）：

- sponza 1920×1080：35 个像素 alpha 为 0，DRAM `Stores: 2073565`，正好比像素数少 35。结果确定可复现。
- cornell-box 160×160：丢 9 个像素，`Stores: 25591`。
- 像素总数少于硬件线程数（2080 预设是 2944 TP × 8 = 23552）时一个像素都不渲染：大批线程开头取到越界 index 立即 halt，所有 TP 在 800 周期左右全部减完，DRAM 一空闲模拟就结束（830 周期）。之前记录的"64×64 全黑"和"阈值在 16384 到 25600 之间"都是这个。
- cornell-box 1024×1024 和 1920×1080 没丢，只是时序上恰好赶上了。

修法：`ThreadData` 加 `halted` 标记，halt 只计一次；fallback 不再选已 halt 的线程，改选任意存活线程，没有存活线程就什么都不做。另外 `Simulator` 加 `stores_in_flight` 计数，TP 发出 store 时加一，DRAM 收下时减一，循环条件同时要求它归零。修后 sponza 和 160×160 丢失为 0，`Stores` 等于像素数；64×64 完整渲染（10625 周期）；1024×1024 输出与修前逐字节相同。周期数略有增加：160×160 从 17399 到 18800，sponza 从 997083 到 997473。

修前的实验补丁和前后日志在 `/root/work/writeback/`。

## 构建目录必须放在 `~/arches/build` 下（上游已解决）

旧版程序会从可执行文件路径中找到 `build` 这一段，以它前面的部分作为项目根目录，再去拼接 kernel 和 DRAM 配置文件的路径。如果构建目录放在仓库外面，就会找不到这些文件。

合并上游后不再有这个限制：CMake 在构建时把 `config-files/` 和 `kernels/trax/kernel` 拷到可执行文件旁边，程序优先用这些副本，找不到时回退到配置时写死的源码树路径（`src/arches-v2/shared-utils.hpp:83` 和 `:92`）。

## 模拟器用的是 kernel 的构建时副本

上游的 CMake 在 `arches` 目标的 POST_BUILD 里把 `src/trax-kernel/riscv/kernel` 拷到 `build/release/kernels/trax/kernel`，模拟器默认加载的是这个副本。POST_BUILD 只在 `arches` 本身重新链接时才跑，所以在 `src/trax-kernel/` 下用 makefile 重编了 kernel 之后，如果 `arches` 的源码没变，`make release` 不会更新副本，模拟器跑的还是旧 kernel。已验证：把副本改坏后 `make release` 不会恢复它，删掉副本后 `make release` 也不会重新生成。

改完 kernel 后可以用 `--kernel-path=src/trax-kernel/riscv/kernel` 显式指定；或者直接删掉 `build/release/kernels/trax/kernel`，副本不存在时程序会回退到源码树里的 kernel（已验证）。启动时打印的 `kernel-path` 一行可以确认实际加载的是哪个。

## 仓库里没有场景数据

`datasets/` 目录被 `.gitignore` 忽略了，仓库里没有任何 `.obj` 文件。运行前需要自己准备场景，并用 `--dataset-dir` 指定所在目录；默认值是配置 CMake 时的 `ARCHES_DATASET_DIR`，即 `~/arches/datasets`。目录不存在时模拟器不会报"找不到文件"，而是在加载网格时抛 `std::length_error`（`vector::reserve`）直接崩溃。

本机的场景放在 `/root/datasets`，模拟器和原生程序都要加 `--dataset-dir=/root/datasets`。

## RT core 在 cornell-box 里漏掉整面墙

cornell-box 1920×1080：原生运行（合并上游后是 `build/release/trax`，旧版是 `build/src/trax-kernel/trax-kernel`；走 `intersect.hpp` 的软件遍历）能命中地板、右墙、后墙；模拟（kernel 走 `traceray`，`units/trax/unit-rt-core.cpp` 的硬件遍历模型）在这三个面上全部未命中，占 34% 的像素，反向（模拟命中、原生未命中）为零。两条路径读的是同一份 BVH 和 FTB 数据，`decompress` 和 `intersect` 也是同一组 `rtm` 函数，差别只在遍历逻辑：RT core 是 32 项有限栈加 restart trail，软件路径是无限栈。这次运行 restart 计数为 0，所以不是栈溢出。具体错在哪还没定位。

sponza 1920×1080 没有这个问题：命中/未命中只有 161 个像素不一致，都在边缘。所以它只影响三角形很大、树很浅的场景，和"只有一个三角形时全打不中"可能是同一类问题。

## 软件遍历在 RISC-V 下编不过

`include/rtm/ftb.hpp` 把 FTB 的 `decompress` 和 `compress` 一起放在 `#ifndef __riscv` 里，所以 kernel 用 `-DTRAX_USE_RT_CORE=0` 编译时 `intersect.hpp:262` 找不到 `decompress(const FTB&, IntersectionTriangle*)`。`decompress` 本身没有用主机专有的东西，守卫范围比需要的大。

## 模拟的纹理采样和原生不同

sponza 1920×1080 下 97% 的像素颜色和原生不同，但命中/未命中一致。模拟走 `sample2d` 到纹理单元（`units/unit-texture.cpp`），原生走 `Texture2D::sample`，滤波方式不同。不是错误，但不能拿原生图做逐像素的正确性对照。

合并上游后原生程序的输出文件名从 `out.png` 改成了 `trax_out.png`，模拟器输出是 `arches-out.png`，两者都写在当前目录。原生程序的分辨率不再写死为 1920×1080，改为和模拟器一样由 `--framebuffer-width/height` 决定。

## kernel 的 makefile 从不重编（已修）

原 makefile 的目标名 `riscv` 和输出目录 `riscv/` 同名，目录比 `main.cpp` 新时 make 认为目标是最新的，不会编译。仓库里的 `kernel.dump` 就是这样和 `kernel` 脱节的。已改成以 `riscv/kernel` 为真实目标。

这个修复只在本地分支里，上游 `a8d6820` 的 `src/trax-kernel/makefile` 仍是旧版，以后合并上游时注意保留。合并后用修好的 makefile 强制重编，产物和仓库里的 kernel 字节相同。

## TP 几乎全在等访存

cornell-box 1024×1024（2080 预设）：TP 的发射周期只占 7.9%，92% 的周期在等 load 返回；RT core 79% 的周期在等光线。L1 命中率 99%，DRAM 带宽占用 1.3%，所有单元都空着，但一帧仍要 38 万个周期。sponza 下 TP 发射周期占 9.4%，RT core 发射周期占 56%。每像素工作量很小的场景下延迟链没有被 8 个线程掩盖。记为观察，不确定是否符合作者的预期。
