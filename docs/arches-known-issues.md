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

## cornell-box 漏掉整面墙（已修，原因是 BVH 压缩，不是 RT core）

原先的记录：cornell-box 1920×1080 下原生能命中地板、右墙、后墙，模拟在这三个面上全部未命中，占 34% 像素，于是怀疑 RT core 的硬件遍历。复查发现这是对照条件不对等：M0 时原生程序把 `bvh-preset` 硬编码为 2，模拟器默认是 0。合并上游后两边都用默认 0，原生和模拟都漏掉这三面墙（512×512 下 49% 像素未命中），两边完全一致；两边都用 preset 2 时也完全一致。RT core 的遍历和软件遍历没有差别。

真正的原因在 `HE2CWBVH::compress`（`include/rtm/nvcwbvh.hpp`）。压缩节点里叶子子节点的索引不逐个存，只存 `base_prim_index` 和一个 `o_mask`，解压时按槽位顺序对 `o_mask` 置位的槽累加偏移。构建时用 `indices[i] != last_ptr` 判断一个槽是不是新的子节点，但 `last_ptr` 不区分内部节点编号和叶子编号，两者是独立计数的。当一个内部子节点的编号恰好等于紧随其后的叶子的编号（cornell-box preset 0 的根节点：槽 1 是编号 1 的内部节点，槽 2 是编号 1 的叶子），那个叶子的 `o_mask` 位被漏掉，它和前一个叶子解压成同一个叶子，之后每个叶子都错位一格，节点里最后一个叶子没有任何槽引用它。结果是盒子和内容对不上：后墙的盒子里装着左墙的三角形，地板的盒子里装着后墙，右墙的盒子里装着地板，灯的两个三角形不可达。preset 0/1 叶子小、数量多，编号撞车的概率高；preset 2/3 在 cornell-box 上碰巧没撞上，换个场景也可能撞。

修法：改为比较完整的 `ptr.raw`（类型加编号加数量），这正是构建端判定重复子节点的条件。验证：写了一个遍历压缩树的诊断程序（`/root/work/rt4/diag.cpp`），修前 preset 0 有 2 个三角形不可达、6 个三角形不在自己叶子的盒子里，修后四种 preset 都是 2188 个三角形全部可达、全部在盒子里；原生和模拟在 preset 0 下的命中掩码和 preset 2 完全一致；用暴力求交（`/root/work/rt4/bruteforce.cpp`，不经 BVH）生成的参考掩码和修后结果逐像素相同，剩余 1.8% 未命中是最上最下几行光线从盒子开口飞出，模型本身如此。sponza preset 0 修前修后逐像素相同。压缩函数只在主机侧编译，RISC-V kernel 二进制不变。

之前记录的"sponza 下原生和模拟有 161 个边缘像素不一致"也是 preset 2 和 preset 0 两棵不同的树在边缘处 tie-break 不同，不是 bug。

"只有一个三角形时全打不中"不是这个问题，修后仍然复现，两个三角形也一样。看构建代码，三角形少到整个 BVH 折叠成一个叶子时（preset 0 的 `max_prims_collapse` 是 3，preset 1/2 是 8），根节点本身就是叶子，而压缩构建假定根是内部节点：`nodes[0]` 留空、叶子写进了不存在的 `ftbs[0]`，`Node Fullness: -nan` 就是这么来的。没有修，正常场景不会遇到；做极小的测试场景时三角形数要超过这个阈值。

## mtl 里的 Kd 从来没被读进 `Material::albedo`（已修）

`include/rtm/mesh.hpp` 的 mtl 解析有两处问题叠加。一是 `Ns`、`Kd`、`Ke` 分支调用 `read_vec3(data)` 传的是整个文件缓冲区的起点而不是当前行，数值全是从文件第一行解析出来的。二是 `read_vec3`/`read_vec2` 找 token 只认空格和 `\0`，不认换行，会跨行扫描，并且把分隔符原地改写成 `\0` 后不恢复；对 cornell-box.mtl 来说，解析 `Ns` 行时把下一行 `Ka` 后面的空格改掉了，于是处理 `Ka` 时找空格直接跳过了整个 `Kd` 行。结果所有材质的 `albedo` 都是零初始化后残留的值，原作者 kernel 里无纹理材质固定输出洋红色就是因为 `albedo` 不可用。

修法：三处改为 `read_vec3(data + index)`；`read_vec3`/`read_vec2` 的 token 在换行处也停止，解析完恢复原字符。修后 cornell-box 的 8 个材质 `albedo` 都是 mtl 里的 0.8。OBJ 本身的顶点、纹理坐标、法线、索引数据在修前修后校验和完全相同（cornell-box 和 sponza 都验过），所以只影响材质颜色。

## barrier 不刷缓存，读到的可能是写之前缓存的旧值

`barrier()` 保证之前发出的 store 都已写进 DRAM，但不作废 L1/L2 里的任何行。store 是 uncached 写穿、不更新缓存里的副本，所以一条行如果在被写之前就被某个 TM 读过并留在它的 L1 里，barrier 之后这个 TM 再读还是旧值。只写不读的缓冲（framebuffer 在 PT 阶段）没有这个问题；一个阶段写、下一个阶段读的缓冲，要保证读它的 TM 在写之前没有读过同一条行，否则要么用双缓冲，要么以后给 barrier 加缓存作废。M1 Phase 5 设计混合 kernel 时要考虑这一条。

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


## Phase 5 的缓存可见性处理与 PT 对照边界（2026-11-02）

上面的 barrier 不刷缓存约定对普通 PT、独立 denoiser 和通用 barrier 仍然成立。新增 serial 工作负载在 mixing 后、全机停止且 store 排空时，使用同步点辅助机制选择性失效 U 的缓存 sector，显式等待建模的维护延迟；不全量清空缓存。禁用维护的反向验证能在第二帧检出旧结果。该机制和成本假设详见 `phase5-serial.md`，以后新增可变缓冲消费者需重新定义可见性策略。

本次 Cornell-box、32×32、bounces=2 的原生软件 PT 与模拟硬件 PT 图像有差异；混合模式与同一 ELF 独立 PT 的模拟图像完全一致。当前已确认该差异不由 Phase 5 的混合循环引入，但未定位具体来源。它不等同于上文已修复的主光线 BVH 问题，也不能据此声称多次弹射的原生/硬件逐像素结果一致。重跑脚本记录该原生比较，使用独立硬件 PT 的严格相等作为混合集成回归。


## Phase 6 组内可见性与维护模型（2026-11-02）

parallel 模式通过独立 denoiser 组内 barrier 和带请求标记的在途 store 计数，处理 PT 仍在运行时的 U 交接。只失效当前槽 U，组内同步不重置 PT 工作编号；双缓冲复用仍需要维护，第三帧禁用维护的反向用例可稳定检出旧数据。普通全机 barrier 的原语语义没有改为自动全量失效。

缓存维护继续按每周期广播一个 32-byte 地址计时，当前把它建模为独立辅助通路，不额外争用普通 cache 请求端口，吞吐未对实际 GPU 校准。`overlap_issue_cycles` 只表示同周期发出 PT traceray 与合成张量 load/store 的次数，不能当作总重叠时间。现有原生/硬件多次弹射图像差异仍未定位；本阶段用同 ELF 的独立硬件 PT 图像作严格集成对照。详见 `phase6-parallel.md`。
