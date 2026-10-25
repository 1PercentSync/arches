# arches 已知问题

以下问题基于 `1PercentSync/arches` 的 `1466426` 提交。

## 断言失败时看起来像被 Ctrl-C 中断

在 Linux 下，`_assert` 失败时会调用 `raise(SIGINT)`（`src/arches-v2/stdafx.hpp:169`），所以进程会以退出码 130 结束，和手动按 Ctrl-C 一样。输出重定向到文件时，缓冲区里还没写出的内容会丢失，日志看起来像被截断了。

要找出是哪个断言失败，可以用 `RelWithDebInfo` 构建一份，在 gdb 下运行，触发后用 `bt` 查看调用栈。

## OBJ 没有材质时，光线一命中就会越界访存

如果 OBJ 文件里没有 `mtllib` 和 `usemtl`，加载后每个面的材质索引都是 `~0u`（`include/rtm/mesh.hpp:306`）。kernel 在光线命中后会按这个索引读取材质，地址越界，触发 `src/arches-v2/units/unit-tp.cpp:334` 的断言。

所以场景的 OBJ 至少要引用一个材质。

## 只有一个三角形的场景，所有光线都打不中

场景里只放一个三角形时，模拟能正常结束，但输出图全黑，统计显示每条光线都没有测试任何三角形。构建 BVH 时日志里出现了 `Node Fullness: -nan`，推测是 BVH 退化了，但还没有验证。换成多个三角形后命中正常。

## 64×64 分辨率下一个像素都不渲染

把分辨率设为 64×64 时，模拟只跑了几百个周期，输出图的所有像素都没有被写入。默认的 1024×1024 没有这个问题。原因还没查。

## 构建目录必须放在 `~/arches/build` 下

程序会从可执行文件路径中找到 `build` 这一段，以它前面的部分作为项目根目录，再去拼接 kernel 和 DRAM 配置文件的路径（`src/arches-v2/shared-utils.hpp:34`）。如果构建目录放在仓库外面，就会找不到这些文件。

## 仓库里没有场景数据

`datasets/` 目录被 `.gitignore` 忽略了，仓库里没有任何 `.obj` 文件。运行模拟前需要自己准备场景，并用 `--dataset-dir` 指定所在目录。

## RT core 在 cornell-box 里漏掉整面墙

cornell-box 1920×1080：原生运行（`build/src/trax-kernel/trax-kernel`，`intersect.hpp` 的软件遍历）能命中地板、右墙、后墙；模拟（kernel 走 `traceray`，`units/trax/unit-rt-core.cpp` 的硬件遍历模型）在这三个面上全部未命中，占 34% 的像素，反向（模拟命中、原生未命中）为零。两条路径读的是同一份 BVH 和 FTB 数据，`decompress` 和 `intersect` 也是同一组 `rtm` 函数，差别只在遍历逻辑：RT core 是 32 项有限栈加 restart trail，软件路径是无限栈。这次运行 restart 计数为 0，所以不是栈溢出。具体错在哪还没定位。

sponza 1920×1080 没有这个问题：命中/未命中只有 161 个像素不一致，都在边缘。所以它只影响三角形很大、树很浅的场景，和"只有一个三角形时全打不中"可能是同一类问题。

## 软件遍历在 RISC-V 下编不过

`include/rtm/ftb.hpp` 把 FTB 的 `decompress` 和 `compress` 一起放在 `#ifndef __riscv` 里，所以 kernel 用 `-DTRAX_USE_RT_CORE=0` 编译时 `intersect.hpp:262` 找不到 `decompress(const FTB&, IntersectionTriangle*)`。`decompress` 本身没有用主机专有的东西，守卫范围比需要的大。

## 模拟的纹理采样和原生不同

sponza 1920×1080 下 97% 的像素颜色和原生不同，但命中/未命中一致。模拟走 `sample2d` 到纹理单元（`units/unit-texture.cpp`），原生走 `Texture2D::sample`，滤波方式不同。不是错误，但不能拿原生图做逐像素的正确性对照。

## kernel 的 makefile 从不重编（已修）

原 makefile 的目标名 `riscv` 和输出目录 `riscv/` 同名，目录比 `main.cpp` 新时 make 认为目标是最新的，不会编译。仓库里的 `kernel.dump` 就是这样和 `kernel` 脱节的。已改成以 `riscv/kernel` 为真实目标。

## TP 几乎全在等访存

cornell-box 1024×1024（2080 预设）：TP 的发射周期只占 7.9%，92% 的周期在等 load 返回；RT core 79% 的周期在等光线。L1 命中率 99%，DRAM 带宽占用 1.3%，所有单元都空着，但一帧仍要 38 万个周期。sponza 下 TP 发射周期占 9.4%，RT core 发射周期占 56%。每像素工作量很小的场景下延迟链没有被 8 个线程掩盖。记为观察，不确定是否符合作者的预期。
