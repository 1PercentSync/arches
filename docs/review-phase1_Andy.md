# Review: phase1_Andy（3becbb4, e93bb20）

## barrier 修复

以下四处修的是我们 Phase 3 的真 bug，应合入 master：

- `MemoryRequest::Type::BARRIER` + `barrier_waiting`：原来只靠 rd pending 位挂起，rd=x0 时线程越过 barrier。
- RELEASE 期间暂停接收新请求：下一轮到达会混入正在释放的列表。
- `asm volatile` 加 `"memory"` clobber：阻止编译器跨同步点重排访存。
- atomic regfile 返回背压时保留请求不覆盖。

## denoiser 形状

骨架选择正确。当前最大配置的激活（0.25 MB）远小于 L2（4 MB），不足以产生缓存争用。Phase 7 的 pressure 档 PT 只有 4096 像素，少于 23552 个线程，大部分线程没活干。报的加速比不能归因于缓存干扰。

对照 d4r 文档（`docs/native-kernels.md`）里 RR 的结构自查形状和规模。

## 测试

五套新测试自查是否存在固化错误行为的风险。未经审核的断言定义了"什么是正确的"，如果断言本身有问题，后续修改会被迫保持那个错误。

## 代码整洁

自查精简。
