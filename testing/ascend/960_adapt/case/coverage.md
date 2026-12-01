# 实现分支覆盖与缺口

本表按 `rewrite_dual_copy.cc`、`manual_dual_copy.h`、`auto_schedule/subcore.h` 的可观测分支，以及前端启动形式归类。所有“通过”均指 950 数值验证通过且 960DT/PR AscendC CodeGen 成功；不等于 960 真机通过。

| 分支或路径选择 | auto=True 通过用例 | auto=False 通过用例 | 960 CodeGen 观察 |
| --- | --- | --- | --- |
| `T.Kernel` 平铺纯 Vector / 纯 Cube | C01 / C02 | M03（显式 Cube） | 分别为 `vector` / `cube` |
| `T.MixedKernel(sids=1)` 纯 Vector / 纯 Cube / 真混合 | C03 / C05 / C11 | M06（纯 Cube） | 分别为 `vector` / `cube` / `mix(1,1)` |
| `T.MixedKernel(sids=2)` 纯 Vector / 纯 Cube | C04 / C06 | M05（Vector）、M07（Cube） | 分别为 `vector` / `cube`；物理单 AIV 上展开逻辑分片 |
| 显式 sid 与条件分支 | C04 | C07、C10 | 输出地址按 sid 改写；C07 `auto=False/True` 均覆盖 |
| `dual_copy` L0C→UB 硬件路径 | D01 | M08 | `mix(1,1)`；M08 在 950 使用两个事件编号和 MTE3 等待，数值通过 |
| `dual_copy` GM→UB 软件路径 | D02 | M01 | `vector`；手动 M01 需 MTE2→MTE3 同步 |
| `dual_copy` UB→GM 软件路径 | D01、D03 | M02 | `vector`；手动 M02 需 MTE2→MTE3 同步 |
| `dual_copy` UB→L1 软件路径 | D04 | — | `mix(1,1)`；M09 950 编译拒绝，M10 950 运行超时 |
| 手动纯 Cube 的 GM→L1→GEMM→GM 流水 | — | M03、M06、M07 | 三者均为 `cube`；显式 PIPE_ALL 屏障 |
| 手动显式 Vector 内 `SIMD_VF` | — | M04、M05 | 两逻辑分片的 VF 值、UB 和 GM 写入 |
| 同一根块内显式 Vector + 区域外平铺 VF | — | M05 | 两个 VF helper，各自展开两逻辑分片 |
| 手动 Cube→Vector 跨核 set/wait | — | C10、M08 | 960 为 `mix(1,1)`；仅生成，待 960 真机确认 |
| 根块逻辑 sid 合成 / 已有 sid 扩域 | D01 与 C04/D02/D03/D04 | C07/M01/M02/M04/M05 | 区分无外层 sid 和显式 sid；源码见 `results.md` |

## 已解决的候选缺口与仍未覆盖的分支

- **手动 L0C→UB 数据链**：旧候选 C09 在 950 停滞；M08 改为分别通知两个 AIV，并在 UB→GM 的 MTE3 流水等待后，950 数值通过。只有 M08 进入正式表。
- **手动 UB→L1 再由 Cube 消费**：需要 V→C 的跨核同步和正确的 L1 生命周期；M09 在 950 因 `T.MixedKernel` 手动软件 dual_copy 限制被拒绝；M10 改用 `T.Kernel` 后 950 运行超时。两份候选保存在 `exploratory/`，当前没有 950 数值通过用例。
- **SS Buffer 分组**：C08 在 950 运行通过，但 960 CodeGen 明确报 `SS buffers require a MIX kernel with two AIVs`。这是现实现限制，日志在 `exploratory/`。
- **无效参数、非法内存路由及异常路径**：与本轮“950 先正确执行”的正例门槛相冲突，应另建诊断矩阵，不混入通过表。

## 950 手动同步的实测影响

M01 初稿没有 MTE2→MTE3 事件，CodeGen 可生成但 950 数值出现 NaN；增加 `T.ascend_set_flag("MTE2_MTE3", 0)` 和配对 wait 后，950 误差为 0。M02 使用同样的事件，误差为 0。M03 初稿没有 Cube 流水屏障，950 最大误差 32；在 GEMM 前后添加 `T.ascend_pipe_barrier("PIPE_ALL")` 后误差为 0。这些初稿结果说明仅 CodeGen 成功不足以证明手动用例合法；正式 `cases/` 下保存的是同步修正后的通过版本。
