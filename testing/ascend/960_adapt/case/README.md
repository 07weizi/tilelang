# 960 AscendC 验证矩阵

- [复杂归约与双分片补充验证](complex/README.md)：5 个前端配置、950 真机数值结果及 950/960DT/960PR 完整 AscendC CodeGen。

## 判定口径

- 输入是 `cases/*.py` 中的 `@T.prim_func` 前端代码，使用 `/home/g00559402/tilelang-960adapt` 的当前工作区。
- **21 份前端代码、22 个配置**都在 950 真机编译执行并通过数值比对；对应 950、960DT、960PR 各一份 AscendC 源码，共 66 份，均成功生成。
- 960 两种架构仅验证 CodeGen，**没有 960 真机执行结论**。完整前端与生成代码直接嵌在 [results.md](results.md) 的下拉项中。
- 已通过的手动配置为 10 项，其中 M01/M02 有 MTE2→MTE3 流水同步，M03/M06/M07 有 Cube 流水屏障，M04/M05 有 MTE2→V、V→MTE3 流水同步，C10 和 M08 有 Cube→Vector 跨核 set/wait。C07 只有 Vector 标量写入，无跨核数据依赖。

## 全部通过用例

| 前端用例 | `tl.enable_auto_schedule` | 参考 | 950 真机 | 950 启动 | 960DT 启动 | 960PR 启动 |
| --- | --- | --- | --- | --- | --- | --- |
| [C01_kernel_vector_flat](cases/C01_kernel_vector_flat.py) | `True` | A | 通过；max_abs_error=0.0 | `vector` | `vector` | `vector` |
| [C02_kernel_cube](cases/C02_kernel_cube.py) | `True` | QK | 通过；max_abs_error=0.0 | `cube` | `cube` | `cube` |
| [C03_mixed1_vector](cases/C03_mixed1_vector.py) | `True` | A | 通过；max_abs_error=0.0 | `mix(1,2)` | `vector` | `vector` |
| [C04_mixed2_vector_sid](cases/C04_mixed2_vector_sid.py) | `True` | A | 通过；max_abs_error=0.0 | `mix(1,2)` | `vector` | `vector` |
| [C05_mixed1_cube](cases/C05_mixed1_cube.py) | `True` | QK | 通过；max_abs_error=0.0 | `cube` | `cube` | `cube` |
| [C06_mixed2_cube](cases/C06_mixed2_cube.py) | `True` | QK | 通过；max_abs_error=0.0 | `cube` | `cube` | `cube` |
| [C07_kernel_vector_sid](cases/C07_kernel_vector_sid.py) | `False` | sid_points | 通过；observed=[10.0, 20.0] | `mix(1,2)` | `vector` | `vector` |
| [C07_kernel_vector_sid](cases/C07_kernel_vector_sid.py) | `True` | sid_points | 通过；observed=[10.0, 20.0] | `mix(1,2)` | `vector` | `vector` |
| [D01_kernel_dual_l0c_ub](cases/D01_kernel_dual_l0c_ub.py) | `True` | QK | 通过；max_abs_error=0.0 | `mix(1,2)` | `mix(1,1)` | `mix(1,1)` |
| [D02_mixed2_dual_gm_ub](cases/D02_mixed2_dual_gm_ub.py) | `True` | A | 通过；max_abs_error=0.0 | `mix(1,2)` | `vector` | `vector` |
| [D03_mixed2_dual_ub_gm](cases/D03_mixed2_dual_ub_gm.py) | `True` | A | 通过；max_abs_error=0.0 | `mix(1,2)` | `vector` | `vector` |
| [D04_mixed2_dual_ub_l1](cases/D04_mixed2_dual_ub_l1.py) | `True` | AAT | 通过；max_abs_error=0.0 | `mix(1,2)` | `mix(1,1)` | `mix(1,1)` |
| [C10_kernel_manual_sync_points](cases/C10_kernel_manual_sync_points.py) | `False` | sync_points | 通过；observed=[1.0, 2.0] | `mix(1,2)` | `mix(1,1)` | `mix(1,1)` |
| [C11_mixed1_cube_vector](cases/C11_mixed1_cube_vector.py) | `True` | mixed_half | 通过；max_abs_error=0.0 | `mix(1,2)` | `mix(1,1)` | `mix(1,1)` |
| [M01_kernel_manual_vector_dual_gm_ub](cases/M01_kernel_manual_vector_dual_gm_ub.py) | `False` | A | 通过；max_abs_error=0.0 | `mix(1,2)` | `vector` | `vector` |
| [M02_kernel_manual_vector_dual_ub_gm](cases/M02_kernel_manual_vector_dual_ub_gm.py) | `False` | A | 通过；max_abs_error=0.0 | `mix(1,2)` | `vector` | `vector` |
| [M03_kernel_manual_cube](cases/M03_kernel_manual_cube.py) | `False` | QK | 通过；max_abs_error=0.0 | `cube` | `cube` | `cube` |
| [M04_kernel_manual_vector_vf](cases/M04_kernel_manual_vector_vf.py) | `False` | vf_rows | 通过；max_abs_error=0.0 | `mix(1,2)` | `vector` | `vector` |
| [M05_mixed2_manual_explicit_flat_vf](cases/M05_mixed2_manual_explicit_flat_vf.py) | `False` | vf4_rows | 通过；max_abs_error=0.0 | `mix(1,2)` | `vector` | `vector` |
| [M06_mixed1_manual_cube](cases/M06_mixed1_manual_cube.py) | `False` | QK | 通过；max_abs_error=0.0 | `cube` | `cube` | `cube` |
| [M07_mixed2_manual_cube](cases/M07_mixed2_manual_cube.py) | `False` | QK | 通过；max_abs_error=0.0 | `cube` | `cube` | `cube` |

| [M08_mixed2_manual_dual_l0c_ub](cases/M08_mixed2_manual_dual_l0c_ub.py) | `False` | QK | 通过；max_abs_error=0.0 | `mix(1,2)` | `mix(1,1)` | `mix(1,1)` |

## 分支覆盖

实现分支与用例的对应关系、未覆盖原因见 [coverage.md](coverage.md)。

## 复现

在 `tl_gzh` 容器执行。脚本通过 `bootstrap.py` 在仓库内自动定位当前 checkout；从仓库外运行时可设置 `TILELANG_CASE_REPO=/path/to/tilelang-960adapt`。请先从本分支构建当前 `libtilelang.so`，避免误用旧库：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /home/g00559402/tmp/960_adapt/case
python3 run_codegen.py
python3 run_950.py
```

`run_codegen.py` 使用 `tl.enable_auto_schedule` 分别生成 `dav-3510/dav-9201/dav-9202`；`run_950.py` 会使用设备 0 编译、运行并比较参考结果。单项 CodeGen 可用 `CASE_FILTER=M05_mixed2_manual_explicit_flat_vf python3 run_codegen.py`，单项 950 运行可用 `python3 run_950.py M05_mixed2_manual_explicit_flat_vf`。机器可读证据在 `manifest.json`、`runtime_950_summary.json`、`codegen_summary.json`。

## 960 真机执行

在装有 Ascend960DT 或 Ascend960PR 的机器上，先构建本仓库，并从仓库内逐项运行。`run_960.py` 默认通过 `acl.get_soc_name()` 将 DT/PR 映射到 `dav-9201/dav-9202`；`--arch` 可显式指定，但与实机不一致时会报错。默认设备为 0，可用 `--device` 调整。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd testing/ascend/960_adapt/case
python3 run_960.py C01_kernel_vector_flat
# 也可显式指定：python3 run_960.py C01_kernel_vector_flat --arch dav-9201 --device 0
```

脚本按 `manifest.json` 中的 `modes` 真正编译并启动 NPU，与参考值比较；一个进程只处理一个用例（但会执行该用例列出的全部 auto 配置）。实际编译源码写入 `runtime_codegen/<arch>/`，结果写入 `runtime_960_<arch>_summary.json`，异常堆栈写入 `runtime_errors/<arch>/`。遇到可能等待同步的用例，建议在外层使用 `timeout 180s python3 run_960.py <完整用例名>` 逐项运行。现有结果只证明 950 真机执行及 960 CodeGen；本仓库尚无 960 真机结果。

## 排除项

`exploratory/` 保存未满足所有前提的候选与原始结果：部分无同步的手动平铺用例在 950 数值失败；C08 在 950 通过但 960 CodeGen 拒绝 SS Buffer；C09 的 950 执行停滞；M09 在 950 编译期因手动 `T.MixedKernel` 软件 UB→L1 被拒绝，M10 改用 `T.Kernel` 后 950 执行超时。它们未计入通过矩阵。C10 的 950 同步与写点结果已验证，但 960 生成后仍有两个 set、一个 wait 的结构，需在 960 真机继续验证该同步行为；本报告不将 CodeGen 成功当作运行正确。
