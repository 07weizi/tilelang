# 复杂用例补充验证

此目录补充 `case/` 原有矩阵，覆盖归约、显式 sid、`dual_copy`、GEMM、自动及手动同步。所有前端程序和三种架构生成的完整 AscendC 源码直接嵌在 [results.md](results.md) 的下拉项中。

## 结果口径

- 5 份前端程序，5 个配置；950 真机编译和数值执行全部通过。每项实际编译源码与保存的 950 CodeGen 逐字一致。
- 950 (`dav-3510`)、960DT (`dav-9201`)、960PR (`dav-9202`) 共 15 份 AscendC CodeGen 全部生成成功。960 仅静态检查生成代码，没有在 960 真机编译或执行。
- 数值输入随行变化，分别比较 `sum(A, dim=1)`、`max(A, dim=1)`、`sum(Q @ K.T, dim=1)`；容差 `atol=0.35, rtol=0.003`。

## 结果总览

| 用例 | 自动调度 | 950 真机 | 950 启动 | 960DT 启动 | 960PR 启动 |
| --- | --- | --- | --- | --- | --- |
| [R01_kernel_flat_reduce_sum](results.md#r01_kernel_flat_reduce_sum) | `True` | 通过；最大绝对误差 `0.000244140625` | `__vector__` | `__vector__` | `__vector__` |
| [R02_mixed2_sid_reduce_max](results.md#r02_mixed2_sid_reduce_max) | `True` | 通过；最大绝对误差 `0.0` | `__mix__(1, 2)` | `__vector__` | `__vector__` |
| [R03_kernel_auto_gemm_dual_reduce](results.md#r03_kernel_auto_gemm_dual_reduce) | `True` | 通过；最大绝对误差 `0.0` | `__mix__(1, 2)` | `__mix__(1, 1)` | `__mix__(1, 1)` |
| [R04_kernel_manual_gm_dual_reduce](results.md#r04_kernel_manual_gm_dual_reduce) | `False` | 通过；最大绝对误差 `0.000244140625` | `__mix__(1, 2)` | `__vector__` | `__vector__` |
| [R05_mixed2_manual_cube_dual_reduce](results.md#r05_mixed2_manual_cube_dual_reduce) | `False` | 通过；最大绝对误差 `0.0` | `__mix__(1, 2)` | `__mix__(1, 1)` | `__mix__(1, 1)` |

## 重跑

在 `tl_gzh` 容器执行；`run_950.py` 的参数必须是 `manifest.json` 中的完整用例名：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /home/g00559402/tmp/960_adapt/case/complex
python3 run_codegen.py
for name in R01_kernel_flat_reduce_sum R02_mixed2_sid_reduce_max R03_kernel_auto_gemm_dual_reduce R04_kernel_manual_gm_dual_reduce R05_mixed2_manual_cube_dual_reduce; do
    python3 run_950.py "$name"
done
```

脚本通过 `../bootstrap.py` 定位仓库源码；原验证目录的 `isolation/` 只是旧机器构建库的回放入口，不随仓库提交。新机器应先从本分支构建当前 `libtilelang.so`。这些结果生成时仓库 HEAD 为 `d50de2d3116ea84be189c581348c29d7c2483c3e`，使用了当时未提交的 960 适配工作区；现已将生产代码提交为 `70b8aa48a81e7216b63e015697ceacbaeadae3fd`。所用 `libtilelang.so` SHA256 为 `51208437d9f0e758f3ee76fb6c84c8aa8749c809ca45a16d243f1a1a67ae99be`。

960 真机运行同样逐项执行，例如从仓库根目录：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd testing/ascend/960_adapt/case/complex
python3 run_960.py R03_kernel_auto_gemm_dual_reduce
```

默认通过 `acl.get_soc_name()` 识别 960DT/960PR；支持 `--arch dav-9201|dav-9202`、`--device N` 和 `--repo /path/to/checkout`。结果保存在本目录 `runtime_960_<arch>_summary.json`，实际编译源码保存在 `runtime_codegen/<arch>/`。当前尚未在 960 真机执行这些用例。

原始记录：[manifest.json](manifest.json)、[codegen_summary.json](codegen_summary.json)、[runtime_950_summary.json](runtime_950_summary.json) 和 `codegen/` 下 15 份源码。
