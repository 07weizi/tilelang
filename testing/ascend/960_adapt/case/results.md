# AscendC 前端用例与完整生成代码

> 950 数值验证是真机执行。960DT/960PR 仅生成 AscendC 代码，未在 960 真机编译或执行。

下方每一项直接展示完整前端源码、950 真机结果及三个架构的完整 AscendC CodeGen。原始文件也分别保存在 `cases/` 和 `codegen/`。

## M08 快速定位

M08 位于本文末尾的下拉项。`auto=False`：950 真机数值通过（`max_abs_error=0.0`）；960DT 和 960PR 的 AscendC CodeGen 均成功，启动形式均为 `mix(1,1)`。

- 前端：[M08 源码](cases/M08_mixed2_manual_dual_l0c_ub.py)
- 960DT：[完整 AscendC 代码](codegen/dav-9201/M08_mixed2_manual_dual_l0c_ub__auto_0.cpp)
- 960PR：[完整 AscendC 代码](codegen/dav-9202/M08_mixed2_manual_dual_l0c_ub__auto_0.cpp)

这里的“960 结果”指 CodeGen；当前没有 960 真机执行结果。

<details><summary>C01_kernel_vector_flat · auto=True · 950 数值通过 · 960DT vector · 960PR vector</summary>

## C01_kernel_vector_flat · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与输入 A 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C01_kernel_vector_flat.py`](cases/C01_kernel_vector_flat.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        w = T.alloc_shared((128, 128), "float32")
        T.copy(A, w)
        T.copy(w, O)
```

### 950 AscendC CodeGen (`dav-3510`，`vector`)

独立文件：[`codegen/dav-3510/C01_kernel_vector_flat__auto_1.cpp`](codegen/dav-3510/C01_kernel_vector_flat__auto_1.cpp)；SHA256 `9748d32f203e7c21d224e67f9a28b0fabd6b439035168e931e6e9b79d901d447`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *w = (__ubuf__ float *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 65536, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 65536, 65536);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(w[0]))), 1, 65536, static_cast<asc_store_l2_cache_mode>(4), 65536, 65536);
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/C01_kernel_vector_flat__auto_1.cpp`](codegen/dav-9201/C01_kernel_vector_flat__auto_1.cpp)；SHA256 `9748d32f203e7c21d224e67f9a28b0fabd6b439035168e931e6e9b79d901d447`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *w = (__ubuf__ float *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 65536, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 65536, 65536);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(w[0]))), 1, 65536, static_cast<asc_store_l2_cache_mode>(4), 65536, 65536);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/C01_kernel_vector_flat__auto_1.cpp`](codegen/dav-9202/C01_kernel_vector_flat__auto_1.cpp)；SHA256 `9748d32f203e7c21d224e67f9a28b0fabd6b439035168e931e6e9b79d901d447`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *w = (__ubuf__ float *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 65536, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 65536, 65536);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(w[0]))), 1, 65536, static_cast<asc_store_l2_cache_mode>(4), 65536, 65536);
}
```

</details>

<details><summary>C02_kernel_cube · auto=True · 950 数值通过 · 960DT cube · 960PR cube</summary>

## C02_kernel_cube · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与 Q @ K.T 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C02_kernel_cube.py`](cases/C02_kernel_cube.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        T.copy(Q, q)
        T.copy(K, k)
        T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
        T.copy(acc, O)
```

### 950 AscendC CodeGen (`dav-3510`，`cube`)

独立文件：[`codegen/dav-3510/C02_kernel_cube__auto_1.cpp`](codegen/dav-3510/C02_kernel_cube__auto_1.cpp)；SHA256 `018d47513abecc24156e29607d29e3b2bb856f5d4661555aab289a9211652cf4`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960DT AscendC CodeGen (`dav-9201`，`cube`)

独立文件：[`codegen/dav-9201/C02_kernel_cube__auto_1.cpp`](codegen/dav-9201/C02_kernel_cube__auto_1.cpp)；SHA256 `018d47513abecc24156e29607d29e3b2bb856f5d4661555aab289a9211652cf4`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`cube`)

独立文件：[`codegen/dav-9202/C02_kernel_cube__auto_1.cpp`](codegen/dav-9202/C02_kernel_cube__auto_1.cpp)；SHA256 `018d47513abecc24156e29607d29e3b2bb856f5d4661555aab289a9211652cf4`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

</details>

<details><summary>C03_mixed1_vector · auto=True · 950 数值通过 · 960DT vector · 960PR vector</summary>

## C03_mixed1_vector · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与输入 A 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C03_mixed1_vector.py`](cases/C03_mixed1_vector.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=1):
        u = T.alloc_shared((128, 128), "float32")
        T.copy(A, u)
        T.copy(u, O)
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/C03_mixed1_vector__auto_1.cpp`](codegen/dav-3510/C03_mixed1_vector__auto_1.cpp)；SHA256 `c8e2032154fd8d3a99cae2efcb84e7acad29328c073c7d6030fe6025ed629225`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIV {
    if (asc_get_sub_block_id() == 0) {
      int32_t sid = asc_get_sub_block_id();
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 65536, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 65536, 65536);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 65536, static_cast<asc_store_l2_cache_mode>(4), 65536, 65536);
    }
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/C03_mixed1_vector__auto_1.cpp`](codegen/dav-9201/C03_mixed1_vector__auto_1.cpp)；SHA256 `04b1af34ed7061b5113e642b1ccd7b0c9b8bc4904f0be5e21c7fa3a5e17f8c9c`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *u = (__ubuf__ float *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 65536, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 65536, 65536);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 65536, static_cast<asc_store_l2_cache_mode>(4), 65536, 65536);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/C03_mixed1_vector__auto_1.cpp`](codegen/dav-9202/C03_mixed1_vector__auto_1.cpp)；SHA256 `04b1af34ed7061b5113e642b1ccd7b0c9b8bc4904f0be5e21c7fa3a5e17f8c9c`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *u = (__ubuf__ float *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 65536, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 65536, 65536);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 65536, static_cast<asc_store_l2_cache_mode>(4), 65536, 65536);
}
```

</details>

<details><summary>C04_mixed2_vector_sid · auto=True · 950 数值通过 · 960DT vector · 960PR vector</summary>

## C04_mixed2_vector_sid · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与输入 A 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C04_mixed2_vector_sid.py`](cases/C04_mixed2_vector_sid.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        w = T.alloc_shared((128, 128), "float32")
        T.copy(A[sid * 64 : (sid + 1) * 64, :], w[sid * 64 : (sid + 1) * 64, :])
        T.copy(w[sid * 64 : (sid + 1) * 64, :], O[sid * 64 : (sid + 1) * 64, :])
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/C04_mixed2_vector_sid__auto_1.cpp`](codegen/dav-3510/C04_mixed2_vector_sid__auto_1.cpp)；SHA256 `b0c40bc9968c5912039d9e840fcc014dd11f93af3f58c126c274fc19d2078a52`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *w = (__ubuf__ float *)0;
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(w[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    } else {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(w[8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    }
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/C04_mixed2_vector_sid__auto_1.cpp`](codegen/dav-9201/C04_mixed2_vector_sid__auto_1.cpp)；SHA256 `117d2a707ee715ee6ef0ea6325e4234c8ce4cff8477ef1b704670184c0919dc5`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *w = (__ubuf__ float *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(w[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(w[8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/C04_mixed2_vector_sid__auto_1.cpp`](codegen/dav-9202/C04_mixed2_vector_sid__auto_1.cpp)；SHA256 `117d2a707ee715ee6ef0ea6325e4234c8ce4cff8477ef1b704670184c0919dc5`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *w = (__ubuf__ float *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(w[8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(w[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(w[8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
}
```

</details>

<details><summary>C05_mixed1_cube · auto=True · 950 数值通过 · 960DT cube · 960PR cube</summary>

## C05_mixed1_cube · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与 Q @ K.T 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C05_mixed1_cube.py`](cases/C05_mixed1_cube.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=1):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        T.copy(Q, q)
        T.copy(K, k)
        T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
        T.copy(acc, O)
```

### 950 AscendC CodeGen (`dav-3510`，`cube`)

独立文件：[`codegen/dav-3510/C05_mixed1_cube__auto_1.cpp`](codegen/dav-3510/C05_mixed1_cube__auto_1.cpp)；SHA256 `018d47513abecc24156e29607d29e3b2bb856f5d4661555aab289a9211652cf4`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960DT AscendC CodeGen (`dav-9201`，`cube`)

独立文件：[`codegen/dav-9201/C05_mixed1_cube__auto_1.cpp`](codegen/dav-9201/C05_mixed1_cube__auto_1.cpp)；SHA256 `018d47513abecc24156e29607d29e3b2bb856f5d4661555aab289a9211652cf4`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`cube`)

独立文件：[`codegen/dav-9202/C05_mixed1_cube__auto_1.cpp`](codegen/dav-9202/C05_mixed1_cube__auto_1.cpp)；SHA256 `018d47513abecc24156e29607d29e3b2bb856f5d4661555aab289a9211652cf4`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

</details>

<details><summary>C06_mixed2_cube · auto=True · 950 数值通过 · 960DT cube · 960PR cube</summary>

## C06_mixed2_cube · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与 Q @ K.T 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C06_mixed2_cube.py`](cases/C06_mixed2_cube.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        T.copy(Q, q)
        T.copy(K, k)
        T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
        T.copy(acc, O)
```

### 950 AscendC CodeGen (`dav-3510`，`cube`)

独立文件：[`codegen/dav-3510/C06_mixed2_cube__auto_1.cpp`](codegen/dav-3510/C06_mixed2_cube__auto_1.cpp)；SHA256 `018d47513abecc24156e29607d29e3b2bb856f5d4661555aab289a9211652cf4`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960DT AscendC CodeGen (`dav-9201`，`cube`)

独立文件：[`codegen/dav-9201/C06_mixed2_cube__auto_1.cpp`](codegen/dav-9201/C06_mixed2_cube__auto_1.cpp)；SHA256 `018d47513abecc24156e29607d29e3b2bb856f5d4661555aab289a9211652cf4`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`cube`)

独立文件：[`codegen/dav-9202/C06_mixed2_cube__auto_1.cpp`](codegen/dav-9202/C06_mixed2_cube__auto_1.cpp)；SHA256 `018d47513abecc24156e29607d29e3b2bb856f5d4661555aab289a9211652cf4`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

</details>

<details><summary>C07_kernel_vector_sid · auto=False · 950 数值通过 · 960DT vector · 960PR vector</summary>

## C07_kernel_vector_sid · auto=False

- 950：编译成功、真机执行成功，与参考值一致；observed=[10.0, 20.0]。
- 参考值：O[0,0]=10、O[16,0]=20；只比较写入点。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C07_kernel_vector_sid.py`](cases/C07_kernel_vector_sid.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((32, 64), "float32"), Q: T.Tensor((32, 32), "bfloat16"), K: T.Tensor((64, 32), "bfloat16"), O: T.Tensor((32, 64), "float32")
):
    with T.Kernel(1):
        with T.Vector() as sid:
            if sid == 0:
                O[0, 0] = 10.0
            if sid == 1:
                O[16, 0] = 20.0
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/C07_kernel_vector_sid__auto_0.cpp`](codegen/dav-3510/C07_kernel_vector_sid__auto_0.cpp)；SHA256 `b1b0918f1fbd78a68ac1681c69c4931f0e3b7c8de8cbd3918561f28c7a7dbdf7`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* O) {
  asc_init();
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1.4p+3f/*1.000000e+01*/));
    }
    if (sid == 1) {
      tl::write_gm_bypass_dcache(((__gm__ float*)O + 1024), float(0x1.4p+4f/*2.000000e+01*/));
    }
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/C07_kernel_vector_sid__auto_0.cpp`](codegen/dav-9201/C07_kernel_vector_sid__auto_0.cpp)；SHA256 `d0c03f93062be2364bef9d031cd41c7fc9e7dc7a3e117d3aeeb4f709ac35484f`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* O) {
  asc_init();
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1.4p+3f/*1.000000e+01*/));
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 1024), float(0x1.4p+4f/*2.000000e+01*/));
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/C07_kernel_vector_sid__auto_0.cpp`](codegen/dav-9202/C07_kernel_vector_sid__auto_0.cpp)；SHA256 `d0c03f93062be2364bef9d031cd41c7fc9e7dc7a3e117d3aeeb4f709ac35484f`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* O) {
  asc_init();
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1.4p+3f/*1.000000e+01*/));
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 1024), float(0x1.4p+4f/*2.000000e+01*/));
}
```

</details>

<details><summary>C07_kernel_vector_sid · auto=True · 950 数值通过 · 960DT vector · 960PR vector</summary>

## C07_kernel_vector_sid · auto=True

- 950：编译成功、真机执行成功，与参考值一致；observed=[10.0, 20.0]。
- 参考值：O[0,0]=10、O[16,0]=20；只比较写入点。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C07_kernel_vector_sid.py`](cases/C07_kernel_vector_sid.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((32, 64), "float32"), Q: T.Tensor((32, 32), "bfloat16"), K: T.Tensor((64, 32), "bfloat16"), O: T.Tensor((32, 64), "float32")
):
    with T.Kernel(1):
        with T.Vector() as sid:
            if sid == 0:
                O[0, 0] = 10.0
            if sid == 1:
                O[16, 0] = 20.0
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/C07_kernel_vector_sid__auto_1.cpp`](codegen/dav-3510/C07_kernel_vector_sid__auto_1.cpp)；SHA256 `8e88957404ca7deeecabb9b3179adfb6db9de2a24fe2d305c4fd828e38084151`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* O) {
  asc_init();
  if ASC_IS_AIV {
    if ASC_IS_AIV {
      int32_t sid = asc_get_sub_block_id();
      if (sid == 0) {
        tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1.4p+3f/*1.000000e+01*/));
      }
      if (sid == 1) {
        tl::write_gm_bypass_dcache(((__gm__ float*)O + 1024), float(0x1.4p+4f/*2.000000e+01*/));
      }
    }
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/C07_kernel_vector_sid__auto_1.cpp`](codegen/dav-9201/C07_kernel_vector_sid__auto_1.cpp)；SHA256 `d0c03f93062be2364bef9d031cd41c7fc9e7dc7a3e117d3aeeb4f709ac35484f`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* O) {
  asc_init();
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1.4p+3f/*1.000000e+01*/));
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 1024), float(0x1.4p+4f/*2.000000e+01*/));
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/C07_kernel_vector_sid__auto_1.cpp`](codegen/dav-9202/C07_kernel_vector_sid__auto_1.cpp)；SHA256 `d0c03f93062be2364bef9d031cd41c7fc9e7dc7a3e117d3aeeb4f709ac35484f`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* O) {
  asc_init();
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1.4p+3f/*1.000000e+01*/));
  tl::write_gm_bypass_dcache(((__gm__ float*)O + 1024), float(0x1.4p+4f/*2.000000e+01*/));
}
```

</details>

<details><summary>D01_kernel_dual_l0c_ub · auto=True · 950 数值通过 · 960DT mix(1,1) · 960PR mix(1,1)</summary>

## D01_kernel_dual_l0c_ub · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与 Q @ K.T 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/D01_kernel_dual_l0c_ub.py`](cases/D01_kernel_dual_l0c_ub.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        u = T.alloc_shared((64, 128), "float32")
        T.copy(Q, q)
        T.copy(K, k)
        T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
        T.dual_copy(acc, u)
        T.dual_copy(u, O)
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/D01_kernel_dual_l0c_ub__auto_1.cpp`](codegen/dav-3510/D01_kernel_dual_l0c_ub__auto_1.cpp)；SHA256 `6d7c37bb9b35a8604daf32c9cdc32909d4466f13fd035f0103b3875119cfd245`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(u[0])), ((__cc__ float*)acc), 128, 128, 128, 128, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
    asc_sync_intra_arrive(PIPE_FIX, 16);
  }
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      asc_sync_intra_wait(PIPE_MTE3, 0);
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
    } else {
      asc_sync_intra_wait(PIPE_MTE3, 0);
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
    }
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`mix(1,1)`)

独立文件：[`codegen/dav-9201/D01_kernel_dual_l0c_ub__auto_1.cpp`](codegen/dav-9201/D01_kernel_dual_l0c_ub__auto_1.cpp)；SHA256 `3be9095f489f5fe4c1bd860735f63b9cecba0675493b4a680c6bb32689f7313e`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0])), ((__cc__ float*)acc), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 1);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192])), ((__cc__ float*)acc + 1024), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
  }
  if ASC_IS_AIV {
    int32_t sid = 0;
    asc_sync_intra_wait(PIPE_MTE3, 1);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
    asc_sync_intra_wait(PIPE_MTE3, 0);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
  }
}
```

### 960PR AscendC CodeGen (`dav-9202`，`mix(1,1)`)

独立文件：[`codegen/dav-9202/D01_kernel_dual_l0c_ub__auto_1.cpp`](codegen/dav-9202/D01_kernel_dual_l0c_ub__auto_1.cpp)；SHA256 `3be9095f489f5fe4c1bd860735f63b9cecba0675493b4a680c6bb32689f7313e`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0])), ((__cc__ float*)acc), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 1);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192])), ((__cc__ float*)acc + 1024), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
  }
  if ASC_IS_AIV {
    int32_t sid = 0;
    asc_sync_intra_wait(PIPE_MTE3, 1);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
    asc_sync_intra_wait(PIPE_MTE3, 0);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
  }
}
```

</details>

<details><summary>D02_mixed2_dual_gm_ub · auto=True · 950 数值通过 · 960DT vector · 960PR vector</summary>

## D02_mixed2_dual_gm_ub · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与输入 A 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/D02_mixed2_dual_gm_ub.py`](cases/D02_mixed2_dual_gm_ub.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        u = T.alloc_shared((64, 128), "float32")
        T.dual_copy(A, u)
        T.copy(u, O[sid * 64 : (sid + 1) * 64, :])
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/D02_mixed2_dual_gm_ub__auto_1.cpp`](codegen/dav-3510/D02_mixed2_dual_gm_ub__auto_1.cpp)；SHA256 `25ecf80419ffb83053b09eaceccde722937dc21efa7a0fadd51697e737dc78f8`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    } else {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    }
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/D02_mixed2_dual_gm_ub__auto_1.cpp`](codegen/dav-9201/D02_mixed2_dual_gm_ub__auto_1.cpp)；SHA256 `1dc7fbd6eabe874d55c847d336c80f005cbf9e1c246c1174479c4c33014ad691`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/D02_mixed2_dual_gm_ub__auto_1.cpp`](codegen/dav-9202/D02_mixed2_dual_gm_ub__auto_1.cpp)；SHA256 `1dc7fbd6eabe874d55c847d336c80f005cbf9e1c246c1174479c4c33014ad691`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
}
```

</details>

<details><summary>D03_mixed2_dual_ub_gm · auto=True · 950 数值通过 · 960DT vector · 960PR vector</summary>

## D03_mixed2_dual_ub_gm · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与输入 A 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/D03_mixed2_dual_ub_gm.py`](cases/D03_mixed2_dual_ub_gm.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        u = T.alloc_shared((64, 128), "float32")
        T.copy(A[sid * 64 : (sid + 1) * 64, :], u)
        T.dual_copy(u, O)
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/D03_mixed2_dual_ub_gm__auto_1.cpp`](codegen/dav-3510/D03_mixed2_dual_ub_gm__auto_1.cpp)；SHA256 `94f600b921705f66accc8f841432e487dc3102403a8cd6915b6320207fa25dac`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
    } else {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
    }
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/D03_mixed2_dual_ub_gm__auto_1.cpp`](codegen/dav-9201/D03_mixed2_dual_ub_gm__auto_1.cpp)；SHA256 `11acaf01c0139caf037b78db16cc829d3905d7edbbbbc38bcf5c127cc82250e0`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/D03_mixed2_dual_ub_gm__auto_1.cpp`](codegen/dav-9202/D03_mixed2_dual_ub_gm__auto_1.cpp)；SHA256 `11acaf01c0139caf037b78db16cc829d3905d7edbbbbc38bcf5c127cc82250e0`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
}
```

</details>

<details><summary>D04_mixed2_dual_ub_l1 · auto=True · 950 数值通过 · 960DT mix(1,1) · 960PR mix(1,1)</summary>

## D04_mixed2_dual_ub_l1 · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与 A @ A.T 逐元素近似相等，atol=rtol=0.2。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/D04_mixed2_dual_ub_l1.py`](cases/D04_mixed2_dual_ub_l1.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        u = T.alloc_shared((64, 128), "float32")
        l1 = T.alloc_l1((128, 128), "float32")
        acc = T.alloc_l0c((128, 128), "float32")
        T.copy(A[sid * 64 : (sid + 1) * 64, :], u)
        T.dual_copy(u, l1)
        T.gemm(l1, l1, acc, transpose_B=True, clear_accum=True)
        T.copy(acc, O)
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/D04_mixed2_dual_ub_l1__auto_1.cpp`](codegen/dav-3510/D04_mixed2_dual_ub_l1__auto_1.cpp)；SHA256 `ed032fe3642c4c99a2ab69bde8a30c14c8044ba1d6289c2a52f9b41fd672bfad`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/nd2nz_copy.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __cbuf__ float *l1 = (__cbuf__ float *)0;
  __cc__ float *acc = (__cc__ float *)0;
  if ASC_IS_AIC {
    asc_sync_intra_wait(PIPE_MTE1, 16);
    asc_sync_intra_wait(PIPE_MTE1, 0);
    ascend_gemm_l1<128, 128, 128, 64, true, float>(((__cc__ float*)acc), ((__cbuf__ float*)l1), ((__cbuf__ float*)l1), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
  }
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8320]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      ascend_nd2nz_scatter<64, 128, 65, float, float>((__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[8320]))), (__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))));
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)l1)), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), 16, 64, 1, 64);
      asc_sync_intra_arrive(PIPE_MTE3, 0);
    } else {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8320]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      ascend_nd2nz_scatter<64, 128, 65, float, float>((__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[8320]))), (__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))));
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)l1 + 512)), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), 16, 64, 1, 64);
      asc_sync_intra_arrive(PIPE_MTE3, 0);
    }
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`mix(1,1)`)

独立文件：[`codegen/dav-9201/D04_mixed2_dual_ub_l1__auto_1.cpp`](codegen/dav-9201/D04_mixed2_dual_ub_l1__auto_1.cpp)；SHA256 `d0e0c85d189dcb1a9b6650fbbdf90c3aff093d29f8e18b8c7d5ed130b42cbb80`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/nd2nz_copy.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __cbuf__ float *l1 = (__cbuf__ float *)0;
  __cc__ float *acc = (__cc__ float *)0;
  if ASC_IS_AIC {
    asc_sync_intra_wait(PIPE_MTE1, 0);
    ascend_gemm_l1<128, 128, 128, 64, true, float>(((__cc__ float*)acc), ((__cbuf__ float*)l1), ((__cbuf__ float*)l1), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
  }
  if ASC_IS_AIV {
    int32_t sid = 0;
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)16640]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)24832]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    ascend_nd2nz_scatter<64, 128, 65, float, float>((__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)16640]))), (__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))));
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    ascend_nd2nz_scatter<64, 128, 65, float, float>((__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)24832]))), (__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320]))));
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)l1)), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 16, 64, 1, 64);
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)l1 + 512)), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320]))), 16, 64, 1, 64);
    asc_sync_intra_arrive(PIPE_MTE3, 0);
  }
}
```

### 960PR AscendC CodeGen (`dav-9202`，`mix(1,1)`)

独立文件：[`codegen/dav-9202/D04_mixed2_dual_ub_l1__auto_1.cpp`](codegen/dav-9202/D04_mixed2_dual_ub_l1__auto_1.cpp)；SHA256 `d0e0c85d189dcb1a9b6650fbbdf90c3aff093d29f8e18b8c7d5ed130b42cbb80`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/nd2nz_copy.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __cbuf__ float *l1 = (__cbuf__ float *)0;
  __cc__ float *acc = (__cc__ float *)0;
  if ASC_IS_AIC {
    asc_sync_intra_wait(PIPE_MTE1, 0);
    ascend_gemm_l1<128, 128, 128, 64, true, float>(((__cc__ float*)acc), ((__cbuf__ float*)l1), ((__cbuf__ float*)l1), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
  }
  if ASC_IS_AIV {
    int32_t sid = 0;
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)16640]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)24832]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
    ascend_nd2nz_scatter<64, 128, 65, float, float>((__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)16640]))), (__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))));
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    ascend_nd2nz_scatter<64, 128, 65, float, float>((__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)24832]))), (__ubuf__ float*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320]))));
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)l1)), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 16, 64, 1, 64);
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)l1 + 512)), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320]))), 16, 64, 1, 64);
    asc_sync_intra_arrive(PIPE_MTE3, 0);
  }
}
```

</details>

<details><summary>C10_kernel_manual_sync_points · auto=False · 950 数值通过 · 960DT mix(1,1) · 960PR mix(1,1)</summary>

## C10_kernel_manual_sync_points · auto=False

- 950：编译成功、真机执行成功，与参考值一致；observed=[1.0, 2.0]。
- 参考值：O[0,0]=1、O[1,0]=2；只比较写入点。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C10_kernel_manual_sync_points.py`](cases/C10_kernel_manual_sync_points.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        q = T.alloc_l1((128, 32), "bfloat16")
        with T.Cube():
            T.copy(Q, q)
            T.ascend_cross_core_set_flag(4, "PIPE_S", 0)
            T.ascend_cross_core_set_flag(4, "PIPE_S", 16)
        with T.Vector() as sid:
            T.ascend_cross_core_wait_flag(4, "PIPE_S", 0)
            O[sid, 0] = T.Cast("float32", sid + 1)
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/C10_kernel_manual_sync_points__auto_0.cpp`](codegen/dav-3510/C10_kernel_manual_sync_points__auto_0.cpp)；SHA256 `6ef8f1b4cf2ed19e87922324923c4aa3aa9274ef798a49f19ec7e7e52cfcb27c`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ bfloat16_t *q = (__cbuf__ bfloat16_t *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)q), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_intra_arrive(PIPE_S, 0);
    asc_sync_intra_arrive(PIPE_S, 16);
  }
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    asc_sync_intra_wait(PIPE_S, 0);
    tl::write_gm_bypass_dcache(((__gm__ float*)O + (sid * 128)), ((float)(sid + 1)));
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`mix(1,1)`)

独立文件：[`codegen/dav-9201/C10_kernel_manual_sync_points__auto_0.cpp`](codegen/dav-9201/C10_kernel_manual_sync_points__auto_0.cpp)；SHA256 `bd4e894175bcb2082281eba079854cfc11252ed4075c37534da3de72c05d9983`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  int32_t sid = 0;
  __cbuf__ bfloat16_t *q = (__cbuf__ bfloat16_t *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)q), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_intra_arrive(PIPE_S, 0);
    asc_sync_intra_arrive(PIPE_S, 16);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_S, 0);
    tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1p+0f/*1.000000e+00*/));
    tl::write_gm_bypass_dcache(((__gm__ float*)O + 128), float(0x1p+1f/*2.000000e+00*/));
  }
}
```

### 960PR AscendC CodeGen (`dav-9202`，`mix(1,1)`)

独立文件：[`codegen/dav-9202/C10_kernel_manual_sync_points__auto_0.cpp`](codegen/dav-9202/C10_kernel_manual_sync_points__auto_0.cpp)；SHA256 `bd4e894175bcb2082281eba079854cfc11252ed4075c37534da3de72c05d9983`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/dcache_bypass.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  int32_t sid = 0;
  __cbuf__ bfloat16_t *q = (__cbuf__ bfloat16_t *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)q), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_intra_arrive(PIPE_S, 0);
    asc_sync_intra_arrive(PIPE_S, 16);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_S, 0);
    tl::write_gm_bypass_dcache(((__gm__ float*)O + 0), float(0x1p+0f/*1.000000e+00*/));
    tl::write_gm_bypass_dcache(((__gm__ float*)O + 128), float(0x1p+1f/*2.000000e+00*/));
  }
}
```

</details>

<details><summary>C11_mixed1_cube_vector · auto=True · 950 数值通过 · 960DT mix(1,1) · 960PR mix(1,1)</summary>

## C11_mixed1_cube_vector · auto=True

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：上半块为 Q @ K.T，下半块为 A，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/C11_mixed1_cube_vector.py`](cases/C11_mixed1_cube_vector.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=1) as (bx, sid):
        q = T.alloc_l1((64, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((64, 128), "float32")
        u = T.alloc_shared((64, 128), "float32")
        T.copy(Q[0:64, :], q)
        T.copy(K, k)
        T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
        T.copy(acc, O[0:64, :])
        T.copy(A[64:128, :], u)
        T.copy(u, O[64:128, :])
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/C11_mixed1_cube_vector__auto_1.cpp`](codegen/dav-3510/C11_mixed1_cube_vector__auto_1.cpp)；SHA256 `a1da71f0612ad37187913c02b50f016e310f33c8dd04eb03ca3f2cb1bbb8817a`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 64, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    ascend_gemm_l1<64, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), ((__cbuf__ bfloat16_t*)buf_dyn_l1), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 64, 128, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
  }
  if ASC_IS_AIV {
    if (asc_get_sub_block_id() == 0) {
      int32_t sid = asc_get_sub_block_id();
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    }
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`mix(1,1)`)

独立文件：[`codegen/dav-9201/C11_mixed1_cube_vector__auto_1.cpp`](codegen/dav-9201/C11_mixed1_cube_vector__auto_1.cpp)；SHA256 `4bc88998ce77c6f28dd57e59409488c63d383eca8df86fdf14d8fddc673370e9`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ float* A, __gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 64, 32, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    ascend_gemm_l1<64, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), ((__cbuf__ bfloat16_t*)buf_dyn_l1), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 64, 128, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
  }
  if ASC_IS_AIV {
    int32_t sid = 0;
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  }
}
```

### 960PR AscendC CodeGen (`dav-9202`，`mix(1,1)`)

独立文件：[`codegen/dav-9202/C11_mixed1_cube_vector__auto_1.cpp`](codegen/dav-9202/C11_mixed1_cube_vector__auto_1.cpp)；SHA256 `4bc88998ce77c6f28dd57e59409488c63d383eca8df86fdf14d8fddc673370e9`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ float* A, __gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(64), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 64, 32, 0, 0);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(0));
    ascend_gemm_l1<64, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), ((__cbuf__ bfloat16_t*)buf_dyn_l1), (bool)1, 0, 0);
    asc_sync_notify(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_FIX, static_cast<event_t>(0));
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 64, 128, 64, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
  }
  if ASC_IS_AIV {
    int32_t sid = 0;
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  }
}
```

</details>

<details><summary>M01_kernel_manual_vector_dual_gm_ub · auto=False · 950 数值通过 · 960DT vector · 960PR vector</summary>

## M01_kernel_manual_vector_dual_gm_ub · auto=False

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与输入 A 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/M01_kernel_manual_vector_dual_gm_ub.py`](cases/M01_kernel_manual_vector_dual_gm_ub.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        u = T.alloc_shared((64, 128), "float32")
        with T.Vector() as sid:
            T.dual_copy(A, u)
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            T.copy(u, O[sid * 64 : (sid + 1) * 64, :])
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/M01_kernel_manual_vector_dual_gm_ub__auto_0.cpp`](codegen/dav-3510/M01_kernel_manual_vector_dual_gm_ub__auto_0.cpp)；SHA256 `3eadbb6c992e1744a1dc71cf7b030c61acc00c500760973fff5dfa4db8c62d4e`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[(sid * 8192)]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[(sid * 8192)]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/M01_kernel_manual_vector_dual_gm_ub__auto_0.cpp`](codegen/dav-9201/M01_kernel_manual_vector_dual_gm_ub__auto_0.cpp)；SHA256 `9c09b20f707d3a05a4ee7c4e2ed0763a5ce7a94c108bc7ff42e65d9ae62b3f60`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/M01_kernel_manual_vector_dual_gm_ub__auto_0.cpp`](codegen/dav-9202/M01_kernel_manual_vector_dual_gm_ub__auto_0.cpp)；SHA256 `9c09b20f707d3a05a4ee7c4e2ed0763a5ce7a94c108bc7ff42e65d9ae62b3f60`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
}
```

</details>

<details><summary>M02_kernel_manual_vector_dual_ub_gm · auto=False · 950 数值通过 · 960DT vector · 960PR vector</summary>

## M02_kernel_manual_vector_dual_ub_gm · auto=False

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与输入 A 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/M02_kernel_manual_vector_dual_ub_gm.py`](cases/M02_kernel_manual_vector_dual_ub_gm.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        u = T.alloc_shared((64, 128), "float32")
        with T.Vector() as sid:
            T.copy(A[sid * 64 : (sid + 1) * 64, :], u)
            T.ascend_set_flag("MTE2_MTE3", 0)
            T.ascend_wait_flag("MTE2_MTE3", 0)
            T.dual_copy(u, O)
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/M02_kernel_manual_vector_dual_ub_gm__auto_0.cpp`](codegen/dav-3510/M02_kernel_manual_vector_dual_ub_gm__auto_0.cpp)；SHA256 `58b9525a8ebb544df8d1e05b2837db067aa15846c4921dc72c4dd47f1cef3250`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(u[0]))), (__gm__ uint8_t*)((&(A[(sid * 8192)]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[(sid * 8192)]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/M02_kernel_manual_vector_dual_ub_gm__auto_0.cpp`](codegen/dav-9201/M02_kernel_manual_vector_dual_ub_gm__auto_0.cpp)；SHA256 `32b8eebe8a788fc05332a7c733524c72622bb96e6f7db7bc4d270a7e33d5773e`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/M02_kernel_manual_vector_dual_ub_gm__auto_0.cpp`](codegen/dav-9202/M02_kernel_manual_vector_dual_ub_gm__auto_0.cpp)；SHA256 `32b8eebe8a788fc05332a7c733524c72622bb96e6f7db7bc4d270a7e33d5773e`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(0), 32768, 32768);
}
```

</details>

<details><summary>M03_kernel_manual_cube · auto=False · 950 数值通过 · 960DT cube · 960PR cube</summary>

## M03_kernel_manual_cube · auto=False

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与 Q @ K.T 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/M03_kernel_manual_cube.py`](cases/M03_kernel_manual_cube.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        with T.Cube():
            T.copy(Q, q)
            T.copy(K, k)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.copy(acc, O)
```

### 950 AscendC CodeGen (`dav-3510`，`cube`)

独立文件：[`codegen/dav-3510/M03_kernel_manual_cube__auto_0.cpp`](codegen/dav-3510/M03_kernel_manual_cube__auto_0.cpp)；SHA256 `de9a3ce2ed8eb10b9d3d4800d3102d6edc60079232c4a8545e3479f5b6a6f90b`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync();
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync();
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960DT AscendC CodeGen (`dav-9201`，`cube`)

独立文件：[`codegen/dav-9201/M03_kernel_manual_cube__auto_0.cpp`](codegen/dav-9201/M03_kernel_manual_cube__auto_0.cpp)；SHA256 `de9a3ce2ed8eb10b9d3d4800d3102d6edc60079232c4a8545e3479f5b6a6f90b`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync();
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync();
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`cube`)

独立文件：[`codegen/dav-9202/M03_kernel_manual_cube__auto_0.cpp`](codegen/dav-9202/M03_kernel_manual_cube__auto_0.cpp)；SHA256 `de9a3ce2ed8eb10b9d3d4800d3102d6edc60079232c4a8545e3479f5b6a6f90b`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync();
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync();
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

</details>

<details><summary>M04_kernel_manual_vector_vf · auto=False · 950 数值通过 · 960DT vector · 960PR vector</summary>

## M04_kernel_manual_vector_vf · auto=False

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：O[0:2,0:64] = 2 × A[0:2,0:64]；只比较写入区域。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/M04_kernel_manual_vector_vf.py`](cases/M04_kernel_manual_vector_vf.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.Kernel(1):
        u = T.alloc_shared((64,), "float32")
        v = T.alloc_shared((64,), "float32")
        with T.Vector() as sid:
            T.copy(A[sid, 0:64], u)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                x = T.simd.vld(u[0])
                y = T.simd.vadd(x, x)
                T.simd.vsts(v[0], y)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(v, O[sid, 0:64])
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/M04_kernel_manual_vector_vf__auto_0.cpp`](codegen/dav-3510/M04_kernel_manual_vector_vf__auto_0.cpp)；SHA256 `0b4c5f435a97a8af6b8f1fb094312b98c6339db8b19c2259a27a1e577f862a17`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto x = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), 0);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  auto y = simd_inst::vadd(x, x, v, MODE_ZEROING);
  simd_inst::vsts_norm(y, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[64])), 0, v);
}

extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(A[(sid * 128)]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    main_kernel_simd_vf_0(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[(sid * 128)]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/M04_kernel_manual_vector_vf__auto_0.cpp`](codegen/dav-9201/M04_kernel_manual_vector_vf__auto_0.cpp)；SHA256 `c5ff71e509f9ad10ae55503f4fe73115a7c62e63100e7d8c8fd6b7cc7e9b632a`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto x_aiv0 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0])), 0);
  auto x_aiv1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64])), 0);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  auto y_aiv0 = simd_inst::vadd(x_aiv0, x_aiv0, v, MODE_ZEROING);
  auto y_aiv1 = simd_inst::vadd(x_aiv1, x_aiv1, v, MODE_ZEROING);
  simd_inst::vsts_norm(y_aiv0, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128])), 0, v);
  simd_inst::vsts_norm(y_aiv1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)192])), 0, v);
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), (__gm__ uint8_t*)((&(A[128]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[128]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)192]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/M04_kernel_manual_vector_vf__auto_0.cpp`](codegen/dav-9202/M04_kernel_manual_vector_vf__auto_0.cpp)；SHA256 `c5ff71e509f9ad10ae55503f4fe73115a7c62e63100e7d8c8fd6b7cc7e9b632a`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto x_aiv0 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0])), 0);
  auto x_aiv1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64])), 0);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  auto y_aiv0 = simd_inst::vadd(x_aiv0, x_aiv0, v, MODE_ZEROING);
  auto y_aiv1 = simd_inst::vadd(x_aiv1, x_aiv1, v, MODE_ZEROING);
  simd_inst::vsts_norm(y_aiv0, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128])), 0, v);
  simd_inst::vsts_norm(y_aiv1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)192])), 0, v);
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = 0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), (__gm__ uint8_t*)((&(A[128]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[128]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)192]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
}
```

</details>

<details><summary>M05_mixed2_manual_explicit_flat_vf · auto=False · 950 数值通过 · 960DT vector · 960PR vector</summary>

## M05_mixed2_manual_explicit_flat_vf · auto=False

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：O[0:4,0:64] = 2 × A[0:4,0:64]；只比较写入区域。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/M05_mixed2_manual_explicit_flat_vf.py`](cases/M05_mixed2_manual_explicit_flat_vf.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        u1 = T.alloc_shared((64,), "float32")
        v1 = T.alloc_shared((64,), "float32")
        u2 = T.alloc_shared((64,), "float32")
        v2 = T.alloc_shared((64,), "float32")
        with T.Vector():
            T.copy(A[sid, 0:64], u1)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                x = T.simd.vld(u1[0])
                y = T.simd.vadd(x, x)
                T.simd.vsts(v1[0], y)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(v1, O[sid, 0:64])
        T.copy(A[sid + 2, 0:64], u2)
        T.ascend_set_flag("MTE2_V", 1)
        T.ascend_wait_flag("MTE2_V", 1)
        with T.SimdVF():
            x = T.simd.vld(u2[0])
            y = T.simd.vadd(x, x)
            T.simd.vsts(v2[0], y)
        T.ascend_set_flag("V_MTE3", 1)
        T.ascend_wait_flag("V_MTE3", 1)
        T.copy(v2, O[sid + 2, 0:64])
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/M05_mixed2_manual_explicit_flat_vf__auto_0.cpp`](codegen/dav-3510/M05_mixed2_manual_explicit_flat_vf__auto_0.cpp)；SHA256 `ca28f6504e08a614a265ccc572e33f2d45af9f093dd977124728d6870c81cf71`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto x = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), 0);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  auto y = simd_inst::vadd(x, x, v, MODE_ZEROING);
  simd_inst::vsts_norm(y, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[64])), 0, v);
}

__simd_vf__ inline void main_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto x = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[128])), 0);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  auto y = simd_inst::vadd(x, x, v, MODE_ZEROING);
  simd_inst::vsts_norm(y, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[192])), 0, v);
}

extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = asc_get_sub_block_id();
  if ASC_IS_AIV {
    int32_t sid_1 = asc_get_sub_block_id();
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(A[(sid * 128)]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    main_kernel_simd_vf_0(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[(sid * 128)]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  }
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[128]))), (__gm__ uint8_t*)((&(A[((sid * 128) + 256)]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  main_kernel_simd_vf_1(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[((sid * 128) + 256)]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[192]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
}
```

### 960DT AscendC CodeGen (`dav-9201`，`vector`)

独立文件：[`codegen/dav-9201/M05_mixed2_manual_explicit_flat_vf__auto_0.cpp`](codegen/dav-9201/M05_mixed2_manual_explicit_flat_vf__auto_0.cpp)；SHA256 `dfbfa7c5401caf0a7ec827002d84ce8c19a02f0d0be97d357e4ac2fa0c91fafb`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto x_aiv0 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0])), 0);
  auto x_aiv1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64])), 0);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  auto y_aiv0 = simd_inst::vadd(x_aiv0, x_aiv0, v, MODE_ZEROING);
  auto y_aiv1 = simd_inst::vadd(x_aiv1, x_aiv1, v, MODE_ZEROING);
  simd_inst::vsts_norm(y_aiv0, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)256])), 0, v);
  simd_inst::vsts_norm(y_aiv1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)320])), 0, v);
}

__simd_vf__ inline void main_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto x_aiv0 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128])), 0);
  auto x_aiv1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)192])), 0);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  auto y_aiv0 = simd_inst::vadd(x_aiv0, x_aiv0, v, MODE_ZEROING);
  auto y_aiv1 = simd_inst::vadd(x_aiv1, x_aiv1, v, MODE_ZEROING);
  simd_inst::vsts_norm(y_aiv0, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)384])), 0, v);
  simd_inst::vsts_norm(y_aiv1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)448])), 0, v);
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), (__gm__ uint8_t*)((&(A[128]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)256]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[128]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)320]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128]))), (__gm__ uint8_t*)((&(A[256]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)192]))), (__gm__ uint8_t*)((&(A[384]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  main_kernel_simd_vf_1(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[256]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)384]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[384]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)448]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`vector`)

独立文件：[`codegen/dav-9202/M05_mixed2_manual_explicit_flat_vf__auto_0.cpp`](codegen/dav-9202/M05_mixed2_manual_explicit_flat_vf__auto_0.cpp)；SHA256 `dfbfa7c5401caf0a7ec827002d84ce8c19a02f0d0be97d357e4ac2fa0c91fafb`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto x_aiv0 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0])), 0);
  auto x_aiv1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64])), 0);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  auto y_aiv0 = simd_inst::vadd(x_aiv0, x_aiv0, v, MODE_ZEROING);
  auto y_aiv1 = simd_inst::vadd(x_aiv1, x_aiv1, v, MODE_ZEROING);
  simd_inst::vsts_norm(y_aiv0, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)256])), 0, v);
  simd_inst::vsts_norm(y_aiv1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)320])), 0, v);
}

__simd_vf__ inline void main_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto x_aiv0 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128])), 0);
  auto x_aiv1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)192])), 0);
  vector_bool v = asc_create_mask_b32(PAT_ALL);
  auto y_aiv0 = simd_inst::vadd(x_aiv0, x_aiv0, v, MODE_ZEROING);
  auto y_aiv1 = simd_inst::vadd(x_aiv1, x_aiv1, v, MODE_ZEROING);
  simd_inst::vsts_norm(y_aiv0, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)384])), 0, v);
  simd_inst::vsts_norm(y_aiv1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)448])), 0, v);
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), (__gm__ uint8_t*)((&(A[128]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)256]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[128]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)320]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128]))), (__gm__ uint8_t*)((&(A[256]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)192]))), (__gm__ uint8_t*)((&(A[384]))), 1, 256, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 256, 256);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  main_kernel_simd_vf_1(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[256]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)384]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[384]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)448]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
}
```

</details>

<details><summary>M06_mixed1_manual_cube · auto=False · 950 数值通过 · 960DT cube · 960PR cube</summary>

## M06_mixed1_manual_cube · auto=False

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与 Q @ K.T 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/M06_mixed1_manual_cube.py`](cases/M06_mixed1_manual_cube.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=1) as (bx, sid):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        with T.Cube():
            T.copy(Q, q)
            T.copy(K, k)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.copy(acc, O)
```

### 950 AscendC CodeGen (`dav-3510`，`cube`)

独立文件：[`codegen/dav-3510/M06_mixed1_manual_cube__auto_0.cpp`](codegen/dav-3510/M06_mixed1_manual_cube__auto_0.cpp)；SHA256 `55c0c8db11eb21ea4a930ce71d1d87688ab08f2d81cb564dca9cf89cd58e988e`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  int32_t sid = asc_get_sub_block_id();
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync();
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync();
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960DT AscendC CodeGen (`dav-9201`，`cube`)

独立文件：[`codegen/dav-9201/M06_mixed1_manual_cube__auto_0.cpp`](codegen/dav-9201/M06_mixed1_manual_cube__auto_0.cpp)；SHA256 `abc44ff2c9123235e200820ec7ab52c532a4ce1180fbdba07652117e5859f577`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  int32_t sid = 0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync();
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync();
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`cube`)

独立文件：[`codegen/dav-9202/M06_mixed1_manual_cube__auto_0.cpp`](codegen/dav-9202/M06_mixed1_manual_cube__auto_0.cpp)；SHA256 `abc44ff2c9123235e200820ec7ab52c532a4ce1180fbdba07652117e5859f577`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  int32_t sid = 0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync();
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync();
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

</details>

<details><summary>M07_mixed2_manual_cube · auto=False · 950 数值通过 · 960DT cube · 960PR cube</summary>

## M07_mixed2_manual_cube · auto=False

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与 Q @ K.T 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/M07_mixed2_manual_cube.py`](cases/M07_mixed2_manual_cube.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        with T.Cube():
            T.copy(Q, q)
            T.copy(K, k)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.copy(acc, O)
```

### 950 AscendC CodeGen (`dav-3510`，`cube`)

独立文件：[`codegen/dav-3510/M07_mixed2_manual_cube__auto_0.cpp`](codegen/dav-3510/M07_mixed2_manual_cube__auto_0.cpp)；SHA256 `55c0c8db11eb21ea4a930ce71d1d87688ab08f2d81cb564dca9cf89cd58e988e`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  int32_t sid = asc_get_sub_block_id();
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync();
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync();
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960DT AscendC CodeGen (`dav-9201`，`cube`)

独立文件：[`codegen/dav-9201/M07_mixed2_manual_cube__auto_0.cpp`](codegen/dav-9201/M07_mixed2_manual_cube__auto_0.cpp)；SHA256 `abc44ff2c9123235e200820ec7ab52c532a4ce1180fbdba07652117e5859f577`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  int32_t sid = 0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync();
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync();
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

### 960PR AscendC CodeGen (`dav-9202`，`cube`)

独立文件：[`codegen/dav-9202/M07_mixed2_manual_cube__auto_0.cpp`](codegen/dav-9202/M07_mixed2_manual_cube__auto_0.cpp)；SHA256 `abc44ff2c9123235e200820ec7ab52c532a4ce1180fbdba07652117e5859f577`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __cube__ void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  int32_t sid = 0;
  __cc__ float *acc = (__cc__ float *)0;
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
  asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
  asc_sync();
  ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
  asc_sync();
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2gm((&(O[0])), ((__cc__ float*)acc), 128, 128, 128, 128, static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}
```

</details>

<details><summary>M08_mixed2_manual_dual_l0c_ub · auto=False · 950 数值通过 · 960DT mix(1,1) · 960PR mix(1,1)</summary>

## M08_mixed2_manual_dual_l0c_ub · auto=False

- 950：编译成功、真机执行成功，与参考值一致；max_abs_error=0.0。
- 参考值：完整输出与 Q @ K.T 逐元素相等，atol=rtol=1e-4。
- 950 实际执行的源代码与下方 950 CodeGen 源码逐字一致。

### 前端代码

独立文件：[`cases/M08_mixed2_manual_dual_l0c_ub.py`](cases/M08_mixed2_manual_dual_l0c_ub.py)。

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128, 128), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        u = T.alloc_shared((64, 128), "float32")
        with T.Cube():
            T.copy(Q, q)
            T.copy(K, k)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
            T.ascend_pipe_barrier("PIPE_ALL")
            T.dual_copy(acc, u)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 0)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16)
        with T.Vector():
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", sid * 16)
            T.copy(u, O[sid * 64 : (sid + 1) * 64, :])
```

### 950 AscendC CodeGen (`dav-3510`，`mix(1,2)`)

独立文件：[`codegen/dav-3510/M08_mixed2_manual_dual_l0c_ub__auto_0.cpp`](codegen/dav-3510/M08_mixed2_manual_dual_l0c_ub__auto_0.cpp)；SHA256 `3a125ead197dc130fbde3dc64b1075687f13c60c640fd68f23d90afddb8fd0e8`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  int32_t sid = asc_get_sub_block_id();
  __cc__ float *acc = (__cc__ float *)0;
  __ubuf__ float *u = (__ubuf__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync();
    ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
    asc_sync();
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(u[0])), ((__cc__ float*)acc), 128, 128, 128, 128, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
    asc_sync_intra_arrive(PIPE_FIX, 16);
  }
  if ASC_IS_AIV {
    int32_t sid_1 = asc_get_sub_block_id();
    asc_sync_intra_wait(PIPE_MTE3, (sid * 16));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[(sid * 8192)]))), (__ubuf__ uint8_t*)((&(u[0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  }
}
```

### 960DT AscendC CodeGen (`dav-9201`，`mix(1,1)`)

独立文件：[`codegen/dav-9201/M08_mixed2_manual_dual_l0c_ub__auto_0.cpp`](codegen/dav-9201/M08_mixed2_manual_dual_l0c_ub__auto_0.cpp)；SHA256 `570751d7ada7178d2b32dd16624f5db3e233b6495e943822126a1d042799d360`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync();
    ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
    asc_sync();
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0])), ((__cc__ float*)acc), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192])), ((__cc__ float*)acc + 1024), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
    asc_sync_intra_arrive(PIPE_FIX, 16);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_MTE3, 0);
    asc_sync_intra_wait(PIPE_MTE3, 16);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  }
}
```

### 960PR AscendC CodeGen (`dav-9202`，`mix(1,1)`)

独立文件：[`codegen/dav-9202/M08_mixed2_manual_dual_l0c_ub__auto_0.cpp`](codegen/dav-9202/M08_mixed2_manual_dual_l0c_ub__auto_0.cpp)；SHA256 `570751d7ada7178d2b32dd16624f5db3e233b6495e943822126a1d042799d360`。

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
extern "C" __global__ __mix__(1, 1) void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __cc__ float *acc = (__cc__ float *)0;
  if ASC_IS_AIC {
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1), (&(Q[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(128), 0);
    asc_copy_gm2l1_nd2nz(((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (&(K[0])), 64, static_cast<asc_load_l2_cache_mode>(0), 128, 32, 0, 0);
    asc_sync();
    ascend_gemm_l1<128, 32, 128, 32, true, bfloat16_t>(((__cc__ float*)acc), ((__cbuf__ bfloat16_t*)buf_dyn_l1), ((__cbuf__ bfloat16_t*)buf_dyn_l1 + 4096), (bool)1, 0, 0);
    asc_sync();
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0])), ((__cc__ float*)acc), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192])), ((__cc__ float*)acc + 1024), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
    asc_sync_intra_arrive(PIPE_FIX, 16);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_MTE3, 0);
    asc_sync_intra_wait(PIPE_MTE3, 16);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[8192]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8192]))), 1, 32768, static_cast<asc_store_l2_cache_mode>(4), 32768, 32768);
  }
}
```

</details>
