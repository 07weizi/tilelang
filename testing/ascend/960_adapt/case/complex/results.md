# 复杂用例逐项结果

以下代码块是本轮实际使用的前端文件和生成的完整 AscendC 源码。960 代码仅通过 CodeGen，不能据此声称 960 编译或执行成功。

## R01_kernel_flat_reduce_sum

平铺纯 Vector：GM→UB→reduce_sum→GM

- `tl.enable_auto_schedule=True`；950 真机数值通过，最大绝对误差 `0.000244140625`，编译源码与保存源码一致。
- 950 `__vector__`；960DT `__vector__`；960PR `__vector__`。

<details><summary>前端代码</summary>

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.Kernel(1):
        u = T.alloc_shared((128, 128), "float32")
        row_sum = T.alloc_shared((128,), "float32")
        T.copy(A, u)
        with T.SimdVF():
            T.reduce_sum(u, row_sum, dim=1)
        T.copy(row_sum, O)
```

</details>

<details><summary>950 AscendC CodeGen（dav-3510）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 128; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat * 128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((vrepeat * 128) + 64)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat + 16384)])), 0, mask);
  }
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 65536, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 65536, 65536);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[16384]))), 1, 512, static_cast<asc_store_l2_cache_mode>(4), 512, 512);
}
```

</details>

<details><summary>960DT AscendC CodeGen（dav-9201）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 128; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat * 128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((vrepeat * 128) + 64)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat + 16384)])), 0, mask);
  }
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 65536, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 65536, 65536);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[16384]))), 1, 512, static_cast<asc_store_l2_cache_mode>(4), 512, 512);
}
```

</details>

<details><summary>960PR AscendC CodeGen（dav-9202）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 128; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat * 128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((vrepeat * 128) + 64)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat + 16384)])), 0, mask);
  }
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 65536, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 65536, 65536);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[16384]))), 1, 512, static_cast<asc_store_l2_cache_mode>(4), 512, 512);
}
```

</details>

## R02_mixed2_sid_reduce_max

MixedKernel 显式 sid：分片 GM→UB→reduce_max→GM

- `tl.enable_auto_schedule=True`；950 真机数值通过，最大绝对误差 `0.0`，编译源码与保存源码一致。
- 950 `__mix__(1, 2)`；960DT `__vector__`；960PR `__vector__`。

<details><summary>前端代码</summary>

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        u = T.alloc_shared((64, 128), "float32")
        row_max = T.alloc_shared((64,), "float32")
        T.copy(A[sid * 64 : (sid + 1) * 64, :], u)
        with T.SimdVF():
            T.reduce_max(u, row_max, dim=1)
        T.copy(row_max, O[sid * 64 : (sid + 1) * 64])
```

</details>

<details><summary>950 AscendC CodeGen（dav-3510）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(-0x1.fffff966ad924p+127f/*-3.402823e+38*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat * 128)])), 0);
    auto vreg_2 = simd_inst::vcmax(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vmax(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((vrepeat * 128) + 64)])), 0);
    auto vreg_5 = simd_inst::vcmax(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vmax(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat + 8192)])), 0, mask);
  }
}

__simd_vf__ inline void main_kernel_simd_vf_0_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(-0x1.fffff966ad924p+127f/*-3.402823e+38*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat * 128)])), 0);
    auto vreg_2 = simd_inst::vcmax(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vmax(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((vrepeat * 128) + 64)])), 0);
    auto vreg_5 = simd_inst::vcmax(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vmax(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat + 8192)])), 0, mask);
  }
}

extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      main_kernel_simd_vf_0(buf_dyn_shmem);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8192]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
    } else {
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      main_kernel_simd_vf_0_1(buf_dyn_shmem);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8192]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
    }
  }
}
```

</details>

<details><summary>960DT AscendC CodeGen（dav-9201）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(-0x1.fffff966ad924p+127f/*-3.402823e+38*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)128)])), 0);
    auto vreg_2 = simd_inst::vcmax(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vmax(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)192)])), 0);
    auto vreg_5 = simd_inst::vcmax(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vmax(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((int64_t)vrepeat)])), 0, mask);
  }
}

__simd_vf__ inline void main_kernel_simd_vf_0_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(-0x1.fffff966ad924p+127f/*-3.402823e+38*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8320)])), 0);
    auto vreg_2 = simd_inst::vcmax(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vmax(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8384)])), 0);
    auto vreg_5 = simd_inst::vcmax(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vmax(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int64_t)vrepeat) + (int64_t)64)])), 0, mask);
  }
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0_1(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
}
```

</details>

<details><summary>960PR AscendC CodeGen（dav-9202）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(-0x1.fffff966ad924p+127f/*-3.402823e+38*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)128)])), 0);
    auto vreg_2 = simd_inst::vcmax(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vmax(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)192)])), 0);
    auto vreg_5 = simd_inst::vcmax(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vmax(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((int64_t)vrepeat)])), 0, mask);
  }
}

__simd_vf__ inline void main_kernel_simd_vf_0_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(-0x1.fffff966ad924p+127f/*-3.402823e+38*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8320)])), 0);
    auto vreg_2 = simd_inst::vcmax(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vmax(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8384)])), 0);
    auto vreg_5 = simd_inst::vcmax(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vmax(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int64_t)vrepeat) + (int64_t)64)])), 0, mask);
  }
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(1));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0_1(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
}
```

</details>

## R03_kernel_auto_gemm_dual_reduce

自动调度：GEMM→dual_copy(L0C→UB)→reduce_sum→dual_copy(UB→GM)

- `tl.enable_auto_schedule=True`；950 真机数值通过，最大绝对误差 `0.0`，编译源码与保存源码一致。
- 950 `__mix__(1, 2)`；960DT `__mix__(1, 1)`；960PR `__mix__(1, 1)`。

<details><summary>前端代码</summary>

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.Kernel(1):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        u = T.alloc_shared((64, 128), "float32")
        row_sum = T.alloc_shared((64,), "float32")
        T.copy(Q, q)
        T.copy(K, k)
        T.gemm(q, k, acc, transpose_B=True, clear_accum=True)
        T.dual_copy(acc, u)
        with T.SimdVF():
            T.reduce_sum(u, row_sum, dim=1)
        T.dual_copy(row_sum, O)
```

</details>

<details><summary>950 AscendC CodeGen（dav-3510）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat * 128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((vrepeat * 128) + 64)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat + 8192)])), 0, mask);
  }
}

__simd_vf__ inline void main_kernel_simd_vf_0_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat * 128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((vrepeat * 128) + 64)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat + 8192)])), 0, mask);
  }
}

extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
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
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[0])), ((__cc__ float*)acc), 128, 128, 128, 128, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
    asc_sync_intra_arrive(PIPE_FIX, 16);
  }
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    if (sid == 0) {
      asc_sync_intra_wait(PIPE_V, 0);
      main_kernel_simd_vf_0(buf_dyn_shmem);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8192]))), 1, 256, static_cast<asc_store_l2_cache_mode>(0), 256, 256);
    } else {
      asc_sync_intra_wait(PIPE_V, 0);
      main_kernel_simd_vf_0_1(buf_dyn_shmem);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8192]))), 1, 256, static_cast<asc_store_l2_cache_mode>(0), 256, 256);
    }
  }
}
```

</details>

<details><summary>960DT AscendC CodeGen（dav-9201）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)192)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((int64_t)vrepeat)])), 0, mask);
  }
}

__simd_vf__ inline void main_kernel_simd_vf_0_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8320)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8384)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int64_t)vrepeat) + (int64_t)64)])), 0, mask);
  }
}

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
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128])), ((__cc__ float*)acc), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 1);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320])), ((__cc__ float*)acc + 1024), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_V, 1);
    main_kernel_simd_vf_0(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_sync_intra_wait(PIPE_V, 0);
    main_kernel_simd_vf_0_1(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 256, static_cast<asc_store_l2_cache_mode>(0), 256, 256);
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(0), 256, 256);
  }
}
```

</details>

<details><summary>960PR AscendC CodeGen（dav-9202）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)192)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((int64_t)vrepeat)])), 0, mask);
  }
}

__simd_vf__ inline void main_kernel_simd_vf_0_1(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8320)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)8384)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int64_t)vrepeat) + (int64_t)64)])), 0, mask);
  }
}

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
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128])), ((__cc__ float*)acc), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 1);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320])), ((__cc__ float*)acc + 1024), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_V, 1);
    main_kernel_simd_vf_0(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_sync_intra_wait(PIPE_V, 0);
    main_kernel_simd_vf_0_1(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(1));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 256, static_cast<asc_store_l2_cache_mode>(0), 256, 256);
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(0), 256, 256);
  }
}
```

</details>

## R04_kernel_manual_gm_dual_reduce

手动 Vector：dual_copy(GM→UB)→流水同步→reduce_sum→GM

- `tl.enable_auto_schedule=False`；950 真机数值通过，最大绝对误差 `0.000244140625`，编译源码与保存源码一致。
- 950 `__mix__(1, 2)`；960DT `__vector__`；960PR `__vector__`。

<details><summary>前端代码</summary>

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.Kernel(1):
        u = T.alloc_shared((64, 128), "float32")
        row_sum = T.alloc_shared((64,), "float32")
        with T.Vector() as sid:
            T.dual_copy(A, u)
            T.ascend_set_flag("MTE2_V", 0)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF():
                T.reduce_sum(u, row_sum, dim=1)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(row_sum, O[sid * 64 : (sid + 1) * 64])
```

</details>

<details><summary>950 AscendC CodeGen（dav-3510）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat * 128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((vrepeat * 128) + 64)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat + 8192)])), 0, mask);
  }
}

extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  if ASC_IS_AIV {
    int32_t sid = asc_get_sub_block_id();
    asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[0]))), (__gm__ uint8_t*)((&(A[(sid * 8192)]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
    main_kernel_simd_vf_0(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[(sid * 64)]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8192]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  }
}
```

</details>

<details><summary>960DT AscendC CodeGen（dav-9201）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)192)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((int64_t)vrepeat)])), 0, mask);
  }
  for (int32_t vrepeat_1 = 0; vrepeat_1 < 64; ++vrepeat_1) {
    vector_bool mask_1 = asc_create_mask_b32(PAT_ALL);
    auto vreg_0_1 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask_1, MODE_ZEROING);
    auto vreg_1_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat_1) * (int64_t)128) + (int64_t)8320)])), 0);
    auto vreg_2_1 = simd_inst::vcadd(vreg_1_1, mask_1, MODE_ZEROING);
    auto vreg_3_1 = simd_inst::vadd(vreg_0_1, vreg_2_1, mask_1, MODE_ZEROING);
    auto vreg_4_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat_1) * (int64_t)128) + (int64_t)8384)])), 0);
    auto vreg_5_1 = simd_inst::vcadd(vreg_4_1, mask_1, MODE_ZEROING);
    auto vreg_6_1 = simd_inst::vadd(vreg_3_1, vreg_5_1, mask_1, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6_1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int64_t)vrepeat_1) + (int64_t)64)])), 0, mask_1);
  }
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
}
```

</details>

<details><summary>960PR AscendC CodeGen（dav-9202）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)192)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((int64_t)vrepeat)])), 0, mask);
  }
  for (int32_t vrepeat_1 = 0; vrepeat_1 < 64; ++vrepeat_1) {
    vector_bool mask_1 = asc_create_mask_b32(PAT_ALL);
    auto vreg_0_1 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask_1, MODE_ZEROING);
    auto vreg_1_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat_1) * (int64_t)128) + (int64_t)8320)])), 0);
    auto vreg_2_1 = simd_inst::vcadd(vreg_1_1, mask_1, MODE_ZEROING);
    auto vreg_3_1 = simd_inst::vadd(vreg_0_1, vreg_2_1, mask_1, MODE_ZEROING);
    auto vreg_4_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat_1) * (int64_t)128) + (int64_t)8384)])), 0);
    auto vreg_5_1 = simd_inst::vcadd(vreg_4_1, mask_1, MODE_ZEROING);
    auto vreg_6_1 = simd_inst::vadd(vreg_3_1, vreg_5_1, mask_1, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6_1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int64_t)vrepeat_1) + (int64_t)64)])), 0, mask_1);
  }
}

extern "C" __global__ __vector__ void main_kernel(__gm__ float* A, __gm__ float* O) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128]))), (__gm__ uint8_t*)((&(A[0]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320]))), (__gm__ uint8_t*)((&(A[8192]))), 1, 32768, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 32768, 32768);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
  main_kernel_simd_vf_0(buf_dyn_shmem);
  asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
}
```

</details>

## R05_mixed2_manual_cube_dual_reduce

手动混合：GEMM→dual_copy(L0C→UB)→跨核同步→reduce_sum→GM

- `tl.enable_auto_schedule=False`；950 真机数值通过，最大绝对误差 `0.0`，编译源码与保存源码一致。
- 950 `__mix__(1, 2)`；960DT `__mix__(1, 1)`；960PR `__mix__(1, 1)`。

<details><summary>前端代码</summary>

```python
from tilelang.ascend import language as T


@T.prim_func
def main(
    A: T.Tensor((128, 128), "float32"),
    Q: T.Tensor((128, 32), "bfloat16"),
    K: T.Tensor((128, 32), "bfloat16"),
    O: T.Tensor((128,), "float32"),
):
    with T.MixedKernel(1, sids=2) as (bx, sid):
        q = T.alloc_l1((128, 32), "bfloat16")
        k = T.alloc_l1((128, 32), "bfloat16")
        acc = T.alloc_l0c((128, 128), "float32")
        u = T.alloc_shared((64, 128), "float32")
        row_sum = T.alloc_shared((64,), "float32")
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
            T.ascend_cross_core_wait_flag(4, "PIPE_V", sid * 16)
            with T.SimdVF():
                T.reduce_sum(u, row_sum, dim=1)
            T.ascend_set_flag("V_MTE3", 0)
            T.ascend_wait_flag("V_MTE3", 0)
            T.copy(row_sum, O[sid * 64 : (sid + 1) * 64])
```

</details>

<details><summary>950 AscendC CodeGen（dav-3510）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat * 128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((vrepeat * 128) + 64)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(vrepeat + 8192)])), 0, mask);
  }
}

extern "C" __global__ __mix__(1, 2) void main_kernel(__gm__ bfloat16_t* K, __gm__ float* O, __gm__ bfloat16_t* Q) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t sid = asc_get_sub_block_id();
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
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[0])), ((__cc__ float*)acc), 128, 128, 128, 128, 0, static_cast<asc_dual_dst_mode>(1), static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
    asc_sync_intra_arrive(PIPE_FIX, 16);
  }
  if ASC_IS_AIV {
    int32_t sid_1 = asc_get_sub_block_id();
    asc_sync_intra_wait(PIPE_V, (sid * 16));
    main_kernel_simd_vf_0(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[(sid * 64)]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[8192]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  }
}
```

</details>

<details><summary>960DT AscendC CodeGen（dav-9201）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)192)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((int64_t)vrepeat)])), 0, mask);
  }
  for (int32_t vrepeat_1 = 0; vrepeat_1 < 64; ++vrepeat_1) {
    vector_bool mask_1 = asc_create_mask_b32(PAT_ALL);
    auto vreg_0_1 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask_1, MODE_ZEROING);
    auto vreg_1_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat_1) * (int64_t)128) + (int64_t)8320)])), 0);
    auto vreg_2_1 = simd_inst::vcadd(vreg_1_1, mask_1, MODE_ZEROING);
    auto vreg_3_1 = simd_inst::vadd(vreg_0_1, vreg_2_1, mask_1, MODE_ZEROING);
    auto vreg_4_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat_1) * (int64_t)128) + (int64_t)8384)])), 0);
    auto vreg_5_1 = simd_inst::vcadd(vreg_4_1, mask_1, MODE_ZEROING);
    auto vreg_6_1 = simd_inst::vadd(vreg_3_1, vreg_5_1, mask_1, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6_1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int64_t)vrepeat_1) + (int64_t)64)])), 0, mask_1);
  }
}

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
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128])), ((__cc__ float*)acc), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320])), ((__cc__ float*)acc + 1024), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
    asc_sync_intra_arrive(PIPE_FIX, 16);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_V, 0);
    asc_sync_intra_wait(PIPE_V, 16);
    main_kernel_simd_vf_0(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  }
}
```

</details>

<details><summary>960PR AscendC CodeGen（dav-9202）</summary>

```cpp
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/debug.h>
#include <tl_templates/ascend/gemm.h>
#include <tl_templates/ascend/simd_inst.h>
__simd_vf__ inline void main_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  for (int32_t vrepeat = 0; vrepeat < 64; ++vrepeat) {
    vector_bool mask = asc_create_mask_b32(PAT_ALL);
    auto vreg_0 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
    auto vreg_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)128)])), 0);
    auto vreg_2 = simd_inst::vcadd(vreg_1, mask, MODE_ZEROING);
    auto vreg_3 = simd_inst::vadd(vreg_0, vreg_2, mask, MODE_ZEROING);
    auto vreg_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat) * (int64_t)128) + (int64_t)192)])), 0);
    auto vreg_5 = simd_inst::vcadd(vreg_4, mask, MODE_ZEROING);
    auto vreg_6 = simd_inst::vadd(vreg_3, vreg_5, mask, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((int64_t)vrepeat)])), 0, mask);
  }
  for (int32_t vrepeat_1 = 0; vrepeat_1 < 64; ++vrepeat_1) {
    vector_bool mask_1 = asc_create_mask_b32(PAT_ALL);
    auto vreg_0_1 = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask_1, MODE_ZEROING);
    auto vreg_1_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat_1) * (int64_t)128) + (int64_t)8320)])), 0);
    auto vreg_2_1 = simd_inst::vcadd(vreg_1_1, mask_1, MODE_ZEROING);
    auto vreg_3_1 = simd_inst::vadd(vreg_0_1, vreg_2_1, mask_1, MODE_ZEROING);
    auto vreg_4_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((int64_t)vrepeat_1) * (int64_t)128) + (int64_t)8384)])), 0);
    auto vreg_5_1 = simd_inst::vcadd(vreg_4_1, mask_1, MODE_ZEROING);
    auto vreg_6_1 = simd_inst::vadd(vreg_3_1, vreg_5_1, mask_1, MODE_ZEROING);
    simd_inst::vsts_1st(vreg_6_1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int64_t)vrepeat_1) + (int64_t)64)])), 0, mask_1);
  }
}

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
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)128])), ((__cc__ float*)acc), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)8320])), ((__cc__ float*)acc + 1024), 128, 64, 128, 128, static_cast<asc_unit_flag_mode>(0), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
    asc_sync_intra_arrive(PIPE_FIX, 0);
    asc_sync_intra_arrive(PIPE_FIX, 16);
  }
  if ASC_IS_AIV {
    asc_sync_intra_wait(PIPE_V, 0);
    asc_sync_intra_wait(PIPE_V, 16);
    main_kernel_simd_vf_0(buf_dyn_shmem);
    asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[0]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)0]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
    asc_copy_ub2gm_align((__gm__ uint8_t*)((&(O[64]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(int64_t)64]))), 1, 256, static_cast<asc_store_l2_cache_mode>(4), 256, 256);
  }
}
```

</details>

## 960 生成代码定向核对

- R02 的单 AIV 代码分别读取 `A[0]` 和 `A[8192]`，分别写入 `O[0]` 和 `O[64]`；两片各调用一次 reduce_max VF 函数。
- R03 的 `mix(1,1)` 中，Cube 侧从 L0C 的两个半块向独立 UB 区域搬运；Vector 侧等待对应跨核事件，分别归约并写 `O[0]`、`O[64]`。
- R04 的纯 Vector 代码分别从 `A[0]`、`A[8192]` 读入，执行两份 reduce_sum，写 `O[0]`、`O[64]`；保留手写 MTE2→V 和 V→MTE3 流水同步。
- R05 的 `mix(1,1)` 中，Cube 侧发出两个跨核事件，Vector 侧等待两个事件后执行两份归约，并写两个输出半块。该静态检查不证明 960 运行时事件顺序正确。
