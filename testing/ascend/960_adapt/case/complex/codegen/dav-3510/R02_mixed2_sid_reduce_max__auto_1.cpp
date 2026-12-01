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
