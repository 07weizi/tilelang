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
